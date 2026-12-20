//! Effective memory available to this process and SQL's default share.

use std::path::{Component, Path, PathBuf};

/// Fraction of the effective memory limit the query pool takes by default.
pub const DEFAULT_MEMORY_FRACTION: f64 = 0.25;

/// The smaller of physical memory and the process's visible cgroup memory
/// limits, including enforced ancestor limits. This is a ceiling shared with
/// other processes, not a measurement of currently free memory.
pub fn effective_memory_bytes() -> Option<u64> {
    effective_memory_bytes_at(Path::new("/"))
}

fn effective_memory_bytes_at(root: &Path) -> Option<u64> {
    [physical_memory_at(root), cgroup_memory_limit_at(root)]
        .into_iter()
        .flatten()
        .min()
}

/// [`DEFAULT_MEMORY_FRACTION`] of [`effective_memory_bytes`], rounded down;
/// 2 GiB when the limit is unknown. A minimum allocation must not override a
/// known small container's headroom.
pub fn default_memory_limit() -> usize {
    default_memory_limit_for(effective_memory_bytes())
}

fn default_memory_limit_for(total: Option<u64>) -> usize {
    let bytes = total
        .map(|total| (total as f64 * DEFAULT_MEMORY_FRACTION) as u64)
        .unwrap_or(2 * 1024 * 1024 * 1024);
    usize::try_from(bytes).unwrap_or(usize::MAX)
}

fn read_number(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

fn cgroup_memory_limit_at(root: &Path) -> Option<u64> {
    let membership = std::fs::read_to_string(root.join("proc/self/cgroup")).unwrap_or_default();
    let mounts = std::fs::read_to_string(root.join("proc/self/mountinfo")).unwrap_or_default();
    let groups: Vec<_> = membership.lines().filter_map(group).collect();
    let mut resolved = false;
    let mut limits = Vec::new();
    for (kind, mount_root, mount_point) in mounts.lines().filter_map(mount) {
        for (_, group_path) in groups.iter().filter(|(version, _)| *version == kind) {
            // Both paths use the caller's cgroup namespace. A subtree
            // mounted elsewhere need not contain this process's group.
            let Ok(relative) = group_path.strip_prefix(&mount_root) else {
                continue;
            };
            let mount_dir = root.join(mount_point.strip_prefix("/").ok()?);
            let group_dir = mount_dir.join(relative);
            resolved = true;
            for ancestor in group_dir.ancestors() {
                if !ancestor.starts_with(&mount_dir) {
                    break;
                }
                // In v1 a parent's hard limit applies to descendants only
                // when hierarchical accounting is enabled on that parent.
                if kind == Cgroup::V1
                    && ancestor != group_dir
                    && read_number(&ancestor.join("memory.use_hierarchy")) != Some(1)
                {
                    continue;
                }
                if let Some(limit) = kind.limit(ancestor) {
                    limits.push(limit);
                }
                if ancestor == mount_dir {
                    break;
                }
            }
        }
    }
    if !resolved {
        // Retain the namespace-root fallback when proc membership or mount
        // metadata is unavailable (for example a restricted proc mount).
        limits.extend(Cgroup::V2.limit(&root.join("sys/fs/cgroup")));
        limits.extend(Cgroup::V1.limit(&root.join("sys/fs/cgroup/memory")));
    }
    limits.into_iter().min()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cgroup {
    V1,
    V2,
}

impl Cgroup {
    fn limit(self, directory: &Path) -> Option<u64> {
        let name = match self {
            Self::V1 => "memory.limit_in_bytes",
            Self::V2 => "memory.max",
        };
        // v2 uses "max"; v1's unlimited PAGE_COUNTER_MAX is a huge number.
        // Do not turn the v1 sentinel into a budget if MemTotal is unreadable.
        let limit = read_number(&directory.join(name))?;
        (self == Self::V2 || limit < (1 << 60)).then_some(limit)
    }
}

fn group(line: &str) -> Option<(Cgroup, PathBuf)> {
    let mut fields = line.splitn(3, ':');
    let hierarchy = fields.next()?;
    let controllers = fields.next()?;
    let kind = if hierarchy == "0" && controllers.is_empty() {
        Cgroup::V2
    } else if controllers
        .split(',')
        .any(|controller| controller == "memory")
    {
        Cgroup::V1
    } else {
        return None;
    };
    Some((kind, absolute_path(fields.next()?)?))
}

fn mount(line: &str) -> Option<(Cgroup, PathBuf, PathBuf)> {
    let (before, after) = line.split_once(" - ")?;
    let before: Vec<_> = before.split_whitespace().collect();
    let after: Vec<_> = after.split_whitespace().collect();
    let kind = match *after.first()? {
        "cgroup2" => Cgroup::V2,
        "cgroup" if after.get(2)?.split(',').any(|value| value == "memory") => Cgroup::V1,
        _ => return None,
    };
    Some((
        kind,
        mount_path(before.get(3)?)?,
        mount_path(before.get(4)?)?,
    ))
}

pub(super) fn absolute_path(value: &str) -> Option<PathBuf> {
    let path = Path::new(value);
    (path.is_absolute()
        && path
            .components()
            .all(|part| matches!(part, Component::RootDir | Component::Normal(_))))
    .then(|| path.to_path_buf())
}

/// mountinfo escapes whitespace and backslashes as these octal sequences.
pub(super) fn mount_path(value: &str) -> Option<PathBuf> {
    let mut decoded = Vec::with_capacity(value.len());
    let mut remaining = value.as_bytes();
    while let Some((&byte, rest)) = remaining.split_first() {
        if byte == b'\\' {
            let (escape, rest) = rest.split_at_checked(3)?;
            decoded.push(match escape {
                b"040" => b' ',
                b"011" => b'\t',
                b"012" => b'\n',
                b"134" => b'\\',
                _ => return None,
            });
            remaining = rest;
        } else {
            decoded.push(byte);
            remaining = rest;
        }
    }
    absolute_path(std::str::from_utf8(&decoded).ok()?)
}

fn physical_memory_at(root: &Path) -> Option<u64> {
    let meminfo = std::fs::read_to_string(root.join("proc/meminfo")).ok()?;
    let line = meminfo.lines().find(|line| line.starts_with("MemTotal:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    struct KernelFiles(tempfile::TempDir);

    impl KernelFiles {
        fn new() -> Self {
            let files = Self(tempfile::tempdir().unwrap());
            files.write("proc/meminfo", "MemTotal:       16777216 kB\n");
            files
        }

        fn write(&self, path: &str, value: impl AsRef<str>) {
            let path = self.0.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, value.as_ref()).unwrap();
        }

        fn effective(&self) -> Option<u64> {
            effective_memory_bytes_at(self.0.path())
        }
    }

    #[test]
    fn small_containers_keep_the_default_memory_headroom() {
        for total in [32 * MIB, 128 * MIB, 512 * MIB, 4 * GIB] {
            assert_eq!(default_memory_limit_for(Some(total)) as u64, total / 4);
        }
    }

    #[test]
    fn nested_v2_uses_the_smallest_visible_ancestor_limit() {
        let files = KernelFiles::new();
        files.write("proc/self/cgroup", "0::/workloads/query/worker\n");
        files.write(
            "proc/self/mountinfo",
            "29 23 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
        );
        files.write("sys/fs/cgroup/memory.max", "max\n");
        files.write("sys/fs/cgroup/workloads/memory.max", (2 * GIB).to_string());
        files.write(
            "sys/fs/cgroup/workloads/query/memory.max",
            (512 * MIB).to_string(),
        );
        files.write(
            "sys/fs/cgroup/workloads/query/worker/memory.max",
            GIB.to_string(),
        );
        assert_eq!(files.effective(), Some(512 * MIB));
    }

    #[test]
    fn nested_v1_follows_the_memory_controller() {
        let files = KernelFiles::new();
        files.write(
            "proc/self/cgroup",
            "9:cpu,cpuacct:/other\n7:memory:/workloads/query\n",
        );
        files.write(
            "proc/self/mountinfo",
            "29 23 0:26 / /sys/fs/cgroup/memory rw - cgroup memory rw,memory\n",
        );
        files.write(
            "sys/fs/cgroup/memory/memory.limit_in_bytes",
            "9223372036854771712\n",
        );
        files.write("sys/fs/cgroup/memory/memory.use_hierarchy", "1\n");
        files.write(
            "sys/fs/cgroup/memory/workloads/memory.limit_in_bytes",
            (256 * MIB).to_string(),
        );
        files.write("sys/fs/cgroup/memory/workloads/memory.use_hierarchy", "1\n");
        files.write(
            "sys/fs/cgroup/memory/workloads/query/memory.limit_in_bytes",
            GIB.to_string(),
        );
        assert_eq!(files.effective(), Some(256 * MIB));
    }

    #[test]
    fn mounted_subtree_and_escaped_mount_path_are_resolved() {
        let files = KernelFiles::new();
        files.write("proc/self/cgroup", "0::/tenant/query\n");
        files.write(
            "proc/self/mountinfo",
            "29 23 0:26 /tenant /run/query\\040memory rw - cgroup2 cgroup rw\n",
        );
        files.write("run/query memory/memory.max", (4 * GIB).to_string());
        files.write("run/query memory/query/memory.max", GIB.to_string());
        // A filesystem parent outside the cgroup mount is not an ancestor
        // cgroup, even if a similarly named file happens to be there.
        files.write("run/memory.max", "1\n");
        assert_eq!(files.effective(), Some(GIB));
    }

    #[test]
    fn v1_nonhierarchical_parent_does_not_limit_the_child() {
        let files = KernelFiles::new();
        files.write("proc/self/cgroup", "7:memory:/query\n");
        files.write(
            "proc/self/mountinfo",
            "29 23 0:26 / /sys/fs/cgroup/memory rw - cgroup memory rw,memory\n",
        );
        files.write(
            "sys/fs/cgroup/memory/memory.limit_in_bytes",
            MIB.to_string(),
        );
        files.write("sys/fs/cgroup/memory/memory.use_hierarchy", "0\n");
        files.write(
            "sys/fs/cgroup/memory/query/memory.limit_in_bytes",
            GIB.to_string(),
        );
        assert_eq!(files.effective(), Some(GIB));
    }

    #[test]
    fn cgroup_namespace_root_uses_its_visible_mount() {
        let files = KernelFiles::new();
        files.write("proc/self/cgroup", "0::/\n");
        files.write(
            "proc/self/mountinfo",
            "29 23 0:26 / /run/query-memory rw - cgroup2 cgroup rw\n",
        );
        files.write("run/query-memory/memory.max", (512 * MIB).to_string());
        assert_eq!(files.effective(), Some(512 * MIB));
    }

    #[test]
    fn a_mounted_unrelated_subtree_does_not_limit_the_process() {
        let files = KernelFiles::new();
        files.write("proc/self/cgroup", "0::/\n");
        files.write(
            "proc/self/mountinfo",
            "29 23 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n\
             30 23 0:26 /other /run/other-memory rw - cgroup2 cgroup rw\n",
        );
        files.write("sys/fs/cgroup/memory.max", (512 * MIB).to_string());
        files.write("run/other-memory/memory.max", MIB.to_string());
        assert_eq!(files.effective(), Some(512 * MIB));
    }

    #[test]
    fn unlimited_or_unreadable_cgroups_do_not_exceed_physical_memory() {
        let files = KernelFiles::new();
        files.write("proc/self/cgroup", "0::/\n");
        files.write(
            "proc/self/mountinfo",
            "29 23 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
        );
        for value in [
            "max".to_string(),
            "invalid".to_string(),
            (32 * GIB).to_string(),
        ] {
            files.write("sys/fs/cgroup/memory.max", value);
            assert_eq!(files.effective(), Some(16 * GIB));
        }
        std::fs::remove_file(files.0.path().join("sys/fs/cgroup/memory.max")).unwrap();
        assert_eq!(files.effective(), Some(16 * GIB));
    }

    #[test]
    fn v1_unlimited_sentinel_without_meminfo_remains_unknown() {
        let files = KernelFiles::new();
        std::fs::remove_file(files.0.path().join("proc/meminfo")).unwrap();
        files.write(
            "sys/fs/cgroup/memory/memory.limit_in_bytes",
            "9223372036854771712\n",
        );
        assert_eq!(files.effective(), None);
        assert_eq!(default_memory_limit_for(files.effective()) as u64, 2 * GIB);
    }

    #[test]
    fn zero_is_a_known_limit_and_does_not_use_the_unknown_fallback() {
        let files = KernelFiles::new();
        files.write("sys/fs/cgroup/memory.max", "0\n");
        assert_eq!(files.effective(), Some(0));
        assert_eq!(default_memory_limit_for(files.effective()), 0);
    }

    #[test]
    fn unrelated_controllers_and_invalid_paths_are_not_memory_limits() {
        let files = KernelFiles::new();
        files.write("proc/self/cgroup", "7:memory:/query\n8:cpu:/query\n");
        files.write(
            "proc/self/mountinfo",
            "29 23 0:26 / /sys/fs/cgroup/cpu rw - cgroup cpu rw,cpu\n\
             30 23 0:27 / /../outside rw - cgroup memory rw,memory\n",
        );
        files.write("sys/fs/cgroup/cpu/query/memory.limit_in_bytes", "1\n");
        assert_eq!(files.effective(), Some(16 * GIB));
    }

    #[test]
    fn namespace_root_and_unknown_memory_keep_the_existing_fallbacks() {
        let files = KernelFiles::new();
        assert_eq!(files.effective(), Some(16 * GIB));
        files.write("sys/fs/cgroup/memory.max", (256 * MIB).to_string());
        assert_eq!(files.effective(), Some(256 * MIB));
        assert_eq!(default_memory_limit_for(None) as u64, 2 * GIB);
        let empty = tempfile::tempdir().unwrap();
        assert_eq!(effective_memory_bytes_at(empty.path()), None);
    }
}
