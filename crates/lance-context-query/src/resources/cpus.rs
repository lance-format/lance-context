//! The CPUs this process can use, and the host and CPU pool it shares them
//! through. Pool members report them in their heartbeats, so that routing
//! prices members that share CPUs as the CPUs they have, not as a reference
//! node each (see `cost::cpus`).
//!
//! A host is a running kernel, identified by its boot id
//! (`/proc/sys/kernel/random/boot_id`), with its online CPUs. A CPU pool is
//! the cgroup whose CPU quota binds this process: the smallest quota from
//! its own cgroup up to its hierarchy's root (the deepest on a tie), or its
//! own cgroup when none has a quota. It is identified by the kernel and the
//! cgroup directory's inode, so the processes of one container share it
//! although each sees its cgroup as `/` in its cgroup namespace. Its CPUs
//! are the smallest of the quota, the CPUs its own cgroup may run on and the
//! host's. When either cannot be resolved (not Linux, no cgroup mount, no
//! boot id), nothing is reported, and the process is priced as a reference
//! node of its own, as before.

use std::fmt;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::limits::{absolute_path, mount_path};

/// The most CPUs a report may name, in thousandths.
const MAX_MILLICPUS: u32 = 1 << 24;

/// A host or CPU pool: an identity that is only compared for equality, and
/// the CPUs it has, in thousandths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpuGroup {
    pub id: u64,
    pub millicpus: u32,
}

impl CpuGroup {
    pub fn cpus(&self) -> f64 {
        f64::from(self.millicpus) / 1000.0
    }
}

impl serde::Serialize for CpuGroup {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut group = serializer.serialize_struct("CpuGroup", 2)?;
        group.serialize_field("id", &format!("{:016x}", self.id))?;
        group.serialize_field("cpus", &self.cpus())?;
        group.end()
    }
}

/// The CPUs a pool member can use (`millicpus`), and the host and CPU pool
/// it shares them through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpuShare {
    pub millicpus: u32,
    pub host: CpuGroup,
    pub pool: CpuGroup,
}

impl serde::Serialize for CpuShare {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut share = serializer.serialize_struct("CpuShare", 3)?;
        share.serialize_field("cpus", &self.cpus())?;
        share.serialize_field("host", &self.host)?;
        share.serialize_field("pool", &self.pool)?;
        share.end()
    }
}

impl fmt::Display for CpuShare {
    /// The heartbeat header's form:
    /// `millicpus=15000;host=<16 hex digits>/96000;pool=<16 hex digits>/15000`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "millicpus={};host={:016x}/{};pool={:016x}/{}",
            self.millicpus, self.host.id, self.host.millicpus, self.pool.id, self.pool.millicpus
        )
    }
}

impl CpuShare {
    pub fn cpus(&self) -> f64 {
        f64::from(self.millicpus) / 1000.0
    }

    /// A report in the heartbeat header's form; `None` for anything else,
    /// so that a malformed report leaves the member priced as before.
    pub fn parse(value: &str) -> Option<Self> {
        let mut fields = value.split(';');
        let mut field = |key: &str| {
            let (name, value) = fields.next()?.split_once('=')?;
            (name == key).then_some(value)
        };
        let millicpus = millicpus(field("millicpus")?)?;
        let host = group(field("host")?)?;
        let pool = group(field("pool")?)?;
        if fields.next().is_some() || millicpus > pool.millicpus || pool.millicpus > host.millicpus
        {
            return None;
        }
        Some(Self {
            millicpus,
            host,
            pool,
        })
    }

    /// This process's CPUs, as it runs queries on at most `threads` threads.
    /// `None` when its host or CPU pool cannot be resolved.
    pub fn detect(threads: usize) -> Option<Self> {
        let parallelism = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        detect_at(Path::new("/"), threads.min(parallelism))
    }
}

fn millicpus(value: &str) -> Option<u32> {
    let millicpus: u32 = value.parse().ok()?;
    (millicpus > 0 && millicpus <= MAX_MILLICPUS).then_some(millicpus)
}

fn group(value: &str) -> Option<CpuGroup> {
    let (id, millicpus_text) = value.split_once('/')?;
    if id.len() != 16 || !id.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    Some(CpuGroup {
        id: u64::from_str_radix(id, 16).ok()?,
        millicpus: millicpus(millicpus_text)?,
    })
}

fn digest(parts: &[&[u8]]) -> u64 {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    let bytes: [u8; 32] = hasher.finalize().into();
    u64::from_le_bytes(bytes[..8].try_into().expect("eight bytes"))
}

/// [`CpuShare::detect`] under `root`, for a process that can use `usable`
/// CPUs.
fn detect_at(root: &Path, usable: usize) -> Option<CpuShare> {
    let boot = std::fs::read_to_string(root.join("proc/sys/kernel/random/boot_id")).ok()?;
    let boot = boot.trim();
    if boot.is_empty() {
        return None;
    }
    let online = std::fs::read_to_string(root.join("sys/devices/system/cpu/online")).ok()?;
    let host_cpus = cpu_count(online.trim())?;
    let host = CpuGroup {
        id: digest(&[b"host", boot.as_bytes()]),
        millicpus: to_millicpus(host_cpus as u64 * 1000),
    };
    let binding = binding_cgroup(root)?;
    let pool_millicpus = [
        Some(u64::from(host.millicpus)),
        binding.quota,
        binding.cpuset.map(|cpus| cpus as u64 * 1000),
    ]
    .into_iter()
    .flatten()
    .min()?;
    let identity = inode(&binding.directory)?;
    let pool = CpuGroup {
        id: digest(&[b"pool", boot.as_bytes(), &identity]),
        millicpus: to_millicpus(pool_millicpus),
    };
    Some(CpuShare {
        millicpus: to_millicpus((usable.max(1) as u64 * 1000).min(pool_millicpus)),
        host,
        pool,
    })
}

fn to_millicpus(millicpus: u64) -> u32 {
    u32::try_from(millicpus.clamp(1, u64::from(MAX_MILLICPUS))).expect("clamped")
}

#[cfg(unix)]
fn inode(directory: &Path) -> Option<Vec<u8>> {
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(directory).ok()?;
    let mut identity = metadata.dev().to_le_bytes().to_vec();
    identity.extend(metadata.ino().to_le_bytes());
    Some(identity)
}

#[cfg(not(unix))]
fn inode(_directory: &Path) -> Option<Vec<u8>> {
    None
}

/// CPUs in a list such as `0-15,32,48-63`.
fn cpu_count(list: &str) -> Option<usize> {
    let mut count = 0usize;
    for range in list.split(',').filter(|range| !range.is_empty()) {
        count += match range.split_once('-') {
            Some((first, last)) => {
                let (first, last): (usize, usize) = (first.parse().ok()?, last.parse().ok()?);
                last.checked_sub(first)? + 1
            }
            None => {
                range.parse::<usize>().ok()?;
                1
            }
        };
    }
    (count > 0).then_some(count)
}

/// The cgroup whose CPU quota binds this process.
struct Binding {
    directory: PathBuf,
    /// Its quota, in thousandths of a CPU; none when no cgroup has one.
    quota: Option<u64>,
    /// The CPUs this process's own cgroup may run on (cgroup v2).
    cpuset: Option<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Hierarchy {
    V1,
    V2,
}

fn binding_cgroup(root: &Path) -> Option<Binding> {
    let membership = std::fs::read_to_string(root.join("proc/self/cgroup")).ok()?;
    let mounts = std::fs::read_to_string(root.join("proc/self/mountinfo")).ok()?;
    let groups: Vec<(Hierarchy, PathBuf)> = membership.lines().filter_map(cpu_group).collect();
    // Prefer the unified hierarchy when both are mounted.
    for wanted in [Hierarchy::V2, Hierarchy::V1] {
        for (kind, mount_root, mount_point) in mounts.lines().filter_map(cpu_mount) {
            if kind != wanted {
                continue;
            }
            for (_, group_path) in groups.iter().filter(|(version, _)| *version == kind) {
                // Both paths use the caller's cgroup namespace.
                let Ok(relative) = group_path.strip_prefix(&mount_root) else {
                    continue;
                };
                let Ok(mount_relative) = mount_point.strip_prefix("/") else {
                    continue;
                };
                let mount_dir = root.join(mount_relative);
                let own = mount_dir.join(relative);
                if !own.is_dir() {
                    continue;
                }
                let mut binding: Option<(PathBuf, u64)> = None;
                for ancestor in own.ancestors() {
                    if !ancestor.starts_with(&mount_dir) {
                        break;
                    }
                    if let Some(quota) = quota(kind, ancestor) {
                        // From the leaf up: a smaller quota binds, and on a
                        // tie the deeper one stays.
                        if binding.as_ref().is_none_or(|(_, bound)| quota < *bound) {
                            binding = Some((ancestor.to_path_buf(), quota));
                        }
                    }
                    if ancestor == mount_dir {
                        break;
                    }
                }
                let cpuset = (kind == Hierarchy::V2)
                    .then(|| std::fs::read_to_string(own.join("cpuset.cpus.effective")).ok())
                    .flatten()
                    .and_then(|list| cpu_count(list.trim()));
                return Some(match binding {
                    Some((directory, quota)) => Binding {
                        directory,
                        quota: Some(quota),
                        cpuset,
                    },
                    None => Binding {
                        directory: own,
                        quota: None,
                        cpuset,
                    },
                });
            }
        }
    }
    None
}

/// A cgroup's CPU quota in thousandths of a CPU; none when unlimited.
fn quota(kind: Hierarchy, directory: &Path) -> Option<u64> {
    let (quota, period) = match kind {
        Hierarchy::V2 => {
            let max = std::fs::read_to_string(directory.join("cpu.max")).ok()?;
            let mut fields = max.split_whitespace();
            let quota = fields.next()?;
            let period: u64 = fields.next().unwrap_or("100000").parse().ok()?;
            if quota == "max" {
                return None;
            }
            (quota.parse::<u64>().ok()?, period)
        }
        Hierarchy::V1 => {
            let read = |name: &str| {
                std::fs::read_to_string(directory.join(name))
                    .ok()?
                    .trim()
                    .parse::<i64>()
                    .ok()
            };
            let quota = read("cpu.cfs_quota_us")?;
            let period = read("cpu.cfs_period_us")?;
            if quota <= 0 || period <= 0 {
                return None;
            }
            (quota as u64, period as u64)
        }
    };
    if period == 0 {
        return None;
    }
    Some((quota.saturating_mul(1000) / period).max(1))
}

fn cpu_group(line: &str) -> Option<(Hierarchy, PathBuf)> {
    let mut fields = line.splitn(3, ':');
    let hierarchy = fields.next()?;
    let controllers = fields.next()?;
    let kind = if hierarchy == "0" && controllers.is_empty() {
        Hierarchy::V2
    } else if controllers.split(',').any(|controller| controller == "cpu") {
        Hierarchy::V1
    } else {
        return None;
    };
    Some((kind, absolute_path(fields.next()?)?))
}

fn cpu_mount(line: &str) -> Option<(Hierarchy, PathBuf, PathBuf)> {
    let (before, after) = line.split_once(" - ")?;
    let before: Vec<_> = before.split_whitespace().collect();
    let after: Vec<_> = after.split_whitespace().collect();
    let kind = match *after.first()? {
        "cgroup2" => Hierarchy::V2,
        "cgroup" if after.get(2)?.split(',').any(|value| value == "cpu") => Hierarchy::V1,
        _ => return None,
    };
    Some((
        kind,
        mount_path(before.get(3)?)?,
        mount_path(before.get(4)?)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct KernelFiles(tempfile::TempDir);

    impl KernelFiles {
        /// A host of 96 CPUs whose unified hierarchy is mounted at
        /// /sys/fs/cgroup, with this process in `group`.
        fn new(group: &str) -> Self {
            let files = Self(tempfile::tempdir().unwrap());
            files.write("proc/sys/kernel/random/boot_id", "boot-1\n");
            files.write("sys/devices/system/cpu/online", "0-95\n");
            files.write("proc/self/cgroup", &format!("0::{group}\n"));
            files.write(
                "proc/self/mountinfo",
                "29 23 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
            );
            std::fs::create_dir_all(files.0.path().join("sys/fs/cgroup").join(&group[1..]))
                .unwrap();
            files
        }

        fn write(&self, path: &str, value: &str) {
            let path = self.0.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, value).unwrap();
        }

        fn detect(&self, usable: usize) -> Option<CpuShare> {
            detect_at(self.0.path(), usable)
        }
    }

    #[test]
    fn a_container_quota_is_a_pool_its_processes_share() {
        // As in this Devbox: every process sees its cgroup as / and the
        // container's 15-CPU quota there.
        let files = KernelFiles::new("/");
        files.write("sys/fs/cgroup/cpu.max", "1500000 100000\n");
        files.write("sys/fs/cgroup/cpuset.cpus.effective", "0-95\n");
        let share = files.detect(16).unwrap();
        assert_eq!(share.millicpus, 15_000);
        assert_eq!(share.pool.millicpus, 15_000);
        assert_eq!(share.host.millicpus, 96_000);
        // Another process of the container, pinned to fewer CPUs.
        let other = files.detect(8).unwrap();
        assert_eq!(other.millicpus, 8_000);
        assert_eq!((other.host, other.pool), (share.host, share.pool));
        // Another kernel: another host and pool.
        files.write("proc/sys/kernel/random/boot_id", "boot-2\n");
        let elsewhere = files.detect(16).unwrap();
        assert_ne!(elsewhere.host.id, share.host.id);
        assert_ne!(elsewhere.pool.id, share.pool.id);
    }

    #[test]
    fn the_smallest_quota_up_the_hierarchy_binds() {
        let files = KernelFiles::new("/pods/a/worker");
        files.write("sys/fs/cgroup/cpu.max", "max 100000\n");
        files.write("sys/fs/cgroup/pods/cpu.max", "3200000 100000\n");
        files.write("sys/fs/cgroup/pods/a/cpu.max", "400000 100000\n");
        files.write("sys/fs/cgroup/pods/a/worker/cpu.max", "800000 100000\n");
        files.write(
            "sys/fs/cgroup/pods/a/worker/cpuset.cpus.effective",
            "0-15\n",
        );
        let worker = files.detect(64).unwrap();
        assert_eq!(worker.pool.millicpus, 4_000);
        assert_eq!(worker.millicpus, 4_000);
        // A sibling under the same binding cgroup shares its pool.
        let sibling = KernelFiles::new("/pods/a/sidecar");
        for (path, value) in [
            ("sys/fs/cgroup/cpu.max", "max 100000\n"),
            ("sys/fs/cgroup/pods/cpu.max", "3200000 100000\n"),
            ("sys/fs/cgroup/pods/a/cpu.max", "400000 100000\n"),
        ] {
            sibling.write(path, value);
        }
        // Different temporary trees have different inodes: within one tree,
        // the worker's pool is the directory of pods/a.
        let a = std::fs::metadata(files.0.path().join("sys/fs/cgroup/pods/a")).unwrap();
        let identity = {
            use std::os::unix::fs::MetadataExt;
            let mut identity = a.dev().to_le_bytes().to_vec();
            identity.extend(a.ino().to_le_bytes());
            identity
        };
        assert_eq!(worker.pool.id, digest(&[b"pool", b"boot-1", &identity]));
        assert_eq!(sibling.detect(64).unwrap().pool.millicpus, 4_000);
    }

    #[test]
    fn without_a_quota_the_own_cgroup_and_its_cpus_are_the_pool() {
        let files = KernelFiles::new("/pods/b");
        files.write("sys/fs/cgroup/cpu.max", "max 100000\n");
        files.write("sys/fs/cgroup/pods/b/cpu.max", "max 100000\n");
        files.write("sys/fs/cgroup/pods/b/cpuset.cpus.effective", "0-7,64-71\n");
        let share = files.detect(32).unwrap();
        assert_eq!(share.pool.millicpus, 16_000);
        assert_eq!(share.millicpus, 16_000);
        // No cpuset either: the host's CPUs.
        let open = KernelFiles::new("/pods/c");
        assert_eq!(open.detect(4).unwrap().pool.millicpus, 96_000);
        assert_eq!(open.detect(4).unwrap().millicpus, 4_000);
    }

    #[test]
    fn v1_follows_the_cpu_controller() {
        let files = KernelFiles::new("/");
        files.write(
            "proc/self/cgroup",
            "4:cpu,cpuacct:/jobs/query\n3:memory:/jobs\n",
        );
        files.write(
            "proc/self/mountinfo",
            "30 23 0:27 / /sys/fs/cgroup/cpu,cpuacct rw - cgroup cgroup rw,cpu,cpuacct\n",
        );
        files.write(
            "sys/fs/cgroup/cpu,cpuacct/jobs/cpu.cfs_quota_us",
            "200000\n",
        );
        files.write(
            "sys/fs/cgroup/cpu,cpuacct/jobs/cpu.cfs_period_us",
            "100000\n",
        );
        files.write(
            "sys/fs/cgroup/cpu,cpuacct/jobs/query/cpu.cfs_quota_us",
            "-1\n",
        );
        files.write(
            "sys/fs/cgroup/cpu,cpuacct/jobs/query/cpu.cfs_period_us",
            "100000\n",
        );
        let share = files.detect(8).unwrap();
        assert_eq!(share.pool.millicpus, 2_000);
        assert_eq!(share.millicpus, 2_000);
    }

    #[test]
    fn nothing_is_reported_without_a_kernel_or_a_cgroup() {
        let files = KernelFiles::new("/");
        files.write("sys/fs/cgroup/cpu.max", "1500000 100000\n");
        assert!(files.detect(4).is_some());
        std::fs::remove_file(files.0.path().join("proc/sys/kernel/random/boot_id")).unwrap();
        assert_eq!(files.detect(4), None);
        let unmounted = KernelFiles::new("/");
        unmounted.write("proc/self/mountinfo", "");
        assert_eq!(unmounted.detect(4), None);
    }

    #[test]
    fn reports_round_trip_and_malformed_ones_are_none() {
        let share = CpuShare {
            millicpus: 15_000,
            host: CpuGroup {
                id: 0x0123_4567_89ab_cdef,
                millicpus: 96_000,
            },
            pool: CpuGroup {
                id: 42,
                millicpus: 15_000,
            },
        };
        let text = share.to_string();
        assert_eq!(
            text,
            "millicpus=15000;host=0123456789abcdef/96000;pool=000000000000002a/15000"
        );
        assert_eq!(CpuShare::parse(&text), Some(share));
        for malformed in [
            "",
            "millicpus=0;host=0123456789abcdef/96000;pool=000000000000002a/15000",
            "millicpus=16000;host=0123456789abcdef/96000;pool=000000000000002a/15000",
            "millicpus=15000;host=0123456789abcdef/9600;pool=000000000000002a/15000",
            "millicpus=15000;host=0123456789abcdef;pool=000000000000002a/15000",
            "millicpus=15000;host=0123456789abcdeg/96000;pool=000000000000002a/15000",
            "millicpus=15000;host=123/96000;pool=000000000000002a/15000",
            "millicpus=15000;pool=000000000000002a/15000;host=0123456789abcdef/96000",
            "millicpus=15000;host=0123456789abcdef/96000;pool=000000000000002a/15000;x=1",
            "millicpus=99999999;host=0123456789abcdef/99999999;pool=000000000000002a/99999999",
            "millicpus=NaN;host=0123456789abcdef/96000;pool=000000000000002a/15000",
        ] {
            assert_eq!(CpuShare::parse(malformed), None, "{malformed}");
        }
        assert_eq!(cpu_count("0-15,32,48-63"), Some(33));
        assert_eq!(cpu_count(""), None);
        assert_eq!(cpu_count("7-3"), None);
    }
}
