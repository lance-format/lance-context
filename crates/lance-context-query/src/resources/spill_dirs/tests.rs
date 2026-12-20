//! Spill directories: private, locked while their process may spill, and
//! removed once nobody holds them.

use std::collections::HashMap;
use std::fs::{self, File, TryLockError};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::*;
use crate::resources::runtime_env_with_spill;

/// The spill directories in `root`, sorted.
fn spill_dirs_in(root: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = fs::read_dir(root)
        .unwrap()
        .flatten()
        .filter(|entry| entry.file_name().to_str().is_some_and(is_spill_name))
        .map(|entry| entry.path())
        .collect();
    found.sort();
    found
}

/// A spill directory that no process holds, as a killed process leaves it:
/// `files` of the given sizes in a `datafusion-x` directory inside.
fn stopped(root: &Path, pid: u32, files: &[(&str, usize)]) -> PathBuf {
    let path = root.join(format!("{SPILL_DIR_PREFIX}{pid}-{}", token()));
    make_dir(&path).unwrap();
    let inner = path.join("datafusion-x");
    fs::create_dir(&inner).unwrap();
    for (name, size) in files {
        fs::write(inner.join(name), vec![7u8; *size]).unwrap();
    }
    path
}

/// Whether a lock on `path` through a new open file is refused: `flock`
/// conflicts between open files even within one process.
fn locked_elsewhere(path: &Path) -> bool {
    matches!(
        File::open(path).unwrap().try_lock(),
        Err(TryLockError::WouldBlock)
    )
}

fn config(roots: &[&Path]) -> ResourceConfig {
    ResourceConfig {
        memory_limit: 1 << 20,
        spill_dirs: roots.iter().map(|root| root.to_path_buf()).collect(),
        spill_limit: 1 << 20,
    }
}

#[test]
fn each_process_directory_is_private_and_locked_while_it_lives() {
    let root = tempfile::tempdir().unwrap();
    let directories = SpillDirectories::create(&[root.path().to_path_buf()]).unwrap();
    let [path]: [PathBuf; 1] = directories.paths().try_into().unwrap();
    let name = path.file_name().unwrap().to_str().unwrap().to_string();
    assert!(is_spill_name(&name), "{name}");
    let pid = name[SPILL_DIR_PREFIX.len()..].split('-').next().unwrap();
    assert_eq!(pid, std::process::id().to_string());
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o700
    );
    assert!(locked_elsewhere(&path));
    // With no disk manager using it, dropping the handle removes it.
    drop(directories);
    assert!(!path.exists());
    assert!(spill_dirs_in(root.path()).is_empty());
}

#[test]
fn the_sweep_removes_the_directories_of_stopped_processes() {
    let root = tempfile::tempdir().unwrap();
    let ours = SpillDirectories::create(&[root.path().to_path_buf()]).unwrap();
    let dead = stopped(root.path(), 4242, &[(".tmpA", 1000), (".tmpB", 24)]);
    let report = ours.sweeper().sweep();
    assert_eq!(
        (
            report.removed_directories,
            report.removed_files,
            report.removed_bytes,
            report.live_directories,
            report.errors
        ),
        (1, 2, 1024, 1, 0),
        "{report:?}"
    );
    assert!(!dead.exists());
    assert_eq!(spill_dirs_in(root.path()), ours.paths());
}

#[test]
fn the_sweep_keeps_directories_of_live_processes() {
    let root = tempfile::tempdir().unwrap();
    let roots = [root.path().to_path_buf()];
    let ours = SpillDirectories::create(&roots).unwrap();
    // Another handle of this process ...
    let sibling = SpillDirectories::create(&roots).unwrap();
    let [sibling_path]: [PathBuf; 1] = sibling.paths().try_into().unwrap();
    fs::write(sibling_path.join(".tmp-live"), b"live").unwrap();
    // ... and a directory only a lock keeps.
    let held = stopped(root.path(), 77, &[(".tmpC", 5)]);
    let lock = File::open(&held).unwrap();
    lock.try_lock().unwrap();
    let report = ours.sweeper().sweep();
    assert_eq!(
        (
            report.removed_directories,
            report.live_directories,
            report.errors
        ),
        (0, 3, 0),
        "{report:?}"
    );
    assert_eq!(fs::read(sibling_path.join(".tmp-live")).unwrap(), b"live");
    assert!(held.join("datafusion-x/.tmpC").exists());
    // Released, it goes at the next sweep.
    drop(lock);
    let report = ours.sweeper().sweep();
    assert_eq!(
        (report.removed_directories, report.live_directories),
        (1, 2),
        "{report:?}"
    );
    assert!(!held.exists());
    assert!(sibling_path.join(".tmp-live").exists());
}

#[test]
fn the_sweep_touches_nothing_outside_its_naming_pattern() {
    let root = tempfile::tempdir().unwrap();
    let ours = SpillDirectories::create(&[root.path().to_path_buf()]).unwrap();
    let kept = |name: &str| {
        let path = root.path().join(name);
        fs::create_dir(&path).unwrap();
        fs::write(path.join("f"), b"keep").unwrap();
        path
    };
    let mut directories = vec![kept("datafusion-legacy"), kept(".tmpX")];
    for near_miss in [
        "lance-sql-spill-1-0123456789ABCDEF",
        "lance-sql-spill-1-0123456789abcde",
        "lance-sql-spill-1-0123456789abcdef0",
        "lance-sql-spill--0123456789abcdef",
        "lance-sql-spill-12345678901-0123456789abcdef",
        "lance-sql-spill-1-0123456789abcdef.old",
        "lance-sql-spill-1",
    ] {
        directories.push(kept(near_miss));
    }
    // A file with a spill directory's name, and a symbolic link with one to
    // a directory elsewhere.
    let file = root.path().join(format!("{SPILL_DIR_PREFIX}5-{}", token()));
    fs::write(&file, b"file").unwrap();
    let outside = tempfile::tempdir().unwrap();
    fs::write(outside.path().join("target"), b"outside").unwrap();
    let link = root.path().join(format!("{SPILL_DIR_PREFIX}6-{}", token()));
    symlink(outside.path(), &link).unwrap();

    let report = ours.sweeper().sweep();
    assert_eq!(
        (
            report.removed_directories,
            report.errors,
            report.legacy_directories
        ),
        (0, 0, 1),
        "{report:?}"
    );
    for directory in &directories {
        assert_eq!(
            fs::read(directory.join("f")).unwrap(),
            b"keep",
            "{directory:?}"
        );
    }
    assert_eq!(fs::read(&file).unwrap(), b"file");
    assert!(fs::symlink_metadata(&link)
        .unwrap()
        .file_type()
        .is_symlink());
    assert_eq!(fs::read(outside.path().join("target")).unwrap(), b"outside");
}

#[test]
fn a_directory_swept_while_being_created_is_never_handed_out() {
    let root = tempfile::tempdir().unwrap();
    let ours = SpillDirectories::create(&[root.path().to_path_buf()]).unwrap();
    let path = root.path().join(format!(
        "{SPILL_DIR_PREFIX}{}-{}",
        std::process::id(),
        token()
    ));
    make_dir(&path).unwrap();
    // A sweep between its creation and its lock removes it ...
    assert_eq!(ours.sweeper().sweep().removed_directories, 1);
    // ... and its creator does not use it but tries another name.
    assert!(matches!(lock_and_verify(&path), Ok(Locked::Retry)));
    let other = SpillDirectories::create(&[root.path().to_path_buf()]).unwrap();
    assert_eq!(spill_dirs_in(root.path()).len(), 2);
    drop(other);
}

#[test]
fn concurrent_creation_and_sweeps_never_remove_a_live_directory() {
    let root = tempfile::tempdir().unwrap();
    let roots = vec![root.path().to_path_buf()];
    let ours = SpillDirectories::create(&roots).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let sweeping = {
        let sweeper = ours.sweeper();
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            let mut errors = Vec::new();
            while !stop.load(Ordering::Relaxed) {
                errors.extend(sweeper.sweep().first_errors);
            }
            errors
        })
    };
    let creators: Vec<_> = (0..8)
        .map(|_| {
            let roots = roots.clone();
            std::thread::spawn(move || {
                let held: Vec<SpillDirectories> = (0..20)
                    .map(|_| {
                        let directories = SpillDirectories::create(&roots).unwrap();
                        fs::write(directories.paths()[0].join(".tmp-live"), b"x").unwrap();
                        directories
                    })
                    .collect();
                held
            })
        })
        .collect();
    let held: Vec<SpillDirectories> = creators
        .into_iter()
        .flat_map(|creator| creator.join().unwrap())
        .collect();
    stop.store(true, Ordering::Relaxed);
    assert_eq!(sweeping.join().unwrap(), Vec::<String>::new());
    for directories in &held {
        assert!(directories.paths()[0].join(".tmp-live").exists());
    }
    assert_eq!(spill_dirs_in(root.path()).len(), 1 + held.len());
}

#[test]
fn a_directory_in_use_keeps_its_lock_after_the_handle_drops() {
    let root = tempfile::tempdir().unwrap();
    let config = config(&[root.path()]);
    let directories = SpillDirectories::create(&config.spill_dirs).unwrap();
    let [path]: [PathBuf; 1] = directories.paths().try_into().unwrap();
    let runtime = runtime_env_with_spill(&config, Some(&directories)).unwrap();
    let file = runtime.disk_manager.create_tmp_file("test").unwrap();
    assert!(file.path().starts_with(&path), "{:?}", file.path());
    // The runtime can still spill here: the lock outlives the handle.
    drop(directories);
    assert!(locked_elsewhere(&path));
    let other = SpillDirectories::create(&config.spill_dirs).unwrap();
    let report = other.sweeper().sweep();
    assert_eq!(
        (report.removed_directories, report.live_directories),
        (0, 2),
        "{report:?}"
    );
    assert!(file.path().exists());
    drop((file, runtime));
    // The directory goes with the test's root, so its inode may be reused:
    // forget it here as the process's exit would.
    owned_ids().remove(&identity(&fs::metadata(&path).unwrap()));
}

#[test]
fn dropping_the_handle_after_the_disk_manager_removes_the_directory() {
    let root = tempfile::tempdir().unwrap();
    let config = config(&[root.path()]);
    let directories = SpillDirectories::create(&config.spill_dirs).unwrap();
    let [path]: [PathBuf; 1] = directories.paths().try_into().unwrap();
    let runtime = runtime_env_with_spill(&config, Some(&directories)).unwrap();
    let file = runtime.disk_manager.create_tmp_file("test").unwrap();
    drop((file, runtime));
    drop(directories);
    assert!(!path.exists());
    assert!(spill_dirs_in(root.path()).is_empty());
}

#[test]
fn sweep_errors_are_reported_and_retried() {
    let root = tempfile::tempdir().unwrap();
    let ours = SpillDirectories::create(&[root.path().to_path_buf()]).unwrap();
    let dead = stopped(root.path(), 9, &[(".tmpD", 10)]);
    let inner = dead.join("datafusion-x");
    fs::set_permissions(&inner, fs::Permissions::from_mode(0o500)).unwrap();
    if fs::write(inner.join("probe"), b"").is_ok() {
        // Permissions do not stop this user (root): nothing to show.
        fs::set_permissions(&inner, fs::Permissions::from_mode(0o700)).unwrap();
        return;
    }
    let report = ours.sweeper().sweep();
    assert_eq!(
        (
            report.removed_directories,
            report.errors,
            report.first_errors.len()
        ),
        (0, 1, 1),
        "{report:?}"
    );
    assert!(dead.exists());
    fs::set_permissions(&inner, fs::Permissions::from_mode(0o700)).unwrap();
    let report = ours.sweeper().sweep();
    assert_eq!(
        (report.removed_directories, report.errors),
        (1, 0),
        "{report:?}"
    );
    assert!(!dead.exists());
}

#[test]
fn the_disk_manager_spills_into_the_process_directories() {
    let (first, second) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let config = config(&[first.path(), second.path()]);
    let os_temp = tempfile::tempdir().unwrap();
    let directories = SpillDirectories::for_config_in(&config, os_temp.path())
        .unwrap()
        .unwrap();
    let runtime = runtime_env_with_spill(&config, Some(&directories)).unwrap();
    let paths = runtime.disk_manager.temp_dir_paths();
    assert_eq!(paths.len(), 2);
    for own in directories.paths() {
        assert_eq!(
            paths.iter().filter(|path| path.starts_with(&own)).count(),
            1,
            "{paths:?} {own:?}"
        );
    }
    assert!(spill_dirs_in(os_temp.path()).is_empty());
    drop(runtime);
    drop(directories);

    // Spilling disabled: nothing is created.
    let never = first.path().join("never");
    let disabled = ResourceConfig {
        spill_dirs: vec![never.clone()],
        spill_limit: 0,
        ..config.clone()
    };
    assert!(SpillDirectories::for_config_in(&disabled, os_temp.path())
        .unwrap()
        .is_none());
    assert!(!never.exists());

    // No roots: one directory in the OS temporary directory.
    let default = ResourceConfig {
        spill_dirs: Vec::new(),
        ..config.clone()
    };
    let directories = SpillDirectories::for_config_in(&default, os_temp.path())
        .unwrap()
        .unwrap();
    assert_eq!(spill_dirs_in(os_temp.path()), directories.paths());
    drop(directories);

    // An OS temporary directory that cannot be used: none, and DataFusion
    // spills as before.
    let file = os_temp.path().join("file");
    fs::write(&file, b"").unwrap();
    assert!(SpillDirectories::for_config_in(&default, &file.join("tmp"))
        .unwrap()
        .is_none());

    // A configured root that cannot be created fails.
    let unusable = ResourceConfig {
        spill_dirs: vec![file.join("spill")],
        ..config.clone()
    };
    let error = SpillDirectories::for_config_in(&unusable, os_temp.path()).unwrap_err();
    assert!(
        error.message.starts_with("SQL_SPILL_DIR: "),
        "{}",
        error.message
    );
}

#[cfg(feature = "metrics")]
#[test]
fn sweeps_report_metrics() {
    use metrics_util::debugging::{DebugValue, DebuggingRecorder};

    let root = tempfile::tempdir().unwrap();
    let ours = SpillDirectories::create(&[root.path().to_path_buf()]).unwrap();
    stopped(root.path(), 11, &[(".tmpE", 100)]);
    stopped(root.path(), 12, &[(".tmpF", 28)]);
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    let report = metrics::with_local_recorder(&recorder, || {
        let report = ours.sweeper().sweep();
        report.record();
        report
    });
    assert_eq!(
        (report.removed_directories, report.removed_bytes),
        (2, 128),
        "{report:?}"
    );
    let counters: HashMap<String, DebugValue> = snapshotter
        .snapshot()
        .into_vec()
        .into_iter()
        .map(|(key, _, _, value)| (key.key().name().to_string(), value))
        .collect();
    let counter = |name: &str| counters.get(name);
    assert_eq!(
        counter(crate::telemetry::SPILL_SWEPT_DIRECTORIES),
        Some(&DebugValue::Counter(2))
    );
    assert_eq!(
        counter(crate::telemetry::SPILL_SWEPT_BYTES),
        Some(&DebugValue::Counter(128))
    );
    assert_eq!(
        counter(crate::telemetry::SPILL_SWEEP_ERRORS),
        Some(&DebugValue::Counter(0))
    );
}
