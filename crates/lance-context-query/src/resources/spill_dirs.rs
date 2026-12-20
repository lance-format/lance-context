//! Spill directories that a killed process does not leak.
//!
//! Each process spills into a directory of its own under each spill root,
//! `lance-sql-spill-<pid>-<token>`: created with mode 0700, and locked
//! (`flock` on the directory itself) for as long as the process may write
//! there. The kernel releases the lock when the process ends, however it
//! ends, so a directory of this name that nobody holds belongs to a process
//! that stopped. A [`SpillSweeper`] removes such directories: when the
//! server starts and then every [`SPILL_SWEEP_INTERVAL`]. It touches only
//! directories of exactly this name, owned by this process's user, that are
//! not symbolic links and whose lock it takes itself; it removes them while
//! it holds that lock, so a directory a live process holds is never removed.
//!
//! The process id in the name is for people reading a listing; liveness
//! never depends on it.

use std::collections::BTreeSet;
use std::fmt;
use std::fs::{self, File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex, PoisonError, Weak};
use std::time::Duration;

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt};

use datafusion::execution::disk_manager::DiskManager;

use super::ResourceConfig;
use crate::error::QueryError;

#[cfg(all(test, unix))]
mod tests;

/// The start of every spill directory's name.
pub const SPILL_DIR_PREFIX: &str = "lance-sql-spill-";
/// How often a server sweeps its spill roots after the sweep at startup.
pub const SPILL_SWEEP_INTERVAL: Duration = Duration::from_secs(300);
/// Names a process tries before it gives up creating its directory in a
/// root (a sweep can remove a directory between its creation and its lock).
const CREATE_ATTEMPTS: usize = 8;
/// Errors a sweep report keeps the messages of.
const FIRST_ERRORS: usize = 16;
/// Entries a sweep counts in one stopped process's directory; it removes
/// the directory whatever it holds.
const MEASURE_LIMIT: u64 = 100_000;

/// The (device, inode) of every spill directory this process created and
/// still holds, which its own sweeps skip whatever the lock says.
static OWNED: Mutex<BTreeSet<(u64, u64)>> = Mutex::new(BTreeSet::new());

fn owned_ids() -> std::sync::MutexGuard<'static, BTreeSet<(u64, u64)>> {
    OWNED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether `name` is a spill directory's: [`SPILL_DIR_PREFIX`], a process
/// id of 1 to 10 digits, a dash and 16 lowercase hexadecimal digits.
pub(crate) fn is_spill_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix(SPILL_DIR_PREFIX) else {
        return false;
    };
    let Some((pid, token)) = rest.split_once('-') else {
        return false;
    };
    (1..=10).contains(&pid.len())
        && pid.bytes().all(|byte| byte.is_ascii_digit())
        && token.len() == 16
        && token
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// One directory this process created and locked.
#[derive(Debug)]
struct Owned {
    path: PathBuf,
    /// The directory, open and locked; taken when the handle drops.
    lock: Option<File>,
    id: (u64, u64),
}

/// This process's spill directories, one per spill root, locked while the
/// process may spill into them.
///
/// Dropping the handle removes the directories and releases their locks
/// when no disk manager given to [`SpillDirectories::track`] is alive any
/// more. While one is, DataFusion may still write there, so the locks are
/// kept until the process exits instead; the next sweep then removes what
/// remains.
pub struct SpillDirectories {
    owned: Vec<Owned>,
    disks: Mutex<Vec<Weak<DiskManager>>>,
    sweeper: SpillSweeper,
    /// Ends the background sweep when dropped.
    stop: Mutex<Option<mpsc::Sender<()>>>,
}

impl fmt::Debug for SpillDirectories {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpillDirectories")
            .field("paths", &self.paths())
            .finish_non_exhaustive()
    }
}

/// Why creating a spill directory failed.
#[derive(Debug)]
pub(crate) enum CreateError {
    /// The root or the directory could not be created or opened.
    Io(io::Error),
    /// The file system does not lock directories (for example NFS).
    Lock(io::Error),
    /// Every name tried was removed or taken before it could be locked.
    Raced(PathBuf),
}

impl fmt::Display for CreateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::Lock(error) => write!(f, "cannot lock a spill directory: {error}"),
            Self::Raced(root) => write!(
                f,
                "cannot keep a spill directory in {}: each was removed before it was locked",
                root.display()
            ),
        }
    }
}

/// What locking a directory just created found.
pub(crate) enum Locked {
    Held(File, (u64, u64)),
    /// Removed, replaced or locked by another process meanwhile: try
    /// another name.
    Retry,
}

impl SpillDirectories {
    /// The spill directories of a node with `config`: none when spilling is
    /// disabled. Without configured roots, one in the OS temporary
    /// directory; when that cannot be made, none, and DataFusion spills into
    /// a directory of its own there as before. A configured root that cannot
    /// be created fails; one whose file system does not lock directories is
    /// used as before, without crash cleanup, with a warning.
    pub fn for_config(config: &ResourceConfig) -> Result<Option<Self>, QueryError> {
        Self::for_config_in(config, &std::env::temp_dir())
    }

    pub(crate) fn for_config_in(
        config: &ResourceConfig,
        os_temp: &Path,
    ) -> Result<Option<Self>, QueryError> {
        if config.spill_limit == 0 {
            return Ok(None);
        }
        if config.spill_dirs.is_empty() {
            return match Self::create(&[os_temp.to_path_buf()]) {
                Ok(directories) => Ok(Some(directories)),
                Err(error) => {
                    tracing::warn!(
                        root = %os_temp.display(),
                        %error,
                        "cannot create a locked spill directory in the OS temporary \
                         directory; a process killed while spilling leaves its files there"
                    );
                    Ok(None)
                }
            };
        }
        match Self::create(&config.spill_dirs) {
            Ok(directories) => Ok(Some(directories)),
            Err(CreateError::Lock(error)) => {
                tracing::warn!(
                    roots = ?config.spill_dirs,
                    %error,
                    "SQL_SPILL_DIR cannot lock directories (use a local file system); spilling \
                     into it without crash cleanup"
                );
                Ok(None)
            }
            Err(error) => Err(QueryError::invalid_request(format!(
                "SQL_SPILL_DIR: {error}"
            ))),
        }
    }

    /// Create and lock a directory of this process in each of `roots`,
    /// creating a root that does not exist.
    pub(crate) fn create(roots: &[PathBuf]) -> Result<Self, CreateError> {
        let mut directories = Self {
            owned: Vec::with_capacity(roots.len()),
            disks: Mutex::new(Vec::new()),
            sweeper: SpillSweeper {
                roots: roots.to_vec(),
                uid: 0,
            },
            stop: Mutex::new(None),
        };
        for root in roots {
            fs::create_dir_all(root).map_err(CreateError::Io)?;
            directories.owned.push(create_in(root)?);
        }
        // Sweeps remove only directories of the user this process creates
        // its own as.
        if let Some(first) = directories.owned.first() {
            let metadata = fs::symlink_metadata(&first.path).map_err(CreateError::Io)?;
            directories.sweeper.uid = owner(&metadata);
        }
        Ok(directories)
    }

    /// The directories, one per root, in the roots' order.
    pub fn paths(&self) -> Vec<PathBuf> {
        self.owned.iter().map(|owned| owned.path.clone()).collect()
    }

    /// A sweeper of the same roots.
    pub fn sweeper(&self) -> SpillSweeper {
        self.sweeper.clone()
    }

    /// Sweep the roots now and then every `interval`, on a thread of its own,
    /// until this handle drops. Sweeps never fail: they log and count what
    /// they could not remove, and try again at the next sweep.
    pub fn sweep_in_background(&self, interval: Duration) -> io::Result<()> {
        let (sender, receiver) = mpsc::channel::<()>();
        let sweeper = self.sweeper();
        std::thread::Builder::new()
            .name("lance-sql-spill-sweep".into())
            .spawn(move || loop {
                sweeper.sweep().record();
                if !matches!(
                    receiver.recv_timeout(interval),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    break;
                }
            })?;
        *self.stop.lock().unwrap_or_else(PoisonError::into_inner) = Some(sender);
        Ok(())
    }

    /// Keep the directories locked while `disk` lives (see the type's docs).
    pub(crate) fn track(&self, disk: &Arc<DiskManager>) {
        self.disks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Arc::downgrade(disk));
    }
}

impl Drop for SpillDirectories {
    fn drop(&mut self) {
        self.stop
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let in_use = self
            .disks
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .any(|disk| disk.strong_count() > 0);
        for owned in &mut self.owned {
            let Some(lock) = owned.lock.take() else {
                continue;
            };
            if in_use {
                // DataFusion may still spill here: never release the lock
                // while it can. The kernel releases it when the process ends.
                std::mem::forget(lock);
                continue;
            }
            if let Err(error) = fs::remove_dir_all(&owned.path) {
                if error.kind() != io::ErrorKind::NotFound {
                    tracing::warn!(
                        path = %owned.path.display(),
                        %error,
                        "cannot remove this process's spill directory; the next sweep will"
                    );
                }
            }
            owned_ids().remove(&owned.id);
            drop(lock);
        }
    }
}

/// A new random part of a directory name: 16 lowercase hexadecimal digits.
fn token() -> String {
    let mut text = uuid::Uuid::new_v4().simple().to_string();
    text.truncate(16);
    text
}

/// Create this process's directory in `root`.
fn create_in(root: &Path) -> Result<Owned, CreateError> {
    for _ in 0..CREATE_ATTEMPTS {
        let path = root.join(format!(
            "{SPILL_DIR_PREFIX}{}-{}",
            std::process::id(),
            token()
        ));
        match make_dir(&path) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(CreateError::Io(error)),
        }
        match lock_and_verify(&path) {
            Ok(Locked::Held(lock, id)) => {
                owned_ids().insert(id);
                return Ok(Owned {
                    path,
                    lock: Some(lock),
                    id,
                });
            }
            Ok(Locked::Retry) => continue,
            Err(error) => {
                // Not usable: leave nothing behind.
                let _ = fs::remove_dir(&path);
                return Err(error);
            }
        }
    }
    Err(CreateError::Raced(root.to_path_buf()))
}

/// Create the directory `path` (not its parents), private to this user.
pub(crate) fn make_dir(path: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    builder.mode(0o700);
    builder.create(path)
}

/// Lock the directory `path` just created, checking that the directory
/// locked is still the one at `path`.
pub(crate) fn lock_and_verify(path: &Path) -> Result<Locked, CreateError> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Locked::Retry),
        Err(error) => return Err(CreateError::Io(error)),
    };
    match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => return Ok(Locked::Retry),
        Err(TryLockError::Error(error)) => return Err(CreateError::Lock(error)),
    }
    let held = file.metadata().map_err(CreateError::Io)?;
    let listed = match fs::symlink_metadata(path) {
        Ok(listed) => listed,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Locked::Retry),
        Err(error) => return Err(CreateError::Io(error)),
    };
    let id = identity(&held);
    if !listed.file_type().is_dir() || identity(&listed) != id {
        return Ok(Locked::Retry);
    }
    Ok(Locked::Held(file, id))
}

#[cfg(unix)]
fn identity(metadata: &fs::Metadata) -> (u64, u64) {
    (metadata.dev(), metadata.ino())
}

#[cfg(not(unix))]
fn identity(_metadata: &fs::Metadata) -> (u64, u64) {
    (0, 0)
}

#[cfg(unix)]
fn owner(metadata: &fs::Metadata) -> u32 {
    metadata.uid()
}

#[cfg(not(unix))]
fn owner(_metadata: &fs::Metadata) -> u32 {
    0
}

/// Removes the spill directories that stopped processes left in a set of
/// roots.
#[derive(Debug, Clone)]
pub struct SpillSweeper {
    roots: Vec<PathBuf>,
    uid: u32,
}

/// What one sweep did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpillSweep {
    /// Stopped processes' directories removed.
    pub removed_directories: u64,
    /// Files in them (counting stops at a bound per directory).
    pub removed_files: u64,
    /// Bytes of those files.
    pub removed_bytes: u64,
    /// Directories a live process holds, this one's included.
    pub live_directories: u64,
    /// Entries the sweep leaves alone: other names, symbolic links, other
    /// users' directories, a directory replaced while it was checked.
    pub skipped_entries: u64,
    /// `datafusion-*` directories, which servers before spill directories
    /// created in the roots and nothing removes.
    pub legacy_directories: u64,
    /// Roots or directories the sweep could not list, lock or remove.
    pub errors: u64,
    /// The first errors' messages.
    pub first_errors: Vec<String>,
}

impl SpillSweep {
    fn error(&mut self, message: String) {
        self.errors += 1;
        if self.first_errors.len() < FIRST_ERRORS {
            self.first_errors.push(message);
        }
    }

    /// Log what the sweep did when it removed something or failed, and
    /// count it in the node's metrics.
    pub fn record(&self) {
        crate::telemetry::spill_swept(self);
        for message in &self.first_errors {
            tracing::warn!(error = %message, "spill directory sweep");
        }
        if self.removed_directories > 0 || self.errors > 0 {
            tracing::info!(
                removed_directories = self.removed_directories,
                removed_files = self.removed_files,
                removed_bytes = self.removed_bytes,
                live_directories = self.live_directories,
                legacy_directories = self.legacy_directories,
                errors = self.errors,
                "swept the spill directories of stopped processes"
            );
        }
    }
}

impl SpillSweeper {
    /// Remove every directory a stopped process left in the roots.
    pub fn sweep(&self) -> SpillSweep {
        let mut report = SpillSweep::default();
        for root in &self.roots {
            self.sweep_root(root, &mut report);
        }
        report
    }

    fn sweep_root(&self, root: &Path, report: &mut SpillSweep) {
        let entries = match fs::read_dir(root) {
            Ok(entries) => entries,
            Err(error) => {
                report.error(format!("cannot list {}: {error}", root.display()));
                return;
            }
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    report.error(format!("cannot list {}: {error}", root.display()));
                    continue;
                }
            };
            let name = entry.file_name();
            let Some(name) = name.to_str().filter(|name| is_spill_name(name)) else {
                let legacy = name
                    .to_str()
                    .is_some_and(|name| name.starts_with("datafusion-"))
                    && entry.file_type().is_ok_and(|kind| kind.is_dir());
                if legacy {
                    report.legacy_directories += 1;
                } else {
                    report.skipped_entries += 1;
                }
                continue;
            };
            self.sweep_directory(&root.join(name), report);
        }
    }

    fn sweep_directory(&self, path: &Path, report: &mut SpillSweep) {
        let listed = match fs::symlink_metadata(path) {
            Ok(listed) => listed,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return,
            Err(error) => {
                report.error(format!("cannot inspect {}: {error}", path.display()));
                return;
            }
        };
        if !listed.file_type().is_dir() || owner(&listed) != self.uid {
            report.skipped_entries += 1;
            return;
        }
        let id = identity(&listed);
        if owned_ids().contains(&id) {
            report.live_directories += 1;
            return;
        }
        let file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return,
            Err(error) => {
                report.error(format!("cannot open {}: {error}", path.display()));
                return;
            }
        };
        match file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                report.live_directories += 1;
                return;
            }
            Err(TryLockError::Error(error)) => {
                report.error(format!("cannot lock {}: {error}", path.display()));
                return;
            }
        }
        match file.metadata() {
            Ok(held) if identity(&held) == id => {}
            Ok(_) => {
                // Replaced between the listing and the lock: not what was
                // checked, so leave it to the next sweep.
                report.skipped_entries += 1;
                return;
            }
            Err(error) => {
                report.error(format!("cannot inspect {}: {error}", path.display()));
                return;
            }
        }
        let (files, bytes) = measure(path);
        // Removed while locked; remove_dir_all removes symbolic links inside,
        // not their targets.
        match fs::remove_dir_all(path) {
            Ok(()) => {
                report.removed_directories += 1;
                report.removed_files += files;
                report.removed_bytes += bytes;
                tracing::info!(
                    path = %path.display(),
                    files,
                    bytes,
                    "removed a stopped process's spill directory"
                );
            }
            Err(error) => report.error(format!("cannot remove {}: {error}", path.display())),
        }
        drop(file);
    }
}

/// The regular files under `path` and their bytes, without following
/// symbolic links, counting at most [`MEASURE_LIMIT`] entries.
fn measure(path: &Path) -> (u64, u64) {
    let (mut files, mut bytes, mut seen) = (0, 0, 0);
    let mut pending = vec![path.to_path_buf()];
    while let Some(directory) = pending.pop() {
        let Ok(entries) = fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries.flatten() {
            seen += 1;
            if seen > MEASURE_LIMIT {
                return (files, bytes);
            }
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() {
                files += 1;
                bytes += entry.metadata().map_or(0, |metadata| metadata.len());
            }
        }
    }
    (files, bytes)
}
