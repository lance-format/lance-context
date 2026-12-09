//! The stage cache: committed outputs of reproducible stages of staged
//! queries, kept for later queries of this owner that run an equal stage
//! (see docs/src/design/sql-stage-cache.md).
//!
//! The first query that runs a stage whose key misses builds its entry: the
//! stage's attempts write into the entry's own directory, and the entry is
//! published when the stage commits, if it fits the cache. A query that finds
//! the entry being built waits for it; one that finds it published leases it
//! and commits the stage from the entry's manifest without running a task.
//! Every query that builds or reads an entry leases it until the query ends.
//! Eviction, expiry and invalidation take an entry out of the index at once,
//! but its directory is only removed once no query leases it.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::watch;
use tokio::time::Instant;

use super::storage::StageManifest;
use crate::error::QueryError;

/// At most this many entries, built or being built.
pub const MAX_ENTRIES: usize = 1024;

/// Bounds of a node's stage cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageCacheConfig {
    /// Committed bytes of every entry, published or retired while in use;
    /// 0 disables the cache.
    pub max_bytes: u64,
    /// Committed bytes of one entry; larger stages are not cached.
    pub max_entry_bytes: u64,
    /// Entries are not read once this old, and go once no query reads them.
    pub ttl: Duration,
}

impl StageCacheConfig {
    pub const fn disabled() -> Self {
        Self {
            max_bytes: 0,
            max_entry_bytes: 0,
            ttl: Duration::from_secs(3600),
        }
    }

    pub fn enabled(&self) -> bool {
        self.max_bytes > 0
    }

    pub fn validate(&self) -> Result<(), QueryError> {
        if self.enabled() && (self.max_entry_bytes == 0 || self.ttl.is_zero()) {
            return Err(QueryError::invalid_request(
                "an enabled stage cache needs a positive entry size and time to live",
            ));
        }
        Ok(())
    }
}

impl Default for StageCacheConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

/// What decides the rows of a cached stage and the layout of its outputs:
/// the stage's key ([`super::coordinator`] encodes its plan over the keys of
/// the stages it reads) and the scope of the query that runs it (its session,
/// functions, staged execution settings and authorization).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub stage: [u8; 32],
    pub scope: [u8; 32],
}

/// Removes the directory of an entry no query uses any more.
pub trait EntryRemover: Send + Sync {
    fn remove(&self, query: String);
}

/// Names the directory of a new entry (a query ID of this owner).
pub type EntryNamer = dyn Fn() -> String + Send + Sync;

/// Counters and sizes of a stage cache.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct StageCacheStatus {
    pub max_bytes: u64,
    pub max_entry_bytes: u64,
    pub ttl_seconds: u64,
    /// Published entries, and those being built.
    pub entries: usize,
    pub building: usize,
    /// Committed bytes of published entries, and of entries taken out of the
    /// index that queries still read.
    pub bytes: u64,
    pub retired: usize,
    pub retired_bytes: u64,
    pub hits: u64,
    pub builds: u64,
    pub waits: u64,
    pub published: u64,
    /// Builds whose stage did not fit the cache.
    pub rejected: u64,
    pub evicted: u64,
    pub expired: u64,
    pub invalidated: u64,
}

/// The outcome of a lookup.
pub enum Lookup {
    /// Published: commit the stage from this manifest, keeping the lease
    /// until the query ends.
    Hit(Lease, Arc<StageManifest>),
    /// Another query is building it: wait, then look it up again.
    Wait(BuildWait),
    /// Build it into [`Build::query`]'s directory, then [`Build::publish`].
    Build(Build),
    /// The cache is full of entries being built: run the stage uncached.
    Uncached,
}

impl fmt::Debug for Lookup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Lookup::Hit(lease, _) => write!(f, "Hit({})", lease.query),
            Lookup::Wait(_) => f.write_str("Wait"),
            Lookup::Build(build) => write!(f, "Build({})", build.query),
            Lookup::Uncached => f.write_str("Uncached"),
        }
    }
}

/// Resolves once a build another query runs was published or abandoned.
pub struct BuildWait(watch::Receiver<bool>);

impl BuildWait {
    pub async fn finished(mut self) {
        // Closed when the build was abandoned; either way, look up again.
        let _ = self.0.wait_for(|published| *published).await;
    }
}

pub struct StageCache {
    config: StageCacheConfig,
    namer: Box<EntryNamer>,
    remover: Arc<dyn EntryRemover>,
    state: Mutex<State>,
}

impl fmt::Debug for StageCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StageCache")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

#[derive(Default)]
struct State {
    entries: HashMap<CacheKey, Entry>,
    /// Entries taken out of the index that queries still lease, by ID.
    retired: HashMap<u64, Retired>,
    /// Bytes of published entries in the index.
    bytes: u64,
    next_id: u64,
    clock: u64,
    status: StageCacheStatus,
}

struct Entry {
    id: u64,
    query: String,
    leases: usize,
    kind: EntryKind,
}

enum EntryKind {
    Building {
        published: watch::Sender<bool>,
    },
    Ready {
        manifest: Arc<StageManifest>,
        bytes: u64,
        published: Instant,
        used: u64,
    },
}

struct Retired {
    query: String,
    leases: usize,
    bytes: u64,
}

impl StageCache {
    pub fn new(
        config: StageCacheConfig,
        namer: Box<EntryNamer>,
        remover: Arc<dyn EntryRemover>,
    ) -> Arc<Self> {
        Arc::new(Self {
            config,
            namer,
            remover,
            state: Mutex::new(State::default()),
        })
    }

    pub fn config(&self) -> &StageCacheConfig {
        &self.config
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Look `key` up for a query: lease a published entry, wait for one
    /// being built, or start building it.
    pub fn lookup(self: &Arc<Self>, key: CacheKey) -> Lookup {
        let now = Instant::now();
        let (lookup, removed) = {
            let mut state = self.lock();
            let mut removed = self.expire_locked(&mut state, now);
            state.clock += 1;
            let clock = state.clock;
            let lookup = match state.entries.get_mut(&key) {
                Some(entry) => match &mut entry.kind {
                    EntryKind::Ready { manifest, used, .. } => {
                        *used = clock;
                        entry.leases += 1;
                        let lease = Lease {
                            cache: Arc::clone(self),
                            id: entry.id,
                            query: entry.query.clone(),
                            key,
                        };
                        let manifest = Arc::clone(manifest);
                        state.status.hits += 1;
                        Lookup::Hit(lease, manifest)
                    }
                    EntryKind::Building { published } => {
                        let wait = BuildWait(published.subscribe());
                        state.status.waits += 1;
                        Lookup::Wait(wait)
                    }
                },
                None => {
                    if state.entries.len() >= MAX_ENTRIES {
                        removed.extend(Self::evict_locked(&mut state, |state| {
                            state.entries.len() < MAX_ENTRIES
                        }));
                    }
                    if state.entries.len() >= MAX_ENTRIES {
                        Lookup::Uncached
                    } else {
                        state.next_id += 1;
                        let id = state.next_id;
                        let query = (self.namer)();
                        let (published, _) = watch::channel(false);
                        state.entries.insert(
                            key,
                            Entry {
                                id,
                                query: query.clone(),
                                // The builder's own lease.
                                leases: 1,
                                kind: EntryKind::Building { published },
                            },
                        );
                        state.status.builds += 1;
                        Lookup::Build(Build {
                            cache: Arc::clone(self),
                            id,
                            key,
                            query,
                        })
                    }
                }
            };
            (lookup, removed)
        };
        self.remove(removed);
        lookup
    }

    /// Publish a build's committed stage: the entry becomes readable when it
    /// fits, evicting the least recently used entries no query reads.
    /// Otherwise it stays its builder's alone (and goes when the builder
    /// ends). Returns whether it was published.
    fn publish(&self, build: &Build, manifest: &StageManifest) -> bool {
        let bytes = stored_bytes(manifest);
        let (published, removed) = {
            let mut state = self.lock();
            let current = state
                .entries
                .get(&build.key)
                .is_some_and(|entry| entry.id == build.id);
            if !current {
                return false;
            }
            let mut removed = Vec::new();
            let fits = bytes <= self.config.max_entry_bytes && {
                let limit = self.config.max_bytes;
                removed = Self::evict_locked(&mut state, |state| {
                    state.bytes + retired_bytes(state) + bytes <= limit
                });
                state.bytes + retired_bytes(&state) + bytes <= limit
            };
            state.clock += 1;
            let clock = state.clock;
            let entry = state.entries.get_mut(&build.key).expect("checked above");
            let published = if fits {
                let kind = std::mem::replace(
                    &mut entry.kind,
                    EntryKind::Ready {
                        manifest: Arc::new(manifest.clone()),
                        bytes,
                        published: Instant::now(),
                        used: clock,
                    },
                );
                if let EntryKind::Building { published } = kind {
                    published.send_replace(true);
                }
                state.bytes += bytes;
                state.status.published += 1;
                true
            } else {
                // The builder keeps reading its outputs; the entry leaves the
                // index (waiters build it themselves) and goes with its lease.
                let entry = state.entries.remove(&build.key).expect("checked above");
                state.retired.insert(
                    entry.id,
                    Retired {
                        query: entry.query,
                        leases: entry.leases,
                        bytes: 0,
                    },
                );
                state.status.rejected += 1;
                false
            };
            (published, removed)
        };
        self.remove(removed);
        published
    }

    /// End one lease of entry `id`. An entry still being built ends with its
    /// builder's lease: waiters look it up again and one of them builds it.
    fn release(&self, key: CacheKey, id: u64) {
        let removed = {
            let mut state = self.lock();
            let mut removed = Vec::new();
            let indexed = state.entries.get(&key).is_some_and(|entry| entry.id == id);
            if indexed {
                let entry = state.entries.get_mut(&key).expect("checked above");
                entry.leases = entry.leases.saturating_sub(1);
                if matches!(entry.kind, EntryKind::Building { .. }) {
                    let entry = state.entries.remove(&key).expect("checked above");
                    removed.push(entry.query);
                }
            } else if let Some(retired) = state.retired.get_mut(&id) {
                retired.leases = retired.leases.saturating_sub(1);
                if retired.leases == 0 {
                    let retired = state.retired.remove(&id).expect("present");
                    removed.push(retired.query);
                }
            }
            removed
        };
        self.remove(removed);
    }

    /// Stop reading entry `id`: a query found one of its objects lost. It is
    /// removed once no query reads it.
    pub fn invalidate(&self, key: CacheKey, id: u64) {
        let removed = {
            let mut state = self.lock();
            let indexed = state.entries.get(&key).is_some_and(|entry| {
                entry.id == id && matches!(entry.kind, EntryKind::Ready { .. })
            });
            if !indexed {
                return;
            }
            let entry = state.entries.remove(&key).expect("checked above");
            state.status.invalidated += 1;
            Self::retire_locked(&mut state, entry)
        };
        self.remove(removed);
    }

    /// Invalidate every published entry; returns how many.
    pub fn clear(&self) -> usize {
        let (count, removed) = {
            let mut state = self.lock();
            let keys: Vec<CacheKey> = state
                .entries
                .iter()
                .filter(|(_, entry)| matches!(entry.kind, EntryKind::Ready { .. }))
                .map(|(key, _)| *key)
                .collect();
            let mut removed = Vec::new();
            for key in &keys {
                let entry = state.entries.remove(key).expect("listed above");
                removed.extend(Self::retire_locked(&mut state, entry));
            }
            state.status.invalidated += keys.len() as u64;
            (keys.len(), removed)
        };
        self.remove(removed);
        count
    }

    /// Take entries older than the TTL out of the index.
    pub fn expire(&self) {
        let removed = {
            let mut state = self.lock();
            self.expire_locked(&mut state, Instant::now())
        };
        self.remove(removed);
    }

    /// The query IDs of every entry directory: the retention sweep keeps
    /// them.
    pub fn live(&self) -> Vec<String> {
        let state = self.lock();
        state
            .entries
            .values()
            .map(|entry| entry.query.clone())
            .chain(state.retired.values().map(|retired| retired.query.clone()))
            .collect()
    }

    pub fn status(&self) -> StageCacheStatus {
        let state = self.lock();
        StageCacheStatus {
            max_bytes: self.config.max_bytes,
            max_entry_bytes: self.config.max_entry_bytes,
            ttl_seconds: self.config.ttl.as_secs(),
            entries: state.entries.len(),
            building: state
                .entries
                .values()
                .filter(|entry| matches!(entry.kind, EntryKind::Building { .. }))
                .count(),
            bytes: state.bytes,
            retired: state.retired.len(),
            retired_bytes: retired_bytes(&state),
            ..state.status.clone()
        }
    }

    fn expire_locked(&self, state: &mut State, now: Instant) -> Vec<String> {
        let ttl = self.config.ttl;
        let expired: Vec<CacheKey> = state
            .entries
            .iter()
            .filter(|(_, entry)| {
                matches!(entry.kind, EntryKind::Ready { published, .. }
                    if now.duration_since(published) >= ttl)
            })
            .map(|(key, _)| *key)
            .collect();
        let mut removed = Vec::new();
        for key in expired {
            let entry = state.entries.remove(&key).expect("listed above");
            state.status.expired += 1;
            removed.extend(Self::retire_locked(state, entry));
        }
        removed
    }

    /// Evict the least recently used published entries no query reads
    /// until `done`.
    fn evict_locked(state: &mut State, done: impl Fn(&State) -> bool) -> Vec<String> {
        let mut removed = Vec::new();
        while !done(state) {
            let victim = state
                .entries
                .iter()
                .filter_map(|(key, entry)| match entry.kind {
                    EntryKind::Ready { used, .. } if entry.leases == 0 => Some((used, *key)),
                    _ => None,
                })
                .min_by_key(|(used, _)| *used);
            let Some((_, key)) = victim else {
                break;
            };
            let entry = state.entries.remove(&key).expect("found above");
            state.status.evicted += 1;
            removed.extend(Self::retire_locked(state, entry));
        }
        removed
    }

    /// Take a published entry out of the index: removed now when no query
    /// reads it, otherwise when the last one ends.
    fn retire_locked(state: &mut State, entry: Entry) -> Vec<String> {
        let bytes = match entry.kind {
            EntryKind::Ready { bytes, .. } => bytes,
            EntryKind::Building { .. } => 0,
        };
        state.bytes -= bytes;
        if entry.leases == 0 {
            return vec![entry.query];
        }
        state.retired.insert(
            entry.id,
            Retired {
                query: entry.query,
                leases: entry.leases,
                bytes,
            },
        );
        Vec::new()
    }

    fn remove(&self, queries: Vec<String>) {
        for query in queries {
            self.remover.remove(query);
        }
    }
}

impl Drop for StageCache {
    /// The node stops. Leases hold the cache, so no query reads an entry any
    /// more: every entry directory goes, as far as the runtime still runs
    /// (the retention sweep removes what this misses).
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        let queries: Vec<String> = state
            .entries
            .drain()
            .map(|(_, entry)| entry.query)
            .chain(state.retired.drain().map(|(_, retired)| retired.query))
            .collect();
        self.remove(queries);
    }
}

fn retired_bytes(state: &State) -> u64 {
    state.retired.values().map(|retired| retired.bytes).sum()
}

/// Bytes a manifest's committed objects hold in storage, each shared index
/// or data object counted once.
pub fn stored_bytes(manifest: &StageManifest) -> u64 {
    let mut seen = std::collections::HashSet::new();
    manifest
        .objects()
        .flat_map(|object| object.stored_objects())
        .filter(|(path, _)| seen.insert(*path))
        .map(|(_, bytes)| bytes)
        .sum()
}

/// A query's lease of a published entry: the entry and its objects stay
/// until it drops.
pub struct Lease {
    cache: Arc<StageCache>,
    id: u64,
    query: String,
    key: CacheKey,
}

impl Lease {
    /// The query ID of the entry's directory.
    pub fn query(&self) -> &str {
        &self.query
    }

    /// Stop serving this entry: one of its objects was lost.
    pub fn invalidate(&self) {
        self.cache.invalidate(self.key, self.id);
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.cache.release(self.key, self.id);
    }
}

/// A query's build of an entry; its lease once published. Dropping an
/// unpublished build abandons it.
pub struct Build {
    cache: Arc<StageCache>,
    id: u64,
    key: CacheKey,
    query: String,
}

impl Build {
    /// The query ID whose directory the stage's attempts write into.
    pub fn query(&self) -> &str {
        &self.query
    }

    pub fn publish(&self, manifest: &StageManifest) -> bool {
        self.cache.publish(self, manifest)
    }

    /// Stop serving the entry: one of its objects was lost.
    pub fn invalidate(&self) {
        self.cache.invalidate(self.key, self.id);
    }
}

impl Drop for Build {
    fn drop(&mut self) {
        self.cache.release(self.key, self.id);
    }
}

#[cfg(test)]
mod tests;
