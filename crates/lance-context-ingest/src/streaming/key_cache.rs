//! Applied-key cache: 128-bit identities of turns already durably committed or
//! Applied, so the producer can drop resent turns before they reach the buffer.
//!
//! Key = xxh3-128 of the shard's scope digest followed by the length-prefixed
//! primary-key values (for the generic Trace spec: `session_id`, `id`). The
//! scope is the exact table identity (table id, incarnation, relation, shard
//! bucket, spec fingerprint); it is stored in the disk tier and a DB whose
//! stored scope differs is wiped on open, so keys never cross identities. Tier 1 is a fixed-capacity RAM map with
//! FIFO eviction; tier 2 (feature `applied-key-cache`) is RocksDB on the PVC
//! with a bloom filter and a fixed LRU block cache. Writes go through to both
//! tiers; lookups check RAM, then RocksDB.
//!
//! Insertion policy (never at send):
//! - commit ACK: never inserted (a committed record can still be Rejected),
//! - Applied at a fence: never inserted directly. The lane's keys are staged
//!   with the Applied WAL index and enter the skip set only through `prove`,
//!   once a selected full body of the same scope covers that index, i.e. the
//!   keys are durable in an installed/selected manifest,
//! - warm: background scan of the canonical Turns table's key columns.
//! Owner dedup hits are not inserted: the Applied reply does not carry them
//! and fetching them is not cheap.
//!
//! A hit is only an optimization: the owner remains authoritative for
//! first-create, so a false hit would drop a turn. The 128-bit hash makes that
//! negligible; bloom false positives only cost a RocksDB read.
use std::{
    collections::{HashMap, VecDeque},
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        Arc, Mutex,
    },
};

use anyhow::{Context, Result};
use arrow_array::{RecordBatch, StringArray};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub type Key = u128;

/// Exact table identity of one cached shard. Keys of different scopes never
/// alias: the scope digest is mixed into every key hash.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scope {
    pub table: Uuid,
    pub incarnation: Uuid,
    pub relation: String,
    pub bucket: u32,
    pub spec_fingerprint: [u8; 32],
}

impl Scope {
    pub fn new(
        relation: &str,
        bucket: u32,
        binding: &crate::TableBinding,
        spec: &crate::turn_ingestion::TurnIngestionSpec,
    ) -> Result<Self> {
        anyhow::ensure!(
            !binding.table.is_nil() && !binding.incarnation.is_nil() && !relation.is_empty(),
            "applied-key scope requires a bound table identity"
        );
        Ok(Self {
            table: binding.table,
            incarnation: binding.incarnation,
            relation: relation.to_owned(),
            bucket,
            spec_fingerprint: spec.fingerprint()?,
        })
    }

    fn digest(&self) -> Result<[u8; 16]> {
        let bytes = serde_json::to_vec(self)?;
        Ok(xxhash_rust::xxh3::xxh3_128(&bytes).to_le_bytes())
    }
}

/// Key of one row's primary-key values within a scope digest.
pub fn key(scope: &[u8; 16], values: &[&str]) -> Key {
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    hasher.update(scope);
    // Length-prefix each value: separator joins are ambiguous
    // (["a\0b","c"] vs ["a","b\0c"]).
    hasher.update(&(values.len() as u64).to_le_bytes());
    for value in values {
        hasher.update(&(value.len() as u64).to_le_bytes());
        hasher.update(value.as_bytes());
    }
    hasher.digest128()
}

/// Keys in the requested row order, from the named UTF8 key columns.
fn batch_keys(
    scope: &[u8; 16],
    batch: &RecordBatch,
    columns: &[String],
    rows: impl Iterator<Item = usize>,
) -> Result<Vec<Key>> {
    let arrays = columns
        .iter()
        .map(|name| {
            batch
                .column_by_name(name)
                .with_context(|| format!("key column {name} absent"))?
                .as_any()
                .downcast_ref::<StringArray>()
                .with_context(|| format!("key column {name} is not UTF8"))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut values = Vec::with_capacity(arrays.len());
    Ok(rows
        .map(|row| {
            values.clear();
            values.extend(arrays.iter().map(|array| array.value(row)));
            key(scope, &values)
        })
        .collect())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Commit,
    Applied,
    Proven,
    Warm,
    OwnerDedup,
}

pub struct Config {
    /// Exact identity of every cached shard, by bucket. Required.
    pub scopes: Vec<Scope>,
    /// RAM tier capacity in keys (~48 bytes each with map overhead).
    pub ram_keys: usize,
    /// RocksDB directory on the PVC; `None` keeps the cache RAM-only.
    pub disk_dir: Option<PathBuf>,
    /// RocksDB LRU block cache bytes.
    pub block_cache_bytes: usize,
    pub bloom_bits_per_key: f64,
}

const RAM_SHARDS: usize = 64;
/// RocksDB keys per multi_get call; misses are probed in parallel chunks.
const DISK_PROBE_CHUNK: usize = 4096;

fn shard_of(key: &Key) -> usize {
    (*key as usize) % RAM_SHARDS
}

#[derive(Default)]
struct Ram {
    map: HashMap<Key, ()>,
    order: VecDeque<Key>,
}

pub struct AppliedKeyCache {
    capacity: usize,
    /// Applied keys per shard awaiting a selected-body proof, in WAL order.
    staged: Mutex<std::collections::BTreeMap<u32, VecDeque<(u64, Vec<Key>)>>>,
    scopes: std::collections::BTreeMap<u32, (Scope, [u8; 16])>,
    /// RAM tier split into RAM_SHARDS independently locked LRU shards so
    /// concurrent send preparers do not serialize on one mutex.
    ram: Vec<Mutex<Ram>>,
    #[cfg(feature = "applied-key-cache")]
    disk: Option<rocksdb::DB>,
    metrics: CacheMetrics,
    pending: Mutex<PendingKeys>,
    /// Set once the RAM tier was refilled from the disk tier after open.
    ram_preloaded: std::sync::atomic::AtomicBool,
}

/// In-flight key layer: keys of turns this process has admitted to the shared
/// turn buffer but whose record is not yet Applied AND proven. A fresh replay
/// repeats a (session_id, id) turn seconds or minutes after its first copy,
/// i.e. while that copy is still in flight; without this layer the duplicate
/// misses the applied tier and costs an owner history lookup.
///
/// Why dropping a pending hit is safe: the original was admitted to the same
/// producer's shared buffer BEFORE the duplicate was dropped (sends are
/// serialized), so it has a smaller admission sequence. Every fence (or
/// `applied_through(cut)`) drains the buffer through its cut across all lanes
/// and waits Applied on every touched lane, so any join that could advance the
/// caller's checkpoint past the duplicate also covers the original (same or an
/// earlier join). If any fence fails or any lane reports Rejected, pending is
/// cleared and the producer is failed, so no checkpoint advances over a
/// dropped duplicate whose original was not written. The writer guard
/// clears pending when a producer closes or is dropped. A replacement must
/// reoffer uncommitted keys even when it reuses the proven cache.
///
/// Memory is charged in chunks to the producer's streaming memory pool; when
/// the pool refuses, inserts stop and misses fall back to owner dedup.
#[derive(Default)]
struct PendingKeys {
    map: HashMap<Key, Option<super::CommitStamp>>,
    pool: Option<
        std::sync::Arc<dyn lance_context_wal::replication::runtime::client::payload_memory::Pool>,
    >,
    charges:
        Vec<Box<dyn lance_context_wal::replication::runtime::client::payload_memory::Reservation>>,
    charged_keys: usize,
    max_keys: usize,
}

/// Gives one live producer exclusive access to this cache's in-flight set.
/// Proof and warmup can still share the cache itself.
pub(super) struct PendingWriter(Arc<AppliedKeyCache>);

impl Drop for PendingWriter {
    fn drop(&mut self) {
        let mut pending = self.0.pending.lock().unwrap();
        self.0.clear_pending_locked(&mut pending);
        pending.pool = None;
        pending.max_keys = 0;
    }
}

/// Approximate RAM per pending entry (hash map slot + overhead).
const PENDING_ENTRY_BYTES: usize = 48;
const PENDING_CHUNK_KEYS: usize = 16 * 1024;

#[derive(Clone, Debug, Default, Serialize)]
pub struct PendingSnapshot {
    pub pending_entries: u64,
    pub promoted_keys: u64,
    pub cleared_keys: u64,
    pub pending_full_refusals: u64,
}

#[derive(Default)]
struct CacheMetrics {
    insert_commit: AtomicU64,
    insert_applied: AtomicU64,
    insert_proven: AtomicU64,
    staged_keys: AtomicU64,
    unproven_dropped: AtomicU64,
    insert_warm: AtomicU64,
    insert_owner_dedup: AtomicU64,
    removed_rejected: AtomicU64,
    ram_hits: AtomicU64,
    disk_hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    warm_rows: AtomicU64,
    warm_bytes: AtomicU64,
    warm_fragments: AtomicU64,
    warm_complete_shards: AtomicU64,
    warm: Mutex<std::collections::BTreeMap<u32, WarmProgress>>,
    promoted_keys: AtomicU64,
    cleared_keys: AtomicU64,
    pending_full: AtomicU64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct WarmProgress {
    /// Fragment ids of this shard's Turns dataset fully loaded, ascending.
    pub warmed_through_fragment: Option<u64>,
    pub fragments_total: u64,
    pub fragments_done: u64,
    pub rows: u64,
    pub complete: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct CacheSnapshot {
    pub insert_commit: u64,
    pub insert_applied: u64,
    /// Keys inserted after a selected-body proof covered their Applied index.
    pub insert_proven: u64,
    /// Applied keys currently awaiting a selected-body proof.
    pub staged_keys: u64,
    /// Applied keys dropped unproven (staging bound exceeded).
    pub unproven_dropped: u64,
    pub insert_warm: u64,
    pub insert_owner_dedup: u64,
    pub removed_rejected: u64,
    pub ram_hits: u64,
    pub disk_hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub ram_keys: u64,
    pub disk_enabled: bool,
    pub warm_rows: u64,
    pub warm_bytes: u64,
    pub warm_fragments: u64,
    pub warm_complete_shards: u64,
    pub warm: std::collections::BTreeMap<u32, WarmProgress>,
    #[serde(flatten)]
    pub pending: PendingSnapshot,
}

#[cfg(feature = "applied-key-cache")]
const WARM_PREFIX: &[u8] = b"\xffwarm/";
#[cfg(feature = "applied-key-cache")]
const SCOPE_KEY: &[u8] = b"\xffscope";

impl AppliedKeyCache {
    pub fn open(config: Config) -> Result<Self> {
        anyhow::ensure!(config.ram_keys > 0, "empty applied-key RAM tier");
        anyhow::ensure!(!config.scopes.is_empty(), "applied-key cache has no scope");
        let mut scopes = std::collections::BTreeMap::new();
        for scope in &config.scopes {
            anyhow::ensure!(
                scopes
                    .insert(scope.bucket, (scope.clone(), scope.digest()?))
                    .is_none(),
                "duplicate applied-key scope for shard {}",
                scope.bucket
            );
        }
        #[cfg(feature = "applied-key-cache")]
        let disk = match &config.disk_dir {
            Some(dir) => Some(open_disk(
                dir,
                &config,
                &serde_json::to_vec(&config.scopes)?,
            )?),
            None => None,
        };
        #[cfg(not(feature = "applied-key-cache"))]
        anyhow::ensure!(
            config.disk_dir.is_none(),
            "applied-key disk tier requires feature applied-key-cache"
        );
        Ok(Self {
            capacity: config.ram_keys,
            staged: Mutex::default(),
            scopes,
            ram: (0..RAM_SHARDS).map(|_| Mutex::default()).collect(),
            #[cfg(feature = "applied-key-cache")]
            disk,
            metrics: CacheMetrics::default(),
            pending: Mutex::default(),
            ram_preloaded: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Refill the RAM tier from the persisted disk tier once after a
    /// restart, up to its capacity. Warm skips fragments already recorded in
    /// `warmed_through`, so without this every history key stays a RocksDB
    /// probe until it is hit once (prod 1253: +7.3M PVC hits vs +1.2M RAM
    /// hits in 161 s, warm_rows +0). Sequential scan of local PVC; stops at
    /// capacity or `stop`.
    pub fn preload_ram(&self, stop: &std::sync::atomic::AtomicBool) -> Result<u64> {
        if self.ram_preloaded.swap(true, Relaxed) {
            return Ok(0);
        }
        // Allow a later warm() to retry after an error or a stop.
        let result = self.preload_ram_inner(stop);
        if result.is_err() || stop.load(Relaxed) {
            self.ram_preloaded.store(false, Relaxed);
        }
        result
    }

    fn preload_ram_inner(&self, stop: &std::sync::atomic::AtomicBool) -> Result<u64> {
        #[cfg(feature = "applied-key-cache")]
        if let Some(db) = &self.disk {
            let mut loaded = 0u64;
            let mut chunk: Vec<Key> = Vec::with_capacity(DISK_PROBE_CHUNK);
            for item in db.iterator(rocksdb::IteratorMode::Start) {
                let (key, _) = item?;
                if key.len() != 16 {
                    continue; // scope/warm metadata
                }
                let mut bytes = [0u8; 16];
                bytes.copy_from_slice(&key);
                chunk.push(Key::from_be_bytes(bytes));
                if chunk.len() == DISK_PROBE_CHUNK {
                    self.promote(&chunk);
                    loaded += chunk.len() as u64;
                    chunk.clear();
                    if loaded as usize >= self.capacity || stop.load(Relaxed) {
                        return Ok(loaded);
                    }
                }
            }
            loaded += chunk.len() as u64;
            self.promote(&chunk);
            return Ok(loaded);
        }
        let _ = stop;
        Ok(0)
    }

    fn scope(&self, bucket: u32) -> Result<&(Scope, [u8; 16])> {
        self.scopes
            .get(&bucket)
            .with_context(|| format!("applied-key cache has no scope for shard {bucket}"))
    }

    /// Scoped keys of every row of a batch routed to `bucket`.
    pub fn batch_keys(
        &self,
        bucket: u32,
        batch: &RecordBatch,
        columns: &[String],
    ) -> Result<Vec<Key>> {
        batch_keys(&self.scope(bucket)?.1, batch, columns, 0..batch.num_rows())
    }

    /// Scoped keys at validated routing indices in the original Arrow batch.
    pub(super) fn routed_keys(
        &self,
        bucket: u32,
        batch: &RecordBatch,
        columns: &[String],
        rows: &[u32],
    ) -> Result<Vec<Key>> {
        batch_keys(
            &self.scope(bucket)?.1,
            batch,
            columns,
            rows.iter().map(|&row| row as usize),
        )
    }

    /// Refuse a producer shard whose binding or spec is not this cache's scope.
    pub fn check_binding(
        &self,
        bucket: u32,
        binding: &crate::TableBinding,
        spec: &crate::turn_ingestion::TurnIngestionSpec,
    ) -> Result<()> {
        let (scope, _) = self.scope(bucket)?;
        anyhow::ensure!(
            scope.table == binding.table
                && scope.incarnation == binding.incarnation
                && scope.spec_fingerprint == spec.fingerprint()?,
            "applied-key cache scope differs from shard {bucket} binding"
        );
        Ok(())
    }

    /// Warm insert: disk tier, plus the RAM tier (bounded LRU, never grows
    /// past `capacity`). Warming only the disk left RAM empty after every
    /// restart: lookups of history keys all became RocksDB probes
    /// (prod: ram_hits 931 vs disk_hits 245725 with 1.9M warmed keys and a
    /// 32Mi-key RAM tier).
    fn insert_warm(&self, keys: &[Key]) -> Result<()> {
        #[cfg(feature = "applied-key-cache")]
        if let Some(db) = &self.disk {
            if keys.is_empty() {
                return Ok(());
            }
            self.promote(keys);
            self.metrics.insert_warm.fetch_add(keys.len() as u64, Relaxed);
            let mut batch = rocksdb::WriteBatch::default();
            for key in keys {
                batch.put(key.to_be_bytes(), []);
            }
            let mut options = rocksdb::WriteOptions::default();
            options.disable_wal(true);
            db.write_opt(batch, &options)?;
            return Ok(());
        }
        self.insert(keys, Reason::Warm)
    }

    pub fn insert(&self, keys: &[Key], reason: Reason) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let counter = match reason {
            Reason::Commit => &self.metrics.insert_commit,
            Reason::Applied => &self.metrics.insert_applied,
            Reason::Proven => &self.metrics.insert_proven,
            Reason::Warm => &self.metrics.insert_warm,
            Reason::OwnerDedup => &self.metrics.insert_owner_dedup,
        };
        counter.fetch_add(keys.len() as u64, Relaxed);
        {
            let per_shard = (self.capacity / RAM_SHARDS).max(1);
            let mut by_shard: Vec<Vec<Key>> = vec![Vec::new(); RAM_SHARDS];
            for &key in keys {
                by_shard[shard_of(&key)].push(key);
            }
            let mut evicted = 0;
            for (shard, shard_keys) in by_shard.into_iter().enumerate() {
                if shard_keys.is_empty() {
                    continue;
                }
                let mut ram = self.ram[shard].lock().unwrap();
                for key in shard_keys {
                    if ram.map.insert(key, ()).is_none() {
                        ram.order.push_back(key);
                    }
                }
                while ram.map.len() > per_shard {
                    let Some(old) = ram.order.pop_front() else {
                        break;
                    };
                    if ram.map.remove(&old).is_some() {
                        evicted += 1;
                    }
                }
                // Removed keys leave stale order slots; compact occasionally.
                if ram.order.len() > per_shard.saturating_mul(2) {
                    let Ram { map, order } = &mut *ram;
                    order.retain(|key| map.contains_key(key));
                }
            }
            self.metrics.evictions.fetch_add(evicted, Relaxed);
        }
        #[cfg(feature = "applied-key-cache")]
        if let Some(db) = &self.disk {
            let mut batch = rocksdb::WriteBatch::default();
            for key in keys {
                batch.put(key.to_be_bytes(), []);
            }
            let mut options = rocksdb::WriteOptions::default();
            // A cache: losing the tail on crash only costs owner dedup.
            options.disable_wal(true);
            db.write_opt(batch, &options)?;
        }
        Ok(())
    }

    /// Stage keys whose lane outcome at WAL `index` was Applied. They are not
    /// skips yet: Applied is not durable publication. The staging set is
    /// bounded by the RAM tier capacity; the oldest unproven keys are dropped
    /// (owner dedup stays authoritative for them).
    pub fn stage_applied(&self, shard: u32, index: u64, keys: Vec<Key>) -> Result<()> {
        self.scope(shard)?;
        if keys.is_empty() {
            return Ok(());
        }
        let mut staged = self.staged.lock().unwrap();
        let added = keys.len() as u64;
        staged.entry(shard).or_default().push_back((index, keys));
        let mut total = self.metrics.staged_keys.fetch_add(added, Relaxed) + added;
        while total > self.capacity as u64 {
            let Some(queue) = staged.values_mut().max_by_key(|q| q.len()) else {
                break;
            };
            let Some((_, old)) = queue.pop_front() else {
                break;
            };
            let n = old.len() as u64;
            self.unpend(&old, false);
            total -= n;
            self.metrics.staged_keys.fetch_sub(n, Relaxed);
            self.metrics.unproven_dropped.fetch_add(n, Relaxed);
        }
        Ok(())
    }

    /// Insert staged keys of `shard` whose Applied index the verified selected
    /// full body covers. `selected` must be this shard's scope (table,
    /// incarnation, bucket); otherwise nothing is inserted. Blocking when the
    /// disk tier is enabled.
    pub fn prove(
        &self,
        shard: u32,
        selected: &crate::annotations::single_body::SelectedBody,
    ) -> Result<u64> {
        let (scope, _) = self.scope(shard)?;
        anyhow::ensure!(
            selected.table == scope.table
                && selected.incarnation == scope.incarnation
                && selected.source.shard == shard,
            "applied-key proof is not this shard's selected identity"
        );
        let proven: Vec<Key> = {
            let mut staged = self.staged.lock().unwrap();
            let Some(queue) = staged.get_mut(&shard) else {
                return Ok(0);
            };
            let mut keys = Vec::new();
            while queue
                .front()
                .is_some_and(|(index, _)| *index <= selected.through)
            {
                keys.extend(queue.pop_front().unwrap().1);
            }
            self.metrics
                .staged_keys
                .fetch_sub(keys.len() as u64, Relaxed);
            keys
        };
        self.insert(&proven, Reason::Proven)?;
        // Promotion: proven keys now answer from the applied tiers.
        self.unpend(&proven, true);
        Ok(proven.len() as u64)
    }

    /// Drop staged, unproven keys of the given shards (failed fence).
    pub fn discard_staged(&self) {
        let mut staged = self.staged.lock().unwrap();
        let n: usize = staged
            .values()
            .flat_map(|q| q.iter())
            .map(|(_, k)| k.len())
            .sum();
        let keys: Vec<Key> = staged
            .values()
            .flat_map(|q| q.iter())
            .flat_map(|(_, k)| k.iter().copied())
            .collect();
        staged.clear();
        drop(staged);
        self.unpend(&keys, false);
        self.metrics.staged_keys.fetch_sub(n as u64, Relaxed);
        self.metrics.unproven_dropped.fetch_add(n as u64, Relaxed);
    }

    /// Charge pending entries to `pool`, at most `max_keys` entries.
    pub(super) fn attach_pending_writer(
        self: &Arc<Self>,
        pool: std::sync::Arc<
            dyn lance_context_wal::replication::runtime::client::payload_memory::Pool,
        >,
        max_keys: usize,
    ) -> Result<PendingWriter> {
        let mut pending = self.pending.lock().unwrap();
        anyhow::ensure!(
            pending.pool.is_none(),
            "applied-key cache already has a streaming producer"
        );
        pending.pool = Some(pool);
        pending.max_keys = max_keys;
        Ok(PendingWriter(self.clone()))
    }

    /// Which keys are in flight (pending). RAM only, nonblocking.
    pub fn pending_many(&self, keys: &[Key]) -> Vec<bool> {
        let pending = self.pending.lock().unwrap();
        keys.iter().map(|k| pending.map.contains_key(k)).collect()
    }

    pub(super) fn pending_dependencies(&self, keys: &[Key]) -> (Vec<bool>, super::CommitDependencies) {
        let pending = self.pending.lock().unwrap();
        let mut dependencies = super::CommitDependencies::default();
        let hits = keys.iter().map(|key| {
            match pending.map.get(key) {
                Some(Some(stamp)) => dependencies.include(stamp),
                Some(None) => dependencies.unknown = true,
                None => return false,
            }
            true
        }).collect();
        (hits, dependencies)
    }

    /// Mark admitted keys in flight under fence `epoch`. Stops silently when
    /// the bound or the memory pool is exhausted.
    pub fn add_pending(&self, keys: &[Key], _epoch: u64) -> Result<()> {
        self.add_pending_receipt(keys, None)
    }

    pub(super) fn add_pending_receipt(&self, keys: &[Key], stamp: Option<super::CommitStamp>) -> Result<()> {
        let mut guard = self.pending.lock().unwrap();
        let p = &mut *guard;
        let Some(pool) = p.pool.clone() else {
            return Ok(());
        };
        for &key in keys {
            if p.map.contains_key(&key) {
                continue;
            }
            if p.map.len() >= p.max_keys {
                self.metrics.pending_full.fetch_add(1, Relaxed);
                break;
            }
            if p.map.len() >= p.charged_keys {
                let bytes = PENDING_CHUNK_KEYS * PENDING_ENTRY_BYTES;
                match pool.try_reserve(bytes)? {
                    Some(mut charge) => {
                        charge.set_backed_bytes(bytes);
                        p.charges.push(charge);
                        p.charged_keys += PENDING_CHUNK_KEYS;
                    }
                    None => {
                        self.metrics.pending_full.fetch_add(1, Relaxed);
                        break;
                    }
                }
            }
            p.map.insert(key, stamp.clone());
        }
        Ok(())
    }

    fn unpend(&self, keys: &[Key], promoted: bool) {
        let mut guard = self.pending.lock().unwrap();
        let p = &mut *guard;
        let mut n = 0u64;
        for key in keys {
            n += u64::from(p.map.remove(key).is_some());
        }
        let counter = if promoted {
            &self.metrics.promoted_keys
        } else {
            &self.metrics.cleared_keys
        };
        counter.fetch_add(n, Relaxed);
        Self::release_charges(p);
    }

    fn release_charges(p: &mut PendingKeys) {
        while p.charged_keys >= p.map.len() + 2 * PENDING_CHUNK_KEYS {
            if p.charges.pop().is_none() {
                break;
            }
            p.charged_keys -= PENDING_CHUNK_KEYS;
        }
    }

    /// Drop every in-flight key (fence failure or Rejected outcome).
    pub fn clear_pending(&self) {
        self.clear_pending_locked(&mut self.pending.lock().unwrap());
    }

    fn clear_pending_locked(&self, p: &mut PendingKeys) {
        self.metrics
            .cleared_keys
            .fetch_add(p.map.len() as u64, Relaxed);
        p.map = HashMap::new();
        p.charges.clear();
        p.charged_keys = 0;
    }

    pub fn pending_snapshot(&self) -> PendingSnapshot {
        PendingSnapshot {
            pending_entries: self.pending.lock().unwrap().map.len() as u64,
            promoted_keys: self.metrics.promoted_keys.load(Relaxed),
            cleared_keys: self.metrics.cleared_keys.load(Relaxed),
            pending_full_refusals: self.metrics.pending_full.load(Relaxed),
        }
    }

    /// Insert keys already known to be applied (disk hits) into the RAM tier
    /// only; no disk write and no insert counters.
    fn promote(&self, keys: &[Key]) {
        if keys.is_empty() {
            return;
        }
        let per_shard = (self.capacity / RAM_SHARDS).max(1);
        let mut by_shard: Vec<Vec<Key>> = vec![Vec::new(); RAM_SHARDS];
        for &key in keys {
            by_shard[shard_of(&key)].push(key);
        }
        let mut evicted = 0;
        for (shard, shard_keys) in by_shard.into_iter().enumerate() {
            if shard_keys.is_empty() {
                continue;
            }
            let mut ram = self.ram[shard].lock().unwrap();
            for key in shard_keys {
                if ram.map.insert(key, ()).is_none() {
                    ram.order.push_back(key);
                }
            }
            while ram.map.len() > per_shard {
                let Some(old) = ram.order.pop_front() else { break };
                if ram.map.remove(&old).is_some() {
                    evicted += 1;
                }
            }
        }
        self.metrics.evictions.fetch_add(evicted, Relaxed);
    }

    /// Remove keys of a record later reported Rejected.
    pub fn remove(&self, keys: &[Key]) -> Result<()> {
        self.metrics
            .removed_rejected
            .fetch_add(keys.len() as u64, Relaxed);
        for key in keys {
            self.ram[shard_of(key)].lock().unwrap().map.remove(key);
        }
        #[cfg(feature = "applied-key-cache")]
        if let Some(db) = &self.disk {
            let mut batch = rocksdb::WriteBatch::default();
            for key in keys {
                batch.delete(key.to_be_bytes());
            }
            db.write(batch)?;
        }
        Ok(())
    }

    /// Per-key membership. Blocking when the disk tier is enabled; call from
    /// a blocking context.
    pub fn contains_many(&self, keys: &[Key]) -> Result<Vec<bool>> {
        let mut found: Vec<bool> = keys
            .iter()
            .map(|key| self.ram[shard_of(key)].lock().unwrap().map.contains_key(key))
            .collect();
        let ram_hits = found.iter().filter(|hit| **hit).count() as u64;
        self.metrics.ram_hits.fetch_add(ram_hits, Relaxed);
        #[allow(unused_mut)]
        let mut disk_hits = 0u64;
        #[cfg(feature = "applied-key-cache")]
        if let Some(db) = &self.disk {
            let missing: Vec<usize> = (0..keys.len()).filter(|&i| !found[i]).collect();
            if !missing.is_empty() {
                // Probe RocksDB in parallel chunks: one multi_get per chunk
                // on scoped threads, so a large miss set uses several cores
                // and PVC queue depth instead of one serial batch.
                let hits: Vec<Result<Vec<usize>>> = std::thread::scope(|scope| {
                    missing
                        .chunks(DISK_PROBE_CHUNK)
                        .map(|chunk| {
                            scope.spawn(move || -> Result<Vec<usize>> {
                                let lookups = db.multi_get(chunk.iter().map(|&i| keys[i].to_be_bytes()));
                                let mut hit = Vec::new();
                                for (&i, value) in chunk.iter().zip(lookups) {
                                    if value?.is_some() {
                                        hit.push(i);
                                    }
                                }
                                Ok(hit)
                            })
                        })
                        .collect::<Vec<_>>()
                        .into_iter()
                        .map(|h| h.join().map_err(|_| anyhow::anyhow!("applied-key disk probe panicked"))?)
                        .collect()
                });
                let mut promoted = Vec::new();
                for chunk in hits {
                    for i in chunk? {
                        found[i] = true;
                        disk_hits += 1;
                        promoted.push(keys[i]);
                    }
                }
                // Warm writes go straight to RocksDB, so after a restart the
                // RAM tier starts empty and replayed keys always probe the
                // PVC (MAPI: 0 RAM / 791,620 disk hits in 64 s). Promote disk
                // hits into the RAM tier so the next replay hits RAM.
                self.promote(&promoted);
            }
        }
        self.metrics.disk_hits.fetch_add(disk_hits, Relaxed);
        self.metrics
            .misses
            .fetch_add(keys.len() as u64 - ram_hits - disk_hits, Relaxed);
        Ok(found)
    }

    pub fn snapshot(&self) -> CacheSnapshot {
        let m = &self.metrics;
        CacheSnapshot {
            insert_commit: m.insert_commit.load(Relaxed),
            insert_applied: m.insert_applied.load(Relaxed),
            insert_proven: m.insert_proven.load(Relaxed),
            staged_keys: m.staged_keys.load(Relaxed),
            unproven_dropped: m.unproven_dropped.load(Relaxed),
            insert_warm: m.insert_warm.load(Relaxed),
            insert_owner_dedup: m.insert_owner_dedup.load(Relaxed),
            removed_rejected: m.removed_rejected.load(Relaxed),
            ram_hits: m.ram_hits.load(Relaxed),
            disk_hits: m.disk_hits.load(Relaxed),
            misses: m.misses.load(Relaxed),
            evictions: m.evictions.load(Relaxed),
            ram_keys: self.ram.iter().map(|s| s.lock().unwrap().map.len() as u64).sum(),
            disk_enabled: self.disk_enabled(),
            warm_rows: m.warm_rows.load(Relaxed),
            warm_bytes: m.warm_bytes.load(Relaxed),
            warm_fragments: m.warm_fragments.load(Relaxed),
            warm_complete_shards: m.warm_complete_shards.load(Relaxed),
            warm: m.warm.lock().unwrap().clone(),
            pending: self.pending_snapshot(),
        }
    }

    fn disk_enabled(&self) -> bool {
        #[cfg(feature = "applied-key-cache")]
        return self.disk.is_some();
        #[cfg(not(feature = "applied-key-cache"))]
        false
    }

    /// Last fragment id warmed for `shard`, persisted in the disk tier. A
    /// RAM-only cache always restarts its warm from the beginning.
    pub fn warmed_through(&self, shard: u32) -> Result<Option<u64>> {
        #[cfg(feature = "applied-key-cache")]
        if let Some(db) = &self.disk {
            return Ok(db.get(warm_key(shard))?.map(|v| {
                let mut bytes = [0u8; 8];
                bytes.copy_from_slice(&v[..8]);
                u64::from_be_bytes(bytes)
            }));
        }
        let _ = shard;
        Ok(None)
    }

    fn set_warmed_through(&self, shard: u32, fragment: u64) -> Result<()> {
        #[cfg(feature = "applied-key-cache")]
        if let Some(db) = &self.disk {
            // Key inserts above skip the RocksDB WAL; flush them first so the
            // cursor never runs ahead of durable keys.
            db.flush()?;
            db.put(warm_key(shard), fragment.to_be_bytes())?;
        }
        let _ = (shard, fragment);
        Ok(())
    }

    fn warm_progress(&self, shard: u32, update: impl FnOnce(&mut WarmProgress)) {
        update(self.metrics.warm.lock().unwrap().entry(shard).or_default());
    }
}

#[cfg(feature = "applied-key-cache")]
fn warm_key(shard: u32) -> Vec<u8> {
    let mut key = WARM_PREFIX.to_vec();
    key.extend_from_slice(&shard.to_be_bytes());
    key
}

#[cfg(feature = "applied-key-cache")]
fn open_disk(dir: &std::path::Path, config: &Config, scope: &[u8]) -> Result<rocksdb::DB> {
    std::fs::create_dir_all(dir)?;
    let db = open_db(dir, config)?;
    match db.get(SCOPE_KEY)? {
        Some(stored) if stored == scope => return Ok(db),
        None if db.iterator(rocksdb::IteratorMode::Start).next().is_none() => {
            db.put(SCOPE_KEY, scope)?;
            db.flush()?;
            return Ok(db);
        }
        // Another (or no recorded) table identity: its keys and warm
        // cursors must never answer for this scope. Wipe and start empty.
        _ => {}
    }
    drop(db);
    rocksdb::DB::destroy(&rocksdb::Options::default(), dir)?;
    std::fs::create_dir_all(dir)?;
    let db = open_db(dir, config)?;
    db.put(SCOPE_KEY, scope)?;
    db.flush()?;
    Ok(db)
}

#[cfg(feature = "applied-key-cache")]
fn open_db(dir: &std::path::Path, config: &Config) -> Result<rocksdb::DB> {
    let mut table = rocksdb::BlockBasedOptions::default();
    table.set_bloom_filter(config.bloom_bits_per_key, false);
    table.set_block_cache(&rocksdb::Cache::new_lru_cache(config.block_cache_bytes));
    table.set_cache_index_and_filter_blocks(true);
    table.set_pin_l0_filter_and_index_blocks_in_cache(true);
    let mut options = rocksdb::Options::default();
    options.create_if_missing(true);
    // Keys are random hashes: point lookups only. OptimizeForPointLookup
    // installs its OWN BlockBasedTableOptions (own cache, no cached/pinned
    // index+filter), so it must run BEFORE ours or it silently replaces the
    // configured block cache, bloom and L0 pinning (live OPTIONS showed
    // cache_index_and_filter_blocks=false, pin_l0...=false).
    options.optimize_for_point_lookup(config.block_cache_bytes as u64 >> 20);
    options.set_block_based_table_factory(&table);
    options.set_max_open_files(256);
    // Live (mapi, ex26): warm keeps flushing 64 MiB memtables into L0 faster
    // than 2 background jobs compact them (L0 at 19 files against the 20-file
    // slowdown trigger, ~2.2 GB pending compaction, 174 write-stall waits).
    // Every point lookup then probes every L0 file's filter/index, so send
    // lookups took ~27-140 ms per key. Give compaction real parallelism.
    options.set_max_background_jobs(8);
    options.set_max_subcompactions(4);
    options.set_level_zero_file_num_compaction_trigger(4);
    Ok(rocksdb::DB::open(&options, dir)?)
}

/// Fragments scanned concurrently by one shard's warm (consumed in order).
const WARM_FRAGMENT_PARALLELISM: usize = 8;

/// IO bounds for the background warm.
#[derive(Clone, Copy, Debug)]
pub struct WarmLimits {
    pub batch_rows: usize,
    pub io_buffer_bytes: u64,
    /// Sustained source bytes per second (0 = unbounded).
    pub bytes_per_second: u64,
}

impl AppliedKeyCache {
    /// Warm one shard from its canonical Turns dataset's key columns, in
    /// ascending fragment order, resuming after the persisted warmed-through
    /// fragment. Fragments are scanned concurrently and applied in order,
    /// under a byte-rate limit. Run it as a background task; it stops at
    /// the end of the snapshot it opened.
    ///
    /// `selected` is the owner's verified selected full body for `shard` and
    /// `dataset` must be opened at exactly its manifest version; both must
    /// match this cache's scope for the shard, or nothing is warmed.
    pub async fn warm(
        self: &std::sync::Arc<Self>,
        shard: u32,
        selected: &crate::annotations::single_body::SelectedBody,
        dataset: &lance::Dataset,
        key_columns: &[String],
        limits: WarmLimits,
        stop: &std::sync::atomic::AtomicBool,
    ) -> Result<()> {
        use futures::{StreamExt, TryStreamExt};
        let (scope, digest) = self.scope(shard)?.clone();
        anyhow::ensure!(
            selected.table == scope.table
                && selected.incarnation == scope.incarnation
                && dataset.version().version == selected.manifest.version,
            "applied-key warm source is not this shard's selected identity"
        );
        if !self.ram_preloaded.load(Relaxed) {
            let cache = std::sync::Arc::clone(self);
            let started = std::time::Instant::now();
            // Forward the caller's stop into the blocking scan, polled every
            // 100 ms, so owner shutdown or lease loss ends it.
            let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let scan_cancel = std::sync::Arc::clone(&cancel);
            // Dropping this future (e.g. a caller's select! branch winning)
            // only detaches the blocking task; cancel it on drop as well.
            struct CancelOnDrop(std::sync::Arc<std::sync::atomic::AtomicBool>);
            impl Drop for CancelOnDrop {
                fn drop(&mut self) {
                    self.0.store(true, Relaxed);
                }
            }
            let _cancel_on_drop = CancelOnDrop(std::sync::Arc::clone(&cancel));
            let mut task = tokio::task::spawn_blocking(move || cache.preload_ram(&scan_cancel));
            let loaded = loop {
                tokio::select! {
                    joined = &mut task => break joined
                        .map_err(|e| anyhow::anyhow!("applied-key RAM preload task: {e}"))??,
                    _ = tokio::time::sleep(std::time::Duration::from_millis(100)) => {
                        if stop.load(Relaxed) { cancel.store(true, Relaxed); }
                    }
                }
            };
            if stop.load(Relaxed) {
                return Ok(());
            }
            eprintln!("{}", serde_json::json!({"operation":"applied_key_ram_preloaded","shard":shard,"loaded":loaded,"seconds":started.elapsed().as_secs_f64()}));
        }
        let resume = self.warmed_through(shard)?;
        let mut fragments: Vec<_> = dataset
            .get_fragments()
            .into_iter()
            .map(|fragment| fragment.metadata().clone())
            .collect();
        fragments.sort_by_key(|fragment| fragment.id);
        let total = fragments.len() as u64;
        let done_before = resume.map_or(0, |through| {
            fragments.iter().filter(|f| f.id <= through).count() as u64
        });
        self.warm_progress(shard, |p| {
            p.fragments_total = total;
            p.fragments_done = done_before;
            p.warmed_through_fragment = resume;
        });
        let started = std::time::Instant::now();
        let mut read_bytes = 0u64;
        // Fragments are scanned WARM_FRAGMENT_PARALLELISM at a time (each is
        // a separate object-store round trip, ~4 s live), but consumed in
        // ascending id order so the persisted warmed-through cursor stays a
        // contiguous prefix and resume semantics are unchanged.
        let pending: Vec<_> = fragments
            .into_iter()
            .filter(|fragment| !resume.is_some_and(|through| fragment.id <= through))
            .collect();
        let digest_ref = &digest;
        let mut scans = futures::stream::iter(pending.into_iter().map(|fragment| async move {
            let id = fragment.id;
            let mut scanner = dataset.scan();
            scanner.project(key_columns)?;
            scanner.with_fragments(vec![fragment]);
            scanner.batch_size(limits.batch_rows);
            scanner.batch_readahead(1);
            scanner.fragment_readahead(1);
            scanner.io_buffer_size(limits.io_buffer_bytes);
            scanner.use_scalar_index(false);
            let mut stream = scanner.try_into_stream().await?;
            let mut keys: Vec<Key> = Vec::new();
            let mut bytes = 0u64;
            while let Some(batch) = stream.try_next().await? {
                if stop.load(Relaxed) {
                    break;
                }
                bytes += batch.get_array_memory_size() as u64;
                keys.extend(batch_keys(digest_ref, &batch, key_columns, 0..batch.num_rows())?);
            }
            anyhow::Ok((id, keys, bytes))
        }))
        .buffered(WARM_FRAGMENT_PARALLELISM);
        while let Some(next) = scans.next().await {
            if stop.load(Relaxed) {
                return Ok(());
            }
            let (id, keys, bytes) = next?;
            // Warm writes only the disk tier, off the async workers: inserting
            // tens of millions of history keys into the bounded RAM LRU held its
            // mutex (plus eviction/compaction) and synchronous RocksDB writes on
            // tokio workers, stalling every send's cache lookup by seconds.
            let rows = keys.len() as u64;
            let cache = std::sync::Arc::clone(self);
            tokio::task::spawn_blocking(move || cache.insert_warm(&keys))
                .await
                .map_err(|e| anyhow::anyhow!("applied-key warm insert task: {e}"))??;
            read_bytes += bytes;
            self.metrics.warm_rows.fetch_add(rows, Relaxed);
            self.metrics.warm_bytes.fetch_add(bytes, Relaxed);
            if limits.bytes_per_second > 0 {
                let due = std::time::Duration::from_secs_f64(
                    read_bytes as f64 / limits.bytes_per_second as f64,
                );
                if let Some(wait) = due.checked_sub(started.elapsed()) {
                    tokio::time::sleep(wait).await;
                }
            }
            self.set_warmed_through(shard, id)?;
            self.metrics.warm_fragments.fetch_add(1, Relaxed);
            self.warm_progress(shard, |p| {
                p.warmed_through_fragment = Some(id);
                p.fragments_done += 1;
                p.rows += rows;
            });
        }
        self.metrics.warm_complete_shards.fetch_add(1, Relaxed);
        self.warm_progress(shard, |p| p.complete = true);
        Ok(())
    }
}
