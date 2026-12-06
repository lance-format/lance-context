//! Reusable commit-ack streaming producer for generic turn tables.
//!
//! Callers hand in turns (Arrow batches of the table's `TurnIngestionSpec`
//! body schema). Rows are routed by session bucket into ONE shared turn buffer
//! that spans every shard and lane. The buffer holds a fixed RAM budget charged
//! to the caller's memory pool, spills to a caller-supplied directory (a PVC)
//! when RAM is full, and backpressures `send` when the spill budget is full too.
//!
//! Each lane owns a fixed memory reservation for one in-flight record. A lane
//! pulls turns for its shard until the global `max_rows`/`max_record_bytes`
//! cap is reached, commits them (`x-lance-context-ack: commit`), and pulls again
//! as soon as the commit ACK arrives. Applied outcomes are joined only at
//! `fence()`, which waits `/applied` on every lane touched since the previous
//! fence and returns per-shard Applied cuts. For a pipelined fence, `cut()`
//! records the admission position without waiting and `applied_through(cut)`
//! joins it on another task while `send` keeps feeding lanes.
//!
//! A turn batch larger than the cap goes through the oversize split path: it is
//! cut into cap-sized slices before admission, so it is never rejected for its
//! size and can never wait for buffer space larger than the budget. A single
//! row that still encodes above `max_record_bytes` (or cannot be encoded) cannot
//! be one WAL record; it is dropped with a structured WARN
//! (`streaming_row_dropped`), counted in `dropped_rows`, and saved as Arrow IPC
//! under `<spill_dir>/dropped/` for later re-ingestion, so one bad row never
//! stops the producer.
//!
//! Neither a commit ACK nor a fence result is a source checkpoint; callers
//! decide what an Applied cut means for their own cursor.
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use anyhow::{ensure, Context, Result};
use arrow_array::{RecordBatch, StringArray, UInt32Array};
use bytes::Bytes;
use lance_context_core::annotation_staging::Limits;
use lance_context_wal::{
    placement::Layout,
    replication::runtime::client::payload_memory::{Pool, Reservation},
};

use crate::{
    annotations::{MutationResult, Shard},
    http::{
        annotations::{CommitReply, MutationReply},
        journal::DurableMutationClient,
    },
    turn_ingestion::TurnIngestionSpec,
    TableBinding,
};

mod buffer;
mod capacity;
pub mod key_cache;
mod lane;
mod metrics;
#[cfg(test)]
mod pending_tests;

use buffer::Buffer;
pub use key_cache::AppliedKeyCache;
pub use metrics::{Metrics, MetricsSnapshot};

/// One canonical producer lane of a physical shard.
pub struct Lane {
    pub client: Arc<DurableMutationClient>,
    /// Client-local lane key passed to `commit`/`wait_applied`.
    pub key: usize,
}

/// Lanes and binding for one provisioned physical shard.
pub struct ShardLanes {
    pub binding: TableBinding,
    pub lanes: Vec<Lane>,
}

/// Classifies an error as retryable network ambiguity. Non-transient errors
/// fail the producer; the canonical journal keeps the exact staged intent.
pub type Transient = Arc<dyn Fn(&anyhow::Error) -> bool + Send + Sync>;

pub struct Config {
    pub spec: TurnIngestionSpec,
    pub limits: Limits,
    pub layout: Arc<Layout>,
    pub shards: BTreeMap<u32, ShardLanes>,
    /// Caller pool charged for buffered RAM turns and every lane's fixed slot.
    pub memory: Arc<dyn Pool>,
    /// RAM budget of the shared turn buffer (excludes lane slots).
    pub buffer_ram_bytes: usize,
    /// Spill directory on a PVC; created if absent, owned by this producer.
    pub spill_dir: PathBuf,
    /// Spill byte budget; 0 disables spill (RAM full backpressures directly).
    pub spill_bytes: u64,
    /// Concurrent `/applied` waits at a fence.
    pub applied_parallelism: usize,
    pub transient: Transient,
    /// Optional applied-key cache consulted while splitting turns. One live
    /// producer owns its pending keys; warmup and proof can share the cache.
    pub key_cache: Option<Arc<AppliedKeyCache>>,
    /// Bound of the in-flight (pending) key layer in keys; 0 disables it.
    /// Its RAM is charged to `memory`.
    pub pending_keys: usize,
}

/// Applied outcome of one lane's latest record at a fence. Records on one lane
/// commit in sequence, so its latest Applied index covers all earlier ones; an
/// earlier rejection of the same producer surfaces as HTTP 409.
#[derive(Clone, Debug)]
pub struct LaneApplied {
    pub lane: usize,
    pub records: u64,
    /// Submitted rows, including duplicate keys; not inserted rows.
    pub rows: usize,
    pub reply: MutationReply,
}

/// Per-shard Applied cut joined at a fence.
#[derive(Clone, Debug)]
pub struct AppliedCut {
    pub shard: Shard,
    pub lanes: Vec<LaneApplied>,
}

impl AppliedCut {
    pub fn rejected(&self) -> Option<&LaneApplied> {
        self.lanes
            .iter()
            .find(|lane| lane.reply.completion.result != MutationResult::Applied)
    }
}

/// All shards touched since the previous fence. Untouched shards are absent.
#[derive(Clone, Debug, Default)]
pub struct Fence {
    pub shards: BTreeMap<u32, AppliedCut>,
}

impl Fence {
    pub fn rejected(&self) -> Option<(&AppliedCut, &LaneApplied)> {
        self.shards
            .values()
            .find_map(|cut| cut.rejected().map(|lane| (cut, lane)))
    }
}

/// A position in the shared buffer's admission order, taken by
/// [`StreamingProducer::cut`]. Every turn sent before the cut has an admission
/// sequence at or below `seq`; every later turn has a larger one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Cut {
    pub seq: u64,
}

/// A single row whose encoded record exceeds `max_record_bytes`.
#[derive(Debug)]
pub struct RowExceedsRecord {
    pub shard: u32,
    pub encoded_bytes: usize,
    pub max_record_bytes: usize,
}

impl std::fmt::Display for RowExceedsRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "single turn on shard {} encodes to {} bytes, above max_record_bytes {}",
            self.shard, self.encoded_bytes, self.max_record_bytes
        )
    }
}
impl std::error::Error for RowExceedsRecord {}

/// One committed record on a lane whose applied outcome is not yet joined.
/// `seq` is the lowest buffer seq in the record, so a fence joins exactly the
/// records its cut covers and later commits wait for the next fence.
struct Commit {
    seq: u64,
    reply: CommitReply,
    rows: usize,
    keys: Vec<key_cache::Key>,
}

/// Commits of one lane joined by a fence; `latest` covers all of them.
struct Pending {
    latest: CommitReply,
    records: u64,
    rows: usize,
    // Keys committed since the last fence; resolved to Applied/Rejected there.
    keys: Vec<key_cache::Key>,
}

struct LaneSlot {
    shard: Shard,
    index: usize,
    client: Arc<DurableMutationClient>,
    key: usize,
    pending: Mutex<std::collections::VecDeque<Commit>>,
}

struct Shared {
    spec: TurnIngestionSpec,
    limits: Limits,
    layout: Arc<Layout>,
    tenant: String,
    table: String,
    max_rows: usize,
    max_bytes: usize,
    buffer: Buffer,
    metrics: Arc<Metrics>,
    transient: Transient,
    stop: AtomicBool,
    key_cache: Option<Arc<AppliedKeyCache>>,
    key_columns: Vec<String>,
    /// Group-wide WAL capacity gate shared by all lanes.
    capacity: capacity::Gate,
}

pub struct StreamingProducer {
    shared: Arc<Shared>,
    lanes: Vec<Arc<LaneSlot>>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
    // Serializes send/fence so per-shard buffer order is the caller's order.
    sender: tokio::sync::Mutex<()>,
    // Serializes Applied joins (`fence`, `applied_through`): at most one
    // in flight, so lane pending state is taken by one join at a time.
    joining: tokio::sync::Mutex<()>,
    applied_parallelism: usize,
    _pending_writer: Option<key_cache::PendingWriter>,
}

/// A batch routed, filtered against known keys and split per bucket by
/// [`StreamingProducer::prepare`], awaiting [`StreamingProducer::admit_prepared`].
pub struct PreparedSend {
    dependencies: CommitDependencies,
    parts: Vec<(u32, RecordBatch, Option<Vec<key_cache::Key>>)>,
}

/// Observation of the actual lane commits covering a caller-defined prefix.
#[derive(Default, Clone)]
pub struct CommitDependencies {
    outstanding: BTreeMap<usize, CommitStamp>,
    latest: Option<std::time::Instant>,
    unknown: bool,
}

struct CommitObservation {
    time: std::sync::OnceLock<std::time::Instant>,
    parts: Mutex<(usize, Option<std::time::Instant>)>,
    _charge: Box<dyn Reservation>,
}

type CommitStamp = Arc<CommitObservation>;

impl CommitObservation {
    fn split(&self) {
        self.parts.lock().unwrap().0 += 1;
    }

    fn committed(&self, at: std::time::Instant) {
        let mut parts = self.parts.lock().unwrap();
        assert!(parts.0 > 0);
        parts.0 -= 1;
        parts.1 = Some(parts.1.map_or(at, |previous| previous.max(at)));
        if parts.0 == 0 {
            let _ = self.time.set(parts.1.unwrap());
        }
    }
}

impl CommitDependencies {
    fn include(&mut self, stamp: &CommitStamp) {
        if let Some(time) = stamp.time.get() {
            self.latest = self.latest.max(Some(*time));
        } else {
            self.outstanding.entry(Arc::as_ptr(stamp) as usize).or_insert_with(|| stamp.clone());
        }
    }

    pub fn extend(&mut self, other: Self) {
        self.unknown |= other.unknown;
        self.latest = self.latest.max(other.latest);
        for stamp in other.outstanding.values() {
            self.include(stamp);
        }
    }

    /// Compact completed receipts before capturing a checkpoint snapshot.
    pub fn compact(&mut self) {
        self.outstanding.retain(|_, stamp| match stamp.time.get() {
            Some(time) => {
                self.latest = self.latest.max(Some(*time));
                false
            }
            None => true,
        });
    }

    /// Latest durable commit, or the checkpoint start for already durable or empty output.
    /// Missing legacy provenance or an unfinished receipt yields no usable observation.
    pub fn ready_at(&self, start: std::time::Instant) -> Option<std::time::Instant> {
        if self.unknown { return None; }
        self.outstanding.values().try_fold(self.latest.unwrap_or(start).max(start), |at, stamp| {
            Some(at.max(*stamp.time.get()?))
        })
    }
}

impl PreparedSend {
    /// Rows that survived filtering and will be admitted.
    pub fn num_rows(&self) -> usize {
        self.parts.iter().map(|(_, p, _)| p.num_rows()).sum()
    }
}

impl StreamingProducer {
    /// Reserve every lane's fixed slot, then start one task per lane. Resume
    /// recovered journal intents on the clients before opening.
    pub fn open(config: Config) -> Result<Self> {
        ensure!(
            !config.shards.is_empty(),
            "streaming producer has no shards"
        );
        ensure!(config.applied_parallelism > 0, "zero applied parallelism");
        let first = &config.shards.values().next().unwrap().binding;
        let (tenant, table) = (first.tenant.clone(), first.qualified_table.clone());
        let mut max_rows = usize::MAX;
        let mut max_bytes = usize::MAX;
        for (bucket, shard) in &config.shards {
            let binding = &shard.binding;
            ensure!(
                binding.tenant == tenant && binding.qualified_table == table,
                "streaming shards span table families"
            );
            ensure!(!shard.lanes.is_empty(), "shard {bucket} has no lanes");
            ensure!(
                binding.max_rows > 0 && binding.max_record_bytes > 0,
                "empty request limits"
            );
            config.layout.group_for_bucket(*bucket)?;
            max_rows = max_rows.min(binding.max_rows as usize);
            max_bytes = max_bytes.min(binding.max_record_bytes as usize);
        }
        ensure!(
            config.buffer_ram_bytes >= max_bytes,
            "buffer RAM budget below one record"
        );
        // Claim the cache before opening the spill directory, which can
        // discard leftovers from an earlier producer.
        let pending_writer = if let Some(cache) = &config.key_cache {
            for (bucket, shard) in &config.shards {
                cache.check_binding(*bucket, &shard.binding, &config.spec)?;
            }
            Some(cache.attach_pending_writer(config.memory.clone(), config.pending_keys)?)
        } else {
            None
        };
        let metrics = Arc::new(Metrics::default());
        let buffer = Buffer::new(
            config.memory.clone(),
            config.buffer_ram_bytes,
            config.spill_dir,
            config.spill_bytes,
            metrics.clone(),
        )?;
        for bucket in config.shards.keys() {
            buffer.register(*bucket);
        }
        let key_columns = config.spec.primary_key().to_vec();
        let shared = Arc::new(Shared {
            spec: config.spec,
            limits: config.limits,
            layout: config.layout,
            tenant,
            table,
            max_rows,
            max_bytes,
            buffer,
            metrics,
            transient: config.transient,
            stop: AtomicBool::new(false),
            key_cache: config.key_cache,
            key_columns,
            capacity: capacity::Gate::default(),
        });
        let mut lanes = Vec::new();
        let mut tasks = Vec::new();
        for (bucket, shard) in config.shards {
            for (index, lane) in shard.lanes.into_iter().enumerate() {
                // One committing record (encoded body) plus one prepared
                // next record (gathered rows plus its encoded body).
                let slot_bytes = max_bytes.saturating_mul(4);
                let mut reservation = config
                    .memory
                    .try_reserve(slot_bytes)?
                    .context("lane slot memory unavailable")?;
                ensure!(reservation.bytes() >= slot_bytes, "undersized lane slot");
                reservation.set_backed_bytes(slot_bytes);
                let slot = Arc::new(LaneSlot {
                    shard: Shard { bucket },
                    index,
                    client: lane.client,
                    key: lane.key,
                    pending: Mutex::new(std::collections::VecDeque::new()),
                });
                tasks.push(tokio::spawn(lane::run(
                    shared.clone(),
                    slot.clone(),
                    reservation,
                )));
                lanes.push(slot);
            }
        }
        Ok(Self {
            shared,
            lanes,
            tasks,
            sender: tokio::sync::Mutex::new(()),
            joining: tokio::sync::Mutex::new(()),
            applied_parallelism: config.applied_parallelism,
            _pending_writer: pending_writer,
        })
    }

    pub fn metrics(&self) -> MetricsSnapshot {
        let mut snapshot = self.shared.metrics.snapshot();
        snapshot.capacity_gated = self.shared.capacity_gated();
        if let Some(cache) = &self.shared.key_cache {
            let p = cache.pending_snapshot();
            snapshot.pending_entries = p.pending_entries;
            snapshot.promoted_keys = p.promoted_keys;
            snapshot.cleared_keys = p.cleared_keys;
        }
        snapshot
    }

    /// Route one turn batch into the shared buffer. With a key cache, filter
    /// duplicates before gathering bodies. Wait while both budgets are full.
    pub async fn send(&self, batch: RecordBatch) -> Result<()> {
        let prepared = self.prepare(batch).await?;
        self.admit_prepared(prepared).await
    }

    /// First half of [`send`](Self::send): schema check, routing, per-bucket
    /// known-key filtering and row take. Takes no ordering lock, so many
    /// prepares may run concurrently; the stream order is fixed by the order
    /// of [`admit_prepared`](Self::admit_prepared) calls.
    ///
    /// Two batches prepared concurrently do not see each other's keys as
    /// pending, so a key duplicated across them may be admitted twice. The
    /// owner's dedup stays authoritative and drops it.
    pub async fn prepare(&self, batch: RecordBatch) -> Result<PreparedSend> {
        ensure!(
            batch.schema() == *self.shared.spec.body_schema(),
            "foreign turn body schema"
        );
        use metrics::SendStage;
        let m = &self.shared.metrics;
        m.send_call();
        let t = std::time::Instant::now();
        let routed = self.route(&batch)?;
        m.send_stage(SendStage::Route, t.elapsed());
        // Each key routes to exactly one bucket (scoped digest per bucket), so
        // the per-bucket duplicate lookups are independent: run them
        // concurrently, then admit in bucket order.
        let batch_ref = &batch;
        let known = futures::future::try_join_all(
            routed
                .into_iter()
                .map(|(bucket, rows)| async move {
                    let (rows, keys, deps) = self.drop_known(bucket, batch_ref, rows).await?;
                    anyhow::Ok((bucket, rows, keys, deps))
                }),
        )
        .await?;
        let mut parts = Vec::with_capacity(known.len());
        let mut dependencies = CommitDependencies::default();
        for (bucket, rows, keys, deps) in known {
            dependencies.extend(deps);
            if rows.is_empty() {
                continue;
            }
            let t = std::time::Instant::now();
            let part = arrow_select::take::take_record_batch(&batch, &rows)?;
            m.send_stage(SendStage::Take, t.elapsed());
            parts.push((bucket, part, keys));
        }
        Ok(PreparedSend { parts, dependencies })
    }

    /// Second half of [`send`](Self::send): admit a prepared batch into the
    /// shared buffer under the ordering lock, bucket by bucket. Callers that
    /// pipeline [`prepare`](Self::prepare) must call this in stream order.
    pub async fn admit_prepared(&self, prepared: PreparedSend) -> Result<()> {
        self.admit_with_receipts(prepared, false).await.map(|_| ())
    }

    /// Admit this batch and return its WAL dependencies, including earlier pending duplicates.
    pub async fn admit_tracked(&self, prepared: PreparedSend) -> Result<CommitDependencies> {
        self.admit_with_receipts(prepared, true).await
    }

    async fn admit_with_receipts(&self, prepared: PreparedSend, tracked: bool) -> Result<CommitDependencies> {
        let mut dependencies = prepared.dependencies;
        let _order = self.sender.lock().await;
        for (bucket, part, keys) in prepared.parts {
            self.admit(bucket, part, keys.as_deref(), tracked, &mut dependencies).await?;
        }
        Ok(dependencies)
    }

    /// Drop rows of one routed shard whose scoped key is already in flight
    /// (pending), Applied and proven (applied tiers), or repeats an earlier
    /// row of the same batch. Return retained source row indices and keys
    /// without touching the body columns.
    async fn drop_known(
        &self,
        bucket: u32,
        batch: &RecordBatch,
        rows: UInt32Array,
    ) -> Result<(UInt32Array, Option<Vec<key_cache::Key>>, CommitDependencies)> {
        let Some(cache) = self.shared.key_cache.clone() else {
            return Ok((rows, None, CommitDependencies::default()));
        };
        let t = std::time::Instant::now();
        let keys = cache.routed_keys(bucket, batch, &self.shared.key_columns, rows.values())?;
        let (pending, dependencies) = cache.pending_dependencies(&keys);
        self.shared.metrics.send_stage(metrics::SendStage::Keys, t.elapsed());
        let mut seen = std::collections::HashSet::with_capacity(keys.len());
        let mut drop = vec![false; keys.len()];
        let mut lookup = Vec::new();
        let (mut pending_hits, mut dups) = (0, 0);
        for (i, key) in keys.iter().enumerate() {
            if pending[i] {
                drop[i] = true;
                pending_hits += 1;
            } else if !seen.insert(*key) {
                drop[i] = true;
                dups += 1;
            } else {
                lookup.push(i);
            }
        }
        let probe: Vec<_> = lookup.iter().map(|&i| keys[i]).collect();
        let t = std::time::Instant::now();
        let found = tokio::task::spawn_blocking(move || cache.contains_many(&probe)).await??;
        self.shared.metrics.send_stage(metrics::SendStage::CacheLookup, t.elapsed());
        let applied_hits = found.iter().filter(|hit| **hit).count();
        self.shared
            .metrics
            .cache_lookup(applied_hits + pending_hits, found.len() - applied_hits);
        for (&i, hit) in lookup.iter().zip(found) {
            drop[i] |= hit;
        }
        self.shared
            .metrics
            .key_hits(pending_hits, applied_hits, dups);
        let dropped = pending_hits + applied_hits + dups;
        if dropped == 0 {
            return Ok((rows, Some(keys), dependencies));
        }
        self.shared.metrics.dropped_known(dropped);
        let mut kept_rows = Vec::with_capacity(rows.len() - dropped);
        let mut kept_keys = Vec::with_capacity(kept_rows.capacity());
        for ((&row, key), skip) in rows.values().iter().zip(keys).zip(drop) {
            if !skip {
                kept_rows.push(row);
                kept_keys.push(key);
            }
        }
        Ok((UInt32Array::from(kept_rows), Some(kept_keys), dependencies))
    }

    fn route(&self, batch: &RecordBatch) -> Result<BTreeMap<u32, UInt32Array>> {
        let shared = &self.shared;
        let sessions = batch
            .column_by_name(shared.spec.routing_column())
            .context("routing column absent")?
            .as_any()
            .downcast_ref::<StringArray>()
            .context("invalid routing column")?;
        let mut groups = BTreeMap::<u32, Vec<u32>>::new();
        for row in 0..batch.num_rows() {
            let bucket =
                shared
                    .layout
                    .session_bucket(&shared.tenant, &shared.table, sessions.value(row))?;
            ensure!(
                shared.buffer.has_shard(bucket),
                "turn routed to unconfigured shard {bucket}"
            );
            groups.entry(bucket).or_default().push(row.try_into()?);
        }
        Ok(groups
            .into_iter()
            .map(|(bucket, rows)| (bucket, UInt32Array::from(rows)))
            .collect())
    }

    /// Admit one shard's rows, cutting anything above the record cap into
    /// cap-sized slices first (the oversize split path).
    async fn admit(&self, bucket: u32, part: RecordBatch, keys: Option<&[key_cache::Key]>, tracked: bool, dependencies: &mut CommitDependencies) -> Result<()> {
        let shared = &self.shared;
        let rows = part.num_rows();
        if rows == 0 {
            return Ok(());
        }
        let bytes = part.get_array_memory_size();
        if rows <= shared.max_rows && bytes <= shared.max_bytes {
            return self.admit_slice(bucket, part, keys, tracked, dependencies).await;
        }
        shared.metrics.oversize_turn();
        // Proportional row estimate, then halve until each slice fits.
        let mut offset = 0;
        while offset < rows {
            let mut count = (rows - offset).min(shared.max_rows);
            let slice = loop {
                let slice = part.slice(offset, count);
                if count == 1 || slice_bytes(&slice)? <= shared.max_bytes {
                    break slice;
                }
                count /= 2;
            };
            // Compact so the slice does not retain the whole parent buffer.
            let compact = arrow_select::concat::concat_batches(&slice.schema(), [&slice])?;
            shared.metrics.oversize_slice();
            self.admit_slice(bucket, compact, keys.map(|k| &k[offset..offset + count]), tracked, dependencies).await?;
            offset += count;
        }
        Ok(())
    }

    async fn admit_slice(&self, bucket: u32, part: RecordBatch, keys: Option<&[key_cache::Key]>,
        tracked: bool, dependencies: &mut CommitDependencies) -> Result<()> {
        let stamp = if tracked { self.shared.buffer.commit_stamp()? } else { None };
        if tracked && stamp.is_none() { dependencies.unknown = true; }
        let started = std::time::Instant::now();
        self.shared.buffer.push_tracked(bucket, part, stamp.clone()).await?;
        self.shared.metrics.send_stage(metrics::SendStage::Admit, started.elapsed());
        if let Some(stamp) = &stamp { dependencies.include(stamp); }
        if let (Some(cache), Some(keys)) = (&self.shared.key_cache, keys) {
            let started = std::time::Instant::now();
            cache.add_pending_receipt(keys, stamp)?;
            self.shared.metrics.send_stage(metrics::SendStage::Pending, started.elapsed());
        }
        Ok(())
    }

    /// Wait until every buffered turn is committed, then wait `/applied` on
    /// every lane touched since the previous fence. Returns the per-shard
    /// Applied cuts; a Rejected outcome is returned, not raised, so the caller
    /// decides. Pending state is cleared only for lanes that resolved.
    pub async fn fence(&self) -> Result<Fence> {
        let _order = self.sender.lock().await;
        let cut = Cut {
            seq: self.shared.buffer.last_seq(),
        };
        self.join(cut).await
    }

    /// Record a cut after every turn sent so far, without waiting. Sending
    /// continues immediately; pass the cut to [`Self::applied_through`]
    /// (typically on another task) to join its Applied outcomes.
    pub async fn cut(&self) -> Cut {
        // A send in progress finishes admission before the cut is taken.
        let _order = self.sender.lock().await;
        Cut {
            seq: self.shared.buffer.last_seq(),
        }
    }

    /// Pipelined fence: wait until every turn admitted at or before `cut` is
    /// committed, then join `/applied` on every lane that committed since the
    /// previous join. Does not hold the send path: turns sent after the cut
    /// keep flowing to lanes meanwhile. The result covers at least the cut;
    /// lanes may report a later Applied index (records committed after the
    /// cut on the same lane), which still covers every earlier record of that
    /// lane. Joins are serialized; failures poison the producer as `fence`.
    pub async fn applied_through(&self, cut: Cut) -> Result<Fence> {
        self.join(cut).await
    }

    /// Commit fence: wait until every turn admitted at or before `cut` is
    /// durably committed to the WAL, and return per shard the highest commit
    /// index this cut covers. Does not wait for Applied: source progress may
    /// be acknowledged on WAL commit while dedup/apply runs behind it. The
    /// pending commits stay queued for a later [`Self::applied_through`],
    /// which still stages applied keys and surfaces rejections.
    pub async fn committed_through(&self, cut: Cut) -> Result<BTreeMap<u32, CommitReply>> {
        self.shared.buffer.drained_through(cut.seq).await?;
        anyhow::ensure!(
            self.tasks.iter().all(|task| !task.is_finished()),
            "streaming commit fence: a lane stopped with records possibly uncommitted"
        );
        let mut through = BTreeMap::new();
        for slot in &self.lanes {
            let queue = slot.pending.lock().unwrap();
            if let Some(last) = queue.iter().take_while(|c| c.seq <= cut.seq).last() {
                let entry = through
                    .entry(slot.shard.bucket)
                    .or_insert_with(|| last.reply.clone());
                if last.reply.index > entry.index {
                    *entry = last.reply.clone();
                }
            }
        }
        Ok(through)
    }

    async fn join(&self, cut: Cut) -> Result<Fence> {
        let _join = self.joining.lock().await;
        // Fails if any lane failed a commit (the failure is sticky), so an
        // empty fence never hides failed or uncommitted records.
        let result = self.fence_inner(cut).await;
        // A Rejected record is counted and logged, never poisons the
        // producer: source progress may already be acknowledged on commit,
        // and failing the writer would only stall every later record.
        if let Ok(fence) = &result {
            for applied in fence.shards.values() {
                for lane in applied.lanes.iter().filter(|l| l.reply.completion.result != MutationResult::Applied) {
                    self.shared.metrics.rejected_fence();
                    eprintln!(
                        "{}",
                        serde_json::json!({
                            "operation": "streaming_record_rejected",
                            "bucket": applied.shard.bucket,
                            "lane": lane.lane,
                            "wal_index": lane.reply.completion.index,
                            "result": format!("{:?}", lane.reply.completion.result),
                        })
                    );
                }
            }
        }
        let failed = result.is_err();
        if let Some(cache) = &self.shared.key_cache {
            if failed {
                // A dropped duplicate's original may be unwritten: forget every
                // in-flight key and poison the producer so no checkpoint can
                // advance past it. Replay after restart re-sends.
                cache.clear_pending();
            }
        }
        result
    }

    async fn fence_inner(&self, cut: Cut) -> Result<Fence> {
        self.shared.buffer.drained_through(cut.seq).await?;
        anyhow::ensure!(
            self.tasks.iter().all(|task| !task.is_finished()),
            "streaming fence: a lane stopped with records possibly uncommitted"
        );
        // Take only the commits this cut covers (record seq <= cut.seq).
        // Lanes keep committing after the cut; joining those too would move
        // the fence target forward with every commit, so a fence never ends
        // while commit outruns apply. Per lane, commits are in seq order and
        // the last taken receipt's Applied outcome covers every taken key.
        // On failure the producer is poisoned below.
        let touched: Vec<_> = self
            .lanes
            .iter()
            .filter_map(|slot| {
                let mut queue = slot.pending.lock().unwrap();
                let mut taken: Option<Pending> = None;
                while queue.front().is_some_and(|c| c.seq <= cut.seq) {
                    let c = queue.pop_front().unwrap();
                    match taken.as_mut() {
                        Some(p) => {
                            p.latest = c.reply;
                            p.records += 1;
                            p.rows += c.rows;
                            p.keys.extend(c.keys);
                        }
                        None => {
                            taken = Some(Pending {
                                latest: c.reply,
                                records: 1,
                                rows: c.rows,
                                keys: c.keys,
                            })
                        }
                    }
                }
                drop(queue);
                taken.map(|p| (slot.clone(), p))
            })
            .collect();
        use futures::StreamExt;
        // Bound active /applied RPCs, not whole retry loops (as #1048): a lane
        // backing off between retries releases its permit, so lanes of other
        // buckets are polled instead of queueing behind one bucket's waits.
        let permits = tokio::sync::Semaphore::new(self.applied_parallelism.max(1));
        let permits = &permits;
        let results: Vec<Result<(Arc<LaneSlot>, Vec<key_cache::Key>, LaneApplied)>> =
            touched.into_iter().map(|(slot, pending)| {
                let shared = self.shared.clone();
                async move {
                    let Pending {
                        latest,
                        records,
                        rows,
                        keys,
                    } = pending;
                    let started = std::time::Instant::now();
                    let reply = lane::retry(&shared, || async {
                        let _permit = permits.acquire().await?;
                        slot.client.wait_applied(slot.key, &latest).await
                    })
                    .await;
                    shared
                        .metrics
                        .applied_wait(started.elapsed(), reply.is_ok());
                    let reply = reply?;
                    Ok((
                        slot.clone(),
                        keys,
                        LaneApplied {
                            lane: slot.index,
                            records,
                            rows,
                            reply,
                        },
                    ))
                }
            })
            .collect::<futures::stream::FuturesUnordered<_>>()
            .collect()
            .await;
        let mut fence = Fence::default();
        let mut resolved = Vec::new();
        let mut first_error = None;
        for result in results {
            match result {
                Ok(ok) => resolved.push(ok),
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        if let Some(error) = first_error {
            // A 409 prior_request_rejected or any wait failure: no key from
            // this fence's lanes may become a skip. The taken keys are
            // dropped with `resolved`; drop keys committed since too, and
            // poison the producer so no later fence, empty or not, reports
            // success over the unresolved prefix.
            for slot in &self.lanes {
                for commit in slot.pending.lock().unwrap().iter_mut() {
                    commit.keys.clear();
                }
            }
            self.shared
                .buffer
                .fail(error.context("streaming fence: applied wait failed"));
            return Err(self.shared.buffer.failure());
        }
        let mut cache_updates = Vec::new();
        for (slot, keys, applied) in resolved {
            let applied_ok = applied.reply.completion.result == MutationResult::Applied;
            cache_updates.push((
                slot.shard.bucket,
                applied.reply.completion.index,
                keys,
                applied_ok,
            ));
            fence
                .shards
                .entry(slot.shard.bucket)
                .or_insert_with(|| AppliedCut {
                    shard: slot.shard,
                    lanes: Vec::new(),
                })
                .lanes
                .push(applied);
        }
        // The cut is recorded above and is returned regardless. The cache is
        // best-effort: a failed update cannot lose this fence's cut, but any
        // failure permanently fails the producer and no later fence can
        // report success over it. Applied keys are only STAGED here; they
        // become skips via `AppliedKeyCache::prove` once a selected full body
        // covers their WAL index. A non-Applied outcome stages nothing.
        if let Some(cache) = self.shared.key_cache.clone() {
            let update = (|| -> Result<()> {
                for (bucket, index, keys, applied_ok) in cache_updates {
                    if applied_ok {
                        cache.stage_applied(bucket, index, keys)?;
                    } else {
                        // Inserted at commit-ack; a Rejected record must
                        // not be skipped on replay.
                        cache.remove(&keys)?;
                        self.shared.metrics.unproven_skipped(keys.len());
                    }
                }
                Ok(())
            })();
            if let Err(error) = update {
                self.shared
                    .buffer
                    .fail(error.context("streaming fence: key cache update failed"));
            }
        }
        for cut in fence.shards.values_mut() {
            cut.lanes.sort_by_key(|lane| lane.lane);
        }
        Ok(fence)
    }

    /// Stop lanes after their current record and return the canonical clients
    /// for shutdown. Buffered, uncommitted turns are dropped (spill files too):
    /// call `fence` first for a clean stop.
    pub async fn close(mut self) -> Result<Vec<Arc<DurableMutationClient>>> {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.buffer.close();
        let mut first_error = None;
        for task in self.tasks.drain(..) {
            if let Err(error) = task.await {
                first_error.get_or_insert_with(|| anyhow::anyhow!("lane task: {error}"));
            }
        }
        self.shared.buffer.clear_spill();
        if let Some(error) = first_error {
            return Err(error);
        }
        Ok(self.lanes.iter().map(|slot| slot.client.clone()).collect())
    }
}

impl Drop for StreamingProducer {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.buffer.close();
    }
}

fn slice_bytes(batch: &RecordBatch) -> Result<usize> {
    let mut bytes = 0usize;
    for column in batch.columns() {
        bytes = bytes.saturating_add(column.to_data().get_slice_memory_size()?);
    }
    Ok(bytes)
}

fn encode(shared: &Shared, shard: Shard, body: &RecordBatch) -> Result<Bytes> {
    let batch = crate::annotations::single_body::batch(&shared.spec, &shared.limits, shard, body)?;
    let mut out = Vec::new();
    let mut writer = arrow_ipc::writer::FileWriter::try_new(&mut out, batch.schema().as_ref())?;
    writer.write(&batch)?;
    writer.finish()?;
    drop(writer);
    Ok(Bytes::from(out))
}

const BACKOFF_MIN: Duration = Duration::from_millis(100);
const BACKOFF_MAX: Duration = Duration::from_secs(5);
