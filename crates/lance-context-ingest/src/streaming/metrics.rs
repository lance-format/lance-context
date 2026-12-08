//! Lock-free producer counters; `snapshot` derives rates since open.
use std::{
    sync::atomic::{AtomicU64, Ordering::Relaxed},
    time::{Duration, Instant},
};

use serde::Serialize;

/// Producer `send` stages, timed separately to locate pre-lane cost.
#[derive(Clone, Copy, Debug)]
pub enum SendStage {
    Route,
    Keys,
    CacheLookup,
    Take,
    Admit,
    Pending,
}

/// Primary boundary of a successful pull; capacity boundaries take precedence
/// over the coalescing release condition recorded in `PullSnapshot`.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PullReason {
    RowCap,
    BackingByteCap,
    SpillRowBoundary,
    Drain,
    HeadAge,
    ReadyHalfFill,
}

const PULL_REASONS: [PullReason; 6] = [
    PullReason::RowCap,
    PullReason::BackingByteCap,
    PullReason::SpillRowBoundary,
    PullReason::Drain,
    PullReason::HeadAge,
    PullReason::ReadyHalfFill,
];

#[derive(Default)]
struct PullCounters {
    pulls: AtomicU64,
    rows: AtomicU64,
    backing_bytes: AtomicU64,
}

#[derive(Clone, Debug, Serialize)]
pub struct PullTotalsSnapshot {
    pub reason: PullReason,
    pub pulls: u64,
    pub rows: u64,
    /// Sum of retained entry backing sizes, not encoded WAL bytes or unique allocations.
    pub backing_bytes: u64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct PullSnapshot {
    pub reason: PullReason,
    pub rows: usize,
    pub backing_bytes: usize,
    pub max_rows: usize,
    pub max_backing_bytes: usize,
    pub draining: bool,
    pub head_age_seconds: f64,
    pub queued_entries_before: usize,
    pub queued_entries_after: usize,
    /// Exact pre-pull totals only when the existing coalescing check computed them.
    /// None means unknown, not zero; no extra queue traversal is performed.
    pub ready_rows: Option<usize>,
    pub ready_backing_bytes: Option<usize>,
    pub remaining_head_rows: Option<usize>,
    pub remaining_head_backing_bytes: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CommittedRecordSnapshot {
    pub stream: uuid::Uuid,
    pub producer: uuid::Uuid,
    pub sequence: u64,
    pub bucket: u32,
    pub wal_index: u64,
    pub admission_min_seq: u64,
    /// This encoded part may be smaller than its pull after prepare splits it.
    pub rows: usize,
    pub encoded_bytes: usize,
    pub pull: PullSnapshot,
}

pub struct Metrics {
    opened: Instant,
    buffer_ram_bytes: AtomicU64,
    buffer_spill_bytes: AtomicU64,
    turns_buffered: AtomicU64,
    spilled_entries: AtomicU64,
    spilled_bytes_total: AtomicU64,
    spill_errors: AtomicU64,
    backpressure_waits: AtomicU64,
    backpressure_nanos: AtomicU64,
    lane_idle_nanos: AtomicU64,
    records: AtomicU64,
    record_bytes: AtomicU64,
    record_rows: AtomicU64,
    commit_nanos: AtomicU64,
    commit_max_nanos: AtomicU64,
    retries: AtomicU64,
    oversize_turns: AtomicU64,
    oversize_slices: AtomicU64,
    dropped_rows: AtomicU64,
    applied_waits: AtomicU64,
    applied_wait_failures: AtomicU64,
    applied_wait_nanos: AtomicU64,
    dropped_known: AtomicU64,
    cache_hit: AtomicU64,
    cache_miss: AtomicU64,
    cache_skipped: AtomicU64,
    rejected_fences: AtomicU64,
    pending_hit: AtomicU64,
    applied_hit: AtomicU64,
    batch_dup: AtomicU64,
    send_route_nanos: AtomicU64,
    send_keys_nanos: AtomicU64,
    send_cache_lookup_nanos: AtomicU64,
    send_take_nanos: AtomicU64,
    send_admit_nanos: AtomicU64,
    send_pending_nanos: AtomicU64,
    send_calls: AtomicU64,
    backpressure_max_nanos: AtomicU64,
    capacity_refusals: AtomicU64,
    capacity_rejections: AtomicU64,
    capacity_wait_nanos: AtomicU64,
    disk_refusals: AtomicU64,
    commit_failures: AtomicU64,
    pull_counts: [PullCounters; 6],
    /// lane index -> (bucket, in-flight records, oldest in-flight start, last WAL commit).
    lanes: std::sync::Mutex<std::collections::BTreeMap<
        usize,
        (u32, u64, Option<Instant>, Option<CommittedRecordSnapshot>),
    >>,
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            opened: Instant::now(),
            buffer_ram_bytes: AtomicU64::new(0),
            buffer_spill_bytes: AtomicU64::new(0),
            turns_buffered: AtomicU64::new(0),
            spilled_entries: AtomicU64::new(0),
            spilled_bytes_total: AtomicU64::new(0),
            spill_errors: AtomicU64::new(0),
            backpressure_waits: AtomicU64::new(0),
            backpressure_nanos: AtomicU64::new(0),
            lane_idle_nanos: AtomicU64::new(0),
            records: AtomicU64::new(0),
            record_bytes: AtomicU64::new(0),
            record_rows: AtomicU64::new(0),
            commit_nanos: AtomicU64::new(0),
            commit_max_nanos: AtomicU64::new(0),
            retries: AtomicU64::new(0),
            oversize_turns: AtomicU64::new(0),
            oversize_slices: AtomicU64::new(0),
            dropped_rows: AtomicU64::new(0),
            applied_waits: AtomicU64::new(0),
            applied_wait_failures: AtomicU64::new(0),
            applied_wait_nanos: AtomicU64::new(0),
            dropped_known: AtomicU64::new(0),
            cache_hit: AtomicU64::new(0),
            cache_miss: AtomicU64::new(0),
            cache_skipped: AtomicU64::new(0),
            rejected_fences: AtomicU64::new(0),
            pending_hit: AtomicU64::new(0),
            applied_hit: AtomicU64::new(0),
            batch_dup: AtomicU64::new(0),
            send_route_nanos: AtomicU64::new(0),
            send_keys_nanos: AtomicU64::new(0),
            send_cache_lookup_nanos: AtomicU64::new(0),
            send_take_nanos: AtomicU64::new(0),
            send_admit_nanos: AtomicU64::new(0),
            send_pending_nanos: AtomicU64::new(0),
            send_calls: AtomicU64::new(0),
            backpressure_max_nanos: AtomicU64::new(0),
            capacity_refusals: AtomicU64::new(0),
            capacity_rejections: AtomicU64::new(0),
            capacity_wait_nanos: AtomicU64::new(0),
            disk_refusals: AtomicU64::new(0),
            commit_failures: AtomicU64::new(0),
            pull_counts: std::array::from_fn(|_| PullCounters::default()),
            lanes: Default::default(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct MetricsSnapshot {
    pub buffer_ram_bytes: u64,
    pub buffer_spill_bytes: u64,
    pub turns_buffered: u64,
    pub spilled_entries: u64,
    pub spilled_bytes_total: u64,
    pub spill_errors: u64,
    pub backpressure_waits: u64,
    pub backpressure_seconds: f64,
    /// Summed over lanes: time a lane waited for turns of its shard.
    pub lane_idle_seconds: f64,
    pub records: u64,
    pub records_per_second: f64,
    pub bytes_per_record: f64,
    pub rows_per_record: f64,
    pub commit_ack_seconds: f64,
    pub commit_ack_max_seconds: f64,
    pub retries: u64,
    pub oversize_turns: u64,
    pub oversize_slices: u64,
    /// Rows that could not become a WAL record and were dropped.
    pub dropped_rows: u64,
    pub applied_waits: u64,
    pub applied_wait_failures: u64,
    pub applied_wait_seconds: f64,
    /// Rows dropped before buffering because the key was already known.
    pub dropped_known_rows: u64,
    /// Applied-key cache lookups of this producer's turns.
    pub cache_hit_turns: u64,
    pub cache_miss_turns: u64,
    /// Turns whose keys were never offered to the cache (non-Applied outcome).
    pub cache_skipped_turns: u64,
    /// Fences that found a committed record Rejected by its owner.
    pub rejected_fences: u64,
    /// Turns dropped because their key was in flight (pending layer).
    pub pending_hit_turns: u64,
    /// Turns dropped because their key was Applied and proven.
    pub applied_hit_turns: u64,
    /// Turns dropped as repeats of an earlier row of the same send batch.
    pub batch_duplicate_turns: u64,
    pub send_route_seconds: f64,
    pub send_keys_seconds: f64,
    pub send_cache_lookup_seconds: f64,
    pub send_take_seconds: f64,
    pub send_admit_seconds: f64,
    pub send_pending_seconds: f64,
    pub send_calls: u64,
    /// Filled by the producer from its key cache.
    pub pending_entries: u64,
    pub promoted_keys: u64,
    pub cleared_keys: u64,
    pub backpressure_max_seconds: f64,
    /// Mean WAL append (commit-ack) latency, including retries.
    pub append_latency_mean_seconds: f64,
    /// Owner refused the append because the WAL group is full
    /// (`Applied::Capacity` / committed_capacity). Usually means retirement stalled.
    pub committed_capacity_refusals: u64,
    /// Not submitted: WAL disk budget exhausted.
    pub disk_budget_refusals: u64,
    /// Every WAL capacity refusal of an append or applied wait
    /// (`wal_capacity`, `request_capacity`, `wal_disk_capacity`).
    pub capacity_rejections: u64,
    /// Summed over lanes: time spent waiting at the WAL capacity gate.
    pub capacity_wait_seconds: f64,
    /// The capacity gate is closed right now (lanes backing off).
    pub capacity_gated: bool,
    /// Appends that failed terminally (lane poisoned).
    pub commit_failures: u64,
    /// Lanes with a record in flight right now.
    pub lanes_in_flight: u64,
    pub lanes: Vec<LaneSnapshot>,
    /// Successful pulls, before encoding/commit; these are not committed record counts.
    pub pulls_by_reason: Vec<PullTotalsSnapshot>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LaneSnapshot {
    pub lane: usize,
    pub bucket: u32,
    pub in_flight: u64,
    /// Age of the in-flight append, if any.
    pub in_flight_seconds: f64,
    /// Bounded latest WAL commit for this existing lane-index metrics key.
    /// Multiple buckets may share that index: join using the record's bucket,
    /// producer and sequence, never the outer LaneSnapshot bucket.
    pub last_committed_record: Option<CommittedRecordSnapshot>,
}

pub(super) struct InFlight<'a>(&'a Metrics, usize);
impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        let mut lanes = self.0.lanes.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(l) = lanes.get_mut(&self.1) {
            l.1 = l.1.saturating_sub(1);
            if l.1 == 0 {
                l.2 = None;
            }
        }
    }
}

pub(super) struct Backpressure<'a>(&'a Metrics, Instant);

impl Drop for Backpressure<'_> {
    fn drop(&mut self) {
        let n = nanos(self.1.elapsed());
        self.0.backpressure_nanos.fetch_add(n, Relaxed);
        self.0.backpressure_max_nanos.fetch_max(n, Relaxed);
    }
}

fn nanos(d: Duration) -> u64 {
    d.as_nanos().min(u64::MAX as u128) as u64
}

impl Metrics {
    pub fn send_stage(&self, stage: SendStage, elapsed: std::time::Duration) {
        let n = elapsed.as_nanos().min(u64::MAX as u128) as u64;
        match stage {
            SendStage::Route => &self.send_route_nanos,
            SendStage::Keys => &self.send_keys_nanos,
            SendStage::CacheLookup => &self.send_cache_lookup_nanos,
            SendStage::Take => &self.send_take_nanos,
            SendStage::Admit => &self.send_admit_nanos,
            SendStage::Pending => &self.send_pending_nanos,
        }
        .fetch_add(n, Relaxed);
    }

    pub fn send_call(&self) {
        self.send_calls.fetch_add(1, Relaxed);
    }

    pub(super) fn buffered(&self, ram: usize, spill: u64, turns: usize) {
        self.buffer_ram_bytes.store(ram as u64, Relaxed);
        self.buffer_spill_bytes.store(spill, Relaxed);
        self.turns_buffered.store(turns as u64, Relaxed);
    }
    pub(super) fn spilled(&self, bytes: u64) {
        self.spilled_entries.fetch_add(1, Relaxed);
        self.spilled_bytes_total.fetch_add(bytes, Relaxed);
    }
    pub(super) fn spill_error(&self) {
        self.spill_errors.fetch_add(1, Relaxed);
    }
    pub(super) fn backpressure(&self) -> Backpressure<'_> {
        self.backpressure_waits.fetch_add(1, Relaxed);
        Backpressure(self, Instant::now())
    }
    pub(super) fn lane_idle(&self, d: Duration) {
        self.lane_idle_nanos.fetch_add(nanos(d), Relaxed);
    }
    pub(super) fn pulled(&self, pull: &PullSnapshot) {
        let count = &self.pull_counts[pull.reason as usize];
        count.pulls.fetch_add(1, Relaxed);
        count.rows.fetch_add(pull.rows as u64, Relaxed);
        count.backing_bytes.fetch_add(pull.backing_bytes as u64, Relaxed);
    }
    pub(super) fn committed_record(&self, lane: usize, record: CommittedRecordSnapshot) {
        let mut lanes = self.lanes.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(state) = lanes.get_mut(&lane) {
            state.3 = Some(record);
        }
    }
    pub(super) fn committed(&self, d: Duration, bytes: usize, rows: usize) {
        self.records.fetch_add(1, Relaxed);
        self.record_bytes.fetch_add(bytes as u64, Relaxed);
        self.record_rows.fetch_add(rows as u64, Relaxed);
        self.commit_nanos.fetch_add(nanos(d), Relaxed);
        self.commit_max_nanos.fetch_max(nanos(d), Relaxed);
    }
    pub(super) fn in_flight(&self, lane: usize, bucket: u32) -> InFlight<'_> {
        let mut lanes = self.lanes.lock().unwrap_or_else(|p| p.into_inner());
        let l = lanes.entry(lane).or_insert((bucket, 0, None, None));
        l.0 = bucket;
        l.1 += 1;
        l.2.get_or_insert_with(Instant::now);
        InFlight(self, lane)
    }
    /// Classify a failed append attempt (metrics only).
    pub(super) fn append_error(&self, error: &anyhow::Error) {
        match error
            .chain()
            .find_map(|c| c.downcast_ref::<crate::AppendFailure>())
        {
            Some(crate::AppendFailure::Capacity) => {
                self.capacity_refusals.fetch_add(1, Relaxed);
            }
            Some(crate::AppendFailure::DiskBudgetNotSubmitted) => {
                self.disk_refusals.fetch_add(1, Relaxed);
            }
            Some(_) => {}
            None => {
                // HTTP owner path: the refusal arrives as a coded response.
                let text = format!("{error:#}");
                if text.contains("committed_capacity") || text.contains("wal_capacity") {
                    self.capacity_refusals.fetch_add(1, Relaxed);
                } else if text.contains("wal_disk_capacity") {
                    self.disk_refusals.fetch_add(1, Relaxed);
                }
            }
        }
    }
    pub(super) fn capacity_rejection(&self) {
        self.capacity_rejections.fetch_add(1, Relaxed);
    }
    pub(super) fn capacity_wait(&self, d: std::time::Duration) {
        self.capacity_wait_nanos.fetch_add(nanos(d), Relaxed);
    }
    pub(super) fn commit_failed(&self) {
        self.commit_failures.fetch_add(1, Relaxed);
    }
    pub(super) fn retry(&self) {
        self.retries.fetch_add(1, Relaxed);
    }
    pub(super) fn oversize_turn(&self) {
        self.oversize_turns.fetch_add(1, Relaxed);
    }
    pub(super) fn oversize_slice(&self) {
        self.oversize_slices.fetch_add(1, Relaxed);
    }
    pub(super) fn dropped_row(&self) {
        self.dropped_rows.fetch_add(1, Relaxed);
    }
    pub(super) fn applied_wait(&self, d: Duration, ok: bool) {
        self.applied_waits.fetch_add(1, Relaxed);
        self.applied_wait_failures
            .fetch_add(u64::from(!ok), Relaxed);
        self.applied_wait_nanos.fetch_add(nanos(d), Relaxed);
    }
    pub(super) fn cache_lookup(&self, hits: usize, misses: usize) {
        self.cache_hit.fetch_add(hits as u64, Relaxed);
        self.cache_miss.fetch_add(misses as u64, Relaxed);
    }

    pub(super) fn rejected_fence(&self) {
        self.rejected_fences.fetch_add(1, Relaxed);
    }

    pub(super) fn unproven_skipped(&self, rows: usize) {
        self.cache_skipped.fetch_add(rows as u64, Relaxed);
    }

    pub(super) fn key_hits(&self, pending: usize, applied: usize, dup: usize) {
        self.pending_hit.fetch_add(pending as u64, Relaxed);
        self.applied_hit.fetch_add(applied as u64, Relaxed);
        self.batch_dup.fetch_add(dup as u64, Relaxed);
    }

    pub(super) fn dropped_known(&self, rows: usize) {
        self.dropped_known.fetch_add(rows as u64, Relaxed);
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
        let secs = |a: &AtomicU64| a.load(Relaxed) as f64 / 1e9;
        let records = self.records.load(Relaxed);
        let per = |a: &AtomicU64| {
            if records == 0 {
                0.0
            } else {
                a.load(Relaxed) as f64 / records as f64
            }
        };
        let elapsed = self.opened.elapsed().as_secs_f64().max(1e-9);
        MetricsSnapshot {
            buffer_ram_bytes: self.buffer_ram_bytes.load(Relaxed),
            buffer_spill_bytes: self.buffer_spill_bytes.load(Relaxed),
            turns_buffered: self.turns_buffered.load(Relaxed),
            spilled_entries: self.spilled_entries.load(Relaxed),
            spilled_bytes_total: self.spilled_bytes_total.load(Relaxed),
            spill_errors: self.spill_errors.load(Relaxed),
            backpressure_waits: self.backpressure_waits.load(Relaxed),
            backpressure_seconds: secs(&self.backpressure_nanos),
            lane_idle_seconds: secs(&self.lane_idle_nanos),
            records,
            records_per_second: records as f64 / elapsed,
            bytes_per_record: per(&self.record_bytes),
            rows_per_record: per(&self.record_rows),
            commit_ack_seconds: secs(&self.commit_nanos),
            commit_ack_max_seconds: secs(&self.commit_max_nanos),
            retries: self.retries.load(Relaxed),
            oversize_turns: self.oversize_turns.load(Relaxed),
            oversize_slices: self.oversize_slices.load(Relaxed),
            dropped_rows: self.dropped_rows.load(Relaxed),
            applied_waits: self.applied_waits.load(Relaxed),
            applied_wait_failures: self.applied_wait_failures.load(Relaxed),
            applied_wait_seconds: secs(&self.applied_wait_nanos),
            dropped_known_rows: self.dropped_known.load(Relaxed),
            cache_hit_turns: self.cache_hit.load(Relaxed),
            cache_miss_turns: self.cache_miss.load(Relaxed),
            cache_skipped_turns: self.cache_skipped.load(Relaxed),
            rejected_fences: self.rejected_fences.load(Relaxed),
            pending_hit_turns: self.pending_hit.load(Relaxed),
            applied_hit_turns: self.applied_hit.load(Relaxed),
            batch_duplicate_turns: self.batch_dup.load(Relaxed),
            send_route_seconds: self.send_route_nanos.load(Relaxed) as f64 / 1e9,
            send_keys_seconds: self.send_keys_nanos.load(Relaxed) as f64 / 1e9,
            send_cache_lookup_seconds: self.send_cache_lookup_nanos.load(Relaxed) as f64 / 1e9,
            send_take_seconds: self.send_take_nanos.load(Relaxed) as f64 / 1e9,
            send_admit_seconds: self.send_admit_nanos.load(Relaxed) as f64 / 1e9,
            send_pending_seconds: self.send_pending_nanos.load(Relaxed) as f64 / 1e9,
            send_calls: self.send_calls.load(Relaxed),
            pending_entries: 0,
            promoted_keys: 0,
            cleared_keys: 0,
            backpressure_max_seconds: secs(&self.backpressure_max_nanos),
            append_latency_mean_seconds: per(&self.commit_nanos) / 1e9,
            committed_capacity_refusals: self.capacity_refusals.load(Relaxed),
            disk_budget_refusals: self.disk_refusals.load(Relaxed),
            capacity_rejections: self.capacity_rejections.load(Relaxed),
            capacity_wait_seconds: secs(&self.capacity_wait_nanos),
            capacity_gated: false,
            commit_failures: self.commit_failures.load(Relaxed),
            lanes_in_flight: 0,
            lanes: Vec::new(),
            pulls_by_reason: PULL_REASONS
                .iter()
                .map(|&reason| {
                    let count = &self.pull_counts[reason as usize];
                    PullTotalsSnapshot {
                        reason,
                        pulls: count.pulls.load(Relaxed),
                        rows: count.rows.load(Relaxed),
                        backing_bytes: count.backing_bytes.load(Relaxed),
                    }
                })
                .collect(),
        }
        .with_lanes(self)
    }
}

impl MetricsSnapshot {
    fn with_lanes(mut self, m: &Metrics) -> Self {
        let lanes = m.lanes.lock().unwrap_or_else(|p| p.into_inner());
        self.lanes = lanes
            .iter()
            .map(|(&lane, (bucket, in_flight, since, record))| LaneSnapshot {
                lane,
                bucket: *bucket,
                in_flight: *in_flight,
                in_flight_seconds: since.map_or(0.0, |t| t.elapsed().as_secs_f64()),
                last_committed_record: record.clone(),
            })
            .collect();
        self.lanes_in_flight = self.lanes.iter().filter(|l| l.in_flight > 0).count() as u64;
        self
    }
}
