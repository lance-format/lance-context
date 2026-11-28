//! Lock-free producer counters; `snapshot` derives rates since open.
use std::{
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        Mutex,
    },
    time::{Duration, Instant},
};

use serde::Serialize;

pub struct Metrics {
    opened: Instant,
    fence: Mutex<Option<ActiveFence>>,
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
    applied_waits: AtomicU64,
    applied_wait_failures: AtomicU64,
    applied_wait_nanos: AtomicU64,
    dropped_known: AtomicU64,
    cache_hit: AtomicU64,
    cache_miss: AtomicU64,
    cache_skipped: AtomicU64,
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            opened: Instant::now(),
            fence: Mutex::new(None),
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
            applied_waits: AtomicU64::new(0),
            applied_wait_failures: AtomicU64::new(0),
            applied_wait_nanos: AtomicU64::new(0),
            dropped_known: AtomicU64::new(0),
            cache_hit: AtomicU64::new(0),
            cache_miss: AtomicU64::new(0),
            cache_skipped: AtomicU64::new(0),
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
}

/// The current stage of a serialized producer fence.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FenceStage {
    CommitDrain,
    Applied,
}

/// WAL position of a lane's latest receipt in an active fence.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct FenceReceipt {
    pub bucket: u32,
    pub lane: usize,
    pub index: u64,
    pub stream: uuid::Uuid,
    pub producer: uuid::Uuid,
    pub sequence: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct FenceObservation {
    pub stage: FenceStage,
    pub stage_seconds: f64,
    pub commit_drain_seconds: Option<f64>,
    pub awaiting: Vec<FenceReceipt>,
    /// Waits that failed while other lanes may still be pending.
    pub failed: Vec<FenceReceipt>,
}

struct ActiveFence {
    stage_started: Instant,
    commit_drain: Option<Duration>,
    awaiting: Vec<FenceReceipt>,
    failed: Vec<FenceReceipt>,
}

pub(super) struct ObservedFence<'a>(&'a Metrics);

impl ObservedFence<'_> {
    pub(super) fn applied(&self, awaiting: Vec<FenceReceipt>) {
        let now = Instant::now();
        let mut state = self.0.fence.lock().unwrap();
        let active = state.as_mut().expect("active producer fence");
        active.commit_drain = Some(now.duration_since(active.stage_started));
        active.stage_started = now;
        active.awaiting = awaiting;
    }
}

impl Drop for ObservedFence<'_> {
    fn drop(&mut self) {
        *self.0.fence.lock().unwrap() = None;
    }
}

pub(super) struct Backpressure<'a>(&'a Metrics, Instant);

impl Drop for Backpressure<'_> {
    fn drop(&mut self) {
        self.0
            .backpressure_nanos
            .fetch_add(nanos(self.1.elapsed()), Relaxed);
    }
}

fn nanos(d: Duration) -> u64 {
    d.as_nanos().min(u64::MAX as u128) as u64
}

impl Metrics {
    // The sender lock serializes this guard with every other producer fence.
    pub(super) fn begin_fence(&self) -> ObservedFence<'_> {
        *self.fence.lock().unwrap() = Some(ActiveFence {
            stage_started: Instant::now(),
            commit_drain: None,
            awaiting: Vec::new(),
            failed: Vec::new(),
        });
        ObservedFence(self)
    }

    pub(super) fn applied_finished(&self, bucket: u32, lane: usize, failed: bool) {
        let mut state = self.fence.lock().unwrap();
        let Some(active) = state.as_mut() else { return };
        let Some(position) = active
            .awaiting
            .iter()
            .position(|entry| (entry.bucket, entry.lane) == (bucket, lane))
        else {
            return;
        };
        let receipt = active.awaiting.remove(position);
        if failed {
            active.failed.push(receipt);
        }
    }

    /// Sample an in-flight fence without taking the sender lock.
    pub fn fence_observation(&self) -> Option<FenceObservation> {
        let state = self.fence.lock().unwrap();
        let active = state.as_ref()?;
        Some(FenceObservation {
            stage: if active.commit_drain.is_some() {
                FenceStage::Applied
            } else {
                FenceStage::CommitDrain
            },
            stage_seconds: active.stage_started.elapsed().as_secs_f64(),
            commit_drain_seconds: active.commit_drain.map(|elapsed| elapsed.as_secs_f64()),
            awaiting: active.awaiting.clone(),
            failed: active.failed.clone(),
        })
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
    pub(super) fn committed(&self, d: Duration, bytes: usize, rows: usize) {
        self.records.fetch_add(1, Relaxed);
        self.record_bytes.fetch_add(bytes as u64, Relaxed);
        self.record_rows.fetch_add(rows as u64, Relaxed);
        self.commit_nanos.fetch_add(nanos(d), Relaxed);
        self.commit_max_nanos.fetch_max(nanos(d), Relaxed);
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

    pub(super) fn unproven_skipped(&self, rows: usize) {
        self.cache_skipped.fetch_add(rows as u64, Relaxed);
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
            applied_waits: self.applied_waits.load(Relaxed),
            applied_wait_failures: self.applied_wait_failures.load(Relaxed),
            applied_wait_seconds: secs(&self.applied_wait_nanos),
            dropped_known_rows: self.dropped_known.load(Relaxed),
            cache_hit_turns: self.cache_hit.load(Relaxed),
            cache_miss_turns: self.cache_miss.load(Relaxed),
            cache_skipped_turns: self.cache_skipped.load(Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fence_observation_separates_failed_receipts_from_pending_lanes() {
        let metrics = Metrics::default();
        let first = FenceReceipt {
            bucket: 0,
            lane: 0,
            index: 10,
            stream: uuid::Uuid::nil(),
            producer: uuid::Uuid::from_u128(1),
            sequence: 4,
        };
        let second = FenceReceipt {
            lane: 1,
            index: 12,
            ..first
        };
        let guard = metrics.begin_fence();
        let drain = metrics.fence_observation().unwrap();
        assert_eq!(drain.stage, FenceStage::CommitDrain);
        assert!(drain.commit_drain_seconds.is_none());
        assert!(drain.awaiting.is_empty());

        guard.applied(vec![first, second]);
        metrics.applied_finished(0, 0, true);
        let applied = metrics.fence_observation().unwrap();
        assert_eq!(applied.stage, FenceStage::Applied);
        assert!(applied.commit_drain_seconds.is_some());
        assert_eq!(applied.failed, [first]);
        assert_eq!(applied.awaiting, [second]);

        metrics.applied_finished(0, 1, false);
        assert!(metrics.fence_observation().unwrap().awaiting.is_empty());
        drop(guard);
        assert!(metrics.fence_observation().is_none());
    }
}
