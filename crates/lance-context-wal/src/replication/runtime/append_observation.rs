//! Completed append intervals on one group worker. No payloads or request IDs.
use super::Outcome;
use crate::replication::Applied;
use anyhow::Result;
use serde::Serialize;
use std::time::{Duration, Instant};

/// Same-request, nonoverlapping wall intervals for completed appends only.
/// Concurrent requests overlap. Maxima are not percentiles and cannot be added.
/// Excludes RPC transport, runtime credit admission, reply delivery, and owner
/// staging application. Queued/in-flight work dropped on shutdown is absent;
/// caller cancellation alone does not remove a worker's eventual completion.
#[derive(Clone, Debug, Default, Serialize)]
pub struct AppendIntervals {
    pub completed: u64,
    /// Enqueue to final proposal attempt, including polls and local cap deferral.
    /// For deferred work this includes its earlier refused proposal validation.
    pub queue_micros: u64,
    pub queue_max_micros: u64,
    /// Node::propose: validation, disk reservation, and local Raft proposal.
    pub proposal_micros: u64,
    pub proposal_max_micros: u64,
    /// Proposal return to worker completion: scheduling, local persistence,
    /// replication, quorum commit and WAL application; NOT isolated disk time.
    pub completion_micros: u64,
    pub completion_max_micros: u64,
}

/// Group-local counters sampled under the same observation lock. An accepted
/// sample is the worker result, not evidence that the caller received its ACK.
#[derive(Clone, Debug, Default, Serialize)]
pub struct AppendObservation {
    /// Exact pre-insertion uncommitted-cap refusals retained on this worker.
    pub capacity_deferrals: u64,
    /// Local retries of retained work, without a new client body or request.
    pub capacity_retries: u64,
    /// Retried work durably accepted; not proof the client received its ACK.
    pub capacity_retry_accepted: u64,
    /// One already-admitted data head is waiting; false after worker shutdown.
    pub capacity_waiting: bool,
    pub accepted: AppendIntervals,
    /// Committed as `Applied::Capacity`: refused by the replicated state
    /// (record cap or a full producer-receipt table).
    pub committed_capacity: AppendIntervals,
    /// Committed as `Applied::ProducerFenced` or `Applied::Rejected`.
    pub committed_fenced_or_rejected: AppendIntervals,
    /// Any other committed outcome (producer/source/publisher replies).
    pub committed_other: AppendIntervals,
    pub unknown: AppendIntervals,
    pub proposal_error: AppendIntervals,
}

pub(super) struct AppendTiming {
    pub queued: Instant,
    pub dequeued: Instant,
    pub proposed: Instant,
    pub was_deferred: bool,
}

fn record(total: &mut u64, maximum: &mut u64, elapsed: Duration) {
    let micros = elapsed.as_micros().min(u64::MAX as u128) as u64;
    *total = total.saturating_add(micros);
    *maximum = (*maximum).max(micros);
}

impl AppendObservation {
    pub(super) fn record(
        &mut self,
        timing: AppendTiming,
        finished: Instant,
        result: &Result<Outcome>,
    ) {
        if timing.was_deferred
            && matches!(result, Ok(Outcome::Committed(Applied::Accepted { .. })))
        {
            self.capacity_retry_accepted = self.capacity_retry_accepted.saturating_add(1);
        }
        let intervals = match result {
            Ok(Outcome::Committed(Applied::Accepted { .. })) => &mut self.accepted,
            Ok(Outcome::Committed(Applied::Capacity)) => &mut self.committed_capacity,
            Ok(Outcome::Committed(Applied::ProducerFenced | Applied::Rejected { .. })) => {
                &mut self.committed_fenced_or_rejected
            }
            Ok(Outcome::Committed(_)) => &mut self.committed_other,
            Ok(Outcome::Unknown) => &mut self.unknown,
            Err(_) => &mut self.proposal_error,
        };
        intervals.completed = intervals.completed.saturating_add(1);
        record(
            &mut intervals.queue_micros,
            &mut intervals.queue_max_micros,
            timing.dequeued.duration_since(timing.queued),
        );
        record(
            &mut intervals.proposal_micros,
            &mut intervals.proposal_max_micros,
            timing.proposed.duration_since(timing.dequeued),
        );
        record(
            &mut intervals.completion_micros,
            &mut intervals.completion_max_micros,
            finished.duration_since(timing.proposed),
        );
    }
}
