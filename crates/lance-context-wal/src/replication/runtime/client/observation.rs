//! Fixed-cardinality append execution and data-transport diagnostics.
//! Append execution starts after the complete RPC body is received. Excludes
//! TLS/frame errors, time waiting for transport memory, and reply delivery.
//! A cancelled execution may still commit; none of these counters changes the
//! caller's retry contract.
use super::{Bytes, Outcome, Reply};
use crate::{
    admission::DiskBudgetExhausted,
    replication::{runtime::SubmissionFailure, Applied, ProposalRejection},
};
use anyhow::Result;
use serde::Serialize;
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
};

#[derive(Clone, Copy)]
enum Kind {
    Started,
    Accepted,
    Redirect,
    CommittedCapacity,
    SequenceRejected,
    ProducerFenced,
    LeadershipUnknown,
    DiskBudget,
    RequestCredits,
    ByteCredits,
    QueueUnavailable,
    WorkerStopped,
    NotLeader,
    PendingCapacity,
    RetainedPayload,
    RetainedRecords,
    ExecutionOther,
    Cancelled,
    UnexpectedReply,
    ProposalDropped,
}
const LABELS: [&str; 20] = [
    "started",
    "accepted",
    "redirect",
    "committed_capacity",
    "sequence_rejected",
    "producer_fenced",
    "leadership_unknown",
    "disk_budget",
    "request_credits",
    "byte_credits",
    "queue_unavailable",
    "worker_stopped",
    "not_leader",
    "pending_capacity",
    "retained_payload",
    "retained_records",
    "execution_other",
    "cancelled",
    "unexpected_reply",
    "proposal_dropped",
];

#[derive(Default)]
pub(in crate::replication::runtime) struct Counters {
    outcomes: [AtomicU64; LABELS.len()],
    last_disk_refusal: Mutex<Option<DiskBudgetExhausted>>,
    last_proposal_failure: Mutex<Option<crate::replication::ProposalFailure>>,
    pub(super) execution: super::timing::Counter,
    pub(super) receive_admission: super::timing::Counter,
    pub(super) receive_body: super::timing::Counter,
    pub(super) data_transport: DataTransportCounters,
}

/// Live transport demand, independently sampled rather than an atomic snapshot.
/// Waiting bytes are requested credit; other stages hold actual byte permits.
/// A pending semaphore acquisition may already reserve part of its request.
#[derive(Debug, Clone, Serialize)]
pub struct TransportStageObservation {
    pub requests: u64,
    pub bytes: u64,
}

/// All server data-lane requests, separate from runtime admission and appends.
/// Stage transitions and fields are sampled independently. Reply intervals end
/// on success, error or cancellation; they do not prove a durable/client ACK.
#[derive(Debug, Clone, Serialize)]
pub struct DataTransportObservation {
    pub waiting: TransportStageObservation,
    pub receive: TransportStageObservation,
    pub execute: TransportStageObservation,
    pub send: TransportStageObservation,
    pub reply_send: BTreeMap<&'static str, super::timing::Observation>,
}

#[derive(Clone, Copy)]
pub(super) enum TransportStage {
    Waiting,
    Receive,
    Execute,
    Send,
}

#[derive(Default)]
struct TransportGauge {
    requests: AtomicU64,
    bytes: AtomicU64,
}
impl TransportGauge {
    fn snapshot(&self) -> TransportStageObservation {
        TransportStageObservation {
            requests: self.requests.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
        }
    }
}

#[derive(Default)]
pub(super) struct DataTransportCounters {
    stages: [TransportGauge; 4],
    append_send: super::timing::Counter,
    fetch_send: super::timing::Counter,
}
impl DataTransportCounters {
    pub(super) fn snapshot(&self) -> DataTransportObservation {
        DataTransportObservation {
            waiting: self.stages[TransportStage::Waiting as usize].snapshot(),
            receive: self.stages[TransportStage::Receive as usize].snapshot(),
            execute: self.stages[TransportStage::Execute as usize].snapshot(),
            send: self.stages[TransportStage::Send as usize].snapshot(),
            reply_send: BTreeMap::from([
                ("append", self.append_send.snapshot()),
                ("fetch", self.fetch_send.snapshot()),
            ]),
        }
    }

    pub(super) fn waiting(&self, bytes: usize) -> TransportGuard<'_> {
        let stage = &self.stages[TransportStage::Waiting as usize];
        stage.requests.fetch_add(1, Ordering::Relaxed);
        stage.bytes.fetch_add(bytes as u64, Ordering::Relaxed);
        TransportGuard {
            counters: self,
            stage: TransportStage::Waiting,
            bytes: bytes as u64,
        }
    }

    pub(super) fn reply_send(&self, append: bool) -> super::timing::Guard<'_> {
        if append {
            self.append_send.start()
        } else {
            self.fetch_send.start()
        }
    }
}

pub(super) struct TransportGuard<'a> {
    counters: &'a DataTransportCounters,
    stage: TransportStage,
    bytes: u64,
}
impl TransportGuard<'_> {
    pub(super) fn advance(&mut self, next: TransportStage) {
        self.leave();
        self.stage = next;
        let stage = &self.counters.stages[next as usize];
        stage.requests.fetch_add(1, Ordering::Relaxed);
        stage.bytes.fetch_add(self.bytes, Ordering::Relaxed);
    }

    pub(super) fn shrink(&mut self, remaining: usize) {
        let remaining = remaining as u64;
        self.counters.stages[self.stage as usize]
            .bytes
            .fetch_sub(self.bytes - remaining, Ordering::Relaxed);
        self.bytes = remaining;
    }

    fn leave(&self) {
        let stage = &self.counters.stages[self.stage as usize];
        stage.requests.fetch_sub(1, Ordering::Relaxed);
        stage.bytes.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}
impl Drop for TransportGuard<'_> {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Counters {
    fn increment(&self, kind: Kind) {
        super::super::increment_rejection(&self.outcomes[kind as usize]);
    }
    pub(in crate::replication::runtime) fn snapshot(&self) -> BTreeMap<&'static str, u64> {
        LABELS
            .iter()
            .zip(&self.outcomes)
            .map(|(&label, counter)| (label, counter.load(Ordering::Relaxed)))
            .collect()
    }
    pub(super) fn start(&self) -> Guard<'_> {
        self.increment(Kind::Started);
        Guard {
            counters: self,
            finished: false,
        }
    }
    pub(super) fn last_disk_refusal(&self) -> Option<DiskBudgetExhausted> {
        self.last_disk_refusal.lock().unwrap().clone()
    }
    pub(super) fn last_proposal_failure(&self) -> Option<crate::replication::ProposalFailure> {
        self.last_proposal_failure.lock().unwrap().clone()
    }
}
pub(super) struct Guard<'a> {
    counters: &'a Counters,
    finished: bool,
}
impl Guard<'_> {
    pub(super) fn finish(mut self, result: &Result<(Reply, Bytes)>) {
        let kind = match result {
            Ok((Reply::Redirect { .. }, _)) => Kind::Redirect,
            Ok((Reply::Commit(Outcome::Unknown), _)) => Kind::LeadershipUnknown,
            Ok((Reply::Commit(Outcome::Committed(applied)), _)) => match applied {
                Applied::Accepted { .. } => Kind::Accepted,
                Applied::Capacity => Kind::CommittedCapacity,
                Applied::Rejected { .. } => Kind::SequenceRejected,
                Applied::ProducerFenced => Kind::ProducerFenced,
                _ => Kind::UnexpectedReply,
            },
            Ok(_) => Kind::UnexpectedReply,
            Err(error) => {
                if let Some(failure) = error.downcast_ref::<crate::replication::ProposalFailure>() {
                    *self.counters.last_proposal_failure.lock().unwrap() = Some(failure.clone());
                }
                if let Some(decision) = error.downcast_ref::<DiskBudgetExhausted>() {
                    // Copy the failed decision before its wire reply discards
                    // the byte values. Successful appends never take this lock.
                    *self.counters.last_disk_refusal.lock().unwrap() = Some(decision.clone());
                }
                classify(error)
            }
        };
        self.counters.increment(kind);
        self.finished = true;
    }
}
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.counters.increment(Kind::Cancelled);
        }
    }
}
fn classify(error: &anyhow::Error) -> Kind {
    if error.is::<DiskBudgetExhausted>() {
        Kind::DiskBudget
    } else if let Some(error) = error.downcast_ref::<SubmissionFailure>() {
        match error {
            SubmissionFailure::RequestCredits => Kind::RequestCredits,
            SubmissionFailure::ByteCredits => Kind::ByteCredits,
            SubmissionFailure::QueueUnavailable => Kind::QueueUnavailable,
            SubmissionFailure::WorkerStopped => Kind::WorkerStopped,
        }
    } else if let Some(error) = error.downcast_ref::<ProposalRejection>() {
        match error {
            ProposalRejection::NotLeader => Kind::NotLeader,
            ProposalRejection::PendingCapacity => Kind::PendingCapacity,
            ProposalRejection::RetainedPayload => Kind::RetainedPayload,
            ProposalRejection::RetainedRecords => Kind::RetainedRecords,
        }
    } else if matches!(
        error.downcast_ref::<raft::Error>(),
        Some(raft::Error::ProposalDropped)
    ) {
        Kind::ProposalDropped
    } else {
        Kind::ExecutionOther
    }
}
