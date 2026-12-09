use crate::admission::DiskBudgetExhausted;
use raft_proto::eraftpb::MessageType;
use serde::Serialize;
use std::{collections::BTreeMap, time::Duration};

/// Completed peer steps, including rejected packets. Queue residence starts
/// after runtime credit admission; service covers only Node::step, not poll or
/// persistence. Pending packets and packets dropped before dequeue are absent.
#[derive(Clone, Debug, Default, Serialize)]
pub struct PeerStepObservation {
    pub completed: u64,
    pub failed: u64,
    pub queue_micros: u64,
    pub queue_max_micros: u64,
    pub service_micros: u64,
    pub service_max_micros: u64,
}
impl PeerStepObservation {
    pub(super) fn record(&mut self, queue: Duration, service: Duration, success: bool) {
        self.completed = self.completed.saturating_add(1);
        self.failed = self.failed.saturating_add(u64::from(!success));
        let queue = queue.as_micros().min(u64::MAX as u128) as u64;
        let service = service.as_micros().min(u64::MAX as u128) as u64;
        self.queue_micros = self.queue_micros.saturating_add(queue);
        self.queue_max_micros = self.queue_max_micros.max(queue);
        self.service_micros = self.service_micros.saturating_add(service);
        self.service_max_micros = self.service_max_micros.max(service);
    }
}

/// Fixed message-kind and refusal-stage labels; no request IDs or error text.
pub type PeerSendRejections = BTreeMap<&'static str, BTreeMap<&'static str, u64>>;

pub(super) fn message_kind(kind: MessageType) -> &'static str {
    match kind {
        MessageType::MsgAppend => "MsgAppend",
        MessageType::MsgAppendResponse => "MsgAppendResponse",
        MessageType::MsgHeartbeat => "MsgHeartbeat",
        MessageType::MsgHeartbeatResponse => "MsgHeartbeatResponse",
        MessageType::MsgRequestVote => "MsgRequestVote",
        MessageType::MsgRequestVoteResponse => "MsgRequestVoteResponse",
        MessageType::MsgRequestPreVote => "MsgRequestPreVote",
        MessageType::MsgRequestPreVoteResponse => "MsgRequestPreVoteResponse",
        MessageType::MsgTimeoutNow => "MsgTimeoutNow",
        MessageType::MsgSnapshot => "MsgSnapshot",
        _ => "other",
    }
}

pub(super) fn record_send_rejection(
    counters: &mut PeerSendRejections,
    kind: MessageType,
    stage: &'static str,
) {
    let count = counters
        .entry(message_kind(kind))
        .or_default()
        .entry(stage)
        .or_default();
    *count = count.saturating_add(1);
}

/// Decision-time accounting for the most recent peer disk admission refusal.
/// This remains historical after space is reclaimed; it is not current usage.
#[derive(Clone, Debug, Serialize)]
pub struct PeerDiskRefusal {
    pub group: u64,
    pub from: u64,
    pub budget: DiskBudgetExhausted,
}

/// Bounded, process-lifetime observation of peer refusals. No payloads,
/// error strings or per-request history are retained. Successful steps do not
/// lock or update this observation. Counters saturate instead of wrapping.
#[derive(Clone, Debug, Default, Serialize)]
pub struct PeerRejections {
    /// Runtime outbound refusals by configured destination, kind and stage.
    /// Destination transport admission is reported by peer_destinations instead.
    pub outbound: BTreeMap<u64, PeerSendRejections>,
    pub disk_budget: u64,
    pub other: u64,
    /// Subset of `other`: bounded native persistence admission refused a step.
    pub pending_persistence: u64,
    /// Subset of `pending_persistence`: heartbeat or heartbeat-response packets.
    pub pending_heartbeats: u64,
    pub last_disk_refusal: Option<PeerDiskRefusal>,
}
impl PeerRejections {
    pub(super) fn record(
        &mut self,
        group: u64,
        from: u64,
        kind: MessageType,
        error: &anyhow::Error,
    ) {
        if let Some(budget) = error.downcast_ref::<DiskBudgetExhausted>() {
            self.disk_budget = self.disk_budget.saturating_add(1);
            self.last_disk_refusal = Some(PeerDiskRefusal {
                group,
                from,
                budget: budget.clone(),
            });
        } else {
            self.other = self.other.saturating_add(1);
            if error.is::<super::super::async_persist::PeerPersistenceCapacity>() {
                self.pending_persistence = self.pending_persistence.saturating_add(1);
                if matches!(
                    kind,
                    MessageType::MsgHeartbeat | MessageType::MsgHeartbeatResponse
                ) {
                    self.pending_heartbeats = self.pending_heartbeats.saturating_add(1);
                }
            }
        }
    }
}
