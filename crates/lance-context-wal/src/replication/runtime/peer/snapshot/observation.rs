//! Latest actual outgoing transfer per configured destination. The destination
//! permit serializes its groups; this is bounded observation, not transfer history.
use super::*;
use std::time::Instant;

#[derive(Clone, Debug)]
#[cfg_attr(feature = "service", derive(serde::Serialize))]
pub struct TransferObservation {
    pub group: u64,
    pub to: u64,
    pub term: u64,
    pub index: u64,
    /// Local to this runtime and group. It is not a request or publication ID.
    pub attempt: u64,
    pub metadata_bytes: u64,
    pub payload_bytes: u64,
    pub incremental: bool,
    /// False until the receiver has selected a transfer mode.
    pub admitted: bool,
    pub phase: &'static str,
    pub phase_elapsed_ms: u64,
    /// Payload bytes written to the stream; excludes metadata and manifests.
    pub payload_transferred_bytes: u64,
    /// Bytes selected from the receiver baseline, verified before durable ACK.
    pub payload_reused_bytes: u64,
    pub started_ago_ms: u64,
    /// Running elapsed time, or the fixed duration of a completed transfer.
    pub elapsed_ms: u64,
    /// None while running; true only after the remote durable installation ACK.
    /// Raft can still ignore the subsequent feedback if its term has changed.
    pub delivered: Option<bool>,
}

pub(super) struct Transfer {
    observation: TransferObservation,
    started: Instant,
    finished: Option<Instant>,
    phase_started: Instant,
}

/// Active authenticated receives only; bounded by the existing connection limit.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "service", derive(serde::Serialize))]
pub struct ReceiveObservation {
    pub group: u64,
    pub from: u64,
    pub index: u64,
    pub phase: &'static str,
    pub phase_elapsed_ms: u64,
    pub elapsed_ms: u64,
}

pub(super) struct Receive {
    observation: ReceiveObservation,
    started: Instant,
    phase_started: Instant,
}

pub(super) struct ReceiveGuard {
    statistics: Arc<Statistics>,
    id: u64,
}

impl ReceiveGuard {
    pub(super) fn phase(&self, phase: &'static str) {
        if let Ok(mut active) = self.statistics.incoming.lock() {
            if let Some(receive) = active.get_mut(&self.id) {
                receive.observation.phase = phase;
                receive.phase_started = Instant::now();
            }
        }
    }
}

impl Drop for ReceiveGuard {
    fn drop(&mut self) {
        if let Ok(mut active) = self.statistics.incoming.lock() {
            active.remove(&self.id);
        }
    }
}

fn millis(duration: Duration) -> u64 {
    duration.as_millis().min(u128::from(u64::MAX)) as u64
}

impl Statistics {
    pub(super) fn phase(&self, outgoing: &Outbound, phase: &'static str) {
        if let Some(slot) = self.outgoing.get(&outgoing.packet().message.to) {
            if let Ok(mut guard) = slot.lock() {
                if let Some(transfer) = guard.as_mut() {
                    transfer.observation.phase = phase;
                    transfer.phase_started = Instant::now();
                }
            }
        }
    }

    pub(super) fn receiving(self: &Arc<Self>, packet: &Packet) -> ReceiveGuard {
        let id = self.receive_sequence.fetch_add(1, Ordering::Relaxed);
        let now = Instant::now();
        if let Ok(mut active) = self.incoming.lock() {
            active.insert(
                id,
                Receive {
                    observation: ReceiveObservation {
                        group: packet.group,
                        from: packet.message.from,
                        index: packet.message.get_snapshot().get_metadata().index,
                        phase: "validate_sizes",
                        phase_elapsed_ms: 0,
                        elapsed_ms: 0,
                    },
                    started: now,
                    phase_started: now,
                },
            );
        }
        ReceiveGuard {
            statistics: self.clone(),
            id,
        }
    }

    pub fn inbound_observations(&self) -> Vec<ReceiveObservation> {
        let Ok(active) = self.incoming.lock() else {
            return Vec::new();
        };
        let now = Instant::now();
        active
            .values()
            .map(|receive| {
                let mut view = receive.observation.clone();
                view.elapsed_ms = millis(now.duration_since(receive.started));
                view.phase_elapsed_ms = millis(now.duration_since(receive.phase_started));
                view
            })
            .collect()
    }

    pub(super) fn incremental(&self, outgoing: &Outbound, enabled: bool) {
        if let Some(slot) = self.outgoing.get(&outgoing.packet().message.to) {
            if let Ok(mut guard) = slot.lock() {
                if let Some(transfer) = guard.as_mut() {
                    transfer.observation.incremental = enabled;
                    transfer.observation.admitted = true;
                }
            }
        }
    }
    pub(super) fn transferred(&self, outgoing: &Outbound, sent: u64, reused: u64) {
        if let Some(slot) = self.outgoing.get(&outgoing.packet().message.to) {
            if let Ok(mut guard) = slot.lock() {
                if let Some(transfer) = guard.as_mut() {
                    transfer.observation.payload_transferred_bytes += sent;
                    transfer.observation.payload_reused_bytes += reused;
                }
            }
        }
    }

    pub fn outbound_observations(&self) -> Vec<TransferObservation> {
        self.outgoing
            .values()
            .filter_map(|slot| {
                let guard = slot.lock().ok()?;
                let transfer = guard.as_ref()?;
                let now = Instant::now();
                let mut view = transfer.observation.clone();
                view.started_ago_ms = millis(now.duration_since(transfer.started));
                view.elapsed_ms = millis(
                    transfer
                        .finished
                        .unwrap_or(now)
                        .duration_since(transfer.started),
                );
                view.phase_elapsed_ms = millis(
                    transfer
                        .finished
                        .unwrap_or(now)
                        .duration_since(transfer.phase_started),
                );
                Some(view)
            })
            .collect()
    }

    pub(super) fn started(&self, outgoing: &Outbound) {
        let packet = outgoing.packet();
        let Some(slot) = self.outgoing.get(&packet.message.to) else {
            return;
        };
        let Some(attempt) = outgoing.snapshot_attempt() else {
            return;
        };
        let Some(image) = outgoing.snapshot_image() else {
            return;
        };
        let Ok(mut guard) = slot.lock() else {
            return;
        };
        *guard = Some(Transfer {
            observation: TransferObservation {
                group: packet.group,
                to: packet.message.to,
                term: packet.message.term,
                index: packet.message.get_snapshot().get_metadata().index,
                attempt,
                metadata_bytes: image.bytes(Part::Metadata),
                payload_bytes: image.bytes(Part::Payload),
                incremental: false,
                admitted: false,
                phase: "connect",
                phase_elapsed_ms: 0,
                payload_transferred_bytes: 0,
                payload_reused_bytes: 0,
                started_ago_ms: 0,
                elapsed_ms: 0,
                delivered: None,
            },
            started: Instant::now(),
            finished: None,
            phase_started: Instant::now(),
        });
    }

    pub(super) fn finished(&self, outgoing: &Outbound, delivered: bool) {
        let packet = outgoing.packet();
        let Some(slot) = self.outgoing.get(&packet.message.to) else {
            return;
        };
        let Ok(mut guard) = slot.lock() else {
            return;
        };
        let Some(transfer) = guard.as_mut() else {
            return;
        };
        if transfer.observation.group == packet.group
            && Some(transfer.observation.attempt) == outgoing.snapshot_attempt()
        {
            transfer.finished = Some(Instant::now());
            transfer.observation.delivered = Some(delivered);
        }
    }
}
