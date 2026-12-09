//! Owner-thread native suffix protection for an existing snapshot attempt.
use super::*;
use crate::admission::DiskBudgetExhausted;
use raft_proto::eraftpb::Snapshot;

pub(super) struct Recovery {
    pub term: u64,
    pub attempt: u64,
    pub first: u64,
    pub index: u64,
    pub delivered: bool,
}

impl Group {
    pub(super) fn prune_snapshot_recoveries(&mut self) {
        let raft = &self.raw.raft;
        self.snapshot_recoveries.retain(|peer, recovery| {
            raft.state == StateRole::Leader
                && recovery.term == raft.term
                && raft.prs().get(*peer).is_some()
        });
        if raft.state != StateRole::Leader
            || self
                .snapshot_disk_refusal
                .is_some_and(|(term, _)| term != raft.term)
        {
            self.snapshot_disk_refusal = None;
        }
    }

    pub(super) fn advance_snapshot_recovery(&mut self, peer: u64, acknowledged: u64) {
        let Some(recovery) = self.snapshot_recoveries.get_mut(&peer) else {
            return;
        };
        let Some(progress) = self.raw.raft.prs().get(peer) else {
            return;
        };
        // Called only after Raft processes a real, non-rejected current-term
        // AppendResponse. Transport completion never establishes matched.
        // An older low-index response must not release using a separately
        // retained higher matched value from before this recovery attempt.
        let confirmed = progress.matched.min(acknowledged);
        recovery.first = recovery.first.max(confirmed.saturating_add(1));
        if confirmed >= self.raw.raft.raft_log.committed {
            self.snapshot_recoveries.remove(&peer);
        }
    }

    pub(super) fn snapshot_transfer_result(
        &mut self,
        peer: u64,
        term: u64,
        attempt: u64,
        delivered: bool,
    ) -> bool {
        let Some(recovery) = self
            .snapshot_recoveries
            .get_mut(&peer)
            .filter(|r| r.term == term && r.attempt == attempt)
        else {
            return false;
        };
        if delivered {
            recovery.delivered = true;
        } else {
            self.abandon_snapshot_recovery(peer);
        }
        true
    }

    pub(super) fn snapshot_catchup_attempt(&self, peer: u64) -> Option<u64> {
        self.snapshot_recoveries
            .get(&peer)
            .filter(|r| r.delivered && r.term == self.raw.raft.term)
            .map(|r| r.attempt)
    }

    pub(super) fn snapshot_catchup_unreachable(&mut self, peer: u64, attempt: Option<u64>) -> bool {
        if attempt.is_some() && self.snapshot_catchup_attempt(peer) == attempt {
            self.abandon_snapshot_recovery(peer);
            true
        } else {
            false
        }
    }

    fn abandon_snapshot_recovery(&mut self, peer: u64) {
        let Some(recovery) = self.snapshot_recoveries.remove(&peer) else {
            return;
        };
        if self.raw.raft.state != StateRole::Leader || self.raw.raft.term != recovery.term {
            return;
        }
        // Clear Raft's original pending Snapshot too, not only our retention
        // guard. Otherwise ignored late feedback could leave it paused forever.
        if self
            .raw
            .raft
            .prs()
            .get(peer)
            .is_some_and(|p| p.pending_snapshot == recovery.index)
        {
            self.raw
                .report_snapshot(peer, raft::SnapshotStatus::Failure);
        } else {
            self.raw.report_unreachable(peer);
        }
    }

    pub(super) fn checkpoint_recovery_first(
        &mut self,
        snapshot: &Snapshot,
        retained_bytes: u64,
    ) -> Result<Option<u64>> {
        self.prune_snapshot_recoveries();
        if self.snapshot_recoveries.is_empty() {
            return Ok(None);
        }
        // A previous staged checkpoint is already visible to captures. Never
        // pretend that a guard resurrects a compacted suffix, or fence healthy
        // majority writes because this peer instead needs a newer image.
        let available = self.raw.store().first_index()?;
        let lost: Vec<_> = self
            .snapshot_recoveries
            .iter()
            .filter(|(_, r)| r.first < available)
            .map(|(peer, _)| *peer)
            .collect();
        for peer in lost {
            self.abandon_snapshot_recovery(peer);
        }
        if let Some((_, requested)) = self.snapshot_disk_refusal {
            if let Some(budget) = self.raw.store().disk_budget() {
                match budget.reserve(requested, true) {
                    Ok(reservation) => {
                        drop(reservation);
                        self.snapshot_disk_refusal = None;
                    }
                    Err(error) => {
                        let Some(refusal) = error.downcast_ref::<DiskBudgetExhausted>() else {
                            return Err(error);
                        };
                        // Pending reservations can drain without discarding a
                        // transfer. Only actual occupied bytes justify release.
                        let occupied = refusal
                            .accounted_bytes
                            .checked_add(refusal.requested_bytes)
                            .is_none_or(|bytes| bytes > refusal.limit_bytes);
                        if occupied {
                            let normal = self
                                .raw
                                .store()
                                .checkpoint_first_retained(snapshot, retained_bytes)?;
                            // Explicitly abandon before compaction; late success
                            // cannot resurrect this attempt or its recovery pin.
                            let blocked: Vec<_> = self
                                .snapshot_recoveries
                                .iter()
                                .filter(|(_, r)| r.first < normal)
                                .map(|(peer, _)| *peer)
                                .collect();
                            for peer in blocked {
                                self.abandon_snapshot_recovery(peer);
                            }
                        }
                    }
                }
            }
        }
        Ok(self.snapshot_recoveries.values().map(|r| r.first).min())
    }
}

impl Node {
    #[cfg(feature = "runtime")]
    pub(super) fn register_snapshot_recovery(
        &mut self,
        packet: &Packet,
        attempt: u64,
    ) -> Result<()> {
        self.healthy()?;
        let group = self
            .groups
            .get_mut(&packet.group)
            .context("unhosted group")?;
        group.prune_snapshot_recoveries();
        let snapshot = packet.message.get_snapshot();
        ensure!(
            group.raw.raft.state == StateRole::Leader
                && group.raw.raft.term == packet.message.term
                && group.raw.raft.prs().get(packet.message.to).is_some(),
            "obsolete snapshot recovery attempt"
        );
        ensure!(
            group
                .image
                .as_ref()
                .context("missing snapshot image")?
                .snapshot()?
                == *snapshot,
            "outgoing snapshot is obsolete"
        );
        let first = snapshot
            .get_metadata()
            .index
            .checked_add(1)
            .context("snapshot index overflow")?;
        ensure!(
            group.raw.store().first_index()? <= first,
            "snapshot suffix already lost"
        );
        group.snapshot_recoveries.insert(
            packet.message.to,
            Recovery {
                term: packet.message.term,
                attempt,
                first,
                index: snapshot.get_metadata().index,
                delivered: false,
            },
        );
        Ok(())
    }
}
