//! Transport-independent Raft ingestion for static RF3 groups.
//!
//! `propose` queues input; only `poll` can return a committed result. All outgoing
//! persistence-dependent messages and completions follow durable Ready persistence.
//! Runtime may offload ordinary Ready writes while preserving those barriers. Exact
//! retries enter consensus again and return the original accepted index after
//! commit. An isolated former leader cannot answer retries from local state.
//!
//! The owner schedules ticks, bounded network I/O and calls on one thread. This
//! component supports explicit application checkpoints and prepared snapshot
//! transfer and explicit collection of unreferenced application images. Raft
//! segment reclamation and production scheduling remain separate responsibilities.
//! Optional shared node disk admission covers proposals, new replicated payloads
//! and image files while preserving a control window; it is not a filesystem quota.
//! Message scope checks are not authentication. Do not expose it to untrusted
//! transport or enable ingestion without the remaining admission/lifecycle work.

pub mod checkpoint;
mod images;
mod log_view;
mod snapshot_recovery;
use log_view::LogView;
#[cfg(feature = "runtime")]
mod async_persist;
pub use images::{ImageCollection, ImageCollectionProgress};
pub mod producer;
pub mod publication;
pub mod query;
#[cfg(feature = "runtime")]
pub mod runtime;
pub mod source;
pub mod source_read;
mod state;
pub mod retire_metrics;
pub use retire_metrics::Observation as RetirementObservation;
#[cfg(test)]
mod tests;

use std::{collections::BTreeMap, path::Path, sync::Arc};

use anyhow::{ensure, Context, Result};
use protobuf::Message as _;
use raft::{RawNode, StateRole, Storage};
use raft_proto::eraftpb::{Entry, Message, MessageType};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::{
    placement::Layout,
    raft_log::{GroupLog, LogMaintenance, LogOptions, PhysicalLog},
    record::{Batch, BatchMeta},
};
#[cfg(feature = "service")]
pub(crate) use images::CheckpointBuild;
#[cfg(feature = "service")]
pub use images::CheckpointYield;
pub use images::{CheckpointTask, PreparedCheckpoint, SnapshotReceiver};
use state::State;

const PROPOSAL_DISK_OVERHEAD: usize = 4096;

/// Immutable, replicated-state bounds. All peers and reopens must use the same
/// policy. These bounds do not account for queues in the caller's transport.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    /// Public Ed25519 key for catalog dependency attestations. Key changes are
    /// application-policy migrations; private key bytes are never persisted here.
    pub catalog_key: Option<[u8; 32]>,
    /// Optional per-group keys for quorum-confirmed source closure proofs.
    /// A nonempty policy must cover every group with distinct keys, separate
    /// from the catalog key. Installing it is an explicit policy migration.
    #[serde(default)]
    pub source_keys: BTreeMap<u64, [u8; 32]>,
    pub max_tables: u64,
    pub max_active_plans: u64,
    /// Total source payload in one immutable publication, at most 2 GiB.
    /// The default remains 64 MiB. Materializers separately reserve their
    /// configured workspace. This is a capacity limit: it is not part of the
    /// persisted policy identity (see `bound_max_plan_source_bytes`), so it
    /// may be raised on an existing group. Every voter must run with the same
    /// value before any voter applies under it: stop the whole group, restart
    /// all voters with the new value, then raise clients/owners.
    pub max_plan_source_bytes: u64,
    pub max_descriptor_bytes: u64,
    pub max_manifest_records: u64,
    pub max_record_bytes: u64,
    /// Capacity limit (not identity); same rollout rule as
    /// `max_plan_source_bytes`. Must not drop below `bound_max_records`.
    pub max_records: u64,
    pub max_producers: u64,
    pub max_pending: u64,
    pub max_uncommitted_bytes: u64,
    /// Fixed slots per group; zero retains UUID-only semantics and disk identity.
    /// Set only on fresh groups. Changing this policy requires migration.
    #[serde(default)]
    pub producer_slots: u32,
    /// `max_plan_source_bytes` value bound into the group's persisted
    /// application identity when it was created. `None` means the historical
    /// default (64 MiB), which is what every existing default-config group was
    /// bound with. Only set this for a group created with a non-default value.
    #[serde(default)]
    pub bound_max_plan_source_bytes: Option<u64>,
    /// `max_records` value bound into the persisted identity; `None` means
    /// the historical default (100,000).
    #[serde(default)]
    pub bound_max_records: Option<u64>,
    /// Early backpressure: refuse NEW producer data proposals for a group once
    /// its accepted-but-unretired payload (bytes held by the WAL until source
    /// closure retires them) plus the incoming body would exceed this value.
    /// `None` or `Some(0)` means unlimited (historical behavior).
    ///
    /// Not part of the persisted policy identity: `identity()` serializes an
    /// explicit field list that never includes it, and it is skipped when
    /// `None`, so existing logs, checkpoint bindings and signed permits keep
    /// their policy hash. The check runs only on the leader BEFORE proposal
    /// (`Node::propose`), against its applied replicated state; it never
    /// changes how a committed entry applies, so replay and voters with a
    /// different value stay deterministic. Source pin/close/recover, producer
    /// and publication control records are never refused by it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_retained_payload_bytes: Option<u64>,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            catalog_key: None,
            source_keys: BTreeMap::new(),
            max_tables: 1024,
            max_active_plans: 128,
            max_plan_source_bytes: 64 * 1024 * 1024,
            max_descriptor_bytes: 256 * 1024,
            max_manifest_records: 4096,
            max_record_bytes: 8 * 1024 * 1024,
            max_records: 100_000,
            max_producers: 16_384,
            max_pending: 128,
            max_uncommitted_bytes: 64 * 1024 * 1024,
            producer_slots: 0,
            bound_max_plan_source_bytes: None,
            bound_max_records: None,
            max_retained_payload_bytes: None,
        }
    }
}
/// Default for `max_retained_payload_bytes` when a service config omits it.
pub const DEFAULT_MAX_RETAINED_PAYLOAD_BYTES: u64 = 32 << 30;
/// Historical values of the capacity limits that existing logs were bound with.
const LEGACY_PLAN_SOURCE_BYTES: u64 = 64 * 1024 * 1024;
const LEGACY_MAX_RECORDS: u64 = 100_000;
/// Record ceiling used by replicated apply (`Applied::Capacity`) and checkpoint
/// validation. It must be identical on every replica and across restarts:
/// apply is a deterministic function of the log, so it must never read the
/// operator-tunable `Limits::max_records`. Replaying a suffix with a different
/// cap than the one it originally committed under turns old `Capacity`
/// entries into `Accepted` (or vice versa) and diverges replicas whose
/// checkpoints sit at different indices. The live cap is enforced only by the
/// leader before proposal (`ProposalRejection::RetainedRecords`).
pub(crate) const APPLY_MAX_RECORDS: u64 = 500_000;
impl Limits {
    /// Effective early-backpressure bound; zero disables it.
    pub fn retained_payload_limit(&self) -> Option<u64> {
        self.max_retained_payload_bytes.filter(|&n| n > 0)
    }
    /// Capacity values serialized into the persisted identity/policy hash.
    /// The live values may be raised above these without changing identity,
    /// so existing logs, checkpoint bindings, pins, proofs and closures keep
    /// validating against the same policy hash.
    fn bound_capacity(&self) -> (u64, u64) {
        (
            self.bound_max_plan_source_bytes
                .unwrap_or(LEGACY_PLAN_SOURCE_BYTES),
            self.bound_max_records.unwrap_or(LEGACY_MAX_RECORDS),
        )
    }

    pub(crate) fn identity(&self) -> Result<Vec<u8>> {
        ensure!(
            (1..=16_384).contains(&self.max_tables)
                && self.catalog_key.is_none_or(|key| key != [0; 32])
                && self.source_keys.len() <= 64
                && (self.source_keys.is_empty() || self.catalog_key.is_some())
                && self.source_keys.iter().all(|(group, key)| {
                    *group > 0 && *key != [0; 32] && Some(*key) != self.catalog_key
                })
                && self
                    .source_keys
                    .values()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    == self.source_keys.len()
                && (1..=256).contains(&self.max_active_plans)
                && (1..=2_u64 << 30).contains(&self.max_plan_source_bytes)
                && (1..=publication::MAX_DESCRIPTOR_BYTES as u64)
                    .contains(&self.max_descriptor_bytes)
                && (1..=16_384).contains(&self.max_manifest_records)
                && (1..=8 * 1024 * 1024).contains(&self.max_record_bytes)
                && (1..=500_000).contains(&self.max_records)
                && (1..=100_000).contains(&self.max_producers)
                && self.producer_slots <= producer::MAX_SLOTS
                && u64::from(self.producer_slots) <= self.max_producers
                && (1..=4096).contains(&self.max_pending)
                && self.max_uncommitted_bytes >= self.max_record_bytes.max(1024 * 1024)
                && self.max_uncommitted_bytes <= 256 * 1024 * 1024
                && (1..=2_u64 << 30).contains(&self.bound_capacity().0)
                && (1..=500_000).contains(&self.bound_capacity().1),
            "invalid replication limits"
        );
        let (bound_plan_source_bytes, bound_records) = self.bound_capacity();
        if self.producer_slots > 0 {
            let mut legacy = self.clone();
            legacy.producer_slots = 0;
            legacy.max_plan_source_bytes = bound_plan_source_bytes;
            legacy.max_records = bound_records;
            return Ok(bincode::serialize(&(
                "lance-context/replicated-append/v11",
                legacy.identity()?,
                self.producer_slots,
            ))?);
        }
        if self.source_keys.is_empty() {
            // Bincode structs and tuples encode their fields in order. Keep the
            // exact old policy bytes when source attestations are not enabled.
            return Ok(bincode::serialize(&(
                "lance-context/replicated-append/v9",
                self.catalog_key,
                self.max_tables,
                self.max_active_plans,
                bound_plan_source_bytes,
                self.max_descriptor_bytes,
                self.max_manifest_records,
                self.max_record_bytes,
                bound_records,
                self.max_producers,
                self.max_pending,
                self.max_uncommitted_bytes,
            ))?);
        }
        Ok(bincode::serialize(&(
            "lance-context/replicated-append/v10",
            (
                self.catalog_key,
                &self.source_keys,
                self.max_tables,
                self.max_active_plans,
                bound_plan_source_bytes,
                self.max_descriptor_bytes,
                self.max_manifest_records,
                self.max_record_bytes,
                bound_records,
                self.max_producers,
                self.max_pending,
                self.max_uncommitted_bytes,
            ),
        ))?)
    }
}

/// Transport supplies a bounded protobuf decoder. Scope checks prevent mixing
/// groups/layouts/policies; authenticated peer identity is still the caller's job.
#[derive(Clone, Debug)]
pub struct Packet {
    pub cluster: Uuid,
    pub layout: [u8; 32],
    pub policy: [u8; 32],
    pub group: u64,
    pub message: Message,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Applied {
    Publisher(publication::Reply),
    /// A new append or exact latest retry. Index identifies the original append.
    Accepted {
        index: u64,
    },
    /// Gap, stale sequence or changed content at an already-used sequence.
    Rejected {
        expected_sequence: u64,
    },
    Capacity,
    Source(source::Reply),
    Producer(producer::Reply),
    /// Stale generation, wrong lane binding or a closed lane attempting new data.
    ProducerFenced,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Outcome {
    Committed(Applied),
    /// Leadership changed before this owner observed the result. The append may
    /// still commit; retry its exact identity and body, not a new sequence.
    Unknown,
}

#[derive(Debug)]
pub(crate) enum ProposalRejection {
    NotLeader,
    PendingCapacity,
    /// Unretired accepted payload would exceed `max_retained_payload_bytes`.
    /// Refused before proposal, so the append was never submitted.
    RetainedPayload,
    /// Accepted (unretired) records plus in-flight data proposals already
    /// reach `max_records`: the entry would only commit `Applied::Capacity`.
    /// Refused before proposal, so it costs no Raft entry and no sequence.
    RetainedRecords,
}
impl std::fmt::Display for ProposalRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NotLeader => "not leader",
            Self::PendingCapacity => "pending proposal capacity",
            Self::RetainedPayload => "retained WAL payload limit",
            Self::RetainedRecords => "retained WAL record limit",
        })
    }
}
impl std::error::Error for ProposalRejection {}

/// Decision-time diagnostics for one failed proposal; never a durable receipt.
/// Contains fixed labels and numeric state only, with the original error retained.
#[derive(Clone, Debug, Serialize)]
pub struct ProposalFailure {
    pub node: u64,
    pub group: u64,
    pub request: u64,
    pub unix_ms: u64,
    pub phase: &'static str,
    pub class: &'static str,
    pub role: Option<&'static str>,
    pub term: Option<u64>,
    pub node_is_member: Option<bool>,
    pub lead_transferee: Option<u64>,
    pub uncommitted_bytes: Option<usize>,
    pub max_uncommitted_bytes: u64,
    pub entry_body_bytes: usize,
}
impl std::fmt::Display for ProposalFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("proposal failure diagnostic context")
    }
}
impl std::error::Error for ProposalFailure {}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Completion {
    pub group: u64,
    /// Caller correlation within this process; never persisted as a producer ID.
    pub request: u64,
    pub outcome: Outcome,
}

#[derive(Default)]
pub struct Events {
    pub messages: Vec<Packet>,
    pub completions: Vec<Completion>,
    pub reads: Vec<query::Completion>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Status {
    pub leader: u64,
    pub term: u64,
    pub committed: u64,
    pub applied: u64,
    pub accepted_records: usize,
    pub producers: usize,
    pub pending: usize,
    pub pending_reads: usize,
}

/// Local per-group retention sizes; observation only.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Retention {
    pub accepted_payload_bytes: u64,
    /// Unretired accepted records; appends are refused at `max_records`.
    pub accepted_records: u64,
    pub max_records: u64,
    pub retained_payload_limit: Option<u64>,
    pub installed_state_bytes: u64,
    pub installed_pack_bytes: u64,
}

/// A bounded local view captured together with its next cursor. Preserve the
/// group/layout scope; this is neither a quorum read nor proof of Lance visibility.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Page {
    pub entries: Vec<(u64, BatchMeta)>,
    /// All accepted records after the requested cursor through this position
    /// are included. May advance over rejected, duplicate or blank entries.
    pub through: u64,
}

/// Process-local observations for this node and Raft group.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct ElectionObservation {
    /// Raft's election timer expired on a non-leader and triggered a campaign attempt.
    pub timeouts: u64,
    /// This replica entered Leader state.
    pub leadership_acquisitions: u64,
    pub last_timeout_unix_ms: Option<u64>,
    pub last_leadership_acquired_unix_ms: Option<u64>,
}

struct Group {
    raw: RawNode<LogView>,
    elections: ElectionObservation,
    #[cfg(feature = "runtime")]
    persistence: Option<async_persist::Persistence>,
    #[cfg(feature = "runtime")]
    deferred_completions: Vec<Completion>,
    #[cfg(feature = "runtime")]
    deferred_messages: Vec<Message>,
    state: State,
    // Index AND term prevents suffix replacement from completing another input.
    pending: BTreeMap<(u64, u64), (u64, BatchMeta, Option<crate::admission::Reservation>)>,
    peer_reservations: Vec<crate::admission::Reservation>,
    reads: query::Tracker,
    image: Option<Arc<checkpoint::Image>>,
    // Reuse only: this image never supplies application state or Raft progress.
    candidate: Option<(u64, Arc<checkpoint::Image>)>,
    incoming: Option<PreparedCheckpoint>,
    snapshot_recoveries: BTreeMap<u64, snapshot_recovery::Recovery>,
    // Actual refused Data bytes, never the anticipatory maintenance threshold.
    snapshot_disk_refusal: Option<(u64, usize)>,
}

impl Group {
    fn reuse_image(&self) -> Result<Option<Arc<checkpoint::Image>>> {
        let installed = self
            .image
            .as_ref()
            .map(|image| image.snapshot())
            .transpose()?
            .map(|snapshot| snapshot.get_metadata().index)
            .unwrap_or(0);
        Ok(self
            .candidate
            .as_ref()
            .filter(|(index, _)| *index > installed)
            .map(|(_, image)| image.clone())
            .or_else(|| self.image.clone()))
    }

    fn release_candidate_through(&mut self, index: u64) {
        if self
            .candidate
            .as_ref()
            .is_some_and(|(cut, _)| *cut <= index)
        {
            self.candidate = None;
        }
    }

    fn raft_role_and_term(&self) -> (StateRole, u64) {
        (self.raw.raft.state, self.raw.raft.term)
    }

    fn record_leadership_acquired(&mut self, before: (StateRole, u64)) {
        let after = self.raft_role_and_term();
        self.prune_snapshot_recoveries();
        if after.0 == StateRole::Leader && before != after {
            self.elections.leadership_acquisitions += 1;
            self.elections.last_leadership_acquired_unix_ms = election_timestamp();
        }
    }
}

fn election_timestamp() -> Option<u64> {
    std::time::UNIX_EPOCH
        .elapsed()
        .ok()?
        .as_millis()
        .try_into()
        .ok()
}

/// Owns all Raft groups in one shared physical engine. Do not call concurrently
/// or retain raw group storage handles outside it. An internal/disk error fences
/// this node; drop it and any maintenance handles, reconcile outstanding requests
/// and reopen the original directories.
pub struct Node {
    signer: Option<Arc<source::CatalogSigner>>,
    source_signers: BTreeMap<u64, Arc<source::SourceSigner>>,
    layout: Arc<Layout>,
    layout_hash: [u8; 32],
    policy: [u8; 32],
    limits: Limits,
    id: u64,
    groups: BTreeMap<u64, Group>,
    images: Arc<images::Owner>,
    failed: bool,
}

impl Node {
    /// Configure one shared physical-directory budget before splitting group
    /// owners or starting transports. Reopens reconstruct installed/orphan/log
    /// usage from the same directory. This does not alter replicated identity.
    pub fn with_disk_budget(self, options: crate::raft_log::DiskOptions) -> Result<Self> {
        options.validate()?;
        ensure!(
            self.groups.len()
                == self
                    .layout
                    .groups
                    .values()
                    .filter(|v| v.contains(&self.id))
                    .count(),
            "configure disk admission before splitting groups"
        );
        let allocation = self.images.store().allocation_headroom()?;
        let reserve = self
            .limits
            .max_uncommitted_bytes
            .checked_mul(self.groups.len() as u64)
            .and_then(|n| n.checked_add(allocation))
            .context("replication headroom overflow")?;
        ensure!(
            options.headroom_bytes as u64 >= reserve,
            "headroom must cover hosted uncommitted windows and two log files"
        );
        self.images.configure_disk(options)?;
        Ok(self)
    }

    pub fn disk_budget(&self) -> Option<crate::admission::Snapshot> {
        self.images.store().disk_budget().map(|b| b.snapshot())
    }

    pub fn prepare_disk_measurement(&self) -> Result<crate::raft_log::DiskMeasurement> {
        self.healthy()?;
        self.images.store().disk_measurement()
    }
    /// Give each group to an independent worker while retaining the shared
    /// physical engine and its sync/failure fence. Consumes the aggregate owner;
    /// it never clones a RawNode or permits two owners of one group.
    pub fn into_groups(self) -> Vec<Self> {
        self.groups
            .into_iter()
            .map(|(id, group)| Self {
                signer: if id == publication::control_group(&self.layout) {
                    self.signer.clone()
                } else {
                    None
                },
                source_signers: self
                    .source_signers
                    .get(&id)
                    .map_or_else(BTreeMap::new, |s| BTreeMap::from([(id, s.clone())])),
                layout: self.layout.clone(),
                layout_hash: self.layout_hash,
                policy: self.policy,
                limits: self.limits.clone(),
                id: self.id,
                groups: BTreeMap::from([(id, group)]),
                images: self.images.clone(),
                failed: self.failed,
            })
            .collect()
    }

    pub fn open(directory: &Path, layout: Arc<Layout>, id: u64, limits: Limits) -> Result<Self> {
        Self::open_with_storage_options(directory, layout, id, limits, LogOptions::default())
    }

    /// Open with local log rotation and maintenance thresholds. These settings
    /// do not change the replicated layout, application policy or disk quota.
    pub fn open_with_storage_options(
        directory: &Path,
        layout: Arc<Layout>,
        id: u64,
        limits: Limits,
        storage: LogOptions,
    ) -> Result<Self> {
        let layout_hash = layout.fingerprint()?;
        let identity = limits.identity()?;
        ensure!(
            limits.source_keys.is_empty() || limits.source_keys.keys().eq(layout.groups.keys()),
            "source signing policy must cover exactly the configured groups"
        );
        let policy = Sha256::digest(&identity).into();
        let log = PhysicalLog::open_with_options(directory, &layout, id, storage)?;
        let hosted: std::collections::BTreeSet<_> = layout
            .groups
            .iter()
            .filter(|(_, voters)| voters.contains(&id))
            .map(|(group, _)| *group)
            .collect();
        let image_store = log.group(*hosted.iter().next().context("node has no hosted group")?)?;
        let images = images::Owner::new(directory, hosted, image_store)?;
        let mut groups = BTreeMap::new();
        let logger = slog::Logger::root(slog::Discard, slog::o!());
        for (group, voters) in &layout.groups {
            if !voters.contains(&id) {
                continue;
            }
            let store = log.group(*group)?;
            store.bind_application(&identity)?;
            let committed = store.initial_state()?.hard_state.commit;
            let checkpoint_index = store.checkpoint_index()?;
            let (mut state, image) = if checkpoint_index > 0 {
                let snapshot = store.snapshot(checkpoint_index, id)?;
                let loaded = checkpoint::open(directory, &snapshot, &layout, &limits, *group)?;
                images.installed(&loaded.image)?;
                (loaded.state, Some(loaded.image))
            } else {
                (State::with_producer_slots(limits.producer_slots), None)
            };
            while state.applied < committed {
                let entries = store.entries(
                    state.applied + 1,
                    (state.applied + 257).min(committed + 1),
                    Some(1024 * 1024),
                    raft::GetEntriesContext::empty(false),
                )?;
                ensure!(!entries.is_empty(), "missing committed recovery entries");
                for entry in entries {
                    state::validate_entry(&layout, *group, &limits, &entry, true)?;
                    state.apply(&entry, &limits)?;
                }
            }
            let config = raft::Config {
                id,
                applied: committed,
                election_tick: 10,
                heartbeat_tick: 2,
                check_quorum: true,
                pre_vote: true,
                read_only_option: raft::ReadOnlyOption::Safe,
                max_size_per_msg: 1024 * 1024,
                max_inflight_msgs: 16,
                max_uncommitted_size: limits.max_uncommitted_bytes,
                max_committed_size_per_ready: 1024 * 1024,
                ..Default::default()
            };
            let raw = RawNode::new(&config, LogView::Durable(store), &logger)?;
            // Restore the durable reuse pin before exposing collection/runtime.
            // This does not change the installed checkpoint, state or Raft cut.
            let candidate =
                checkpoint::open_candidate(directory, &layout, &limits, *group, checkpoint_index)
                    .and_then(|image| {
                        image
                            .map(|image| -> Result<_> {
                                images.track_candidate(&image)?;
                                Ok((image.snapshot()?.get_metadata().index, image))
                            })
                            .transpose()
                    });
            let candidate = match candidate {
                Ok(candidate) => candidate,
                Err(error) => {
                    // This is an optional cache, never authoritative recovery.
                    checkpoint::candidate_warning(*group, "open", &error);
                    if let Err(error) = checkpoint::remove_candidate(directory, *group) {
                        checkpoint::candidate_warning(*group, "discard_invalid", &error);
                    }
                    None
                }
            };
            groups.insert(
                *group,
                Group {
                    raw,
                    elections: ElectionObservation::default(),
                    #[cfg(feature = "runtime")]
                    persistence: None,
                    #[cfg(feature = "runtime")]
                    deferred_completions: Vec::new(),
                    #[cfg(feature = "runtime")]
                    deferred_messages: Vec::new(),
                    state,
                    pending: BTreeMap::new(),
                    peer_reservations: Vec::new(),
                    reads: query::Tracker::default(),
                    image,
                    candidate,
                    incoming: None,
                    snapshot_recoveries: BTreeMap::new(),
                    snapshot_disk_refusal: None,
                },
            );
        }
        Ok(Self {
            signer: None,
            source_signers: BTreeMap::new(),
            layout,
            layout_hash,
            policy,
            limits,
            id,
            groups,
            images,
            failed: false,
        })
    }

    fn healthy(&self) -> Result<()> {
        ensure!(!self.failed, "replication node fenced; drop and reopen it");
        // Another group shares this engine's uncertain-write fence.
        for group in self.groups.values() {
            group.raw.store().initial_state()?;
        }
        Ok(())
    }

    /// Prepare one physical-engine maintenance handle, shared by all groups on
    /// this node. Run it on a bounded blocking worker. A native pass excludes
    /// payload reads and persistence and can delay polling until it completes.
    pub fn prepare_log_maintenance(&self) -> Result<LogMaintenance> {
        self.healthy()?;
        Ok(self
            .groups
            .first_key_value()
            .context("node has no hosted groups")?
            .1
            .raw
            .store()
            .maintenance())
    }

    /// Install the catalog's private dependency-attestation key. The persisted
    /// policy pins its public key. Source-only replicas need only the public key.
    pub fn set_catalog_signer(&mut self, signer: Arc<source::CatalogSigner>) -> Result<()> {
        self.healthy()?;
        ensure!(
            self.groups
                .contains_key(&publication::control_group(&self.layout))
                && self.limits.catalog_key == Some(signer.public_key()),
            "catalog signer does not match hosted scope and policy"
        );
        self.signer = Some(signer);
        Ok(())
    }

    /// Provision this source group's key without exposing the catalog's private
    /// key to source-only replicas. The persisted policy pins the public key.
    pub fn set_source_signer(
        &mut self,
        group: u64,
        signer: Arc<source::SourceSigner>,
    ) -> Result<()> {
        self.healthy()?;
        ensure!(
            self.groups.contains_key(&group)
                && self.limits.source_keys.get(&group) == Some(&signer.public_key()),
            "source signer does not match hosted scope and policy"
        );
        self.source_signers.insert(group, signer);
        Ok(())
    }

    pub fn tick(&mut self) -> Result<()> {
        self.healthy()?;
        for group in self.groups.values_mut() {
            // The leader must keep sending heartbeats and checking quorum while
            // data persistence is full. drive_async drains its safe messages.
            #[cfg(feature = "runtime")]
            if !group.accepts_async(&[])? && group.raw.raft.state != StateRole::Leader {
                continue;
            }
            let before = group.raft_role_and_term();
            let ticked = group.raw.tick();
            if before.0 != StateRole::Leader && ticked {
                group.elections.timeouts += 1;
                group.elections.last_timeout_unix_ms = election_timestamp();
            }
            group.record_leadership_acquired(before);
        }
        Ok(())
    }

    pub fn campaign(&mut self, group: u64) -> Result<()> {
        self.healthy()?;
        #[cfg(feature = "runtime")]
        ensure!(
            self.groups
                .get(&group)
                .context("unhosted group")?
                .accepts_async(&[])?,
            ProposalRejection::PendingCapacity
        );
        let group = self.groups.get_mut(&group).context("unhosted group")?;
        let before = group.raft_role_and_term();
        group.raw.campaign()?;
        group.record_leadership_acquired(before);
        Ok(())
    }

    #[cfg(feature = "runtime")]
    fn transfer_leader(&mut self, group: u64, target: u64) -> Result<bool> {
        self.healthy()?;
        let voters = self.layout.groups.get(&group).context("unhosted group")?;
        ensure!(
            voters.contains(&target),
            "transfer target is not a group voter"
        );
        let g = self.groups.get_mut(&group).context("unhosted group")?;
        // A stale local observation must not forward a transfer to a new leader.
        if g.raw.raft.state != StateRole::Leader || target == self.id {
            return Ok(false);
        }
        ensure!(g.accepts_async(&[])?, ProposalRejection::PendingCapacity);
        g.raw.transfer_leader(target);
        Ok(true)
    }

    pub fn status(&self, group: u64) -> Result<Status> {
        self.healthy()?;
        let g = self.groups.get(&group).context("unhosted group")?;
        Ok(Status {
            leader: g.raw.raft.leader_id,
            term: g.raw.raft.term,
            committed: g.raw.store().durable_commit()?,
            applied: g.state.applied,
            accepted_records: g.state.accepted.len(),
            producers: g.state.producers.len(),
            pending: g.pending.len(),
            pending_reads: g.reads.len(),
        })
    }

    /// Local retention sizes: unretired accepted payload in applied state and
    /// the installed checkpoint image's file lengths.
    pub fn retention(&self, group: u64) -> Result<Retention> {
        self.healthy()?;
        let g = self.groups.get(&group).context("unhosted group")?;
        let image = g.image.as_ref();
        Ok(Retention {
            accepted_payload_bytes: g.state.accepted_payload_bytes,
            retained_payload_limit: self.limits.retained_payload_limit(),
            accepted_records: g.state.accepted.len() as u64,
            max_records: self.limits.max_records,
            installed_state_bytes: image.map_or(0, |i| i.bytes(checkpoint::Part::Metadata)),
            installed_pack_bytes: image.map_or(0, |i| i.bytes(checkpoint::Part::Payload)),
        })
    }

    pub(crate) fn checkpoint_index(&self, group: u64) -> Result<u64> {
        self.healthy()?;
        self.groups
            .get(&group)
            .context("unhosted group")?
            .raw
            .store()
            .checkpoint_index()
    }

    fn request_pending(&self, request: u64) -> bool {
        self.groups.values().any(|g| {
            let active = g.pending.values().any(|p| p.0 == request) || g.reads.contains(request);
            #[cfg(feature = "runtime")]
            let active = active || g.deferred_completions.iter().any(|c| c.request == request);
            active
        })
    }

    /// Queue a bounded safe read-index request at this group's leader. Only a
    /// successful poll can return the captured application view. This neither
    /// forwards follower reads nor treats the leader's local state as a lease.
    /// Until an entry in the leader's current term commits, admission fails
    /// without reserving capacity or the token; retry after driving replication.
    pub fn query(&mut self, group: u64, request: u64, query: query::Query) -> Result<()> {
        self.healthy()?;
        ensure!(
            !self.request_pending(request),
            "request token already pending"
        );
        query.validate(&self.layout, group)?;
        if matches!(
            query,
            query::Query::Pin { .. } | query::Query::ClosePermit { .. }
        ) {
            ensure!(
                self.signer.is_some(),
                "catalog dependency signer unavailable"
            );
        }
        if matches!(query, query::Query::ClosedProof { .. }) {
            ensure!(
                self.source_signers.contains_key(&group),
                "source signer unavailable"
            );
        }
        let g = self.groups.get_mut(&group).context("unhosted group")?;
        ensure!(g.raw.raft.state == StateRole::Leader, "not leader");
        // raft-rs 0.7 silently drops ReadIndex before this condition holds.
        // Reject before tracking so a new leader cannot strand accepted reads.
        ensure!(
            g.raw.raft.commit_to_current_term(),
            "leader has not committed a current-term entry; retry after replication"
        );
        ensure!(
            g.pending.len() + g.reads.len() < self.limits.max_pending as usize,
            "pending request capacity"
        );
        g.reads.enqueue(request, g.raw.raft.term, query)?;
        Ok(())
    }

    /// Queue a binding/epoch CAS in the one catalog group. Only a committed
    /// Publisher completion from poll grants authority; no local cache shortcut.
    pub fn acquire_publisher(&mut self, request: u64, acquire: publication::Acquire) -> Result<()> {
        let batch = acquire.batch(&self.layout)?;
        self.propose(publication::control_group(&self.layout), request, batch)
    }

    /// Explicit row-only contract expansion. All voters must support the new
    /// command before submission; old Acquire replay semantics are unchanged.
    pub fn raise_publisher_max_rows(&mut self, request: u64, upgrade: publication::RaiseMaxRows) -> Result<()> {
        let batch = upgrade.batch(&self.layout)?;
        self.propose(publication::control_group(&self.layout), request, batch)
    }

    /// Persist an immutable publication plan through the catalog quorum. The
    /// plan is not a source pin or permission to commit an external manifest.
    pub fn plan_publication(&mut self, request: u64, plan: publication::PlanRequest) -> Result<()> {
        let batch = plan.batch(&self.layout, &self.limits)?;
        self.propose(publication::control_group(&self.layout), request, batch)
    }

    /// Persist one immutable descriptor set for an exact pending plan. The
    /// caller must separately validate source pins and coordinate Lance commits.
    pub fn prepare_publication(
        &mut self,
        request: u64,
        prepared: publication::PrepareRequest,
    ) -> Result<()> {
        let batch = prepared.batch(&self.layout, &self.limits)?;
        self.propose(publication::control_group(&self.layout), request, batch)
    }

    /// Adopt an immutable starting manifest after the caller has verified it
    /// and excluded unmanaged writers/cleaners for this dataset incarnation.
    pub fn bootstrap_manifest(
        &mut self,
        request: u64,
        bootstrap: publication::BootstrapManifest,
    ) -> Result<()> {
        let batch = bootstrap.batch(&self.layout)?;
        self.propose(publication::control_group(&self.layout), request, batch)
    }

    /// Select the unique manifest path for the exact immutable prepared plan.
    /// An enqueue is not publication; wait for durable quorum completion.
    pub fn reserve_manifest(
        &mut self,
        request: u64,
        reservation: publication::ReserveManifest,
    ) -> Result<()> {
        let batch = reservation.batch(&self.layout)?;
        self.propose(publication::control_group(&self.layout), request, batch)
    }

    /// Retire old catalog directory records while preserving the bootstrap,
    /// current head and active publication dependencies. Wait for a committed
    /// result. This is not permission to delete immutable Lance objects.
    pub fn retire_manifest_history(
        &mut self,
        request: u64,
        retirement: publication::RetireManifestHistory,
    ) -> Result<()> {
        let batch = retirement.batch(&self.layout)?;
        self.propose(publication::control_group(&self.layout), request, batch)
    }

    /// Durably resolve the selected manifest against its exact pending plan.
    /// This retains all source dependencies; it does not authorize reclamation.
    pub fn confirm_publication(
        &mut self,
        request: u64,
        confirmation: publication::ConfirmPublication,
    ) -> Result<()> {
        let batch = confirmation.batch(&self.layout)?;
        self.propose(publication::control_group(&self.layout), request, batch)
    }

    /// Advance independent source cursors only after every selected source
    /// proves the exact durable closure. Completion permits the next plan;
    /// physical file reclamation still requires a durable application image.
    pub fn advance_publication(
        &mut self,
        request: u64,
        advancement: publication::AdvancePublication,
    ) -> Result<()> {
        let batch = advancement.batch(&self.layout, &self.limits)?;
        self.propose(publication::control_group(&self.layout), request, batch)
    }

    /// Verify a catalog quorum-read attestation and persist the exact complete
    /// table prefix in its source group. Completion, never enqueue, pins it.
    pub fn pin_source(&mut self, request: u64, permit: source::Permit) -> Result<()> {
        let group = permit.selection().group;
        let batch = permit.batch(&self.layout, &self.limits)?;
        self.propose(group, request, batch)
    }

    /// Refresh only the row ceiling of the same catalog-signed source pin.
    /// Every voter must support RefreshRows before this command is submitted.
    pub fn refresh_source_pin_rows(&mut self, request: u64, permit: source::Permit) -> Result<()> {
        let group = permit.selection().group;
        let batch = permit.refresh_rows_batch(&self.layout, &self.limits)?;
        self.propose(group, request, batch)
    }

    /// Persist a catalog-authorized source closure and reject delayed pin
    /// requests for the closed plan. Retire selected payload metadata while
    /// preserving latest producer receipts; physical collection is separate.
    pub fn close_source(&mut self, request: u64, permit: source::ClosurePermit) -> Result<()> {
        let group = permit.closure().group;
        let batch = permit.batch(&self.layout, &self.limits)?;
        self.propose(group, request, batch)
    }

    /// Forced closure of a catalog-confirmed publication whose exact closure
    /// is repeatedly rejected as `Prefix`. Logs every recovery as WARN.
    pub fn recover_source_closure(
        &mut self,
        request: u64,
        permit: source::ClosurePermit,
    ) -> Result<()> {
        let group = permit.closure().group;
        let batch = permit.recover_batch(&self.layout, &self.limits)?;
        self.propose(group, request, batch)
    }

    /// Local applied view, not a quorum read or proof that an owner is current.
    pub fn publisher(&self, table: Uuid) -> Result<Option<&publication::Table>> {
        self.healthy()?;
        Ok(self
            .groups
            .get(&publication::control_group(&self.layout))
            .context("catalog group not hosted")?
            .state
            .catalog
            .tables
            .get(&table))
    }

    /// Replicate a trusted producer lifecycle command. Completion is released
    /// only after durable quorum commit; an ambiguous open must retry its exact CAS.
    pub fn producer_command(&mut self, request: u64, command: producer::Command) -> Result<()> {
        let group = command.group;
        self.propose(group, request, command.batch(&self.layout, &self.limits)?)
    }

    /// Ok means queued locally, NOT durable or committed. A token may have only
    /// one unresolved request on this node. No retry result bypasses consensus.
    pub fn propose(&mut self, group: u64, request: u64, batch: Batch) -> Result<()> {
        let entry_body_bytes = batch.body.len();
        let mut phase = "health";
        self.propose_inner(group, request, batch, &mut phase)
            .map_err(|error| {
                // No await or other Raft owner intervenes between the failed
                // operation and this observation. Failed cap admission leaves
                // uncommitted_size unchanged in raft-rs 0.7.
                let raft = self.groups.get(&group).map(|g| &g.raw.raft);
                let node_is_member = raft.map(|r| r.prs().get(self.id).is_some());
                let lead_transferee = raft.and_then(|r| r.lead_transferee);
                let uncommitted_bytes = raft.map(|r| r.uncommitted_size());
                let class = if phase == "raft_step"
                    && matches!(
                        error.downcast_ref::<raft::Error>(),
                        Some(raft::Error::ProposalDropped)
                    ) {
                    // Match step_leader's branch order, not an error string.
                    if node_is_member == Some(false) {
                        "proposal_dropped_nonmember"
                    } else if lead_transferee.is_some() {
                        "proposal_dropped_transfer"
                    } else if uncommitted_bytes.is_some_and(|bytes| {
                        bytes != 0
                            && (bytes as u64).saturating_add(entry_body_bytes as u64)
                                > self.limits.max_uncommitted_bytes
                    }) {
                        "proposal_dropped_uncommitted_capacity"
                    } else {
                        "proposal_dropped_unclassified"
                    }
                } else if let Some(validation) =
                    error.downcast_ref::<crate::record::ValidationError>()
                {
                    match validation {
                        crate::record::ValidationError::EmptyBody => "empty_body",
                        crate::record::ValidationError::ZeroSequence => "zero_sequence",
                        crate::record::ValidationError::BodyTooLarge { .. } => "body_too_large",
                        crate::record::ValidationError::LengthMismatch { .. } => "length_mismatch",
                        crate::record::ValidationError::DigestMismatch => "digest_mismatch",
                    }
                } else if error.is::<crate::admission::DiskBudgetExhausted>() {
                    "disk_budget"
                } else if let Some(rejection) = error.downcast_ref::<ProposalRejection>() {
                    match rejection {
                        ProposalRejection::NotLeader => "not_leader",
                        ProposalRejection::PendingCapacity => "pending_capacity",
                        ProposalRejection::RetainedPayload => "retained_payload",
                        ProposalRejection::RetainedRecords => "retained_records",
                    }
                } else if error.is::<raft::Error>() {
                    "raft_other"
                } else {
                    "unclassified"
                };
                let failure = ProposalFailure {
                    node: self.id,
                    group,
                    request,
                    unix_ms: std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_millis()
                        .min(u128::from(u64::MAX)) as u64,
                    phase,
                    class,
                    role: raft.map(|r| match r.state {
                        StateRole::Follower => "follower",
                        StateRole::Candidate => "candidate",
                        StateRole::PreCandidate => "pre_candidate",
                        StateRole::Leader => "leader",
                    }),
                    term: raft.map(|r| r.term),
                    node_is_member,
                    lead_transferee,
                    uncommitted_bytes,
                    max_uncommitted_bytes: self.limits.max_uncommitted_bytes,
                    entry_body_bytes,
                };
                error.context(failure)
            })
    }

    fn propose_inner(
        &mut self,
        group: u64,
        request: u64,
        batch: Batch,
        phase: &mut &'static str,
    ) -> Result<()> {
        self.healthy()?;
        *phase = "request_token";
        ensure!(
            !self.request_pending(request),
            "request token already pending"
        );
        *phase = "record_validation";
        state::validate_meta(
            &self.layout,
            group,
            &self.limits,
            &batch.meta,
            &batch.body,
            true,
        )?;
        *phase = "group";
        let g = self.groups.get_mut(&group).context("unhosted group")?;
        *phase = "leadership";
        ensure!(
            g.raw.raft.state == StateRole::Leader,
            ProposalRejection::NotLeader
        );
        *phase = "pending_capacity";
        ensure!(
            g.pending.len() + g.reads.len() < self.limits.max_pending as usize,
            ProposalRejection::PendingCapacity
        );
        if batch.meta.kind == crate::record::RecordKind::Data {
            // Early record-count backpressure. Without it every append past
            // the cap is proposed, replicated, fsynced and committed only to
            // apply as `Applied::Capacity` (state.rs), burning log/checkpoint
            // space while producers retry. This is a leader-local pre-check
            // against applied state; apply still enforces the exact cap, so
            // replay and voters stay deterministic. An exact duplicate of the
            // lane's latest receipt is still proposed so it resolves to its
            // original `Accepted` index.
            let inflight_records = g
                .pending
                .values()
                .filter(|(_, meta, _)| meta.kind == crate::record::RecordKind::Data)
                .count() as u64;
            let duplicate = g
                .state
                .producers
                .get(&(batch.meta.stream, batch.meta.bucket, batch.meta.producer))
                .is_some_and(|(old, _)| *old == batch.meta);
            *phase = "retained_records";
            if !duplicate
                && (g.state.accepted.len() as u64).saturating_add(inflight_records)
                    >= self.limits.max_records
            {
                retire_metrics::refused_records(group, batch.meta.stream);
                return Err(ProposalRejection::RetainedRecords.into());
            }
            *phase = "retained_payload";
            if let Some(limit) = self.limits.retained_payload_limit() {
                // Applied unretired payload plus proposals not yet applied.
                let inflight = g
                    .pending
                    .values()
                    .filter(|(_, meta, _)| meta.kind == crate::record::RecordKind::Data)
                    .fold(0u64, |n, (_, meta, _)| n.saturating_add(meta.body_bytes));
                ensure!(
                    g.state
                        .accepted_payload_bytes
                        .saturating_add(inflight)
                        .saturating_add(batch.body.len() as u64)
                        <= limit,
                    ProposalRejection::RetainedPayload
                );
            }
        }
        let index = g.raw.raft.raft_log.last_index() + 1;
        let term = g.raw.raft.term;
        *phase = "disk_reservation";
        let bytes = batch
            .body
            .len()
            .checked_add(PROPOSAL_DISK_OVERHEAD)
            .context("proposal disk reservation overflow")?;
        let is_data = batch.meta.kind == crate::record::RecordKind::Data;
        let reserved = g
            .raw
            .store()
            .disk_budget()
            .map(|budget| budget.reserve(bytes, is_data))
            .transpose();
        if is_data {
            match &reserved {
                Err(error) if error.is::<crate::admission::DiskBudgetExhausted>() => {
                    g.snapshot_disk_refusal = Some((term, bytes));
                }
                Ok(_) => g.snapshot_disk_refusal = None,
                _ => {}
            }
        }
        let reservation = reserved?;
        // RawNode::propose accepts Vec and would copy the opaque Bytes. This is
        // the equivalent raft-rs proposal path with shared entry.data ownership.
        *phase = "metadata_encoding";
        let entry = Entry {
            index,
            term,
            context: state::encode_meta(&batch.meta)?.into(),
            data: batch.body,
            ..Default::default()
        };
        *phase = "async_capacity";
        #[cfg(feature = "runtime")]
        ensure!(
            g.accepts_async(std::slice::from_ref(&entry))?,
            ProposalRejection::PendingCapacity
        );
        let mut message = Message::default();
        message.set_msg_type(MessageType::MsgPropose);
        message.from = self.id;
        message.set_entries(vec![entry].into());
        *phase = "raft_step";
        g.raw.raft.step(message)?;
        *phase = "queued_index";
        ensure!(
            g.raw.raft.raft_log.last_index() == index,
            "proposal was not queued"
        );
        g.pending
            .insert((index, term), (request, batch.meta, reservation));
        Ok(())
    }

    fn validate_packet(&self, packet: &Packet) -> Result<()> {
        ensure!(
            packet.cluster == self.layout.cluster
                && packet.layout == self.layout_hash
                && packet.policy == self.policy,
            "foreign replication scope or policy"
        );
        let voters = self
            .layout
            .groups
            .get(&packet.group)
            .context("unknown group")?;
        let message = &packet.message;
        ensure!(
            message.to == self.id && message.from != self.id && voters.contains(&message.from),
            "invalid Raft peer route"
        );
        ensure!(self.groups.contains_key(&packet.group), "unhosted group");
        ensure!(
            message.compute_size() <= 16 * 1024 * 1024,
            "oversized message"
        );
        Ok(())
    }

    pub fn step(&mut self, packet: Packet) -> Result<()> {
        self.healthy()?;
        self.validate_packet(&packet)?;
        let message = packet.message;
        ensure!(
            matches!(
                message.get_msg_type(),
                MessageType::MsgAppend
                    | MessageType::MsgAppendResponse
                    | MessageType::MsgHeartbeat
                    | MessageType::MsgHeartbeatResponse
                    | MessageType::MsgRequestVote
                    | MessageType::MsgRequestVoteResponse
                    | MessageType::MsgRequestPreVote
                    | MessageType::MsgRequestPreVoteResponse
                    | MessageType::MsgTimeoutNow
            ),
            "unsupported peer message"
        );
        ensure!(
            message.snapshot.is_none(),
            "snapshot requires receive_snapshot and step_snapshot"
        );
        let group = self
            .groups
            .get_mut(&packet.group)
            .context("unhosted group")?;
        if message.get_msg_type() == MessageType::MsgTimeoutNow {
            ensure!(
                message.from == group.raw.raft.leader_id
                    && message.term == group.raw.raft.term
                    && message.entries.is_empty(),
                "leader transfer must come from the current-term leader"
            );
        }
        // Current-term heartbeat responses refresh the leader's quorum without
        // adding log entries. Already admitted reads still wait for the normal
        // persisted Ready/application boundary before reaching callers.
        #[cfg(feature = "runtime")]
        ensure!(
            (group.raw.raft.state == StateRole::Leader
                && message.term == group.raw.raft.term
                && message.get_msg_type() == MessageType::MsgHeartbeatResponse
                && message.entries.is_empty())
                || group.accepts_durable_term_heartbeat(&message)?
                || group.accepts_peer_async(&message.entries)?,
            async_persist::PeerPersistenceCapacity
        );
        let reservation = if message.get_msg_type() == MessageType::MsgAppend
            && message.term >= group.raw.raft.term
        {
            let mut bytes = 0usize;
            for entry in &message.entries {
                // A retransmission of an existing entry needs no new payload
                // space. It must still reach Raft when the original ACK was lost.
                if entry.index < group.raw.raft.raft_log.first_index()
                    || group.raw.raft.raft_log.term(entry.index).ok() == Some(entry.term)
                {
                    continue;
                }
                bytes = bytes
                    .checked_add(entry.compute_size() as usize)
                    .and_then(|n| n.checked_add(4096))
                    .context("peer disk reservation overflow")?;
            }
            if bytes == 0 {
                None
            } else {
                group
                    .raw
                    .store()
                    .disk_budget()
                    // These entries have already passed their leader's
                    // proposal admission. A follower's lower producer ceiling
                    // must not block their durable quorum or later control
                    // entries that permit publication and reclamation.
                    // Keep every byte charged against the total node budget.
                    .map(|budget| budget.reserve(bytes, false))
                    .transpose()?
            }
        } else {
            None
        };
        // Refuse new payloads that cannot fit before scanning their bodies.
        // Every admitted entry (including retransmissions) is still validated
        // before Raft can change term or append any prefix. Validation failure
        // drops the reservation without changing the log or acknowledging it.
        for entry in &message.entries {
            state::validate_entry(&self.layout, packet.group, &self.limits, entry, true)?;
        }
        let before = group.raft_role_and_term();
        let append_ack = (message.get_msg_type() == MessageType::MsgAppendResponse
            && !message.reject
            && message.term == before.1)
            .then_some((message.from, message.index));
        group.raw.step(message)?;
        group.record_leadership_acquired(before);
        if let Some((peer, index)) = append_ack {
            group.advance_snapshot_recovery(peer, index);
        }
        if let Some(reservation) = reservation {
            // Keep queued entries charged across sibling-group admission until
            // poll persists them or Raft discards them. No peer ACK precedes it.
            group.peer_reservations.push(reservation);
        }
        Ok(())
    }

    /// Drives Ready work. Storage is synchronous by default; runtime may offload
    /// ordinary writes, while checkpoint/snapshot barriers may still block.
    /// The transport may drop output messages;
    /// Raft will retransmit. On error NONE of this call's events are released.
    pub fn poll(&mut self) -> Result<Events> {
        self.poll_inner(None)
    }

    /// Dispatch ordinary non-snapshot Ready messages before local persistence.
    /// The callback must not block. Messages requiring persistence, snapshots,
    /// completions and quorum reads retain the synchronous poll boundary.
    /// An error may follow an early message; it never establishes a durable ACK.
    #[cfg(feature = "runtime")]
    pub(crate) fn poll_with_early_messages(
        &mut self,
        mut send: impl FnMut(Packet),
    ) -> Result<Events> {
        self.poll_inner(Some(&mut send))
    }

    fn poll_inner(&mut self, send: Option<&mut dyn FnMut(Packet)>) -> Result<Events> {
        self.healthy()?;
        let result = self.drive(send);
        if result.is_err() {
            self.failed = true;
        } else {
            for group in self.groups.values_mut() {
                #[cfg(feature = "runtime")]
                if group.persistence.is_some()
                    && !group.raw.raft.raft_log.unstable.entries.is_empty()
                {
                    continue;
                }
                group.peer_reservations.clear();
            }
        }
        result
    }

    fn drive(&mut self, mut early: Option<&mut dyn FnMut(Packet)>) -> Result<Events> {
        let mut events = Events::default();
        for (id, group) in &mut self.groups {
            let mut outbound = Vec::new();
            #[cfg(feature = "runtime")]
            {
                events.completions.append(&mut group.deferred_completions);
                outbound.append(&mut group.deferred_messages);
                if group.persistence.is_some() {
                    group.drive_async(*id, &self.limits, &mut events, &mut outbound)?;
                }
            }
            // Every member arrived before this fresh quorum barrier. Seal the
            // batch before sending: later arrivals cannot reuse its responses.
            if group.raw.raft.state == StateRole::Leader {
                #[cfg(feature = "runtime")]
                let admitted = group.accepts_async(&[])?;
                #[cfg(not(feature = "runtime"))]
                let admitted = true;
                if let Some(context) = admitted
                    .then(|| group.reads.take_barrier(group.raw.raft.term))
                    .flatten()
                {
                    group.raw.read_index(context);
                }
            }
            #[cfg(feature = "runtime")]
            let synchronous = group.persistence.is_none();
            #[cfg(not(feature = "runtime"))]
            let synchronous = true;
            #[cfg(feature = "runtime")]
            if !synchronous {
                group.drive_async(*id, &self.limits, &mut events, &mut outbound)?;
            }
            while synchronous && group.raw.has_ready() {
                let mut ready = group.raw.ready();
                if let Some(send) = early.as_deref_mut() {
                    // raft-rs separates these from persisted_messages. Keep
                    // snapshots on the existing captured-image/feedback path.
                    for message in ready.take_messages() {
                        if message.snapshot.is_some()
                            || message.get_msg_type() == MessageType::MsgSnapshot
                        {
                            outbound.push(message);
                        } else {
                            send(Packet {
                                cluster: self.layout.cluster,
                                layout: self.layout_hash,
                                policy: self.policy,
                                group: *id,
                                message,
                            });
                        }
                    }
                }
                if ready.snapshot().is_empty() {
                    group.raw.store().persist(ready.entries(), ready.hs())?;
                } else {
                    images::install_received(group, &ready, *id, &mut events)?;
                }
                outbound.extend(ready.take_messages());
                outbound.extend(ready.take_persisted_messages());
                for read in ready.take_read_states() {
                    group.reads.confirm(&read.request_ctx, read.index)?;
                }
                apply(
                    group,
                    *id,
                    ready.take_committed_entries(),
                    &self.limits,
                    &mut events,
                )?;
                let mut light = group.raw.advance(ready);
                if light.commit_index().is_some() {
                    group
                        .raw
                        .store()
                        .persist(&[], Some(&group.raw.raft.hard_state()))?;
                }
                outbound.extend(light.take_messages());
                apply(
                    group,
                    *id,
                    light.take_committed_entries(),
                    &self.limits,
                    &mut events,
                )?;
                group.raw.advance_apply();
            }
            // Old-term pending entries may still commit after leader loss. They
            // must not be reported as a definite rejection or leak forever.
            let uncertain: Vec<_> = group
                .pending
                .keys()
                .copied()
                .filter(|(_, term)| {
                    #[cfg(feature = "runtime")]
                    if !group.persistence_idle() {
                        return false;
                    }
                    group.raw.raft.state != StateRole::Leader || *term != group.raw.raft.term
                })
                .collect();
            for key in uncertain {
                let (request, _, _reservation) = group.pending.remove(&key).unwrap();
                events.completions.push(Completion {
                    group: *id,
                    request,
                    outcome: Outcome::Unknown,
                });
            }
            events.reads.extend(group.reads.finish(
                query::Cut {
                    cluster: self.layout.cluster,
                    layout: self.layout_hash,
                    group: *id,
                    term: group.raw.raft.term,
                    quorum_index: 0,
                    applied: group.state.applied,
                },
                &group.state,
                group.raw.raft.state == StateRole::Leader,
                |query, cut, state| {
                    query.evaluate(
                        state,
                        cut,
                        &self.layout,
                        &self.limits,
                        source::QuerySigners {
                            catalog: self.signer.as_deref(),
                            source: self.source_signers.get(id).map(Arc::as_ref),
                        },
                    )
                },
            )?);
            events
                .messages
                .extend(outbound.into_iter().map(|message| Packet {
                    cluster: self.layout.cluster,
                    layout: self.layout_hash,
                    policy: self.policy,
                    group: *id,
                    message,
                }));
        }
        self.healthy()?;
        Ok(events)
    }

    /// Local accepted rows at this durable applied cut. This is not a quorum
    /// read or a producer ACK and cannot be used to shortcut retry completion.
    pub fn accepted(&self, group: u64, after: u64, limit: usize) -> Result<Page> {
        self.healthy()?;
        let state = &self.groups.get(&group).context("unhosted group")?.state;
        state.page(after, limit)
    }

    pub fn read_accepted(&self, group: u64, index: u64) -> Result<Option<Batch>> {
        self.healthy()?;
        let group = self.groups.get(&group).context("unhosted group")?;
        let Some(meta) = group.state.accepted.get(&index) else {
            return Ok(None);
        };
        let image_body = group
            .image
            .as_ref()
            .map(|image| image.read_for_validation(index))
            .transpose()?
            .flatten();
        let limit = self.limits.max_record_bytes as usize;
        let body = if let Some(body) = image_body {
            // Pack ranges have no individual storage checksum.
            meta.validate_payload(&body, limit)?;
            body
        } else {
            // Admission, peer reception and recovery validate the digest before
            // accepting a record. Native reads check the complete block CRC on
            // cache fill and bind the entry to this accepted metadata. Rely on
            // those checks instead of rescanning the payload on every fetch.
            let body = images::read_log_body(group.raw.store(), index, meta)?;
            meta.check_body_length(body.len(), limit)?;
            body
        };
        Ok(Some(Batch {
            meta: meta.clone(),
            body,
        }))
    }
}

fn apply(
    group: &mut Group,
    id: u64,
    entries: Vec<Entry>,
    limits: &Limits,
    events: &mut Events,
) -> Result<()> {
    let durable = group.raw.store().durable_commit()?;
    for entry in entries {
        ensure!(
            entry.index <= durable,
            "application precedes durable commit"
        );
        let result = group.state.apply(&entry, limits)?;
        retire_metrics::applied(id, entry.index);
        if let Some((request, meta, _reservation)) =
            group.pending.remove(&(entry.index, entry.term))
        {
            ensure!(
                state::decode_meta(&entry.context)? == meta,
                "pending proposal identity changed"
            );
            events.completions.push(Completion {
                group: id,
                request,
                outcome: Outcome::Committed(result.context("pending proposal applied as blank")?),
            });
        }
    }
    Ok(())
}
