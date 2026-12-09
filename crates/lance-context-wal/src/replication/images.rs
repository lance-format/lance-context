use super::*;
use checkpoint::{Cut, Image, Loaded, Part};
use raft_proto::eraftpb::Snapshot;
#[cfg(not(feature = "runtime"))]
use std::sync::atomic::{AtomicBool, Ordering};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::{Mutex, Weak},
};
#[cfg(feature = "runtime")]
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

mod collection;
pub use collection::{ImageCollection, ImageCollectionProgress};

pub(super) struct Owner {
    directory: PathBuf,
    #[cfg(not(feature = "runtime"))]
    busy: AtomicBool,
    #[cfg(feature = "runtime")]
    slot: Arc<Semaphore>,
    groups: BTreeSet<u64>,
    registry: Mutex<Registry>,
    snapshot_waiters: Mutex<BTreeMap<(u64, u64), usize>>,
    // Images keep this owner alive. Its engine lock excludes a new incarnation
    // until readers and transfers from the old incarnation have released them.
    store: GroupLog,
}

#[derive(Default)]
struct Registry {
    live: BTreeMap<(u64, Uuid), Weak<Image>>,
    // A split group owner may be dropped while its siblings keep running.
    // Its durable recovery image remains required even without a live Arc.
    installed: BTreeMap<u64, (u64, Uuid)>,
    installed_segments: BTreeMap<u64, BTreeSet<(u64, Uuid)>>,
    // The durable receive pointer also protects files if completion delivery is
    // cancelled before Group receives its Arc. No Owner -> Image strong cycle.
    candidates: BTreeMap<u64, Candidate>,
}
struct Candidate {
    index: u64,
    identity: (u64, Uuid),
    segments: BTreeSet<(u64, Uuid)>,
}
impl Owner {
    pub(super) fn configure_disk(
        self: &Arc<Self>,
        options: crate::raft_log::DiskOptions,
    ) -> Result<()> {
        let _permit = self.acquire()?;
        self.store.configure_disk(options)
    }
    pub(super) fn store(&self) -> &GroupLog {
        &self.store
    }
    pub fn new(directory: &Path, groups: BTreeSet<u64>, store: GroupLog) -> Result<Arc<Self>> {
        Ok(Arc::new(Self {
            directory: directory.canonicalize()?,
            #[cfg(not(feature = "runtime"))]
            busy: AtomicBool::new(false),
            #[cfg(feature = "runtime")]
            slot: Arc::new(Semaphore::new(1)),
            groups,
            registry: Mutex::new(Registry::default()),
            snapshot_waiters: Mutex::new(BTreeMap::new()),
            store,
        }))
    }

    pub fn track(self: &Arc<Self>, image: &Arc<Image>) -> Result<()> {
        let key = image.identity();
        ensure!(self.groups.contains(&key.0), "unhosted application image");
        image.keep_owner(self)?;
        let mut registry = self
            .registry
            .lock()
            .map_err(|_| anyhow::anyhow!("image registry poisoned"))?;
        let live = &mut registry.live;
        live.retain(|_, image| image.strong_count() > 0);
        if let Some(previous) = live.get(&key).and_then(Weak::upgrade) {
            ensure!(
                Arc::ptr_eq(&previous, image),
                "duplicate live image identity"
            );
        } else {
            live.insert(key, Arc::downgrade(image));
        }
        Ok(())
    }

    pub fn installed(self: &Arc<Self>, image: &Arc<Image>) -> Result<()> {
        self.track(image)?;
        let index = image.snapshot()?.get_metadata().index;
        let mut registry = self
            .registry
            .lock()
            .map_err(|_| anyhow::anyhow!("image registry poisoned"))?;
        let key = image.identity();
        registry.installed.insert(key.0, key);
        registry
            .installed_segments
            .insert(key.0, image.protected_files());
        drop(registry);
        if let Err(error) = self.release_candidate_through(key.0, index) {
            checkpoint::candidate_warning(key.0, "cleanup", &error);
        }
        Ok(())
    }

    fn release_candidate_through(&self, group: u64, index: u64) -> Result<()> {
        let mut registry = self
            .registry
            .lock()
            .map_err(|_| anyhow::anyhow!("image registry poisoned"))?;
        if registry
            .candidates
            .get(&group)
            .is_some_and(|candidate| candidate.index <= index)
        {
            checkpoint::remove_candidate(&self.directory, group)?;
            registry.candidates.remove(&group);
        }
        Ok(())
    }

    pub(super) fn track_candidate(self: &Arc<Self>, image: &Arc<Image>) -> Result<()> {
        self.track(image)?;
        let identity = image.identity();
        let index = image.snapshot()?.get_metadata().index;
        self.registry
            .lock()
            .map_err(|_| anyhow::anyhow!("image registry poisoned"))?
            .candidates
            .insert(
                identity.0,
                Candidate {
                    index,
                    identity,
                    segments: image.protected_files(),
                },
            );
        Ok(())
    }

    fn retain_candidate(self: &Arc<Self>, image: &Arc<Image>) -> Result<()> {
        let group = image.identity().0;
        let index = image.snapshot()?.get_metadata().index;
        if self
            .registry
            .lock()
            .map_err(|_| anyhow::anyhow!("image registry poisoned"))?
            .candidates
            .get(&group)
            .is_some_and(|candidate| candidate.index >= index)
        {
            return Ok(());
        }
        checkpoint::publish_candidate(&self.directory, image, self.store.disk_budget())?;
        self.track_candidate(image)
    }
    fn acquire(self: &Arc<Self>) -> Result<Permit> {
        #[cfg(feature = "runtime")]
        {
            let slot = self
                .slot
                .clone()
                .try_acquire_owned()
                .map_err(|_| anyhow::anyhow!("node image builder/receiver busy"))?;
            Ok(Permit(self.clone(), slot))
        }
        #[cfg(not(feature = "runtime"))]
        {
            self.busy
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .map_err(|_| anyhow::anyhow!("node image builder/receiver busy"))?;
            Ok(Permit(self.clone()))
        }
    }

    #[cfg(feature = "peer-transport")]
    pub(super) fn snapshot_waiter(
        self: &Arc<Self>,
        group: u64,
        index: u64,
    ) -> Result<SnapshotWaiter> {
        let mut waiters = self
            .snapshot_waiters
            .lock()
            .map_err(|_| anyhow::anyhow!("snapshot waiters poisoned"))?;
        *waiters.entry((group, index)).or_default() += 1;
        Ok(SnapshotWaiter(self.clone(), (group, index)))
    }

    fn newer_snapshot(&self, group: u64, index: u64) -> Result<Option<u64>> {
        let waiters = self
            .snapshot_waiters
            .lock()
            .map_err(|_| anyhow::anyhow!("snapshot waiters poisoned"))?;
        Ok(waiters
            .range((group, index)..=(group, u64::MAX))
            .next_back()
            .map(|(&(_, incoming), _)| incoming)
            .filter(|&incoming| incoming > index))
    }

    // Used by admitted snapshot connections and the single maintenance task.
    // Waiting owns no control credit, file worker or disk charge.
    #[cfg(feature = "peer-transport")]
    pub(super) async fn acquire_queued(self: &Arc<Self>) -> Result<Permit> {
        let slot = self
            .slot
            .clone()
            .acquire_owned()
            .await
            .context("node image slot closed")?;
        Ok(Permit(self.clone(), slot))
    }
}

/// Advisory only: this validated incoming header has not been installed by Raft.
#[cfg(feature = "peer-transport")]
pub(super) struct SnapshotWaiter(Arc<Owner>, (u64, u64));
#[cfg(feature = "peer-transport")]
impl Drop for SnapshotWaiter {
    fn drop(&mut self) {
        // Remove only this connection's registration, including on timeout.
        let mut waiters = self
            .0
            .snapshot_waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let count = waiters
            .get_mut(&self.1)
            .expect("registered snapshot waiter");
        *count -= 1;
        if *count == 0 {
            waiters.remove(&self.1);
        }
    }
}

/// A local, uninstalled build yielded to a waiting snapshot; no install is implied.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct CheckpointYield {
    pub group: u64,
    pub index: u64,
    pub incoming_index: u64,
}

pub(crate) enum CheckpointBuild {
    Prepared(PreparedCheckpoint),
    Superseded(CheckpointYield),
}

pub(super) struct Permit(
    Arc<Owner>,
    #[cfg(feature = "runtime")]
    #[allow(dead_code)]
    OwnedSemaphorePermit,
);
#[cfg(not(feature = "runtime"))]
impl Drop for Permit {
    fn drop(&mut self) {
        self.0.busy.store(false, Ordering::Release);
    }
}

/// Captures a committed application cut without copying payload bodies. Run it
/// on a bounded blocking worker; the node may keep polling and appending. One
/// build/receive permit spans every group sharing this physical node. It also
/// prevents another checkpoint from compacting this task's captured log input.
pub struct CheckpointTask {
    permit: Permit,
    store: GroupLog,
    previous: Option<Arc<Image>>,
    layout: Arc<Layout>,
    limits: Limits,
    cut: Cut,
    state: State,
    checksum: checkpoint::PayloadChecksum,
}
impl CheckpointTask {
    #[cfg(feature = "service")]
    pub(crate) fn with_record_digests(mut self, enabled: bool) -> Self {
        self.checksum = if enabled {
            checkpoint::PayloadChecksum::Records
        } else {
            checkpoint::PayloadChecksum::Bytes
        };
        self
    }

    pub fn run(self) -> Result<PreparedCheckpoint> {
        match self.run_inner(false)? {
            CheckpointBuild::Prepared(prepared) => Ok(prepared),
            CheckpointBuild::Superseded(_) => unreachable!("uninterruptible checkpoint"),
        }
    }

    #[cfg(feature = "service")]
    pub(crate) fn run_yielding(self) -> Result<CheckpointBuild> {
        self.run_inner(true)
    }

    fn run_inner(self, allow_yield: bool) -> Result<CheckpointBuild> {
        let Self {
            permit,
            store,
            previous,
            layout,
            limits,
            cut,
            state,
            checksum,
        } = self;
        let group = cut.group;
        let index = cut.index;
        if allow_yield {
            if let Some(incoming_index) = permit.0.newer_snapshot(group, index)? {
                return Ok(CheckpointBuild::Superseded(CheckpointYield {
                    group,
                    index,
                    incoming_index,
                }));
            }
        }
        let disk = permit
            .0
            .store
            .disk_budget()
            .map(|budget| {
                budget.reserve_files(&checkpoint::incremental_sizes(
                    &layout,
                    &limits,
                    &cut,
                    &state,
                    previous.as_deref(),
                )?)
            })
            .transpose()?;
        let mut incoming_index = None;
        let built = checkpoint::build_incremental_yielding(
            &permit.0.directory,
            &layout,
            &limits,
            cut,
            state,
            previous.as_deref(),
            checksum,
            |index, meta| {
                read_body(
                    &store,
                    previous.as_deref(),
                    index,
                    meta,
                    limits.max_record_bytes as usize,
                )
            },
            || {
                incoming_index = if allow_yield {
                    permit.0.newer_snapshot(group, index)?
                } else {
                    None
                };
                Ok(incoming_index.is_some())
            },
        )?;
        let loaded = match built {
            checkpoint::Build::Prepared(loaded) => loaded,
            checkpoint::Build::Superseded(paths) => {
                // All writers have closed. Keep image admission until the new
                // files are removed and their reservation is reconciled. The
                // previous image and every referenced pack remain untouched.
                let _files = store.image_collection_guard()?;
                let mut cleanup = Ok(());
                for path in paths {
                    if let Err(error) = std::fs::remove_file(&path) {
                        if cleanup.is_ok() {
                            cleanup = Err(anyhow::Error::from(error).context(format!(
                                "remove superseded checkpoint {}",
                                path.display()
                            )));
                        }
                    }
                }
                let sync = std::fs::File::open(&permit.0.directory)
                    .and_then(|directory| directory.sync_all());
                drop(disk);
                let refresh = store.refresh_disk_exclusive();
                cleanup?;
                sync.context("sync superseded checkpoint cleanup")?;
                refresh?;
                return Ok(CheckpointBuild::Superseded(CheckpointYield {
                    group,
                    index,
                    incoming_index: incoming_index.expect("superseding snapshot cut"),
                }));
            }
        };
        permit.0.track(&loaded.image)?;
        Ok(CheckpointBuild::Prepared(PreparedCheckpoint {
            permit,
            group,
            loaded,
            received: None,
        }))
    }
}

/// Complete, validated and synced files. This value cannot be constructed from
/// unverified descriptors. Holding it reserves the node's image worker slot;
/// dropping a local build leaves orphan files. A completed received image also
/// attempts to publish one durable reuse pointer, independent of Raft acceptance.
pub struct PreparedCheckpoint {
    permit: Permit,
    group: u64,
    loaded: Loaded,
    received: Option<Packet>,
}
impl PreparedCheckpoint {
    /// The hosted group bound to these fully validated image files.
    pub fn group(&self) -> u64 {
        self.group
    }
    #[cfg(feature = "runtime")]
    pub(super) fn index(&self) -> u64 {
        self.loaded.state.applied
    }
    pub fn image(&self) -> Arc<Image> {
        self.loaded.image.clone()
    }
}

/// Bounded transfer state. Socket I/O stays outside the Raft owner; move this
/// object to the admitted worker and feed exact, sequential file chunks.
pub struct SnapshotReceiver {
    packet: Packet,
    receiver: checkpoint::Receiver,
    // Declared after receiver: buffered file writes must finish before the
    // pending charge turns into counted retained growth, including on Drop.
    _disk: Vec<crate::admission::FileReservation>,
    payload_reservation: Option<crate::admission::FileReservation>,
    // Release the image/engine owner only after buffered writers and accounting.
    permit: Permit,
}
impl SnapshotReceiver {
    pub(in crate::replication) fn plan_batch(
        &mut self,
        records: &[checkpoint::Record],
    ) -> Result<Vec<bool>> {
        let missing = self.receiver.missing(records)?;
        let bytes: u64 = records
            .iter()
            .zip(&missing)
            .filter(|(_, missing)| **missing)
            .map(|(record, _)| record.bytes)
            .sum();
        if bytes > 0 {
            if let Some(budget) = self.permit.0.store.disk_budget() {
                ensure!(
                    self.payload_reservation.is_none(),
                    "previous snapshot batch still charged"
                );
                self.payload_reservation = Some(budget.reserve_files(&[bytes])?);
            }
        }
        self.receiver.accept_batch(records, &missing)?;
        Ok(missing)
    }
    pub(in crate::replication) fn finish_batch(&mut self) -> Result<()> {
        // Flush buffered writes before converting the batch's pending charge to
        // retained growth. Refresh may already have counted these physical bytes;
        // do not carry every completed batch's reservation into the next admission.
        if self.payload_reservation.is_some() {
            self.receiver.finish_batch()?;
            drop(self.payload_reservation.take());
            if let Some(budget) = self.permit.0.store.disk_budget() {
                budget.refresh()?;
            }
        }
        Ok(())
    }
    pub fn write(&mut self, part: Part, offset: u64, bytes: &[u8]) -> Result<()> {
        self.receiver.write(part, offset, bytes)
    }
    pub fn finish(self) -> Result<PreparedCheckpoint> {
        let loaded = self.receiver.finish()?;
        self.permit.0.track(&loaded.image)?;
        // Publish only after complete validation/fsync, on the same admitted
        // file worker and before delivery to the Raft owner can be cancelled.
        if let Err(error) = self.permit.0.retain_candidate(&loaded.image) {
            // Cache persistence cannot veto a fully verified Raft installation.
            checkpoint::candidate_warning(self.packet.group, "publish", &error);
        }
        Ok(PreparedCheckpoint {
            permit: self.permit,
            group: self.packet.group,
            loaded,
            received: Some(self.packet),
        })
    }
}

pub(super) fn read_body(
    store: &GroupLog,
    image: Option<&Image>,
    index: u64,
    meta: &BatchMeta,
    limit: usize,
) -> Result<bytes::Bytes> {
    if let Some(image) = image {
        if let Some(body) = image.read_for_validation(index)? {
            // Pack ranges have no individual storage checksum. Validate them
            // before a new pack's digest could bless damaged source bytes.
            meta.validate_payload(&body, limit)?;
            return Ok(body);
        }
    }
    // Admission, peer reception and recovery validate the payload digest.
    // Native reads check the complete block CRC on cache fill and bind its
    // metadata to this captured record, just as in Node::read_accepted.
    read_log_body(store, index, meta)
}

pub(super) fn read_log_body(
    store: &impl Storage,
    index: u64,
    meta: &BatchMeta,
) -> Result<bytes::Bytes> {
    let mut entries = store.entries(
        index,
        index + 1,
        None,
        raft::GetEntriesContext::empty(false),
    )?;
    let entry = entries.pop().context("missing application image input")?;
    ensure!(entry.index == index, "image input index mismatch");
    ensure!(
        &state::decode_meta(&entry.context)? == meta,
        "accepted metadata mismatch"
    );
    Ok(entry.data)
}

impl Node {
    pub fn prepare_checkpoint(&self, group: u64, id: Uuid) -> Result<CheckpointTask> {
        self.prepare_checkpoint_admitted(group, id, self.images.acquire()?)?
            .context("no new committed state to checkpoint")
    }

    pub(super) fn prepare_checkpoint_admitted(
        &self,
        group: u64,
        id: Uuid,
        permit: Permit,
    ) -> Result<Option<CheckpointTask>> {
        self.healthy()?;
        ensure!(
            Arc::ptr_eq(&permit.0, &self.images),
            "foreign node image worker"
        );
        ensure!(!id.is_nil(), "nil application image id");
        let g = self.groups.get(&group).context("unhosted group")?;
        // A snapshot received while admission waited may already cover the
        // observed cut. Inspect the current owner state after gaining the slot.
        if g.state.applied <= g.raw.store().checkpoint_index()? {
            return Ok(None);
        }
        let cut = Cut {
            group,
            id,
            index: g.state.applied,
            term: g.raw.store().term(g.state.applied)?,
        };
        Ok(Some(CheckpointTask {
            permit,
            store: g.raw.store().durable_log().clone(),
            previous: g.image.clone(),
            layout: self.layout.clone(),
            limits: self.limits.clone(),
            cut,
            state: g.state.clone(),
            checksum: checkpoint::PayloadChecksum::Bytes,
        }))
    }

    /// Install a completed local build. Inputs after the captured cut remain in
    /// the log. The full image is now available for a lagging follower's transfer;
    /// callers must service MsgSnapshot before enabling periodic compaction.
    /// This logically compacts only; it does not bound retained disk space.
    pub fn install_checkpoint(&mut self, prepared: PreparedCheckpoint) -> Result<()> {
        self.install_checkpoint_retaining(prepared, 0)
    }

    /// Keep a byte-bounded replication tail without replaying it on recovery.
    /// Retained entries remain subject to the node's existing disk admission.
    pub fn install_checkpoint_retaining(
        &mut self,
        prepared: PreparedCheckpoint,
        retained_bytes: u64,
    ) -> Result<()> {
        self.healthy()?;
        ensure!(
            Arc::ptr_eq(&prepared.permit.0, &self.images),
            "foreign node image worker"
        );
        ensure!(
            prepared.received.is_none(),
            "received image needs step_snapshot"
        );
        let g = self
            .groups
            .get_mut(&prepared.group)
            .context("unhosted group")?;
        let snapshot = prepared.loaded.image.snapshot()?;
        ensure!(
            prepared.loaded.state.applied <= g.state.applied,
            "checkpoint exceeds applied state"
        );
        // The image permit excludes another checkpoint; draining this owner
        // only persists appends and cannot move the native prefix boundary.
        let protected_first = g.checkpoint_recovery_first(&snapshot, retained_bytes)?;
        #[cfg(feature = "runtime")]
        if let Err(error) = g.quiesce(prepared.group, &self.limits) {
            self.failed = true;
            return Err(error);
        }
        if let Err(error) = g
            .raw
            .store()
            .checkpoint_retaining_from(&snapshot, retained_bytes, protected_first)
            .and_then(|_| self.images.installed(&prepared.loaded.image))
        {
            self.failed = true;
            return Err(error);
        }
        g.image = Some(prepared.loaded.image);
        g.release_candidate_through(prepared.loaded.state.applied);
        #[cfg(feature = "runtime")]
        g.resume_persistence()?;
        Ok(())
    }

    /// The candidate covers already durable/applied state and its files are
    /// synced. Make those bytes readable before native prefix compaction runs;
    /// the runtime retains both image owners and withholds installation success.
    #[cfg(feature = "runtime")]
    pub(super) fn start_async_checkpoint(
        &mut self,
        prepared: &PreparedCheckpoint,
        retained_bytes: u64,
    ) -> Result<Option<Arc<Image>>> {
        self.healthy()?;
        ensure!(
            Arc::ptr_eq(&prepared.permit.0, &self.images),
            "foreign node image worker"
        );
        ensure!(
            prepared.received.is_none(),
            "received image needs step_snapshot"
        );
        let g = self
            .groups
            .get_mut(&prepared.group)
            .context("unhosted group")?;
        ensure!(
            prepared.loaded.state.applied <= g.state.applied,
            "checkpoint exceeds applied state"
        );
        let snapshot = prepared.loaded.image.snapshot()?;
        let protected_first = g.checkpoint_recovery_first(&snapshot, retained_bytes)?;
        if let Err(error) = g.start_checkpoint_write(snapshot, retained_bytes, protected_first) {
            // A staged view or an accepted task must never be discarded as if
            // the original I/O had not happened. Shutdown joins the same writer.
            self.failed = true;
            return Err(error);
        }
        Ok(g.image.replace(prepared.loaded.image.clone()))
    }

    #[cfg(feature = "runtime")]
    pub(super) fn finish_async_checkpoint(&mut self, prepared: &PreparedCheckpoint) -> Result<()> {
        self.healthy()?;
        let g = self
            .groups
            .get_mut(&prepared.group)
            .context("unhosted group")?;
        ensure!(
            g.raw.store().checkpoint_index()? == prepared.loaded.state.applied,
            "checkpoint has no original durable receipt"
        );
        ensure!(
            g.image
                .as_ref()
                .is_some_and(|image| Arc::ptr_eq(image, &prepared.loaded.image)),
            "checkpoint image changed before completion"
        );
        if let Err(error) = self.images.installed(&prepared.loaded.image) {
            self.failed = true;
            return Err(error);
        }
        g.release_candidate_through(prepared.loaded.state.applied);
        Ok(())
    }

    /// Capture immediately after poll, before installing another checkpoint.
    /// Keep the returned Arc until the outgoing transfer finishes. A transport
    /// can discard an obsolete message and report failure so Raft retries.
    pub fn snapshot_image(&self, group: u64, snapshot: &Snapshot) -> Result<Arc<Image>> {
        self.healthy()?;
        let image = self
            .groups
            .get(&group)
            .context("unhosted group")?
            .image
            .as_ref()
            .context("no installed application image")?;
        ensure!(
            image.snapshot()? == *snapshot,
            "outgoing snapshot is obsolete"
        );
        Ok(image.clone())
    }

    /// Validate an incoming descriptor and return exact file lengths without
    /// creating files. Disk admission must precede `receive_snapshot`.
    pub fn snapshot_sizes(&self, packet: &Packet) -> Result<[u64; 2]> {
        self.healthy()?;
        self.validate_packet(packet)?;
        ensure!(
            packet.message.get_msg_type() == MessageType::MsgSnapshot
                && packet.message.entries.is_empty()
                && packet.message.has_snapshot(),
            "expected snapshot-only message"
        );
        checkpoint::snapshot_sizes(
            packet.message.get_snapshot(),
            &self.layout,
            &self.limits,
            packet.group,
        )
    }

    pub fn receive_snapshot(&self, packet: Packet, local_id: Uuid) -> Result<SnapshotReceiver> {
        let permit = self.images.acquire()?;
        self.receive_snapshot_admitted(packet, local_id, permit)
    }

    pub(super) fn receive_snapshot_admitted(
        &self,
        packet: Packet,
        local_id: Uuid,
        permit: Permit,
    ) -> Result<SnapshotReceiver> {
        self.receive_snapshot_mode(packet, local_id, permit, false)
    }

    pub(in crate::replication) fn receive_snapshot_mode(
        &self,
        packet: Packet,
        local_id: Uuid,
        permit: Permit,
        incremental: bool,
    ) -> Result<SnapshotReceiver> {
        ensure!(
            Arc::ptr_eq(&permit.0, &self.images),
            "foreign node image worker"
        );
        let mut sizes = self.snapshot_sizes(&packet)?;
        if incremental {
            sizes[1] = 0;
        }
        let disk = self
            .images
            .store
            .disk_budget()
            .map(|budget| budget.reserve_files(&sizes))
            .transpose()?;
        let mut receiver = checkpoint::Receiver::new(
            &self.images.directory,
            packet.message.get_snapshot(),
            self.layout.clone(),
            self.limits.clone(),
            packet.group,
            local_id,
        )?;
        let mut disk: Vec<_> = disk.into_iter().collect();
        if incremental {
            if let Some(budget) = self.images.store.disk_budget() {
                disk.push(budget.reserve_files(&[receiver.incremental_map_bytes()?])?);
            }
            let group = self
                .groups
                .get(&packet.group)
                .context("unhosted snapshot group")?;
            receiver.enable_incremental(group.reuse_image()?)?;
        }
        Ok(SnapshotReceiver {
            permit,
            packet,
            receiver,
            _disk: disk,
            payload_reservation: None,
        })
    }

    /// Only a complete image can reach RawNode. It may now be stale and ignored;
    /// otherwise poll persists the received snapshot, HardState and new suffix
    /// atomically before releasing the follower response. Keep polling during
    /// download; no Ready is retained across a network or file wait.
    pub fn step_snapshot(&mut self, prepared: PreparedCheckpoint) -> Result<()> {
        self.step_snapshot_accepted(prepared).map(|_| ())
    }

    pub(super) fn step_snapshot_accepted(
        &mut self,
        mut prepared: PreparedCheckpoint,
    ) -> Result<bool> {
        self.healthy()?;
        ensure!(
            Arc::ptr_eq(&prepared.permit.0, &self.images),
            "foreign node image worker"
        );
        let mut packet = prepared
            .received
            .take()
            .context("local image needs install_checkpoint")?;
        self.validate_packet(&packet)?;
        let snapshot = prepared.loaded.image.snapshot()?;
        packet.message.set_snapshot(snapshot.clone());
        let g = self
            .groups
            .get_mut(&prepared.group)
            .context("unhosted group")?;
        ensure!(
            g.incoming.is_none(),
            "poll the previous received snapshot first"
        );
        #[cfg(feature = "runtime")]
        if let Err(error) = g.quiesce(prepared.group, &self.limits) {
            self.failed = true;
            return Err(error);
        }
        let stepped = g.raw.step(packet.message);
        #[cfg(feature = "runtime")]
        g.resume_persistence()?;
        stepped?;
        let candidate_index = prepared.loaded.state.applied;
        let installed = g.raw.store().checkpoint_index()?;
        if candidate_index > installed
            && g.candidate.as_ref().map(|(index, _)| *index).unwrap_or(0) < candidate_index
        {
            g.candidate = Some((candidate_index, prepared.loaded.image.clone()));
        }
        if g.raw.raft.raft_log.unstable.snapshot.as_ref() == Some(&snapshot) {
            g.incoming = Some(prepared);
            return Ok(true);
        }
        if let Err(error) = self
            .images
            .release_candidate_through(prepared.group, installed)
        {
            checkpoint::candidate_warning(prepared.group, "cleanup", &error);
        }
        g.release_candidate_through(installed);
        Ok(false)
    }

    pub fn report_snapshot(&mut self, group: u64, to: u64, delivered: bool) -> Result<()> {
        self.healthy()?;
        ensure!(
            to != self.id
                && self
                    .layout
                    .groups
                    .get(&group)
                    .context("unknown group")?
                    .contains(&to),
            "invalid snapshot destination"
        );
        self.groups
            .get_mut(&group)
            .context("unhosted group")?
            .raw
            .report_snapshot(
                to,
                if delivered {
                    raft::SnapshotStatus::Finish
                } else {
                    raft::SnapshotStatus::Failure
                },
            );
        Ok(())
    }
}

pub(super) fn install_received(
    g: &mut Group,
    ready: &raft::Ready,
    id: u64,
    events: &mut Events,
) -> Result<()> {
    let prepared = g
        .incoming
        .take()
        .context("received Raft snapshot has no prepared application image")?;
    ensure!(
        prepared.loaded.image.snapshot()? == *ready.snapshot(),
        "prepared image differs from Ready"
    );
    g.raw.store().install_snapshot(
        ready.snapshot(),
        ready.entries(),
        ready.hs().context("received snapshot has no HardState")?,
    )?;
    prepared.permit.0.installed(&prepared.loaded.image)?;
    g.state = prepared.loaded.state;
    g.image = Some(prepared.loaded.image);
    g.release_candidate_through(g.state.applied);
    for (_, (request, _, _reservation)) in std::mem::take(&mut g.pending) {
        events.completions.push(Completion {
            group: id,
            request,
            outcome: Outcome::Unknown,
        });
    }
    Ok(())
}
