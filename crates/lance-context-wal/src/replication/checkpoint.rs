//! Immutable application images and bounded file transfer. Payloads stay opaque;
//! building and loading an image never decode Arrow or concatenate its bodies.
//! File I/O belongs on a bounded worker, outside the Raft owner. Only a later
//! durable Raft transition can durably install a prepared image. A local image
//! of already applied state may serve reads while its metadata sync is pending;
//! the owner retains both generations until the original receipt. Files are retained on
//! errors; images omit retired bodies but physical collection is separate.

use super::*;
use bincode::Options;
use bytes::Bytes;
use raft_proto::eraftpb::{ConfState, Snapshot};
use ring::digest::{Context as DigestContext, SHA256};
use std::{
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    path::PathBuf,
};

fn format(limits: &Limits) -> u32 {
    if limits.producer_slots == 0 {
        9
    } else {
        10
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PayloadChecksum {
    Bytes,
    Records,
}

fn magic(limits: &Limits, checksum: PayloadChecksum) -> &'static [u8; 8] {
    match (limits.producer_slots == 0, checksum) {
        (true, PayloadChecksum::Bytes) => b"LCWALCP9",
        (false, PayloadChecksum::Bytes) => b"LCWALCPA",
        (true, PayloadChecksum::Records) => b"LCWALCPB",
        (false, PayloadChecksum::Records) => b"LCWALCPC",
    }
}
pub const CHUNK_BYTES: usize = 1024 * 1024;

mod candidate;
mod segments;
pub(super) use candidate::{candidate_warning, open_candidate, publish_candidate, remove_candidate};
pub(super) use segments::{incremental_sizes, Record, RECORD_BATCH};

const MAX_DESCRIPTOR_BYTES: u64 = 4096;

fn codec() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
        .with_limit(MAX_DESCRIPTOR_BYTES)
        .reject_trailing_bytes()
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Binding {
    cluster: Uuid,
    layout: [u8; 32],
    policy: [u8; 32],
    group: u64,
    index: u64,
    term: u64,
    voters: [u64; 3],
}

impl Binding {
    fn new(layout: &Layout, limits: &Limits, group: u64, index: u64, term: u64) -> Result<Self> {
        let layout_hash = layout.fingerprint()?;
        ensure!(
            index > 0 && index < u64::MAX && term > 0,
            "invalid image cut"
        );
        Ok(Self {
            cluster: layout.cluster,
            layout: layout_hash,
            policy: Sha256::digest(limits.identity()?).into(),
            group,
            index,
            term,
            voters: layout.groups.get(&group).context("unknown image group")?[..].try_into()?,
        })
    }

    fn validate(&self, layout: &Layout, limits: &Limits, group: u64) -> Result<()> {
        ensure!(
            *self == Self::new(layout, limits, group, self.index, self.term)?,
            "foreign application image scope, policy or membership"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Descriptor {
    format: u32,
    binding: Binding,
    id: Uuid,
    records: u64,
    producers: u64,
    tables: u64,
    pins: u64,
    closed: u64,
    retired: u64,
    metadata_bytes: u64,
    payload_bytes: u64,
    metadata_digest: [u8; 32],
    payload_digest: [u8; 32],
}

fn metadata_limit(limits: &Limits) -> u64 {
    // A framed record needs at most 8 + 4 + 256 bytes, plus a bounded header.
    // limits.identity() validates all policy maxima before this is used.
    (limits.max_records + limits.max_producers) * 268
        + limits.max_tables * (publication::MAX_BASE_TABLE_BYTES as u64 + 4)
        + limits.max_tables.min(limits.max_active_plans)
            * (publication::MAX_PLAN_BYTES as u64 + limits.max_descriptor_bytes + 4096)
        + limits.max_tables.min(limits.max_active_plans) * (source::MAX_PIN_BYTES as u64 + 4)
        + limits.max_manifest_records * 2048
        + limits.max_tables * (256 + publication::advance_metadata_bytes())
        + limits.max_tables * (source::MAX_CLOSED_BYTES as u64 + 4)
        + limits.max_producers * (state::MAX_RETIRED_BYTES as u64 + 4)
        + u64::from(limits.producer_slots) * (producer::MAX_CELL_BYTES as u64 + 4)
        + 1024
}

impl Descriptor {
    fn checksum(&self) -> PayloadChecksum {
        match self.format {
            11 | 12 => PayloadChecksum::Records,
            _ => PayloadChecksum::Bytes,
        }
    }

    fn validate(&self, layout: &Layout, limits: &Limits, group: u64) -> Result<()> {
        self.binding.validate(layout, limits, group)?;
        ensure!(
            (self.format == format(limits) || self.format == format(limits) + 2)
                && !self.id.is_nil()
                && self.records <= super::APPLY_MAX_RECORDS
                && self.producers <= limits.max_producers
                && self.retired <= self.producers
                && self.tables <= limits.max_tables
                && self.pins <= limits.max_tables.min(limits.max_active_plans)
                && self.closed <= limits.max_tables
                && (group == publication::control_group(layout) || self.tables == 0)
                && self.metadata_bytes <= metadata_limit(limits)
                && self.payload_bytes <= self.records * limits.max_record_bytes,
            "application image format or bounds mismatch"
        );
        Ok(())
    }

    fn snapshot(&self) -> Result<Snapshot> {
        let mut snapshot = Snapshot::default();
        let metadata = snapshot.mut_metadata();
        metadata.index = self.binding.index;
        metadata.term = self.binding.term;
        metadata.set_conf_state(ConfState {
            voters: self.binding.voters.to_vec(),
            ..Default::default()
        });
        snapshot.data = codec().serialize(self)?.into();
        ensure!(
            u64::from(snapshot.compute_size()) <= MAX_DESCRIPTOR_BYTES,
            "oversized image descriptor"
        );
        Ok(snapshot)
    }

    fn decode(snapshot: &Snapshot, layout: &Layout, limits: &Limits, group: u64) -> Result<Self> {
        ensure!(
            u64::from(snapshot.compute_size()) <= MAX_DESCRIPTOR_BYTES,
            "oversized image descriptor"
        );
        let descriptor: Self = codec().deserialize(&snapshot.data)?;
        descriptor.validate(layout, limits, group)?;
        ensure!(
            descriptor.snapshot()? == *snapshot,
            "image descriptor and Raft cut disagree"
        );
        Ok(descriptor)
    }

    fn paths(&self, directory: &Path) -> [PathBuf; 2] {
        let name = format!("context-application-{}-{}", self.binding.group, self.id);
        [
            directory.join(format!("{name}.state")),
            directory.join(format!("{name}.pack")),
        ]
    }
}

pub(super) fn snapshot_sizes(
    snapshot: &Snapshot,
    layout: &Layout,
    limits: &Limits,
    group: u64,
) -> Result<[u64; 2]> {
    let descriptor = Descriptor::decode(snapshot, layout, limits, group)?;
    Ok([descriptor.metadata_bytes, descriptor.payload_bytes])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Metadata,
    Payload,
}
impl Part {
    fn slot(self) -> usize {
        match self {
            Self::Metadata => 0,
            Self::Payload => 1,
        }
    }
}

#[derive(Clone, Debug)]
struct Location {
    offset: u64,
    bytes: usize,
    digest: [u8; 32],
}

/// Open immutable files keep an outgoing transfer or reader attached to its
/// captured image. Collection retains its files while any image owner is alive.
pub struct Image {
    descriptor: Descriptor,
    files: [File; 2],
    owner: std::sync::OnceLock<Arc<super::images::Owner>>,
    #[cfg(not(unix))]
    paths: [PathBuf; 2],
    locations: BTreeMap<u64, Location>,
    segments: Option<segments::Segments>,
    // Durable Records images may open with only metadata/root and file bounds
    // verified. Such records must be checked before reusing their file ranges.
    payload_verified: bool,
}
impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Image")
            .field("descriptor", &self.descriptor)
            .finish_non_exhaustive()
    }
}

impl Image {
    pub(super) fn identity(&self) -> (u64, Uuid) {
        (self.descriptor.binding.group, self.descriptor.id)
    }

    pub(super) fn keep_owner(&self, owner: &Arc<super::images::Owner>) -> Result<()> {
        ensure!(
            Arc::ptr_eq(self.owner.get_or_init(|| owner.clone()), owner),
            "foreign application image owner"
        );
        Ok(())
    }

    pub fn snapshot(&self) -> Result<Snapshot> {
        self.descriptor.snapshot()
    }

    pub fn bytes(&self, part: Part) -> u64 {
        match part {
            Part::Metadata => self.descriptor.metadata_bytes,
            Part::Payload => self.descriptor.payload_bytes,
        }
    }

    /// Return at most one MiB from a captured image. Transport authentication,
    /// deadlines and node-wide network/disk admission belong to the caller.
    pub fn chunk(&self, part: Part, offset: u64, bytes: usize) -> Result<Bytes> {
        ensure!(
            (1..=CHUNK_BYTES).contains(&bytes)
                && offset
                    .checked_add(bytes as u64)
                    .is_some_and(|end| end <= self.bytes(part)),
            "invalid image chunk range"
        );
        self.read_at(part, offset, bytes)
    }

    fn read_at(&self, part: Part, offset: u64, bytes: usize) -> Result<Bytes> {
        if part == Part::Payload {
            if let Some(segments) = &self.segments {
                return segments.read(offset, bytes);
            }
        }
        let slot = part.slot();
        ensure!(
            self.files[slot].metadata()?.len() == self.bytes(part),
            "image file size changed"
        );
        let mut body = vec![0; bytes];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.files[slot].read_exact_at(&mut body, offset)?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom};
            // Independently opened cursors avoid try_clone's shared seek offset.
            let mut file = File::open(&self.paths[slot])?;
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut body)?;
        }
        Ok(body.into())
    }

    /// The caller must validate this body against its captured BatchMeta.
    /// Unlike native log blocks, these pack ranges have no individual CRC.
    pub(super) fn read_for_validation(&self, index: u64) -> Result<Option<Bytes>> {
        let Some(location) = self.locations.get(&index) else {
            return Ok(None);
        };
        Ok(Some(self.read_at(
            Part::Payload,
            location.offset,
            location.bytes,
        )?))
    }

    // Reference selection calls this on the existing image file worker before
    // promising reuse in the missing mask. Size estimates remain metadata-only.
    fn verify_reused_record(&self, index: u64) -> Result<()> {
        if self.payload_verified {
            return Ok(());
        }
        let location = self
            .locations
            .get(&index)
            .context("missing reusable image record")?;
        let mut digest = DigestContext::new(&SHA256);
        let mut offset = 0;
        while offset < location.bytes {
            let bytes = (location.bytes - offset).min(CHUNK_BYTES);
            let body = self.read_at(Part::Payload, location.offset + offset as u64, bytes)?;
            digest.update(&body);
            offset += bytes;
        }
        ensure!(
            digest.finish().as_ref() == location.digest,
            "image record checksum mismatch"
        );
        Ok(())
    }
}

pub(super) struct Loaded {
    pub image: Arc<Image>,
    pub state: State,
}

pub(super) struct Cut {
    pub group: u64,
    pub index: u64,
    pub term: u64,
    pub id: Uuid,
}

struct Writer {
    file: BufWriter<File>,
    digest: Option<DigestContext>,
    bytes: u64,
    limit: u64,
    failed: bool,
}
impl Writer {
    fn new(path: &Path, limit: u64) -> Result<Self> {
        Ok(Self {
            file: BufWriter::new(OpenOptions::new().create_new(true).write(true).open(path)?),
            digest: Some(DigestContext::new(&SHA256)),
            bytes: 0,
            limit,
            failed: false,
        })
    }
    fn receiving(path: &Path, limit: u64) -> Result<Self> {
        let mut writer = Self::new(path, limit)?;
        // Full reception validates persisted bytes in load(); delta reception
        // validates each new record while receiving against verified metadata.
        writer.digest = None;
        Ok(writer)
    }
    fn sync(mut self) -> Result<Self> {
        ensure!(!self.failed, "image writer failed; abandon this candidate");
        self.file.flush()?;
        self.file.get_ref().sync_all()?;
        Ok(self)
    }
    fn finish(self) -> Result<(u64, [u8; 32])> {
        let writer = self.sync()?;
        let mut digest = [0; 32];
        digest.copy_from_slice(
            writer
                .digest
                .context("image builder needs a digest")?
                .finish()
                .as_ref(),
        );
        Ok((writer.bytes, digest))
    }
}
impl Write for Writer {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if self.failed {
            return Err(std::io::Error::other("image writer failed"));
        }
        if (bytes.len() as u64) > self.limit - self.bytes {
            return Err(std::io::Error::other("image file exceeds bound"));
        }
        let n = match self.file.write(bytes) {
            Ok(n) => n,
            Err(error) => {
                self.failed = true;
                return Err(error);
            }
        };
        self.bytes += n as u64;
        if let Some(digest) = &mut self.digest {
            digest.update(&bytes[..n]);
        }
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        let result = self.file.flush();
        if result.is_err() {
            self.failed = true;
        }
        result
    }
}

struct Reader {
    file: BufReader<File>,
    digest: DigestContext,
    bytes: u64,
}
impl Reader {
    fn new(path: &Path, expected: u64) -> Result<Self> {
        let file = File::open(path)?;
        ensure!(
            file.metadata()?.len() == expected,
            "image file length mismatch"
        );
        Ok(Self {
            file: BufReader::new(file),
            digest: DigestContext::new(&SHA256),
            bytes: 0,
        })
    }
    fn finish(mut self, bytes: u64, digest: Option<[u8; 32]>) -> Result<File> {
        let mut extra = [0];
        ensure!(
            self.read(&mut extra)? == 0 && self.bytes == bytes,
            "trailing image bytes"
        );
        if let Some(digest) = digest {
            ensure!(
                self.digest.finish().as_ref() == digest,
                "image file checksum mismatch"
            );
        }
        Ok(self.file.into_inner())
    }
}
impl Read for Reader {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        let n = self.file.read(bytes)?;
        self.bytes += n as u64;
        self.digest.update(&bytes[..n]);
        Ok(n)
    }
}

fn write_u64(out: &mut impl Write, value: u64) -> Result<()> {
    out.write_all(&value.to_le_bytes())?;
    Ok(())
}
fn read_u64(input: &mut impl Read) -> Result<u64> {
    let mut bytes = [0; 8];
    input.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}
fn write_frame(out: &mut impl Write, bytes: &[u8]) -> Result<()> {
    out.write_all(&u32::try_from(bytes.len())?.to_le_bytes())?;
    out.write_all(bytes)?;
    Ok(())
}
fn read_frame<const N: usize>(input: &mut impl Read) -> Result<([u8; N], usize)> {
    let mut length = [0; 4];
    input.read_exact(&mut length)?;
    let length = u32::from_le_bytes(length) as usize;
    ensure!(length > 0 && length <= N, "oversized image metadata frame");
    let mut bytes = [0; N];
    input.read_exact(&mut bytes[..length])?;
    Ok((bytes, length))
}
fn read_dynamic_frame(input: &mut impl Read, maximum: usize) -> Result<Vec<u8>> {
    let mut length = [0; 4];
    input.read_exact(&mut length)?;
    let length = u32::from_le_bytes(length) as usize;
    ensure!(
        length > 0 && length <= maximum,
        "oversized publisher image frame"
    );
    // Plan metadata is larger than a record header. Allocate its actual bounded
    // length on the heap rather than putting the maximum frame on the stack.
    let mut bytes = vec![0; length];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}
fn write_meta(out: &mut impl Write, index: u64, meta: &BatchMeta) -> Result<()> {
    write_u64(out, index)?;
    write_frame(out, &state::encode_meta(meta)?)
}
fn read_meta(input: &mut impl Read) -> Result<(u64, BatchMeta)> {
    let index = read_u64(input)?;
    let (bytes, n) = read_frame::<256>(input)?;
    Ok((index, state::decode_meta(&bytes[..n])?))
}

fn locations(state: &State) -> Result<(BTreeMap<u64, Location>, u64)> {
    let mut offset = 0u64;
    let mut locations = BTreeMap::new();
    for (index, meta) in &state.accepted {
        locations.insert(
            *index,
            Location {
                offset,
                bytes: usize::try_from(meta.body_bytes)?,
                digest: meta.digest,
            },
        );
        offset = offset
            .checked_add(meta.body_bytes)
            .context("image payload size overflow")?;
    }
    Ok((locations, offset))
}

// Format 11/12 binds the ordered record identities instead of concatenated
// bodies. Metadata has its own checksum; full load still verifies every body,
// while durable startup can defer bodies protected by this record root.
fn record_digest(locations: &BTreeMap<u64, Location>) -> [u8; 32] {
    let mut digest = DigestContext::new(&SHA256);
    digest.update(b"lance-context-wal/checkpoint-records/v1\0");
    digest.update(&(locations.len() as u64).to_le_bytes());
    for (index, location) in locations {
        digest.update(&index.to_le_bytes());
        digest.update(&(location.bytes as u64).to_le_bytes());
        digest.update(&location.digest);
    }
    let mut result = [0; 32];
    result.copy_from_slice(digest.finish().as_ref());
    result
}

fn write_metadata(
    metadata: &mut impl Write,
    descriptor: &Descriptor,
    state: &State,
    limits: &Limits,
) -> Result<()> {
    metadata.write_all(magic(limits, descriptor.checksum()))?;
    write_frame(metadata, &codec().serialize(&descriptor.binding)?)?;
    write_u64(metadata, descriptor.records)?;
    write_u64(metadata, descriptor.producers)?;
    write_u64(metadata, descriptor.tables)?;
    write_u64(metadata, descriptor.pins)?;
    write_u64(metadata, descriptor.closed)?;
    write_u64(metadata, descriptor.retired)?;
    for (index, meta) in &state.accepted {
        write_meta(metadata, *index, meta)?;
    }
    for (meta, index) in state.producers.values() {
        write_meta(metadata, *index, meta)?;
    }
    for table in state.catalog.tables.values() {
        write_frame(metadata, &publication::encode_table(table)?)?;
    }
    for pin in state.pins.values() {
        write_frame(metadata, &source::encode_pin(pin)?)?;
    }
    for closed in state.closed.values() {
        write_frame(metadata, &source::encode_closed(closed)?)?;
    }
    for (key, retired) in &state.retired {
        write_frame(metadata, &state::encode_retired(*key, *retired)?)?;
    }
    // A flat, policy-sized cell table; decoding never trusts an allocation count
    // supplied by the file. Zero-slot groups retain the exact legacy layout.
    if limits.producer_slots > 0 {
        write_u64(metadata, u64::from(limits.producer_slots))?;
        for cell in &state.producer_slots {
            write_frame(metadata, &producer::encode_cell(cell)?)?;
        }
    }
    Ok(())
}

#[derive(Default)]
struct Count(u64);
impl Write for Count {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| std::io::Error::other("image length overflow"))?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Count only bounded metadata; payloads remain opaque and are never decoded or
/// copied here. The writer uses the same encoder, so this is its exact length.
pub(super) fn build_sizes(
    layout: &Layout,
    limits: &Limits,
    cut: &Cut,
    state: &State,
) -> Result<[u64; 2]> {
    let payload_bytes = state.accepted.values().try_fold(0u64, |n, meta| {
        n.checked_add(meta.body_bytes)
            .context("image payload overflow")
    })?;
    let descriptor = Descriptor {
        format: format(limits),
        binding: Binding::new(layout, limits, cut.group, cut.index, cut.term)?,
        id: cut.id,
        records: state.accepted.len() as u64,
        producers: state.producers.len() as u64,
        tables: state.catalog.tables.len() as u64,
        pins: state.pins.len() as u64,
        closed: state.closed.len() as u64,
        retired: state.retired.len() as u64,
        metadata_bytes: 0,
        payload_bytes,
        metadata_digest: [0; 32],
        payload_digest: [0; 32],
    };
    let mut count = Count::default();
    write_metadata(&mut count, &descriptor, state, limits)?;
    ensure!(
        count.0 <= metadata_limit(limits),
        "image metadata exceeds policy"
    );
    Ok([count.0, payload_bytes])
}

/// Inputs must be a captured, immutable applied cut. The owner retains its log
/// and prior image while this worker reads one bounded body at a time.
/// The callback must check source integrity and bind bytes to the supplied
/// metadata: native log reads use the block CRC and exact entry metadata;
/// prior image ranges require payload digest validation. This writer checks
/// lengths and hashes the complete output without rehashing each native input.
pub(super) fn build(
    directory: &Path,
    layout: &Layout,
    limits: &Limits,
    cut: Cut,
    state: State,
    read: impl FnMut(u64, &BatchMeta) -> Result<Bytes>,
) -> Result<Loaded> {
    build_incremental(
        directory,
        layout,
        limits,
        cut,
        state,
        None,
        PayloadChecksum::Bytes,
        read,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_incremental(
    directory: &Path,
    layout: &Layout,
    limits: &Limits,
    cut: Cut,
    state: State,
    previous: Option<&Image>,
    checksum: PayloadChecksum,
    read: impl FnMut(u64, &BatchMeta) -> Result<Bytes>,
) -> Result<Loaded> {
    match build_incremental_yielding(
        directory,
        layout,
        limits,
        cut,
        state,
        previous,
        checksum,
        read,
        || Ok(false),
    )? {
        Build::Prepared(loaded) => Ok(loaded),
        Build::Superseded(_) => unreachable!("uninterruptible checkpoint"),
    }
}

pub(super) enum Build {
    Prepared(Loaded),
    // These paths were all created successfully by this build; no writer remains.
    Superseded([PathBuf; 3]),
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_incremental_yielding(
    directory: &Path,
    layout: &Layout,
    limits: &Limits,
    cut: Cut,
    state: State,
    previous: Option<&Image>,
    checksum: PayloadChecksum,
    mut read: impl FnMut(u64, &BatchMeta) -> Result<Bytes>,
    mut superseded: impl FnMut() -> Result<bool>,
) -> Result<Build> {
    let Cut {
        group,
        index,
        term,
        id,
    } = cut;
    let binding = Binding::new(layout, limits, group, index, term)?;
    state.validate_checkpoint(layout, group, limits, binding.index)?;
    ensure!(!id.is_nil(), "nil application image id");
    let (locations, payload_bytes) = locations(&state)?;
    let mut descriptor = Descriptor {
        format: format(limits)
            + if checksum == PayloadChecksum::Records {
                2
            } else {
                0
            },
        binding,
        id,
        records: state.accepted.len() as u64,
        producers: state.producers.len() as u64,
        tables: state.catalog.tables.len() as u64,
        pins: state.pins.len() as u64,
        closed: state.closed.len() as u64,
        retired: state.retired.len() as u64,
        metadata_bytes: 0,
        payload_bytes,
        metadata_digest: [0; 32],
        payload_digest: [0; 32],
    };
    let paths = descriptor.paths(directory);
    let mut metadata = Writer::new(&paths[0], metadata_limit(limits))?;
    write_metadata(&mut metadata, &descriptor, &state, limits)?;
    (descriptor.metadata_bytes, descriptor.metadata_digest) = metadata.finish()?;
    let mut pack = Writer::new(&paths[1], payload_bytes)?;
    let mut map = segments::MapWriter::new(directory, &descriptor)?;
    let created = [
        paths[0].clone(),
        paths[1].clone(),
        paths[0].with_extension("segments"),
    ];
    let mut digest = DigestContext::new(&SHA256);
    for (index, meta) in &state.accepted {
        if superseded()? {
            drop(map);
            drop(pack);
            return Ok(Build::Superseded(created));
        }
        let reference =
            previous.and_then(|image| image.reusable(*index, meta.body_bytes, meta.digest));
        let (segment, offset) =
            if let (PayloadChecksum::Records, Some(reference)) = (checksum, reference) {
                // Authenticate a lazily opened record before adopting its range.
                // Already verified immutable Images need no repeated body read.
                previous
                    .expect("reusable reference has an image")
                    .verify_reused_record(*index)?;
                reference
            } else {
                let body = read(*index, meta)?;
                if checksum == PayloadChecksum::Records {
                    meta.validate_payload(&body, limits.max_record_bytes as usize)?;
                } else {
                    meta.check_body_length(body.len(), limits.max_record_bytes as usize)?;
                    // The logical digest remains the legacy wire checksum. Reused
                    // bytes are read/verified, but never rewritten into the new pack.
                    digest.update(&body);
                }
                if let Some(reference) = reference {
                    reference
                } else {
                    let offset = pack.bytes;
                    pack.write_all(&body)?;
                    (descriptor.id, offset)
                }
            };
        map.push(*index, segment, offset)?;
    }
    if superseded()? {
        drop(map);
        drop(pack);
        return Ok(Build::Superseded(created));
    }
    pack.sync()?;
    map.finish()?;
    if checksum == PayloadChecksum::Records {
        descriptor.payload_digest = record_digest(&locations);
    } else {
        descriptor
            .payload_digest
            .copy_from_slice(digest.finish().as_ref());
    }
    descriptor.validate(layout, limits, group)?;
    File::open(directory)?.sync_all()?;
    let files = [File::open(&paths[0])?, File::open(&paths[1])?];
    let segments = segments::Segments::open(directory, &descriptor, &locations)?;
    if superseded()? {
        drop(segments);
        drop(files);
        return Ok(Build::Superseded(created));
    }
    Ok(Build::Prepared(Loaded {
        image: Arc::new(Image {
            descriptor,
            files,
            owner: std::sync::OnceLock::new(),
            locations,
            segments,
            payload_verified: true,
            #[cfg(not(unix))]
            paths,
        }),
        state,
    }))
}

/// Process-wide progress of checkpoint pack verification during open/install.
/// Observation only: totals accumulate across every pack verified.
pub static REOPEN_READ_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static REOPEN_TOTAL_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct ValidatedMetadata {
    state: State,
    locations: BTreeMap<u64, Location>,
    file: File,
}

fn load_metadata(
    directory: &Path,
    descriptor: &Descriptor,
    layout: &Layout,
    limits: &Limits,
) -> Result<ValidatedMetadata> {
    let paths = descriptor.paths(directory);
    let mut metadata = Reader::new(&paths[0], descriptor.metadata_bytes)?;
    let mut actual_magic = [0; 8];
    metadata.read_exact(&mut actual_magic)?;
    ensure!(
        &actual_magic == magic(limits, descriptor.checksum()),
        "unsupported application image format"
    );
    let (binding, n) = read_frame::<512>(&mut metadata)?;
    ensure!(
        codec().deserialize::<Binding>(&binding[..n])? == descriptor.binding,
        "image metadata binding mismatch"
    );
    ensure!(
        read_u64(&mut metadata)? == descriptor.records
            && read_u64(&mut metadata)? == descriptor.producers
            && read_u64(&mut metadata)? == descriptor.tables
            && read_u64(&mut metadata)? == descriptor.pins
            && read_u64(&mut metadata)? == descriptor.closed
            && read_u64(&mut metadata)? == descriptor.retired,
        "image metadata count mismatch"
    );
    let mut state = State {
        applied: descriptor.binding.index,
        ..Default::default()
    };
    let mut previous = 0;
    for _ in 0..descriptor.records {
        let (index, meta) = read_meta(&mut metadata)?;
        ensure!(
            index > previous,
            "unordered or duplicate accepted image index"
        );
        state.accepted_payload_bytes = state.accepted_payload_bytes.saturating_add(meta.body_bytes);
        state.accepted.insert(index, meta);
        previous = index;
    }
    let mut previous = None;
    for _ in 0..descriptor.producers {
        let (index, meta) = read_meta(&mut metadata)?;
        let key = (meta.stream, meta.bucket, meta.producer);
        ensure!(
            previous.is_none_or(|old| old < key),
            "unordered or duplicate image producer"
        );
        state.producers.insert(key, (meta, index));
        previous = Some(key);
    }
    let mut previous = None;
    for _ in 0..descriptor.tables {
        let bytes = read_dynamic_frame(&mut metadata, publication::MAX_TABLE_BYTES)?;
        let table = publication::decode_table(&bytes)?;
        let id = table.authority.table;
        ensure!(
            previous.is_none_or(|old| old < id),
            "unordered or duplicate image table"
        );
        state.catalog.tables.insert(id, table);
        previous = Some(id);
    }
    let mut previous = None;
    for _ in 0..descriptor.pins {
        let bytes = read_dynamic_frame(&mut metadata, source::MAX_PIN_BYTES)?;
        let pin = source::decode_pin(&bytes)?;
        let table = pin.permit.selection().table;
        ensure!(
            previous.is_none_or(|old| old < table),
            "unordered or duplicate source pin"
        );
        state.pins.insert(table, Arc::new(pin));
        previous = Some(table);
    }
    let mut previous = None;
    for _ in 0..descriptor.closed {
        let bytes = read_dynamic_frame(&mut metadata, source::MAX_CLOSED_BYTES)?;
        let closed = source::decode_closed(&bytes)?;
        let table = closed.permit.closure().table;
        ensure!(
            previous.is_none_or(|old| old < table),
            "unordered or duplicate source closure"
        );
        state.closed.insert(table, Arc::new(closed));
        previous = Some(table);
    }
    let mut previous = None;
    for _ in 0..descriptor.retired {
        let (bytes, n) = read_frame::<{ state::MAX_RETIRED_BYTES }>(&mut metadata)?;
        let (key, retired) = state::decode_retired(&bytes[..n])?;
        ensure!(
            previous.is_none_or(|old| old < key),
            "unordered or duplicate retired boundary"
        );
        state.retired.insert(key, retired);
        previous = Some(key);
    }
    if limits.producer_slots > 0 {
        ensure!(
            read_u64(&mut metadata)? == u64::from(limits.producer_slots),
            "image producer slot count mismatch"
        );
        for _ in 0..limits.producer_slots {
            let (bytes, n) = read_frame::<{ producer::MAX_CELL_BYTES }>(&mut metadata)?;
            state
                .producer_slots
                .push(producer::decode_cell(&bytes[..n])?);
        }
    }
    let metadata_file =
        metadata.finish(descriptor.metadata_bytes, Some(descriptor.metadata_digest))?;
    state.validate_checkpoint(
        layout,
        descriptor.binding.group,
        limits,
        descriptor.binding.index,
    )?;
    let (locations, payload_bytes) = locations(&state)?;
    ensure!(
        payload_bytes == descriptor.payload_bytes,
        "image record lengths disagree with pack"
    );
    if descriptor.checksum() == PayloadChecksum::Records {
        ensure!(
            record_digest(&locations) == descriptor.payload_digest,
            "image record-root checksum mismatch"
        );
    }
    Ok(ValidatedMetadata {
        state,
        locations,
        file: metadata_file,
    })
}

pub(super) fn load(
    directory: &Path,
    snapshot: &Snapshot,
    layout: &Layout,
    limits: &Limits,
    group: u64,
) -> Result<Loaded> {
    load_image(directory, snapshot, layout, limits, group, false)
}

/// Open an already durable checkpoint. Records metadata authenticates each
/// body's identity; fetches and reference adoption validate bytes on demand.
/// Legacy Bytes images retain their complete concatenated checksum validation.
pub(super) fn open(
    directory: &Path,
    snapshot: &Snapshot,
    layout: &Layout,
    limits: &Limits,
    group: u64,
) -> Result<Loaded> {
    load_image(directory, snapshot, layout, limits, group, true)
}

fn load_image(
    directory: &Path,
    snapshot: &Snapshot,
    layout: &Layout,
    limits: &Limits,
    group: u64,
    defer_records: bool,
) -> Result<Loaded> {
    let descriptor = Descriptor::decode(snapshot, layout, limits, group)?;
    let ValidatedMetadata {
        state,
        locations,
        file: metadata_file,
    } = load_metadata(directory, &descriptor, layout, limits)?;
    let paths = descriptor.paths(directory);
    let payload_bytes = descriptor.payload_bytes;
    let whole_digest =
        (descriptor.checksum() == PayloadChecksum::Bytes).then_some(descriptor.payload_digest);
    let payload_verified = !defer_records || descriptor.checksum() != PayloadChecksum::Records;
    if let Some(segments) = segments::Segments::open(directory, &descriptor, &locations)? {
        if payload_verified {
            segments.verify(&locations, descriptor.payload_bytes, whole_digest)?;
        }
        return Ok(Loaded {
            image: Arc::new(Image {
                descriptor,
                files: [metadata_file, File::open(&paths[1])?],
                owner: std::sync::OnceLock::new(),
                locations,
                segments: Some(segments),
                payload_verified,
                #[cfg(not(unix))]
                paths,
            }),
            state,
        });
    }
    let mut pack = Reader::new(&paths[1], payload_bytes)?;
    let pack_file = if payload_verified {
        REOPEN_TOTAL_BYTES.fetch_add(payload_bytes, std::sync::atomic::Ordering::Relaxed);
        let mut scratch = [0; 64 * 1024];
        for location in locations.values() {
            let mut remaining = location.bytes;
            let mut hash = DigestContext::new(&SHA256);
            while remaining > 0 {
                let n = remaining.min(scratch.len());
                pack.read_exact(&mut scratch[..n])?;
                hash.update(&scratch[..n]);
                REOPEN_READ_BYTES.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
                remaining -= n;
            }
            ensure!(
                hash.finish().as_ref() == location.digest,
                "image record checksum mismatch"
            );
        }
        pack.finish(descriptor.payload_bytes, whole_digest)?
    } else {
        // Reader::new checked the complete flat file length. No payload byte
        // is exposed here; reads retain their per-record digest validation.
        pack.file.into_inner()
    };
    Ok(Loaded {
        image: Arc::new(Image {
            descriptor,
            files: [metadata_file, pack_file],
            owner: std::sync::OnceLock::new(),
            locations,
            segments: None,
            payload_verified,
            #[cfg(not(unix))]
            paths,
        }),
        state,
    })
}

/// One sequential receiver on a bounded blocking worker. No received bytes are
/// visible to Raft before finish validates and syncs both complete files.
pub(super) struct Receiver {
    directory: PathBuf,
    descriptor: Descriptor,
    layout: Arc<Layout>,
    limits: Limits,
    writers: [Writer; 2],
    incremental: Option<segments::Incremental>,
}
impl Receiver {
    pub fn new(
        directory: &Path,
        snapshot: &Snapshot,
        layout: Arc<Layout>,
        limits: Limits,
        group: u64,
        local_id: Uuid,
    ) -> Result<Self> {
        let mut descriptor = Descriptor::decode(snapshot, &layout, &limits, group)?;
        ensure!(
            !local_id.is_nil() && local_id != descriptor.id,
            "receiver needs a fresh local image id"
        );
        descriptor.id = local_id;
        let paths = descriptor.paths(directory);
        let writers = [
            Writer::receiving(&paths[0], descriptor.metadata_bytes)?,
            Writer::receiving(&paths[1], descriptor.payload_bytes)?,
        ];
        Ok(Self {
            directory: directory.to_path_buf(),
            descriptor,
            layout,
            limits,
            writers,
            incremental: None,
        })
    }

    pub fn write(&mut self, part: Part, offset: u64, bytes: &[u8]) -> Result<()> {
        ensure!(
            !bytes.is_empty() && bytes.len() <= CHUNK_BYTES,
            "invalid received image chunk size"
        );
        ensure!(
            part != Part::Metadata
                || self
                    .incremental
                    .as_ref()
                    .is_none_or(|progress| progress.metadata.is_none()),
            "metadata already validated"
        );
        let writer = &mut self.writers[part.slot()];
        ensure!(offset == writer.bytes, "noncontiguous received image chunk");
        if part == Part::Payload {
            if let Some(progress) = &mut self.incremental {
                if let Err(error) = progress.verify_payload(bytes) {
                    writer.failed = true;
                    return Err(error);
                }
            }
        }
        writer.write_all(bytes)?;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Loaded> {
        if self.incremental.is_some() {
            self.prepare_metadata()?;
        }
        // Keep the baseline image alive through map open; its immutable packs
        // remain owned until the receiver's outer image permit tracks this image.
        let mut baseline = None;
        let mut metadata = None;
        let payload = if let Some(progress) = self.incremental {
            ensure!(progress.bodies.is_empty(), "unverified incremental bodies");
            ensure!(
                progress.pending == 0
                    && progress.logical_bytes == self.descriptor.payload_bytes
                    && progress.records == self.descriptor.records,
                "incomplete incremental image"
            );
            progress.map.finish()?;
            baseline = progress.previous;
            metadata = progress.metadata;
            self.writers[1].bytes
        } else {
            self.descriptor.payload_bytes
        };
        let expected = [self.descriptor.metadata_bytes, payload];
        for (writer, expected) in self.writers.into_iter().zip(expected) {
            ensure!(
                writer.sync()?.bytes == expected,
                "incomplete received image"
            );
        }
        File::open(&self.directory)?.sync_all()?;
        if let Some(ValidatedMetadata {
            state,
            locations,
            file,
        }) = metadata
        {
            let paths = self.descriptor.paths(&self.directory);
            let segments = segments::Segments::open(&self.directory, &self.descriptor, &locations)?
                .context("received incremental segment map missing")?;
            // Every manifest identity matched the checksum-validated metadata;
            // every new body was hashed, and reused bodies were authenticated
            // before adopting their immutable ranges. Do not reread all packs
            // to recompute the redundant concatenated payload hash here.
            // Full-wire reception still verifies every body; legacy startup
            // also retains complete body and concatenated-hash verification.
            let loaded = Loaded {
                image: Arc::new(Image {
                    descriptor: self.descriptor,
                    files: [file, File::open(&paths[1])?],
                    owner: std::sync::OnceLock::new(),
                    locations,
                    segments: Some(segments),
                    payload_verified: true,
                    #[cfg(not(unix))]
                    paths,
                }),
                state,
            };
            drop(baseline);
            return Ok(loaded);
        }
        load(
            &self.directory,
            &self.descriptor.snapshot()?,
            &self.layout,
            &self.limits,
            self.descriptor.binding.group,
        )
    }
}

#[cfg(test)]
mod tests;
