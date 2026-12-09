//! Local immutable pack references. The Raft descriptor and network metadata
//! retain their logical legacy representation; this index is synced before install.
use super::*;
use std::collections::{BTreeSet, VecDeque};

const MAGIC: &[u8; 8] = b"LCWALSE1";

fn path(directory: &Path, group: u64, id: Uuid, extension: &str) -> PathBuf {
    directory.join(format!("context-application-{group}-{id}.{extension}"))
}

pub(super) fn map_bytes(records: u64) -> Result<u64> {
    records
        .checked_mul(32)
        .and_then(|n| n.checked_add(16))
        .context("segment map size overflow")
}

pub(super) struct MapWriter {
    writer: Writer,
    remaining: u64,
    previous: u64,
}
impl MapWriter {
    pub(super) fn new(directory: &Path, descriptor: &Descriptor) -> Result<Self> {
        let mut writer = Writer::new(
            &path(
                directory,
                descriptor.binding.group,
                descriptor.id,
                "segments",
            ),
            map_bytes(descriptor.records)?,
        )?;
        writer.write_all(MAGIC)?;
        write_u64(&mut writer, descriptor.records)?;
        Ok(Self {
            writer,
            remaining: descriptor.records,
            previous: 0,
        })
    }
    pub(super) fn push(&mut self, index: u64, segment: Uuid, offset: u64) -> Result<()> {
        ensure!(
            self.remaining > 0 && index > self.previous && !segment.is_nil(),
            "invalid segment map record"
        );
        write_u64(&mut self.writer, index)?;
        self.writer.write_all(segment.as_bytes())?;
        write_u64(&mut self.writer, offset)?;
        self.previous = index;
        self.remaining -= 1;
        Ok(())
    }
    pub(super) fn finish(self) -> Result<()> {
        ensure!(self.remaining == 0, "incomplete segment map");
        self.writer.sync()?;
        Ok(())
    }
}

struct Segment {
    file: File,
    bytes: u64,
    #[cfg(not(unix))]
    path: PathBuf,
}
struct Region {
    segment: Uuid,
    physical: u64,
    bytes: u64,
}
pub(super) struct Segments {
    files: BTreeMap<Uuid, Segment>,
    // Logical payload offsets preserve the old chunk() contract across packs.
    regions: BTreeMap<u64, Region>,
}
impl Segments {
    pub(super) fn open(
        directory: &Path,
        descriptor: &Descriptor,
        locations: &BTreeMap<u64, Location>,
    ) -> Result<Option<Self>> {
        let file = match File::open(path(
            directory,
            descriptor.binding.group,
            descriptor.id,
            "segments",
        )) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        ensure!(
            file.metadata()?.len() == map_bytes(descriptor.records)?,
            "segment map length mismatch"
        );
        let mut input = BufReader::new(file);
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        ensure!(
            &magic == MAGIC && read_u64(&mut input)? == descriptor.records,
            "invalid segment map header"
        );
        let mut files = BTreeMap::new();
        let mut regions = BTreeMap::new();
        for (index, location) in locations {
            ensure!(
                read_u64(&mut input)? == *index,
                "segment map record index mismatch"
            );
            let mut id = [0; 16];
            input.read_exact(&mut id)?;
            let id = Uuid::from_bytes(id);
            ensure!(!id.is_nil(), "nil segment identity");
            let physical = read_u64(&mut input)?;
            if let std::collections::btree_map::Entry::Vacant(entry) = files.entry(id) {
                let path = path(directory, descriptor.binding.group, id, "pack");
                let file = File::open(&path)?;
                let bytes = file.metadata()?.len();
                entry.insert(Segment {
                    file,
                    bytes,
                    #[cfg(not(unix))]
                    path,
                });
            }
            ensure!(
                physical
                    .checked_add(location.bytes as u64)
                    .is_some_and(|end| end <= files[&id].bytes),
                "segment record exceeds pack"
            );
            if location.bytes > 0 {
                regions.insert(
                    location.offset,
                    Region {
                        segment: id,
                        physical,
                        bytes: location.bytes as u64,
                    },
                );
            }
        }
        Ok(Some(Self { files, regions }))
    }

    pub(super) fn read(&self, mut offset: u64, bytes: usize) -> Result<Bytes> {
        let mut body = vec![0; bytes];
        let mut written = 0;
        while written < bytes {
            let (start, region) = self
                .regions
                .range(..=offset)
                .next_back()
                .context("missing logical image range")?;
            let within = offset - start;
            ensure!(within < region.bytes, "logical image range gap");
            let n = (region.bytes - within).min((bytes - written) as u64) as usize;
            let segment = &self.files[&region.segment];
            ensure!(
                segment.file.metadata()?.len() == segment.bytes,
                "immutable segment size changed"
            );
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                segment
                    .file
                    .read_exact_at(&mut body[written..written + n], region.physical + within)?;
            }
            #[cfg(not(unix))]
            {
                use std::io::{Seek, SeekFrom};
                let mut file = File::open(&segment.path)?;
                file.seek(SeekFrom::Start(region.physical + within))?;
                file.read_exact(&mut body[written..written + n])?;
            }
            written += n;
            offset += n as u64;
        }
        Ok(body.into())
    }

    pub(super) fn verify(
        &self,
        locations: &BTreeMap<u64, Location>,
        bytes: u64,
        expected: Option<[u8; 32]>,
    ) -> Result<()> {
        REOPEN_TOTAL_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        let mut whole = DigestContext::new(&SHA256);
        for location in locations.values() {
            let mut record = DigestContext::new(&SHA256);
            let mut offset = 0;
            while offset < location.bytes {
                let n = (location.bytes - offset).min(CHUNK_BYTES);
                let chunk = self.read(location.offset + offset as u64, n)?;
                record.update(&chunk);
                if expected.is_some() {
                    whole.update(&chunk);
                }
                REOPEN_READ_BYTES.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
                offset += n;
            }
            ensure!(
                record.finish().as_ref() == location.digest,
                "image record checksum mismatch"
            );
        }
        if let Some(expected) = expected {
            ensure!(
                whole.finish().as_ref() == expected,
                "image file checksum mismatch"
            );
        }
        Ok(())
    }
}

impl Image {
    pub(in crate::replication) fn reusable(
        &self,
        index: u64,
        bytes: u64,
        digest: [u8; 32],
    ) -> Option<(Uuid, u64)> {
        let location = self.locations.get(&index)?;
        if location.bytes as u64 != bytes || location.digest != digest || bytes == 0 {
            return None;
        }
        match &self.segments {
            Some(segments) => {
                let region = segments.regions.get(&location.offset)?;
                Some((region.segment, region.physical))
            }
            None => Some((self.descriptor.id, location.offset)),
        }
    }

    pub(in crate::replication) fn protected_files(&self) -> BTreeSet<(u64, Uuid)> {
        let mut files = BTreeSet::from([self.identity()]);
        if let Some(segments) = &self.segments {
            files.extend(
                segments
                    .files
                    .keys()
                    .map(|id| (self.descriptor.binding.group, *id)),
            );
        }
        files
    }

    /// Bytes in this image's newly written pack, excluding referenced old packs.
    pub fn written_payload_bytes(&self) -> Result<u64> {
        Ok(self.files[1].metadata()?.len())
    }
}

pub(in crate::replication) fn incremental_sizes(
    layout: &Layout,
    limits: &Limits,
    cut: &Cut,
    state: &State,
    previous: Option<&Image>,
) -> Result<[u64; 3]> {
    let [metadata, _] = build_sizes(layout, limits, cut, state)?;
    let payload = state.accepted.iter().try_fold(0u64, |sum, (index, meta)| {
        if previous
            .and_then(|image| image.reusable(*index, meta.body_bytes, meta.digest))
            .is_some()
        {
            Ok(sum)
        } else {
            sum.checked_add(meta.body_bytes)
                .context("incremental payload size overflow")
        }
    })?;
    Ok([metadata, payload, map_bytes(state.accepted.len() as u64)?])
}

/// One bounded transfer manifest row. Index and digest identify immutable bytes,
/// independently of their offset in either peer's locally packed image.
#[derive(Clone, Debug)]
pub(in crate::replication) struct Record {
    pub index: u64,
    pub bytes: u64,
    pub digest: [u8; 32],
    pub offset: u64,
}
pub(in crate::replication) const RECORD_BATCH: usize = 1024;

impl Image {
    pub(in crate::replication) fn record_batch(&self, after: u64) -> Vec<Record> {
        use std::ops::Bound::{Excluded, Unbounded};
        self.locations
            .range((Excluded(after), Unbounded))
            .take(RECORD_BATCH)
            .map(|(index, location)| Record {
                index: *index,
                bytes: location.bytes as u64,
                digest: location.digest,
                offset: location.offset,
            })
            .collect()
    }
}

pub(super) struct Incremental {
    pub(super) previous: Option<Arc<Image>>,
    reuse_warning_emitted: bool,
    pub(super) metadata: Option<ValidatedMetadata>,
    pub(super) bodies: VecDeque<PendingBody>,
    pub(super) map: MapWriter,
    pub(super) logical_bytes: u64,
    pub(super) records: u64,
    last_index: u64,
    pub(super) pending: u64,
}

pub(super) struct PendingBody {
    remaining: u64,
    expected: [u8; 32],
    hash: DigestContext,
}

impl Incremental {
    pub(super) fn verify_payload(&mut self, mut bytes: &[u8]) -> Result<()> {
        ensure!(
            bytes.len() as u64 <= self.pending,
            "incremental batch payload overflow"
        );
        while !bytes.is_empty() {
            let body = self
                .bodies
                .front_mut()
                .context("unexpected incremental body")?;
            let n = body.remaining.min(bytes.len() as u64) as usize;
            body.hash.update(&bytes[..n]);
            body.remaining -= n as u64;
            self.pending -= n as u64;
            bytes = &bytes[n..];
            if body.remaining == 0 {
                let body = self
                    .bodies
                    .pop_front()
                    .context("missing incremental body")?;
                ensure!(
                    body.hash.finish().as_ref() == body.expected,
                    "incremental record checksum mismatch"
                );
            }
        }
        Ok(())
    }
}

impl Receiver {
    pub(super) fn prepare_metadata(&mut self) -> Result<()> {
        let progress = self
            .incremental
            .as_mut()
            .context("incremental receive not enabled")?;
        if progress.metadata.is_none() {
            ensure!(
                self.writers[0].bytes == self.descriptor.metadata_bytes,
                "incomplete incremental metadata"
            );
            self.writers[0].flush()?;
            progress.metadata = Some(load_metadata(
                &self.directory,
                &self.descriptor,
                &self.layout,
                &self.limits,
            )?);
        }
        Ok(())
    }

    pub(in crate::replication) fn finish_batch(&mut self) -> Result<()> {
        ensure!(
            self.incremental
                .as_ref()
                .is_some_and(|progress| progress.pending == 0),
            "incomplete incremental batch"
        );
        self.writers[1].flush()?;
        Ok(())
    }
    pub(in crate::replication) fn incremental_map_bytes(&self) -> Result<u64> {
        map_bytes(self.descriptor.records)
    }

    pub(in crate::replication) fn enable_incremental(
        &mut self,
        previous: Option<Arc<Image>>,
    ) -> Result<()> {
        ensure!(
            self.incremental.is_none() && self.writers.iter().all(|writer| writer.bytes == 0),
            "incremental reception already started"
        );
        self.incremental = Some(Incremental {
            previous,
            reuse_warning_emitted: false,
            metadata: None,
            bodies: VecDeque::new(),
            map: MapWriter::new(&self.directory, &self.descriptor)?,
            logical_bytes: 0,
            records: 0,
            last_index: 0,
            pending: 0,
        });
        Ok(())
    }

    pub(in crate::replication) fn missing(&mut self, records: &[Record]) -> Result<Vec<bool>> {
        self.prepare_metadata()?;
        let group = self.descriptor.binding.group;
        let progress = self
            .incremental
            .as_mut()
            .context("incremental receive not enabled")?;
        ensure!(
            !records.is_empty()
                && records.len() <= RECORD_BATCH
                && progress.pending == 0
                && progress.bodies.is_empty(),
            "invalid incremental record batch"
        );
        ensure!(
            progress.records + records.len() as u64 <= self.descriptor.records,
            "too many incremental records"
        );
        use std::ops::Bound::{Excluded, Unbounded};
        let mut expected = progress
            .metadata
            .as_ref()
            .context("unverified incremental metadata")?
            .locations
            .range((Excluded(progress.last_index), Unbounded));
        let mut last = progress.last_index;
        let mut bytes = progress.logical_bytes;
        for record in records {
            let (index, location) = expected.next().context("unexpected incremental record")?;
            ensure!(
                record.index == *index
                    && record.bytes == location.bytes as u64
                    && record.digest == location.digest,
                "incremental record disagrees with metadata"
            );
            ensure!(
                record.index > last
                    && record.index <= self.descriptor.binding.index
                    && record.bytes <= self.limits.max_record_bytes,
                "invalid incremental record"
            );
            bytes = bytes
                .checked_add(record.bytes)
                .context("incremental record bytes overflow")?;
            ensure!(
                bytes <= self.descriptor.payload_bytes,
                "incremental payload exceeds descriptor"
            );
            last = record.index;
        }
        Ok(records
            .iter()
            .map(|record| {
                let Some(image) = progress.previous.as_ref().filter(|image| {
                    image
                        .reusable(record.index, record.bytes, record.digest)
                        .is_some()
                }) else {
                    return true;
                };
                // The baseline is optional. Before promising reuse in the missing
                // mask, turn corrupt/short local bodies into ordinary sender reads.
                if let Err(error) = image.verify_reused_record(record.index) {
                    if !progress.reuse_warning_emitted {
                        candidate_warning(
                            group,
                            "verify_record",
                            &error.context(format!(
                                "reusable record {} failed validation",
                                record.index
                            )),
                        );
                        progress.reuse_warning_emitted = true;
                    }
                    true
                } else {
                    false
                }
            })
            .collect())
    }

    pub(in crate::replication) fn accept_batch(
        &mut self,
        records: &[Record],
        missing: &[bool],
    ) -> Result<()> {
        let progress = self
            .incremental
            .as_mut()
            .context("incremental receive not enabled")?;
        ensure!(
            records.len() == missing.len(),
            "incremental selection mismatch"
        );
        for (record, missing) in records.iter().zip(missing) {
            let (id, offset) = if *missing {
                let offset = self.writers[1].bytes + progress.pending;
                progress.pending += record.bytes;
                let hash = DigestContext::new(&SHA256);
                if record.bytes == 0 {
                    ensure!(
                        hash.finish().as_ref() == record.digest,
                        "empty incremental record checksum mismatch"
                    );
                } else {
                    progress.bodies.push_back(PendingBody {
                        remaining: record.bytes,
                        expected: record.digest,
                        hash,
                    });
                }
                (self.descriptor.id, offset)
            } else {
                let previous = progress
                    .previous
                    .as_ref()
                    .context("incremental baseline changed")?;
                let reference = previous
                    .reusable(record.index, record.bytes, record.digest)
                    .context("incremental baseline changed")?;
                // missing() authenticated this range on the same file worker
                // before reserving missing bytes and publishing the mask.
                reference
            };
            progress.map.push(record.index, id, offset)?;
            progress.logical_bytes += record.bytes;
            progress.records += 1;
            progress.last_index = record.index;
        }
        Ok(())
    }
}
