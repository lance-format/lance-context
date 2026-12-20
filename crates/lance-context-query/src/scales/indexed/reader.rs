//! Bounded index scanning and checked range reads of committed IPC frames.

use std::collections::VecDeque;
use std::io::Cursor;
use std::ops::Range;
use std::sync::Arc;

use arrow_buffer::{BooleanBuffer, NullBuffer};
use arrow_ipc::reader::StreamReader;
use bytes::Bytes;
use datafusion::arrow::array::{make_array, ArrayData};
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::{RecordBatch, RecordBatchOptions};
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{stream::BoxStream, TryStreamExt};
use lance_core::memory::{retain_buffer, NativeMemoryReservation};
use object_store::path::Path;
use object_store::{GetOptions, GetRange, ObjectMeta, ObjectStoreExt};
use sha2::{Digest, Sha256};

use super::super::storage::{own_buffers, read_failure, PartitionObject, ScalesStorage};
use super::{exhausted, Entry, PartitionIndex, ENTRY_BYTES, HEADER_BYTES, INDEX_MAGIC};

impl ScalesStorage {
    /// Read indexed output `object`, of which an earlier read delivered the
    /// first `delivered` frames (only counted, not skipped).
    pub(in crate::scales) fn read_indexed(
        &self,
        object: PartitionObject,
        schema: SchemaRef,
        pool: Arc<dyn MemoryPool>,
        delivered: u64,
    ) -> SendableRecordBatchStream {
        let storage = self.clone();
        let output_schema = Arc::clone(&schema);
        let stream = futures::stream::try_unfold(
            (None, Some((storage, object, schema, pool))),
            move |(mut reader, mut initial)| async move {
                if reader.is_none() {
                    let (storage, object, schema, pool) = initial.take().unwrap();
                    reader = Some(Read::new(storage, object, schema, pool, delivered).await?);
                }
                match reader.as_mut().unwrap().next().await? {
                    Some(batch) => Ok(Some((batch, (reader, initial)))),
                    None => Ok(None),
                }
            },
        );
        Box::pin(RecordBatchStreamAdapter::new(output_schema, stream))
    }

    /// Pass `each` the frames of indexed output `object` that hold its rows
    /// at `positions` (ascending offsets among them), each once, as they
    /// are read: the whole index is checked first, as for a full read, and
    /// only those frames are fetched.
    pub(in crate::scales) async fn read_indexed_frames(
        &self,
        object: PartitionObject,
        schema: SchemaRef,
        pool: Arc<dyn MemoryPool>,
        positions: &[u64],
        mut each: impl FnMut(RecordBatch) -> Result<()>,
    ) -> Result<()> {
        let mut read = Read::new(self.clone(), object, schema, pool, 0).await?;
        let mut positions = positions.iter().copied().peekable();
        let mut first = 0;
        while let Some(&position) = positions.peek() {
            if read.consumed >= read.index.bytes {
                break;
            }
            let entry = Entry::decode(&read.index_bytes().await?);
            if !read.accept_entry(&entry)? {
                continue;
            }
            let end = first + entry.rows;
            if position < end {
                let batch = read.frame(&entry).await?;
                read.delivered(&entry);
                each(batch)?;
                while positions.next_if(|position| *position < end).is_some() {}
            }
            first = end;
        }
        Ok(())
    }

    async fn fetch(&self, object: &ObjectMeta, range: Range<u64>) -> Result<Bytes> {
        let path = &object.location;
        let expected = range.end - range.start;
        let _permit = self
            .fetches
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| exhausted("scales fetch governor is closed"))?;
        let response = self
            .store
            .inner
            .get_opts(
                path,
                GetOptions {
                    range: Some(GetRange::Bounded(range.clone())),
                    if_match: object.e_tag.clone(),
                    version: object.version.clone(),
                    ..Default::default()
                },
            )
            .await
            .map_err(|error| storage_error(path, error))?;
        if response.range != range
            || response.meta.size != object.size
            || response.meta.e_tag != object.e_tag
            || response.meta.version != object.version
        {
            return Err(read_failure(
                path,
                true,
                "intermediate object changed during its read",
            ));
        }
        let expected =
            usize::try_from(expected).map_err(|_| exhausted("shuffle range size overflow"))?;
        range_bytes(response.into_stream(), expected, path).await
    }

    /// Fetch `range` of the object at `path`, committed with `size` bytes.
    /// The first request a read makes of an object (`pinned` empty) checks
    /// its size and pins the version it returned; every later request must
    /// reach that version.
    async fn fetch_pinned(
        &self,
        path: &Path,
        size: u64,
        pinned: &mut Option<ObjectMeta>,
        range: Range<u64>,
    ) -> Result<Bytes> {
        if let Some(object) = pinned {
            return self.fetch(object, range).await;
        }
        let expected = usize::try_from(range.end - range.start)
            .map_err(|_| exhausted("shuffle range size overflow"))?;
        let permit = self
            .fetches
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| exhausted("scales fetch governor is closed"))?;
        let options = GetOptions {
            range: Some(GetRange::Bounded(range.clone())),
            ..Default::default()
        };
        let response = match self.store.inner.get_opts(path, options).await {
            Ok(response) => response,
            Err(error) => {
                drop(permit);
                return Err(self.first_fetch_failure(path, size, error).await);
            }
        };
        if response.meta.size != size {
            return Err(read_failure(
                path,
                true,
                format!("it has {} bytes, {size} were committed", response.meta.size),
            ));
        }
        if response.meta.e_tag.is_none() && response.meta.version.is_none() {
            return Err(read_failure(
                path,
                false,
                "intermediate store cannot pin an object version",
            ));
        }
        if response.range != range {
            return Err(read_failure(
                path,
                true,
                "intermediate object changed during its read",
            ));
        }
        let object = response.meta.clone();
        let bytes = range_bytes(response.into_stream(), expected, path).await?;
        drop(permit);
        *pinned = Some(object);
        Ok(bytes)
    }

    /// Why the first request of an object failed. A range that starts past
    /// the end of a shorter object fails as a request: its size tells a
    /// short (lost) object from a request that failed.
    async fn first_fetch_failure(
        &self,
        path: &Path,
        size: u64,
        error: object_store::Error,
    ) -> DataFusionError {
        if is_missing(&error) {
            return storage_error(path, error);
        }
        let head = match self.fetches.clone().acquire_owned().await {
            Ok(_permit) => self.store.inner.head(path).await,
            Err(_) => return storage_error(path, error),
        };
        match head {
            Ok(meta) if meta.size != size => read_failure(
                path,
                true,
                format!("it has {} bytes, {size} were committed", meta.size),
            ),
            Err(missing) if is_missing(&missing) => storage_error(path, missing),
            _ => storage_error(path, error),
        }
    }
}

/// A provider's size hint is not a buffer limit. Check each body chunk before
/// copying it; the caller admits both this Vec and one response chunk.
async fn range_bytes(
    mut stream: BoxStream<'static, object_store::Result<Bytes>>,
    expected: usize,
    path: &Path,
) -> Result<Bytes> {
    let mut buffer = Vec::with_capacity(expected);
    while let Some(chunk) = stream
        .try_next()
        .await
        .map_err(|error| storage_error(path, error))?
    {
        if buffer
            .len()
            .checked_add(chunk.len())
            .is_none_or(|length| length > expected)
        {
            return Err(read_failure(
                path,
                true,
                "oversized intermediate range read",
            ));
        }
        buffer.extend_from_slice(&chunk);
    }
    if buffer.len() != expected {
        return Err(read_failure(path, true, "short intermediate range read"));
    }
    Ok(buffer.into())
}

fn storage_error(path: &Path, error: object_store::Error) -> DataFusionError {
    read_failure(path, is_missing(&error), error)
}

/// An object that is gone, or no longer the version a read pinned.
fn is_missing(error: &object_store::Error) -> bool {
    matches!(
        error,
        object_store::Error::NotFound { .. } | object_store::Error::Precondition { .. }
    )
}

struct Read {
    storage: ScalesStorage,
    object: PartitionObject,
    index: PartitionIndex,
    data_path: Path,
    index_path: Path,
    /// The versions of the data and index objects the read's first request
    /// of each returned: later requests must reach the same versions.
    data_object: Option<ObjectMeta>,
    index_object: Option<ObjectMeta>,
    schema: SchemaRef,
    pool: Arc<dyn MemoryPool>,
    sequences: Vec<u64>,
    buffer: Bytes,
    buffer_offset: usize,
    fetched: u64,
    consumed: u64,
    digest: Sha256,
    data_offset: u64,
    rows: u64,
    batches: u64,
    bytes: u64,
    /// Frames an earlier read of the object delivered: delivered again here.
    delivered: u64,
    /// Frames this read delivered.
    sent: u64,
    /// Adjacent frames of the partition fetched together, not yet delivered.
    run: Option<Run>,
    /// Accepted frames of the partition the pool had no room to fetch
    /// together: fetched one by one.
    pending: VecDeque<Entry>,
    // Drop the owned range/sequence buffers before returning their admission.
    _index_memory: MemoryReservation,
}

/// Frames of one partition next to each other in the data object, fetched
/// in one range: the range's bytes, admitted, and the frames not yet
/// delivered with their places in it.
struct Run {
    bytes: Bytes,
    frames: VecDeque<(Entry, Range<usize>)>,
    /// What decoding the first frame takes, admitted with the run.
    decoding: Option<MemoryReservation>,
    _memory: MemoryReservation,
}

impl Read {
    async fn new(
        storage: ScalesStorage,
        object: PartitionObject,
        schema: SchemaRef,
        pool: Arc<dyn MemoryPool>,
        delivered: u64,
    ) -> Result<Self> {
        let index = object.index.clone().expect("indexed output");
        let data_path = Path::parse(&object.path)
            .map_err(|error| read_failure(&Path::from(object.path.as_str()), true, error))?;
        let index_path =
            Path::parse(&index.path).map_err(|error| read_failure(&data_path, true, error))?;
        let parent = object
            .path
            .rsplit_once('/')
            .map_or("", |(parent, _)| parent);
        if data_path.filename() != Some("data.arrow")
            || index.path != format!("{parent}/partitions.index")
            || data_path.prefix_match(&storage.root).is_none()
            || index.partitions == 0
            || index.partitions > super::MAX_OUTPUT_PARTITIONS
            || index.partition >= index.partitions
            || index.bytes < HEADER_BYTES as u64
            || !(index.bytes - HEADER_BYTES as u64).is_multiple_of(ENTRY_BYTES as u64)
            || object.bytes > index.data_bytes
        {
            return Err(read_failure(
                &data_path,
                true,
                "invalid partition index metadata",
            ));
        }
        let total = index.data_bytes.checked_add(index.bytes);
        if total.is_none_or(|total| total > storage.shuffle.max_task_output_bytes) {
            return Err(exhausted(
                "committed scales task exceeds this node's output limit",
            ));
        }
        let memory = MemoryConsumer::new("ScalesShuffleIndex").register(&pool);
        let range_bytes = storage
            .read_chunk_bytes
            .min(usize::try_from(index.bytes).unwrap_or(usize::MAX));
        let index_memory = range_bytes
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_add(index.partitions * std::mem::size_of::<u64>()))
            .ok_or_else(|| exhausted("shuffle index working memory overflow"))?;
        memory.try_grow(index_memory)?;
        let sequences = vec![0; index.partitions];
        if let Some(io) = storage.io() {
            io.reader_opened(object.batches == 0);
        }
        let mut read = Self {
            storage,
            object,
            index,
            data_path,
            index_path,
            data_object: None,
            index_object: None,
            schema,
            pool,
            _index_memory: memory,
            sequences,
            buffer: Bytes::new(),
            buffer_offset: 0,
            fetched: 0,
            consumed: 0,
            digest: Sha256::new(),
            data_offset: 0,
            rows: 0,
            batches: 0,
            bytes: 0,
            delivered,
            sent: 0,
            run: None,
            pending: VecDeque::new(),
        };
        read.count_index_read();
        read.header().await?;
        // Validate the entire index before the first row: LIMIT may stop the
        // consumer early. A second bounded pass finds this partition's data
        // frames as it delivers them: over the same bytes when the index
        // arrived in one range, else over ranges of the same pinned version.
        while read.consumed < read.index.bytes {
            let entry = Entry::decode(&read.index_bytes().await?);
            read.accept_entry(&entry)?;
        }
        read.finish()?;
        let held = read.fetched == read.index.bytes && read.buffer.len() as u64 == read.fetched;
        read.buffer_offset = 0;
        if !held {
            read.buffer = Bytes::new();
            read.fetched = 0;
            read.digest = Sha256::new();
            read.count_index_read();
        }
        read.consumed = 0;
        read.data_offset = 0;
        read.rows = 0;
        read.batches = 0;
        read.bytes = 0;
        read.sequences.fill(0);
        read.header().await?;
        Ok(read)
    }

    /// Count a pass over the index that reads it from storage.
    fn count_index_read(&self) {
        if let Some(io) = self.storage.io() {
            io.index_read();
        }
    }

    /// Start a pass over the index.
    async fn header(&mut self) -> Result<()> {
        let header = self.index_bytes::<HEADER_BYTES>().await?;
        if &header[..8] != INDEX_MAGIC
            || u64::from_le_bytes(header[8..].try_into().unwrap()) != self.index.partitions as u64
        {
            return Err(self.damaged("unsupported or inconsistent shuffle index header"));
        }
        Ok(())
    }

    fn damaged(&self, message: &str) -> DataFusionError {
        read_failure(&self.index_path, true, message)
    }

    async fn index_bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        if self
            .consumed
            .checked_add(N as u64)
            .is_none_or(|end| end > self.index.bytes)
        {
            return Err(self.damaged("truncated shuffle index entry"));
        }
        let mut result = [0; N];
        let mut copied = 0;
        while copied < N {
            if self.buffer_offset == self.buffer.len() {
                // Release the old backing before fetching its replacement.
                self.buffer = Bytes::new();
                let end = self
                    .fetched
                    .saturating_add(self.storage.read_chunk_bytes as u64)
                    .min(self.index.bytes);
                self.buffer = self
                    .storage
                    .fetch_pinned(
                        &self.index_path,
                        self.index.bytes,
                        &mut self.index_object,
                        self.fetched..end,
                    )
                    .await?;
                self.digest.update(&self.buffer);
                self.fetched = end;
                self.buffer_offset = 0;
            }
            let count = (N - copied).min(self.buffer.len() - self.buffer_offset);
            result[copied..copied + count]
                .copy_from_slice(&self.buffer[self.buffer_offset..self.buffer_offset + count]);
            copied += count;
            self.buffer_offset += count;
        }
        self.consumed += N as u64;
        Ok(result)
    }

    fn accept_entry(&mut self, entry: &Entry) -> Result<bool> {
        let end = entry.offset.checked_add(entry.bytes);
        if entry.partition >= self.index.partitions as u64
            || entry.offset != self.data_offset
            || entry.bytes < 8
            || entry.rows == 0
            || entry.decode_bytes == 0
            || end.is_none_or(|end| end > self.index.data_bytes)
        {
            return Err(self.damaged("invalid, overlapping or incomplete shuffle frame range"));
        }
        self.data_offset = end.unwrap();
        let sequence = &mut self.sequences[entry.partition as usize];
        if entry.sequence != *sequence {
            return Err(self.damaged("shuffle partition sequence is incomplete or repeated"));
        }
        *sequence += 1;
        if entry.partition != self.index.partition as u64 {
            return Ok(false);
        }
        let bytes = self.bytes.checked_add(entry.bytes);
        let rows = self.rows.checked_add(entry.rows);
        if entry.sequence != self.batches
            || self.batches >= self.object.batches
            || bytes.is_none_or(|bytes| bytes > self.object.bytes)
            || rows.is_none_or(|rows| rows > self.object.rows)
        {
            return Err(self.damaged("shuffle partition sequence or totals disagree"));
        }
        self.bytes = bytes.unwrap();
        self.rows = rows.unwrap();
        self.batches += 1;
        Ok(true)
    }

    fn finish(&self) -> Result<()> {
        let digest: [u8; 32] = self.digest.clone().finalize().into();
        if digest != self.index.sha256
            || self.data_offset != self.index.data_bytes
            || self.bytes != self.object.bytes
            || self.rows != self.object.rows
            || self.batches != self.object.batches
        {
            return Err(
                self.damaged("shuffle index checksum, coverage or partition totals disagree")
            );
        }
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<RecordBatch>> {
        loop {
            if let Some(batch) = self.next_in_run()? {
                return Ok(Some(batch));
            }
            if let Some(entry) = self.pending.pop_front() {
                return self.single(&entry).await.map(Some);
            }
            if self.consumed >= self.index.bytes {
                self.finish()?;
                return Ok(None);
            }
            let entry = Entry::decode(&self.index_bytes().await?);
            if !self.accept_entry(&entry)? {
                continue;
            }
            let following = self.adjacent_entries(&entry)?;
            if following.is_empty() {
                return self.single(&entry).await.map(Some);
            }
            // Holding a run takes up to a read chunk until its last frame is
            // delivered, beside what decoding a frame takes; without room for
            // both, fetch frame by frame.
            let end = following.last().map_or(0, |last| last.offset + last.bytes);
            let length = usize::try_from(end - entry.offset)
                .map_err(|_| self.damaged("shuffle run size overflow"))?;
            let working = self.decoding_bytes(&entry)?;
            let memory = MemoryConsumer::new("ScalesShuffleRun").register(&self.pool);
            let decoding = MemoryConsumer::new("ScalesShuffleDecode").register(&self.pool);
            if memory.try_grow(length).is_err() || decoding.try_grow(working).is_err() {
                drop((memory, decoding));
                self.pending.extend(following);
                return self.single(&entry).await.map(Some);
            }
            // The run's first frame is delivered next.
            self.fetch_run(entry, end, following, memory, decoding)
                .await?;
        }
    }

    /// Fetch, decode and deliver the frame of `entry` on its own.
    async fn single(&mut self, entry: &Entry) -> Result<RecordBatch> {
        let batch = self.frame(entry).await?;
        self.delivered(entry);
        Ok(batch)
    }

    /// The entries right after `first`, which the index buffer holds, that
    /// are frames of its partition, each starting where the previous one
    /// ended, and that fit in one read chunk with it. They are accepted
    /// here, in order, to be fetched with it.
    fn adjacent_entries(&mut self, first: &Entry) -> Result<Vec<Entry>> {
        let mut following = Vec::new();
        let mut end = first.offset.saturating_add(first.bytes);
        let mut bytes = first.bytes;
        let chunk = self.storage.read_chunk_bytes as u64;
        while self.consumed.saturating_add(ENTRY_BYTES as u64) <= self.index.bytes {
            let start = self.buffer_offset;
            let Some(next) = self.buffer.get(start..start + ENTRY_BYTES) else {
                break;
            };
            let next = Entry::decode(next.try_into().expect("an entry's bytes"));
            if next.partition != first.partition
                || next.offset != end
                || bytes.saturating_add(next.bytes) > chunk
            {
                break;
            }
            self.buffer_offset += ENTRY_BYTES;
            self.consumed += ENTRY_BYTES as u64;
            if !self.accept_entry(&next)? {
                return Err(self.damaged("shuffle frame of another partition"));
            }
            end = next.offset + next.bytes;
            bytes += next.bytes;
            following.push(next);
        }
        Ok(following)
    }

    /// Fetch `first` and the adjacent frames `following` it, which end at
    /// `end`, in one range that `memory` admits; `decoding` admits decoding
    /// `first`.
    async fn fetch_run(
        &mut self,
        first: Entry,
        end: u64,
        following: Vec<Entry>,
        memory: MemoryReservation,
        decoding: MemoryReservation,
    ) -> Result<()> {
        let start = first.offset;
        let bytes = self
            .storage
            .fetch_pinned(
                &self.data_path,
                self.index.data_bytes,
                &mut self.data_object,
                start..end,
            )
            .await?;
        let frames = std::iter::once(first)
            .chain(following)
            .map(|entry| {
                let from = (entry.offset - start) as usize;
                let to = from + entry.bytes as usize;
                (entry, from..to)
            })
            .collect();
        self.run = Some(Run {
            bytes,
            frames,
            decoding: Some(decoding),
            _memory: memory,
        });
        Ok(())
    }

    /// Decode and deliver the next frame of the fetched run, if any; the
    /// run's bytes are released after its last frame. Without room to decode
    /// a later frame beside the run, the run is released and its frames not
    /// yet delivered are fetched one by one, which takes less.
    fn next_in_run(&mut self) -> Result<Option<RecordBatch>> {
        let Some(run) = self.run.as_mut() else {
            return Ok(None);
        };
        let Some((entry, range)) = run.frames.pop_front() else {
            self.run = None;
            return Ok(None);
        };
        let encoded = run.bytes.slice(range);
        let last = run.frames.is_empty();
        let memory = match run.decoding.take() {
            Some(memory) => memory,
            None => {
                let memory = MemoryConsumer::new("ScalesShuffleDecode").register(&self.pool);
                if memory.try_grow(self.decoding_bytes(&entry)?).is_err() {
                    drop((memory, encoded));
                    let run = self.run.take().expect("the run being delivered");
                    // Nothing is pending while a run is delivered: its frames
                    // come first, in order.
                    debug_assert!(self.pending.is_empty());
                    for (later, _) in run.frames.into_iter().rev() {
                        self.pending.push_front(later);
                    }
                    self.pending.push_front(entry);
                    return Ok(None);
                }
                memory
            }
        };
        let batch = self.decode(&entry, encoded, memory);
        if last {
            self.run = None;
        }
        let batch = batch?;
        self.delivered(&entry);
        Ok(Some(batch))
    }

    /// Count the delivery of `entry`.
    fn delivered(&mut self, entry: &Entry) {
        self.sent += 1;
        if let Some(io) = self.storage.io() {
            io.frame(entry.bytes, self.sent <= self.delivered);
        }
    }

    /// What decoding the frame of `entry` takes beside its encoded bytes:
    /// room for copies of up to a read chunk of them while they are fetched
    /// and read, and for the decoded batch.
    fn decoding_bytes(&self, entry: &Entry) -> Result<usize> {
        let encoded_bytes = usize::try_from(entry.bytes)
            .map_err(|_| self.damaged("shuffle frame size overflow"))?;
        let decode_bytes = usize::try_from(entry.decode_bytes)
            .map_err(|_| self.damaged("shuffle decode size overflow"))?;
        encoded_bytes
            .min(self.storage.read_chunk_bytes)
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_add(decode_bytes))
            .ok_or_else(|| self.damaged("shuffle frame working memory overflow"))
    }

    async fn frame(&mut self, entry: &Entry) -> Result<RecordBatch> {
        let encoded_bytes = usize::try_from(entry.bytes)
            .map_err(|_| self.damaged("shuffle frame size overflow"))?;
        let working = self
            .decoding_bytes(entry)?
            .checked_add(encoded_bytes)
            .ok_or_else(|| self.damaged("shuffle frame working memory overflow"))?;
        let memory = MemoryConsumer::new("ScalesShuffleDecode").register(&self.pool);
        memory.try_grow(working)?;
        let mut encoded = Vec::with_capacity(encoded_bytes);
        let mut offset = entry.offset;
        let end = entry.offset + entry.bytes;
        while offset < end {
            let next = offset
                .saturating_add(self.storage.read_chunk_bytes as u64)
                .min(end);
            let chunk = self
                .storage
                .fetch_pinned(
                    &self.data_path,
                    self.index.data_bytes,
                    &mut self.data_object,
                    offset..next,
                )
                .await?;
            encoded.extend_from_slice(&chunk);
            offset = next;
        }
        self.decode(entry, encoded, memory)
    }

    /// Check and decode the frame of `entry`, whose bytes are `encoded`;
    /// `memory` admits at least its decoded batch, which keeps that much.
    fn decode(
        &self,
        entry: &Entry,
        encoded: impl AsRef<[u8]>,
        memory: MemoryReservation,
    ) -> Result<RecordBatch> {
        let decode_bytes = usize::try_from(entry.decode_bytes)
            .map_err(|_| self.damaged("shuffle decode size overflow"))?;
        let checksum: [u8; 32] = Sha256::digest(encoded.as_ref()).into();
        if checksum != entry.sha256
            || !encoded
                .as_ref()
                .ends_with(&[255, 255, 255, 255, 0, 0, 0, 0])
        {
            return Err(read_failure(
                &self.data_path,
                true,
                "shuffle frame checksum or terminal mismatch",
            ));
        }
        // Check the checksum before Arrow reads compressed lengths or allocates
        // decode buffers. Each immutable frame is one independent IPC stream.
        let invalid = |error| read_failure(&self.data_path, true, error);
        let mut reader =
            StreamReader::try_new(Cursor::new(encoded.as_ref()), None).map_err(invalid)?;
        if reader.schema() != self.schema {
            return Err(self.damaged("shuffle frame schema differs from the committed plan"));
        }
        let batch = reader
            .next()
            .transpose()
            .map_err(invalid)?
            .ok_or_else(|| self.damaged("shuffle frame contains no batch"))?;
        if reader.next().transpose().map_err(invalid)?.is_some()
            || batch.num_rows() as u64 != entry.rows
        {
            return Err(self.damaged("shuffle frame batch or row count differs"));
        }
        drop(reader);
        let batch = own_buffers(batch).map_err(invalid)?;
        let retained = batch.get_array_memory_size();
        if retained > decode_bytes {
            return Err(self.damaged("shuffle decoded buffers exceed their committed allowance"));
        }
        drop(encoded);
        retain_batch(batch, memory.split(retained))
    }
}

#[derive(Debug)]
struct SharedReservation(Arc<MemoryReservation>);

impl NativeMemoryReservation for SharedReservation {
    fn bytes(&self) -> usize {
        self.0.size()
    }

    fn set_backed_bytes(&mut self, _: usize) {}
}

/// Attach one shared charge to every backing buffer, including dictionaries
/// and null masks. A clone/slice remains charged after its stream is dropped.
pub(in crate::scales) fn retain_batch(
    batch: RecordBatch,
    memory: MemoryReservation,
) -> Result<RecordBatch> {
    fn retain(data: ArrayData, memory: &Arc<MemoryReservation>) -> Result<ArrayData> {
        let wrap = |buffer| {
            retain_buffer(
                buffer,
                Some(Box::new(SharedReservation(Arc::clone(memory)))),
            )
        };
        let buffers = data.buffers().iter().cloned().map(wrap).collect();
        let nulls = data.nulls().map(|nulls| {
            NullBuffer::new(BooleanBuffer::new(
                wrap(nulls.buffer().clone()),
                nulls.offset(),
                nulls.len(),
            ))
        });
        let children = data
            .child_data()
            .iter()
            .map(|child| retain(child.clone(), memory))
            .collect::<Result<Vec<_>>>()?;
        Ok(data
            .into_builder()
            .buffers(buffers)
            .nulls(nulls)
            .child_data(children)
            .build()?)
    }
    let memory = Arc::new(memory);
    let columns = batch
        .columns()
        .iter()
        .map(|column| retain(column.to_data(), &memory).map(make_array))
        .collect::<Result<Vec<_>>>()?;
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    Ok(RecordBatch::try_new_with_options(
        batch.schema(),
        columns,
        &options,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{ErrorCode, QueryError};
    use futures::StreamExt;

    #[tokio::test]
    async fn provider_bodies_must_match_the_bounded_range() {
        for (chunks, valid) in [
            (
                vec![Bytes::from_static(b"ab"), Bytes::from_static(b"cd")],
                true,
            ),
            (
                vec![Bytes::from_static(b"abc"), Bytes::from_static(b"def")],
                false,
            ),
            (vec![Bytes::from_static(b"ab")], false),
        ] {
            let stream = futures::stream::iter(chunks.into_iter().map(Ok)).boxed();
            let result = range_bytes(stream, 4, &Path::from("task/data")).await;
            if valid {
                assert_eq!(result.unwrap().as_ref(), b"abcd");
            } else {
                assert_eq!(
                    QueryError::from_datafusion(&result.unwrap_err()).code,
                    ErrorCode::IntermediateMissing
                );
            }
        }
    }
}
