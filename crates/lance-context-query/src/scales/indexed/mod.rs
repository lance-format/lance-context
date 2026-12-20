//! One data/index pair per staged task, independent of output partition count.
//!
//! Each data frame is a complete Arrow IPC stream containing one batch. The
//! fixed-width index is streamed too, so no task retains a list of all frames.
//! Readers scan that index with bounded buffers and fetch only their partition.
//!
//! A task holds up to [`ShuffleConfig::group_bytes`] of encoded frames and
//! writes the frames it holds of one partition together, so a partition's
//! frames sit next to each other in runs, which a reader fetches in one
//! range each. Frames keep their order within their partition; only the
//! order across partitions changes.

mod reader;
mod upload;

pub(super) use reader::retain_batch;

#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::io::{self, Write};
use std::sync::Arc;

use arrow_ipc::writer::{IpcWriteOptions, StreamWriter};
use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use datafusion::execution::SendableRecordBatchStream;
use futures::TryStreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::quota::OutputCharge;
use super::storage::{AttemptId, ObjectCompression, PartitionObject, ScalesStorage};
use crate::error::{wire_error, ErrorCode, QueryError};

const INDEX_MAGIC: &[u8; 8] = b"LCSHUF01";
pub(super) const HEADER_BYTES: usize = 16;
pub(super) const ENTRY_BYTES: usize = 80;
/// A metadata/plan fan-out bound, independent of output bytes.
pub const MAX_OUTPUT_PARTITIONS: usize = 4096;
const MIN_PART_BYTES: u64 = 5 * 1024 * 1024;
const MAX_TASK_BYTES: u64 = 5 * 1024 * 1024 * 1024 * 1024;

/// Node-owned limits for shared staged outputs. These cannot be enlarged by a
/// serialized plan received from another owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShuffleConfig {
    /// Data plus index bytes of one attempt, including empty-partition metadata.
    pub max_task_output_bytes: u64,
    /// Concurrent object-store reads across this node's staged queries.
    pub max_fetches: usize,
    /// Encoded frames one task attempt holds to write each partition's
    /// frames together; 0 writes every frame as it is encoded.
    pub group_bytes: u64,
}

/// The most a task may hold to group its frames.
const MAX_GROUP_BYTES: u64 = 1024 * 1024 * 1024;

impl Default for ShuffleConfig {
    fn default() -> Self {
        Self {
            max_task_output_bytes: 64 * 1024 * 1024 * 1024,
            max_fetches: 8,
            group_bytes: 32 * 1024 * 1024,
        }
    }
}

impl ShuffleConfig {
    pub fn validate(&self) -> std::result::Result<(), QueryError> {
        if self.max_task_output_bytes < HEADER_BYTES as u64
            || self.max_task_output_bytes > MAX_TASK_BYTES
        {
            return Err(QueryError::invalid_request(
                "the scales task output limit must be between 16 bytes and 5 TiB",
            ));
        }
        if self.max_fetches == 0 || self.max_fetches > 1024 {
            return Err(QueryError::invalid_request(
                "scales concurrent fetches must be between 1 and 1024",
            ));
        }
        if self.group_bytes > MAX_GROUP_BYTES {
            return Err(QueryError::invalid_request(
                "the scales frame grouping budget must be at most 1 GiB",
            ));
        }
        Ok(())
    }

    /// Memory one task attempt reserves to write its outputs: the frames it
    /// groups ([`ShuffleConfig::group_bytes`]), and the part buffer and part
    /// metadata of its data and of its index upload.
    pub fn attempt_buffer_bytes(&self) -> u64 {
        (2 * upload::reserved_bytes(self.part_bytes()) as u64).saturating_add(self.group_bytes)
    }

    fn part_bytes(&self) -> usize {
        // Leave one final part; obey S3's minimum non-final part size and
        // maximum part count even at the configured task byte ceiling.
        let bytes = self
            .max_task_output_bytes
            .div_ceil((upload::MAX_PARTS - 1) as u64)
            .max(MIN_PART_BYTES);
        bytes.div_ceil(64 * 1024) as usize * 64 * 1024
    }
}

/// The immutable index and data object shared by a task's output partitions.
/// The surrounding [`PartitionObject`] retains this partition's exact totals.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionIndex {
    pub path: String,
    pub bytes: u64,
    pub sha256: [u8; 32],
    pub data_bytes: u64,
    pub partition: usize,
    pub partitions: usize,
}

/// Keep the worker's descriptors admitted until its report has been built.
/// Public low-level writers transfer the Vec to their caller as before.
#[derive(Debug)]
pub(crate) struct WrittenPartitions {
    objects: Vec<PartitionObject>,
    _memory: MemoryReservation,
}

impl std::ops::Deref for WrittenPartitions {
    type Target = [PartitionObject];

    fn deref(&self) -> &Self::Target {
        &self.objects
    }
}

#[derive(Debug, Clone)]
struct Entry {
    partition: u64,
    sequence: u64,
    offset: u64,
    bytes: u64,
    rows: u64,
    decode_bytes: u64,
    sha256: [u8; 32],
}

impl Entry {
    fn encode(&self) -> [u8; ENTRY_BYTES] {
        let mut bytes = [0; ENTRY_BYTES];
        for (index, value) in [
            self.partition,
            self.sequence,
            self.offset,
            self.bytes,
            self.rows,
            self.decode_bytes,
        ]
        .into_iter()
        .enumerate()
        {
            bytes[index * 8..index * 8 + 8].copy_from_slice(&value.to_le_bytes());
        }
        bytes[48..].copy_from_slice(&self.sha256);
        bytes
    }

    fn decode(bytes: &[u8; ENTRY_BYTES]) -> Self {
        let field =
            |index: usize| u64::from_le_bytes(bytes[index * 8..index * 8 + 8].try_into().unwrap());
        Self {
            partition: field(0),
            sequence: field(1),
            offset: field(2),
            bytes: field(3),
            rows: field(4),
            decode_bytes: field(5),
            sha256: bytes[48..].try_into().unwrap(),
        }
    }
}

fn exhausted(message: &str) -> DataFusionError {
    wire_error(QueryError::new(ErrorCode::ResourcesExhausted, message))
}

/// Conservative admission for Arrow IPC encoding, decoding and retained output.
/// The source batch itself belongs to its source/operator pool; this admits
/// the codec's copies, alignment, message metadata and compression workspace.
fn codec_bytes(batch: &RecordBatch, compression: ObjectCompression) -> Result<usize> {
    let schema_bytes = schema_bytes(&batch.schema())
        .ok_or_else(|| exhausted("shuffle schema working memory overflow"))?;
    codec_allowance(batch.get_array_memory_size(), schema_bytes, compression)
        .ok_or_else(|| exhausted("shuffle codec working memory overflow"))
}

/// The bytes of a schema, which every frame repeats.
fn schema_bytes(schema: &Schema) -> Option<usize> {
    schema
        .metadata
        .iter()
        .try_fold(schema.fields.size(), |bytes, (key, value)| {
            bytes
                .checked_add(key.capacity())
                .and_then(|bytes| bytes.checked_add(value.capacity()))
                .and_then(|bytes| bytes.checked_add(std::mem::size_of::<(String, String)>()))
        })
}

/// `codec_bytes` of a batch of `decoded` bytes.
fn codec_allowance(
    decoded: usize,
    schema_bytes: usize,
    compression: ObjectCompression,
) -> Option<usize> {
    let workspace = match compression {
        ObjectCompression::Zstd => 16 * 1024 * 1024,
        _ => 64 * 1024,
    };
    decoded
        .checked_add(schema_bytes)?
        .checked_mul(8)?
        .checked_add(workspace)
}

/// What a reader charges, about, to read and decode a frame of a batch of
/// `decoded` bytes with `schema` that a task wrote with `compression`: the
/// encoded frame, taken to be no larger than the batch and its schema, the
/// two buffers it is read in, and the frame's codec allowance (see
/// `codec_bytes`), which covers the decoded batch. It grows by the same for
/// every decoded byte.
pub(in crate::scales) fn frame_read_bytes(
    decoded: usize,
    schema: &Schema,
    compression: ObjectCompression,
) -> usize {
    schema_bytes(schema)
        .and_then(|schema_bytes| {
            let allowance = codec_allowance(decoded, schema_bytes, compression)?;
            decoded
                .checked_add(schema_bytes)?
                .checked_mul(3)?
                .checked_add(allowance)
        })
        .unwrap_or(usize::MAX)
}

/// What a reader holds, at most, to read the index of an output of
/// `partitions` partitions written in `frames` frames: two buffers of the
/// index (it reads the index in chunks of at most its whole size) and a
/// sequence number per partition. It grows by the same for every frame.
pub(in crate::scales) fn index_read_bytes(frames: usize, partitions: usize) -> usize {
    frames
        .saturating_mul(ENTRY_BYTES)
        .saturating_add(HEADER_BYTES)
        .saturating_mul(2)
        .saturating_add(partitions.saturating_mul(std::mem::size_of::<u64>()))
}

/// Bound the encoder's output before a Vec can grow past its admission.
/// Compression scratch space is admitted separately by `codec_bytes`.
struct FrameBuffer {
    bytes: Vec<u8>,
    limit: usize,
    exhausted: bool,
}

impl Write for FrameBuffer {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let length = self.bytes.len().checked_add(data.len());
        if length.is_none_or(|length| length > self.limit) {
            self.exhausted = true;
            return Err(io::Error::other(
                "shuffle encoded frame exceeds its allowance",
            ));
        }
        let length = length.unwrap();
        if length > self.bytes.capacity() {
            let capacity = length
                .checked_next_power_of_two()
                .unwrap_or(self.limit)
                .min(self.limit);
            self.bytes
                .try_reserve_exact(capacity - self.bytes.len())
                .map_err(|error| {
                    self.exhausted = true;
                    io::Error::other(error)
                })?;
        }
        self.bytes.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn encode_frame(
    batch: &RecordBatch,
    compression: ObjectCompression,
    limit: usize,
) -> Result<Vec<u8>> {
    let mut buffer = FrameBuffer {
        bytes: Vec::new(),
        limit,
        exhausted: false,
    };
    let result = (|| {
        let options = IpcWriteOptions::default().try_with_compression(compression.ipc())?;
        let mut encoder =
            StreamWriter::try_new_with_options(&mut buffer, &batch.schema(), options)?;
        encoder.write(batch)?;
        encoder.finish()
    })();
    if buffer.exhausted {
        return Err(exhausted(
            "shuffle encoded frame exceeds its admitted output buffer",
        ));
    }
    result?;
    Ok(buffer.bytes)
}

/// Writes frames to a task's data object and their entries to its index, in
/// the same order: each frame starts where the previous one ended.
struct Sink {
    data: upload::Upload,
    index: upload::Upload,
    digest: Sha256,
}

impl Sink {
    async fn write(&mut self, mut entry: Entry, encoded: &[u8]) -> Result<()> {
        entry.offset = self.data.bytes();
        self.data.write(encoded).await?;
        let bytes = entry.encode();
        self.index.write(&bytes).await?;
        self.digest.update(bytes);
        Ok(())
    }
}

/// Encoded frames a task holds, up to its grouping budget, to write each
/// partition's frames together. When the budget is full it writes the
/// partition holding the most; a partition holding a read chunk is written
/// at once, since a reader fetches at most a read chunk at a time. Without
/// the memory to hold a frame, the partition's held frames and the frame
/// are written now, and without the memory to encode the next batch, every
/// held frame is, so memory pressure only shortens the runs.
struct Grouped {
    held: Vec<VecDeque<(Entry, Vec<u8>)>>,
    bytes: Vec<usize>,
    total: usize,
    limit: usize,
    run_bytes: usize,
    memory: MemoryReservation,
}

impl Grouped {
    fn new(partitions: usize, limit: usize, run_bytes: usize, pool: &Arc<dyn MemoryPool>) -> Self {
        Self {
            held: (0..partitions).map(|_| VecDeque::new()).collect(),
            bytes: vec![0; partitions],
            total: 0,
            limit,
            run_bytes: run_bytes.max(1),
            memory: MemoryConsumer::new("ScalesShuffleGroup").register(pool),
        }
    }

    /// Hold or write `encoded`, the next frame of `partition`. A partition's
    /// held frames form one run of at most `run_bytes`, which a reader
    /// fetches in one request: a frame that would overfill the run is held
    /// in the next one, and a frame of at least `run_bytes` (or more than
    /// the budget) is written alone, after the frames held before it.
    async fn push(
        &mut self,
        sink: &mut Sink,
        partition: usize,
        entry: Entry,
        encoded: Vec<u8>,
    ) -> Result<()> {
        let length = encoded.len();
        let alone = length >= self.run_bytes || length > self.limit;
        if alone || self.bytes[partition] + length > self.run_bytes {
            self.write(sink, partition).await?;
        }
        if alone {
            return sink.write(entry, &encoded).await;
        }
        while self.total + length > self.limit {
            let largest = self.largest();
            self.write(sink, largest).await?;
        }
        // The encoder grows its buffer in powers of two: a held frame keeps
        // only its bytes, and its reservation covers its whole allocation.
        let mut encoded = encoded;
        encoded.shrink_to_fit();
        if self.memory.try_grow(encoded.capacity()).is_err() {
            self.write(sink, partition).await?;
            return sink.write(entry, &encoded).await;
        }
        self.total += length;
        self.bytes[partition] += length;
        self.held[partition].push_back((entry, encoded));
        if self.bytes[partition] == self.run_bytes {
            self.write(sink, partition).await?;
        }
        Ok(())
    }

    /// Write the frames held of `partition`, in order.
    async fn write(&mut self, sink: &mut Sink, partition: usize) -> Result<()> {
        while let Some((entry, encoded)) = self.held[partition].pop_front() {
            sink.write(entry, &encoded).await?;
            self.bytes[partition] -= encoded.len();
            self.total -= encoded.len();
            self.memory.shrink(encoded.capacity());
        }
        Ok(())
    }

    /// Write every held frame, partition by partition.
    async fn write_all(&mut self, sink: &mut Sink) -> Result<()> {
        for partition in 0..self.held.len() {
            self.write(sink, partition).await?;
        }
        Ok(())
    }

    /// The partition holding the most bytes (the first of equals).
    fn largest(&self) -> usize {
        let mut largest = 0;
        for (partition, &bytes) in self.bytes.iter().enumerate() {
            if bytes > self.bytes[largest] {
                largest = partition;
            }
        }
        largest
    }
}

impl ScalesStorage {
    /// Drain all output partitions into one attempt-specific data/index pair.
    /// Only the complete returned report is eligible for stage publication.
    pub async fn write_indexed(
        &self,
        attempt: &AttemptId,
        schema: SchemaRef,
        streams: Vec<SendableRecordBatchStream>,
        compression: ObjectCompression,
        pool: Arc<dyn MemoryPool>,
    ) -> Result<Vec<PartitionObject>> {
        self.write_indexed_with_budget(attempt, schema, streams, compression, pool, None)
            .await
            .map(|written| written.objects)
    }

    pub(crate) async fn write_indexed_with_budget(
        &self,
        attempt: &AttemptId,
        schema: SchemaRef,
        streams: Vec<SendableRecordBatchStream>,
        compression: ObjectCompression,
        pool: Arc<dyn MemoryPool>,
        budget: Option<OutputCharge>,
    ) -> Result<WrittenPartitions> {
        let count = streams.len();
        if count == 0 || count > MAX_OUTPUT_PARTITIONS {
            return Err(exhausted("scales output partition count exceeds its bound"));
        }
        // A duplicated execution of the same logical attempt cannot replace
        // objects another execution has already reported to its owner.
        let prefix = self
            .attempt_prefix(attempt)
            .join(Uuid::new_v4().to_string());
        let data_path = prefix.clone().join("data.arrow");
        let index_path = prefix.join("partitions.index");
        let metadata = MemoryConsumer::new("ScalesShufflePartitions").register(&pool);
        let per_partition = data_path
            .as_ref()
            .len()
            .checked_add(index_path.as_ref().len())
            .and_then(|bytes| bytes.checked_add(1024))
            .and_then(|bytes| bytes.checked_mul(count))
            .ok_or_else(|| exhausted("shuffle partition metadata overflow"))?;
        metadata.try_grow(per_partition)?;
        let part_bytes = self.shuffle.part_bytes();
        let data = upload::Upload::new(
            Arc::clone(&self.store.inner),
            data_path.clone(),
            part_bytes,
            &pool,
        )?
        .with_budget(budget.clone());
        let mut index = upload::Upload::new(
            Arc::clone(&self.store.inner),
            index_path.clone(),
            part_bytes,
            &pool,
        )?
        .with_budget(budget);
        let mut header = [0; HEADER_BYTES];
        header[..8].copy_from_slice(INDEX_MAGIC);
        header[8..].copy_from_slice(&(count as u64).to_le_bytes());
        index.write(&header).await?;
        let mut sink = Sink {
            data,
            index,
            digest: Sha256::new(),
        };
        sink.digest.update(header);
        let group_bytes = usize::try_from(self.shuffle.group_bytes).unwrap_or(usize::MAX);
        let mut grouped = Grouped::new(count, group_bytes, self.read_chunk_bytes, &pool);
        let mut output_bytes = HEADER_BYTES as u64;
        let mut objects: Vec<_> = (0..count)
            .map(|_| PartitionObject {
                path: data_path.to_string(),
                bytes: 0,
                rows: 0,
                batches: 0,
                index: None,
            })
            .collect();
        let mut input = futures::stream::select_all(
            streams
                .into_iter()
                .enumerate()
                .map(|(partition, stream)| stream.map_ok(move |batch| (partition, batch))),
        );
        let codec = MemoryConsumer::new("ScalesShuffleEncode").register(&pool);
        while let Some((partition, batch)) = input.try_next().await? {
            if batch.num_rows() == 0 {
                continue;
            }
            if batch.schema() != schema {
                return Err(DataFusionError::Execution(
                    "a staged output batch changed its schema".into(),
                ));
            }
            let allowance = codec_bytes(&batch, compression)?;
            if codec.try_resize(allowance).is_err() {
                // Held frames only shorten runs: write them to make room
                // before refusing the task.
                grouped.write_all(&mut sink).await?;
                codec.try_resize(allowance)?;
            }
            let encoded = encode_frame(&batch, compression, allowance)?;
            // Held frames count too: the limit bounds what this task writes.
            output_bytes = output_bytes
                .checked_add(encoded.len() as u64)
                .and_then(|bytes| bytes.checked_add(ENTRY_BYTES as u64))
                .ok_or_else(|| exhausted("shuffle task output byte count overflow"))?;
            if output_bytes > self.shuffle.max_task_output_bytes {
                return Err(exhausted(
                    "scales task output exceeds its configured byte limit",
                ));
            }
            let output = &mut objects[partition];
            // The offset is the data object's length when the frame is written.
            let entry = Entry {
                partition: partition as u64,
                sequence: output.batches,
                offset: 0,
                bytes: encoded.len() as u64,
                rows: batch.num_rows() as u64,
                decode_bytes: allowance as u64,
                sha256: Sha256::digest(&encoded).into(),
            };
            output.bytes += entry.bytes;
            output.rows = output
                .rows
                .checked_add(entry.rows)
                .ok_or_else(|| exhausted("shuffle row count overflow"))?;
            output.batches += 1;
            grouped.push(&mut sink, partition, entry, encoded).await?;
            codec.free();
        }
        grouped.write_all(&mut sink).await?;
        let Sink {
            data,
            index,
            digest,
        } = sink;
        let data_bytes = data.finish().await?;
        let index_bytes = index.finish().await?;
        let sha256 = digest.finalize().into();
        for (partition, object) in objects.iter_mut().enumerate() {
            object.index = Some(PartitionIndex {
                path: index_path.to_string(),
                bytes: index_bytes,
                sha256,
                data_bytes,
                partition,
                partitions: count,
            });
        }
        Ok(WrittenPartitions {
            objects,
            _memory: metadata,
        })
    }
}
