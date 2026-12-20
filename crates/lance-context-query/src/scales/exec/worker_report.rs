//! Admit the worker's Arrow report before construction and retain its backing.

use std::io::{self, Cursor, Write};
use std::mem::size_of;
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, BooleanArray, StringArray, UInt64Array};
use datafusion::arrow::buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::{internal_err, DataFusionError, Result};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};

use super::{written_schema, PartitionObject, TaskMeasurements, MAX_OUTPUT_PARTITIONS};
use crate::error::{wire_error, ErrorCode, QueryError};
use crate::history::MAX_REPORTED_SAMPLE_BYTES;
use crate::scales::indexed::retain_batch;

// The report always has ten flat columns. Cover their array/schema metadata,
// Arc/Vec handles and backing-buffer owners, including temporary reconstruction
// by retain_batch. Variable payloads and all buffer capacities are added below.
const METADATA_BYTES: usize = 16 * 1024;

fn exhausted(message: &str) -> DataFusionError {
    wire_error(QueryError::new(ErrorCode::ResourcesExhausted, message))
}

#[derive(Debug)]
struct Layout {
    paths: usize,
    indexes: usize,
    series: usize,
    admitted: usize,
}

impl Layout {
    fn new(rows: usize, paths: usize, indexes: usize, series: usize) -> Result<Self> {
        if rows > MAX_OUTPUT_PARTITIONS
            || paths > i32::MAX as usize
            || indexes > i32::MAX as usize
            || series > MAX_REPORTED_SAMPLE_BYTES
        {
            return Err(exhausted(
                "worker output report exceeds its row or UTF-8 offset bound",
            ));
        }
        let admitted = rows
            .checked_mul(6 * size_of::<u64>())
            .and_then(|bytes| bytes.checked_add((rows + 1) * 3 * size_of::<i32>()))
            // Index and sample validity, two optional measurements and the
            // Boolean value.
            .and_then(|bytes| bytes.checked_add(rows.div_ceil(8) * 5))
            .and_then(|bytes| bytes.checked_add(paths))
            .and_then(|bytes| bytes.checked_add(indexes))
            .and_then(|bytes| bytes.checked_add(series))
            .and_then(|bytes| bytes.checked_add(METADATA_BYTES))
            .ok_or_else(|| exhausted("worker output report size overflow"))?;
        Ok(Self {
            paths,
            indexes,
            series,
            admitted,
        })
    }

    fn for_objects(objects: &[PartitionObject], series: Option<&str>) -> Result<Self> {
        if objects.len() > MAX_OUTPUT_PARTITIONS {
            return Err(exhausted(
                "worker output report exceeds its partition bound",
            ));
        }
        let mut paths = 0usize;
        let mut indexes = EncodedSize::default();
        for object in objects {
            paths = paths
                .checked_add(object.path.len())
                .filter(|bytes| *bytes <= i32::MAX as usize)
                .ok_or_else(|| exhausted("worker output paths exceed UTF-8 offsets"))?;
            if let Some(index) = &object.index {
                let result = serde_json::to_writer(&mut indexes, index);
                if indexes.overflow {
                    return Err(exhausted("worker output indexes exceed UTF-8 offsets"));
                }
                result.map_err(|error| DataFusionError::External(Box::new(error)))?;
            }
        }
        Self::new(
            objects.len(),
            paths,
            indexes.bytes,
            series.map_or(0, str::len),
        )
    }
}

/// Count the exact JSON encoding without constructing temporary strings.
#[derive(Default)]
struct EncodedSize {
    bytes: usize,
    overflow: bool,
}

impl Write for EncodedSize {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let Some(bytes) = self
            .bytes
            .checked_add(data.len())
            .filter(|bytes| *bytes <= i32::MAX as usize)
        else {
            self.overflow = true;
            return Err(io::Error::other("worker output index offset overflow"));
        };
        self.bytes = bytes;
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Requested storage was admitted by Layout; retain any allocator-visible excess.
fn vector<T>(count: usize, memory: &MemoryReservation) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| exhausted("cannot allocate an admitted worker output buffer"))?;
    let extra = (values.capacity() - count)
        .checked_mul(size_of::<T>())
        .ok_or_else(|| exhausted("worker output buffer capacity overflow"))?;
    memory.try_grow(extra)?;
    Ok(values)
}

fn bitmap(rows: usize, value: bool, memory: &MemoryReservation) -> Result<BooleanBuffer> {
    let mut values = vector(rows.div_ceil(8), memory)?;
    values.resize(rows.div_ceil(8), if value { u8::MAX } else { 0 });
    Ok(BooleanBuffer::new(Buffer::from_vec(values), 0, rows))
}

fn numbers(
    rows: usize,
    valid: bool,
    value: impl FnMut(usize) -> u64,
    memory: &MemoryReservation,
) -> Result<ArrayRef> {
    let mut values = vector(rows, memory)?;
    values.extend((0..rows).map(value));
    let nulls = if valid {
        None
    } else {
        Some(NullBuffer::new(bitmap(rows, false, memory)?))
    };
    Ok(Arc::new(UInt64Array::new(values.into(), nulls)))
}

/// The report of an attempt that wrote `objects`, one row per partition,
/// with `series`, the attempt's samples, on its first row
/// ([`crate::history::TaskSampler`]).
pub(super) fn written_batch(
    objects: &[PartitionObject],
    measurements: TaskMeasurements,
    series: Option<&str>,
    pool: &Arc<dyn MemoryPool>,
) -> Result<RecordBatch> {
    // A report without rows has nowhere to carry samples; the owner refuses
    // it anyway.
    let series = series.filter(|_| !objects.is_empty());
    let layout = Layout::for_objects(objects, series)?;
    let memory = MemoryConsumer::new("ScalesWorkerReport").register(pool);
    memory.try_grow(layout.admitted)?;
    let rows = objects.len();

    let mut paths = vector(layout.paths, &memory)?;
    let mut path_offsets = vector(rows + 1, &memory)?;
    path_offsets.push(0i32);
    for object in objects {
        paths.extend_from_slice(object.path.as_bytes());
        path_offsets.push(paths.len() as i32);
    }
    let paths = StringArray::try_new(
        OffsetBuffer::new(path_offsets.into()),
        Buffer::from_vec(paths),
        None,
    )?;

    let mut indexes = vector(layout.indexes, &memory)?;
    indexes.resize(layout.indexes, 0u8);
    let mut index_offsets = vector(rows + 1, &memory)?;
    index_offsets.push(0i32);
    let mut valid = vector(rows.div_ceil(8), &memory)?;
    valid.resize(rows.div_ceil(8), 0u8);
    {
        // A slice writer cannot grow the admitted buffer. Serialize each index
        // directly into its final Arrow payload; there is no JSON-string Vec.
        let mut writer = Cursor::new(indexes.as_mut_slice());
        for (row, object) in objects.iter().enumerate() {
            if let Some(index) = &object.index {
                serde_json::to_writer(&mut writer, index)
                    .map_err(|error| DataFusionError::External(Box::new(error)))?;
                valid[row / 8] |= 1 << (row % 8);
            }
            index_offsets.push(writer.position() as i32);
        }
        if writer.position() != layout.indexes as u64 {
            return internal_err!("worker output index changed its encoded size");
        }
    }
    let indexes = StringArray::try_new(
        OffsetBuffer::new(index_offsets.into()),
        Buffer::from_vec(indexes),
        Some(NullBuffer::new(BooleanBuffer::new(
            Buffer::from_vec(valid),
            0,
            rows,
        ))),
    )?;
    let mut samples = vector(layout.series, &memory)?;
    samples.extend_from_slice(series.unwrap_or_default().as_bytes());
    let mut sample_offsets = vector(rows + 1, &memory)?;
    sample_offsets.push(0i32);
    sample_offsets.extend((0..rows).map(|_| layout.series as i32));
    let mut sampled = vector(rows.div_ceil(8), &memory)?;
    sampled.resize(rows.div_ceil(8), 0u8);
    if series.is_some() {
        sampled[0] = 1;
    }
    let samples = StringArray::try_new(
        OffsetBuffer::new(sample_offsets.into()),
        Buffer::from_vec(samples),
        Some(NullBuffer::new(BooleanBuffer::new(
            Buffer::from_vec(sampled),
            0,
            rows,
        ))),
    )?;
    let columns: Vec<ArrayRef> = vec![
        numbers(rows, true, |row| row as u64, &memory)?,
        Arc::new(paths),
        numbers(rows, true, |row| objects[row].bytes, &memory)?,
        numbers(rows, true, |row| objects[row].rows, &memory)?,
        numbers(rows, true, |row| objects[row].batches, &memory)?,
        Arc::new(indexes),
        numbers(
            rows,
            measurements.compute_nanos.is_some(),
            |_| measurements.compute_nanos.unwrap_or_default(),
            &memory,
        )?,
        numbers(
            rows,
            measurements.spill_bytes.is_some(),
            |_| measurements.spill_bytes.unwrap_or_default(),
            &memory,
        )?,
        Arc::new(BooleanArray::new(
            bitmap(rows, measurements.truncated, &memory)?,
            None,
        )),
        Arc::new(samples),
    ];
    retain_batch(RecordBatch::try_new(written_schema(), columns)?, memory)
}

#[cfg(test)]
mod tests;
