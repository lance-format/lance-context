//! Bound retained report batches before consuming a staged task's result stream.

use std::mem::size_of;
use std::sync::Arc;

use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::Result;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use datafusion::execution::SendableRecordBatchStream;
use futures::TryStreamExt;

use crate::error::{ErrorCode, QueryError};
use crate::scales::exec::written_schema;
use crate::scales::MAX_OUTPUT_PARTITIONS;

#[derive(Debug)]
pub(super) struct TaskReport {
    batches: Vec<RecordBatch>,
    expected_partitions: usize,
    // Drop the batch handles before releasing their fixed collection buffer.
    // Arrow allocations retain their existing producer/transport ownership.
    _memory: MemoryReservation,
}

fn malformed(detail: &str) -> datafusion::error::DataFusionError {
    QueryError::new(
        ErrorCode::Internal,
        format!("a staged task reported its output malformed: {detail}"),
    )
    .into_datafusion()
}

fn exhausted(detail: impl Into<String>) -> datafusion::error::DataFusionError {
    QueryError::new(ErrorCode::ResourcesExhausted, detail).into_datafusion()
}

impl TaskReport {
    pub(super) fn admit(expected_partitions: usize, pool: &Arc<dyn MemoryPool>) -> Result<Self> {
        if expected_partitions == 0 {
            return Err(malformed("the plan has no output partitions"));
        }
        if expected_partitions > MAX_OUTPUT_PARTITIONS {
            return Err(exhausted(
                "the task report exceeds the output partition limit",
            ));
        }
        // A nonempty batch accounts for at least one reported partition. A
        // fixed buffer therefore bounds retained handles even when Flight
        // divides the report into one-row batches. Empty frames are discarded.
        let bytes = expected_partitions
            .checked_mul(size_of::<RecordBatch>())
            .ok_or_else(|| exhausted("task report buffer size overflow"))?;
        let memory = MemoryConsumer::new("ScalesTaskReportBatches").register(pool);
        memory.try_grow(bytes)?;
        let mut batches = Vec::new();
        batches
            .try_reserve_exact(expected_partitions)
            .map_err(|error| exhausted(format!("cannot allocate a task report buffer: {error}")))?;
        let capacity_bytes = batches
            .capacity()
            .checked_mul(size_of::<RecordBatch>())
            .ok_or_else(|| exhausted("allocated task report buffer size overflow"))?;
        memory.try_grow(capacity_bytes - bytes)?;
        Ok(Self {
            batches,
            expected_partitions,
            _memory: memory,
        })
    }

    pub(super) async fn collect(mut self, mut stream: SendableRecordBatchStream) -> Result<Self> {
        let schema = written_schema();
        let mut reported = 0usize;
        while let Some(batch) = stream.try_next().await? {
            if batch.schema() != schema {
                return Err(malformed("unexpected report schema"));
            }
            reported = reported
                .checked_add(batch.num_rows())
                .filter(|count| *count <= self.expected_partitions)
                .ok_or_else(|| malformed("more rows than planned output partitions"))?;
            if batch.num_rows() == 0 {
                // An immediately ready stream of empty frames must still let
                // the owner observe cancellation and its existing deadline.
                tokio::task::yield_now().await;
                continue;
            }
            self.batches.push(batch);
        }
        if reported != self.expected_partitions {
            return Err(malformed("not every planned output partition was reported"));
        }
        Ok(self)
    }

    pub(super) fn batches(&self) -> &[RecordBatch] {
        &self.batches
    }
}

#[cfg(test)]
mod tests;
