//! Admission and transferable ownership for freshly constructed stage metadata.

use std::mem::size_of;
use std::sync::Arc;

use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};

use crate::error::{ErrorCode, QueryError};

#[derive(Debug)]
pub(super) struct MetadataBudget(Arc<MemoryReservation>);

impl MetadataBudget {
    pub(super) fn new(pool: &Arc<dyn MemoryPool>) -> Result<Self, QueryError> {
        let memory = MemoryConsumer::new("ScalesConstructedMetadata").register(pool);
        // This shared reservation survives until the final allocation owner.
        memory
            .try_grow(size_of::<MemoryReservation>() + 2 * size_of::<usize>())
            .map_err(QueryError::from)?;
        Ok(Self(Arc::new(memory)))
    }

    pub(super) fn allocation(&self) -> Allocation {
        Allocation {
            memory: Arc::clone(&self.0),
            bytes: 0,
        }
    }
}

/// Each task releases its own allocations on failure or cancellation. A stage
/// takes successful tasks' charges without reserving those same bytes twice.
#[derive(Debug)]
pub(super) struct Allocation {
    memory: Arc<MemoryReservation>,
    bytes: usize,
}

fn exhausted(message: impl Into<String>) -> QueryError {
    QueryError::new(ErrorCode::ResourcesExhausted, message)
}

impl Allocation {
    pub(super) fn grow(&mut self, bytes: usize) -> Result<(), QueryError> {
        let total = self
            .bytes
            .checked_add(bytes)
            .ok_or_else(|| exhausted("stage metadata accounting overflow"))?;
        self.memory.try_grow(bytes).map_err(QueryError::from)?;
        self.bytes = total;
        Ok(())
    }

    pub(super) fn shrink(&mut self, bytes: usize) {
        self.bytes = self.bytes.checked_sub(bytes).expect("owned metadata bytes");
        self.memory.shrink(bytes);
    }

    pub(super) fn absorb(&mut self, mut other: Self) -> Result<(), QueryError> {
        if !Arc::ptr_eq(&self.memory, &other.memory) {
            return Err(QueryError::new(
                ErrorCode::Internal,
                "cannot transfer metadata between different stage budgets",
            ));
        }
        self.bytes = self
            .bytes
            .checked_add(other.bytes)
            .ok_or_else(|| exhausted("stage metadata transfer overflow"))?;
        other.bytes = 0;
        Ok(())
    }

    pub(super) fn vector<T>(&mut self, count: usize) -> Result<Vec<T>, QueryError> {
        let bytes = count
            .checked_mul(size_of::<T>())
            .ok_or_else(|| exhausted("stage metadata vector size overflow"))?;
        self.grow(bytes)?;
        let mut values = Vec::new();
        values.try_reserve_exact(count).map_err(|error| {
            exhausted(format!("cannot allocate a stage metadata vector: {error}"))
        })?;
        let actual = values
            .capacity()
            .checked_mul(size_of::<T>())
            .ok_or_else(|| exhausted("allocated stage metadata vector size overflow"))?;
        self.grow(actual - bytes)?;
        Ok(values)
    }

    pub(super) fn string(&mut self, value: &str) -> Result<String, QueryError> {
        self.grow(value.len())?;
        let mut result = String::new();
        result.try_reserve_exact(value.len()).map_err(|error| {
            exhausted(format!("cannot allocate a stage metadata string: {error}"))
        })?;
        self.grow(result.capacity() - value.len())?;
        result.push_str(value);
        Ok(result)
    }

    pub(super) fn partition_index(
        &mut self,
        text: &str,
    ) -> Result<super::PartitionIndex, QueryError> {
        // PartitionIndex owns one String. Its decoded bytes cannot exceed the
        // input length. As with manifest decoding, admit the slice parser's
        // reusable escaped-string scratch and geometric reallocation overlap.
        let admitted = text
            .len()
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_add(16))
            .ok_or_else(|| exhausted("partition index decode size overflow"))?;
        self.grow(admitted)?;
        let index = serde_json::from_str::<super::PartitionIndex>(text).map_err(|_| {
            QueryError::new(
                ErrorCode::Internal,
                "a staged task reported its output malformed: invalid partition index metadata",
            )
        })?;
        let scratch = admitted.checked_sub(index.path.capacity()).ok_or_else(|| {
            QueryError::new(
                ErrorCode::Internal,
                "partition index exceeded its decode bound",
            )
        })?;
        self.shrink(scratch);
        Ok(index)
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if self.bytes != 0 {
            self.memory.shrink(self.bytes);
        }
    }
}
