//! Counts from the committed objects selected for a concrete task partition.

use super::PartitionObject;
use crate::error::{ErrorCode, QueryError};

/// Input declared by one immutable committed generation for a consumer
/// partition. A replicated broadcast read counts its own selected input.
/// These are metadata counts, not a claim that execution consumed the input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommittedInputStatistics {
    pub stage: usize,
    pub generation: u32,
    /// Logical partition objects, which may share physical data/index files.
    pub partition_objects: usize,
    pub rows: u64,
    /// Encoded data bytes selected, excluding shared index bytes. Compression
    /// and Arrow decoding can change the memory needed to read these rows.
    pub encoded_data_bytes: u64,
}

pub(super) fn summarize<'a>(
    stage: usize,
    generation: u32,
    objects: impl ExactSizeIterator<Item = &'a PartitionObject>,
) -> Result<CommittedInputStatistics, QueryError> {
    let mut statistics = CommittedInputStatistics {
        stage,
        generation,
        partition_objects: objects.len(),
        rows: 0,
        encoded_data_bytes: 0,
    };
    let overflow = |quantity| {
        QueryError::new(
            ErrorCode::Internal,
            format!("stage {stage} generation {generation} committed input {quantity} overflow"),
        )
    };
    for object in objects {
        statistics.rows = statistics
            .rows
            .checked_add(object.rows)
            .ok_or_else(|| overflow("rows"))?;
        statistics.encoded_data_bytes = statistics
            .encoded_data_bytes
            .checked_add(object.bytes)
            .ok_or_else(|| overflow("encoded data bytes"))?;
    }
    Ok(statistics)
}

#[cfg(test)]
mod tests;
