//! Fixed admitted storage for the selected generation of every planned stage.

use std::mem::size_of;
use std::sync::Arc;

use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};

use crate::error::{ErrorCode, QueryError};
use crate::scales::ManifestInput;

#[derive(Debug)]
struct Entry {
    stage: usize,
    manifest: Option<ManifestInput>,
}

#[derive(Debug)]
pub(super) struct ManifestIndex {
    entries: Vec<Entry>,
    // Drop selected manifests and the index allocation before its reservation.
    _memory: MemoryReservation,
}

fn exhausted(message: impl Into<String>) -> QueryError {
    QueryError::new(ErrorCode::ResourcesExhausted, message)
}

fn invalid(message: impl Into<String>) -> QueryError {
    QueryError::new(ErrorCode::Internal, message)
}

impl ManifestIndex {
    pub(super) fn new(
        stages: impl ExactSizeIterator<Item = usize>,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<Self, QueryError> {
        let count = stages.len();
        let bytes = count
            .checked_mul(size_of::<Entry>())
            .ok_or_else(|| exhausted("committed stage index size overflow"))?;
        let memory = MemoryConsumer::new("ScalesCommittedStageIndex").register(pool);
        memory.try_grow(bytes).map_err(QueryError::from)?;
        let mut entries: Vec<Entry> = Vec::new();
        entries.try_reserve_exact(count).map_err(|error| {
            exhausted(format!("cannot allocate a committed stage index: {error}"))
        })?;
        let actual = entries
            .capacity()
            .checked_mul(size_of::<Entry>())
            .ok_or_else(|| exhausted("allocated committed stage index size overflow"))?;
        memory.try_grow(actual - bytes).map_err(QueryError::from)?;
        for stage in stages {
            if entries.len() == count {
                return Err(invalid("committed stage index exceeded its planned size"));
            }
            if entries.last().is_some_and(|entry| entry.stage >= stage) {
                return Err(invalid(
                    "planned stage identifiers must be unique and ordered",
                ));
            }
            entries.push(Entry {
                stage,
                manifest: None,
            });
        }
        if entries.len() != count {
            return Err(invalid(
                "committed stage index differs from its planned size",
            ));
        }
        Ok(Self {
            entries,
            _memory: memory,
        })
    }

    pub(super) fn get(&self, stage: usize) -> Option<&ManifestInput> {
        self.entries
            .binary_search_by_key(&stage, |entry| entry.stage)
            .ok()
            .and_then(|index| self.entries[index].manifest.as_ref())
    }

    pub(super) fn insert(&mut self, manifest: ManifestInput) -> Result<(), QueryError> {
        let index = self
            .entries
            .binary_search_by_key(&manifest.stage, |entry| entry.stage)
            .map_err(|_| invalid("committed stage was absent from the query plan"))?;
        self.entries[index].manifest = Some(manifest);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
