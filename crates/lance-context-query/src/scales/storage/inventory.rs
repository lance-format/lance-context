//! Admitted presence/size state for one committed stage's physical objects.

use std::mem::size_of;
use std::sync::Arc;

use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use futures::TryStreamExt;
use object_store::path::Path;

use super::{PartitionObject, ScalesStorage, StageManifest};
use crate::error::{ErrorCode, QueryError};

type Entry<'a> = (&'a str, Option<u64>);

#[derive(Debug)]
pub(in crate::scales) struct CommittedObjects<'a> {
    entries: Vec<Entry<'a>>,
    // The paths borrow the manifest. Only the fixed lookup buffer belongs to
    // this reservation, which outlives listing and the caller's comparisons.
    _memory: MemoryReservation,
}

impl CommittedObjects<'_> {
    pub(in crate::scales) fn get(&self, path: &str) -> Option<&u64> {
        self.entries
            .binary_search_by(|entry| entry.0.cmp(path))
            .ok()
            .and_then(|index| self.entries[index].1.as_ref())
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.1.is_some())
            .count()
    }
}

fn size_error() -> QueryError {
    QueryError::new(
        ErrorCode::ResourcesExhausted,
        "committed object inventory size exceeds the address space",
    )
}

fn buffer_bytes(entries: usize) -> Result<usize, QueryError> {
    entries
        .checked_mul(size_of::<Entry<'_>>())
        .ok_or_else(size_error)
}

impl ScalesStorage {
    /// Inventory only physical objects named by this committed generation.
    /// Admit a fixed lookup buffer before allocation or listing. Sorting and
    /// deduplication are in place, and unrelated keys never grow that buffer.
    pub(in crate::scales) async fn committed_stage_objects<'a>(
        &self,
        query: &str,
        stage: usize,
        manifest: &'a StageManifest,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<CommittedObjects<'a>, QueryError> {
        let count = manifest
            .objects()
            .flat_map(PartitionObject::stored_objects)
            .try_fold(0usize, |count, _| {
                count.checked_add(1).ok_or_else(size_error)
            })?;
        let required = buffer_bytes(count)?;
        let memory = MemoryConsumer::new("ScalesRecoveryInventory").register(pool);
        memory.try_grow(required).map_err(QueryError::from)?;
        let mut entries: Vec<Entry<'a>> = Vec::new();
        entries.try_reserve_exact(count).map_err(|error| {
            QueryError::new(
                ErrorCode::ResourcesExhausted,
                format!("cannot allocate a committed object inventory: {error}"),
            )
        })?;
        memory
            .try_grow(buffer_bytes(entries.capacity())? - required)
            .map_err(QueryError::from)?;
        entries.extend(
            manifest
                .objects()
                .flat_map(PartitionObject::stored_objects)
                .map(|(path, _)| (path, None)),
        );
        entries.sort_unstable_by_key(|entry| entry.0);
        entries.dedup_by_key(|entry| entry.0);
        // Deduplication shortens the slice but keeps the admitted allocation.
        let mut inventory = CommittedObjects {
            entries,
            _memory: memory,
        };
        // The stage's own prefix, and the prefix of every other stage
        // directory its objects live in: a stage read from the stage cache
        // names the objects of the cache entry's directory.
        let own = self.stage_prefix(query, stage);
        let mut prefixes = vec![own];
        for (path, _) in &inventory.entries {
            let path = Path::from(*path);
            if prefixes.iter().any(|prefix| path.prefix_matches(prefix)) {
                continue;
            }
            let Some(parts) = path.prefix_match(&self.root) else {
                continue;
            };
            let parts: Vec<_> = parts.take(2).collect();
            if parts.len() == 2 {
                prefixes.push(
                    self.root
                        .clone()
                        .join(parts[0].as_ref())
                        .join(parts[1].as_ref()),
                );
            }
        }
        for prefix in prefixes {
            let mut objects = self.store.list(Some(prefix.clone()));
            while let Some(meta) = objects.try_next().await.map_err(|error| {
                QueryError::new(
                    ErrorCode::IntermediateUnavailable,
                    format!("cannot list intermediate objects under {prefix}: {error}"),
                )
            })? {
                if let Ok(index) = inventory
                    .entries
                    .binary_search_by(|entry| entry.0.cmp(meta.location.as_ref()))
                {
                    inventory.entries[index].1 = Some(meta.size);
                }
            }
        }
        Ok(inventory)
    }
}
