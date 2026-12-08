//! Fixed-size, admitted buffers for rereading a committed manifest.

use std::sync::Arc;

use bytes::Bytes;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use futures::TryStreamExt;
use object_store::{GetOptions, GetRange, ObjectStoreExt};

use super::{Path, ScalesStorage};
use crate::error::{ErrorCode, QueryError};
use crate::scales::ManifestInput;

struct ReadBuffer {
    bytes: Vec<u8>,
    // Drop the buffer before its charge. The returned bytes keep both alive
    // through parsing, including any clones of the encoded input.
    _memory: MemoryReservation,
}

impl AsRef<[u8]> for ReadBuffer {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

fn unavailable(path: &Path, error: impl std::fmt::Display) -> QueryError {
    QueryError::new(
        ErrorCode::IntermediateUnavailable,
        format!("cannot read committed manifest {path}: {error}"),
    )
}

fn exhausted(message: impl Into<String>) -> QueryError {
    QueryError::new(ErrorCode::ResourcesExhausted, message)
}

impl ScalesStorage {
    /// Read the selected committed generation using the query's budget for
    /// encoded bytes, parser scratch and retained decoded metadata. The
    /// returned owner keeps metadata charged through plans and active readers;
    /// provider working memory has its own separate allocation lifetime.
    pub(in crate::scales) async fn read_manifest_with_memory(
        &self,
        query: &str,
        stage: usize,
        generation: u32,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<Option<ManifestInput>, QueryError> {
        let path = self.manifest_path(query, stage, generation);
        let Some(bytes) = self.read_manifest_bytes(&path, pool).await? else {
            return Ok(None);
        };
        let text = std::str::from_utf8(&bytes).map_err(|error| {
            QueryError::new(
                ErrorCode::Internal,
                format!("the manifest of stage {stage} is unreadable: {error}"),
            )
        })?;
        ManifestInput::decode(text, pool)
            .map(Some)
            .map_err(|error| {
                if error.code == ErrorCode::Internal {
                    QueryError::new(
                        error.code,
                        format!(
                            "the manifest of stage {stage} is unreadable: {}",
                            error.message
                        ),
                    )
                } else {
                    error
                }
            })
    }

    async fn read_manifest_bytes(
        &self,
        path: &Path,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<Option<Bytes>, QueryError> {
        let _permit = self
            .fetches
            .acquire()
            .await
            .map_err(|_| exhausted("scales fetch governor is closed"))?;
        let meta = match self.store.inner.head(path).await {
            Ok(meta) => meta,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(unavailable(path, error)),
        };
        if meta.location != *path || (meta.e_tag.is_none() && meta.version.is_none()) {
            return Err(unavailable(
                path,
                "intermediate store cannot pin the requested manifest version",
            ));
        }
        let size = usize::try_from(meta.size)
            .map_err(|_| exhausted("manifest read size exceeds the address space"))?;
        let chunk = size.min(self.read_chunk_bytes);
        let required = size
            .checked_add(chunk)
            .ok_or_else(|| exhausted("manifest read memory size overflow"))?;
        let memory = MemoryConsumer::new("ScalesManifestRead").register(pool);
        memory.try_grow(required).map_err(QueryError::from)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).map_err(|error| {
            exhausted(format!("cannot allocate a manifest read buffer: {error}"))
        })?;
        memory
            .try_grow(bytes.capacity() - size)
            .map_err(QueryError::from)?;
        bytes.resize(size, 0);

        let mut offset = 0;
        while offset < size {
            let end = offset + chunk.min(size - offset);
            let range = offset as u64..end as u64;
            let response = self
                .store
                .inner
                .get_opts(
                    path,
                    GetOptions {
                        range: Some(GetRange::Bounded(range.clone())),
                        if_match: meta.e_tag.clone(),
                        version: meta.version.clone(),
                        ..Default::default()
                    },
                )
                .await
                .map_err(|error| unavailable(path, error))?;
            if response.range != range
                || response.meta.location != meta.location
                || response.meta.size != meta.size
                || response.meta.e_tag != meta.e_tag
                || response.meta.version != meta.version
            {
                return Err(unavailable(path, "manifest changed during its read"));
            }
            let mut stream = response.into_stream();
            while let Some(part) = stream
                .try_next()
                .await
                .map_err(|error| unavailable(path, error))?
            {
                let next = offset
                    .checked_add(part.len())
                    .filter(|next| *next <= end)
                    .ok_or_else(|| unavailable(path, "oversized manifest range response"))?;
                bytes[offset..next].copy_from_slice(&part);
                offset = next;
            }
            if offset != end {
                return Err(unavailable(path, "short manifest range response"));
            }
        }
        memory.shrink(chunk);
        Ok(Some(Bytes::from_owner(ReadBuffer {
            bytes,
            _memory: memory,
        })))
    }
}

#[cfg(test)]
mod tests;
