//! Admit serialized manifest buffers before allocation and retain that charge
//! with the bytes handed to storage, including any provider-owned clones.

use std::io::{self, Write};
use std::sync::Arc;

use bytes::Bytes;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};

use super::StageManifest;
use crate::error::{ErrorCode, QueryError};

#[derive(Default)]
struct CountBytes {
    bytes: usize,
    overflow: bool,
}

impl Write for CountBytes {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.bytes = self.bytes.checked_add(data.len()).ok_or_else(|| {
            self.overflow = true;
            io::Error::other("manifest encoded size overflow")
        })?;
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct EncodedManifest {
    bytes: Vec<u8>,
    // Drop the buffer before releasing its reservation. Bytes::from_owner
    // retains both until the final payload clone is dropped, not just until
    // the caller's put future finishes or is cancelled.
    _memory: MemoryReservation,
}

impl AsRef<[u8]> for EncodedManifest {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

fn encoding_error(error: serde_json::Error) -> QueryError {
    QueryError::new(
        ErrorCode::Internal,
        format!("cannot encode a manifest: {error}"),
    )
}

/// StageManifest consists only of immutable strings, numeric fields and
/// vectors. Count its JSON without retaining output, then encode into an
/// admitted fixed-size slice. The second pass cannot grow the buffer. This
/// accounts for the serialized buffer; the manifest's in-memory metadata and
/// a provider's separate working buffers have their own lifetime and budget.
pub(super) fn encode(
    manifest: &StageManifest,
    pool: &Arc<dyn MemoryPool>,
) -> Result<Bytes, QueryError> {
    let mut counted = CountBytes::default();
    if let Err(error) = serde_json::to_writer(&mut counted, manifest) {
        return Err(if counted.overflow {
            QueryError::new(
                ErrorCode::ResourcesExhausted,
                "manifest encoded size overflow",
            )
        } else {
            encoding_error(error)
        });
    }
    let memory = MemoryConsumer::new("ScalesManifestEncoding").register(pool);
    memory.try_grow(counted.bytes).map_err(QueryError::from)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(counted.bytes).map_err(|error| {
        QueryError::new(
            ErrorCode::ResourcesExhausted,
            format!("cannot allocate a manifest buffer: {error}"),
        )
    })?;
    // Vec's allocator may supply more capacity than requested. Retain the
    // whole reported capacity, just as for other owned query buffers.
    memory
        .try_grow(bytes.capacity() - counted.bytes)
        .map_err(QueryError::from)?;
    bytes.resize(counted.bytes, 0);
    let mut output = io::Cursor::new(bytes.as_mut_slice());
    serde_json::to_writer(&mut output, manifest).map_err(encoding_error)?;
    if output.position() != counted.bytes as u64 {
        return Err(QueryError::new(
            ErrorCode::Internal,
            "manifest encoding changed between size and output passes",
        ));
    }
    Ok(Bytes::from_owner(EncodedManifest {
        bytes,
        _memory: memory,
    }))
}

#[cfg(test)]
mod tests {
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use lance::io::ObjectStoreRegistry;
    use object_store::PutPayload;

    use super::*;
    use crate::scales::{CommittedTask, PartitionObject, ScalesStorage};

    fn manifest() -> StageManifest {
        StageManifest {
            query: "owner.instance.query".into(),
            stage: 3,
            generation: 2,
            tasks: vec![CommittedTask {
                task: 0,
                attempt: 4,
                worker: "http://worker.example:8000".into(),
                partitions: vec![PartitionObject {
                    path: "outputs/unicode-雪/quoted-\"-name.arrow".into(),
                    bytes: 173,
                    rows: 11,
                    batches: 1,
                    index: None,
                }],
            }],
        }
    }

    #[test]
    fn admitted_json_preserves_the_format_and_payload_clones_retain_the_charge() {
        let manifest = manifest();
        let expected = serde_json::to_vec(&manifest).unwrap();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(expected.len()));
        let bytes = encode(&manifest, &pool).unwrap();
        assert_eq!(bytes.as_ref(), expected);
        assert_eq!(pool.reserved(), expected.len());
        let payload = PutPayload::from(bytes.clone());
        let retained = payload.clone();
        drop(bytes);
        drop(payload);
        assert_eq!(pool.reserved(), expected.len());
        drop(retained);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn insufficient_encoding_capacity_is_explicit_and_does_not_leak_a_reservation() {
        let manifest = manifest();
        let bytes = serde_json::to_vec(&manifest).unwrap().len();
        for limit in [0, bytes - 1] {
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
            let error = encode(&manifest, &pool).unwrap_err();
            assert_eq!(error.code, ErrorCode::ResourcesExhausted);
            assert_eq!(pool.reserved(), 0);
        }
    }

    #[test]
    fn counting_cannot_wrap_the_required_capacity() {
        let mut count = CountBytes {
            bytes: usize::MAX,
            overflow: false,
        };
        assert!(count.write_all(b"x").is_err());
        assert!(count.overflow);
        assert_eq!(count.bytes, usize::MAX);
    }

    #[tokio::test]
    async fn refused_memory_cannot_publish_and_existing_generation_still_wins() {
        let dir = tempfile::tempdir().unwrap();
        let storage = ScalesStorage::open(
            Arc::new(ObjectStoreRegistry::default()),
            dir.path().to_str().unwrap(),
            None,
        )
        .await
        .unwrap();
        let manifest = manifest();
        let bytes = serde_json::to_vec(&manifest).unwrap().len();
        let refused: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(bytes - 1));
        let error = storage
            .commit_manifest_with_budget(&manifest, None, Some(&refused))
            .await
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ResourcesExhausted);
        assert_eq!(refused.reserved(), 0);
        assert!(storage
            .read_manifest(&manifest.query, manifest.stage, manifest.generation)
            .await
            .unwrap()
            .is_none());
        let fits: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(bytes));
        assert!(storage
            .commit_manifest_with_budget(&manifest, None, Some(&fits))
            .await
            .unwrap());
        assert_eq!(fits.reserved(), 0);
        let mut later = manifest.clone();
        later.tasks[0].attempt += 1;
        assert!(!storage
            .commit_manifest_with_budget(&later, None, Some(&fits))
            .await
            .unwrap());
        assert_eq!(fits.reserved(), 0);
        assert_eq!(
            storage
                .read_manifest(&manifest.query, manifest.stage, manifest.generation)
                .await
                .unwrap(),
            Some(manifest)
        );
    }
}
