//! A bounded multipart writer. Only one part per object is in flight.

#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::time::Duration;

use datafusion::common::Result;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use object_store::path::Path;
use object_store::{MultipartUpload, ObjectStore, ObjectStoreExt, PutMode, PutPayload};

use super::super::quota::OutputCharge;
use super::super::storage::write_failure;
use super::exhausted;

pub(super) const MAX_PARTS: usize = 10_000;
// Completed-part identifiers are also retained until complete/abort. This is
// separate from payload capacity; there can never be more than MAX_PARTS.
const PART_METADATA_BYTES: usize = MAX_PARTS * 128;
const ABORT_TIMEOUT: Duration = Duration::from_secs(30);

/// Memory an upload of `part_bytes` parts reserves ([`Upload::new`]).
pub(super) fn reserved_bytes(part_bytes: usize) -> usize {
    part_bytes.saturating_add(PART_METADATA_BYTES)
}

pub(super) struct Upload {
    store: Arc<dyn ObjectStore>,
    path: Path,
    part_bytes: usize,
    buffer: Vec<u8>,
    upload: Option<Box<dyn MultipartUpload>>,
    reservation: Option<MemoryReservation>,
    parts: usize,
    bytes: u64,
    budget: Option<OutputCharge>,
}

impl Upload {
    pub(super) fn new(
        store: Arc<dyn ObjectStore>,
        path: Path,
        part_bytes: usize,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<Self> {
        let reservation = MemoryConsumer::new("ScalesShuffleUpload").register(pool);
        let capacity = part_bytes
            .checked_add(PART_METADATA_BYTES)
            .ok_or_else(|| exhausted("shuffle upload capacity overflow"))?;
        reservation.try_grow(capacity)?;
        Ok(Self {
            store,
            path,
            part_bytes,
            buffer: Vec::with_capacity(part_bytes),
            upload: None,
            reservation: Some(reservation),
            parts: 0,
            bytes: 0,
            budget: None,
        })
    }

    pub(super) fn with_budget(mut self, budget: Option<OutputCharge>) -> Self {
        self.budget = budget;
        self
    }

    pub(super) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(super) async fn write(&mut self, mut bytes: &[u8]) -> Result<()> {
        self.bytes = self
            .bytes
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| exhausted("shuffle upload byte count overflow"))?;
        while !bytes.is_empty() {
            let count = bytes.len().min(self.part_bytes - self.buffer.len());
            self.buffer.extend_from_slice(&bytes[..count]);
            bytes = &bytes[count..];
            if self.buffer.len() == self.part_bytes {
                self.send_part().await?;
            }
        }
        Ok(())
    }

    async fn send_part(&mut self) -> Result<()> {
        if self.parts == MAX_PARTS {
            return Err(exhausted("shuffle output exceeds the multipart part limit"));
        }
        if let Some(budget) = &self.budget {
            budget.debit(self.buffer.len() as u64).await?;
        }
        if self.upload.is_none() {
            self.upload = Some(
                self.store
                    .put_multipart(&self.path)
                    .await
                    .map_err(|error| write_failure(&self.path, error))?,
            );
        }
        let part = std::mem::take(&mut self.buffer);
        self.upload
            .as_mut()
            .expect("multipart upload was initialized")
            .put_part(PutPayload::from(part))
            .await
            .map_err(|error| write_failure(&self.path, error))?;
        self.parts += 1;
        // Allocate the next buffer only after the previous part completes.
        self.buffer = Vec::with_capacity(self.part_bytes);
        Ok(())
    }

    pub(super) async fn finish(mut self) -> Result<u64> {
        if self.upload.is_none() {
            // Includes an empty task's data object. Small outputs need no
            // multipart session and never exceed the admitted part buffer.
            if let Some(budget) = &self.budget {
                budget.debit(self.buffer.len() as u64).await?;
            }
            let body = std::mem::take(&mut self.buffer);
            self.store
                .put_opts(&self.path, PutPayload::from(body), PutMode::Create.into())
                .await
                .map_err(|error| write_failure(&self.path, error))?;
        } else {
            if !self.buffer.is_empty() {
                self.send_part().await?;
            }
            self.upload
                .as_mut()
                .expect("multipart upload was initialized")
                .complete()
                .await
                .map_err(|error| write_failure(&self.path, error))?;
            self.upload = None;
        }
        Ok(self.bytes)
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        if let Some(mut upload) = self.upload.take() {
            let reservation = self.reservation.take();
            let buffer = std::mem::take(&mut self.buffer);
            match tokio::runtime::Handle::try_current() {
                Ok(runtime) => {
                    runtime.spawn(async move {
                        match tokio::time::timeout(ABORT_TIMEOUT, upload.abort()).await {
                            Ok(Ok(())) => {}
                            Ok(Err(error)) => tracing::warn!(%error, "could not abort an unfinished SQL shuffle upload"),
                            Err(_) => tracing::warn!("aborting an unfinished SQL shuffle upload timed out"),
                        }
                        // Keep payload accounting until the abort releases
                        // the provider's outstanding multipart state.
                        drop((buffer, reservation));
                    });
                }
                Err(_) => {
                    tracing::warn!("SQL shuffle upload dropped after the async runtime stopped");
                }
            }
        }
    }
}
