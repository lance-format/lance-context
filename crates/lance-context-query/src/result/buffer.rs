//! Admitted JSON data buffers. Ownership follows HTTP body clones and slices.

use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use bytes::Bytes;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use tokio::sync::Notify;

use crate::error::{ErrorCode, QueryError};

pub(crate) struct EncodedBuffer {
    bytes: Vec<u8>,
    reservation: MemoryReservation,
    limit: Option<usize>,
    error: Option<QueryError>,
}

impl EncodedBuffer {
    pub(crate) fn new(pool: &Arc<dyn MemoryPool>, limit: Option<usize>) -> Self {
        Self {
            bytes: Vec::new(),
            reservation: MemoryConsumer::new("SqlResultEncoding").register(pool),
            limit,
            error: None,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.bytes.len()
    }

    pub(crate) fn append(&mut self, data: &[u8]) -> Result<(), QueryError> {
        let result = self.write_all(data);
        self.check(result)
    }

    /// Keep a resource/size refusal's stable classification through Arrow's
    /// and serde's I/O wrappers. Other failures remain encoding errors.
    pub(crate) fn check<T, E: std::fmt::Display>(
        &self,
        result: Result<T, E>,
    ) -> Result<T, QueryError> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        result.map_err(|error| {
            QueryError::new(
                ErrorCode::ExecutionFailed,
                format!("cannot encode the result as JSON: {error}"),
            )
        })
    }

    pub(crate) fn into_bytes(self) -> Bytes {
        // Bytes retains this owner through clones/slices, even after the
        // response, stream and query handle have been dropped.
        Bytes::from_owner(self)
    }

    pub(crate) fn into_tracked_bytes(self, release: &Arc<BufferRelease>) -> Bytes {
        release.pending.fetch_add(1, Ordering::Release);
        Bytes::from_owner(TrackedBuffer {
            buffer: Some(self),
            release: Arc::clone(release),
        })
    }

    fn refuse(&mut self, error: QueryError) -> io::Error {
        let message = error.message.clone();
        self.error = Some(error);
        io::Error::other(message)
    }

    fn reserve(&mut self, required: usize) -> io::Result<()> {
        let current = self.bytes.capacity();
        if required <= current {
            return Ok(());
        }
        let preferred = required
            .checked_next_power_of_two()
            .unwrap_or(required)
            .min(self.limit.unwrap_or(usize::MAX));
        // Doubling is an optimization, not a reason to reject a write that
        // fits exactly. Failed try_grow calls leave the reservation unchanged.
        let capacity = match self.reservation.try_grow(preferred - current) {
            Ok(()) => preferred,
            Err(_) if preferred > required => {
                self.reservation
                    .try_grow(required - current)
                    .map_err(|error| self.refuse(QueryError::from(error)))?;
                required
            }
            Err(error) => return Err(self.refuse(QueryError::from(error))),
        };
        if let Err(error) = self.bytes.try_reserve_exact(capacity - self.bytes.len()) {
            self.reservation.shrink(capacity - current);
            return Err(self.refuse(QueryError::new(
                ErrorCode::ResourcesExhausted,
                format!("cannot allocate the admitted JSON result buffer: {error}"),
            )));
        }
        Ok(())
    }
}

impl Write for EncodedBuffer {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if let Some(error) = &self.error {
            return Err(io::Error::other(error.message.clone()));
        }
        let required = self.bytes.len().checked_add(data.len()).ok_or_else(|| {
            self.refuse(QueryError::new(
                ErrorCode::ResourcesExhausted,
                "JSON result buffer size overflow",
            ))
        })?;
        if self.limit.is_some_and(|limit| required > limit) {
            return Err(self.refuse(QueryError::new(
                ErrorCode::ResultTooLarge,
                "the JSON row payload exceeds its byte limit",
            )));
        }
        self.reserve(required)?;
        self.bytes.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl AsRef<[u8]> for EncodedBuffer {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

/// A producer may retry an allocation after a prior body buffer is released.
/// This tracks owners, including surviving Bytes clones and slices, rather
/// than channel occupancy: dequeueing alone does not release the allocation.
#[derive(Default)]
pub(crate) struct BufferRelease {
    pending: AtomicUsize,
    notification: Notify,
}

impl BufferRelease {
    pub(crate) fn has_pending(&self) -> bool {
        self.pending.load(Ordering::Acquire) != 0
    }

    pub(crate) fn notification(&self) -> &Notify {
        &self.notification
    }
}

struct TrackedBuffer {
    buffer: Option<EncodedBuffer>,
    release: Arc<BufferRelease>,
}

impl AsRef<[u8]> for TrackedBuffer {
    fn as_ref(&self) -> &[u8] {
        self.buffer.as_ref().unwrap().as_ref()
    }
}

impl Drop for TrackedBuffer {
    fn drop(&mut self) {
        // Free the allocation and its reservation before waking a producer.
        drop(self.buffer.take());
        self.release.pending.fetch_sub(1, Ordering::AcqRel);
        self.release.notification.notify_waiters();
    }
}
