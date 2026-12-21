//! Admission for the native allocations instrumented by Lance.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryConsumer, MemoryPool, MemoryReservation,
};
use futures::future::BoxFuture;
use lance_core::memory::{NativeMemoryKind, NativeMemoryPool, NativeMemoryReservation};

use super::observed::{observe, PoolKind};
use super::{default_memory_limit, QueryMemoryPool};
use crate::error::{ErrorCode, QueryError};

/// What every [`LanceNativeMemoryPool`] of the process admitted and has not
/// released.
static NATIVE_RESERVED: AtomicU64 = AtomicU64::new(0);

/// Bytes the process's Lance native pools hold now: what every
/// [`LanceNativeMemoryPool`] admitted, for pending reads and retained
/// buffers, and has not released.
pub fn native_reserved_bytes() -> u64 {
    NATIVE_RESERVED.load(Ordering::Relaxed)
}

/// One eighth of effective memory, or 1 GiB when unknown.
/// This budget is separate from the DataFusion operator pool.
pub fn default_native_memory_limit() -> usize {
    default_memory_limit() / 2
}

/// Bytes one Lance scan stream reads ahead of decoding when no size is
/// configured: an equal share of half of `native_limit` among the `partitions`
/// streams of each of four scans running at once, between 8 MiB and 512 MiB,
/// Lance's own default for local files (32 MiB for each of 16 I/O threads).
///
/// Lance reserves every read in the native pool before issuing it, and a
/// refused reservation fails the query. A stream whose consumer falls behind
/// keeps reading until its I/O buffer is full, so with Lance's default sixteen
/// such streams alone can hold 8 GiB.
pub fn default_scan_io_buffer_bytes(native_limit: usize, partitions: usize) -> u64 {
    const CONCURRENT_SCANS: u64 = 4;
    const MIN: u64 = 8 << 20;
    const MAX: u64 = 512 << 20;
    let streams = (partitions.max(1) as u64).saturating_mul(CONCURRENT_SCANS);
    (native_limit as u64 / 2 / streams).clamp(MIN, MAX)
}

/// Node-wide, nonblocking admission for SQL's Lance session.
///
/// Lance retains reservations with their backing buffers, including clones,
/// slices and cache entries. Pending reads reserve their full capacity before
/// I/O. Refusal fails required processing with `resources_exhausted`; Lance
/// skips optional cache retention when its reservation is refused.
///
/// This pool is separate from DataFusion's operator pool because an operator
/// can also account for an Arrow batch backed by a native reservation. It
/// covers the allocations Lance instruments, not every allocation or RSS.
#[derive(Debug)]
pub struct LanceNativeMemoryPool {
    pool: Arc<QueryMemoryPool>,
    limit: usize,
}

impl LanceNativeMemoryPool {
    /// A zero budget refuses every nonempty allocation.
    pub fn new(limit: usize) -> Self {
        Self {
            pool: Arc::new(QueryMemoryPool::new(
                observe(
                    Arc::new(GreedyMemoryPool::new(limit)),
                    PoolKind::Native,
                    limit,
                ),
                None,
            )),
            limit,
        }
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Admitted capacity, including pending reads and retained cache backing.
    pub fn reserved(&self) -> usize {
        self.pool.reserved()
    }

    pub fn peak(&self) -> usize {
        self.pool.peak()
    }
}

#[derive(Debug)]
struct Reservation(MemoryReservation);

impl NativeMemoryReservation for Reservation {
    fn bytes(&self) -> usize {
        self.0.size()
    }

    fn set_backed_bytes(&mut self, _bytes: usize) {
        // Admission charges both pending and backed capacity. A transition
        // between them must not release room another read could consume.
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        // Its size never changes once admitted.
        NATIVE_RESERVED.fetch_sub(self.0.size() as u64, Ordering::Relaxed);
    }
}

impl NativeMemoryPool for LanceNativeMemoryPool {
    fn reserve(
        &self,
        kind: NativeMemoryKind,
        bytes: usize,
    ) -> BoxFuture<'_, lance_core::Result<Box<dyn NativeMemoryReservation>>> {
        // Waiting while a scan owns earlier buffers can deadlock a pipeline.
        // Fail immediately so cancellation/error cleanup can release them.
        Box::pin(async move { self.try_reserve(kind, bytes) })
    }

    fn try_reserve(
        &self,
        kind: NativeMemoryKind,
        bytes: usize,
    ) -> lance_core::Result<Box<dyn NativeMemoryReservation>> {
        let pool: Arc<dyn MemoryPool> = self.pool.clone();
        let reservation = MemoryConsumer::new(format!("Lance {kind:?}")).register(&pool);
        reservation.try_grow(bytes).map_err(|error| {
            lance_core::Error::external(Box::new(QueryError::new(
                ErrorCode::ResourcesExhausted,
                format!(
                    "Lance native memory limit {} bytes (SQL_NATIVE_MEMORY_LIMIT_BYTES): {error}",
                    self.limit
                ),
            )))
        })?;
        NATIVE_RESERVED.fetch_add(reservation.size() as u64, Ordering::Relaxed);
        Ok(Box::new(Reservation(reservation)))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use arrow_buffer::Buffer;
    use bytes::Bytes;
    use lance_core::memory::{retain_buffer, retain_bytes};

    use super::*;
    use crate::error::find_error;

    #[test]
    fn the_process_total_counts_what_every_pool_holds() {
        let pool = LanceNativeMemoryPool::new(1 << 20);
        let other = LanceNativeMemoryPool::new(1 << 20);
        let read = pool.try_reserve(NativeMemoryKind::Read, 1000).unwrap();
        let decode = other.try_reserve(NativeMemoryKind::Decode, 24).unwrap();
        // A refused reservation holds nothing.
        assert!(pool.try_reserve(NativeMemoryKind::Read, 2 << 20).is_err());
        // Other tests reserve at the same time: only a lower bound holds.
        assert!(native_reserved_bytes() >= 1024);
        drop(read);
        drop(decode);
        assert_eq!(pool.reserved() + other.reserved(), 0);
    }

    #[test]
    fn scan_streams_share_half_the_native_budget() {
        const MIB: u64 = 1 << 20;
        // 6 GiB for 16 partitions: 3 GiB over 64 streams.
        assert_eq!(default_scan_io_buffer_bytes(6 << 30, 16), 48 * MIB);
        assert_eq!(default_scan_io_buffer_bytes(64 << 30, 16), 512 * MIB);
        assert_eq!(default_scan_io_buffer_bytes(1 << 30, 96), 8 * MIB);
        assert_eq!(default_scan_io_buffer_bytes(0, 0), 8 * MIB);
    }

    #[tokio::test]
    async fn read_decode_and_index_share_admission_without_waiting() {
        let pool = Arc::new(LanceNativeMemoryPool::new(100));
        let mut read = pool.reserve(NativeMemoryKind::Read, 60).await.unwrap();
        read.set_backed_bytes(0);
        let other_scan = pool.clone();
        let decode = other_scan
            .try_reserve(NativeMemoryKind::Decode, 40)
            .unwrap();
        let error = tokio::time::timeout(
            Duration::from_secs(1),
            pool.reserve(NativeMemoryKind::Index, 1),
        )
        .await
        .expect("admission must not wait while earlier buffers are held")
        .unwrap_err();
        assert_eq!(
            find_error::<QueryError>(&error).unwrap().code,
            ErrorCode::ResourcesExhausted
        );
        assert_eq!(pool.reserved(), 100);
        assert_eq!(pool.peak(), 100);
        drop(decode);
        read.set_backed_bytes(60);
        let index = pool.try_reserve(NativeMemoryKind::Index, 40).unwrap();
        drop(read);
        drop(index);
        assert_eq!(pool.reserved(), 0);
        assert_eq!(pool.peak(), 100);
    }

    #[test]
    fn backing_retains_admission_through_arrow_and_bytes_slices() {
        let pool = LanceNativeMemoryPool::new(100);
        let arrow = retain_buffer(
            Buffer::from_vec(vec![1_u64, 2, 3, 4]),
            Some(pool.try_reserve(NativeMemoryKind::Decode, 32).unwrap()),
        );
        let bytes = retain_bytes(
            Bytes::from(vec![1_u8; 68]),
            Some(pool.try_reserve(NativeMemoryKind::Read, 68).unwrap()),
        );
        let arrow_slice = arrow.slice_with_length(8, 8);
        let bytes_slice = bytes.slice(2..3);
        drop(arrow);
        drop(bytes);
        assert_eq!(pool.reserved(), 100);
        assert_eq!(arrow_slice.typed_data::<u64>(), &[2]);
        assert!(pool.try_reserve_cache(NativeMemoryKind::Index, 1).is_err());
        drop(arrow_slice);
        assert_eq!(pool.reserved(), 68);
        drop(bytes_slice);
        assert_eq!(pool.reserved(), 0);
    }
}
