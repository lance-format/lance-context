//! Observe the node pools once, beneath the per-query admission wrappers.

use std::sync::Arc;

use datafusion::execution::memory_pool::MemoryPool;

pub(super) enum PoolKind {
    Operator,
    Native,
}

pub(super) fn observe(
    pool: Arc<dyn MemoryPool>,
    kind: PoolKind,
    limit: usize,
) -> Arc<dyn MemoryPool> {
    #[cfg(feature = "metrics")]
    {
        enabled::wrap(pool, kind, limit)
    }
    #[cfg(not(feature = "metrics"))]
    {
        let _ = (kind, limit);
        pool
    }
}

#[cfg(feature = "metrics")]
mod enabled {
    use std::fmt;

    use datafusion::common::Result;
    use datafusion::execution::memory_pool::{MemoryConsumer, MemoryLimit, MemoryReservation};
    use metrics::{Counter, Gauge};

    use super::*;
    use crate::telemetry::{MEMORY_LIMIT, MEMORY_REFUSALS, MEMORY_RESERVED};

    struct ObservedMemoryPool {
        pool: Arc<dyn MemoryPool>,
        reserved: Gauge,
        capacity: Gauge,
        refusals: Counter,
        limit: usize,
    }

    pub(super) fn wrap(
        pool: Arc<dyn MemoryPool>,
        kind: PoolKind,
        limit: usize,
    ) -> Arc<dyn MemoryPool> {
        let kind = match kind {
            PoolKind::Operator => "operator",
            PoolKind::Native => "native",
        };
        let capacity = metrics::gauge!(MEMORY_LIMIT, "pool" => kind);
        // Add rather than set: an embedding process can have several SQL
        // runtimes, including an old one whose buffers are still retained.
        capacity.increment(limit as f64);
        Arc::new(ObservedMemoryPool {
            pool,
            reserved: metrics::gauge!(MEMORY_RESERVED, "pool" => kind),
            capacity,
            refusals: metrics::counter!(MEMORY_REFUSALS, "pool" => kind),
            limit,
        })
    }

    impl fmt::Debug for ObservedMemoryPool {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            fmt::Debug::fmt(&self.pool, f)
        }
    }

    impl fmt::Display for ObservedMemoryPool {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            fmt::Display::fmt(&self.pool, f)
        }
    }

    impl MemoryPool for ObservedMemoryPool {
        fn name(&self) -> &str {
            self.pool.name()
        }

        fn register(&self, consumer: &MemoryConsumer) {
            self.pool.register(consumer);
        }

        fn unregister(&self, consumer: &MemoryConsumer) {
            self.pool.unregister(consumer);
        }

        fn grow(&self, reservation: &MemoryReservation, additional: usize) {
            self.pool.grow(reservation, additional);
            self.reserved.increment(additional as f64);
        }

        fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
            self.pool.shrink(reservation, shrink);
            self.reserved.decrement(shrink as f64);
        }

        fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
            match self.pool.try_grow(reservation, additional) {
                Ok(()) => {
                    self.reserved.increment(additional as f64);
                    Ok(())
                }
                Err(error) => {
                    self.refusals.increment(1);
                    Err(error)
                }
            }
        }

        fn reserved(&self) -> usize {
            self.pool.reserved()
        }

        fn memory_limit(&self) -> MemoryLimit {
            self.pool.memory_limit()
        }
    }

    impl Drop for ObservedMemoryPool {
        fn drop(&mut self) {
            // MemoryReservation retains its pool, so this capacity remains
            // visible until the last reservation and runtime have gone.
            self.capacity.decrement(self.limit as f64);
        }
    }
}
