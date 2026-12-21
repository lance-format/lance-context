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
    use crate::telemetry::{
        MEMORY_CONSUMER_RESERVED, MEMORY_LIMIT, MEMORY_REFUSALS, MEMORY_RESERVED,
    };

    /// The consumers whose reservations [`MEMORY_CONSUMER_RESERVED`] tells
    /// apart, by the name each registers under up to its partition or the
    /// details that follow it (`HashJoinInput[3]`, `RepartitionExec[Merge 3]`,
    /// `GroupedHashAggregateStream[0] (count(1))`, `race buffer (...)`):
    /// DataFusion's operators and repartition buffers, Distributed
    /// DataFusion's network buffers, the engine's result, range and staged
    /// shuffle buffers, and Lance's native buffers. The staged coordinator's
    /// other buffers count as `Scales` and any other consumer as `other`, so
    /// that the labels stay few.
    const CONSUMERS: [&str; 32] = [
        // DataFusion.
        "HashJoinInput",
        "RepartitionExec",
        "ExternalSorter",
        "ExternalSorterMerge",
        "SortPreservingMergeExec",
        "GroupedHashAggregateStream",
        "AggregateStream",
        "TopK",
        "NestedLoopJoinLoad",
        "NestedLoopJoinGlobalRightBitmaps",
        "CrossJoinExec",
        "SMJStream",
        "SymmetricHashJoinStream",
        "PiecewiseMergeJoinInput",
        "BufferExec",
        "RecursiveQuery",
        "RecursiveQueryHashTable",
        // Distributed DataFusion.
        "NetworkBoundary",
        "WorkerFlightDecode",
        "WorkerConnection",
        "BroadcastExec",
        "PartitionSampler",
        // The engine.
        "SqlResultEncoding",
        "race buffer",
        "RangeRouteExec",
        "RangeConcatExec",
        "ScalesShuffleDecode",
        "ScalesShuffleRun",
        "ScalesShuffleIndex",
        // Lance.
        "Lance Read",
        "Lance Decode",
        "Lance Index",
    ];

    /// The gauge after those of [`CONSUMERS`] that counts the staged
    /// coordinator's other buffers, and the one that counts the rest.
    const SCALES: usize = CONSUMERS.len();
    const OTHER: usize = CONSUMERS.len() + 1;

    /// The index of the gauge that counts the reservations of a consumer
    /// registered as `name`.
    fn consumer_index(name: &str) -> usize {
        let end = name.find(['[', '(']).unwrap_or(name.len());
        let kind = name[..end].trim_end();
        match CONSUMERS.iter().position(|known| *known == kind) {
            Some(index) => index,
            None if kind
                .get(..6)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("scales")) =>
            {
                SCALES
            }
            None => OTHER,
        }
    }

    struct ObservedMemoryPool {
        pool: Arc<dyn MemoryPool>,
        reserved: Gauge,
        /// [`MEMORY_CONSUMER_RESERVED`], by [`consumer_index`].
        consumers: Vec<Gauge>,
        capacity: Gauge,
        refusals: Counter,
        limit: usize,
    }

    impl ObservedMemoryPool {
        /// The gauge of the kind of consumer that holds `reservation`.
        fn consumer(&self, reservation: &MemoryReservation) -> &Gauge {
            &self.consumers[consumer_index(reservation.consumer().name())]
        }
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
        let consumers = CONSUMERS
            .into_iter()
            .chain(["Scales", "other"])
            .map(|consumer| {
                metrics::gauge!(MEMORY_CONSUMER_RESERVED, "pool" => kind, "consumer" => consumer)
            })
            .collect();
        Arc::new(ObservedMemoryPool {
            pool,
            reserved: metrics::gauge!(MEMORY_RESERVED, "pool" => kind),
            consumers,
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
            self.consumer(reservation).increment(additional as f64);
        }

        fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
            self.pool.shrink(reservation, shrink);
            self.reserved.decrement(shrink as f64);
            self.consumer(reservation).decrement(shrink as f64);
        }

        fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
            match self.pool.try_grow(reservation, additional) {
                Ok(()) => {
                    self.reserved.increment(additional as f64);
                    self.consumer(reservation).increment(additional as f64);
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

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn consumers_are_told_apart_by_the_name_before_their_partition() {
            let label = |name: &str| match consumer_index(name) {
                SCALES => "Scales",
                OTHER => "other",
                index => CONSUMERS[index],
            };
            assert_eq!(label("HashJoinInput[3]"), "HashJoinInput");
            assert_eq!(label("HashJoinInput"), "HashJoinInput");
            assert_eq!(label("RepartitionExec[7]"), "RepartitionExec");
            assert_eq!(label("RepartitionExec[Merge 7]"), "RepartitionExec");
            assert_eq!(
                label("GroupedHashAggregateStream[0] (count(1))"),
                "GroupedHashAggregateStream"
            );
            assert_eq!(label("ExternalSorterMerge[2]"), "ExternalSorterMerge");
            assert_eq!(label("NestedLoopJoinLoad[fallback]"), "NestedLoopJoinLoad");
            assert_eq!(label("race buffer (n0.1.2)"), "race buffer");
            assert_eq!(label("Lance Read"), "Lance Read");
            assert_eq!(label("ScalesShuffleDecode"), "ScalesShuffleDecode");
            assert_eq!(label("ScalesManifestRead"), "Scales");
            assert_eq!(label("scales task measurements"), "Scales");
            assert_eq!(label("HashJoinInputs"), "other");
            assert_eq!(label(""), "other");
        }
    }
}
