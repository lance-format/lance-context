//! Fixed, query-admitted attempt counters; retries must never reuse an identity.

use std::mem::size_of;
use std::sync::Arc;

use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};

use crate::error::{ErrorCode, QueryError};

#[derive(Debug)]
struct StageExtent {
    stage: usize,
    start: usize,
    tasks: usize,
}

#[derive(Debug)]
pub(super) struct AttemptCounters {
    stages: Vec<StageExtent>,
    counters: Vec<u32>,
    // Drop both allocations before releasing their reservation.
    _memory: MemoryReservation,
}

fn exhausted(message: impl Into<String>) -> QueryError {
    QueryError::new(ErrorCode::ResourcesExhausted, message)
}

fn required_bytes(stages: usize, tasks: usize) -> Result<usize, QueryError> {
    stages
        .checked_mul(size_of::<StageExtent>())
        .and_then(|bytes| tasks.checked_mul(size_of::<u32>())?.checked_add(bytes))
        .ok_or_else(|| exhausted("staged attempt counter size overflow"))
}

impl AttemptCounters {
    pub(super) fn new(
        stages: impl ExactSizeIterator<Item = (usize, usize)> + Clone,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<Self, QueryError> {
        let stage_count = stages.len();
        let mut previous = None;
        let mut task_count = 0usize;
        for (stage, tasks) in stages.clone() {
            if previous.is_some_and(|previous| stage <= previous) {
                return Err(QueryError::new(
                    ErrorCode::Internal,
                    "staged attempt counters require distinct, ascending stage IDs",
                ));
            }
            previous = Some(stage);
            task_count = task_count
                .checked_add(tasks)
                .ok_or_else(|| exhausted("staged attempt count overflow"))?;
        }
        let required = required_bytes(stage_count, task_count)?;
        let memory = MemoryConsumer::new("ScalesAttemptCounters").register(pool);
        memory.try_grow(required).map_err(QueryError::from)?;
        let mut extents = Vec::new();
        extents.try_reserve_exact(stage_count).map_err(|error| {
            exhausted(format!("cannot allocate staged attempt extents: {error}"))
        })?;
        let mut counters = Vec::new();
        counters.try_reserve_exact(task_count).map_err(|error| {
            exhausted(format!("cannot allocate staged attempt counters: {error}"))
        })?;
        let allocated = required_bytes(extents.capacity(), counters.capacity())?;
        memory
            .try_grow(allocated - required)
            .map_err(QueryError::from)?;
        let mut start = 0;
        for (stage, tasks) in stages {
            extents.push(StageExtent {
                stage,
                start,
                tasks,
            });
            start += tasks;
        }
        counters.resize(task_count, 0);
        Ok(Self {
            stages: extents,
            counters,
            _memory: memory,
        })
    }

    pub(super) fn next(&mut self, stage: usize, task: usize) -> Result<u32, QueryError> {
        let index = self
            .stages
            .binary_search_by_key(&stage, |extent| extent.stage)
            .map_err(|_| {
                QueryError::new(
                    ErrorCode::Internal,
                    format!("stage {stage} has no attempt counters"),
                )
            })?;
        let extent = &self.stages[index];
        if task >= extent.tasks {
            return Err(QueryError::new(
                ErrorCode::Internal,
                format!("task {task} is outside stage {stage}'s attempt counters"),
            ));
        }
        let counter = &mut self.counters[extent.start + task];
        let attempt = *counter;
        *counter = counter.checked_add(1).ok_or_else(|| {
            exhausted(format!(
                "attempt identities are exhausted for task {task} of stage {stage}"
            ))
        })?;
        Ok(attempt)
    }

    #[cfg(test)]
    pub(super) fn issued_tasks(&self) -> usize {
        self.counters.iter().filter(|attempt| **attempt > 0).count()
    }
}

#[cfg(test)]
mod tests {
    use datafusion::execution::memory_pool::GreedyMemoryPool;

    use super::*;

    fn pool(bytes: usize) -> Arc<dyn MemoryPool> {
        Arc::new(GreedyMemoryPool::new(bytes))
    }

    #[test]
    fn sparse_stages_and_tasks_keep_independent_attempt_sequences() {
        let pool = pool(1024);
        let mut attempts =
            AttemptCounters::new([(2, 3), (4, 0), (19, 2)].into_iter(), &pool).unwrap();
        assert_eq!(attempts.next(2, 0).unwrap(), 0);
        assert_eq!(attempts.next(2, 0).unwrap(), 1);
        assert_eq!(attempts.next(2, 2).unwrap(), 0);
        assert_eq!(attempts.next(19, 0).unwrap(), 0);
        assert_eq!(attempts.next(19, 1).unwrap(), 0);
        assert_eq!(attempts.next(19, 0).unwrap(), 1);
        assert_eq!(attempts.issued_tasks(), 4);
        assert!(pool.reserved() > 0);
        drop(attempts);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn shared_budget_refusal_and_release_cover_both_fixed_buffers() {
        let required = required_bytes(2, 5).unwrap();
        for limit in [0, required - 1] {
            let pool = pool(limit);
            let error = AttemptCounters::new([(2, 3), (19, 2)].into_iter(), &pool).unwrap_err();
            assert_eq!(error.code, ErrorCode::ResourcesExhausted);
            assert_eq!(pool.reserved(), 0);
        }
        let pool = pool(2 * required);
        let first = AttemptCounters::new([(2, 3), (19, 2)].into_iter(), &pool).unwrap();
        let second = AttemptCounters::new([(2, 3), (19, 2)].into_iter(), &pool).unwrap();
        assert_eq!(pool.reserved(), 2 * required);
        let error = AttemptCounters::new([(2, 3), (19, 2)].into_iter(), &pool).unwrap_err();
        assert_eq!(error.code, ErrorCode::ResourcesExhausted);
        assert_eq!(pool.reserved(), 2 * required);
        drop(first);
        let replacement = AttemptCounters::new([(2, 3), (19, 2)].into_iter(), &pool).unwrap();
        drop(second);
        assert_eq!(pool.reserved(), required);
        drop(replacement);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn invalid_ids_and_exhaustion_never_wrap_or_change_other_tasks() {
        let pool = pool(1024);
        let mut attempts =
            AttemptCounters::new([(2, 3), (4, 0), (19, 2)].into_iter(), &pool).unwrap();
        for (stage, task) in [(0, 0), (3, 0), (2, 3), (4, 0), (19, usize::MAX)] {
            assert_eq!(
                attempts.next(stage, task).unwrap_err().code,
                ErrorCode::Internal
            );
        }
        assert_eq!(attempts.issued_tasks(), 0);
        attempts.counters[0] = u32::MAX - 1;
        assert_eq!(attempts.next(2, 0).unwrap(), u32::MAX - 1);
        for _ in 0..2 {
            assert_eq!(
                attempts.next(2, 0).unwrap_err().code,
                ErrorCode::ResourcesExhausted
            );
            assert_eq!(attempts.counters[0], u32::MAX);
        }
        assert_eq!(attempts.next(2, 1).unwrap(), 0);
        assert_eq!(attempts.next(19, 0).unwrap(), 0);
    }

    #[test]
    fn invalid_extents_overflow_and_empty_plans_do_not_retain_memory() {
        let pool = pool(0);
        for extents in [[(3, 1), (3, 1)], [(3, 1), (1, 1)]] {
            let error = AttemptCounters::new(extents.into_iter(), &pool).unwrap_err();
            assert_eq!(error.code, ErrorCode::Internal);
        }
        let error = AttemptCounters::new([(1, usize::MAX), (2, 1)].into_iter(), &pool).unwrap_err();
        assert_eq!(error.code, ErrorCode::ResourcesExhausted);
        let empty = AttemptCounters::new([].into_iter(), &pool).unwrap();
        assert_eq!(empty.issued_tasks(), 0);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn cancellation_releases_a_suspended_coordinators_counters() {
        let pool = pool(1024);
        let attempts = AttemptCounters::new([(1, 17), (8, 3)].into_iter(), &pool).unwrap();
        let reserved = pool.reserved();
        let mut suspended = Box::pin(async move {
            let _attempts = attempts;
            std::future::pending::<()>().await;
        });
        assert!(futures::poll!(&mut suspended).is_pending());
        assert_eq!(pool.reserved(), reserved);
        drop(suspended);
        assert_eq!(pool.reserved(), 0);
    }
}
