//! Share a query's operator budget across its coordinator and worker sessions.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use datafusion::execution::runtime_env::RuntimeEnv;

use super::{query_runtime_env, QueryMemoryPool};
use crate::error::{ErrorCode, QueryError};

/// A node's worker sessions use the logical SQL query id, not a task or
/// attempt id. Concurrent stages and retries then share one per-query cap.
/// Weak entries keep neither finished queries nor their reservations alive;
/// a reservation itself keeps its pool alive after a task session is dropped.
#[derive(Debug)]
pub(crate) struct QueryMemoryRegistry {
    node: Arc<RuntimeEnv>,
    limit: Option<usize>,
    pools: Mutex<HashMap<String, Weak<QueryMemoryPool>>>,
}

impl QueryMemoryRegistry {
    pub(crate) fn new(node: Arc<RuntimeEnv>, limit: Option<usize>) -> Self {
        Self {
            node,
            limit,
            pools: Mutex::default(),
        }
    }

    fn pools(&self) -> MutexGuard<'_, HashMap<String, Weak<QueryMemoryPool>>> {
        let mut pools = self
            .pools
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        pools.retain(|_, pool| pool.strong_count() > 0);
        pools
    }

    fn validate_id(query_id: &str) -> Result<(), QueryError> {
        if query_id.trim().is_empty() {
            return Err(QueryError::invalid_request(
                "a distributed task must carry its logical SQL query id",
            ));
        }
        Ok(())
    }

    /// Register the owner's prepared pool before any of its tasks can start.
    /// The coordinator and colocated tasks must not get separate allowances.
    pub(crate) fn register(
        &self,
        query_id: &str,
        memory: &Arc<QueryMemoryPool>,
    ) -> Result<(), QueryError> {
        Self::validate_id(query_id)?;
        if !Arc::ptr_eq(&memory.node, &self.node.memory_pool) || memory.limit() != self.limit {
            return Err(QueryError::new(
                ErrorCode::Internal,
                "the query memory pool does not match the worker's node pool and query limit",
            ));
        }
        let mut pools = self.pools();
        if let Some(existing) = pools.get(query_id).and_then(Weak::upgrade) {
            if !Arc::ptr_eq(&existing, memory) {
                return Err(QueryError::new(
                    ErrorCode::Internal,
                    "the query already has another live memory pool on this worker",
                ));
            }
        }
        pools.insert(query_id.to_string(), Arc::downgrade(memory));
        Ok(())
    }

    pub(crate) fn runtime(&self, query_id: &str) -> Result<Arc<RuntimeEnv>, QueryError> {
        Self::validate_id(query_id)?;
        let memory = {
            let mut pools = self.pools();
            match pools.get(query_id).and_then(Weak::upgrade) {
                Some(memory) => memory,
                None => {
                    let memory = Arc::new(QueryMemoryPool::new(
                        Arc::clone(&self.node.memory_pool),
                        self.limit,
                    ));
                    pools.insert(query_id.to_string(), Arc::downgrade(&memory));
                    memory
                }
            }
        };
        query_runtime_env(&self.node, memory)
    }
}

#[cfg(test)]
mod tests {
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;

    use super::*;

    fn node() -> Arc<RuntimeEnv> {
        RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(1000)))
            .build_arc()
            .unwrap()
    }

    #[test]
    fn owner_and_tasks_share_one_query_cap_and_queries_share_the_node_cap() {
        let node = node();
        let registry = QueryMemoryRegistry::new(Arc::clone(&node), Some(600));
        let owner = Arc::new(QueryMemoryPool::new(
            Arc::clone(&node.memory_pool),
            Some(600),
        ));
        registry.register("owned", &owner).unwrap();
        // Re-registering the same prepared query is harmless.
        registry.register("owned", &owner).unwrap();
        let owner_pool: Arc<dyn MemoryPool> = owner.clone();
        let coordinator = MemoryConsumer::new("coordinator").register(&owner_pool);
        coordinator.try_grow(400).unwrap();

        let a = registry.runtime("owned").unwrap();
        let b = registry.runtime("owned").unwrap();
        let task_a = MemoryConsumer::new("task a").register(&a.memory_pool);
        let task_b = MemoryConsumer::new("task b").register(&b.memory_pool);
        task_a.try_grow(200).unwrap();
        assert!(task_b.try_grow(1).is_err());
        assert_eq!(owner.reserved(), 600);
        assert_eq!(owner.peak(), 600);

        let other = registry.runtime("other").unwrap();
        let other_task = MemoryConsumer::new("other query").register(&other.memory_pool);
        other_task.try_grow(400).unwrap();
        assert!(other_task.try_grow(1).is_err());
        assert_eq!(node.memory_pool.reserved(), 1000);
        drop(coordinator);
        task_b.try_grow(100).unwrap();
        other_task.try_grow(100).unwrap();
        assert_eq!(node.memory_pool.reserved(), 800);
        drop((task_a, task_b, other_task));
        assert_eq!(node.memory_pool.reserved(), 0);
    }

    #[test]
    fn retained_reservations_keep_the_query_cap_after_a_task_session_ends() {
        let node = node();
        let registry = QueryMemoryRegistry::new(Arc::clone(&node), Some(600));
        let first = registry.runtime("query").unwrap();
        let weak = Arc::downgrade(&first.memory_pool);
        let retained = MemoryConsumer::new("retained").register(&first.memory_pool);
        retained.try_grow(400).unwrap();
        drop(first);

        let next = registry.runtime("query").unwrap();
        let reservation = MemoryConsumer::new("next task").register(&next.memory_pool);
        assert!(reservation.try_grow(201).is_err());
        reservation.try_grow(200).unwrap();
        drop(next);
        assert_eq!(node.memory_pool.reserved(), 600);
        drop((retained, reservation));
        assert_eq!(node.memory_pool.reserved(), 0);
        assert!(weak.upgrade().is_none());

        let later = registry.runtime("query").unwrap();
        let reservation = MemoryConsumer::new("later task").register(&later.memory_pool);
        reservation.try_grow(600).unwrap();
    }

    #[test]
    fn foreign_or_conflicting_pools_and_missing_query_ids_are_rejected() {
        let node = node();
        let registry = QueryMemoryRegistry::new(Arc::clone(&node), Some(600));
        let pool = || {
            Arc::new(QueryMemoryPool::new(
                Arc::clone(&node.memory_pool),
                Some(600),
            ))
        };
        let owner = pool();
        registry.register("owned", &owner).unwrap();
        assert!(registry.register("owned", &pool()).is_err());
        let foreign = Arc::new(QueryMemoryPool::new(
            Arc::new(GreedyMemoryPool::new(1000)),
            Some(600),
        ));
        assert!(registry.register("foreign", &foreign).is_err());
        let unlimited = Arc::new(QueryMemoryPool::new(Arc::clone(&node.memory_pool), None));
        assert!(registry.register("unlimited", &unlimited).is_err());
        assert!(registry.register("", &owner).is_err());
        assert!(registry.runtime("").is_err());
    }
}
