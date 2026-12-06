//! Node resource budgets for query execution.
//!
//! Every query on a node shares one DataFusion memory pool and one spill
//! budget, so concurrent queries cannot together exceed the node's query
//! memory. Each query sees the pool through a [`QueryMemoryPool`], which
//! records the query's peak and can cap it. The pool covers memory DataFusion
//! operators account for (hash tables, sort buffers, aggregation state).
//! [`LanceNativeMemoryPool`] separately admits Lance read, decode and index
//! allocations across the node's SQL session. Neither pool is a process RSS
//! limit; cache weights and result/exchange buffer limits still apply.

mod native;
mod registry;

pub use native::{default_native_memory_limit, LanceNativeMemoryPool};
pub(crate) use registry::QueryMemoryRegistry;

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use datafusion::common::{DataFusionError, Result as DfResult};
use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion::execution::memory_pool::{
    FairSpillPool, MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation, TrackConsumersPool,
};
use datafusion::execution::runtime_env::{RuntimeEnv, RuntimeEnvBuilder};

use crate::error::{ErrorCode, QueryError};

/// Fraction of the effective memory limit the query pool takes by default.
pub const DEFAULT_MEMORY_FRACTION: f64 = 0.25;

/// Query memory and spill budgets.
#[derive(Debug, Clone)]
pub struct ResourceConfig {
    /// Bytes of the shared query memory pool. Operators that can spill do so
    /// at the limit; others fail the query with `resources_exhausted`.
    pub memory_limit: usize,
    /// Directories for spill files; empty means the OS temporary directory.
    pub spill_dirs: Vec<PathBuf>,
    /// Bytes of spill files across all queries; 0 disables spilling.
    pub spill_limit: u64,
}

impl Default for ResourceConfig {
    fn default() -> Self {
        Self {
            memory_limit: default_memory_limit(),
            spill_dirs: Vec::new(),
            spill_limit: 10 * 1024 * 1024 * 1024,
        }
    }
}

/// The memory this process may use: the cgroup limit when one is set,
/// otherwise physical memory.
pub fn effective_memory_bytes() -> Option<u64> {
    cgroup_memory_limit().or_else(physical_memory)
}

/// [`DEFAULT_MEMORY_FRACTION`] of [`effective_memory_bytes`], at least
/// 256 MiB; 2 GiB when the limit is unknown.
pub fn default_memory_limit() -> usize {
    const MIN: u64 = 256 * 1024 * 1024;
    let bytes = effective_memory_bytes()
        .map(|total| ((total as f64 * DEFAULT_MEMORY_FRACTION) as u64).max(MIN))
        .unwrap_or(2 * 1024 * 1024 * 1024);
    usize::try_from(bytes).unwrap_or(usize::MAX)
}

fn read_number(path: &str) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

fn cgroup_memory_limit() -> Option<u64> {
    // cgroup v2 reports "max" when unlimited; v1 reports a huge number.
    let limit = read_number("/sys/fs/cgroup/memory.max")
        .or_else(|| read_number("/sys/fs/cgroup/memory/memory.limit_in_bytes"))?;
    let physical = physical_memory().unwrap_or(u64::MAX);
    (limit < physical).then_some(limit)
}

fn physical_memory() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = meminfo.lines().find(|line| line.starts_with("MemTotal:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
}

/// The DataFusion runtime shared by every query on the node.
pub fn runtime_env(config: &ResourceConfig) -> Result<Arc<RuntimeEnv>, QueryError> {
    if config.memory_limit == 0 {
        return Err(QueryError::invalid_request(
            "the query memory limit must be positive",
        ));
    }
    let pool = TrackConsumersPool::new(
        FairSpillPool::new(config.memory_limit),
        NonZeroUsize::new(5).unwrap_or(NonZeroUsize::MIN),
    );
    let mode = if config.spill_limit == 0 {
        DiskManagerMode::Disabled
    } else if config.spill_dirs.is_empty() {
        DiskManagerMode::OsTmpDirectory
    } else {
        DiskManagerMode::Directories(config.spill_dirs.clone())
    };
    let mut disk = DiskManagerBuilder::default().with_mode(mode);
    if config.spill_limit > 0 {
        disk = disk.with_max_temp_directory_size(config.spill_limit);
    }
    RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(pool))
        .with_disk_manager_builder(disk)
        .build_arc()
        .map_err(|error| {
            QueryError::new(
                ErrorCode::InvalidRequest,
                format!("invalid query resource configuration: {error}"),
            )
        })
}

/// One query's view of the node's memory pool.
///
/// Every reservation is made in the node's pool, so the node's limit, and
/// its fairness between operators that spill, hold across queries. The
/// query's own reservations are also capped at its limit, when it has one,
/// and their peak is recorded for the query's statistics. Operators that
/// can spill do so at either limit; others fail the query with
/// `resources_exhausted`.
#[derive(Debug)]
pub struct QueryMemoryPool {
    node: Arc<dyn MemoryPool>,
    limit: Option<usize>,
    reserved: AtomicUsize,
    peak: AtomicUsize,
}

impl QueryMemoryPool {
    pub fn new(node: Arc<dyn MemoryPool>, limit: Option<usize>) -> Self {
        Self {
            node,
            limit,
            reserved: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }
    }

    /// The most the query's operators held at once.
    pub fn peak(&self) -> usize {
        self.peak.load(Ordering::Relaxed)
    }

    /// The query's own limit, if it has one.
    pub fn limit(&self) -> Option<usize> {
        self.limit
    }

    fn release(&self, bytes: usize) {
        let mut current = self.reserved.load(Ordering::Acquire);
        loop {
            match self.reserved.compare_exchange_weak(
                current,
                current.saturating_sub(bytes),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }
}

impl std::fmt::Display for QueryMemoryPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "query memory: {} bytes reserved, peak {}",
            self.reserved.load(Ordering::Relaxed),
            self.peak()
        )?;
        if let Some(limit) = self.limit {
            write!(f, ", limit {limit}")?;
        }
        write!(f, "; node: {}", self.node)
    }
}

impl MemoryPool for QueryMemoryPool {
    fn name(&self) -> &str {
        "query"
    }

    fn register(&self, consumer: &MemoryConsumer) {
        self.node.register(consumer);
    }

    fn unregister(&self, consumer: &MemoryConsumer) {
        self.node.unregister(consumer);
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.node.grow(reservation, additional);
        let reserved = self.reserved.fetch_add(additional, Ordering::AcqRel) + additional;
        self.peak.fetch_max(reserved, Ordering::Relaxed);
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.node.shrink(reservation, shrink);
        self.release(shrink);
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> DfResult<()> {
        let reserved = match self.limit {
            Some(limit) => {
                let mut current = self.reserved.load(Ordering::Acquire);
                loop {
                    let next = current.saturating_add(additional);
                    if next > limit {
                        return Err(DataFusionError::ResourcesExhausted(format!(
                            "cannot reserve {additional} more bytes for {}: the query \
                             holds {current} bytes and its memory limit is {limit} \
                             (SQL_QUERY_MEMORY_LIMIT_BYTES)",
                            reservation.consumer().name()
                        )));
                    }
                    match self.reserved.compare_exchange_weak(
                        current,
                        next,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break,
                        Err(actual) => current = actual,
                    }
                }
                if let Err(error) = self.node.try_grow(reservation, additional) {
                    self.release(additional);
                    return Err(error);
                }
                current + additional
            }
            None => {
                self.node.try_grow(reservation, additional)?;
                self.reserved.fetch_add(additional, Ordering::AcqRel) + additional
            }
        };
        self.peak.fetch_max(reserved, Ordering::Relaxed);
        Ok(())
    }

    fn reserved(&self) -> usize {
        self.reserved.load(Ordering::Relaxed)
    }

    fn memory_limit(&self) -> MemoryLimit {
        match (self.limit, self.node.memory_limit()) {
            (Some(limit), MemoryLimit::Finite(node)) => MemoryLimit::Finite(limit.min(node)),
            (Some(limit), _) => MemoryLimit::Finite(limit),
            (None, node) => node,
        }
    }
}

/// A query's runtime: the node's, with the query's view of its memory pool.
pub fn query_runtime_env(
    node: &RuntimeEnv,
    memory: Arc<QueryMemoryPool>,
) -> Result<Arc<RuntimeEnv>, QueryError> {
    RuntimeEnvBuilder::from_runtime_env(node)
        .with_memory_pool(memory)
        .build_arc()
        .map_err(|error| QueryError::new(ErrorCode::Internal, error.to_string()))
}

#[cfg(test)]
mod tests {
    use datafusion::execution::memory_pool::GreedyMemoryPool;

    use super::*;

    #[test]
    fn query_pools_cap_queries_and_record_their_peak() {
        let node: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1000));
        let capped = Arc::new(QueryMemoryPool::new(Arc::clone(&node), Some(600)));
        let free = Arc::new(QueryMemoryPool::new(Arc::clone(&node), None));
        let capped_pool: Arc<dyn MemoryPool> = capped.clone();
        let free_pool: Arc<dyn MemoryPool> = free.clone();
        let a = MemoryConsumer::new("a").register(&capped_pool);
        let b = MemoryConsumer::new("b").register(&free_pool);
        a.try_grow(500).unwrap();
        // The query's own limit.
        let error = a.try_grow(200).unwrap_err().to_string();
        assert!(error.contains("SQL_QUERY_MEMORY_LIMIT_BYTES"), "{error}");
        assert_eq!(capped.reserved(), 500);
        // The node's limit holds across queries.
        assert!(b.try_grow(600).is_err());
        assert_eq!(free.reserved(), 0);
        b.try_grow(500).unwrap();
        assert_eq!(node.reserved(), 1000);
        a.shrink(300);
        b.try_grow(300).unwrap();
        drop(a);
        assert_eq!(capped.reserved(), 0);
        assert_eq!(capped.peak(), 500);
        assert_eq!(free.peak(), 800);
        assert_eq!(node.reserved(), 800);
        assert!(matches!(capped.memory_limit(), MemoryLimit::Finite(600)));
        assert!(matches!(free.memory_limit(), MemoryLimit::Finite(1000)));
    }

    #[test]
    fn budgets_come_from_the_effective_limit() {
        let total = effective_memory_bytes().expect("Linux exposes memory");
        assert!(total > 0);
        let limit = default_memory_limit() as u64;
        assert!(limit >= 256 * 1024 * 1024);
        assert!(limit <= total.max(256 * 1024 * 1024));

        let runtime = runtime_env(&ResourceConfig {
            memory_limit: 64 * 1024 * 1024,
            spill_dirs: Vec::new(),
            spill_limit: 0,
        })
        .unwrap();
        assert!(matches!(
            runtime.memory_pool.memory_limit(),
            datafusion::execution::memory_pool::MemoryLimit::Finite(limit) if limit == 64 * 1024 * 1024
        ));
        assert!(!runtime.disk_manager.tmp_files_enabled());
        assert!(runtime_env(&ResourceConfig {
            memory_limit: 0,
            ..Default::default()
        })
        .is_err());
    }
}
