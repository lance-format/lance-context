//! Node resource budgets for query execution.
//!
//! Every query on a node shares one DataFusion memory pool and one spill
//! budget, so concurrent queries cannot together exceed the node's query
//! memory. The pool covers memory DataFusion operators account for (hash
//! tables, sort buffers, aggregation state); Lance scanner, cache and network
//! buffers are bounded separately (scan concurrency, the shared Lance session
//! cache, and the result and exchange buffers).

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;

use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion::execution::memory_pool::{FairSpillPool, TrackConsumersPool};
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

#[cfg(test)]
mod tests {
    use super::*;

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
