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
//!
//! A server spills into [`SpillDirectories`] of its own, which it holds
//! locked while it runs, so the files a killed server left are removed when
//! a server next sweeps the spill roots.
//!
//! A pool member reports the CPUs it can use and the host and CPU pool it
//! shares them through ([`CpuShare`]), so that routing prices members that
//! share CPUs as the CPUs they have.

mod cpus;
mod limits;
mod native;
mod observed;
mod registry;
mod spill_dirs;

pub use cpus::{CpuGroup, CpuShare};
pub use limits::{default_memory_limit, effective_memory_bytes, DEFAULT_MEMORY_FRACTION};
pub use native::{
    default_native_memory_limit, default_scan_io_buffer_bytes, native_reserved_bytes,
    LanceNativeMemoryPool,
};
pub(crate) use registry::QueryMemoryRegistry;
pub use spill_dirs::{
    SpillDirectories, SpillSweep, SpillSweeper, SPILL_DIR_PREFIX, SPILL_SWEEP_INTERVAL,
};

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

/// The DataFusion runtime shared by every query on the node, spilling into
/// the configured roots (or a directory DataFusion creates in the OS
/// temporary directory).
pub fn runtime_env(config: &ResourceConfig) -> Result<Arc<RuntimeEnv>, QueryError> {
    runtime_env_with_spill(config, None)
}

/// [`runtime_env`], spilling into `spill`'s directories instead of the
/// configured roots when it is given. `spill` keeps its directories locked
/// while the runtime's disk manager lives.
pub fn runtime_env_with_spill(
    config: &ResourceConfig,
    spill: Option<&SpillDirectories>,
) -> Result<Arc<RuntimeEnv>, QueryError> {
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
    } else if let Some(spill) = spill {
        DiskManagerMode::Directories(spill.paths())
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
        .with_memory_pool(observed::observe(
            Arc::new(pool),
            observed::PoolKind::Operator,
            config.memory_limit,
        ))
        .with_disk_manager_builder(disk)
        .build_arc()
        .map_err(|error| {
            QueryError::new(
                ErrorCode::InvalidRequest,
                format!("invalid query resource configuration: {error}"),
            )
        })
        .inspect(|runtime| {
            if let Some(spill) = spill {
                spill.track(&runtime.disk_manager);
            }
        })
}

/// Operators that can spill leave `1 / SPILL_HEADROOM_DIVISOR` of a memory
/// limit to reservations that cannot (see [`QueryMemoryPool`]).
pub(crate) const SPILL_HEADROOM_DIVISOR: usize = 8;

/// One query's view of the node's memory pool.
///
/// Every reservation is made in the node's pool, so the node's limit, and
/// its fairness between operators that spill, hold across queries. The
/// query's own reservations are also capped at its limit, when it has one,
/// and their peak is recorded for the query's statistics. Operators that
/// can spill do so at either limit; others fail the query with
/// `resources_exhausted`.
///
/// On a node that can spill ([`QueryMemoryPool::for_runtime`]), an operator
/// that can spill and already holds memory spills before it takes the last
/// eighth of the query's limit or of the node's pool. That eighth is left to
/// reservations that cannot spill, such as a sort's merge before it spills,
/// network receive buffers and hash join build sides. Without it, a sort can
/// hold the whole limit when one of them asks for more, and the query fails
/// although the sort could have spilled. An operator that holds nothing has
/// nothing to spill, so it still takes whatever fits.
///
/// The node's eighth binds the operators of queries that hold more than an
/// eighth of the node, so the queries holding the most give way to others.
/// A query holding less would free little by spilling, and refusing it can
/// fail it: DataFusion's aggregation spills by releasing its state and then
/// reserving memory to sort that state, a reservation the eighth would
/// refuse as well while other queries hold the node past seven eighths.
///
/// A nested-loop join's build side never spills either: its refusal reaches
/// the join as an error DataFusion does not fall back on (see
/// [`builds_nested_loop_join`]).
#[derive(Debug)]
pub struct QueryMemoryPool {
    node: Arc<dyn MemoryPool>,
    limit: Option<usize>,
    /// Whether operators that can spill leave the headroom.
    spill_headroom: bool,
    reserved: AtomicUsize,
    peak: AtomicUsize,
}

impl QueryMemoryPool {
    /// A view of `node` without the spill headroom, for pools whose
    /// operators never spill; queries use [`QueryMemoryPool::for_runtime`].
    pub fn new(node: Arc<dyn MemoryPool>, limit: Option<usize>) -> Self {
        Self {
            node,
            limit,
            spill_headroom: false,
            reserved: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }
    }

    /// A query's view of `runtime`'s pool. Operators that can spill leave
    /// the headroom when `runtime` can write spill files; without them, such
    /// an operator fails where it would spill, so it may use the whole limit.
    pub fn for_runtime(runtime: &RuntimeEnv, limit: Option<usize>) -> Self {
        Self {
            spill_headroom: runtime.disk_manager.tmp_files_enabled(),
            ..Self::new(Arc::clone(&runtime.memory_pool), limit)
        }
    }

    /// The node's pool this view draws from.
    pub fn node(&self) -> &Arc<dyn MemoryPool> {
        &self.node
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

    /// Refuse a reservation of an operator that can spill when it would
    /// leave the node's pool less than the headroom and the query already
    /// holds more than the headroom. Other queries can reserve between this
    /// check and the node's admission, which still enforces the pool's
    /// limit, so across queries the headroom is approximate.
    fn check_node_headroom(
        &self,
        reservation: &MemoryReservation,
        additional: usize,
    ) -> DfResult<()> {
        let MemoryLimit::Finite(limit) = self.node.memory_limit() else {
            return Ok(());
        };
        let headroom = limit / SPILL_HEADROOM_DIVISOR;
        let held = self.reserved.load(Ordering::Acquire);
        if held <= headroom {
            return Ok(());
        }
        let reserved = self.node.reserved();
        if reserved.saturating_add(additional) > limit - headroom {
            return Err(DataFusionError::ResourcesExhausted(format!(
                "cannot reserve {additional} more bytes for {}: its query holds \
                 {held} bytes and the node's pool {reserved}, and an operator \
                 that can spill leaves the last {headroom} bytes of its \
                 {limit}-byte limit to reservations that cannot once its query \
                 holds more than that (SQL_MEMORY_LIMIT_BYTES)",
                reservation.consumer().name()
            )));
        }
        Ok(())
    }

    /// Reserve `additional` bytes for `reservation` in the node's pool, within
    /// the query's limit and, for operators that can spill, its headroom.
    fn reserve(&self, reservation: &MemoryReservation, additional: usize) -> DfResult<()> {
        // Only an operator with something to spill leaves the headroom.
        let leaves_headroom =
            self.spill_headroom && reservation.consumer().can_spill() && reservation.size() > 0;
        if leaves_headroom {
            self.check_node_headroom(reservation, additional)?;
        }
        let reserved = match self.limit {
            Some(limit) => {
                let headroom = if leaves_headroom {
                    limit / SPILL_HEADROOM_DIVISOR
                } else {
                    0
                };
                let mut current = self.reserved.load(Ordering::Acquire);
                loop {
                    let next = current.saturating_add(additional);
                    if next > limit - headroom {
                        return Err(query_limit_refusal(
                            reservation,
                            additional,
                            current,
                            limit,
                            headroom,
                        ));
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
}

/// The query cap's refusal of `additional` bytes for `reservation` while the
/// query holds `current`, `headroom` bytes of `limit` being left to
/// reservations that cannot spill.
fn query_limit_refusal(
    reservation: &MemoryReservation,
    additional: usize,
    current: usize,
    limit: usize,
    headroom: usize,
) -> DataFusionError {
    let consumer = reservation.consumer().name();
    DataFusionError::ResourcesExhausted(if headroom == 0 {
        format!(
            "cannot reserve {additional} more bytes for {consumer}: the query \
             holds {current} bytes and its memory limit is {limit} \
             (SQL_QUERY_MEMORY_LIMIT_BYTES)"
        )
    } else {
        format!(
            "cannot reserve {additional} more bytes for {consumer}: the query \
             holds {current} bytes, and an operator that can spill leaves the \
             last {headroom} bytes of its memory limit {limit} to reservations \
             that cannot (SQL_QUERY_MEMORY_LIMIT_BYTES)"
        )
    })
}

/// Whether `reservation` holds the build side of a nested-loop join, as
/// DataFusion 54 names it: `NestedLoopJoinLoad[<output partition>]`.
///
/// When that reservation is refused, DataFusion 54 falls back to loading the
/// build side in chunks and reading the probe side again for each chunk.
/// Each output partition then decides alone which build rows matched, so a
/// join that emits build rows (LEFT, LEFT SEMI, LEFT ANTI and LEFT MARK) over
/// several probe partitions returns some of them once per partition, and the
/// first batch of every partition's chunk is taken beyond the query's limit.
/// The engine keeps a build side in memory or fails the query with
/// `resources_exhausted`, as for hash joins.
fn builds_nested_loop_join(reservation: &MemoryReservation) -> bool {
    reservation
        .consumer()
        .name()
        .strip_prefix("NestedLoopJoinLoad[")
        .and_then(|rest| rest.strip_suffix(']'))
        .is_some_and(|partition| partition.parse::<usize>().is_ok())
}

/// `error`, a refusal DataFusion falls back on (its root is
/// `ResourcesExhausted`), as the query's `resources_exhausted` failure,
/// which DataFusion does not fall back on.
fn final_refusal(error: DataFusionError) -> DataFusionError {
    if !matches!(error.find_root(), DataFusionError::ResourcesExhausted(_)) {
        return error;
    }
    QueryError::new(
        ErrorCode::ResourcesExhausted,
        format!("{error}; a nested-loop join's build side must fit in memory"),
    )
    .into_datafusion()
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
        self.reserve(reservation, additional).map_err(|error| {
            if builds_nested_loop_join(reservation) {
                final_refusal(error)
            } else {
                error
            }
        })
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
    fn refusals_of_nested_loop_join_build_sides_are_final() {
        let refused_by_datafusion = |error: &DataFusionError| {
            matches!(error.find_root(), DataFusionError::ResourcesExhausted(_))
        };
        let node: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1000));
        let capped: Arc<dyn MemoryPool> =
            Arc::new(QueryMemoryPool::new(Arc::clone(&node), Some(600)));
        let free: Arc<dyn MemoryPool> = Arc::new(QueryMemoryPool::new(Arc::clone(&node), None));
        // DataFusion's nested-loop join falls back to a chunked build side on
        // a refusal whose root is `ResourcesExhausted`. Refusals of its build
        // side are the query's `resources_exhausted` failure instead, whether
        // the query's limit or the node's pool refuses.
        for (pool, bytes, setting) in [
            (&capped, 700, "SQL_QUERY_MEMORY_LIMIT_BYTES"),
            (&free, 2000, "Failed to allocate"),
        ] {
            let build = MemoryConsumer::new("NestedLoopJoinLoad[3]").register(pool);
            let error = build.try_grow(bytes).unwrap_err();
            assert!(!refused_by_datafusion(&error), "{error}");
            let failure = QueryError::from_datafusion(&error);
            assert_eq!(failure.code, ErrorCode::ResourcesExhausted, "{failure:?}");
            assert!(failure.message.contains(setting), "{failure:?}");
            assert!(
                failure
                    .message
                    .contains("a nested-loop join's build side must fit in memory"),
                "{failure:?}"
            );
            assert_eq!(build.size(), 0);
        }
        assert_eq!(node.reserved(), 0);
        // Other reservations keep DataFusion's refusal, its fallback's own
        // included.
        for name in [
            "NestedLoopJoinLoad[fallback]",
            "NestedLoopJoinLoad[]",
            "HashJoinInput[0]",
            "CrossJoinExec",
        ] {
            let other = MemoryConsumer::new(name).register(&capped);
            let error = other.try_grow(700).unwrap_err();
            assert!(refused_by_datafusion(&error), "{name}: {error}");
        }
        // A build side that fits is reserved as any other.
        let build = MemoryConsumer::new("NestedLoopJoinLoad[0]").register(&capped);
        build.try_grow(600).unwrap();
        assert_eq!(node.reserved(), 600);
    }

    fn node_runtime(memory_limit: usize, spill_limit: u64) -> Arc<RuntimeEnv> {
        runtime_env(&ResourceConfig {
            memory_limit,
            spill_dirs: Vec::new(),
            spill_limit,
        })
        .unwrap()
    }

    /// A consumer that can spill, like a sort's buffered batches.
    fn spilling(name: &str, pool: &Arc<dyn MemoryPool>) -> MemoryReservation {
        MemoryConsumer::new(name)
            .with_can_spill(true)
            .register(pool)
    }

    /// Grow `sort` 100 bytes at a time until it is refused, as a sorter
    /// buffers batches until it must spill; returns the refusal.
    fn fill(sort: &MemoryReservation) -> String {
        loop {
            if let Err(error) = sort.try_grow(100) {
                return error.to_string();
            }
        }
    }

    #[test]
    fn operators_that_spill_leave_an_eighth_of_the_query_limit() {
        // The node's pool is larger, so only the query's limit binds.
        let runtime = node_runtime(10_000, 1 << 20);
        let query = Arc::new(QueryMemoryPool::for_runtime(&runtime, Some(800)));
        let pool: Arc<dyn MemoryPool> = query.clone();
        let sort = spilling("ExternalSorter[0]", &pool);
        let network = MemoryConsumer::new("WorkerConnection").register(&pool);
        let refusal = fill(&sort);
        // A network buffer of the same query, which cannot spill, still
        // fits, up to the limit: the sort spills before the last 100 bytes.
        network.try_grow(100).unwrap();
        let error = network.try_grow(1).unwrap_err().to_string();
        assert!(error.contains("its memory limit is 800"), "{error}");
        assert_eq!(sort.size(), 700);
        assert!(
            refusal.contains("leaves the last 100 bytes of its memory limit 800"),
            "{refusal}"
        );
        assert!(
            refusal.contains("SQL_QUERY_MEMORY_LIMIT_BYTES"),
            "{refusal}"
        );
        // Having spilled, the sort holds nothing and takes whatever fits,
        // the headroom included, so it can make progress.
        sort.free();
        assert!(sort.try_grow(701).is_err());
        sort.try_grow(700).unwrap();
        assert_eq!(query.reserved(), 800);
        assert_eq!(query.peak(), 800);
    }

    #[test]
    fn operators_that_spill_leave_an_eighth_of_the_node_pool() {
        // Without query limits, two queries share the node's pool.
        let runtime = node_runtime(800, 1 << 20);
        let a: Arc<dyn MemoryPool> = Arc::new(QueryMemoryPool::for_runtime(&runtime, None));
        let b: Arc<dyn MemoryPool> = Arc::new(QueryMemoryPool::for_runtime(&runtime, None));
        let sort = spilling("ExternalSorter[0]", &a);
        let refusal = fill(&sort);
        // The other query's reservation that cannot spill takes the rest.
        let build = MemoryConsumer::new("HashJoinInput").register(&b);
        build.try_grow(100).unwrap();
        assert!(build.try_grow(1).is_err());
        assert_eq!(sort.size(), 700);
        assert!(
            refusal.contains("leaves the last 100 bytes of its 800-byte limit"),
            "{refusal}"
        );
        assert!(refusal.contains("SQL_MEMORY_LIMIT_BYTES"), "{refusal}");
        assert_eq!(runtime.memory_pool.reserved(), 800);
    }

    #[test]
    fn the_node_headroom_binds_queries_that_hold_more_than_it() {
        // One query holds most of the node's pool.
        let runtime = node_runtime(800, 1 << 20);
        let heavy: Arc<dyn MemoryPool> = Arc::new(QueryMemoryPool::for_runtime(&runtime, None));
        let sort = spilling("ExternalSorter[0]", &heavy);
        sort.try_grow(650).unwrap();
        // Another query's aggregation holds less than the headroom, so it
        // may take part of it.
        let light = Arc::new(QueryMemoryPool::for_runtime(&runtime, None));
        let light_pool: Arc<dyn MemoryPool> = light.clone();
        let aggregate = spilling("GroupedHashAggregateStream[0] ()", &light_pool);
        aggregate.try_grow(40).unwrap();
        aggregate.try_grow(40).unwrap();
        // So it can spill: it releases its state, then reserves memory to
        // sort that state.
        aggregate.shrink(70);
        aggregate.try_grow(80).unwrap();
        aggregate.try_grow(30).unwrap();
        // Holding more than the headroom, the query leaves it too.
        let refusal = aggregate.try_grow(10).unwrap_err().to_string();
        assert!(
            refusal.contains("its query holds 120 bytes and the node's pool 770"),
            "{refusal}"
        );
        assert!(
            refusal.contains("leaves the last 100 bytes of its 800-byte limit"),
            "{refusal}"
        );
        assert!(refusal.contains("SQL_MEMORY_LIMIT_BYTES"), "{refusal}");
        let refusal = sort.try_grow(10).unwrap_err().to_string();
        assert!(refusal.contains("its query holds 650 bytes"), "{refusal}");
        // The rest stays for reservations that cannot spill.
        let build = MemoryConsumer::new("HashJoinInput").register(&heavy);
        build.try_grow(30).unwrap();
        assert!(build.try_grow(1).is_err());
        assert_eq!(light.reserved(), 120);
        assert_eq!(runtime.memory_pool.reserved(), 800);
    }

    #[test]
    fn without_spill_files_operators_that_spill_may_use_the_whole_limit() {
        // Such an operator fails where it would spill, so a headroom would
        // only make it fail sooner.
        let runtime = node_runtime(10_000, 0);
        let pools = [
            QueryMemoryPool::for_runtime(&runtime, Some(800)),
            // A pool made with `new` never keeps the headroom.
            QueryMemoryPool::new(Arc::clone(&runtime.memory_pool), Some(800)),
        ];
        for query in pools {
            let pool: Arc<dyn MemoryPool> = Arc::new(query);
            let sort = spilling("ExternalSorter[0]", &pool);
            sort.try_grow(400).unwrap();
            sort.try_grow(400).unwrap();
            assert!(sort.try_grow(1).is_err());
        }
    }

    #[test]
    fn budgets_come_from_the_effective_limit() {
        let total = effective_memory_bytes().expect("Linux exposes memory");
        assert!(total > 0);
        let limit = default_memory_limit() as u64;
        assert!(limit > 0);
        assert!(limit <= total / 4);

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
