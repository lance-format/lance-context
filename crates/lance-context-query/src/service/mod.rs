//! The in-process query service shared by every transport.
//!
//! `QueryService` owns prepare, execute, status, cancellation and the result
//! stream of every query a node owns. Transports such as the REST adapter in
//! [`crate::http`] call it in-process.
//!
//! Lifecycle: `submit` validates, binds and plans the query on the calling
//! request (planning errors are returned directly and create no handle), picks
//! the execution backend, and starts execution in the background on the query
//! runtime. Batches flow through a bounded channel, so a query whose results
//! are not being read pauses instead of buffering. A query ends when it fails,
//! is cancelled, passes its deadline, or its results are delivered; its handle
//! is then reclaimed into a bounded record of finished queries.
//!
//! Resource bounds: open handles (`max_open_queries`), admitted executions
//! (`max_running_queries` running plus `max_queued_queries` waiting, run in
//! the order and classes of [`admission`], within the node's memory pool),
//! concurrent planning, per-query deadlines (`max_timeout`), an idle timeout
//! for results nobody fetches, and the batches buffered per query.
//!
//! A node stops in two steps ([`NodeState`]): `drain` takes no new queries but
//! lets the open ones, and the tasks its worker runs for other members,
//! finish until a deadline; `shutdown` cancels whatever is still open.
//!
//! Replayable results ([`spool`]): a query submitted as replayable writes its
//! complete result to the node's result spool instead of a channel to one
//! reader. It settles, releasing its open slot, once the result is committed;
//! requests then read the result, from any row and any number of times, until
//! it expires or is deleted. Results do not outlive the process.

pub mod admission;
pub mod build;
mod explain;
pub mod handle;
pub mod id;
pub mod order;
pub mod parallelism;
mod pipeline;
mod race;
pub mod routing;
pub mod runtime;
mod scales;
mod spool;
mod stream_samples;
pub mod streaming;
pub mod topology;

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant, SystemTime};

use arrow_array::RecordBatch;
use datafusion::execution::memory_pool::MemoryLimit;
use datafusion::physical_plan::ExecutionPlan;
use futures::StreamExt;
use tokio::sync::{mpsc, OwnedSemaphorePermit, Semaphore};

pub use admission::{Admission, AdmissionConfig, Admitted, Demand, QueryClass};
pub use build::{BuildFinalization, BuildVariant, JoinInfo};
pub use handle::{
    AdaptiveJoinStats, AdaptiveSplitStats, AdaptiveStats, BindingInfo, BuildStats,
    CachedStageStats, DeliveryState, ErrorInfo, ExchangeStats, KeptRangeWindowStats, OwnerInfo,
    QueryInfo, QueryState, QueryStats, RangeStageStats, ResultFormat, ResultStream,
    ReusedStageStats, StageStats, StreamEvent,
};
pub use id::{new_instance_id, validate_node_id, QueryId};
pub use order::{JoinOrderFinalization, JoinRegionInfo, OrderVariant};
pub use parallelism::PartitionFinalization;
pub use race::{RaceConfig, RaceInfo, RaceMode, RaceState};
pub use routing::{
    route, Backend, Candidate, Capacity, DistributionInfo, ExecutionBackend, ExecutionMode,
    OutputLimits, PlannedExecution, ReferenceBudget, RoutingDecision, RoutingEstimate,
    RoutingPolicy, SingleBackend, StageInfo, UncertaintyPolicy,
};
pub use runtime::{AbortOnDrop, QueryRuntime};
pub use scales::ScalesBackend;
pub use spool::{ReplayInfo, ResultSpoolConfig, ResultSpoolStatus};
pub use streaming::{Compression, StreamingBackend, StreamingConfig};
pub use topology::{AdmittedTopology, Finalization, StageCap, Topology};

use crate::codec::LanceQueryCodec;
use crate::cost::{CpuSpread, ScanSizing, StageShape};
use crate::engine::{PreparedQuery, QueryEngine, QueryRequest};
use crate::error::{ErrorCode, QueryError};
use crate::history::{History, HistoryConfig, HistoryPage, HistoryRecord, Outcome, SeriesBlock};
use crate::pool::{MemberStatus, NodePool};
use crate::scales::{
    RemoveEntries, RetentionSweep, ScalesConfig, ScalesRuntime, StageCache, StageCacheStatus,
};
use crate::sql::StatementKind;
use crate::telemetry;
use crate::worker::{NodeWorker, WorkerConfig, WorkerStats};
use handle::{QueryHandle, QueryMeta, ResultReader};
use spool::{ResultSpools, SpoolWriter};
use streaming::PoolContext;
use tokio_util::sync::CancellationToken;
use url::Url;

pub(crate) use handle::BoundedRead;

/// Node-level service limits and timeouts.
#[derive(Debug, Clone)]
pub struct ServiceConfig {
    /// This node's name in query ids; the pool's membership maps it to an
    /// address.
    pub node_id: String,
    /// Queries executing at once.
    pub max_running_queries: usize,
    /// Admitted queries waiting for an execution slot; more are rejected.
    pub max_queued_queries: usize,
    /// Queries holding transient state (queued, running, or with results not
    /// yet delivered); more are rejected.
    pub max_open_queries: usize,
    /// Requests planning at once; others wait within their deadline.
    pub max_concurrent_planning: usize,
    /// Deadline of a request that does not set one.
    pub default_timeout: Duration,
    /// Largest deadline a request may set.
    pub max_timeout: Duration,
    /// A query whose results nobody reads or polls for this long is expired.
    pub result_idle_timeout: Duration,
    /// Batches buffered between execution and the results reader.
    pub result_buffer_batches: usize,
    /// Bounds of a JSON (non-streaming) result.
    pub json_max_rows: usize,
    pub json_max_bytes: usize,
    /// Rows per NDJSON `rows` record.
    pub ndjson_rows_per_record: usize,
    /// Finished queries whose final status is kept, and for how long.
    pub finished_capacity: usize,
    pub finished_ttl: Duration,
    /// How often deadlines and idle timeouts are enforced.
    pub maintenance_interval: Duration,
    /// How `auto` chooses a mode.
    pub routing: RoutingPolicy,
    /// Running slots heavy queries leave to interactive ones (see
    /// [`admission`]); at most `max_running_queries - 1` take effect.
    pub interactive_slots: usize,
    /// Queries estimated to run within this many seconds, in the mode they
    /// run in, are interactive.
    pub interactive_max_estimated_seconds: f64,
    /// Hold a query until the memory budget (seven eighths of the node's
    /// memory pool, [`admission::memory_budget`]) can take the state its
    /// estimate says cannot spill, next to the running queries' estimates.
    pub memory_admission: bool,
    /// Durable node-local diagnostics. Off by default; live handles and
    /// result delivery remain separate from this retained history.
    pub history: Option<HistoryConfig>,
    /// Where replayable results are kept, and their bounds. Off by default:
    /// requests for replayable results are refused.
    pub result_spool: Option<ResultSpoolConfig>,
    /// Whether `auto` races a query in a second mode (see [`race`]). Off by
    /// default.
    pub race: RaceConfig,
}

impl ServiceConfig {
    pub fn new(node_id: impl Into<String>) -> Self {
        let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
        let running = cpus.clamp(1, 8);
        Self {
            node_id: node_id.into(),
            max_running_queries: running,
            max_queued_queries: 64,
            max_open_queries: 256,
            max_concurrent_planning: cpus.clamp(1, 16),
            default_timeout: Duration::from_secs(300),
            max_timeout: Duration::from_secs(6 * 3600),
            result_idle_timeout: Duration::from_secs(300),
            result_buffer_batches: 4,
            json_max_rows: 100_000,
            json_max_bytes: 64 * 1024 * 1024,
            ndjson_rows_per_record: 4096,
            finished_capacity: 10_000,
            finished_ttl: Duration::from_secs(3600),
            maintenance_interval: Duration::from_millis(500),
            routing: RoutingPolicy::default(),
            interactive_slots: Self::default_interactive_slots(running),
            interactive_max_estimated_seconds: 10.0,
            memory_admission: true,
            history: None,
            result_spool: None,
            race: RaceConfig::default(),
        }
    }

    /// Slots left to interactive queries by default: a quarter of
    /// `max_running_queries`, one or two, and none with a single slot.
    pub fn default_interactive_slots(max_running_queries: usize) -> usize {
        (max_running_queries / 4)
            .clamp(1, 2)
            .min(max_running_queries.saturating_sub(1))
    }

    /// Check the settings; services also check them when they start.
    pub fn validate(&self) -> Result<(), QueryError> {
        validate_node_id(&self.node_id)?;
        if let Some(history) = &self.history {
            history.validate()?;
        }
        if let Some(spool) = &self.result_spool {
            spool.validate()?;
        }
        self.race.validate()?;
        let positive = [
            ("max_running_queries", self.max_running_queries),
            ("max_open_queries", self.max_open_queries),
            ("max_concurrent_planning", self.max_concurrent_planning),
            ("result_buffer_batches", self.result_buffer_batches),
            ("json_max_rows", self.json_max_rows),
            ("json_max_bytes", self.json_max_bytes),
            ("ndjson_rows_per_record", self.ndjson_rows_per_record),
            ("finished_capacity", self.finished_capacity),
        ];
        for (name, value) in positive {
            if value == 0 {
                return Err(QueryError::invalid_request(format!(
                    "{name} must be positive"
                )));
            }
        }
        if self.default_timeout.is_zero() || self.default_timeout > self.max_timeout {
            return Err(QueryError::invalid_request(
                "default_timeout must be positive and at most max_timeout",
            ));
        }
        if self.result_idle_timeout.is_zero() || self.maintenance_interval.is_zero() {
            return Err(QueryError::invalid_request(
                "result_idle_timeout and maintenance_interval must be positive",
            ));
        }
        if !(self.interactive_max_estimated_seconds.is_finite()
            && self.interactive_max_estimated_seconds >= 0.0)
        {
            return Err(QueryError::invalid_request(
                "interactive_max_estimated_seconds must be at least 0",
            ));
        }
        self.routing.validate()
    }
}

/// Makes a service a member of a query pool: it serves a worker endpoint for
/// every member's distributed tasks and can run its own queries in streaming
/// mode across the ready members, and in staged (`scales`) mode when the
/// pool shares an intermediate storage.
pub struct PoolSetup {
    pub pool: Arc<NodePool>,
    pub worker: WorkerConfig,
    pub streaming: StreamingConfig,
    /// Staged execution; every member must configure the same intermediate
    /// storage. `None`: this node neither runs staged queries nor their
    /// tasks.
    pub scales: Option<ScalesConfig>,
    /// The bound listener of this node's worker endpoint (the address of its
    /// pool member entry).
    pub listener: std::net::TcpListener,
}

/// Where a query's owner is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Owner {
    /// This node.
    Local,
    /// Another pool member, reachable at its HTTP API.
    Remote { node: String, http_url: Url },
}

struct Distribution {
    pool: Arc<NodePool>,
    worker: NodeWorker,
    /// How this pool's distributed plans are shaped and buffered, for
    /// their estimates.
    shape: StageShape,
    streaming: Arc<dyn ExecutionBackend>,
    scales: Option<Staged>,
    stop_worker: CancellationToken,
    registration_stopped: CancellationToken,
    _tasks: Vec<AbortOnDrop<()>>,
    _control_runtime: Arc<QueryRuntime>,
}

/// Staged execution on a pool member.
struct Staged {
    backend: Arc<dyn ExecutionBackend>,
    runtime: Arc<ScalesRuntime>,
    config: ScalesConfig,
    /// The stage cache, when enabled.
    cache: Option<Arc<StageCache>>,
}

/// A query to submit.
#[derive(Debug, Clone, Default)]
pub struct SubmitRequest {
    pub query: QueryRequest,
    pub execution: ExecutionMode,
    /// End-to-end deadline from submission, across planning, queueing,
    /// execution and result delivery; the node default when `None`.
    pub timeout: Option<Duration>,
    /// Preferred result format.
    pub format: ResultFormat,
    /// Keep the complete result in the node's result spool, where requests
    /// read it from any row, any number of times, until it expires; otherwise
    /// it is delivered once. Needs [`ServiceConfig::result_spool`].
    pub replayable: bool,
    /// Sample the query's operators while it executes, into its history
    /// record (see [`crate::history::SeriesBlock`]). Needs history samples
    /// ([`crate::history::HistoryConfig::samples`]).
    pub history_samples: bool,
}

struct Finished {
    info: QueryInfo,
    at: Instant,
}

struct Registry {
    live: HashMap<String, Arc<QueryHandle>>,
    finished: lru::LruCache<String, Finished>,
}

struct Inner {
    engine: QueryEngine,
    config: ServiceConfig,
    instance: String,
    history: Option<History>,
    /// Replayable results, when configured.
    spools: Option<Arc<ResultSpools>>,
    single: Arc<dyn ExecutionBackend>,
    distribution: Option<Distribution>,
    registry: Mutex<Registry>,
    open: Arc<Semaphore>,
    admission: Arc<Semaphore>,
    queue: Arc<Admission>,
    planning: Arc<Semaphore>,
    /// See [`QueryService::observe_races`].
    race_observer: Mutex<Option<race::Observer>>,
    /// [`NodeState`] as `READY`, `DRAINING` or `STOPPED`; it only advances.
    state: AtomicU8,
    // Last, so queries are dropped before their runtime shuts down.
    runtime: QueryRuntime,
}

/// The query service. Cheap to clone.
#[derive(Clone)]
pub struct QueryService {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for QueryService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueryService")
            .field("node_id", &self.inner.config.node_id)
            .field("instance", &self.inner.instance)
            .finish_non_exhaustive()
    }
}

enum Found {
    Live(Arc<QueryHandle>),
    Finished(Box<QueryInfo>),
}

impl QueryService {
    /// Create the service. Must be called within a Tokio runtime when
    /// `runtime` is [`QueryRuntime::current`].
    pub fn new(
        engine: QueryEngine,
        runtime: QueryRuntime,
        config: ServiceConfig,
    ) -> Result<Self, QueryError> {
        Self::build(engine, runtime, config, None)
    }

    /// Create the service as a member of a query pool. A separate control
    /// runtime serves transport, heartbeats, registration and pipeline leases;
    /// task planning and execution stay on the supplied query runtime.
    pub fn with_pool(
        engine: QueryEngine,
        runtime: QueryRuntime,
        config: ServiceConfig,
        setup: PoolSetup,
    ) -> Result<Self, QueryError> {
        Self::build(engine, runtime, config, Some(setup))
    }

    fn build(
        engine: QueryEngine,
        runtime: QueryRuntime,
        config: ServiceConfig,
        setup: Option<PoolSetup>,
    ) -> Result<Self, QueryError> {
        config.validate()?;
        let history = config
            .history
            .clone()
            .map(|history| History::open(history, &config.node_id, config.max_open_queries))
            .transpose()?;
        let instance = new_instance_id();
        let spools = config
            .result_spool
            .clone()
            .map(|spool| ResultSpools::open(spool, &config.node_id, &instance))
            .transpose()?;
        let distribution = match setup {
            None => None,
            Some(setup) => Some(start_distribution(
                &engine, &runtime, &config, &instance, setup,
            )?),
        };
        let finished = lru::LruCache::new(
            NonZeroUsize::new(config.finished_capacity).unwrap_or(NonZeroUsize::MIN),
        );
        let queue = Admission::new(AdmissionConfig {
            slots: config.max_running_queries,
            interactive_slots: config.interactive_slots,
            interactive_max_estimated_seconds: config.interactive_max_estimated_seconds,
            memory_bytes: match engine.runtime().memory_pool.memory_limit() {
                MemoryLimit::Finite(bytes) if config.memory_admission => {
                    Some(admission::memory_budget(bytes as u64))
                }
                _ => None,
            },
        });
        let inner = Arc::new(Inner {
            engine,
            instance,
            history,
            spools,
            single: Arc::new(SingleBackend),
            distribution,
            registry: Mutex::new(Registry {
                live: HashMap::new(),
                finished,
            }),
            open: Arc::new(Semaphore::new(config.max_open_queries)),
            admission: Arc::new(Semaphore::new(
                config.max_running_queries + config.max_queued_queries,
            )),
            queue,
            planning: Arc::new(Semaphore::new(config.max_concurrent_planning)),
            race_observer: Mutex::new(None),
            state: AtomicU8::new(READY),
            config,
            runtime,
        });
        inner.runtime.spawn(maintain(
            Arc::downgrade(&inner),
            inner.config.maintenance_interval,
        ));
        #[cfg(feature = "metrics")]
        inner.runtime.spawn(publish_caches(Arc::downgrade(&inner)));
        if let Some(staged) = inner.distribution.as_ref().and_then(|d| d.scales.as_ref()) {
            inner.runtime.spawn(sweep_intermediate(
                Arc::downgrade(&inner),
                Arc::clone(&staged.runtime),
                staged.config.clone(),
            ));
            if let Some(cache) = &staged.cache {
                inner
                    .runtime
                    .spawn(expire_stage_cache(Arc::downgrade(cache)));
            }
        }
        Ok(Self { inner })
    }

    pub fn config(&self) -> &ServiceConfig {
        &self.inner.config
    }

    pub fn engine(&self) -> &QueryEngine {
        &self.inner.engine
    }

    pub fn runtime(&self) -> &QueryRuntime {
        &self.inner.runtime
    }

    pub fn node_id(&self) -> &str {
        &self.inner.config.node_id
    }

    /// This process instance's id; it changes on every start.
    pub fn instance_id(&self) -> &str {
        &self.inner.instance
    }

    /// The query pool, when this node is a member of one.
    pub fn pool(&self) -> Option<&Arc<NodePool>> {
        self.inner.distribution.as_ref().map(|d| &d.pool)
    }

    /// Call `observer` with the plans each attempt of a racing query holds,
    /// the primary's first, when its alternative is about to start: the plan
    /// the attempt executes, and its prepared query's physical plan, which
    /// that one runs or distributes. A hook for tests, which check that the
    /// attempts share no operator.
    #[doc(hidden)]
    pub fn observe_races(
        &self,
        observer: impl Fn(&[&Arc<dyn ExecutionPlan>], &[&Arc<dyn ExecutionPlan>])
            + Send
            + Sync
            + 'static,
    ) {
        *self
            .inner
            .race_observer
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(observer));
    }

    /// Every pool member's last probe; empty without a pool.
    pub fn pool_status(&self) -> Vec<MemberStatus> {
        self.pool().map(|pool| pool.status()).unwrap_or_default()
    }

    fn stage_cache_handle(&self) -> Option<&Arc<StageCache>> {
        self.inner
            .distribution
            .as_ref()
            .and_then(|d| d.scales.as_ref())
            .and_then(|staged| staged.cache.as_ref())
    }

    /// The bounds and counters of this node's stage cache, when enabled.
    pub fn stage_cache(&self) -> Option<StageCacheStatus> {
        self.stage_cache_handle().map(|cache| cache.status())
    }

    /// Stop serving every published entry of this node's stage cache; each
    /// goes once no query reads it. Returns how many, or `None` without a
    /// stage cache.
    pub fn clear_stage_cache(&self) -> Option<usize> {
        self.stage_cache_handle().map(|cache| cache.clear())
    }

    /// Distributed tasks this node is running for any member's queries.
    pub fn running_tasks(&self) -> usize {
        self.inner
            .distribution
            .as_ref()
            .map_or(0, |d| d.worker.running_tasks())
    }

    /// Accepted pipeline slots that have not registered their tasks yet.
    pub fn reserved_tasks(&self) -> usize {
        self.worker_stats().map_or(0, |stats| stats.reserved_tasks)
    }

    /// Removals of the intermediate outputs of staged queries that ended on
    /// this node, still to finish.
    pub fn pending_removals(&self) -> usize {
        self.inner
            .distribution
            .as_ref()
            .and_then(|d| d.scales.as_ref())
            .map_or(0, |staged| staged.runtime.pending_removals())
    }

    /// This node's worker endpoint activity; `None` without a pool.
    pub fn worker_stats(&self) -> Option<WorkerStats> {
        self.inner.distribution.as_ref().map(|d| d.worker.stats())
    }

    /// Which node owns query `id`. Fails for malformed ids and for nodes that
    /// are not members of this node's pool.
    pub fn owner(&self, id: &str) -> Result<Owner, QueryError> {
        let id = QueryId::parse(id)?;
        if id.node() == self.inner.config.node_id {
            return Ok(Owner::Local);
        }
        match self.pool().and_then(|pool| pool.member(id.node())) {
            Some(member) => Ok(Owner::Remote {
                node: member.node_id.clone(),
                http_url: member.http_url.clone(),
            }),
            None => Err(QueryError::new(
                ErrorCode::OwnerUnreachable,
                format!(
                    "query {id} is owned by node {:?}, which is not a member of this node's \
                     ({:?}) query pool",
                    id.node(),
                    self.inner.config.node_id
                ),
            )),
        }
    }

    /// Validate, bind, plan and start a query.
    pub async fn submit(&self, request: SubmitRequest) -> Result<QueryInfo, QueryError> {
        let submitted = self.submit_query(request).await;
        if let Err(error) = &submitted {
            telemetry::rejected(error.code);
        }
        submitted
    }

    async fn submit_query(&self, request: SubmitRequest) -> Result<QueryInfo, QueryError> {
        let inner = &self.inner;
        inner.check_accepting()?;
        let config = &inner.config;
        let timeout = match request.timeout {
            None => config.default_timeout,
            Some(timeout) if timeout.is_zero() => {
                return Err(QueryError::invalid_request("timeout_ms must be positive"))
            }
            Some(timeout) if timeout > config.max_timeout => {
                return Err(QueryError::invalid_request(format!(
                    "timeout_ms {} exceeds this node's maximum of {} ms",
                    timeout.as_millis(),
                    config.max_timeout.as_millis()
                )))
            }
            Some(timeout) => timeout,
        };
        if request.replayable && inner.spools.is_none() {
            return Err(QueryError::invalid_request(
                "this node keeps no replayable results; its operator can enable them with \
                 SQL_RESULT_SPOOL_DIR",
            ));
        }
        if request.history_samples && inner.history.as_ref().and_then(History::samples).is_none() {
            return Err(crate::history::samples_off());
        }
        let submitted_at = SystemTime::now();
        let submitted = Instant::now();
        let deadline = tokio::time::Instant::from_std(submitted + timeout);
        let deadline_error = || {
            QueryError::new(
                ErrorCode::DeadlineExceeded,
                format!(
                    "the query did not complete within its {} ms deadline",
                    timeout.as_millis()
                ),
            )
        };

        let open = Arc::clone(&inner.open).try_acquire_owned().map_err(|_| {
            QueryError::new(
                ErrorCode::Overloaded,
                format!(
                    "this node holds its maximum of {} open queries; fetch or cancel results, \
                     or retry later",
                    config.max_open_queries
                ),
            )
        })?;
        let planning =
            tokio::time::timeout_at(deadline, Arc::clone(&inner.planning).acquire_owned())
                .await
                .map_err(|_| deadline_error())?
                .map_err(|_| shutting_down())?;
        let engine = inner.engine.clone();
        let query = request.query;
        let prepared = tokio::time::timeout_at(
            deadline,
            inner
                .runtime
                .spawn_scoped(async move { engine.prepare(&query).await }),
        )
        .await
        .map_err(|_| deadline_error())?
        .map_err(|error| {
            QueryError::new(ErrorCode::Internal, format!("planning failed: {error}"))
        })??;

        let runtime_env = inner.engine.runtime();
        // One view of the ready members, their task slots and their CPUs
        // for routing and the streaming topology.
        let ready = self
            .pool()
            .map(|pool| pool.ready_members())
            .unwrap_or_default();
        let cpus = if config.routing.shared_cpus {
            let shares: Vec<_> = ready.iter().map(|member| member.cpus).collect();
            CpuSpread::of(&shares)
        } else {
            None
        };
        let members: Vec<_> = ready
            .into_iter()
            .map(|member| (member.url, member.task_slots, member.available_slots))
            .collect();
        let capacity = Capacity {
            streaming: inner.distribution.is_some(),
            scales: inner
                .distribution
                .as_ref()
                .is_some_and(|d| d.scales.is_some()),
            ready_workers: members.len(),
            memory_pool_bytes: match runtime_env.memory_pool.memory_limit() {
                MemoryLimit::Finite(bytes) => Some(bytes as u64),
                MemoryLimit::Infinite | MemoryLimit::Unknown => None,
            },
            spill_bytes: Some(if runtime_env.disk_manager.tmp_files_enabled() {
                runtime_env
                    .disk_manager
                    .max_temp_directory_size()
                    .saturating_sub(runtime_env.disk_manager.used_disk_space())
            } else {
                0
            }),
            query_memory_bytes: prepared.memory().limit().map(|bytes| bytes as u64),
            native_memory_bytes: inner.engine.opener().native_memory_bytes(),
            stages: inner
                .distribution
                .as_ref()
                .map_or_else(StageShape::default, |distribution| distribution.shape),
            scales_output: inner
                .distribution
                .as_ref()
                .and_then(|distribution| distribution.scales.as_ref())
                .map(|staged| OutputLimits {
                    task_bytes: staged.config.shuffle.max_task_output_bytes,
                    query_bytes: staged.config.max_query_output_bytes,
                    task_attempts: staged.config.task_attempts,
                }),
            cpus: cpus.as_ref(),
        };
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        let mut routing = route(
            request.execution,
            &prepared,
            capacity,
            &config.routing,
            Some(remaining),
        )?;
        routing.topology = topology::finalize(
            &routing,
            &prepared,
            &capacity,
            &members,
            &config.routing,
            Some(remaining),
        );
        // Other orders of the query's joins, and other plans of its hash
        // joins, are made on the query runtime, as the query was, under the
        // same planning permit.
        let ordered = order::finalize(
            &routing,
            &prepared,
            &capacity,
            &members,
            &config.routing,
            Some(remaining),
            || {
                let listed = inner.runtime.spawn_scoped(prepared.join_regions());
                async move {
                    listed.await.map_err(|error| {
                        QueryError::new(ErrorCode::Internal, format!("planning failed: {error}"))
                    })?
                }
            },
            |orders, joins| {
                let planned = inner
                    .runtime
                    .spawn_scoped(prepared.reordered(orders, joins));
                async move {
                    planned.await.map_err(|error| {
                        QueryError::new(ErrorCode::Internal, format!("planning failed: {error}"))
                    })?
                }
            },
        )
        .await;
        let reordered = ordered.and_then(|(order, reordered)| {
            routing.join_order = Some(order);
            reordered
        });
        // The build step chooses for the order the query joins in.
        let base = reordered.as_ref().unwrap_or(&prepared);
        let priced = routing
            .join_order
            .as_ref()
            .and_then(JoinOrderFinalization::planned_with)
            .cloned();
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        let built = build::finalize(
            &routing,
            base,
            &capacity,
            &members,
            &config.routing,
            Some(remaining),
            priced.as_ref(),
            |joins| {
                let planned = inner.runtime.spawn_scoped(base.replanned_with(joins));
                async move {
                    planned.await.map_err(|error| {
                        QueryError::new(ErrorCode::Internal, format!("planning failed: {error}"))
                    })?
                }
            },
        )
        .await;
        let variant = built
            .and_then(|(build, variant)| {
                routing.build = Some(build);
                variant
            })
            .or(reordered);
        // The partitions step plans the query as the steps before chose it,
        // whose stages they predicted.
        let base = variant.as_ref().unwrap_or(&prepared);
        let base_priced = routing
            .build
            .as_ref()
            .map(|build| build.chosen.topology.clone())
            .or_else(|| {
                routing
                    .join_order
                    .as_ref()
                    .and_then(JoinOrderFinalization::planned_with)
                    .cloned()
            });
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        let split = parallelism::finalize(
            &routing,
            base,
            &capacity,
            &members,
            &config.routing,
            Some(remaining),
            base_priced.as_ref(),
            |partitions| {
                let planned = inner
                    .runtime
                    .spawn_scoped(base.replanned_with_partitions(partitions));
                async move {
                    planned.await.map_err(|error| {
                        QueryError::new(ErrorCode::Internal, format!("planning failed: {error}"))
                    })?
                }
            },
        )
        .await;
        drop(planning);
        let split = split.and_then(|(partitions, split)| {
            routing.partitions = Some(partitions);
            split
        });
        let backend = inner.backend(routing.mode)?;
        // `auto` may race the query in the other of single and streaming.
        let race_with = race::alternative(
            &config.race,
            prepared.kind(),
            prepared.explained().is_some(),
            &routing,
            &config.routing,
        );
        let id = QueryId::new(&config.node_id, &inner.instance);
        // EXPLAIN reads no data: the chosen backend plans the explained
        // statement to describe it, and the EXPLAIN runs on this node.
        let (prepared, routed, planned) = tokio::time::timeout_at(
            deadline,
            plan_routed(
                backend.as_ref(),
                prepared,
                variant,
                split,
                &mut routing,
                &id.to_string(),
            ),
        )
        .await
        .map_err(|_| deadline_error())??;
        // The selected mode's estimate, for the plan that runs, decides the
        // query's class and the memory it holds in the node's budget.
        // EXPLAIN reports the explained statement's, and itself runs as a
        // small query.
        let demand = admission_demand(&routing, &inner.queue, &config.routing);
        routing.admission = Some(Admitted {
            class: demand.class,
            memory_bytes: demand.memory_bytes,
        });
        let demand = if prepared.explained().is_some() {
            Demand {
                class: QueryClass::Interactive,
                memory_bytes: 0,
            }
        } else {
            demand
        };
        let mut planned = if prepared.explained().is_some() {
            let described = explain::shows_distribution(&routing).then(|| planned.plan());
            let rows = explain::routing_rows(&routing, described);
            let plan =
                explain::AppendRowsExec::try_new(Arc::clone(prepared.physical_plan()), &rows)?;
            PlannedExecution::new(Arc::new(plan), prepared.session().task_ctx(), None)
        } else if prepared.kind() == StatementKind::ExplainAnalyze {
            planned.append_rows(&explain::routing_rows(&routing, None))?
        } else {
            planned
        };
        let mut race = match race_with {
            None => None,
            // A streaming primary that runs on this node alone would race a
            // single attempt doing the same work.
            Some(mode) if race::runs_alone(&planned) => {
                routing.reason.push_str(&race::runs_alone_reason(mode));
                None
            }
            Some(mode) => {
                // Both attempts would share the query's memory limit.
                let conflict = race::memory_conflict(&routing, mode, prepared.memory().limit());
                let backend = match conflict {
                    Some(conflict) => Err(conflict),
                    None => inner
                        .backend(mode)
                        .map_err(|error| format!("; it does not race {mode}: {}", error.message)),
                };
                match backend {
                    Err(reason) => {
                        routing.reason.push_str(&reason);
                        None
                    }
                    Ok(backend) => {
                        let mut alternative = routing.clone();
                        alternative.mode = mode;
                        let demand = admission_demand(&alternative, &inner.queue, &config.routing);
                        routing.reason.push_str(&format!(
                            "; it races {mode} if {} has not finished after {} ms and {mode} \
                             can start then",
                            routing.mode,
                            config.race.delay.as_millis()
                        ));
                        let observer = inner
                            .race_observer
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .clone();
                        Some(RaceSetup {
                            alternative: race::Alternative {
                                backend,
                                demand,
                                // The alternative runs a copy of the routed
                                // query planned again, so that the attempts
                                // share no operator. The copy is planned
                                // while the primary runs (see [`race`]).
                                replan: Box::pin(routed.as_ref().unwrap_or(&prepared).replanned()),
                                query_id: id.to_string(),
                                planning: Arc::clone(&inner.planning),
                                runtime: inner.runtime.handle().clone(),
                                history: None,
                                observer,
                            },
                            config: config.race.clone(),
                        })
                    }
                }
            }
        };
        // A streaming query that waits for node admission checks its
        // topology again once admitted (see [`topology`]), unless its plan is
        // not the routed query's alone: EXPLAIN, a raced query, and one that
        // runs a plan another step chose (another join order, other hash
        // join builds or other partitions per task) keep their plan.
        let recheck = match (self.pool(), &routing.topology) {
            (Some(pool), Some(_))
                if routing.mode == Backend::Streaming
                    && prepared.explained().is_none()
                    && race.is_none()
                    && routed.is_none() =>
            {
                Some(Recheck {
                    pool: Arc::clone(pool),
                    backend: Arc::clone(&backend),
                    planning: Arc::clone(&inner.planning),
                    policy: config.routing.clone(),
                })
            }
            _ => None,
        };
        let planning_time = submitted.elapsed();
        let admitted = Arc::clone(&inner.admission)
            .try_acquire_owned()
            .map_err(|_| {
                QueryError::new(
                    ErrorCode::Overloaded,
                    format!(
                        "this node is running {} and queueing {} queries, its maximum; \
                         retry later",
                        config.max_running_queries, config.max_queued_queries
                    ),
                )
            })?;

        let (tx, rx) = mpsc::channel(config.result_buffer_batches);
        // A replayable query writes to its spool; its channel stays empty.
        let sink = match inner.spools.as_ref().filter(|_| request.replayable) {
            Some(spools) => {
                drop(tx);
                ResultSink::Spool(spools.create(&id, prepared.schema())?)
            }
            None => ResultSink::Channel(tx),
        };
        let meta = QueryMeta {
            id,
            kind: prepared.kind(),
            schema: prepared.schema(),
            bindings: prepared.bindings().to_vec(),
            routing,
            // EXPLAIN reports the work of the statement it explains.
            estimate: prepared.explained().unwrap_or(&prepared).estimate(),
            format: request.format,
            submitted_at,
            timeout,
            planning: planning_time,
            memory: Arc::clone(prepared.memory()),
        };
        let spool = match &sink {
            ResultSink::Spool(writer) => Some(Arc::clone(writer.spool())),
            ResultSink::Channel(_) => None,
        };
        let handle = Arc::new(QueryHandle::new(
            meta,
            submitted,
            ResultReader::new(rx),
            spool,
            open,
        ));
        if let Some(race) = &race {
            handle.begin_race(RaceInfo::new(
                handle.meta.routing.mode,
                race.alternative.backend.backend(),
                &race.config,
            ));
        }
        if let Some(history) = &inner.history {
            let samples = request.history_samples.then_some(submitted);
            let recorder = tokio::time::timeout_at(
                deadline,
                history.begin(&handle.info(), planned.plan(), samples),
            )
            .await
            .map_err(|_| deadline_error())??;
            handle.attach_history(Arc::clone(&recorder));
            if let Some(race) = race.as_mut() {
                race.alternative.history = Some(Arc::clone(&recorder));
            }
            planned.attach_history(recorder);
        }
        // `queued_ms` counts waiting for a slot, not the history write.
        handle.start_queue_clock();
        {
            let mut registry = inner.registry();
            // Checked again under the lock so shutdown sees every query.
            if let Err(error) = inner.check_accepting() {
                drop(registry);
                handle.cancel(error.clone());
                return Err(error);
            }
            registry
                .live
                .insert(handle.meta.id.token().to_string(), Arc::clone(&handle));
        }
        let info = handle.info();
        inner.runtime.spawn(produce(
            handle,
            prepared,
            planned,
            race,
            recheck,
            sink,
            Arc::clone(&inner.queue),
            demand,
            admitted,
        ));
        Ok(info)
    }

    /// The query's current status.
    pub fn status(&self, id: &str) -> Result<QueryInfo, QueryError> {
        match self.inner.find(id)? {
            Found::Live(handle) => {
                handle.touch();
                Ok(handle.info())
            }
            Found::Finished(info) => Ok(*info),
        }
    }

    /// The configured durable history, independent of live owner handles.
    pub fn history(&self) -> Result<&History, QueryError> {
        self.inner.history.as_ref().ok_or_else(|| {
            QueryError::new(
                ErrorCode::QueryNotFound,
                "durable SQL history is not enabled on this node",
            )
        })
    }

    pub async fn query_history(&self, id: &str) -> Result<HistoryRecord, QueryError> {
        if let Ok(Found::Live(handle)) = self.inner.find(id) {
            handle.flush_history().await?;
        }
        self.history()?.read(id).await
    }

    /// The operator samples of a query that asked for them, with its id and
    /// outcome: from its owner's memory until it settles, then from its
    /// record.
    pub async fn query_series(
        &self,
        id: &str,
    ) -> Result<(String, Outcome, SeriesBlock), QueryError> {
        if let Ok(Found::Live(handle)) = self.inner.find(id) {
            if let Some(block) = handle.series() {
                return Ok((handle.meta.id.to_string(), handle.state().into(), block));
            }
            handle.flush_history().await?;
        }
        let record = self.history()?.read(id).await?;
        match record.series {
            Some(block) => Ok((record.summary.query_id, record.summary.outcome, block)),
            None => Err(QueryError::new(
                ErrorCode::QueryNotFound,
                "the query has no operator samples: submit it with \"history_samples\": true \
                 to a node that keeps them",
            )),
        }
    }

    pub async fn history_page(
        &self,
        limit: usize,
        cursor: Option<String>,
    ) -> Result<HistoryPage, QueryError> {
        self.history()?.list(limit, cursor).await
    }

    /// Preserve the synchronous cancellation/status API. Call this after a
    /// terminal operation when an embedder needs an acknowledged history write.
    pub async fn flush_query_history(&self, id: &str) -> Result<(), QueryError> {
        if self.inner.history.is_none() {
            return Ok(());
        }
        match self.inner.find(id)? {
            Found::Live(handle) => handle.flush_history().await,
            Found::Finished(_) => self.history()?.flush().await,
        }
    }

    /// Cancel the query: stop execution and discard undelivered results,
    /// or delete a committed replayable result (reads under way end). A
    /// query that already ended otherwise is left unchanged.
    pub fn cancel(&self, id: &str) -> Result<QueryInfo, QueryError> {
        match self.inner.find(id)? {
            Found::Live(handle) => {
                handle.cancel(QueryError::new(
                    ErrorCode::Cancelled,
                    "the query was cancelled by request",
                ));
                handle.discard_spooled(QueryError::new(
                    ErrorCode::QueryExpired,
                    "the replayable result was deleted by request",
                ));
                Ok(handle.info())
            }
            Found::Finished(info) => Ok(*info),
        }
    }

    /// The format the query's results use when a request does not choose,
    /// or the error a results request gets.
    pub fn results_format(&self, id: &str) -> Result<ResultFormat, QueryError> {
        match self.inner.find(id)? {
            Found::Live(handle) => Ok(handle.meta.format),
            Found::Finished(info) => Err(finished_results_error(&info)),
        }
    }

    /// Start a bounded read of the query's results.
    pub(crate) fn bounded_read(&self, id: &str) -> Result<BoundedRead, QueryError> {
        self.bounded_read_from(id, None, false)
    }

    /// Start a bounded read; a replayable result is read from row `offset`
    /// (the first when `None`). Other results refuse an offset, and pages
    /// (`paged`), before anything is read.
    pub(crate) fn bounded_read_from(
        &self,
        id: &str,
        offset: Option<u64>,
        paged: bool,
    ) -> Result<BoundedRead, QueryError> {
        match self.inner.find(id)? {
            Found::Live(handle) => match handle.spool() {
                Some(spool) => {
                    BoundedRead::replay(&handle, &Arc::clone(spool), offset.unwrap_or(0))
                }
                None if offset.is_some() => Err(not_replayable()),
                None if paged => Err(QueryError::invalid_request(
                    "limit pages replayable results only; submit the query with \
                     \"replayable\": true",
                )),
                None => BoundedRead::new(&handle),
            },
            Found::Finished(info) => Err(finished_results_error(&info)),
        }
    }

    /// Take the query's results as a stream.
    pub fn result_stream(&self, id: &str) -> Result<ResultStream, QueryError> {
        self.result_stream_from(id, None)
    }

    /// Stream the query's results; a replayable result is read from row
    /// `offset` (the first when `None`) and stays readable, while other
    /// results are taken and refuse an offset.
    pub fn result_stream_from(
        &self,
        id: &str,
        offset: Option<u64>,
    ) -> Result<ResultStream, QueryError> {
        match self.inner.find(id)? {
            Found::Live(handle) => match handle.spool() {
                Some(spool) => {
                    ResultStream::replay(&handle, &Arc::clone(spool), offset.unwrap_or(0))
                }
                None if offset.is_some() => Err(not_replayable()),
                None => ResultStream::new(&handle),
            },
            Found::Finished(info) => Err(finished_results_error(&info)),
        }
    }

    /// This node's result spool, when replayable results are enabled.
    pub fn result_spool(&self) -> Option<ResultSpoolStatus> {
        self.inner.spools.as_ref().map(|spools| spools.status())
    }

    /// Read the complete result into memory, failing with
    /// [`ErrorCode::ResultTooLarge`] (and keeping the results available) if
    /// it exceeds `max_rows` or `max_bytes` of Arrow memory.
    pub async fn collect(
        &self,
        id: &str,
        max_rows: usize,
        max_bytes: usize,
    ) -> Result<(QueryInfo, Vec<RecordBatch>), QueryError> {
        let mut read = self.bounded_read(id)?;
        let task = self.inner.runtime.spawn_scoped(async move {
            let mut batches = Vec::new();
            let (mut rows, mut bytes) = (0usize, 0usize);
            while let Some(batch) = read.next().await? {
                rows += batch.num_rows();
                bytes += batch.get_array_memory_size();
                if rows > max_rows || bytes > max_bytes {
                    return Err(QueryError::new(
                        ErrorCode::ResultTooLarge,
                        format!(
                            "the result exceeds {max_rows} rows or {max_bytes} bytes; \
                             read it as a stream"
                        ),
                    ));
                }
                batches.push(batch);
            }
            Ok((read.complete().await?, batches))
        });
        task.await
            .map_err(|error| QueryError::new(ErrorCode::Internal, error.to_string()))?
    }

    /// Whether this node takes queries.
    pub fn state(&self) -> NodeState {
        match self.inner.state.load(Ordering::SeqCst) {
            READY if self.pool().is_some_and(|pool| !pool.registration_ready()) => {
                NodeState::Unavailable
            }
            READY => NodeState::Ready,
            DRAINING => NodeState::Draining,
            _ => NodeState::Stopped,
        }
    }

    /// Stop taking queries, give the open ones until `timeout` to finish,
    /// then [`shutdown`](Self::shutdown).
    ///
    /// While the node drains, submissions fail with `shutting_down`, open
    /// queries keep running and their results can be read, and the worker
    /// endpoint keeps running the tasks it has for any member's queries but
    /// answers the members' probes that it is draining, so they place no new
    /// tasks on it. The drain ends early once no query is open, no task runs
    /// and the intermediate outputs of the staged queries that ended are
    /// removed; whatever is still open then is cancelled with
    /// `shutting_down`.
    pub async fn drain(&self, timeout: Duration) {
        let started = Instant::now();
        if self.begin_drain() {
            tracing::info!(
                open_queries = self.open_queries(),
                running_tasks = self.running_tasks(),
                reserved_tasks = self.reserved_tasks(),
                pending_removals = self.pending_removals(),
                timeout_ms = timeout.as_millis() as u64,
                "SQL service draining"
            );
            while self.open_queries() > 0
                || self.running_tasks() > 0
                || self.reserved_tasks() > 0
                || self.pending_removals() > 0
            {
                let Some(left) = timeout.checked_sub(started.elapsed()) else {
                    break;
                };
                tokio::time::sleep(left.min(DRAIN_POLL_INTERVAL)).await;
            }
        }
        let (open, tasks, reserved, removals) = (
            self.open_queries(),
            self.running_tasks(),
            self.reserved_tasks(),
            self.pending_removals(),
        );
        self.shutdown();
        if let Some(distribution) = &self.inner.distribution {
            if let Some(config) = &distribution.pool.config().registration {
                // Give the existing registration loop its bounded release
                // opportunity before the caller drops the query runtime.
                if tokio::time::timeout(
                    config.request_timeout,
                    distribution.registration_stopped.cancelled(),
                )
                .await
                .is_err()
                {
                    tracing::warn!(
                        "SQL worker registration release timed out; its lease will expire"
                    );
                }
            }
        }
        if let Some(history) = &self.inner.history {
            if let Err(error) = history.flush().await {
                tracing::error!(
                    code = error.code.as_str(),
                    "SQL history shutdown flush failed"
                );
            }
        }
        tracing::info!(
            cancelled_queries = open,
            unfinished_tasks = tasks,
            unfinished_reserved_tasks = reserved,
            unfinished_removals = removals,
            drained_ms = started.elapsed().as_millis() as u64,
            "SQL service stopped"
        );
    }

    /// Stop taking queries and answer probes that this node is draining;
    /// open queries continue. False once the node has stopped.
    pub fn begin_drain(&self) -> bool {
        let inner = &self.inner;
        let stopped = inner
            .state
            .compare_exchange(READY, DRAINING, Ordering::SeqCst, Ordering::SeqCst)
            .is_err_and(|state| state == STOPPED);
        if stopped {
            return false;
        }
        if let Some(distribution) = &inner.distribution {
            distribution.worker.drain();
        }
        true
    }

    /// Stop accepting queries and cancel every open one.
    pub fn shutdown(&self) {
        let inner = &self.inner;
        let handles: Vec<_> = {
            let registry = inner.registry();
            inner.state.store(STOPPED, Ordering::SeqCst);
            registry.live.values().cloned().collect()
        };
        for handle in handles {
            handle.cancel(shutting_down());
            handle.discard_spooled(shutting_down());
        }
        if let Some(spools) = &inner.spools {
            spools.clear();
        }
        inner.queue.close();
        inner.planning.close();
        // The worker endpoint stops accepting connections and tasks; tasks
        // already running for other members' queries continue until the
        // process exits.
        if let Some(distribution) = &inner.distribution {
            distribution.stop_worker.cancel();
        }
    }

    /// Run deadline and idle-timeout enforcement and reclamation now.
    pub fn run_maintenance(&self) {
        self.inner.maintain(Instant::now());
    }

    /// Queries holding transient state.
    pub fn open_queries(&self) -> usize {
        self.inner.config.max_open_queries - self.inner.open.available_permits()
    }

    /// Queries executing now.
    pub fn running_queries(&self) -> usize {
        if self.inner.queue.is_closed() {
            return 0;
        }
        let (running, _) = self.inner.queue.running();
        running[0] + running[1]
    }

    /// Queries waiting to run, per class (interactive, heavy).
    pub fn queued_queries(&self) -> [usize; 2] {
        self.inner.queue.waiting()
    }
}

/// Plan the query (for `EXPLAIN`, the statement it explains) as routing
/// chose: as `split`, the query planned with the partitions per task chosen
/// for it (see [`parallelism`]), when the backend's plan of it has the
/// stages predicted for it; otherwise as `variant`, the plan of its hash
/// joins chosen for it (see [`build`]) or the order of its joins chosen for
/// it (see [`order`]), when the backend's plan of that has the stages
/// predicted for it; otherwise as `prepared`, with the topology's stage task
/// cap. Returns the query that runs, the routed one when that is not it,
/// and its plan.
async fn plan_routed(
    backend: &dyn ExecutionBackend,
    prepared: PreparedQuery,
    variant: Option<PreparedQuery>,
    split: Option<PreparedQuery>,
    routing: &mut RoutingDecision,
    query_id: &str,
) -> Result<(PreparedQuery, Option<PreparedQuery>, PlannedExecution), QueryError> {
    let partitions = routing
        .partitions
        .as_ref()
        .and_then(PartitionFinalization::cap);
    if let (Some(split), Some(cap)) = (split, partitions) {
        let target = split.explained().unwrap_or(&split);
        let planned = backend.plan_predicted(target, query_id, &cap).await;
        match &planned {
            Ok(Some(_)) => {}
            Ok(None) => tracing::info!(
                query = %query_id,
                predicted = ?cap.stages,
                "a streaming plan with other partitions per task does not have its predicted \
                 stages; planning it as the steps before chose it"
            ),
            Err(error) => tracing::info!(
                query = %query_id,
                error = %error.message,
                "a streaming plan with other partitions per task failed; planning it as the \
                 steps before chose it"
            ),
        }
        let planned = planned.ok().flatten();
        if let Some(partitions) = &mut routing.partitions {
            partitions.planned(planned.is_some());
        }
        if let Some(planned) = planned {
            // The plan keeps the join order and hash join builds chosen
            // before, so they held too.
            if let Some(build) = &mut routing.build {
                build.planned(true);
            }
            if let Some(order) = &mut routing.join_order {
                order.planned(true);
            }
            routing.distribution = planned.distribution().cloned();
            planned_topology(routing);
            return Ok((split, Some(prepared), planned));
        }
    }
    let build = routing.build.as_ref().and_then(BuildFinalization::cap);
    let ordered = routing
        .join_order
        .as_ref()
        .and_then(JoinOrderFinalization::cap);
    if let (Some(variant), Some(cap)) = (variant, build.or(ordered)) {
        let target = variant.explained().unwrap_or(&variant);
        let planned = backend.plan_predicted(target, query_id, &cap).await;
        match &planned {
            Ok(Some(_)) => {}
            Ok(None) => tracing::info!(
                query = %query_id,
                predicted = ?cap.stages,
                "a streaming plan of another join order or other hash join builds does not \
                 have its predicted stages; planning it as routed"
            ),
            Err(error) => tracing::info!(
                query = %query_id,
                error = %error.message,
                "a streaming plan of another join order or other hash join builds failed; \
                 planning it as routed"
            ),
        }
        let planned = planned.ok().flatten();
        if let Some(build) = &mut routing.build {
            build.planned(planned.is_some());
        }
        if let Some(order) = &mut routing.join_order {
            order.planned(planned.is_some());
        }
        if let Some(planned) = planned {
            routing.distribution = planned.distribution().cloned();
            planned_topology(routing);
            return Ok((variant, Some(prepared), planned));
        }
    }
    let cap = routing.topology.as_ref().and_then(Finalization::cap);
    let target = prepared.explained().unwrap_or(&prepared);
    let planned = backend.plan_with(target, query_id, cap.as_ref()).await?;
    routing.distribution = planned.distribution().cloned();
    planned_topology(routing);
    Ok((prepared, None, planned))
}

/// Record in `routing` the stage task cap its query was planned with.
fn planned_topology(routing: &mut RoutingDecision) {
    let planned = routing
        .distribution
        .as_ref()
        .and_then(|distribution| distribution.max_tasks_per_stage);
    if let Some(topology) = &mut routing.topology {
        topology.planned(planned);
    }
}

/// What the query asks of the node's admission: the selected mode's
/// estimate, at the end of its range the routing policy uses, and its state
/// per member that cannot spill (for one node, as its memory pool reserves
/// it). A streaming query's chosen hash join plan, or else the plan of its
/// chosen join order, or else its chosen topology, replaces the routed
/// candidate's.
fn admission_demand(
    routing: &RoutingDecision,
    queue: &Admission,
    policy: &RoutingPolicy,
) -> Demand {
    let ordered = routing
        .join_order
        .as_ref()
        .and_then(JoinOrderFinalization::planned_with);
    let chosen = match (&routing.build, ordered, &routing.topology) {
        (Some(build), _, _) => Some(&build.chosen.topology),
        (None, Some(ordered), _) => Some(ordered),
        (None, None, Some(topology)) => Some(&topology.chosen),
        (None, None, None) => None,
    };
    if let Some(chosen) = chosen.filter(|_| routing.mode == Backend::Streaming) {
        return queue.demand(
            Some(
                policy
                    .uncertainty
                    .pick(chosen.seconds, chosen.low_seconds, chosen.high_seconds),
            ),
            chosen.required_bytes,
        );
    }
    match routing.candidates.iter().find(|c| c.mode == routing.mode) {
        Some(candidate) => queue.demand(
            Some(policy.uncertainty.pick(
                candidate.seconds,
                candidate.low_seconds,
                candidate.high_seconds,
            )),
            candidate.admitted_bytes(),
        ),
        None => queue.demand(None, 0.0),
    }
}

fn shutting_down() -> QueryError {
    QueryError::new(ErrorCode::ShuttingDown, "the node is shutting down")
}

fn not_replayable() -> QueryError {
    QueryError::invalid_request(
        "an offset applies only to replayable results; submit the query with \
         \"replayable\": true",
    )
}

/// Whether a node takes queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeState {
    /// Takes queries.
    Ready,
    /// Takes no new queries; finishes its open queries, and the tasks it runs
    /// for any member's queries, until the drain's deadline.
    Draining,
    /// Leased registration is not ready; existing queries may still finish.
    Unavailable,
    /// Takes no queries and runs none.
    Stopped,
}

const READY: u8 = 0;
const DRAINING: u8 = 1;
const STOPPED: u8 = 2;

/// How often a drain checks whether queries and tasks are still open.
const DRAIN_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Start this node's worker endpoint and the probe of the pool members.
fn start_distribution(
    engine: &QueryEngine,
    runtime: &QueryRuntime,
    config: &ServiceConfig,
    instance: &str,
    setup: PoolSetup,
) -> Result<Distribution, QueryError> {
    let handle = runtime.handle().clone();
    let PoolSetup {
        pool,
        worker,
        streaming,
        scales,
        listener,
    } = setup;
    if pool.self_id() != config.node_id {
        return Err(QueryError::invalid_request(format!(
            "the pool is configured for node {:?}, this service is node {:?}",
            pool.self_id(),
            config.node_id
        )));
    }
    let mut codec = LanceQueryCodec::new(Arc::clone(engine.opener()));
    let scales = match scales {
        None => None,
        Some(scales) => {
            scales.validate()?;
            if scales.retention <= config.max_timeout {
                return Err(QueryError::invalid_request(format!(
                    "the retention of intermediate outputs ({} s) must exceed the longest \
                     query deadline ({} s), or live queries could lose them",
                    scales.retention.as_secs(),
                    config.max_timeout.as_secs()
                )));
            }
            // A cache entry is built by a query that runs up to the longest
            // deadline, read for its time to live, and then still read by
            // queries that started before it expired. Other members remove
            // outputs they do not know live once retention passed.
            let cache = &scales.stage_cache;
            if cache.enabled()
                && cache
                    .ttl
                    .saturating_add(config.max_timeout.saturating_mul(2))
                    >= scales.retention
            {
                return Err(QueryError::invalid_request(format!(
                    "the stage cache's time to live ({} s) plus twice the longest query deadline \
                     ({} s) must be less than the retention of intermediate outputs ({} s), or \
                     other members could remove the outputs of entries in use",
                    cache.ttl.as_secs(),
                    config.max_timeout.as_secs(),
                    scales.retention.as_secs()
                )));
            }
            // Intermediate storage is opened with this node's own options,
            // like datasets; staged plans name it by URI only.
            let runtime = Arc::new(
                ScalesRuntime::new(
                    Arc::new(lance::io::ObjectStoreRegistry::default()),
                    scales.storage_options.clone(),
                )
                .restricted_to(scales.storage_uri.clone())
                .with_shuffle_config(scales.shuffle.clone())
                .with_faults(scales.faults.clone()),
            );
            codec = codec.with_scales(Arc::clone(&runtime));
            Some((scales, runtime))
        }
    };
    let codec = Arc::new(codec);
    let worker = NodeWorker::with_codec(engine, Some(pool.channels()), worker, Arc::clone(&codec))?
        .with_query_runtime(runtime.handle().clone());
    let self_url = worker.pinned_url(pool.self_member().worker_url.clone());
    listener.set_nonblocking(true).map_err(|error| {
        QueryError::new(
            ErrorCode::Internal,
            format!("cannot use the worker listener: {error}"),
        )
    })?;
    let control_runtime = Arc::new(QueryRuntime::dedicated("lance-query-control", 1).map_err(
        |error| {
            QueryError::new(
                ErrorCode::Internal,
                format!("cannot start query control runtime: {error}"),
            )
        },
    )?);
    pool.channels().set_control_runtime(&control_runtime)?;
    let stop_worker = CancellationToken::new();
    let serve = {
        let worker = worker.clone();
        let stop = stop_worker.clone();
        async move {
            let listener = match tokio::net::TcpListener::from_std(listener) {
                Ok(listener) => listener,
                Err(error) => {
                    tracing::error!(%error, "cannot serve the query worker endpoint");
                    return;
                }
            };
            if let Err(error) = worker.serve(listener, stop.cancelled_owned()).await {
                tracing::error!(error = %error.message, "the query worker endpoint stopped");
            }
        }
    };
    let registration_stopped = CancellationToken::new();
    let registration = pool.register_forever(worker.instance_id(), stop_worker.clone());
    let finished = registration_stopped.clone();
    let tasks = vec![
        control_runtime.spawn_scoped(serve),
        control_runtime.spawn_scoped(pool.probe_forever()),
        control_runtime.spawn_scoped(async move {
            let _finished = finished.drop_guard();
            registration.await;
        }),
    ];
    let shape = StageShape {
        max_tasks_per_stage: streaming.max_tasks_per_stage,
        broadcast_joins: streaming.broadcast_joins,
        scan: ScanSizing::of(&streaming.scan),
        connection_buffer_bytes: streaming.connection_buffer_bytes as u64,
        staged_slots: scales
            .as_ref()
            .map_or(0, |(scales, _)| scales.max_running_tasks),
        attempt_buffer_bytes: scales.as_ref().map_or_else(
            || StageShape::default().attempt_buffer_bytes,
            |(scales, _)| scales.shuffle.attempt_buffer_bytes(),
        ),
        // Worker stages produce batches of the shuffle's size, else the
        // query's.
        batch_rows: match streaming.shuffle_batch_size {
            0 => engine.config().batch_size,
            rows => rows,
        },
        stream_buffer_bytes: engine.opener().scan_io_buffer_bytes(),
    };
    let context = PoolContext {
        pool: Arc::clone(&pool),
        worker: worker.clone(),
        self_url,
        codec,
        config: streaming,
    };
    let node_id = config.node_id.clone();
    let instance = instance.to_owned();
    let scales = scales.map(|(config, runtime)| {
        // Entries are named as this process's queries are, so that the
        // retention sweep of every member knows their directories.
        let cache = config.stage_cache.enabled().then(|| {
            StageCache::new(
                config.stage_cache,
                Box::new(move || QueryId::new(&node_id, &instance).to_string()),
                Arc::new(RemoveEntries::new(
                    Arc::clone(&runtime),
                    config.storage_uri.clone(),
                    config.retention,
                    handle,
                )),
            )
        });
        Staged {
            backend: Arc::new(ScalesBackend::new(
                context.clone(),
                config.clone(),
                Arc::clone(&runtime),
                cache.clone(),
            )),
            runtime,
            config,
            cache,
        }
    });
    let streaming = Arc::new(StreamingBackend::from_context(context));
    Ok(Distribution {
        pool,
        worker,
        shape,
        streaming,
        scales,
        stop_worker,
        registration_stopped,
        _tasks: tasks,
        _control_runtime: control_runtime,
    })
}

/// Retain foreign outputs for at least their owner's declared lifetime and
/// this node's retention, measured from first observation on a monotonic clock.
/// Same-name process instances may coexist; their names never prove owner loss.
async fn sweep_intermediate(inner: Weak<Inner>, runtime: Arc<ScalesRuntime>, config: ScalesConfig) {
    let every = (config.retention / 4).clamp(Duration::from_secs(60), Duration::from_secs(3600));
    let mut interval = tokio::time::interval(every);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut sweep = None;
    loop {
        interval.tick().await;
        let live: HashSet<String> = match inner.upgrade() {
            None => return,
            Some(inner) => {
                let mut live: HashSet<String> = inner
                    .registry()
                    .live
                    .values()
                    .map(|handle| handle.meta.id.to_string())
                    .collect();
                // The directories of stage cache entries, built, read or
                // being built, are kept as those of running queries are.
                let cache = inner
                    .distribution
                    .as_ref()
                    .and_then(|d| d.scales.as_ref())
                    .and_then(|staged| staged.cache.as_ref());
                if let Some(cache) = cache {
                    live.extend(cache.live());
                }
                live
            }
        };
        let swept = tokio::time::timeout(Duration::from_secs(30), async {
            if sweep.is_none() {
                let storage = runtime.storage(&config.storage_uri).await?;
                sweep = Some(RetentionSweep::new(storage, config.retention));
            }
            sweep
                .as_mut()
                .expect("sweep initialized")
                .sweep(&live)
                .await
        })
        .await
        .unwrap_or_else(|_| {
            Err(QueryError::new(
                ErrorCode::IntermediateUnavailable,
                "intermediate cleanup exceeded its sweep deadline; it will resume next tick",
            ))
        });
        match swept {
            Ok(removed) if removed > 0 => tracing::info!(
                queries = removed,
                "removed the intermediate outputs staged queries left behind"
            ),
            Ok(_) => {}
            Err(error) => tracing::warn!(
                error = %error.message,
                "cannot sweep the intermediate storage of staged queries"
            ),
        }
    }
}

/// Take expired entries out of the stage cache as they expire, so that their
/// outputs go once no query reads them, even when no query looks them up.
async fn expire_stage_cache(cache: Weak<StageCache>) {
    let every = match cache.upgrade() {
        Some(cache) => {
            (cache.config().ttl / 4).clamp(Duration::from_secs(1), Duration::from_secs(60))
        }
        None => return,
    };
    let mut interval = tokio::time::interval(every);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        interval.tick().await;
        let Some(cache) = cache.upgrade() else {
            return;
        };
        cache.expire();
    }
}

/// The error a results request gets for a query that already finished.
fn finished_results_error(info: &QueryInfo) -> QueryError {
    match (&info.error, info.state) {
        (Some(error), QueryState::Failed | QueryState::Cancelled | QueryState::Expired) => {
            QueryError::new(error.code, error.message.clone())
        }
        _ if info.results == DeliveryState::Delivered => QueryError::new(
            ErrorCode::ResultsConsumed,
            "the query's results were already consumed; results are delivered once",
        ),
        // A committed replayable result ended by expiry, deletion or
        // shutdown reports why.
        _ if info.replay.is_some() => info
            .replay
            .as_ref()
            .and_then(|replay| replay.error.as_ref())
            .map_or_else(
                || {
                    QueryError::new(
                        ErrorCode::QueryExpired,
                        "the query's replayable result is no longer available",
                    )
                },
                |error| QueryError::new(error.code, error.message.clone()),
            ),
        _ => QueryError::new(
            ErrorCode::QueryExpired,
            "the query's results are no longer available",
        ),
    }
}

impl Inner {
    /// The backend that runs queries in `mode`.
    fn backend(&self, mode: Backend) -> Result<Arc<dyn ExecutionBackend>, QueryError> {
        match mode {
            Backend::Single => Ok(Arc::clone(&self.single)),
            Backend::Streaming => self
                .distribution
                .as_ref()
                .map(|d| Arc::clone(&d.streaming))
                .ok_or_else(|| QueryError::new(ErrorCode::Internal, "no streaming backend")),
            Backend::Scales => self
                .distribution
                .as_ref()
                .and_then(|d| d.scales.as_ref())
                .map(|staged| Arc::clone(&staged.backend))
                .ok_or_else(|| QueryError::new(ErrorCode::Internal, "no scales backend")),
        }
    }

    fn registry(&self) -> std::sync::MutexGuard<'_, Registry> {
        self.registry.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn check_accepting(&self) -> Result<(), QueryError> {
        if self.state.load(Ordering::SeqCst) == READY {
            if self
                .distribution
                .as_ref()
                .is_some_and(|d| !d.pool.registration_ready())
            {
                return Err(QueryError::new(
                    ErrorCode::PoolUnavailable,
                    "query worker registration is unavailable or expired",
                ));
            }
            if let Some(history) = &self.history {
                history.check_health()?;
            }
            Ok(())
        } else {
            Err(shutting_down())
        }
    }

    fn find(&self, text: &str) -> Result<Found, QueryError> {
        let id = QueryId::parse(text)?;
        if id.node() != self.config.node_id {
            return Err(QueryError::new(
                ErrorCode::OwnerUnreachable,
                format!(
                    "query {id} is owned by node {:?}; this node ({:?}) cannot reach it",
                    id.node(),
                    self.config.node_id
                ),
            ));
        }
        if id.instance() != self.instance {
            return Err(QueryError::new(
                ErrorCode::OwnerLost,
                format!(
                    "query {id} was owned by an earlier process of node {:?}, which has \
                     stopped; its state is gone and queries are not re-executed",
                    id.node()
                ),
            ));
        }
        let registry = self.registry();
        if let Some(handle) = registry.live.get(id.token()) {
            return Ok(Found::Live(Arc::clone(handle)));
        }
        if let Some(finished) = registry.finished.peek(id.token()) {
            return Ok(Found::Finished(Box::new(finished.info.clone())));
        }
        Err(QueryError::new(
            ErrorCode::QueryNotFound,
            format!("query {id} is unknown, or its record has expired"),
        ))
    }

    fn maintain(&self, now: Instant) {
        let handles: Vec<_> = self.registry().live.values().cloned().collect();
        for handle in &handles {
            handle.maintain(now, self.config.result_idle_timeout);
        }
        let mut registry = self.registry();
        // A replayable result keeps its settled query registered until it
        // expires or is deleted.
        let settled: Vec<String> = registry
            .live
            .iter()
            .filter(|(_, handle)| handle.settled() && !handle.holds_replay())
            .map(|(token, _)| token.clone())
            .collect();
        for token in settled {
            if let Some(handle) = registry.live.remove(&token) {
                let info = handle.info();
                registry.finished.put(token, Finished { info, at: now });
            }
        }
        while registry.finished.peek_lru().is_some_and(|(_, finished)| {
            now.duration_since(finished.at) >= self.config.finished_ttl
        }) {
            registry.finished.pop_lru();
        }
    }
}

async fn maintain(inner: Weak<Inner>, interval: Duration) {
    let mut ticker = tokio::time::interval(interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        ticker.tick().await;
        let Some(inner) = inner.upgrade() else {
            return;
        };
        inner.maintain(Instant::now());
    }
}

/// How often the node's caches of Lance reads are published.
#[cfg(feature = "metrics")]
const CACHE_PUBLISH_INTERVAL: Duration = Duration::from_millis(250);

/// Publish what the node's caches of Lance reads hold, and their lookups,
/// every [`CACHE_PUBLISH_INTERVAL`] while the service lives.
#[cfg(feature = "metrics")]
async fn publish_caches(inner: Weak<Inner>) {
    let mut ticker = tokio::time::interval(CACHE_PUBLISH_INTERVAL);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        ticker.tick().await;
        let Some(opener) = inner
            .upgrade()
            .map(|inner| Arc::clone(inner.engine.opener()))
        else {
            return;
        };
        // An opener without caches has none to publish.
        let Some(caches) = opener.caches().await else {
            return;
        };
        telemetry::lance_caches(&caches);
    }
}

/// How long a completed distributed query waits for its tasks' metrics
/// before reporting its statistics without the exchanged bytes.
const TASK_METRICS_WAIT: Duration = Duration::from_secs(2);

/// Where a query's batches go.
enum ResultSink {
    /// A channel to the one request that reads them.
    Channel(mpsc::Sender<RecordBatch>),
    /// The query's spool, for a replayable result.
    Spool(SpoolWriter),
}

/// A racing query's second way to run (see [`race`]).
struct RaceSetup {
    /// Planned once the primary runs.
    alternative: race::Alternative,
    config: RaceConfig,
}

/// Execute a query and feed its batches to the result channel or spool.
#[allow(clippy::too_many_arguments)]
async fn produce(
    handle: Arc<QueryHandle>,
    prepared: PreparedQuery,
    mut planned: PlannedExecution,
    race: Option<RaceSetup>,
    recheck: Option<Recheck>,
    mut sink: ResultSink,
    queue: Arc<Admission>,
    demand: Demand,
    admitted: OwnedSemaphorePermit,
) {
    let (result, planned, prepared) = match race {
        None => {
            let admission = NodeAdmission {
                queue,
                demand,
                recheck,
            };
            let result = execute(&handle, &mut planned, &prepared, admission, &mut sink).await;
            (result, planned, prepared)
        }
        Some(race) => {
            let primary = race::Contender {
                plan: race::Plan {
                    backend: handle.meta.routing.mode,
                    planned,
                    prepared,
                },
                demand,
            };
            // The loser is gone; the plan that produced the published rows
            // (the primary's when no attempt won) reports the tasks.
            let (result, reported) = race::run(
                &handle,
                primary,
                race.alternative,
                &race.config,
                &mut sink,
                queue,
            )
            .await;
            (result, reported.planned, reported.prepared)
        }
    };
    // The plan's stream is gone, which makes the workers report the tasks'
    // metrics. The statistics are final before the outcome is published.
    let counters = if result.is_ok() {
        let left = handle.deadline.saturating_duration_since(Instant::now());
        tokio::select! {
            biased;
            _ = handle.cancel.cancelled() => planned.placement_counters(),
            counters = planned.counters(TASK_METRICS_WAIT.min(left)) => counters,
        }
    } else {
        planned.placement_counters()
    };
    let counters_for_metrics = counters.clone();
    handle.record_counters(counters);
    planned.record_history_profile();
    // The members took their last samples of the plan's streaming tasks as
    // its stream went; the history record keeps them before it settles. A
    // cancelled query's record no longer takes them.
    if !handle.cancel.is_cancelled() {
        let left = handle.deadline.saturating_duration_since(Instant::now());
        tokio::select! {
            biased;
            _ = handle.cancel.cancelled() => {}
            _ = planned.collect_stream_samples(TASK_METRICS_WAIT.min(left)) => {}
        }
    }
    let tx = match sink {
        ResultSink::Channel(tx) => {
            // Record the outcome before closing the channel: a reader that
            // sees the channel closed reads the outcome next.
            handle.finish_execution(result);
            if let Err(error) = handle.flush_completion_history().await {
                // A terminal success cannot be promised when its configured
                // history failed to sync. Existing cancellation/deadline
                // errors remain primary.
                handle.fail(error);
            }
            Some(tx)
        }
        ResultSink::Spool(writer) => {
            finish_replayable(&handle, writer, result).await;
            None
        }
    };
    telemetry::query_finished(
        handle.race_winner().unwrap_or(handle.meta.routing.mode),
        handle.state(),
        handle.submitted.elapsed(),
        &counters_for_metrics,
    );
    drop(tx);
    drop(planned);
    drop(prepared);
    drop(admitted);
}

/// Commit a replayable query's spool and record its success, or end the
/// spool with the error that ended the query. Readers following the spool
/// see the result complete only once its success is recorded.
async fn finish_replayable(
    handle: &QueryHandle,
    writer: SpoolWriter,
    result: Result<(), QueryError>,
) {
    let committed = match result {
        Ok(()) => writer.commit().await,
        Err(error) => {
            handle.finish_execution(Err(error));
            if let Err(error) = handle.flush_completion_history().await {
                handle.fail(error);
            }
            writer.abort(handle.terminal_error());
            return;
        }
    };
    match committed {
        Ok(committed) => match handle.finish_spooled().await {
            Ok(()) => committed.publish(),
            Err(error) => committed.abort(error),
        },
        Err(error) => {
            // The spool already failed with the error; so does the query.
            handle.finish_execution(Err(error));
            if let Err(error) = handle.flush_completion_history().await {
                handle.fail(error);
            }
        }
    }
}

/// What a query asks of its node's admission, and what it needs to check
/// its topology once admitted after waiting.
struct NodeAdmission {
    queue: Arc<Admission>,
    demand: Demand,
    recheck: Option<Recheck>,
}

/// What a streaming query needs to check its topology once node admission
/// admitted it after waiting (see [`topology::rechoose`]).
struct Recheck {
    pool: Arc<NodePool>,
    backend: Arc<dyn ExecutionBackend>,
    planning: Arc<Semaphore>,
    policy: RoutingPolicy,
}

impl Recheck {
    /// Choose the query's topology again for the members' slots now, after
    /// waiting `waited` for node admission, and run `prepared` planned again
    /// instead of `planned` when another topology wins and the plan made
    /// with it has the stages predicted for it. Fails only when the query is
    /// cancelled or its deadline passes meanwhile.
    async fn run(
        self,
        handle: &QueryHandle,
        planned: &mut PlannedExecution,
        prepared: &PreparedQuery,
        waited: Duration,
    ) -> Result<(), QueryError> {
        let Some(finalization) = &handle.meta.routing.topology else {
            return Ok(());
        };
        let started = Instant::now();
        let remaining = handle.deadline.saturating_duration_since(started);
        let members = self.pool.ready_worker_capacity();
        let rechoice = topology::rechoose(finalization, &members, &self.policy, Some(remaining));
        let mut reason = rechoice.reason;
        let mut tasks_per_stage = finalization.chosen.tasks_per_stage;
        let mut replanned = None;
        if let Some(topology) = &rechoice.replan {
            let cap = StageCap {
                tasks_per_stage: topology.tasks_per_stage,
                stages: topology.stages.clone(),
            };
            let query_id = handle.meta.id.to_string();
            // Planned under a planning permit, as when it was submitted.
            let plan = async {
                let _permit = Arc::clone(&self.planning)
                    .acquire_owned()
                    .await
                    .map_err(|_| shutting_down())?;
                self.backend.plan_predicted(prepared, &query_id, &cap).await
            };
            let deadline = tokio::time::Instant::from_std(handle.deadline);
            let plan = tokio::select! {
                biased;
                _ = handle.cancel.cancelled() => return Err(handle.terminal_error()),
                _ = tokio::time::sleep_until(deadline) => return Err(handle.deadline_error()),
                plan = plan => plan,
            };
            match plan {
                Ok(Some(plan)) => {
                    tasks_per_stage = topology.tasks_per_stage;
                    replanned = Some(plan);
                }
                Ok(None) => reason.push_str(&format!(
                    "; the plan made with up to {} tasks per stage did not have the stages \
                     predicted for it, so the query runs its plan with up to {tasks_per_stage}",
                    topology.tasks_per_stage
                )),
                Err(error) => {
                    tracing::info!(
                        query = %query_id,
                        tasks_per_stage = topology.tasks_per_stage,
                        error = %error.message,
                        "planning an admitted streaming query again failed; it runs its plan"
                    );
                    reason.push_str(&format!(
                        "; planning it with up to {} tasks per stage failed, so the query runs \
                         its plan with up to {tasks_per_stage}",
                        topology.tasks_per_stage
                    ));
                }
            }
        }
        let checked = AdmittedTopology {
            waited_ms: u64::try_from(waited.as_millis()).unwrap_or(u64::MAX),
            members: rechoice.members,
            task_slots: rechoice.task_slots,
            free_slots: rechoice.free_slots,
            tasks_per_stage,
            reason,
            replanned: rechoice.replan.as_ref().map(|_| replanned.is_some()),
            micros: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
        };
        let distribution = replanned
            .as_ref()
            .and_then(|plan| plan.distribution().cloned());
        handle.admit_topology(checked, distribution);
        // EXPLAIN ANALYZE prints the decision the query runs with: its rows,
        // added when it was submitted, now carry the check.
        let analyzed = handle.meta.kind == StatementKind::ExplainAnalyze;
        match replanned {
            Some(mut plan) => {
                if analyzed {
                    plan = plan.append_rows(&explain::routing_rows(&handle.routing(), None))?;
                }
                planned.replace(plan);
            }
            None if analyzed => {
                planned.replace_rows(&explain::routing_rows(&handle.routing(), None))?;
            }
            None => {}
        }
        Ok(())
    }
}

async fn execute(
    handle: &QueryHandle,
    planned: &mut PlannedExecution,
    prepared: &PreparedQuery,
    admission: NodeAdmission,
    sink: &mut ResultSink,
) -> Result<(), QueryError> {
    let deadline = tokio::time::Instant::from_std(handle.deadline);
    let NodeAdmission {
        queue,
        demand,
        recheck,
    } = admission;
    // A query admitted at once runs with the topology routing chose for the
    // slots it saw a moment ago.
    let _grant = match queue.try_admit(demand) {
        Some(grant) => grant,
        None => {
            let waiting = Instant::now();
            let grant = tokio::select! {
                biased;
                _ = handle.cancel.cancelled() => return Err(handle.terminal_error()),
                _ = tokio::time::sleep_until(deadline) => return Err(handle.deadline_error()),
                grant = queue.admit(demand) => grant.map_err(|_| shutting_down())?,
            };
            if let Some(recheck) = recheck {
                recheck
                    .run(handle, planned, prepared, waiting.elapsed())
                    .await?;
            }
            grant
        }
    };
    let pipeline = tokio::select! {
        biased;
        _ = handle.cancel.cancelled() => return Err(handle.terminal_error()),
        _ = tokio::time::sleep_until(deadline) => return Err(handle.deadline_error()),
        pipeline = planned.admit() => pipeline?,
    };
    if !handle.start_running() {
        return Err(handle.terminal_error());
    }
    let _running = telemetry::Running::start();
    // Samples the plan's operators, if the query asked for it, until
    // execution ends here. Declared before the stream, it takes its last
    // sample after the stream is dropped, as a raced attempt's does.
    let _series;
    // The stream is declared after the grant, so it is dropped (stopping
    // every scan and exchange) before the slot and memory are released.
    let mut stream = planned.execute_admitted(pipeline)?;
    _series = planned.sample_series(&handle.meta.memory, "execution");
    loop {
        let next = tokio::select! {
            biased;
            _ = handle.cancel.cancelled() => return Err(handle.terminal_error()),
            _ = tokio::time::sleep_until(deadline) => return Err(handle.deadline_error()),
            next = stream.next() => next,
        };
        let batch = match next {
            None => return Ok(()),
            Some(Err(error)) => return Err(QueryError::from(error)),
            Some(Ok(batch)) => batch,
        };
        if batch.num_rows() == 0 {
            continue;
        }
        deliver(handle, sink, batch, deadline).await?;
    }
}

/// Publish one batch: count it, and send it to the reader or the spool.
async fn deliver(
    handle: &QueryHandle,
    sink: &mut ResultSink,
    batch: RecordBatch,
    deadline: tokio::time::Instant,
) -> Result<(), QueryError> {
    handle.record_batch(&batch);
    match sink {
        ResultSink::Channel(tx) => tokio::select! {
            biased;
            _ = handle.cancel.cancelled() => Err(handle.terminal_error()),
            _ = tokio::time::sleep_until(deadline) => Err(handle.deadline_error()),
            sent = tx.send(batch) => sent.map_err(|_| {
                QueryError::new(ErrorCode::Cancelled, "the query's results were discarded")
            }),
        },
        ResultSink::Spool(writer) => tokio::select! {
            biased;
            _ = handle.cancel.cancelled() => Err(handle.terminal_error()),
            _ = tokio::time::sleep_until(deadline) => Err(handle.deadline_error()),
            appended = writer.append(&batch) => appended,
        },
    }
}
