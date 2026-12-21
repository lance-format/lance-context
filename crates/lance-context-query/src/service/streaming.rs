//! Distributed execution with streaming exchanges (DataFusion Distributed).
//!
//! The backend distributes the ordinary physical plan the routing decision
//! was made on: that plan is handed to DFD's planner as its input, DFD splits
//! it into stages at shuffle and merge points, sizes each stage (Lance scans
//! ask for tasks in proportion to their estimated bytes), and splits Lance
//! leaves into per-task fragment assignments. Tasks are placed on the pool's
//! ready members; the owner coordinates and reads its own tasks' output in
//! process. A plan whose every stage fits one task runs as one task on the
//! owner, and the decision reports that.
//!
//! The backend reserves the whole static graph before registering any task.
//! Placement rotates across ready members within their task capacities;
//! a stage of one task prefers the owner when it has capacity. Once a query
//! completes, its tasks' metrics give the bytes
//! each stage's consumers read over the network and the rows each task
//! produced.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use async_trait::async_trait;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::execution::context::QueryPlanner;
use datafusion::execution::memory_pool::{MemoryLimit, MemoryPool};
use datafusion::execution::{SessionState, SessionStateBuilder};
use datafusion::logical_expr::LogicalPlan;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::metrics::{Metric, MetricValue, MetricsSet};
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{
    rewrite_distributed_plan_with_metrics, CompressionType, DistributedConfig, DistributedExec,
    DistributedExt, DistributedMetricsFormat, NetworkBoundaryExt, NetworkBroadcastExec,
    NetworkCoalesceExec, NetworkShuffleExec, RouteTasksEvent, RouteTasksHandler,
    SessionStateBuilderExt, TaskKey, DISTRIBUTED_DATAFUSION_TASK_ID_LABEL,
};
use url::Url;

use super::handle::{BuildStats, ExchangeStats, ExecutionCounters, StageStats};
use super::pipeline::{PipelineAdmission, PipelineRoutes, TaskWorkers};
use super::routing::{Backend, DistributionInfo, ExecutionBackend, PlannedExecution, StageInfo};
use super::topology::StageCap;
use crate::codec::{task_window_filter, LanceQueryCodec};
use crate::cost::Boundary;
use crate::distributed::{
    lance_desired_task_count, lance_scale_up_leaf_node, LanceDistributedConfig, LanceSessionOptions,
};
use crate::engine::PreparedQuery;
use crate::error::{ErrorCode, QueryError};
use crate::pool::NodePool;
use crate::resources::SPILL_HEADROOM_DIVISOR;
use crate::source::RuntimeFilterOptions;
use crate::worker::NodeWorker;

pub use crate::distributed::Compression;

/// Settings of distributed streaming plans.
#[derive(Debug, Clone)]
pub struct StreamingConfig {
    /// Tasks one stage may use; 0 means the number of ready pool members.
    pub max_tasks_per_stage: usize,
    /// Sizing of distributed Lance scans.
    pub scan: LanceDistributedConfig,
    pub compression: Compression,
    /// Bytes a worker connection buffers before it stops pulling more
    /// (a soft limit: one message larger than the budget is still admitted).
    /// When the buffered messages wait for partitions nobody reads yet while
    /// another partition of the connection waits for data, the connection
    /// reads past this after 50 ms; every message stays charged to the
    /// query's memory pool. A query's connections buffer at most a sixteenth
    /// of the memory it may hold on the node, when that is less
    /// ([`connection_buffer_budget`]).
    pub connection_buffer_bytes: usize,
    /// Send the build side of small hash joins to every probe task instead
    /// of shuffling both sides.
    pub broadcast_joins: bool,
    /// Aggregate rows again above each hash repartition that feeds a network
    /// shuffle, so that a grouping that reduces its input shuffles fewer rows
    /// (DataFusion Distributed's partial reduce). It costs a pass over the
    /// rows when the grouping does not reduce them.
    pub partial_reduce: bool,
    /// Rows per batch that worker stages produce, and so per shuffled
    /// message; 0 means the query's batch size.
    pub shuffle_batch_size: usize,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            max_tasks_per_stage: 0,
            scan: LanceDistributedConfig::default(),
            compression: Compression::default(),
            connection_buffer_bytes: 64 * 1024 * 1024,
            broadcast_joins: true,
            partial_reduce: false,
            shuffle_batch_size: 0,
        }
    }
}

/// Bytes each worker connection of a query buffers: `configured`, and at
/// most a sixteenth of `memory`, the most the query may hold on the node.
/// Connection buffers cannot spill, and operators that can leave an eighth of
/// that memory to such reservations ([`crate::resources::QueryMemoryPool`]),
/// so under a small limit two connections' buffers fit beside a query's
/// spilling operators instead of one of them failing the query. The budget
/// is at least one byte: a connection that holds its budget waits for its
/// reader, so with none it would wait forever, while one byte still admits
/// a message of any size whenever the connection holds nothing.
fn connection_buffer_budget(configured: usize, memory: MemoryLimit) -> usize {
    let budget = match memory {
        MemoryLimit::Finite(limit) => configured.min(limit / (2 * SPILL_HEADROOM_DIVISOR)),
        MemoryLimit::Infinite | MemoryLimit::Unknown => configured,
    };
    budget.max(1)
}

/// Returns the plan it was created with, so DFD distributes exactly the plan
/// that was routed instead of planning the query again.
struct FixedPlanner(Arc<dyn ExecutionPlan>);

impl fmt::Debug for FixedPlanner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FixedPlanner")
    }
}

#[async_trait]
impl QueryPlanner for FixedPlanner {
    async fn create_physical_plan(
        &self,
        _logical_plan: &LogicalPlan,
        _session_state: &SessionState,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::clone(&self.0))
    }
}

/// Where one query's distributed tasks were placed.
#[derive(Debug)]
pub(crate) struct TaskPlacements {
    /// The owner's worker URL.
    owner: Url,
    /// One URL per placed task, in placement order.
    urls: Mutex<Vec<Url>>,
    /// The worker of each task, by stage and task number, as the task's
    /// registration named it.
    workers: Arc<TaskWorkers>,
}

impl TaskPlacements {
    fn new(owner: Url, workers: Arc<TaskWorkers>) -> Self {
        Self {
            owner,
            urls: Mutex::new(Vec::new()),
            workers,
        }
    }

    /// The worker of each registered task.
    pub(crate) fn workers(&self) -> &TaskWorkers {
        &self.workers
    }

    fn urls(&self) -> MutexGuard<'_, Vec<Url>> {
        self.urls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The tasks placed so far and how many of them run on other members.
    /// The bytes exchanged are not known from placements alone.
    pub(crate) fn counters(&self) -> ExecutionCounters {
        let urls = self.urls();
        ExecutionCounters {
            execution_tasks: urls.len() as u64,
            remote_execution_tasks: urls.iter().filter(|url| **url != self.owner).count() as u64,
            task_retries: 0,
            placement_waits: 0,
            recomputed_tasks: 0,
            shuffle_bytes: None,
            exchange: None,
            charged_output_bytes: None,
            stages: Vec::new(),
            adaptive: Vec::new(),
            adaptive_joins: Vec::new(),
            reused_stages: Vec::new(),
            cached_stages: Vec::new(),
            range_stages: Vec::new(),
            kept_range_windows: Vec::new(),
        }
    }
}

/// What the distributed backends share: the pool, this node's worker and
/// codec, and how distributed plans are made.
#[derive(Clone)]
pub(crate) struct PoolContext {
    pub(crate) pool: Arc<NodePool>,
    pub(crate) worker: NodeWorker,
    /// This node's worker URL, as the other members reach it.
    pub(crate) self_url: Url,
    pub(crate) codec: Arc<LanceQueryCodec>,
    pub(crate) config: StreamingConfig,
}

impl PoolContext {
    /// The session `prepared`'s distributed plan is made and runs in: the
    /// query's own session with DataFusion Distributed's planner (which
    /// distributes exactly the routed plan), the pool's members, this node's
    /// codec and worker, and `route` placing every stage's tasks. A stage
    /// runs at most `max_tasks_per_stage` tasks when given, and as this
    /// node is configured otherwise.
    pub(crate) fn state(
        &self,
        prepared: &PreparedQuery,
        query_id: &str,
        route: impl RouteTasksHandler,
        max_tasks_per_stage: Option<usize>,
    ) -> Result<SessionState, QueryError> {
        self.worker
            .register_query_memory(query_id, prepared.memory())?;
        let base = prepared.session().state();
        let options = base.config().options();
        let session = LanceSessionOptions {
            time_zone: options
                .execution
                .time_zone
                .clone()
                .unwrap_or_else(|| LanceSessionOptions::default().time_zone),
            query_id: query_id.to_string(),
        };
        // Workers' scans take runtime filters when the query's do.
        let runtime_filters = options
            .extensions
            .get::<RuntimeFilterOptions>()
            .cloned()
            .unwrap_or_default();
        let batch_size = match self.config.shuffle_batch_size {
            0 => options.execution.batch_size,
            rows => rows,
        };
        let compression = match self.exchange_compression(prepared) {
            Compression::Lz4 => Some(CompressionType::LZ4_FRAME),
            Compression::Zstd => Some(CompressionType::ZSTD),
            Compression::None => None,
        };
        let mut builder = SessionStateBuilder::new_from_existing(base)
            .with_query_planner(Arc::new(FixedPlanner(Arc::clone(prepared.physical_plan()))))
            .with_distributed_planner()
            .with_distributed_worker_resolver(self.pool.resolver())
            .with_distributed_channel_resolver(self.pool.channels().snapshot())
            .with_distributed_user_codec_arc(Arc::clone(&self.codec) as _)
            .with_distributed_desired_task_count_handler(lance_desired_task_count)
            .with_distributed_scale_up_leaf_node_handler(lance_scale_up_leaf_node)
            .with_distributed_local_worker_context(self.worker.local_context(self.self_url.clone()))
            .with_distributed_route_tasks_handler(route)
            .with_distributed_option_extension(session)
            .with_distributed_option_extension(runtime_filters)
            .with_distributed_max_tasks_per_stage(
                max_tasks_per_stage.unwrap_or(self.config.max_tasks_per_stage),
            )?
            .with_distributed_compression(compression)?
            .with_distributed_worker_connection_buffer_budget_bytes(connection_buffer_budget(
                self.config.connection_buffer_bytes,
                prepared.memory().memory_limit(),
            ))?
            .with_distributed_broadcast_joins(self.config.broadcast_joins)?
            .with_distributed_partial_reduce(self.config.partial_reduce)?
            // Worker stages produce batches of the coordinator's size unless
            // the shuffle's batch size is set.
            .with_distributed_shuffle_batch_size(batch_size)?;
        builder
            .config()
            .get_or_insert_default()
            .options_mut()
            .extensions
            .insert(self.config.scan.clone());
        Ok(builder.build())
    }

    /// How `prepared`'s exchanges compress their messages: as its request
    /// asks, or as this node, the query's owner, is configured.
    pub(crate) fn exchange_compression(&self, prepared: &PreparedQuery) -> Compression {
        prepared
            .exchange_compression()
            .unwrap_or(self.config.compression)
    }

    /// Distribute `prepared`'s plan in `state` for `backend`. A plan whose
    /// tasks would run a window aggregate with FILTER is refused: tasks run
    /// decoded plans, and DataFusion's plan encoding drops the clause
    /// ([`task_window_filter`]).
    pub(crate) async fn distribute(
        &self,
        prepared: &PreparedQuery,
        state: &SessionState,
        backend: Backend,
    ) -> Result<Arc<dyn ExecutionPlan>, QueryError> {
        let plan = state
            .query_planner()
            .create_physical_plan(prepared.logical_plan(), state)
            .await
            .map_err(|error| {
                let error = QueryError::from(error);
                if error.code == ErrorCode::Internal || error.code == ErrorCode::ExecutionFailed {
                    QueryError::new(
                        error.code,
                        format!("distributed planning failed: {}", error.message),
                    )
                } else {
                    error
                }
            })?;
        if let Some(window) = task_window_filter(&plan) {
            return Err(QueryError::new(
                ErrorCode::UnsupportedMode,
                format!(
                    "{backend} execution cannot run this query: the window aggregate {window} \
                     would run in a distributed task, and DataFusion 54's plan encoding drops \
                     the FILTER clause of a window aggregate; run the query in single or auto \
                     mode"
                ),
            ));
        }
        Ok(plan)
    }
}

/// Distributed execution across the pool's ready members.
pub struct StreamingBackend {
    context: PoolContext,
    /// Rotates the member that receives a stage's first task.
    next_worker: Arc<AtomicUsize>,
}

impl fmt::Debug for StreamingBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamingBackend")
            .field("node", &self.context.pool.self_id())
            .field("config", &self.context.config)
            .finish_non_exhaustive()
    }
}

impl StreamingBackend {
    /// `worker` is this node's worker, reachable by the other members at
    /// `self_url`; the owner reads its own tasks' output from it in process.
    pub fn new(
        pool: Arc<NodePool>,
        worker: NodeWorker,
        self_url: Url,
        codec: Arc<LanceQueryCodec>,
        config: StreamingConfig,
    ) -> Self {
        Self::from_context(PoolContext {
            pool,
            worker,
            self_url,
            codec,
            config,
        })
    }

    pub(crate) fn from_context(context: PoolContext) -> Self {
        Self {
            context,
            next_worker: Arc::new(AtomicUsize::new(0)),
        }
    }
}

#[async_trait]
impl ExecutionBackend for StreamingBackend {
    fn backend(&self) -> Backend {
        Backend::Streaming
    }

    async fn plan(
        &self,
        prepared: &PreparedQuery,
        query_id: &str,
    ) -> Result<PlannedExecution, QueryError> {
        self.plan_capped(prepared, query_id, None).await
    }

    /// Plan with `cap`, and keep the plan when it has the stages predicted
    /// for the cap. Otherwise the predictions the cap was chosen on do not
    /// hold, and the query is planned as routed (at most two plannings, of
    /// the same routed plan, reading no data).
    async fn plan_with(
        &self,
        prepared: &PreparedQuery,
        query_id: &str,
        cap: Option<&StageCap>,
    ) -> Result<PlannedExecution, QueryError> {
        if let Some(cap) = cap {
            match self
                .plan_capped(prepared, query_id, Some(cap.tasks_per_stage))
                .await
            {
                Ok(planned)
                    if planned
                        .distribution()
                        .is_some_and(|planned| planned.stages == cap.stages) =>
                {
                    return Ok(planned);
                }
                Ok(planned) => tracing::info!(
                    query = %query_id,
                    tasks_per_stage = cap.tasks_per_stage,
                    predicted = ?cap.stages,
                    planned = ?planned.distribution().map(|planned| &planned.stages),
                    "a streaming plan with a stage task cap does not have its predicted stages; \
                     planning it as routed"
                ),
                Err(error) => tracing::info!(
                    query = %query_id,
                    tasks_per_stage = cap.tasks_per_stage,
                    error = %error.message,
                    "a streaming plan with a stage task cap failed; planning it as routed"
                ),
            }
        }
        self.plan_capped(prepared, query_id, None).await
    }

    /// Plan with up to `cap`'s tasks per stage (as configured when that is
    /// one per ready member), and keep the plan only when it has `cap`'s
    /// stages.
    async fn plan_predicted(
        &self,
        prepared: &PreparedQuery,
        query_id: &str,
        cap: &StageCap,
    ) -> Result<Option<PlannedExecution>, QueryError> {
        let ready = self.context.pool.ready_workers().len();
        let tasks = (cap.tasks_per_stage < ready).then_some(cap.tasks_per_stage);
        let planned = self.plan_capped(prepared, query_id, tasks).await?;
        Ok(planned
            .distribution()
            .is_some_and(|planned| planned.stages == cap.stages)
            .then_some(planned))
    }
}

impl StreamingBackend {
    /// Plan `prepared` with at most `cap` tasks per stage, or as this node
    /// is configured.
    async fn plan_capped(
        &self,
        prepared: &PreparedQuery,
        query_id: &str,
        cap: Option<usize>,
    ) -> Result<PlannedExecution, QueryError> {
        let ready_workers = self.context.pool.ready_workers().len();
        let routes = Arc::new(PipelineRoutes::default());
        let placements = Arc::new(TaskPlacements::new(
            self.context.self_url.clone(),
            routes.workers(),
        ));
        let route = {
            let routes = Arc::clone(&routes);
            let placements = Arc::clone(&placements);
            move |event: RouteTasksEvent<'_>| {
                let result = routes.route(event.task_count);
                if let Ok(placement) = &result {
                    placements.urls().extend(placement.urls.iter().cloned());
                }
                Some(result)
            }
        };
        let state = self.context.state(prepared, query_id, route, cap)?;
        let state = SessionStateBuilder::new_from_existing(state)
            .with_distributed_channel_resolver(
                routes.channels(&self.context.pool.channels().snapshot()),
            )
            .build();
        if DistributedConfig::from_config_options(state.config().options())?.dynamic_task_count {
            return Err(QueryError::new(
                ErrorCode::UnsupportedMode,
                "streaming pipeline reservations require static stage task counts",
            ));
        }
        let plan = self
            .context
            .distribute(prepared, &state, Backend::Streaming)
            .await?;
        let mut distribution = describe(&plan, ready_workers);
        distribution.exchange_compression = distribution
            .distributed
            .then(|| self.context.exchange_compression(prepared));
        distribution.max_tasks_per_stage = cap;
        let admission = if distribution.distributed {
            Some(Arc::new(PipelineAdmission::new(
                &plan,
                Arc::clone(&self.context.pool),
                self.context.self_url.clone(),
                query_id,
                routes,
                Arc::clone(&self.next_worker),
            )?))
        } else {
            None
        };
        Ok(
            PlannedExecution::new(plan, state.task_ctx(), Some(distribution))
                .with_placements(placements)
                .with_pipeline_admission(admission),
        )
    }
}

/// The stages and task counts of a distributed plan.
pub fn describe(plan: &Arc<dyn ExecutionPlan>, ready_workers: usize) -> DistributionInfo {
    let mut stages = BTreeMap::new();
    let _ = plan.apply(|node| {
        if let Some(boundary) = node.as_network_boundary() {
            let stage = boundary.input_stage();
            let kind = if node.downcast_ref::<NetworkShuffleExec>().is_some() {
                Some(Boundary::Shuffle)
            } else if node.downcast_ref::<NetworkBroadcastExec>().is_some() {
                Some(Boundary::Broadcast)
            } else if node.downcast_ref::<NetworkCoalesceExec>().is_some() {
                Some(Boundary::Coalesce)
            } else {
                None
            };
            stages.insert(stage.num(), (stage.task_count(), kind));
        }
        Ok(TreeNodeRecursion::Continue)
    });
    DistributionInfo {
        distributed: plan_is_distributed(plan),
        stages: stages
            .into_iter()
            .map(|(stage, (tasks, boundary))| StageInfo {
                stage,
                tasks,
                boundary,
            })
            .collect(),
        ready_workers,
        exchange_compression: None,
        max_tasks_per_stage: None,
    }
}

fn plan_is_distributed(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let mut found = false;
    let _ = plan.apply(|node| {
        if node.downcast_ref::<DistributedExec>().is_some() {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

/// The `DistributedExec` that coordinates a plan, if the plan is distributed.
fn coordinator_of(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
    let mut found = None;
    let _ = plan.apply(|node| {
        if node.downcast_ref::<DistributedExec>().is_some() {
            found = Some(Arc::clone(node));
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

/// What the stages of an executed plan exchanged, read from its tasks'
/// metrics: the bytes their consumers read over the network, in total and
/// per stage, what exchanging them cost, and the rows each stage's tasks
/// produced. A plan that is not distributed exchanged nothing.
///
/// Workers report a task's metrics once the coordinator lets go of the task,
/// so this is called after the plan's stream was dropped. `None` when some
/// task's metrics did not arrive within `wait` (a task that never started
/// reports nothing).
pub(crate) struct ExchangeProfile {
    pub shuffle_bytes: u64,
    /// What the exchanges cost over all stages; `None` when a stage's is
    /// unknown.
    pub exchange: Option<ExchangeStats>,
    pub stages: Vec<StageStats>,
    pub plan: Arc<dyn ExecutionPlan>,
    pub tasks: Vec<crate::history::TaskProfile>,
    pub truncated: bool,
}

pub(crate) async fn exchanged(
    plan: &Arc<dyn ExecutionPlan>,
    wait: Duration,
    task_limit: usize,
    workers: &TaskWorkers,
) -> Option<ExchangeProfile> {
    let Some(coordinator) = coordinator_of(plan) else {
        return Some(ExchangeProfile {
            shuffle_bytes: 0,
            exchange: Some(ExchangeStats::default()),
            stages: Vec::new(),
            plan: Arc::clone(plan),
            tasks: Vec::new(),
            truncated: false,
        });
    };
    let annotated = tokio::time::timeout(
        wait,
        rewrite_distributed_plan_with_metrics(
            Arc::clone(&coordinator),
            DistributedMetricsFormat::PerTask,
        ),
    )
    .await
    .ok()?
    .ok()?;
    // Workers report the metrics of a whole task with those of its plan.
    let sent = coordinator
        .downcast_ref::<DistributedExec>()
        .map(|coordinator| sent_by_task(&coordinator.task_metrics()))
        .unwrap_or_default();
    let mut stages = BTreeMap::<usize, StageStats>::new();
    let mut exchanges = BTreeMap::<usize, Option<ExchangeTotals>>::new();
    let mut tasks = Vec::new();
    let mut truncated = false;
    let _ = annotated.apply(|node| {
        let Some(boundary) = node.as_network_boundary() else {
            return Ok(TreeNodeRecursion::Continue);
        };
        let stage = boundary.input_stage();
        let read = node.metrics().unwrap_or_default();
        let bytes: u64 = per_task(&read, bytes_transferred).values().sum();
        let received = received(&read);
        let exchange = exchanges
            .entry(stage.num())
            .or_insert_with(|| sent_by_stage(&sent, stage.num(), stage.task_count()));
        *exchange = exchange.zip(received).map(|(mut total, received)| {
            total.add(&received);
            total
        });
        let stats = stages.entry(stage.num()).or_insert_with(|| {
            let children = node.children();
            let head = children.first().copied();
            let mut rows = head.map(produced_rows).unwrap_or_default();
            let compute = head
                .map(|head| stage_metric(head, "elapsed_compute"))
                .unwrap_or_default();
            // Where each task ran, when every task's registration was seen.
            let placed = Some(workers.of_stage(stage.num()))
                .filter(|placed| placed.len() == stage.task_count());
            let joins = head.map(stage_joins).unwrap_or_default();
            let built_by_task = task_builds(&joins);
            if task_limit > 0 {
                if let Some(head) = head {
                    let spill = stage_metric(head, "spilled_bytes");
                    let captured = stage
                        .task_count()
                        .min(task_limit.saturating_sub(tasks.len()));
                    truncated |= captured < stage.task_count();
                    for task in 0..captured {
                        let sent = sent.get(&(stage.num(), task)).copied().flatten();
                        let built = (!joins.is_empty())
                            .then(|| built_by_task.get(&task).copied().unwrap_or_default());
                        tasks.push(crate::history::TaskProfile {
                            stage: stage.num(),
                            output_rows: rows.get(&task.to_string()).copied(),
                            compute_nanos: compute.get(&task.to_string()).copied(),
                            spill_bytes: spill.get(&task.to_string()).copied(),
                            task: task.to_string(),
                            // What the task sent, which its consumers'
                            // received bytes do not tell apart by producer.
                            exchange_bytes: sent.map(|sent| sent.bytes),
                            encode_nanos: sent.map(|sent| sent.encode_nanos),
                            send_wait_nanos: sent.map(|sent| sent.send_wait_nanos),
                            attempt: None,
                            worker: placed
                                .as_ref()
                                .and_then(|placed| placed.get(&task).cloned()),
                            builds: built.map(|built| built.builds),
                            build_bytes: built.map(|built| built.bytes),
                            build_nanos: built.map(|built| built.nanos),
                        });
                    }
                }
            }
            for task in 0..stage.task_count() {
                rows.entry(task.to_string()).or_insert(0);
            }
            let compute_ms = |nanos: u64| nanos / 1_000_000;
            StageStats {
                stage: stage.num(),
                tasks: stage.task_count(),
                planned_tasks: None,
                output_rows: rows.values().sum(),
                min_task_rows: rows.values().copied().min().unwrap_or(0),
                max_task_rows: rows.values().copied().max().unwrap_or(0),
                shuffle_bytes: 0,
                task_compute_ms: (!compute.is_empty())
                    .then(|| compute_ms(compute.values().fold(0, |a, b| a.saturating_add(*b)))),
                min_task_compute_ms: compute.values().copied().min().map(compute_ms),
                max_task_compute_ms: compute.values().copied().max().map(compute_ms),
                // Streaming tasks are streams the owner does not time.
                min_task_ms: None,
                max_task_ms: None,
                exchange: None,
                workers: placed.as_ref().map(|placed| worker_tasks(placed).len()),
                max_worker_tasks: placed
                    .as_ref()
                    .and_then(|placed| worker_tasks(placed).into_values().max()),
                builds: placed
                    .as_ref()
                    .filter(|_| !joins.is_empty())
                    .map(|placed| stage_builds(&joins, placed)),
            }
        });
        stats.shuffle_bytes += bytes;
        Ok(TreeNodeRecursion::Continue)
    });
    let mut total = Some(ExchangeTotals::default());
    for (stage, exchange) in &exchanges {
        if let Some(stats) = stages.get_mut(stage) {
            stats.exchange = exchange.map(|exchange| exchange.stats());
        }
        total = total.zip(*exchange).map(|(mut total, exchange)| {
            total.add(&exchange);
            total
        });
    }
    let shuffle_bytes = stages.values().map(|stats| stats.shuffle_bytes).sum();
    Some(ExchangeProfile {
        shuffle_bytes,
        exchange: total.map(|total| total.stats()),
        stages: stages.into_values().collect(),
        plan: annotated,
        tasks,
        truncated,
    })
}

/// Exchange costs as workers report them, in bytes and nanoseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ExchangeTotals {
    messages: u64,
    wire_bytes: u64,
    uncompressed_bytes: u64,
    sent_bytes: u64,
    encode_nanos: u64,
    send_wait_nanos: u64,
    decode_nanos: u64,
    receive_start_nanos: u64,
    receive_wait_nanos: u64,
    receive_paused_nanos: u64,
}

impl ExchangeTotals {
    fn add(&mut self, other: &Self) {
        let fields = [
            (&mut self.messages, other.messages),
            (&mut self.wire_bytes, other.wire_bytes),
            (&mut self.uncompressed_bytes, other.uncompressed_bytes),
            (&mut self.sent_bytes, other.sent_bytes),
            (&mut self.encode_nanos, other.encode_nanos),
            (&mut self.send_wait_nanos, other.send_wait_nanos),
            (&mut self.decode_nanos, other.decode_nanos),
            (&mut self.receive_start_nanos, other.receive_start_nanos),
            (&mut self.receive_wait_nanos, other.receive_wait_nanos),
            (&mut self.receive_paused_nanos, other.receive_paused_nanos),
        ];
        for (total, value) in fields {
            *total = total.saturating_add(value);
        }
    }

    /// Times are summed in nanoseconds and rounded down to milliseconds
    /// once.
    fn stats(&self) -> ExchangeStats {
        let ms = |nanos: u64| nanos / 1_000_000;
        ExchangeStats {
            compression: None,
            messages: self.messages,
            wire_bytes: self.wire_bytes,
            uncompressed_bytes: self.uncompressed_bytes,
            sent_bytes: self.sent_bytes,
            encode_ms: ms(self.encode_nanos),
            send_wait_ms: ms(self.send_wait_nanos),
            decode_ms: ms(self.decode_nanos),
            receive_start_ms: ms(self.receive_start_nanos),
            receive_wait_ms: ms(self.receive_wait_nanos),
            receive_paused_ms: ms(self.receive_paused_nanos),
        }
    }
}

/// What a network boundary's readers received and what reading it took,
/// over the tasks that reported it. `None` when a task counted received
/// bytes but not their uncompressed size, as a worker built before the
/// exchange metrics does.
fn received(read: &MetricsSet) -> Option<ExchangeTotals> {
    let by_task = |name: &str| per_task(read, |value| named(value, name));
    let total = |name: &str| {
        by_task(name)
            .values()
            .fold(0_u64, |total, value| total.saturating_add(*value))
    };
    let uncompressed = by_task("bytes_uncompressed");
    let wire = by_task("bytes_transferred");
    if wire.keys().any(|task| !uncompressed.contains_key(task)) {
        return None;
    }
    Some(ExchangeTotals {
        messages: total("msg_count"),
        wire_bytes: wire.values().sum(),
        uncompressed_bytes: uncompressed.values().sum(),
        decode_nanos: total("decode_time"),
        receive_start_nanos: total("receive_start_time"),
        receive_wait_nanos: total("receive_wait_time"),
        receive_paused_nanos: total("receive_paused_time"),
        ..Default::default()
    })
}

/// What one task reported for sending its partitions over Arrow Flight.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Sent {
    bytes: u64,
    encode_nanos: u64,
    send_wait_nanos: u64,
}

/// What each task reported for sending its partitions, by stage and task;
/// `None` for a task whose metrics do not say (a worker built before the
/// exchange metrics).
fn sent_by_task(tasks: &[(TaskKey, MetricsSet)]) -> BTreeMap<(usize, usize), Option<Sent>> {
    tasks
        .iter()
        .map(|(key, metrics)| {
            let value = |name: &str| {
                metrics
                    .iter()
                    .filter_map(|metric| named(metric.value(), name))
                    .reduce(u64::saturating_add)
            };
            let sent = value("bytes_sent").map(|bytes| Sent {
                bytes,
                encode_nanos: value("encode_time").unwrap_or(0),
                send_wait_nanos: value("send_wait_time").unwrap_or(0),
            });
            ((key.stage_id, key.task_number), sent)
        })
        .collect()
}

/// What the tasks of a stage sent, or `None` when one of them did not say.
fn sent_by_stage(
    sent: &BTreeMap<(usize, usize), Option<Sent>>,
    stage: usize,
    tasks: usize,
) -> Option<ExchangeTotals> {
    let mut total = ExchangeTotals::default();
    for task in 0..tasks {
        let sent = (*sent.get(&(stage, task))?)?;
        total.add(&ExchangeTotals {
            sent_bytes: sent.bytes,
            encode_nanos: sent.encode_nanos,
            send_wait_nanos: sent.send_wait_nanos,
            ..Default::default()
        });
    }
    Some(total)
}

fn stage_metric(head: &Arc<dyn ExecutionPlan>, name: &str) -> BTreeMap<String, u64> {
    let mut result = BTreeMap::new();
    let _ = head.apply(|node| {
        if node.is_network_boundary() {
            return Ok(TreeNodeRecursion::Jump);
        }
        let metrics = per_task(&node.metrics().unwrap_or_default(), |value| {
            (value.name() == name).then(|| value.as_usize() as u64)
        });
        for (task, count) in metrics {
            let total = result.entry(task).or_insert(0_u64);
            *total = total.saturating_add(count);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    result
}

/// The hash tables one hash join of a stage built, by task number.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct JoinBuilds {
    /// Whether each task builds the whole build side (collected; in a stage
    /// of several tasks, a broadcast one) rather than a table per partition.
    collected: bool,
    tasks: BTreeMap<usize, Built>,
}

/// The hash tables a task built: how many, their rows and bytes, and the
/// time building them took.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Built {
    builds: u64,
    rows: u64,
    bytes: u64,
    nanos: u64,
}

impl Built {
    fn add(&mut self, other: &Built) {
        self.builds = self.builds.saturating_add(other.builds);
        self.rows = self.rows.saturating_add(other.rows);
        self.bytes = self.bytes.saturating_add(other.bytes);
        self.nanos = self.nanos.saturating_add(other.nanos);
    }
}

/// The hash joins of the stage whose plan starts at `head` (not those of the
/// stages it reads), each with what its tasks built.
fn stage_joins(head: &Arc<dyn ExecutionPlan>) -> Vec<JoinBuilds> {
    let mut joins = Vec::new();
    let _ = head.apply(|node| {
        if node.is_network_boundary() {
            return Ok(TreeNodeRecursion::Jump);
        }
        if let Some(join) = node.downcast_ref::<HashJoinExec>() {
            let collected = matches!(join.partition_mode(), PartitionMode::CollectLeft);
            joins.push(join_builds(collected, &node.metrics().unwrap_or_default()));
        }
        Ok(TreeNodeRecursion::Continue)
    });
    joins
}

/// What each task built for one hash join, from the join's build metrics by
/// task and partition. A task builds a collected build side once, whichever
/// of its partitions polls it first: that partition counts the build's rows
/// and bytes, and each partition counts the time it waited for the build,
/// so the longest wait is the build's time. A partitioned build side is
/// built once per partition.
fn join_builds(collected: bool, metrics: &MetricsSet) -> JoinBuilds {
    let mut partitions = BTreeMap::<(usize, Option<usize>), Built>::new();
    for metric in metrics.iter() {
        let value = metric.value();
        let name = value.name();
        if !matches!(name, "build_input_rows" | "build_mem_used" | "build_time") {
            continue;
        }
        let Some(task) = task_label(metric).and_then(|task| task.parse::<usize>().ok()) else {
            continue;
        };
        let partition = partitions.entry((task, metric.partition())).or_default();
        let amount = value.as_usize() as u64;
        match name {
            "build_input_rows" => partition.rows = partition.rows.saturating_add(amount),
            "build_mem_used" => partition.bytes = partition.bytes.saturating_add(amount),
            _ => partition.nanos = partition.nanos.saturating_add(amount),
        }
    }
    let mut tasks = BTreeMap::<usize, Built>::new();
    for ((task, _), partition) in partitions {
        let built = u64::from(partition.rows > 0 || partition.bytes > 0 || partition.nanos > 0);
        let task = tasks.entry(task).or_default();
        task.rows = task.rows.saturating_add(partition.rows);
        task.bytes = task.bytes.saturating_add(partition.bytes);
        if collected {
            task.builds = task.builds.max(built);
            task.nanos = task.nanos.max(partition.nanos);
        } else {
            task.builds = task.builds.saturating_add(built);
            task.nanos = task.nanos.saturating_add(partition.nanos);
        }
    }
    JoinBuilds { collected, tasks }
}

/// What each task of a stage built for all of the stage's hash joins.
fn task_builds(joins: &[JoinBuilds]) -> BTreeMap<usize, Built> {
    let mut tasks = BTreeMap::<usize, Built>::new();
    for join in joins {
        for (task, built) in &join.tasks {
            tasks.entry(*task).or_default().add(built);
        }
    }
    tasks
}

/// How many tasks of a stage each worker ran, from the worker of each task.
fn worker_tasks(placed: &BTreeMap<usize, String>) -> BTreeMap<&str, usize> {
    let mut workers = BTreeMap::<&str, usize>::new();
    for worker in placed.values() {
        *workers.entry(worker.as_str()).or_default() += 1;
    }
    workers
}

/// What a stage's tasks built for its hash joins, given the worker of each
/// task, and which collected builds were repeated: for each join and worker,
/// the tasks on that worker that built the join's table there, less one.
/// Their bytes and time count all builds but the largest, at least what one
/// build of each table per worker would have saved.
fn stage_builds(joins: &[JoinBuilds], placed: &BTreeMap<usize, String>) -> BuildStats {
    let mut stats = BuildStats::default();
    let mut nanos = 0_u64;
    let mut repeated_nanos = 0_u64;
    for join in joins {
        let mut on_worker = BTreeMap::<&str, Vec<Built>>::new();
        for (task, built) in &join.tasks {
            stats.builds = stats.builds.saturating_add(built.builds);
            stats.rows = stats.rows.saturating_add(built.rows);
            stats.bytes = stats.bytes.saturating_add(built.bytes);
            nanos = nanos.saturating_add(built.nanos);
            if join.collected && built.builds > 0 {
                stats.collected = stats.collected.saturating_add(built.builds);
                if let Some(worker) = placed.get(task) {
                    on_worker.entry(worker.as_str()).or_default().push(*built);
                }
            }
        }
        for builds in on_worker.values() {
            let bytes = builds.iter().map(|built| built.bytes);
            let times = builds.iter().map(|built| built.nanos);
            stats.repeated = stats.repeated.saturating_add(builds.len() as u64 - 1);
            stats.repeated_bytes = stats
                .repeated_bytes
                .saturating_add(bytes.clone().sum::<u64>() - bytes.max().unwrap_or(0));
            repeated_nanos = repeated_nanos
                .saturating_add(times.clone().sum::<u64>() - times.max().unwrap_or(0));
        }
    }
    stats.ms = nanos / 1_000_000;
    stats.repeated_ms = repeated_nanos / 1_000_000;
    stats
}

/// The rows each task of a stage produced: the output rows of the topmost
/// node of the stage's plan that counts them (wrappers such as
/// `CooperativeExec` count none and pass every row through).
fn produced_rows(head: &Arc<dyn ExecutionPlan>) -> BTreeMap<String, u64> {
    let mut node = Arc::clone(head);
    loop {
        let rows = per_task(&node.metrics().unwrap_or_default(), output_rows);
        let children = node.children();
        if !rows.is_empty() || children.len() != 1 || node.is_network_boundary() {
            return rows;
        }
        let child = Arc::clone(children[0]);
        node = child;
    }
}

/// Bytes a network boundary's reader received.
fn bytes_transferred(value: &MetricValue) -> Option<u64> {
    named(value, "bytes_transferred")
}

/// The value of a metric called `name`: a count, bytes or nanoseconds.
fn named(value: &MetricValue, name: &str) -> Option<u64> {
    (value.name() == name).then(|| value.as_usize() as u64)
}

fn output_rows(value: &MetricValue) -> Option<u64> {
    match value {
        MetricValue::OutputRows(count) => Some(count.value() as u64),
        _ => None,
    }
}

/// The sum of the values `pick` selects, per task. Only metrics reported by
/// tasks (which carry the task label) count, so values a node measured on
/// the coordinator are never counted twice.
fn per_task(
    metrics: &MetricsSet,
    pick: impl Fn(&MetricValue) -> Option<u64>,
) -> BTreeMap<String, u64> {
    let mut values = BTreeMap::new();
    for metric in metrics.iter() {
        let Some(value) = pick(metric.value()) else {
            continue;
        };
        if let Some(task) = task_label(metric) {
            *values.entry(task.to_string()).or_default() += value;
        }
    }
    values
}

/// The task a metric was reported by. The coordinator appends the label
/// when it collects a task's metrics, so the last one is authoritative.
fn task_label(metric: &Metric) -> Option<&str> {
    metric
        .labels()
        .iter()
        .rev()
        .find(|label| label.name() == DISTRIBUTED_DATAFUSION_TASK_ID_LABEL)
        .map(|label| label.value())
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use datafusion::physical_plan::metrics::{Count, Gauge, Label, Time};

    use super::*;

    fn metric(value: MetricValue, labels: &[&str]) -> Arc<Metric> {
        let labels = labels
            .iter()
            .map(|task| Label::new(DISTRIBUTED_DATAFUSION_TASK_ID_LABEL, task.to_string()))
            .collect();
        Arc::new(Metric::new_with_labels(value, Some(0), labels))
    }

    fn rows(count: usize) -> MetricValue {
        let counter = Count::new();
        counter.add(count);
        MetricValue::OutputRows(counter)
    }

    fn count(name: &'static str, value: usize) -> MetricValue {
        let count = Count::new();
        count.add(value);
        MetricValue::Count {
            name: Cow::Borrowed(name),
            count,
        }
    }

    fn time(name: &'static str, nanos: u64) -> MetricValue {
        let time = Time::new();
        time.add_duration(Duration::from_nanos(nanos));
        MetricValue::Time {
            name: Cow::Borrowed(name),
            time,
        }
    }

    fn task(stage: usize, task: usize, metrics: Vec<MetricValue>) -> (TaskKey, MetricsSet) {
        let mut set = MetricsSet::new();
        for value in metrics {
            set.push(Arc::new(Metric::new(value, None)));
        }
        let key = TaskKey {
            query_id: uuid::Uuid::nil(),
            stage_id: stage,
            task_number: task,
        };
        (key, set)
    }

    #[test]
    fn connections_buffer_at_most_a_sixteenth_of_the_query_memory() {
        const MIB: usize = 1024 * 1024;
        let finite = MemoryLimit::Finite;
        assert_eq!(
            connection_buffer_budget(64 * MIB, finite(64 * MIB)),
            4 * MIB
        );
        // The configured budget, when it is the smaller one or the memory
        // is unbounded.
        assert_eq!(connection_buffer_budget(MIB, finite(64 * MIB)), MIB);
        assert_eq!(
            connection_buffer_budget(64 * MIB, finite(6 * 1024 * MIB)),
            64 * MIB
        );
        assert_eq!(
            connection_buffer_budget(64 * MIB, MemoryLimit::Infinite),
            64 * MIB
        );
        // Never zero, which would stop every connection.
        assert_eq!(connection_buffer_budget(64 * MIB, finite(15)), 1);
        assert_eq!(connection_buffer_budget(0, MemoryLimit::Infinite), 1);
    }

    #[test]
    fn only_metrics_reported_by_tasks_count() {
        let mut metrics = MetricsSet::new();
        // Measured on the coordinator itself: not counted.
        metrics.push(metric(rows(1000), &[]));
        metrics.push(metric(rows(3), &["0"]));
        metrics.push(metric(rows(4), &["0"]));
        metrics.push(metric(rows(5), &["1"]));
        // A label the worker set is superseded by the coordinator's.
        metrics.push(metric(rows(6), &["0", "2"]));
        let by_task = per_task(&metrics, output_rows);
        assert_eq!(
            by_task,
            BTreeMap::from([
                ("0".to_string(), 7),
                ("1".to_string(), 5),
                ("2".to_string(), 6),
            ])
        );
        assert!(per_task(&metrics, bytes_transferred).is_empty());
    }

    #[test]
    fn readers_report_what_they_received_over_their_tasks() {
        let mut read = MetricsSet::new();
        read.push(metric(count("bytes_transferred", 100), &["0"]));
        read.push(metric(count("bytes_uncompressed", 400), &["0"]));
        read.push(metric(count("msg_count", 2), &["0"]));
        read.push(metric(time("decode_time", 1_500_000), &["0"]));
        read.push(metric(time("receive_start_time", 2_000_000), &["0"]));
        read.push(metric(count("bytes_transferred", 50), &["1"]));
        read.push(metric(count("bytes_uncompressed", 60), &["1"]));
        read.push(metric(count("msg_count", 1), &["1"]));
        read.push(metric(time("decode_time", 1_600_000), &["1"]));
        read.push(metric(time("receive_wait_time", 999_999), &["1"]));
        read.push(metric(time("receive_paused_time", 4_000_000), &["1"]));
        // Measured on the coordinator itself: not counted.
        read.push(metric(count("bytes_transferred", 7), &[]));
        read.push(metric(time("decode_time", 9_000_000), &[]));
        let totals = received(&read).expect("every task reported its sizes");
        assert_eq!(
            totals,
            ExchangeTotals {
                messages: 3,
                wire_bytes: 150,
                uncompressed_bytes: 460,
                decode_nanos: 3_100_000,
                receive_start_nanos: 2_000_000,
                receive_wait_nanos: 999_999,
                receive_paused_nanos: 4_000_000,
                ..Default::default()
            }
        );
        // Nanoseconds are summed first: two tasks' 1.5 and 1.6 ms are 3 ms,
        // not 1 + 1.
        let stats = totals.stats();
        assert_eq!(
            (
                stats.decode_ms,
                stats.receive_wait_ms,
                stats.receive_paused_ms
            ),
            (3, 0, 4)
        );
        assert_eq!(stats.compression, None);
        // A task that counted received bytes but not their uncompressed size
        // ran a worker without the exchange metrics: the boundary's are
        // unknown rather than short.
        read.push(metric(count("bytes_transferred", 5), &["2"]));
        assert_eq!(received(&read), None);
        // A boundary that received nothing from any task received nothing.
        assert_eq!(
            received(&MetricsSet::new()),
            Some(ExchangeTotals::default())
        );
    }

    #[test]
    fn producers_report_what_they_sent_by_task() {
        let tasks = [
            task(
                1,
                0,
                vec![
                    count("bytes_sent", 1_000),
                    time("encode_time", 700_000),
                    time("send_wait_time", 300_000),
                    // Other task-level metrics do not count.
                    time("plan_executed_at", 5),
                ],
            ),
            task(
                1,
                1,
                vec![count("bytes_sent", 24), time("encode_time", 600_000)],
            ),
            // A worker without the exchange metrics.
            task(2, 0, vec![time("plan_executed_at", 5)]),
        ];
        let sent = sent_by_task(&tasks);
        assert_eq!(
            sent,
            BTreeMap::from([
                (
                    (1, 0),
                    Some(Sent {
                        bytes: 1_000,
                        encode_nanos: 700_000,
                        send_wait_nanos: 300_000,
                    })
                ),
                (
                    (1, 1),
                    Some(Sent {
                        bytes: 24,
                        encode_nanos: 600_000,
                        send_wait_nanos: 0,
                    })
                ),
                ((2, 0), None),
            ])
        );
        let stage = sent_by_stage(&sent, 1, 2).expect("both tasks reported");
        assert_eq!(
            (
                stage.sent_bytes,
                stage.stats().encode_ms,
                stage.send_wait_nanos
            ),
            (1_024, 1, 300_000)
        );
        assert_eq!(
            stage.wire_bytes, 0,
            "the producers do not know what arrived"
        );
        // A stage with a task that did not say, or whose metrics are
        // missing, is unknown.
        assert_eq!(sent_by_stage(&sent, 2, 1), None);
        assert_eq!(sent_by_stage(&sent, 1, 3), None);
        assert_eq!(sent_by_stage(&sent, 3, 0), Some(ExchangeTotals::default()));
    }

    #[test]
    fn exchange_totals_add_up_and_saturate() {
        let mut total = ExchangeTotals {
            messages: 1,
            wire_bytes: u64::MAX - 1,
            sent_bytes: 5,
            ..Default::default()
        };
        total.add(&ExchangeTotals {
            messages: 2,
            wire_bytes: 9,
            encode_nanos: 2_999_999,
            ..Default::default()
        });
        assert_eq!(
            total,
            ExchangeTotals {
                messages: 3,
                wire_bytes: u64::MAX,
                sent_bytes: 5,
                encode_nanos: 2_999_999,
                ..Default::default()
            }
        );
        assert_eq!(total.stats().encode_ms, 2);
    }

    /// The build metrics one partition of a task reported for a hash join.
    /// A partition that never polled the build adds no time (DataFusion
    /// records at least a nanosecond for each time it adds).
    fn build(task: usize, partition: usize, rows: usize, bytes: usize, nanos: u64) -> MetricsSet {
        let labels = || {
            vec![Label::new(
                DISTRIBUTED_DATAFUSION_TASK_ID_LABEL,
                task.to_string(),
            )]
        };
        let gauge = Gauge::new();
        gauge.add(bytes);
        let time = Time::new();
        if nanos > 0 {
            time.add_duration(Duration::from_nanos(nanos));
        }
        let mut set = MetricsSet::new();
        for value in [
            count("build_input_rows", rows),
            MetricValue::Gauge {
                name: Cow::Borrowed("build_mem_used"),
                gauge,
            },
            MetricValue::Time {
                name: Cow::Borrowed("build_time"),
                time,
            },
        ] {
            set.push(Arc::new(Metric::new_with_labels(
                value,
                Some(partition),
                labels(),
            )));
        }
        set
    }

    fn merged(sets: Vec<MetricsSet>) -> MetricsSet {
        let mut all = MetricsSet::new();
        for set in sets {
            for metric in set.iter() {
                all.push(Arc::clone(metric));
            }
        }
        all
    }

    fn placed(workers: &[(usize, &str)]) -> BTreeMap<usize, String> {
        workers
            .iter()
            .map(|(task, worker)| (*task, worker.to_string()))
            .collect()
    }

    const MS: u64 = 1_000_000;

    #[test]
    fn a_collected_build_side_is_built_once_per_task_and_repeated_per_worker() {
        // Four tasks of two partitions each: the partition that polls the
        // build first counts its rows and bytes, and both partitions count
        // the time they waited for it. Task 3's table is the largest.
        let mut sets = Vec::new();
        for task in 0..4 {
            let bytes = if task == 3 { 8192 } else { 4096 };
            let nanos = if task == 3 { 7 * MS } else { 5 * MS };
            sets.push(build(task, 0, 100, bytes, nanos));
            sets.push(build(task, 1, 0, 0, 4 * MS));
        }
        // What the coordinator measured itself carries no task label, and
        // other metrics of the join are not builds.
        let mut extra = MetricsSet::new();
        extra.push(Arc::new(Metric::new(count("build_input_rows", 9), Some(0))));
        extra.push(metric(rows(5), &["0"]));
        sets.push(extra);
        let join = join_builds(true, &merged(sets));
        assert_eq!(join.tasks.len(), 4);
        assert_eq!(
            join.tasks[&0],
            Built {
                builds: 1,
                rows: 100,
                bytes: 4096,
                nanos: 5 * MS,
            }
        );
        let joins = vec![join];
        // Two tasks on each worker: each worker built the table twice.
        let workers = placed(&[(0, "a"), (1, "a"), (2, "b"), (3, "b")]);
        assert_eq!(
            stage_builds(&joins, &workers),
            BuildStats {
                builds: 4,
                collected: 4,
                rows: 400,
                bytes: 3 * 4096 + 8192,
                ms: 22,
                repeated: 2,
                // All but the largest build on each worker.
                repeated_bytes: 4096 + 4096,
                repeated_ms: 5 + 5,
            }
        );
        assert_eq!(worker_tasks(&workers), BTreeMap::from([("a", 2), ("b", 2)]));
        // One task per worker repeats nothing.
        let spread = placed(&[(0, "a"), (1, "b"), (2, "c"), (3, "d")]);
        let stats = stage_builds(&joins, &spread);
        assert_eq!(
            (
                stats.builds,
                stats.repeated,
                stats.repeated_bytes,
                stats.repeated_ms
            ),
            (4, 0, 0, 0)
        );
        assert_eq!(task_builds(&joins)[&3].bytes, 8192);
    }

    #[test]
    fn a_partitioned_build_side_is_built_per_partition_and_never_repeated() {
        // Two tasks on one worker, with two partitions each. Partition 1 of
        // task 1 had no build rows but still built (an empty table); a
        // partition that reported nothing built nothing.
        let sets = vec![
            build(0, 0, 10, 1024, 2 * MS),
            build(0, 1, 20, 2048, 3 * MS),
            build(1, 0, 30, 1024, 2 * MS),
            build(1, 1, 0, 0, MS),
            build(1, 2, 0, 0, 0),
        ];
        let joins = vec![join_builds(false, &merged(sets))];
        assert_eq!(
            joins[0].tasks[&1],
            Built {
                builds: 2,
                rows: 30,
                bytes: 1024,
                nanos: 3 * MS,
            }
        );
        let workers = placed(&[(0, "a"), (1, "a")]);
        assert_eq!(
            stage_builds(&joins, &workers),
            BuildStats {
                builds: 4,
                collected: 0,
                rows: 60,
                bytes: 4096,
                ms: 8,
                ..Default::default()
            }
        );
        // With a collected join in the same stage, only its builds repeat.
        let mut both = joins.clone();
        both.push(join_builds(
            true,
            &merged(vec![build(0, 0, 5, 512, MS), build(1, 0, 5, 512, MS)]),
        ));
        let stats = stage_builds(&both, &workers);
        assert_eq!(
            (
                stats.builds,
                stats.collected,
                stats.repeated,
                stats.repeated_bytes
            ),
            (6, 2, 1, 512)
        );
        assert_eq!(task_builds(&both)[&0].builds, 3);
    }
}
