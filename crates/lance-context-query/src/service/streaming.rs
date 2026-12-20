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
use datafusion::physical_plan::metrics::{Metric, MetricValue, MetricsSet};
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{
    rewrite_distributed_plan_with_metrics, CompressionType, DistributedConfig, DistributedExec,
    DistributedExt, DistributedMetricsFormat, NetworkBoundaryExt, RouteTasksEvent,
    RouteTasksHandler, SessionStateBuilderExt, DISTRIBUTED_DATAFUSION_TASK_ID_LABEL,
};
use url::Url;

use super::handle::{ExecutionCounters, StageStats};
use super::pipeline::{PipelineAdmission, PipelineRoutes};
use super::routing::{Backend, DistributionInfo, ExecutionBackend, PlannedExecution, StageInfo};
use crate::codec::{task_window_filter, LanceQueryCodec};
use crate::distributed::{
    lance_desired_task_count, lance_scale_up_leaf_node, LanceDistributedConfig, LanceSessionOptions,
};
use crate::engine::PreparedQuery;
use crate::error::{ErrorCode, QueryError};
use crate::pool::NodePool;
use crate::resources::SPILL_HEADROOM_DIVISOR;
use crate::source::RuntimeFilterOptions;
use crate::worker::NodeWorker;

/// Exchange compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Compression {
    #[default]
    Lz4,
    Zstd,
    None,
}

impl std::str::FromStr for Compression {
    type Err = QueryError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "lz4" => Ok(Self::Lz4),
            "zstd" => Ok(Self::Zstd),
            "none" => Ok(Self::None),
            other => Err(QueryError::invalid_request(format!(
                "unknown exchange compression {other:?}; use lz4, zstd or none"
            ))),
        }
    }
}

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
}

impl TaskPlacements {
    fn new(owner: Url) -> Self {
        Self {
            owner,
            urls: Mutex::new(Vec::new()),
        }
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
    /// codec and worker, and `route` placing every stage's tasks.
    pub(crate) fn state(
        &self,
        prepared: &PreparedQuery,
        query_id: &str,
        route: impl RouteTasksHandler,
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
        let compression = match self.config.compression {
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
            .with_distributed_max_tasks_per_stage(self.config.max_tasks_per_stage)?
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
        let ready_workers = self.context.pool.ready_workers().len();
        let placements = Arc::new(TaskPlacements::new(self.context.self_url.clone()));
        let routes = Arc::new(PipelineRoutes::default());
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
        let state = self.context.state(prepared, query_id, route)?;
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
        let distribution = describe(&plan, ready_workers);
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
            stages.insert(stage.num(), stage.task_count());
        }
        Ok(TreeNodeRecursion::Continue)
    });
    DistributionInfo {
        distributed: plan_is_distributed(plan),
        stages: stages
            .into_iter()
            .map(|(stage, tasks)| StageInfo { stage, tasks })
            .collect(),
        ready_workers,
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
/// per stage, and the rows each stage's tasks produced. A plan that is not
/// distributed exchanged nothing.
///
/// Workers report a task's metrics once the coordinator lets go of the task,
/// so this is called after the plan's stream was dropped. `None` when some
/// task's metrics did not arrive within `wait` (a task that never started
/// reports nothing).
pub(crate) struct ExchangeProfile {
    pub shuffle_bytes: u64,
    pub stages: Vec<StageStats>,
    pub plan: Arc<dyn ExecutionPlan>,
    pub tasks: Vec<crate::history::TaskProfile>,
    pub truncated: bool,
}

pub(crate) async fn exchanged(
    plan: &Arc<dyn ExecutionPlan>,
    wait: Duration,
    task_limit: usize,
) -> Option<ExchangeProfile> {
    let Some(coordinator) = coordinator_of(plan) else {
        return Some(ExchangeProfile {
            shuffle_bytes: 0,
            stages: Vec::new(),
            plan: Arc::clone(plan),
            tasks: Vec::new(),
            truncated: false,
        });
    };
    let annotated = tokio::time::timeout(
        wait,
        rewrite_distributed_plan_with_metrics(coordinator, DistributedMetricsFormat::PerTask),
    )
    .await
    .ok()?
    .ok()?;
    let mut stages = BTreeMap::<usize, StageStats>::new();
    let mut tasks = Vec::new();
    let mut truncated = false;
    let _ = annotated.apply(|node| {
        let Some(boundary) = node.as_network_boundary() else {
            return Ok(TreeNodeRecursion::Continue);
        };
        let stage = boundary.input_stage();
        let read = node.metrics().unwrap_or_default();
        let bytes: u64 = per_task(&read, bytes_transferred).values().sum();
        let stats = stages.entry(stage.num()).or_insert_with(|| {
            let children = node.children();
            let head = children.first().copied();
            let mut rows = head.map(produced_rows).unwrap_or_default();
            let compute = head
                .map(|head| stage_metric(head, "elapsed_compute"))
                .unwrap_or_default();
            if task_limit > 0 {
                if let Some(head) = head {
                    let spill = stage_metric(head, "spilled_bytes");
                    let captured = stage
                        .task_count()
                        .min(task_limit.saturating_sub(tasks.len()));
                    truncated |= captured < stage.task_count();
                    for task in 0..captured {
                        let task = task.to_string();
                        tasks.push(crate::history::TaskProfile {
                            stage: stage.num(),
                            output_rows: rows.get(&task).copied(),
                            compute_nanos: compute.get(&task).copied(),
                            spill_bytes: spill.get(&task).copied(),
                            task,
                            // Boundary transfer labels name consumers, not
                            // necessarily this producer task. Keep it unknown.
                            exchange_bytes: None,
                            attempt: None,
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
            }
        });
        stats.shuffle_bytes += bytes;
        Ok(TreeNodeRecursion::Continue)
    });
    let total = stages.values().map(|stats| stats.shuffle_bytes).sum();
    Some(ExchangeProfile {
        shuffle_bytes: total,
        stages: stages.into_values().collect(),
        plan: annotated,
        tasks,
        truncated,
    })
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
    (value.name() == "bytes_transferred").then(|| value.as_usize() as u64)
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
    use datafusion::physical_plan::metrics::{Count, Label};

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
}
