//! Execution modes, backends and the routing decision.
//!
//! The decision is made after catalog/version binding and ordinary physical
//! planning, before execution or any distributed rewrite. `auto` is a policy
//! that selects one of the backends; an explicitly requested mode is never
//! silently replaced by another one.
//!
//! The auto policy estimates the query's execution time on one documented
//! reference node with the cost model of [`crate::cost::model`] (scans,
//! operator work on estimated rows, serial work, spill and output) and
//! compares it with configurable thresholds: below
//! `single_max_estimated_seconds` (600 s by default) the query is a
//! `single` candidate, below `streaming_max_estimated_seconds` (3600 s) a
//! `streaming` candidate, and otherwise a `scales` candidate, which auto
//! runs in `scales` mode only when `auto_scales` is on (it streams
//! otherwise, and says so). The thresholds are starting heuristics to
//! calibrate, not measured crossover points. A candidate this node cannot
//! run (too few ready members, more state that cannot spill than the
//! memory budget admission gives such state, more spill than the spill
//! space left) gives way to the next feasible mode, and a mode estimated to finish before the
//! deadline is preferred to one that is not. When the ready members share
//! CPUs (`shared_cpus`, see [`crate::cost::cpus`]), the distributed
//! candidates are priced on the CPUs they share, and a distributed mode
//! estimated slower than one node runs the query on one node instead.
//! Every estimate has a plausible
//! range; `uncertainty` says which end of it auto routes on. Decisions
//! report the estimates, every candidate with its feasibility, the reasons
//! and warnings. Auto runs a query with a window aggregate with FILTER
//! locally: distributed tasks run decoded plans, which lose the clause
//! ([`crate::codec::window_filter`]).

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::{execute_stream, ExecutionPlan};

use super::admission::memory_budget;
use super::build::BuildFinalization;
use super::handle::{
    AdaptiveJoinStats, AdaptiveSplitStats, AdaptiveStats, CachedStageStats, ExchangeStats,
    ExecutionCounters, KeptRangeWindowStats, RangeStageStats, ReusedStageStats, StageStats,
};
use super::order::JoinOrderFinalization;
use super::parallelism::PartitionFinalization;
use super::streaming::{self, TaskPlacements};
use super::topology::{Finalization, StageCap};
use crate::codec::window_filter;
pub use crate::cost::ReferenceBudget;
use crate::cost::{
    Basis, Boundary, Committed, CpuSpread, Execution, MemoryEstimate, ModeCost, PlanCost,
    StageMemory, StageShape, TimeBreakdown,
};
use crate::distributed::Compression;
use crate::engine::PreparedQuery;
use crate::error::{ErrorCode, QueryError};
use crate::scales::{ScalesProgress, MAX_OUTPUT_PARTITIONS};
use crate::sql::StatementKind;

/// The execution mode a request asks for.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    /// Let the node choose a backend.
    #[default]
    Auto,
    /// Local DataFusion execution on the receiving node.
    Single,
    /// Distributed execution with streaming Arrow exchanges between nodes.
    Streaming,
    /// Staged distributed execution with materialized, retryable stages.
    Scales,
}

/// A backend that executes queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    Single,
    Streaming,
    Scales,
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Single => "single",
            Self::Streaming => "streaming",
            Self::Scales => "scales",
        })
    }
}

/// One stage of a distributed plan.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct StageInfo {
    pub stage: usize,
    pub tasks: usize,
    /// How its output reaches the stage that reads it, when the boundary
    /// is one DataFusion Distributed is known to plan.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub boundary: Option<Boundary>,
}

/// The shape of a distributed plan when the query starts.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DistributionInfo {
    /// Whether the plan exchanges data between tasks. A plan whose every
    /// stage fits one task runs as one task on the owner.
    pub distributed: bool,
    /// Stages below the owner's coordinating stage, with their task counts.
    pub stages: Vec<StageInfo>,
    /// Pool members tasks could be placed on when the query was planned.
    pub ready_workers: usize,
    /// How the query's streaming exchanges compress their messages, when it
    /// has any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exchange_compression: Option<Compression>,
    /// The most tasks one stage could run, when the query's topology took
    /// fewer than one per ready member (see [`super::topology`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tasks_per_stage: Option<usize>,
}

/// A query planned for one backend, ready to execute.
pub struct PlannedExecution {
    plan: Arc<dyn ExecutionPlan>,
    task_ctx: Arc<TaskContext>,
    distribution: Option<DistributionInfo>,
    placements: Option<Arc<TaskPlacements>>,
    staged: Option<Arc<ScalesProgress>>,
    pipeline: Option<Arc<super::pipeline::PipelineAdmission>>,
    history: Option<Arc<crate::history::Recorder>>,
}

impl PlannedExecution {
    pub fn new(
        plan: Arc<dyn ExecutionPlan>,
        task_ctx: Arc<TaskContext>,
        distribution: Option<DistributionInfo>,
    ) -> Self {
        Self {
            plan,
            task_ctx,
            distribution,
            placements: None,
            staged: None,
            pipeline: None,
            history: None,
        }
    }

    /// Record where the plan's distributed tasks are placed.
    pub(crate) fn with_placements(mut self, placements: Arc<TaskPlacements>) -> Self {
        self.placements = Some(placements);
        self
    }

    pub(crate) fn with_pipeline_admission(
        mut self,
        pipeline: Option<Arc<super::pipeline::PipelineAdmission>>,
    ) -> Self {
        self.pipeline = pipeline;
        self
    }

    /// Record the progress of a staged plan's tasks and stages.
    pub(crate) fn with_scales_progress(mut self, progress: Arc<ScalesProgress>) -> Self {
        self.staged = Some(progress);
        self
    }

    /// Keep the query's samples and history in `history`. A streaming plan's
    /// tasks are then sampled where they run, when the query asked for
    /// samples ([`Self::collect_stream_samples`]).
    pub(crate) fn attach_history(&mut self, history: Arc<crate::history::Recorder>) {
        if let Some(progress) = &self.staged {
            progress.attach_history(&history);
        }
        if let (Some(pipeline), Some(sampling)) = (&self.pipeline, history.task_sampling()) {
            pipeline.arm_samples(sampling, Arc::clone(&history));
        }
        self.history = Some(history);
    }

    /// Execute `planned`, the query planned again before it started, instead:
    /// it records to this plan's history.
    pub(crate) fn replace(&mut self, mut planned: PlannedExecution) {
        if let Some(history) = self.history.take() {
            planned.attach_history(history);
        }
        *self = planned;
    }

    pub(crate) fn record_history_profile(&self) {
        if let Some(history) = &self.history {
            history.profile(&self.plan, Vec::new(), false);
        }
    }

    /// Where the tasks ran and, once every task's metrics arrived (waiting
    /// at most `wait` for them), what they exchanged. Call after the plan's
    /// stream ended.
    pub(crate) async fn counters(&self, wait: Duration) -> ExecutionCounters {
        if let Some(progress) = &self.staged {
            return staged_counters(progress);
        }
        match &self.placements {
            None => ExecutionCounters::local(),
            Some(placements) => {
                let mut counters = placements.counters();
                let task_limit = self
                    .history
                    .as_ref()
                    .map_or(0, |history| history.task_limit());
                if let Some(profile) =
                    streaming::exchanged(&self.plan, wait, task_limit, placements.workers()).await
                {
                    counters.shuffle_bytes = Some(profile.shuffle_bytes);
                    counters.exchange = profile.exchange.map(|exchange| ExchangeStats {
                        compression: self
                            .distribution
                            .as_ref()
                            .and_then(|distribution| distribution.exchange_compression),
                        ..exchange
                    });
                    counters.stages = profile.stages;
                    if let Some(history) = &self.history {
                        for stage in &counters.stages {
                            history.event(
                                crate::history::EventKind::StageFinished,
                                Some(stage.stage),
                                None,
                                None,
                                None,
                            );
                        }
                        for task in &profile.tasks {
                            history.event(
                                crate::history::EventKind::TaskFinished,
                                Some(task.stage),
                                task.task.parse().ok(),
                                None,
                                None,
                            );
                        }
                        history.profile(&profile.plan, profile.tasks, profile.truncated);
                    }
                }
                counters
            }
        }
    }

    /// Keep the samples the members took of the plan's streaming tasks in
    /// the query's history, waiting at most `wait` for them. Call after the
    /// plan's stream ended, whether or not the query succeeded.
    pub(crate) async fn collect_stream_samples(&self, wait: Duration) {
        if let Some(pipeline) = &self.pipeline {
            pipeline.collect_samples(wait).await;
        }
    }

    /// Where the tasks ran, without waiting for task metrics (for queries
    /// that did not complete).
    pub(crate) fn placement_counters(&self) -> ExecutionCounters {
        if let Some(progress) = &self.staged {
            return staged_counters(progress);
        }
        match &self.placements {
            None => ExecutionCounters::local(),
            Some(placements) => placements.counters(),
        }
    }

    /// Add `(plan_type, plan)` rows after an `EXPLAIN ANALYZE` plan's own.
    pub(crate) fn append_rows(mut self, rows: &[(String, String)]) -> Result<Self, QueryError> {
        self.plan = Arc::new(super::explain::AppendRowsExec::try_new(self.plan, rows)?);
        Ok(self)
    }

    /// Replace the rows [`Self::append_rows`] added after an `EXPLAIN
    /// ANALYZE` plan's own.
    pub(crate) fn replace_rows(&mut self, rows: &[(String, String)]) -> Result<(), QueryError> {
        let Some(appended) = self.plan.downcast_ref::<super::explain::AppendRowsExec>() else {
            return Ok(());
        };
        let input = Arc::clone(appended.input());
        self.plan = Arc::new(super::explain::AppendRowsExec::try_new(input, rows)?);
        Ok(())
    }

    /// The plan that executes.
    pub fn plan(&self) -> &Arc<dyn ExecutionPlan> {
        &self.plan
    }

    /// Sample the operators of the plan, which executes for `reason`, until
    /// the guard is dropped, when the query asked for samples. `memory` is
    /// the query's view of the node's pool.
    pub(crate) fn sample_series(
        &self,
        memory: &Arc<crate::resources::QueryMemoryPool>,
        reason: impl Into<String>,
    ) -> Option<crate::history::SeriesGuard> {
        let history = self.history.as_ref()?;
        let probe = crate::history::Probe::new(
            Arc::clone(memory.node()),
            Arc::clone(memory) as Arc<dyn datafusion::execution::memory_pool::MemoryPool>,
            Arc::clone(&self.task_ctx.runtime_env().disk_manager),
        );
        crate::history::SeriesGuard::start(history, &self.plan, probe, reason.into())
    }

    pub fn distribution(&self) -> Option<&DistributionInfo> {
        self.distribution.as_ref()
    }

    /// Start executing, streaming batches in the plan's output order.
    pub fn execute(&self) -> Result<SendableRecordBatchStream, QueryError> {
        if let Some(pipeline) = &self.pipeline {
            return Ok(pipeline.execute(Arc::clone(&self.plan), Arc::clone(&self.task_ctx)));
        }
        execute_stream(Arc::clone(&self.plan), Arc::clone(&self.task_ctx)).map_err(QueryError::from)
    }

    /// QueryService includes all pipeline capacity waiting in queue time.
    /// The public synchronous helper retains its lazy admission behavior.
    pub(super) async fn admit(
        &self,
    ) -> Result<Option<super::pipeline::ActivePipeline>, QueryError> {
        match &self.pipeline {
            Some(pipeline) => pipeline.acquire().await.map(Some),
            None => Ok(None),
        }
    }

    pub(super) fn execute_admitted(
        &self,
        pipeline: Option<super::pipeline::ActivePipeline>,
    ) -> Result<SendableRecordBatchStream, QueryError> {
        if let Some(pipeline) = pipeline {
            pipeline.execute(Arc::clone(&self.plan), Arc::clone(&self.task_ctx))
        } else {
            execute_stream(Arc::clone(&self.plan), Arc::clone(&self.task_ctx))
                .map_err(QueryError::from)
        }
    }
}

/// What a staged query's tasks did: every attempt, and the stages committed
/// so far with the bytes they wrote to the intermediate storage.
fn staged_counters(progress: &ScalesProgress) -> ExecutionCounters {
    let progress = progress.snapshot();
    let stages: Vec<StageStats> = progress
        .stages
        .iter()
        .map(|stage| StageStats {
            stage: stage.stage,
            tasks: stage.tasks,
            planned_tasks: (stage.planned_tasks != stage.tasks).then_some(stage.planned_tasks),
            output_rows: stage.rows,
            min_task_rows: stage.min_task_rows,
            max_task_rows: stage.max_task_rows,
            shuffle_bytes: stage.bytes,
            task_compute_ms: stage.task_compute_ms,
            min_task_compute_ms: stage.min_task_compute_ms,
            max_task_compute_ms: stage.max_task_compute_ms,
            min_task_ms: stage.min_task_ms,
            max_task_ms: stage.max_task_ms,
            exchange: None,
            // Not measured for staged tasks.
            workers: None,
            max_worker_tasks: None,
            builds: None,
        })
        .collect();
    ExecutionCounters {
        execution_tasks: progress.attempts,
        remote_execution_tasks: progress.remote_attempts,
        task_retries: progress.retries,
        placement_waits: progress.placement_waits,
        recomputed_tasks: progress.recomputed_tasks,
        shuffle_bytes: Some(stages.iter().map(|stage| stage.shuffle_bytes).sum()),
        exchange: None,
        charged_output_bytes: Some(progress.charged_output_bytes),
        stages,
        adaptive: progress
            .decisions
            .iter()
            .map(|decision| AdaptiveStats {
                stage: decision.stage,
                decision: decision.reason.as_str(),
                planned_tasks: decision.planned_tasks,
                tasks: decision.tasks,
                input_bytes: decision.input_bytes,
                max_task_input_bytes: decision.max_task_input_bytes,
                splits: decision
                    .splits
                    .iter()
                    .map(|split| AdaptiveSplitStats {
                        planned_task: split.planned_task,
                        input_stage: split.input,
                        parts: split.parts,
                        input_bytes: split.input_bytes,
                        median_bytes: split.median_bytes,
                        max_part_bytes: split.max_part_bytes,
                    })
                    .collect(),
            })
            .collect(),
        adaptive_joins: progress
            .joins
            .iter()
            .map(|join| AdaptiveJoinStats {
                stage: join.stage,
                join: join.join,
                join_type: join.join_type.to_string(),
                decision: join.reason.as_str(),
                build_bytes: join.build_bytes,
                probe_bytes: join.probe_bytes,
            })
            .collect(),
        reused_stages: progress
            .reused
            .iter()
            .map(|reused| ReusedStageStats {
                stage: reused.stage,
                reuses: reused.reuses,
            })
            .collect(),
        cached_stages: progress
            .cached
            .iter()
            .map(|cached| CachedStageStats {
                stage: cached.stage,
                outcome: cached.outcome.as_str(),
                waited: cached.waited,
            })
            .collect(),
        range_stages: progress
            .ranges
            .iter()
            .map(|decision| RangeStageStats {
                stage: decision.stage,
                ranges: decision.ranges,
                split_points: decision.split_points,
                sampled_rows: decision.sampled_rows,
                failed: decision.failed,
            })
            .collect(),
        kept_range_windows: progress
            .kept_windows
            .iter()
            .map(|kept| KeptRangeWindowStats {
                stage: kept.stage,
                ranges: kept.ranges,
                one_range_bytes: kept.one_range_bytes,
                planned_head_bytes: kept.planned_head_bytes,
                memory_share_bytes: kept.share_bytes,
            })
            .collect(),
    }
}

/// Executes prepared queries in one mode.
#[async_trait]
pub trait ExecutionBackend: fmt::Debug + Send + Sync {
    fn backend(&self) -> Backend;

    /// Plan `prepared` for this backend. Errors fail the submission.
    async fn plan(
        &self,
        prepared: &PreparedQuery,
        query_id: &str,
    ) -> Result<PlannedExecution, QueryError>;

    /// Plan `prepared` with at most `cap`'s tasks in each stage, when the
    /// backend distributes plans and routing chose a cap for the query (see
    /// [`super::topology`]); as [`ExecutionBackend::plan`] otherwise.
    async fn plan_with(
        &self,
        prepared: &PreparedQuery,
        query_id: &str,
        cap: Option<&StageCap>,
    ) -> Result<PlannedExecution, QueryError> {
        let _ = cap;
        self.plan(prepared, query_id).await
    }

    /// Plan `prepared` with up to `cap`'s tasks in each stage, and return
    /// the plan only when it has the stages predicted for it: `None` when
    /// it does not, or when the backend does not distribute plans.
    async fn plan_predicted(
        &self,
        prepared: &PreparedQuery,
        query_id: &str,
        cap: &StageCap,
    ) -> Result<Option<PlannedExecution>, QueryError> {
        let _ = (prepared, query_id, cap);
        Ok(None)
    }
}

/// Local DataFusion execution.
#[derive(Debug, Default)]
pub struct SingleBackend;

#[async_trait]
impl ExecutionBackend for SingleBackend {
    fn backend(&self) -> Backend {
        Backend::Single
    }

    async fn plan(
        &self,
        prepared: &PreparedQuery,
        _query_id: &str,
    ) -> Result<PlannedExecution, QueryError> {
        Ok(PlannedExecution::new(
            Arc::clone(prepared.physical_plan()),
            prepared.session().task_ctx(),
            None,
        ))
    }
}

/// Which end of an uncertain estimate `auto` routes on.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum UncertaintyPolicy {
    /// The expected value.
    #[default]
    Expected,
    /// The low end of the plausible range: a query moves to a costlier mode
    /// only when even its best case needs it.
    Low,
    /// The high end: a query moves to the mode its worst case needs.
    High,
}

impl UncertaintyPolicy {
    /// The end of an estimate's range this policy uses.
    pub(crate) fn pick(self, expected: f64, low: f64, high: f64) -> f64 {
        match self {
            Self::Expected => expected,
            Self::Low => low,
            Self::High => high,
        }
    }
}

impl fmt::Display for UncertaintyPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Expected => "expected",
            Self::Low => "low",
            Self::High => "high",
        })
    }
}

impl std::str::FromStr for UncertaintyPolicy {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "expected" => Ok(Self::Expected),
            "low" => Ok(Self::Low),
            "high" => Ok(Self::High),
            other => Err(format!(
                "unknown uncertainty policy {other:?}: expected, low or high"
            )),
        }
    }
}

/// The auto routing policy.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct RoutingPolicy {
    /// Queries estimated below this many seconds on the reference node run
    /// in `single` mode.
    pub single_max_estimated_seconds: f64,
    /// Queries estimated at or above this many seconds are `scales`
    /// candidates; below it (and at or above the single threshold),
    /// `streaming` candidates.
    pub streaming_max_estimated_seconds: f64,
    /// The backend auto selects when the estimate is unknown. A node
    /// without intermediate storage streams instead of `scales`.
    pub unknown_estimate: Backend,
    /// Whether auto runs `scales` candidates in `scales` mode (three-way
    /// routing). Otherwise they stream, and the decision says so.
    pub auto_scales: bool,
    /// Which end of an uncertain estimate auto compares with the thresholds,
    /// the memory pool and the deadline.
    pub uncertainty: UncertaintyPolicy,
    pub reference: ReferenceBudget,
    /// Stage task caps a streaming query's topology is chosen among, the
    /// routed one (one task per ready member) included (see
    /// [`super::topology`]); 1 plans every streaming query as routed.
    pub topology_candidates: usize,
    /// Hash join plans a streaming query's build strategy is chosen among,
    /// the routed one included (see [`super::build`]); 1 plans every
    /// streaming query's joins as routed.
    pub build_candidates: usize,
    /// The largest build side, in estimated bytes, another plan may collect
    /// into one hash table in every task that reads it (see
    /// [`super::build`]).
    pub build_collect_max_bytes: u64,
    /// Orders a streaming query's trees of inner joins are chosen among,
    /// the routed one included (see [`super::order`]); 1 joins every
    /// streaming query's inputs in the order DataFusion plans them.
    pub order_candidates: usize,
    /// Whether distributed candidates are priced on the CPUs the ready
    /// members report they share (see [`crate::cost::cpus`]), and auto
    /// runs on one node a query a distributed mode is estimated slower at;
    /// otherwise every member is priced as a reference node of its own.
    pub shared_cpus: bool,
    /// Whether a streaming query's tasks on members that share CPUs plan
    /// with the partitions the CPUs granted to each allow, when that is
    /// fewer than the query's (see [`super::parallelism`]).
    pub granted_partitions: bool,
}

impl Default for RoutingPolicy {
    fn default() -> Self {
        Self {
            single_max_estimated_seconds: 600.0,
            streaming_max_estimated_seconds: 3600.0,
            unknown_estimate: Backend::Single,
            auto_scales: false,
            uncertainty: UncertaintyPolicy::Expected,
            reference: ReferenceBudget::default(),
            topology_candidates: 3,
            build_candidates: 3,
            build_collect_max_bytes: 256 * 1024 * 1024,
            order_candidates: 1,
            shared_cpus: true,
            granted_partitions: false,
        }
    }
}

impl RoutingPolicy {
    pub fn validate(&self) -> Result<(), QueryError> {
        let finite_positive = |value: f64| value.is_finite() && value > 0.0;
        if !(finite_positive(self.single_max_estimated_seconds)
            && finite_positive(self.streaming_max_estimated_seconds)
            && self.single_max_estimated_seconds <= self.streaming_max_estimated_seconds)
        {
            return Err(QueryError::invalid_request(
                "routing thresholds must be positive, with the single threshold at most the \
                 streaming threshold",
            ));
        }
        if let Some(problem) = self.reference.invalid() {
            return Err(QueryError::invalid_request(problem));
        }
        if self.unknown_estimate == Backend::Scales && !self.auto_scales {
            return Err(QueryError::invalid_request(
                "scales can be the fallback for unknown estimates only when auto selects scales",
            ));
        }
        if self.topology_candidates == 0 {
            return Err(QueryError::invalid_request(
                "a streaming query's topology needs at least one candidate, the routed one",
            ));
        }
        if self.build_candidates == 0 {
            return Err(QueryError::invalid_request(
                "a streaming query's hash join builds need at least one candidate, the routed \
                 one",
            ));
        }
        if self.order_candidates == 0 {
            return Err(QueryError::invalid_request(
                "a streaming query's join order needs at least one candidate, the routed one",
            ));
        }
        Ok(())
    }
}

/// The estimates behind a routing decision.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct RoutingEstimate {
    /// Expected execution seconds on one reference node; absent when a
    /// scan's size is unknown.
    pub single_node_seconds: Option<f64>,
    /// The plausible range of `single_node_seconds`: with every row
    /// estimate at the low, or the high, end of its own range.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub low_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub high_seconds: Option<f64>,
    /// Where the expected single-node seconds go.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub breakdown: Option<TimeBreakdown>,
    /// The state a single-node execution holds at its peak (expected).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory: Option<MemoryEstimate>,
    /// Rows the query is estimated to return.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_rows: Option<f64>,
    /// Bytes the plan's hash repartitions move (expected), which
    /// distributed modes exchange between members, and how many there are.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exchange_bytes: Option<f64>,
    pub exchanges: usize,
    /// Stored bytes and rows the scans read.
    pub scan_bytes: Option<u64>,
    pub scan_rows: Option<u64>,
    /// Joins, aggregations, sorts and windows in the plan.
    pub heavy_operators: usize,
    /// What the estimate covers, and the heuristics it rests on.
    pub basis: String,
}

/// One mode a query could run in, as routing weighed it.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Candidate {
    pub mode: Backend,
    /// Pool members the estimate spreads the query over.
    pub workers: usize,
    /// Expected seconds in this mode, and their plausible range.
    pub seconds: f64,
    pub low_seconds: f64,
    pub high_seconds: f64,
    /// Bytes per member that cannot spill, and bytes per member that
    /// spill, at the end of the range the policy routes on.
    pub required_bytes: f64,
    pub spill_bytes: f64,
    /// One node: what its memory pool reserves at the same end of the
    /// range, counting the rows runtime filters are sure to remove and hash
    /// join builds as they are reserved, which decides whether it fits.
    /// `required_bytes` and `spill_bytes` leave both out, as the single-node
    /// reference does.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reserved_memory: Option<MemoryEstimate>,
    /// Distributed modes: what the owner and the busiest other member hold,
    /// from the stages the plan would run in, at the same end of the range.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory: Option<StageMemory>,
    /// The state that cannot spill each member may hold: seven eighths of
    /// the smaller of its memory pool and the query's memory limit, when
    /// either is bounded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_bytes: Option<f64>,
    /// Scales: what the query may write to intermediate storage, which
    /// `memory.committed` estimates.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_limits: Option<OutputLimits>,
    /// Why the mode cannot run the query here; absent when it can.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub infeasible: Option<String>,
}

impl Candidate {
    /// State per member that cannot spill, as admission holds it: for one
    /// node, what its memory pool reserves (`reserved_memory`), which also
    /// decides whether it fits; otherwise `required_bytes`.
    pub fn admitted_bytes(&self) -> f64 {
        self.reserved_memory
            .as_ref()
            .map_or(self.required_bytes, |reserved| reserved.required_bytes)
    }
}

/// Which mode a query runs in, and why.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct RoutingDecision {
    /// The mode the request asked for.
    pub requested: ExecutionMode,
    /// The backend that runs the query.
    pub mode: Backend,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimate: Option<RoutingEstimate>,
    /// The modes this node could run the query in, with their estimates.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub candidates: Vec<Candidate>,
    /// What the estimates expect to go wrong in the selected mode: running
    /// out of memory or spill space, or passing the deadline.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// The distributed plan's shape, for distributed backends.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distribution: Option<DistributionInfo>,
    /// How the query waits to run on its owner (see
    /// [`super::admission`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub admission: Option<super::admission::Admitted>,
    /// How a streaming query's topology was chosen for the task slots of
    /// the ready members (see [`super::topology`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub topology: Option<Finalization>,
    /// The order a streaming query joins its inputs in, chosen for its
    /// topology (see [`super::order`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub join_order: Option<JoinOrderFinalization>,
    /// How a streaming query's hash joins build, chosen for its topology
    /// and the members' memory (see [`super::build`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub build: Option<BuildFinalization>,
    /// How many partitions a streaming query's tasks run, chosen for the
    /// CPUs granted to each (see [`super::parallelism`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub partitions: Option<PartitionFinalization>,
    /// How the ready members share CPUs, when they do and distributed
    /// candidates were priced on them (see [`crate::cost::cpus`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpus: Option<CpuSpread>,
}

/// What a staged query may write to intermediate storage, as this node's
/// staged execution is configured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct OutputLimits {
    /// Data and index bytes one task attempt may write
    /// (`SQL_SCALES_TASK_OUTPUT_LIMIT_BYTES`). Each member enforces its
    /// own; they are assumed to have this node's.
    pub task_bytes: u64,
    /// Bytes all the query's writes may take, its failed attempts' included
    /// (`SQL_SCALES_QUERY_OUTPUT_LIMIT_BYTES`).
    pub query_bytes: u64,
    /// Attempts each task gets (`SQL_SCALES_TASK_ATTEMPTS`).
    pub task_attempts: u32,
}

/// What a node can execute when a query is routed.
#[derive(Debug, Clone, Copy)]
pub struct Capacity<'a> {
    /// Whether this node has a streaming backend.
    pub streaming: bool,
    /// Whether this node has a staged (`scales`) backend.
    pub scales: bool,
    /// Pool members, this node included, ready to run tasks.
    pub ready_workers: usize,
    /// This node's query memory pool, when it is bounded. Pool members are
    /// assumed to have the same.
    pub memory_pool_bytes: Option<u64>,
    /// Bytes this node may still spill (0 when spilling is disabled), when
    /// that is bounded. Pool members are assumed to have the same.
    pub spill_bytes: Option<u64>,
    /// The memory the query may hold on each node it runs on
    /// (`SQL_QUERY_MEMORY_LIMIT_BYTES`), when it is bounded.
    pub query_memory_bytes: Option<u64>,
    /// This node's native (Lance) memory pool, when it is bounded. Pool
    /// members are assumed to have the same.
    pub native_memory_bytes: Option<u64>,
    /// How distributed plans are shaped and buffered on this node's pool.
    pub stages: StageShape,
    /// What a staged query may write, when this node has staged execution.
    pub scales_output: Option<OutputLimits>,
    /// How the ready members' shared CPUs spread a distributed stage's
    /// tasks, when they share CPUs and the policy prices them
    /// ([`RoutingPolicy::shared_cpus`]); `None`: a reference node per
    /// member.
    pub cpus: Option<&'a CpuSpread>,
}

/// Decide where a prepared query runs. `remaining` is the time left before
/// the query's deadline.
pub fn route(
    requested: ExecutionMode,
    prepared: &PreparedQuery,
    capacity: Capacity,
    policy: &RoutingPolicy,
    remaining: Option<Duration>,
) -> Result<RoutingDecision, QueryError> {
    // EXPLAIN reports the decision the statement it explains would get.
    if let Some(explained) = prepared.explained() {
        return route(requested, explained, capacity, policy, remaining);
    }
    let costed = match prepared.kind() {
        StatementKind::Query | StatementKind::ExplainAnalyze => {
            Some(Costed::new(prepared, &capacity, policy))
        }
        _ => None,
    };
    let decision = |mode, reason: String| {
        let mut decision = RoutingDecision {
            requested,
            mode,
            reason,
            estimate: costed.as_ref().map(|costed| costed.estimate.clone()),
            candidates: costed
                .as_ref()
                .map(|costed| costed.candidates.clone())
                .unwrap_or_default(),
            warnings: Vec::new(),
            distribution: None,
            admission: None,
            topology: None,
            join_order: None,
            build: None,
            partitions: None,
            cpus: capacity.cpus.cloned(),
        };
        if let Some(costed) = &costed {
            decision.warnings = costed.warnings(mode, policy, remaining);
        }
        decision
    };
    match requested {
        ExecutionMode::Single => Ok(decision(
            Backend::Single,
            "single execution was requested".to_string(),
        )),
        ExecutionMode::Streaming if !capacity.streaming => Err(QueryError::new(
            ErrorCode::UnsupportedMode,
            "streaming execution is not available: this node has no query pool configured",
        )),
        ExecutionMode::Streaming if costed.is_none() => Err(QueryError::new(
            ErrorCode::UnsupportedMode,
            "streaming execution applies to queries and EXPLAIN ANALYZE, not metadata \
             statements",
        )),
        ExecutionMode::Streaming => Ok(decision(
            Backend::Streaming,
            "streaming execution was requested".to_string(),
        )),
        ExecutionMode::Scales if !capacity.scales => Err(QueryError::new(
            ErrorCode::UnsupportedMode,
            "scales execution is not available: this node has no query pool with intermediate \
             storage configured",
        )),
        ExecutionMode::Scales if costed.is_none() => Err(QueryError::new(
            ErrorCode::UnsupportedMode,
            "scales execution applies to queries and EXPLAIN ANALYZE, not metadata statements",
        )),
        ExecutionMode::Scales => Ok(decision(
            Backend::Scales,
            "scales execution was requested".to_string(),
        )),
        ExecutionMode::Auto => {
            let Some(costed) = &costed else {
                return Ok(decision(
                    Backend::Single,
                    "auto: metadata statements run locally".to_string(),
                ));
            };
            if !capacity.streaming {
                return Ok(decision(
                    Backend::Single,
                    "auto: no query pool is configured, so the query runs locally".to_string(),
                ));
            }
            if capacity.ready_workers < 2 {
                return Ok(decision(
                    Backend::Single,
                    format!(
                        "auto: {} pool member(s) ready to run tasks, so the query runs locally",
                        capacity.ready_workers
                    ),
                ));
            }
            // Tasks run decoded plans, which lose the FILTER clauses of
            // window aggregates (see `crate::codec::window_filter`). The
            // distributed candidates are reported infeasible too, so a race
            // never starts the query in one of them
            // (`super::race::alternative`).
            if let Some(window) = window_filter(prepared.physical_plan()) {
                let mut decision = decision(
                    Backend::Single,
                    format!(
                        "auto: the window aggregate {window} has a FILTER clause, which \
                         distributed tasks cannot run, so the query runs locally"
                    ),
                );
                for candidate in &mut decision.candidates {
                    if candidate.mode != Backend::Single {
                        candidate.infeasible = Some(format!(
                            "cannot keep the FILTER clause of the window aggregate {window} \
                             in distributed tasks"
                        ));
                    }
                }
                return Ok(decision);
            }
            let Some(expected) = costed.estimate.single_node_seconds else {
                let (mode, reason) = unknown_estimate(&capacity, policy);
                return Ok(decision(mode, reason));
            };
            let (mode, reason) = costed.auto(expected, &capacity, policy, remaining);
            Ok(decision(mode, reason))
        }
    }
}

/// The auto decision for a query that is not estimated, on a node with a
/// pool of at least two ready members: the configured fallback, unless it
/// is scales and this node has no intermediate storage. The query then
/// streams, as an estimated scales candidate does on such a node.
fn unknown_estimate(capacity: &Capacity, policy: &RoutingPolicy) -> (Backend, String) {
    let unknown = "auto: the single-node estimate is unknown (a scan's stored size or row count \
                   is missing)";
    let fallback = policy.unknown_estimate;
    if fallback == Backend::Scales && !capacity.scales {
        return (
            Backend::Streaming,
            format!(
                "{unknown}; the configured fallback {fallback} would be used, but this node has \
                 no intermediate storage, so the query runs in {} mode",
                Backend::Streaming
            ),
        );
    }
    (
        fallback,
        format!("{unknown}, so the configured fallback {fallback} is used"),
    )
}

/// A query's estimates in every mode this node could run it in.
struct Costed {
    estimate: RoutingEstimate,
    candidates: Vec<Candidate>,
    /// This node's native memory pool, for read-ahead warnings.
    native_memory_bytes: Option<u64>,
    /// Whether the distributed candidates were priced on members that share
    /// CPUs.
    shared_cpus: bool,
}

impl Costed {
    fn new(prepared: &PreparedQuery, capacity: &Capacity, policy: &RoutingPolicy) -> Self {
        let plan = prepared.physical_plan();
        let work = prepared.estimate();
        let heavy_operators = heavy_operators(plan);
        let unknown = RoutingEstimate {
            single_node_seconds: None,
            low_seconds: None,
            high_seconds: None,
            breakdown: None,
            memory: None,
            output_rows: None,
            exchange_bytes: None,
            exchanges: 0,
            scan_bytes: work.bytes,
            scan_rows: work.rows,
            heavy_operators,
            basis: "a scan's stored size or row count is unknown, so the query is not estimated"
                .to_string(),
        };
        if work.bytes.is_none() || work.rows.is_none() {
            return Self {
                estimate: unknown,
                candidates: Vec::new(),
                native_memory_bytes: capacity.native_memory_bytes,
                shared_cpus: false,
            };
        }
        let cost = PlanCost::of(plan);
        let pool = capacity.memory_pool_bytes.map(|bytes| bytes as f64);
        let query = capacity.query_memory_bytes.map(|bytes| bytes as f64);
        let reference = &policy.reference;
        let single = cost.mode(reference, Execution::Single, pool);
        let estimate = RoutingEstimate {
            single_node_seconds: Some(single.seconds),
            low_seconds: Some(single.low_seconds),
            high_seconds: Some(single.high_seconds),
            breakdown: Some(single.breakdown),
            memory: Some(single.memory),
            output_rows: Some(cost.output.rows),
            exchange_bytes: Some(cost.exchange_bytes),
            exchanges: cost.exchanges,
            basis: basis(cost.basis),
            ..unknown
        };
        let workers = capacity.ready_workers.max(1);
        let mut candidates = vec![candidate(Backend::Single, 1, &single, capacity, policy)];
        if capacity.streaming {
            let streaming = cost.mode_on(
                reference,
                Execution::Streaming { workers },
                &capacity.stages,
                pool,
                query,
                capacity.cpus,
            );
            candidates.push(candidate(
                Backend::Streaming,
                workers,
                &streaming,
                capacity,
                policy,
            ));
        }
        if capacity.scales {
            let staged = cost.mode_on(
                reference,
                Execution::Staged { workers },
                &capacity.stages,
                pool,
                query,
                capacity.cpus,
            );
            candidates.push(candidate(
                Backend::Scales,
                workers,
                &staged,
                capacity,
                policy,
            ));
        }
        Self {
            estimate,
            candidates,
            native_memory_bytes: capacity.native_memory_bytes,
            shared_cpus: capacity.cpus.is_some(),
        }
    }

    /// `mode`'s estimate at the end of its range `policy` routes on.
    fn routed_seconds(&self, mode: Backend, policy: &RoutingPolicy) -> Option<f64> {
        self.candidate(mode).map(|candidate| {
            policy.uncertainty.pick(
                candidate.seconds,
                candidate.low_seconds,
                candidate.high_seconds,
            )
        })
    }

    /// Whether `mode`, a distributed one, is estimated slower on members
    /// that share CPUs than on one node, which can run the query: its and
    /// one node's estimates when it is.
    fn slower_than_one_node(&self, mode: Backend, policy: &RoutingPolicy) -> Option<(f64, f64)> {
        let one_node = self.candidate(Backend::Single)?;
        if !self.shared_cpus || mode == Backend::Single || one_node.infeasible.is_some() {
            return None;
        }
        let distributed = self.routed_seconds(mode, policy)?;
        let single = self.routed_seconds(Backend::Single, policy)?;
        (distributed > single).then_some((distributed, single))
    }

    fn candidate(&self, mode: Backend) -> Option<&Candidate> {
        self.candidates
            .iter()
            .find(|candidate| candidate.mode == mode)
    }

    /// The auto decision for a query estimated at `expected` single-node
    /// seconds, on a node with a pool of at least two ready members.
    fn auto(
        &self,
        expected: f64,
        capacity: &Capacity,
        policy: &RoutingPolicy,
        remaining: Option<Duration>,
    ) -> (Backend, String) {
        let low = self.estimate.low_seconds.unwrap_or(expected);
        let high = self.estimate.high_seconds.unwrap_or(expected);
        let seconds = policy.uncertainty.pick(expected, low, high);
        let single_max = policy.single_max_estimated_seconds;
        let streaming_max = policy.streaming_max_estimated_seconds;
        let estimated = match policy.uncertainty {
            UncertaintyPolicy::Expected => {
                format!("estimated {seconds:.3} s on one reference node")
            }
            end => format!(
                "estimated {seconds:.3} s on one reference node at the {end} end of its \
                 plausible range"
            ),
        };
        let (mut mode, mut reason) = if seconds < single_max {
            (
                Backend::Single,
                format!("auto: {estimated}, below the {single_max} s single threshold"),
            )
        } else if seconds < streaming_max {
            (
                Backend::Streaming,
                format!("auto: {estimated}, at or above the {single_max} s single threshold"),
            )
        } else if !policy.auto_scales {
            (
                Backend::Streaming,
                format!(
                    "auto: {estimated}, at or above the {single_max} s single threshold; at or \
                     above the {streaming_max} s streaming threshold scales would be the \
                     candidate, but auto does not select scales (SQL_AUTO_SCALES)"
                ),
            )
        } else if !capacity.scales {
            (
                Backend::Streaming,
                format!(
                    "auto: {estimated}, at or above the {single_max} s single threshold; at or \
                     above the {streaming_max} s streaming threshold scales would be the \
                     candidate, but this node has no intermediate storage"
                ),
            )
        } else {
            (
                Backend::Scales,
                format!("auto: {estimated}, at or above the {streaming_max} s streaming threshold"),
            )
        };
        for threshold in [single_max, streaming_max] {
            if low < threshold && threshold <= high {
                reason.push_str(&format!(
                    "; the plausible range {low:.3} s to {high:.3} s spans the {threshold} s \
                     threshold"
                ));
            }
        }

        let allowed = |mode: Backend| match mode {
            Backend::Single => true,
            Backend::Streaming => capacity.streaming,
            Backend::Scales => capacity.scales && policy.auto_scales,
        };
        let feasible = |mode: Backend| {
            allowed(mode)
                && self
                    .candidate(mode)
                    .is_some_and(|candidate| candidate.infeasible.is_none())
        };
        if !feasible(mode) {
            let why = self
                .candidate(mode)
                .and_then(|candidate| candidate.infeasible.clone())
                .unwrap_or_else(|| "is not available".to_string());
            let alternatives = match mode {
                Backend::Single => [Backend::Streaming, Backend::Scales],
                Backend::Streaming => [Backend::Scales, Backend::Single],
                Backend::Scales => [Backend::Streaming, Backend::Single],
            };
            if let Some(alternative) = alternatives.into_iter().find(|mode| feasible(*mode)) {
                reason.push_str(&format!(
                    "; {mode} {why}, so the query runs in {alternative} mode"
                ));
                mode = alternative;
            }
        }

        // Members that share CPUs gain less from distributing the query
        // than they pay moving its rows between them.
        if feasible(Backend::Single) {
            if let Some((distributed, single)) = self.slower_than_one_node(mode, policy) {
                reason.push_str(&format!(
                    "; the ready members share CPUs, and {mode} is estimated at \
                     {distributed:.3} s on them, slower than {single:.3} s on one node, so \
                     the query runs in single mode"
                ));
                mode = Backend::Single;
            }
        }

        // Prefer a mode estimated to finish before the deadline; the
        // deadline itself never changes.
        if let Some(left) = remaining.map(|left| left.as_secs_f64()) {
            let routed = |mode: Backend| {
                self.candidate(mode).map(|candidate| {
                    policy.uncertainty.pick(
                        candidate.seconds,
                        candidate.low_seconds,
                        candidate.high_seconds,
                    )
                })
            };
            if let Some(selected) = routed(mode).filter(|seconds| *seconds > left) {
                let faster = [Backend::Single, Backend::Streaming, Backend::Scales]
                    .into_iter()
                    .filter(|other| *other != mode && feasible(*other))
                    .filter_map(|other| routed(other).map(|seconds| (other, seconds)))
                    .filter(|(_, seconds)| *seconds <= left)
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                if let Some((other, seconds)) = faster {
                    reason.push_str(&format!(
                        "; {mode} is estimated at {selected:.3} s, beyond the {left:.3} s left \
                         before the deadline, and {other} at {seconds:.3} s, so the query runs \
                         in {other} mode"
                    ));
                    mode = other;
                }
            }
        }
        (mode, reason)
    }

    /// What the estimates expect to go wrong when the query runs in `mode`.
    fn warnings(
        &self,
        mode: Backend,
        policy: &RoutingPolicy,
        remaining: Option<Duration>,
    ) -> Vec<String> {
        let Some(candidate) = self.candidate(mode) else {
            return Vec::new();
        };
        let mut warnings = Vec::new();
        if let Some(why) = &candidate.infeasible {
            warnings.push(format!("{mode} {why}"));
        }
        if let (Some(held), Some(native)) = (&candidate.memory, self.native_memory_bytes) {
            if held.native_bytes > native as f64 {
                warnings.push(format!(
                    "{mode} is estimated to read ahead {} of Lance data on a member at once, \
                     more than its {} native memory pool",
                    format_bytes(held.native_bytes),
                    format_bytes(native as f64)
                ));
            }
        }
        let committed = candidate.memory.as_ref().and_then(|held| held.committed);
        if let (Some(committed), Some(limits), None) =
            (committed, candidate.output_limits, &candidate.infeasible)
        {
            // Charges are never refunded, so a failed attempt's writes stay
            // charged beside its retry's.
            if limits.task_attempts > 1
                && committed.bytes + committed.task_bytes > limits.query_bytes as f64
            {
                warnings.push(format!(
                    "{mode} is estimated to write {} of the query's {} output limit, which leaves \
                     no room for a failed attempt of a task of stage {} ({}) before its retry",
                    format_bytes(committed.bytes),
                    format_bytes(limits.query_bytes as f64),
                    committed.task_stage,
                    format_bytes(committed.task_bytes)
                ));
            }
        }
        if let Some((distributed, single)) = self.slower_than_one_node(mode, policy) {
            warnings.push(format!(
                "the ready members share CPUs, and {mode} is estimated at {distributed:.3} s \
                 on them, slower than {single:.3} s on one node"
            ));
        }
        let seconds = policy.uncertainty.pick(
            candidate.seconds,
            candidate.low_seconds,
            candidate.high_seconds,
        );
        if let Some(left) = remaining.map(|left| left.as_secs_f64()) {
            if seconds > left {
                warnings.push(format!(
                    "{mode} is estimated at {seconds:.3} s, beyond the {left:.3} s left before \
                     the deadline"
                ));
            }
        }
        warnings
    }
}

/// A candidate for `mode` from its cost, with whether this node's limits
/// allow it.
pub(super) fn candidate(
    mode: Backend,
    workers: usize,
    cost: &ModeCost,
    capacity: &Capacity,
    policy: &RoutingPolicy,
) -> Candidate {
    let (memory, reserved, stages) = match policy.uncertainty {
        UncertaintyPolicy::Expected => (&cost.memory, cost.reserved_memory, &cost.stages),
        UncertaintyPolicy::Low => (&cost.low_memory, cost.low_reserved_memory, &cost.low_stages),
        UncertaintyPolicy::High => (
            &cost.high_memory,
            cost.high_reserved_memory,
            &cost.high_stages,
        ),
    };
    // One node fits when what its pool reserves does.
    let fits = reserved.as_ref().unwrap_or(memory);
    // Admission's budget: the rest of the pool stays for operators that
    // spill and for estimates that fall short. The query's own limit binds
    // it on every member the same way.
    let pool = capacity.memory_pool_bytes.map(|pool| {
        (
            memory_budget(pool),
            format!("the {} memory pool", format_bytes(pool as f64)),
        )
    });
    let query = capacity.query_memory_bytes.map(|limit| {
        (
            memory_budget(limit),
            format!(
                "the query's {} memory limit on each member",
                format_bytes(limit as f64)
            ),
        )
    });
    let budget = match (pool, query) {
        (Some(pool), Some(query)) => Some(if query.0 < pool.0 { query } else { pool }),
        (pool, None) => pool,
        (None, query) => query,
    };
    let mut infeasible = None;
    if mode != Backend::Single && capacity.ready_workers < 2 {
        infeasible = Some(format!(
            "needs at least 2 pool members ready to run tasks, and {} are",
            capacity.ready_workers
        ));
    } else if let Some((budget, of)) = budget
        .as_ref()
        .filter(|(budget, _)| fits.required_bytes > *budget as f64)
    {
        infeasible = Some(format!(
            "is estimated to need {} per member that cannot spill, more than the {} budget \
             (seven eighths of {of})",
            format_bytes(fits.required_bytes),
            format_bytes(*budget as f64)
        ));
    } else if let Some(spill) = capacity
        .spill_bytes
        .filter(|spill| fits.spill_bytes > *spill as f64)
    {
        infeasible = Some(if spill == 0 {
            format!(
                "is estimated to spill {} per member, and spilling is disabled",
                format_bytes(fits.spill_bytes)
            )
        } else {
            format!(
                "is estimated to spill {} per member, more than the {} of spill space left",
                format_bytes(fits.spill_bytes),
                format_bytes(spill as f64)
            )
        });
    }
    let output_limits = capacity.scales_output.filter(|_| mode == Backend::Scales);
    if infeasible.is_none() {
        let committed = stages.as_ref().and_then(|held| held.committed);
        if let (Some(committed), Some(limits)) = (committed, output_limits) {
            infeasible = storage_infeasible(&committed, &limits);
        }
    }
    Candidate {
        mode,
        workers,
        seconds: cost.seconds,
        low_seconds: cost.low_seconds,
        high_seconds: cost.high_seconds,
        required_bytes: memory.required_bytes,
        spill_bytes: memory.spill_bytes,
        reserved_memory: reserved,
        memory: stages.clone(),
        budget_bytes: budget.map(|(budget, _)| budget as f64),
        output_limits,
        infeasible,
    }
}

/// Why a staged execution estimated to write `committed` cannot run within
/// `limits`; `None` when it can. Each check names its setting.
fn storage_infeasible(committed: &Committed, limits: &OutputLimits) -> Option<String> {
    if committed.partitions > MAX_OUTPUT_PARTITIONS {
        Some(format!(
            "would write {} output partitions in each task of stage {}, more than the \
             {MAX_OUTPUT_PARTITIONS} a task may write",
            committed.partitions, committed.partitions_stage
        ))
    } else if committed.task_bytes > limits.task_bytes as f64 {
        Some(format!(
            "is estimated to write {} in one task of stage {}, more than the {} a task attempt \
             may write (SQL_SCALES_TASK_OUTPUT_LIMIT_BYTES)",
            format_bytes(committed.task_bytes),
            committed.task_stage,
            format_bytes(limits.task_bytes as f64)
        ))
    } else if committed.bytes > limits.query_bytes as f64 {
        Some(format!(
            "is estimated to write {} to intermediate storage, more than the query's {} output \
             limit (SQL_SCALES_QUERY_OUTPUT_LIMIT_BYTES)",
            format_bytes(committed.bytes),
            format_bytes(limits.query_bytes as f64)
        ))
    } else {
        None
    }
}

/// Joins, aggregations, sorts and windows in `plan`.
fn heavy_operators(plan: &Arc<dyn ExecutionPlan>) -> usize {
    let mut heavy = 0;
    let _ = plan.apply(|node| {
        let name = node.name();
        if name.contains("Join")
            || name == "AggregateExec"
            || name == "SortExec"
            || name.contains("WindowAggExec")
        {
            heavy += 1;
        }
        Ok(TreeNodeRecursion::Continue)
    });
    heavy
}

/// What an estimate covers, and the heuristics it rests on.
fn basis(basis: Basis) -> String {
    let mut text = "stored scan bytes, operator work on estimated rows, serial work, spill \
                    beyond the memory pool and result output on the reference node; queueing \
                    is not included"
        .to_string();
    let mut heuristics = Vec::new();
    if basis.guessed_selectivity {
        heuristics.push("filter selectivity guessed per predicate");
    }
    if basis.sampled_selectivity {
        heuristics.push("filter selectivity of large scans measured on samples");
    }
    if basis.guessed_join {
        heuristics.push("join sizes estimated without distinct counts");
    }
    if basis.guessed_groups {
        heuristics.push("group counts guessed from key types");
    }
    if basis.unknown_input {
        heuristics.push("some inputs or operators unknown");
    }
    if heuristics.is_empty() {
        text.push_str("; every row count is exact");
    } else {
        text.push_str("; heuristics: ");
        text.push_str(&heuristics.join(", "));
    }
    text
}

/// `bytes` for people: B, KiB, MiB, GiB or TiB with one decimal.
pub(crate) fn format_bytes(bytes: f64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes.max(0.0);
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{value:.0} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn estimate(seconds: f64) -> RoutingEstimate {
        RoutingEstimate {
            single_node_seconds: Some(seconds),
            low_seconds: Some(seconds / 2.0),
            high_seconds: Some(seconds * 2.0),
            breakdown: None,
            memory: None,
            output_rows: None,
            exchange_bytes: None,
            exchanges: 0,
            scan_bytes: Some(1),
            scan_rows: Some(1),
            heavy_operators: 0,
            basis: String::new(),
        }
    }

    /// A mode estimated at `seconds` (plausibly half to twice that).
    fn cost(seconds: f64, required: f64, spill: f64) -> ModeCost {
        let memory = MemoryEstimate {
            required_bytes: required,
            peak_bytes: required + spill,
            spill_bytes: spill,
        };
        ModeCost {
            seconds,
            low_seconds: seconds / 2.0,
            high_seconds: seconds * 2.0,
            breakdown: TimeBreakdown::default(),
            memory,
            low_memory: memory,
            high_memory: memory,
            reserved_memory: None,
            low_reserved_memory: None,
            high_reserved_memory: None,
            stages: None,
            low_stages: None,
            high_stages: None,
        }
    }

    fn capacity() -> Capacity<'static> {
        Capacity {
            streaming: true,
            scales: true,
            ready_workers: 2,
            memory_pool_bytes: Some(1000),
            spill_bytes: Some(1000),
            query_memory_bytes: None,
            native_memory_bytes: None,
            stages: StageShape::default(),
            scales_output: None,
            cpus: None,
        }
    }

    /// Candidates in every mode, estimated at the given seconds, holding
    /// the given state.
    fn costed(
        modes: [(Backend, ModeCost); 3],
        capacity: &Capacity,
        policy: &RoutingPolicy,
    ) -> Costed {
        Costed {
            estimate: estimate(modes[0].1.seconds),
            candidates: modes
                .iter()
                .filter(|(mode, _)| *mode != Backend::Scales || capacity.scales)
                .map(|(mode, cost)| {
                    let workers = if *mode == Backend::Single { 1 } else { 2 };
                    candidate(*mode, workers, cost, capacity, policy)
                })
                .collect(),
            native_memory_bytes: capacity.native_memory_bytes,
            shared_cpus: capacity.cpus.is_some(),
        }
    }

    fn timed(single: f64, streaming: f64, scales: f64) -> [(Backend, ModeCost); 3] {
        [
            (Backend::Single, cost(single, 0.0, 0.0)),
            (Backend::Streaming, cost(streaming, 0.0, 0.0)),
            (Backend::Scales, cost(scales, 0.0, 0.0)),
        ]
    }

    fn auto(
        modes: [(Backend, ModeCost); 3],
        capacity: &Capacity,
        policy: &RoutingPolicy,
        remaining: Option<Duration>,
    ) -> (Backend, String) {
        let costed = costed(modes, capacity, policy);
        let expected = costed.estimate.single_node_seconds.unwrap();
        costed.auto(expected, capacity, policy, remaining)
    }

    #[test]
    fn thresholds_choose_the_candidate() {
        let capacity = capacity();
        let mut policy = RoutingPolicy::default();
        let (mode, reason) = auto(timed(100.0, 60.0, 80.0), &capacity, &policy, None);
        assert_eq!(mode, Backend::Single);
        assert!(
            reason.contains("estimated 100.000 s on one reference node, below the 600 s single"),
            "{reason}"
        );
        assert!(!reason.contains("spans"), "{reason}");

        let (mode, reason) = auto(timed(1000.0, 600.0, 800.0), &capacity, &policy, None);
        assert_eq!(mode, Backend::Streaming);
        assert!(
            reason.contains("at or above the 600 s single threshold"),
            "{reason}"
        );
        // 500 s to 2000 s spans the single threshold.
        assert!(
            reason.contains("the plausible range 500.000 s to 2000.000 s spans the 600 s"),
            "{reason}"
        );

        let (mode, reason) = auto(timed(5000.0, 3000.0, 4000.0), &capacity, &policy, None);
        assert_eq!(mode, Backend::Streaming);
        assert!(reason.contains("SQL_AUTO_SCALES"), "{reason}");

        policy.auto_scales = true;
        let (mode, reason) = auto(timed(5000.0, 3000.0, 4000.0), &capacity, &policy, None);
        assert_eq!(mode, Backend::Scales);
        assert!(
            reason.contains("at or above the 3600 s streaming threshold"),
            "{reason}"
        );
        let without_storage = Capacity {
            scales: false,
            ..capacity
        };
        let (mode, reason) = auto(
            timed(5000.0, 3000.0, 4000.0),
            &without_storage,
            &policy,
            None,
        );
        assert_eq!(mode, Backend::Streaming);
        assert!(reason.contains("no intermediate storage"), "{reason}");
    }

    #[test]
    fn the_uncertainty_policy_routes_on_one_end_of_the_range() {
        let capacity = capacity();
        let mut policy = RoutingPolicy {
            uncertainty: UncertaintyPolicy::High,
            ..Default::default()
        };
        // Expected 400 s, plausibly up to 800 s.
        let (mode, reason) = auto(timed(400.0, 300.0, 350.0), &capacity, &policy, None);
        assert_eq!(mode, Backend::Streaming);
        assert!(
            reason.contains("estimated 800.000 s on one reference node at the high end"),
            "{reason}"
        );
        policy.uncertainty = UncertaintyPolicy::Low;
        // Expected 1000 s, plausibly down to 500 s.
        let (mode, reason) = auto(timed(1000.0, 600.0, 700.0), &capacity, &policy, None);
        assert_eq!(mode, Backend::Single);
        assert!(reason.contains("at the low end"), "{reason}");
        assert_eq!(
            "high".parse::<UncertaintyPolicy>(),
            Ok(UncertaintyPolicy::High)
        );
        assert!("median".parse::<UncertaintyPolicy>().is_err());
    }

    #[test]
    fn infeasible_candidates_give_way_to_feasible_ones() {
        let capacity = capacity();
        let policy = RoutingPolicy::default();
        // Single needs more state that cannot spill than the memory budget
        // (seven eighths of the pool) holds, though less than the pool; a
        // member of two needs exactly the budget.
        let modes = [
            (Backend::Single, cost(100.0, 900.0, 0.0)),
            (Backend::Streaming, cost(60.0, 875.0, 0.0)),
            (Backend::Scales, cost(80.0, 875.0, 0.0)),
        ];
        let (mode, reason) = auto(modes.clone(), &capacity, &policy, None);
        assert_eq!(mode, Backend::Streaming);
        assert!(
            reason.contains(
                "; single is estimated to need 900 B per member that cannot spill, more than \
                 the 875 B budget (seven eighths of the 1000 B memory pool), so the query runs \
                 in streaming mode"
            ),
            "{reason}"
        );

        // Spilling beyond the spill space left, or with spilling disabled.
        let spilling = [
            (Backend::Single, cost(100.0, 0.0, 5000.0)),
            (Backend::Streaming, cost(60.0, 0.0, 500.0)),
            (Backend::Scales, cost(80.0, 0.0, 500.0)),
        ];
        let (mode, reason) = auto(spilling.clone(), &capacity, &policy, None);
        assert_eq!(mode, Backend::Streaming);
        assert!(
            reason.contains("more than the 1000 B of spill space left"),
            "{reason}"
        );
        let no_spill = Capacity {
            spill_bytes: Some(0),
            ..capacity
        };
        let weighed = costed(spilling, &no_spill, &policy);
        assert!(weighed.candidates.iter().all(|candidate| candidate
            .infeasible
            .as_ref()
            .is_some_and(|why| why.contains("spilling is disabled"))));
        // Nothing fits: the candidate stays, with a warning.
        let (mode, _) = weighed.auto(100.0, &no_spill, &policy, None);
        assert_eq!(mode, Backend::Single);
        let warnings = weighed.warnings(Backend::Single, &policy, None);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].starts_with("single is estimated to spill 4.9 KiB per member"));

        // Distributed candidates need two ready members.
        let alone = Capacity {
            ready_workers: 1,
            ..capacity
        };
        let weighed = costed(timed(1.0, 1.0, 1.0), &alone, &policy);
        assert!(weighed
            .candidate(Backend::Single)
            .unwrap()
            .infeasible
            .is_none());
        assert!(weighed
            .candidate(Backend::Streaming)
            .unwrap()
            .infeasible
            .as_ref()
            .unwrap()
            .contains("at least 2 pool members"));
    }

    /// Candidates for a query estimated at 5000 s, whose staged execution
    /// is estimated to write `bytes`, the most `task_bytes` in one task of
    /// stage 2 and `partitions` output partitions per task of stage 1.
    fn writing(bytes: f64, task_bytes: f64, partitions: usize) -> [(Backend, ModeCost); 3] {
        let held = StageMemory {
            owner: MemoryEstimate::default(),
            member: MemoryEstimate::default(),
            native_bytes: 0.0,
            tasks_at_once: 1,
            stages: Vec::new(),
            committed: Some(Committed {
                bytes,
                task_bytes,
                task_stage: 2,
                partitions,
                partitions_stage: 1,
            }),
        };
        let mut scales = cost(5000.0, 0.0, 0.0);
        scales.stages = Some(held.clone());
        scales.low_stages = Some(held.clone());
        scales.high_stages = Some(held);
        [
            (Backend::Single, cost(5000.0, 0.0, 0.0)),
            (Backend::Streaming, cost(5000.0, 0.0, 0.0)),
            (Backend::Scales, scales),
        ]
    }

    #[test]
    fn scales_output_limits_decide_feasibility() {
        let policy = RoutingPolicy {
            auto_scales: true,
            ..Default::default()
        };
        let limits = OutputLimits {
            task_bytes: 1000,
            query_bytes: 4000,
            task_attempts: 3,
        };
        let limited = Capacity {
            scales_output: Some(limits),
            ..capacity()
        };

        // Within both limits, with room for a failed attempt of the largest
        // task: scales, without warnings.
        let weighed = costed(writing(3000.0, 900.0, 16), &limited, &policy);
        let (mode, _) = weighed.auto(5000.0, &limited, &policy, None);
        assert_eq!(mode, Backend::Scales);
        let scales = weighed.candidate(Backend::Scales).unwrap();
        assert_eq!(scales.output_limits, Some(limits));
        assert!(scales.infeasible.is_none());
        assert!(weighed.warnings(Backend::Scales, &policy, None).is_empty());
        for other in [Backend::Single, Backend::Streaming] {
            assert_eq!(weighed.candidate(other).unwrap().output_limits, None);
        }

        // Charges are never refunded: with retries, a failed attempt of the
        // largest task must fit beside the rest.
        let weighed = costed(writing(3500.0, 900.0, 16), &limited, &policy);
        let (mode, _) = weighed.auto(5000.0, &limited, &policy, None);
        assert_eq!(mode, Backend::Scales);
        assert_eq!(
            weighed.warnings(Backend::Scales, &policy, None),
            vec![
                "scales is estimated to write 3.4 KiB of the query's 3.9 KiB output limit, which \
                 leaves no room for a failed attempt of a task of stage 2 (900 B) before its retry"
                    .to_string()
            ]
        );
        let once = Capacity {
            scales_output: Some(OutputLimits {
                task_attempts: 1,
                ..limits
            }),
            ..limited
        };
        let weighed = costed(writing(3500.0, 900.0, 16), &once, &policy);
        assert!(weighed.warnings(Backend::Scales, &policy, None).is_empty());

        // Over a limit: auto streams and says why; an explicit request
        // keeps scales and gets the reason as a warning.
        for (written, why) in [
            (
                writing(3000.0, 1500.0, 16),
                "scales is estimated to write 1.5 KiB in one task of stage 2, more than the \
                 1000 B a task attempt may write (SQL_SCALES_TASK_OUTPUT_LIMIT_BYTES)",
            ),
            (
                writing(5000.0, 900.0, 16),
                "scales is estimated to write 4.9 KiB to intermediate storage, more than the \
                 query's 3.9 KiB output limit (SQL_SCALES_QUERY_OUTPUT_LIMIT_BYTES)",
            ),
            (
                writing(3000.0, 900.0, 5000),
                "scales would write 5000 output partitions in each task of stage 1, more than \
                 the 4096 a task may write",
            ),
        ] {
            let weighed = costed(written, &limited, &policy);
            let (mode, reason) = weighed.auto(5000.0, &limited, &policy, None);
            assert_eq!(mode, Backend::Streaming, "{reason}");
            assert!(
                reason.ends_with(&format!("; {why}, so the query runs in streaming mode")),
                "{reason}"
            );
            assert_eq!(
                weighed.warnings(Backend::Scales, &policy, None),
                vec![why.to_string()]
            );
        }

        // Without staged execution's limits, nothing is checked.
        let weighed = costed(writing(5000.0, 1500.0, 5000), &capacity(), &policy);
        let (mode, _) = weighed.auto(5000.0, &capacity(), &policy, None);
        assert_eq!(mode, Backend::Scales);
    }

    #[test]
    fn one_node_fits_on_what_its_pool_reserves() {
        let capacity = capacity();
        let mut policy = RoutingPolicy::default();
        let held = |required: f64| MemoryEstimate {
            required_bytes: required,
            peak_bytes: required,
            spill_bytes: 0.0,
        };
        // Single needs 900 B that cannot spill, more than the 875 B budget,
        // but its pool reserves 300 B (900 B at the high end of the range).
        let mut single = cost(100.0, 900.0, 0.0);
        single.reserved_memory = Some(held(300.0));
        single.low_reserved_memory = Some(held(100.0));
        single.high_reserved_memory = Some(held(900.0));
        let modes = [
            (Backend::Single, single),
            (Backend::Streaming, cost(60.0, 875.0, 0.0)),
            (Backend::Scales, cost(80.0, 875.0, 0.0)),
        ];
        let weighed = costed(modes.clone(), &capacity, &policy);
        let one = weighed.candidate(Backend::Single).unwrap();
        assert!(one.infeasible.is_none(), "{one:?}");
        // It reports the reference estimate, and admission holds what its
        // pool reserves.
        assert_eq!(one.required_bytes, 900.0);
        assert_eq!(one.reserved_memory, Some(held(300.0)));
        assert_eq!(one.admitted_bytes(), 300.0);
        let streaming = weighed.candidate(Backend::Streaming).unwrap();
        assert_eq!(streaming.admitted_bytes(), streaming.required_bytes);
        let (mode, reason) = auto(modes.clone(), &capacity, &policy, None);
        assert_eq!(mode, Backend::Single, "{reason}");
        // At the high end of the range it does not fit.
        policy.uncertainty = UncertaintyPolicy::High;
        let weighed = costed(modes, &capacity, &policy);
        let one = weighed.candidate(Backend::Single).unwrap();
        assert_eq!(one.reserved_memory, Some(held(900.0)));
        assert_eq!(
            one.infeasible.as_deref(),
            Some(
                "is estimated to need 900 B per member that cannot spill, more than the 875 B \
                 budget (seven eighths of the 1000 B memory pool)"
            )
        );
    }

    #[test]
    fn members_get_the_smaller_budget_of_their_pool_and_the_query_limit() {
        let policy = RoutingPolicy::default();
        let modes = [
            (Backend::Single, cost(100.0, 360.0, 0.0)),
            (Backend::Streaming, cost(60.0, 360.0, 0.0)),
            (Backend::Scales, cost(80.0, 340.0, 0.0)),
        ];
        // A query limit below the pool: seven eighths of it bound every
        // member, the owner included.
        let limited = Capacity {
            query_memory_bytes: Some(400),
            ..capacity()
        };
        let weighed = costed(modes.clone(), &limited, &policy);
        assert!(weighed
            .candidates
            .iter()
            .all(|candidate| candidate.budget_bytes == Some(350.0)));
        for mode in [Backend::Single, Backend::Streaming] {
            assert_eq!(
                weighed.candidate(mode).unwrap().infeasible.as_deref(),
                Some(
                    "is estimated to need 360 B per member that cannot spill, more than the \
                     350 B budget (seven eighths of the query's 400 B memory limit on each \
                     member)"
                ),
                "{mode}"
            );
        }
        assert!(weighed
            .candidate(Backend::Scales)
            .unwrap()
            .infeasible
            .is_none());
        // A limit above the pool leaves the pool's budget.
        let loose = Capacity {
            query_memory_bytes: Some(4000),
            ..capacity()
        };
        let weighed = costed(modes.clone(), &loose, &policy);
        assert!(weighed.candidates.iter().all(|candidate| {
            candidate.budget_bytes == Some(875.0) && candidate.infeasible.is_none()
        }));
        // The query's limit bounds members without a bounded pool, and with
        // neither there is no budget.
        let unpooled = Capacity {
            memory_pool_bytes: None,
            ..limited
        };
        let weighed = costed(modes.clone(), &unpooled, &policy);
        assert!(weighed
            .candidates
            .iter()
            .all(|candidate| candidate.budget_bytes == Some(350.0)));
        let unbounded = Capacity {
            memory_pool_bytes: None,
            ..capacity()
        };
        let weighed = costed(modes, &unbounded, &policy);
        assert!(weighed.candidates.iter().all(|candidate| {
            candidate.budget_bytes.is_none() && candidate.infeasible.is_none()
        }));
    }

    #[test]
    fn read_ahead_beyond_the_native_memory_pool_warns() {
        let policy = RoutingPolicy::default();
        let capacity = Capacity {
            native_memory_bytes: Some(1000),
            ..capacity()
        };
        let held = |native_bytes| StageMemory {
            owner: MemoryEstimate::default(),
            member: MemoryEstimate::default(),
            native_bytes,
            tasks_at_once: 0,
            stages: Vec::new(),
            committed: None,
        };
        let mut weighed = costed(timed(1.0, 1.0, 1.0), &capacity, &policy);
        // Without stages there is no read-ahead to compare.
        assert!(weighed
            .warnings(Backend::Streaming, &policy, None)
            .is_empty());
        for (native, warned) in [(1000.0, false), (1500.0, true)] {
            weighed
                .candidates
                .iter_mut()
                .find(|candidate| candidate.mode == Backend::Streaming)
                .unwrap()
                .memory = Some(held(native));
            let warnings = weighed.warnings(Backend::Streaming, &policy, None);
            if warned {
                assert_eq!(
                    warnings,
                    vec![
                        "streaming is estimated to read ahead 1.5 KiB of Lance data on a member \
                         at once, more than its 1000 B native memory pool"
                            .to_string()
                    ]
                );
            } else {
                assert!(warnings.is_empty(), "{warnings:?}");
            }
        }
    }

    #[test]
    fn deadlines_prefer_a_mode_estimated_to_finish_in_time() {
        let capacity = capacity();
        let mut policy = RoutingPolicy::default();
        let left = Some(Duration::from_secs(100));
        let (mode, reason) = auto(timed(500.0, 80.0, 90.0), &capacity, &policy, left);
        assert_eq!(mode, Backend::Streaming);
        assert!(
            reason.contains(
                "; single is estimated at 500.000 s, beyond the 100.000 s left before the \
                 deadline, and streaming at 80.000 s, so the query runs in streaming mode"
            ),
            "{reason}"
        );
        // Scales finishes in time, but auto does not select it.
        let (mode, _) = auto(timed(500.0, 300.0, 50.0), &capacity, &policy, left);
        assert_eq!(mode, Backend::Single);
        policy.auto_scales = true;
        let (mode, _) = auto(timed(500.0, 300.0, 50.0), &capacity, &policy, left);
        assert_eq!(mode, Backend::Scales);
        // Nothing finishes in time: the candidate stays, with a warning.
        let weighed = costed(timed(500.0, 300.0, 400.0), &capacity, &policy);
        assert_eq!(
            weighed.auto(500.0, &capacity, &policy, left).0,
            Backend::Single
        );
        let warnings = weighed.warnings(Backend::Single, &policy, left);
        assert_eq!(
            warnings,
            vec![
                "single is estimated at 500.000 s, beyond the 100.000 s left before the deadline"
                    .to_string()
            ]
        );
    }

    #[test]
    fn members_that_share_cpus_run_on_one_node_what_distributing_slows() {
        use crate::resources::{CpuGroup, CpuShare};
        let share = CpuShare {
            millicpus: 15_000,
            host: CpuGroup {
                id: 1,
                millicpus: 96_000,
            },
            pool: CpuGroup {
                id: 7,
                millicpus: 15_000,
            },
        };
        let spread = CpuSpread::of(&[Some(share); 2]).unwrap();
        let apart = capacity();
        let shared = Capacity {
            cpus: Some(&spread),
            ..capacity()
        };
        let policy = RoutingPolicy::default();
        // Estimated at 700 s on one node, at or above the single threshold,
        // the query is a streaming candidate.
        let (mode, _) = auto(timed(700.0, 900.0, 950.0), &apart, &policy, None);
        assert_eq!(mode, Backend::Streaming);
        // Members that share CPUs run it on one node when streaming is
        // estimated slower there.
        let (mode, reason) = auto(timed(700.0, 900.0, 950.0), &shared, &policy, None);
        assert_eq!(mode, Backend::Single);
        assert!(
            reason.contains(
                "; the ready members share CPUs, and streaming is estimated at 900.000 s on \
                 them, slower than 700.000 s on one node, so the query runs in single mode"
            ),
            "{reason}"
        );
        let (mode, _) = auto(timed(700.0, 400.0, 950.0), &shared, &policy, None);
        assert_eq!(mode, Backend::Streaming);
        // A requested distributed mode runs, with a warning.
        let weighed = costed(timed(700.0, 900.0, 950.0), &shared, &policy);
        assert_eq!(
            weighed.warnings(Backend::Streaming, &policy, None),
            vec![
                "the ready members share CPUs, and streaming is estimated at 900.000 s on them, \
                 slower than 700.000 s on one node"
                    .to_string()
            ]
        );
        assert!(weighed.warnings(Backend::Single, &policy, None).is_empty());
        // One node that cannot hold the query's state does not take it.
        let held = [
            (Backend::Single, cost(700.0, 10_000.0, 0.0)),
            (Backend::Streaming, cost(900.0, 0.0, 0.0)),
            (Backend::Scales, cost(950.0, 0.0, 0.0)),
        ];
        let (mode, _) = auto(held.clone(), &shared, &policy, None);
        assert_eq!(mode, Backend::Streaming);
        let weighed = costed(held, &shared, &policy);
        assert!(weighed
            .warnings(Backend::Streaming, &policy, None)
            .is_empty());
    }

    #[test]
    fn policies_validate() {
        assert!(RoutingPolicy::default().validate().is_ok());
        let mut policy = RoutingPolicy {
            unknown_estimate: Backend::Scales,
            ..Default::default()
        };
        assert!(policy.validate().is_err());
        policy.auto_scales = true;
        assert!(policy.validate().is_ok());
        policy.reference.output_bytes_per_second = -1.0;
        let error = policy.validate().unwrap_err();
        assert!(
            error.message.contains("output_bytes_per_second"),
            "{}",
            error.message
        );
    }

    #[test]
    fn unknown_estimates_use_a_fallback_this_node_can_run() {
        let unknown = "auto: the single-node estimate is unknown (a scan's stored size or row \
                       count is missing)";
        let mut policy = RoutingPolicy {
            auto_scales: true,
            ..Default::default()
        };
        let staged = capacity();
        let unstaged = Capacity {
            scales: false,
            ..capacity()
        };
        for fallback in [Backend::Single, Backend::Streaming, Backend::Scales] {
            policy.unknown_estimate = fallback;
            assert!(policy.validate().is_ok());
            let configured = (
                fallback,
                format!("{unknown}, so the configured fallback {fallback} is used"),
            );
            assert_eq!(unknown_estimate(&staged, &policy), configured);
            if fallback != Backend::Scales {
                assert_eq!(unknown_estimate(&unstaged, &policy), configured);
            }
        }
        // Scales needs intermediate storage: without it, the query streams
        // and the reason says why.
        assert_eq!(
            unknown_estimate(&unstaged, &policy),
            (
                Backend::Streaming,
                format!(
                    "{unknown}; the configured fallback scales would be used, but this node has \
                     no intermediate storage, so the query runs in streaming mode"
                )
            )
        );
    }

    #[test]
    fn byte_counts_read_like_people_write_them() {
        assert_eq!(format_bytes(0.0), "0 B");
        assert_eq!(format_bytes(1023.0), "1023 B");
        assert_eq!(format_bytes(1536.0), "1.5 KiB");
        assert_eq!(format_bytes(3.0 * 1024.0 * 1024.0 * 1024.0), "3.0 GiB");
    }
}
