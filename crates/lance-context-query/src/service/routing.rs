//! Execution modes, backends and the routing decision.
//!
//! The decision is made after catalog/version binding and ordinary physical
//! planning, before execution or any distributed rewrite. `auto` is a policy
//! that selects one of the backends; an explicitly requested mode is never
//! silently replaced by another one.
//!
//! The auto policy compares the estimated single-node execution time on a
//! documented reference node with configurable thresholds: below
//! `single_max_estimated_seconds` (600 s by default) the query runs locally,
//! otherwise it is distributed with streaming exchanges. The thresholds are
//! starting heuristics to calibrate, not measured crossover points. A third
//! threshold (`streaming_max_estimated_seconds`, 3600 s) will make auto
//! select staged `scales` execution once that mode is validated at scale;
//! until then auto uses streaming above it and says so, and `scales` runs
//! only when a request asks for it.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::{execute_stream, ExecutionPlan};

use super::handle::{ExecutionCounters, StageStats};
use super::streaming::{self, TaskPlacements};
use crate::engine::{PreparedQuery, WorkEstimate};
use crate::error::{ErrorCode, QueryError};
use crate::scales::ScalesProgress;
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
}

/// A query planned for one backend, ready to execute.
pub struct PlannedExecution {
    plan: Arc<dyn ExecutionPlan>,
    task_ctx: Arc<TaskContext>,
    distribution: Option<DistributionInfo>,
    placements: Option<Arc<TaskPlacements>>,
    staged: Option<Arc<ScalesProgress>>,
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
        }
    }

    /// Record where the plan's distributed tasks are placed.
    pub(crate) fn with_placements(mut self, placements: Arc<TaskPlacements>) -> Self {
        self.placements = Some(placements);
        self
    }

    /// Record the progress of a staged plan's tasks and stages.
    pub(crate) fn with_scales_progress(mut self, progress: Arc<ScalesProgress>) -> Self {
        self.staged = Some(progress);
        self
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
                if let Some((shuffle_bytes, stages)) = streaming::exchanged(&self.plan, wait).await
                {
                    counters.shuffle_bytes = Some(shuffle_bytes);
                    counters.stages = stages;
                }
                counters
            }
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

    /// The plan that executes.
    pub fn plan(&self) -> &Arc<dyn ExecutionPlan> {
        &self.plan
    }

    pub fn distribution(&self) -> Option<&DistributionInfo> {
        self.distribution.as_ref()
    }

    /// Start executing, streaming batches in the plan's output order.
    pub fn execute(&self) -> Result<SendableRecordBatchStream, QueryError> {
        execute_stream(Arc::clone(&self.plan), Arc::clone(&self.task_ctx)).map_err(QueryError::from)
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
            output_rows: stage.rows,
            min_task_rows: stage.min_task_rows,
            max_task_rows: stage.max_task_rows,
            shuffle_bytes: stage.bytes,
        })
        .collect();
    ExecutionCounters {
        execution_tasks: progress.attempts,
        remote_execution_tasks: progress.remote_attempts,
        task_retries: progress.retries,
        recomputed_tasks: progress.recomputed_tasks,
        shuffle_bytes: Some(stages.iter().map(|stage| stage.shuffle_bytes).sum()),
        stages,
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

/// Throughputs of the reference node that single-node estimates are
/// expressed on. Starting values to calibrate from measured executions.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ReferenceBudget {
    /// What the numbers describe.
    pub description: String,
    /// Stored (encoded) Lance bytes per second one node reads and decodes.
    pub scan_bytes_per_second: f64,
    /// Rows per second one node passes through one join, aggregation, sort
    /// or window operator.
    pub operator_rows_per_second: f64,
}

impl Default for ReferenceBudget {
    fn default() -> Self {
        Self {
            description: "one node with 16 vCPUs and 64 GiB of memory reading same-region \
                          object storage"
                .to_string(),
            scan_bytes_per_second: 1024.0 * 1024.0 * 1024.0,
            operator_rows_per_second: 100_000_000.0,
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
    /// candidates; auto uses streaming for them until scales is enabled.
    pub streaming_max_estimated_seconds: f64,
    /// The backend auto selects when the estimate is unknown.
    pub unknown_estimate: Backend,
    pub reference: ReferenceBudget,
}

impl Default for RoutingPolicy {
    fn default() -> Self {
        Self {
            single_max_estimated_seconds: 600.0,
            streaming_max_estimated_seconds: 3600.0,
            unknown_estimate: Backend::Single,
            reference: ReferenceBudget::default(),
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
        if !(finite_positive(self.reference.scan_bytes_per_second)
            && finite_positive(self.reference.operator_rows_per_second))
        {
            return Err(QueryError::invalid_request(
                "reference throughputs must be positive",
            ));
        }
        if self.unknown_estimate == Backend::Scales {
            return Err(QueryError::invalid_request(
                "scales cannot be the fallback for unknown estimates yet",
            ));
        }
        Ok(())
    }
}

/// The single-node work estimate behind a routing decision.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct RoutingEstimate {
    /// Estimated execution seconds on the reference node; absent when the
    /// inputs are unknown.
    pub single_node_seconds: Option<f64>,
    /// Stored bytes and rows the scans read.
    pub scan_bytes: Option<u64>,
    pub scan_rows: Option<u64>,
    /// Joins, aggregations, sorts and windows in the plan.
    pub heavy_operators: usize,
    /// What the estimate does not cover.
    pub basis: String,
}

impl RoutingEstimate {
    /// Estimate a physical plan: scan time from stored bytes, plus every
    /// heavy operator processing every scanned row. Filter selectivity, join
    /// fan-out and spilling are not modelled yet; the scanned rows bound the
    /// rows most operators see.
    pub fn of(
        plan: &Arc<dyn ExecutionPlan>,
        work: &WorkEstimate,
        reference: &ReferenceBudget,
    ) -> Self {
        let mut heavy_operators = 0;
        let _ = plan.apply(|node| {
            let name = node.name();
            if name.contains("Join")
                || name == "AggregateExec"
                || name == "SortExec"
                || name.contains("WindowAggExec")
            {
                heavy_operators += 1;
            }
            Ok(TreeNodeRecursion::Continue)
        });
        let single_node_seconds = match (work.bytes, work.rows) {
            (Some(bytes), Some(rows)) => Some(
                bytes as f64 / reference.scan_bytes_per_second
                    + (rows as f64 * heavy_operators as f64) / reference.operator_rows_per_second,
            ),
            _ => None,
        };
        Self {
            single_node_seconds,
            scan_bytes: work.bytes,
            scan_rows: work.rows,
            heavy_operators,
            basis: "stored scan bytes plus scanned rows through each join, aggregation, sort \
                    and window on the reference node; filter selectivity, join fan-out and \
                    spilling are not modelled"
                .to_string(),
        }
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
    /// The distributed plan's shape, for distributed backends.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distribution: Option<DistributionInfo>,
}

/// What a node can execute when a query is routed.
#[derive(Debug, Clone, Copy)]
pub struct Capacity {
    /// Whether this node has a streaming backend.
    pub streaming: bool,
    /// Whether this node has a staged (`scales`) backend.
    pub scales: bool,
    /// Pool members, this node included, ready to run tasks.
    pub ready_workers: usize,
}

/// Decide where a prepared query runs.
pub fn route(
    requested: ExecutionMode,
    prepared: &PreparedQuery,
    capacity: Capacity,
    policy: &RoutingPolicy,
) -> Result<RoutingDecision, QueryError> {
    // EXPLAIN reports the decision the statement it explains would get.
    if let Some(explained) = prepared.explained() {
        return route(requested, explained, capacity, policy);
    }
    let estimate = match prepared.kind() {
        StatementKind::Query | StatementKind::ExplainAnalyze => Some(RoutingEstimate::of(
            prepared.physical_plan(),
            &prepared.estimate(),
            &policy.reference,
        )),
        _ => None,
    };
    let decision = |mode, reason: String| RoutingDecision {
        requested,
        mode,
        reason,
        estimate: estimate.clone(),
        distribution: None,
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
        ExecutionMode::Streaming if estimate.is_none() => Err(QueryError::new(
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
        ExecutionMode::Scales if estimate.is_none() => Err(QueryError::new(
            ErrorCode::UnsupportedMode,
            "scales execution applies to queries and EXPLAIN ANALYZE, not metadata statements",
        )),
        ExecutionMode::Scales => Ok(decision(
            Backend::Scales,
            "scales execution was requested".to_string(),
        )),
        ExecutionMode::Auto => {
            let Some(found) = &estimate else {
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
            let Some(seconds) = found.single_node_seconds else {
                return Ok(decision(
                    policy.unknown_estimate,
                    format!(
                        "auto: the single-node estimate is unknown (scan sizes or row counts \
                         are missing), so the configured fallback {} is used",
                        policy.unknown_estimate
                    ),
                ));
            };
            if seconds < policy.single_max_estimated_seconds {
                return Ok(decision(
                    Backend::Single,
                    format!(
                        "auto: estimated {seconds:.3} s on one node, below the {} s single \
                         threshold",
                        policy.single_max_estimated_seconds
                    ),
                ));
            }
            let mut reason = format!(
                "auto: estimated {seconds:.3} s on one node, at or above the {} s single \
                 threshold",
                policy.single_max_estimated_seconds
            );
            if seconds >= policy.streaming_max_estimated_seconds {
                reason.push_str(&format!(
                    "; at or above the {} s streaming threshold scales would be the \
                     candidate, but it is not enabled for auto yet",
                    policy.streaming_max_estimated_seconds
                ));
            }
            Ok(decision(Backend::Streaming, reason))
        }
    }
}
