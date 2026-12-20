//! The coordinator of a staged query: runs the stages of a distributed plan
//! bottom-up, each to completion, and then the head stage on the owner.
//!
//! The plan is the one DataFusion Distributed's planner made for streaming
//! execution: the same stages, task counts, scan assignments and producer
//! heads (hash repartitioning for shuffles, broadcast heads, none for
//! coalesces). A stage runs once every stage it reads has committed; stages
//! that do not depend on each other run at the same time. Before a stage
//! runs, the network boundaries in its plan are replaced with
//! [`MaterializedReadExec`] leaves over the committed outputs of the stages
//! below, so a task needs nothing from the tasks of other stages.
//!
//! Every task runs as a one-task DataFusion Distributed query on the member
//! it is placed on: the stage plan, specialized for the task, under a
//! [`MaterializeExec`] head that writes its output partitions to the
//! intermediate storage. This reuses the pool's worker endpoint, its
//! secret, task slots, keep-alives and cancellation. A query runs at most
//! `max_running_tasks` tasks at once; the others wait for a slot.
//!
//! A task that fails for a reason another attempt may not meet (the
//! intermediate storage, a worker without slots or memory, a lost
//! connection, a stopping worker) runs again, on another member when there
//! is one, up to `task_attempts` attempts; any other failure fails the
//! query at once, and the query's deadline is never extended. A task that
//! finds no member ready (as for a moment after the pool's membership
//! changed) waits a bounded time for one, within the deadline. Attempts
//! write to paths of their own. Once every task of a stage succeeded, the
//! coordinator commits the stage's manifest, which names exactly one
//! attempt per task; readers only read what a manifest names, so the output
//! of an attempt that was not committed is never read. A manifest is
//! committed once (the first commit stands).
//!
//! A task that finds committed outputs it reads lost or damaged
//! (`intermediate_missing`) has them recomputed from their lineage: the
//! coordinator finds which producer tasks' committed objects are gone,
//! runs those tasks again (recursively, when their own inputs are gone
//! too) and commits the producer stage's next manifest generation. Consumer
//! tasks that already read a recomputed task's old outputs keep their
//! results only when the producer stage is reproducible (running a task
//! again writes the same rows to the same partitions: no volatile
//! expressions, limits, windows or order-dependent aggregates in it or
//! below it); otherwise they run again too, so no consumer ever combines
//! two runs of one producer task. The head stage starts again after a
//! repair only before it returned its first batch. Repairs, like retries,
//! are bounded by `task_attempts` and never extend the deadline.
//!
//! With [`AdaptiveConfig`], a stage that reads shuffled outputs can run as
//! fewer tasks than planned, and its partitioned hash joins can build from
//! their smaller input, decided once from the committed outputs it reads
//! before it first runs (see the `adaptive` module); every decision is
//! reported in [`ProgressSnapshot::decisions`] and
//! [`ProgressSnapshot::joins`].
//!
//! With [`ScalesConfig::range_window_tasks`], a window without PARTITION BY
//! that the head stage computes over the merged output of a sorted stage
//! runs over ranges of its sort key in two more stages, with split points
//! chosen from the sorted stage's committed outputs (see the `ranges`
//! module); every choice is reported in [`ProgressSnapshot::ranges`], and
//! a window kept as planned because the head could not start one range in
//! its memory, and the planned head needs less, in
//! [`ProgressSnapshot::kept_windows`] and on the `ScalesExec` line of
//! EXPLAIN.
//!
//! When the query ends, however it ends, its intermediate objects are
//! removed, and once more after
//! [`LATE_WRITE_GRACE`]: attempts the query stopped waiting for (cancelled,
//! or running when another task failed the query) can still create objects
//! or, on a local file system, directories until their workers see the
//! cancellation. Whatever is left after that, or when the owner stopped
//! first, is swept after a member has observed it for at least both the
//! owner's encoded retention and its own retention, using a monotonic clock.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{internal_err, Result};
use datafusion::error::DataFusionError;
use datafusion::execution::memory_pool::{MemoryLimit, MemoryPool};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::aggregate::AggregateFunctionExpr;
use datafusion::physical_expr::{Partitioning, PhysicalExpr};
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{HashJoinExec, NestedLoopJoinExec, SortMergeJoinExec};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    displayable, execute_stream, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
};
use datafusion::prelude::SessionConfig;
use datafusion_distributed::{
    display_plan_ascii, BroadcastExec, DistributedExec, DistributedLeafExec, NetworkBoundary,
    NetworkBoundaryExt, NetworkBroadcastExec, NetworkCoalesceExec, NetworkShuffleExec, Stage,
};
use futures::future::{BoxFuture, Either};
use futures::{FutureExt, StreamExt, TryStreamExt};
use tokio::sync::Semaphore;
use url::Url;
use uuid::Uuid;

use super::cache::{EntryRemover, StageCache, StageCacheConfig};
use super::exec::{
    producer_tasks_read, with_extension, written_output_with_memory, ExchangeKind, MaterializeExec,
    MaterializedReadExec, ScalesRuntime, TaskGroups, TaskOutputSpec,
};
use super::faults::FaultInjector;
use super::io::{IoCounters, Phase};
use super::metadata::MetadataBudget;
use super::quota::{BudgetRegistration, StorageBudget};
use super::storage::{AttemptId, ObjectCompression, ScalesStorage, StageManifest};
use super::ManifestInput;
use crate::error::{find_error, ErrorCode, QueryError};
use crate::history::{EventKind, Recorder, TaskProfile, TaskSeries};
use crate::source::LanceScanExec;

mod adaptive;
mod attempts;
mod cached;
mod manifests;
mod ranges;
mod recovery_errors;
mod recovery_future;
mod repair_inputs;
mod reuse;
mod stage_graph;
mod stage_schedule;
#[cfg(test)]
mod stage_wave_tests;
mod task_outputs;
mod task_plan;
mod task_report;
mod task_set;

#[cfg(test)]
mod task_queue_tests;

pub use adaptive::{
    AdaptiveConfig, AdaptiveDecision, AdaptiveReason, JoinDecision, JoinReason, SkewSplit,
};
use adaptive::{Decided, Grouping, SkewSettings, StageAdaptation, TaskSettings};
use attempts::AttemptCounters;
use cached::StageCaching;
pub use cached::{CacheOutcome, CachedStage};
use manifests::ManifestIndex;
pub use ranges::{KeptWindow, RangeDecision};
use recovery_errors::RecoveryErrors;
use recovery_future::AdmittedFuture;
use repair_inputs::RepairInputs;
pub use reuse::ReusedStage;
use stage_graph::{StageInputs, StagePlans};
use task_outputs::{TaskOutput, TaskOutputs};
use task_set::TaskSet;

/// Settings of staged execution.
#[derive(Clone)]
pub struct ScalesConfig {
    /// Where intermediate outputs live: a Lance object store URI every pool
    /// member can read and write (a shared directory or a bucket prefix).
    pub storage_uri: String,
    /// This node's options for opening the intermediate storage
    /// (credentials, endpoints); the environment's when `None`. Never sent
    /// to other members or printed.
    pub storage_options: Option<HashMap<String, String>>,
    pub compression: ObjectCompression,
    /// Node-owned indexed shuffle upload/fetch bounds.
    pub shuffle: super::ShuffleConfig,
    /// Total data, index and manifest bytes charged before writes across all
    /// workers and attempts of one query. Failed writes are not refunded.
    pub max_query_output_bytes: u64,
    /// Attempts a task gets before its query fails (1: no retries).
    pub task_attempts: u32,
    /// Tasks of one query running at once; 0: one per ready pool member
    /// when the query starts, or one per member if none is ready then.
    pub max_running_tasks: usize,
    /// Minimum monotonic observation age before automatic orphan cleanup.
    /// Carried with this owner's outputs; must exceed the entire query lifetime.
    /// A sweeping member also waits at least its own configured retention.
    pub retention: Duration,
    /// Decisions from the statistics of committed stages.
    pub adaptive: AdaptiveConfig,
    /// Run a stage that computes the same rows as another stage of its
    /// query once, for the consumers of both (see
    /// [`ScalesExec::with_exchange_reuse`]).
    pub reuse_exchanges: bool,
    /// Bounds of this node's stage cache, which keeps committed outputs of
    /// reproducible stages for later queries of this owner (see
    /// [`ScalesExec::with_stage_cache`]); disabled by default. Enabling it
    /// keys stages as exchange reuse does, so it reuses exchanges too.
    pub stage_cache: StageCacheConfig,
    /// Ranges of its sort key, one task each, that a window without
    /// PARTITION BY in the head of a staged query runs over (see
    /// [`ScalesExec::with_range_windows`]); 0 (the default) or 1 keeps such
    /// windows in the head.
    pub range_window_tasks: usize,
    /// Faults to inject into staged execution on this node (tests and fault
    /// drills; see [`FaultInjector`]).
    pub faults: Option<Arc<dyn FaultInjector>>,
}

impl fmt::Debug for ScalesConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScalesConfig")
            .field("storage_uri", &self.storage_uri)
            .field("has_storage_options", &self.storage_options.is_some())
            .field("compression", &self.compression)
            .field("shuffle", &self.shuffle)
            .field("max_query_output_bytes", &self.max_query_output_bytes)
            .field("task_attempts", &self.task_attempts)
            .field("max_running_tasks", &self.max_running_tasks)
            .field("retention", &self.retention)
            .field("adaptive", &self.adaptive)
            .field("reuse_exchanges", &self.reuse_exchanges)
            .field("stage_cache", &self.stage_cache)
            .field("range_window_tasks", &self.range_window_tasks)
            .field("faults", &self.faults)
            .finish()
    }
}

impl ScalesConfig {
    pub fn new(storage_uri: impl Into<String>) -> Self {
        Self {
            storage_uri: storage_uri.into(),
            storage_options: None,
            compression: ObjectCompression::default(),
            shuffle: super::ShuffleConfig::default(),
            max_query_output_bytes: 64 * 1024 * 1024 * 1024,
            task_attempts: 3,
            max_running_tasks: 0,
            retention: Duration::from_secs(24 * 60 * 60),
            adaptive: AdaptiveConfig::default(),
            reuse_exchanges: false,
            stage_cache: StageCacheConfig::disabled(),
            range_window_tasks: 0,
            faults: None,
        }
    }

    pub fn validate(&self) -> Result<(), QueryError> {
        self.shuffle.validate()?;
        if self.max_query_output_bytes == 0 {
            return Err(QueryError::invalid_request(
                "the scales query output limit must be positive",
            ));
        }
        if self.storage_uri.trim().is_empty() {
            return Err(QueryError::invalid_request(
                "staged execution needs an intermediate storage URI",
            ));
        }
        if self.task_attempts == 0 {
            return Err(QueryError::invalid_request(
                "staged tasks need at least one attempt",
            ));
        }
        if self.retention.is_zero() {
            return Err(QueryError::invalid_request(
                "the retention of intermediate outputs must be positive",
            ));
        }
        if self.range_window_tasks > super::MAX_OUTPUT_PARTITIONS {
            return Err(QueryError::invalid_request(format!(
                "a window runs over at most {} ranges",
                super::MAX_OUTPUT_PARTITIONS
            )));
        }
        self.stage_cache.validate()
    }
}

/// Where the tasks of staged queries may run.
pub trait TaskPlacement: fmt::Debug + Send + Sync {
    /// The worker URL of the node that coordinates (the query's owner).
    fn owner(&self) -> &Url;
    /// The members ready to run tasks now.
    fn ready_workers(&self) -> Vec<Url>;
    /// The members ready to run tasks, waiting a bounded time for one when
    /// none is (as briefly after the pool's membership changed, until its
    /// members are probed again); empty when none became ready. The default
    /// does not wait.
    fn wait_ready_workers(&self) -> BoxFuture<'_, Vec<Url>> {
        Box::pin(std::future::ready(self.ready_workers()))
    }
    /// How many members the pool has, ready or not. The default counts the
    /// ready ones.
    fn members(&self) -> usize {
        self.ready_workers().len()
    }
}

/// One committed stage of a staged query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageSummary {
    pub stage: usize,
    /// Tasks the stage ran as, and tasks it was planned as (more when
    /// adaptive execution coalesced it, fewer when it split skewed tasks).
    pub tasks: usize,
    pub planned_tasks: usize,
    /// Rows the stage wrote, in total and for its tasks that wrote the
    /// fewest and the most.
    pub rows: u64,
    pub min_task_rows: u64,
    pub max_task_rows: u64,
    /// Bytes the stage wrote to the intermediate storage.
    pub bytes: u64,
    /// Operator time of the committed attempts this query ran, in whole
    /// milliseconds: in total and for the tasks with the least and the most,
    /// over the attempts whose worker reported it.
    pub task_compute_ms: Option<u64>,
    pub min_task_compute_ms: Option<u64>,
    pub max_task_compute_ms: Option<u64>,
    /// Wall time of the shortest and the longest committed attempt this
    /// query ran, in whole milliseconds from its start to the owner
    /// receiving its output. Absent for outputs read from the stage cache.
    pub min_task_ms: Option<u64>,
    pub max_task_ms: Option<u64>,
}

/// What a staged query has done so far.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProgressSnapshot {
    /// Charged output bytes, including incomplete/failed writes and manifests.
    /// This is a conservative write budget, not current live storage usage.
    pub charged_output_bytes: u64,
    /// Task attempts started, and those of them on other members than the
    /// owner.
    pub attempts: u64,
    pub remote_attempts: u64,
    /// Attempts that failed and were tried again.
    pub retries: u64,
    /// Task placements that found no member ready to run tasks and waited
    /// for one.
    pub placement_waits: u64,
    /// Tasks that ran again because committed outputs were lost: the tasks
    /// that wrote them, and consumer tasks whose inputs those changed.
    pub recomputed_tasks: u64,
    /// Times the head stage started again before its first batch.
    pub head_restarts: u64,
    /// Committed stages, by stage number.
    pub stages: Vec<StageSummary>,
    /// Adaptive decisions, by stage number, for stages planned as several
    /// tasks (when adaptive execution is enabled).
    pub decisions: Vec<AdaptiveDecision>,
    /// How each partitioned hash join was selected, by stage and join (when
    /// adaptive join selection is enabled).
    pub joins: Vec<JoinDecision>,
    /// The planned stages that run no tasks because they compute the same
    /// rows as another stage, by stage number (when exchange reuse is
    /// enabled).
    pub reused: Vec<ReusedStage>,
    /// How the stage cache served each stage it may keep, by stage number
    /// (when the cache is enabled).
    pub cached: Vec<CachedStage>,
    /// Where each stage that routes rows to the ranges of a window split
    /// them, by stage number (when range windows are enabled).
    pub ranges: Vec<RangeDecision>,
    /// The windows that could run over ranges but run as planned, because
    /// the head could not start one range in its memory and the planned
    /// head needs less, as planning found (when range windows are
    /// enabled).
    pub kept_windows: Vec<KeptWindow>,
}

/// Progress of one staged query, shared with its handle.
#[derive(Debug, Default)]
pub struct ScalesProgress {
    inner: Mutex<ProgressSnapshot>,
    history: Mutex<Option<Weak<Recorder>>>,
    output_budget: Mutex<Option<Arc<StorageBudget>>>,
    /// How long each attempt that returned its output took, by stage, task
    /// and attempt, so a commit can summarize the attempts it keeps.
    /// Outside the snapshot, which status requests clone.
    timings: Mutex<HashMap<(usize, usize, u32), AttemptTiming>>,
}

/// How long an attempt took: its wall time on the owner, and the operator
/// time its worker reported (nanoseconds), when it measured it.
#[derive(Debug, Clone, Copy)]
struct AttemptTiming {
    wall: Duration,
    compute_nanos: Option<u64>,
}

impl ScalesProgress {
    pub(crate) fn attach_history(&self, recorder: &Arc<Recorder>) {
        *self.history.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::downgrade(recorder));
    }

    fn recorder(&self) -> Option<Arc<Recorder>> {
        self.history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(Weak::upgrade)
    }
    pub fn snapshot(&self) -> ProgressSnapshot {
        let mut snapshot = self.lock().clone();
        if let Some(budget) = self
            .output_budget
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            snapshot.charged_output_bytes = budget.charged();
        }
        snapshot
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ProgressSnapshot> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn attempt_started(&self, remote: bool, attempt: &AttemptId) {
        let mut progress = self.lock();
        progress.attempts += 1;
        progress.remote_attempts += u64::from(remote);
        drop(progress);
        if let Some(history) = self.recorder() {
            history.event(
                EventKind::TaskStarted,
                Some(attempt.stage),
                Some(attempt.task),
                Some(attempt.attempt.to_string()),
                None,
            );
        }
    }

    fn retried(&self, stage: usize, task: usize) {
        self.lock().retries += 1;
        if let Some(history) = self.recorder() {
            history.event(EventKind::TaskRetried, Some(stage), Some(task), None, None);
        }
    }

    /// An attempt returned its output after `wall`, its worker reporting
    /// `compute_nanos` of operator time when it measured them.
    fn attempt_finished(&self, attempt: &AttemptId, wall: Duration, compute_nanos: Option<u64>) {
        self.timings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                (attempt.stage, attempt.task, attempt.attempt),
                AttemptTiming {
                    wall,
                    compute_nanos,
                },
            );
    }

    fn retried_tasks(&self, tasks: usize) {
        self.lock().retries += tasks as u64;
    }

    fn waited_for_member(&self) {
        self.lock().placement_waits += 1;
    }

    fn recomputed(&self, tasks: usize) {
        self.lock().recomputed_tasks += tasks as u64;
        if let Some(history) = self.recorder() {
            history.event(EventKind::Recomputed, None, None, None, None);
        }
    }

    fn head_restarted(&self) {
        self.lock().head_restarts += 1;
    }

    fn reused(&self, reused: &[ReusedStage]) {
        self.lock().reused = reused.to_vec();
    }

    fn kept_windows(&self, kept: &[KeptWindow]) {
        self.lock().kept_windows = kept.to_vec();
    }

    fn cached(&self, cached: CachedStage) {
        let mut progress = self.lock();
        progress.cached.retain(|known| known.stage != cached.stage);
        progress.cached.push(cached);
        progress.cached.sort_by_key(|cached| cached.stage);
    }

    fn decided(&self, decision: AdaptiveDecision) {
        let mut progress = self.lock();
        progress
            .decisions
            .retain(|known| known.stage != decision.stage);
        progress.decisions.push(decision);
        progress.decisions.sort_by_key(|decision| decision.stage);
    }

    fn routed(&self, decision: RangeDecision) {
        let mut progress = self.lock();
        progress
            .ranges
            .retain(|known| known.stage != decision.stage);
        progress.ranges.push(decision);
        progress.ranges.sort_by_key(|decision| decision.stage);
    }

    fn joins_selected(&self, stage: usize, joins: Vec<JoinDecision>) {
        let mut progress = self.lock();
        progress.joins.retain(|known| known.stage != stage);
        progress.joins.extend(joins);
        progress
            .joins
            .sort_by_key(|decision| (decision.stage, decision.join));
    }

    fn committed(&self, manifest: &StageManifest, planned_tasks: usize) {
        let rows: Vec<u64> = manifest
            .tasks
            .iter()
            .map(|task| task.partitions.iter().map(|object| object.rows).sum())
            .collect();
        let (walls, computes): (Vec<u64>, Vec<Option<u64>>) = {
            let timings = self.timings.lock().unwrap_or_else(|e| e.into_inner());
            manifest
                .tasks
                .iter()
                .filter_map(|task| timings.get(&(manifest.stage, task.task, task.attempt)))
                .map(|timing| {
                    (
                        u64::try_from(timing.wall.as_millis()).unwrap_or(u64::MAX),
                        timing.compute_nanos,
                    )
                })
                .unzip()
        };
        let computes: Vec<u64> = computes.into_iter().flatten().collect();
        let compute_ms = |nanos: u64| nanos / 1_000_000;
        let summary = StageSummary {
            stage: manifest.stage,
            tasks: manifest.tasks.len(),
            planned_tasks,
            rows: rows.iter().sum(),
            min_task_rows: rows.iter().copied().min().unwrap_or(0),
            max_task_rows: rows.iter().copied().max().unwrap_or(0),
            bytes: manifest.bytes(),
            task_compute_ms: (!computes.is_empty())
                .then(|| compute_ms(computes.iter().fold(0_u64, |a, b| a.saturating_add(*b)))),
            min_task_compute_ms: computes.iter().copied().min().map(compute_ms),
            max_task_compute_ms: computes.iter().copied().max().map(compute_ms),
            min_task_ms: walls.iter().copied().min(),
            max_task_ms: walls.iter().copied().max(),
        };
        let mut progress = self.lock();
        progress.stages.retain(|stage| stage.stage != summary.stage);
        progress.stages.push(summary);
        progress.stages.sort_by_key(|stage| stage.stage);
        drop(progress);
        if let Some(history) = self.recorder() {
            history.event(
                EventKind::StageCommitted,
                Some(manifest.stage),
                None,
                None,
                None,
            );
        }
    }
}

/// A stage below the head, as the distributed planner made it.
#[derive(Debug)]
struct StagePlan {
    num: usize,
    /// Tasks the distributed planner planned.
    planned_tasks: usize,
    /// Set once, before the stage first runs, when adaptive execution is
    /// enabled: every later run of it (retries, recomputation) keeps the same
    /// groups and plan, so its manifests and lineage stay consistent.
    adapted: OnceLock<StageAdaptation>,
    /// The plan with the split points of its ranges, set once before the
    /// stage first runs when it routes rows to ranges (see the `ranges`
    /// module), so that every run of it routes rows alike.
    routed: OnceLock<Arc<dyn ExecutionPlan>>,
    plan: Arc<dyn ExecutionPlan>,
    /// How the stage's consumer reads it.
    kind: ExchangeKind,
    /// Stages its plan reads.
    inputs: StageInputs,
    /// Whether a task that runs again writes the same rows to the same
    /// output partitions: its plan is [`determinate`], and so is every
    /// stage below.
    reproducible: bool,
}

impl StagePlan {
    fn new(
        num: usize,
        planned_tasks: usize,
        plan: Arc<dyn ExecutionPlan>,
        kind: ExchangeKind,
        inputs: StageInputs,
        reproducible: bool,
    ) -> Self {
        Self {
            num,
            planned_tasks,
            adapted: OnceLock::new(),
            routed: OnceLock::new(),
            plan,
            kind,
            inputs,
            reproducible,
        }
    }

    /// The tasks the stage runs as: none when its committed inputs proved
    /// it empty.
    fn tasks(&self) -> usize {
        if self.adapted.get().is_some_and(|adapted| adapted.empty) {
            return 0;
        }
        self.groups().map_or(self.planned_tasks, TaskGroups::tasks)
    }

    /// The planned tasks each of its tasks covers, and the producers the
    /// parts of its split tasks read, when it runs as other tasks than
    /// planned.
    fn grouping(&self) -> Option<&Grouping> {
        self.adapted
            .get()
            .and_then(|adapted| adapted.grouping.as_ref())
    }

    fn groups(&self) -> Option<&TaskGroups> {
        self.grouping().map(|grouping| &grouping.groups)
    }

    /// The plan its tasks run: as planned (with its ranges' split points),
    /// or with swapped joins.
    fn plan(&self) -> &Arc<dyn ExecutionPlan> {
        self.adapted
            .get()
            .and_then(|adapted| adapted.plan.as_ref())
            .unwrap_or_else(|| self.planned())
    }

    /// The plan adaptive execution decides from: as planned, with the split
    /// points of its ranges once chosen.
    fn planned(&self) -> &Arc<dyn ExecutionPlan> {
        self.routed.get().unwrap_or(&self.plan)
    }
}

fn exchange_kind(node: &Arc<dyn ExecutionPlan>) -> Result<ExchangeKind> {
    if node.downcast_ref::<NetworkShuffleExec>().is_some() {
        Ok(ExchangeKind::Shuffle)
    } else if node.downcast_ref::<NetworkBroadcastExec>().is_some() {
        Ok(ExchangeKind::Broadcast)
    } else if node.downcast_ref::<NetworkCoalesceExec>().is_some() {
        Ok(ExchangeKind::Coalesce)
    } else {
        internal_err!(
            "{} is not a network boundary staged execution knows",
            node.name()
        )
    }
}

/// Collect the stages under `plan` into `stages`; returns the numbers of
/// those `plan` reads directly.
fn collect_stages(plan: &Arc<dyn ExecutionPlan>, stages: &mut StagePlans) -> Result<StageInputs> {
    let mut inputs = stages.inputs();
    let mut failure = None;
    plan.apply(|node| {
        let Some(boundary) = node.as_network_boundary() else {
            return Ok(TreeNodeRecursion::Continue);
        };
        let Stage::Local(stage) = boundary.input_stage() else {
            failure = Some(DataFusionError::Internal(
                "a staged plan's stages must be local".to_string(),
            ));
            return Ok(TreeNodeRecursion::Stop);
        };
        let kind = exchange_kind(node)?;
        let nested = collect_stages(&stage.plan, stages)?;
        let reproducible = determinate(&stage.plan)
            && nested
                .iter()
                .all(|input| stages.get(input).is_some_and(|input| input.reproducible));
        stages
            .insert(StagePlan::new(
                stage.num,
                stage.tasks,
                Arc::clone(&stage.plan),
                kind,
                nested,
                reproducible,
            ))
            .map_err(QueryError::into_datafusion)?;
        stages
            .record_input(&mut inputs, stage.num)
            .map_err(QueryError::into_datafusion)?;
        // The stage's own plan was walked above.
        Ok(TreeNodeRecursion::Jump)
    })?;
    match failure {
        Some(error) => Err(error),
        None => Ok(inputs),
    }
}

/// Whether every task of a stage with this plan writes the same rows to the
/// same output partitions whenever it runs on the same inputs. Volatile
/// expressions, limits (they keep whichever rows come first), windows,
/// aggregates whose result depends on the order of their input, and
/// operators not known here make a stage nondeterminate. That is only ever
/// conservative: the consumers of a recomputed nondeterminate stage run
/// again too.
fn determinate(plan: &Arc<dyn ExecutionPlan>) -> bool {
    let mut determinate = true;
    let _ = plan.apply(|node| {
        // The stages below are judged on their own.
        if node.as_network_boundary().is_some() {
            return Ok(TreeNodeRecursion::Jump);
        }
        if let Some(leaf) = node.downcast_ref::<DistributedLeafExec>() {
            determinate = std::iter::once(leaf.original())
                .chain(leaf.variants())
                .all(self::determinate);
            return Ok(if determinate {
                TreeNodeRecursion::Continue
            } else {
                TreeNodeRecursion::Stop
            });
        }
        if !node_is_determinate(node) {
            determinate = false;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    determinate
}

/// [`determinate`] for one operator, without its inputs.
fn node_is_determinate(node: &Arc<dyn ExecutionPlan>) -> bool {
    if node.fetch().is_some() {
        return false;
    }
    let mut expressions: Vec<&Arc<dyn PhysicalExpr>> = Vec::new();
    if let Some(filter) = node.downcast_ref::<FilterExec>() {
        expressions.push(filter.predicate());
    } else if let Some(projection) = node.downcast_ref::<ProjectionExec>() {
        expressions.extend(projection.expr().iter().map(|projected| &projected.expr));
    } else if let Some(aggregate) = node.downcast_ref::<AggregateExec>() {
        if !aggregate
            .aggr_expr()
            .iter()
            .all(|function| aggregate_is_determinate(function))
        {
            return false;
        }
        expressions.extend(aggregate.group_expr().expr().iter().map(|(expr, _)| expr));
        expressions.extend(aggregate.filter_expr().iter().flatten());
        let inputs: Vec<Arc<dyn PhysicalExpr>> = aggregate
            .aggr_expr()
            .iter()
            .flat_map(|function| function.expressions())
            .collect();
        return inputs
            .iter()
            .chain(expressions)
            .all(|expr| !is_volatile(expr));
    } else if let Some(join) = node.downcast_ref::<HashJoinExec>() {
        expressions.extend(join.on().iter().flat_map(|(left, right)| [left, right]));
        expressions.extend(join.filter().map(|filter| filter.expression()));
    } else if let Some(join) = node.downcast_ref::<SortMergeJoinExec>() {
        expressions.extend(join.on().iter().flat_map(|(left, right)| [left, right]));
        expressions.extend(join.filter().as_ref().map(|filter| filter.expression()));
    } else if let Some(join) = node.downcast_ref::<NestedLoopJoinExec>() {
        expressions.extend(join.filter().map(|filter| filter.expression()));
    } else if let Some(sort) = node.downcast_ref::<SortExec>() {
        expressions.extend(sort.expr().iter().map(|key| &key.expr));
    } else if let Some(merge) = node.downcast_ref::<SortPreservingMergeExec>() {
        expressions.extend(merge.expr().iter().map(|key| &key.expr));
    } else if let Some(repartition) = node.downcast_ref::<RepartitionExec>() {
        if let Partitioning::Hash(keys, _) = repartition.partitioning() {
            expressions.extend(keys);
        }
    } else if let Some(scan) = node.downcast_ref::<LanceScanExec>() {
        // A limited scan reads its fragments in no fixed order.
        return scan.spec().limit.is_none();
    } else if !matches!(
        node.name(),
        "CoalesceBatchesExec"
            | "CoalescePartitionsExec"
            | "UnionExec"
            | "InterleaveExec"
            | "CrossJoinExec"
            | "EmptyExec"
            | "PlaceholderRowExec"
            | "CooperativeExec"
            | "DataSourceExec"
            | "ChildrenIsolatorUnionExec"
            | "TaskVariantsExec"
            | "BroadcastExec"
            | "MaterializedReadExec"
    ) {
        return false;
    }
    expressions.into_iter().all(|expr| !is_volatile(expr))
}

/// Whether an aggregate's result is the same for any order of the same
/// input rows: order-insensitive functions, and sums and averages only of
/// exact types (floating point sums round differently in another order).
fn aggregate_is_determinate(function: &AggregateFunctionExpr) -> bool {
    if !function.order_bys().is_empty() {
        return false;
    }
    let exact = || {
        let floating = |data_type: &datafusion::arrow::datatypes::DataType| data_type.is_floating();
        !floating(function.field().data_type())
    };
    match function.fun().name() {
        "count" | "min" | "max" | "bool_and" | "bool_or" | "bit_and" | "bit_or" | "bit_xor"
        | "approx_distinct" => true,
        "sum" | "avg" | "mean" | "median" => exact(),
        _ => false,
    }
}

/// `plan` with every network boundary replaced by a reader of the committed
/// stage it reads. `grouping` is that of the stage whose plan this is, when
/// it runs as other tasks than planned; it changes its shuffle reads.
fn with_readers(
    plan: &Arc<dyn ExecutionPlan>,
    manifests: &ManifestIndex,
    stages: &StagePlans,
    grouping: Option<&Grouping>,
    storage_uri: &str,
    runtime: &Arc<ScalesRuntime>,
) -> Result<Arc<dyn ExecutionPlan>> {
    Arc::clone(plan)
        .transform_down(|node| {
            let Some(boundary) = node.as_network_boundary() else {
                return Ok(Transformed::no(node));
            };
            let stage = boundary.input_stage().num();
            let Some(manifest) = manifests.get(stage) else {
                return internal_err!("stage {stage} has not been committed");
            };
            let kind = exchange_kind(&node)?;
            // A coalescing read lays partitions out by the producer's planned
            // tasks, however many it ran as (fewer, or none); only shuffle
            // reads change for a coalesced consumer.
            let planned_input_tasks = match kind {
                ExchangeKind::Coalesce => stages
                    .get(&stage)
                    .filter(|producer| producer.tasks() != producer.planned_tasks)
                    .map(|producer| producer.planned_tasks),
                ExchangeKind::Shuffle | ExchangeKind::Broadcast => None,
            };
            let (groups, ranges) = match (kind, grouping) {
                (ExchangeKind::Shuffle, Some(grouping)) => (
                    Some(grouping.groups.clone()),
                    grouping.ranges(stage).cloned(),
                ),
                _ => (None, None),
            };
            let reader = MaterializedReadExec::with_input(
                kind,
                storage_uri.to_string(),
                manifest.clone(),
                Arc::clone(node.properties()),
                Arc::clone(runtime),
            )
            .with_task_groups(groups)
            .with_producer_ranges(ranges)
            .with_planned_input_tasks(planned_input_tasks);
            Ok(Transformed::new(
                Arc::new(reader),
                true,
                TreeNodeRecursion::Jump,
            ))
        })
        .map(|transformed| transformed.data)
}

/// A broadcast stage writes its partitions once; every consumer task reads
/// all of them ([`ExchangeKind::Broadcast`]), so the head that replicates
/// them for streaming consumers is not needed.
fn without_broadcast_head(plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    if plan.downcast_ref::<BroadcastExec>().is_some() {
        if let [input] = plan.children().as_slice() {
            return Arc::clone(input);
        }
    }
    plan
}

/// A one-task DataFusion Distributed query that runs `head` on the member
/// it names. Its stage has a query id of its own, so attempts never share a
/// worker's task state.
fn one_task_query(head: MaterializeExec) -> Result<Arc<dyn ExecutionPlan>> {
    let head: Arc<dyn ExecutionPlan> = Arc::new(head);
    let boundary = NetworkCoalesceExec::try_new(head, 1, 1)?;
    let Stage::Local(stage) = boundary.input_stage() else {
        return internal_err!("a new network boundary has a local stage");
    };
    let mut stage = stage.clone();
    stage.query_id = Uuid::new_v4();
    stage.num = 1;
    let boundary: Arc<dyn NetworkBoundary> = boundary.with_input_stage(Stage::Local(stage))?;
    let boundary: Arc<dyn ExecutionPlan> = boundary;
    Ok(Arc::new(DistributedExec::new(boundary)))
}

/// Whether another attempt of a task that failed with `error` may succeed.
fn retryable(error: &DataFusionError, classified: &QueryError) -> bool {
    match classified.code {
        ErrorCode::IntermediateUnavailable
        | ErrorCode::ResourcesExhausted
        | ErrorCode::Overloaded
        | ErrorCode::ShuttingDown
        | ErrorCode::OwnerUnreachable => true,
        ErrorCode::ExecutionFailed | ErrorCode::Internal => lost_connection(error),
        _ => false,
    }
}

/// A failure of the connection to a worker (the worker stopped, restarted
/// or cannot be reached), not of the task.
fn lost_connection(error: &DataFusionError) -> bool {
    // Arrow Flight errors hold their status boxed.
    let status = find_error::<tonic::Status>(error)
        .or_else(|| find_error::<Box<tonic::Status>>(error).map(AsRef::as_ref));
    if let Some(status) = status {
        // DataFusion Distributed sends task errors as `Internal` statuses it
        // decodes; one that is still a status came from the transport.
        return matches!(
            status.code(),
            tonic::Code::Unavailable
                | tonic::Code::Unknown
                | tonic::Code::Internal
                | tonic::Code::Cancelled
                | tonic::Code::Aborted
                | tonic::Code::DeadlineExceeded
                | tonic::Code::ResourceExhausted
        );
    }
    if let Some(error) = find_error::<std::io::Error>(error) {
        return matches!(
            error.kind(),
            std::io::ErrorKind::ConnectionRefused
                | std::io::ErrorKind::ConnectionReset
                | std::io::ErrorKind::ConnectionAborted
                | std::io::ErrorKind::NotConnected
                | std::io::ErrorKind::BrokenPipe
                | std::io::ErrorKind::TimedOut
                | std::io::ErrorKind::UnexpectedEof
        );
    }
    false
}

/// Pause before retry `attempt` (1 for the first): 100 ms, doubling, at
/// most 2 s.
fn backoff(attempt: u32) -> Duration {
    Duration::from_millis(50u64.saturating_mul(1 << attempt.min(6))).min(Duration::from_secs(2))
}

/// Where a failed attempt ran, as its error says: " on <worker>", or
/// nothing when `error` names the worker already. A failed call to the
/// worker does: the worker's channel gave it the worker's node id and
/// address ([`crate::pool::names_worker`]).
fn attempt_place(worker: &Url, error: &DataFusionError) -> String {
    if crate::pool::names_worker(error, worker) {
        String::new()
    } else {
        format!(" on {worker}")
    }
}

/// A failed attempt: where it ran, and why it failed.
struct AttemptFailure {
    worker: Url,
    error: DataFusionError,
    /// False for local preparation errors, which another worker cannot fix.
    prepared: bool,
}

/// What became of a task.
enum TaskOutcome {
    /// An attempt succeeded: its output, to commit.
    Done(TaskOutput),
    /// An attempt found committed outputs it reads lost or damaged.
    InputsLost(QueryError),
}

/// Runs the stages of one query.
struct Coordinator {
    query: String,
    config: ScalesConfig,
    runtime: Arc<ScalesRuntime>,
    placement: Arc<dyn TaskPlacement>,
    progress: Arc<ScalesProgress>,
    stages: StagePlans,
    slots: Semaphore,
    next_worker: AtomicUsize,
    /// The query's attempts running on each member.
    running: Mutex<HashMap<Url, usize>>,
    /// The current generation of every committed stage.
    manifests: Mutex<ManifestIndex>,
    /// The next attempt number of every task, so that no two attempts of a
    /// task (retried, duplicated or recomputed) share objects.
    next_attempts: Mutex<AttemptCounters>,
    /// Repairs of lost outputs run one at a time.
    repairing: tokio::sync::Mutex<()>,
    output_budget: BudgetRegistration,
    /// The owner's stage cache, when enabled and the query has stages it
    /// may keep.
    caching: Option<StageCaching>,
}

impl Coordinator {
    fn stage(&self, num: usize) -> Result<&StagePlan, QueryError> {
        self.stages
            .get(&num)
            .ok_or_else(|| QueryError::new(ErrorCode::Internal, format!("stage {num} is unknown")))
    }

    fn manifest(&self, num: usize) -> Result<ManifestInput, QueryError> {
        self.manifests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(num)
            .cloned()
            .ok_or_else(|| {
                QueryError::new(
                    ErrorCode::Internal,
                    format!("stage {num} has not been committed"),
                )
            })
    }

    /// The committed generation of each of `inputs`, in order.
    fn generations(&self, inputs: &[usize]) -> Result<Vec<u32>, QueryError> {
        let manifests = self
            .manifests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inputs
            .iter()
            .map(|input| {
                manifests
                    .get(*input)
                    .map(|manifest| manifest.generation)
                    .ok_or_else(|| {
                        QueryError::new(
                            ErrorCode::Internal,
                            format!("stage {input} has not been committed"),
                        )
                    })
            })
            .collect()
    }

    fn read_plan(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        grouping: Option<&Grouping>,
    ) -> Result<Arc<dyn ExecutionPlan>, QueryError> {
        let manifests = self
            .manifests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // The synchronous rewrite selects one consistent set of generations.
        // Readers retain only their selected manifests after this guard drops.
        Ok(with_readers(
            plan,
            &manifests,
            &self.stages,
            grouping,
            &self.config.storage_uri,
            &self.runtime,
        )?)
    }

    fn attempt_id(&self, stage: usize, task: usize) -> Result<AttemptId, QueryError> {
        let attempt = self
            .next_attempts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .next(stage, task)?;
        Ok(AttemptId {
            query: self.output_query(stage),
            stage,
            task,
            attempt,
        })
    }

    /// Run the head's required stages in bounded dependency-ready waves.
    async fn run_stages(
        &self,
        inputs: &[usize],
        context: &Arc<TaskContext>,
        storage: &ScalesStorage,
    ) -> Result<(), QueryError> {
        stage_schedule::run(
            &self.stages,
            inputs,
            self.config.max_running_tasks,
            context.memory_pool(),
            |num| self.run_stage(num, context, storage),
        )
        .await
    }

    /// Run and commit one stage whose producers have already committed.
    fn run_stage<'a>(
        &'a self,
        num: usize,
        context: &'a Arc<TaskContext>,
        storage: &'a ScalesStorage,
    ) -> BoxFuture<'a, Result<(), QueryError>> {
        async move {
            let stage = self.stage(num)?;
            self.route(stage, context, storage).await?;
            self.adapt(stage, context)?;
            if self.read_cached(stage, context).await? {
                return Ok(());
            }
            let all = TaskSet::all(stage.tasks(), context.memory_pool())?;
            let (tasks, _) = self.run_tasks(stage, all, false, context, storage).await?;
            // A stage that builds a stage cache entry commits into it.
            let manifest = tasks.fresh(&self.output_query(num), num)?;
            self.commit(manifest, storage, context).await
        }
        .boxed()
    }

    /// Decide, once and before it first runs, whether `stage` runs at all,
    /// as fewer tasks than planned or with skewed tasks split, and which
    /// input each of its partitioned hash joins builds from (see
    /// [`AdaptiveConfig`]), from the committed outputs of the stages it
    /// reads; all of them have committed. A decision that fails because what
    /// it needs could not be read or charged runs the stage as planned.
    fn adapt(&self, stage: &StagePlan, context: &Arc<TaskContext>) -> Result<(), QueryError> {
        let config = self.config.adaptive;
        let coalesce = config.coalesce_target_bytes > 0 && stage.planned_tasks >= 2;
        // A split stage runs as more tasks than planned, which only a
        // shuffle read (of every producer task) reads unchanged.
        let skew = config.skew_threshold_bytes > 0
            && stage.planned_tasks >= 2
            && stage.kind == ExchangeKind::Shuffle;
        if !(coalesce || skew || config.swap_join_inputs || config.skip_empty_stages)
            || stage.adapted.get().is_some()
        {
            return Ok(());
        }
        let decided = self
            .decide_adaptation(stage, context, coalesce, skew)
            .and_then(|decided| {
                if let Some(error) = self
                    .runtime
                    .faults()
                    .and_then(|faults| faults.while_adapting(&self.query, stage.num))
                {
                    return Err(error);
                }
                if let Some(grouping) = &decided.adaptation.grouping {
                    // Split tasks run as several: count their parts' attempts
                    // too. Nothing changes if this fails.
                    self.next_attempts
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .extend(stage.num, grouping.groups.tasks())?;
                }
                Ok(decided)
            });
        let adaptation = match decided {
            Ok(decided) => self.report_adaptation(stage, decided),
            Err(error)
                if matches!(
                    error.code,
                    ErrorCode::IntermediateUnavailable | ErrorCode::ResourcesExhausted
                ) =>
            {
                // Nothing of the decision applied: no plan, grouping or
                // attempt counters changed, and none of it was reported.
                tracing::warn!(
                    query = %self.query,
                    stage = stage.num,
                    planned_tasks = stage.planned_tasks,
                    code = error.code.as_str(),
                    error = %error.message,
                    "adaptive stage decision failed: the stage runs as planned"
                );
                self.progress
                    .decided(AdaptiveDecision::failed(stage.num, stage.planned_tasks));
                StageAdaptation::default()
            }
            Err(error) => return Err(error),
        };
        if stage.adapted.set(adaptation).is_err() {
            return Err(QueryError::new(
                ErrorCode::Internal,
                format!("stage {} was adapted twice", stage.num),
            ));
        }
        Ok(())
    }

    /// What adaptive execution decides for `stage`, without applying or
    /// reporting it.
    fn decide_adaptation(
        &self,
        stage: &StagePlan,
        context: &Arc<TaskContext>,
        coalesce: bool,
        skew: bool,
    ) -> Result<Decided, QueryError> {
        let config = self.config.adaptive;
        let mut decided = Decided::default();
        if config.skip_empty_stages
            && adaptive::produces_no_rows(stage.planned(), &|input| {
                Ok(self.manifest(input)?.rows())
            })?
        {
            decided.adaptation.empty = true;
            decided.decision = Some(AdaptiveDecision::empty(stage.num, stage.planned_tasks));
            return Ok(decided);
        }
        if config.swap_join_inputs {
            let (plan, joins) = adaptive::select_joins(stage.num, stage.planned(), &|input| {
                Ok(self.manifest(input)?.bytes())
            })?;
            decided.adaptation.plan = plan;
            decided.joins = Some(joins);
        }
        if coalesce || skew {
            let target = if coalesce {
                config.coalesce_target_bytes
            } else {
                0
            };
            let settings = TaskSettings {
                coalesce_target: coalesce.then_some(target),
                skew: skew.then_some(SkewSettings {
                    threshold: config.skew_threshold_bytes,
                    factor: config.skew_factor.max(1),
                    target,
                }),
            };
            let plan = decided
                .adaptation
                .plan
                .as_ref()
                .unwrap_or_else(|| stage.planned());
            let metadata = MetadataBudget::new(context.memory_pool())?;
            let (decision, grouping) = adaptive::decide(
                stage.num,
                plan,
                || self.read_plan(plan, None),
                stage.planned_tasks,
                settings,
                &metadata,
            )?;
            decided.adaptation.grouping = grouping;
            decided.decision = Some(decision);
        }
        Ok(decided)
    }

    /// Log and report what adaptive execution decided for `stage`, and
    /// return the adaptation it runs with.
    fn report_adaptation(&self, stage: &StagePlan, decided: Decided) -> StageAdaptation {
        let target = self.config.adaptive.coalesce_target_bytes;
        if let Some(joins) = decided.joins {
            for join in &joins {
                tracing::debug!(
                    query = %self.query,
                    stage = stage.num,
                    join = join.join,
                    join_type = %join.join_type,
                    reason = join.reason.as_str(),
                    build_bytes = ?join.build_bytes,
                    probe_bytes = ?join.probe_bytes,
                    "adaptive join selection"
                );
            }
            self.progress.joins_selected(stage.num, joins);
        }
        if let Some(decision) = decided.decision {
            tracing::debug!(
                query = %self.query,
                stage = stage.num,
                reason = decision.reason.as_str(),
                planned_tasks = decision.planned_tasks,
                tasks = decision.tasks,
                input_bytes = ?decision.input_bytes,
                max_task_input_bytes = ?decision.max_task_input_bytes,
                target,
                "adaptive stage decision"
            );
            for split in &decision.splits {
                tracing::debug!(
                    query = %self.query,
                    stage = stage.num,
                    planned_task = split.planned_task,
                    input = split.input,
                    parts = split.parts,
                    input_bytes = split.input_bytes,
                    median_bytes = split.median_bytes,
                    max_part_bytes = split.max_part_bytes,
                    "adaptive skew split"
                );
            }
            self.progress.decided(decision);
        }
        decided.adaptation
    }

    /// Commit a generation of a stage's manifest and make it the one
    /// consumers read.
    async fn commit(
        &self,
        manifest: ManifestInput,
        storage: &ScalesStorage,
        context: &Arc<TaskContext>,
    ) -> Result<(), QueryError> {
        let manifest = if storage
            .commit_manifest_with_budget(
                &manifest,
                Some(self.output_budget.budget()),
                Some(context.memory_pool()),
            )
            .await?
        {
            manifest
        } else {
            // Committed before: the first commit stands.
            let query = manifest.query.clone();
            let stage = manifest.stage;
            let generation = manifest.generation;
            drop(manifest);
            storage
                .read_manifest_with_memory(
                    &query,
                    stage,
                    generation,
                    context.memory_pool(),
                )
                .await?
                .ok_or_else(|| {
                    QueryError::new(
                        ErrorCode::IntermediateUnavailable,
                        format!(
                            "generation {generation} of the manifest of stage {stage} was committed \
                             but cannot be read"
                        ),
                    )
                })?
        };
        self.progress
            .committed(&manifest, self.stage(manifest.stage)?.planned_tasks);
        self.publish_cached(&manifest);
        if let Some(faults) = self.runtime.faults() {
            for path in faults.lost_after_commit(&manifest) {
                tracing::info!(
                    query = %self.query,
                    stage = manifest.stage,
                    %path,
                    "injected fault: a committed intermediate object is lost"
                );
                storage.remove_object(&path).await?;
            }
        }
        self.manifests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(manifest)?;
        Ok(())
    }

    /// The plan the tasks of `stage` run: its network boundaries read the
    /// current generations of the stages below.
    fn stage_plan(&self, stage: &StagePlan) -> Result<Arc<dyn ExecutionPlan>, QueryError> {
        let plan = self.read_plan(stage.plan(), stage.grouping())?;
        Ok(match stage.kind {
            ExchangeKind::Broadcast => without_broadcast_head(plan),
            ExchangeKind::Shuffle | ExchangeKind::Coalesce => plan,
        })
    }

    /// Run `tasks` of `stage` until each has an attempt whose output can be
    /// committed. Tasks that find committed outputs they read lost run again
    /// once [`Self::repair`] recomputed those, together with the tasks the
    /// repair changed the inputs of. `nested` when this runs within a
    /// repair. Returns the outputs, by task, and every task that ran: those
    /// asked for and those repairs added.
    async fn run_tasks(
        &self,
        stage: &StagePlan,
        tasks: TaskSet,
        nested: bool,
        context: &Arc<TaskContext>,
        storage: &ScalesStorage,
    ) -> Result<(TaskOutputs, TaskSet), QueryError> {
        let metadata = MetadataBudget::new(context.memory_pool())?;
        let mut done = TaskOutputs::new(stage.tasks(), &metadata)?;
        let mut ran = tasks.try_clone()?;
        let mut pending = tasks;
        let mut repairs = 0;
        loop {
            // The generations its tasks read, taken before they read them:
            // another consumer of a reused input may commit the input's next
            // generation while they run (see `repair`).
            let read = self.generations(&stage.inputs)?;
            let plan = self.stage_plan(stage)?;
            let mut lost = RecoveryErrors::new(pending.len(), &metadata);
            let mut failed = TaskSet::empty(stage.tasks(), context.memory_pool())?;
            {
                // Build only a bounded window of task futures per stage.
                // The shared semaphore still limits attempts across stages;
                // waiting task IDs remain in the admitted bit set.
                let outcomes = futures::stream::iter(pending.iter())
                    .map(|task| {
                        let plan = Arc::clone(&plan);
                        let metadata = &metadata;
                        async move {
                            let outcome =
                                self.run_task(stage, task, plan, context, metadata).await?;
                            Ok::<_, QueryError>((task, outcome))
                        }
                    })
                    .buffer_unordered(self.config.max_running_tasks.max(1));
                futures::pin_mut!(outcomes);
                while let Some((task, outcome)) = outcomes.try_next().await? {
                    match outcome {
                        TaskOutcome::Done(output) => {
                            done.insert(task, output)?;
                        }
                        TaskOutcome::InputsLost(error) => {
                            failed.insert(task)?;
                            lost.push(error)?;
                        }
                    }
                }
            }
            if lost.as_slice().is_empty() {
                return Ok((done, ran));
            }
            repairs += 1;
            if repairs > self.config.task_attempts {
                let error = &lost.as_slice()[0];
                return Err(QueryError::new(
                    error.code,
                    format!(
                        "the inputs of stage {} were lost {} times; the last time: {}",
                        stage.num, self.config.task_attempts, error.message
                    ),
                ));
            }
            self.progress.retried_tasks(failed.len());
            let changed = self
                .repair(
                    &stage.inputs,
                    Some(&read),
                    stage.tasks(),
                    lost.as_slice(),
                    nested,
                    context,
                    storage,
                )?
                .await?;
            let mut discarded = 0;
            for task in changed.iter() {
                if let Some(output) = done.remove(task) {
                    discarded += 1;
                    self.remove_attempt(AttemptId {
                        query: self.output_query(stage.num),
                        stage: stage.num,
                        task,
                        attempt: output.attempt,
                    });
                }
            }
            self.progress.recomputed(discarded);
            failed.union_with(&changed)?;
            pending = failed;
            ran.union_with(&pending)?;
        }
    }

    /// Recompute the committed outputs of the stages `inputs` that are lost,
    /// or damaged as `errors` (failures of tasks of their consumer, which
    /// has `consumer_tasks` tasks) report; with no errors, only verify that
    /// they are all there. Returns the consumer tasks that must run again
    /// because what they read changed: those that read outputs recomputed
    /// by a stage that is not reproducible. `read` are the generations of
    /// `inputs` the failed tasks read, when other consumers may recompute
    /// them meanwhile: a failure that finds every committed object intact
    /// after an input's generation changed only runs the failed tasks again.
    /// `nested` when this runs within another repair (which holds the
    /// repair lock).
    #[allow(clippy::too_many_arguments)]
    fn repair<'a>(
        &'a self,
        inputs: &'a [usize],
        read: Option<&'a [u32]>,
        consumer_tasks: usize,
        errors: &'a [QueryError],
        nested: bool,
        context: &'a Arc<TaskContext>,
        storage: &'a ScalesStorage,
    ) -> Result<AdmittedFuture<'a, Result<TaskSet, QueryError>>, QueryError> {
        let future = async move {
            let _repairing = match nested {
                true => None,
                false => Some(self.repairing.lock().await),
            };
            // The committed tasks whose objects are gone, changed, or named
            // by a failure (present but damaged).
            let metadata = MetadataBudget::new(context.memory_pool())?;
            let mut lost = RepairInputs::new(inputs.len(), &metadata);
            for &input in inputs {
                let manifest = self.manifest(input)?;
                let present = storage
                    .committed_stage_objects(&self.query, input, &manifest, context.memory_pool())
                    .await?;
                for task in &manifest.tasks {
                    let damaged = task.partitions.iter().any(|object| {
                        object.stored_objects().any(|(path, bytes)| {
                            present.get(path) != Some(&bytes)
                                || errors.iter().any(|error| error.message.contains(path))
                        })
                    });
                    if damaged {
                        lost.insert(input, task.task, || {
                            TaskSet::empty(self.stage(input)?.tasks(), context.memory_pool())
                        })?;
                    }
                }
            }
            if lost.is_empty() {
                // Nothing this query committed is gone: the failure is not one
                // a recomputation repairs.
                let Some(error) = errors.first() else {
                    return TaskSet::empty(consumer_tasks, context.memory_pool());
                };
                // Unless the repair of another consumer of a reused input
                // recomputed what the failed tasks read after they read it:
                // they run again on its next generation.
                if let Some(read) = read {
                    if self.generations(inputs)? != read {
                        return TaskSet::empty(consumer_tasks, context.memory_pool());
                    }
                }
                return Err(QueryError::new(
                    error.code,
                    format!(
                        "{}; every committed object it reads is intact",
                        error.message
                    ),
                ));
            }
            let mut changed = TaskSet::empty(consumer_tasks, context.memory_pool())?;
            for (input, tasks) in lost {
                let producer = self.stage(input)?;
                // Later queries do not read what was lost from the cache.
                self.invalidate_cached(input);
                tracing::warn!(
                    query = %self.query,
                    stage = input,
                    tasks = ?tasks,
                    reproducible = producer.reproducible,
                    "committed intermediate outputs were lost; running their tasks again"
                );
                let recomputed = self.recompute(producer, tasks, context, storage).await?;
                if producer.reproducible {
                    continue;
                }
                for consumer in 0..consumer_tasks {
                    let read = producer_tasks_read(
                        producer.kind,
                        producer.tasks(),
                        consumer,
                        consumer_tasks,
                    );
                    if recomputed.iter().any(|task| read.contains(&task)) {
                        changed.insert(consumer)?;
                    }
                }
            }
            Ok(changed)
        };
        recovery_future::admit(future, context.memory_pool())
    }

    /// Run `tasks` of the committed stage `stage` again and commit the
    /// stage's next generation with their outputs. Returns every task that
    /// ran (more than `tasks` when recomputing below changed what others
    /// read).
    async fn recompute(
        &self,
        stage: &StagePlan,
        tasks: TaskSet,
        context: &Arc<TaskContext>,
        storage: &ScalesStorage,
    ) -> Result<TaskSet, QueryError> {
        self.progress.recomputed(tasks.len());
        let (outputs, ran) = self.run_tasks(stage, tasks, true, context, storage).await?;
        let previous = self.manifest(stage.num)?;
        let manifest = outputs.recomputed(&previous)?;
        for task in ran.iter() {
            let replaced = previous
                .tasks
                .iter()
                .find(|committed| committed.task == task)
                .ok_or_else(|| {
                    QueryError::new(
                        ErrorCode::Internal,
                        format!("stage {} has no task {task} to recompute", stage.num),
                    )
                })?;
            // Only an attempt of this query's, in the directory it wrote
            // into: the objects of a stage read from the cache are its
            // entry's, removed once no query reads it.
            let attempt = AttemptId {
                query: self.output_query(stage.num),
                stage: stage.num,
                task,
                attempt: replaced.attempt,
            };
            let prefix = format!("{}/", storage.attempt_prefix(&attempt));
            if replaced
                .partitions
                .iter()
                .all(|object| object.path.starts_with(&prefix))
            {
                self.remove_attempt(attempt);
            }
        }
        self.commit(manifest, storage, context).await?;
        Ok(ran)
    }

    /// Run one task of `stage` until an attempt succeeds, finds the inputs
    /// it reads lost, fails in a way another attempt may not avoid, or the
    /// attempts run out.
    async fn run_task(
        &self,
        stage: &StagePlan,
        task: usize,
        plan: Arc<dyn ExecutionPlan>,
        context: &Arc<TaskContext>,
        metadata: &MetadataBudget,
    ) -> Result<TaskOutcome, QueryError> {
        let mut failed_on: Vec<Url> = Vec::new();
        let mut tries = 0;
        loop {
            self.output_budget.budget().ensure_available()?;
            let attempt = self.attempt_id(stage.num, task)?;
            let placed = self.place(&failed_on).await?;
            let worker = placed.worker.clone();
            let duplicate = self
                .runtime
                .faults()
                .is_some_and(|faults| faults.duplicate(&attempt));
            let result = if duplicate {
                let mut avoid = failed_on.clone();
                avoid.push(worker.clone());
                let twin_placed = self.place(&avoid).await?;
                let other = twin_placed.worker.clone();
                let twin = self.attempt_id(stage.num, task)?;
                tracing::info!(
                    query = %self.query,
                    stage = stage.num,
                    task,
                    "injected fault: a duplicate attempt runs at the same time"
                );
                let first = self.attempt(
                    stage,
                    attempt.clone(),
                    worker,
                    Arc::clone(&plan),
                    context,
                    metadata,
                );
                let second = self.attempt(
                    stage,
                    twin.clone(),
                    other,
                    Arc::clone(&plan),
                    context,
                    metadata,
                );
                let result = first_success(first, second).await;
                // The attempt that did not win may still be writing.
                if let Ok(output) = &result {
                    let loser = if output.attempt == attempt.attempt {
                        twin
                    } else {
                        attempt
                    };
                    self.remove_attempt(loser);
                }
                result
            } else {
                self.attempt(stage, attempt, worker, Arc::clone(&plan), context, metadata)
                    .await
            };
            // The attempt no longer runs on its member.
            drop(placed);
            // A successful duplicate must not conceal another attempt's
            // query-wide quota refusal, nor may an uncertain RPC retry it.
            self.output_budget.budget().ensure_available()?;
            let AttemptFailure {
                worker,
                error,
                prepared,
            } = match result {
                Ok(output) => return Ok(TaskOutcome::Done(output)),
                Err(failure) => *failure,
            };
            let classified = QueryError::from_datafusion(&error);
            if !prepared {
                return Err(QueryError::new(
                    classified.code,
                    format!(
                        "cannot prepare staged task {task} of stage {}: {}",
                        stage.num, classified.message
                    ),
                ));
            }
            tries += 1;
            let place = attempt_place(&worker, &error);
            let describe = |what: &str| {
                QueryError::new(
                    classified.code,
                    format!(
                        "staged task {task} of stage {} {what}{place}: {}",
                        stage.num, classified.message
                    ),
                )
            };
            if classified.code == ErrorCode::IntermediateMissing {
                return Ok(TaskOutcome::InputsLost(describe(
                    "found committed outputs it reads lost",
                )));
            }
            if !retryable(&error, &classified) {
                return Err(describe("failed"));
            }
            if tries >= self.config.task_attempts {
                return Err(describe(&format!(
                    "failed {tries} attempt(s), the last one"
                )));
            }
            tracing::warn!(
                query = %self.query,
                stage = stage.num,
                task,
                tries,
                %worker,
                code = %classified.code.as_str(),
                error = %classified.message,
                "a staged task failed; trying it again"
            );
            self.progress.retried(stage.num, task);
            failed_on.push(worker);
            tokio::time::sleep(backoff(tries)).await;
        }
    }

    /// Run one attempt of a task of `stage` on `worker`. A failed attempt's
    /// objects are removed, and its failure is returned with its member.
    async fn attempt(
        &self,
        stage: &StagePlan,
        attempt: AttemptId,
        worker: Url,
        plan: Arc<dyn ExecutionPlan>,
        context: &Arc<TaskContext>,
        metadata: &MetadataBudget,
    ) -> Result<TaskOutput, Box<AttemptFailure>> {
        // A query that asked for samples has each attempt sample its plan.
        let sampling = self
            .progress
            .recorder()
            .and_then(|history| history.task_sampling());
        let spec = TaskOutputSpec {
            storage_uri: self.config.storage_uri.clone(),
            retention: self.config.retention,
            attempt: attempt.clone(),
            task_count: stage.tasks(),
            compression: self.config.compression,
            output_budget: Some(
                self.output_budget
                    .reference_for(self.placement.owner().clone(), &attempt.query),
            ),
            samples: sampling,
        };
        let remote = &worker != self.placement.owner();
        let mut prepared = false;
        let mut wall = None;
        let mut dispatched_ms = None;
        let mut samples = (None, false);
        let result = async {
            let task_plan::AdmittedPlan {
                bytes,
                partitions: expected_partitions,
                _slot,
            } = task_plan::admit(&self.slots, plan, attempt.task, stage.tasks(), context)
                .await
                .map_err(QueryError::into_datafusion)?;
            let report =
                task_report::TaskReport::admit(expected_partitions, context.memory_pool())?;
            // Every attempt reports its operator time (a bounded walk of its
            // plan's metrics): the stage statistics summarize it, and the
            // history keeps it per task when it records.
            let head = MaterializeExec::encoded(bytes, spec, Arc::clone(&self.runtime))
                .with_metrics_capture(true)
                .with_worker(worker.clone());
            let query = one_task_query(head)?;
            prepared = true;
            if sampling.is_some() {
                dispatched_ms = self
                    .progress
                    .recorder()
                    .and_then(|history| history.since_submit_ms());
            }
            self.progress.attempt_started(remote, &attempt);
            let started = Instant::now();
            let report = report
                .collect(execute_stream(query, Arc::clone(context))?)
                .await?;
            wall = Some(started.elapsed());
            let mut memory = metadata.allocation();
            let mut output = written_output_with_memory(report.batches(), &mut memory)
                .map_err(QueryError::into_datafusion)?;
            samples = (output.series.take(), output.series_malformed);
            let partitions = &output.partitions;
            if partitions.len() != expected_partitions {
                return Err(DataFusionError::Execution(
                    "a staged task did not report every planned output partition".into(),
                ));
            }
            let storage = self
                .runtime
                .query_storage(&self.config.storage_uri, self.config.retention)
                .await
                .map_err(QueryError::into_datafusion)?;
            let prefix = format!("{}/", storage.attempt_prefix(&attempt));
            if partitions.is_empty()
                || partitions.iter().any(|part| {
                    let Some((write_id, file)) = part
                        .path
                        .strip_prefix(&prefix)
                        .and_then(|path| path.split_once('/'))
                    else {
                        return true;
                    };
                    uuid::Uuid::parse_str(write_id).is_err()
                        || file != "data.arrow"
                        || part.index.as_ref().is_none_or(|index| {
                            index.path != format!("{prefix}{write_id}/partitions.index")
                        })
                })
            {
                return Err(DataFusionError::Execution(
                    "a staged task reported output outside its indexed attempt".into(),
                ));
            }
            TaskOutput::new(
                attempt.task,
                attempt.attempt,
                worker.as_str(),
                output,
                memory,
            )
            .map_err(QueryError::into_datafusion)
        }
        .await;
        match result {
            Ok(output) => {
                let partitions = &output.partitions;
                if let Some(wall) = wall {
                    self.progress.attempt_finished(
                        &attempt,
                        wall,
                        output.measurements.compute_nanos,
                    );
                }
                if let Some(history) = self.progress.recorder() {
                    history.task_profile(
                        TaskProfile {
                            stage: attempt.stage,
                            task: attempt.task.to_string(),
                            attempt: Some(attempt.attempt.to_string()),
                            output_rows: Some(partitions.iter().map(|part| part.rows).sum()),
                            exchange_bytes: Some(super::storage::output_bytes(partitions)),
                            compute_nanos: output.measurements.compute_nanos,
                            spill_bytes: output.measurements.spill_bytes,
                            ..Default::default()
                        },
                        output.measurements.truncated,
                    );
                    history.event(
                        EventKind::TaskFinished,
                        Some(attempt.stage),
                        Some(attempt.task),
                        Some(attempt.attempt.to_string()),
                        None,
                    );
                    if let Some(dispatched_ms) = dispatched_ms {
                        let settled_ms = history.since_submit_ms().unwrap_or(dispatched_ms);
                        history.task_series(
                            TaskSeries::new(
                                attempt.stage,
                                attempt.task,
                                attempt.attempt,
                                remote,
                                dispatched_ms,
                                settled_ms,
                            )
                            .reported(samples.0.as_deref(), samples.1),
                        );
                    }
                }
                Ok(output)
            }
            Err(error) => {
                // Local preparation has neither dispatched work nor written
                // attempt objects. Only started attempts need worker-failure
                // history and background output removal.
                if prepared {
                    if let Some(history) = self.progress.recorder() {
                        history.event(
                            EventKind::TaskFailed,
                            Some(attempt.stage),
                            Some(attempt.task),
                            Some(attempt.attempt.to_string()),
                            Some(QueryError::from_datafusion(&error).code),
                        );
                        if let Some(dispatched_ms) = dispatched_ms {
                            let settled_ms = history.since_submit_ms().unwrap_or(dispatched_ms);
                            history.task_series(TaskSeries::new(
                                attempt.stage,
                                attempt.task,
                                attempt.attempt,
                                remote,
                                dispatched_ms,
                                settled_ms,
                            ));
                        }
                    }
                    self.remove_attempt(attempt);
                }
                Err(Box::new(AttemptFailure {
                    worker,
                    error,
                    prepared,
                }))
            }
        }
    }

    /// The member for a task's next attempt: of the ready members, avoiding
    /// those the task already failed on while others are ready, the one
    /// running the fewest of the query's attempts, round robin among equals.
    /// When none is ready, it waits for one (see [`ready_members`]). The
    /// attempt counts as running there until the placement is dropped.
    async fn place(&self, failed_on: &[Url]) -> Result<Placed<'_>, QueryError> {
        let ready = ready_members(self.placement.as_ref(), &self.progress, &self.query).await?;
        let fresh: Vec<&Url> = ready
            .iter()
            .filter(|url| !failed_on.contains(url))
            .collect();
        let candidates: Vec<&Url> = if fresh.is_empty() {
            ready.iter().collect()
        } else {
            fresh
        };
        let next = self.next_worker.fetch_add(1, Ordering::Relaxed);
        Ok(Placed::on(&self.running, &candidates, next))
    }

    /// Remove an attempt's objects in the background (the query's
    /// removal at its end covers whatever this misses).
    fn remove_attempt(&self, attempt: AttemptId) {
        let runtime = Arc::clone(&self.runtime);
        let uri = self.config.storage_uri.clone();
        let retention = self.config.retention;
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                if let Ok(storage) = runtime.query_storage(&uri, retention).await {
                    let storage = storage.with_io(IoCounters::new(Phase::Cleanup));
                    let _ = storage.remove_attempt(&attempt).await;
                }
            });
        }
    }
}

/// An attempt placed on `worker`, counted among the query's attempts
/// running there until it is dropped.
struct Placed<'a> {
    worker: Url,
    running: &'a Mutex<HashMap<Url, usize>>,
}

impl<'a> Placed<'a> {
    /// Place an attempt on the one of `candidates` (at least one) running
    /// the fewest attempts, the first from `start` among equals.
    fn on(running: &'a Mutex<HashMap<Url, usize>>, candidates: &[&Url], start: usize) -> Self {
        let mut counts = running.lock().unwrap_or_else(|e| e.into_inner());
        let worker = least_loaded(candidates, &counts, start).clone();
        *counts.entry(worker.clone()).or_default() += 1;
        Self { worker, running }
    }
}

impl Drop for Placed<'_> {
    fn drop(&mut self) {
        let mut counts = self.running.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(count) = counts.get_mut(&self.worker) {
            *count -= 1;
            if *count == 0 {
                counts.remove(&self.worker);
            }
        }
    }
}

/// Of `candidates` (at least one), the one with the fewest attempts in
/// `running`: the first from `start`, cycling, among equals.
fn least_loaded<'a>(
    candidates: &[&'a Url],
    running: &HashMap<Url, usize>,
    start: usize,
) -> &'a Url {
    let count = candidates.len();
    (0..count)
        .map(|offset| candidates[(start + offset) % count])
        .min_by_key(|url| running.get(*url).copied().unwrap_or(0))
        .expect("at least one candidate")
}

/// The members ready to run a task. When none is, as for a moment after the
/// pool's membership changed (members are ready again once a probe saw them
/// observe the change), it waits the placement's bound for one and counts
/// the wait; the query's deadline and cancellation still stop it, as they
/// drop the query. Fails as before when none became ready.
async fn ready_members(
    placement: &dyn TaskPlacement,
    progress: &ScalesProgress,
    query: &str,
) -> Result<Vec<Url>, QueryError> {
    let ready = placement.ready_workers();
    if !ready.is_empty() {
        return Ok(ready);
    }
    // Counted before the wait, which the query's end may cut short.
    progress.waited_for_member();
    let mut wait = MemberWait {
        query,
        started: std::time::Instant::now(),
        ready: None,
    };
    let ready = placement.wait_ready_workers().await;
    wait.ready = Some(ready.len());
    drop(wait);
    if ready.is_empty() {
        return Err(QueryError::new(
            ErrorCode::ResourcesExhausted,
            "no query pool member is ready to execute tasks",
        ));
    }
    Ok(ready)
}

/// Tasks of a query that run at once when its `max_running_tasks` is
/// automatic: one per member ready to run tasks when it starts. While none
/// is, as for a moment after the pool's membership changed (until a probe saw
/// the members observe the change), one per member: its tasks wait for
/// members to become ready (see [`ready_members`]), and a query that started
/// in that moment must not run one task at a time for its whole life.
fn automatic_slots(placement: &dyn TaskPlacement) -> usize {
    match placement.ready_workers().len() {
        0 => placement.members().max(1),
        ready => ready,
    }
}

/// Logs how a staged task's wait for a ready member ended, once: also when
/// the query ended (its deadline, cancellation or another failure) and
/// dropped the task while it waited.
struct MemberWait<'a> {
    query: &'a str,
    started: std::time::Instant,
    /// The members ready when the wait ended; `None` while it lasts.
    ready: Option<usize>,
}

impl Drop for MemberWait<'_> {
    fn drop(&mut self) {
        let query = self.query;
        let waited_ms = self.started.elapsed().as_millis() as u64;
        match self.ready {
            None => tracing::info!(
                query,
                waited_ms,
                "a staged query ended while its task waited for a query pool member to become ready"
            ),
            Some(0) => tracing::warn!(
                query,
                waited_ms,
                "no query pool member became ready to execute tasks"
            ),
            Some(members) => tracing::info!(
                query,
                waited_ms,
                members,
                "a staged task waited for a query pool member to become ready"
            ),
        }
    }
}

/// The output of the first of two attempts of a task to succeed, or the
/// failure of the second to fail. The other attempt is dropped.
async fn first_success<A, B>(first: A, second: B) -> Result<TaskOutput, Box<AttemptFailure>>
where
    A: std::future::Future<Output = Result<TaskOutput, Box<AttemptFailure>>>,
    B: std::future::Future<Output = Result<TaskOutput, Box<AttemptFailure>>>,
{
    let first = std::pin::pin!(first);
    let second = std::pin::pin!(second);
    match futures::future::select(first, second).await {
        Either::Left((Ok(output), _)) | Either::Right((Ok(output), _)) => Ok(output),
        Either::Left((Err(_), second)) => second.await,
        Either::Right((Err(_), first)) => first.await,
    }
}

/// How long after a staged query ends its intermediate objects are removed
/// a second time, for attempts that were still running when it ended.
pub const LATE_WRITE_GRACE: Duration = Duration::from_secs(5);

/// Removes a query's intermediate objects when dropped, and again after
/// [`LATE_WRITE_GRACE`].
struct RemoveOnDrop {
    runtime: Arc<ScalesRuntime>,
    uri: String,
    query: String,
    retention: Duration,
}

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let runtime = Arc::clone(&self.runtime);
        let uri = std::mem::take(&mut self.uri);
        let query = std::mem::take(&mut self.query);
        let retention = self.retention;
        // The guard moves into the task, so a task dropped before it runs
        // (when the runtime shuts down) is not counted any more.
        let pending = runtime.removal();
        handle.spawn(async move {
            let _pending = pending;
            // The second pass runs even when the first failed: removing a
            // directory an attempt still writes into is what fails (a
            // local directory is not empty any more), and that is the case
            // the second pass is for.
            let mut failure = None;
            let io = IoCounters::new(Phase::Cleanup);
            for pass in 0..2 {
                if pass > 0 {
                    tokio::time::sleep(LATE_WRITE_GRACE).await;
                }
                let removed = match runtime.query_storage(&uri, retention).await {
                    Ok(storage) => storage.with_io(Arc::clone(&io)).remove_query(&query).await,
                    Err(error) => Err(error),
                };
                failure = removed.err();
            }
            if let Some(error) = failure {
                tracing::warn!(
                    %query,
                    error = %error.message,
                    "cannot remove a staged query's intermediate outputs; the sweep will"
                );
            }
        });
    }
}

/// Removes the directories of stage cache entries no query uses any more,
/// as a staged query's outputs are removed when it ends: twice, the second
/// time after [`LATE_WRITE_GRACE`].
pub struct RemoveEntries {
    runtime: Arc<ScalesRuntime>,
    uri: String,
    retention: Duration,
    handle: tokio::runtime::Handle,
}

impl RemoveEntries {
    /// Removal of the entries `runtime` writes under `uri` with `retention`,
    /// run on `handle`.
    pub fn new(
        runtime: Arc<ScalesRuntime>,
        uri: impl Into<String>,
        retention: Duration,
        handle: tokio::runtime::Handle,
    ) -> Self {
        Self {
            runtime,
            uri: uri.into(),
            retention,
            handle,
        }
    }
}

impl EntryRemover for RemoveEntries {
    fn remove(&self, query: String) {
        let _runtime = self.handle.enter();
        drop(RemoveOnDrop {
            runtime: Arc::clone(&self.runtime),
            uri: self.uri.clone(),
            query,
            retention: self.retention,
        });
    }
}

/// Executes a distributed plan in stages (see the module documentation).
/// Its child is the distributed plan's head stage, with the network
/// boundaries of the stages below.
pub struct ScalesExec {
    head: Arc<dyn ExecutionPlan>,
    /// The head stage as it runs, reading the committed stage outputs.
    executed: Arc<OnceLock<Arc<dyn ExecutionPlan>>>,
    /// The planned stages whose consumers read another stage's outputs.
    reused: Vec<ReusedStage>,
    /// The windows that could run over ranges but run as planned, because
    /// the head could not start one range in its memory and the planned
    /// head needs less (see [`Self::with_range_windows`]).
    kept_windows: Vec<KeptWindow>,
    /// The key of every stage that may be cached, by stage (see
    /// [`Self::with_exchange_reuse`]).
    keys: HashMap<usize, [u8; 32]>,
    /// The owner's stage cache and the digest of the query's scope.
    cache: Option<(Arc<StageCache>, [u8; 32])>,
    query: String,
    config: ScalesConfig,
    runtime: Arc<ScalesRuntime>,
    placement: Arc<dyn TaskPlacement>,
    progress: Arc<ScalesProgress>,
    metrics: ExecutionPlanMetricsSet,
}

impl fmt::Debug for ScalesExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScalesExec")
            .field("query", &self.query)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl ScalesExec {
    /// Stage `plan`, a distributed plan (a `DistributedExec`), for the query
    /// `query`.
    pub fn try_new(
        plan: &Arc<dyn ExecutionPlan>,
        query: impl Into<String>,
        config: ScalesConfig,
        runtime: Arc<ScalesRuntime>,
        placement: Arc<dyn TaskPlacement>,
    ) -> Result<Self> {
        let Some(distributed) = plan.downcast_ref::<DistributedExec>() else {
            return internal_err!("staged execution needs a distributed plan");
        };
        let children = distributed.children();
        let [head] = children.as_slice() else {
            return internal_err!("a distributed plan has one child");
        };
        if head.properties().partitioning.partition_count() != 1 {
            return internal_err!("a distributed plan's head stage has one partition");
        }
        Ok(Self {
            head: Arc::clone(head),
            executed: Arc::default(),
            reused: Vec::new(),
            kept_windows: Vec::new(),
            keys: HashMap::new(),
            cache: None,
            query: query.into(),
            config,
            runtime,
            placement,
            progress: Arc::new(ScalesProgress::default()),
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }

    pub fn progress(&self) -> &Arc<ScalesProgress> {
        &self.progress
    }

    /// This staged plan with each window without PARTITION BY that its head
    /// stage computes over the merged output of a sorted stage, when the
    /// window can, computed over `config.range_window_tasks` ranges of its
    /// sort key instead: a stage routes the sorted stage's rows to the
    /// ranges, a stage of one task per range computes the window over each,
    /// and the head reads the ranges in order and fixes up the window's
    /// columns. Split points are chosen from the routed rows once they are
    /// committed. The window stage returns batches of `batch_size` rows,
    /// the session's. Other windows, and all of them unless
    /// `range_window_tasks` is at least 2, run as planned (see the `ranges`
    /// module), and so does a window when, under `memory_limit`, the
    /// query's, the head could not start even one range and the planned
    /// head needs less to start: EXPLAIN shows why. Apply before
    /// [`Self::with_exchange_reuse`].
    pub fn with_range_windows(
        mut self,
        batch_size: usize,
        memory_limit: MemoryLimit,
    ) -> Result<Self> {
        if self.config.range_window_tasks >= 2 {
            let (head, kept) = ranges::route_windows(
                &self.head,
                self.config.range_window_tasks,
                batch_size,
                self.config.compression,
                &memory_limit,
            )?;
            for window in &kept {
                tracing::debug!(
                    query = %self.query,
                    stage = window.stage,
                    ranges = window.ranges,
                    one_range_bytes = window.one_range_bytes,
                    planned_head_bytes = window.planned_head_bytes,
                    share_bytes = window.share_bytes,
                    "a window over the merged outputs of a stage runs as planned: the head \
                     could not start one range in its share of the query's memory, and the \
                     planned head needs less to start"
                );
            }
            self.head = head;
            self.progress.kept_windows(&kept);
            self.kept_windows = kept;
        }
        Ok(self)
    }

    /// This staged plan with every stage that computes the same rows as a
    /// stage met before it, bottom-up, replaced by that stage: its consumers
    /// read that stage's committed outputs, and it runs no tasks. Only
    /// reproducible stages are replaced, with equal exchanges, planned
    /// tasks and plans as the codecs of `config` encode them (see the
    /// `reuse` module). Encoding a stage's plan holds its size in `pool`.
    pub fn with_exchange_reuse(
        mut self,
        config: &SessionConfig,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<Self> {
        let reuse::ReusedPlan { head, reused, keys } =
            reuse::reuse_exchanges(&self.head, config, &self.runtime, pool)?;
        self.head = head;
        self.progress.reused(&reused);
        self.reused = reused;
        self.keys = keys;
        Ok(self)
    }

    /// This staged plan reading and building entries of `cache`, the
    /// owner's stage cache, for the stages exchange reuse keyed (so only
    /// after [`Self::with_exchange_reuse`]). `scope` is the digest of what
    /// else decides their rows and layout: the query's session, functions,
    /// staged execution settings and authorization.
    pub fn with_stage_cache(mut self, cache: Arc<StageCache>, scope: [u8; 32]) -> Self {
        if cache.config().enabled() {
            self.cache = Some((cache, scope));
        }
        self
    }

    /// The planned stages whose consumers read another stage's committed
    /// outputs instead, by stage number.
    pub fn reused_stages(&self) -> &[ReusedStage] {
        &self.reused
    }

    /// The staged plan as text: this node, then the stages it runs, drawn
    /// as DataFusion Distributed draws a distributed plan.
    pub fn display_stages(&self) -> String {
        let stages = DistributedExec::new(Arc::clone(&self.head));
        format!(
            "{}\n{}",
            displayable(self as &dyn ExecutionPlan).one_line(),
            display_plan_ascii(&stages, false)
        )
    }
}

impl DisplayAs for ScalesExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ScalesExec: storage={}, compression={:?}, task_attempts={}, query_output_limit_bytes={}",
            self.config.storage_uri, self.config.compression, self.config.task_attempts,
            self.config.max_query_output_bytes,
        )?;
        for reused in &self.reused {
            write!(
                f,
                ", reused stage {}=[stage {}]",
                reused.stage, reused.reuses
            )?;
        }
        for kept in &self.kept_windows {
            write!(
                f,
                ", kept window over stage {}=[one_range_exceeds_memory, ranges={}, \
                 one_range_bytes={}, planned_head_bytes={}, memory_share_bytes={}]",
                kept.stage,
                kept.ranges,
                kept.one_range_bytes,
                kept.planned_head_bytes,
                kept.share_bytes
            )?;
        }
        // After execution (EXPLAIN ANALYZE), what the stages did.
        let progress = self.progress.snapshot();
        for cached in &progress.cached {
            write!(
                f,
                ", cached stage {}=[{}{}]",
                cached.stage,
                cached.outcome.as_str(),
                if cached.waited { ", waited" } else { "" }
            )?;
        }
        if progress.attempts > 0 {
            write!(
                f,
                ", attempts={}, remote_attempts={}, retries={}, charged_output_bytes={}",
                progress.attempts,
                progress.remote_attempts,
                progress.retries,
                progress.charged_output_bytes,
            )?;
            if progress.recomputed_tasks > 0 || progress.head_restarts > 0 {
                write!(
                    f,
                    ", recomputed_tasks={}, head_restarts={}",
                    progress.recomputed_tasks, progress.head_restarts
                )?;
            }
            if progress.placement_waits > 0 {
                write!(f, ", placement_waits={}", progress.placement_waits)?;
            }
            for stage in &progress.stages {
                write!(f, ", stage {}=[tasks={}", stage.stage, stage.tasks)?;
                if stage.planned_tasks != stage.tasks {
                    write!(f, ", planned_tasks={}", stage.planned_tasks)?;
                }
                write!(
                    f,
                    ", rows={}, task_rows={}..{}, bytes={}",
                    stage.rows, stage.min_task_rows, stage.max_task_rows, stage.bytes
                )?;
                if let (Some(min), Some(max)) = (stage.min_task_ms, stage.max_task_ms) {
                    write!(f, ", task_ms={min}..{max}")?;
                }
                if let (Some(total), Some(min), Some(max)) = (
                    stage.task_compute_ms,
                    stage.min_task_compute_ms,
                    stage.max_task_compute_ms,
                ) {
                    write!(f, ", compute_ms={total}, task_compute_ms={min}..{max}")?;
                }
                write!(f, "]")?;
            }
            for decision in &progress.decisions {
                write!(
                    f,
                    ", adaptive stage {}=[{}, tasks={} of {}",
                    decision.stage,
                    decision.reason.as_str(),
                    decision.tasks,
                    decision.planned_tasks
                )?;
                if let Some(bytes) = decision.input_bytes {
                    write!(f, ", input_bytes={bytes}")?;
                }
                if let Some(bytes) = decision.max_task_input_bytes {
                    write!(f, ", max_task_input_bytes={bytes}")?;
                }
                for split in &decision.splits {
                    write!(
                        f,
                        ", split task {}=[stage {}, parts={}, input_bytes={}, median_bytes={}, \
                         max_part_bytes={}]",
                        split.planned_task,
                        split.input,
                        split.parts,
                        split.input_bytes,
                        split.median_bytes,
                        split.max_part_bytes
                    )?;
                }
                write!(f, "]")?;
            }
            for decision in &progress.ranges {
                write!(
                    f,
                    ", range stage {}=[ranges={}, split_points={}, sampled_rows={}{}]",
                    decision.stage,
                    decision.ranges,
                    decision.split_points,
                    decision.sampled_rows,
                    if decision.failed { ", failed" } else { "" }
                )?;
            }
            for join in &progress.joins {
                write!(
                    f,
                    ", adaptive join stage {}#{}=[{}, {}",
                    join.stage,
                    join.join,
                    join.reason.as_str(),
                    join.join_type
                )?;
                if let Some(bytes) = join.build_bytes {
                    write!(f, ", build_bytes={bytes}")?;
                }
                if let Some(bytes) = join.probe_bytes {
                    write!(f, ", probe_bytes={bytes}")?;
                }
                write!(f, "]")?;
            }
        }
        Ok(())
    }
}

impl ExecutionPlan for ScalesExec {
    fn name(&self) -> &str {
        "ScalesExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.head.properties()
    }

    /// The head stage as planned, or once it runs, the head stage that reads
    /// the committed stage outputs (so EXPLAIN ANALYZE shows its metrics).
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![self.executed.get().unwrap_or(&self.head)]
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return internal_err!("ScalesExec has one child, got {}", children.len());
        }
        Ok(Arc::new(Self {
            head: children.remove(0),
            executed: Arc::default(),
            reused: self.reused.clone(),
            kept_windows: self.kept_windows.clone(),
            keys: self.keys.clone(),
            cache: self.cache.clone(),
            query: self.query.clone(),
            config: self.config.clone(),
            runtime: Arc::clone(&self.runtime),
            placement: Arc::clone(&self.placement),
            progress: Arc::clone(&self.progress),
            metrics: ExecutionPlanMetricsSet::new(),
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!("ScalesExec has one partition, not {partition}");
        }
        let (stages, head_inputs) = stage_graph::collect(&self.head, context.memory_pool())
            .map_err(QueryError::into_datafusion)?;
        let manifests = ManifestIndex::new(stages.keys().copied(), context.memory_pool())
            .map_err(QueryError::into_datafusion)?;
        let slots = match self.config.max_running_tasks {
            0 => automatic_slots(self.placement.as_ref()),
            limit => limit,
        };
        let next_attempts = AttemptCounters::new(
            // Adaptive execution extends the counters of a stage it runs as
            // more tasks than planned (see `adapt`).
            stages
                .iter()
                .map(|(num, stage)| (*num, stage.planned_tasks)),
            context.memory_pool(),
        )
        .map_err(QueryError::into_datafusion)?;
        let output_budget = self
            .runtime
            .output_budgets()
            .register(&self.query, self.config.max_query_output_bytes)
            .map_err(QueryError::into_datafusion)?;
        *self
            .progress
            .output_budget
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(output_budget.budget()));
        // The owner's stage cache, for the stages exchange reuse keyed.
        let caching = self
            .cache
            .as_ref()
            .filter(|_| !self.keys.is_empty())
            .map(|(cache, scope)| StageCaching::new(Arc::clone(cache), *scope, self.keys.clone()));
        let coordinator = Arc::new(Coordinator {
            query: self.query.clone(),
            // Resolve automatic capacity once for both the attempt semaphore
            // and the per-stage window of pending logical task futures.
            config: ScalesConfig {
                max_running_tasks: slots,
                ..self.config.clone()
            },
            runtime: Arc::clone(&self.runtime),
            placement: Arc::clone(&self.placement),
            progress: Arc::clone(&self.progress),
            stages,
            slots: Semaphore::new(slots),
            next_worker: AtomicUsize::new(0),
            running: Mutex::new(HashMap::new()),
            manifests: Mutex::new(manifests),
            next_attempts: Mutex::new(next_attempts),
            repairing: tokio::sync::Mutex::new(()),
            output_budget,
            caching,
        });
        // The entries the query reads or builds stay leased until its head
        // stops reading them.
        let held = coordinator
            .caching
            .as_ref()
            .map(|caching| Arc::clone(&caching.held));
        let cleanup = RemoveOnDrop {
            runtime: Arc::clone(&self.runtime),
            uri: self.config.storage_uri.clone(),
            query: self.query.clone(),
            retention: self.config.retention,
        };
        let head = Arc::clone(&self.head);
        let executed = Arc::clone(&self.executed);
        let staging_time = MetricBuilder::new(&self.metrics).subset_time("staging_time", 0);
        let stream = futures::stream::once(async move {
            let timer = staging_time.timer();
            let storage = coordinator
                .runtime
                .query_storage(
                    &coordinator.config.storage_uri,
                    coordinator.config.retention,
                )
                .await
                .map_err(QueryError::into_datafusion)?
                .with_io(IoCounters::new(Phase::Coordinator));
            coordinator
                .run_stages(&head_inputs, &context, &storage)
                .await
                .map_err(QueryError::into_datafusion)?;
            // The head stage cannot start again once it returned a batch, so
            // what it reads is verified (and recomputed if lost) first.
            coordinator
                .repair(&head_inputs, None, 1, &[], false, &context, &storage)
                .map_err(QueryError::into_datafusion)?
                .await
                .map_err(QueryError::into_datafusion)?;
            timer.done();
            // The head stage runs here. Until it returns its first batch it
            // can start again: after its lost inputs were recomputed, or
            // after a failure another attempt may avoid.
            let mut restarts = 0;
            let head_context = Arc::new(with_extension(&context, IoCounters::new(Phase::Head)));
            loop {
                let running = coordinator
                    .read_plan(&head, None)
                    .map_err(QueryError::into_datafusion)?;
                let mut batches = running.execute(0, Arc::clone(&head_context))?;
                let error = match batches.next().await {
                    Some(Err(error)) => error,
                    first => {
                        coordinator
                            .output_budget
                            .finish()
                            .map_err(QueryError::into_datafusion)?;
                        let _ = executed.set(running);
                        return Ok::<_, DataFusionError>(
                            futures::stream::iter(first).chain(batches).boxed(),
                        );
                    }
                };
                coordinator
                    .output_budget
                    .budget()
                    .ensure_available()
                    .map_err(QueryError::into_datafusion)?;
                let classified = QueryError::from_datafusion(&error);
                let missing = classified.code == ErrorCode::IntermediateMissing;
                if restarts >= coordinator.config.task_attempts
                    || !(missing || retryable(&error, &classified))
                {
                    return Err(error);
                }
                restarts += 1;
                coordinator.progress.head_restarted();
                if missing {
                    coordinator
                        .repair(
                            &head_inputs,
                            None,
                            1,
                            &[classified],
                            false,
                            &context,
                            &storage,
                        )
                        .map_err(QueryError::into_datafusion)?
                        .await
                        .map_err(QueryError::into_datafusion)?;
                } else {
                    tracing::warn!(
                        query = %coordinator.query,
                        code = %classified.code.as_str(),
                        error = %classified.message,
                        "the head stage of a staged query failed; starting it again"
                    );
                    tokio::time::sleep(backoff(restarts)).await;
                }
            }
        })
        .try_flatten()
        // The intermediate outputs go once the head stage stops reading.
        .map(move |batch| {
            let _ = (&cleanup, &held);
            batch
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.head.schema(),
            stream,
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn stored_generation_readers_keep_the_manifest_reservation() {
        use datafusion::arrow::datatypes::Schema;
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        use datafusion::physical_plan::empty::EmptyExec;
        use lance::io::ObjectStoreRegistry;

        let directory = tempfile::tempdir().unwrap();
        let uri = directory.path().to_str().unwrap();
        let stores = Arc::new(ObjectStoreRegistry::default());
        let storage = ScalesStorage::open(Arc::clone(&stores), uri, None)
            .await
            .unwrap();
        let runtime = Arc::new(ScalesRuntime::new(stores, None));
        let input: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::new(Schema::empty())));
        let boundary: Arc<dyn ExecutionPlan> =
            Arc::new(NetworkCoalesceExec::try_new(input, 1, 1).unwrap());
        let stage = boundary.as_network_boundary().unwrap().input_stage().num();
        let manifest = StageManifest {
            query: "node-0.abc.q1".into(),
            stage,
            generation: 1,
            tasks: Vec::new(),
        };
        assert!(storage.commit_manifest(&manifest).await.unwrap());
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024));
        let selected = storage
            .read_manifest_with_memory(&manifest.query, stage, manifest.generation, &pool)
            .await
            .unwrap()
            .unwrap();
        let charged = pool.reserved();
        assert!(charged > 0);
        let mut manifests = ManifestIndex::new(std::iter::once(stage), &pool).unwrap();
        manifests.insert(selected).unwrap();
        // The stage index is charged elsewhere; only the manifests matter here.
        let index_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
        let stages = StagePlans::new(&index_pool).unwrap();
        let reader = with_readers(&boundary, &manifests, &stages, None, uri, &runtime).unwrap();
        assert_eq!(
            reader
                .downcast_ref::<MaterializedReadExec>()
                .unwrap()
                .input(),
            &manifest
        );
        drop(manifests);
        assert_eq!(pool.reserved(), charged);
        let retained = Arc::clone(&reader);
        drop(reader);
        assert_eq!(pool.reserved(), charged);
        drop(retained);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn head_checks_output_refusal_before_returning_rows_or_empty_success() {
        use datafusion::arrow::array::Int32Array;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::datasource::memory::MemorySourceConfig;
        use datafusion::physical_plan::empty::EmptyExec;
        use lance::io::ObjectStoreRegistry;

        #[derive(Debug)]
        struct Local(Url);

        impl TaskPlacement for Local {
            fn owner(&self) -> &Url {
                &self.0
            }

            fn ready_workers(&self) -> Vec<Url> {
                vec![self.0.clone()]
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let runtime = Arc::new(ScalesRuntime::new(
            Arc::new(ObjectStoreRegistry::default()),
            None,
        ));
        let schema = Arc::new(Schema::new(vec![Field::new("i", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![1]))],
        )
        .unwrap();
        let heads: [Arc<dyn ExecutionPlan>; 2] = [
            Arc::new(EmptyExec::new(Arc::clone(&schema))),
            MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap(),
        ];
        for (index, head) in heads.into_iter().enumerate() {
            let plan: Arc<dyn ExecutionPlan> = Arc::new(DistributedExec::new(head));
            let mut config = ScalesConfig::new(directory.path().to_str().unwrap());
            config.max_query_output_bytes = 8;
            let exec = ScalesExec::try_new(
                &plan,
                format!("head-quota-{index}"),
                config,
                Arc::clone(&runtime),
                Arc::new(Local(Url::parse("http://127.0.0.1:1234").unwrap())),
            )
            .unwrap();
            let stream = exec.execute(0, Arc::new(TaskContext::default())).unwrap();
            // Stages have completed, but a delayed write can still be refused
            // while the head prepares its first batch (or an empty result).
            let budget = Arc::clone(
                exec.progress
                    .output_budget
                    .lock()
                    .unwrap()
                    .as_ref()
                    .unwrap(),
            );
            assert_eq!(
                budget.debit(9).unwrap_err().code,
                ErrorCode::ResourcesExhausted
            );
            let error = datafusion::physical_plan::common::collect(stream)
                .await
                .unwrap_err();
            assert_eq!(
                QueryError::from_datafusion(&error).code,
                ErrorCode::ResourcesExhausted
            );
        }
        tokio::time::timeout(Duration::from_secs(10), async {
            while runtime.pending_removals() != 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
    }

    fn classify(error: DataFusionError) -> bool {
        let classified = QueryError::from_datafusion(&error);
        retryable(&error, &classified)
    }

    #[test]
    fn failures_another_attempt_may_avoid_are_retried() {
        // The intermediate storage, a worker without slots or memory.
        assert!(classify(
            QueryError::new(ErrorCode::IntermediateUnavailable, "store down").into_datafusion()
        ));
        assert!(classify(DataFusionError::ResourcesExhausted(
            "the worker runs its maximum of 4 tasks".into()
        )));
        // A worker that stopped or cannot be reached, however the transport
        // error is wrapped.
        let status = tonic::Status::unavailable("connection refused");
        assert!(classify(DataFusionError::External(Box::new(
            status.clone()
        ))));
        assert!(classify(DataFusionError::External(Box::new(Box::new(
            status
        )))));
        assert!(classify(DataFusionError::IoError(std::io::Error::new(
            std::io::ErrorKind::ConnectionReset,
            "reset by peer"
        ))));
        assert!(classify(DataFusionError::Context(
            "fetching a task's output".into(),
            Box::new(DataFusionError::External(Box::new(
                tonic::Status::cancelled("stream closed")
            ))),
        )));
    }

    #[test]
    fn failures_of_the_query_itself_are_not_retried() {
        assert!(!classify(DataFusionError::Execution(
            "division by zero".into()
        )));
        assert!(!classify(DataFusionError::External(Box::new(
            tonic::Status::invalid_argument("bad plan")
        ))));
        assert!(!classify(
            QueryError::new(ErrorCode::IntermediateMissing, "object gone").into_datafusion()
        ));
        assert!(!classify(
            QueryError::new(ErrorCode::Cancelled, "cancelled").into_datafusion()
        ));
        assert!(!classify(DataFusionError::IoError(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "denied"
        ))));
    }

    /// A pool of `members`, of which `ready` are ready to run tasks; a wait
    /// for a ready member ends with `after_wait`, or never when `None`.
    #[derive(Debug)]
    struct Members {
        owner: Url,
        ready: Vec<Url>,
        members: usize,
        after_wait: Option<Vec<Url>>,
    }

    impl Members {
        fn new(ready: usize, members: usize, after_wait: Option<usize>) -> Self {
            let urls = |count: usize| {
                (0..count)
                    .map(|index| Url::parse(&format!("http://127.0.0.1:{}", 1000 + index)).unwrap())
                    .collect::<Vec<_>>()
            };
            Self {
                owner: urls(1).remove(0),
                ready: urls(ready),
                members,
                after_wait: after_wait.map(urls),
            }
        }
    }

    impl TaskPlacement for Members {
        fn owner(&self) -> &Url {
            &self.owner
        }

        fn ready_workers(&self) -> Vec<Url> {
            self.ready.clone()
        }

        fn wait_ready_workers(&self) -> BoxFuture<'_, Vec<Url>> {
            match &self.after_wait {
                Some(ready) => Box::pin(std::future::ready(ready.clone())),
                None => Box::pin(std::future::pending()),
            }
        }

        fn members(&self) -> usize {
            self.members
        }
    }

    #[test]
    fn automatic_capacity_is_one_task_per_member_while_none_is_ready() {
        // One task per ready member, as a query usually starts.
        assert_eq!(automatic_slots(&Members::new(2, 4, None)), 2);
        // A query that starts while no member is ready, as for a moment
        // after the membership changed, waits for members to become ready:
        // it runs as many tasks as the pool has members, not one at a time.
        assert_eq!(automatic_slots(&Members::new(0, 4, None)), 4);
        assert_eq!(automatic_slots(&Members::new(0, 0, None)), 1);
    }

    #[tokio::test]
    async fn every_wait_for_a_ready_member_is_counted_however_it_ends() {
        let progress = ScalesProgress::default();
        let waits = || progress.snapshot().placement_waits;
        // A member is ready: no wait.
        let ready = ready_members(&Members::new(1, 2, None), &progress, "q")
            .await
            .unwrap();
        assert_eq!(ready.len(), 1);
        assert_eq!(waits(), 0);
        // The query ends (its deadline passes, it is cancelled) during the
        // wait, which drops it: the wait still counts.
        let placement = Members::new(0, 2, None);
        let mut waiting = Box::pin(ready_members(&placement, &progress, "q"));
        assert!(futures::poll!(&mut waiting).is_pending());
        drop(waiting);
        assert_eq!(waits(), 1);
        // A member became ready, or none did.
        let ready = ready_members(&Members::new(0, 2, Some(2)), &progress, "q")
            .await
            .unwrap();
        assert_eq!(ready.len(), 2);
        assert_eq!(waits(), 2);
        let error = ready_members(&Members::new(0, 2, Some(0)), &progress, "q")
            .await
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}");
        assert_eq!(waits(), 3);
    }

    #[test]
    fn attempts_go_to_the_member_running_the_fewest() {
        let urls: Vec<Url> = (0..3)
            .map(|index| Url::parse(&format!("http://127.0.0.1:{}", 1000 + index)).unwrap())
            .collect();
        let candidates: Vec<&Url> = urls.iter().collect();
        let running = Mutex::new(HashMap::new());
        let counts = || {
            let counts = running.lock().unwrap();
            urls.iter()
                .map(|url| counts.get(url).copied().unwrap_or(0))
                .collect::<Vec<_>>()
        };
        // Among equals, round robin from the start.
        let first = Placed::on(&running, &candidates, 4);
        assert_eq!(first.worker, urls[1]);
        // The others run fewer than member 1, whatever the start.
        let second = Placed::on(&running, &candidates, 1);
        assert_eq!(second.worker, urls[2]);
        let third = Placed::on(&running, &candidates, 1);
        assert_eq!(third.worker, urls[0]);
        let fourth = Placed::on(&running, &candidates, 0);
        assert_eq!(fourth.worker, urls[0]);
        assert_eq!(counts(), [2, 1, 1]);
        // A round-robin placement would put the next attempt on member 0
        // again (start 3); it goes to a member running one.
        let fifth = Placed::on(&running, &candidates, 3);
        assert_eq!(fifth.worker, urls[1]);
        // An attempt that ends frees its member.
        drop(second);
        assert_eq!(counts(), [2, 2, 0]);
        let sixth = Placed::on(&running, &candidates, 0);
        assert_eq!(sixth.worker, urls[2]);
        drop((first, third, fourth, fifth, sixth));
        assert!(running.lock().unwrap().is_empty());
        // Only one candidate: it is placed whatever it runs.
        let only = [&urls[0]];
        let mut busy = HashMap::new();
        busy.insert(urls[0].clone(), 5);
        assert_eq!(least_loaded(&only, &busy, 7), &urls[0]);
    }

    #[test]
    fn backoff_grows_and_is_bounded() {
        assert_eq!(backoff(1), Duration::from_millis(100));
        assert!(backoff(2) > backoff(1));
        assert_eq!(backoff(30), Duration::from_secs(2));
    }

    async fn physical(sql: &str) -> Arc<dyn ExecutionPlan> {
        use datafusion::arrow::array::{Float64Array, Int64Array};
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::arrow::record_batch::RecordBatch;
        use datafusion::prelude::SessionContext;

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
            Field::new("f", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 2, 3])),
                Arc::new(Int64Array::from(vec![10, 20, 30, 40])),
                Arc::new(Float64Array::from(vec![0.1, 0.2, 0.3, 0.4])),
            ],
        )
        .unwrap();
        let context = SessionContext::new();
        context.register_batch("t", batch).unwrap();
        context
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn stages_that_reproduce_their_outputs_are_told_apart() {
        for (sql, expected) in [
            ("SELECT k, v + 1 FROM t WHERE v > 15", true),
            (
                "SELECT k, count(*), count(DISTINCT v), sum(v), min(f), max(f) FROM t GROUP BY k",
                true,
            ),
            ("SELECT a.k, b.v FROM t a JOIN t b ON a.k = b.k", true),
            ("SELECT * FROM t ORDER BY v", true),
            // Volatile expressions.
            ("SELECT * FROM t WHERE random() < 2", false),
            ("SELECT k, random() FROM t", false),
            // Limits keep whichever rows come first.
            ("SELECT * FROM t LIMIT 3", false),
            ("SELECT * FROM t ORDER BY v LIMIT 2", false),
            // Order-dependent results.
            ("SELECT k, sum(f) FROM t GROUP BY k", false),
            ("SELECT k, array_agg(v) FROM t GROUP BY k", false),
            ("SELECT k, first_value(v) FROM t GROUP BY k", false),
            ("SELECT k, row_number() OVER (ORDER BY v) FROM t", false),
        ] {
            let plan = physical(sql).await;
            assert_eq!(
                determinate(&plan),
                expected,
                "{sql}\n{}",
                displayable(plan.as_ref()).indent(true)
            );
        }
    }

    /// A staged task's failure names the worker it ran on once: a failed
    /// call to the worker by the name the worker's channel gave it (node id
    /// and address), any other failure by the worker's URL.
    #[test]
    fn failed_attempts_name_their_worker_once() {
        let worker = Url::parse("http://127.0.0.1:1/").unwrap();
        // As a worker's channel names a failed call, and as DataFusion
        // Distributed returns it.
        let named = |name: &str| {
            DataFusionError::Context(
                format!("the call to query worker {name} failed"),
                Box::new(DataFusionError::External(Box::new(
                    tonic::Status::unavailable("tcp connect error"),
                ))),
            )
        };
        // By node id and address, or by address alone (a worker outside
        // the membership).
        for name in ["node-1 at 127.0.0.1:1", "at 127.0.0.1:1"] {
            assert_eq!(attempt_place(&worker, &named(name)), "", "{name}");
            let shared = DataFusionError::Shared(Arc::new(named(name)));
            assert_eq!(attempt_place(&worker, &shared), "", "{name}");
        }
        // A task's own error, one it reports as text from a worker it
        // called, and failed calls of the task to other workers, which
        // DataFusion Distributed returns with their context.
        for error in [
            DataFusionError::Execution("division by zero".to_string()),
            DataFusionError::Execution(named("node-1 at 127.0.0.1:1").to_string()),
            named("node-2 at 127.0.0.1:12"),
            named("at 127.0.0.11:1"),
        ] {
            assert_eq!(
                attempt_place(&worker, &error),
                " on http://127.0.0.1:1/",
                "{error}"
            );
        }
    }
}
