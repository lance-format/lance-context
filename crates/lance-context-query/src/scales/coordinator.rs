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
//! query at once, and the query's deadline is never extended. Attempts
//! write to paths of their own. Once every task of a stage succeeded, the
//! coordinator commits the stage's manifest, which names exactly one
//! attempt per task; readers only read what a manifest names, so the output
//! of an attempt that was not committed is never read. A manifest is
//! committed once (the first commit stands). When the query ends, however
//! it ends, its intermediate objects are removed, and once more after
//! [`LATE_WRITE_GRACE`]: attempts the query stopped waiting for (cancelled,
//! or running when another task failed the query) can still create objects
//! or, on a local file system, directories until their workers see the
//! cancellation. Whatever is left after that, members sweep once it is
//! older than the retention.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use bytes::Bytes;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{internal_err, Result};
use datafusion::error::DataFusionError;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    collect, displayable, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
};
use datafusion_distributed::{
    display_plan_ascii, BroadcastExec, DistributedCodec, DistributedExec, NetworkBoundary,
    NetworkBoundaryExt, NetworkBroadcastExec, NetworkCoalesceExec, NetworkShuffleExec, Stage,
};
use datafusion_proto::physical_plan::AsExecutionPlan;
use datafusion_proto::protobuf::PhysicalPlanNode;
use futures::future::BoxFuture;
use futures::{FutureExt, StreamExt, TryStreamExt};
use prost::Message;
use tokio::sync::Semaphore;
use url::Url;
use uuid::Uuid;

use super::exec::{
    specialize_for_task, written_objects, ExchangeKind, MaterializeExec, MaterializedReadExec,
    ScalesRuntime, TaskOutputSpec,
};
use super::storage::{AttemptId, CommittedTask, ObjectCompression, ScalesStorage, StageManifest};
use crate::error::{find_error, ErrorCode, QueryError};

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
    /// Attempts a task gets before its query fails (1: no retries).
    pub task_attempts: u32,
    /// Tasks of one query running at once; 0: one per ready pool member.
    pub max_running_tasks: usize,
    /// Intermediate outputs of queries that no longer run are removed once
    /// their newest object is this old. Longer than any query may live.
    pub retention: Duration,
}

impl fmt::Debug for ScalesConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScalesConfig")
            .field("storage_uri", &self.storage_uri)
            .field("has_storage_options", &self.storage_options.is_some())
            .field("compression", &self.compression)
            .field("task_attempts", &self.task_attempts)
            .field("max_running_tasks", &self.max_running_tasks)
            .field("retention", &self.retention)
            .finish()
    }
}

impl ScalesConfig {
    pub fn new(storage_uri: impl Into<String>) -> Self {
        Self {
            storage_uri: storage_uri.into(),
            storage_options: None,
            compression: ObjectCompression::default(),
            task_attempts: 3,
            max_running_tasks: 0,
            retention: Duration::from_secs(24 * 60 * 60),
        }
    }

    pub fn validate(&self) -> Result<(), QueryError> {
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
        Ok(())
    }
}

/// Where the tasks of staged queries may run.
pub trait TaskPlacement: fmt::Debug + Send + Sync {
    /// The worker URL of the node that coordinates (the query's owner).
    fn owner(&self) -> &Url;
    /// The members ready to run tasks now.
    fn ready_workers(&self) -> Vec<Url>;
}

/// One committed stage of a staged query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageSummary {
    pub stage: usize,
    pub tasks: usize,
    /// Rows the stage wrote, in total and for its tasks that wrote the
    /// fewest and the most.
    pub rows: u64,
    pub min_task_rows: u64,
    pub max_task_rows: u64,
    /// Bytes the stage wrote to the intermediate storage.
    pub bytes: u64,
}

/// What a staged query has done so far.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProgressSnapshot {
    /// Task attempts started, and those of them on other members than the
    /// owner.
    pub attempts: u64,
    pub remote_attempts: u64,
    /// Attempts that failed and were tried again.
    pub retries: u64,
    /// Committed stages, by stage number.
    pub stages: Vec<StageSummary>,
}

/// Progress of one staged query, shared with its handle.
#[derive(Debug, Default)]
pub struct ScalesProgress {
    inner: Mutex<ProgressSnapshot>,
}

impl ScalesProgress {
    pub fn snapshot(&self) -> ProgressSnapshot {
        self.lock().clone()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ProgressSnapshot> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn attempt_started(&self, remote: bool) {
        let mut progress = self.lock();
        progress.attempts += 1;
        progress.remote_attempts += u64::from(remote);
    }

    fn retried(&self) {
        self.lock().retries += 1;
    }

    fn committed(&self, manifest: &StageManifest) {
        let rows: Vec<u64> = manifest
            .tasks
            .iter()
            .map(|task| task.partitions.iter().map(|object| object.rows).sum())
            .collect();
        let summary = StageSummary {
            stage: manifest.stage,
            tasks: manifest.tasks.len(),
            rows: rows.iter().sum(),
            min_task_rows: rows.iter().copied().min().unwrap_or(0),
            max_task_rows: rows.iter().copied().max().unwrap_or(0),
            bytes: manifest.bytes(),
        };
        let mut progress = self.lock();
        progress.stages.retain(|stage| stage.stage != summary.stage);
        progress.stages.push(summary);
        progress.stages.sort_by_key(|stage| stage.stage);
    }
}

/// A stage below the head, as the distributed planner made it.
#[derive(Debug)]
struct StagePlan {
    num: usize,
    tasks: usize,
    plan: Arc<dyn ExecutionPlan>,
    /// How the stage's consumer reads it.
    kind: ExchangeKind,
    /// Stages its plan reads.
    inputs: Vec<usize>,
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
fn collect_stages(
    plan: &Arc<dyn ExecutionPlan>,
    stages: &mut BTreeMap<usize, StagePlan>,
) -> Result<Vec<usize>> {
    let mut inputs = Vec::new();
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
        stages.insert(
            stage.num,
            StagePlan {
                num: stage.num,
                tasks: stage.tasks,
                plan: Arc::clone(&stage.plan),
                kind,
                inputs: nested,
            },
        );
        inputs.push(stage.num);
        // The stage's own plan was walked above.
        Ok(TreeNodeRecursion::Jump)
    })?;
    match failure {
        Some(error) => Err(error),
        None => Ok(inputs),
    }
}

/// `plan` with every network boundary replaced by a reader of the committed
/// stage it reads.
fn with_readers(
    plan: &Arc<dyn ExecutionPlan>,
    manifests: &HashMap<usize, Arc<StageManifest>>,
    storage_uri: &str,
    runtime: &Arc<ScalesRuntime>,
) -> Result<Arc<dyn ExecutionPlan>> {
    Arc::clone(plan)
        .transform_down(|node| {
            let Some(boundary) = node.as_network_boundary() else {
                return Ok(Transformed::no(node));
            };
            let stage = boundary.input_stage().num();
            let Some(manifest) = manifests.get(&stage) else {
                return internal_err!("stage {stage} has not been committed");
            };
            let reader = MaterializedReadExec::new(
                exchange_kind(&node)?,
                storage_uri.to_string(),
                Arc::clone(manifest),
                Arc::clone(node.properties()),
                Arc::clone(runtime),
            );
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

/// Runs the stages of one query.
struct Coordinator {
    query: String,
    config: ScalesConfig,
    runtime: Arc<ScalesRuntime>,
    placement: Arc<dyn TaskPlacement>,
    progress: Arc<ScalesProgress>,
    stages: BTreeMap<usize, StagePlan>,
    slots: Semaphore,
    next_worker: AtomicUsize,
}

impl Coordinator {
    /// Run the stage `num` after the stages it reads; returns the manifests
    /// of the stage and of every stage below it.
    fn run_stage<'a>(
        &'a self,
        num: usize,
        context: &'a Arc<TaskContext>,
        storage: &'a ScalesStorage,
    ) -> BoxFuture<'a, Result<HashMap<usize, Arc<StageManifest>>, QueryError>> {
        async move {
            let stage = self.stages.get(&num).ok_or_else(|| {
                QueryError::new(ErrorCode::Internal, format!("stage {num} is unknown"))
            })?;
            let below = futures::future::try_join_all(
                stage
                    .inputs
                    .iter()
                    .map(|input| self.run_stage(*input, context, storage)),
            )
            .await?;
            let mut manifests: HashMap<usize, Arc<StageManifest>> =
                below.into_iter().flatten().collect();
            let plan = with_readers(
                &stage.plan,
                &manifests,
                &self.config.storage_uri,
                &self.runtime,
            )?;
            let plan = match stage.kind {
                ExchangeKind::Broadcast => without_broadcast_head(plan),
                ExchangeKind::Shuffle | ExchangeKind::Coalesce => plan,
            };
            let codec = DistributedCodec::new_combined_with_user(context.session_config());
            let tasks = futures::future::try_join_all((0..stage.tasks).map(|task| {
                let encoded = specialize_for_task(Arc::clone(&plan), task, stage.tasks)
                    .and_then(|plan| PhysicalPlanNode::try_from_physical_plan(plan, &codec))
                    .map(|node| Bytes::from(node.encode_to_vec()));
                async move { self.run_task(stage, task, encoded?, context).await }
            }))
            .await?;
            let manifest = StageManifest {
                query: self.query.clone(),
                stage: num,
                tasks,
            };
            let manifest = if storage.commit_manifest(&manifest).await? {
                manifest
            } else {
                // Committed before: the first commit stands.
                storage
                    .read_manifest(&self.query, num)
                    .await?
                    .ok_or_else(|| {
                        QueryError::new(
                            ErrorCode::IntermediateUnavailable,
                            format!("the manifest of stage {num} was committed but cannot be read"),
                        )
                    })?
            };
            self.progress.committed(&manifest);
            manifests.insert(num, Arc::new(manifest));
            Ok(manifests)
        }
        .boxed()
    }

    /// Run one task of `stage` until an attempt succeeds, the failure is not
    /// one another attempt may avoid, or the attempts run out.
    async fn run_task(
        &self,
        stage: &StagePlan,
        task: usize,
        plan: Bytes,
        context: &Arc<TaskContext>,
    ) -> Result<CommittedTask, QueryError> {
        let mut failed_on: Vec<Url> = Vec::new();
        let mut attempt = 0;
        loop {
            let worker = self.place(&failed_on)?;
            let spec = TaskOutputSpec {
                storage_uri: self.config.storage_uri.clone(),
                attempt: AttemptId {
                    query: self.query.clone(),
                    stage: stage.num,
                    task,
                    attempt,
                },
                task_count: stage.tasks,
                compression: self.config.compression,
            };
            let head =
                MaterializeExec::encoded(plan.clone(), spec.clone(), Arc::clone(&self.runtime))
                    .with_worker(worker.clone());
            let query = one_task_query(head).map_err(QueryError::from)?;
            let result = {
                let _slot = self.slots.acquire().await.map_err(|_| {
                    QueryError::new(ErrorCode::Internal, "the task slots were closed")
                })?;
                self.progress
                    .attempt_started(&worker != self.placement.owner());
                collect(query, Arc::clone(context)).await
            };
            let error = match result {
                Ok(batches) => {
                    return Ok(CommittedTask {
                        task,
                        attempt,
                        worker: worker.to_string(),
                        partitions: written_objects(&batches)?,
                    })
                }
                Err(error) => error,
            };
            let classified = QueryError::from_datafusion(&error);
            attempt += 1;
            let describe = |what: &str| {
                QueryError::new(
                    classified.code,
                    format!(
                        "staged task {task} of stage {} {what} on {worker}: {}",
                        stage.num, classified.message
                    ),
                )
            };
            if !retryable(&error, &classified) {
                return Err(describe("failed"));
            }
            if attempt >= self.config.task_attempts {
                return Err(describe(&format!(
                    "failed {attempt} attempt(s), the last one"
                )));
            }
            tracing::warn!(
                query = %self.query,
                stage = stage.num,
                task,
                attempt,
                %worker,
                code = %classified.code.as_str(),
                error = %classified.message,
                "a staged task failed; trying it again"
            );
            self.progress.retried();
            self.remove_attempt(spec.attempt);
            failed_on.push(worker);
            tokio::time::sleep(backoff(attempt)).await;
        }
    }

    /// The member for a task's next attempt: round robin over the ready
    /// members, avoiding those the task already failed on while others are
    /// ready.
    fn place(&self, failed_on: &[Url]) -> Result<Url, QueryError> {
        let ready = self.placement.ready_workers();
        if ready.is_empty() {
            return Err(QueryError::new(
                ErrorCode::ResourcesExhausted,
                "no query pool member is ready to execute tasks",
            ));
        }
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
        Ok(candidates[next % candidates.len()].clone())
    }

    /// Remove a failed attempt's objects in the background (the query's
    /// removal at its end covers whatever this misses).
    fn remove_attempt(&self, attempt: AttemptId) {
        let runtime = Arc::clone(&self.runtime);
        let uri = self.config.storage_uri.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                if let Ok(storage) = runtime.storage(&uri).await {
                    let _ = storage.remove_attempt(&attempt).await;
                }
            });
        }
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
}

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let runtime = Arc::clone(&self.runtime);
        let uri = std::mem::take(&mut self.uri);
        let query = std::mem::take(&mut self.query);
        handle.spawn(async move {
            for pass in 0..2 {
                if pass > 0 {
                    tokio::time::sleep(LATE_WRITE_GRACE).await;
                }
                let removed = match runtime.storage(&uri).await {
                    Ok(storage) => storage.remove_query(&query).await,
                    Err(error) => Err(error),
                };
                if let Err(error) = removed {
                    tracing::warn!(
                        %query,
                        error = %error.message,
                        "cannot remove a staged query's intermediate outputs; the sweep will"
                    );
                    return;
                }
            }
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
            "ScalesExec: storage={}, compression={:?}, task_attempts={}",
            self.config.storage_uri, self.config.compression, self.config.task_attempts
        )?;
        // After execution (EXPLAIN ANALYZE), what the stages did.
        let progress = self.progress.snapshot();
        if progress.attempts > 0 {
            write!(
                f,
                ", attempts={}, remote_attempts={}, retries={}",
                progress.attempts, progress.remote_attempts, progress.retries
            )?;
            for stage in &progress.stages {
                write!(
                    f,
                    ", stage {}=[tasks={}, rows={}, task_rows={}..{}, bytes={}]",
                    stage.stage,
                    stage.tasks,
                    stage.rows,
                    stage.min_task_rows,
                    stage.max_task_rows,
                    stage.bytes
                )?;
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
        let mut stages = BTreeMap::new();
        let head_inputs = collect_stages(&self.head, &mut stages)?;
        let ready = self.placement.ready_workers().len().max(1);
        let slots = match self.config.max_running_tasks {
            0 => ready,
            limit => limit,
        };
        let coordinator = Arc::new(Coordinator {
            query: self.query.clone(),
            config: self.config.clone(),
            runtime: Arc::clone(&self.runtime),
            placement: Arc::clone(&self.placement),
            progress: Arc::clone(&self.progress),
            stages,
            slots: Semaphore::new(slots),
            next_worker: AtomicUsize::new(0),
        });
        let cleanup = RemoveOnDrop {
            runtime: Arc::clone(&self.runtime),
            uri: self.config.storage_uri.clone(),
            query: self.query.clone(),
        };
        let head = Arc::clone(&self.head);
        let executed = Arc::clone(&self.executed);
        let staging_time = MetricBuilder::new(&self.metrics).subset_time("staging_time", 0);
        let stream = futures::stream::once(async move {
            let timer = staging_time.timer();
            let storage = coordinator
                .runtime
                .storage(&coordinator.config.storage_uri)
                .await?;
            let below = futures::future::try_join_all(
                head_inputs
                    .iter()
                    .map(|input| coordinator.run_stage(*input, &context, &storage)),
            )
            .await?;
            let manifests: HashMap<usize, Arc<StageManifest>> =
                below.into_iter().flatten().collect();
            let head = with_readers(
                &head,
                &manifests,
                &coordinator.config.storage_uri,
                &coordinator.runtime,
            )?;
            timer.done();
            let _ = executed.set(Arc::clone(&head));
            Ok::<_, QueryError>(head.execute(0, context)?)
        })
        .map_err(QueryError::into_datafusion)
        .try_flatten()
        // The intermediate outputs go once the head stage stops reading.
        .map(move |batch| {
            let _ = &cleanup;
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

    #[test]
    fn backoff_grows_and_is_bounded() {
        assert_eq!(backoff(1), Duration::from_millis(100));
        assert!(backoff(2) > backoff(1));
        assert_eq!(backoff(30), Duration::from_secs(2));
    }
}
