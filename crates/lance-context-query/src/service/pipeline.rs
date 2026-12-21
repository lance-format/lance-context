//! Reserve all slots of a static streaming graph before DFD registers any
//! stage. A global process-identity order prevents cycles while owners wait
//! for capacity. Earlier leases renew during later acquisitions; a refusal
//! or cancellation releases the partial reservation set. Before any task
//! starts, a worker that refuses because it is draining or replaced, or
//! whose reservation fails in this node's transport (it is unreachable, or
//! the connection broke, which may lose a grant that then lapses with its
//! lease), is left out, and so is a worker that did not answer the release
//! of its share; the graph is placed again on the others, which include the
//! new process of a replaced member once a probe found it ready.
//!
//! A worker accepts a registered task only once the task claimed one of the
//! slots reserved there, and the task keeps that slot until its coordinator
//! stream ends; an expired or released lease returns only unclaimed slots.
//! Until the owner has seen every task placed on a worker accepted, a failed
//! renewal of that worker's lease fails the query. After that, the worker's
//! own answer that the lease expired or was released (after an owner stall
//! longer than the lease, say) does not fail the query: it counts as contact
//! with the worker, like a renewal the worker granted, and renewals go on.
//! Any other failure (a timeout, a lost connection) fails the query only
//! once the worker answered no renewal for a whole lease (see [`maintain`]).
//! Renewals are the owner's prompt check of a worker whose tasks other
//! workers read: if only a task's coordinator stream is lost, DFD reports it
//! when the query's output ends, not before. Like the task registrations,
//! renewals and releases keep reaching a worker that leaves this node's view
//! of the pool membership. A lease is released when the query ends or fails,
//! which frees nothing a registered task holds.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use arrow_array::RecordBatch;
use async_trait::async_trait;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::DataFusionError;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{execute_stream, ExecutionPlan};
use datafusion_distributed::{
    ChannelResolver, CoordinatorToWorkerMsg, ExecuteTaskRequest, GetWorkerInfoRequest,
    GetWorkerInfoResponse, NetworkBoundaryExt, RouteTasksEventResponse, WorkerChannel,
    WorkerToCoordinatorMsg,
};
use futures::stream::BoxStream;
use futures::{Stream, StreamExt, TryStreamExt};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tonic::codegen::http::{HeaderMap, HeaderValue};
use url::Url;
use uuid::Uuid;

#[cfg(test)]
#[path = "pipeline_runtime_tests.rs"]
mod runtime_tests;

use super::stream_samples::StreamSamples;
use crate::error::{ErrorCode, QueryError};
use crate::history::{Recorder, TaskSampling};
use crate::pool::{NodePool, PoolChannels, ReservationFailure, ReservationTokens};
use crate::worker_protocol::split_worker_url;
use crate::worker_reservations::{
    reservation_ended, Operation, ReservationReply, ReservationRequest,
};

#[derive(Default)]
pub(crate) struct PipelineRoutes {
    routes: Mutex<VecDeque<Vec<Url>>>,
    tokens: ReservationTokens,
    /// For each worker, the slots of the pipeline's share there that no
    /// task registration the worker accepted has claimed yet.
    unclaimed: Mutex<HashMap<Url, Arc<AtomicU32>>>,
    /// While the pipeline runs, where a failed task registration fails its
    /// query (see [`PipelineRoutes::registration_failed`]).
    failures: Mutex<Option<mpsc::Sender<QueryError>>>,
    /// Set when the query asked for samples: each task registration asks
    /// its worker to sample the task (see [`crate::worker_series`]).
    samples: OnceLock<Arc<StreamSamples>>,
    /// The worker of each registered task.
    workers: Arc<TaskWorkers>,
}

/// The worker each task of a streaming query was registered with, by stage
/// and task number, as the task's registration names them.
#[derive(Debug, Default)]
pub(crate) struct TaskWorkers(Mutex<BTreeMap<(usize, usize), Url>>);

impl TaskWorkers {
    fn insert(&self, stage: usize, task: usize, url: &Url) {
        // The worker's address: the process identity a task URL carries
        // does not tell workers apart within one query.
        let mut address = url.clone();
        address.set_fragment(None);
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert((stage, task), address);
    }

    /// The worker of each registered task of `stage`, by task number.
    pub(crate) fn of_stage(&self, stage: usize) -> BTreeMap<usize, String> {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .range((stage, 0)..=(stage, usize::MAX))
            .map(|((_, task), url)| (*task, url.to_string()))
            .collect()
    }
}

impl PipelineRoutes {
    /// Where the pipeline's tasks were registered.
    pub(crate) fn workers(&self) -> Arc<TaskWorkers> {
        Arc::clone(&self.workers)
    }

    /// The channels the pipeline's tasks are registered and read through:
    /// each call carries the reservation token of the worker it goes to.
    pub fn channels(self: &Arc<Self>, channels: &PoolChannels) -> PipelineChannels {
        PipelineChannels {
            channels: channels.with_reservations(Arc::clone(&self.tokens)),
            routes: Arc::clone(self),
        }
    }

    /// Count a task registration the worker at `url` accepted. The worker
    /// accepts a pipeline's task only once the task claimed one of the
    /// slots reserved there, and refuses it otherwise (see
    /// [`crate::worker_reservations::WorkerReservations::claim`]).
    fn claimed(&self, url: &Url) {
        if let Some(unclaimed) = self
            .unclaimed
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(url)
        {
            let _ = unclaimed.try_update(Ordering::AcqRel, Ordering::Acquire, |slots| {
                slots.checked_sub(1)
            });
        }
    }

    /// Fail the running pipeline's query: a task's registration failed.
    /// DataFusion Distributed sends each task's plan from a task of its own
    /// and drops what fails there, so the task's readers would wait out
    /// their plan timeout before the query failed.
    fn registration_failed(&self, error: QueryError) {
        if let Some(failures) = self
            .failures
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
        {
            let _ = failures.try_send(error);
        }
    }

    /// DFD 3.0 prepares static stages in postorder. The plan traversal below
    /// uses that same order, and validates every actual stage's task count.
    pub fn route(&self, tasks: usize) -> datafusion::common::Result<RouteTasksEventResponse> {
        let urls = self
            .routes
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pop_front();
        match urls {
            Some(urls) if urls.len() == tasks => Ok(RouteTasksEventResponse::new(urls)),
            _ => Err(QueryError::new(
                ErrorCode::Internal,
                "the streaming graph changed after its pipeline slots were reserved",
            )
            .into_datafusion()),
        }
    }
}

/// The channel resolver of a streaming pipeline's coordinator. Its calls
/// carry the reservation token of the worker they go to, and it counts the
/// task registrations each worker accepted against that worker's share.
pub(crate) struct PipelineChannels {
    channels: PoolChannels,
    routes: Arc<PipelineRoutes>,
}

#[async_trait]
impl ChannelResolver for PipelineChannels {
    async fn get_worker_client_for_url(
        &self,
        url: &Url,
    ) -> Result<Box<dyn WorkerChannel>, DataFusionError> {
        Ok(Box::new(ClaimingChannel {
            inner: self.channels.get_worker_client_for_url(url).await?,
            url: url.clone(),
            routes: Arc::clone(&self.routes),
        }))
    }
}

/// A worker client that counts each task registration (coordinator channel)
/// the worker accepted, and fails the query when one fails.
struct ClaimingChannel {
    inner: Box<dyn WorkerChannel>,
    url: Url,
    routes: Arc<PipelineRoutes>,
}

#[async_trait]
impl WorkerChannel for ClaimingChannel {
    async fn coordinator_channel(
        &mut self,
        headers: HeaderMap,
        c2w_stream: BoxStream<'static, CoordinatorToWorkerMsg>,
    ) -> datafusion::common::Result<
        BoxStream<'static, datafusion::common::Result<WorkerToCoordinatorMsg>>,
    > {
        let (headers, c2w_stream) = registered(&self.routes, &self.url, headers, c2w_stream).await;
        match self.inner.coordinator_channel(headers, c2w_stream).await {
            Ok(replies) => {
                self.routes.claimed(&self.url);
                Ok(replies)
            }
            Err(error) => {
                // Named after its worker (see crate::pool::NamedWorkerChannel).
                let failure = QueryError::from_datafusion(&error);
                tracing::warn!(
                    worker = %self.url,
                    code = %failure.code.as_str(),
                    error = %failure.message,
                    "a streaming task could not be registered with its worker; the query fails"
                );
                self.routes.registration_failed(QueryError::new(
                    failure.code,
                    format!(
                        "a streaming task could not be registered: {}",
                        failure.message
                    ),
                ));
                Err(error)
            }
        }
    }

    async fn execute_task(
        &mut self,
        headers: HeaderMap,
        request: ExecuteTaskRequest,
        metrics: ExecutionPlanMetricsSet,
        task_ctx: &Arc<TaskContext>,
    ) -> datafusion::common::Result<Vec<BoxStream<'static, datafusion::common::Result<RecordBatch>>>>
    {
        self.inner
            .execute_task(headers, request, metrics, task_ctx)
            .await
    }

    async fn get_worker_info(
        &mut self,
        request: GetWorkerInfoRequest,
    ) -> datafusion::common::Result<GetWorkerInfoResponse> {
        self.inner.get_worker_info(request).await
    }
}

/// Read which task `stream` registers with the worker at `url` from its
/// first message (DataFusion Distributed sends that message at once): keep
/// the task's worker and, when the query asked for samples, ask the worker
/// to sample the task.
async fn registered(
    routes: &PipelineRoutes,
    url: &Url,
    mut headers: HeaderMap,
    mut stream: BoxStream<'static, CoordinatorToWorkerMsg>,
) -> (HeaderMap, BoxStream<'static, CoordinatorToWorkerMsg>) {
    let Some(first) = stream.next().await else {
        return (headers, stream);
    };
    if let CoordinatorToWorkerMsg::SetPlanRequest(request) = &first {
        routes
            .workers
            .insert(request.task_key.stage_id, request.task_key.task_number, url);
        if let Some(value) = routes
            .samples
            .get()
            .and_then(|samples| samples.register(url, request))
        {
            headers.insert(crate::worker_series::HEADER, value);
        }
    }
    let stream = futures::stream::once(async move { first })
        .chain(stream)
        .boxed();
    (headers, stream)
}

pub(crate) struct PipelineAdmission {
    pool: Arc<NodePool>,
    owner: Url,
    query_id: String,
    demands: Vec<usize>,
    routes: Arc<PipelineRoutes>,
    next_worker: Arc<AtomicUsize>,
    started: AtomicBool,
}

impl PipelineAdmission {
    pub fn new(
        plan: &Arc<dyn ExecutionPlan>,
        pool: Arc<NodePool>,
        owner: Url,
        query_id: &str,
        routes: Arc<PipelineRoutes>,
        next_worker: Arc<AtomicUsize>,
    ) -> Result<Self, QueryError> {
        let mut demands = Vec::new();
        Arc::clone(plan)
            .transform_up(|node| {
                if let Some(boundary) = node.as_network_boundary() {
                    demands.push(boundary.input_stage().task_count());
                }
                Ok(Transformed::no(node))
            })
            .map_err(QueryError::from)?;
        if demands.contains(&0) {
            return Err(QueryError::new(
                ErrorCode::Internal,
                "a streaming stage has no tasks",
            ));
        }
        Ok(Self {
            pool,
            owner,
            query_id: query_id.to_string(),
            demands,
            routes,
            next_worker,
            started: AtomicBool::new(false),
        })
    }

    /// Sample the pipeline's streaming tasks where they run, as `sampling`
    /// asks, for the query's `history`, which takes their samples once
    /// execution ends ([`Self::collect_samples`]). Call before it executes.
    pub(crate) fn arm_samples(&self, sampling: TaskSampling, history: Arc<Recorder>) {
        let _ = self.routes.samples.set(Arc::new(StreamSamples::new(
            &self.query_id,
            sampling,
            history,
        )));
    }

    /// Read the samples the workers took of the pipeline's streaming tasks
    /// into the query's history, waiting at most `wait` for them. Call once
    /// the plan's stream is gone, which ends the tasks.
    pub(crate) async fn collect_samples(&self, wait: Duration) {
        if let Some(samples) = self.routes.samples.get() {
            samples
                .collect(&self.pool.channels(), &self.owner, wait)
                .await;
        }
    }

    pub fn execute(
        self: &Arc<Self>,
        plan: Arc<dyn ExecutionPlan>,
        context: Arc<TaskContext>,
    ) -> SendableRecordBatchStream {
        let schema = plan.schema();
        let admission = Arc::clone(self);
        let stream = futures::stream::once(async move {
            let lease = admission
                .acquire()
                .await
                .map_err(QueryError::into_datafusion)?;
            lease
                .execute(plan, context)
                .map_err(QueryError::into_datafusion)
        })
        .try_flatten();
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }

    pub(super) async fn acquire(&self) -> Result<ActivePipeline, QueryError> {
        if self.started.swap(true, Ordering::AcqRel) {
            return Err(QueryError::new(
                ErrorCode::Internal,
                "a streaming pipeline cannot execute twice",
            ));
        }
        // Workers the next placement leaves out. A worker that refused the
        // pipeline without reserving anything (draining, stopping, replaced
        // or unreachable before any of its tasks started, which this node's
        // last probe may not show yet), or whose reservation failed in the
        // connection to it, is probed again first, for at most the probe
        // timeout, so that the next round can pin a new process that
        // replaced the one this node pinned. A worker that did not answer
        // the release of the share it had granted may hold that share until
        // its lease expires: placed on it again, the pipeline would queue
        // behind, or be refused for, its own slots. Every round leaves out
        // at least one more worker, and there are at most as many rounds as
        // the pool has members.
        let mut excluded: Vec<Url> = Vec::new();
        // Once the remaining workers cannot take the pipeline, the query
        // fails as the first refusal did, whatever the later rounds ran into
        // (too few slots left, a full worker queue): that refusal is why
        // they ran.
        let mut refusal: Option<QueryError> = None;
        let mut rounds = 0;
        loop {
            let capacity: Vec<_> = self
                .pool
                .ready_worker_capacity()
                .into_iter()
                .filter(|(url, _, _)| !excluded.contains(url))
                .collect();
            let reserved = match place(&self.demands, &capacity, &self.owner, &self.next_worker) {
                Ok((routes, counts)) => self
                    .reserve(&capacity, counts)
                    .await
                    .map(|reserved| (routes, reserved)),
                Err(error) => Err(error),
            };
            let (routes, reserved) = match reserved {
                Ok(reserved) => reserved,
                Err(error) => {
                    let Some(first) = refusal else {
                        return Err(error);
                    };
                    tracing::warn!(
                        query = %self.query_id,
                        code = %error.code.as_str(),
                        error = %error.message,
                        "the other ready workers cannot take a streaming pipeline a worker refused"
                    );
                    return Err(first);
                }
            };
            match reserved {
                Reserved::Granted(active) => {
                    *self.routes.routes.lock().unwrap_or_else(|p| p.into_inner()) = routes.into();
                    return Ok(active);
                }
                Reserved::Refused {
                    worker,
                    error,
                    unreleased,
                } => {
                    rounds += 1;
                    if rounds >= self.pool.size().max(1) {
                        return Err(refusal.unwrap_or(error));
                    }
                    tracing::warn!(
                        query = %self.query_id,
                        %worker,
                        error = %error.message,
                        "a worker refused a streaming pipeline's capacity; placing the pipeline on the other ready workers"
                    );
                    refusal.get_or_insert(error);
                    self.pool.probe_worker(&worker).await;
                    excluded.push(worker);
                    excluded.extend(unreleased);
                }
            }
        }
    }

    /// Reserve `counts` slots on the workers of `capacity`, in one global
    /// order. A worker that refuses as unavailable, or whose call fails in
    /// this node's transport (see
    /// [`crate::pool::ReservationFailure::unavailable`]), makes it return
    /// [`Reserved::Refused`] once the releases of what the others granted
    /// were answered or failed.
    async fn reserve(
        &self,
        capacity: &[(Url, usize, usize)],
        counts: Vec<u32>,
    ) -> Result<Reserved, QueryError> {
        let (errors_tx, errors) = mpsc::channel(1);
        let mut active = ActivePipeline {
            cancel: CancellationToken::new(),
            routes: Arc::clone(&self.routes),
            errors,
        };
        let channels = self.pool.channels();
        // Each lease is renewed and released through a snapshot of the
        // membership, as the tasks are registered through one: a worker that
        // leaves this node's view of the membership while its tasks run is
        // still renewed, and released at the end.
        let retained = channels.snapshot();
        // Placement preferences and configured node names may differ between
        // owners. Acquire the actual pinned processes in one total order,
        // independent of those preferences, to prevent held-slot cycles.
        let mut requests = Vec::new();
        for ((url, _, _), slots) in capacity.iter().zip(counts).filter(|(_, slots)| *slots > 0) {
            let instance = split_worker_url(url)?.1.ok_or_else(|| {
                QueryError::new(
                    ErrorCode::ExecutionFailed,
                    "pipeline capacity must name a discovered worker process",
                )
            })?;
            requests.push((instance, url, slots));
        }
        requests.sort_by_key(|(instance, _, _)| *instance);
        // Two aliases for one process would otherwise acquire that process
        // twice and could wait on capacity this pipeline already holds.
        if requests.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(QueryError::new(
                ErrorCode::ExecutionFailed,
                "the pipeline contains multiple addresses for one worker process",
            ));
        }
        let mut maintenance = Vec::new();
        for (_, url, slots) in requests {
            let request = ReservationRequest {
                operation: Operation::Reserve as i32,
                request_id: Uuid::new_v4().to_string(),
                query_id: self.query_id.clone(),
                slots,
                ..Default::default()
            };
            let result = tokio::select! {
                biased;
                Some(error) = active.errors.recv() => return Err(error),
                result = channels.try_reservation(url, request) => result,
            };
            let reply = match result {
                Ok(reply) => reply,
                Err(failure) if failure.unavailable() => {
                    // Released before the pipeline is placed again, so that
                    // it does not wait for, or get refused, its own slots. A
                    // worker that did not answer its release may still hold
                    // them, until its lease expires.
                    active.close();
                    let mut unreleased = Vec::new();
                    for (granted, task) in maintenance {
                        if !matches!(task.await, Ok(true)) {
                            tracing::warn!(
                                query = %self.query_id,
                                worker = %granted,
                                "a worker did not answer the release of a streaming pipeline's slots; leaving it out of the pipeline's next placement"
                            );
                            unreleased.push(granted);
                        }
                    }
                    return Ok(Reserved::Refused {
                        worker: url.clone(),
                        error: failure.into(),
                        unreleased,
                    });
                }
                Err(failure) => return Err(failure.into()),
            };
            let lease = validate_reply(&reply)?;
            let token = reply.token.clone();
            let mut value = HeaderValue::try_from(token.as_str()).map_err(|_| invalid_reply())?;
            value.set_sensitive(true);
            active
                .routes
                .tokens
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(url.clone(), value);
            let unclaimed = Arc::new(AtomicU32::new(slots));
            active
                .routes
                .unclaimed
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(url.clone(), Arc::clone(&unclaimed));
            // Renewal starts as soon as each worker grants capacity, even
            // while subsequent workers are still being contacted.
            let task = maintain(
                retained.clone(),
                url.clone(),
                self.query_id.clone(),
                token,
                lease,
                unclaimed,
                active.cancel.clone(),
                errors_tx.clone(),
            );
            maintenance.push((url.clone(), task));
        }
        if let Ok(error) = active.errors.try_recv() {
            return Err(error);
        }
        *self
            .routes
            .failures
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(errors_tx);
        Ok(Reserved::Granted(active))
    }
}

/// The outcome of one round of reservations for a pipeline.
enum Reserved {
    /// Every worker granted its slots.
    Granted(ActivePipeline),
    /// `worker` refused, or its call failed in this node's transport, which
    /// may have lost a grant that its lease then frees; the slots the others
    /// granted were released, except on the `unreleased` workers, which did
    /// not answer the release (it failed or timed out).
    Refused {
        worker: Url,
        error: QueryError,
        unreleased: Vec<Url>,
    },
}

fn place(
    demands: &[usize],
    capacity: &[(Url, usize, usize)],
    owner: &Url,
    next: &AtomicUsize,
) -> Result<(Vec<Vec<Url>>, Vec<u32>), QueryError> {
    let needed = demands
        .iter()
        .try_fold(0usize, |n, tasks| n.checked_add(*tasks));
    let offered = capacity
        .iter()
        .fold(0usize, |n, (_, total, _)| n.saturating_add(*total));
    let Some(needed) = needed.filter(|needed| *needed <= offered) else {
        return Err(QueryError::new(
            ErrorCode::ResourcesExhausted,
            format!("the complete streaming pipeline needs more than the {offered} task slots offered by ready workers"),
        ));
    };
    if needed == 0 {
        return Ok((Vec::new(), vec![0; capacity.len()]));
    }
    let mut counts = vec![0u32; capacity.len()];
    let mut routes = Vec::with_capacity(demands.len());
    for tasks in demands {
        let start = next.fetch_add(1, Ordering::Relaxed);
        let mut urls = Vec::with_capacity(*tasks);
        for task in 0..*tasks {
            let preferred = (*tasks == 1)
                .then(|| capacity.iter().position(|(url, _, _)| url == owner))
                .flatten();
            let indices = preferred.into_iter().chain(
                (0..capacity.len())
                    .map(|offset| start.wrapping_add(task).wrapping_add(offset) % capacity.len()),
            );
            let mut chosen = None;
            // Prefer reported free slots; total capacity is only a fallback
            // when the snapshot is stale. The RPC is the admission authority.
            for use_free in [true, false] {
                chosen = indices.clone().find(|index| {
                    let (_, total, free) = &capacity[*index];
                    (counts[*index] as usize) < if use_free { *free } else { *total }
                });
                if chosen.is_some() {
                    break;
                }
            }
            let index = chosen.ok_or_else(|| {
                QueryError::new(
                    ErrorCode::ResourcesExhausted,
                    "no worker can fit the complete streaming pipeline",
                )
            })?;
            counts[index] = counts[index].checked_add(1).ok_or_else(|| {
                QueryError::new(
                    ErrorCode::ResourcesExhausted,
                    "streaming pipeline task count overflow",
                )
            })?;
            urls.push(capacity[index].0.clone());
        }
        routes.push(urls);
    }
    Ok((routes, counts))
}

fn validate_reply(reply: &ReservationReply) -> Result<Duration, QueryError> {
    if Uuid::parse_str(&reply.token)
        .ok()
        .is_none_or(|id| id.is_nil())
        || !(100..=300_000).contains(&reply.lease_millis)
    {
        return Err(invalid_reply());
    }
    Ok(Duration::from_millis(reply.lease_millis))
}

fn invalid_reply() -> QueryError {
    QueryError::new(
        ErrorCode::ExecutionFailed,
        "invalid worker pipeline reservation reply",
    )
}

/// Renew a granted reservation until `cancel`, then release it. The returned
/// task ends once the release was answered or failed, with whether the
/// worker answered it: until then, or its lease expires, the worker may still
/// hold the slots. `channels` is a membership snapshot (see
/// [`PoolChannels::snapshot`]), so a worker that leaves this node's view of
/// the membership keeps being renewed and released.
///
/// While some of the share's slots are `unclaimed`, a failed renewal fails
/// the query through `errors` and ends the renewals: the worker refuses a
/// task that registers after the lease expired or was released. Once every
/// slot was claimed, the registered tasks hold their slots themselves, and
/// neither expiry nor release takes them away:
/// - The worker's answer that the lease expired or was released (after an
///   owner stall longer than the lease, say) is logged once and counts as
///   contact, like a renewal the worker granted. Renewals go on, each finding
///   the lease ended, so that losing the worker later is still detected.
/// - Any other failure (a timeout, a connection that broke or could not be
///   made, a replaced process) is logged, and renewals go on at their usual
///   interval. If a renewal that started a whole lease after the last one
///   the worker answered (or the grant) fails too, the query fails through
///   `errors`, with an error that names the worker: the owner has probably
///   lost its path to the worker, and must not wait until HTTP/2 keep-alive
///   (20 to 30 s by default) closes the connection of the task
///   registrations, which frees their slots on the worker although the tasks
///   may still stream to other workers. That happens at most a lease and one
///   renewal timeout (the pool's connect timeout, at least 2 s) after the
///   last answered renewal started, or a lease and two timeouts when a third
///   of the lease is shorter than the timeout and renewals run back to back.
///   Measuring from when renewals start, not from when they fail, keeps an
///   owner stall shorter than the lease harmless: a renewal under way across
///   it can time out once the owner resumes, and the next one succeeds. A
///   stall that delays a renewal's start past the deadline (one longer than
///   two thirds of the lease can) leaves the decision to that renewal alone:
///   unless the worker answers it, the query fails.
#[allow(clippy::too_many_arguments)]
fn maintain(
    channels: PoolChannels,
    url: Url,
    query_id: String,
    token: String,
    mut lease: Duration,
    unclaimed: Arc<AtomicU32>,
    cancel: CancellationToken,
    errors: mpsc::Sender<QueryError>,
) -> tokio::task::JoinHandle<bool> {
    let maintenance = channels.clone();
    maintenance.spawn_control(async move {
        // Queueing may last longer than one lease: confirm the newly received
        // token at once. Later renewals follow the lease the worker returns.
        let mut renewal = Instant::now();
        // When the last renewal the worker answered (granted, or found the
        // lease ended) started; at first, when this task started, right
        // after the worker granted the reservation.
        let mut answered = renewal;
        // Whether the worker answered that the lease ended (logged once).
        let mut ended = false;
        loop {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => break,
                _ = tokio::time::sleep_until(renewal.into()) => {},
            }
            let started = Instant::now();
            let result = tokio::select! {
                biased;
                _ = cancel.cancelled() => break,
                result = channels.try_reservation(&url, ReservationRequest {
                    operation: Operation::Renew as i32,
                    query_id: query_id.clone(), token: token.clone(), ..Default::default()
                }) => result,
            };
            // Every error a renewal fails with names the worker once: a
            // failed call's names it already, an invalid reply's here.
            let renewed = result.and_then(|reply| {
                let granted = if reply.token == token {
                    validate_reply(&reply)
                } else {
                    Err(invalid_reply())
                };
                granted.map_err(|error| {
                    ReservationFailure::from(QueryError::new(
                        error.code,
                        format!(
                            "{} from query worker {}",
                            error.message,
                            channels.worker_name(&url)
                        ),
                    ))
                })
            });
            let failure = match renewed {
                Ok(granted) => {
                    lease = granted;
                    answered = started;
                    renewal = started + lease / 3;
                    continue;
                }
                Err(failure) => failure,
            };
            let marked = matches!(
                &failure,
                ReservationFailure::Refused { status, .. } if reservation_ended(status)
            );
            let error = QueryError::from(failure);
            if unclaimed.load(Ordering::Acquire) > 0 {
                let _ = errors.try_send(error);
                break;
            }
            if marked {
                if !ended {
                    ended = true;
                    tracing::warn!(
                        query = %query_id,
                        worker = %url,
                        error = %error.message,
                        "a streaming pipeline's reservation ended after all its tasks on the worker registered; they keep their own slots, so the query goes on, and renewals keep checking the worker"
                    );
                }
                answered = started;
                renewal = started + lease / 3;
                continue;
            }
            let deadline = answered + lease;
            if started >= deadline {
                let _ = errors.try_send(QueryError::new(
                    error.code,
                    format!(
                        "no renewal of the streaming pipeline's reservation was answered for a whole lease ({lease:?}): {}",
                        error.message
                    ),
                ));
                break;
            }
            tracing::warn!(
                query = %query_id,
                worker = %url,
                code = %error.code.as_str(),
                error = %error.message,
                "could not renew a streaming pipeline's reservation after all its tasks on the worker registered; renewing again, the query fails if the worker answers no renewal for a whole lease"
            );
            renewal = (started + lease / 3).min(deadline);
        }
        // A bounded release attempt improves cleanup latency. Worker-side
        // monotonic expiry remains authoritative after owner/network loss.
        channels
            .reservation(
                &url,
                ReservationRequest {
                    operation: Operation::Release as i32,
                    query_id,
                    token,
                    ..Default::default()
                },
            )
            .await
            .is_ok()
    })
}

pub(super) struct ActivePipeline {
    cancel: CancellationToken,
    routes: Arc<PipelineRoutes>,
    errors: mpsc::Receiver<QueryError>,
}

impl ActivePipeline {
    pub(super) fn execute(
        self,
        plan: Arc<dyn ExecutionPlan>,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream, QueryError> {
        let schema = plan.schema();
        let inner = execute_stream(plan, context).map_err(QueryError::from)?;
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            ReservedStream {
                inner: Some(inner),
                lease: self,
            },
        )))
    }

    fn close(&self) {
        self.routes
            .tokens
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.routes
            .unclaimed
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.routes
            .failures
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        self.cancel.cancel();
    }
}

impl Drop for ActivePipeline {
    fn drop(&mut self) {
        self.close();
    }
}

struct ReservedStream {
    inner: Option<SendableRecordBatchStream>,
    lease: ActivePipeline,
}

impl Stream for ReservedStream {
    type Item = datafusion::common::Result<RecordBatch>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.inner.is_none() {
            return Poll::Ready(None);
        }
        if let Poll::Ready(Some(error)) = this.lease.errors.poll_recv(cx) {
            this.inner.take();
            this.lease.close();
            return Poll::Ready(Some(Err(error.into_datafusion())));
        }
        let next = this
            .inner
            .as_mut()
            .expect("checked stream")
            .poll_next_unpin(cx);
        if matches!(next, Poll::Ready(None | Some(Err(_)))) {
            this.inner.take();
            this.lease.close();
        }
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::catalog::StaticDirectory;
    use crate::engine::{EngineConfig, QueryEngine};
    use crate::pool::{MemberState, PoolConfig, PoolMember, PROTOCOL_VERSION};
    use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};
    use crate::worker::{NodeWorker, WorkerConfig};
    use crate::worker_reservations::QUERY_ID_HEADER;
    use arrow_array::Int64Array;
    use datafusion::execution::runtime_env::RuntimeEnv;
    use datafusion::execution::SessionStateBuilder;
    use datafusion_distributed::{
        DistributedConfig, DistributedExt, ProducerHeadSpec, SetPlanRequest, TaskKey,
    };
    use datafusion_proto::physical_plan::{AsExecutionPlan, DefaultPhysicalExtensionCodec};
    use datafusion_proto::protobuf::PhysicalPlanNode;
    use prost::Message;
    use tokio_stream::wrappers::UnboundedReceiverStream;

    struct Workers {
        pool: Arc<NodePool>,
        workers: Vec<NodeWorker>,
        /// Where each worker listens. A proxied worker's member address is
        /// its proxy's.
        addresses: Vec<std::net::SocketAddr>,
        proxies: Vec<Proxy>,
        engine: QueryEngine,
        config: WorkerConfig,
        stop: CancellationToken,
        /// Each server's own shutdown, and its task.
        servers: Vec<(CancellationToken, tokio::task::JoinHandle<()>)>,
    }

    impl Workers {
        async fn start() -> Self {
            Self::with_queue(0).await
        }

        async fn with_queue(max_queued_requests: usize) -> Self {
            Self::build(2, max_queued_requests, false, Duration::from_secs(3)).await
        }

        /// `count` workers with two task slots each and reservation leases
        /// of `lease`, reached through a proxy each when `proxied`.
        async fn build(
            count: usize,
            max_queued_requests: usize,
            proxied: bool,
            lease: Duration,
        ) -> Self {
            let mut listeners = Vec::new();
            let mut addresses = Vec::new();
            let mut proxies = Vec::new();
            let mut members = Vec::new();
            for index in 0..count {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let address = listener.local_addr().unwrap();
                let member_address = if proxied {
                    let proxy = Proxy::start(address).await;
                    let proxy_address = proxy.address;
                    proxies.push(proxy);
                    proxy_address
                } else {
                    address
                };
                members.push(
                    PoolMember::parse(&format!(
                        "n{index}=http://127.0.0.1:{},http://{member_address}",
                        index + 1,
                    ))
                    .unwrap(),
                );
                listeners.push(listener);
                addresses.push(address);
            }
            let pool = NodePool::new("n0", PROTOCOL_VERSION, PoolConfig::new(members)).unwrap();
            let engine = QueryEngine::new(
                EngineConfig::default(),
                Arc::new(StaticDirectory::new()),
                Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
                Arc::new(RuntimeEnv::default()),
            );
            let mut workers = Self {
                pool,
                workers: Vec::new(),
                addresses,
                proxies,
                engine,
                config: WorkerConfig {
                    max_tasks: 2,
                    max_queued_requests,
                    reservation_lease: lease,
                    ..Default::default()
                },
                stop: CancellationToken::new(),
                servers: Vec::new(),
            };
            for listener in listeners {
                let (worker, server) = workers.serve(listener);
                workers.workers.push(worker);
                workers.servers.push(server);
            }
            workers.pool.probe().await;
            assert_eq!(workers.pool.ready_workers().len(), count);
            workers
        }

        fn serve(
            &self,
            listener: tokio::net::TcpListener,
        ) -> (NodeWorker, (CancellationToken, tokio::task::JoinHandle<()>)) {
            let worker = NodeWorker::new(
                &self.engine,
                Some(self.pool.channels()),
                self.config.clone(),
            )
            .unwrap();
            let stop = self.stop.child_token();
            let server = worker.clone();
            let shutdown = stop.clone().cancelled_owned();
            let task = tokio::spawn(async move { server.serve(listener, shutdown).await.unwrap() });
            (worker, (stop, task))
        }

        /// Stop worker `index`, and serve a new process (another instance)
        /// at its address, which this node has not probed.
        async fn replace(&mut self, index: usize) {
            let (stop, server) = &mut self.servers[index];
            stop.cancel();
            tokio::time::timeout(Duration::from_secs(5), server)
                .await
                .expect("the worker did not stop")
                .unwrap();
            let listener = tokio::net::TcpListener::bind(self.addresses[index])
                .await
                .unwrap();
            let (worker, server) = self.serve(listener);
            self.workers[index] = worker;
            self.servers[index] = server;
        }

        /// The index of the worker `url` pins.
        fn index(&self, url: &Url) -> usize {
            let instance = split_worker_url(url).unwrap().1;
            self.workers
                .iter()
                .position(|worker| Some(worker.instance_id()) == instance)
                .unwrap()
        }

        fn admission(&self, query: &str) -> PipelineAdmission {
            PipelineAdmission {
                pool: Arc::clone(&self.pool),
                owner: self.pool.ready_workers()[0].clone(),
                query_id: query.to_string(),
                demands: vec![4],
                routes: Arc::new(PipelineRoutes::default()),
                next_worker: Arc::new(AtomicUsize::new(0)),
                started: AtomicBool::new(false),
            }
        }

        async fn released(&self, indices: &[usize]) {
            // Shorter than the three-second TTL: successful explicit cleanup
            // must not be hidden by the abandoned-owner expiry fallback.
            tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    if indices
                        .iter()
                        .all(|index| self.workers[*index].stats().reservations == 0)
                    {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("pipeline did not release its unused reservations");
        }

        /// End the lease of `active`'s share on `url` as its expiry would
        /// (both refuse renewals as "expired or was released"), as after an
        /// owner stall longer than the lease.
        async fn end_lease(&self, active: &ActivePipeline, url: &Url, query: &str) {
            let token = active.routes.tokens.lock().unwrap()[url]
                .to_str()
                .unwrap()
                .to_string();
            self.pool
                .channels()
                .reservation(
                    url,
                    ReservationRequest {
                        operation: Operation::Release as i32,
                        query_id: query.to_string(),
                        token,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
        }

        /// Wait until no task holds a slot and no lease is left.
        async fn idle(&self) {
            tokio::time::timeout(Duration::from_secs(5), async {
                while self.workers.iter().any(|worker| {
                    let stats = worker.stats();
                    stats.running_tasks != 0 || stats.reservations != 0
                }) {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("the pipeline's tasks or leases were not released");
        }
    }

    impl Drop for Workers {
        fn drop(&mut self) {
            self.stop.cancel();
            for (_, server) in &self.servers {
                server.abort();
            }
        }
    }

    /// Forwards the connections to a worker. Each direction can be held on
    /// its own: a held direction keeps what it read until it is released.
    /// Paused, both are held, as if the worker's host had stopped answering.
    struct Proxy {
        address: std::net::SocketAddr,
        requests: tokio::sync::watch::Sender<bool>,
        answers: tokio::sync::watch::Sender<bool>,
        accepting: tokio::task::JoinHandle<()>,
        /// The tasks forwarding either direction of each connection so far.
        forwards: Arc<Mutex<Vec<tokio::task::JoinHandle<()>>>>,
    }

    impl Proxy {
        async fn start(worker: std::net::SocketAddr) -> Self {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let (requests, held_requests) = tokio::sync::watch::channel(false);
            let (answers, held_answers) = tokio::sync::watch::channel(false);
            let forwards: Arc<Mutex<Vec<tokio::task::JoinHandle<()>>>> = Arc::default();
            let tracked = Arc::clone(&forwards);
            let accepting = tokio::spawn(async move {
                while let Ok((inbound, _)) = listener.accept().await {
                    let Ok(outbound) = tokio::net::TcpStream::connect(worker).await else {
                        continue;
                    };
                    let (from_owner, to_owner) = inbound.into_split();
                    let (from_worker, to_worker) = outbound.into_split();
                    let sent = tokio::spawn(forward(from_owner, to_worker, held_requests.clone()));
                    let answered =
                        tokio::spawn(forward(from_worker, to_owner, held_answers.clone()));
                    tracked.lock().unwrap().extend([sent, answered]);
                }
            });
            Self {
                address,
                requests,
                answers,
                accepting,
                forwards,
            }
        }

        fn pause(&self, paused: bool) {
            self.hold(paused, paused);
        }

        /// Hold, or release, what this node sends the worker and what the
        /// worker answers.
        fn hold(&self, requests: bool, answers: bool) {
            self.requests.send_replace(requests);
            self.answers.send_replace(answers);
        }

        /// Close every connection forwarded so far, with what it holds.
        fn cut(&self) {
            for forward in self.forwards.lock().unwrap().drain(..) {
                forward.abort();
            }
        }
    }

    impl Drop for Proxy {
        fn drop(&mut self) {
            self.accepting.abort();
        }
    }

    async fn forward(
        mut from: tokio::net::tcp::OwnedReadHalf,
        mut to: tokio::net::tcp::OwnedWriteHalf,
        mut paused: tokio::sync::watch::Receiver<bool>,
    ) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut buffer = vec![0; 64 * 1024];
        while let Ok(read) = from.read(&mut buffer).await {
            if read == 0 {
                break;
            }
            while *paused.borrow_and_update() {
                if paused.changed().await.is_err() {
                    return;
                }
            }
            if to.write_all(&buffer[..read]).await.is_err() {
                break;
            }
        }
        let _ = to.shutdown().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_worker_refusal_releases_partial_reservations_before_any_task_starts() {
        let workers = Workers::start().await;
        let channels = workers.pool.channels();
        let url = workers.pool.ready_workers()[1].clone();
        // Capacity changed after the last heartbeat. Snapshot-only admission
        // would miss this other owner's allocation on the second worker.
        let held = channels
            .reservation(
                &url,
                ReservationRequest {
                    operation: Operation::Reserve as i32,
                    request_id: Uuid::new_v4().to_string(),
                    query_id: "other-owner".to_string(),
                    slots: 2,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let error = workers
            .admission("candidate")
            .acquire()
            .await
            .err()
            .unwrap();
        assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}");
        workers.released(&[0]).await;
        assert_eq!(workers.workers[1].stats().reserved_tasks, 2);
        assert!(workers
            .workers
            .iter()
            .all(|worker| worker.stats().tasks_admitted == 0));
        channels
            .reservation(
                &url,
                ReservationRequest {
                    operation: Operation::Release as i32,
                    query_id: "other-owner".to_string(),
                    token: held.token,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let admitted = workers.admission("after-release").acquire().await.unwrap();
        assert!(workers
            .workers
            .iter()
            .all(|worker| worker.stats().reserved_tasks == 2));
        drop(admitted);
        workers.released(&[0, 1]).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_draining_worker_refusal_places_the_pipeline_on_the_others() {
        let workers = Workers::start().await;
        // The worker acquired last in the global order drains after the
        // owner's last probe, so the other one has granted its share when it
        // refuses, and must release it before the pipeline is placed again.
        let mut ordered = workers.pool.ready_workers();
        ordered.sort_by_key(|url| split_worker_url(url).unwrap().1.unwrap());
        let index = |url: &Url| {
            workers
                .workers
                .iter()
                .position(|worker| Some(worker.instance_id()) == split_worker_url(url).unwrap().1)
                .unwrap()
        };
        let (kept, draining) = (index(&ordered[0]), index(&ordered[1]));
        // Another owner, whose last probe predates the drain as well.
        let other = NodePool::new(
            "n1",
            PROTOCOL_VERSION,
            PoolConfig::new(workers.pool.members().collect()),
        )
        .unwrap();
        other.probe().await;
        workers.workers[draining].drain();
        assert_eq!(workers.pool.ready_workers().len(), 2);
        assert_eq!(other.ready_workers().len(), 2);

        // Two tasks, placed one on each worker, fit on the other one alone.
        let mut admission = workers.admission("replaced");
        admission.demands = vec![2];
        let active = admission.acquire().await.unwrap();
        let routes = admission.routes.routes.lock().unwrap().clone();
        assert_eq!(routes, VecDeque::from([vec![ordered[0].clone(); 2]]));
        assert_eq!(workers.workers[kept].stats().reserved_tasks, 2);
        assert_eq!(workers.workers[kept].stats().reservations, 1);
        let refused = workers.workers[draining].stats();
        assert_eq!(refused.reservations, 0, "{refused:?}");
        assert_eq!(refused.tasks_admitted, 0, "{refused:?}");
        // The refusal made this owner probe the draining worker again.
        assert_eq!(workers.pool.ready_workers(), vec![ordered[0].clone()]);
        drop(active);
        workers.released(&[kept]).await;

        // Four tasks do not fit on the other worker: the pipeline of the
        // other owner fails as the refusal did, and leaves nothing reserved.
        let mut too_large = workers.admission("too-large");
        too_large.pool = other;
        let error = too_large.acquire().await.err().unwrap();
        assert_eq!(error.code, ErrorCode::ExecutionFailed, "{error:?}");
        assert!(error.message.contains("draining"), "{error:?}");
        workers.released(&[0, 1]).await;
    }

    /// The process of a member is replaced between two probes (as when it is
    /// killed and restarted at once with the same addresses): this node still
    /// reports the member ready, pinning the process its last probe saw. The
    /// reservation for that process fails: the new process refuses it, or, on
    /// a loaded node (pinned to one CPU, say), it is queued on this node's
    /// cached connection to the old process, which cancels it as that
    /// connection closes. Probed again, the member takes its share on its new
    /// process.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_replaced_worker_refusal_places_the_pipeline_on_its_new_process() {
        let mut workers = Workers::start().await;
        let stale = workers.pool.ready_workers()[1].clone();
        workers.replace(1).await;
        let status = workers.pool.status().remove(1);
        assert_eq!(status.state, MemberState::Ready, "{status:?}");
        assert_ne!(
            status.instance_id,
            Some(workers.workers[1].instance_id().to_string())
        );
        assert_eq!(workers.pool.ready_workers()[1], stale);

        // Four tasks need both workers' two slots.
        let admission = workers.admission("restarted");
        let active = admission.acquire().await.unwrap();
        let fresh = workers.pool.ready_workers()[1].clone();
        assert_ne!(fresh, stale);
        assert_eq!(workers.index(&fresh), 1);
        let routes = admission.routes.routes.lock().unwrap().clone();
        let placed: Vec<_> = routes.iter().flatten().collect();
        assert_eq!(placed.len(), 4);
        assert_eq!(placed.iter().filter(|url| ***url == fresh).count(), 2);
        assert!(!placed.contains(&&stale));
        assert!(workers
            .workers
            .iter()
            .all(|worker| worker.stats().reserved_tasks == 2));
        assert_eq!(workers.workers[1].stats().tasks_admitted, 0);
        drop(active);
        workers.released(&[0, 1]).await;
    }

    /// The worker contacted first grants its share, and the connection to it
    /// breaks before its answer arrives: the reservation failed in this
    /// node's transport, so the pipeline is placed on the other workers. The
    /// grant, which nothing renews, lapses with its lease.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_grant_lost_with_its_connection_places_the_pipeline_on_the_others() {
        let workers = Workers::build(3, 0, true, Duration::from_secs(5)).await;
        // Four tasks go to all three members, which grant in process order.
        let mut ordered = workers.pool.ready_workers();
        ordered.sort_by_key(|url| split_worker_url(url).unwrap().1.unwrap());
        let lost = workers.index(&ordered[0]);
        let admission = Arc::new(workers.admission("lost-grant"));
        workers.proxies[lost].hold(false, true);
        let acquiring = {
            let admission = Arc::clone(&admission);
            tokio::spawn(async move { admission.acquire().await })
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            while workers.workers[lost].stats().reservations != 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the first worker did not grant its share");
        workers.proxies[lost].cut();
        workers.proxies[lost].hold(false, false);
        let active = tokio::time::timeout(Duration::from_secs(10), acquiring)
            .await
            .expect("the pipeline was not placed again")
            .unwrap()
            .unwrap();
        let routes = admission.routes.routes.lock().unwrap().clone();
        let placed: Vec<_> = routes.iter().flatten().collect();
        assert_eq!(placed.len(), 4, "{routes:?}");
        assert!(!placed.contains(&&ordered[0]), "{routes:?}");
        let kept: Vec<usize> = (0..3).filter(|index| *index != lost).collect();
        for index in &kept {
            assert_eq!(workers.workers[*index].stats().reserved_tasks, 2);
        }
        drop(active);
        workers.released(&kept).await;
    }

    /// A worker that granted its share and does not answer its release may
    /// hold that share until its lease expires. The next round leaves it out
    /// with the worker that refused, rather than queueing behind (or being
    /// refused for) the pipeline's own slots.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_worker_that_did_not_answer_its_release_is_left_out_of_the_next_round() {
        // Leases outlast the release's two-second timeout by a margin.
        let workers = Workers::build(3, 8, true, Duration::from_secs(5)).await;
        // Two tasks go to the first two members, which grant in process
        // order; the third member is spare.
        let ready = workers.pool.ready_workers();
        let mut placed = [ready[0].clone(), ready[1].clone()];
        placed.sort_by_key(|url| split_worker_url(url).unwrap().1.unwrap());
        let (granting, refusing) = (workers.index(&placed[0]), workers.index(&placed[1]));
        let spare = workers.index(&ready[2]);

        // Another owner holds both slots of the worker contacted second, so
        // the pipeline's request waits there once the first granted.
        let channels = workers.pool.channels();
        let held = channels
            .reservation(
                &placed[1],
                ReservationRequest {
                    operation: Operation::Reserve as i32,
                    request_id: Uuid::new_v4().to_string(),
                    query_id: "other-owner".to_string(),
                    slots: 2,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let mut admission = workers.admission("unanswered-release");
        admission.demands = vec![2];
        let admission = Arc::new(admission);
        let acquiring = {
            let admission = Arc::clone(&admission);
            tokio::spawn(async move { admission.acquire().await })
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            while workers.workers[refusing].stats().queued_requests != 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the pipeline did not wait for the second worker");
        assert_eq!(workers.workers[granting].stats().reserved_tasks, 1);

        // The first worker stops answering; the second drains, refusing the
        // waiting request. The release of the first share times out.
        workers.proxies[granting].pause(true);
        workers.workers[refusing].drain();
        let active = tokio::time::timeout(Duration::from_secs(10), acquiring)
            .await
            .expect("the pipeline was placed on a worker that did not answer its release")
            .unwrap()
            .unwrap();
        let routes = admission.routes.routes.lock().unwrap().clone();
        assert_eq!(routes, VecDeque::from([vec![ready[2].clone(); 2]]));
        assert_eq!(workers.workers[spare].stats().reserved_tasks, 2);
        assert_eq!(workers.workers[granting].stats().reserved_tasks, 1);

        // Once it answers again, the held release arrives, or the lease
        // expires.
        workers.proxies[granting].pause(false);
        drop(active);
        channels
            .reservation(
                &placed[1],
                ReservationRequest {
                    operation: Operation::Release as i32,
                    query_id: "other-owner".to_string(),
                    token: held.token,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(8), async {
            while workers
                .workers
                .iter()
                .any(|worker| worker.stats().reservations != 0)
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the reservations were neither released nor expired");
    }

    /// When the other workers cannot take a pipeline a worker refused, the
    /// query fails as that first refusal did, not with what a later round
    /// ran into.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_pipeline_the_others_cannot_take_fails_with_the_first_refusal() {
        let workers = Workers::start().await;
        let urls = workers.pool.ready_workers();
        // Another owner holds one of the first worker's two slots, which the
        // owner's last probe does not show, and the second worker drains.
        let channels = workers.pool.channels();
        let held = channels
            .reservation(
                &urls[0],
                ReservationRequest {
                    operation: Operation::Reserve as i32,
                    request_id: Uuid::new_v4().to_string(),
                    query_id: "other-owner".to_string(),
                    slots: 1,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        workers.workers[workers.index(&urls[1])].drain();

        // Two tasks: the draining worker refuses its one, and the first
        // worker, without a queue, refuses both for lack of a second slot.
        let mut admission = workers.admission("first-refusal");
        admission.demands = vec![2];
        let error = admission.acquire().await.err().unwrap();
        assert_eq!(error.code, ErrorCode::ExecutionFailed, "{error:?}");
        assert!(error.message.contains("draining"), "{error:?}");
        assert!(workers
            .workers
            .iter()
            .all(|worker| worker.stats().tasks_admitted == 0));
        channels
            .reservation(
                &urls[0],
                ReservationRequest {
                    operation: Operation::Release as i32,
                    query_id: "other-owner".to_string(),
                    token: held.token,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        workers.released(&[0, 1]).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn competing_pipeline_reservations_do_not_oversubscribe_and_live_leases_renew() {
        let workers = Workers::start().await;
        let first = workers.admission("first-owner");
        let mut second = workers.admission("second-owner");
        second.pool = NodePool::new(
            "n1",
            PROTOCOL_VERSION,
            PoolConfig::new(workers.pool.members().collect()),
        )
        .unwrap();
        second.pool.probe().await;
        let (first, second) = tokio::join!(first.acquire(), second.acquire());
        let mut admitted = Vec::new();
        for result in [first, second] {
            match result {
                Ok(lease) => admitted.push(lease),
                Err(error) => assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}"),
            }
        }
        assert_eq!(admitted.len(), 1);
        // This is longer than the worker lease, proving that renewal keeps
        // all still-needed slots alive without registration/probe traffic.
        tokio::time::sleep(Duration::from_millis(3300)).await;
        assert!(workers
            .workers
            .iter()
            .all(|worker| worker.stats().reserved_tasks == 2));
        drop(admitted);
        workers.released(&[0, 1]).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn owners_with_opposite_member_names_wait_in_one_order_and_renew_partial_capacity() {
        let workers = Workers::with_queue(8).await;
        let mut ordered = workers.pool.ready_workers();
        ordered.sort_by_key(|url| split_worker_url(url).unwrap().1.unwrap());
        let index = |url: &Url| {
            workers
                .workers
                .iter()
                .position(|worker| Some(worker.instance_id()) == split_worker_url(url).unwrap().1)
                .unwrap()
        };
        let first_index = index(&ordered[0]);
        let last_index = index(&ordered[1]);

        // A third owner fills only the later process. The first owner must
        // renew its earlier partial lease while it waits for this holder.
        let member = workers
            .pool
            .members()
            .find(|member| member.worker_url == split_worker_url(&ordered[1]).unwrap().0)
            .unwrap()
            .clone();
        let blocker_pool = NodePool::new(
            &member.node_id.clone(),
            PROTOCOL_VERSION,
            PoolConfig::new(vec![member]),
        )
        .unwrap();
        blocker_pool.probe().await;
        let mut blocker = workers.admission("blocker");
        blocker.pool = blocker_pool;
        blocker.owner = ordered[1].clone();
        blocker.demands = vec![2];
        let blocker = blocker.acquire().await.unwrap();

        let first = workers.admission("first-owner");
        let first = tokio::spawn(async move { first.acquire().await });
        tokio::time::timeout(Duration::from_secs(5), async {
            while workers.workers[last_index].stats().queued_requests != 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("first pipeline did not wait for the later worker");
        assert_eq!(workers.workers[first_index].stats().reserved_tasks, 2);

        // Sorting these configured names yields the reverse physical member
        // order. Discovery still identifies the same two worker processes.
        let mut members: Vec<_> = workers.pool.members().collect();
        members.reverse();
        for (index, member) in members.iter_mut().enumerate() {
            member.node_id = format!("other-{index}");
        }
        let mut second = workers.admission("second-owner");
        second.pool = NodePool::new("other-0", PROTOCOL_VERSION, PoolConfig::new(members)).unwrap();
        second.pool.probe().await;
        assert_eq!(
            second.pool.ready_workers()[0],
            workers.pool.ready_workers()[1]
        );
        second.owner = second.pool.ready_workers()[0].clone();
        let second = tokio::spawn(async move { second.acquire().await });
        tokio::time::timeout(Duration::from_secs(5), async {
            while workers.workers[first_index].stats().queued_requests != 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("second pipeline bypassed the global acquisition order");

        // Beyond both the three-second lease and the old two-second RPC
        // timeout: queued reserve calls survive and partial leases renew.
        tokio::time::sleep(Duration::from_millis(3300)).await;
        assert!(!first.is_finished());
        assert!(!second.is_finished());
        assert!(workers.workers.iter().all(|worker| {
            let stats = worker.stats();
            stats.reserved_tasks == 2 && stats.queued_requests == 1 && stats.tasks_admitted == 0
        }));
        drop(blocker);
        let first = tokio::time::timeout(Duration::from_secs(2), first)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(!second.is_finished());
        assert!(workers
            .workers
            .iter()
            .all(|worker| worker.stats().reserved_tasks == 2));
        drop(first);
        let second = tokio::time::timeout(Duration::from_secs(2), second)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(workers.workers.iter().all(|worker| {
            let stats = worker.stats();
            stats.reserved_tasks == 2 && stats.queued_requests == 0 && stats.tasks_admitted == 0
        }));
        drop(second);
        workers.released(&[0, 1]).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn losing_a_reservation_fails_the_output_stream_and_releases_other_workers() {
        let workers = Workers::start().await;
        let admission = workers.admission("live-query");
        let active = admission.acquire().await.unwrap();
        let url = workers.pool.ready_workers()[1].clone();
        let token = active.routes.tokens.lock().unwrap()[&url]
            .to_str()
            .unwrap()
            .to_string();
        workers
            .pool
            .channels()
            .reservation(
                &url,
                ReservationRequest {
                    operation: Operation::Release as i32,
                    query_id: "live-query".to_string(),
                    token,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let inner = RecordBatchStreamAdapter::new(
            Arc::new(arrow_schema::Schema::empty()),
            futures::stream::pending(),
        );
        let mut stream = ReservedStream {
            inner: Some(Box::pin(inner)),
            lease: active,
        };
        let error = tokio::time::timeout(Duration::from_secs(6), stream.next())
            .await
            .expect("lost lease did not interrupt the live output")
            .unwrap()
            .unwrap_err();
        assert_eq!(QueryError::from(error).code, ErrorCode::ExecutionFailed);
        assert!(stream.next().await.is_none());
        workers.released(&[0, 1]).await;
    }

    /// A pipeline task registered as DFD registers one. It holds the slot it
    /// claimed until it is dropped, which ends its coordinator stream.
    struct Registered {
        url: Url,
        key: TaskKey,
        _plans: mpsc::UnboundedSender<CoordinatorToWorkerMsg>,
        _replies: BoxStream<'static, datafusion::common::Result<WorkerToCoordinatorMsg>>,
    }

    /// A plan producing the one row `7`.
    async fn one_row() -> Arc<dyn ExecutionPlan> {
        datafusion::prelude::SessionContext::new()
            .sql("SELECT 7::BIGINT AS value")
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap()
    }

    /// Register a task of `query` running `plan` on `url`, through the
    /// pipeline's `channels`.
    async fn register(
        channels: &PipelineChannels,
        url: &Url,
        query: &str,
        plan: &Arc<dyn ExecutionPlan>,
    ) -> datafusion::common::Result<Registered> {
        let key = TaskKey {
            query_id: Uuid::new_v4(),
            stage_id: 0,
            task_number: 0,
        };
        let plan_proto = PhysicalPlanNode::try_from_physical_plan(
            Arc::clone(plan),
            &DefaultPhysicalExtensionCodec {},
        )?
        .encode_to_vec();
        let request = CoordinatorToWorkerMsg::SetPlanRequest(SetPlanRequest {
            task_key: key,
            task_count: 1,
            plan_proto,
            work_unit_feed_declarations: vec![],
            target_worker_url: url.clone(),
            query_start_time_ns: 0,
        });
        let mut headers = HeaderMap::new();
        headers.insert(QUERY_ID_HEADER, HeaderValue::try_from(query).unwrap());
        let (plans, later) = mpsc::unbounded_channel();
        let requests = futures::stream::once(async { request })
            .chain(UnboundedReceiverStream::new(later))
            .boxed();
        let replies = channels
            .get_worker_client_for_url(url)
            .await?
            .coordinator_channel(headers, requests)
            .await?;
        Ok(Registered {
            url: url.clone(),
            key,
            _plans: plans,
            _replies: replies,
        })
    }

    /// Register every task `admission` placed, each running `plan`.
    async fn register_all(
        admission: &PipelineAdmission,
        channels: &PipelineChannels,
        plan: &Arc<dyn ExecutionPlan>,
    ) -> Vec<Registered> {
        let placed: Vec<Url> = admission
            .routes
            .routes
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .cloned()
            .collect();
        let mut tasks = Vec::new();
        for url in &placed {
            tasks.push(
                register(channels, url, &admission.query_id, plan)
                    .await
                    .unwrap(),
            );
        }
        tasks
    }

    /// Read the rows of the registered `tasks` through `active`'s stream.
    async fn read_through(
        active: ActivePipeline,
        channels: &PipelineChannels,
        tasks: &[Registered],
        plan: &Arc<dyn ExecutionPlan>,
    ) -> datafusion::common::Result<Vec<i64>> {
        let state = SessionStateBuilder::new()
            .with_default_features()
            .with_distributed_option_extension(DistributedConfig::default())
            .build();
        let mut outputs = Vec::new();
        for task in tasks {
            outputs.extend(
                channels
                    .get_worker_client_for_url(&task.url)
                    .await?
                    .execute_task(
                        HeaderMap::new(),
                        ExecuteTaskRequest {
                            task_key: task.key,
                            target_partition_start: 0,
                            target_partition_end: 1,
                            producer_head_spec: ProducerHeadSpec::None,
                        },
                        ExecutionPlanMetricsSet::new(),
                        &state.task_ctx(),
                    )
                    .await?,
            );
        }
        let stream = ReservedStream {
            inner: Some(Box::pin(RecordBatchStreamAdapter::new(
                plan.schema(),
                futures::stream::iter(outputs).flatten(),
            ))),
            lease: active,
        };
        let batches: Vec<RecordBatch> = stream.try_collect().await?;
        Ok(batches
            .iter()
            .flat_map(|batch| {
                let values = batch.column(0).as_any().downcast_ref::<Int64Array>();
                values.unwrap().values().to_vec()
            })
            .collect())
    }

    /// Every task of the pipeline registered, holding the slot it claimed,
    /// before the leases end as after an owner stall longer than the lease
    /// (which used to fail a healthy query). The workers answer the next
    /// renewals, and every one after them, that the leases ended, which does
    /// not fail the query, and the stream reads every task's rows to its end.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ended_leases_after_every_task_registered_do_not_fail_the_stream() {
        let workers = Workers::start().await;
        let admission = workers.admission("registered");
        let mut active = admission.acquire().await.unwrap();
        let channels = admission.routes.channels(&workers.pool.channels());
        let plan = one_row().await;
        let tasks = register_all(&admission, &channels, &plan).await;
        assert_eq!(tasks.len(), 4);
        for worker in &workers.workers {
            let stats = worker.stats();
            assert_eq!(
                (stats.running_tasks, stats.reserved_tasks),
                (2, 0),
                "{stats:?}"
            );
        }

        let urls = workers.pool.ready_workers();
        for url in &urls {
            workers.end_lease(&active, url, "registered").await;
        }
        // The renewals go on, each finding its lease ended, for longer than
        // a lease and a renewal timeout (three seconds and two): had such
        // answers counted as failures, they would have failed the query.
        let failure = tokio::time::timeout(Duration::from_secs(6), active.errors.recv()).await;
        assert!(failure.is_err(), "{failure:?}");
        // The tasks keep their slots; no other pipeline can take them.
        for worker in &workers.workers {
            let stats = worker.stats();
            assert_eq!(
                (stats.running_tasks, stats.reservations),
                (2, 0),
                "{stats:?}"
            );
        }
        let other = workers
            .pool
            .channels()
            .reservation(
                &urls[0],
                ReservationRequest {
                    operation: Operation::Reserve as i32,
                    request_id: Uuid::new_v4().to_string(),
                    query_id: "other-owner".to_string(),
                    slots: 1,
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        assert_eq!(other.code, ErrorCode::ResourcesExhausted, "{other:?}");

        let rows = read_through(active, &channels, &tasks, &plan)
            .await
            .unwrap();
        assert_eq!(rows, vec![7; 4]);
        drop(tasks);
        workers.idle().await;
    }

    /// The stall itself: the owner cannot reach the workers until they
    /// expired its leases (here their connections stall rather than the
    /// owner), and its renewals held meanwhile find the leases expired.
    /// Every task had registered, so the query reads all their rows once the
    /// workers answer again.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn leases_that_expire_after_every_task_registered_do_not_fail_the_stream() {
        // A one-second lease renews every third of a second, and each worker
        // drops it about a lease after its last renewal. The owner would fail
        // the query only once a renewal that started a lease after the last
        // answered one timed out too (after two seconds), well after that.
        let workers = Workers::build(2, 0, true, Duration::from_secs(1)).await;
        let admission = workers.admission("stalled");
        let mut active = admission.acquire().await.unwrap();
        let channels = admission.routes.channels(&workers.pool.channels());
        let plan = one_row().await;
        let tasks = register_all(&admission, &channels, &plan).await;
        assert!(workers
            .workers
            .iter()
            .all(|worker| worker.stats().reserved_tasks == 0));

        for proxy in &workers.proxies {
            proxy.pause(true);
        }
        tokio::time::timeout(Duration::from_secs(10), async {
            while workers
                .workers
                .iter()
                .any(|worker| worker.stats().reservations != 0)
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the workers did not expire the leases");
        for proxy in &workers.proxies {
            proxy.pause(false);
        }
        // Once every task registered, a worker's answer that the lease ended
        // counts as contact: the renewals the workers answer so do not fail
        // the query, however long they go on (here, for longer than a lease
        // and a renewal timeout).
        let failure = tokio::time::timeout(Duration::from_secs(4), active.errors.recv()).await;
        assert!(failure.is_err(), "{failure:?}");
        assert!(workers.workers.iter().all(|worker| {
            let stats = worker.stats();
            stats.running_tasks == 2 && stats.reservations == 0
        }));

        let rows = read_through(active, &channels, &tasks, &plan)
            .await
            .unwrap();
        assert_eq!(rows, vec![7; 4]);
        drop(tasks);
        workers.idle().await;
    }

    /// Every task registered, and then the owner loses its path to one of
    /// the workers (whose tasks could go on streaming to other workers). No
    /// renewal of that worker's lease is answered any more, so the query
    /// fails, naming the worker, within about a lease, while its output has
    /// not ended and the worker still holds the tasks' slots: long before
    /// HTTP/2 keep-alive would close the registrations' connection.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_unreachable_worker_after_every_task_registered_fails_the_stream_within_a_lease() {
        lose_a_worker_after_every_task_registered("partitioned", false).await;
    }

    /// The same, after the worker's lease ended (as after an owner stall
    /// longer than the lease). The worker's answers that it ended count as
    /// contact, and the renewals that go on detect the loss as quickly.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_worker_lost_after_its_lease_ended_fails_the_stream_within_a_lease() {
        lose_a_worker_after_every_task_registered("ended-then-partitioned", true).await;
    }

    async fn lose_a_worker_after_every_task_registered(query: &str, lease_ended: bool) {
        // A three-second lease renews every second, and a renewal times out
        // after two seconds. The renewal that starts a lease after the last
        // answered one, at most three seconds after the stall began, fails
        // two seconds later.
        let lease = Duration::from_secs(3);
        let workers = Workers::build(2, 0, true, lease).await;
        let admission = workers.admission(query);
        let active = admission.acquire().await.unwrap();
        let channels = admission.routes.channels(&workers.pool.channels());
        let plan = one_row().await;
        let tasks = register_all(&admission, &channels, &plan).await;
        let url = workers.pool.ready_workers()[0].clone();
        let lost = workers.index(&url);
        assert_eq!(workers.workers[lost].stats().running_tasks, 2);
        if lease_ended {
            workers.end_lease(&active, &url, query).await;
            // The next renewals, a third of a lease apart, find it ended.
            tokio::time::sleep(Duration::from_secs(2)).await;
        }

        workers.proxies[lost].pause(true);
        let stalled = Instant::now();
        let mut stream = ReservedStream {
            inner: Some(Box::pin(RecordBatchStreamAdapter::new(
                plan.schema(),
                futures::stream::pending(),
            ))),
            lease: active,
        };
        let error = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("the unreachable worker did not fail the stream")
            .unwrap()
            .unwrap_err();
        let elapsed = stalled.elapsed();
        assert_eq!(workers.workers[lost].stats().running_tasks, 2);
        assert!(
            elapsed < lease + Duration::from_secs(4),
            "the stream failed {elapsed:?} after the stall began"
        );
        let error = QueryError::from(error);
        assert_eq!(error.code, ErrorCode::ExecutionFailed, "{error:?}");
        // The failed renewal names the worker, once.
        assert_eq!(
            error.message,
            format!(
                "no renewal of the streaming pipeline's reservation was answered for a whole lease ({lease:?}): worker capacity reservation timed out on query worker n{lost} at {}",
                workers.proxies[lost].address
            )
        );
        assert!(stream.next().await.is_none());
        workers.proxies[lost].pause(false);
        drop(tasks);
        workers.idle().await;
    }

    /// Every task registered, and then the owner cannot reach one of the
    /// workers for less than a lease. Renewals time out meanwhile, but the
    /// next one reaches the worker before a renewal that started a whole
    /// lease after the last answered one could time out: the query goes on
    /// and reads every row.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_worker_unreachable_for_less_than_a_lease_does_not_fail_the_stream() {
        stall_a_worker_after_every_task_registered("short-stall", false).await;
    }

    /// The same, after the worker's lease ended, and the renewals found it
    /// ended for longer than a lease. Those answers count as contact: had
    /// they not, the first renewal that times out in the stall would fail the
    /// query, as a whole lease would have passed since the last renewal the
    /// worker granted.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_worker_briefly_unreachable_after_its_lease_ended_does_not_fail_the_stream() {
        stall_a_worker_after_every_task_registered("ended-then-short-stall", true).await;
    }

    async fn stall_a_worker_after_every_task_registered(query: &str, lease_ended: bool) {
        // A nine-second lease renews every three seconds, and a renewal times
        // out after two seconds. The stall lasts six seconds. The first
        // renewal in it starts within three seconds and times out before it
        // ends. The last answered renewal started at most three seconds
        // before the stall, so a renewal that starts a lease after that one
        // cannot time out until about eight seconds into the stall.
        let lease = Duration::from_secs(9);
        let workers = Workers::build(2, 0, true, lease).await;
        let admission = workers.admission(query);
        let mut active = admission.acquire().await.unwrap();
        let channels = admission.routes.channels(&workers.pool.channels());
        let plan = one_row().await;
        let tasks = register_all(&admission, &channels, &plan).await;
        let url = workers.pool.ready_workers()[0].clone();
        let lost = workers.index(&url);
        if lease_ended {
            workers.end_lease(&active, &url, query).await;
            tokio::time::sleep(lease + Duration::from_millis(500)).await;
        }

        workers.proxies[lost].pause(true);
        tokio::time::sleep(Duration::from_secs(6)).await;
        workers.proxies[lost].pause(false);
        let outcome = active.errors.try_recv();
        assert!(
            matches!(outcome, Err(mpsc::error::TryRecvError::Empty)),
            "the stall failed the query: {outcome:?}"
        );
        let rows = read_through(active, &channels, &tasks, &plan)
            .await
            .unwrap();
        assert_eq!(rows, vec![7; 4]);
        drop(tasks);
        workers.idle().await;
    }

    /// Every task registered, and then one of the workers leaves this node's
    /// view of the pool membership (as when its registration lapses) while
    /// its tasks run. The tasks were registered through a snapshot of the
    /// membership, as the streaming backend registers them, and the lease is
    /// renewed and released through one too: the worker keeps its lease, the
    /// query reads every row, and the release at its end reaches the worker.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_worker_that_leaves_the_membership_view_keeps_its_lease() {
        // A three-second lease renews every second. Renewals that this node
        // refused to send would fail the query a lease after the worker left.
        let lease = Duration::from_secs(3);
        let workers = Workers::build(2, 0, false, lease).await;
        let admission = workers.admission("left-the-view");
        let mut active = admission.acquire().await.unwrap();
        let channels = admission
            .routes
            .channels(&workers.pool.channels().snapshot());
        let plan = one_row().await;
        let tasks = register_all(&admission, &channels, &plan).await;
        let urls = workers.pool.ready_workers();
        let left = workers.index(&urls[1]);
        let kept = split_worker_url(&urls[0]).unwrap().0;
        workers
            .pool
            .channels()
            .set_allowed([kept].into_iter().collect());

        let failure =
            tokio::time::timeout(lease + Duration::from_secs(3), active.errors.recv()).await;
        assert!(failure.is_err(), "{failure:?}");
        // The renewals reached the worker: its lease has not expired.
        assert_eq!(workers.workers[left].stats().reservations, 1);
        let rows = read_through(active, &channels, &tasks, &plan)
            .await
            .unwrap();
        assert_eq!(rows, vec![7; 4]);
        // The stream's end released the leases. The last renewal started at
        // most a second earlier, so the lease would otherwise last two more
        // seconds at least.
        tokio::time::timeout(Duration::from_secs(1), async {
            while workers.workers[left].stats().reservations != 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the release did not reach the worker that left the view");
        drop(tasks);
        workers.idle().await;
    }

    /// Run this node's lease maintenance and connection drivers on a
    /// one-thread control runtime, as a node does, so that blocking that
    /// thread stalls the owner, and only the owner.
    fn owner_control(workers: &Workers) -> Arc<crate::service::QueryRuntime> {
        let control = Arc::new(crate::service::QueryRuntime::dedicated("owner", 1).unwrap());
        workers
            .pool
            .channels()
            .set_control_runtime(&control)
            .unwrap();
        control
    }

    /// Block the owner's control runtime for `stall`, once it started.
    async fn stall_owner(
        control: &crate::service::QueryRuntime,
        stall: Duration,
    ) -> tokio::task::JoinHandle<()> {
        let (started, waiting) = tokio::sync::oneshot::channel();
        let handle = control.spawn(async move {
            let _ = started.send(());
            std::thread::sleep(stall);
        });
        waiting.await.unwrap();
        handle
    }

    /// After more than a lease of renewals, the owner loses one worker's
    /// answers, and then stalls for less than the lease while a renewal is
    /// in flight. The worker answers the held renewals during the stall
    /// (its answers are held until after the owner resumes), so its lease
    /// stays alive. The renewal in flight times out only once the owner
    /// resumes, more than a lease after the last answered renewal started,
    /// but it started within that lease: the next renewal succeeds, and the
    /// query reads every row. Counting the lease from when the renewal
    /// failed, or from the grant, would fail the query.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_owner_stall_across_a_renewal_in_flight_does_not_fail_the_stream() {
        // A six-second lease renews every two seconds, and a renewal times
        // out after two, so renewals run back to back once answers are held.
        let workers = Workers::build(2, 0, true, Duration::from_secs(6)).await;
        let control = owner_control(&workers);
        let admission = workers.admission("owner-stall");
        let mut active = admission.acquire().await.unwrap();
        let channels = admission.routes.channels(&workers.pool.channels());
        let plan = one_row().await;
        let tasks = register_all(&admission, &channels, &plan).await;
        // Pick the worker while the single probe of `Workers::build` still
        // counts it ready (readiness lapses without further probes).
        let lost = workers.index(&workers.pool.ready_workers()[0]);
        // More than a lease of answered renewals first.
        tokio::time::sleep(Duration::from_secs(7)).await;
        let proxy = &workers.proxies[lost];
        proxy.hold(true, true);
        tokio::time::sleep(Duration::from_millis(2100)).await;
        let stall = stall_owner(&control, Duration::from_millis(4500)).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        // The worker now answers the renewals held so far.
        proxy.hold(false, true);
        stall.await.unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await;
        proxy.hold(false, false);
        tokio::time::sleep(Duration::from_millis(1500)).await;
        let outcome = active.errors.try_recv();
        assert!(
            matches!(outcome, Err(mpsc::error::TryRecvError::Empty)),
            "the owner stall failed the query: {outcome:?}"
        );
        let rows = read_through(active, &channels, &tasks, &plan)
            .await
            .unwrap();
        assert_eq!(rows, vec![7; 4]);
        drop(tasks);
        workers.idle().await;
        drop(control);
    }

    /// One of the two tasks placed on a worker has not registered when that
    /// worker's lease ends. The worker would refuse it, so the stream fails
    /// as it always did, although every task on the other worker registered.
    /// A registration the worker refused (for another query, here) claimed
    /// nothing and does not count. Sent on the query's channels, it reports
    /// its own failure to the query, which the test takes first.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_failed_renewal_before_every_task_registered_fails_the_stream() {
        let workers = Workers::start().await;
        let admission = workers.admission("partly-registered");
        let mut active = admission.acquire().await.unwrap();
        let channels = admission.routes.channels(&workers.pool.channels());
        let plan = one_row().await;
        let urls = workers.pool.ready_workers();
        let mut tasks = Vec::new();
        for url in [&urls[0], &urls[0], &urls[1]] {
            tasks.push(
                register(&channels, url, "partly-registered", &plan)
                    .await
                    .unwrap(),
            );
        }
        let refused = register(&channels, &urls[1], "another-query", &plan)
            .await
            .err()
            .unwrap();
        assert!(
            refused.to_string().contains("pipeline reservation"),
            "{refused}"
        );
        let partly = workers.workers[workers.index(&urls[1])].stats();
        assert_eq!(
            (
                partly.running_tasks,
                partly.reserved_tasks,
                partly.tasks_rejected
            ),
            (1, 1, 1),
            "{partly:?}"
        );
        let reported = active.errors.try_recv().unwrap();
        assert_eq!(reported.code, ErrorCode::ResourcesExhausted, "{reported:?}");
        assert!(
            reported
                .message
                .starts_with("a streaming task could not be registered: ")
                && reported.message.contains("pipeline reservation"),
            "{reported:?}"
        );

        workers
            .end_lease(&active, &urls[1], "partly-registered")
            .await;
        let mut stream = ReservedStream {
            inner: Some(Box::pin(RecordBatchStreamAdapter::new(
                plan.schema(),
                futures::stream::pending(),
            ))),
            lease: active,
        };
        let error = tokio::time::timeout(Duration::from_secs(6), stream.next())
            .await
            .expect("the failed renewal did not fail the stream")
            .unwrap()
            .unwrap_err();
        let error = QueryError::from(error);
        assert_eq!(error.code, ErrorCode::ExecutionFailed, "{error:?}");
        assert!(
            error.message.contains("expired or was released"),
            "{error:?}"
        );
        assert!(stream.next().await.is_none());
        drop(tasks);
        workers.idle().await;
    }

    #[test]
    fn placement_covers_every_task_without_exceeding_any_worker() {
        let a = Url::parse("http://a:1").unwrap();
        let b = Url::parse("http://b:1").unwrap();
        let capacity = vec![(a.clone(), 1, 0), (b.clone(), 4, 4)];
        let (routes, counts) = place(&[2, 2, 1], &capacity, &a, &AtomicUsize::new(0)).unwrap();
        assert_eq!(
            routes.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![2, 2, 1]
        );
        assert_eq!(counts, vec![1, 4]);
        let mut observed = HashMap::new();
        for url in routes.into_iter().flatten() {
            *observed.entry(url).or_insert(0) += 1;
        }
        assert_eq!(observed[&a], 1);
        assert_eq!(observed[&b], 4);
        assert!(place(&[2, 2, 2], &capacity, &a, &AtomicUsize::new(0)).is_err());
    }

    #[tokio::test]
    async fn a_failed_task_registration_fails_the_query_at_once() {
        struct Refusing;

        #[async_trait]
        impl WorkerChannel for Refusing {
            async fn coordinator_channel(
                &mut self,
                _headers: HeaderMap,
                _c2w_stream: BoxStream<'static, CoordinatorToWorkerMsg>,
            ) -> datafusion::common::Result<
                BoxStream<'static, datafusion::common::Result<WorkerToCoordinatorMsg>>,
            > {
                Err(QueryError::new(
                    ErrorCode::PoolUnavailable,
                    "connection refused from query worker b at 127.0.0.1:1",
                )
                .into_datafusion())
            }

            async fn execute_task(
                &mut self,
                _headers: HeaderMap,
                _request: ExecuteTaskRequest,
                _metrics: ExecutionPlanMetricsSet,
                _task_ctx: &Arc<TaskContext>,
            ) -> datafusion::common::Result<
                Vec<BoxStream<'static, datafusion::common::Result<RecordBatch>>>,
            > {
                unreachable!("only registrations are sent")
            }

            async fn get_worker_info(
                &mut self,
                _request: GetWorkerInfoRequest,
            ) -> datafusion::common::Result<GetWorkerInfoResponse> {
                unreachable!("only registrations are sent")
            }
        }

        let routes = Arc::new(PipelineRoutes::default());
        let (failures, mut failed) = mpsc::channel(1);
        *routes.failures.lock().unwrap() = Some(failures);
        let mut channel = ClaimingChannel {
            inner: Box::new(Refusing),
            url: Url::parse("http://127.0.0.1:1/").unwrap(),
            routes: Arc::clone(&routes),
        };
        async fn register(channel: &mut ClaimingChannel) -> Option<DataFusionError> {
            let messages = futures::stream::empty().boxed();
            channel
                .coordinator_channel(HeaderMap::new(), messages)
                .await
                .err()
        }
        assert!(register(&mut channel).await.is_some());
        // The query's stream fails with it, naming the worker, instead of
        // its readers waiting out their plan timeout.
        let error = failed.try_recv().unwrap();
        assert_eq!(error.code, ErrorCode::PoolUnavailable);
        assert!(
            error
                .message
                .starts_with("a streaming task could not be registered: ")
                && error.message.contains("query worker b at 127.0.0.1:1"),
            "{}",
            error.message
        );
        // Once the pipeline closed, a failure fails nothing.
        routes.failures.lock().unwrap().take();
        assert!(register(&mut channel).await.is_some());
        assert!(failed.try_recv().is_err());
    }

    #[test]
    fn task_workers_are_kept_by_stage_without_process_identity() {
        let workers = TaskWorkers::default();
        let pinned =
            Url::parse("http://127.0.0.1:2/#instance=6f8e1c2a-0b6d-4c39-9f0e-5a7d2b1c3e4f")
                .unwrap();
        workers.insert(1, 0, &Url::parse("http://127.0.0.1:1/").unwrap());
        workers.insert(1, 1, &pinned);
        workers.insert(2, 0, &pinned);
        workers.insert(0, 3, &Url::parse("http://127.0.0.1:3/").unwrap());
        assert_eq!(
            workers.of_stage(1),
            BTreeMap::from([
                (0, "http://127.0.0.1:1/".to_string()),
                (1, "http://127.0.0.1:2/".to_string()),
            ])
        );
        assert_eq!(
            workers.of_stage(2),
            BTreeMap::from([(0, "http://127.0.0.1:2/".to_string())])
        );
        assert!(workers.of_stage(3).is_empty());
    }
}
