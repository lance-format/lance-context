//! The node's worker endpoint: executes distributed tasks for the queries of
//! every pool member, itself included.
//!
//! Tasks run on the query runtime and share the node's DataFusion runtime
//! (memory pool and spill budget) with local queries. Tasks for the same SQL
//! query also share one per-query operator cap with any local coordinator.
//! A task can read any dataset this node's storage settings can open, so the
//! endpoint must only
//! be reachable from the pool's network; with a pool secret it also refuses
//! every call that does not carry the secret.
//!
//! Streaming owners reserve the slots of their entire live graph before
//! registering any tasks. DataFusion Distributed opens one coordinator call
//! per task; registration transfers a reserved permit to that call's response
//! stream. Unreserved tasks (for example staged attempts with committed
//! inputs) share the same bounded FIFO as pipeline reservations. Admission
//! waits before registration, so waiting work holds no task slot.
//!
//! A draining worker answers the members' probes that it is draining
//! (`Unavailable`, marked with [`DRAINING_HEADER`]), so they place no new
//! reservations on it. It finishes existing tasks and admits the remaining
//! tasks of pipelines it already reserved.
//!
//! Discovery reports the worker incarnation and task capacity. Every other
//! RPC must name this incarnation and its compatible protocol before it can
//! register work, take a task slot, or wait for a task's plan.
//!
//! A sampled query's streaming tasks are sampled where they run, and their
//! owner reads the samples once execution ends ([`crate::worker_series`]).

use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use datafusion_distributed::{LocalWorkerContext, Worker};
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::codegen::{http, BoxFuture, Bytes, Context, Pin, Poll, Service};
use tonic::server::NamedService;
use url::Url;
use uuid::Uuid;

#[cfg(test)]
#[path = "worker_runtime_tests.rs"]
mod runtime_tests;

use crate::codec::LanceQueryCodec;
use crate::distributed::{LanceWorkerSessionBuilder, TASK_REJECTED_HEADER};
use crate::engine::QueryEngine;
use crate::error::{ErrorCode, QueryError};
use crate::pool::{PoolChannels, PROTOCOL_VERSION};
use crate::pool_registration::RegistrationGate;
use crate::resources::{CpuShare, QueryMemoryPool, QueryMemoryRegistry};
use crate::service::AbortOnDrop;
use crate::telemetry;
use crate::worker_protocol::{
    instance_header, pin_worker_url, WorkerHeartbeat, INSTANCE_HEADER, MEMBERSHIP_HEADER,
    PROTOCOL_HEADER,
};
use crate::worker_reservations::{
    CapacityPermit, ReservationServer, WorkerReservations, MAX_QUEUE_WAIT, QUERY_ID_HEADER,
    RESERVATION_HEADER,
};
use crate::worker_series::{TaskEndBody, TaskSamples, TaskSeriesServer, WorkerTaskSeries};

/// Marks a draining worker's answer to a probe. Members that know it treat
/// the worker as draining; older ones as unreachable. Either way they place
/// no new tasks on it.
pub const DRAINING_HEADER: &str = "x-lance-query-draining";

/// Worker endpoint limits.
#[derive(Debug, Clone)]
pub struct WorkerConfig {
    /// Version reported to other members; tasks are only exchanged between
    /// members reporting the same version.
    pub version: String,
    /// Tasks this node runs at once for all queries.
    pub max_tasks: usize,
    /// Pipeline reservations and unreserved tasks waiting for capacity.
    /// Zero refuses occupied capacity immediately.
    pub max_queued_requests: usize,
    /// Maximum time a request may wait for worker capacity.
    pub max_queue_wait: Duration,
    /// Approximate Arrow Flight chunk target. The transport cap is twice this
    /// value; an indivisible row or dictionary can still exceed it and fail.
    pub max_message_bytes: usize,
    /// Largest message the endpoint accepts (plans and work units).
    pub max_request_bytes: usize,
    /// Concurrent gRPC streams per connection.
    pub max_concurrent_streams: u32,
    /// HTTP/2 pings to idle callers; an unresponsive caller's streams end.
    pub keepalive_interval: Duration,
    pub keepalive_timeout: Duration,
    /// Unused pipeline slots expire unless the owner renews this lease.
    /// Running tasks retain their own permits until their streams end.
    pub reservation_lease: Duration,
    /// The CPUs this node can use and the host and CPU pool it shares them
    /// through, reported in its heartbeats so that owners price members
    /// that share CPUs as the CPUs they have; `None` reports nothing, and
    /// owners price the node as a reference node of its own.
    pub cpus: Option<CpuShare>,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            version: PROTOCOL_VERSION.to_string(),
            max_tasks: 256,
            max_queued_requests: 64,
            max_queue_wait: Duration::from_secs(30),
            max_message_bytes: 16 * 1024 * 1024,
            max_request_bytes: 64 * 1024 * 1024,
            max_concurrent_streams: 1024,
            keepalive_interval: Duration::from_secs(10),
            keepalive_timeout: Duration::from_secs(20),
            reservation_lease: Duration::from_secs(15),
            cpus: None,
        }
    }
}

/// What a worker endpoint has done since it started.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct WorkerStats {
    /// Tasks holding a slot now.
    pub running_tasks: usize,
    /// Slots reserved for accepted pipelines but not registered yet.
    pub reserved_tasks: usize,
    /// Unexpired leases, including leases with all slots claimed.
    pub reservations: usize,
    /// Pipeline reservations and unreserved task requests awaiting capacity.
    pub queued_requests: usize,
    /// Total slot demand of queued requests; these slots are not allocated.
    pub queued_task_slots: usize,
    /// Cumulative capacity wait, including requests still in the queue.
    pub queue_wait_millis: u64,
    /// Tasks admitted, for any member's queries (this node's included).
    pub tasks_admitted: u64,
    /// Tasks refused by worker admission.
    pub tasks_rejected: u64,
    /// Calls refused for want of the pool secret.
    pub calls_refused: u64,
}

#[derive(Debug, Default)]
struct Counters {
    running: AtomicUsize,
    admitted: AtomicU64,
    rejected: AtomicU64,
    refused: AtomicU64,
}

/// A DataFusion Distributed worker that runs Lance scans with this node's
/// storage configuration.
#[derive(Clone)]
pub struct NodeWorker {
    worker: Worker,
    /// One incarnation per worker, preserved across clones but never restarts.
    instance_id: Uuid,
    protocol: http::HeaderValue,
    registration: Option<RegistrationGate>,
    tasks: Arc<Semaphore>,
    reservations: Arc<WorkerReservations>,
    storage_budgets: Option<Arc<crate::scales::quota::StorageBudgets>>,
    /// The samples of sampled queries' streaming tasks.
    task_series: Arc<WorkerTaskSeries>,
    counters: Arc<Counters>,
    /// Required on every call when the pool has a secret.
    authorization: Option<http::HeaderValue>,
    /// Set once the node drains; never cleared.
    draining: Arc<AtomicBool>,
    memory: Arc<QueryMemoryRegistry>,
    query_runtime: Option<tokio::runtime::Handle>,
    config: WorkerConfig,
}

impl std::fmt::Debug for NodeWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeWorker")
            .field("instance_id", &self.instance_id)
            .field("config", &self.config)
            .field("running_tasks", &self.running_tasks())
            .finish()
    }
}

impl NodeWorker {
    /// A worker that opens datasets with `engine`'s opener and shares its
    /// runtime. `channels` restricts the connections tasks make to other
    /// workers, and their pool secret is required of every call.
    pub fn new(
        engine: &QueryEngine,
        channels: Option<PoolChannels>,
        config: WorkerConfig,
    ) -> Result<Self, QueryError> {
        let codec = Arc::new(LanceQueryCodec::new(Arc::clone(engine.opener())));
        Self::with_codec(engine, channels, config, codec)
    }

    /// A worker that decodes plans with `codec`, which opens datasets (and
    /// intermediate storage, for staged plans) with this node's settings.
    pub fn with_codec(
        engine: &QueryEngine,
        channels: Option<PoolChannels>,
        config: WorkerConfig,
        codec: Arc<LanceQueryCodec>,
    ) -> Result<Self, QueryError> {
        if config.max_tasks == 0 || config.max_message_bytes == 0 || config.max_request_bytes == 0 {
            return Err(QueryError::invalid_request(
                "worker task and message limits must be positive",
            ));
        }
        if config.max_tasks > u32::MAX as usize
            || config.max_tasks > Semaphore::MAX_PERMITS
            || config.reservation_lease < Duration::from_millis(100)
            || config.reservation_lease > Duration::from_secs(300)
        {
            return Err(QueryError::invalid_request(
                "worker task slots must fit u32 and the reservation lease must be 100 ms to 5 minutes",
            ));
        }
        if config.max_queued_requests > 65_536
            || config.max_queue_wait.is_zero()
            || config.max_queue_wait > MAX_QUEUE_WAIT
        {
            return Err(QueryError::invalid_request(
                "worker queue must hold at most 65536 requests and wait more than zero and at most 5 minutes",
            ));
        }
        let protocol = http::HeaderValue::try_from(config.version.as_str())
            .map_err(|_| QueryError::invalid_request("invalid worker protocol version"))?;
        let tasks = Arc::new(Semaphore::new(config.max_tasks));
        let draining = Arc::new(AtomicBool::new(false));
        let registration = channels.as_ref().and_then(PoolChannels::registration);
        let reservations = Arc::new(
            WorkerReservations::new(
                Arc::clone(&tasks),
                config.max_tasks,
                config.reservation_lease,
                Arc::clone(&draining),
                config.max_queued_requests,
                config.max_queue_wait,
            )
            .with_registration(registration.clone()),
        );
        let authorization = channels
            .as_ref()
            .and_then(|channels| channels.authorization().cloned());
        let memory = Arc::new(QueryMemoryRegistry::new(
            Arc::clone(engine.runtime()),
            engine.config().query_memory_limit,
        ));
        let storage_budgets = codec.storage_budgets();
        let task_series = Arc::new(WorkerTaskSeries::new(config.max_tasks));
        let mut builder = LanceWorkerSessionBuilder::new(codec)
            .with_task_limit(config.max_tasks)
            .with_query_memory(Arc::clone(&memory))
            .with_task_series(Arc::clone(&task_series))
            .with_spill_compression(engine.config().spill_compression);
        if let Some(channels) = channels {
            builder = builder.with_channels(channels);
        }
        let worker = Worker::from_session_builder(builder)
            .with_runtime_env(Arc::clone(engine.runtime()))
            .with_max_message_size(config.max_message_bytes)
            .with_version(config.version.clone());
        Ok(Self {
            worker,
            instance_id: Uuid::new_v4(),
            protocol,
            registration,
            tasks,
            reservations,
            storage_budgets,
            task_series,
            counters: Arc::default(),
            authorization,
            draining,
            memory,
            query_runtime: None,
            config,
        })
    }

    pub fn config(&self) -> &WorkerConfig {
        &self.config
    }

    /// Dispatch DFD task setup and its spawned operators to the bounded query
    /// runtime while the listener serves heartbeats and leases independently.
    pub(crate) fn with_query_runtime(mut self, runtime: tokio::runtime::Handle) -> Self {
        self.query_runtime = Some(runtime);
        self
    }

    /// This worker's incarnation, distinct from its stable configured address.
    pub fn instance_id(&self) -> Uuid {
        self.instance_id
    }

    pub(crate) fn pinned_url(&self, url: Url) -> Url {
        pin_worker_url(url, self.instance_id)
    }

    pub(crate) fn register_query_memory(
        &self,
        query_id: &str,
        memory: &Arc<QueryMemoryPool>,
    ) -> Result<(), QueryError> {
        self.memory.register(query_id, memory)
    }

    /// Stop new reservations and unreserved tasks. Existing tasks and the
    /// remaining tasks of already-reserved pipelines may finish.
    pub fn drain(&self) {
        self.reservations.drain();
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::SeqCst)
    }

    /// Tasks currently holding a slot.
    pub fn running_tasks(&self) -> usize {
        self.counters.running.load(Ordering::Acquire)
    }

    pub fn stats(&self) -> WorkerStats {
        let (reservations, reserved_tasks) = self.reservations.snapshot();
        let (queued_requests, queued_task_slots, queue_wait_millis) =
            self.reservations.queue_snapshot();
        WorkerStats {
            running_tasks: self.running_tasks(),
            reserved_tasks,
            reservations,
            queued_requests,
            queued_task_slots,
            queue_wait_millis,
            tasks_admitted: self.counters.admitted.load(Ordering::Relaxed),
            tasks_rejected: self.counters.rejected.load(Ordering::Relaxed),
            calls_refused: self.counters.refused.load(Ordering::Relaxed),
        }
    }

    /// Lets coordinators on this node read their local tasks' output in
    /// process. `self_url` is this node's worker URL as other members know it.
    pub fn local_context(&self, self_url: Url) -> LocalWorkerContext {
        self.worker
            .to_local_worker_context(self.pinned_url(self_url))
    }

    /// Serve the worker endpoint on `listener` until `shutdown` completes.
    pub async fn serve(
        &self,
        listener: TcpListener,
        shutdown: impl Future<Output = ()> + Send,
    ) -> Result<(), QueryError> {
        let service = self.guard(
            self.worker
                .clone()
                .into_worker_server()
                .max_decoding_message_size(self.config.max_request_bytes)
                .max_encoding_message_size(self.config.max_message_bytes.saturating_mul(2)),
        );
        let reservations = self.guard(ReservationServer::new(Arc::clone(&self.reservations)));
        let storage_budgets = self.storage_budgets.as_ref().map(|budgets| {
            self.guard(crate::scales::quota::StorageBudgetServer::new(Arc::clone(
                budgets,
            )))
        });
        let task_series = self.guard(TaskSeriesServer::new(Arc::clone(&self.task_series)));
        let server = tonic::transport::Server::builder()
            .max_concurrent_streams(self.config.max_concurrent_streams)
            .http2_keepalive_interval(Some(self.config.keepalive_interval))
            .http2_keepalive_timeout(Some(self.config.keepalive_timeout))
            .tcp_nodelay(true)
            .add_service(service)
            .add_service(reservations)
            .add_optional_service(storage_budgets)
            .add_service(task_series)
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), shutdown);
        tokio::pin!(server);
        let mut reaper = tokio::time::interval(self.reservations.reap_interval());
        reaper.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                result = &mut server => return result.map_err(|error| QueryError::new(
                    ErrorCode::Internal,
                    format!("the query worker endpoint failed: {error}"),
                )),
                _ = reaper.tick() => self.reservations.expire(),
            }
        }
    }

    fn guard<S>(&self, inner: S) -> WorkerGuard<S> {
        WorkerGuard {
            inner,
            tasks: Arc::clone(&self.tasks),
            reservations: Arc::clone(&self.reservations),
            counters: Arc::clone(&self.counters),
            authorization: self.authorization.clone(),
            draining: Arc::clone(&self.draining),
            instance_id: self.instance_id,
            protocol: self.protocol.clone(),
            registration: self.registration.clone(),
            query_runtime: self.query_runtime.clone(),
            max_tasks: self.config.max_tasks,
            cpus: self.config.cpus,
            task_series: Arc::clone(&self.task_series),
        }
    }
}

/// Refuses calls without the pool secret, and admits a task per
/// `CoordinatorChannel` call after capacity admission, holding the permit until
/// the call's response stream ends or is dropped. Calls beyond queue bounds are
/// marked rejected; the task's session builder turns that into a
/// `resources_exhausted` error the coordinator receives. While the node
/// drains, it answers probes (`GetWorkerInfo`) that it is draining. An
/// admitted task of a sampled query ends its samples when the call's request
/// stream ends ([`TaskEndBody`]).
#[derive(Clone)]
struct WorkerGuard<S> {
    inner: S,
    tasks: Arc<Semaphore>,
    reservations: Arc<WorkerReservations>,
    counters: Arc<Counters>,
    authorization: Option<http::HeaderValue>,
    draining: Arc<AtomicBool>,
    instance_id: Uuid,
    protocol: http::HeaderValue,
    registration: Option<RegistrationGate>,
    query_runtime: Option<tokio::runtime::Handle>,
    max_tasks: usize,
    cpus: Option<CpuShare>,
    task_series: Arc<WorkerTaskSeries>,
}

fn dispatch_query<F, E>(
    runtime: Option<tokio::runtime::Handle>,
    future: F,
) -> BoxFuture<http::Response<tonic::body::Body>, E>
where
    F: Future<Output = Result<http::Response<tonic::body::Body>, E>> + Send + 'static,
    E: Send + 'static,
{
    match runtime {
        None => Box::pin(future),
        Some(runtime) => Box::pin(async move {
            match AbortOnDrop::new(runtime.spawn(future)).await {
                Ok(response) => response,
                Err(_) => {
                    Ok(tonic::Status::unavailable("the query task runtime stopped").into_http())
                }
            }
        }),
    }
}

impl<S> WorkerGuard<S> {
    fn authorized(&self, headers: &http::HeaderMap) -> bool {
        let Some(expected) = &self.authorization else {
            return true;
        };
        headers
            .get(http::header::AUTHORIZATION)
            .is_some_and(|value| constant_time_eq(value.as_bytes(), expected.as_bytes()))
    }
}

/// Compares secrets without an early exit on the first differing byte.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |diff, (x, y)| diff | (x ^ y)) == 0
}

/// A draining worker's answer to a probe.
fn draining_status() -> tonic::Status {
    let mut status = tonic::Status::unavailable(
        "this node is draining: it finishes the tasks it runs and takes no new ones",
    );
    status.metadata_mut().insert(
        DRAINING_HEADER,
        tonic::metadata::MetadataValue::from_static("1"),
    );
    status
}

/// Whether a probe's error is a draining worker's answer.
pub fn is_draining(status: &tonic::Status) -> bool {
    status.code() == tonic::Code::Unavailable && status.metadata().contains_key(DRAINING_HEADER)
}

impl<S: NamedService> NamedService for WorkerGuard<S> {
    const NAME: &'static str = S::NAME;
}

impl<S> Service<http::Request<tonic::body::Body>> for WorkerGuard<S>
where
    S: Service<http::Request<tonic::body::Body>, Response = http::Response<tonic::body::Body>>
        + Clone
        + Send
        + 'static,
    S::Future: Send + 'static,
    S::Error: Send + 'static,
{
    type Response = http::Response<tonic::body::Body>;
    type Error = S::Error;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut request: http::Request<tonic::body::Body>) -> Self::Future {
        if !self.authorized(request.headers()) {
            self.counters.refused.fetch_add(1, Ordering::Relaxed);
            telemetry::worker_call_refused();
            return Box::pin(async {
                Ok(
                    tonic::Status::unauthenticated("the call does not carry the query pool secret")
                        .into_http(),
                )
            });
        }
        // Neither reaches the task: the secret is checked, and only this
        // layer may mark a task rejected.
        request.headers_mut().remove(http::header::AUTHORIZATION);
        request.headers_mut().remove(TASK_REJECTED_HEADER);
        if request.uri().path().ends_with("/GetWorkerInfo") {
            self.reservations.expire();
            if self.draining.load(Ordering::SeqCst) {
                return Box::pin(async { Ok(draining_status().into_http()) });
            }
            if let Some(gate) = &self.registration {
                if let Err(error) = gate.check() {
                    return Box::pin(async move { Ok(error.into_http()) });
                }
            }
            let membership = self
                .registration
                .as_ref()
                .and_then(RegistrationGate::membership);
            let response = self.inner.call(request);
            let tasks = Arc::clone(&self.tasks);
            let mut heartbeat = WorkerHeartbeat {
                instance_id: self.instance_id,
                task_slots: self.max_tasks,
                available_slots: 0,
                cpus: self.cpus,
            };
            return Box::pin(async move {
                let mut response = response.await?;
                heartbeat.available_slots = tasks.available_permits();
                heartbeat.insert_headers(response.headers_mut());
                if let Some(membership) = membership {
                    response.headers_mut().insert(
                        MEMBERSHIP_HEADER,
                        http::HeaderValue::try_from(membership.as_ref())
                            .expect("hex membership fingerprint"),
                    );
                }
                Ok(response)
            });
        }
        if request.headers().get(PROTOCOL_HEADER) != Some(&self.protocol) {
            return Box::pin(async {
                Ok(tonic::Status::failed_precondition(
                    "the task does not carry this worker's compatible protocol version",
                )
                .into_http())
            });
        }
        if request.headers().get(INSTANCE_HEADER) != Some(&instance_header(self.instance_id)) {
            // Both registration and execution are fenced before DFD creates
            // task state or waits for a lost registration. Scales may retry
            // eligible work; a required streaming exchange fails explicitly.
            return Box::pin(async {
                Ok(tonic::Status::unavailable(
                    "the selected worker instance is no longer available or was not pinned",
                )
                .into_http())
            });
        }
        request.headers_mut().remove(PROTOCOL_HEADER);
        request.headers_mut().remove(INSTANCE_HEADER);
        let reservation = request.headers_mut().remove(RESERVATION_HEADER);
        let coordinator = request.uri().path().ends_with("/CoordinatorChannel");
        if !coordinator && !request.uri().path().ends_with("/ExecuteTask") {
            return Box::pin(self.inner.call(request));
        }
        // Move the instance whose readiness was polled, not its fresh clone.
        // The underlying DFD service is called only after admission succeeds
        // or has produced the existing explicit refusal marker.
        let replacement = self.inner.clone();
        let mut inner = std::mem::replace(&mut self.inner, replacement);
        let query_runtime = self.query_runtime.clone();
        if !coordinator {
            return dispatch_query(query_runtime, async move { inner.call(request).await });
        }
        let reservations = Arc::clone(&self.reservations);
        let counters = Arc::clone(&self.counters);
        let draining = Arc::clone(&self.draining);
        let registration = self.registration.clone();
        let task_series = Arc::clone(&self.task_series);
        Box::pin(async move {
            let (permit, reason) = if let Some(reservation) = reservation {
                let permit = reservation.to_str().ok().and_then(|token| {
                    reservations
                        .claim(
                            token,
                            request
                                .headers()
                                .get(QUERY_ID_HEADER)
                                .and_then(|value| value.to_str().ok()),
                        )
                        .ok()
                });
                (permit, "reservation")
            } else {
                let permit = reservations.admit_task().await.ok();
                // A drain racing an unreserved grant must not register work.
                if draining.load(Ordering::SeqCst) {
                    (None, "draining")
                } else if registration.as_ref().is_some_and(|gate| !gate.ready()) {
                    (None, "registration")
                } else {
                    (permit, "1")
                }
            };
            let counter = if permit.is_some() {
                &counters.admitted
            } else {
                &counters.rejected
            };
            counter.fetch_add(1, Ordering::Relaxed);
            telemetry::worker_task(permit.is_some());
            if permit.is_none() {
                request
                    .headers_mut()
                    .insert(TASK_REJECTED_HEADER, http::HeaderValue::from_static(reason));
            }
            let permit = permit.map(|permit| RunningTask::new(permit, counters));
            // A sampled task's samples end with the owner's request stream,
            // which ends when the query's execution does.
            let sampled = TaskSamples::from_headers(request.headers());
            let request = match sampled {
                Some(samples) if permit.is_some() => request.map(|body| {
                    tonic::body::Body::new(TaskEndBody::new(body, task_series, samples.key))
                }),
                _ => request,
            };
            dispatch_query(query_runtime, async move {
                // Keep capacity with the spawned future, including while a
                // cancelled call finishes a non-yielding operator poll.
                let response = inner.call(request).await?;
                Ok(match permit {
                    Some(permit) => response.map(|body| {
                        tonic::body::Body::new(PermitBody {
                            body,
                            _permit: permit,
                        })
                    }),
                    None => response,
                })
            })
            .await
        })
    }
}

/// A response body that holds its task's permit.
struct PermitBody {
    body: tonic::body::Body,
    _permit: RunningTask,
}

struct RunningTask {
    _permit: CapacityPermit,
    counters: Arc<Counters>,
    _metric: telemetry::WorkerTask,
}

impl RunningTask {
    fn new(permit: CapacityPermit, counters: Arc<Counters>) -> Self {
        counters.running.fetch_add(1, Ordering::AcqRel);
        Self {
            _permit: permit,
            counters,
            _metric: telemetry::WorkerTask::start(),
        }
    }
}

impl Drop for RunningTask {
    fn drop(&mut self) {
        self.counters.running.fetch_sub(1, Ordering::AcqRel);
    }
}

impl http_body::Body for PermitBody {
    type Data = Bytes;
    type Error = tonic::Status;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Bytes>, Self::Error>>> {
        Pin::new(&mut self.body).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.body.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use datafusion::execution::runtime_env::RuntimeEnv;
    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::catalog::StaticDirectory;
    use crate::engine::EngineConfig;
    use crate::pool::{MemberState, NodePool, PoolConfig, PoolMember, PoolSecret};
    use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};

    const SECRET: &str = "worker-test-secret-0123";

    fn engine() -> QueryEngine {
        QueryEngine::new(
            EngineConfig::default(),
            Arc::new(StaticDirectory::new()),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Arc::new(RuntimeEnv::default()),
        )
    }

    /// The pool of the one member at `worker_port`, as a node with `secret`
    /// sees it.
    fn pool(worker_port: u16, secret: Option<&str>) -> Arc<NodePool> {
        let member = PoolMember::parse(&format!(
            "n=http://127.0.0.1:1,http://127.0.0.1:{worker_port}"
        ))
        .unwrap();
        let mut config = PoolConfig::new(vec![member]);
        config.secret = secret.map(|secret| PoolSecret::new(secret).unwrap());
        config.probe_timeout = Duration::from_secs(5);
        NodePool::new("n", PROTOCOL_VERSION, config).unwrap()
    }

    /// Serve a worker that requires `secret` (when given) until the token is
    /// cancelled.
    fn serve(secret: Option<&str>) -> (u16, NodeWorker, CancellationToken) {
        serve_config(secret, WorkerConfig::default())
    }

    fn serve_config(
        secret: Option<&str>,
        config: WorkerConfig,
    ) -> (u16, NodeWorker, CancellationToken) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let channels = pool(port, secret).channels();
        let worker = NodeWorker::new(&engine(), Some(channels), config).unwrap();
        let stop = CancellationToken::new();
        let server = worker.clone();
        let shutdown = stop.clone().cancelled_owned();
        tokio::spawn(async move {
            let listener = TcpListener::from_std(listener).unwrap();
            server.serve(listener, shutdown).await.unwrap();
        });
        (port, worker, stop)
    }

    async fn probe(pool: &NodePool) -> crate::pool::MemberStatus {
        pool.probe().await;
        pool.status().remove(0)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_worker_answers_its_pool_and_refuses_other_callers() {
        let (port, worker, stop) = serve(Some(SECRET));
        // A member with the secret: ready, at this build's version.
        let status = probe(&pool(port, Some(SECRET))).await;
        assert_eq!(status.state, MemberState::Ready, "{status:?}");
        assert_eq!(status.version.as_deref(), Some(PROTOCOL_VERSION));
        assert_eq!(worker.stats().calls_refused, 0);

        // A caller with another secret or none is refused, and sees why.
        for secret in [Some("another-secret-0123456"), None] {
            let status = probe(&pool(port, secret)).await;
            assert_eq!(status.state, MemberState::Incompatible, "{status:?}");
            assert!(
                status.error.as_deref().unwrap().contains("secret"),
                "{status:?}"
            );
        }
        assert_eq!(worker.stats().calls_refused, 2);
        // Probes are not tasks.
        assert_eq!(worker.stats().tasks_admitted, 0);
        assert_eq!(worker.running_tasks(), 0);
        stop.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_worker_without_a_secret_answers_everyone() {
        let (port, worker, stop) = serve(None);
        for secret in [None, Some(SECRET)] {
            let status = probe(&pool(port, secret)).await;
            assert_eq!(status.state, MemberState::Ready, "{status:?}");
        }
        assert_eq!(worker.stats().calls_refused, 0);
        stop.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn storage_budget_calls_obey_worker_fences_and_query_lifetime() {
        use crate::scales::quota::{StorageBudgets, StorageDebit};

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let channels = pool(port, Some(SECRET)).channels();
        let budgets = Arc::new(StorageBudgets::default());
        let registration = budgets.register("query", 8).unwrap();
        let mut worker =
            NodeWorker::new(&engine(), Some(channels.clone()), WorkerConfig::default()).unwrap();
        worker.storage_budgets = Some(Arc::clone(&budgets));
        let plain_url = Url::parse(&format!("http://127.0.0.1:{port}")).unwrap();
        let url = worker.pinned_url(plain_url.clone());
        let reference = registration.reference(url.clone());
        let request = || StorageDebit {
            query: reference.query.clone(),
            token: reference.token.to_string(),
            bytes: 4,
        };
        let stop = CancellationToken::new();
        let shutdown = stop.clone().cancelled_owned();
        let server = tokio::spawn(async move { worker.serve(listener, shutdown).await });
        channels.storage_debit(&url, request()).await.unwrap();
        assert_eq!(registration.budget().charged(), 4);
        let error = channels
            .storage_debit(&plain_url, request())
            .await
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidRequest);
        assert!(
            error.message.contains("does not pin a process instance"),
            "{error:?}"
        );
        let error = pool(port, None)
            .channels()
            .storage_debit(&url, request())
            .await
            .unwrap_err();
        assert!(error.message.contains("secret"), "{error:?}");
        assert_eq!(registration.budget().charged(), 4);
        drop(registration);
        let error = channels.storage_debit(&url, request()).await.unwrap_err();
        assert!(error.message.contains("no longer active"), "{error:?}");
        stop.cancel();
        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_draining_worker_tells_the_members_that_probe_it() {
        let (port, worker, stop) = serve(Some(SECRET));
        let member = pool(port, Some(SECRET));
        assert_eq!(probe(&member).await.state, MemberState::Ready);
        worker.drain();
        assert!(worker.is_draining());
        let status = probe(&member).await;
        assert_eq!(status.state, MemberState::Draining, "{status:?}");
        assert_eq!(status.version, None);
        // Draining is no reason to answer callers without the secret.
        let status = probe(&pool(port, None)).await;
        assert_eq!(status.state, MemberState::Incompatible, "{status:?}");
        assert_eq!(worker.stats().calls_refused, 1);
        // A draining member is no ready worker: plans leave it out.
        assert!(member.ready_workers().is_empty());
        stop.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reservation_rpc_uses_capacity_and_preserves_existing_leases_during_drain() {
        use crate::worker_reservations::{Operation, ReservationRequest};
        let (port, worker, stop) = serve_config(
            Some(SECRET),
            WorkerConfig {
                max_tasks: 4,
                max_queued_requests: 0,
                ..Default::default()
            },
        );
        let member = pool(port, Some(SECRET));
        assert_eq!(probe(&member).await.state, MemberState::Ready);
        let url = member.ready_workers().remove(0);
        let channels = member.channels();
        let request = ReservationRequest {
            operation: Operation::Reserve as i32,
            request_id: Uuid::new_v4().to_string(),
            query_id: "q".to_string(),
            slots: 3,
            ..Default::default()
        };
        let granted = channels.reservation(&url, request.clone()).await.unwrap();
        let duplicate = channels.reservation(&url, request).await.unwrap();
        assert_eq!(granted.token, duplicate.token);
        assert_eq!(worker.stats().reserved_tasks, 3);
        assert_eq!(worker.running_tasks(), 0);
        assert_eq!(probe(&member).await.available_slots, Some(1));
        let another = ReservationRequest {
            operation: Operation::Reserve as i32,
            request_id: Uuid::new_v4().to_string(),
            query_id: "other".to_string(),
            slots: 2,
            ..Default::default()
        };
        assert_eq!(
            channels
                .reservation(&url, another.clone())
                .await
                .unwrap_err()
                .code,
            ErrorCode::ResourcesExhausted
        );
        let unauthorized = pool(port, None)
            .channels()
            .reservation(&url, another.clone())
            .await;
        assert!(unauthorized.is_err());
        worker.drain();
        assert!(channels.reservation(&url, another).await.is_err());
        let control = |operation| ReservationRequest {
            operation: operation as i32,
            query_id: "q".to_string(),
            token: granted.token.clone(),
            ..Default::default()
        };
        channels
            .reservation(&url, control(Operation::Renew))
            .await
            .unwrap();
        channels
            .reservation(&url, control(Operation::Release))
            .await
            .unwrap();
        assert_eq!(worker.stats().reserved_tasks, 0);
        assert_eq!(worker.tasks.available_permits(), 4);
        stop.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn queued_rpc_waits_beyond_the_control_timeout_and_disconnect_removes_its_position() {
        use crate::worker_reservations::{Operation, ReservationRequest};
        let (port, worker, stop) = serve_config(
            None,
            WorkerConfig {
                max_tasks: 1,
                max_queued_requests: 4,
                max_queue_wait: Duration::from_secs(5),
                reservation_lease: Duration::from_secs(10),
                ..Default::default()
            },
        );
        let member = pool(port, None);
        member.probe().await;
        let url = member.ready_workers().remove(0);
        let channels = member.channels();
        let reserve = || ReservationRequest {
            operation: Operation::Reserve as i32,
            request_id: Uuid::new_v4().to_string(),
            query_id: "rpc-query".to_string(),
            slots: 1,
            ..Default::default()
        };
        let held = channels.reservation(&url, reserve()).await.unwrap();
        let mut queued = Box::pin(channels.reservation(&url, reserve()));
        tokio::select! {
            result = &mut queued => panic!("occupied capacity did not queue: {result:?}"),
            _ = tokio::time::sleep(Duration::from_millis(2200)) => {},
        }
        assert_eq!(worker.stats().queued_requests, 1);
        assert_eq!(worker.stats().reserved_tasks, 1);
        let release = |token| ReservationRequest {
            operation: Operation::Release as i32,
            query_id: "rpc-query".to_string(),
            token,
            ..Default::default()
        };
        channels
            .reservation(&url, release(held.token))
            .await
            .unwrap();
        let granted = queued.await.unwrap();
        assert!(worker.stats().queue_wait_millis >= 2000);
        let mut abandoned = Box::pin(channels.reservation(&url, reserve()));
        tokio::select! {
            result = &mut abandoned => panic!("occupied capacity did not queue: {result:?}"),
            _ = async {
                tokio::time::timeout(Duration::from_secs(2), async {
                    while worker.stats().queued_requests != 1 {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                }).await.unwrap();
            } => {},
        }
        drop(abandoned);
        tokio::time::timeout(Duration::from_secs(2), async {
            while worker.stats().queued_requests != 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("disconnect left a queued reservation behind");
        assert_eq!(worker.stats().reserved_tasks, 1);
        channels
            .reservation(&url, release(granted.token))
            .await
            .unwrap();
        assert_eq!(worker.tasks.available_permits(), 1);
        stop.cancel();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn abandoned_reservation_expires_without_another_request_or_probe() {
        use crate::worker_reservations::{Operation, ReservationRequest};
        let (port, worker, stop) = serve_config(
            None,
            WorkerConfig {
                max_tasks: 2,
                reservation_lease: Duration::from_millis(300),
                ..Default::default()
            },
        );
        let member = pool(port, None);
        assert_eq!(probe(&member).await.state, MemberState::Ready);
        let url = member.ready_workers().remove(0);
        let channels = member.channels();
        let granted = channels
            .reservation(
                &url,
                ReservationRequest {
                    operation: Operation::Reserve as i32,
                    request_id: Uuid::new_v4().to_string(),
                    query_id: "lost-owner".to_string(),
                    slots: 2,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(worker.tasks.available_permits(), 0);
        // Inspect the raw semaphore: stats and probes must not be what
        // triggers expiry. No request is made during this wait.
        tokio::time::timeout(Duration::from_secs(5), async {
            while worker.tasks.available_permits() != 2 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("idle worker did not reap the lost owner's reservation");
        assert!(channels
            .reservation(
                &url,
                ReservationRequest {
                    operation: Operation::Renew as i32,
                    query_id: "lost-owner".to_string(),
                    token: granted.token,
                    ..Default::default()
                }
            )
            .await
            .is_err());
        assert_eq!(worker.stats().reservations, 0);
        stop.cancel();
    }

    #[test]
    fn secrets_compare_by_value() {
        assert!(constant_time_eq(b"Bearer abc", b"Bearer abc"));
        assert!(!constant_time_eq(b"Bearer abc", b"Bearer abx"));
        assert!(!constant_time_eq(b"Bearer abc", b"Bearer ab"));
        assert!(!constant_time_eq(b"", b"x"));
    }

    #[test]
    fn limits_must_be_positive() {
        let config = WorkerConfig {
            max_tasks: 0,
            ..Default::default()
        };
        assert!(NodeWorker::new(&engine(), None, config).is_err());
    }
}
