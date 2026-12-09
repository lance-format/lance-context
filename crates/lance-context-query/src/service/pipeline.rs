//! Reserve all slots of a static streaming graph before DFD registers any
//! stage. A global process-identity order prevents cycles while owners wait
//! for capacity. Earlier leases renew during later acquisitions; a refusal
//! or cancellation releases the partial reservation set. A worker that
//! reserved nothing because it is draining or unreachable (before any task
//! started) is left out, and the graph is placed again on the others.

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use arrow_array::RecordBatch;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{execute_stream, ExecutionPlan};
use datafusion_distributed::{NetworkBoundaryExt, RouteTasksEventResponse};
use futures::{Stream, StreamExt, TryStreamExt};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tonic::codegen::http::HeaderValue;
use url::Url;
use uuid::Uuid;

#[cfg(test)]
#[path = "pipeline_runtime_tests.rs"]
mod runtime_tests;

use crate::error::{ErrorCode, QueryError};
use crate::pool::{NodePool, PoolChannels, ReservationTokens};
use crate::worker_protocol::split_worker_url;
use crate::worker_reservations::{Operation, ReservationReply, ReservationRequest};

#[derive(Default)]
pub(crate) struct PipelineRoutes {
    routes: Mutex<VecDeque<Vec<Url>>>,
    tokens: ReservationTokens,
}

impl PipelineRoutes {
    pub fn channels(&self, channels: &PoolChannels) -> PoolChannels {
        channels.with_reservations(Arc::clone(&self.tokens))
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
        // Workers that refused the pipeline without reserving anything:
        // draining, stopping, replaced or unreachable before any of its
        // tasks started, which this node's last probe may not show yet. The
        // pipeline is placed again on the other ready workers; it fails as
        // the refusal did only when they cannot take it. Every round
        // excludes one more worker, at most as many as the pool has members.
        let mut refused: Vec<Url> = Vec::new();
        let mut refusal = None;
        loop {
            let capacity: Vec<_> = self
                .pool
                .ready_worker_capacity()
                .into_iter()
                .filter(|(url, _, _)| !refused.contains(url))
                .collect();
            let (routes, counts) =
                match place(&self.demands, &capacity, &self.owner, &self.next_worker) {
                    Ok(placed) => placed,
                    Err(error) => return Err(refusal.unwrap_or(error)),
                };
            match self.reserve(&capacity, counts).await? {
                Reserved::Granted(active) => {
                    *self.routes.routes.lock().unwrap_or_else(|p| p.into_inner()) = routes.into();
                    return Ok(active);
                }
                Reserved::Refused { worker, error } => {
                    if refused.len() + 1 >= self.pool.size().max(1) {
                        return Err(error);
                    }
                    tracing::warn!(
                        query = %self.query_id,
                        %worker,
                        error = %error.message,
                        "a worker refused a streaming pipeline's capacity; placing the pipeline on the other ready workers"
                    );
                    refused.push(worker);
                    refusal = Some(error);
                }
            }
        }
    }

    /// Reserve `counts` slots on the workers of `capacity`, in one global
    /// order. A worker that refuses without reserving anything (see
    /// [`crate::pool::ReservationFailure::unavailable`]) makes it return
    /// [`Reserved::Refused`] once what the others granted is released.
    async fn reserve(
        &self,
        capacity: &[(Url, usize, usize)],
        counts: Vec<u32>,
    ) -> Result<Reserved, QueryError> {
        let (errors_tx, errors) = mpsc::channel(1);
        let mut active = ActivePipeline {
            cancel: CancellationToken::new(),
            tokens: Arc::clone(&self.routes.tokens),
            errors,
        };
        let channels = self.pool.channels();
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
                    // it does not wait for, or get refused, its own slots.
                    active.close();
                    for task in maintenance {
                        let _ = task.await;
                    }
                    return Ok(Reserved::Refused {
                        worker: url.clone(),
                        error: failure.into(),
                    });
                }
                Err(failure) => return Err(failure.into()),
            };
            validate_reply(&reply)?;
            let token = reply.token.clone();
            let mut value = HeaderValue::try_from(token.as_str()).map_err(|_| invalid_reply())?;
            value.set_sensitive(true);
            active
                .tokens
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(url.clone(), value);
            // Renewal starts as soon as each worker grants capacity, even
            // while subsequent workers are still being contacted.
            maintenance.push(maintain(
                channels.clone(),
                url.clone(),
                self.query_id.clone(),
                token,
                // Queueing may last longer than one lease. Confirm the
                // newly received token immediately; later renewals use the
                // worker's returned interval as before.
                Instant::now(),
                active.cancel.clone(),
                errors_tx.clone(),
            ));
        }
        if let Ok(error) = active.errors.try_recv() {
            return Err(error);
        }
        Ok(Reserved::Granted(active))
    }
}

/// The outcome of one round of reservations for a pipeline.
enum Reserved {
    /// Every worker granted its slots.
    Granted(ActivePipeline),
    /// `worker` refused without reserving anything, and the slots the others
    /// granted were released.
    Refused { worker: Url, error: QueryError },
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
/// task ends once the release was answered or timed out.
fn maintain(
    channels: PoolChannels,
    url: Url,
    query_id: String,
    token: String,
    first_renewal: Instant,
    cancel: CancellationToken,
    errors: mpsc::Sender<QueryError>,
) -> tokio::task::JoinHandle<()> {
    let maintenance = channels.clone();
    maintenance.spawn_control(async move {
        let mut renewal = first_renewal;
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
                result = channels.reservation(&url, ReservationRequest {
                    operation: Operation::Renew as i32,
                    query_id: query_id.clone(), token: token.clone(), ..Default::default()
                }) => result,
            };
            let renewed = result.and_then(|reply| {
                if reply.token != token {
                    return Err(invalid_reply());
                }
                validate_reply(&reply)
            });
            match renewed {
                Ok(lease) => renewal = started + lease / 3,
                Err(error) => {
                    let _ = errors.try_send(error);
                    break;
                }
            }
        }
        // A bounded release attempt improves cleanup latency. Worker-side
        // monotonic expiry remains authoritative after owner/network loss.
        let _ = channels
            .reservation(
                &url,
                ReservationRequest {
                    operation: Operation::Release as i32,
                    query_id,
                    token,
                    ..Default::default()
                },
            )
            .await;
    })
}

pub(super) struct ActivePipeline {
    cancel: CancellationToken,
    tokens: ReservationTokens,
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
        self.tokens
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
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
    use std::collections::HashMap;

    use crate::catalog::StaticDirectory;
    use crate::engine::{EngineConfig, QueryEngine};
    use crate::pool::{PoolConfig, PoolMember, PROTOCOL_VERSION};
    use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};
    use crate::worker::{NodeWorker, WorkerConfig};
    use datafusion::execution::runtime_env::RuntimeEnv;

    struct Workers {
        pool: Arc<NodePool>,
        workers: Vec<NodeWorker>,
        stop: CancellationToken,
        servers: Vec<tokio::task::JoinHandle<()>>,
    }

    impl Workers {
        async fn start() -> Self {
            Self::with_queue(0).await
        }

        async fn with_queue(max_queued_requests: usize) -> Self {
            let mut listeners = Vec::new();
            let mut members = Vec::new();
            for index in 0..2 {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                members.push(
                    PoolMember::parse(&format!(
                        "n{index}=http://127.0.0.1:{},http://{}",
                        index + 1,
                        listener.local_addr().unwrap()
                    ))
                    .unwrap(),
                );
                listeners.push(listener);
            }
            let pool = NodePool::new("n0", PROTOCOL_VERSION, PoolConfig::new(members)).unwrap();
            let engine = QueryEngine::new(
                EngineConfig::default(),
                Arc::new(StaticDirectory::new()),
                Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
                Arc::new(RuntimeEnv::default()),
            );
            let stop = CancellationToken::new();
            let mut workers = Vec::new();
            let mut servers = Vec::new();
            for listener in listeners {
                let worker = NodeWorker::new(
                    &engine,
                    Some(pool.channels()),
                    WorkerConfig {
                        max_tasks: 2,
                        max_queued_requests,
                        reservation_lease: Duration::from_secs(3),
                        ..Default::default()
                    },
                )
                .unwrap();
                let server = worker.clone();
                let shutdown = stop.clone().cancelled_owned();
                servers.push(tokio::spawn(async move {
                    server.serve(listener, shutdown).await.unwrap()
                }));
                workers.push(worker);
            }
            pool.probe().await;
            assert_eq!(pool.ready_workers().len(), 2);
            Self {
                pool,
                workers,
                stop,
                servers,
            }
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
    }

    impl Drop for Workers {
        fn drop(&mut self) {
            self.stop.cancel();
            for server in &self.servers {
                server.abort();
            }
        }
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
        workers.workers[draining].drain();
        assert_eq!(workers.pool.ready_workers().len(), 2);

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
        drop(active);
        workers.released(&[kept]).await;

        // Four tasks do not fit on the other worker: the pipeline fails as
        // the refusal did, and leaves nothing reserved.
        let error = workers
            .admission("too-large")
            .acquire()
            .await
            .err()
            .unwrap();
        assert_eq!(error.code, ErrorCode::ExecutionFailed, "{error:?}");
        assert!(error.message.contains("draining"), "{error:?}");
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
        let token = active.tokens.lock().unwrap()[&url]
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
}
