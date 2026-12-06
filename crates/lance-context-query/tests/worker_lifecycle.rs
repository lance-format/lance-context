//! Lifecycle checks against the real DFD gRPC transport. These workers are
//! separate listeners in one process; server/sql_pool covers OS processes.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use arrow_array::Int64Array;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::execution::SessionStateBuilder;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion::prelude::SessionContext;
use datafusion_distributed::grpc::{create_worker_client, BoxCloneSyncChannel};
use datafusion_distributed::{
    ChannelResolver, CoordinatorToWorkerMsg, DistributedConfig, DistributedExt, ExecuteTaskRequest,
    ProducerHeadSpec, SetPlanRequest, TaskKey, WorkerChannel, WorkerToCoordinatorMsg,
};
use datafusion_proto::physical_plan::{AsExecutionPlan, DefaultPhysicalExtensionCodec};
use datafusion_proto::protobuf::PhysicalPlanNode;
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use lance_context_query::catalog::StaticDirectory;
use lance_context_query::engine::{EngineConfig, QueryEngine};
use lance_context_query::pool::{MemberState, NodePool, PoolConfig, PoolMember, PROTOCOL_VERSION};
use lance_context_query::source::{DatasetOpenerConfig, LanceDatasetOpener};
use lance_context_query::worker::{NodeWorker, WorkerConfig};
use prost::Message;
use tokio::net::TcpListener;
use tokio::sync::mpsc::{self, UnboundedSender};
use tokio::sync::Notify;
use tokio::task::JoinHandle;
use tokio_stream::wrappers::TcpListenerStream;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_util::sync::CancellationToken;
use tonic::codegen::{http, BoxFuture, Context, Poll, Service};
use tonic::server::NamedService;
use url::Url;
use uuid::Uuid;

#[path = "worker_lifecycle/network_memory.rs"]
mod network_memory;

#[path = "worker_lifecycle/flight_chunks.rs"]
mod flight_chunks;

#[path = "worker_lifecycle/flight_decode.rs"]
mod flight_decode;

#[path = "worker_lifecycle/flight_decode_frames.rs"]
mod flight_decode_frames;

#[path = "worker_lifecycle/flight_send.rs"]
mod flight_send;

fn pool(port: u16) -> Arc<NodePool> {
    let member =
        PoolMember::parse(&format!("n=http://127.0.0.1:1,http://127.0.0.1:{port}")).unwrap();
    let mut config = PoolConfig::new(vec![member]);
    config.probe_interval = Duration::from_millis(100);
    config.probe_timeout = Duration::from_secs(2);
    NodePool::new("n", PROTOCOL_VERSION, config).unwrap()
}

struct Server {
    worker: NodeWorker,
    stop: CancellationToken,
    task: Option<JoinHandle<()>>,
}

impl Server {
    fn start(listener: TcpListener, pool: &NodePool) -> Self {
        Self::start_with_config(
            listener,
            pool,
            WorkerConfig {
                max_tasks: 4,
                ..Default::default()
            },
        )
    }

    fn start_with_config(listener: TcpListener, pool: &NodePool, config: WorkerConfig) -> Self {
        let engine = QueryEngine::new(
            EngineConfig::default(),
            Arc::new(StaticDirectory::new()),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Arc::new(RuntimeEnv::default()),
        );
        let worker = NodeWorker::new(&engine, Some(pool.channels()), config).unwrap();
        let stop = CancellationToken::new();
        let server = worker.clone();
        let shutdown = stop.clone().cancelled_owned();
        let task = tokio::spawn(async move { server.serve(listener, shutdown).await.unwrap() });
        Self {
            worker,
            stop,
            task: Some(task),
        }
    }

    async fn stop(mut self) {
        self.stop.cancel();
        tokio::time::timeout(Duration::from_secs(5), self.task.take().unwrap())
            .await
            .expect("worker did not shut down")
            .unwrap();
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.cancel();
        if let Some(task) = &self.task {
            task.abort();
        }
    }
}

struct RegisteredTask {
    key: TaskKey,
    _sender: UnboundedSender<CoordinatorToWorkerMsg>,
    _replies: BoxStream<'static, Result<WorkerToCoordinatorMsg>>,
}

async fn register(client: &mut dyn WorkerChannel, url: &Url) -> Result<RegisteredTask> {
    let plan = SessionContext::new()
        .sql("SELECT 7::BIGINT AS value")
        .await?
        .create_physical_plan()
        .await?;
    register_plan(client, url, plan).await
}

async fn register_plan(
    client: &mut dyn WorkerChannel,
    url: &Url,
    plan: Arc<dyn datafusion::physical_plan::ExecutionPlan>,
) -> Result<RegisteredTask> {
    register_plan_with_headers(client, url, plan, http::HeaderMap::new()).await
}

async fn register_plan_with_headers(
    client: &mut dyn WorkerChannel,
    url: &Url,
    plan: Arc<dyn datafusion::physical_plan::ExecutionPlan>,
    mut headers: http::HeaderMap,
) -> Result<RegisteredTask> {
    let query_id = Uuid::new_v4();
    let key = TaskKey {
        query_id,
        stage_id: 0,
        task_number: 0,
    };
    let plan_proto =
        PhysicalPlanNode::try_from_physical_plan(plan, &DefaultPhysicalExtensionCodec {})?
            .encode_to_vec();
    let request = CoordinatorToWorkerMsg::SetPlanRequest(SetPlanRequest {
        task_key: key,
        task_count: 1,
        plan_proto,
        work_unit_feed_declarations: vec![],
        target_worker_url: url.clone(),
        query_start_time_ns: 0,
    });
    // DFD 3.0's option propagation helper is private. This is its observed
    // header format, consumed by LanceWorkerSessionBuilder on the worker.
    headers.insert(
        "x-datafusion-distributed-config-lance_query.query_id",
        query_id.to_string().parse().unwrap(),
    );
    let (sender, receiver) = mpsc::unbounded_channel();
    let requests = futures::stream::once(async { request })
        .chain(UnboundedReceiverStream::new(receiver))
        .boxed();
    let replies = client.coordinator_channel(headers, requests).await?;
    Ok(RegisteredTask {
        key,
        _sender: sender,
        _replies: replies,
    })
}

async fn execute(client: &mut dyn WorkerChannel, key: TaskKey) -> Result<Vec<i64>> {
    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_distributed_option_extension(DistributedConfig::default())
        .build();
    let streams = client
        .execute_task(
            http::HeaderMap::new(),
            ExecuteTaskRequest {
                task_key: key,
                target_partition_start: 0,
                target_partition_end: 1,
                producer_head_spec: ProducerHeadSpec::None,
            },
            ExecutionPlanMetricsSet::new(),
            &state.task_ctx(),
        )
        .await?;
    let mut values = Vec::new();
    for mut stream in streams {
        while let Some(batch) = stream.try_next().await? {
            let column = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            values.extend(column.values().iter().copied());
        }
    }
    Ok(values)
}

fn assert_stale(error: DataFusionError) {
    let DataFusionError::External(status) = error.find_root() else {
        panic!("expected a transport refusal, got {error}");
    };
    let status = status.downcast_ref::<tonic::Status>().unwrap();
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status}");
    assert!(status.message().contains("instance"), "{status}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn readiness_expires_when_heartbeats_stop() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pool = pool(listener.local_addr().unwrap().port());
    let server = Server::start(listener, &pool);
    pool.probe().await;
    assert_eq!(pool.status()[0].state, MemberState::Ready);
    assert_eq!(pool.ready_workers().len(), 1);

    // The listener stays alive, but the coordinator's probe loop is stopped.
    // Cached readiness must expire independently of another probe completing.
    let lifetime = pool.config().probe_interval + pool.config().probe_timeout;
    tokio::time::sleep(lifetime + Duration::from_millis(50)).await;
    assert!(
        pool.ready_workers().is_empty(),
        "expired worker is still selectable"
    );
    assert_eq!(pool.status()[0].state, MemberState::Unreachable);
    assert_eq!(pool.status()[0].available_slots, None);
    pool.probe().await;
    assert_eq!(pool.ready_workers().len(), 1);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restart_refuses_old_registration_and_execution_before_admission() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let pool = pool(address.port());
    let server = Server::start(listener, &pool);
    pool.probe().await;
    let old_url = pool.ready_workers().remove(0);
    let mut client = pool
        .channels()
        .get_worker_client_for_url(&old_url)
        .await
        .unwrap();
    let task = register(client.as_mut(), &old_url).await.unwrap();
    assert_eq!(execute(client.as_mut(), task.key).await.unwrap(), vec![7]);
    let old_key = task.key;
    drop(task);
    server.stop().await;

    // The same configured address now serves a fresh worker. The old cached
    // transport reconnects, but its task destination must remain the old instance.
    let listener = TcpListener::bind(address).await.unwrap();
    let replacement = Server::start(listener, &pool);
    let stale = register(client.as_mut(), &old_url).await;
    match stale {
        Err(error) => assert_stale(error),
        Ok(_) => panic!("a new worker admitted registration for the old instance"),
    }
    assert_eq!(replacement.worker.stats().tasks_admitted, 0);
    let stale = tokio::time::timeout(Duration::from_secs(2), execute(client.as_mut(), old_key))
        .await
        .expect("old execution waited for a registration on the new worker")
        .unwrap_err();
    assert_stale(stale);
    assert_eq!(replacement.worker.running_tasks(), 0);

    pool.probe().await;
    let fresh_url = pool.ready_workers().remove(0);
    assert_ne!(fresh_url, old_url);
    let mut fresh = pool
        .channels()
        .get_worker_client_for_url(&fresh_url)
        .await
        .unwrap();
    let task = register(fresh.as_mut(), &fresh_url).await.unwrap();
    assert_eq!(execute(fresh.as_mut(), task.key).await.unwrap(), vec![7]);
    drop(task);
    replacement.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn heartbeats_report_process_capacity_and_release_after_cancellation() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pool = pool(listener.local_addr().unwrap().port());
    let server = Server::start(listener, &pool);
    pool.probe().await;
    let status = pool.status().remove(0);
    assert_eq!(
        status.instance_id.as_deref(),
        Some(server.worker.instance_id().to_string().as_str())
    );
    assert_eq!(
        server.worker.clone().instance_id(),
        server.worker.instance_id()
    );
    assert_eq!(status.task_slots, Some(4));
    assert_eq!(status.available_slots, Some(4));
    let url = pool.ready_workers().remove(0);
    let mut client = pool
        .channels()
        .get_worker_client_for_url(&url)
        .await
        .unwrap();
    let task = register(client.as_mut(), &url).await.unwrap();
    pool.probe().await;
    assert_eq!(pool.status()[0].available_slots, Some(3));
    drop(task);
    tokio::time::timeout(Duration::from_secs(5), async {
        while server.worker.running_tasks() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("cancelled registration retained its task slot");
    pool.probe().await;
    assert_eq!(pool.status()[0].available_slots, Some(4));
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn workers_refuse_missing_or_incompatible_task_protocols() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pool = pool(listener.local_addr().unwrap().port());
    let server = Server::start(listener, &pool);
    pool.probe().await;
    let url = pool.ready_workers().remove(0);
    let other = NodePool::new("n", "old-worker-protocol", pool.config().clone()).unwrap();
    let wrong = other
        .channels()
        .get_worker_client_for_url(&url)
        .await
        .unwrap();
    let raw = tonic::transport::Endpoint::from_shared(pool.self_member().worker_url.to_string())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let legacy = create_worker_client(BoxCloneSyncChannel::new(raw));
    for mut client in [wrong, legacy] {
        let error = match register(client.as_mut(), &url).await {
            Err(error) => error,
            Ok(_) => panic!("a task without the compatible wire protocol was admitted"),
        };
        let DataFusionError::External(status) = error.find_root() else {
            panic!("expected a transport refusal, got {error}");
        };
        assert_eq!(
            status.downcast_ref::<tonic::Status>().unwrap().code(),
            tonic::Code::FailedPrecondition
        );
    }
    assert_eq!(server.worker.stats().tasks_admitted, 0);
    assert_eq!(server.worker.running_tasks(), 0);
    other.probe().await;
    assert_eq!(other.status()[0].state, MemberState::Incompatible);
    assert!(other.ready_workers().is_empty());
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_version_string_without_lifecycle_metadata_is_not_ready() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pool = pool(listener.local_addr().unwrap().port());
    let stop = CancellationToken::new();
    let shutdown = stop.clone().cancelled_owned();
    let task = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(
                datafusion_distributed::Worker::default()
                    .with_version(PROTOCOL_VERSION)
                    .into_worker_server(),
            )
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), shutdown)
            .await
            .unwrap();
    });
    pool.probe().await;
    let status = pool.status().remove(0);
    assert_eq!(status.state, MemberState::Incompatible);
    assert!(status.error.unwrap().contains("heartbeat"));
    assert!(pool.ready_workers().is_empty());
    stop.cancel();
    task.await.unwrap();
}

struct ProbeOrder {
    calls: AtomicUsize,
    first_entered: Notify,
    release_first: Notify,
    old: Uuid,
    new: Uuid,
}

/// A real gRPC endpoint whose first heartbeat arrives after its second.
#[derive(Clone)]
struct ReorderedProbes<S> {
    inner: S,
    order: Arc<ProbeOrder>,
}

impl<S: NamedService> NamedService for ReorderedProbes<S> {
    const NAME: &'static str = S::NAME;
}

impl<S, B> Service<http::Request<B>> for ReorderedProbes<S>
where
    S: Service<http::Request<B>, Response = http::Response<tonic::body::Body>>,
    S::Future: Send + 'static,
{
    type Response = http::Response<tonic::body::Body>;
    type Error = S::Error;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        let response = self.inner.call(request);
        let order = Arc::clone(&self.order);
        let first = order.calls.fetch_add(1, Ordering::SeqCst) == 0;
        Box::pin(async move {
            let mut response = response.await?;
            let instance = if first {
                order.first_entered.notify_one();
                order.release_first.notified().await;
                order.old
            } else {
                order.new
            };
            for (key, value) in [
                ("x-lance-query-instance", instance.to_string()),
                ("x-lance-query-task-slots", "4".to_string()),
                ("x-lance-query-available-slots", "4".to_string()),
            ] {
                response.headers_mut().insert(key, value.parse().unwrap());
            }
            Ok(response)
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_delayed_old_heartbeat_cannot_replace_the_new_process() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pool = pool(listener.local_addr().unwrap().port());
    let order = Arc::new(ProbeOrder {
        calls: AtomicUsize::new(0),
        first_entered: Notify::new(),
        release_first: Notify::new(),
        old: Uuid::new_v4(),
        new: Uuid::new_v4(),
    });
    let service = ReorderedProbes {
        inner: datafusion_distributed::Worker::default()
            .with_version(PROTOCOL_VERSION)
            .into_worker_server(),
        order: Arc::clone(&order),
    };
    let stop = CancellationToken::new();
    let shutdown = stop.clone().cancelled_owned();
    let server = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), shutdown)
            .await
            .unwrap();
    });
    let old_probe = {
        let pool = Arc::clone(&pool);
        tokio::spawn(async move { pool.probe().await })
    };
    tokio::time::timeout(Duration::from_secs(2), order.first_entered.notified())
        .await
        .unwrap();
    pool.probe().await;
    let new_instance = order.new.to_string();
    assert_eq!(
        pool.status()[0].instance_id.as_deref(),
        Some(new_instance.as_str())
    );
    order.release_first.notify_one();
    old_probe.await.unwrap();
    assert_eq!(
        pool.status()[0].instance_id.as_deref(),
        Some(new_instance.as_str())
    );
    assert_eq!(pool.ready_workers().len(), 1);
    stop.cancel();
    server.await.unwrap();
}
