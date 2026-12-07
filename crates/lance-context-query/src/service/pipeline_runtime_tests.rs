//! Control traffic must progress even during a long query-operator poll.

use super::*;

use crate::catalog::StaticDirectory;
use crate::engine::{EngineConfig, QueryEngine};
use crate::pool::{PoolConfig, PoolMember, PROTOCOL_VERSION};
use crate::service::{PoolSetup, QueryRuntime, QueryService, ServiceConfig};
use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};
use crate::worker::WorkerConfig;
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion_distributed::ChannelResolver;
use tonic::codegen::http;

async fn start(worker: WorkerConfig) -> QueryService {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let member = PoolMember::parse(&format!(
        "busy=http://127.0.0.1:1,http://{}",
        listener.local_addr().unwrap()
    ))
    .unwrap();
    let mut config = PoolConfig::new(vec![member]);
    config.probe_interval = Duration::from_millis(50);
    config.probe_timeout = Duration::from_millis(200);
    let pool = NodePool::new("busy", PROTOCOL_VERSION, config).unwrap();
    let engine = QueryEngine::new(
        EngineConfig::default(),
        Arc::new(StaticDirectory::new()),
        Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
        Arc::new(RuntimeEnv::default()),
    );
    let service = QueryService::with_pool(
        engine,
        QueryRuntime::dedicated("busy-query-regression", 1).unwrap(),
        ServiceConfig::new("busy"),
        PoolSetup {
            pool: Arc::clone(&pool),
            worker,
            streaming: Default::default(),
            scales: None,
            listener,
        },
    )
    .unwrap();
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            pool.probe().await;
            if pool.ready_workers().len() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    service
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn heartbeats_and_pipeline_leases_progress_during_a_busy_query_poll() {
    let service = start(WorkerConfig {
        max_tasks: 2,
        reservation_lease: Duration::from_millis(300),
        ..Default::default()
    })
    .await;
    let pool = Arc::clone(service.pool().unwrap());

    // Acquire on the query runtime, as a streaming query does. Unclaimed
    // slots require active renewal even when query execution cannot poll.
    let admission = PipelineAdmission {
        pool: Arc::clone(&pool),
        owner: pool.ready_workers()[0].clone(),
        query_id: "busy-query".to_string(),
        demands: vec![2],
        routes: Arc::default(),
        next_worker: Arc::default(),
        started: AtomicBool::new(false),
    };
    let lease = service
        .runtime()
        .spawn(async move { admission.acquire().await })
        .await
        .unwrap()
        .unwrap();

    // A gate represents a CPU-heavy operator's non-yielding poll without
    // consuming CPU or depending on benchmark data. Its fallback timeout
    // also bounds cleanup if the test itself fails unexpectedly.
    let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let blocked_gate = Arc::clone(&gate);
    let (started, waiting) = tokio::sync::oneshot::channel();
    let busy = service.runtime().spawn(async move {
        let _ = started.send(());
        let (lock, wake) = &*blocked_gate;
        let _ = wake
            .wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(5), |done| !*done)
            .unwrap();
    });
    waiting.await.unwrap();
    tokio::time::sleep(Duration::from_millis(750)).await;
    pool.probe().await;
    let ready_while_busy = pool.ready_workers().len();
    let held_while_busy = service.worker_stats().unwrap();
    drop(lease);
    let released_while_busy = tokio::time::timeout(Duration::from_secs(1), async {
        while service.worker_stats().unwrap().reservations != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;

    // Always release and join the blocking poll before asserting outcomes.
    *gate.0.lock().unwrap() = true;
    gate.1.notify_one();
    busy.await.unwrap();
    assert_eq!(
        ready_while_busy, 1,
        "worker heartbeats stalled behind query work"
    );
    assert_eq!(
        held_while_busy.reservations, 1,
        "a live pipeline lost its lease"
    );
    assert_eq!(held_while_busy.reserved_tasks, 2);
    assert_eq!(held_while_busy.running_tasks, 0);
    assert!(
        released_while_busy.is_ok(),
        "pipeline release stalled behind query work"
    );
    assert_eq!(service.worker_stats().unwrap().reserved_tasks, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn control_rpcs_progress_when_a_data_connection_is_full() {
    let service = start(WorkerConfig {
        max_tasks: 2,
        max_concurrent_streams: 1,
        ..Default::default()
    })
    .await;
    let pool = service.pool().unwrap();
    let channels = pool.channels();
    let url = pool.ready_workers()[0].clone();
    let mut client = channels.get_worker_client_for_url(&url).await.unwrap();
    // Keep an ordinary task registration open while its plan is still being
    // sent. This fills the data connection's single configured stream slot.
    let data = tokio::spawn(async move {
        let mut output = client
            .coordinator_channel(http::HeaderMap::new(), Box::pin(futures::stream::pending()))
            .await
            .unwrap();
        let _ = output.next().await;
    });
    tokio::time::timeout(Duration::from_secs(2), async {
        while service.worker_stats().unwrap().running_tasks != 1 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();

    pool.probe().await;
    let ready_while_full = pool.ready_workers().len();
    let control = tokio::time::timeout(Duration::from_secs(1), async {
        let granted = channels
            .reservation(
                &url,
                ReservationRequest {
                    operation: Operation::Reserve as i32,
                    request_id: Uuid::new_v4().to_string(),
                    query_id: "control-progress".to_string(),
                    slots: 1,
                    ..Default::default()
                },
            )
            .await?;
        for operation in [Operation::Renew, Operation::Release] {
            channels
                .reservation(
                    &url,
                    ReservationRequest {
                        operation: operation as i32,
                        query_id: "control-progress".to_string(),
                        token: granted.token.clone(),
                        ..Default::default()
                    },
                )
                .await?;
        }
        Ok::<(), QueryError>(())
    })
    .await;
    data.abort();
    let _ = data.await;
    tokio::time::timeout(Duration::from_secs(2), async {
        while service.worker_stats().unwrap().running_tasks != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        ready_while_full, 1,
        "heartbeat waited behind the data stream"
    );
    assert!(
        matches!(control, Ok(Ok(()))),
        "control RPCs stalled: {control:?}"
    );
    assert_eq!(service.worker_stats().unwrap().reserved_tasks, 0);
}
