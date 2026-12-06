use super::*;

use arrow_array::StringArray;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use lance_context_query::error::{ErrorCode, QueryError};
use lance_context_query::resources::QueryMemoryPool;

const LIMIT: usize = 64 * 1024;
const VALUE_BYTES: usize = 256 * 1024;

async fn sender_budget(node_limit: usize, query_limit: usize) {
    let node = Arc::new(QueryMemoryPool::new(
        Arc::new(GreedyMemoryPool::new(node_limit)),
        None,
    ));
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(node.clone())
        .build_arc()
        .unwrap();
    let engine = QueryEngine::new(
        EngineConfig {
            query_memory_limit: Some(query_limit),
            ..Default::default()
        },
        Arc::new(StaticDirectory::new()),
        Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
        runtime,
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pool = pool(listener.local_addr().unwrap().port());
    let worker = NodeWorker::new(
        &engine,
        Some(pool.channels()),
        WorkerConfig {
            max_tasks: 4,
            max_message_bytes: 1024 * 1024,
            ..Default::default()
        },
    )
    .unwrap();
    let stop = CancellationToken::new();
    let server = worker.clone();
    let shutdown = stop.clone().cancelled_owned();
    let task = tokio::spawn(async move { server.serve(listener, shutdown).await.unwrap() });
    let server = Server {
        worker,
        stop,
        task: Some(task),
    };
    pool.probe().await;
    let url = pool.ready_workers().remove(0);
    let mut client = pool
        .channels()
        .get_worker_client_for_url(&url)
        .await
        .unwrap();
    let plan = SessionContext::new()
        .sql(&format!(
            "SELECT arrow_cast(repeat('x', {VALUE_BYTES}), 'Utf8') AS value"
        ))
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let mut headers = http::HeaderMap::new();
    headers.insert(
        "x-datafusion-distributed-config-distributed.compression",
        "none".parse().unwrap(),
    );
    let task = register_plan_with_headers(client.as_mut(), &url, plan, headers)
        .await
        .unwrap();
    // The receiver uses its normal allowance. Only the producing worker has
    // the constrained budget; its message cap is larger than this value.
    let result = tokio::time::timeout(
        Duration::from_secs(5),
        network_memory::task_batches(client.as_mut(), task.key),
    )
    .await
    .expect("sender admission must either fail or complete without hanging");
    if let Ok(batches) = &result {
        assert_eq!(
            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            1
        );
        let array = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(array.value(0).len(), VALUE_BYTES);
        assert!(array.value(0).bytes().all(|byte| byte == b'x'));
    }
    let error = result.as_ref().err().map(QueryError::from_datafusion);
    drop(result);
    drop(task);
    tokio::time::timeout(Duration::from_secs(5), async {
        while server.worker.running_tasks() != 0 || node.reserved() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("sender completion leaked a task or reservation");
    let recovery = tokio::time::timeout(Duration::from_secs(5), async {
        let task = register(client.as_mut(), &url).await?;
        execute(client.as_mut(), task.key).await
    })
    .await
    .expect("small task recovery hung")
    .unwrap();
    assert_eq!(recovery, vec![7]);
    drop(client);
    server.stop().await;
    let error = error.unwrap_or_else(|| {
        panic!(
            "Flight encoding bypassed the 64 KiB sender allowance; recorded peak={}",
            node.peak()
        )
    });
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert!(
        node.peak() <= LIMIT,
        "sender accounting exceeded its effective limit"
    );
    assert_eq!(node.reserved(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn flight_sender_enforces_query_memory_limit() {
    sender_budget(16 * 1024 * 1024, LIMIT).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn flight_sender_enforces_node_memory_limit() {
    sender_budget(LIMIT, 16 * 1024 * 1024).await;
}
