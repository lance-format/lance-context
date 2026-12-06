use super::*;

use datafusion::arrow::compute::concat_batches;

const CHUNK_BYTES: usize = 4096;

fn compression_headers(compression: &'static str) -> http::HeaderMap {
    let mut headers = http::HeaderMap::new();
    headers.insert(
        "x-datafusion-distributed-config-distributed.compression",
        compression.parse().unwrap(),
    );
    headers
}

async fn stop_after_tasks(server: Server) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while server.worker.running_tasks() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("a Flight message retained a task slot");
    server.stop().await;
}

async fn chunks_preserve_rows(compression: &'static str) {
    let context = SessionContext::new();
    let sql = format!(
        "SELECT value::BIGINT AS value FROM (VALUES {}) AS t(value)",
        (0..4096)
            .map(|value| format!("({value})"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let plan = context
        .sql(&sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let reference = plan
        .execute(0, context.task_ctx())
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(reference.len(), 1, "fixture must produce one large batch");
    assert!(reference[0].get_array_memory_size() > CHUNK_BYTES * 2);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pool = pool(listener.local_addr().unwrap().port());
    let server = Server::start_with_config(
        listener,
        &pool,
        WorkerConfig {
            max_message_bytes: CHUNK_BYTES,
            ..Default::default()
        },
    );
    pool.probe().await;
    let url = pool.ready_workers().remove(0);
    let mut client = pool
        .channels()
        .get_worker_client_for_url(&url)
        .await
        .unwrap();
    let task = register_plan_with_headers(
        client.as_mut(),
        &url,
        plan,
        compression_headers(compression),
    )
    .await
    .unwrap();
    let result = tokio::time::timeout(
        Duration::from_secs(5),
        network_memory::task_batches(client.as_mut(), task.key),
    )
    .await;
    drop(task);
    drop(client);
    stop_after_tasks(server).await;

    let batches = result
        .expect("chunked Flight output did not finish")
        .expect("a splittable batch exceeded the worker message cap");
    assert!(batches.len() > 1, "configured chunk target was ignored");
    assert_eq!(
        concat_batches(&reference[0].schema(), &batches).unwrap(),
        reference[0],
        "chunking must preserve every row and its order with {compression}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn uncompressed_flight_chunks_preserve_all_rows() {
    chunks_preserve_rows("none").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lz4_flight_chunks_preserve_all_rows() {
    chunks_preserve_rows("lz4").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn zstd_flight_chunks_preserve_all_rows() {
    chunks_preserve_rows("zstd").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn indivisible_flight_value_fails_explicitly_and_worker_recovers() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pool = pool(listener.local_addr().unwrap().port());
    let server = Server::start_with_config(
        listener,
        &pool,
        WorkerConfig {
            max_message_bytes: CHUNK_BYTES,
            ..Default::default()
        },
    );
    pool.probe().await;
    let url = pool.ready_workers().remove(0);
    let mut client = pool
        .channels()
        .get_worker_client_for_url(&url)
        .await
        .unwrap();
    let plan = SessionContext::new()
        .sql("SELECT repeat('x', 65536) AS value")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let task = register_plan_with_headers(client.as_mut(), &url, plan, compression_headers("none"))
        .await
        .unwrap();
    let result = tokio::time::timeout(
        Duration::from_secs(5),
        network_memory::task_batches(client.as_mut(), task.key),
    )
    .await;
    drop(task);
    let recovery = tokio::time::timeout(Duration::from_secs(5), async {
        let task = register(client.as_mut(), &url).await?;
        execute(client.as_mut(), task.key).await
    })
    .await;
    drop(client);
    stop_after_tasks(server).await;
    let error = result
        .expect("oversized Flight value did not terminate")
        .expect_err("an indivisible oversized value was reported as successful");
    assert!(lance_context_query::error::find_error::<tonic::Status>(&error).is_some());
    assert_eq!(recovery.unwrap().unwrap(), vec![7]);
}
