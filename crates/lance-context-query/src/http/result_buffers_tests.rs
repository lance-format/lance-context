//! Public result bodies must enforce the same per-query memory allowance as
//! execution, and retain charges while HTTP consumers still own the bytes.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use futures::StreamExt;
use serde_json::Value;

use super::*;
use crate::catalog::StaticDirectory;
use crate::engine::{EngineConfig, QueryEngine};
use crate::service::{DeliveryState, QueryRuntime, QueryState, ServiceConfig};
use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};

fn fixture(query_limit: usize) -> (QueryService, Arc<dyn MemoryPool>) {
    fixture_with(query_limit, |_| {})
}

fn fixture_with(
    query_limit: usize,
    configure: impl FnOnce(&mut ServiceConfig),
) -> (QueryService, Arc<dyn MemoryPool>) {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    fixture_with_pool(query_limit, pool, configure)
}

fn fixture_with_pool(
    query_limit: usize,
    pool: Arc<dyn MemoryPool>,
    configure: impl FnOnce(&mut ServiceConfig),
) -> (QueryService, Arc<dyn MemoryPool>) {
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::clone(&pool))
        .build_arc()
        .unwrap();
    let engine = QueryEngine::new(
        EngineConfig {
            target_partitions: 1,
            batch_size: 128,
            query_memory_limit: Some(query_limit),
            ..Default::default()
        },
        Arc::new(StaticDirectory::new().with_kind("generic")),
        Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
        runtime,
    );
    let mut config = ServiceConfig::new("result-memory");
    config.ndjson_rows_per_record = 1;
    config.memory_admission = false;
    configure(&mut config);
    let service = QueryService::new(
        engine,
        QueryRuntime::dedicated("result-memory-test", 2).unwrap(),
        config,
    )
    .unwrap();
    (service, pool)
}

async fn submit(service: &QueryService, sql: &str) -> String {
    service
        .submit(SubmitRequest {
            query: QueryRequest {
                sql: sql.to_string(),
                ..Default::default()
            },
            ..Default::default()
        })
        .await
        .unwrap()
        .query_id
}

async fn released(pool: &Arc<dyn MemoryPool>) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while pool.reserved() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("result memory must be released");
}

#[tokio::test]
async fn expired_deadline_refuses_a_ready_body_channel() {
    let (tx, mut rx) = mpsc::channel(1);
    let cancel = tokio_util::sync::CancellationToken::new();
    let result = send(
        &tx,
        Bytes::from_static(b"late row"),
        tokio::time::Instant::now() - Duration::from_secs(1),
        &cancel,
    )
    .await;
    assert!(
        matches!(result, Err(Stop::Deadline)),
        "an expired deadline must prevent publishing another row"
    );
    assert!(rx.try_recv().is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn json_encoding_obeys_the_query_memory_limit() {
    let (service, pool) = fixture(64 * 1024);
    let id = submit(&service, "SELECT repeat('x', 262144) AS value").await;
    let outcome = json_results(service.clone(), id.clone(), None, None).await;
    let error = match outcome {
        Ok(_) => panic!("256 KiB encoded value bypassed a 64 KiB query memory limit"),
        Err(error) => error.0,
    };
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert_eq!(service.status(&id).unwrap().results, DeliveryState::Pending);
    assert_eq!(service.status(&id).unwrap().stats.rows_delivered, 0);
    service.cancel(&id).unwrap();
    released(&pool).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn json_encoding_obeys_the_shared_node_memory_limit() {
    use datafusion::execution::memory_pool::MemoryConsumer;
    let (service, pool) = fixture(1024 * 1024);
    let other = MemoryConsumer::new("other-query").register(&pool);
    other.try_grow(1024 * 1024 - 16 * 1024).unwrap();
    let id = submit(&service, "SELECT repeat('x', 32768) AS value").await;
    let error = json_results(service.clone(), id.clone(), None, None)
        .await
        .err()
        .unwrap()
        .0;
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert_eq!(pool.reserved(), other.size());
    assert_eq!(service.status(&id).unwrap().results, DeliveryState::Pending);
    service.cancel(&id).unwrap();
    drop(other);
    released(&pool).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ndjson_memory_exhaustion_has_an_error_terminal() {
    let (service, pool) = fixture(64 * 1024);
    let id = submit(&service, "SELECT repeat('x', 262144) AS value").await;
    let response =
        ndjson_results(&service, &id, None).unwrap_or_else(|error| panic!("{}", error.0));
    let mut body = response.into_body().into_data_stream();
    let mut records = Vec::new();
    while let Some(bytes) = body.next().await {
        records.push(serde_json::from_slice::<Value>(&bytes.unwrap()).unwrap());
    }
    assert_eq!(records.first().unwrap()["type"], "schema");
    assert!(
        records.iter().all(|record| record["type"] != "complete"),
        "memory exhaustion must terminate with an error, never complete"
    );
    let last = records.last().unwrap();
    assert_eq!(last["type"], "error");
    assert_eq!(last["error"]["code"], "resources_exhausted");
    assert_eq!(last["row_count"], 0);
    let status = service.status(&id).unwrap();
    assert_eq!(status.state, QueryState::Failed);
    assert_eq!(status.error.unwrap().code, ErrorCode::ResourcesExhausted);
    drop(body);
    released(&pool).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn json_body_slices_retain_their_memory_charge() {
    let (service, pool) = fixture(1024 * 1024);
    let id = submit(&service, "SELECT repeat('x', 32768) AS value").await;
    let response = json_results(service.clone(), id.clone(), None, None)
        .await
        .unwrap_or_else(|error| panic!("{}", error.0));
    assert!(
        pool.reserved() >= 32768,
        "live JSON bytes must remain charged"
    );
    let mut body = response.into_body().into_data_stream();
    let mut chunks = Vec::new();
    while let Some(chunk) = body.next().await {
        chunks.push(chunk.unwrap());
    }
    let encoded = chunks
        .iter()
        .flat_map(|chunk| chunk.iter().copied())
        .collect::<Vec<_>>();
    let value: Value = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(value["rows"][0][0].as_str().unwrap(), "x".repeat(32768));
    assert_eq!(value["results"], "delivered");
    let held = chunks
        .iter()
        .find(|chunk| chunk.len() > 32768)
        .unwrap()
        .slice(1..2);
    drop(chunks);
    drop(body);
    service.run_maintenance();
    assert_eq!(service.open_queries(), 0);
    assert!(
        pool.reserved() >= 32768,
        "a surviving slice keeps the backing charged"
    );
    drop(held);
    released(&pool).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ndjson_body_retains_admission_through_disconnect() {
    let (service, pool) = fixture(1024 * 1024);
    let id = submit(
        &service,
        "SELECT value, repeat('x', 32768) AS text FROM generate_series(1, 128)",
    )
    .await;
    let response =
        ndjson_results(&service, &id, None).unwrap_or_else(|error| panic!("{}", error.0));
    let mut body = response.into_body().into_data_stream();
    let schema = body.next().await.unwrap().unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&schema).unwrap()["type"],
        "schema"
    );
    let rows = body.next().await.unwrap().unwrap();
    let record: Value = serde_json::from_slice(&rows).unwrap();
    assert_eq!(record["type"], "rows");
    assert_eq!(record["rows"][0][0], "1");
    assert_eq!(record["rows"][0][1].as_str().unwrap(), "x".repeat(32768));
    assert!(
        pool.reserved() >= rows.len(),
        "outstanding body data must be charged"
    );
    let held = rows.slice(0..1);
    drop(rows);
    drop(body);
    tokio::time::timeout(Duration::from_secs(5), async {
        while service.status(&id).unwrap().state != QueryState::Cancelled {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(
        pool.reserved() >= 32768,
        "disconnect cannot release live backing"
    );
    drop(held);
    released(&pool).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn json_byte_limit_includes_array_delimiters_and_preserves_retry() {
    for (sql, expected) in [
        ("SELECT 'x' AS v", serde_json::json!([["x"]])),
        ("SELECT 'x' AS v WHERE false", serde_json::json!([])),
    ] {
        let length = serde_json::to_vec(&expected).unwrap().len();
        let (service, pool) = fixture_with(64 * 1024, |config| config.json_max_bytes = length);
        let id = submit(&service, sql).await;
        let response = json_results(service.clone(), id, None, None)
            .await
            .unwrap_or_else(|error| panic!("{}", error.0));
        let content_length: usize = response.headers()[header::CONTENT_LENGTH]
            .to_str()
            .unwrap()
            .parse()
            .unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(bytes.len(), content_length);
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["rows"],
            expected
        );
        drop(bytes);
        released(&pool).await;

        let (service, pool) = fixture_with(64 * 1024, |config| config.json_max_bytes = length - 1);
        let id = submit(&service, sql).await;
        let error = json_results(service.clone(), id.clone(), None, None)
            .await
            .err()
            .unwrap()
            .0;
        assert_eq!(error.code, ErrorCode::ResultTooLarge);
        assert_eq!(service.status(&id).unwrap().results, DeliveryState::Pending);
        let response =
            ndjson_results(&service, &id, None).unwrap_or_else(|error| panic!("{}", error.0));
        let mut body = response.into_body().into_data_stream();
        let mut rows = Vec::new();
        let mut complete = false;
        while let Some(bytes) = body.next().await {
            let record: Value = serde_json::from_slice(&bytes.unwrap()).unwrap();
            match record["type"].as_str().unwrap() {
                "schema" => {}
                "rows" => rows.extend(record["rows"].as_array().unwrap().iter().cloned()),
                "complete" => {
                    assert_eq!(record["row_count"], rows.len());
                    complete = true;
                }
                _ => panic!("unexpected terminal: {record}"),
            }
        }
        assert!(complete);
        assert_eq!(Value::Array(rows), expected);
        released(&pool).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn json_caps_escaped_and_binary_rows_before_large_buffer_growth() {
    for sql in [
        "SELECT repeat(chr(1), 262144) AS v",
        "SELECT decode(repeat('00', 262144), 'hex') AS v",
    ] {
        let (service, pool) = fixture_with(64 * 1024, |config| config.json_max_bytes = 128);
        let id = submit(&service, sql).await;
        let error = json_results(service.clone(), id.clone(), None, None)
            .await
            .err()
            .unwrap()
            .0;
        assert_eq!(error.code, ErrorCode::ResultTooLarge, "{sql}: {error}");
        assert!(service.status(&id).unwrap().stats.peak_memory_bytes <= 128);
        assert_eq!(service.status(&id).unwrap().results, DeliveryState::Pending);
        assert_eq!(pool.reserved(), 0);
        service.cancel(&id).unwrap();
        released(&pool).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ndjson_many_rows_progress_in_a_small_pool() {
    let (service, pool) = fixture_with(16 * 1024, |config| config.ndjson_rows_per_record = 4096);
    let id = submit(
        &service,
        "SELECT value, repeat('x', 173) AS text FROM generate_series(1, 2000)",
    )
    .await;
    let response =
        ndjson_results(&service, &id, None).unwrap_or_else(|error| panic!("{}", error.0));
    let mut body = response.into_body().into_data_stream();
    let mut next = 1u64;
    let mut completed = false;
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(bytes) = body.next().await {
            let bytes = bytes.unwrap();
            let record: Value = serde_json::from_slice(&bytes).unwrap();
            match record["type"].as_str().unwrap() {
                "schema" => {}
                "rows" => {
                    for row in record["rows"].as_array().unwrap() {
                        assert_eq!(row[0].as_str().unwrap(), next.to_string());
                        assert_eq!(row[1].as_str().unwrap(), "x".repeat(173));
                        next += 1;
                    }
                }
                "complete" => {
                    assert_eq!(record["row_count"], 2000);
                    completed = true;
                }
                _ => panic!("unexpected terminal: {record}"),
            }
            assert!(pool.reserved() <= 16 * 1024);
            drop(bytes);
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("small-pool stream must make progress");
    assert!(completed);
    assert_eq!(next, 2001);
    released(&pool).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ndjson_large_rows_wait_for_live_body_backing_then_progress() {
    let (service, pool) = fixture_with(512 * 1024, |config| config.ndjson_rows_per_record = 4096);
    let id = submit(
        &service,
        "SELECT value, repeat('x', 262144) AS text FROM generate_series(1, 3)",
    )
    .await;
    let response =
        ndjson_results(&service, &id, None).unwrap_or_else(|error| panic!("{}", error.0));
    let mut body = response.into_body().into_data_stream();
    let schema = body.next().await.unwrap().unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&schema).unwrap()["type"],
        "schema"
    );
    for index in 1..=3 {
        let rows = tokio::time::timeout(Duration::from_secs(5), body.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let record: Value = serde_json::from_slice(&rows).unwrap();
        assert_eq!(record["type"], "rows", "{record}");
        assert_eq!(record["rows"].as_array().unwrap().len(), 1);
        assert_eq!(record["rows"][0][0], index.to_string());
        assert_eq!(record["rows"][0][1].as_str().unwrap(), "x".repeat(262144));
        let held = rows.slice(0..1);
        drop(rows);
        if index < 3 {
            assert!(
                tokio::time::timeout(Duration::from_millis(30), body.next())
                    .await
                    .is_err(),
                "next large record must wait for the surviving slice's backing"
            );
        }
        assert!(pool.reserved() >= 262144);
        assert!(pool.reserved() <= 512 * 1024);
        drop(held);
    }
    let complete = body.next().await.unwrap().unwrap();
    let complete: Value = serde_json::from_slice(&complete).unwrap();
    assert_eq!(complete["type"], "complete");
    assert_eq!(complete["row_count"], 3);
    assert!(body.next().await.is_none());
    released(&pool).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ndjson_last_body_release_during_refusal_keeps_progress() {
    let node = Arc::new(ReleaseOnRefusal {
        pool: GreedyMemoryPool::new(80 * 1024),
        held: Mutex::new(None),
        ready: Condvar::new(),
        released: AtomicBool::new(false),
    });
    let (service, pool) = fixture_with_pool(1024 * 1024, node.clone(), |_| {});
    // The string write ends at an exact power of two, so this refusal has no
    // smaller capacity retry inside the writer. Closing delimiters bring the
    // first record to 64 KiB, leaving too little room for the second.
    let length = 32768 - br#"{"type":"rows","rows":[[""#.len();
    let id = submit(
        &service,
        &format!("SELECT repeat('x', {length}) FROM generate_series(1, 2)"),
    )
    .await;
    let response =
        ndjson_results(&service, &id, None).unwrap_or_else(|error| panic!("{}", error.0));
    let mut body = response.into_body().into_data_stream();
    let schema = body.next().await.unwrap().unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&schema).unwrap()["type"],
        "schema"
    );
    let first = body.next().await.unwrap().unwrap();
    let record: Value = serde_json::from_slice(&first).unwrap();
    assert_eq!(record["type"], "rows");
    assert_eq!(record["rows"], serde_json::json!([["x".repeat(length)]]));
    let held = first.slice(0..1);
    drop(first);
    *node.held.lock().unwrap() = Some(held);
    node.ready.notify_one();

    tokio::time::timeout(Duration::from_secs(5), async {
        let second = body.next().await.unwrap().unwrap();
        let record: Value = serde_json::from_slice(&second).unwrap();
        assert_eq!(
            record["type"], "rows",
            "last body release during refusal must permit progress: {record}"
        );
        assert_eq!(record["rows"], serde_json::json!([["x".repeat(length)]]));
        drop(second);
        let complete = body.next().await.unwrap().unwrap();
        let complete: Value = serde_json::from_slice(&complete).unwrap();
        assert_eq!(complete["type"], "complete");
        assert_eq!(complete["row_count"], 2);
        assert!(body.next().await.is_none());
    })
    .await
    .expect("release racing refusal must not hang the result stream");
    assert!(node.released.load(Ordering::Acquire));
    released(&pool).await;
}

/// Deterministically release the client's last body reference after the node
/// refuses growth but before that refusal reaches the producer. This models
/// a concurrent consumer without adding a production-only synchronization hook.
#[derive(Debug)]
struct ReleaseOnRefusal {
    pool: GreedyMemoryPool,
    held: Mutex<Option<Bytes>>,
    ready: Condvar,
    released: AtomicBool,
}

impl std::fmt::Display for ReleaseOnRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "release-on-refusal: {}", self.pool)
    }
}

impl MemoryPool for ReleaseOnRefusal {
    fn name(&self) -> &str {
        "release-on-refusal"
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.pool.grow(reservation, additional);
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.pool.shrink(reservation, shrink);
    }

    fn try_grow(
        &self,
        reservation: &MemoryReservation,
        additional: usize,
    ) -> datafusion::common::Result<()> {
        let result = self.pool.try_grow(reservation, additional);
        if result.is_err() && !self.released.swap(true, Ordering::AcqRel) {
            let (mut held, _) = self
                .ready
                .wait_timeout_while(self.held.lock().unwrap(), Duration::from_secs(5), |held| {
                    held.is_none()
                })
                .unwrap();
            drop(
                held.take()
                    .expect("client must receive the first row before refusal"),
            );
        }
        result
    }

    fn reserved(&self) -> usize {
        self.pool.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        self.pool.memory_limit()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_releases_a_producer_blocked_on_a_full_body_channel() {
    let (service, pool) = fixture(1024 * 1024);
    let id = submit(
        &service,
        "SELECT value, repeat('x', 32768) AS text FROM generate_series(1, 128)",
    )
    .await;
    let stream = service.result_stream(&id).unwrap();
    let (tx, mut rx) = mpsc::channel(1);
    let producer = service.runtime().spawn(write_ndjson(stream, tx, 1));
    let schema = rx.recv().await.unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&schema).unwrap()["type"],
        "schema"
    );
    let rows = rx.recv().await.unwrap();
    let held = rows.slice(0..1);
    drop(rows);
    tokio::time::timeout(Duration::from_secs(5), async {
        while rx.is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    service.cancel(&id).unwrap();
    tokio::time::timeout(FINAL_RECORD_GRACE + Duration::from_secs(1), producer)
        .await
        .expect("cancel must stop a producer even when its client stops reading")
        .unwrap();
    drop(rx);
    assert_eq!(service.status(&id).unwrap().state, QueryState::Cancelled);
    assert!(pool.reserved() >= 32768);
    drop(held);
    released(&pool).await;
}
