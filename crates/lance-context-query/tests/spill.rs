//! Actual Lance scans, external operators and shared spill cleanup.

#[path = "spill/accounting.rs"]
mod accounting;

#[path = "spill/distributed.rs"]
mod distributed;

#[path = "spill/nested_loop.rs"]
mod nested_loop;

use std::sync::Arc;
use std::time::Duration;

use arrow_array::{Int64Array, RecordBatch, RecordBatchIterator, StringArray};
use arrow_schema::{DataType, Field, Schema};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnv;
use futures::{StreamExt, TryStreamExt};
use lance::Dataset;
use lance_context_query::catalog::StaticDirectory;
use lance_context_query::engine::{
    EngineConfig, PreparedQuery, QueryEngine, QueryRequest, SpillCompression,
};
use lance_context_query::error::{ErrorCode, QueryError};
use lance_context_query::resources::{runtime_env, QueryMemoryPool, ResourceConfig};
use lance_context_query::service::{
    ExecutionMode, QueryRuntime, QueryService, QueryState, ResultFormat, ServiceConfig,
    SubmitRequest,
};
use lance_context_query::source::{DatasetOpenerConfig, LanceDatasetOpener};
use tempfile::TempDir;

const MIB: usize = 1024 * 1024;
const GROUPS: usize = 65_536;
const ROWS: usize = GROUPS * 2;
const SORT: &str = "SELECT id FROM t ORDER BY payload, id";
const AGGREGATE: &str =
    "SELECT min(id) AS first_id, sum(v) AS total, count(*) AS n FROM t GROUP BY payload ORDER BY min(id)";
const UNORDERED_AGGREGATE: &str =
    "SELECT min(id) AS first_id, sum(v) AS total, count(*) AS n FROM t GROUP BY payload";

struct Fixture {
    root: TempDir,
    table: String,
}

impl Fixture {
    async fn new() -> Self {
        Self::with_groups(GROUPS, None).await
    }

    async fn with_groups(groups: usize, rows_per_file: Option<usize>) -> Self {
        let root = tempfile::tempdir().unwrap();
        let table = root.path().join("t.lance").to_str().unwrap().to_owned();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("payload", DataType::Utf8, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let suffix = "x".repeat(160);
        let batches = (0..groups * 2).step_by(1024).map(|start| {
            let range = start..start + 1024;
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(
                        range.clone().map(|id| id as i64),
                    )),
                    Arc::new(StringArray::from_iter_values(range.clone().map(|id| {
                        format!("{:08}-{suffix}", (id % groups) * 8191 % groups)
                    }))),
                    Arc::new(Int64Array::from_iter_values(
                        range.map(|id| (id % 17) as i64),
                    )),
                ],
            )
        });
        // The source is a real version-bound Lance dataset; no MemTable preload.
        Dataset::write(
            RecordBatchIterator::new(batches.collect::<Vec<_>>(), Arc::clone(&schema)),
            table.as_str(),
            rows_per_file.map(|max_rows_per_file| lance::dataset::WriteParams {
                max_rows_per_file,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        Self { root, table }
    }

    fn runtime(&self, quota: u64) -> Arc<RuntimeEnv> {
        runtime_env(&ResourceConfig {
            memory_limit: 32 * MIB,
            spill_limit: quota,
            spill_dirs: vec![self.root.path().join("spill")],
        })
        .unwrap()
    }

    fn engine(&self, runtime: Arc<RuntimeEnv>) -> QueryEngine {
        self.engine_spilling(runtime, SpillCompression::default())
    }

    fn engine_spilling(
        &self,
        runtime: Arc<RuntimeEnv>,
        spill_compression: SpillCompression,
    ) -> QueryEngine {
        QueryEngine::new(
            EngineConfig {
                target_partitions: 1,
                batch_size: 1024,
                query_memory_limit: Some(16 * MIB),
                spill_compression,
                ..Default::default()
            },
            Arc::new(StaticDirectory::new().with_table("generic", "t", &self.table)),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            runtime,
        )
    }
}

fn request(sql: &str) -> QueryRequest {
    QueryRequest {
        sql: sql.to_owned(),
        ..Default::default()
    }
}

fn column(batches: &[RecordBatch], index: usize) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(index)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect()
}

fn spilled_bytes(prepared: &PreparedQuery, operator: &str) -> usize {
    let mut bytes = 0;
    prepared
        .physical_plan()
        .apply(|node| {
            if node.name() == operator {
                if let Some(metrics) = node.metrics() {
                    bytes += metrics.spilled_bytes().unwrap_or_default();
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
    bytes
}

async fn clean(runtime: &RuntimeEnv) {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let progress = runtime.disk_manager.spilling_progress();
            if progress.current_bytes == 0
                && progress.active_files_count == 0
                && runtime.memory_pool.reserved() == 0
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("finished query retained spill or operator memory");
    for path in runtime.disk_manager.temp_dir_paths() {
        assert_eq!(std::fs::read_dir(path).unwrap().count(), 0);
    }
}

async fn healthy_control(engine: &QueryEngine) {
    let control = engine
        .prepare(&request("SELECT count(*) FROM t"))
        .await
        .unwrap();
    let batches: Vec<_> = control.execute().unwrap().try_collect().await.unwrap();
    assert_eq!(column(&batches, 0), vec![ROWS as i64]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn external_sort_preserves_all_rows_and_releases_spill() {
    let fixture = Fixture::new().await;
    let runtime = fixture.runtime(256 * MIB as u64);
    let engine = fixture.engine(Arc::clone(&runtime));
    let prepared = engine.prepare(&request(SORT)).await.unwrap();
    let batches: Vec<_> = prepared.execute().unwrap().try_collect().await.unwrap();
    let mut expected: Vec<_> = (0..ROWS as i64).collect();
    expected.sort_unstable_by_key(|id| ((*id as usize % GROUPS) * 8191 % GROUPS, *id));
    assert_eq!(column(&batches, 0), expected);
    assert!(spilled_bytes(&prepared, "SortExec") > 0);
    assert!(prepared.memory().peak() <= 16 * MIB);
    clean(&runtime).await;
}

/// Compressed spill files hold the same rows in fewer bytes on disk, which
/// is what the operators' `spilled_bytes` count.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compressed_spills_keep_every_row_in_fewer_bytes() {
    let fixture = Fixture::new().await;
    let mut expected: Vec<_> = (0..ROWS as i64).collect();
    expected.sort_unstable_by_key(|id| ((*id as usize % GROUPS) * 8191 % GROUPS, *id));
    let mut written = Vec::new();
    for compression in [
        SpillCompression::Uncompressed,
        SpillCompression::Lz4Frame,
        SpillCompression::Zstd,
    ] {
        let runtime = fixture.runtime(256 * MIB as u64);
        let engine = fixture.engine_spilling(Arc::clone(&runtime), compression);
        let prepared = engine.prepare(&request(SORT)).await.unwrap();
        let batches: Vec<_> = prepared.execute().unwrap().try_collect().await.unwrap();
        assert_eq!(column(&batches, 0), expected, "{compression:?}");
        written.push(spilled_bytes(&prepared, "SortExec"));
        clean(&runtime).await;
    }
    assert!(written[0] > 0, "{written:?}");
    assert!(
        written[1] < written[0] && written[2] < written[0],
        "{written:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn external_aggregate_preserves_groups_and_releases_spill() {
    let fixture = Fixture::new().await;
    let runtime = fixture.runtime(256 * MIB as u64);
    let engine = fixture.engine(Arc::clone(&runtime));
    let prepared = engine.prepare(&request(AGGREGATE)).await.unwrap();
    let batches: Vec<_> = prepared.execute().unwrap().try_collect().await.unwrap();
    assert_eq!(column(&batches, 0), (0..GROUPS as i64).collect::<Vec<_>>());
    assert_eq!(
        column(&batches, 1),
        (0..GROUPS)
            .map(|id| ((id % 17) + ((id + GROUPS) % 17)) as i64)
            .collect::<Vec<_>>()
    );
    assert_eq!(column(&batches, 2), vec![2; GROUPS]);
    assert!(spilled_bytes(&prepared, "AggregateExec") > 0);
    assert!(prepared.memory().peak() <= 16 * MIB);
    clean(&runtime).await;
}

/// Another query holds the node's pool past seven eighths. The aggregation,
/// which spills by releasing its state and then reserving memory to sort
/// that state, is not held to the node's last eighth while its query holds
/// less than that eighth.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn external_aggregate_spills_beside_a_query_holding_most_of_the_node() {
    let fixture = Fixture::new().await;
    let runtime = fixture.runtime(256 * MIB as u64);
    let other: Arc<dyn MemoryPool> = Arc::new(QueryMemoryPool::for_runtime(&runtime, None));
    let sort = MemoryConsumer::new("ExternalSorter[0]")
        .with_can_spill(true)
        .register(&other);
    sort.try_grow(29 * MIB).unwrap();
    let engine = fixture.engine(Arc::clone(&runtime));
    // Without ORDER BY: a sort's merge reservation, which cannot spill,
    // would not fit beside the other query.
    let prepared = engine.prepare(&request(UNORDERED_AGGREGATE)).await.unwrap();
    let batches: Vec<_> = prepared.execute().unwrap().try_collect().await.unwrap();
    let mut rows: Vec<_> = column(&batches, 0)
        .into_iter()
        .zip(column(&batches, 1))
        .zip(column(&batches, 2))
        .map(|((first_id, total), n)| (first_id, total, n))
        .collect();
    rows.sort_unstable();
    assert_eq!(
        rows,
        (0..GROUPS)
            .map(|id| (id as i64, ((id % 17) + ((id + GROUPS) % 17)) as i64, 2))
            .collect::<Vec<_>>()
    );
    assert!(spilled_bytes(&prepared, "AggregateExec") > 0);
    drop(sort);
    clean(&runtime).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sort_quota_failure_releases_accounting_and_allows_next_query() {
    let fixture = Fixture::new().await;
    let runtime = fixture.runtime(1);
    let engine = fixture.engine(Arc::clone(&runtime));
    let prepared = engine.prepare(&request(SORT)).await.unwrap();
    let result: Result<Vec<RecordBatch>, _> = prepared.execute().unwrap().try_collect().await;
    let error = QueryError::from_datafusion(&result.unwrap_err());
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert!(error.message.contains("max_temp_directory_size"), "{error}");
    clean(&runtime).await;
    healthy_control(&engine).await;
    clean(&runtime).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn disabled_spill_fails_explicitly_and_releases_memory() {
    let fixture = Fixture::new().await;
    let runtime = fixture.runtime(0);
    let engine = fixture.engine(Arc::clone(&runtime));
    let prepared = engine.prepare(&request(SORT)).await.unwrap();
    let result: Result<Vec<RecordBatch>, _> = prepared.execute().unwrap().try_collect().await;
    let error = QueryError::from_datafusion(&result.unwrap_err());
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    clean(&runtime).await;
    healthy_control(&engine).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_a_partial_external_sort_reclaims_resources_with_plan_alive() {
    let fixture = Fixture::new().await;
    let runtime = fixture.runtime(256 * MIB as u64);
    let engine = fixture.engine(Arc::clone(&runtime));
    let prepared = engine.prepare(&request(SORT)).await.unwrap();
    let mut stream = prepared.execute().unwrap();
    assert!(stream.next().await.unwrap().unwrap().num_rows() > 0);
    assert!(spilled_bytes(&prepared, "SortExec") > 0);
    // Spill readers may finish and delete their files before result delivery
    // finishes. The live merge still holds memory; cancel it with the plan
    // retained. The service test separately cancels while spill files are live.
    assert!(runtime.memory_pool.reserved() > 0);
    drop(stream);
    clean(&runtime).await;
    healthy_control(&engine).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn service_cancellation_reclaims_an_active_spilling_sort() {
    let fixture = Fixture::new().await;
    let runtime = fixture.runtime(256 * MIB as u64);
    let mut config = ServiceConfig::new("spill-cancel");
    config.result_buffer_batches = 1;
    let service = QueryService::new(
        fixture.engine(Arc::clone(&runtime)),
        QueryRuntime::dedicated("spill-cancel", 2).unwrap(),
        config,
    )
    .unwrap();
    let submitted = service
        .submit(SubmitRequest {
            query: request(SORT),
            execution: ExecutionMode::Single,
            format: ResultFormat::Ndjson,
            ..Default::default()
        })
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(30), async {
        while runtime.disk_manager.used_disk_space() == 0 {
            let info = service.status(&submitted.query_id).unwrap();
            assert!(!info.state.is_terminal(), "{info:?}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the service query never spilled");
    assert_eq!(
        service.cancel(&submitted.query_id).unwrap().state,
        QueryState::Cancelled
    );
    clean(&runtime).await;
    healthy_control(&fixture.engine(Arc::clone(&runtime))).await;
    service.shutdown();
}
