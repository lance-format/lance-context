use super::*;

use arrow_array::types::Int32Type;
use arrow_array::{Array, DictionaryArray, ListArray, RecordBatch, StringArray, StructArray};
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use lance_context_query::error::{ErrorCode, QueryError};
use lance_context_query::resources::QueryMemoryPool;

const VALUE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy)]
enum Shape {
    Plain,
    Dictionary,
    Nested,
}

async fn decoded_receive(compression: &'static str, refuse_decode: bool, shape: Shape) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pool = pool(listener.local_addr().unwrap().port());
    let server = Server::start(listener, &pool);
    pool.probe().await;
    let url = pool.ready_workers().remove(0);
    let mut client = pool
        .channels()
        .get_worker_client_for_url(&url)
        .await
        .unwrap();
    let value = format!("arrow_cast(repeat('x', {VALUE_BYTES}), 'Utf8')");
    let expression = match shape {
        Shape::Plain => value,
        Shape::Dictionary => format!("arrow_cast({value}, 'Dictionary(Int32, Utf8)')"),
        Shape::Nested => format!(
            "named_struct('values', make_array({value}, arrow_cast(NULL, 'Utf8')), 'number', NULL::INT)"
        ),
    };
    let plan = SessionContext::new()
        .sql(&format!("SELECT {expression} AS value"))
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let mut headers = http::HeaderMap::new();
    headers.insert(
        "x-datafusion-distributed-config-distributed.compression",
        compression.parse().unwrap(),
    );
    let task = register_plan_with_headers(client.as_mut(), &url, plan, headers)
        .await
        .unwrap();

    // The compressed message fits in the small receiver pool, while its
    // decoded value does not. The producing worker retains its normal budget.
    let limit = if refuse_decode {
        64 * 1024
    } else {
        16 * 1024 * 1024
    };
    let node: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
    let memory = Arc::new(QueryMemoryPool::new(node.clone(), None));
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(memory.clone())
        .build_arc()
        .unwrap();
    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_runtime_env(runtime)
        .with_distributed_option_extension(DistributedConfig::default())
        .build();
    let result: Result<Vec<RecordBatch>> = tokio::time::timeout(Duration::from_secs(5), async {
        let mut streams = client
            .execute_task(
                http::HeaderMap::new(),
                ExecuteTaskRequest {
                    task_key: task.key,
                    target_partition_start: 0,
                    target_partition_end: 1,
                    producer_head_spec: ProducerHeadSpec::None,
                },
                ExecutionPlanMetricsSet::new(),
                &state.task_ctx(),
            )
            .await?;
        assert_eq!(streams.len(), 1);
        streams.remove(0).try_collect().await
    })
    .await
    .expect("decoded memory admission must fail or finish without waiting");
    let error = result.as_ref().err().map(QueryError::from_datafusion);
    let rows = result
        .as_ref()
        .ok()
        .map(|batches| batches.iter().map(RecordBatch::num_rows).sum::<usize>());
    let retained = result.as_ref().ok().map_or(0, |batches| {
        batches
            .iter()
            .map(RecordBatch::get_array_memory_size)
            .sum::<usize>()
    });
    let slice = result.as_ref().ok().map(|batches| {
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 1);
        let column = batches[0].column(0);
        let strings = match shape {
            Shape::Plain => column.clone(),
            Shape::Dictionary => column
                .as_any()
                .downcast_ref::<DictionaryArray<Int32Type>>()
                .unwrap()
                .values()
                .clone(),
            Shape::Nested => {
                let structure = column.as_any().downcast_ref::<StructArray>().unwrap();
                assert!(structure.column_by_name("number").unwrap().is_null(0));
                let lists = structure
                    .column_by_name("values")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<ListArray>()
                    .unwrap();
                let strings = lists.value(0);
                assert_eq!(strings.len(), 2);
                assert!(strings.is_null(1));
                strings
            }
        };
        let values = strings.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(values.value(0).len(), VALUE_BYTES);
        assert!(values.value(0).bytes().all(|byte| byte == b'x'));
        strings.slice(0, 1)
    });
    drop(result);
    drop(state);
    drop(task);
    drop(client);
    tokio::time::timeout(Duration::from_secs(5), async {
        while server.worker.running_tasks() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("decoded receive completion retained a remote task");
    server.stop().await;
    let slice_charge = memory.reserved();
    drop(slice);
    tokio::time::timeout(Duration::from_secs(5), async {
        while memory.reserved() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("decoded receive reservations leaked after final buffer drop");
    assert_eq!(node.reserved(), 0);
    assert!(memory.peak() <= limit);
    if refuse_decode {
        assert_eq!(
            error.as_ref().map(|error| error.code),
            Some(ErrorCode::ResourcesExhausted),
            "decoded {retained} bytes through a {limit}-byte receiver pool: rows={rows:?}, peak={}, error={error:?}",
            memory.peak()
        );
    } else {
        assert!(error.is_none(), "{error:?}");
        assert_eq!(rows, Some(1));
        assert!(
            slice_charge >= VALUE_BYTES,
            "the surviving Arrow slice holds {retained} bytes but only {slice_charge} remain charged"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compressed_flight_rejects_decode_larger_than_receiver_budget() {
    decoded_receive("zstd", true, Shape::Plain).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn uncompressed_flight_retains_decoded_buffer_charge() {
    decoded_receive("none", false, Shape::Plain).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compressed_flight_retains_decoded_buffer_charge() {
    decoded_receive("zstd", false, Shape::Plain).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lz4_flight_refuses_expansion_and_preserves_surviving_slices() {
    decoded_receive("lz4", true, Shape::Plain).await;
    decoded_receive("lz4", false, Shape::Plain).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dictionary_flight_preserves_value_backing_after_stream_cleanup() {
    decoded_receive("zstd", false, Shape::Dictionary).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nested_flight_preserves_values_nulls_and_offsets() {
    decoded_receive("none", false, Shape::Nested).await;
    decoded_receive("zstd", false, Shape::Nested).await;
}
