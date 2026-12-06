use super::*;

use arrow_array::RecordBatch;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use lance_context_query::resources::QueryMemoryPool;

use datafusion::physical_expr::{expressions::Column, Partitioning};
use datafusion::physical_plan::{repartition::RepartitionExec, ExecutionPlan};
use datafusion_distributed::{DistributedCodec, NetworkShuffleExec};
use datafusion_proto::physical_plan::PhysicalExtensionCodec;
use lance_context_query::pool::PoolChannels;

#[derive(Clone)]
struct GatedResolver {
    channels: PoolChannels,
    setup_allowed: CancellationToken,
}

#[async_trait::async_trait]
impl ChannelResolver for GatedResolver {
    async fn get_worker_client_for_url(&self, url: &Url) -> Result<Box<dyn WorkerChannel>> {
        self.setup_allowed.cancelled().await;
        self.channels.get_worker_client_for_url(url).await
    }
}

#[derive(Clone, Copy)]
enum LazyConsumer {
    DropBeforeSetup,
    DropAfterBuffering,
    Keep,
}

// DFD 3 keeps RemoteStage private. Build this remote fixture through its public
// codec, preserving the encoded schema and partitioning from the real plan.
// These fields are the pinned 3.0.0 codec envelope, not a production protocol.
#[derive(Clone, PartialEq, Message)]
struct ShuffleEnvelope {
    #[prost(message, optional, tag = "1")]
    shuffle: Option<ShuffleWire>,
}

#[derive(Clone, PartialEq, Message)]
struct ShuffleWire {
    #[prost(bytes, optional, tag = "1")]
    schema: Option<Vec<u8>>,
    #[prost(bytes, optional, tag = "2")]
    partitioning: Option<Vec<u8>>,
    #[prost(message, optional, tag = "3")]
    stage: Option<StageWire>,
}

#[derive(Clone, PartialEq, Message)]
struct StageWire {
    #[prost(bytes, tag = "1")]
    query_id: Vec<u8>,
    #[prost(uint64, tag = "2")]
    number: u64,
    #[prost(message, repeated, tag = "3")]
    tasks: Vec<TaskWire>,
}

#[derive(Clone, PartialEq, Message)]
struct TaskWire {
    #[prost(string, optional, tag = "1")]
    url: Option<String>,
}

fn values(batches: &[RecordBatch]) -> Vec<i64> {
    let mut values: Vec<_> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect();
    values.sort_unstable();
    values
}

async fn lazy_shuffle_consumer(case: LazyConsumer) {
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
    let sql = format!(
        "SELECT value::BIGINT AS value FROM (VALUES {}) AS t(value)",
        (0..1024)
            .map(|i| format!("({i})"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let producer = SessionContext::new_with_config(
        datafusion::prelude::SessionConfig::new().with_batch_size(32),
    );
    let source = producer
        .sql(&sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let task = register_plan(client.as_mut(), &url, source.clone())
        .await
        .unwrap();
    let repartition: Arc<dyn ExecutionPlan> = Arc::new(
        RepartitionExec::try_new(
            source,
            Partitioning::Hash(vec![Arc::new(Column::new("value", 0))], 2),
        )
        .unwrap(),
    );
    let (reference_idle, reference_active) = futures::try_join!(
        repartition
            .execute(0, producer.task_ctx())
            .unwrap()
            .try_collect::<Vec<_>>(),
        repartition
            .execute(1, producer.task_ctx())
            .unwrap()
            .try_collect::<Vec<_>>(),
    )
    .unwrap();
    assert!(!reference_idle.is_empty() && !reference_active.is_empty());
    let shuffle = Arc::new(NetworkShuffleExec::try_new(repartition, 1).unwrap());
    let mut encoded = vec![];
    DistributedCodec.try_encode(shuffle, &mut encoded).unwrap();
    let mut envelope = ShuffleEnvelope::decode(encoded.as_slice()).unwrap();
    envelope.shuffle.as_mut().unwrap().stage = Some(StageWire {
        query_id: task.key.query_id.as_bytes().to_vec(),
        number: task.key.stage_id as u64,
        tasks: vec![TaskWire {
            url: Some(url.to_string()),
        }],
    });
    let shuffle = DistributedCodec
        .try_decode(&envelope.encode_to_vec(), &[], &producer.task_ctx())
        .unwrap();
    let memory: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(memory.clone())
        .build_arc()
        .unwrap();
    let setup_allowed = CancellationToken::new();
    let mut config = DistributedConfig::default();
    config.worker_connection_buffer_budget_bytes = 128;
    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_runtime_env(runtime)
        .with_distributed_option_extension(config)
        .with_distributed_channel_resolver(GatedResolver {
            channels: pool.channels(),
            setup_allowed: setup_allowed.clone(),
        })
        .build();
    // Keep the plan and its connection cache alive throughout the assertions.
    // The returned partition is deliberately never polled.
    let mut idle = Some(shuffle.execute(0, state.task_ctx()).unwrap());
    let mut active = Box::pin(
        shuffle
            .execute(1, state.task_ctx())
            .unwrap()
            .try_collect::<Vec<_>>(),
    );
    if matches!(case, LazyConsumer::DropBeforeSetup) {
        drop(idle.take());
    }
    setup_allowed.cancel();
    if !matches!(case, LazyConsumer::DropBeforeSetup) {
        assert!(
            tokio::time::timeout(Duration::from_millis(300), &mut active)
                .await
                .is_err(),
            "a live unpolled partition must keep applying connection backpressure"
        );
        assert!(memory.reserved() >= 128);
    }
    if matches!(case, LazyConsumer::DropAfterBuffering) {
        drop(idle.take());
    }
    let result = tokio::time::timeout(Duration::from_secs(5), async {
        if let Some(idle) = idle.take() {
            let (idle, active) = futures::try_join!(idle.try_collect::<Vec<_>>(), &mut active)?;
            assert_eq!(values(&idle), values(&reference_idle));
            Ok::<_, DataFusionError>(active)
        } else {
            (&mut active).await
        }
    })
    .await;
    let decoded_charge = memory.reserved();
    // Keep the values for correctness checks, but release the decoded backing
    // before checking queue cleanup. Results now own their memory admission.
    // The plan, connection cache and completed collect future remain alive.
    let result = result.map(|result| result.map(|batches| values(&batches)));
    let retained = memory.reserved();
    drop(active);
    drop(shuffle);
    drop(state);
    drop(task);
    drop(client);
    server.stop().await;
    let rows = result
        .expect("an abandoned lazy receiver blocked its live sibling")
        .unwrap();
    assert_eq!(rows, values(&reference_active));
    assert!(
        decoded_charge > 0,
        "live results must retain their memory charge"
    );
    assert_eq!(
        retained, 0,
        "queued bytes outlived their consumers while the plan stayed alive"
    );
    assert_eq!(memory.reserved(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropped_lazy_partition_before_setup_releases_its_receiver() {
    lazy_shuffle_consumer(LazyConsumer::DropBeforeSetup).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropped_lazy_partition_after_buffering_releases_its_receiver() {
    lazy_shuffle_consumer(LazyConsumer::DropAfterBuffering).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn live_lazy_partition_preserves_backpressure_and_all_rows() {
    lazy_shuffle_consumer(LazyConsumer::Keep).await;
}

async fn pool_message_limit(send_limit: bool) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let member = PoolMember::parse(&format!(
        "n=http://127.0.0.1:1,http://127.0.0.1:{}",
        listener.local_addr().unwrap().port()
    ))
    .unwrap();
    let mut config = PoolConfig::new(vec![member.clone()]);
    if send_limit {
        config.max_request_bytes = 256;
    } else {
        config.max_response_bytes = 256;
    }
    let pool = NodePool::new("n", PROTOCOL_VERSION, config).unwrap();
    let server = Server::start(listener, &pool);
    pool.probe().await;
    let url = pool.ready_workers().remove(0);
    let mut client = pool
        .channels()
        .get_worker_client_for_url(&url)
        .await
        .unwrap();
    // Constant folding embeds the string into both the plan and its output.
    // The tiny worker-info handshake fits the limit; this message does not.
    let plan = SessionContext::new()
        .sql("SELECT repeat('x', 4096) AS value")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let control_plan = plan.clone();
    let result: Result<()> = tokio::time::timeout(Duration::from_secs(5), async {
        let mut task = register_plan(client.as_mut(), &url, plan).await?;
        if send_limit {
            while let Some(reply) = task._replies.next().await {
                reply?;
            }
        } else {
            task_batches(client.as_mut(), task.key).await?;
        }
        Ok(())
    })
    .await
    .expect("a message-size refusal must not hang");
    drop(client);
    // The identical plan and output must succeed on the same live worker with
    // the default caps; an unrelated connection failure is not limit evidence.
    let control = NodePool::new("n", PROTOCOL_VERSION, PoolConfig::new(vec![member])).unwrap();
    control.probe().await;
    let url = control.ready_workers().remove(0);
    let mut client = control
        .channels()
        .get_worker_client_for_url(&url)
        .await
        .unwrap();
    let task = register_plan(client.as_mut(), &url, control_plan)
        .await
        .unwrap();
    let batches = tokio::time::timeout(
        Duration::from_secs(5),
        task_batches(client.as_mut(), task.key),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let value = batches
        .iter()
        .find(|batch| batch.num_rows() != 0)
        .unwrap()
        .column(0);
    assert_eq!(
        value
            .as_any()
            .downcast_ref::<arrow_array::StringArray>()
            .unwrap()
            .value(0),
        "x".repeat(4096)
    );
    drop(task);
    drop(client);
    tokio::time::timeout(Duration::from_secs(5), async {
        while server.worker.stats().running_tasks != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("an oversized message retained a task slot");
    server.stop().await;
    let error = result.expect_err("the oversized gRPC message was accepted");
    let status = lance_context_query::error::find_error::<tonic::Status>(&error)
        .expect("the transport limit must remain an explicit gRPC error");
    if send_limit {
        // Tonic 0.14 aborts the HTTP/2 request stream when its encoder rejects
        // a message. The caller observes a transport failure, not OutOfRange.
        assert_eq!(status.code(), tonic::Code::Internal, "{status}");
        assert!(status.message().contains("h2 protocol error"), "{status}");
    } else {
        assert_eq!(status.code(), tonic::Code::OutOfRange, "{status}");
        assert!(status.message().contains("limit"), "{status}");
    }
}

pub(super) async fn task_batches(
    client: &mut dyn WorkerChannel,
    key: TaskKey,
) -> Result<Vec<RecordBatch>> {
    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_distributed_option_extension(DistributedConfig::default())
        .build();
    let mut streams = client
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
    assert_eq!(streams.len(), 1);
    streams.remove(0).try_collect().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn grpc_pool_rejects_an_oversized_plan_message() {
    pool_message_limit(true).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn grpc_pool_rejects_an_oversized_flight_message() {
    pool_message_limit(false).await;
}

async fn receive_with_memory_limit(node_limit: usize, query_limit: Option<usize>) {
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
    let task = register(client.as_mut(), &url).await.unwrap();

    // The producing worker has its normal budget. Only the receiver is
    // constrained, isolating network buffering from planning and operators.
    let node: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(node_limit));
    let memory = Arc::new(QueryMemoryPool::new(Arc::clone(&node), query_limit));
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
    .expect("a receive-memory refusal must not hang the transport");
    let rows = result
        .as_ref()
        .ok()
        .map(|batches| batches.iter().map(RecordBatch::num_rows).sum::<usize>());
    let error = result.as_ref().err().map(ToString::to_string);
    let public_error = result
        .as_ref()
        .err()
        .map(|error| lance_context_query::error::QueryError::from_datafusion(error).code);
    let exhausted = result
        .as_ref()
        .err()
        .is_some_and(|error| match error.find_root() {
            DataFusionError::ResourcesExhausted(_) => true,
            DataFusionError::External(error) => error
                .downcast_ref::<tonic::Status>()
                .is_some_and(|status| status.code() == tonic::Code::ResourceExhausted),
            _ => false,
        });
    drop(result);
    drop(state);
    drop(task);
    drop(client);
    tokio::time::timeout(Duration::from_secs(5), async {
        while memory.reserved() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("receive reservations leaked after transport completion");
    server.stop().await;
    assert_eq!(node.reserved(), 0);
    let limit = query_limit.map_or(node_limit, |limit| limit.min(node_limit));
    assert!(
        exhausted,
        "gRPC receive bypassed a {limit}-byte budget: rows={rows:?}, peak={}, error={error:?}",
        memory.peak()
    );
    assert!(memory.peak() <= limit, "receive buffer exceeded the budget");
    assert_eq!(
        public_error,
        Some(lance_context_query::error::ErrorCode::ResourcesExhausted)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn grpc_receive_buffers_obey_query_memory_limit() {
    receive_with_memory_limit(1024 * 1024, Some(1)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn grpc_receive_buffers_obey_node_memory_limit() {
    receive_with_memory_limit(1, None).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropped_partition_releases_queued_bytes_while_sibling_remains_live() {
    use datafusion::physical_plan::union::UnionExec;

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
    let plan = SessionContext::new()
        .sql("SELECT 7::BIGINT AS value")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let plan = UnionExec::try_new(vec![plan.clone(), plan]).unwrap();
    let task = register_plan(client.as_mut(), &url, plan).await.unwrap();
    let node: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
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
    let mut streams = client
        .execute_task(
            http::HeaderMap::new(),
            ExecuteTaskRequest {
                task_key: task.key,
                target_partition_start: 0,
                target_partition_end: 2,
                producer_head_spec: ProducerHeadSpec::None,
            },
            ExecutionPlanMetricsSet::new(),
            &state.task_ctx(),
        )
        .await
        .unwrap();
    assert_eq!(streams.len(), 2);
    let mut sibling = streams.pop().unwrap();
    let first = tokio::time::timeout(Duration::from_secs(5), sibling.try_next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(first.num_rows(), 1);
    assert_eq!(
        first
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        7
    );
    drop(first);

    // The sibling has consumed its only batch. Any receive reservation now
    // belongs to the partition whose stream has never been polled.
    tokio::time::timeout(Duration::from_secs(5), async {
        while memory.reserved() == 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the unpolled partition did not receive any queued data");
    let queued = memory.reserved();
    drop(streams);
    let released = tokio::time::timeout(Duration::from_secs(2), async {
        while memory.reserved() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .is_ok();
    let remaining = tokio::time::timeout(Duration::from_secs(5), sibling.try_next()).await;
    drop(sibling);
    drop(state);
    drop(task);
    drop(client);
    server.stop().await;
    assert!(
        matches!(remaining, Ok(Ok(None))),
        "surviving partition did not finish: {remaining:?}"
    );
    assert_eq!(node.reserved(), 0);
    assert!(
        released,
        "dropping a partition retained its {queued} queued bytes while the sibling stayed live"
    );
}
