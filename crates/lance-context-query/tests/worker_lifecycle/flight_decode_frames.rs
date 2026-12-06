//! IPC edge cases through DFD's public gRPC client. The fixture supplies wire
//! messages that the ordinary worker encoder does not produce (such as deltas
//! and damaged payloads); it does not call the decoder implementation directly.

use super::*;

use std::collections::VecDeque;
use std::convert::Infallible;
use std::pin::Pin;

use arrow_array::types::Int32Type;
use arrow_array::{Array, ArrayRef, DictionaryArray, Int32Array, RecordBatch, StringArray};
use arrow_ipc::writer::{
    CompressionContext, DictionaryHandling, DictionaryTracker, EncodedData, IpcDataGenerator,
    IpcWriteOptions,
};
use arrow_ipc::{CompressionType, MessageHeader};
use bytes::Bytes;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use http_body::Frame;
use lance_context_query::resources::QueryMemoryPool;

const VALUE_BYTES: usize = 64 * 1024;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dictionary_replacements_and_deltas_retain_older_results() {
    for handling in [DictionaryHandling::Resend, DictionaryHandling::Delta] {
        let batches = dictionary_batches(handling);
        let is_delta = handling == DictionaryHandling::Delta;
        let messages = encode(
            &batches,
            handling,
            is_delta.then_some(CompressionType::ZSTD),
        );
        let updates: Vec<_> = messages
            .iter()
            .filter_map(|message| {
                arrow_ipc::root_as_message(&message.header)
                    .unwrap()
                    .header_as_dictionary_batch()
                    .map(|dictionary| dictionary.isDelta())
            })
            .collect();
        assert_eq!(updates, vec![false, is_delta]);
        let (mut stream, memory, server) = receive(messages, false).await;
        let new_index = usize::from(is_delta);
        let first = dictionary_values(next_batch(&mut stream).await.unwrap(), 0);
        let second = dictionary_values(next_batch(&mut stream).await.unwrap(), new_index as i32);
        assert!(next_batch(&mut stream).await.is_none());
        drop(stream);
        server.stop().await;
        assert_string(&first, 0, 'x');
        assert_string(&second, new_index, 'y');
        let retained = memory.reserved();
        assert!(retained >= (2 + new_index) * VALUE_BYTES, "{retained}");
        drop(first);
        assert!(memory.reserved() <= retained - VALUE_BYTES);
        assert!(memory.reserved() >= (1 + new_index) * VALUE_BYTES);
        drop(second);
        assert_eq!(memory.reserved(), 0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelling_flight_releases_its_retained_dictionary() {
    let batches = dictionary_batches(DictionaryHandling::Resend);
    let messages = encode(&batches[..1], DictionaryHandling::Resend, None);
    let (mut stream, memory, server) = receive(messages, true).await;
    let batch = next_batch(&mut stream).await.unwrap();
    assert_string(&dictionary_values(batch, 0), 0, 'x');
    assert!(memory.reserved() >= VALUE_BYTES);
    drop(stream);
    wait_released(&memory).await;
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn invalid_flight_payloads_fail_and_release_reservations() {
    let batch = RecordBatch::try_from_iter(vec![(
        "value",
        Arc::new(StringArray::from(vec!["x".repeat(VALUE_BYTES)])) as ArrayRef,
    )])
    .unwrap();
    let original = encode(
        &[batch],
        DictionaryHandling::Resend,
        Some(CompressionType::LZ4_FRAME),
    );
    let message = arrow_ipc::root_as_message(&original[1].header).unwrap();
    let buffers = message.header_as_record_batch().unwrap().buffers().unwrap();
    let values_offset = usize::try_from(buffers.get(2).offset()).unwrap();
    assert_eq!(
        i64::from_le_bytes(
            original[1].body[values_offset..values_offset + 8]
                .try_into()
                .unwrap()
        ),
        VALUE_BYTES as i64
    );
    let (mut control, memory, server) = receive(original.clone(), false).await;
    let batch = next_batch(&mut control).await.unwrap();
    assert_string(batch.column(0), 0, 'x');
    assert!(next_batch(&mut control).await.is_none());
    drop(batch);
    drop(control);
    wait_released(&memory).await;
    server.stop().await;

    for defect in ["negative", "overflow", "expansion", "truncated", "header"] {
        let mut messages = original.clone();
        let data = &mut messages[1];
        match defect {
            "negative" => {
                data.body[values_offset..values_offset + 8].copy_from_slice(&(-2_i64).to_le_bytes())
            }
            "overflow" => {
                data.body[values_offset..values_offset + 8].copy_from_slice(&i64::MAX.to_le_bytes())
            }
            "expansion" => {
                data.body[values_offset..values_offset + 8].copy_from_slice(&1_i64.to_le_bytes())
            }
            "truncated" => data.body.truncate(values_offset + 7),
            "header" => data.header.truncate(3),
            _ => unreachable!(),
        }
        let (stream, memory, server) = receive(messages, false).await;
        let result = tokio::time::timeout(Duration::from_secs(5), stream.try_collect::<Vec<_>>())
            .await
            .expect("invalid Flight input must fail without hanging");
        let error = result.expect_err("invalid Flight payload was accepted");
        assert!(
            error.to_string().contains("Invalid Flight IPC"),
            "{defect}: {error}"
        );
        wait_released(&memory).await;
        server.stop().await;
    }

    // A delta without its original dictionary must not invent values, succeed,
    // or retain the decode reservation after the error.
    let batches = dictionary_batches(DictionaryHandling::Delta);
    let mut messages = encode(&batches, DictionaryHandling::Delta, None);
    messages.drain(1..3);
    let (stream, memory, server) = receive(messages, false).await;
    let error = tokio::time::timeout(Duration::from_secs(5), stream.try_collect::<Vec<_>>())
        .await
        .expect("a missing dictionary must fail without hanging")
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("delta dictionary has no previous values"),
        "{error}"
    );
    wait_released(&memory).await;
    server.stop().await;
}

fn dictionary_batches(handling: DictionaryHandling) -> Vec<RecordBatch> {
    let old = "x".repeat(VALUE_BYTES);
    let new = "y".repeat(VALUE_BYTES);
    let dictionaries = if handling == DictionaryHandling::Delta {
        vec![(vec![old.clone()], 0), (vec![old, new], 1)]
    } else {
        vec![(vec![old], 0), (vec![new], 0)]
    };
    dictionaries
        .into_iter()
        .map(|(values, key)| {
            let array = DictionaryArray::<Int32Type>::try_new(
                Int32Array::from(vec![key]),
                Arc::new(StringArray::from(values)),
            )
            .unwrap();
            RecordBatch::try_from_iter(vec![("value", Arc::new(array) as ArrayRef)]).unwrap()
        })
        .collect()
}

fn dictionary_values(batch: RecordBatch, expected_key: i32) -> ArrayRef {
    let dictionary = batch
        .column(0)
        .as_any()
        .downcast_ref::<DictionaryArray<Int32Type>>()
        .unwrap();
    assert_eq!(dictionary.len(), 1);
    assert_eq!(dictionary.keys().value(0), expected_key);
    dictionary.values().clone()
}

fn assert_string(array: &ArrayRef, index: usize, expected: char) {
    let value = array
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
        .value(index);
    assert_eq!(value.len(), VALUE_BYTES);
    assert!(value.bytes().all(|byte| byte == expected as u8));
}

// Arrow Flight's stable protobuf fields. App metadata's empty/default message
// routes these messages to partition zero with no timestamp.
#[derive(Clone, PartialEq, Message)]
struct FlightWire {
    #[prost(bytes, tag = "2")]
    header: Vec<u8>,
    #[prost(bytes, tag = "1000")]
    body: Vec<u8>,
}

impl From<EncodedData> for FlightWire {
    fn from(value: EncodedData) -> Self {
        Self {
            header: value.ipc_message,
            body: value.arrow_data,
        }
    }
}

fn encode(
    batches: &[RecordBatch],
    handling: DictionaryHandling,
    compression: Option<CompressionType>,
) -> Vec<FlightWire> {
    let generator = IpcDataGenerator::default();
    let options = IpcWriteOptions::default()
        .with_dictionary_handling(handling)
        .try_with_compression(compression)
        .unwrap();
    let mut tracker = DictionaryTracker::new(false);
    let schema = generator.schema_to_bytes_with_dictionary_tracker(
        &batches[0].schema(),
        &mut tracker,
        &options,
    );
    let mut result = vec![schema.into()];
    let mut context = CompressionContext::default();
    for batch in batches {
        let (dictionaries, data) = generator
            .encode(batch, &mut tracker, &options, &mut context)
            .unwrap();
        result.extend(dictionaries.into_iter().map(FlightWire::from));
        assert_eq!(
            arrow_ipc::root_as_message(&data.ipc_message)
                .unwrap()
                .header_type(),
            MessageHeader::RecordBatch
        );
        result.push(data.into());
    }
    result
}

#[derive(Clone)]
struct FlightService {
    messages: Vec<FlightWire>,
    keep_open: bool,
}

impl NamedService for FlightService {
    const NAME: &'static str = "worker.WorkerService";
}

impl<B> Service<http::Request<B>> for FlightService {
    type Response = http::Response<tonic::body::Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        assert_eq!(request.uri().path(), "/worker.WorkerService/ExecuteTask");
        let mut frames = VecDeque::new();
        for message in &self.messages {
            let mut data = vec![0]; // gRPC message compression is disabled.
            data.extend_from_slice(&(message.encoded_len() as u32).to_be_bytes());
            message.encode(&mut data).unwrap();
            frames.push_back(Frame::data(Bytes::from(data)));
        }
        if !self.keep_open {
            let mut trailers = http::HeaderMap::new();
            trailers.insert("grpc-status", "0".parse().unwrap());
            frames.push_back(Frame::trailers(trailers));
        }
        let body = tonic::body::Body::new(FlightBody {
            frames,
            keep_open: self.keep_open,
        });
        Box::pin(async move {
            Ok(http::Response::builder()
                .header("content-type", "application/grpc")
                .body(body)
                .unwrap())
        })
    }
}

struct FlightBody {
    frames: VecDeque<Frame<Bytes>>,
    keep_open: bool,
}

impl http_body::Body for FlightBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        match self.frames.pop_front() {
            Some(frame) => Poll::Ready(Some(Ok(frame))),
            None if self.keep_open => Poll::Pending,
            None => Poll::Ready(None),
        }
    }
}

struct WireServer {
    stop: CancellationToken,
    task: Option<JoinHandle<()>>,
}

impl WireServer {
    async fn stop(mut self) {
        self.stop.cancel();
        tokio::time::timeout(Duration::from_secs(5), self.task.take().unwrap())
            .await
            .expect("Flight fixture did not shut down")
            .unwrap();
    }
}

impl Drop for WireServer {
    fn drop(&mut self) {
        self.stop.cancel();
        if let Some(task) = &self.task {
            task.abort();
        }
    }
}

async fn receive(
    messages: Vec<FlightWire>,
    keep_open: bool,
) -> (
    BoxStream<'static, Result<RecordBatch>>,
    Arc<QueryMemoryPool>,
    WireServer,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let stop = CancellationToken::new();
    let shutdown = stop.clone().cancelled_owned();
    let task = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(FlightService {
                messages,
                keep_open,
            })
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), shutdown)
            .await
            .unwrap();
    });
    let channel = tonic::transport::Channel::from_shared(endpoint)
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = create_worker_client(BoxCloneSyncChannel::new(channel));
    let memory = Arc::new(QueryMemoryPool::new(
        Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024)),
        None,
    ));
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
                task_key: TaskKey {
                    query_id: Uuid::new_v4(),
                    stage_id: 0,
                    task_number: 0,
                },
                target_partition_start: 0,
                target_partition_end: 1,
                producer_head_spec: ProducerHeadSpec::None,
            },
            ExecutionPlanMetricsSet::new(),
            &state.task_ctx(),
        )
        .await
        .unwrap();
    assert_eq!(streams.len(), 1);
    (
        streams.remove(0),
        memory,
        WireServer {
            stop,
            task: Some(task),
        },
    )
}

async fn next_batch(stream: &mut BoxStream<'static, Result<RecordBatch>>) -> Option<RecordBatch> {
    tokio::time::timeout(Duration::from_secs(5), stream.try_next())
        .await
        .expect("Flight fixture must yield without hanging")
        .unwrap()
}

async fn wait_released(memory: &QueryMemoryPool) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while memory.reserved() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("failed or cancelled Flight stream retained memory");
}
