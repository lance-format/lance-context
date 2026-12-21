//! The samples of the streaming tasks a pool member runs for sampled
//! queries.
//!
//! A sampled query's owner registers each streaming task with a header
//! ([`HEADER`]) that names the task and what to sample ([`TaskSamples`]).
//! The member samples the task's plan where it runs, from when DataFusion
//! Distributed decodes it, as a staged task attempt samples its own
//! ([`crate::history::TaskSampler`]). The owner's request stream for the
//! task stays open until the query's execution ends, and the task with it:
//! when that stream ends, fails or is dropped ([`TaskEndBody`]), the member
//! takes the task's last sample, while DataFusion Distributed still holds
//! the task, and keeps the samples until the owner reads them
//! ([`TaskSeriesServer`]) or for [`KEEP`]. A member keeps few: as many
//! running tasks as it has task slots, [`MAX_ENDED`] ended ones, and
//! [`MAX_BYTES`] of samples. Sampling never fails a task or its query.
//!
//! The plan sampled is the one DataFusion Distributed decodes, below the
//! repartition or broadcast that heads it ("the producer head"), which the
//! member runs as a copy of its own.

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use bytes::Bytes;
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{BroadcastExec, FlightSendMetrics};
use tonic::codegen::{http, BoxFuture, Service};
use tonic::server::{NamedService, UnaryService};
use tonic::{Request, Response, Status};
use uuid::Uuid;

use crate::history::{TaskSampler, TaskSampling};
use crate::pool::WorkerTransport;
use crate::worker_reservations::ProstCodec;

/// The header of a sampled streaming task's registration.
pub(crate) const HEADER: &str = "x-lance-query-task-samples";
const SERVICE: &str = "lance.context.query.WorkerTaskSeries";
const METHOD: &str = "/lance.context.query.WorkerTaskSeries/Read";
/// The most one reply carries.
const MESSAGE_LIMIT: usize = MAX_BYTES + 4 * 1024 * 1024;
/// The samples one reply carries: those of the ended tasks a member keeps,
/// and of the tasks it samples once more as it gives them, while they fit.
/// The rest of the reply is the tasks' other fields.
const REPLY_SAMPLE_BYTES: usize = MESSAGE_LIMIT - 1024 * 1024;
/// Ended tasks a member keeps for their owners, and the bytes their samples
/// take in all.
pub(crate) const MAX_ENDED: usize = 256;
pub(crate) const MAX_BYTES: usize = 16 * 1024 * 1024;
/// How long a member keeps an ended task for its owner.
pub(crate) const KEEP: Duration = Duration::from_secs(60);

/// A streaming task of a sampled query.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct TaskKey {
    /// The query's id, and DataFusion Distributed's for its execution.
    pub query: String,
    pub execution: Uuid,
    pub stage: usize,
    pub task: usize,
}

/// What a sampled streaming task's registration asks of its member.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TaskSamples {
    pub key: TaskKey,
    /// The tasks of its stage.
    pub tasks: usize,
    pub sampling: TaskSampling,
}

impl TaskSamples {
    /// The header's value: `1;execution;stage;task;tasks;interval_ms;
    /// max_bytes;max_nodes;query`. `None` when the query's id cannot be
    /// sent in a header.
    pub(crate) fn header(&self) -> Option<http::HeaderValue> {
        let value = format!(
            "1;{};{};{};{};{};{};{};{}",
            self.key.execution,
            self.key.stage,
            self.key.task,
            self.tasks,
            self.sampling.interval_ms,
            self.sampling.max_bytes,
            self.sampling.max_nodes,
            self.key.query,
        );
        http::HeaderValue::try_from(value).ok()
    }

    /// The task a registration's headers name, if they carry a valid
    /// [`HEADER`]. The member samples within its own bounds, whatever the
    /// header asks ([`TaskSampling`]).
    pub(crate) fn from_headers(headers: &http::HeaderMap) -> Option<Self> {
        let value = headers.get(HEADER)?.to_str().ok()?;
        let mut fields = value.splitn(9, ';');
        if fields.next()? != "1" {
            return None;
        }
        let execution = fields.next()?.parse().ok()?;
        let stage = fields.next()?.parse().ok()?;
        let task: usize = fields.next()?.parse().ok()?;
        let tasks: usize = fields.next()?.parse().ok()?;
        let sampling = TaskSampling {
            interval_ms: fields.next()?.parse().ok()?,
            max_bytes: fields.next()?.parse().ok()?,
            max_nodes: fields.next()?.parse().ok()?,
        };
        let query = fields.next()?;
        if query.is_empty() || task >= tasks {
            return None;
        }
        Some(Self {
            key: TaskKey {
                query: query.to_string(),
                execution,
                stage,
                task,
            },
            tasks,
            sampling,
        })
    }
}

/// The streaming tasks a member samples, and the samples of those that
/// ended, until their owners read them.
pub(crate) struct WorkerTaskSeries {
    /// The most tasks it samples at once: the member's task slots.
    max_running: usize,
    state: Mutex<Registry>,
}

#[derive(Default)]
struct Registry {
    tasks: HashMap<TaskKey, Entry>,
    /// What the ended tasks' samples take.
    bytes: usize,
}

struct Entry {
    /// Set while the task runs.
    sampler: Option<TaskSampler>,
    head: Option<String>,
    /// When the task ended (or its end came before its plan, which is then
    /// not sampled).
    ended: Option<Instant>,
    series: Option<String>,
}

impl Entry {
    fn bytes(&self) -> usize {
        self.series.as_ref().map_or(0, String::len)
    }
}

impl Registry {
    /// Forget ended tasks kept past [`KEEP`], and end those whose plan is
    /// gone without their end having come; then keep at most
    /// [`MAX_ENDED`] ended tasks, the latest.
    fn expire(&mut self) {
        let now = Instant::now();
        for entry in self.tasks.values_mut() {
            if entry
                .sampler
                .as_ref()
                .is_some_and(|sampler| !sampler.running())
            {
                // Its plan is gone: nothing is left to sample.
                let series = entry.sampler.take().and_then(TaskSampler::finish);
                let room = MAX_BYTES.saturating_sub(self.bytes);
                entry.series = series.filter(|text| text.len() <= room);
                entry.ended = Some(now);
                self.bytes = self.bytes.saturating_add(entry.bytes());
            }
        }
        let mut bytes = self.bytes;
        self.tasks.retain(|_, entry| {
            let keep = entry
                .ended
                .is_none_or(|ended| now.saturating_duration_since(ended) <= KEEP);
            if !keep {
                bytes = bytes.saturating_sub(entry.bytes());
            }
            keep
        });
        self.bytes = bytes;
        let ended = self
            .tasks
            .values()
            .filter(|entry| entry.ended.is_some())
            .count();
        if ended > MAX_ENDED {
            let mut oldest: Vec<(Instant, TaskKey)> = self
                .tasks
                .iter()
                .filter_map(|(key, entry)| entry.ended.map(|ended| (ended, key.clone())))
                .collect();
            oldest.sort_by_key(|(ended, _)| *ended);
            for (_, key) in oldest.into_iter().take(ended - MAX_ENDED) {
                if let Some(entry) = self.tasks.remove(&key) {
                    self.bytes = self.bytes.saturating_sub(entry.bytes());
                }
            }
        }
    }
}

impl WorkerTaskSeries {
    pub(crate) fn new(max_running: usize) -> Self {
        Self {
            max_running,
            state: Mutex::new(Registry::default()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Registry> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }

    /// Sample `plan`, as DataFusion Distributed decoded it for the task
    /// `samples` names, in the query's `runtime`, from now until the task
    /// ends, with what `sent` counts of the task sending its partitions. A
    /// task already known (its end came first, or it was registered before)
    /// and one past the member's running tasks are not sampled.
    pub(crate) fn register(
        &self,
        samples: &TaskSamples,
        plan: &Arc<dyn ExecutionPlan>,
        runtime: &RuntimeEnv,
        sent: Option<Arc<FlightSendMetrics>>,
    ) {
        let mut state = self.lock();
        state.expire();
        let running = state
            .tasks
            .values()
            .filter(|entry| entry.sampler.is_some())
            .count();
        if state.tasks.contains_key(&samples.key) || running >= self.max_running {
            return;
        }
        let (sampled, head) = below_head(plan);
        let sampler = TaskSampler::start_on(
            &samples.sampling,
            &sampled,
            &runtime.memory_pool,
            Arc::clone(&runtime.disk_manager),
            sent,
            "streaming_task",
        );
        state.tasks.insert(
            samples.key.clone(),
            Entry {
                sampler: Some(sampler),
                head,
                ended: None,
                series: None,
            },
        );
    }

    /// The task ended: its owner's request stream for it ended, failed or
    /// was dropped. A running task's last sample is taken now; an end that
    /// comes before the task's plan keeps the plan from being sampled.
    pub(crate) fn end(&self, key: &TaskKey) {
        let mut guard = self.lock();
        let state = &mut *guard;
        match state.tasks.get_mut(key) {
            Some(entry) if entry.ended.is_none() => {
                // The last sample is taken under the lock, so that the
                // owner cannot read the task between it and its samples.
                entry.ended = Some(Instant::now());
                let series = entry.sampler.take().and_then(TaskSampler::finish);
                let room = MAX_BYTES.saturating_sub(state.bytes);
                entry.series = series.filter(|text| text.len() <= room);
                state.bytes = state.bytes.saturating_add(entry.bytes());
            }
            Some(_) => return,
            None => {
                state.tasks.insert(
                    key.clone(),
                    Entry {
                        sampler: None,
                        head: None,
                        ended: Some(Instant::now()),
                        series: None,
                    },
                );
            }
        }
        state.expire();
    }

    /// The tasks of `query` the member keeps, which it then forgets. A task
    /// still running is sampled once more, and given as not ended. Samples
    /// past what one reply carries are not given.
    pub(crate) fn read(&self, query: &str) -> Vec<MemberTask> {
        let taken: Vec<(TaskKey, Entry)> = {
            let mut state = self.lock();
            state.expire();
            let keys: Vec<TaskKey> = state
                .tasks
                .keys()
                .filter(|key| key.query == query)
                .cloned()
                .collect();
            let mut taken = Vec::with_capacity(keys.len());
            for key in keys {
                if let Some(entry) = state.tasks.remove(&key) {
                    state.bytes = state.bytes.saturating_sub(entry.bytes());
                    taken.push((key, entry));
                }
            }
            taken
        };
        let mut left = REPLY_SAMPLE_BYTES;
        taken
            .into_iter()
            .map(|(key, mut entry)| {
                let series = match entry.sampler.take() {
                    Some(sampler) => sampler.finish(),
                    None => entry.series.take(),
                }
                .filter(|text| text.len() <= left);
                left -= series.as_ref().map_or(0, String::len);
                MemberTask {
                    execution: key.execution.to_string(),
                    stage: key.stage as u64,
                    task: key.task as u64,
                    ended: entry.ended.is_some(),
                    head: entry.head.take(),
                    series,
                }
            })
            .collect()
    }

    #[cfg(test)]
    fn counts(&self) -> (usize, usize, usize) {
        let state = self.lock();
        let running = state
            .tasks
            .values()
            .filter(|entry| entry.sampler.is_some())
            .count();
        (running, state.tasks.len() - running, state.bytes)
    }
}

/// The plan a member samples for a task's `plan`: below its producer head
/// (whose name it gives), which the member runs as a copy of its own.
fn below_head(plan: &Arc<dyn ExecutionPlan>) -> (Arc<dyn ExecutionPlan>, Option<String>) {
    let input = if let Some(repartition) = plan.downcast_ref::<RepartitionExec>() {
        Some(repartition.input())
    } else {
        plan.downcast_ref::<BroadcastExec>()
            .map(|broadcast| broadcast.input())
    };
    match input {
        Some(input) => (Arc::clone(input), Some(plan.name().to_string())),
        None => (Arc::clone(plan), None),
    }
}

/// A sampled task's registration body: the owner's request stream for the
/// task, which ends the task's samples when it ends, fails or is dropped.
pub(crate) struct TaskEndBody {
    body: tonic::body::Body,
    end: Option<(Arc<WorkerTaskSeries>, TaskKey)>,
}

impl TaskEndBody {
    pub(crate) fn new(
        body: tonic::body::Body,
        series: Arc<WorkerTaskSeries>,
        key: TaskKey,
    ) -> Self {
        Self {
            body,
            end: Some((series, key)),
        }
    }

    fn ended(&mut self) {
        if let Some((series, key)) = self.end.take() {
            series.end(&key);
        }
    }
}

impl http_body::Body for TaskEndBody {
    type Data = Bytes;
    type Error = Status;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Bytes>, Self::Error>>> {
        let polled = Pin::new(&mut self.body).poll_frame(cx);
        if matches!(polled, Poll::Ready(None) | Poll::Ready(Some(Err(_)))) {
            self.ended();
        }
        polled
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.body.size_hint()
    }
}

impl Drop for TaskEndBody {
    fn drop(&mut self) {
        self.ended();
    }
}

#[derive(Clone, PartialEq, prost::Message)]
pub(crate) struct ReadTaskSeries {
    #[prost(string, tag = "1")]
    pub query: String,
}

#[derive(Clone, PartialEq, prost::Message)]
pub(crate) struct TaskSeriesReply {
    #[prost(message, repeated, tag = "1")]
    pub tasks: Vec<MemberTask>,
}

/// A task a member kept for its owner.
#[derive(Clone, PartialEq, prost::Message)]
pub(crate) struct MemberTask {
    /// DataFusion Distributed's id of the query's execution.
    #[prost(string, tag = "1")]
    pub execution: String,
    #[prost(uint64, tag = "2")]
    pub stage: u64,
    #[prost(uint64, tag = "3")]
    pub task: u64,
    #[prost(bool, tag = "4")]
    pub ended: bool,
    #[prost(string, optional, tag = "5")]
    pub head: Option<String>,
    /// The samples as a staged task attempt reports them.
    #[prost(string, optional, tag = "6")]
    pub series: Option<String>,
}

/// Gives a query's owner the streaming tasks' samples a member kept.
#[derive(Clone)]
pub(crate) struct TaskSeriesServer(Arc<WorkerTaskSeries>);

impl TaskSeriesServer {
    pub(crate) fn new(series: Arc<WorkerTaskSeries>) -> Self {
        Self(series)
    }
}

impl NamedService for TaskSeriesServer {
    const NAME: &'static str = SERVICE;
}

impl<B> Service<http::Request<B>> for TaskSeriesServer
where
    B: http_body::Body + Send + 'static,
    B::Error: Into<tonic::codegen::StdError> + Send + 'static,
{
    type Response = http::Response<tonic::body::Body>;
    type Error = std::convert::Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<B>) -> Self::Future {
        if request.uri().path() != METHOD {
            return Box::pin(async {
                Ok(Status::unimplemented("unknown task series method").into_http())
            });
        }
        let service = self.clone();
        Box::pin(async move {
            let mut grpc =
                tonic::server::Grpc::new(ProstCodec::<TaskSeriesReply, ReadTaskSeries>::default())
                    .max_decoding_message_size(4096)
                    .max_encoding_message_size(MESSAGE_LIMIT);
            Ok(grpc.unary(service, request).await)
        })
    }
}

impl UnaryService<ReadTaskSeries> for TaskSeriesServer {
    type Response = TaskSeriesReply;
    type Future = BoxFuture<Response<Self::Response>, Status>;

    fn call(&mut self, request: Request<ReadTaskSeries>) -> Self::Future {
        let series = Arc::clone(&self.0);
        Box::pin(async move {
            let query = request.into_inner().query;
            // A running task's last sample reads every operator of its plan:
            // off the runtime that answers the pool's other calls.
            let tasks = tokio::task::spawn_blocking(move || series.read(&query))
                .await
                .map_err(|error| Status::internal(format!("reading task samples: {error}")))?;
            Ok(Response::new(TaskSeriesReply { tasks }))
        })
    }
}

/// Read the tasks of `query` a member kept, through `transport`.
pub(crate) async fn read_call(
    transport: WorkerTransport,
    query: String,
) -> Result<TaskSeriesReply, Status> {
    let mut grpc = tonic::client::Grpc::new(transport)
        .max_decoding_message_size(MESSAGE_LIMIT)
        .max_encoding_message_size(4096);
    grpc.ready()
        .await
        .map_err(|error| Status::unavailable(format!("task series connection failed: {error}")))?;
    let reply: Response<TaskSeriesReply> = grpc
        .unary(
            Request::new(ReadTaskSeries { query }),
            http::uri::PathAndQuery::from_static(METHOD),
            ProstCodec::<ReadTaskSeries, TaskSeriesReply>::default(),
        )
        .await?;
    Ok(reply.into_inner())
}

#[cfg(test)]
mod tests {
    use std::future::poll_fn;

    use datafusion::arrow::datatypes::Schema;
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::physical_plan::Partitioning;
    use http_body::Body as _;

    use super::*;
    use crate::history::SeriesBlock;

    fn samples(query: &str, stage: usize, task: usize) -> TaskSamples {
        TaskSamples {
            key: TaskKey {
                query: query.to_string(),
                execution: Uuid::from_u128(7),
                stage,
                task,
            },
            tasks: 4,
            sampling: TaskSampling {
                interval_ms: 100,
                max_bytes: 8 * 1024,
                max_nodes: 64,
            },
        }
    }

    fn plan() -> Arc<dyn ExecutionPlan> {
        Arc::new(EmptyExec::new(Arc::new(Schema::empty())))
    }

    fn runtime() -> Arc<RuntimeEnv> {
        RuntimeEnvBuilder::new().build_arc().unwrap()
    }

    fn block(text: &str) -> SeriesBlock {
        serde_json::from_str(text).unwrap()
    }

    #[test]
    fn the_header_names_the_task_and_its_sampling() {
        let sent = samples("node-a;1;b", 3, 2);
        let mut headers = http::HeaderMap::new();
        headers.insert(HEADER, sent.header().unwrap());
        // The query's id may hold the separator: it comes last.
        assert_eq!(TaskSamples::from_headers(&headers), Some(sent.clone()));
        for bad in [
            "2;00000000-0000-0000-0000-000000000007;3;2;4;100;8192;64;q",
            "1;not-a-uuid;3;2;4;100;8192;64;q",
            "1;00000000-0000-0000-0000-000000000007;3;4;4;100;8192;64;q",
            "1;00000000-0000-0000-0000-000000000007;3;2;4;100;8192;64;",
            "1;00000000-0000-0000-0000-000000000007;3;2;4;100;8192",
        ] {
            headers.insert(HEADER, http::HeaderValue::from_static(bad));
            assert_eq!(TaskSamples::from_headers(&headers), None, "{bad}");
        }
        assert_eq!(TaskSamples::from_headers(&http::HeaderMap::new()), None);
        let mut unsendable = sent;
        unsendable.key.query = "query\nid".to_string();
        assert_eq!(unsendable.header(), None);
    }

    #[tokio::test]
    async fn a_task_is_sampled_until_it_ends_and_read_once() {
        let series = WorkerTaskSeries::new(8);
        let plan = plan();
        let task = samples("q", 1, 0);
        series.register(&task, &plan, &runtime(), None);
        assert_eq!(series.counts().0, 1);
        series.end(&task.key);
        series.end(&task.key);
        let (running, ended, bytes) = series.counts();
        assert_eq!((running, ended), (0, 1));
        assert!(bytes > 0);
        // Another query's tasks are not read.
        assert!(series.read("other").is_empty());
        let read = series.read("q");
        assert_eq!(read.len(), 1);
        assert!(read[0].ended);
        assert_eq!((read[0].stage, read[0].task), (1, 0));
        assert_eq!(read[0].execution, Uuid::from_u128(7).to_string());
        assert_eq!(read[0].head, None);
        let block = block(read[0].series.as_deref().unwrap());
        assert_eq!(block.plans[0].reason, "streaming_task");
        assert_eq!(block.plans[0].nodes[0].operator, "EmptyExec");
        // Sampled once, when it ended.
        assert_eq!(block.samples.len(), 1);
        assert_eq!(series.counts(), (0, 0, 0));
        assert!(series.read("q").is_empty(), "read once");
    }

    #[tokio::test]
    async fn a_task_read_while_it_runs_is_sampled_then() {
        let series = WorkerTaskSeries::new(8);
        let plan = plan();
        series.register(&samples("q", 1, 0), &plan, &runtime(), None);
        let read = series.read("q");
        assert!(!read[0].ended);
        assert_eq!(block(read[0].series.as_deref().unwrap()).samples.len(), 1);
        assert_eq!(series.counts(), (0, 0, 0));
    }

    #[tokio::test]
    async fn an_end_before_the_plan_keeps_the_task_from_being_sampled() {
        let series = WorkerTaskSeries::new(8);
        let task = samples("q", 2, 1);
        series.end(&task.key);
        series.register(&task, &plan(), &runtime(), None);
        assert_eq!(series.counts().0, 0);
        let read = series.read("q");
        assert_eq!(read.len(), 1);
        assert!(read[0].ended);
        assert_eq!(read[0].series, None);
    }

    #[tokio::test]
    async fn a_member_samples_at_most_its_task_slots() {
        let series = WorkerTaskSeries::new(2);
        let plan = plan();
        for task in 0..3 {
            series.register(&samples("q", 1, task), &plan, &runtime(), None);
        }
        assert_eq!(series.counts().0, 2);
        series.register(&samples("q", 1, 0), &plan, &runtime(), None);
        assert_eq!(series.counts().0, 2, "a task is registered once");
    }

    #[tokio::test]
    async fn a_task_whose_plan_is_gone_ends_and_ended_tasks_are_bounded() {
        let series = WorkerTaskSeries::new(MAX_ENDED * 2);
        let task = samples("q", 1, 0);
        {
            let plan = plan();
            series.register(&task, &plan, &runtime(), None);
        }
        // Dropped without its end: the next call ends it.
        series.register(&samples("q", 1, 1), &plan(), &runtime(), None);
        let state = series.lock();
        let entry = &state.tasks[&task.key];
        assert!(entry.sampler.is_none() && entry.ended.is_some());
        drop(state);
        for task in 0..MAX_ENDED + 10 {
            series.end(&samples("r", 2, task).key);
        }
        let (_, ended, _) = series.counts();
        assert_eq!(ended, MAX_ENDED);
        // An ended task is kept for KEEP at most.
        let mut state = series.lock();
        let long_ago = Instant::now()
            .checked_sub(KEEP + Duration::from_secs(1))
            .unwrap();
        for entry in state.tasks.values_mut() {
            entry.ended = entry.ended.map(|_| long_ago);
        }
        state.expire();
        assert_eq!(state.tasks.len(), 0);
        assert_eq!(state.bytes, 0);
    }

    #[test]
    fn the_sampled_plan_is_below_its_producer_head() {
        let input = plan();
        let head: Arc<dyn ExecutionPlan> = Arc::new(
            RepartitionExec::try_new(Arc::clone(&input), Partitioning::RoundRobinBatch(4)).unwrap(),
        );
        let (sampled, name) = below_head(&head);
        assert!(Arc::ptr_eq(&sampled, &input));
        assert_eq!(name.as_deref(), Some("RepartitionExec"));
        let (sampled, name) = below_head(&input);
        assert!(Arc::ptr_eq(&sampled, &input));
        assert_eq!(name, None);
    }

    #[tokio::test]
    async fn the_body_ends_the_task_once_when_it_ends_or_is_dropped() {
        let series = Arc::new(WorkerTaskSeries::new(8));
        let plan = plan();
        let ended = samples("q", 1, 0);
        series.register(&ended, &plan, &runtime(), None);
        let mut body = TaskEndBody::new(
            tonic::body::Body::empty(),
            Arc::clone(&series),
            ended.key.clone(),
        );
        let frame = poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await;
        assert!(frame.is_none());
        assert_eq!(series.counts().1, 1, "ended at the end of the stream");
        drop(body);
        assert_eq!(series.counts().1, 1);

        let dropped = samples("q", 1, 1);
        series.register(&dropped, &plan, &runtime(), None);
        let body = TaskEndBody::new(
            tonic::body::Body::empty(),
            Arc::clone(&series),
            dropped.key.clone(),
        );
        assert!(body.is_end_stream());
        drop(body);
        assert_eq!(series.counts().1, 2, "ended when dropped");
    }
}
