//! A query pool of homogeneous nodes inside one test process. Every node
//! serves the REST API and a worker endpoint on loopback, probes the other
//! members, and can own queries and run tasks for the other nodes' queries.
//!
//! Covers: automatic routing (small queries stay local, large ones are
//! distributed whichever node receives them), forced modes, results equal to
//! the in-memory reference, tasks on every node, worker failures and loss,
//! the per-node task limit, task cleanup after cancellation, and the pool
//! secret.

mod common;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use datafusion::common::Result;
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion_distributed::grpc::{create_worker_client, BoxCloneSyncChannel};
use datafusion_distributed::GetWorkerInfoRequest;
use lance::Dataset;
use lance_context_query::catalog::StaticDirectory;
use lance_context_query::engine::{EngineConfig, QueryEngine, QueryRequest};
use lance_context_query::error::{ErrorCode, SourceError};
use lance_context_query::pool::{
    MemberState, NodePool, PoolConfig, PoolMember, PoolSecret, PROTOCOL_VERSION,
};
use lance_context_query::service::{
    Backend, ExecutionMode, PoolSetup, QueryInfo, QueryRuntime, QueryService, ServiceConfig,
    StreamingConfig, SubmitRequest,
};
use lance_context_query::source::{
    BoundDataset, DatasetOpener, DatasetOpenerConfig, LanceDatasetOpener, VersionRef,
};
use lance_context_query::worker::WorkerConfig;
use reqwest::StatusCode;
use serde_json::{json, Value};
use tempfile::TempDir;
use tonic::codegen::{http, Context, Poll, Service};

/// Counts the dataset versions a node opens to scan: one per executed,
/// non-empty scan partition. Can be told to refuse every open, or to delay
/// it.
#[derive(Debug)]
struct CountingOpener {
    inner: LanceDatasetOpener,
    opens: AtomicUsize,
    fail: AtomicBool,
    delay_ms: AtomicU64,
}

impl CountingOpener {
    fn new() -> Self {
        Self {
            inner: LanceDatasetOpener::new(DatasetOpenerConfig::default()),
            opens: AtomicUsize::new(0),
            fail: AtomicBool::new(false),
            delay_ms: AtomicU64::new(0),
        }
    }

    fn opens(&self) -> usize {
        self.opens.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl DatasetOpener for CountingOpener {
    async fn open(&self, table: &str, reference: &VersionRef) -> Result<Arc<Dataset>> {
        self.opens.fetch_add(1, Ordering::SeqCst);
        let delay = self.delay_ms.load(Ordering::SeqCst);
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }
        if self.fail.load(Ordering::SeqCst) {
            return Err(SourceError::VersionUnavailable {
                table: table.to_string(),
                uri: reference.uri.clone(),
                version: reference.version,
                reason: "injected: storage unavailable on this worker".to_string(),
            }
            .into_datafusion());
        }
        self.inner.open(table, reference).await
    }

    async fn bind(&self, table: &str, uri: &str, version: Option<u64>) -> Result<BoundDataset> {
        self.inner.bind(table, uri, version).await
    }
}

struct Fixture {
    dir: TempDir,
}

impl Fixture {
    async fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        common::build(dir.path().join("t.lance").to_str().unwrap()).await;
        common::build_dim(dir.path().join("dim.lance").to_str().unwrap()).await;
        Self { dir }
    }

    fn engine(&self, opener: Arc<CountingOpener>) -> QueryEngine {
        let path = |name: &str| self.dir.path().join(name).to_str().unwrap().to_string();
        let directory = StaticDirectory::new()
            .with_table("generic", "t", path("t.lance"))
            .with_table("generic", "dim", path("dim.lance"));
        let config = EngineConfig {
            batch_size: 100,
            target_partitions: 2,
            ..Default::default()
        };
        QueryEngine::new(
            config,
            Arc::new(directory),
            opener,
            Arc::new(RuntimeEnv::default()),
        )
    }
}

/// Settings shared by every node of a test pool.
#[derive(Clone)]
struct PoolOptions {
    nodes: usize,
    /// Estimated seconds below which auto runs a query locally.
    single_max_estimated_seconds: f64,
    max_tasks: usize,
    max_running_queries: usize,
    /// Node `i`'s pool secret; none for nodes past the end.
    secrets: Vec<&'static str>,
}

impl Default for PoolOptions {
    fn default() -> Self {
        Self {
            nodes: 2,
            single_max_estimated_seconds: 600.0,
            max_tasks: 256,
            max_running_queries: 4,
            secrets: Vec::new(),
        }
    }
}

struct Node {
    id: String,
    base: String,
    service: QueryService,
    opener: Arc<CountingOpener>,
    http: tokio::task::JoinHandle<()>,
}

impl Drop for Node {
    fn drop(&mut self) {
        self.http.abort();
    }
}

struct Pool {
    nodes: Vec<Node>,
    members: Vec<PoolMember>,
    client: reqwest::Client,
    /// Keeps the tables alive.
    _fixture: Fixture,
}

fn service_config(id: &str, options: &PoolOptions) -> ServiceConfig {
    let mut config = ServiceConfig::new(id);
    config.maintenance_interval = Duration::from_millis(20);
    config.max_running_queries = options.max_running_queries;
    config.result_buffer_batches = 2;
    config.ndjson_rows_per_record = 64;
    config.routing.single_max_estimated_seconds = options.single_max_estimated_seconds;
    config.routing.streaming_max_estimated_seconds = options.single_max_estimated_seconds * 10.0;
    // Tiny reference throughputs make the fixture's scans "large".
    config.routing.reference.scan_bytes_per_second = 1.0;
    config.routing.reference.operator_rows_per_second = 1.0;
    config
}

fn pool_config(members: &[PoolMember], secret: Option<&str>) -> PoolConfig {
    let mut config = PoolConfig::new(members.to_vec());
    config.secret = secret.map(|secret| PoolSecret::new(secret).unwrap());
    config.probe_interval = Duration::from_millis(100);
    config.probe_timeout = Duration::from_millis(1000);
    config.connect_timeout = Duration::from_millis(500);
    config
}

fn streaming_config() -> StreamingConfig {
    let mut config = StreamingConfig::default();
    // One byte per task: every multi-fragment scan asks for one task per
    // fragment, which the planner caps at the ready member count.
    config.scan.bytes_per_task = 1;
    config
}

async fn start_node(
    fixture: &Fixture,
    members: &[PoolMember],
    index: usize,
    http: tokio::net::TcpListener,
    worker: std::net::TcpListener,
    options: &PoolOptions,
) -> Node {
    let id = members[index].node_id.clone();
    let opener = Arc::new(CountingOpener::new());
    let secret = options.secrets.get(index).copied();
    let pool = NodePool::new(&id, PROTOCOL_VERSION, pool_config(members, secret)).unwrap();
    let setup = PoolSetup {
        pool,
        worker: WorkerConfig {
            max_tasks: options.max_tasks,
            ..Default::default()
        },
        streaming: streaming_config(),
        listener: worker,
    };
    let runtime = QueryRuntime::dedicated(&format!("pool-{id}"), 2).unwrap();
    let service = QueryService::with_pool(
        fixture.engine(Arc::clone(&opener)),
        runtime,
        service_config(&id, options),
        setup,
    )
    .unwrap();
    let base = format!("http://{}", http.local_addr().unwrap());
    let app = lance_context_query::http::router::<()>(service.clone());
    let http = tokio::spawn(async move {
        axum::serve(http, app).await.unwrap();
    });
    Node {
        id,
        base,
        service,
        opener,
        http,
    }
}

impl Pool {
    async fn start(options: PoolOptions) -> Self {
        let pool = Self::start_unconverged(options).await;
        pool.wait_until_ready(pool.nodes.len()).await;
        pool
    }

    /// Start without waiting for the members to see each other.
    async fn start_unconverged(options: PoolOptions) -> Self {
        let fixture = Fixture::new().await;
        let mut http = Vec::new();
        let mut workers = Vec::new();
        let mut members = Vec::new();
        for index in 0..options.nodes {
            let http_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let worker_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            members.push(
                PoolMember::parse(&format!(
                    "node-{index}=http://{},http://{}",
                    http_listener.local_addr().unwrap(),
                    worker_listener.local_addr().unwrap()
                ))
                .unwrap(),
            );
            http.push(http_listener);
            workers.push(worker_listener);
        }
        let mut nodes = Vec::new();
        for (index, (http, worker)) in http.into_iter().zip(workers).enumerate() {
            nodes.push(start_node(&fixture, &members, index, http, worker, &options).await);
        }
        Self {
            nodes,
            members,
            client: reqwest::Client::new(),
            _fixture: fixture,
        }
    }

    /// Waits until no node runs a task: a task's slot is returned when its
    /// coordinator stream closes, which follows the query's end closely.
    async fn wait_until_idle(&self) {
        for node in &self.nodes {
            let start = Instant::now();
            while node.service.running_tasks() > 0 {
                assert!(
                    start.elapsed() < Duration::from_secs(10),
                    "node {} kept {} tasks",
                    node.id,
                    node.service.running_tasks()
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
    }

    /// Wait until every live node sees `ready` members ready.
    async fn wait_until_ready(&self, ready: usize) {
        let start = Instant::now();
        loop {
            let counts: Vec<usize> = self
                .nodes
                .iter()
                .map(|node| {
                    node.service
                        .pool_status()
                        .iter()
                        .filter(|member| member.state == MemberState::Ready)
                        .count()
                })
                .collect();
            if counts.iter().all(|count| *count == ready) {
                return;
            }
            assert!(
                start.elapsed() < Duration::from_secs(20),
                "pool did not converge to {ready} ready members: {counts:?}"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    fn node(&self, id: &str) -> &Node {
        self.nodes.iter().find(|node| node.id == id).unwrap()
    }
}

fn request(sql: &str, execution: ExecutionMode) -> SubmitRequest {
    SubmitRequest {
        query: QueryRequest {
            sql: sql.to_string(),
            ..Default::default()
        },
        execution,
        timeout: Some(Duration::from_secs(60)),
        ..Default::default()
    }
}

/// Run `sql` on `node` and return the final status and the rows.
async fn run(
    node: &Node,
    sql: &str,
    execution: ExecutionMode,
) -> std::result::Result<
    (QueryInfo, Vec<arrow_array::RecordBatch>),
    lance_context_query::error::QueryError,
> {
    let info = node.service.submit(request(sql, execution)).await?;
    let (done, batches) = node
        .service
        .collect(&info.query_id, 1_000_000, 1 << 30)
        .await?;
    // The decision is fixed at submission.
    assert_eq!(done.execution, info.execution);
    Ok((info, batches))
}

async fn reference(sql: &str) -> Vec<arrow_array::RecordBatch> {
    common::reference_context("t")
        .sql(sql)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn small_queries_stay_local_and_large_ones_distribute_from_any_node() {
    // dim (one small fragment) estimates below the threshold; t's scans
    // (15 fragments, tens of KiB) estimate far above it.
    let pool = Pool::start(PoolOptions {
        single_max_estimated_seconds: 5_000.0,
        ..Default::default()
    })
    .await;
    let small = "SELECT k, label FROM dim WHERE weight > 1.0";
    let large = "SELECT k, count(*), sum(v), min(s), max(d) FROM t GROUP BY k";
    for receiver in &pool.nodes {
        let before: Vec<usize> = pool.nodes.iter().map(|node| node.opener.opens()).collect();
        let (info, actual) = run(receiver, small, ExecutionMode::Auto).await.unwrap();
        assert_eq!(info.execution.mode, Backend::Single, "{:?}", info.execution);
        assert!(info.execution.distribution.is_none());
        let seconds = info
            .execution
            .estimate
            .as_ref()
            .unwrap()
            .single_node_seconds
            .unwrap();
        assert!(seconds < 5_000.0, "{seconds}");
        assert_eq!(
            common::row_multiset(&actual),
            common::row_multiset(&reference(small).await)
        );
        // Only the receiving node read data.
        for (node, before) in pool.nodes.iter().zip(&before) {
            let read = node.opener.opens() - before;
            if node.id == receiver.id {
                assert!(read > 0);
            } else {
                assert_eq!(read, 0, "node {} ran a task for a local query", node.id);
            }
        }

        let before: Vec<usize> = pool.nodes.iter().map(|node| node.opener.opens()).collect();
        let (info, actual) = run(receiver, large, ExecutionMode::Auto).await.unwrap();
        assert_eq!(
            info.execution.mode,
            Backend::Streaming,
            "{:?}",
            info.execution
        );
        assert!(
            info.execution.reason.contains("at or above"),
            "{}",
            info.execution.reason
        );
        let distribution = info.execution.distribution.as_ref().unwrap();
        assert!(distribution.distributed, "{distribution:?}");
        assert_eq!(distribution.ready_workers, 2);
        assert!(
            distribution.stages.iter().any(|stage| stage.tasks == 2),
            "{distribution:?}"
        );
        assert_eq!(
            common::row_multiset(&actual),
            common::row_multiset(&reference(large).await)
        );
        // Both nodes scanned part of the table.
        for (node, before) in pool.nodes.iter().zip(&before) {
            assert!(
                node.opener.opens() > *before,
                "node {} ran no task for a distributed query received by {}",
                node.id,
                receiver.id
            );
        }
    }
    // No task outlives its query.
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forced_streaming_matches_single_and_the_reference() {
    let pool = Pool::start(PoolOptions::default()).await;
    let receiver = &pool.nodes[1];
    let queries = common::UNORDERED.iter().chain(common::JOINS);
    let mut distributed = 0;
    for sql in queries {
        let expected = common::row_multiset(&reference(sql).await);
        let (info, single) = run(receiver, sql, ExecutionMode::Single).await.unwrap();
        assert_eq!(info.execution.mode, Backend::Single);
        assert_eq!(common::row_multiset(&single), expected, "single: {sql}");
        let (info, streaming) = run(receiver, sql, ExecutionMode::Streaming)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        assert_eq!(info.execution.mode, Backend::Streaming);
        assert_eq!(info.execution.reason, "streaming execution was requested");
        if info.execution.distribution.as_ref().unwrap().distributed {
            distributed += 1;
        }
        assert_eq!(
            common::row_multiset(&streaming),
            expected,
            "streaming: {sql}"
        );
    }
    assert!(
        distributed >= 20,
        "only {distributed} queries were distributed"
    );
    for sql in common::ORDERED {
        let expected = common::rendered_rows(&reference(sql).await);
        let (_, streaming) = run(receiver, sql, ExecutionMode::Streaming).await.unwrap();
        assert_eq!(
            common::rendered_rows(&streaming),
            expected,
            "ordered: {sql}"
        );
    }
    // Metadata statements cannot be forced into streaming mode.
    let error = run(receiver, "SHOW TABLES", ExecutionMode::Streaming)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::UnsupportedMode);
}

impl Pool {
    fn url(&self, node: &str, path: &str) -> String {
        format!("{}{path}", self.node(node).base)
    }

    async fn get(
        &self,
        node: &str,
        path: &str,
    ) -> (StatusCode, reqwest::header::HeaderMap, String) {
        let response = self.client.get(self.url(node, path)).send().await.unwrap();
        let status = response.status();
        let headers = response.headers().clone();
        (status, headers, response.text().await.unwrap())
    }
}

fn error_code(body: &str) -> String {
    let value: Value = serde_json::from_str(body).unwrap_or_else(|_| panic!("not JSON: {body}"));
    value["error"]["code"]
        .as_str()
        .unwrap_or_default()
        .to_string()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failing_worker_fails_the_query_explicitly() {
    let pool = Pool::start(PoolOptions::default()).await;
    pool.nodes[1].opener.fail.store(true, Ordering::SeqCst);
    let sql = "SELECT k, sum(v) FROM t GROUP BY k";
    let error = run(&pool.nodes[0], sql, ExecutionMode::Streaming)
        .await
        .unwrap_err();
    assert!(
        error
            .message
            .contains("injected: storage unavailable on this worker"),
        "{error:?}"
    );
    assert!(pool.nodes[1].opener.opens() > 0);
    // A local query on the same node is unaffected.
    let (info, _) = run(&pool.nodes[0], sql, ExecutionMode::Single)
        .await
        .unwrap();
    assert_eq!(info.execution.mode, Backend::Single);
    // NDJSON readers see a final error record.
    let info = pool.nodes[0]
        .service
        .submit(request(sql, ExecutionMode::Streaming))
        .await
        .unwrap();
    let (status, _, body) = pool
        .get(
            "node-0",
            &format!("/api/v1/queries/{}/results?format=ndjson", info.query_id),
        )
        .await;
    if status == StatusCode::OK {
        let last: Value = serde_json::from_str(body.lines().last().unwrap()).unwrap();
        assert_eq!(last["type"], json!("error"), "{last}");
    } else {
        // The query failed before the results request arrived.
        assert!(!error_code(&body).is_empty(), "{body}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lost_worker_fails_queries_that_need_it() {
    let mut pool = Pool::start(PoolOptions::default()).await;
    // node-1's scans take long, so its tasks are running when it stops.
    pool.nodes[1].opener.delay_ms.store(5_000, Ordering::SeqCst);
    let sql = "SELECT k, count(*) FROM t GROUP BY k";
    let info = pool.nodes[0]
        .service
        .submit(request(sql, ExecutionMode::Streaming))
        .await
        .unwrap();
    assert!(info.execution.distribution.as_ref().unwrap().distributed);
    let start = Instant::now();
    while pool.nodes[1].opener.opens() == 0 {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "node-1 started no scan"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    // node-1's process stops without a graceful shutdown.
    let lost = pool.nodes.remove(1);
    drop(lost);

    let started = Instant::now();
    let error = pool.nodes[0]
        .service
        .collect(&info.query_id, 1_000_000, 1 << 30)
        .await
        .unwrap_err();
    // The failure is reported, not hidden behind the slow scan or a retry.
    assert!(
        started.elapsed() < Duration::from_secs(4),
        "{:?}",
        started.elapsed()
    );
    assert!(
        matches!(error.code, ErrorCode::ExecutionFailed | ErrorCode::Internal),
        "{error:?}"
    );
    let status = pool.nodes[0].service.status(&info.query_id).unwrap();
    assert_eq!(status.error.unwrap().code, error.code);

    // The surviving node stops placing tasks on the lost one and keeps
    // running queries.
    pool.wait_until_ready(1).await;
    let (info, actual) = run(&pool.nodes[0], sql, ExecutionMode::Auto).await.unwrap();
    assert_eq!(info.execution.mode, Backend::Single);
    assert!(
        info.execution.reason.contains("1 pool member(s) ready"),
        "{}",
        info.execution.reason
    );
    assert_eq!(
        common::row_multiset(&actual),
        common::row_multiset(&reference(sql).await)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_task_limit_rejects_instead_of_queueing() {
    let pool = Pool::start(PoolOptions {
        max_tasks: 1,
        ..Default::default()
    })
    .await;
    // Two stages place two tasks on each node at once.
    let sql = "SELECT a.k, count(*) FROM t a JOIN t b ON a.k = b.k GROUP BY a.k";
    let error = run(&pool.nodes[0], sql, ExecutionMode::Streaming)
        .await
        .unwrap_err();
    assert!(error.message.contains("maximum of 1 tasks"), "{error:?}");
    let rejected: u64 = pool
        .nodes
        .iter()
        .map(|node| node.service.worker_stats().unwrap().tasks_rejected)
        .sum();
    assert!(rejected > 0);
    pool.wait_until_idle().await;
    // Queries that fit still run.
    let (_, actual) = run(
        &pool.nodes[0],
        "SELECT count(*) FROM t",
        ExecutionMode::Single,
    )
    .await
    .unwrap();
    assert_eq!(
        common::rendered_rows(&actual),
        vec![common::live_count().to_string()]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelled_distributed_queries_release_their_tasks() {
    let pool = Pool::start(PoolOptions::default()).await;
    // Results are not read, so execution pauses with tasks open.
    let sql = "SELECT a.id, b.id FROM t a JOIN t b ON a.k = b.k";
    let info = pool.nodes[0]
        .service
        .submit(request(sql, ExecutionMode::Streaming))
        .await
        .unwrap();
    assert!(info.execution.distribution.as_ref().unwrap().distributed);
    let start = Instant::now();
    while pool
        .nodes
        .iter()
        .map(|node| node.service.running_tasks())
        .sum::<usize>()
        == 0
    {
        assert!(start.elapsed() < Duration::from_secs(10), "no task started");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    pool.nodes[0].service.cancel(&info.query_id).unwrap();
    pool.wait_until_idle().await;
}

const SECRET: &str = "pool-secret-0123456789";

/// A worker channel whose calls carry an `authorization` header.
#[derive(Clone)]
struct WithAuthorization {
    inner: tonic::transport::Channel,
    value: http::HeaderValue,
}

impl Service<http::Request<tonic::body::Body>> for WithAuthorization {
    type Response = http::Response<tonic::body::Body>;
    type Error = tonic::transport::Error;
    type Future = <tonic::transport::Channel as Service<http::Request<tonic::body::Body>>>::Future;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut request: http::Request<tonic::body::Body>) -> Self::Future {
        request
            .headers_mut()
            .insert(http::header::AUTHORIZATION, self.value.clone());
        self.inner.call(request)
    }
}

/// Calls a member's worker directly, carrying `authorization` if given.
async fn worker_version(member: &PoolMember, authorization: Option<&str>) -> Result<String> {
    let channel = tonic::transport::Endpoint::from_shared(member.worker_url.to_string())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut client = match authorization {
        None => create_worker_client(BoxCloneSyncChannel::new(channel)),
        Some(value) => create_worker_client(BoxCloneSyncChannel::new(WithAuthorization {
            inner: channel,
            value: http::HeaderValue::from_str(value).unwrap(),
        })),
    };
    Ok(client
        .get_worker_info(GetWorkerInfoRequest {})
        .await?
        .version)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn workers_refuse_calls_without_the_pool_secret() {
    let pool = Pool::start(PoolOptions {
        secrets: vec![SECRET, SECRET],
        ..Default::default()
    })
    .await;
    // Members with the secret distribute queries.
    let large = "SELECT k, count(*) FROM t GROUP BY k";
    let (info, actual) = run(&pool.nodes[0], large, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert!(info.execution.distribution.unwrap().distributed);
    assert_eq!(
        common::row_multiset(&actual),
        common::row_multiset(&reference(large).await)
    );
    for node in &pool.nodes {
        let stats = node.service.worker_stats().unwrap();
        assert!(stats.tasks_admitted > 0, "{}: {stats:?}", node.id);
        assert_eq!(stats.calls_refused, 0, "{}: {stats:?}", node.id);
    }

    // Anyone else is refused before any plan is read.
    let member = &pool.members[1];
    let bearer = format!("Bearer {SECRET}");
    assert_eq!(
        worker_version(member, Some(&bearer)).await.unwrap(),
        PROTOCOL_VERSION
    );
    let refused = pool.nodes[1].service.worker_stats().unwrap().calls_refused;
    for authorization in [None, Some("Bearer pool-secret-wrong-wrong"), Some(SECRET)] {
        let error = worker_version(member, authorization).await.unwrap_err();
        assert!(error.to_string().contains("query pool secret"), "{error}");
    }
    assert_eq!(
        pool.nodes[1].service.worker_stats().unwrap().calls_refused,
        refused + 3
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn members_with_another_secret_get_no_tasks() {
    let pool = Pool::start_unconverged(PoolOptions {
        secrets: vec![SECRET, "another-secret-0123456789"],
        ..Default::default()
    })
    .await;
    let start = Instant::now();
    let status = loop {
        let status = pool.nodes[0].service.pool_status();
        if status[1].state == MemberState::Incompatible && status[0].state == MemberState::Ready {
            break status;
        }
        assert!(start.elapsed() < Duration::from_secs(20), "{status:?}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert!(
        status[1].error.as_deref().unwrap().contains("secret"),
        "{status:?}"
    );
    // Auto runs locally: this node is the only one it may place tasks on.
    let large = "SELECT k, count(*) FROM t GROUP BY k";
    let before = pool.nodes[1].opener.opens();
    let (info, actual) = run(&pool.nodes[0], large, ExecutionMode::Auto)
        .await
        .unwrap();
    assert_eq!(info.execution.mode, Backend::Single);
    assert!(
        info.execution.reason.contains("1 pool member(s) ready"),
        "{}",
        info.execution.reason
    );
    assert_eq!(
        common::row_multiset(&actual),
        common::row_multiset(&reference(large).await)
    );
    assert_eq!(pool.nodes[1].opener.opens(), before);
}
