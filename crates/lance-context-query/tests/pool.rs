//! A query pool of homogeneous nodes inside one test process. Every node
//! serves the REST API and a worker endpoint on loopback, probes the other
//! members, and can own queries and run tasks for the other nodes' queries.
//!
//! Covers: automatic routing (small queries stay local, large ones are
//! distributed whichever node receives them), forced modes, results equal to
//! the in-memory reference, tasks on every node, forwarding of status,
//! results and cancellation to the owner, owner loss, worker failures and
//! loss, the per-node task limit, task cleanup after cancellation, and
//! draining members; for
//! staged (`scales`) execution, results, statistics, retries of failed and
//! lost tasks, and the removal of intermediate outputs.

mod common;

#[path = "pool_storage_quota/mod.rs"]
mod storage_quota;

#[path = "pool_multipartition/mod.rs"]
mod multipartition;

#[path = "pool_retention/mod.rs"]
mod retention;

#[path = "pool_stage_cache/mod.rs"]
mod stage_cache;

#[path = "pool_timestamps/mod.rs"]
mod timestamps;

#[path = "pool_contract_matrix/mod.rs"]
mod contract_matrix;
#[path = "pool_exchange_codec/mod.rs"]
mod exchange_codec;
#[path = "pool_range_windows/mod.rs"]
mod range_windows;

#[path = "pool_fallback/mod.rs"]
mod fallback;

#[path = "pool_session/mod.rs"]
mod session;

#[path = "pool_routing/mod.rs"]
mod routing;

#[path = "pool_stage_memory/mod.rs"]
mod stage_memory;

#[path = "pool_topology/mod.rs"]
mod topology;

#[path = "pool_cpus/mod.rs"]
mod cpus;

#[path = "pool_build/mod.rs"]
mod build;

#[path = "pool_join_order/mod.rs"]
mod join_order;

#[path = "pool_partitions/mod.rs"]
mod partitions;

#[path = "pool_repeated_builds/mod.rs"]
mod repeated_builds;

#[path = "pool_source_cleanup/mod.rs"]
mod source_cleanup;

#[path = "pool_progress/mod.rs"]
mod progress;

#[path = "pool_semantic/mod.rs"]
mod semantic;
#[path = "pool_tpcds/mod.rs"]
mod tpcds;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::Result;
use datafusion::execution::memory_pool::{TrackConsumersPool, UnboundedMemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::grpc::{create_worker_client, BoxCloneSyncChannel};
use datafusion_distributed::GetWorkerInfoRequest;
use lance::dataset::NewColumnTransform;
use lance::Dataset;
use lance_context_query::catalog::StaticDirectory;
use lance_context_query::distributed::LanceDistributedConfig;
use lance_context_query::engine::{EngineConfig, QueryEngine, QueryRequest, VersionPin};
use lance_context_query::error::{ErrorCode, QueryError, SourceError};
use lance_context_query::history::{
    EventKind, HistoryConfig, Outcome, SeriesConfig, TaskMissing, TaskStatus, SERIES_VERSION,
};
use lance_context_query::pool::{
    MemberState, NodePool, PoolConfig, PoolMember, PoolSecret, PROTOCOL_VERSION,
};
use lance_context_query::resources::{CpuGroup, CpuShare};
use lance_context_query::scales::{
    AttemptId, FaultInjector, FaultRates, InjectedFaults, PartitionObject, ScalesConfig,
    SeededFaults, StageManifest, LATE_WRITE_GRACE,
};
use lance_context_query::service::{
    new_instance_id, Backend, ExchangeStats, ExecutionMode, NodeState, PoolSetup, QueryId,
    QueryInfo, QueryRuntime, QueryService, QueryState, RaceConfig, RaceMode, RaceState,
    ServiceConfig, StageStats, StreamingConfig, SubmitRequest,
};
use lance_context_query::source::{
    BoundDataset, DatasetOpener, DatasetOpenerConfig, LanceDatasetOpener, VersionRef,
};
use lance_context_query::worker::WorkerConfig;
use lance_core::memory::{NativeMemoryKind, NativeMemoryPool};
use reqwest::StatusCode;
use serde_json::{json, Value};
use tempfile::TempDir;
use tonic::codegen::{http, Context, Poll, Service};

const ENDLESS: &str = "SELECT value FROM generate_series(1, 1000000000000)";

/// Counts the dataset versions a node opens to scan: one per executed,
/// non-empty scan partition. Can be told to refuse every open, to fail the
/// next opens as a worker out of memory would, to delay opens, or to bind
/// versions whose manifests record no data file sizes.
#[derive(Debug)]
struct CountingOpener {
    inner: LanceDatasetOpener,
    opens: AtomicUsize,
    fail: AtomicBool,
    exhausted: AtomicUsize,
    delay_ms: AtomicU64,
    /// Bind versions as a manifest without stored file sizes describes
    /// them: the planned scans' sizes, and the query's estimate, are
    /// unknown. Scans read the same data.
    sizeless: AtomicBool,
}

impl CountingOpener {
    fn new() -> Self {
        Self {
            inner: LanceDatasetOpener::new(DatasetOpenerConfig::default()),
            opens: AtomicUsize::new(0),
            fail: AtomicBool::new(false),
            exhausted: AtomicUsize::new(0),
            delay_ms: AtomicU64::new(0),
            sizeless: AtomicBool::new(false),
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
        let mut left = self.exhausted.load(Ordering::SeqCst);
        let exhausted = loop {
            if left == 0 {
                break false;
            }
            match self.exhausted.compare_exchange(
                left,
                left - 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => break true,
                Err(current) => left = current,
            }
        };
        if exhausted {
            return Err(datafusion::error::DataFusionError::ResourcesExhausted(
                "injected: this worker is out of memory".to_string(),
            ));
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
        let bound = self.inner.bind(table, uri, version).await?;
        if !self.sizeless.load(Ordering::SeqCst) {
            return Ok(bound);
        }
        Ok(BoundDataset::new(
            uri,
            Arc::new(without_file_sizes(uri, &bound.dataset).await),
        ))
    }

    fn scan_io_buffer_bytes(&self) -> Option<u64> {
        self.inner.scan_io_buffer_bytes()
    }
}

/// `dataset`'s version as a manifest that records no data file sizes (as
/// Lance wrote before it stored them) describes it.
async fn without_file_sizes(uri: &str, dataset: &Dataset) -> Dataset {
    use prost::Message;
    let mut manifest = dataset.manifest().clone();
    manifest.fragments = Arc::new(
        manifest
            .fragments
            .iter()
            .map(|fragment| {
                let mut fragment = fragment.clone();
                for file in &mut fragment.files {
                    file.file_size_bytes = lance_io::utils::CachedFileSize::unknown();
                }
                fragment
            })
            .collect(),
    );
    let encoded = lance_table::format::pb::Manifest::from(&manifest).encode_to_vec();
    lance::dataset::builder::DatasetBuilder::from_uri(uri)
        .with_serialized_manifest(&encoded)
        .unwrap()
        .load()
        .await
        .unwrap()
}

struct Fixture {
    dir: TempDir,
}

impl Fixture {
    async fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        common::build(dir.path().join("t.lance").to_str().unwrap()).await;
        common::build_dim(dir.path().join("dim.lance").to_str().unwrap()).await;
        common::build_float_keys(dir.path()).await;
        Self { dir }
    }

    /// An engine over the fixture's tables and `tables` (names and URIs),
    /// and the operator memory pool it runs in. `join_collect_max_bytes`
    /// replaces the engine's default; 0 partitions every hash join that can
    /// be, whatever its rows.
    #[allow(clippy::too_many_arguments)]
    fn engine(
        &self,
        opener: Arc<CountingOpener>,
        query_memory_limit: Option<usize>,
        target_partitions: usize,
        join_collect_max_bytes: Option<usize>,
        runtime_filters: bool,
        time_zone: Option<&str>,
        tables: &[(String, String)],
    ) -> (QueryEngine, TrackedMemory) {
        let path = |name: &str| self.dir.path().join(name).to_str().unwrap().to_string();
        let directory = StaticDirectory::new()
            .with_table("generic", "t", path("t.lance"))
            .with_table("generic", "dim", path("dim.lance"))
            .with_table("generic", "fk", path("fk.lance"))
            .with_table("generic", "fz", path("fz.lance"));
        let directory = tables.iter().fold(directory, |directory, (name, uri)| {
            directory.with_table("generic", name, uri)
        });
        let mut config = EngineConfig {
            batch_size: 100,
            target_partitions,
            query_memory_limit,
            runtime_filters,
            ..Default::default()
        };
        if let Some(bytes) = join_collect_max_bytes {
            config.join_collect_max_bytes = bytes;
            if bytes == 0 {
                config.join_collect_max_rows = 0;
            }
        }
        if let Some(time_zone) = time_zone {
            config.time_zone = time_zone.to_string();
        }
        let memory = tracked_memory();
        let engine = QueryEngine::new(
            config,
            Arc::new(directory),
            opener,
            RuntimeEnvBuilder::new()
                .with_memory_pool(Arc::clone(&memory) as _)
                .build_arc()
                .unwrap(),
        );
        (engine, memory)
    }
}

/// A node's operator memory pool, which names the consumers that hold
/// memory when a test finds some held.
type TrackedMemory = Arc<TrackConsumersPool<UnboundedMemoryPool>>;

fn tracked_memory() -> TrackedMemory {
    Arc::new(TrackConsumersPool::new(
        UnboundedMemoryPool::default(),
        std::num::NonZeroUsize::new(8).unwrap(),
    ))
}

/// Settings shared by every node of a test pool.
#[derive(Clone)]
struct PoolOptions {
    registry: Option<Arc<dyn lance_context_query::pool_registration::WorkerRegistry>>,
    nodes: usize,
    target_partitions: usize,
    scan: Option<LanceDistributedConfig>,
    /// The codec of every node's streaming exchanges, when not the default.
    compression: Option<lance_context_query::service::Compression>,
    /// Estimated seconds below which auto runs a query locally.
    single_max_estimated_seconds: f64,
    /// Estimated seconds from which a query is a scales candidate (ten
    /// times the single threshold by default), and whether auto runs such
    /// candidates staged.
    streaming_max_estimated_seconds: Option<f64>,
    auto_scales: bool,
    max_tasks: usize,
    max_queued_requests: usize,
    /// Node `i`'s task limit; the shared limit applies past the end.
    task_limits: Vec<usize>,
    max_running_queries: usize,
    /// Node `i`'s per-query operator limit; none for nodes past the end.
    query_memory_limits: Vec<Option<usize>>,
    /// Node `i`'s pool secret; none for nodes past the end.
    secrets: Vec<&'static str>,
    /// Staged execution, on every node but those in `unstaged`.
    scales: Option<ScalesConfig>,
    /// Per-owner lifetimes can differ across members.
    retentions: Vec<Duration>,
    unstaged: Vec<usize>,
    history: Option<HistoryConfig>,
    /// Plan every hash join that can be partitioned as partitioned: no build
    /// input is collected (broadcast), whatever its size.
    partition_joins: bool,
    /// Whether scans take runtime filters (on by default, as in the engine).
    runtime_filters: bool,
    /// DataFusion Distributed's partial reduce (off by default, as in the
    /// server).
    partial_reduce: bool,
    /// Whether collected join inputs are broadcast to their probing tasks
    /// (on by default, as in the server).
    broadcast_joins: bool,
    /// Rows per batch of worker stages; 0 uses the query's batch size.
    shuffle_batch_size: usize,
    /// Bytes each worker connection of a streaming query buffers, when not
    /// the default (`StreamingConfig::connection_buffer_bytes`).
    connection_buffer_bytes: Option<usize>,
    /// Node `i`'s session time zone; the engine's (UTC) for nodes past the
    /// end.
    time_zones: Vec<&'static str>,
    /// Which `auto` queries race two modes (none by default).
    race: RaceConfig,
    /// How often members probe each other, when not the harness's 100 ms.
    probe_interval: Option<Duration>,
    /// The mode auto selects for queries it cannot estimate; the routing
    /// default (single) when `None`.
    unknown_estimate: Option<Backend>,
    /// Stage task caps a streaming query's topology is chosen among, when
    /// not the routing default.
    topology_candidates: Option<usize>,
    /// Node `i`'s CPU report; none for nodes past the end.
    cpus: Vec<Option<CpuShare>>,
    /// Whether routing prices the CPUs members share, when not the routing
    /// default.
    shared_cpus: Option<bool>,
    /// Plans of a streaming query's hash joins its build strategy is chosen
    /// among, when not the routing default.
    build_candidates: Option<usize>,
    /// The engine's `join_collect_max_bytes`, when not its default (and
    /// `partition_joins` is off).
    join_collect_max_bytes: Option<usize>,
    /// Orders a streaming query's trees of inner joins are chosen among,
    /// when not the routing default.
    order_candidates: Option<usize>,
    /// Whether streaming tasks on members that share CPUs plan with the
    /// partitions granted to them, when not the routing default.
    granted_partitions: Option<bool>,
    /// The most tasks one stage of a streaming query runs
    /// (`SQL_STAGE_MAX_TASKS`), when not one per ready member.
    max_tasks_per_stage: Option<usize>,
    /// The reference node's network bytes per second, when not its default.
    network_bytes_per_second: Option<f64>,
    /// Tables every node's catalog holds besides the fixture's, by name and
    /// URI.
    tables: Vec<(String, String)>,
}

impl Default for PoolOptions {
    fn default() -> Self {
        Self {
            registry: None,
            nodes: 2,
            target_partitions: 2,
            scan: None,
            compression: None,
            single_max_estimated_seconds: 600.0,
            streaming_max_estimated_seconds: None,
            auto_scales: false,
            max_tasks: 256,
            max_queued_requests: 64,
            task_limits: Vec::new(),
            max_running_queries: 4,
            query_memory_limits: Vec::new(),
            secrets: Vec::new(),
            scales: None,
            retentions: Vec::new(),
            unstaged: Vec::new(),
            history: None,
            partition_joins: false,
            runtime_filters: true,
            partial_reduce: false,
            broadcast_joins: true,
            shuffle_batch_size: 0,
            connection_buffer_bytes: None,
            time_zones: Vec::new(),
            race: RaceConfig::default(),
            probe_interval: None,
            unknown_estimate: None,
            topology_candidates: None,
            cpus: Vec::new(),
            shared_cpus: None,
            build_candidates: None,
            join_collect_max_bytes: None,
            network_bytes_per_second: None,
            order_candidates: None,
            granted_partitions: None,
            max_tasks_per_stage: None,
            tables: Vec::new(),
        }
    }
}

struct Node {
    id: String,
    base: String,
    service: QueryService,
    opener: Arc<CountingOpener>,
    memory: TrackedMemory,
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
    options: PoolOptions,
    client: reqwest::Client,
    fixture: Fixture,
}

fn service_config(id: &str, options: &PoolOptions) -> ServiceConfig {
    let mut config = ServiceConfig::new(id);
    config.maintenance_interval = Duration::from_millis(20);
    config.max_running_queries = options.max_running_queries;
    config.result_buffer_batches = 2;
    config.ndjson_rows_per_record = 64;
    config.routing.single_max_estimated_seconds = options.single_max_estimated_seconds;
    config.routing.streaming_max_estimated_seconds = options
        .streaming_max_estimated_seconds
        .unwrap_or(options.single_max_estimated_seconds * 10.0);
    config.routing.auto_scales = options.auto_scales;
    if let Some(fallback) = options.unknown_estimate {
        config.routing.unknown_estimate = fallback;
    }
    if let Some(shared) = options.shared_cpus {
        config.routing.shared_cpus = shared;
    }
    if let Some(candidates) = options.topology_candidates {
        config.routing.topology_candidates = candidates;
    }
    if let Some(candidates) = options.build_candidates {
        config.routing.build_candidates = candidates;
    }
    if let Some(candidates) = options.order_candidates {
        config.routing.order_candidates = candidates;
    }
    if let Some(granted) = options.granted_partitions {
        config.routing.granted_partitions = granted;
    }
    if let Some(network) = options.network_bytes_per_second {
        config.routing.reference.network_bytes_per_second = network;
    }
    // Tiny reference throughputs make the fixture's scans "large".
    config.routing.reference.scan_bytes_per_second = 1.0;
    config.routing.reference.operator_rows_per_second = 1.0;
    config.history.clone_from(&options.history);
    config.race = options.race.clone();
    config
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn history_preserves_all_modes_stage_lineage_and_task_retry_attempts() {
    let history_dir = tempfile::tempdir().unwrap();
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        history: Some(HistoryConfig::new(history_dir.path())),
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let sql = "SELECT k, count(*), sum(v) FROM t GROUP BY k ORDER BY k";
    let expected = reference(sql).await;
    for (owner, receiver) in pool.nodes.iter().enumerate() {
        for mode in [
            ExecutionMode::Single,
            ExecutionMode::Streaming,
            ExecutionMode::Scales,
        ] {
            let (info, rows) = run(receiver, sql, mode)
                .await
                .unwrap_or_else(|error| panic!("owner {owner}, mode {mode:?}: {error}"));
            assert_eq!(common::row_multiset(&rows), common::row_multiset(&expected));
            let history = receiver
                .service
                .query_history(&info.query_id)
                .await
                .unwrap();
            assert_eq!(history.summary.outcome, Outcome::Succeeded);
            assert_eq!(history.summary.delivery, "delivered");
            assert_eq!(history.summary.mode, info.execution.mode);
            assert_eq!(
                history.bindings,
                serde_json::to_value(&info.bindings).unwrap()
            );
            // Read the expected counters through the same JSON boundary:
            // parsing a persisted f64 timing may differ by one ULP from the
            // original binary value. Integer counters remain exact.
            let expected_stats: Value =
                serde_json::from_slice(&serde_json::to_vec(&info.stats).unwrap()).unwrap();
            assert_eq!(history.stats, expected_stats);
            assert!(!history.initial_plan.nodes.is_empty());
            let final_plan = history.final_plan.as_ref().unwrap();
            assert!(!final_plan.nodes.is_empty());
            let ids: std::collections::BTreeSet<_> = final_plan
                .stages
                .iter()
                .filter_map(|stage| stage.stage)
                .collect();
            assert!(final_plan
                .stages
                .iter()
                .flat_map(|stage| &stage.inputs)
                .all(|id| ids.contains(id)));
            if mode != ExecutionMode::Single {
                assert!(info.stats.remote_execution_tasks > 0);
                assert!(!history.tasks.is_empty());
                assert!(history
                    .tasks
                    .iter()
                    .any(|task| task.output_rows.is_some_and(|rows| rows > 0)));
                assert!(final_plan.stages.len() >= history.initial_plan.stages.len());
                if mode == ExecutionMode::Scales {
                    assert!(history
                        .events
                        .iter()
                        .any(|event| event.kind == EventKind::StageCommitted));
                    assert!(history.tasks.iter().all(|task| task.attempt.is_some()));
                    assert!(history
                        .tasks
                        .iter()
                        .any(|task| task.compute_nanos.is_some_and(|value| value > 0)));
                    assert!(history.tasks.iter().any(|task| task.spill_bytes.is_some()));
                    // Workers and builds are measured for streaming tasks only.
                    assert!(
                        history
                            .tasks
                            .iter()
                            .all(|task| task.worker.is_none() && task.builds.is_none()),
                        "{:?}",
                        history.tasks
                    );
                }
                if mode == ExecutionMode::Streaming {
                    // Each streaming task says what it sent and what encoding
                    // and sending it took, and which worker ran it; the
                    // network boundaries of the plan say what their readers
                    // received.
                    assert!(
                        history
                            .tasks
                            .iter()
                            .all(|task| task.exchange_bytes.is_some()
                                && task.encode_nanos.is_some()
                                && task.send_wait_nanos.is_some()
                                && task.worker.is_some()),
                        "{:?}",
                        history.tasks
                    );
                    assert!(
                        history
                            .tasks
                            .iter()
                            .any(|task| task.exchange_bytes.is_some_and(|bytes| bytes > 0)),
                        "{:?}",
                        history.tasks
                    );
                    for metric in ["bytes_uncompressed", "msg_count"] {
                        assert!(
                            final_plan.nodes.iter().any(|node| node
                                .metrics
                                .get(metric)
                                .is_some_and(|value| *value > 0)),
                            "{metric}"
                        );
                    }
                }
            }
            // History uses node routing even when a different node serves it.
            let other = &pool.nodes[1 - owner];
            let response = pool
                .client
                .get(format!(
                    "{}/api/v1/queries/{}/history",
                    other.base, info.query_id
                ))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["x-lance-query-owner"], receiver.id);
            assert_eq!(response.headers()["cache-control"], "no-store");
            let forwarded: Value = response.json().await.unwrap();
            assert_eq!(forwarded["summary"]["query_id"], info.query_id);
        }
    }
    pool.nodes[1].opener.exhausted.store(1, Ordering::SeqCst);
    let (info, rows) = run(&pool.nodes[0], sql, ExecutionMode::Scales)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), common::row_multiset(&expected));
    assert!(info.stats.task_retries > 0);
    let history = pool.nodes[0]
        .service
        .query_history(&info.query_id)
        .await
        .unwrap();
    assert!(history
        .events
        .iter()
        .any(|event| event.kind == EventKind::TaskFailed
            && event.error_code == Some(ErrorCode::ResourcesExhausted)));
    assert!(history
        .events
        .iter()
        .any(|event| event.kind == EventKind::TaskRetried));
    assert!(history
        .events
        .iter()
        .filter(|event| event.kind == EventKind::TaskStarted)
        .all(|event| event.stage.is_some() && event.task.is_some() && event.attempt.is_some()));
    assert!(history
        .tasks
        .iter()
        .any(|task| task.compute_nanos.is_some_and(|value| value > 0)));
    for profile in &history.tasks {
        let same_attempt = |event: &&lance_context_query::history::HistoryEvent| {
            event.stage == Some(profile.stage)
                && event.task.map(|task| task.to_string()).as_ref() == Some(&profile.task)
                && event.attempt == profile.attempt
        };
        assert!(history
            .events
            .iter()
            .filter(same_attempt)
            .any(|event| event.kind == EventKind::TaskFinished));
        assert!(!history
            .events
            .iter()
            .filter(same_attempt)
            .any(|event| event.kind == EventKind::TaskFailed));
    }
    let text = serde_json::to_string(&history).unwrap();
    assert!(!text.contains("injected:"));
    assert!(!text.contains(history_dir.path().to_str().unwrap()));
    assert!(!text.contains(intermediate.path().to_str().unwrap()));
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn history_marks_omitted_distributed_task_profiles() {
    let history_dir = tempfile::tempdir().unwrap();
    let intermediate = tempfile::tempdir().unwrap();
    let mut history = HistoryConfig::new(history_dir.path());
    history.max_task_profiles = 1;
    let pool = Pool::start(PoolOptions {
        history: Some(history),
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    for mode in [ExecutionMode::Streaming, ExecutionMode::Scales] {
        let (info, _) = run(
            &pool.nodes[0],
            "SELECT k, count(*) FROM t GROUP BY k ORDER BY k",
            mode,
        )
        .await
        .unwrap();
        assert!(info.stats.execution_tasks > 1);
        let history = pool.nodes[0]
            .service
            .query_history(&info.query_id)
            .await
            .unwrap();
        assert_eq!(history.tasks.len(), 1);
        assert!(history.truncated);
    }
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn history_samples_staged_task_attempts_where_they_run() {
    let history_dir = tempfile::tempdir().unwrap();
    let intermediate = tempfile::tempdir().unwrap();
    let mut history = HistoryConfig::new(history_dir.path());
    history.samples = Some(SeriesConfig::new(Duration::from_millis(100)));
    let pool = Pool::start(PoolOptions {
        history: Some(history),
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let sql = "SELECT k, count(*), sum(v) FROM t GROUP BY k ORDER BY k";
    let expected = reference(sql).await;
    // One attempt on the member fails, and its task runs again.
    pool.nodes[1].opener.exhausted.store(1, Ordering::SeqCst);
    let mut submitted = request(sql, ExecutionMode::Scales);
    submitted.history_samples = true;
    let (info, rows) = run_request(&pool.nodes[0], submitted).await.unwrap();
    assert_eq!(common::row_multiset(&rows), common::row_multiset(&expected));
    assert!(info.stats.task_retries > 0);
    let (_, outcome, block) = pool.nodes[0]
        .service
        .query_series(&info.query_id)
        .await
        .unwrap();
    assert_eq!(outcome, Outcome::Succeeded);
    assert_eq!(block.version, SERIES_VERSION);
    let record = pool.nodes[0]
        .service
        .query_history(&info.query_id)
        .await
        .unwrap();
    // Every attempt is kept: those that reported, with the samples they took
    // where they ran, and those that failed, with why they have none.
    let reported: std::collections::BTreeSet<_> = block
        .tasks
        .iter()
        .filter(|task| task.status == TaskStatus::Succeeded)
        .map(|task| (task.stage, task.task.to_string(), task.attempt.to_string()))
        .collect();
    let profiled: std::collections::BTreeSet<_> = record
        .tasks
        .iter()
        .map(|profile| {
            let attempt = profile.attempt.clone().unwrap();
            (profile.stage, profile.task.clone(), attempt)
        })
        .collect();
    assert_eq!(reported, profiled);
    let failed: Vec<_> = block
        .tasks
        .iter()
        .filter(|task| task.status == TaskStatus::Failed)
        .collect();
    assert!(!failed.is_empty());
    assert!(failed.iter().all(|task| task.remote
        && task.series.is_none()
        && task.missing == Some(TaskMissing::AttemptFailed)));
    assert!(block
        .tasks
        .iter()
        .any(|task| task.remote && task.status == TaskStatus::Succeeded));
    for task in &block.tasks {
        assert!(task.dispatched_ms <= task.settled_ms, "{task:?}");
        if task.status == TaskStatus::Succeeded {
            assert_eq!(task.missing, None, "{task:?}");
            let series = task.series.as_ref().unwrap();
            assert_eq!(series.plans.len(), 1);
            assert!(!series.plans[0].nodes.is_empty());
            assert!(!series.samples.is_empty(), "{task:?}");
        }
    }
    assert!(block
        .tasks
        .iter()
        .filter_map(|task| task.series.as_ref())
        .flat_map(|series| &series.samples)
        .flat_map(|sample| &sample.ops)
        .any(|op| op.1.is_some_and(|rows| rows > 0)
            && op.2.is_some_and(|bytes| bytes > 0)
            && op.3.is_some_and(|batches| batches > 0)));
    // Staged attempts send nothing over DataFusion Distributed's network.
    assert!(block
        .tasks
        .iter()
        .filter_map(|task| task.series.as_ref())
        .flat_map(|series| &series.samples)
        .all(|sample| sample.sent.is_none()));
    // The export lists each attempt after the owner's lines.
    let lines = block.lines(&info.query_id, outcome, true);
    let attempts = lines.iter().filter(|line| line["type"] == "task").count();
    assert_eq!(attempts, block.tasks.len());
    assert!(lines.iter().any(|line| line["type"] == "task_sample"));
    assert_eq!(lines.last().unwrap()["tasks"], block.tasks.len());
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn history_samples_streaming_tasks_where_they_run() {
    let history_dir = tempfile::tempdir().unwrap();
    let mut history = HistoryConfig::new(history_dir.path());
    history.samples = Some(SeriesConfig::new(Duration::from_millis(100)));
    let pool = Pool::start(PoolOptions {
        history: Some(history),
        ..Default::default()
    })
    .await;
    let sql = "SELECT k, count(*), sum(v) FROM t GROUP BY k ORDER BY k";
    let expected = reference(sql).await;
    let mut submitted = request(sql, ExecutionMode::Streaming);
    submitted.history_samples = true;
    let (info, rows) = run_request(&pool.nodes[0], submitted).await.unwrap();
    assert_eq!(common::row_multiset(&rows), common::row_multiset(&expected));
    assert_ran_distributed(&info);
    let (_, outcome, block) = pool.nodes[0]
        .service
        .query_series(&info.query_id)
        .await
        .unwrap();
    assert_eq!(outcome, Outcome::Succeeded);
    assert!(block.tasks.is_empty(), "{:?}", block.tasks);
    // Every task the owner registered is kept once, with the samples its
    // member took where it ran: the owner's tasks and the other member's.
    let distribution = info.execution.distribution.as_ref().unwrap();
    let mut planned: Vec<(usize, usize, usize)> = distribution
        .stages
        .iter()
        .flat_map(|stage| (0..stage.tasks).map(move |task| (stage.stage, task, stage.tasks)))
        .collect();
    let mut sampled: Vec<(usize, usize, usize)> = block
        .streaming
        .iter()
        .map(|task| (task.stage, task.task, task.tasks))
        .collect();
    planned.sort_unstable();
    sampled.sort_unstable();
    assert_eq!(sampled, planned);
    assert!(block.streaming.iter().any(|task| task.remote));
    assert!(block.streaming.iter().any(|task| !task.remote));
    for task in &block.streaming {
        assert!(task.dispatched_ms <= task.settled_ms, "{task:?}");
        assert_eq!(task.missing, None, "{task:?}");
        let series = task.series.as_ref().unwrap();
        assert_eq!(series.plans.len(), 1, "{task:?}");
        assert!(!series.plans[0].nodes.is_empty(), "{task:?}");
        // At least the last sample, taken when the task ended (or when its
        // member gave its samples).
        assert!(!series.samples.is_empty(), "{task:?}");
    }
    assert!(block
        .streaming
        .iter()
        .filter_map(|task| task.series.as_ref())
        .flat_map(|series| &series.samples)
        .flat_map(|sample| &sample.ops)
        .any(|op| op.1.is_some_and(|rows| rows > 0)));
    // A task that reads another stage's output from another member counts
    // what it received, decoded and waited for.
    assert!(block
        .streaming
        .iter()
        .filter_map(|task| task.series.as_ref())
        .flat_map(|series| &series.samples)
        .flat_map(|sample| &sample.exchanges)
        .any(|exchange| exchange.1.is_some_and(|bytes| bytes > 0)
            && exchange.3.is_some()
            && exchange.5.is_some()));
    // A task whose partitions a task on another member reads counts what it
    // sent; the owner's samples have none.
    assert!(block
        .streaming
        .iter()
        .filter_map(|task| task.series.as_ref())
        .flat_map(|series| &series.samples)
        .filter_map(|sample| sample.sent)
        .any(|sent| sent.0 > 0));
    assert!(block.samples.iter().all(|sample| sample.sent.is_none()));
    // A stage below the head feeds the next one through the repartition its
    // member runs as a copy of its own, which the samples name.
    assert!(block
        .streaming
        .iter()
        .any(|task| task.head.as_deref() == Some("RepartitionExec")));
    // The export lists each task after the owner's lines.
    let lines = block.lines(&info.query_id, outcome, true);
    let tasks = lines
        .iter()
        .filter(|line| line["type"] == "task" && line["kind"] == "streaming")
        .count();
    assert_eq!(tasks, block.streaming.len());
    assert!(lines
        .iter()
        .any(|line| line["type"] == "task_sample" && line["kind"] == "streaming"));
    let footer = lines.last().unwrap();
    assert_eq!(footer["tasks"], block.streaming.len());
    assert_eq!(footer["streaming_tasks"], block.streaming.len());
    // A query that did not ask for samples registers its tasks as before.
    let (info, rows) = run(&pool.nodes[0], sql, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), common::row_multiset(&expected));
    assert_ran_distributed(&info);
    pool.wait_until_idle().await;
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
    let mut config = pool_config(members, secret);
    if let Some(interval) = options.probe_interval {
        config.probe_interval = interval;
    }
    if let Some(registry) = &options.registry {
        config.members = vec![members[index].clone()];
        let mut registration =
            lance_context_query::pool_registration::RegistrationConfig::new(Arc::clone(registry));
        registration.max_members = 3;
        registration.refresh_interval = Duration::from_millis(25);
        registration.request_timeout = Duration::from_secs(1);
        config.registration = Some(registration);
    }
    let pool = NodePool::new(&id, PROTOCOL_VERSION, config).unwrap();
    let setup = PoolSetup {
        pool,
        worker: WorkerConfig {
            max_tasks: options
                .task_limits
                .get(index)
                .copied()
                .unwrap_or(options.max_tasks),
            max_queued_requests: options.max_queued_requests,
            cpus: options.cpus.get(index).copied().flatten(),
            ..Default::default()
        },
        streaming: {
            let mut config = streaming_config();
            if let Some(scan) = &options.scan {
                config.scan = scan.clone();
            }
            if let Some(compression) = options.compression {
                config.compression = compression;
            }
            config.partial_reduce = options.partial_reduce;
            config.broadcast_joins = options.broadcast_joins;
            config.shuffle_batch_size = options.shuffle_batch_size;
            if let Some(bytes) = options.connection_buffer_bytes {
                config.connection_buffer_bytes = bytes;
            }
            if let Some(limit) = options.max_tasks_per_stage {
                config.max_tasks_per_stage = limit;
            }
            config
        },
        scales: options
            .scales
            .clone()
            .filter(|_| !options.unstaged.contains(&index))
            .map(|mut config| {
                if let Some(retention) = options.retentions.get(index) {
                    config.retention = *retention;
                }
                config
            }),
        listener: worker,
    };
    let runtime = QueryRuntime::dedicated(&format!("pool-{id}"), 2).unwrap();
    let (engine, memory) = fixture.engine(
        Arc::clone(&opener),
        options.query_memory_limits.get(index).copied().flatten(),
        options.target_partitions,
        if options.partition_joins {
            Some(0)
        } else {
            options.join_collect_max_bytes
        },
        options.runtime_filters,
        options.time_zones.get(index).copied(),
        &options.tables,
    );
    let service =
        QueryService::with_pool(engine, runtime, service_config(&id, options), setup).unwrap();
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
        memory,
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
            options,
            client: reqwest::Client::new(),
            fixture,
        }
    }

    /// Waits until no node runs a task: a task's slot is returned when its
    /// coordinator stream closes, which follows the query's end closely.
    async fn wait_until_idle(&self) {
        self.wait_until_idle_within(Duration::from_secs(10)).await;
    }

    /// [`Pool::wait_until_idle`], waiting up to `bound` for each node.
    async fn wait_until_idle_within(&self, bound: Duration) {
        for node in &self.nodes {
            let start = Instant::now();
            while node.service.running_tasks() > 0
                || node
                    .service
                    .worker_stats()
                    .is_some_and(|stats| stats.reservations > 0 || stats.queued_requests > 0)
            {
                assert!(
                    start.elapsed() < bound,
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
    run_request(node, request(sql, execution)).await
}

/// Submit `submitted` on `node` and return the final status and the rows.
async fn run_request(
    node: &Node,
    submitted: SubmitRequest,
) -> std::result::Result<
    (QueryInfo, Vec<arrow_array::RecordBatch>),
    lance_context_query::error::QueryError,
> {
    let info = node.service.submit(submitted).await?;
    let (done, batches) = node
        .service
        .collect(&info.query_id, 1_000_000, 1 << 30)
        .await?;
    // The decision is fixed at submission, but for a streaming query that
    // waited for node admission: the check of its topology once admitted,
    // and the plan it was planned again with.
    let mut decided = done.execution.clone();
    if let Some(topology) = &mut decided.topology {
        if topology.admitted.take().is_some() {
            decided
                .distribution
                .clone_from(&info.execution.distribution);
        }
    }
    assert_eq!(decided, info.execution);
    assert_eq!(done.state, QueryState::Succeeded);
    Ok((done, batches))
}

/// A query that ran on its owner alone reports no tasks and no exchange.
fn assert_ran_locally(info: &QueryInfo) {
    let stats = &info.stats;
    assert_eq!(stats.execution_tasks, 0, "{stats:?}");
    assert_eq!(stats.remote_execution_tasks, 0, "{stats:?}");
    assert_eq!(stats.shuffle_bytes, Some(0), "{stats:?}");
    assert!(stats.stages.is_empty(), "{stats:?}");
    // Nothing crossed the network, in any mode: a staged plan that is not
    // distributed runs on its owner like any other and reports zeros.
    assert_eq!(stats.exchange, Some(ExchangeStats::default()), "{stats:?}");
}

/// A distributed query's statistics agree with its plan: every stage it
/// planned reports its tasks, and the stages' exchanged bytes add up.
fn assert_ran_distributed(info: &QueryInfo) {
    let stats = &info.stats;
    let distribution = info.execution.distribution.as_ref().unwrap();
    let planned: Vec<(usize, usize)> = distribution
        .stages
        .iter()
        .map(|stage| (stage.stage, stage.tasks))
        .collect();
    let reported: Vec<(usize, usize)> = stats
        .stages
        .iter()
        .map(|stage| (stage.stage, stage.tasks))
        .collect();
    assert_eq!(reported, planned, "{stats:?}");
    // Every planned task ran once. Stages of one task run on the owner; the
    // others place a task on every member.
    let tasks: usize = planned.iter().map(|(_, tasks)| tasks).sum();
    assert_eq!(stats.execution_tasks, tasks as u64, "{stats:?}");
    assert!(stats.remote_execution_tasks > 0, "{stats:?}");
    assert!(
        stats.remote_execution_tasks < stats.execution_tasks,
        "{stats:?}"
    );
    let shuffle_bytes = stats.shuffle_bytes.expect("the task metrics arrived");
    assert!(shuffle_bytes > 0, "{stats:?}");
    assert_eq!(
        stats
            .stages
            .iter()
            .map(|stage| stage.shuffle_bytes)
            .sum::<u64>(),
        shuffle_bytes
    );
    for stage in &stats.stages {
        assert!(stage.min_task_rows <= stage.max_task_rows, "{stage:?}");
        assert!(stage.max_task_rows <= stage.output_rows, "{stage:?}");
        assert_task_times(stage);
        // Streaming tasks are streams the owner does not time.
        assert_eq!(
            (stage.min_task_ms, stage.max_task_ms),
            (None, None),
            "{stage:?}"
        );
        assert_task_workers(stage);
    }
    // The tasks' metrics arrived, with the time their operators took.
    assert!(
        stats
            .stages
            .iter()
            .any(|stage| stage.task_compute_ms.is_some()),
        "{stats:?}"
    );
    assert_exchanges(info);
}

/// Every task of a streaming stage registered with a worker, and the hash
/// join tables the stage built repeat no more than they were built.
fn assert_task_workers(stage: &StageStats) {
    let workers = stage.workers.expect("every task's worker is known");
    let most = stage.max_worker_tasks.unwrap();
    assert!(
        workers >= 1 && workers <= stage.tasks && most * workers >= stage.tasks,
        "{stage:?}"
    );
    if let Some(builds) = &stage.builds {
        // A collected table built at all was built once before any repeat.
        assert!(
            builds.repeated <= builds.collected.saturating_sub(1)
                && builds.collected <= builds.builds,
            "{stage:?}"
        );
        assert!(
            builds.repeated_bytes <= builds.bytes && builds.repeated_ms <= builds.ms,
            "{stage:?}"
        );
    }
}

/// A streaming query's exchange costs agree with its exchanged bytes, over
/// the query and per stage, whichever codec it used: every message
/// consumers received was sent, and the query's numbers are its stages'.
fn assert_exchanges(info: &QueryInfo) {
    let stats = &info.stats;
    let distribution = info.execution.distribution.as_ref().unwrap();
    let total = stats
        .exchange
        .as_ref()
        .expect("the exchange metrics arrived");
    assert_eq!(
        total.compression, distribution.exchange_compression,
        "{stats:?}"
    );
    assert_eq!(Some(total.wire_bytes), stats.shuffle_bytes, "{stats:?}");
    assert!(total.messages > 0, "{stats:?}");
    assert!(total.uncompressed_bytes > 0, "{stats:?}");
    let mut stages = ExchangeStats::default();
    for stage in &stats.stages {
        let exchange = stage.exchange.as_ref().expect("every stage reported");
        assert_eq!(exchange.compression, None, "{stage:?}");
        assert_eq!(exchange.wire_bytes, stage.shuffle_bytes, "{stage:?}");
        assert!(exchange.sent_bytes >= exchange.wire_bytes, "{stage:?}");
        stages.messages += exchange.messages;
        stages.wire_bytes += exchange.wire_bytes;
        stages.uncompressed_bytes += exchange.uncompressed_bytes;
        stages.sent_bytes += exchange.sent_bytes;
        stages.encode_ms += exchange.encode_ms;
        stages.decode_ms += exchange.decode_ms;
    }
    assert_eq!(
        (
            stages.messages,
            stages.wire_bytes,
            stages.uncompressed_bytes,
            stages.sent_bytes
        ),
        (
            total.messages,
            total.wire_bytes,
            total.uncompressed_bytes,
            total.sent_bytes
        ),
        "{stats:?}"
    );
    // Times are summed in nanoseconds before rounding down, so the query's
    // are at least its stages' rounded ones.
    assert!(total.encode_ms >= stages.encode_ms, "{stats:?}");
    assert!(total.decode_ms >= stages.decode_ms, "{stats:?}");
}

/// A stage's task times are consistent: operator times are reported in
/// total and for the least and the busiest task, or not at all, and the
/// busiest task's time is within the total; the shortest task took no
/// longer than the longest.
fn assert_task_times(stage: &StageStats) {
    match (
        stage.task_compute_ms,
        stage.min_task_compute_ms,
        stage.max_task_compute_ms,
    ) {
        (Some(total), Some(min), Some(max)) => {
            assert!(min <= max, "{stage:?}");
            assert!(max <= total, "{stage:?}");
        }
        (None, None, None) => {}
        _ => panic!("operator times reported in part: {stage:?}"),
    }
    match (stage.min_task_ms, stage.max_task_ms) {
        (Some(min), Some(max)) => assert!(min <= max, "{stage:?}"),
        (None, None) => {}
        _ => panic!("task times reported in part: {stage:?}"),
    }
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
        assert_ran_locally(&info);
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
        assert_ran_distributed(&info);
        // Every stage (scans with partial aggregates, then final aggregates)
        // produced rows on each of its tasks, and reported the time its
        // operators took.
        for stage in &info.stats.stages {
            assert!(stage.min_task_rows > 0, "{stage:?}");
            assert!(stage.task_compute_ms.is_some(), "{stage:?}");
        }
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
        assert_ran_locally(&info);
        assert_eq!(common::row_multiset(&single), expected, "single: {sql}");
        let (info, streaming) = run(receiver, sql, ExecutionMode::Streaming)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        assert_eq!(info.execution.mode, Backend::Streaming);
        assert_eq!(info.execution.reason, "streaming execution was requested");
        if info.execution.distribution.as_ref().unwrap().distributed {
            distributed += 1;
            assert_ran_distributed(&info);
            if *sql == "SELECT * FROM t" {
                // One scan stage, whose rows are the result.
                let stages = &info.stats.stages;
                assert_eq!(stages.len(), 1, "{stages:?}");
                assert_eq!(stages[0].output_rows, info.stats.rows, "{stages:?}");
            }
        } else {
            assert_ran_locally(&info);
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
    // Without intermediate storage there is no staged execution.
    let error = run(receiver, "SELECT count(*) FROM t", ExecutionMode::Scales)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::UnsupportedMode);
    assert!(error.message.contains("intermediate storage"), "{error:?}");
}

/// DataFusion Distributed's partial reduce, plans that read collected join
/// inputs without broadcasting them, and shuffles of small batches keep both
/// distributed modes exact.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn planner_options_keep_distributed_results_exact() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        partial_reduce: true,
        broadcast_joins: false,
        shuffle_batch_size: 7,
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    // The partial reduce runs above the shuffle of a grouping's partial
    // aggregates.
    let (_, batches) = run(
        receiver,
        "EXPLAIN SELECT k, count(*) FROM t GROUP BY k",
        ExecutionMode::Streaming,
    )
    .await
    .unwrap();
    let rows = explain_rows(&batches);
    let plan = plan_of(&rows, "distributed_plan").unwrap();
    assert!(plan.contains("mode=PartialReduce"), "{plan}");
    for sql in common::UNORDERED.iter().chain(common::JOINS) {
        let expected = common::row_multiset(&reference(sql).await);
        for mode in [ExecutionMode::Streaming, ExecutionMode::Scales] {
            let (_, rows) = run(receiver, sql, mode)
                .await
                .unwrap_or_else(|error| panic!("{mode:?} {sql}: {error:?}"));
            assert_eq!(common::row_multiset(&rows), expected, "{mode:?}: {sql}");
        }
    }
    for sql in common::ORDERED {
        let expected = common::rendered_rows(&reference(sql).await);
        for mode in [ExecutionMode::Streaming, ExecutionMode::Scales] {
            let (_, rows) = run(receiver, sql, mode).await.unwrap();
            assert_eq!(common::rendered_rows(&rows), expected, "{mode:?}: {sql}");
        }
    }
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// What a query whose streaming plan runs on its owner alone says about not
/// racing `mode`.
fn runs_alone_reason(mode: Backend) -> String {
    format!("it does not race {mode}: its streaming plan is not distributed")
}

/// The race event of a query in `single` first whose streaming alternative,
/// planned while the primary ran, turned out not to be distributed.
const ALTERNATIVE_NOT_DISTRIBUTED: &str =
    "the alternative did not start: its streaming plan is not distributed";

/// Check what an `auto` query of a pool that races every query reports
/// about racing, and return whether it raced. A streaming primary races
/// exactly when its plan is distributed, which is known when it is
/// submitted, as its reason then says; a single primary races unless its
/// streaming alternative's plan, planned while it runs, is not distributed,
/// which its race's events then say. A query that raced names a winner among
/// its two modes.
fn checked_race(info: &QueryInfo, sql: &str) -> bool {
    let primary = info.execution.mode;
    let other = match primary {
        Backend::Single => Backend::Streaming,
        Backend::Streaming => Backend::Single,
        Backend::Scales => panic!("{sql} runs staged"),
    };
    let distributed = info
        .execution
        .distribution
        .as_ref()
        .map(|distribution| distribution.distributed);
    let Some(race) = &info.race else {
        assert_ne!(distributed, Some(true), "{sql}: {:?}", info.execution);
        assert!(
            info.execution.reason.contains(&runs_alone_reason(other)),
            "{sql}: {}",
            info.execution.reason
        );
        return false;
    };
    assert_ne!(distributed, Some(false), "{sql}: {race:?}");
    assert_eq!((race.primary, race.alternative), (primary, other), "{sql}");
    assert_eq!(race.state, RaceState::Decided, "{sql}: {race:?}");
    let winner = race.winner.expect("a winner");
    assert!(winner == primary || winner == other, "{sql}: {race:?}");
    assert!(
        info.execution.reason.contains(&format!("it races {other}")),
        "{sql}: {}",
        info.execution.reason
    );
    if race
        .events
        .iter()
        .any(|event| event.starts_with(ALTERNATIVE_NOT_DISTRIBUTED))
    {
        assert_eq!(primary, Backend::Single, "{sql}: {race:?}");
        assert_eq!(race.alternative_started_ms, None, "{sql}: {race:?}");
        assert_eq!(winner, primary, "{sql}: {race:?}");
        return false;
    }
    true
}

/// Racing every `auto` query at once, with no delay: each query returns
/// exactly one attempt's rows, its status names the winner, and the loser
/// leaves no task or reservation behind. A query whose streaming plan is not
/// distributed does not race.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn racing_auto_queries_publish_one_attempt() {
    let pool = Pool::start(PoolOptions {
        race: RaceConfig {
            mode: RaceMode::Always,
            delay: Duration::ZERO,
            ..RaceConfig::default()
        },
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    let mut raced = 0;
    for sql in common::UNORDERED.iter().chain(common::JOINS) {
        let expected = common::row_multiset(&reference(sql).await);
        let (info, rows) = run(receiver, sql, ExecutionMode::Auto)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        assert_eq!(common::row_multiset(&rows), expected, "{sql}");
        raced += usize::from(checked_race(&info, sql));
    }
    for sql in common::ORDERED {
        let expected = common::rendered_rows(&reference(sql).await);
        let (info, rows) = run(receiver, sql, ExecutionMode::Auto).await.unwrap();
        assert_eq!(common::rendered_rows(&rows), expected, "{sql}");
        raced += usize::from(checked_race(&info, sql));
    }
    // As many as `forced_streaming_matches_single_and_the_reference`
    // distributes at least.
    assert!(raced >= 20, "only {raced} queries raced");
    // An NDJSON result's final record carries the race as the query's
    // status reports it.
    let sql = "SELECT k, count(*), sum(v), min(s), max(d) FROM t GROUP BY k";
    let expected: usize = reference(sql)
        .await
        .iter()
        .map(|batch| batch.num_rows())
        .sum();
    let info = receiver
        .service
        .submit(request(sql, ExecutionMode::Auto))
        .await
        .unwrap();
    let records = pool.ndjson(&receiver.id, &info.query_id).await;
    let last = records.last().unwrap();
    assert_eq!(last["type"], json!("complete"), "{last}");
    assert_eq!(last["row_count"], json!(expected), "{last}");
    let (_, _, status) = pool
        .get(&receiver.id, &format!("/api/v1/queries/{}", info.query_id))
        .await;
    let status: Value = serde_json::from_str(&status).unwrap();
    assert_eq!(status["race"]["state"], json!("decided"), "{status}");
    assert_eq!(last["race"], status["race"], "{last}");
    let winner = last["race"]["winner"].as_str();
    assert!(
        winner == Some("single") || winner == Some("streaming"),
        "{last}"
    );
    pool.wait_until_idle().await;
    // Requested modes, EXPLAIN and metadata statements never race.
    let sql = "SELECT k, count(*) FROM t GROUP BY k";
    for mode in [ExecutionMode::Single, ExecutionMode::Streaming] {
        let (info, _) = run(receiver, sql, mode).await.unwrap();
        assert_eq!(info.race, None, "{mode:?}");
    }
    // Nor does the final record of a query that did not race carry one.
    let info = receiver
        .service
        .submit(request(sql, ExecutionMode::Streaming))
        .await
        .unwrap();
    let records = pool.ndjson(&receiver.id, &info.query_id).await;
    let last = records.last().unwrap();
    assert_eq!(last["type"], json!("complete"), "{last}");
    assert!(last.get("race").is_none(), "{last}");
    let explain = format!("EXPLAIN {sql}");
    let (info, _) = run(receiver, &explain, ExecutionMode::Auto).await.unwrap();
    assert_eq!(info.race, None);
    let (info, _) = run(receiver, "SHOW TABLES", ExecutionMode::Auto)
        .await
        .unwrap();
    assert_eq!(info.race, None);
    // Nor does a query with a window aggregate with FILTER: its distributed
    // candidates are infeasible, so it runs locally alone.
    for (compare, sql, _) in common::TASK_WINDOW_FILTERS
        .iter()
        .chain(common::OWNER_WINDOW_FILTERS)
    {
        let expected = reference(sql).await;
        let (info, rows) = run(receiver, sql, ExecutionMode::Auto)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        common::assert_same_rows(*compare, &rows, &expected, sql);
        assert_eq!(info.execution.mode, Backend::Single, "{sql}");
        assert_eq!(info.race, None, "{sql}");
        assert_ran_locally(&info);
    }
}

/// A race ends when an attempt's result outgrows the race buffer, or when
/// the node cannot admit the second attempt at once; either way the query
/// returns one attempt's exact rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn races_end_early_at_the_buffer_bound_or_without_admission() {
    let sql = "SELECT id, k, v FROM t ORDER BY id";
    let expected = common::rendered_rows(&reference(sql).await);
    // One byte of buffer: the first batch decides the race.
    let pool = Pool::start(PoolOptions {
        race: RaceConfig {
            mode: RaceMode::Always,
            delay: Duration::ZERO,
            buffer_bytes: 1,
        },
        ..Default::default()
    })
    .await;
    let (info, rows) = run(&pool.nodes[0], sql, ExecutionMode::Auto).await.unwrap();
    assert_eq!(common::rendered_rows(&rows), expected);
    let race = info.race.expect("raced");
    assert_eq!(race.state, RaceState::Decided);
    assert!(
        race.events
            .iter()
            .any(|event| event.contains("filled the 1-byte race buffer first")),
        "{race:?}"
    );
    pool.wait_until_idle().await;
    drop(pool);
    // One running query per node: the second attempt cannot be admitted
    // next to the first, so the first runs alone.
    let pool = Pool::start(PoolOptions {
        race: RaceConfig {
            mode: RaceMode::Always,
            delay: Duration::ZERO,
            ..RaceConfig::default()
        },
        max_running_queries: 1,
        ..Default::default()
    })
    .await;
    let (info, rows) = run(&pool.nodes[0], sql, ExecutionMode::Auto).await.unwrap();
    assert_eq!(common::rendered_rows(&rows), expected);
    let race = info.race.expect("raced");
    assert_eq!(race.state, RaceState::Decided);
    assert_eq!(race.winner, Some(race.primary));
    assert_eq!(race.alternative_started_ms, None);
    assert!(
        race.events
            .iter()
            .any(|event| event.contains("could not admit it at once")),
        "{race:?}"
    );
    pool.wait_until_idle().await;
}

/// Cancelling a query while both attempts run stops both.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelling_a_race_stops_both_attempts() {
    let pool = Pool::start(PoolOptions {
        race: RaceConfig {
            mode: RaceMode::Always,
            delay: Duration::ZERO,
            ..RaceConfig::default()
        },
        ..Default::default()
    })
    .await;
    let node = &pool.nodes[0];
    // Far too many rows to finish: both attempts run until cancelled.
    let sql = "SELECT count(*) FROM t a, t b, t c, t d WHERE a.id + b.id + c.id + d.id < 0";
    let info = node
        .service
        .submit(request(sql, ExecutionMode::Auto))
        .await
        .unwrap();
    // A reader of the NDJSON result, waiting for its rows.
    let response = pool
        .client
        .get(pool.url(
            &node.id,
            &format!("/api/v1/queries/{}/results?format=ndjson", info.query_id),
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = tokio::spawn(response.text());
    let start = Instant::now();
    loop {
        let status = node.service.status(&info.query_id).unwrap();
        let race = status.race.expect("raced");
        if race.state == RaceState::Racing {
            break;
        }
        assert_eq!(race.state, RaceState::Waiting, "{race:?}");
        assert!(start.elapsed() < Duration::from_secs(20), "{race:?}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    // Let both attempts' joins multiply rows for a while first: the race
    // sees the cancellation only if their tasks yield.
    tokio::time::sleep(Duration::from_millis(300)).await;
    node.service.cancel(&info.query_id).unwrap();
    // The race ends with the query, before its attempts see the
    // cancellation; the status shows the query ended at once.
    let start = Instant::now();
    let status = loop {
        let status = node.service.status(&info.query_id).unwrap();
        let racing = status
            .race
            .as_ref()
            .is_some_and(|race| race.state == RaceState::Racing);
        if status.state.is_terminal() && !racing {
            break status;
        }
        assert!(start.elapsed() < Duration::from_secs(20), "{status:?}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert_eq!(status.state, QueryState::Cancelled);
    let race = status.race.expect("raced");
    assert_eq!(race.state, RaceState::Ended);
    assert_eq!(race.winner, None);
    // The reader's final record reports the cancellation, and the race
    // ended, with no winner.
    let body = tokio::time::timeout(Duration::from_secs(20), body)
        .await
        .expect("the result ended")
        .unwrap()
        .unwrap();
    let last: Value = serde_json::from_str(body.lines().last().unwrap()).unwrap();
    assert_eq!(last["type"], json!("error"), "{last}");
    assert_eq!(last["error"]["code"], json!("cancelled"), "{last}");
    assert_eq!(last["race"]["primary"], json!(race.primary), "{last}");
    assert_eq!(
        last["race"]["alternative"],
        json!(race.alternative),
        "{last}"
    );
    assert_eq!(last["race"]["state"], json!("ended"), "{last}");
    assert!(last["race"].get("winner").is_none(), "{last}");
    pool.wait_until_idle().await;
}

/// A query whose streaming plan is not distributed runs on its owner alone
/// in either mode, so it does not race, whichever mode `auto` runs first:
/// in `streaming` first, its routing reason says why; in `single` first,
/// its race's events do once its alternative is planned, while it runs,
/// unless it finished first. Either way its alternative never starts. At
/// the default task size every scan of the fixture fits in one task, so
/// most streaming plans are not distributed, and none of a query that runs
/// in `single` first.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn racing_skips_queries_whose_streaming_plan_is_not_distributed() {
    let pool = Pool::start(PoolOptions {
        scan: Some(LanceDistributedConfig::default()),
        // dim's queries estimate below the single threshold, t's above.
        single_max_estimated_seconds: 5_000.0,
        race: RaceConfig {
            mode: RaceMode::Always,
            delay: Duration::ZERO,
            ..RaceConfig::default()
        },
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    let dim = [
        "SELECT label, count(*), min(k), max(k) FROM dim GROUP BY label",
        "SELECT a.label, count(*) FROM dim a JOIN dim b ON a.k = b.k + 7 GROUP BY a.label",
    ];
    let queries: Vec<&str> = common::UNORDERED
        .iter()
        .chain(common::JOINS)
        .chain(&dim)
        .copied()
        .collect();
    // Every query's rows first, then what it says about racing.
    let mut infos = Vec::new();
    for sql in &queries {
        let expected = common::row_multiset(&reference(sql).await);
        let (info, rows) = run(receiver, sql, ExecutionMode::Auto)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        assert_eq!(common::row_multiset(&rows), expected, "{sql}");
        infos.push(info);
    }
    // The modes `auto` ran the queries that did not race in.
    let mut alone = Vec::new();
    for (sql, info) in queries.iter().zip(&infos) {
        let raced = checked_race(info, sql);
        if info.execution.mode == Backend::Single {
            // Its alternative was not distributed, or not yet planned when
            // the primary finished.
            let race = info.race.as_ref().expect("a single primary races");
            assert_eq!(race.alternative_started_ms, None, "{sql}: {race:?}");
            assert!(
                !raced || race.events == ["single finished first"],
                "{sql}: {race:?}"
            );
        } else if raced {
            continue;
        }
        assert_ran_locally(info);
        alone.push(info.execution.mode);
    }
    assert!(alone.len() >= 30, "{alone:?}");
    assert!(alone.contains(&Backend::Single), "{alone:?}");
    assert!(alone.contains(&Backend::Streaming), "{alone:?}");
    pool.wait_until_idle().await;
}

/// Racing every `auto` query in `single` first against a distributed
/// `streaming` alternative started at once: each query returns exactly one
/// attempt's rows, its status names the winner, its statistics are the
/// winner's, and neither attempt leaves a slot, task or reservation behind.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn racing_a_single_primary_publishes_one_attempt() {
    let pool = Pool::start(PoolOptions {
        // Every query estimates below the single threshold.
        single_max_estimated_seconds: 1e12,
        race: RaceConfig {
            mode: RaceMode::Always,
            delay: Duration::ZERO,
            ..RaceConfig::default()
        },
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    // Long enough in single mode for the alternative to start.
    let slow = "SELECT count(*) FROM t a JOIN t b ON a.k = b.k JOIN t c ON b.k = c.k";
    let queries = common::UNORDERED
        .iter()
        .chain(common::JOINS)
        .chain(common::ORDERED)
        .chain([&slow]);
    let (mut raced, mut started) = (0, 0);
    for sql in queries {
        let expected = reference(sql).await;
        let (info, rows) = run(receiver, sql, ExecutionMode::Auto)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        if common::ORDERED.contains(sql) {
            assert_eq!(
                common::rendered_rows(&rows),
                common::rendered_rows(&expected),
                "{sql}"
            );
        } else {
            assert_eq!(
                common::row_multiset(&rows),
                common::row_multiset(&expected),
                "{sql}"
            );
        }
        assert_eq!(
            info.execution.mode,
            Backend::Single,
            "{sql}: {}",
            info.execution.reason
        );
        if !checked_race(&info, sql) {
            assert_ran_locally(&info);
            continue;
        }
        raced += 1;
        let race = info.race.as_ref().unwrap();
        if race.alternative_started_ms.is_some() {
            started += 1;
        }
        // The statistics are the winner's.
        match race.winner {
            Some(Backend::Single) => assert_ran_locally(&info),
            Some(Backend::Streaming) => {
                assert!(race.alternative_started_ms.is_some(), "{sql}: {race:?}");
                assert!(info.stats.execution_tasks > 0, "{sql}: {:?}", info.stats);
            }
            winner => panic!("{sql}: {winner:?} won: {race:?}"),
        }
    }
    // As many as `forced_streaming_matches_single_and_the_reference`
    // distributes at least.
    assert!(raced >= 20, "only {raced} queries raced");
    assert!(started > 0, "no alternative started");
    // An alternative that lost while its call for a worker's reservation was
    // in flight leaves what the worker granted until the lease expires (15 s
    // by default).
    pool.wait_until_idle_within(Duration::from_secs(30)).await;
    for node in &pool.nodes {
        assert_eq!(node.service.running_queries(), 0, "{}", node.id);
    }
}

/// Operators by address and name.
type Operators = Vec<(usize, String)>;

/// Each operator of `plans` and of their children.
fn operators(plans: &[&Arc<dyn ExecutionPlan>]) -> Operators {
    let mut operators = Vec::new();
    for plan in plans {
        plan.apply(|node| {
            let address = Arc::as_ptr(node) as *const () as usize;
            operators.push((address, node.name().to_string()));
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
    }
    operators
}

/// The two attempts of a racing query hold plans that share no operator,
/// whichever mode runs first: an operator keeps the state of its execution.
/// The service shows a test each attempt's plans when the alternative is
/// about to start: the one it executes, and its prepared query's, which
/// that one runs (`single`) or distributes (`streaming`).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn racing_attempts_share_no_operator() {
    // Far too many rows to finish: the alternative starts.
    let sql = "SELECT count(*) FROM t a, t b, t c, t d WHERE a.id + b.id + c.id + d.id < 0";
    let mut primaries = Vec::new();
    // The query estimates above the default single threshold, and below the
    // second, which no estimate of the fixture reaches.
    for single_max_estimated_seconds in [PoolOptions::default().single_max_estimated_seconds, 1e300]
    {
        let pool = Pool::start(PoolOptions {
            single_max_estimated_seconds,
            race: RaceConfig {
                mode: RaceMode::Always,
                delay: Duration::ZERO,
                ..RaceConfig::default()
            },
            ..Default::default()
        })
        .await;
        let node = &pool.nodes[0];
        let observed: Arc<Mutex<Vec<(Operators, Operators)>>> = Arc::default();
        let observer = Arc::clone(&observed);
        node.service.observe_races(move |primary, alternative| {
            let plans = (operators(primary), operators(alternative));
            observer.lock().unwrap().push(plans);
        });
        let info = node
            .service
            .submit(request(sql, ExecutionMode::Auto))
            .await
            .unwrap();
        let start = Instant::now();
        while observed.lock().unwrap().is_empty() {
            let status = node.service.status(&info.query_id).unwrap();
            let race = status.race.expect("raced");
            // Racing once the alternative started, after the hook saw it.
            let state = race.state;
            assert!(
                state == RaceState::Waiting || state == RaceState::Racing,
                "{race:?}"
            );
            assert!(start.elapsed() < Duration::from_secs(20), "{race:?}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        node.service.cancel(&info.query_id).unwrap();
        let start = Instant::now();
        loop {
            let status = node.service.status(&info.query_id).unwrap();
            let racing = status
                .race
                .as_ref()
                .is_some_and(|race| race.state == RaceState::Racing);
            if status.state.is_terminal() && !racing {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(20), "{status:?}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let mode = info.execution.mode;
        let (primary, alternative) = observed.lock().unwrap().pop().expect("observed");
        assert!(!primary.is_empty() && !alternative.is_empty(), "{mode:?}");
        let shared: Vec<_> = alternative
            .iter()
            .filter(|(address, _)| primary.iter().any(|(other, _)| other == address))
            .collect();
        assert!(
            shared.is_empty(),
            "in {mode:?} first, the attempts share {shared:?}: {primary:?}, {alternative:?}"
        );
        primaries.push((mode, info.execution.reason.clone()));
        pool.wait_until_idle_within(Duration::from_secs(30)).await;
    }
    let modes: Vec<Backend> = primaries.iter().map(|(mode, _)| *mode).collect();
    assert_eq!(
        modes,
        [Backend::Streaming, Backend::Single],
        "{primaries:?}"
    );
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

    /// The records of query `id`'s NDJSON result, read through `node`.
    async fn ndjson(&self, node: &str, id: &str) -> Vec<Value> {
        let (status, headers, body) = self
            .get(node, &format!("/api/v1/queries/{id}/results?format=ndjson"))
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(headers["content-type"], "application/x-ndjson");
        body.lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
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
async fn status_results_and_cancel_are_forwarded_to_the_owner() {
    let pool = Pool::start(PoolOptions::default()).await;
    let sql = "SELECT id, s FROM t WHERE k < 20";
    let info = pool
        .node("node-0")
        .service
        .submit(request(sql, ExecutionMode::Streaming))
        .await
        .unwrap();
    let id = info.query_id.clone();
    assert!(id.starts_with("node-0."));

    // Status through the other node.
    let (status, headers, body) = pool.get("node-1", &format!("/api/v1/queries/{id}")).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(headers["x-lance-query-owner"], "node-0");
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["query_id"], json!(id));
    assert_eq!(body["owner"]["node"], json!("node-0"));

    // NDJSON results through the other node, streamed from the owner.
    let (status, headers, body) = pool
        .get(
            "node-1",
            &format!("/api/v1/queries/{id}/results?format=ndjson"),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers["content-type"], "application/x-ndjson");
    let records: Vec<Value> = body
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let last = records.last().unwrap();
    assert_eq!(last["type"], json!("complete"), "{last}");
    let rows: usize = records
        .iter()
        .filter(|record| record["type"] == json!("rows"))
        .map(|record| record["rows"].as_array().unwrap().len())
        .sum();
    let expected = reference(sql)
        .await
        .iter()
        .map(|b| b.num_rows())
        .sum::<usize>();
    assert_eq!(rows, expected);
    assert_eq!(last["row_count"], json!(expected));
    // Consumed once, wherever the second request arrives.
    let (status, _, body) = pool
        .get("node-0", &format!("/api/v1/queries/{id}/results"))
        .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(error_code(&body), "results_consumed");

    // Cancel through the other node.
    let running = pool
        .node("node-0")
        .service
        .submit(request(ENDLESS, ExecutionMode::Auto))
        .await
        .unwrap();
    let response = pool
        .client
        .delete(pool.url("node-1", &format!("/api/v1/queries/{}", running.query_id)))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["state"], json!("cancelled"), "{body}");
    assert_eq!(
        pool.node("node-0")
            .service
            .status(&running.query_id)
            .unwrap()
            .error
            .unwrap()
            .code,
        ErrorCode::Cancelled
    );

    // A request forwarded once is never forwarded again.
    let response = pool
        .client
        .get(pool.url("node-1", &format!("/api/v1/queries/{id}")))
        .header("x-lance-query-forwarded-by", "node-9")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        error_code(&response.text().await.unwrap()),
        "owner_unreachable"
    );
    // Owners outside the pool are not contacted.
    let (status, _, body) = pool
        .get(
            "node-1",
            "/api/v1/queries/node-7.000000000000.00000000000000000000000000000000",
        )
        .await;
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert_eq!(error_code(&body), "owner_unreachable");

    // Pool diagnostics.
    let (status, _, body) = pool.get("node-1", "/api/v1/sql/pool").await;
    assert_eq!(status, StatusCode::OK);
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["node_id"], json!("node-1"));
    let members = body["members"].as_array().unwrap();
    assert_eq!(members.len(), 2);
    assert!(members
        .iter()
        .all(|member| member["state"] == json!("ready")));
    assert!(members
        .iter()
        .any(|member| member["this_node"] == json!(true)));
    let worker = &body["worker"];
    assert!(worker["running_tasks"].is_u64(), "{body}");
    assert!(worker["tasks_admitted"].is_u64(), "{body}");
    assert_eq!(worker["tasks_rejected"], json!(0));
    assert_eq!(worker["calls_refused"], json!(0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn owner_loss_is_explicit() {
    let mut pool = Pool::start(PoolOptions::default()).await;
    let info = pool.nodes[0]
        .service
        .submit(request("SELECT count(*) FROM t", ExecutionMode::Single))
        .await
        .unwrap();
    let path = format!("/api/v1/queries/{}", info.query_id);

    // The owner stops: its queries cannot be reached through other nodes.
    let lost = pool.nodes.remove(0);
    let http_addr = lost.base.trim_start_matches("http://").to_string();
    lost.service.shutdown();
    drop(lost);
    let (status, _, body) = pool.get("node-1", &path).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}");
    assert_eq!(error_code(&body), "owner_unreachable");
    assert!(body.contains("cannot be reached"), "{body}");

    // The owner restarts as a new process instance at the same address: the
    // old query is gone and is not re-executed.
    let start = Instant::now();
    let http = loop {
        match tokio::net::TcpListener::bind(&http_addr).await {
            Ok(listener) => break listener,
            Err(error) => {
                assert!(start.elapsed() < Duration::from_secs(10), "{error}");
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    };
    let worker = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut members = pool.members.clone();
    members[0].worker_url = format!("http://{}", worker.local_addr().unwrap())
        .parse()
        .unwrap();
    let restarted = start_node(&pool.fixture, &members, 0, http, worker, &pool.options).await;
    pool.nodes.push(restarted);
    for (status_path, method) in [
        (path.clone(), "GET"),
        (format!("{path}/results"), "GET"),
        (path.clone(), "DELETE"),
    ] {
        let request = match method {
            "GET" => pool.client.get(pool.url("node-1", &status_path)),
            _ => pool.client.delete(pool.url("node-1", &status_path)),
        };
        let response = request.send().await.unwrap();
        assert_eq!(
            response.status(),
            StatusCode::GONE,
            "{method} {status_path}"
        );
        assert_eq!(error_code(&response.text().await.unwrap()), "owner_lost");
    }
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
async fn native_worker_pressure_is_classified_and_scales_can_retry_elsewhere() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let native = pool.nodes[1].opener.inner.native_memory().clone();
    let occupied = native
        .try_reserve(NativeMemoryKind::Read, native.limit() - native.reserved())
        .unwrap();
    let sql = "SELECT k, count(*), sum(v) FROM t GROUP BY k";
    let error = run(&pool.nodes[0], sql, ExecutionMode::Streaming)
        .await
        .unwrap_err();
    assert!(
        pool.nodes[1].opener.opens() > 0,
        "the remote node must scan"
    );
    assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}");
    assert!(error.message.contains("SQL_NATIVE_MEMORY_LIMIT_BYTES"));
    pool.wait_until_idle().await;

    // Native admission has the same recovery contract as other worker
    // resource pressure: scales may retry eligible work on another member.
    let (info, actual) = run(&pool.nodes[0], sql, ExecutionMode::Scales)
        .await
        .unwrap();
    assert!(info.stats.task_retries > 0, "{:?}", info.stats);
    assert_ran_staged(&info);
    let expected = common::row_multiset(&reference(sql).await);
    assert_eq!(common::row_multiset(&actual), expected);
    pool.wait_until_idle().await;
    wait_until_removed(intermediate.path()).await;

    drop(occupied);
    let (_, actual) = run(&pool.nodes[0], sql, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&actual), expected);
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn worker_query_memory_limits_apply_to_remote_tasks_and_scales_retries() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        // Leave room for Flight schema messages so the remote task reaches
        // the scan; aggregate state must still exceed this query allowance.
        query_memory_limits: vec![None, Some(4 * 1024)],
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let sql = "SELECT k, count(*), sum(v) FROM t GROUP BY k";
    let expected = common::row_multiset(&reference(sql).await);
    let (_, actual) = run(&pool.nodes[0], sql, ExecutionMode::Single)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&actual), expected);

    // The limit already applies when the constrained node owns the query.
    let error = run(&pool.nodes[1], sql, ExecutionMode::Single)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}");
    assert!(error.message.contains("SQL_QUERY_MEMORY_LIMIT_BYTES"));
    pool.wait_until_idle().await;

    // Tasks for another owner must use that same per-query limit. The
    // owner's unlimited pool must not mask remote aggregate allocations.
    let opens = pool.nodes[1].opener.opens();
    let error = run(&pool.nodes[0], sql, ExecutionMode::Streaming)
        .await
        .unwrap_err();
    assert!(pool.nodes[1].opener.opens() > opens, "{error:?}");
    assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}");
    assert!(error.message.contains("SQL_QUERY_MEMORY_LIMIT_BYTES"));
    pool.wait_until_idle().await;

    let (info, actual) = run(&pool.nodes[0], sql, ExecutionMode::Scales)
        .await
        .unwrap();
    assert!(info.stats.task_retries > 0, "{:?}", info.stats);
    assert_ran_staged(&info);
    assert_eq!(common::row_multiset(&actual), expected);
    pool.wait_until_idle().await;
    wait_until_removed(intermediate.path()).await;

    // Refusal must release tasks and leave the constrained node usable for
    // queries that do not need operator reservations.
    run(&pool.nodes[1], "SELECT 1", ExecutionMode::Single)
        .await
        .unwrap();
    pool.wait_until_idle().await;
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
    let worker = &pool.members[1].worker_url;
    let address = format!("{}:{}", worker.host_str().unwrap(), worker.port().unwrap());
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
    // The failure names the lost member.
    assert!(
        error.message.contains(&format!(
            "the call to query worker node-1 at {address} failed"
        )),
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
async fn streaming_reserves_all_pipeline_slots_before_registering_tasks() {
    let pool = Pool::start(PoolOptions {
        max_tasks: 1,
        ..Default::default()
    })
    .await;
    // The complete live pipeline cannot fit in these two slots. Starting
    // some tasks first consumes capacity needed by their own dependencies
    // and by concurrent owners, even though the query cannot make progress.
    let sql = "SELECT a.k, count(*) FROM t a JOIN t b ON a.k = b.k GROUP BY a.k";
    let error = run(&pool.nodes[0], sql, ExecutionMode::Streaming)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}");
    pool.wait_until_idle().await;
    let admitted: u64 = pool
        .nodes
        .iter()
        .map(|node| node.service.worker_stats().unwrap().tasks_admitted)
        .sum();
    assert_eq!(
        admitted, 0,
        "streaming must reserve its whole pipeline before registering any task"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_task_limit_rejects_instead_of_queueing() {
    let pool = Pool::start(PoolOptions {
        max_tasks: 1,
        max_queued_requests: 0,
        ..Default::default()
    })
    .await;
    // Two stages place two tasks on each node at once.
    let sql = "SELECT a.k, count(*) FROM t a JOIN t b ON a.k = b.k GROUP BY a.k";
    let error = run(&pool.nodes[0], sql, ExecutionMode::Streaming)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}");
    assert!(error.message.contains("pipeline"), "{error:?}");
    let admitted: u64 = pool
        .nodes
        .iter()
        .map(|node| node.service.worker_stats().unwrap().tasks_admitted)
        .sum();
    assert_eq!(
        admitted, 0,
        "an infeasible pipeline must not start partial work"
    );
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
async fn streaming_can_place_the_final_stage_away_from_a_full_owner() {
    let pool = Pool::start(PoolOptions {
        task_limits: vec![1, 32],
        ..Default::default()
    })
    .await;
    let sql = "SELECT a.k, count(*) FROM t a JOIN t b ON a.k = b.k \
               GROUP BY a.k ORDER BY a.k NULLS FIRST";
    let (_, expected) = run(&pool.nodes[0], sql, ExecutionMode::Single)
        .await
        .unwrap();
    let (info, actual) = run(&pool.nodes[0], sql, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(
        common::rendered_rows(&actual),
        common::rendered_rows(&expected)
    );
    let owner = pool.nodes[0].service.worker_stats().unwrap();
    assert_eq!(owner.tasks_admitted, 1, "{owner:?}");
    assert!(info.stats.remote_execution_tasks > 0, "{:?}", info.stats);
    assert_eq!(
        info.stats.remote_execution_tasks + 1,
        info.stats.execution_tasks
    );
    pool.wait_until_idle().await;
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

/// Observe actual worker admission, rather than assuming a submitted query
/// has already reached its remote capacity request.
async fn wait_for_worker_queue(pool: &Pool, expected: impl Fn(usize) -> bool) {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let queued = pool
                .nodes
                .iter()
                .map(|node| node.service.worker_stats().unwrap().queued_requests)
                .sum();
            if expected(queued) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("worker queue did not reach the expected state");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn worker_waiting_preserves_queue_timing_cancellation_deadlines_and_mixed_mode_results() {
    let sql = "SELECT k, count(*), sum(v) FROM t WHERE id >= 0 GROUP BY k ORDER BY k";
    let expected = reference(sql).await;
    // Derive the constrained budget from the actual pinned planner's graph:
    // one complete pipeline fits, two do not. This does not hard-code a
    // particular physical optimizer's number of stages.
    let sizing = Pool::start(PoolOptions::default()).await;
    let (shape, rows) = run(&sizing.nodes[0], sql, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(
        common::rendered_rows(&rows),
        common::rendered_rows(&expected)
    );
    let slots: usize = shape
        .execution
        .distribution
        .unwrap()
        .stages
        .iter()
        .map(|stage| stage.tasks)
        .sum();
    assert!(slots > 1);
    sizing.wait_until_idle().await;
    drop(sizing);

    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        max_tasks: slots.div_ceil(2),
        max_queued_requests: 8,
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    for node in &pool.nodes {
        node.opener.delay_ms.store(60_000, Ordering::SeqCst);
    }
    let held = pool.nodes[0]
        .service
        .submit(request(sql, ExecutionMode::Streaming))
        .await
        .unwrap();
    let admitted = || {
        pool.nodes
            .iter()
            .map(|node| node.service.worker_stats().unwrap().tasks_admitted)
            .sum::<u64>()
    };
    tokio::time::timeout(Duration::from_secs(10), async {
        // A first scan can open while another task in this same holding
        // pipeline is still registering. Include every planned admission in
        // the baseline before attributing a later increment to a waiter.
        while admitted() < slots as u64 || pool.nodes.iter().all(|node| node.opener.opens() == 0) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the holding pipeline never registered every task and started a scan");
    assert_eq!(admitted(), slots as u64, "holding pipeline task count");
    let before = admitted();

    let cancelled = pool.nodes[1]
        .service
        .submit(request(sql, ExecutionMode::Streaming))
        .await
        .unwrap();
    wait_for_worker_queue(&pool, |queued| queued == 1).await;
    let waiting = pool.nodes[1].service.status(&cancelled.query_id).unwrap();
    assert_eq!(waiting.state, QueryState::Queued);
    assert_eq!(waiting.stats.execution_ms, None);
    assert_eq!(
        admitted(),
        before,
        "a waiting pipeline started partial tasks"
    );
    pool.nodes[1].service.cancel(&cancelled.query_id).unwrap();
    wait_for_worker_queue(&pool, |queued| queued == 0).await;
    assert_eq!(
        pool.nodes[1]
            .service
            .status(&cancelled.query_id)
            .unwrap()
            .state,
        QueryState::Cancelled
    );

    let mut expiring = request(sql, ExecutionMode::Streaming);
    expiring.timeout = Some(Duration::from_millis(1200));
    let expiring = pool.nodes[1].service.submit(expiring).await.unwrap();
    wait_for_worker_queue(&pool, |queued| queued == 1).await;
    let error = pool.nodes[1]
        .service
        .collect(&expiring.query_id, 1_000_000, 1 << 30)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::DeadlineExceeded, "{error:?}");
    wait_for_worker_queue(&pool, |queued| queued == 0).await;
    let expired = pool.nodes[1].service.status(&expiring.query_id).unwrap();
    assert_eq!(expired.stats.execution_ms, None);
    assert!(
        expired.stats.queued_ms.is_some_and(|wait| wait >= 100.0),
        "{:?}",
        expired.stats
    );
    assert_eq!(admitted(), before, "the expired pipeline registered a task");

    // New scans can finish normally. A streaming pipeline and independent
    // staged tasks both wait behind the still-running original pipeline.
    for node in &pool.nodes {
        node.opener.delay_ms.store(0, Ordering::SeqCst);
    }
    let cancelled_staged = pool.nodes[1]
        .service
        .submit(request(sql, ExecutionMode::Scales))
        .await
        .unwrap();
    wait_for_worker_queue(&pool, |queued| queued >= 1).await;
    pool.nodes[1]
        .service
        .cancel(&cancelled_staged.query_id)
        .unwrap();
    wait_for_worker_queue(&pool, |queued| queued == 0).await;
    wait_until_removed(intermediate.path()).await;
    assert_eq!(
        pool.nodes[0].service.status(&held.query_id).unwrap().state,
        QueryState::Running
    );
    let streaming = pool.nodes[1]
        .service
        .submit(request(sql, ExecutionMode::Streaming))
        .await
        .unwrap();
    wait_for_worker_queue(&pool, |queued| queued == 1).await;
    let staged = pool.nodes[0]
        .service
        .submit(request(sql, ExecutionMode::Scales))
        .await
        .unwrap();
    wait_for_worker_queue(&pool, |queued| queued >= 2).await;
    for node in &pool.nodes {
        let stats = node.service.worker_stats().unwrap();
        assert!(stats.queued_requests <= 8);
        assert!(stats.running_tasks + stats.reserved_tasks <= slots.div_ceil(2));
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    pool.nodes[0].service.cancel(&held.query_id).unwrap();
    let (streaming, staged) = tokio::time::timeout(Duration::from_secs(20), async {
        tokio::join!(
            pool.nodes[1]
                .service
                .collect(&streaming.query_id, 1_000_000, 1 << 30),
            pool.nodes[0]
                .service
                .collect(&staged.query_id, 1_000_000, 1 << 30),
        )
    })
    .await
    .expect("mixed queued modes did not make progress after capacity was returned");
    let (streaming, stream_rows) = streaming.unwrap();
    let (staged, staged_rows) = staged.unwrap();
    assert_eq!(
        common::rendered_rows(&stream_rows),
        common::rendered_rows(&expected)
    );
    assert_eq!(
        common::rendered_rows(&staged_rows),
        common::rendered_rows(&expected)
    );
    assert!(
        streaming.stats.queued_ms.unwrap() >= 100.0,
        "{:?}",
        streaming.stats
    );
    assert!(streaming.stats.remote_execution_tasks > 0);
    assert_ran_staged(&staged);
    pool.wait_until_idle().await;
    wait_until_removed(intermediate.path()).await;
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_draining_member_finishes_its_queries_and_gets_no_new_tasks() {
    let pool = Pool::start(PoolOptions::default()).await;
    let draining = &pool.nodes[1];
    // node-1 owns a query whose results nobody has read when it drains.
    let open = draining
        .service
        .submit(request(
            "SELECT id FROM t WHERE id < 5",
            ExecutionMode::Single,
        ))
        .await
        .unwrap();
    let start = Instant::now();
    while draining.service.status(&open.query_id).unwrap().state != QueryState::Succeeded {
        assert!(start.elapsed() < Duration::from_secs(20));
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(draining.service.begin_drain());
    assert_eq!(draining.service.state(), NodeState::Draining);

    // The other member learns it from its probe, and so does node-1 itself.
    let start = Instant::now();
    for node in &pool.nodes {
        while node.service.pool_status()[1].state != MemberState::Draining {
            assert!(
                start.elapsed() < Duration::from_secs(20),
                "{:?}",
                node.service.pool_status()
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    let (status, _, body) = pool.get("node-0", "/api/v1/sql/pool").await;
    assert_eq!(status, StatusCode::OK);
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["state"], "ready", "{body}");
    assert_eq!(body["members"][1]["state"], "draining", "{body}");
    let (status, _, body) = pool.get("node-1", "/api/v1/sql/pool").await;
    assert_eq!(status, StatusCode::OK);
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(body["state"], "draining", "{body}");
    let (status, _, _) = pool.get("node-1", "/api/v1/sql/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

    // New queries on node-0 place no task on node-1: auto runs locally, and
    // forced streaming runs on node-0 alone.
    let large = "SELECT k, count(*) FROM t GROUP BY k";
    let expected = common::row_multiset(&reference(large).await);
    let before = draining.opener.opens();
    let (info, actual) = run(&pool.nodes[0], large, ExecutionMode::Auto)
        .await
        .unwrap();
    assert_eq!(info.execution.mode, Backend::Single);
    assert!(
        info.execution.reason.contains("1 pool member(s) ready"),
        "{}",
        info.execution.reason
    );
    assert_eq!(common::row_multiset(&actual), expected);
    let (info, actual) = run(&pool.nodes[0], large, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(info.stats.remote_execution_tasks, 0, "{:?}", info.stats);
    assert_eq!(common::row_multiset(&actual), expected);
    assert_eq!(draining.opener.opens(), before);

    // node-1 takes no new query, but its open one is still served.
    let refused = draining
        .service
        .submit(request("SELECT 1", ExecutionMode::Single))
        .await
        .unwrap_err();
    assert_eq!(refused.code, ErrorCode::ShuttingDown);
    let (done, batches) = draining
        .service
        .collect(&open.query_id, 1_000, 1 << 20)
        .await
        .unwrap();
    assert_eq!(done.state, QueryState::Succeeded);
    // The fixture deletes id 0.
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 4);
    // With nothing open, the drain ends at once.
    tokio::time::timeout(
        Duration::from_secs(20),
        draining.service.drain(Duration::from_secs(600)),
    )
    .await
    .expect("nothing is open");
    assert_eq!(draining.service.state(), NodeState::Stopped);
}

/// A member that drains after the owner's last probe refuses the streaming
/// pipeline's reservation before any task starts. The owner places the
/// pipeline on the other ready members instead of failing the query.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_member_draining_before_the_owner_probes_it_gets_no_streaming_task() {
    // The members probe each other only when the test does.
    let pool = Pool::start_unconverged(PoolOptions {
        nodes: 3,
        probe_interval: Some(Duration::from_secs(3600)),
        ..Default::default()
    })
    .await;
    let start = Instant::now();
    loop {
        for node in &pool.nodes {
            node.service.pool().unwrap().probe().await;
        }
        if pool
            .nodes
            .iter()
            .all(|node| node.service.pool().unwrap().ready_workers().len() == 3)
        {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(20),
            "{:?}",
            pool.nodes[0].service.pool_status()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let draining = &pool.nodes[2];
    assert!(draining.service.begin_drain());
    assert_eq!(
        pool.nodes[0].service.pool().unwrap().ready_workers().len(),
        3
    );

    // Every scan stage plans a task for each of the three members.
    let sql = "SELECT k, count(*) FROM t GROUP BY k";
    let expected = common::row_multiset(&reference(sql).await);
    let opens = draining.opener.opens();
    let admitted = draining.service.worker_stats().unwrap().tasks_admitted;
    let (info, actual) = run(&pool.nodes[0], sql, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(info.execution.mode, Backend::Streaming);
    let distribution = info.execution.distribution.as_ref().unwrap();
    assert!(
        distribution.stages.iter().any(|stage| stage.tasks == 3),
        "{distribution:?}"
    );
    assert_eq!(common::row_multiset(&actual), expected);
    assert!(info.stats.remote_execution_tasks > 0, "{:?}", info.stats);
    // The draining member got no task and holds no reservation.
    assert_eq!(draining.opener.opens(), opens);
    let stats = draining.service.worker_stats().unwrap();
    assert_eq!(stats.tasks_admitted, admitted, "{stats:?}");
    assert_eq!(stats.reservations, 0, "{stats:?}");
    pool.wait_until_idle().await;
}

/// A node that drains stops once the intermediate outputs of the staged
/// queries that ended are removed: a query removes them in the background
/// when it ends, and once more [`LATE_WRITE_GRACE`] later.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_drain_waits_for_the_removal_of_ended_staged_queries() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let node = &pool.nodes[0];
    let sql = "SELECT k, count(*) FROM t GROUP BY k";
    let submitted = Instant::now();
    let (info, _) = run(node, sql, ExecutionMode::Scales).await.unwrap();
    assert_ran_staged(&info);
    let ended = Instant::now();
    while node.service.pending_removals() == 0 {
        assert!(
            ended.elapsed() < Duration::from_secs(5),
            "the ended query's removal never started"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    node.service.drain(Duration::from_secs(60)).await;
    assert_eq!(node.service.state(), NodeState::Stopped);
    assert_eq!(node.service.pending_removals(), 0);
    // Without the removals, nothing would hold the drain.
    assert!(
        submitted.elapsed() >= LATE_WRITE_GRACE,
        "the drain ended before the second removal"
    );
    let left: Vec<_> = std::fs::read_dir(intermediate.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert!(left.is_empty(), "intermediate outputs left: {left:?}");
}

/// The `(plan_type, plan)` rows of an EXPLAIN result.
fn explain_rows(batches: &[arrow_array::RecordBatch]) -> Vec<(String, String)> {
    let mut rows = Vec::new();
    for batch in batches {
        let column = |index: usize| {
            let array = datafusion::arrow::compute::cast(
                batch.column(index),
                &datafusion::arrow::datatypes::DataType::Utf8,
            )
            .unwrap();
            array
                .as_any()
                .downcast_ref::<arrow_array::StringArray>()
                .unwrap()
                .clone()
        };
        let (kinds, plans) = (column(0), column(1));
        for row in 0..batch.num_rows() {
            rows.push((kinds.value(row).to_string(), plans.value(row).to_string()));
        }
    }
    rows
}

fn plan_of<'a>(rows: &'a [(String, String)], kind: &str) -> Option<&'a str> {
    rows.iter()
        .find(|(plan_type, _)| plan_type == kind)
        .map(|(_, plan)| plan.as_str())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn explain_reports_the_routing_without_running_the_query() {
    let pool = Pool::start(PoolOptions {
        single_max_estimated_seconds: 5_000.0,
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[0];
    let small = "SELECT k, label FROM dim WHERE weight > 1.0";
    let large = "SELECT k, count(*), sum(v), min(s), max(d) FROM t GROUP BY k";

    let (info, batches) = run(receiver, &format!("EXPLAIN {small}"), ExecutionMode::Auto)
        .await
        .unwrap();
    assert_eq!(info.execution.mode, Backend::Single, "{:?}", info.execution);
    let rows = explain_rows(&batches);
    let routing = plan_of(&rows, "routing").unwrap();
    assert!(
        routing.starts_with("mode: single (requested: auto)\nreason: auto: estimated"),
        "{routing}"
    );
    assert!(plan_of(&rows, "distributed_plan").is_none(), "{rows:?}");

    // EXPLAIN of a large query describes its distributed plan, and no task
    // runs: the other member opens no dataset.
    let other = pool.nodes[1].opener.opens();
    let (info, batches) = run(receiver, &format!("EXPLAIN {large}"), ExecutionMode::Auto)
        .await
        .unwrap();
    assert_eq!(
        info.execution.mode,
        Backend::Streaming,
        "{:?}",
        info.execution
    );
    let distribution = info.execution.distribution.as_ref().unwrap();
    assert!(distribution.distributed, "{distribution:?}");
    assert_eq!(info.estimate.scans, 1);
    assert_eq!(info.stats.execution_tasks, 0, "{:?}", info.stats);
    assert_eq!(pool.nodes[1].opener.opens(), other);
    let rows = explain_rows(&batches);
    assert_eq!(rows.last().unwrap().0, "distributed_plan", "{rows:?}");
    let routing = plan_of(&rows, "routing").unwrap();
    assert!(
        routing.starts_with("mode: streaming (requested: auto)\nreason: auto: estimated"),
        "{routing}"
    );
    assert!(routing.contains("at or above"), "{routing}");
    assert!(
        routing.contains("\ndistribution: stage 1 with 2 tasks"),
        "{routing}"
    );
    assert!(routing.ends_with("; 2 ready members"), "{routing}");
    let distributed = plan_of(&rows, "distributed_plan").unwrap();
    assert!(distributed.contains("DistributedExec"), "{distributed}");
    for stage in &distribution.stages {
        assert!(
            distributed.contains(&format!("Stage {}", stage.stage)),
            "{distributed}"
        );
    }
    // Forcing a mode explains that mode.
    let (info, batches) = run(receiver, &format!("EXPLAIN {large}"), ExecutionMode::Single)
        .await
        .unwrap();
    assert_eq!(info.execution.mode, Backend::Single);
    let rows = explain_rows(&batches);
    assert!(
        plan_of(&rows, "routing")
            .unwrap()
            .starts_with("mode: single (requested: single)"),
        "{rows:?}"
    );
    assert!(plan_of(&rows, "distributed_plan").is_none(), "{rows:?}");
    let error = run(receiver, "EXPLAIN SHOW TABLES", ExecutionMode::Streaming)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::UnsupportedMode);

    // EXPLAIN ANALYZE runs the query: distributed, with its metrics, and
    // the routing after them.
    let (info, batches) = run(
        receiver,
        &format!("EXPLAIN ANALYZE {large}"),
        ExecutionMode::Auto,
    )
    .await
    .unwrap();
    assert_eq!(
        info.execution.mode,
        Backend::Streaming,
        "{:?}",
        info.execution
    );
    assert_ran_distributed(&info);
    let rows = explain_rows(&batches);
    let (plan_type, routing) = rows.last().unwrap();
    assert_eq!(plan_type, "routing", "{rows:?}");
    assert!(
        routing.starts_with("mode: streaming (requested: auto)"),
        "{routing}"
    );
    let analyzed = rows[..rows.len() - 1]
        .iter()
        .map(|(_, plan)| plan.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(analyzed.contains("output_rows"), "{analyzed}");
    pool.wait_until_idle().await;
}

/// A count as EXPLAIN ANALYZE shows it: DataFusion rounds large counts to
/// three significant digits ("1.23 K").
fn shown_count(text: &str) -> f64 {
    let (number, scale) = match text.trim().split_once(' ') {
        None => (text.trim(), 1.0),
        Some((number, "K")) => (number, 1e3),
        Some((number, "M")) => (number, 1e6),
        Some(_) => panic!("not a count: {text}"),
    };
    number.parse::<f64>().unwrap() * scale
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn workers_filter_the_scans_of_their_tasks_at_runtime() {
    // The broadcast join runs on the workers, with its probe-side scan in
    // the same task. When the query's session takes runtime filters, each
    // task's join filters its own scan of t to the keys of dim's rows that
    // the join reads; otherwise every live row of t reaches the join.
    let sql = "SELECT t.id, dim.label FROM t JOIN dim ON t.k = dim.k WHERE dim.weight > 11";
    let expected = common::row_multiset(&reference(sql).await);
    let live = common::live_count() as f64;
    for runtime_filters in [true, false] {
        let pool = Pool::start(PoolOptions {
            runtime_filters,
            ..Default::default()
        })
        .await;
        let (info, batches) = run(
            &pool.nodes[0],
            &format!("EXPLAIN ANALYZE {sql}"),
            ExecutionMode::Streaming,
        )
        .await
        .unwrap();
        assert_ran_distributed(&info);
        let analyzed = plan_of(&explain_rows(&batches), "Plan with Metrics")
            .unwrap()
            .to_string();
        // The workers' join: the probe rows it read, and those that matched.
        let join = analyzed
            .lines()
            .find(|line| line.contains("HashJoinExec: mode=CollectLeft"))
            .unwrap_or_else(|| panic!("{analyzed}"));
        let rate = join.split("probe_hit_rate=").nth(1).unwrap();
        let (hits, probes) = rate[rate.find('(').unwrap() + 1..rate.find(')').unwrap()]
            .split_once('/')
            .unwrap();
        assert_eq!(shown_count(hits), expected.len() as f64, "{join}");
        let probes = shown_count(probes);
        if runtime_filters {
            assert!(probes * 5.0 < live, "{probes} of {live}: {join}");
        } else {
            assert!(probes >= live * 0.99, "{probes} of {live}: {join}");
        }
        let (_, rows) = run(&pool.nodes[0], sql, ExecutionMode::Streaming)
            .await
            .unwrap();
        assert_eq!(common::row_multiset(&rows), expected);
        pool.wait_until_idle().await;
    }
}

/// `fz` has a ZoneMap index on `x`, and its last fragment holds only NaN
/// and -NaN. Lance's ZoneMap orders NaN unlike DataFusion, so a range over
/// floats it answered would skip that fragment, and a -NaN lower bound
/// every other one. Neither the joins' runtime filters over these float
/// keys nor static ranges may lose those rows: every query matches the
/// reference in every mode, with collected and with partitioned joins.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn float_keys_over_a_zone_map_keep_every_row_in_every_mode() {
    let mut queries = Vec::new();
    // Build sides with every key (bounds from -NaN to NaN), with NaN and
    // 1.5, with -NaN and 1.5, and with NaN and -NaN.
    for build in [
        "fk",
        "(SELECT id, x FROM fk WHERE id IN (0, 4))",
        "(SELECT id, x FROM fk WHERE id IN (1, 4))",
        "(SELECT id, x FROM fk WHERE id IN (0, 1))",
    ] {
        queries.push(format!(
            "SELECT z.id, k.id FROM fz z JOIN {build} k ON z.x = k.x"
        ));
        queries.push(format!(
            "SELECT id FROM fz WHERE x IN (SELECT x FROM {build} k)"
        ));
    }
    queries.extend(
        [
            "SELECT z.id, k.id FROM fz z RIGHT JOIN fk k ON z.x = k.x",
            "SELECT k.id, count(z.id) FROM fk k LEFT JOIN fz z ON k.x = z.x GROUP BY k.id",
            "SELECT id FROM fz WHERE x > 50",
            "SELECT id FROM fz WHERE x <= CAST('NaN' AS DOUBLE)",
            "SELECT id FROM fz WHERE x BETWEEN -CAST('NaN' AS DOUBLE) AND 0",
        ]
        .map(str::to_string),
    );
    let mut mismatches = Vec::new();
    for partition_joins in [false, true] {
        let intermediate = tempfile::tempdir().unwrap();
        let pool = Pool::start(PoolOptions {
            partition_joins,
            scales: Some(scales_config(intermediate.path())),
            ..Default::default()
        })
        .await;
        for sql in &queries {
            let expected = common::row_multiset(&reference(sql).await);
            for mode in [
                ExecutionMode::Single,
                ExecutionMode::Streaming,
                ExecutionMode::Scales,
            ] {
                let context = format!("partition_joins {partition_joins}, {mode:?}: {sql}");
                let (_, rows) = run(&pool.nodes[1], sql, mode)
                    .await
                    .unwrap_or_else(|error| panic!("{context}: {error:?}"));
                let rows = common::row_multiset(&rows);
                if rows != expected {
                    mismatches.push(format!(
                        "{context}: {} rows, expected {}",
                        rows.len(),
                        expected.len()
                    ));
                }
            }
        }
        wait_until_removed(intermediate.path()).await;
        pool.wait_until_idle().await;
    }
    assert!(mismatches.is_empty(), "{mismatches:#?}");
}

/// Staged execution with its intermediate outputs in `dir`.
fn scales_config(dir: &std::path::Path) -> ScalesConfig {
    ScalesConfig::new(dir.to_str().unwrap())
}

/// Wait until the staged queries removed their intermediate outputs from
/// `dir` (a query removes them in the background when it ends, and what
/// attempts it stopped waiting for wrote late after [`LATE_WRITE_GRACE`]).
async fn wait_until_removed(dir: &std::path::Path) {
    wait_until_left(dir, &[]).await;
}

/// Wait until `dir` holds the intermediate outputs of the queries in
/// `expected` (sorted) and no others.
async fn wait_until_left(dir: &std::path::Path, expected: &[String]) {
    let start = Instant::now();
    loop {
        let mut left: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        if left == expected {
            return;
        }
        assert!(
            start.elapsed() < LATE_WRITE_GRACE + Duration::from_secs(5),
            "intermediate outputs left: {left:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// A staged query's statistics agree with its plan: every planned stage
/// committed the outputs of all its tasks, every attempt is counted, and
/// the bytes the stages wrote add up.
fn assert_ran_staged(info: &QueryInfo) {
    let stats = &info.stats;
    // Staged stages exchange objects, not streams.
    assert_eq!(stats.exchange, None, "{stats:?}");
    assert!(
        stats.stages.iter().all(|stage| stage.exchange.is_none()),
        "{stats:?}"
    );
    // Workers and builds are measured for streaming tasks only.
    assert!(
        stats.stages.iter().all(
            |stage| (stage.workers, stage.max_worker_tasks, &stage.builds) == (None, None, &None)
        ),
        "{stats:?}"
    );
    let distribution = info.execution.distribution.as_ref().unwrap();
    let planned: Vec<(usize, usize)> = distribution
        .stages
        .iter()
        .map(|stage| (stage.stage, stage.tasks))
        .collect();
    let committed: Vec<(usize, usize)> = stats
        .stages
        .iter()
        .map(|stage| (stage.stage, stage.tasks))
        .collect();
    assert_eq!(committed, planned, "{stats:?}");
    let tasks: usize = planned.iter().map(|(_, tasks)| tasks).sum();
    assert_eq!(
        stats.execution_tasks,
        tasks as u64 + stats.task_retries + stats.recomputed_tasks,
        "{stats:?}"
    );
    assert!(stats.remote_execution_tasks > 0, "{stats:?}");
    assert!(
        stats.remote_execution_tasks < stats.execution_tasks,
        "{stats:?}"
    );
    let written = stats
        .shuffle_bytes
        .expect("staged queries report their bytes");
    assert!(written > 0, "{stats:?}");
    assert_eq!(
        stats
            .stages
            .iter()
            .map(|stage| stage.shuffle_bytes)
            .sum::<u64>(),
        written
    );
    for stage in &stats.stages {
        assert!(stage.min_task_rows <= stage.max_task_rows, "{stage:?}");
        assert!(stage.max_task_rows <= stage.output_rows, "{stage:?}");
        assert_task_times(stage);
        // The query ran every task it committed, timed by its owner.
        assert!(stage.min_task_ms.is_some(), "{stage:?}");
    }
    // Workers reported the time the operators of their tasks took.
    assert!(
        stats
            .stages
            .iter()
            .any(|stage| stage.task_compute_ms.is_some()),
        "{stats:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forced_scales_matches_single_and_the_reference() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    let mut staged = 0;
    for sql in common::UNORDERED.iter().chain(common::JOINS) {
        let expected = common::row_multiset(&reference(sql).await);
        let (info, rows) = run(receiver, sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        assert_eq!(info.execution.mode, Backend::Scales);
        assert_eq!(info.execution.reason, "scales execution was requested");
        if info.execution.distribution.as_ref().unwrap().distributed {
            staged += 1;
            assert_ran_staged(&info);
            assert_eq!(info.stats.task_retries, 0, "{sql}: {:?}", info.stats);
        } else {
            assert_ran_locally(&info);
        }
        assert_eq!(common::row_multiset(&rows), expected, "scales: {sql}");
    }
    assert!(staged >= 20, "only {staged} queries were staged");
    for sql in common::ORDERED {
        let expected = common::rendered_rows(&reference(sql).await);
        let (_, rows) = run(receiver, sql, ExecutionMode::Scales).await.unwrap();
        assert_eq!(common::rendered_rows(&rows), expected, "ordered: {sql}");
    }
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
    // Metadata statements are not staged.
    let error = run(receiver, "SHOW TABLES", ExecutionMode::Scales)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::UnsupportedMode);
}

/// Ordered aggregates whose `ORDER BY`s are the reverse of each other each
/// return their own order in every mode: DataFusion 54 runs some of them in
/// reverse and merges their partial results wrongly (see
/// `lance_context_query::functions`). The expected rows come from the
/// fixture's definition, not from DataFusion.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordered_aggregates_keep_their_own_order_in_every_mode() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let sql = "SELECT k, array_agg(id ORDER BY id), array_agg(id ORDER BY id DESC), \
               string_agg(s, ',' ORDER BY id DESC) \
               FROM t WHERE id < 400 AND k IS NOT NULL GROUP BY k";
    // `k = id % 50` but where `id % 13 = 0`; `s = 's<id % 23>'` but where
    // `id % 19 = 0`, which `string_agg` skips.
    let mut expected: Vec<String> = (0..50)
        .map(|k| {
            let ids: Vec<i64> = (0..400)
                .filter(|id| common::live(*id) && id % 13 != 0 && id % 50 == k)
                .collect();
            let list = |ids: &mut dyn Iterator<Item = &i64>| {
                ids.map(i64::to_string).collect::<Vec<_>>().join(", ")
            };
            let strings: Vec<String> = ids
                .iter()
                .rev()
                .filter(|id| *id % 19 != 0)
                .map(|id| format!("s{}", id % 23))
                .collect();
            format!(
                "{k}|[{}]|[{}]|{}",
                list(&mut ids.iter()),
                list(&mut ids.iter().rev()),
                strings.join(",")
            )
        })
        .collect();
    expected.sort();
    for mode in [
        ExecutionMode::Single,
        ExecutionMode::Streaming,
        ExecutionMode::Scales,
    ] {
        let (info, rows) = run(&pool.nodes[1], sql, mode).await.unwrap();
        assert_eq!(common::row_multiset(&rows), expected, "{mode:?}");
        let distributed = info.execution.distribution.map(|d| d.distributed);
        assert_eq!(
            distributed,
            (mode != ExecutionMode::Single).then_some(true),
            "{mode:?}"
        );
    }
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// Queries of `common::CROSS_STAGE` that run as one task in every mode.
/// DataFusion plans `NOT IN (subquery)` as a null-aware anti join that
/// collects its outer side into one table, which cannot be divided.
const ONE_TASK: &[&str] = &[
    "SELECT id FROM t WHERE k NOT IN (SELECT k FROM t WHERE id BETWEEN 10 AND 20)",
    "SELECT id FROM t WHERE k NOT IN (SELECT k FROM t WHERE id BETWEEN 1 AND 6)",
];

/// Aggregates, joins, DISTINCT, windows, global order, LIMIT and OFFSET keep
/// their meaning across stage boundaries: each query of
/// `common::CROSS_STAGE` returns the reference's rows in every mode, and
/// runs distributed in `streaming` and staged in `scales` (but those of
/// `ONE_TASK`).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cross_stage_queries_match_the_reference_in_every_mode() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    let mut unexpected = Vec::new();
    for (compare, sql) in common::CROSS_STAGE {
        let expected = reference(sql).await;
        for mode in [
            ExecutionMode::Single,
            ExecutionMode::Streaming,
            ExecutionMode::Scales,
        ] {
            let context = format!("{mode:?}: {sql}");
            let (info, rows) = run(receiver, sql, mode)
                .await
                .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            common::assert_same_rows(*compare, &rows, &expected, &context);
            if mode == ExecutionMode::Single {
                assert_ran_locally(&info);
                continue;
            }
            let distributed = info.execution.distribution.as_ref().unwrap().distributed;
            if distributed == ONE_TASK.contains(sql) {
                unexpected.push(format!("{context}: distributed {distributed}"));
            }
            if !distributed {
                assert_ran_locally(&info);
            } else if mode == ExecutionMode::Streaming {
                assert_ran_distributed(&info);
            } else {
                assert_ran_staged(&info);
                assert_eq!(info.stats.task_retries, 0, "{context}: {:?}", info.stats);
            }
        }
    }
    assert!(unexpected.is_empty(), "{unexpected:#?}");
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// A grouped aggregate with FILTER: `AggregateExec` encodes the clause, so
/// its tasks keep it.
const GROUPED_FILTERS: &str = "SELECT k, count(*) FILTER (WHERE v > 300), \
                               min(v) FILTER (WHERE \"order\" = 1), \
                               max(id) FILTER (WHERE s IS NOT NULL) FROM t GROUP BY k";

/// Window aggregates with FILTER return the reference's rows in every mode
/// that runs them and never run in a distributed task, whose plan encoding
/// would drop the clause (`lance_context_query::codec::window_filter`):
/// `auto` runs them locally, and `streaming` and `scales` refuse a query
/// whose window with FILTER would run in a task but run one whose windows
/// run on the owner. A grouped aggregate with FILTER still distributes in
/// `auto`, `streaming` and `scales`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn window_aggregates_with_filter_never_run_in_distributed_tasks() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    let distributed_modes = [
        (ExecutionMode::Streaming, Backend::Streaming),
        (ExecutionMode::Scales, Backend::Scales),
    ];
    let windows = common::TASK_WINDOW_FILTERS
        .iter()
        .map(|query| (query, true))
        .chain(
            common::OWNER_WINDOW_FILTERS
                .iter()
                .map(|query| (query, false)),
        );
    let mut distributed = Vec::new();
    for ((compare, sql, window), in_tasks) in windows {
        let expected = reference(sql).await;
        for mode in [ExecutionMode::Single, ExecutionMode::Auto] {
            let context = format!("{mode:?}: {sql}");
            let (info, rows) = run(receiver, sql, mode)
                .await
                .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            common::assert_same_rows(*compare, &rows, &expected, &context);
            assert_eq!(info.execution.mode, Backend::Single, "{context}");
            assert_ran_locally(&info);
            if mode == ExecutionMode::Auto {
                let reason = format!(
                    "auto: the window aggregate {window} has a FILTER clause, which \
                     distributed tasks cannot run, so the query runs locally"
                );
                assert_eq!(info.execution.reason, reason, "{context}");
                // Every mode was weighed, and the distributed ones are
                // reported unable to keep the clause.
                let infeasible = format!(
                    "cannot keep the FILTER clause of the window aggregate {window} in \
                     distributed tasks"
                );
                let candidates: Vec<(Backend, Option<&str>)> = info
                    .execution
                    .candidates
                    .iter()
                    .map(|candidate| (candidate.mode, candidate.infeasible.as_deref()))
                    .collect();
                assert_eq!(
                    candidates,
                    [
                        (Backend::Single, None),
                        (Backend::Streaming, Some(infeasible.as_str())),
                        (Backend::Scales, Some(infeasible.as_str())),
                    ],
                    "{context}"
                );
            }
        }
        for (mode, backend) in distributed_modes {
            let context = format!("{backend}: {sql}");
            let result = run(receiver, sql, mode).await;
            if in_tasks {
                let message = format!(
                    "{backend} execution cannot run this query: the window aggregate {window} \
                     would run in a distributed task, and DataFusion 54's plan encoding drops \
                     the FILTER clause of a window aggregate; run the query in single or auto \
                     mode"
                );
                assert_eq!(
                    result.unwrap_err(),
                    QueryError::new(ErrorCode::UnsupportedMode, message),
                    "{context}"
                );
                continue;
            }
            let (info, rows) = result.unwrap_or_else(|error| panic!("{context}: {error:?}"));
            common::assert_same_rows(*compare, &rows, &expected, &context);
            if !info.execution.distribution.as_ref().unwrap().distributed {
                assert_ran_locally(&info);
                continue;
            }
            distributed.push(context);
            if mode == ExecutionMode::Streaming {
                assert_ran_distributed(&info);
            } else {
                assert_ran_staged(&info);
            }
        }
    }
    // The windows over the aggregation run above every stage of a
    // distributed plan in both modes.
    let aggregation = common::OWNER_WINDOW_FILTERS[1].1;
    assert_eq!(
        distributed,
        [
            format!("streaming: {aggregation}"),
            format!("scales: {aggregation}")
        ]
    );
    let expected = reference(GROUPED_FILTERS).await;
    for mode in [
        ExecutionMode::Single,
        ExecutionMode::Auto,
        ExecutionMode::Streaming,
        ExecutionMode::Scales,
    ] {
        let context = format!("{mode:?}: {GROUPED_FILTERS}");
        let (info, rows) = run(receiver, GROUPED_FILTERS, mode)
            .await
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        common::assert_same_rows(common::Compare::Multiset, &rows, &expected, &context);
        if mode == ExecutionMode::Single {
            assert_ran_locally(&info);
        } else if info.execution.mode == Backend::Streaming {
            assert_ran_distributed(&info);
        } else {
            assert_eq!(info.execution.mode, Backend::Scales, "{context}");
            assert_ran_staged(&info);
        }
    }
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// With a byte target no stage reaches, adaptive execution runs every stage
/// that reads only shuffled (and broadcast) outputs as one task. Each query
/// of `common::CROSS_STAGE` still returns the reference's rows, every stage
/// planned as several tasks reports one decision, and each stage commits as
/// the tasks it ran as.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_coalescing_keeps_cross_stage_results_and_explains_its_decisions() {
    let intermediate = tempfile::tempdir().unwrap();
    let mut config = scales_config(intermediate.path());
    config.adaptive.coalesce_target_bytes = u64::MAX;
    let pool = Pool::start(PoolOptions {
        scales: Some(config),
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    let mut coalesced = 0;
    for (compare, sql) in common::CROSS_STAGE {
        let expected = reference(sql).await;
        let context = format!("adaptive: {sql}");
        let (info, rows) = run(receiver, sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        common::assert_same_rows(*compare, &rows, &expected, &context);
        let distribution = info.execution.distribution.as_ref().unwrap();
        if !distribution.distributed {
            continue;
        }
        let stats = &info.stats;
        let mut several: Vec<(usize, usize)> = distribution
            .stages
            .iter()
            .filter(|stage| stage.tasks > 1)
            .map(|stage| (stage.stage, stage.tasks))
            .collect();
        several.sort();
        let decided: Vec<(usize, usize)> = stats
            .adaptive
            .iter()
            .map(|decision| (decision.stage, decision.planned_tasks))
            .collect();
        assert_eq!(decided, several, "{context}: {stats:?}");
        for decision in &stats.adaptive {
            let committed = stats
                .stages
                .iter()
                .find(|stage| stage.stage == decision.stage)
                .unwrap_or_else(|| panic!("{context}: {decision:?} was not committed"));
            assert_eq!(committed.tasks, decision.tasks, "{context}: {decision:?}");
            match decision.decision {
                "coalesced" => {
                    assert_eq!(decision.tasks, 1, "{context}: {decision:?}");
                    assert_eq!(committed.planned_tasks, Some(decision.planned_tasks));
                    assert!(decision.input_bytes.is_some(), "{context}: {decision:?}");
                    assert_eq!(decision.input_bytes, decision.max_task_input_bytes);
                    coalesced += 1;
                }
                "splits_sources" | "task_dependent" | "no_shuffle_input" => {
                    assert_eq!(decision.tasks, decision.planned_tasks, "{context}");
                    assert_eq!(committed.planned_tasks, None, "{context}");
                    assert_eq!(decision.input_bytes, None, "{context}");
                }
                other => panic!("{context}: unexpected decision {other}: {decision:?}"),
            }
        }
        // Every task the stages ran as ran once.
        let ran: usize = stats.stages.iter().map(|stage| stage.tasks).sum();
        assert_eq!(stats.task_retries, 0, "{context}: {stats:?}");
        assert_eq!(
            stats.execution_tasks,
            ran as u64 + stats.recomputed_tasks,
            "{context}: {stats:?}"
        );
    }
    assert!(coalesced > 0, "no stage was coalesced");
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// Committed outputs of coalesced stages that are lost are recomputed from
/// their lineage with the same groups: the query returns the reference's
/// rows, and each task a stage ran as (not each planned task) runs again
/// exactly once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lost_outputs_of_coalesced_stages_are_recomputed_with_their_groups() {
    let intermediate = tempfile::tempdir().unwrap();
    // Once committed, every first attempt of every task loses an output.
    let faults = Arc::new(SeededFaults::new(
        1,
        FaultRates {
            lose: 1.0,
            ..FaultRates::default()
        },
        1,
    ));
    let mut config = faulty_scales_config(intermediate.path(), &faults);
    config.adaptive.coalesce_target_bytes = u64::MAX;
    let pool = Pool::start(PoolOptions {
        scales: Some(config),
        ..Default::default()
    })
    .await;
    for sql in [
        "SELECT k, count(*), min(v), max(id) FROM t GROUP BY k",
        "SELECT a.k, count(*), sum(b.v) FROM t a JOIN t b ON a.k = b.k GROUP BY a.k",
    ] {
        let (info, rows) = run(&pool.nodes[0], sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        assert_eq!(
            common::row_multiset(&rows),
            common::row_multiset(&reference(sql).await),
            "{sql}"
        );
        let stats = &info.stats;
        assert!(
            stats
                .adaptive
                .iter()
                .any(|decision| decision.decision == "coalesced"),
            "{sql}: {stats:?}"
        );
        let ran: u64 = stats.stages.iter().map(|stage| stage.tasks as u64).sum();
        let planned: u64 = info
            .execution
            .distribution
            .as_ref()
            .unwrap()
            .stages
            .iter()
            .map(|stage| stage.tasks as u64)
            .sum();
        assert!(ran < planned, "{sql}: {stats:?}");
        assert_eq!(stats.recomputed_tasks, ran, "{sql}: {stats:?}");
        assert_eq!(
            stats.execution_tasks,
            ran + stats.task_retries + stats.recomputed_tasks,
            "{sql}: {stats:?}"
        );
    }
    assert!(faults.injected().lost > 0, "{:?}", faults.injected());
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// Joins whose planned build input commits about five times the bytes of
/// their probe input (`v` is `id / 2`: `v % 2 = 0` keeps a quarter of the
/// rows, `v % 10 = 0` a twentieth). Both inputs project the same columns and
/// both filters estimate alike, so the planner keeps the written order; the
/// filters are on a column outside the join keys, so the optimizer cannot
/// copy either one to the other input.
const SWAPPED_JOINS: &[&str] = &[
    "SELECT count(*), sum(a.v), sum(b.v) FROM t a JOIN t b ON a.id = b.id WHERE a.v % 2 = 0 AND b.v % 10 = 0",
    "SELECT a.k, count(b.k) FROM t a LEFT JOIN (SELECT id, k FROM t WHERE v % 10 = 0) b ON a.id = b.id WHERE a.v % 2 = 0 GROUP BY a.k",
    "SELECT count(*) FROM t a WHERE a.v % 2 = 0 AND EXISTS (SELECT 1 FROM t b WHERE b.id = a.id AND b.v % 10 = 0)",
];

/// The join selections a staged query reported agree with the committed
/// sizes they report; returns how many joins were swapped.
fn checked_join_selections(context: &str, info: &QueryInfo) -> usize {
    let stages: Vec<usize> = info
        .execution
        .distribution
        .as_ref()
        .map(|distribution| {
            distribution
                .stages
                .iter()
                .map(|stage| stage.stage)
                .collect()
        })
        .unwrap_or_default();
    let mut swapped = 0;
    for join in &info.stats.adaptive_joins {
        assert!(stages.contains(&join.stage), "{context}: {join:?}");
        match (join.decision, join.build_bytes, join.probe_bytes) {
            ("swapped", Some(build), Some(probe)) => {
                assert!(build > probe, "{context}: {join:?}");
                swapped += 1;
            }
            ("build_smaller", Some(build), Some(probe)) => {
                assert!(build <= probe, "{context}: {join:?}")
            }
            ("unknown_sizes", build, probe) => {
                assert!(build.is_none() || probe.is_none(), "{context}: {join:?}")
            }
            ("unswappable", _, _) => {}
            _ => panic!("{context}: inconsistent join selection {join:?}"),
        }
    }
    swapped
}

/// Adaptive join selection: every partitioned hash join of a staged query
/// builds from its smaller committed input, results stay those of the
/// reference, and each join's selection is reported with its sizes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_join_selection_keeps_cross_stage_results_and_explains_each_join() {
    let intermediate = tempfile::tempdir().unwrap();
    let mut config = scales_config(intermediate.path());
    config.adaptive.swap_join_inputs = true;
    let pool = Pool::start(PoolOptions {
        scales: Some(config),
        partition_joins: true,
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    let queries = common::CROSS_STAGE.iter().copied().chain(
        SWAPPED_JOINS
            .iter()
            .map(|sql| (common::Compare::Multiset, *sql)),
    );
    let (mut selected, mut swapped) = (0, 0);
    for (compare, sql) in queries {
        let expected = reference(sql).await;
        let context = format!("adaptive joins: {sql}");
        let (info, rows) = run(receiver, sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        common::assert_same_rows(compare, &rows, &expected, &context);
        eprintln!("{context}: {:?}", info.stats.adaptive_joins);
        selected += info.stats.adaptive_joins.len();
        let query_swaps = checked_join_selections(&context, &info);
        if SWAPPED_JOINS.contains(&sql) {
            assert!(query_swaps > 0, "{context}: {:?}", info.stats);
        }
        swapped += query_swaps;
        assert_eq!(info.stats.task_retries, 0, "{context}: {:?}", info.stats);
    }
    assert!(selected > swapped && swapped > 0, "{selected} {swapped}");
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// Committed outputs of a stage whose join was swapped, and of the stages
/// it reads, are recomputed after they are lost; the stage reruns with the
/// swapped plan (and its coalescing groups) and the results stay complete.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lost_outputs_of_swapped_joins_are_recomputed_with_the_selected_plan() {
    let intermediate = tempfile::tempdir().unwrap();
    let faults = Arc::new(SeededFaults::new(
        3,
        FaultRates {
            lose: 1.0,
            ..FaultRates::default()
        },
        1,
    ));
    let mut config = faulty_scales_config(intermediate.path(), &faults);
    config.adaptive.swap_join_inputs = true;
    config.adaptive.coalesce_target_bytes = u64::MAX;
    let pool = Pool::start(PoolOptions {
        scales: Some(config),
        partition_joins: true,
        ..Default::default()
    })
    .await;
    for sql in SWAPPED_JOINS {
        let (info, rows) = run(&pool.nodes[0], sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        assert_eq!(
            common::row_multiset(&rows),
            common::row_multiset(&reference(sql).await),
            "{sql}"
        );
        assert!(
            checked_join_selections(sql, &info) > 0,
            "{sql}: {:?}",
            info.stats
        );
        let stats = &info.stats;
        let ran: u64 = stats.stages.iter().map(|stage| stage.tasks as u64).sum();
        assert_eq!(stats.recomputed_tasks, ran, "{sql}: {stats:?}");
        assert_eq!(
            stats.execution_tasks,
            ran + stats.task_retries + stats.recomputed_tasks,
            "{sql}: {stats:?}"
        );
    }
    assert!(faults.injected().lost > 0, "{:?}", faults.injected());
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// Stages whose committed inputs prove them empty run no tasks and commit
/// as empty, under broadcast and under partitioned joins; results stay those
/// of the reference (global aggregates and grouping sets still return their
/// rows, outer and anti joins keep their preserved rows, and those stages
/// run), and every eliminated stage is reported.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stages_whose_committed_inputs_are_empty_run_no_tasks() {
    // Whether a stage of the query runs no tasks.
    let cases = [
        ("SELECT k, count(*), max(v) FROM t WHERE id < 0 GROUP BY k", true),
        ("SELECT a.id, b.id FROM t a JOIN t b ON a.k = b.k WHERE b.id < 0", true),
        ("SELECT DISTINCT a.s FROM t a JOIN t b ON a.\"order\" = b.\"order\" WHERE a.id < 0", true),
        ("SELECT count(*), sum(v), max(s) FROM t WHERE id < 0", false),
        ("SELECT k, count(*) FROM t WHERE id < 0 GROUP BY CUBE (k)", false),
        ("SELECT a.id, b.id FROM t a LEFT JOIN (SELECT * FROM t WHERE id < 0) b ON a.k = b.k WHERE a.id < 50", false),
        ("SELECT a.id FROM t a WHERE a.id < 40 AND NOT EXISTS (SELECT 1 FROM t b WHERE b.k = a.k AND b.id < 0)", false),
    ];
    for partition_joins in [false, true] {
        let intermediate = tempfile::tempdir().unwrap();
        let mut config = scales_config(intermediate.path());
        config.adaptive.skip_empty_stages = true;
        config.adaptive.coalesce_target_bytes = u64::MAX;
        config.adaptive.swap_join_inputs = true;
        let pool = Pool::start(PoolOptions {
            scales: Some(config),
            partition_joins,
            ..Default::default()
        })
        .await;
        let receiver = &pool.nodes[1];
        for (sql, eliminated) in cases {
            let context = format!("{sql} (partitioned joins: {partition_joins})");
            let (info, rows) = run(receiver, sql, ExecutionMode::Scales)
                .await
                .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            assert_eq!(
                common::row_multiset(&rows),
                common::row_multiset(&reference(sql).await),
                "{context}"
            );
            let stats = &info.stats;
            eprintln!("{context}: {:?} {:?}", stats.adaptive, stats.stages);
            let empty: Vec<usize> = stats
                .adaptive
                .iter()
                .filter(|decision| decision.decision == "empty_inputs")
                .map(|decision| {
                    assert_eq!(decision.tasks, 0, "{context}: {decision:?}");
                    decision.stage
                })
                .collect();
            for stage in &empty {
                let committed = stats
                    .stages
                    .iter()
                    .find(|committed| committed.stage == *stage)
                    .unwrap_or_else(|| panic!("{context}: stage {stage} was not committed"));
                assert_eq!(committed.tasks, 0, "{context}: {committed:?}");
                assert_eq!(committed.output_rows, 0, "{context}: {committed:?}");
            }
            assert_eq!(!empty.is_empty(), eliminated, "{context}: {stats:?}");
            let ran: u64 = stats.stages.iter().map(|stage| stage.tasks as u64).sum();
            assert_eq!(stats.execution_tasks, ran, "{context}: {stats:?}");
        }
        wait_until_removed(intermediate.path()).await;
        pool.wait_until_idle().await;
    }
}

/// Joins on a hot key: `hk` is 1 for nine rows of `t` in ten, so the planned
/// task of each join stage that the key hashes to reads most of that input.
/// The other input is small, and every query groups the joined rows, so a
/// shuffle reads the join stage.
const SKEWED_JOINS: &[&str] = &[
    "SELECT b.s, count(*), sum(a.v) FROM (SELECT CASE WHEN id % 10 = 0 THEN id ELSE 1 END AS hk, v FROM t) a JOIN (SELECT id, s FROM t WHERE id < 300) b ON a.hk = b.id GROUP BY b.s",
    "SELECT a.hk % 5, count(b.id), sum(a.v) FROM (SELECT CASE WHEN id % 10 = 0 THEN id ELSE 1 END AS hk, v FROM t) a LEFT JOIN (SELECT id FROM t WHERE id < 300) b ON a.hk = b.id GROUP BY a.hk % 5",
    "SELECT a.r, count(*), sum(a.v) FROM (SELECT CASE WHEN id % 10 = 0 THEN id ELSE 1 END AS hk, id % 5 AS r, v FROM t) a WHERE EXISTS (SELECT 1 FROM t b WHERE b.id = a.hk AND b.id < 300) GROUP BY a.r",
    "SELECT a.r, count(*), sum(a.v) FROM (SELECT CASE WHEN id % 10 = 0 THEN id ELSE 1 END AS hk, id % 5 AS r, v FROM t) a WHERE NOT EXISTS (SELECT 1 FROM t b WHERE b.id = a.hk AND b.id < 300) GROUP BY a.r",
];

/// Staged execution that splits skewed tasks of partitioned hash joins.
fn skew_config(mut config: ScalesConfig) -> ScalesConfig {
    config.adaptive.skew_threshold_bytes = 1;
    config.adaptive.skew_factor = 3;
    config
}

/// The one split decision of a staged query of [`SKEWED_JOINS`], checked
/// against the stage it split and the query's other decisions.
fn checked_split(context: &str, info: &QueryInfo) -> (usize, usize) {
    let stats = &info.stats;
    let split: Vec<_> = stats
        .adaptive
        .iter()
        .filter(|decision| decision.decision == "split_skewed")
        .collect();
    assert_eq!(split.len(), 1, "{context}: {stats:?}");
    let decision = split[0];
    let [skewed] = decision.splits.as_slice() else {
        panic!("{context}: one task splits: {decision:?}");
    };
    assert!(skewed.parts >= 2, "{context}: {decision:?}");
    assert_eq!(
        decision.tasks,
        decision.planned_tasks + skewed.parts - 1,
        "{context}: {decision:?}"
    );
    assert!(skewed.planned_task < decision.planned_tasks, "{context}");
    assert!(
        skewed.input_bytes > skewed.median_bytes.saturating_mul(3),
        "{context}: {decision:?}"
    );
    assert!(
        skewed.max_part_bytes < skewed.input_bytes,
        "{context}: {decision:?}"
    );
    let committed = stats
        .stages
        .iter()
        .find(|stage| stage.stage == decision.stage)
        .unwrap_or_else(|| panic!("{context}: {decision:?} was not committed"));
    assert_eq!(committed.tasks, decision.tasks, "{context}: {committed:?}");
    assert_eq!(
        committed.planned_tasks,
        Some(decision.planned_tasks),
        "{context}: {committed:?}"
    );
    assert!(
        stats
            .stages
            .iter()
            .any(|stage| stage.stage == skewed.input_stage),
        "{context}: {stats:?}"
    );
    for other in stats
        .adaptive
        .iter()
        .filter(|other| other.stage != decision.stage)
    {
        assert!(
            matches!(
                other.decision,
                "splits_sources" | "not_skewed" | "task_dependent" | "no_shuffle_input"
            ),
            "{context}: {other:?}"
        );
        assert!(other.splits.is_empty(), "{context}: {other:?}");
    }
    (decision.stage, skewed.parts)
}

/// Skew splits: the planned task of each join stage that reads most of the
/// hot input runs as parts that each read a range of that input's
/// producers, results stay those of the reference, the stage commits as the
/// tasks it ran as, and every split is reported in `stats.adaptive` and by
/// EXPLAIN ANALYZE.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn skewed_join_tasks_split_and_keep_cross_stage_results() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(skew_config(scales_config(intermediate.path()))),
        partition_joins: true,
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    for sql in SKEWED_JOINS {
        let context = format!("skew splits: {sql}");
        let (info, rows) = run(receiver, sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        assert_eq!(
            common::row_multiset(&rows),
            common::row_multiset(&reference(sql).await),
            "{context}"
        );
        let stats = &info.stats;
        eprintln!("{context}: {:?} {:?}", stats.adaptive, stats.stages);
        checked_split(&context, &info);
        // Every task the stages ran as ran once.
        let ran: usize = stats.stages.iter().map(|stage| stage.tasks).sum();
        assert_eq!(stats.task_retries, 0, "{context}: {stats:?}");
        assert_eq!(stats.recomputed_tasks, 0, "{context}: {stats:?}");
        assert_eq!(stats.execution_tasks, ran as u64, "{context}: {stats:?}");
    }
    let (info, batches) = run(
        receiver,
        &format!("EXPLAIN ANALYZE {}", SKEWED_JOINS[0]),
        ExecutionMode::Scales,
    )
    .await
    .unwrap();
    let (stage, parts) = checked_split("EXPLAIN ANALYZE", &info);
    let analyzed = explain_rows(&batches)
        .into_iter()
        .map(|(_, plan)| plan)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        analyzed.contains(&format!("adaptive stage {stage}=[split_skewed, ")),
        "{analyzed}"
    );
    assert!(
        analyzed.contains(&format!(", parts={parts}, ")),
        "{analyzed}"
    );
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// Committed outputs of a stage that split a skewed task, and of the stages
/// it reads, are recomputed after they are lost: the stage reruns with the
/// same parts and producer ranges, each task it ran as (each part of the
/// split task) runs again exactly once, and the results stay complete.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lost_outputs_of_split_stages_are_recomputed_with_their_parts() {
    let intermediate = tempfile::tempdir().unwrap();
    let faults = Arc::new(SeededFaults::new(
        5,
        FaultRates {
            lose: 1.0,
            ..FaultRates::default()
        },
        1,
    ));
    let pool = Pool::start(PoolOptions {
        scales: Some(skew_config(faulty_scales_config(
            intermediate.path(),
            &faults,
        ))),
        partition_joins: true,
        ..Default::default()
    })
    .await;
    for sql in &SKEWED_JOINS[..2] {
        let (info, rows) = run(&pool.nodes[0], sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        assert_eq!(
            common::row_multiset(&rows),
            common::row_multiset(&reference(sql).await),
            "{sql}"
        );
        checked_split(sql, &info);
        let stats = &info.stats;
        let ran: u64 = stats.stages.iter().map(|stage| stage.tasks as u64).sum();
        assert_eq!(stats.recomputed_tasks, ran, "{sql}: {stats:?}");
        assert_eq!(
            stats.execution_tasks,
            ran + stats.task_retries + stats.recomputed_tasks,
            "{sql}: {stats:?}"
        );
    }
    assert!(faults.injected().lost > 0, "{:?}", faults.injected());
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// Queries that read one subquery twice, and whether a stage of the second
/// read computes the same rows as one of the first (aggregates of `id` are
/// exact; floating-point sums of `v` depend on the order of their input).
const REPEATED_SUBQUERIES: &[(&str, bool)] = &[
    // A common table expression joined with itself: one stage reads both.
    ("WITH g AS (SELECT k, count(*) AS n, sum(id) AS total FROM t GROUP BY k) SELECT a.k, a.n, a.total, b.n, b.total FROM g a JOIN g b ON a.k = b.k", true),
    // The same aggregate twice.
    ("SELECT k, count(*), min(id) FROM t GROUP BY k UNION ALL SELECT k, count(*), min(id) FROM t GROUP BY k", true),
    // TPC-H Q15's shape: the view's maximum selects rows of the view.
    ("WITH revenue AS (SELECT k AS supplier_no, sum(id) AS total_revenue FROM t GROUP BY k) SELECT supplier_no, total_revenue FROM revenue WHERE total_revenue = (SELECT max(total_revenue) FROM revenue)", true),
    // Two scalar subqueries over one view: two stages read it.
    ("WITH g AS (SELECT k, sum(id) AS total FROM t GROUP BY k) SELECT (SELECT max(total) FROM g) AS top, (SELECT min(total) FROM g) AS bottom", true),
    ("WITH g AS (SELECT k, count(*) AS n, sum(v) AS total FROM t GROUP BY k) SELECT a.k, a.n, a.total, b.n, b.total FROM g a JOIN g b ON a.k = b.k", false),
];

/// The stages a staged query reused, each checked against what it ran: a
/// reused stage committed nothing, and every task it planned for the stages
/// that ran ran once.
fn checked_reuse(context: &str, info: &QueryInfo) -> Vec<(usize, usize)> {
    let stats = &info.stats;
    let reused: Vec<(usize, usize)> = stats
        .reused_stages
        .iter()
        .map(|reused| (reused.stage, reused.reuses))
        .collect();
    let distribution = info.execution.distribution.as_ref().unwrap();
    for (stage, reuses) in &reused {
        assert!(
            stats
                .stages
                .iter()
                .all(|committed| committed.stage != *stage),
            "{context}: {stats:?}"
        );
        assert!(
            stats
                .stages
                .iter()
                .any(|committed| committed.stage == *reuses),
            "{context}: {stats:?}"
        );
        assert!(
            distribution
                .stages
                .iter()
                .all(|planned| planned.stage != *stage),
            "{context}: {distribution:?}"
        );
    }
    let committed: Vec<(usize, usize)> = stats
        .stages
        .iter()
        .map(|stage| (stage.stage, stage.tasks))
        .collect();
    let planned: Vec<(usize, usize)> = distribution
        .stages
        .iter()
        .map(|stage| (stage.stage, stage.tasks))
        .collect();
    assert_eq!(committed, planned, "{context}: {stats:?}");
    let ran: u64 = stats.stages.iter().map(|stage| stage.tasks as u64).sum();
    assert_eq!(
        stats.execution_tasks,
        ran + stats.task_retries + stats.recomputed_tasks,
        "{context}: {stats:?}"
    );
    reused
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stages_that_compute_the_same_rows_run_once() {
    for reuse in [true, false] {
        let intermediate = tempfile::tempdir().unwrap();
        let mut config = scales_config(intermediate.path());
        config.reuse_exchanges = reuse;
        let pool = Pool::start(PoolOptions {
            scales: Some(config),
            ..Default::default()
        })
        .await;
        let receiver = &pool.nodes[1];
        for (sql, reproducible) in REPEATED_SUBQUERIES {
            let context = format!("{sql} (reuse: {reuse})");
            let (info, rows) = run(receiver, sql, ExecutionMode::Scales)
                .await
                .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            assert_eq!(
                common::row_multiset(&rows),
                common::row_multiset(&reference(sql).await),
                "{context}"
            );
            let reused = checked_reuse(&context, &info);
            eprintln!(
                "{context}: reused {reused:?}, stages {:?}",
                info.stats.stages
            );
            assert_eq!(!reused.is_empty(), reuse && *reproducible, "{context}");

            // EXPLAIN shows the same decision before anything runs.
            let (explained, batches) =
                run(receiver, &format!("EXPLAIN {sql}"), ExecutionMode::Scales)
                    .await
                    .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            assert_eq!(explained.stats.execution_tasks, 0, "{context}");
            let rows = explain_rows(&batches);
            let described = plan_of(&rows, "distributed_plan").unwrap();
            let line = described.lines().next().unwrap();
            for (stage, reuses) in &reused {
                assert!(
                    line.contains(&format!("reused stage {stage}=[stage {reuses}]")),
                    "{context}: {line}"
                );
            }
            assert_eq!(line.contains("reused stage"), !reused.is_empty(), "{line}");
            assert_eq!(
                explained.execution.distribution, info.execution.distribution,
                "{context}"
            );
        }
        wait_until_removed(intermediate.path()).await;
        pool.wait_until_idle().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lost_outputs_of_reused_stages_are_recomputed_for_every_consumer() {
    let intermediate = tempfile::tempdir().unwrap();
    // Once committed, every task of every stage loses an output.
    let faults = Arc::new(SeededFaults::new(
        3,
        FaultRates {
            lose: 1.0,
            ..FaultRates::default()
        },
        1,
    ));
    let mut config = faulty_scales_config(intermediate.path(), &faults);
    config.reuse_exchanges = true;
    let pool = Pool::start(PoolOptions {
        scales: Some(config),
        ..Default::default()
    })
    .await;
    for (sql, reproducible) in REPEATED_SUBQUERIES {
        let (info, rows) = run(&pool.nodes[0], sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        assert_eq!(
            common::row_multiset(&rows),
            common::row_multiset(&reference(sql).await),
            "{sql}"
        );
        let reused = checked_reuse(sql, &info);
        eprintln!("{sql}: reused {reused:?}, stats {:?}", info.stats);
        assert_eq!(!reused.is_empty(), *reproducible, "{sql}");
        assert!(info.stats.recomputed_tasks > 0, "{sql}: {:?}", info.stats);
    }
    assert!(faults.injected().lost > 0, "{:?}", faults.injected());
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// Staged execution with every adaptive rule: coalescing to a target (off
/// at 0), skew splits, join selection and empty stages.
fn adaptive_config(config: ScalesConfig, coalesce_target_bytes: u64) -> ScalesConfig {
    let mut config = skew_config(config);
    config.adaptive.coalesce_target_bytes = coalesce_target_bytes;
    config.adaptive.swap_join_inputs = true;
    config.adaptive.skip_empty_stages = true;
    config
}

/// The adaptive decisions of a staged query, each checked against the
/// stage it committed: the stage ran as the tasks its decision says, and a
/// stage whose decision failed ran as planned, without splits or selected
/// joins.
fn checked_decisions(context: &str, info: &QueryInfo) -> Vec<&'static str> {
    let stats = &info.stats;
    stats
        .adaptive
        .iter()
        .map(|decision| {
            let committed = stats
                .stages
                .iter()
                .find(|stage| stage.stage == decision.stage)
                .unwrap_or_else(|| panic!("{context}: {decision:?} was not committed"));
            assert_eq!(committed.tasks, decision.tasks, "{context}: {decision:?}");
            if decision.decision == "decision_failed" {
                assert_eq!(decision.tasks, decision.planned_tasks, "{context}");
                assert_eq!(committed.planned_tasks, None, "{context}: {committed:?}");
                assert_eq!(decision.input_bytes, None, "{context}: {decision:?}");
                assert!(decision.splits.is_empty(), "{context}: {decision:?}");
                assert!(
                    stats
                        .adaptive_joins
                        .iter()
                        .all(|join| join.stage != decision.stage),
                    "{context}: {stats:?}"
                );
            }
            decision.decision
        })
        .collect()
}

/// Every adaptive decision fails after it is made, before it applies: each
/// stage runs as planned (its planned tasks, no splits, its planned joins,
/// even over empty inputs), results stay those of the reference, and every
/// stage reports `decision_failed` in `stats.adaptive` and EXPLAIN ANALYZE.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failed_adaptive_decisions_run_stages_as_planned() {
    let intermediate = tempfile::tempdir().unwrap();
    let faults = Arc::new(SeededFaults::new(
        7,
        FaultRates {
            adapt: 1.0,
            ..FaultRates::default()
        },
        1,
    ));
    let pool = Pool::start(PoolOptions {
        scales: Some(adaptive_config(
            faulty_scales_config(intermediate.path(), &faults),
            u64::MAX,
        )),
        partition_joins: true,
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    let empty = "SELECT k, count(*), max(v) FROM t WHERE id < 0 GROUP BY k";
    let mut failed = 0;
    for sql in SKEWED_JOINS
        .iter()
        .chain(SWAPPED_JOINS)
        .chain(std::iter::once(&empty))
    {
        let context = format!("failed decisions: {sql}");
        let (info, rows) = run(receiver, sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        assert_eq!(
            common::row_multiset(&rows),
            common::row_multiset(&reference(sql).await),
            "{context}"
        );
        let stats = &info.stats;
        eprintln!("{context}: {:?} {:?}", stats.adaptive, stats.stages);
        let decisions = checked_decisions(&context, &info);
        // Every stage that ran decided, and its decision failed.
        assert_eq!(decisions.len(), stats.stages.len(), "{context}: {stats:?}");
        assert!(
            decisions
                .iter()
                .all(|decision| *decision == "decision_failed"),
            "{context}: {stats:?}"
        );
        assert!(stats.adaptive_joins.is_empty(), "{context}: {stats:?}");
        // Each stage ran its planned tasks, each once.
        let planned: usize = info
            .execution
            .distribution
            .as_ref()
            .unwrap()
            .stages
            .iter()
            .filter(|stage| stats.stages.iter().any(|ran| ran.stage == stage.stage))
            .map(|stage| stage.tasks)
            .sum();
        let ran: usize = stats.stages.iter().map(|stage| stage.tasks).sum();
        assert_eq!(ran, planned, "{context}: {stats:?}");
        assert_eq!(stats.execution_tasks, ran as u64, "{context}: {stats:?}");
        failed += decisions.len();
    }
    assert_eq!(faults.injected().adapt, failed as u64);
    let (info, batches) = run(
        receiver,
        &format!("EXPLAIN ANALYZE {}", SKEWED_JOINS[0]),
        ExecutionMode::Scales,
    )
    .await
    .unwrap();
    checked_decisions("EXPLAIN ANALYZE", &info);
    let analyzed = explain_rows(&batches)
        .into_iter()
        .map(|(_, plan)| plan)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!info.stats.adaptive.is_empty());
    for decision in &info.stats.adaptive {
        assert!(
            analyzed.contains(&format!(
                "adaptive stage {}=[decision_failed, tasks={} of {}]",
                decision.stage, decision.tasks, decision.planned_tasks
            )),
            "{analyzed}"
        );
    }
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// Staged queries with every adaptive rule survive faults at every point,
/// failed adaptive decisions included: results stay those of the reference,
/// some stages adapt (coalesced, swapped, then split) while others' decisions
/// fail, every stage commits as the tasks its decision says, a join is
/// swapped unless its stage's decision failed, and lost outputs are
/// recomputed with the stage's adaptation, whether it applied or failed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_staged_queries_survive_faults_at_every_point() {
    for (seed, coalesce_target_bytes) in [(13, u64::MAX), (17, 0)] {
        let intermediate = tempfile::tempdir().unwrap();
        let faults = Arc::new(SeededFaults::new(
            seed,
            FaultRates {
                before_task: 0.15,
                while_writing: 0.15,
                after_write: 0.15,
                before_read: 0.15,
                lose: 0.25,
                duplicate: 0.15,
                adapt: 0.3,
                ..FaultRates::default()
            },
            1,
        ));
        let pool = Pool::start(PoolOptions {
            scales: Some(adaptive_config(
                faulty_scales_config(intermediate.path(), &faults),
                coalesce_target_bytes,
            )),
            partition_joins: true,
            ..Default::default()
        })
        .await;
        let queries: Vec<(common::Compare, &str)> = if coalesce_target_bytes > 0 {
            // Each swapped join runs three times: its stage's decision fails
            // in some runs only (at the adapt rate, all nine in about one run
            // in 50,000).
            common::CROSS_STAGE
                .iter()
                .copied()
                .chain(
                    SWAPPED_JOINS
                        .iter()
                        .cycle()
                        .take(3 * SWAPPED_JOINS.len())
                        .map(|sql| (common::Compare::Multiset, *sql)),
                )
                .collect()
        } else {
            // Without coalescing, skewed tasks split. Each query runs three
            // times: its split stage's decision fails in some runs only.
            SKEWED_JOINS
                .iter()
                .cycle()
                .take(3 * SKEWED_JOINS.len())
                .map(|sql| (common::Compare::Multiset, *sql))
                .collect()
        };
        // Few first attempts reach some points: without coalescing, about 35
        // of a phase's 104 first attempts reach after_write (most join and
        // aggregation attempts find an input lost first, and scan attempts
        // fail while writing one of their four outputs), so its 12 queries
        // inject no after_write fault in about one phase in 200. A phase that
        // left a point without a fault runs its repeated queries again, up to
        // eight more times.
        let repeated = if coalesce_target_bytes > 0 {
            SWAPPED_JOINS
        } else {
            SKEWED_JOINS
        };
        let mut queries = std::collections::VecDeque::from(queries);
        let (mut runs, mut rounds) = (0, 0);
        let mut decisions: Vec<&str> = Vec::new();
        let (mut recovered, mut swapped) = (0, 0);
        while let Some((compare, sql)) = queries.pop_front() {
            runs += 1;
            let context = format!("adaptive faults (target {coalesce_target_bytes}): {sql}");
            let expected = reference(sql).await;
            let (info, rows) = run(&pool.nodes[1], sql, ExecutionMode::Scales)
                .await
                .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            common::assert_same_rows(compare, &rows, &expected, &context);
            let query_decisions = checked_decisions(&context, &info);
            let query_swaps = checked_join_selections(&context, &info);
            if SWAPPED_JOINS.contains(&sql) {
                // A stage whose decision failed selects no join; otherwise
                // the join builds from its smaller committed input.
                if info.stats.adaptive_joins.is_empty() {
                    assert!(
                        query_decisions.contains(&"decision_failed"),
                        "{context}: no join selected: {:?}",
                        info.stats
                    );
                } else {
                    assert!(query_swaps > 0, "{context}: {:?}", info.stats);
                }
            }
            decisions.extend(query_decisions);
            swapped += query_swaps;
            if info.stats.task_retries + info.stats.recomputed_tasks > 0 {
                recovered += 1;
            }
            if queries.is_empty() && rounds < 8 && !every_point_failed(&faults.injected()) {
                rounds += 1;
                queries.extend(repeated.iter().map(|sql| (common::Compare::Multiset, *sql)));
            }
        }
        let count = |name: &str| {
            decisions
                .iter()
                .filter(|decision| **decision == name)
                .count()
        };
        let injected = faults.injected();
        println!(
            "target {coalesce_target_bytes}: injected faults {injected:?}; {recovered} of {runs} \
             queries recovered; {} decisions failed, {} coalesced, {} split, {swapped} joins swapped",
            count("decision_failed"),
            count("coalesced"),
            count("split_skewed"),
        );
        assert!(every_point_failed(&injected), "{injected:?}");
        // Each injected failure is a reported failed decision.
        assert_eq!(count("decision_failed") as u64, injected.adapt);
        if coalesce_target_bytes > 0 {
            assert!(count("coalesced") > 0 && swapped > 0, "{decisions:?}");
        } else {
            assert!(count("split_skewed") > 0, "{decisions:?}");
        }
        assert!(
            recovered * 2 >= runs,
            "only {recovered} of {runs} queries recovered from faults"
        );
        wait_until_removed(intermediate.path()).await;
        pool.wait_until_idle().await;
    }
}

/// Whether `injected` holds a fault at every point but `slow`.
fn every_point_failed(injected: &InjectedFaults) -> bool {
    injected.before_task > 0
        && injected.while_writing > 0
        && injected.after_write > 0
        && injected.before_read > 0
        && injected.lost > 0
        && injected.duplicates > 0
        && injected.adapt > 0
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn auto_routes_three_ways_when_it_selects_scales() {
    // dim's one small fragment estimates below the single threshold; t's
    // scans estimate above the streaming threshold.
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        single_max_estimated_seconds: 5_000.0,
        streaming_max_estimated_seconds: Some(5_001.0),
        auto_scales: true,
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[0];
    let small = "SELECT k, label FROM dim WHERE weight > 1.0";
    let (info, rows) = run(receiver, small, ExecutionMode::Auto).await.unwrap();
    assert_eq!(info.execution.mode, Backend::Single, "{:?}", info.execution);
    assert_ran_locally(&info);
    assert_eq!(
        common::row_multiset(&rows),
        common::row_multiset(&reference(small).await)
    );
    // Every mode this node can run was weighed.
    let modes: Vec<Backend> = info
        .execution
        .candidates
        .iter()
        .map(|candidate| candidate.mode)
        .collect();
    assert_eq!(
        modes,
        [Backend::Single, Backend::Streaming, Backend::Scales],
        "{:?}",
        info.execution
    );

    let large = "SELECT k, count(*), sum(v), min(s), max(d) FROM t GROUP BY k";
    let (info, rows) = run(receiver, large, ExecutionMode::Auto).await.unwrap();
    assert_eq!(info.execution.mode, Backend::Scales, "{:?}", info.execution);
    assert!(
        info.execution
            .reason
            .contains("at or above the 5001 s streaming threshold"),
        "{}",
        info.execution.reason
    );
    assert_ran_staged(&info);
    assert_eq!(
        common::row_multiset(&rows),
        common::row_multiset(&reference(large).await)
    );
    let estimate = info.execution.estimate.as_ref().unwrap();
    let seconds = estimate.single_node_seconds.unwrap();
    assert!(seconds >= 5_001.0, "{estimate:?}");
    assert!(estimate.low_seconds.unwrap() <= seconds);
    assert!(estimate.high_seconds.unwrap() >= seconds);
    assert!(estimate.breakdown.as_ref().unwrap().scan > 0.0);
    // The default deadline is far below estimates on the tiny reference
    // throughputs: the decision warns.
    assert!(
        info.execution
            .warnings
            .iter()
            .any(|warning| warning.contains("before the deadline")),
        "{:?}",
        info.execution
    );
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failed_staged_tasks_run_again_and_the_query_succeeds() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let sql = "SELECT k, count(*), sum(v) FROM t GROUP BY k";
    let expected = common::row_multiset(&reference(sql).await);

    // Streaming execution fails at the first failed task.
    pool.nodes[1].opener.exhausted.store(1, Ordering::SeqCst);
    let error = run(&pool.nodes[0], sql, ExecutionMode::Streaming)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}");
    pool.wait_until_idle().await;

    // A staged task that fails the same way runs again, on the other
    // member, and the query succeeds.
    pool.nodes[1].opener.exhausted.store(1, Ordering::SeqCst);
    let (info, rows) = run(&pool.nodes[0], sql, ExecutionMode::Scales)
        .await
        .unwrap();
    assert_eq!(pool.nodes[1].opener.exhausted.load(Ordering::SeqCst), 0);
    assert_eq!(info.stats.task_retries, 1, "{:?}", info.stats);
    assert_ran_staged(&info);
    assert_eq!(common::row_multiset(&rows), expected);

    // When every attempt fails, the query fails with the last failure.
    for node in &pool.nodes {
        node.opener.exhausted.store(1_000, Ordering::SeqCst);
    }
    let error = run(&pool.nodes[0], sql, ExecutionMode::Scales)
        .await
        .unwrap_err();
    for node in &pool.nodes {
        node.opener.exhausted.store(0, Ordering::SeqCst);
    }
    assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}");
    assert!(error.message.contains("failed 3 attempt(s)"), "{error:?}");
    assert!(
        error
            .message
            .contains("injected: this worker is out of memory"),
        "{error:?}"
    );

    // Other failures fail the query at once, without another attempt.
    pool.nodes[1].opener.fail.store(true, Ordering::SeqCst);
    let info = pool.nodes[0]
        .service
        .submit(request(sql, ExecutionMode::Scales))
        .await
        .unwrap();
    let error = pool.nodes[0]
        .service
        .collect(&info.query_id, 1_000_000, 1 << 30)
        .await
        .unwrap_err();
    pool.nodes[1].opener.fail.store(false, Ordering::SeqCst);
    assert!(
        error
            .message
            .contains("injected: storage unavailable on this worker"),
        "{error:?}"
    );
    let failed = pool.nodes[0].service.status(&info.query_id).unwrap();
    assert_eq!(failed.state, QueryState::Failed);
    assert_eq!(failed.stats.task_retries, 0, "{:?}", failed.stats);
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lost_worker_costs_a_staged_query_retries_not_its_result() {
    let intermediate = tempfile::tempdir().unwrap();
    let mut pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    // node-1's scans take long, so its tasks are running when it stops.
    pool.nodes[1].opener.delay_ms.store(5_000, Ordering::SeqCst);
    let sql = "SELECT k, count(*) FROM t GROUP BY k";
    let info = pool.nodes[0]
        .service
        .submit(request(sql, ExecutionMode::Scales))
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

    // Its tasks run again on node-0, without waiting for the slow scans.
    let started = Instant::now();
    let (done, rows) = pool.nodes[0]
        .service
        .collect(&info.query_id, 1_000_000, 1 << 30)
        .await
        .unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(4),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(done.state, QueryState::Succeeded);
    assert!(done.stats.task_retries >= 1, "{:?}", done.stats);
    assert_eq!(
        common::row_multiset(&rows),
        common::row_multiset(&reference(sql).await)
    );
    wait_until_removed(intermediate.path()).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelled_staged_queries_release_their_tasks_and_outputs() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    // Results are not read, so the head stage pauses once the stages below
    // committed their outputs.
    let sql = "SELECT a.id, b.id FROM t a JOIN t b ON a.k = b.k";
    let info = pool.nodes[0]
        .service
        .submit(request(sql, ExecutionMode::Scales))
        .await
        .unwrap();
    assert!(info.execution.distribution.as_ref().unwrap().distributed);
    let start = Instant::now();
    while std::fs::read_dir(intermediate.path()).unwrap().count() == 0 {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "no stage wrote outputs"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let cancelled = pool.nodes[0].service.cancel(&info.query_id).unwrap();
    assert_eq!(cancelled.state, QueryState::Cancelled);
    pool.wait_until_idle().await;
    wait_until_removed(intermediate.path()).await;
}

/// A matching node name is not proof of process death. Keep earlier IDs and
/// legacy directories while normal staged queries clean up only their own data.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_node_that_starts_preserves_other_instances_and_legacy_outputs() {
    let intermediate = tempfile::tempdir().unwrap();
    let earlier = [
        QueryId::new("node-0", &new_instance_id()).to_string(),
        QueryId::new("node-1", &new_instance_id()).to_string(),
    ];
    // A node outside the pool, and a name that is no query id.
    let mut kept = vec![
        QueryId::new("node-9", &new_instance_id()).to_string(),
        "not-a-query".to_string(),
    ];
    kept.extend(earlier);
    kept.sort();
    for query in &kept {
        let attempt = intermediate.path().join(query).join("s1/t0/a0");
        std::fs::create_dir_all(&attempt).unwrap();
        std::fs::write(attempt.join("p0.arrow"), b"left behind").unwrap();
    }
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    wait_until_left(intermediate.path(), &kept).await;

    // Staged queries run beside what is kept, and remove their own outputs.
    let sql = "SELECT k, count(*) FROM t GROUP BY k";
    let (info, _) = run(&pool.nodes[0], sql, ExecutionMode::Scales)
        .await
        .unwrap();
    assert_ran_staged(&info);
    pool.wait_until_idle().await;
    wait_until_left(intermediate.path(), &kept).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn explain_describes_staged_plans() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[0];
    let large = "SELECT k, count(*), sum(v), min(s), max(d) FROM t GROUP BY k";

    // EXPLAIN describes the stages and runs nothing.
    let other = pool.nodes[1].opener.opens();
    let (info, batches) = run(receiver, &format!("EXPLAIN {large}"), ExecutionMode::Scales)
        .await
        .unwrap();
    assert_eq!(info.execution.mode, Backend::Scales);
    assert_eq!(info.stats.execution_tasks, 0, "{:?}", info.stats);
    assert_eq!(pool.nodes[1].opener.opens(), other);
    let rows = explain_rows(&batches);
    let routing = plan_of(&rows, "routing").unwrap();
    assert!(
        routing.starts_with("mode: scales (requested: scales)"),
        "{routing}"
    );
    let described = plan_of(&rows, "distributed_plan").unwrap();
    assert!(described.starts_with("ScalesExec: storage="), "{described}");
    let distribution = info.execution.distribution.as_ref().unwrap();
    assert!(distribution.distributed, "{distribution:?}");
    for stage in &distribution.stages {
        assert!(
            described.contains(&format!("Stage {}", stage.stage)),
            "{described}"
        );
    }

    // EXPLAIN ANALYZE runs the stages and shows what they did, and the head
    // stage reading their committed outputs.
    let (info, batches) = run(
        receiver,
        &format!("EXPLAIN ANALYZE {large}"),
        ExecutionMode::Scales,
    )
    .await
    .unwrap();
    assert_eq!(info.execution.mode, Backend::Scales);
    assert_ran_staged(&info);
    // Every stage aggregates, and its operators report the time they took.
    for stage in &info.stats.stages {
        assert!(stage.task_compute_ms.is_some(), "{stage:?}");
    }
    let rows = explain_rows(&batches);
    let (plan_type, routing) = rows.last().unwrap();
    assert_eq!(plan_type, "routing", "{rows:?}");
    assert!(routing.starts_with("mode: scales"), "{routing}");
    let analyzed = rows[..rows.len() - 1]
        .iter()
        .map(|(_, plan)| plan.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(analyzed.contains("ScalesExec"), "{analyzed}");
    assert!(analyzed.contains("attempts="), "{analyzed}");
    assert!(analyzed.contains("task_ms="), "{analyzed}");
    assert!(analyzed.contains("task_compute_ms="), "{analyzed}");
    assert!(analyzed.contains("MaterializedReadExec"), "{analyzed}");
    assert!(analyzed.contains("output_rows"), "{analyzed}");
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn members_without_intermediate_storage_fail_staged_tasks_explicitly() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        unstaged: vec![1],
        ..Default::default()
    })
    .await;
    let sql = "SELECT k, count(*) FROM t GROUP BY k";
    // node-0 places staged tasks on node-1, which cannot run them.
    let error = run(&pool.nodes[0], sql, ExecutionMode::Scales)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Internal, "{error:?}");
    assert!(
        error.message.contains("no intermediate storage"),
        "{error:?}"
    );
    // node-1 does not stage its own queries.
    let error = run(&pool.nodes[1], sql, ExecutionMode::Scales)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::UnsupportedMode, "{error:?}");
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// Staged execution whose members inject `faults`.
fn faulty_scales_config(dir: &std::path::Path, faults: &Arc<SeededFaults>) -> ScalesConfig {
    ScalesConfig {
        faults: Some(Arc::clone(faults) as Arc<dyn FaultInjector>),
        ..scales_config(dir)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lost_intermediate_outputs_are_recomputed() {
    assert_lost_outputs_recomputed(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lost_intermediate_indexes_are_recomputed() {
    assert_lost_outputs_recomputed(true).await;
}

async fn assert_lost_outputs_recomputed(indexes: bool) {
    let intermediate = tempfile::tempdir().unwrap();
    // Once committed, every task of every stage loses an output.
    let faults = Arc::new(SeededFaults::new(
        1,
        FaultRates {
            lose: if indexes { 0.0 } else { 1.0 },
            lose_index: if indexes { 1.0 } else { 0.0 },
            ..FaultRates::default()
        },
        1,
    ));
    let pool = Pool::start(PoolOptions {
        scales: Some(faulty_scales_config(intermediate.path(), &faults)),
        ..Default::default()
    })
    .await;
    let planned_tasks = |info: &QueryInfo| -> u64 {
        let distribution = info.execution.distribution.as_ref().unwrap();
        distribution
            .stages
            .iter()
            .map(|stage| stage.tasks as u64)
            .sum()
    };

    // Reproducible stages: consumer tasks keep what they already read, so
    // exactly the tasks that lost outputs run again.
    let sql = "SELECT k, count(*), min(v), max(id) FROM t GROUP BY k";
    let (info, rows) = run(&pool.nodes[0], sql, ExecutionMode::Scales)
        .await
        .unwrap();
    assert_eq!(
        common::row_multiset(&rows),
        common::row_multiset(&reference(sql).await)
    );
    assert_ran_staged(&info);
    assert_eq!(
        info.stats.recomputed_tasks,
        planned_tasks(&info),
        "{:?}",
        info.stats
    );

    // Losing the shared object makes every partition unreadable, including
    // with a volatile source. No consumer completes before this repair.
    // The selective-partition case below checks completed consumers separately.
    let sql = "SELECT k, count(*), max(id) FROM t WHERE random() < 2 GROUP BY k";
    let (info, rows) = run(&pool.nodes[0], sql, ExecutionMode::Scales)
        .await
        .unwrap();
    assert_eq!(
        common::row_multiset(&rows),
        common::row_multiset(&reference(sql).await)
    );
    assert_ran_staged(&info);
    eprintln!(
        "volatile recovery, indexes={indexes}: stats={:?}, planned_tasks={}, faults={:?}",
        info.stats,
        planned_tasks(&info),
        faults.injected()
    );
    assert_eq!(
        info.stats.recomputed_tasks,
        planned_tasks(&info),
        "{:?}",
        info.stats
    );
    println!(
        "volatile: {} planned tasks, {} recomputed",
        planned_tasks(&info),
        info.stats.recomputed_tasks
    );
    assert!(faults.injected().lost > 0, "{:?}", faults.injected());
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[derive(Debug, Default)]
struct SelectiveLossState {
    producer: Option<(usize, usize, String)>,
    failed: bool,
    writes: Vec<AttemptId>,
}

/// A single unreadable frame can affect one logical partition while the
/// others are valid. Simulate that read error without removing their shared
/// object, so other consumers can finish before the producer is recomputed.
#[derive(Debug, Default)]
struct SelectivePartitionLoss(Mutex<SelectiveLossState>);

impl FaultInjector for SelectivePartitionLoss {
    fn lost_after_commit(&self, manifest: &StageManifest) -> Vec<String> {
        let mut state = self.0.lock().unwrap();
        if state.producer.is_none() {
            let task = &manifest.tasks[0];
            let object = &task.partitions[0];
            assert!(object.index.is_some());
            state.producer = Some((manifest.stage, task.task, object.path.clone()));
        }
        Vec::new()
    }

    fn before_read(&self, object: &PartitionObject) -> Option<QueryError> {
        let mut state = self.0.lock().unwrap();
        if !state.failed
            && object
                .index
                .as_ref()
                .is_some_and(|index| index.partition == 0)
            && state
                .producer
                .as_ref()
                .is_some_and(|(_, _, path)| path == &object.path)
        {
            state.failed = true;
            Some(QueryError::new(
                ErrorCode::IntermediateMissing,
                format!("injected unreadable partition 0 in {}", object.path),
            ))
        } else {
            None
        }
    }

    fn after_write(&self, attempt: &AttemptId) -> Option<QueryError> {
        self.0.lock().unwrap().writes.push(attempt.clone());
        None
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lost_intermediate_partition_invalidates_completed_volatile_consumers() {
    for volatile in [false, true] {
        let intermediate = tempfile::tempdir().unwrap();
        let faults = Arc::new(SelectivePartitionLoss::default());
        let mut config = scales_config(intermediate.path());
        config.faults = Some(Arc::clone(&faults) as Arc<dyn FaultInjector>);
        let pool = Pool::start(PoolOptions {
            scales: Some(config),
            ..Default::default()
        })
        .await;
        let sql = if volatile {
            "SELECT k, count(*), max(id) FROM t WHERE random() < 2 GROUP BY k"
        } else {
            "SELECT k, count(*), max(id) FROM t GROUP BY k"
        };
        let (info, rows) = run(&pool.nodes[0], sql, ExecutionMode::Scales)
            .await
            .unwrap();
        assert_eq!(
            common::row_multiset(&rows),
            common::row_multiset(&reference(sql).await)
        );
        assert_ran_staged(&info);
        let (producer, writes) = {
            let state = faults.0.lock().unwrap();
            assert!(state.failed, "the selective read fault must actually fire");
            (state.producer.clone().unwrap(), state.writes.clone())
        };
        let repaired = writes
            .iter()
            .position(|attempt| {
                attempt.stage == producer.0 && attempt.task == producer.1 && attempt.attempt > 0
            })
            .expect("the damaged producer was recomputed");
        let completed: Vec<_> = writes[..repaired]
            .iter()
            .filter(|attempt| attempt.stage != producer.0)
            .collect();
        assert!(
            !completed.is_empty(),
            "another consumer must finish before repair: {writes:?}"
        );
        for old in completed {
            let reran = writes[repaired + 1..].iter().any(|attempt| {
                attempt.stage == old.stage
                    && attempt.task == old.task
                    && attempt.attempt > old.attempt
            });
            assert_eq!(
                reran, volatile,
                "consumer {} of stage {}, volatile={volatile}: {writes:?}",
                old.task, old.stage
            );
        }
        assert_eq!(
            info.stats.recomputed_tasks,
            if volatile { 2 } else { 1 },
            "{:?}",
            info.stats
        );
        eprintln!(
            "selective partition loss, volatile={volatile}: {:?}; writes={writes:?}",
            info.stats
        );
        wait_until_removed(intermediate.path()).await;
        pool.wait_until_idle().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn staged_single_slot_task_plan_admission_preserves_retries_and_duplicates() {
    let sql = "SELECT k, count(*), sum(v) FROM t GROUP BY k";
    let expected = common::row_multiset(&reference(sql).await);
    for duplicate in [false, true] {
        let intermediate = tempfile::tempdir().unwrap();
        let faults = Arc::new(SeededFaults::new(
            1,
            FaultRates {
                before_task: 1.0,
                duplicate: if duplicate { 1.0 } else { 0.0 },
                ..FaultRates::default()
            },
            1,
        ));
        let mut config = faulty_scales_config(intermediate.path(), &faults);
        config.max_running_tasks = 1;
        let pool = Pool::start(PoolOptions {
            scales: Some(config),
            ..Default::default()
        })
        .await;
        let (info, rows) = run(&pool.nodes[0], sql, ExecutionMode::Scales)
            .await
            .unwrap();
        assert_eq!(common::row_multiset(&rows), expected);
        let planned: usize = info
            .execution
            .distribution
            .as_ref()
            .unwrap()
            .stages
            .iter()
            .map(|stage| stage.tasks)
            .sum();
        assert!(planned > 1, "the stage queue must exceed its one slot");
        assert_eq!(
            info.stats
                .stages
                .iter()
                .map(|stage| stage.tasks)
                .sum::<usize>(),
            planned
        );
        let injected = faults.injected();
        assert!(injected.before_task > 0, "{injected:?}");
        if duplicate {
            assert!(injected.duplicates > 0, "{injected:?}");
        } else {
            assert!(info.stats.task_retries > 0, "{:?}", info.stats);
        }
        pool.wait_until_idle().await;
        wait_until_removed(intermediate.path()).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn staged_queries_survive_faults_at_every_point() {
    let intermediate = tempfile::tempdir().unwrap();
    // The members share one injector: the same seeded choices everywhere.
    let faults = Arc::new(SeededFaults::new(
        11,
        FaultRates {
            before_task: 0.15,
            while_writing: 0.15,
            after_write: 0.15,
            before_read: 0.15,
            lose: 0.25,
            duplicate: 0.15,
            ..FaultRates::default()
        },
        1,
    ));
    let pool = Pool::start(PoolOptions {
        scales: Some(faulty_scales_config(intermediate.path(), &faults)),
        ..Default::default()
    })
    .await;
    let mut recovered = 0;
    for sql in common::UNORDERED.iter().chain(common::JOINS) {
        let expected = common::row_multiset(&reference(sql).await);
        let (info, rows) = run(&pool.nodes[1], sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        assert_eq!(common::row_multiset(&rows), expected, "{sql}");
        if info.stats.task_retries + info.stats.recomputed_tasks > 0 {
            recovered += 1;
        }
    }
    for sql in common::ORDERED {
        let expected = common::rendered_rows(&reference(sql).await);
        let (_, rows) = run(&pool.nodes[1], sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        assert_eq!(common::rendered_rows(&rows), expected, "ordered: {sql}");
    }
    let injected = faults.injected();
    assert!(
        injected.before_task > 0
            && injected.while_writing > 0
            && injected.after_write > 0
            && injected.before_read > 0
            && injected.lost > 0
            && injected.duplicates > 0,
        "{injected:?}"
    );
    assert!(
        recovered >= 10,
        "only {recovered} queries recovered from faults"
    );
    println!("injected faults: {injected:?}; {recovered} queries recovered");
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_mode_reads_the_schema_of_the_version_it_binds() {
    // `t` gains a column and loses rows in new versions. Queries of the
    // latest version read the column, without those rows, in every mode;
    // queries pinned to the version before read that version's schema and
    // rows on every task, and the new column is unknown to them.
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let uri = pool.fixture.dir.path().join("t.lance");
    let mut dataset = Dataset::open(uri.to_str().unwrap()).await.unwrap();
    let before = dataset.version().version;
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("w".to_string(), "id * 2".to_string())]),
            None,
            None,
        )
        .await
        .unwrap();
    // A task that opened another version than its query bound would return
    // other rows, not only other columns.
    dataset.delete("id % 7 = 0").await.unwrap();
    let after = dataset.version().version;
    assert!(after > before);
    let pinned = |sql: &str, mode: ExecutionMode| {
        let mut submitted = request(sql, mode);
        submitted.query.versions = vec![VersionPin {
            catalog: None,
            schema: None,
            table: "t".to_string(),
            version: before,
        }];
        submitted
    };
    let names = |batches: &[arrow_array::RecordBatch]| -> Vec<String> {
        batches[0]
            .schema()
            .fields()
            .iter()
            .map(|field| field.name().clone())
            .collect()
    };
    let original: Vec<String> = common::schema()
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect();
    let latest = "SELECT k, count(*), sum(w) FROM t GROUP BY k";
    let expected = common::row_multiset(
        &reference("SELECT k, count(*), sum(id * 2) FROM t WHERE id % 7 <> 0 GROUP BY k").await,
    );
    let everything = common::row_multiset(&reference("SELECT * FROM t").await);
    let ran_as_requested = |info: &QueryInfo, mode: ExecutionMode| match mode {
        ExecutionMode::Single => assert_ran_locally(info),
        ExecutionMode::Streaming => {
            assert!(info.execution.distribution.as_ref().unwrap().distributed);
            assert_ran_distributed(info);
        }
        _ => assert_ran_staged(info),
    };
    for mode in [
        ExecutionMode::Single,
        ExecutionMode::Streaming,
        ExecutionMode::Scales,
    ] {
        // The latest version, with the new column, on every task.
        let (info, rows) = run(&pool.nodes[0], latest, mode)
            .await
            .unwrap_or_else(|error| panic!("{mode:?}: {error:?}"));
        let binding = &info.bindings[0];
        assert_eq!(
            (binding.version, binding.pinned),
            (after, false),
            "{mode:?}"
        );
        ran_as_requested(&info, mode);
        assert_eq!(common::row_multiset(&rows), expected, "{mode:?}");

        // The version before, with the columns it had then, on every task.
        let (info, rows) = run_request(&pool.nodes[1], pinned("SELECT * FROM t", mode))
            .await
            .unwrap_or_else(|error| panic!("{mode:?}: {error:?}"));
        let binding = &info.bindings[0];
        assert_eq!(
            (binding.version, binding.pinned),
            (before, true),
            "{mode:?}"
        );
        ran_as_requested(&info, mode);
        assert_eq!(names(&rows), original, "{mode:?}");
        assert_eq!(common::row_multiset(&rows), everything, "{mode:?}");
        let error = run_request(&pool.nodes[1], pinned(latest, mode))
            .await
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidSql, "{mode:?}: {error:?}");
    }
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[path = "pool_registration/mod.rs"]
mod registration;
