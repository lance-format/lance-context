//! External operators must preserve their contracts across actual worker RPCs.

use super::*;

use lance_context_query::history::HistoryConfig;
use lance_context_query::pool::{MemberState, NodePool, PoolConfig, PoolMember, PROTOCOL_VERSION};
use lance_context_query::scales::{ScalesConfig, LATE_WRITE_GRACE};
use lance_context_query::service::{Backend, PoolSetup, QueryInfo, StreamingConfig};
use lance_context_query::worker::WorkerConfig;

const POOL_GROUPS: usize = GROUPS * 4;
const POOL_ROWS: usize = POOL_GROUPS * 2;
// Let the node's FairSpillPool divide this unchanged cap between spillers.
// Smaller query caps have a separate explicit-refusal contract below.
const QUERY_MEMORY: usize = 64 * MIB;
const NODE_MEMORY: usize = 64 * MIB;
const SPILL_QUOTA: u64 = 256 * MIB as u64;
// Disk refusal must come from a sorter's spill-file write. Before opening that
// file, DataFusion merges the sorter's buffered runs while holding each run and
// its row-encoded sort keys. Narrow keys keep that merge within the memory the
// sorted runs release; the wide payload still makes every sorter spill.
const DISK_REFUSAL_SORT: &str = "SELECT id, payload FROM t ORDER BY v, id";

struct Node {
    service: QueryService,
    http: tokio::task::JoinHandle<()>,
}

impl Drop for Node {
    fn drop(&mut self) {
        self.service.shutdown();
        self.http.abort();
    }
}

struct SpillPool {
    nodes: Vec<Node>,
    state: TempDir,
}

impl SpillPool {
    async fn start(fixture: &Fixture, quota: u64) -> Self {
        Self::start_with_query_memory(fixture, quota, QUERY_MEMORY).await
    }

    async fn start_with_query_memory(fixture: &Fixture, quota: u64, query_memory: usize) -> Self {
        let state = tempfile::tempdir().unwrap();
        let intermediate = state.path().join("intermediate");
        std::fs::create_dir(&intermediate).unwrap();
        let mut listeners = Vec::new();
        let mut members = Vec::new();
        for index in 0..2 {
            let http = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let worker = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            members.push(
                PoolMember::parse(&format!(
                    "spill-{index}=http://{},http://{}",
                    http.local_addr().unwrap(),
                    worker.local_addr().unwrap()
                ))
                .unwrap(),
            );
            listeners.push((http, worker));
        }
        let mut nodes = Vec::new();
        for (index, (http, worker)) in listeners.into_iter().enumerate() {
            let id = &members[index].node_id;
            let runtime = runtime_env(&ResourceConfig {
                memory_limit: NODE_MEMORY,
                spill_limit: quota,
                spill_dirs: vec![state.path().join(format!("spill-{index}"))],
            })
            .unwrap();
            let engine = QueryEngine::new(
                EngineConfig {
                    target_partitions: 2,
                    batch_size: 1024,
                    query_memory_limit: Some(query_memory),
                    ..Default::default()
                },
                Arc::new(StaticDirectory::new().with_table("generic", "t", &fixture.table)),
                Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig {
                    native_memory_limit: 64 * MIB,
                    ..Default::default()
                })),
                runtime,
            );
            let mut config = ServiceConfig::new(id);
            config.result_buffer_batches = 1;
            config.maintenance_interval = Duration::from_millis(20);
            config.history = Some(HistoryConfig::new(
                state.path().join(format!("history-{index}")),
            ));
            let mut pool = PoolConfig::new(members.clone());
            pool.probe_interval = Duration::from_millis(100);
            let mut streaming = StreamingConfig::default();
            streaming.scan.bytes_per_task = 1;
            let mut scales = ScalesConfig::new(intermediate.to_str().unwrap());
            scales.max_running_tasks = 2;
            scales.max_query_output_bytes = 512 * MIB as u64;
            scales.shuffle.max_task_output_bytes = 256 * MIB as u64;
            scales.shuffle.max_fetches = 2;
            let service = QueryService::with_pool(
                engine,
                QueryRuntime::dedicated(id, 2).unwrap(),
                config,
                PoolSetup {
                    pool: NodePool::new(id, PROTOCOL_VERSION, pool).unwrap(),
                    worker: WorkerConfig {
                        max_tasks: 16,
                        ..Default::default()
                    },
                    streaming,
                    scales: Some(scales),
                    listener: worker,
                },
            )
            .unwrap();
            let router = lance_context_query::http::router::<()>(service.clone());
            let http = tokio::spawn(async move { axum::serve(http, router).await.unwrap() });
            nodes.push(Node { service, http });
        }
        let pool = Self { nodes, state };
        tokio::time::timeout(Duration::from_secs(20), async {
            while pool.nodes.iter().any(|node| {
                node.service
                    .pool_status()
                    .iter()
                    .filter(|member| member.state == MemberState::Ready)
                    .count()
                    != 2
            }) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("spill pool did not become ready");
        pool
    }

    fn owner(&self) -> &QueryService {
        &self.nodes[0].service
    }

    async fn submit(&self, sql: &str, mode: ExecutionMode) -> QueryInfo {
        let info = self
            .owner()
            .submit(SubmitRequest {
                query: request(sql),
                execution: mode,
                format: ResultFormat::Ndjson,
                timeout: Some(Duration::from_secs(60)),
                ..Default::default()
            })
            .await
            .unwrap();
        let expected = match mode {
            ExecutionMode::Streaming => Backend::Streaming,
            ExecutionMode::Scales => Backend::Scales,
            _ => panic!("this fixture requires an explicit distributed mode"),
        };
        assert_eq!(info.execution.mode, expected);
        info
    }

    async fn collect(&self, info: &QueryInfo) -> Result<(QueryInfo, Vec<RecordBatch>), QueryError> {
        self.owner()
            .collect(&info.query_id, POOL_ROWS, 64 * MIB)
            .await
    }

    async fn idle(&self) {
        tokio::time::timeout(LATE_WRITE_GRACE + Duration::from_secs(10), async {
            loop {
                let idle = self.nodes.iter().all(|node| {
                    let service = &node.service;
                    let runtime = service.engine().runtime();
                    let spill = runtime.disk_manager.spilling_progress();
                    service.running_queries() == 0
                        && service.running_tasks() == 0
                        && service.reserved_tasks() == 0
                        && service.pending_removals() == 0
                        && service.worker_stats().is_some_and(|stats| {
                            stats.queued_requests == 0 && stats.reservations == 0
                        })
                        && runtime.memory_pool.reserved() == 0
                        && spill.current_bytes == 0
                        && spill.active_files_count == 0
                });
                let outputs = std::fs::read_dir(self.state.path().join("intermediate"))
                    .unwrap()
                    .count();
                if idle && outputs == 0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("distributed query retained tasks, memory, spill or staged outputs");
        for node in &self.nodes {
            clean(node.service.engine().runtime()).await;
        }
    }

    async fn healthy_control(&self, mode: ExecutionMode) {
        let info = self.submit("SELECT count(*) FROM t", mode).await;
        let (done, batches) = self.collect(&info).await.unwrap();
        assert_eq!(done.state, QueryState::Succeeded);
        assert_eq!(column(&batches, 0), vec![POOL_ROWS as i64]);
        self.idle().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn external_operators_preserve_distributed_rows_and_release_spill() {
    // Four disjoint fragments and wide distinct keys exceed each worker's
    // operator budget while keeping setup and expected results bounded.
    let fixture = Fixture::with_groups(POOL_GROUPS, Some(POOL_ROWS / 4)).await;
    let pool = SpillPool::start(&fixture, SPILL_QUOTA).await;
    for mode in [ExecutionMode::Streaming, ExecutionMode::Scales] {
        for sql in [SORT, AGGREGATE] {
            let info = pool.submit(sql, mode).await;
            let (done, batches) = pool
                .collect(&info)
                .await
                .unwrap_or_else(|error| panic!("{mode:?}, {sql}: {error}"));
            assert_eq!(done.state, QueryState::Succeeded);
            assert_eq!(done.execution, info.execution);
            assert!(done.stats.remote_execution_tasks > 0);
            assert!(done.stats.peak_memory_bytes <= QUERY_MEMORY as u64);
            if sql == SORT {
                let mut expected: Vec<_> = (0..POOL_ROWS as i64).collect();
                expected.sort_unstable_by_key(|id| {
                    ((*id as usize % POOL_GROUPS) * 8191 % POOL_GROUPS, *id)
                });
                assert_eq!(column(&batches, 0), expected);
            } else {
                assert_eq!(
                    column(&batches, 0),
                    (0..POOL_GROUPS as i64).collect::<Vec<_>>()
                );
                assert_eq!(
                    column(&batches, 1),
                    (0..POOL_GROUPS)
                        .map(|id| ((id % 17) + ((id + POOL_GROUPS) % 17)) as i64)
                        .collect::<Vec<_>>()
                );
                assert_eq!(column(&batches, 2), vec![2; POOL_GROUPS]);
            }
            let history = pool.owner().query_history(&done.query_id).await.unwrap();
            assert!(!history.truncated);
            eprintln!("{mode:?}, {sql}: rows={}, remote_tasks={}, owner_peak_bytes={}, task_spill_bytes={:?}", done.stats.rows, done.stats.remote_execution_tasks, done.stats.peak_memory_bytes, history.tasks.iter().map(|task| task.spill_bytes).collect::<Vec<_>>());
            assert!(
                history
                    .tasks
                    .iter()
                    .any(|task| task.spill_bytes.is_some_and(|bytes| bytes > 0)),
                "{mode:?}, {sql}: no task reported actual spill"
            );
            pool.idle().await;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disk_refusal_releases_distributed_work_and_allows_next_query() {
    let fixture = Fixture::with_groups(POOL_GROUPS, Some(POOL_ROWS / 4)).await;
    for quota in [0, 1] {
        let pool = SpillPool::start(&fixture, quota).await;
        for mode in [ExecutionMode::Streaming, ExecutionMode::Scales] {
            let info = pool.submit(DISK_REFUSAL_SORT, mode).await;
            let error = pool.collect(&info).await.unwrap_err();
            assert_eq!(
                error.code,
                ErrorCode::ResourcesExhausted,
                "{mode:?}: {error}"
            );
            let refusal = if quota > 0 {
                "max_temp_directory_size"
            } else {
                "DiskManager is disabled"
            };
            assert!(error.message.contains(refusal), "{mode:?}: {error}");
            let done = pool.owner().status(&info.query_id).unwrap();
            assert_eq!(done.state, QueryState::Failed);
            assert!(done.stats.remote_execution_tasks > 0);
            assert!(done.stats.peak_memory_bytes <= QUERY_MEMORY as u64);
            pool.idle().await;
            eprintln!("{mode:?}, quota={quota}: disk refusal and cleanup reached; starting healthy control");
            pool.healthy_control(mode).await;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn insufficient_query_memory_fails_explicitly_and_releases_distributed_work() {
    let fixture = Fixture::with_groups(POOL_GROUPS, Some(POOL_ROWS / 4)).await;
    let limit = 16 * MIB;
    let pool = SpillPool::start_with_query_memory(&fixture, SPILL_QUOTA, limit).await;
    for mode in [ExecutionMode::Streaming, ExecutionMode::Scales] {
        let info = pool.submit(SORT, mode).await;
        let error = pool.collect(&info).await.unwrap_err();
        assert_eq!(
            error.code,
            ErrorCode::ResourcesExhausted,
            "{mode:?}: {error}"
        );
        assert!(
            error.message.contains("SQL_QUERY_MEMORY_LIMIT_BYTES"),
            "{mode:?}: {error}"
        );
        let done = pool.owner().status(&info.query_id).unwrap();
        assert_eq!(done.state, QueryState::Failed);
        assert!(done.stats.remote_execution_tasks > 0);
        assert!(done.stats.peak_memory_bytes <= limit as u64);
        pool.idle().await;
        eprintln!("{mode:?}, query_memory={limit}: memory refusal and cleanup reached; starting healthy control");
        pool.healthy_control(mode).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancellation_reclaims_live_distributed_spill() {
    let fixture = Fixture::with_groups(POOL_GROUPS, Some(POOL_ROWS / 4)).await;
    let pool = SpillPool::start(&fixture, SPILL_QUOTA).await;
    for mode in [ExecutionMode::Streaming, ExecutionMode::Scales] {
        let info = pool.submit(SORT, mode).await;
        tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                let spilling = pool.nodes.iter().any(|node| {
                    let runtime = node.service.engine().runtime();
                    assert!(runtime.memory_pool.reserved() <= NODE_MEMORY);
                    let bytes = runtime.disk_manager.used_disk_space();
                    assert!(bytes <= SPILL_QUOTA);
                    bytes > 0
                });
                if spilling {
                    break;
                }
                let status = pool.owner().status(&info.query_id).unwrap();
                assert!(!status.state.is_terminal(), "{mode:?}: {status:?}");
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the distributed query never had live spill");
        assert_eq!(
            pool.owner().cancel(&info.query_id).unwrap().state,
            QueryState::Cancelled
        );
        pool.idle().await;
        pool.healthy_control(mode).await;
    }
}
