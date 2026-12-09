//! External operators must preserve their contracts across actual worker RPCs.

use super::*;

use lance_context_query::history::HistoryConfig;
use lance_context_query::pool::{MemberState, NodePool, PoolConfig, PoolMember, PROTOCOL_VERSION};
use lance_context_query::scales::{ScalesConfig, LATE_WRITE_GRACE};
use lance_context_query::service::{Backend, ErrorInfo, PoolSetup, QueryInfo, StreamingConfig};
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
        Self::start_with(fixture, quota, query_memory, 2).await
    }

    /// `staged_tasks`: tasks of a staged query that run at once.
    async fn start_with(
        fixture: &Fixture,
        quota: u64,
        query_memory: usize,
        staged_tasks: usize,
    ) -> Self {
        Self::start_partitioned(fixture, quota, query_memory, staged_tasks, 2).await
    }

    /// `target_partitions`: the partitions each member plans a query's
    /// operators with, such as the sorters of a sort it runs.
    async fn start_partitioned(
        fixture: &Fixture,
        quota: u64,
        query_memory: usize,
        staged_tasks: usize,
        target_partitions: usize,
    ) -> Self {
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
                    target_partitions,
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
            scales.max_running_tasks = staged_tasks;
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
            // Callers check the mode auto selects.
            ExecutionMode::Auto => return info,
            _ => panic!("this fixture requires a distributed mode or auto"),
        };
        assert_eq!(info.execution.mode, expected);
        info
    }

    async fn collect(&self, info: &QueryInfo) -> Result<(QueryInfo, Vec<RecordBatch>), QueryError> {
        self.owner()
            .collect(&info.query_id, POOL_ROWS, 64 * MIB)
            .await
    }

    /// Collect `info`'s rows, and the most spill space a member used
    /// meanwhile; no member's operators hold more than its memory.
    async fn collect_watching_spill(
        &self,
        info: &QueryInfo,
    ) -> (Result<(QueryInfo, Vec<RecordBatch>), QueryError>, u64) {
        let mut collect = std::pin::pin!(self.collect(info));
        let mut spilled = 0;
        loop {
            for node in &self.nodes {
                let runtime = node.service.engine().runtime();
                assert!(runtime.memory_pool.reserved() <= NODE_MEMORY);
                spilled = spilled.max(runtime.disk_manager.used_disk_space());
            }
            tokio::select! {
                outcome = &mut collect => return (outcome, spilled),
                _ = tokio::time::sleep(Duration::from_millis(5)) => {}
            }
        }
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

/// Assert that `batches` are the rows of `sql`, [`SORT`] or [`AGGREGATE`],
/// over the pool's table.
fn assert_external_rows(sql: &str, batches: &[RecordBatch], context: &str) {
    if sql == SORT {
        assert_eq!(column(batches, 0), sorted_ids(), "{context}");
    } else {
        assert_eq!(sql, AGGREGATE, "{context}");
        assert_eq!(
            column(batches, 0),
            (0..POOL_GROUPS as i64).collect::<Vec<_>>(),
            "{context}"
        );
        assert_eq!(
            column(batches, 1),
            (0..POOL_GROUPS)
                .map(|id| ((id % 17) + ((id + POOL_GROUPS) % 17)) as i64)
                .collect::<Vec<_>>(),
            "{context}"
        );
        assert_eq!(column(batches, 2), vec![2; POOL_GROUPS], "{context}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn external_operators_preserve_distributed_rows_and_release_spill() {
    // Two disjoint fragments and wide distinct keys exceed each worker's
    // operator budget while keeping setup and expected results bounded.
    // Fragments are the unit of task work, so each task of the sort stage
    // sorts one fragment in one of its two partitions: each worker runs one
    // sorter, which spills, and the in-memory merge before each spill fits
    // the budget. Two sorters spilling at once in one worker's budget can
    // fail the query instead (see the sort notes under "Memory" in
    // docs/src/guide/sql.md), so this test does not cover that. The
    // aggregate's final stage still spills in two partitions per worker.
    let fixture = Fixture::with_groups(POOL_GROUPS, Some(POOL_ROWS / 2)).await;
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
            assert_external_rows(sql, &batches, &format!("{mode:?}, {sql}"));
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

/// `SORT`'s ids in the order of its keys.
fn sorted_ids() -> Vec<i64> {
    let mut expected: Vec<_> = (0..POOL_ROWS as i64).collect();
    expected.sort_unstable_by_key(|id| ((*id as usize % POOL_GROUPS) * 8191 % POOL_GROUPS, *id));
    expected
}

/// Two sorters spill at once in each worker's budget, which the test above
/// avoids: with four fragments, each task of the sort stage sorts one fragment
/// in each of its two partitions. Before each spill a sorter frees memory and
/// merges its runs in a reservation that cannot spill, and the other sorter
/// can take what that merge needs, so the query can fail with
/// `resources_exhausted` instead of spilling (see the sort notes under
/// "Memory" in docs/src/guide/sql.md). Which outcome a run gets depends on
/// timing, so success is not asserted; each outcome must keep its contract.
/// A success returns every row in order after spilling; a failure is a memory
/// refusal for a sorter. Either way the query's spill files and memory are
/// released and the next query succeeds. Staged tasks run one at a time, so a
/// retried Scales attempt never shares a node with the other task, whose
/// shuffle buffers could then be the reservation refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_sorters_either_spill_or_fail_cleanly_and_release_spill() {
    let fixture = Fixture::with_groups(POOL_GROUPS, Some(POOL_ROWS / 4)).await;
    let pool = SpillPool::start_with(&fixture, SPILL_QUOTA, QUERY_MEMORY, 1).await;
    for mode in [ExecutionMode::Streaming, ExecutionMode::Scales] {
        let info = pool.submit(SORT, mode).await;
        match pool.collect(&info).await {
            Ok((done, batches)) => {
                assert_eq!(done.state, QueryState::Succeeded);
                assert_eq!(done.execution, info.execution);
                assert!(done.stats.remote_execution_tasks > 0);
                assert!(done.stats.peak_memory_bytes <= QUERY_MEMORY as u64);
                assert_eq!(column(&batches, 0), sorted_ids(), "{mode:?}");
                let history = pool.owner().query_history(&done.query_id).await.unwrap();
                assert!(!history.truncated);
                let spill: Vec<_> = history.tasks.iter().map(|task| task.spill_bytes).collect();
                assert!(
                    spill.iter().flatten().any(|bytes| *bytes > 0),
                    "{mode:?}: no task reported actual spill"
                );
                eprintln!("{mode:?}: the sorters spilled; task_spill_bytes={spill:?}");
            }
            Err(error) => {
                assert_eq!(
                    error.code,
                    ErrorCode::ResourcesExhausted,
                    "{mode:?}: {error}"
                );
                // Match the refused consumer, which follows "for": a node
                // pool's refusal also lists its largest consumers.
                assert!(
                    error.message.contains("for ExternalSorter"),
                    "{mode:?}: {error}"
                );
                let done = pool.owner().status(&info.query_id).unwrap();
                assert_eq!(done.state, QueryState::Failed);
                assert!(done.stats.remote_execution_tasks > 0);
                assert!(done.stats.peak_memory_bytes <= QUERY_MEMORY as u64);
                eprintln!("{mode:?}: a sorter's reservation was refused: {error}");
            }
        }
        pool.idle().await;
        pool.healthy_control(mode).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disk_refusal_releases_distributed_work_and_allows_next_query() {
    // Each node must meet the spill-file refusal before any memory refusal.
    // Before a sorter opens its first spill file, it frees memory and then
    // merges its sorted runs in a reservation that cannot spill. All of the
    // query's tasks on a node share one QUERY_MEMORY there, so another sorter
    // or another staged attempt's shuffle upload buffers could take the freed
    // memory first and fail the query with a memory error. So each node runs
    // exactly one sorter that receives rows: the sort stage runs one task per
    // member, and with two fragments each task sorts one fragment in one of
    // its two partitions (four fragments gave each task two sorters). Staged
    // tasks run one at a time, so each attempt, including a retry, runs alone
    // on its node. A fragment (about 47 MiB) needs about twice its size to
    // sort in memory, more than QUERY_MEMORY, so every sorter still spills.
    let fixture = Fixture::with_groups(POOL_GROUPS, Some(POOL_ROWS / 2)).await;
    for quota in [0, 1] {
        let pool = SpillPool::start_with(&fixture, quota, QUERY_MEMORY, 1).await;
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
    // The query must still be running when its spill appears, so each node
    // runs one sorter, as in the disk refusal test: with two fragments each
    // task of the sort stage sorts one fragment in one partition, and staged
    // tasks run one at a time. Two sorters spilling at once on a node can
    // fail the query before it is cancelled; the concurrent sorters test
    // above covers that case.
    let fixture = Fixture::with_groups(POOL_GROUPS, Some(POOL_ROWS / 2)).await;
    let pool = SpillPool::start_with(&fixture, SPILL_QUOTA, QUERY_MEMORY, 1).await;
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

/// Auto under memory and spill limits keeps the contract of the mode it
/// selects, single for these estimates, for queries a member cannot run
/// within the memory it gives a query: while spilling is allowed, the
/// external sort and aggregate return every row, spilling within the quota
/// and holding no more memory than the query's limit; with spilling
/// disabled or its space exhausted, the sort fails explicitly (resources
/// exhausted, naming the refusal) instead of returning rows; and either way
/// no member is left holding tasks, memory, spill files or staged outputs.
/// (Explicit distributed modes: the tests above; single execution in the
/// engine: the tests of `spill.rs`. Auto selecting a distributed mode under
/// these limits is not covered.)
///
/// The members plan one partition per operator, so each sort runs one
/// sorter. Before each spill a sorter frees memory and merges its sorted
/// runs in a reservation that cannot spill. With two partitions, two
/// sorters of the query would share the owner's memory, and one could take
/// what the other's merge needs, failing the sort instead of spilling (the
/// disk refusal test above runs one sorter per node for the same reason).
/// One sorter of the whole table spills about every 150 batches, and the
/// merge before each spill fits the memory with about 5 MB to spare.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn auto_keeps_the_selected_modes_contract_under_spill_limits() {
    let fixture = Fixture::with_groups(POOL_GROUPS, Some(POOL_ROWS / 4)).await;
    let cases: [(u64, &[&str], Option<&str>); 3] = [
        (SPILL_QUOTA, &[SORT, AGGREGATE], None),
        (0, &[DISK_REFUSAL_SORT], Some("DiskManager is disabled")),
        (1, &[DISK_REFUSAL_SORT], Some("max_temp_directory_size")),
    ];
    for (quota, queries, refusal) in cases {
        let pool = SpillPool::start_partitioned(&fixture, quota, QUERY_MEMORY, 2, 1).await;
        for sql in queries {
            let context = format!("quota {quota}, {sql}");
            let info = pool.submit(sql, ExecutionMode::Auto).await;
            let execution = &info.execution;
            assert_eq!(execution.requested, ExecutionMode::Auto, "{context}");
            assert!(
                execution.reason.starts_with("auto: "),
                "{context}: {execution:?}"
            );
            eprintln!(
                "{context}: auto selected {}: {}; warnings {:?}",
                execution.mode, execution.reason, execution.warnings
            );
            assert_eq!(execution.mode, Backend::Single, "{context}: {execution:?}");
            let (outcome, spilled) = pool.collect_watching_spill(&info).await;
            let done = pool.owner().status(&info.query_id).unwrap();
            assert_eq!(done.execution, info.execution, "{context}");
            assert!(
                done.stats.peak_memory_bytes <= QUERY_MEMORY as u64,
                "{context}: {:?}",
                done.stats
            );
            match (refusal, outcome) {
                (None, Ok((_, batches))) => {
                    assert_eq!(done.state, QueryState::Succeeded, "{context}");
                    assert!(
                        spilled > 0 && spilled <= quota,
                        "{context}: spilled {spilled} bytes"
                    );
                    assert_external_rows(sql, &batches, &context);
                }
                (Some(refusal), Err(error)) => {
                    assert_eq!(
                        error.code,
                        ErrorCode::ResourcesExhausted,
                        "{context}: {error}"
                    );
                    assert!(error.message.contains(refusal), "{context}: {error}");
                    assert_eq!(done.state, QueryState::Failed, "{context}");
                    assert_eq!(done.error, Some(ErrorInfo::from(&error)), "{context}");
                    // A disabled disk manager writes nothing. (A refused write
                    // stays charged until its file is dropped, so an exhausted
                    // quota can be exceeded by that write: `accounting`.)
                    if quota == 0 {
                        assert_eq!(spilled, 0, "{context}");
                    }
                }
                (_, outcome) => panic!(
                    "{context}: {:?}",
                    outcome.map(|(done, batches)| (
                        done.state,
                        batches.iter().map(RecordBatch::num_rows).sum::<usize>()
                    ))
                ),
            }
            // Single execution ran on the owner alone.
            assert_eq!(done.stats.remote_execution_tasks, 0, "{context}");
            pool.idle().await;
        }
        pool.healthy_control(ExecutionMode::Auto).await;
    }
}
