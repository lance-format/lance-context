//! The per-mode contract matrix: every execution mode keeps its contract
//! under adaptive execution, the stage cache, slow clients, skewed data and
//! mixed concurrent load.
//!
//! A mode's contract: complete results equal to the in-memory reference (or
//! an explicit error where the mode's contract is to fail), no missing or
//! duplicate rows, no false success, and afterwards no running queries or
//! tasks, worker reservations or queue entries, operator memory, spill files
//! or intermediate outputs left ([`settled`]). `auto` is a selection policy,
//! not a mode: the mode it selects, fixed at submission, keeps that mode's
//! contract.
//!
//! This module asserts the cells no other test asserts; the others are
//! listed by their tests (`spill.rs` and `spill::distributed` are in the
//! `spill` test binary):
//!
//! | Condition | single | streaming | scales | auto |
//! | --- | --- | --- | --- | --- |
//! | AQE off / on | [`adaptive_execution_changes_only_staged_tasks`] | same | `cross_stage_*` / `adaptive_*`, `skewed_join_*`, `stages_whose_*`, `failed_adaptive_*` | same as single |
//! | stage cache cold / warm | [`only_staged_queries_use_the_stage_cache`] | same | `stage_cache::*` | same as single |
//! | memory limit, spill allowed / disabled / exhausted | `spill.rs` (the engine) | `spill::distributed::*` | same, and `storage_quota::*` | `spill::distributed::auto_*` |
//! | NDJSON reader stalls, then reads on | [`stalled_ndjson_readers_that_read_on_get_every_row`] | same | same | same |
//! | NDJSON reader stalls past the deadline | [`stalled_ndjson_readers_fail_at_the_deadline`] | same | same | same |
//! | skewed keys | [`skewed_keys_keep_every_mode_exact`] | same | same; with AQE `skewed_join_*` | same |
//! | mixed concurrent load | [`mixed_concurrent_load_keeps_every_mode_exact`] | same | same | same |

use super::*;
use futures::StreamExt;
use lance_context_query::result::RowEncoder;
use lance_context_query::scales::StageCacheConfig;
use lance_context_query::service::{DeliveryState, DistributionInfo, ResultFormat};

/// What a request can ask for: the three modes and the auto policy.
const ALL_MODES: [ExecutionMode; 4] = [
    ExecutionMode::Single,
    ExecutionMode::Streaming,
    ExecutionMode::Scales,
    ExecutionMode::Auto,
];

/// Wait until no member runs a query or a task, holds a worker reservation
/// or a queued worker request, has intermediate outputs still to remove,
/// holds operator memory or a spill file, and `dir` holds the directories
/// of `kept` and no others: what every query leaves when it ended, however
/// it ended.
async fn settled(pool: &Pool, dir: &std::path::Path, kept: &[String]) {
    let start = Instant::now();
    loop {
        let held: Vec<String> = pool
            .nodes
            .iter()
            .filter_map(|node| {
                let service = &node.service;
                let runtime = service.engine().runtime();
                let spill = runtime.disk_manager.spilling_progress();
                let worker = service.worker_stats().unwrap();
                let state = [
                    ("running queries", service.running_queries()),
                    ("open queries", service.open_queries()),
                    ("running tasks", service.running_tasks()),
                    ("reserved tasks", worker.reserved_tasks),
                    ("reservations", worker.reservations),
                    ("queued requests", worker.queued_requests),
                    ("pending removals", service.pending_removals()),
                    ("operator memory", runtime.memory_pool.reserved()),
                    ("spill bytes", spill.current_bytes as usize),
                    ("spill files", spill.active_files_count),
                ];
                let busy: Vec<_> = state.iter().filter(|(_, value)| *value > 0).collect();
                (!busy.is_empty()).then(|| format!("{}: {busy:?}", node.id))
            })
            .collect();
        let mut left: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        if held.is_empty() && left == kept {
            return;
        }
        assert!(
            start.elapsed() < LATE_WRITE_GRACE + Duration::from_secs(10),
            "still held: {held:?}; intermediate outputs: {left:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The backend `requested` runs in, checked against what the query reports:
/// an explicit mode is never replaced, and `auto` explains its selection.
fn checked_backend(context: &str, requested: ExecutionMode, info: &QueryInfo) -> Backend {
    let execution = &info.execution;
    assert_eq!(execution.requested, requested, "{context}");
    let explicit = match requested {
        ExecutionMode::Single => Some(Backend::Single),
        ExecutionMode::Streaming => Some(Backend::Streaming),
        ExecutionMode::Scales => Some(Backend::Scales),
        ExecutionMode::Auto => None,
    };
    match explicit {
        Some(backend) => {
            assert_eq!(execution.mode, backend, "{context}: {execution:?}");
            assert_eq!(
                execution.reason,
                format!("{backend} execution was requested"),
                "{context}"
            );
        }
        None => assert!(
            execution.reason.starts_with("auto: "),
            "{context}: {execution:?}"
        ),
    }
    assert_eq!(
        execution.distribution.is_some(),
        execution.mode != Backend::Single,
        "{context}: {execution:?}"
    );
    execution.mode
}

/// Whether a distributed backend ran `info` as a distributed plan.
fn distributed(info: &QueryInfo) -> bool {
    info.execution
        .distribution
        .as_ref()
        .is_some_and(|distribution| distribution.distributed)
}

/// Every planned stage of `info` ran all its tasks, each once unless a
/// staged retry or recomputation counted it again; a plan that is not
/// distributed ran on its owner alone. Under load a pool places tasks
/// wherever it has capacity, possibly all on one member, so unlike
/// [`assert_ran_distributed`] and [`assert_ran_staged`] this does not
/// require tasks on other members.
fn assert_ran_as_planned(context: &str, info: &QueryInfo) {
    if !distributed(info) {
        assert_ran_locally(info);
        return;
    }
    let stats = &info.stats;
    let planned: Vec<(usize, usize)> = info
        .execution
        .distribution
        .iter()
        .flat_map(|distribution| &distribution.stages)
        .map(|stage| (stage.stage, stage.tasks))
        .collect();
    let ran: Vec<(usize, usize)> = stats
        .stages
        .iter()
        .map(|stage| (stage.stage, stage.tasks))
        .collect();
    assert_eq!(ran, planned, "{context}: {stats:?}");
    let tasks: u64 = planned.iter().map(|(_, tasks)| *tasks as u64).sum();
    assert_eq!(
        stats.execution_tasks,
        tasks + stats.task_retries + stats.recomputed_tasks,
        "{context}: {stats:?}"
    );
}

/// Every row of `batches` as the JSON text result records carry, sorted.
fn json_rows(batches: &[arrow_array::RecordBatch]) -> Vec<String> {
    let mut rows = Vec::new();
    for batch in batches {
        let mut encoder = RowEncoder::try_new(batch).unwrap();
        for row in 0..batch.num_rows() {
            let mut out = Vec::new();
            encoder.write_row(row, &mut out).unwrap();
            rows.push(serde_json::from_slice::<Value>(&out).unwrap().to_string());
        }
    }
    rows.sort();
    rows
}

/// Whether each row of `part` appears in `whole` at least as often (both
/// sorted).
fn within(part: &[String], whole: &[String]) -> bool {
    let mut whole = whole.iter();
    part.iter()
        .all(|row| whole.by_ref().any(|other| other == row))
}

/// A submission whose results are read as NDJSON.
fn ndjson_request(sql: &str, execution: ExecutionMode, timeout: Duration) -> SubmitRequest {
    SubmitRequest {
        format: ResultFormat::Ndjson,
        timeout: Some(timeout),
        ..request(sql, execution)
    }
}

/// An HTTP client that reads a query's NDJSON results only when told to.
struct NdjsonReader {
    body: futures::stream::BoxStream<'static, reqwest::Result<Vec<u8>>>,
    pending: Vec<u8>,
    records: Vec<Value>,
    ended: bool,
}

impl NdjsonReader {
    async fn open(pool: &Pool, node: &str, query_id: &str) -> Self {
        let response = pool
            .client
            .get(pool.url(
                node,
                &format!("/api/v1/queries/{query_id}/results?format=ndjson"),
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["content-type"], "application/x-ndjson");
        Self {
            body: response
                .bytes_stream()
                .map(|chunk| chunk.map(|bytes| bytes.to_vec()))
                .boxed(),
            pending: Vec::new(),
            records: Vec::new(),
            ended: false,
        }
    }

    /// Read until `count` records arrived, or the body ended.
    async fn read_records(&mut self, count: usize) {
        while self.records.len() < count && !self.ended {
            match self.body.next().await {
                Some(chunk) => {
                    self.pending.extend_from_slice(&chunk.unwrap());
                    while let Some(end) = self.pending.iter().position(|byte| *byte == b'\n') {
                        let line: Vec<u8> = self.pending.drain(..=end).collect();
                        self.records
                            .push(serde_json::from_slice(&line[..end]).unwrap());
                    }
                }
                None => self.ended = true,
            }
        }
    }

    /// Read the rest of the body; every record ends with a newline.
    async fn read_to_end(&mut self) {
        self.read_records(usize::MAX).await;
        assert!(self.pending.is_empty(), "a record without its newline");
    }

    /// The rows received so far, as JSON text, sorted.
    fn rows(&self) -> Vec<String> {
        let mut rows: Vec<String> = self
            .records
            .iter()
            .filter(|record| record["type"] == "rows")
            .flat_map(|record| record["rows"].as_array().unwrap())
            .map(Value::to_string)
            .collect();
        rows.sort();
        rows
    }
}

/// A result of about 300 000 rows and 19 MB of NDJSON, twice what the
/// buffers between a query and a client that stops reading can hold (on
/// Linux loopback at most 4 MiB sent and 6 MiB received): each `order`
/// value joins about 250 rows with about 250. Distributed plans join in the
/// scan tasks and send the joined rows to the owner.
const WIDE: &str = "SELECT a.id, b.id, a.s, b.s, a.\"Mixed Case\", b.\"Mixed Case\", a.d, b.d \
                    FROM t a JOIN t b ON a.\"order\" = b.\"order\"";

/// How long a client stops reading before it reads on.
const STALL: Duration = Duration::from_millis(500);

/// The deadline of queries whose readers stall past it: long enough for
/// every mode to send its first rows.
const STALL_DEADLINE: Duration = Duration::from_secs(8);

/// Assert that `actual` and `expected` (sorted JSON rows) are the same
/// multiset, describing the first differences otherwise.
fn assert_json_rows(context: &str, actual: &[String], expected: &[String]) {
    if actual == expected {
        return;
    }
    let (mut missing, mut unexpected) = (Vec::new(), Vec::new());
    let (mut a, mut e) = (actual.iter().peekable(), expected.iter().peekable());
    while missing.len() + unexpected.len() < 10 {
        match (a.peek(), e.peek()) {
            (None, None) => break,
            (Some(_), None) => unexpected.push(a.next().unwrap()),
            (None, Some(_)) => missing.push(e.next().unwrap()),
            (Some(x), Some(y)) if x == y => {
                a.next();
                e.next();
            }
            (Some(x), Some(y)) if x < y => unexpected.push(a.next().unwrap()),
            _ => missing.push(e.next().unwrap()),
        }
    }
    panic!(
        "{context}: {} rows, expected {}; missing {missing:?}; unexpected {unexpected:?}",
        actual.len(),
        expected.len()
    );
}

/// NDJSON readers that stop reading hold their query back without failing
/// it: after the schema and the first rows the client stalls, the query
/// keeps running (its buffers are bounded, so it cannot finish meanwhile),
/// and once the client reads on it receives every row exactly once and a
/// final `complete` record that counts them, in every mode.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stalled_ndjson_readers_that_read_on_get_every_row() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let expected = json_rows(&reference(WIDE).await);
    for (index, mode) in ALL_MODES.into_iter().enumerate() {
        let owner = &pool.nodes[index % pool.nodes.len()];
        let context = format!("{mode:?} on {}", owner.id);
        let info = owner
            .service
            .submit(ndjson_request(WIDE, mode, Duration::from_secs(60)))
            .await
            .unwrap();
        let backend = checked_backend(&context, mode, &info);
        assert_eq!(distributed(&info), backend != Backend::Single, "{context}");
        let mut reader = NdjsonReader::open(&pool, &owner.id, &info.query_id).await;
        reader.read_records(2).await;
        assert_eq!(reader.records[0]["type"], "schema", "{context}");
        assert_eq!(reader.records[1]["type"], "rows", "{context}");

        tokio::time::sleep(STALL).await;
        let stalled = owner.service.status(&info.query_id).unwrap();
        assert_eq!(
            (stalled.state, stalled.results),
            (QueryState::Running, DeliveryState::Streaming),
            "{context}: the query must wait for its reader: {stalled:?}"
        );
        assert!(stalled.stats.rows < expected.len() as u64, "{context}");

        // The client reads on, a few records at a time.
        while !reader.ended {
            let next = reader.records.len() + 16;
            reader.read_records(next).await;
            tokio::task::yield_now().await;
        }
        assert!(reader.pending.is_empty(), "{context}");
        let last = reader.records.last().unwrap();
        assert_eq!(last["type"], "complete", "{context}: {last}");
        let rows = reader.rows();
        assert_eq!(last["row_count"], json!(rows.len()), "{context}");
        assert_json_rows(&context, &rows, &expected);
        let done = owner.service.status(&info.query_id).unwrap();
        assert_eq!(
            (done.state, done.results),
            (QueryState::Succeeded, DeliveryState::Delivered),
            "{context}: {done:?}"
        );
        assert_eq!(done.stats.rows_delivered, rows.len() as u64, "{context}");
        assert_eq!(done.execution, info.execution, "{context}");
        match backend {
            Backend::Single => assert_ran_locally(&done),
            Backend::Streaming => assert_ran_distributed(&done),
            Backend::Scales => assert_ran_staged(&done),
        }
        settled(&pool, intermediate.path(), &[]).await;
    }
}

/// NDJSON readers that stall past the deadline: the query fails with
/// `deadline_exceeded` (it does not succeed, and is not reported cancelled),
/// the stream ends with an error record that counts the rows it delivered,
/// those rows are reference rows delivered at most once, and the query
/// releases its tasks, reservations and intermediate outputs. The four
/// cases stall at once, two on each owner (heavy queries leave one of an
/// owner's four running slots to interactive ones).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stalled_ndjson_readers_fail_at_the_deadline() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let expected = json_rows(&reference(WIDE).await);
    let mut stalled = Vec::new();
    for (index, mode) in ALL_MODES.into_iter().enumerate() {
        let owner = &pool.nodes[index % pool.nodes.len()];
        let context = format!("{mode:?} on {}", owner.id);
        let info = owner
            .service
            .submit(ndjson_request(WIDE, mode, STALL_DEADLINE))
            .await
            .unwrap();
        let backend = checked_backend(&context, mode, &info);
        assert_eq!(distributed(&info), backend != Backend::Single, "{context}");
        let mut reader = NdjsonReader::open(&pool, &owner.id, &info.query_id).await;
        reader.read_records(2).await;
        assert_eq!(reader.records[0]["type"], "schema", "{context}");
        assert_eq!(
            reader.records[1]["type"], "rows",
            "{context}: no rows before the deadline: {:?}",
            reader.records[1]
        );
        stalled.push((context, owner.service.clone(), info, reader));
    }
    // Each reader reads on as soon as its query has ended, within the grace
    // its final record waits for a client that stopped reading; each in its
    // own task, so that reading one does not delay noticing another.
    let expected = Arc::new(expected);
    let checks: Vec<_> = stalled
        .into_iter()
        .map(|(context, service, info, mut reader)| {
            let expected = Arc::clone(&expected);
            tokio::spawn(async move {
                let start = Instant::now();
                let status = loop {
                    let status = service.status(&info.query_id).unwrap();
                    if status.state.is_terminal() {
                        break status;
                    }
                    assert!(
                        start.elapsed() < STALL_DEADLINE + Duration::from_secs(10),
                        "{context}: {status:?}"
                    );
                    tokio::time::sleep(Duration::from_millis(10)).await;
                };
                reader.read_to_end().await;
                assert_eq!(status.state, QueryState::Failed, "{context}: {status:?}");
                assert_eq!(
                    status.error.as_ref().map(|error| error.code),
                    Some(ErrorCode::DeadlineExceeded),
                    "{context}: {status:?}"
                );
                assert_eq!(status.results, DeliveryState::Discarded, "{context}");
                let last = reader.records.last().unwrap();
                assert_eq!(last["type"], "error", "{context}: {last}");
                assert_eq!(last["error"]["code"], "deadline_exceeded", "{context}");
                let rows = reader.rows();
                assert_eq!(last["row_count"], json!(rows.len()), "{context}");
                assert!(
                    !rows.is_empty() && rows.len() < expected.len(),
                    "{context}: {} rows",
                    rows.len()
                );
                assert!(
                    within(&rows, &expected),
                    "{context}: rows outside the reference, or delivered twice"
                );
            })
        })
        .collect();
    for check in checks {
        if let Err(error) = check.await {
            std::panic::resume_unwind(error.into_panic());
        }
    }
    settled(&pool, intermediate.path(), &[]).await;
}

/// Queries for which staged execution adapts every way it can: a grouping
/// whose final stage coalesces, a join on a hot key whose skewed task
/// splits, a join whose inputs swap, and an aggregate over no rows whose
/// stages run no tasks.
const ADAPTED: &[&str] = &[
    "SELECT k, avg(v), count(v), count(*) FROM t GROUP BY k",
    SKEWED_JOINS[0],
    SWAPPED_JOINS[0],
    "SELECT k, count(*), max(v) FROM t WHERE id < 0 GROUP BY k",
];

/// Adaptive execution changes only how staged stages run: with every
/// adaptive rule on, single and streaming queries keep the plans (and
/// report no decisions) they have without it, auto keeps its selection and
/// planned stages, and when it selects scales each query adapts a stage as
/// its decisions report; every result stays the reference's. (Explicit
/// scales with and without adaptive execution: `adaptive_*`, `skewed_*`,
/// `stages_whose_committed_inputs_are_empty_run_no_tasks`,
/// `failed_adaptive_decisions_run_stages_as_planned` and
/// `cross_stage_queries_match_the_reference_in_every_mode`.)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_execution_changes_only_staged_tasks() {
    type Planned = (Backend, Option<DistributionInfo>);
    let mut without: std::collections::HashMap<(usize, ExecutionMode), Planned> =
        std::collections::HashMap::new();
    for adaptive in [false, true] {
        let intermediate = tempfile::tempdir().unwrap();
        let mut config = scales_config(intermediate.path());
        if adaptive {
            config = adaptive_config(config, u64::MAX);
        }
        let pool = Pool::start(PoolOptions {
            scales: Some(config),
            partition_joins: true,
            // Auto selects scales for queries of `t`.
            single_max_estimated_seconds: 5_000.0,
            streaming_max_estimated_seconds: Some(5_001.0),
            auto_scales: true,
            ..Default::default()
        })
        .await;
        let receiver = &pool.nodes[1];
        for (index, sql) in ADAPTED.iter().enumerate() {
            let expected = common::row_multiset(&reference(sql).await);
            for mode in [
                ExecutionMode::Single,
                ExecutionMode::Streaming,
                ExecutionMode::Auto,
            ] {
                let context = format!("{mode:?} (adaptive: {adaptive}): {sql}");
                let (info, rows) = run(receiver, sql, mode)
                    .await
                    .unwrap_or_else(|error| panic!("{context}: {error:?}"));
                assert_eq!(common::row_multiset(&rows), expected, "{context}");
                let backend = checked_backend(&context, mode, &info);
                let stats = &info.stats;
                if adaptive && backend == Backend::Scales {
                    assert_eq!(stats.task_retries, 0, "{context}: {stats:?}");
                    let adapted = checked_decisions(&context, &info)
                        .iter()
                        .filter(|decision| {
                            matches!(**decision, "coalesced" | "split_skewed" | "empty_inputs")
                        })
                        .count();
                    let swapped = checked_join_selections(&context, &info);
                    assert!(
                        adapted + swapped > 0,
                        "{context}: nothing adapted: {stats:?}"
                    );
                } else {
                    assert!(
                        stats.adaptive.is_empty() && stats.adaptive_joins.is_empty(),
                        "{context}: {stats:?}"
                    );
                    match backend {
                        Backend::Single => assert_ran_locally(&info),
                        Backend::Streaming => assert_ran_distributed(&info),
                        Backend::Scales => assert_ran_staged(&info),
                    }
                }
                let planned = (backend, info.execution.distribution.clone());
                match without.get(&(index, mode)) {
                    None => assert!(!adaptive, "{context}"),
                    Some(before) => assert_eq!(&planned, before, "{context}"),
                }
                without.insert((index, mode), planned);
            }
        }
        settled(&pool, intermediate.path(), &[]).await;
    }
}

/// Exact aggregates, whose stages below the head are reproducible (see the
/// `stage_cache` tests): the grouping alone, and read twice in a join.
const CACHED: &[&str] = &[
    "SELECT k, count(*) AS n, min(id) AS low, max(id) AS high FROM t GROUP BY k",
    "WITH g AS (SELECT k, count(*) AS n, sum(id) AS total FROM t GROUP BY k) \
     SELECT a.k, a.n, a.total, b.n, b.total FROM g a JOIN g b ON a.k = b.k",
];

/// The stage cache serves staged execution only: single and streaming
/// queries neither build nor read entries, whether the cache is cold or
/// holds every stage they could share; auto builds the entries when it
/// selects scales and commits them the next time; every result is the
/// reference's. (Explicit scales, cold and warm: the `stage_cache` tests.)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn only_staged_queries_use_the_stage_cache() {
    let intermediate = tempfile::tempdir().unwrap();
    let mut config = scales_config(intermediate.path());
    config.stage_cache = StageCacheConfig {
        max_bytes: 64 << 20,
        max_entry_bytes: 16 << 20,
        ttl: Duration::from_secs(3600),
    };
    let pool = Pool::start(PoolOptions {
        scales: Some(config),
        // Auto selects scales for queries of `t`.
        single_max_estimated_seconds: 5_000.0,
        streaming_max_estimated_seconds: Some(5_001.0),
        auto_scales: true,
        ..Default::default()
    })
    .await;
    let owner = &pool.nodes[0];
    for warm in [false, true] {
        for sql in CACHED {
            let expected = common::row_multiset(&reference(sql).await);
            for mode in [
                ExecutionMode::Single,
                ExecutionMode::Streaming,
                ExecutionMode::Auto,
            ] {
                let context = format!("{mode:?} (warm: {warm}): {sql}");
                let before = owner.service.stage_cache().unwrap();
                let (info, rows) = run(owner, sql, mode)
                    .await
                    .unwrap_or_else(|error| panic!("{context}: {error:?}"));
                assert_eq!(common::row_multiset(&rows), expected, "{context}");
                let after = owner.service.stage_cache().unwrap();
                let served: Vec<&str> = info
                    .stats
                    .cached_stages
                    .iter()
                    .map(|stage| stage.outcome)
                    .collect();
                match checked_backend(&context, mode, &info) {
                    Backend::Scales => {
                        let outcome = if warm { "hit" } else { "built" };
                        assert!(
                            !served.is_empty() && served.iter().all(|served| *served == outcome),
                            "{context}: {served:?}"
                        );
                        if warm {
                            assert_eq!(info.stats.execution_tasks, 0, "{context}");
                        } else {
                            assert_ran_staged(&info);
                        }
                    }
                    backend => {
                        assert!(served.is_empty(), "{context}: {served:?}");
                        assert_eq!(
                            (after.entries, after.builds, after.hits),
                            (before.entries, before.builds, before.hits),
                            "{context}"
                        );
                        if backend == Backend::Single {
                            assert_ran_locally(&info);
                        } else {
                            assert_ran_distributed(&info);
                        }
                    }
                }
            }
        }
    }
    let status = owner.service.stage_cache().unwrap();
    assert!(status.entries > 0 && status.hits > 0, "{status:?}");
    assert_eq!(owner.service.clear_stage_cache(), Some(status.entries));
    settled(&pool, intermediate.path(), &[]).await;
}

/// Skewed keys keep every mode exact: joins on a key that nine rows in ten
/// share, planned as partitioned joins (one task of each join stage reads
/// most of the rows), and a grouping whose one group holds nine rows in ten;
/// staged execution here does not adapt. (Skew splits:
/// `skewed_join_tasks_split_and_keep_cross_stage_results`.)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn skewed_keys_keep_every_mode_exact() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        partition_joins: true,
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    let skewed_group =
        "SELECT CASE WHEN id % 10 = 0 THEN id ELSE -1 END AS g, count(*), sum(v) FROM t GROUP BY 1";
    for sql in SKEWED_JOINS.iter().chain([&skewed_group]) {
        let expected = common::row_multiset(&reference(sql).await);
        for mode in ALL_MODES {
            let context = format!("{mode:?}: {sql}");
            let (info, rows) = run(receiver, sql, mode)
                .await
                .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            assert_eq!(common::row_multiset(&rows), expected, "{context}");
            match checked_backend(&context, mode, &info) {
                Backend::Single => assert_ran_locally(&info),
                Backend::Streaming => {
                    assert!(distributed(&info), "{context}");
                    assert_ran_distributed(&info);
                }
                Backend::Scales => {
                    assert!(distributed(&info), "{context}");
                    assert_ran_staged(&info);
                    assert!(info.stats.adaptive.is_empty(), "{context}");
                    assert_eq!(info.stats.task_retries, 0, "{context}");
                }
            }
        }
    }
    settled(&pool, intermediate.path(), &[]).await;
}

/// The load of [`mixed_concurrent_load_keeps_every_mode_exact`], and how
/// each query's rows compare with the reference's.
const LOAD: &[(common::Compare, &str)] = &[
    (
        common::Compare::Multiset,
        "SELECT k, count(*), sum(v), min(s), max(d) FROM t GROUP BY k",
    ),
    (
        common::Compare::Multiset,
        "SELECT a.k, count(*) FROM t a JOIN t b ON a.k = b.k GROUP BY a.k",
    ),
    (
        common::Compare::Ordered,
        "SELECT id, v FROM t ORDER BY v DESC NULLS LAST, id LIMIT 7",
    ),
    (
        common::Compare::Multiset,
        "SELECT k, label FROM dim WHERE weight > 1.0",
    ),
];

/// Mixed concurrent load: both members own every query of [`LOAD`] in every
/// mode at once, with fewer worker task slots than their pipelines ask for
/// together (streaming pipelines and staged tasks wait for each other's
/// capacity), while a streaming and a staged query that hold their tasks
/// are cancelled. Every other query returns the reference's rows in the
/// mode it asked for (auto in the mode it selected at submission), having
/// run every planned task, wherever the pool found room for it; the
/// cancelled ones end cancelled, and nothing is left held. (Queued
/// pipelines cancelled or expiring while they wait:
/// `worker_waiting_preserves_queue_timing_cancellation_deadlines_and_mixed_mode_results`.)
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mixed_concurrent_load_keeps_every_mode_exact() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        // Auto runs `dim` locally and distributes `t`.
        single_max_estimated_seconds: 5_000.0,
        max_tasks: 3,
        max_queued_requests: 64,
        ..Default::default()
    })
    .await;
    let mut references = Vec::new();
    for (_, sql) in LOAD {
        references.push(reference(sql).await);
    }
    // Queries whose results nobody reads keep their tasks (streaming) or
    // their head stage (scales) until they are cancelled.
    let held_sql = "SELECT a.id, b.id FROM t a JOIN t b ON a.k = b.k";
    let mut held = Vec::new();
    for mode in [ExecutionMode::Streaming, ExecutionMode::Scales] {
        let info = pool.nodes[1]
            .service
            .submit(request(held_sql, mode))
            .await
            .unwrap();
        assert!(distributed(&info), "{mode:?}");
        held.push(info);
    }
    let start = Instant::now();
    while held.iter().any(|info| {
        pool.nodes[1].service.status(&info.query_id).unwrap().state != QueryState::Running
    }) {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "held queries did not start"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let mut submitted = Vec::new();
    for node in &pool.nodes {
        for (load, (_, sql)) in LOAD.iter().enumerate() {
            for mode in ALL_MODES {
                let info = node.service.submit(request(sql, mode)).await.unwrap();
                submitted.push((node, load, mode, info));
            }
        }
    }
    for info in &held {
        let cancelled = pool.nodes[1].service.cancel(&info.query_id).unwrap();
        assert_eq!(cancelled.state, QueryState::Cancelled);
    }
    let finished = futures::future::join_all(
        submitted
            .iter()
            .map(|(node, _, _, info)| node.service.collect(&info.query_id, 1_000_000, 1 << 30)),
    )
    .await;
    let mut modes = std::collections::BTreeSet::new();
    for ((node, load, mode, info), finished) in submitted.iter().zip(finished) {
        let (compare, sql) = LOAD[*load];
        let context = format!("{mode:?} on {}: {sql}", node.id);
        let (done, rows) = finished.unwrap_or_else(|error| panic!("{context}: {error:?}"));
        assert_eq!(done.state, QueryState::Succeeded, "{context}");
        assert_eq!(done.execution, info.execution, "{context}");
        common::assert_same_rows(compare, &rows, &references[*load], &context);
        let backend = checked_backend(&context, *mode, &done);
        if *mode == ExecutionMode::Auto {
            modes.insert(backend.to_string());
        }
        assert_ran_as_planned(&context, &done);
    }
    // Auto selected both ways.
    assert_eq!(modes.len(), 2, "{modes:?}");
    for info in &held {
        let status = pool.nodes[1].service.status(&info.query_id).unwrap();
        assert_eq!(status.state, QueryState::Cancelled, "{status:?}");
        assert_eq!(status.results, DeliveryState::Discarded, "{status:?}");
    }
    // Pipelines and tasks did wait for worker slots.
    let queued: u64 = pool
        .nodes
        .iter()
        .map(|node| node.service.worker_stats().unwrap().queue_wait_millis)
        .sum();
    assert!(queued > 0, "no request waited for a worker slot");
    settled(&pool, intermediate.path(), &[]).await;
}
