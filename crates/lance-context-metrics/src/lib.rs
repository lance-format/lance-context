//! Shared Prometheus `/metrics` wiring for lance-context binaries.
//!
//! Each binary installs a single process-wide [`PrometheusRecorder`] via
//! [`install_recorder`], mounts the [`metrics_router`] on its main HTTP port,
//! and wraps its app with [`http_metrics_layer`] to record request counts and
//! latency. Domain metrics are emitted by each binary through the `metrics`
//! facade macros (`counter!`, `gauge!`, `histogram!`).
//!
//! Master exposes only its *own* metrics; it does not scrape workers.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::{
    extract::{MatchedPath, State},
    http::{Method, Request},
    middleware::Next,
    response::{IntoResponse, Response},
    routing::get,
    Router,
};
use metrics_exporter_prometheus::{Matcher, PrometheusBuilder, PrometheusHandle};
use metrics_process::Collector;

pub mod etcd;

mod recovery_signals;
mod runtime_resources;

pub use recovery_signals::{ReadFailureDiagnostic, ReadFailureKind, ReadFailureStage};

/// Explicit histogram buckets (upper bounds, seconds) for request-scale latency
/// metrics — anything matching the `_duration_seconds` suffix.
///
/// # Why only 9 buckets
///
/// Every bucket is a separate exported series, and in Datadog every series is a
/// separately-billed custom metric. 9 buckets keeps adjacent ratios at or below
/// 6x, which bounds `histogram_quantile` interpolation error to roughly that
/// factor *within the straddling bucket only* — ample for latency SLOs, while
/// costing a third less than a denser ladder. Boundaries sit on the values
/// people actually alert on (10ms, 100ms, 250ms, 1s).
const REQUEST_LATENCY_BUCKETS: &[f64] = &[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 10.0, 60.0];

/// Flushes are normally short but can stall for minutes on storage or WAL work.
/// Keep request-scale resolution and add four tail buckets only for flushes.
const FLUSH_LATENCY_BUCKETS: &[f64] = &[
    0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 10.0, 60.0, 120.0, 300.0, 600.0, 1800.0,
];

/// Resolve rare storage/WAL stalls across common request and retry deadlines.
/// The generic 10s–60s bucket cannot distinguish a 30s attempt from a 60s wait.
/// Apply only to these two metrics, without new labels on every write phase.
const STORAGE_LATENCY_BUCKETS: &[f64] = &[
    0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 180.0,
    300.0, 600.0, 1800.0,
];

/// SQL queries range from point lookups (milliseconds) to distributed scans
/// near the streaming threshold (an hour by default). 9 buckets from 10 ms to
/// an hour keep adjacent ratios at or below 6x, the same cardinality reasoning
/// as [`REQUEST_LATENCY_BUCKETS`].
const SQL_QUERY_LATENCY_BUCKETS: &[f64] = &[0.01, 0.05, 0.25, 1.0, 5.0, 30.0, 120.0, 600.0, 3600.0];

/// A SQL worker grants a capacity request at once (recorded as zero), as soon
/// as a running task ends, or not before the request's wait limit (30 s by
/// default, at most 300 s). 9 buckets from 1 ms to 300 s.
const SQL_WORKER_QUEUE_WAIT_BUCKETS: &[f64] =
    &[0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 30.0, 120.0, 300.0];

/// Coarser buckets (upper bounds, seconds) for long-running background jobs
/// (compaction, WAL merge, index builds) whose latency can reach minutes.
/// Without the extended tail every sample over 60s would fall into `+Inf`,
/// pinning `histogram_quantile` for high percentiles at the last finite bucket.
///
/// Same cardinality reasoning as [`REQUEST_LATENCY_BUCKETS`]; 7 buckets spanning
/// 0.5s..30min, since job latency is acted on at order-of-magnitude granularity.
const JOB_LATENCY_BUCKETS: &[f64] = &[0.5, 2.0, 10.0, 30.0, 120.0, 600.0, 1800.0];

/// Metric names whose latency is job-scale rather than request-scale. A `Full`
/// matcher outranks the `_duration_seconds` `Suffix` matcher (the exporter
/// applies Full > Prefix > Suffix), so these get [`JOB_LATENCY_BUCKETS`].
///
/// Note the `_lock_wait_seconds` entries: they do not end in `_duration_seconds`
/// and so match no suffix rule, meaning without an explicit entry here they
/// would fall back to the exporter's default summary rather than a histogram.
/// Keep `master_index_phase_duration_seconds` on its original request buckets
/// so rolling upgrades do not mix incompatible schemas under one metric name.
const JOB_LATENCY_METRICS: &[&str] = &[
    "master_task_duration_seconds",
    "master_task_phase_duration_seconds",
    "master_merge_wal_worker_duration_seconds",
    "rollout_compaction_duration_seconds",
    "rollout_compaction_lock_wait_seconds",
    "rollout_wal_merge_duration_seconds",
    "rollout_wal_merge_request_duration_seconds",
    "rollout_wal_merge_lock_wait_seconds",
    "rollout_merge_budget_wait_seconds",
];

/// Buckets (upper bounds, generation counts) for `rollout_wal_pending_generations`.
///
/// Powers of two from the per-pass merge cap (8) up past the point where a read
/// is unaffordable (~1,500 per shard exhausted a 32 GiB worker), so both the
/// healthy band and the runaway band resolve. 9 buckets, same cardinality
/// reasoning as [`REQUEST_LATENCY_BUCKETS`].
const PENDING_GENERATIONS_BUCKETS: &[f64] =
    &[8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 4096.0];

/// Handle used to render the Prometheus exposition text on demand, plus a
/// process-resource collector that is refreshed on each scrape.
#[derive(Clone)]
pub struct MetricsHandle {
    prometheus: PrometheusHandle,
    process: Arc<Collector>,
    extra: Option<Arc<dyn Fn() -> String + Send + Sync>>,
}

/// Install the global Prometheus recorder for this process.
///
/// Must be called exactly once, before any metrics are emitted. Panics if a
/// recorder was already installed (mirrors the metrics ecosystem contract).
/// Starts one process-lifetime upkeep thread to aggregate buffered histogram
/// samples every five seconds, even when no metrics are scraped. Installation
/// does not require a Tokio runtime; failure to start upkeep is a startup error.
///
/// Latency histograms (`*_duration_seconds`) are configured with explicit
/// buckets so they export as true Prometheus histograms (`_bucket{le="..."}`)
/// rather than the exporter's default rolling summaries. This lets downstream
/// compute `histogram_quantile()` over an arbitrary window at query time
/// instead of reading an exporter-internal, slow-decaying quantile.
pub fn install_recorder() -> MetricsHandle {
    let mut builder = PrometheusBuilder::new()
        .set_buckets_for_metric(
            Matcher::Suffix("_duration_seconds".to_string()),
            REQUEST_LATENCY_BUCKETS,
        )
        .expect("request latency buckets are non-empty");
    for name in [
        "rollout_memtable_flush_duration_seconds",
        "rollout_memtable_flush_phase_duration_seconds",
        "rollout_write_phase_duration_seconds",
    ] {
        builder = builder
            .set_buckets_for_metric(Matcher::Full(name.to_string()), FLUSH_LATENCY_BUCKETS)
            .expect("flush latency buckets are non-empty");
    }
    for name in [
        "lance_object_store_request_duration_seconds",
        "rollout_wal_flush_duration_seconds",
        "rollout_wal_append_phase_duration_seconds",
    ] {
        builder = builder
            .set_buckets_for_metric(Matcher::Full(name.to_string()), STORAGE_LATENCY_BUCKETS)
            .expect("storage latency buckets are non-empty");
    }
    for name in JOB_LATENCY_METRICS {
        builder = builder
            .set_buckets_for_metric(Matcher::Full((*name).to_string()), JOB_LATENCY_BUCKETS)
            .expect("job latency buckets are non-empty");
    }
    builder = builder
        .set_buckets_for_metric(
            Matcher::Full("rollout_wal_pending_generations".to_string()),
            PENDING_GENERATIONS_BUCKETS,
        )
        .expect("pending generation buckets are non-empty")
        .set_buckets_for_metric(
            Matcher::Full("sql_query_duration_seconds".to_string()),
            SQL_QUERY_LATENCY_BUCKETS,
        )
        .expect("SQL query latency buckets are non-empty")
        .set_buckets_for_metric(
            Matcher::Full("sql_worker_queue_wait_seconds".to_string()),
            SQL_WORKER_QUEUE_WAIT_BUCKETS,
        )
        .expect("SQL worker queue wait buckets are non-empty");
    let prometheus = builder
        .install_recorder()
        .expect("failed to install Prometheus recorder");
    // install_recorder() does not start the exporter's normal upkeep task.
    // Keep aggregation independent of both HTTP scraping and Tokio availability.
    let upkeep = prometheus.clone();
    std::thread::Builder::new()
        .name("metrics-upkeep".into())
        .spawn(move || loop {
            std::thread::sleep(Duration::from_secs(5));
            upkeep.run_upkeep();
        })
        .expect("failed to start Prometheus upkeep");

    let process = Collector::default();
    // Register the process metric descriptions once up front.
    process.describe();
    describe_metrics();

    MetricsHandle {
        prometheus,
        process: Arc::new(process),
        extra: None,
    }
}

impl MetricsHandle {
    /// Add bounded, in-memory exposition evaluated at scrape time. This allows
    /// expiring observations to disappear instead of remaining immortal gauges.
    /// The callback must not perform I/O or wait on application work.
    pub fn with_extra_metrics(
        mut self,
        extra: impl Fn() -> String + Send + Sync + 'static,
    ) -> Self {
        self.extra = Some(Arc::new(extra));
        self
    }
}

/// Register HELP text and units for the application metrics.
///
/// Not merely cosmetic: Datadog's OpenMetrics check uses the exported `# TYPE`
/// to decide whether a series becomes a gauge or a monotonic count, and the
/// declared `Unit` is what makes latency render as a duration rather than a bare
/// number. Without these, `/metrics` exposes no `# HELP`/`# TYPE` for any
/// application metric.
///
/// Latency histograms are deliberately **unlabelled by result**. Failures are
/// counted (`*_errors_total`, `*_total{result=...}`), which costs one series per
/// value, instead of labelled onto a histogram, which costs one series per
/// bucket per value.
fn describe_metrics() {
    use metrics::{describe_counter, describe_gauge, describe_histogram, Unit};

    describe_histogram!("master_index_phase_duration_seconds", Unit::Seconds,
        "Elapsed index phase time, including success, error and cancelled local futures. Phases: prepare, commit_wait, commit, inline, snapshot.");
    describe_counter!("master_index_phase_outcomes_total",
        "Local index phase outcomes by fixed phase and outcome (success, error, cancelled). Cancellation does not establish a remote commit outcome.");
    describe_gauge!(
        "master_index_in_flight",
        "Executing index phases on this Master, sampled every five seconds."
    );
    describe_gauge!("master_index_oldest_inflight_seconds", Unit::Seconds,
        "Age of the oldest currently executing index phase; zero when idle. Age is not evidence that progress has stopped.");
    describe_gauge!(
        "master_index_metrics_timestamp_seconds",
        Unit::Seconds,
        "Unix timestamp of the last local index execution sample."
    );
    describe_gauge!("master_index_queue_depth", "Index tasks in the controller's observed shared queue, including blocked dependency chains. Use only with a fresh available queue snapshot; max across Masters, not sum.");
    describe_gauge!("master_index_queue_oldest_age_seconds", Unit::Seconds,
        "Age since enqueue of the oldest index task still in the observed queue, including dependencies and admission waits.");
    describe_gauge!("master_index_queue_snapshot_available",
        "One while the controller has a readable queue observation; zero on followers, reconnect, or malformed queue records.");
    describe_gauge!("master_index_queue_observed_timestamp_seconds", Unit::Seconds,
        "Unix timestamp of the last local informer queue sample; not an etcd linearizable-read timestamp.");
    describe_counter!("master_index_sweep_skips_total",
        "Coverage discovery skips by reason: cooldown, active_task, empty_base, covered. Not a current inventory or coverage percentage.");

    describe_histogram!("master_compaction_phase_duration_seconds", Unit::Seconds,
        "Elapsed compaction phase time, including success, error and cancelled local futures. Phases: prepare, commit_wait, commit, inline, stats_refresh.");
    describe_counter!("master_compaction_phase_outcomes_total",
        "Local compaction phase outcomes by fixed phase and outcome. Cancellation does not establish a remote commit outcome.");
    describe_counter!("master_compaction_completed_total",
        "Acknowledged compactions by outcome: rewritten or noop. A no-op is not a fragment rewrite; crash recovery may omit a process-local observation.");
    describe_counter!("master_compaction_fragments_total",
        "Fragments in acknowledged compaction results by action: removed or added. Does not count append-only WAL merges or no-op tasks.");
    describe_gauge!(
        "master_compaction_in_flight",
        "Executing compaction phases on this Master, sampled every five seconds."
    );
    describe_gauge!("master_compaction_oldest_inflight_seconds", Unit::Seconds,
        "Age of the oldest executing compaction phase; zero when idle. Age alone does not establish that progress has stopped.");
    describe_gauge!(
        "master_compaction_metrics_timestamp_seconds",
        Unit::Seconds,
        "Unix timestamp of the last local compaction execution sample."
    );
    describe_gauge!("master_compaction_queue_depth",
        "Compact tasks in the controller's observed shared queue, including dependencies. Use only a fresh available snapshot; max across Masters, not sum.");
    describe_gauge!("master_compaction_queue_oldest_age_seconds", Unit::Seconds,
        "Age since enqueue of the oldest Compact task still in the observed queue, including dependencies and admission waits.");
    describe_gauge!("master_compaction_queue_snapshot_available",
        "One while the controller has a readable queue observation; zero on followers, reconnect, or malformed queue records.");
    describe_gauge!("master_compaction_queue_observed_timestamp_seconds", Unit::Seconds,
        "Unix timestamp of the last local informer queue sample; not an etcd linearizable-read timestamp.");

    describe_histogram!(
        "http_request_duration_seconds",
        Unit::Seconds,
        "End-to-end HTTP handler latency, including body parsing and admission control."
    );

    describe_counter!("etcd_operation_attempts_total", "Instrumented client method calls, counted on first poll. Static operation labels; excludes uncovered paths and transport-internal retries.");
    describe_counter!("etcd_operation_completions_total", "Instrumented client call outcomes: ok (including rejected Txn comparisons), error, or abandoned local future with unknown remote outcome.");

    // Rollout write path. `rollout_add_request_duration_seconds` is labelled by
    // `flush` because flush is a query param on the add route, so the HTTP
    // metric's `path` label cannot distinguish the two.
    describe_histogram!(
        "rollout_add_request_duration_seconds",
        Unit::Seconds,
        "Store time for a successful add request (add + optional flush), excluding body \
         parsing. Label: flush (true|false)."
    );
    describe_histogram!(
        "rollout_add_duration_seconds",
        Unit::Seconds,
        "Successful storage put, including admission, insertion, WAL/index visibility and optional sealing."
    );
    describe_counter!(
        "rollout_add_errors_total",
        "Failed RolloutStore::add calls."
    );
    describe_histogram!(
        "rollout_flush_duration_seconds",
        Unit::Seconds,
        "RolloutStore::flush — sealing the memtable so added rows become readable. \
         Label: outcome (sealed|noop|fenced); the paths differ by orders of magnitude."
    );
    describe_counter!(
        "rollout_flush_errors_total",
        "Failed RolloutStore::flush calls."
    );
    describe_histogram!(
        "rollout_wal_merge_duration_seconds",
        Unit::Seconds,
        "Per-phase WAL self-merge latency. \
         Label: phase (seal|read|append|claim_epoch|drain|delete)."
    );
    describe_counter!(
        "rollout_wal_merge_errors_total",
        "Failed WAL self-merge phases; the phase label identifies where the merge died. \
         Label: phase."
    );
    describe_histogram!(
        "rollout_wal_merge_request_duration_seconds",
        Unit::Seconds,
        "Worker-side handling of a master-driven WAL merge."
    );
    describe_histogram!(
        "rollout_wal_merge_lock_wait_seconds",
        Unit::Seconds,
        "Time waiting for the store write lock before a WAL merge (blocks all ingest)."
    );
    describe_histogram!(
        "rollout_compaction_lock_wait_seconds",
        Unit::Seconds,
        "Time waiting for the store write lock before compaction."
    );

    describe_histogram!(
        "rollout_wal_flush_duration_seconds", Unit::Seconds,
        "Successful non-empty WAL flush work, including encoding and persistence; excludes time queued before the flush handler."
    );
    describe_counter!("rollout_wal_flushes_total", "Successful non-empty WAL flushes; divide persisted bytes by this count for mean WAL flush size.");
    describe_histogram!("rollout_wal_append_phase_duration_seconds", Unit::Seconds,
        "Successful WAL appender phases: serialize, position_lock (wait only), position_discovery (uncached only), persist (including retries, backoff and fence checks). Excludes flush-handler queueing and Blob pack finalization.");
    describe_gauge!(
        "rollout_wal_append_phase_in_flight",
        "Active WAL appender phases, including phases still waiting. Label: phase."
    );
    describe_counter!("rollout_wal_append_phase_errors_total",
        "Failed WAL appender phases. One persist phase can include multiple attempts. Label: phase.");
    describe_counter!("rollout_wal_append_phase_abandoned_total",
        "Locally abandoned WAL appender phases; remote persistence outcome may be unknown. Label: phase.");
    describe_histogram!(
        "rollout_memtable_flush_phase_duration_seconds", Unit::Seconds,
        "Successful memtable flush phases: wal_wait, index_wait, prepare (fence refresh, data/index files), publish (shard manifest). Excludes attempt queueing and retry backoff; skipped retry work emits no sample."
    );
    describe_gauge!("rollout_memtable_flush_phase_in_flight", "Active memtable flush phases in this process, including phases still waiting. Label: phase.");
    describe_counter!(
        "rollout_memtable_flush_phase_errors_total",
        "Failed memtable flush phases. Label: phase."
    );
    describe_counter!("rollout_memtable_flush_phase_abandoned_total", "Locally abandoned memtable flush phase futures; remote outcome may be unknown. Label: phase.");
    describe_histogram!("rollout_write_phase_duration_seconds", Unit::Seconds,
        "Successful MemTable put phases: writer_open, admission, state_lock, prepare, insert, visibility. Background IO has separate metrics; visibility waits on WAL and/or in-memory indexes.");
    describe_counter!(
        "rollout_write_phase_errors_total",
        "Failed MemTable put phases. Label: phase."
    );
    describe_counter!(
        "rollout_write_phase_abandoned_total",
        "Locally abandoned put phases; remote write outcome may be unknown. Label: phase."
    );

    // Master task lifecycle.
    describe_histogram!(
        "master_task_duration_seconds",
        Unit::Seconds,
        "Task work window only (excludes claim, permit wait, and commit). Label: kind. \
         Success/failure is on master_tasks_total."
    );
    describe_histogram!(
        "master_task_phase_duration_seconds",
        Unit::Seconds,
        "Task latency broken down by phase. \
         Labels: kind, phase (claim|permit_wait|work|commit)."
    );
    describe_histogram!(
        "master_merge_wal_worker_duration_seconds",
        Unit::Seconds,
        "Per-worker round trip of a WAL-merge fan-out; the slowest worker sets task latency."
    );
    describe_counter!(
        "master_merge_wal_workers_total",
        "WAL-merge fan-out outcomes per worker. \
         Labels: result (ok|not_found|http_error|transport_error)."
    );
    describe_counter!(
        "master_merge_wal_generations_reclaimed_total",
        "MemWAL generations folded into base tables by master-driven merges."
    );

    // Gauges. These deliberately carry no `_total` suffix: that suffix is the
    // counter convention, and Datadog infers a monotonic count from it, which
    // turns "how many exist right now" into a meaningless per-second rate.
    describe_gauge!(
        "master_experiments",
        "Live experiments seen by the last scan."
    );

    // `_stats` table upkeep. The alerting signal is
    // `master_stats_unreclaimed_versions` (and consecutive failures), not
    // `master_stats_version`: the version number climbs by design and says
    // nothing about disk usage, while unreclaimed versions are manifests still
    // sitting on storage.
    describe_histogram!(
        "master_stats_maintenance_duration_seconds",
        Unit::Seconds,
        "One _stats maintenance pass (compaction plus old-version cleanup)."
    );
    describe_counter!(
        "master_stats_versions_removed_total",
        "Old _stats manifest versions physically reclaimed by cleanup."
    );
    describe_counter!(
        "master_stats_maintenance_failures_total",
        "Failed _stats maintenance passes."
    );
    describe_gauge!(
        "master_stats_version",
        "Current _stats Lance version number. Monotonic by design; not an alerting signal."
    );
    describe_gauge!(
        "master_stats_maintenance_consecutive_failures",
        "Consecutive failed _stats maintenance passes; 0 after any success."
    );
    describe_gauge!(
        "master_stats_unreclaimed_versions",
        "_stats versions created since the last successful maintenance pass. \
         Sustained growth means old manifests are accumulating on storage."
    );
    describe_gauge!(
        "master_stats_hot_experiments",
        "Experiments currently held in the stats table. Bounded by retirement, \
         unlike the registry, which lists every experiment ever created."
    );
    describe_gauge!(
        "master_scan_experiments_skipped",
        "Experiments a scan round skipped because their base version had not moved. \
         A ratio near 1 of total is the healthy state at scale."
    );
    describe_gauge!(
        "master_scan_experiments_observed",
        "Experiments a scan round observed in full."
    );
    describe_counter!(
        "master_stats_experiments_retired_total",
        "Cold experiments merged, compacted, verified quiescent, and dropped from \
         the stats table."
    );
    describe_counter!(
        "master_stats_retire_failures_total",
        "Retirement attempts that failed; the experiment stays in the table and retries."
    );
    describe_gauge!(
        "master_rollout_rows",
        "Total rollout rows across all experiments as of the last scan."
    );
    describe_gauge!(
        "master_rollout_fragments",
        "Total fragments across all experiments as of the last scan."
    );
    describe_gauge!(
        "master_experiments_total",
        "DEPRECATED alias for master_experiments; a gauge despite the _total suffix."
    );
    describe_gauge!(
        "master_rollout_rows_total",
        "DEPRECATED alias for master_rollout_rows; a gauge despite the _total suffix."
    );
    describe_gauge!(
        "master_rollout_fragments_total",
        "DEPRECATED alias for master_rollout_fragments; a gauge despite the _total suffix."
    );

    // SQL engine (lance-context-query). Labels are bounded: backend, query
    // state, error code, task placement and admission outcome.
    describe_counter!(
        "sql_queries_total",
        "SQL queries that finished executing on this node, their owner. Labels: mode (single | streaming | scales), state (succeeded | failed | cancelled | expired)."
    );
    describe_histogram!(
        "sql_query_duration_seconds",
        Unit::Seconds,
        "Submission-to-completion time of SQL queries that succeeded. Label: mode. Failures are counted by sql_queries_total, not timed."
    );
    describe_counter!(
        "sql_rejected_total",
        "SQL submissions that created no query (invalid SQL, overload, ...). Label: code."
    );
    describe_gauge!(
        "sql_running_queries",
        "SQL queries executing on this node now."
    );
    describe_gauge!(
        "sql_queued_queries",
        "SQL queries waiting to run on this node, their owner. Label: class (interactive | heavy)."
    );
    describe_gauge!(
        "sql_admitted_memory_bytes",
        Unit::Bytes,
        "Estimated state that cannot spill the running SQL queries hold in this node's admission budget."
    );
    describe_gauge!(
        "sql_memory_reserved_bytes",
        Unit::Bytes,
        "Current reservation capacity in this process's SQL node pools. Label: pool (operator | native). Not allocated bytes or process RSS; the pools can account for the same Arrow backing."
    );
    describe_gauge!(
        "sql_memory_consumer_reserved_bytes",
        Unit::Bytes,
        "sql_memory_reserved_bytes by the kind of consumer holding it. Labels: pool (operator | native), consumer (the name a consumer registers under up to its partition, one of a fixed set such as HashJoinInput, WorkerFlightDecode or Lance Read; Scales for the staged coordinator's other buffers; other)."
    );
    describe_gauge!(
        "sql_memory_limit_bytes",
        Unit::Bytes,
        "Total configured capacity of live SQL node pools, including those retained by buffers. Label: pool (operator | native)."
    );
    describe_counter!(
        "sql_memory_reservation_refusals_total",
        "Refused SQL node-pool reservation requests. Label: pool (operator | native). Spilling or optional-cache bypass may still succeed; query-only limit refusals are excluded."
    );
    describe_counter!(
        "sql_execution_tasks_total",
        "Distributed tasks of the SQL queries this node owns. Label: placement (owner | remote)."
    );
    describe_counter!(
        "sql_shuffle_bytes_total",
        Unit::Bytes,
        "Bytes the stages of the SQL queries this node owns read from each other over the network, or in staged (scales) execution wrote to intermediate storage."
    );
    describe_counter!(
        "sql_exchange_bytes_total",
        Unit::Bytes,
        "Bytes the streaming exchanges of the SQL queries this node owns received over the network. Labels: compression (lz4 | zstd | none), size (wire | uncompressed)."
    );
    describe_counter!(
        "sql_task_retries_total",
        "Staged (scales) SQL task attempts of the queries this node owns that failed and ran again."
    );
    describe_counter!(
        "sql_task_recomputes_total",
        "Staged (scales) SQL tasks of the queries this node owns that ran again because committed intermediate outputs were lost."
    );
    describe_counter!(
        "sql_worker_tasks_total",
        "Distributed SQL tasks this node's worker was asked to run, for any pool member's queries. Label: outcome (admitted | rejected at the task limit)."
    );
    describe_gauge!(
        "sql_worker_running_tasks",
        "Distributed SQL tasks this node's worker runs now."
    );
    describe_counter!(
        "sql_worker_refused_calls_total",
        "SQL worker calls refused because they lacked the query pool secret."
    );
    describe_gauge!(
        "sql_pool_ready_members",
        "SQL query pool members, this node included, ready to run tasks at the last probe."
    );
    describe_gauge!(
        "sql_worker_queued_requests",
        "Capacity requests (pipeline reservations and staged task requests) waiting for this node's SQL worker to free task slots."
    );
    describe_gauge!(
        "sql_worker_queued_task_slots",
        "Task slots the capacity requests waiting at this node's SQL worker ask for in all."
    );
    describe_histogram!(
        "sql_worker_queue_wait_seconds",
        Unit::Seconds,
        "How long each capacity request that got task slots from this node's SQL worker waited for them, zero when they were free at once."
    );
    describe_counter!(
        "sql_worker_unserved_requests_total",
        "Capacity requests that left this node's SQL worker queue without task slots. Label: reason (expired at its wait limit | cancelled by its caller | closed by a drain)."
    );
    describe_counter!(
        "sql_scales_io_requests_total",
        "Requests of staged (scales) SQL execution to its intermediate storage, failed ones included, counted when their scope ends. Labels: phase (task | head | coordinator | cleanup | retention), op (put | multipart_create | multipart_part | multipart_complete | multipart_abort | get | ranged_get | head | list | delete | delete_prefix | copy | rename), object (data | index | manifest | other)."
    );
    describe_counter!(
        "sql_scales_io_failed_requests_total",
        "Requests of staged SQL execution to its intermediate storage that failed. Labels: phase, op."
    );
    describe_counter!(
        "sql_scales_io_get_bytes_total",
        Unit::Bytes,
        "Bytes the successful GETs of staged SQL execution's intermediate storage returned. Labels: phase, object."
    );
    describe_counter!(
        "sql_scales_io_put_bytes_total",
        Unit::Bytes,
        "Bytes of the PUTs and multipart parts staged SQL execution sent to its intermediate storage. Labels: phase, object."
    );
    describe_counter!(
        "sql_scales_io_request_sizes_total",
        "GETs (op=get) and PUTs or multipart parts (op=put) of staged SQL execution's intermediate storage, each counted once under the upper bound of its size bucket. Labels: phase, op, size (256B | 1KiB | 4KiB | 16KiB | 64KiB | 256KiB | 1MiB | 4MiB | 16MiB | 64MiB | larger)."
    );
    describe_counter!(
        "sql_scales_io_listed_objects_total",
        "Objects the listings of staged SQL execution's intermediate storage returned. Label: phase."
    );
    describe_counter!(
        "sql_scales_io_reader_events_total",
        "What the readers of staged SQL intermediate outputs did. Labels: phase, event (open | empty_open for a partition without rows | index_read for one pass over an index | frame delivered | restart of a read after a failure)."
    );
    describe_counter!(
        "sql_scales_io_delivered_bytes_total",
        Unit::Bytes,
        "Frame bytes the readers of staged SQL intermediate outputs delivered. Labels: phase, delivery (first | again after a read started over)."
    );
    describe_counter!(
        "sql_scales_attempt_io_requests_total",
        "Intermediate storage requests of staged SQL task attempts, by how the attempt ended. Label: outcome (succeeded | failed | cancelled)."
    );
    describe_counter!(
        "sql_lance_read_bytes_total",
        Unit::Bytes,
        "Bytes this process's Lance reads asked for (kind=requested, before nearby ranges are merged and large ones split), read (read), and read for requests whose callers had stopped waiting (discarded: read-ahead a scan no longer wanted). Set from running totals when a query or worker task ends and at each pool probe."
    );
    describe_counter!(
        "sql_lance_reads_total",
        "This process's physical Lance reads, each counted once under the upper bound of its size bucket. Label: size (64KiB | 1MiB | 8MiB | larger)."
    );
    describe_counter!(
        "sql_lance_read_time_microseconds_total",
        "Microseconds this process's Lance reads spent, summed over reads. Label: phase (queue waiting to be issued | reserve waiting for the native budget | read on storage, retries included)."
    );
    describe_counter!(
        "sql_lance_cache_lookups_total",
        "Lookups in this SQL node's caches of what Lance reads: opened dataset versions kept for reuse (cache=dataset), Lance's metadata cache (metadata: manifests, deletion files, file metadata) and index cache (index). Label: outcome (hit | miss, loaded instead). Set from the caches' running totals every quarter second."
    );
    describe_gauge!(
        "sql_lance_cache_entries",
        "Entries this SQL node's caches of what Lance reads hold. Label: cache (dataset | metadata | index)."
    );
    describe_gauge!(
        "sql_lance_cache_bytes",
        Unit::Bytes,
        "Bytes the entries of this SQL node's Lance metadata and index caches take. Label: cache (metadata | index)."
    );
    describe_counter!(
        "sql_spill_swept_directories_total",
        "SQL spill directories of stopped processes that this node's sweeps removed."
    );
    describe_counter!(
        "sql_spill_swept_bytes_total",
        Unit::Bytes,
        "Bytes of the files in the SQL spill directories this node's sweeps removed."
    );
    describe_counter!(
        "sql_spill_sweep_errors_total",
        "SQL spill roots or directories this node's sweeps could not list, lock or remove; each is tried again at the next sweep."
    );
}

/// Process metrics and fresh, read-only cgroup observations for recovery admission.
pub fn metrics_router(handle: MetricsHandle) -> Router {
    Router::new()
        .route("/metrics", get(render))
        .with_state(handle)
        .merge(runtime_resources::router())
        .merge(recovery_signals::router())
}

async fn render(State(handle): State<MetricsHandle>) -> impl IntoResponse {
    // Refresh process CPU/memory/FD/thread gauges just before rendering.
    handle.process.collect();
    let mut body = handle.prometheus.render();
    if let Some(extra) = &handle.extra {
        body.push_str(&extra());
    }
    ([("content-type", "text/plain; version=0.0.4")], body)
}

/// Axum middleware that records `http_requests_total` and
/// `http_request_duration_seconds` for every handled request, labelled by
/// method, route template (low cardinality), and status code.
pub async fn http_metrics_layer(req: Request<axum::body::Body>, next: Next) -> Response {
    let start = Instant::now();
    let method = req.method().clone();
    let path = req
        .extensions()
        .get::<MatchedPath>()
        .map(|p| p.as_str().to_owned())
        .unwrap_or_else(|| "unknown".to_owned());

    let recovery_target = recovery_signals::target(req.uri().path(), &path, &method);
    let response = next.run(req).await;
    let elapsed = start.elapsed();
    recovery_signals::record(
        recovery_target,
        response.status(),
        elapsed,
        &method,
        &path,
        response
            .extensions()
            .get::<ReadFailureDiagnostic>()
            .copied(),
    );

    let status = response.status().as_u16().to_string();
    let elapsed = elapsed.as_secs_f64();
    let labels = [
        ("method", method_label(&method).to_owned()),
        ("path", path),
        ("status", status),
    ];
    metrics::counter!("http_requests_total", &labels).increment(1);
    metrics::histogram!("http_request_duration_seconds", &labels).record(elapsed);

    response
}

// Extension methods are valid HTTP, but their names are unbounded client input.
// Keep the original method for routing and recovery signals; normalize only labels.
fn method_label(method: &Method) -> &str {
    match *method {
        Method::GET
        | Method::HEAD
        | Method::POST
        | Method::PUT
        | Method::DELETE
        | Method::CONNECT
        | Method::OPTIONS
        | Method::TRACE
        | Method::PATCH => method.as_str(),
        _ => "OTHER",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;

    #[tokio::test]
    async fn metrics_endpoint_renders_prometheus_text() {
        // install_recorder can only run once per process; guard so parallel
        // tests don't double-install.
        let present = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let exposed = present.clone();
        let handle = install_recorder().with_extra_metrics(move || {
            if exposed.load(std::sync::atomic::Ordering::Relaxed) {
                "# HELP test_expiring_gauge Current observation.\n# TYPE test_expiring_gauge gauge\ntest_expiring_gauge 3913\n".to_owned()
            } else {
                String::new()
            }
        });
        metrics::counter!("test_counter_total").increment(7);
        // A request-scale and a job-scale latency sample, to assert both bucket
        // sets render as true histograms rather than summaries.
        metrics::histogram!("http_request_duration_seconds").record(0.3);
        metrics::histogram!("master_task_duration_seconds").record(45.0);
        for duration in [31.0, 76.0, 125.0] {
            metrics::histogram!("lance_object_store_request_duration_seconds").record(duration);
        }
        metrics::histogram!("master_index_phase_duration_seconds", "phase" => "prepare")
            .record(88.0);

        // Per-operation write-path metrics: add and flush must be separable, and
        // an add is separable by whether it flushed (they share one HTTP route,
        // so the `path` label cannot distinguish them). None carry `result` --
        // failures are counted, not timed.
        metrics::histogram!("rollout_add_duration_seconds").record(0.02);
        metrics::histogram!("rollout_flush_duration_seconds", "outcome" => "sealed").record(0.4);
        metrics::histogram!("rollout_add_request_duration_seconds", "flush" => "true").record(0.5);
        metrics::histogram!("rollout_add_request_duration_seconds", "flush" => "false")
            .record(0.01);
        metrics::counter!("rollout_add_errors_total").increment(1);
        // Job-scale: WAL merge phases and per-worker fan-out.
        metrics::histogram!("rollout_wal_merge_duration_seconds", "phase" => "append")
            .record(120.0);
        metrics::histogram!("master_task_phase_duration_seconds",
            "kind" => "merge_wal", "phase" => "claim")
        .record(90.0);
        metrics::histogram!("master_merge_wal_worker_duration_seconds").record(200.0);
        // SQL queries run from milliseconds to the hour-long streaming range.
        metrics::histogram!("sql_query_duration_seconds", "mode" => "streaming").record(900.0);
        metrics::histogram!("sql_worker_queue_wait_seconds").record(0.0);
        metrics::counter!("sql_queries_total", "mode" => "single", "state" => "succeeded")
            .increment(2);
        // Flushes need to distinguish subsecond work from minute-long stalls.
        for name in [
            "rollout_wal_flush_duration_seconds",
            "rollout_memtable_flush_duration_seconds",
            "rollout_memtable_flush_phase_duration_seconds",
            "rollout_write_phase_duration_seconds",
        ] {
            let histogram = if matches!(
                name,
                "rollout_memtable_flush_phase_duration_seconds"
                    | "rollout_write_phase_duration_seconds"
            ) {
                metrics::histogram!(name, "phase" => "prepare")
            } else {
                metrics::histogram!(name)
            };
            histogram.record(0.02);
            histogram.record(180.0);
        }
        // Exercise every bounded WAL append phase, including its quiet baseline.
        for phase in [
            "serialize",
            "position_lock",
            "position_discovery",
            "persist",
        ] {
            let histogram =
                metrics::histogram!("rollout_wal_append_phase_duration_seconds", "phase" => phase);
            histogram.record(0.02);
            histogram.record(180.0);
            metrics::gauge!("rollout_wal_append_phase_in_flight", "phase" => phase).set(0.0);
            metrics::counter!("rollout_wal_append_phase_errors_total", "phase" => phase)
                .increment(0);
            metrics::counter!("rollout_wal_append_phase_abandoned_total", "phase" => phase)
                .increment(0);
        }
        metrics::counter!("master_merge_wal_workers_total", "result" => "http_error").increment(1);
        metrics::gauge!("master_experiments").set(3.0);

        let app = metrics_router(handle);
        let invalid_nonce = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/v1/internal/runtime-resources?nonce=invalid%20nonce")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(invalid_nonce.status(), StatusCode::BAD_REQUEST);
        assert_eq!(invalid_nonce.headers()["cache-control"], "no-store");
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains("test_counter_total 7"), "body: {text}");
        assert!(
            text.contains(
                "master_index_phase_duration_seconds_bucket{phase=\"prepare\",le=\"60\"} 0"
            ),
            "existing index-phase bucket queries must retain their series during rollout: {text}"
        );
        assert!(
            text.contains(
                "master_index_phase_duration_seconds_bucket{phase=\"prepare\",le=\"+Inf\"} 1"
            ),
            "long index phases must still contribute to the legacy histogram: {text}"
        );
        assert!(text.contains("# TYPE test_expiring_gauge gauge\ntest_expiring_gauge 3913\n"));
        // Expiration is evaluated on every HTTP scrape: an earlier value must
        // not be retained by the recorder after the callback removes it.
        present.store(false, std::sync::atomic::Ordering::Relaxed);
        let expired = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(expired.status(), StatusCode::OK);
        let expired = axum::body::to_bytes(expired.into_body(), usize::MAX)
            .await
            .unwrap();
        let expired = String::from_utf8(expired.to_vec()).unwrap();
        assert!(!expired.contains("test_expiring_gauge"));
        assert!(expired.contains("test_counter_total 7"));

        // Latency metrics must export as bucketed histograms, not summaries.
        assert!(
            text.contains("# TYPE http_request_duration_seconds histogram"),
            "request latency should be a histogram, not a summary; body: {text}"
        );
        assert!(
            text.contains("http_request_duration_seconds_bucket{le=\"1\"}"),
            "request latency should expose _bucket series; body: {text}"
        );
        assert!(
            !text.contains("http_request_duration_seconds{quantile="),
            "request latency must not export summary quantiles; body: {text}"
        );

        // SQL query latency has its own ladder, up to an hour, and the SQL
        // series are described.
        assert!(
            text.lines().any(|line| {
                line.starts_with("sql_query_duration_seconds_bucket{")
                    && line.contains("mode=\"streaming\"")
                    && line.contains("le=\"3600\"")
            }),
            "SQL query latency should use its own bucket set; body: {text}"
        );
        assert!(
            text.lines().any(|line| {
                line.starts_with("sql_worker_queue_wait_seconds_bucket{")
                    && line.contains("le=\"0.001\"")
                    && line.ends_with(" 1")
            }),
            "SQL worker queue waits should use their own bucket set; body: {text}"
        );
        assert!(
            text.contains("# TYPE sql_queries_total counter")
                && text.contains("# HELP sql_queries_total SQL queries that finished")
                && text.contains("sql_queries_total{mode=\"single\",state=\"succeeded\"} 2"),
            "SQL query counts should be described; body: {text}"
        );

        // Job-scale metric gets the extended tail (a 600s bucket exists), so a
        // 45s sample is not lumped straight into +Inf.
        assert!(
            text.contains("# TYPE master_task_duration_seconds histogram"),
            "job latency should be a histogram; body: {text}"
        );
        assert!(
            text.contains("master_task_duration_seconds_bucket{le=\"600\"}"),
            "job latency should use the extended (job) bucket set; body: {text}"
        );

        // add and flush must be distinct series, not one blended number.
        assert!(
            text.contains("# TYPE rollout_add_duration_seconds histogram")
                && text.contains("# TYPE rollout_flush_duration_seconds histogram"),
            "add and flush must be separate histograms; body: {text}"
        );
        // flush's `outcome` separates real sealing from the no-op fast path,
        // which otherwise dominates the distribution with near-zero samples.
        assert!(
            text.contains("outcome=\"sealed\""),
            "flush should carry an outcome label; body: {text}"
        );
        // The two add paths differ only by query param, so the `flush` label is
        // the only thing that can separate them.
        assert!(
            text.contains("flush=\"true\"") && text.contains("flush=\"false\""),
            "flushing and non-flushing adds must be separable; body: {text}"
        );

        // Job-scale bucket set must apply to the new long-running metrics too,
        // otherwise a 120s merge phase lands in +Inf and p99 is unusable.
        for name in [
            "rollout_wal_merge_duration_seconds",
            "master_task_phase_duration_seconds",
            "master_merge_wal_worker_duration_seconds",
        ] {
            assert!(
                text.contains(&format!("# TYPE {name} histogram")),
                "{name} should be a histogram; body: {text}"
            );
            // Must assert the bucket on *this* metric's own series: a bare
            // `le="600"` substring check passes off any other job-scale metric
            // in the same body and silently tolerates a missing bucket config.
            assert!(
                text.lines().any(|line| {
                    line.starts_with(&format!("{name}_bucket{{")) && line.contains("le=\"600\"")
                }),
                "{name} should use the extended (job) bucket set; body: {text}"
            );
        }

        for name in [
            "rollout_wal_flush_duration_seconds",
            "rollout_wal_append_phase_duration_seconds",
            "rollout_memtable_flush_duration_seconds",
            "rollout_memtable_flush_phase_duration_seconds",
            "rollout_write_phase_duration_seconds",
        ] {
            for (bound, count) in [("0.1", 1), ("300", 2)] {
                assert!(
                    text.lines().any(|line| {
                        line.starts_with(&format!("{name}_bucket{{"))
                            && line.contains(&format!("le=\"{bound}\""))
                            && line.ends_with(&format!(" {count}"))
                    }),
                    "{name} must resolve both fast and slow flushes: {text}"
                );
            }
        }
        for (bound, count) in [
            ("30", 0),
            ("45", 1),
            ("60", 1),
            ("90", 2),
            ("120", 2),
            ("180", 3),
        ] {
            assert!(
                text.contains(&format!(
                    "lance_object_store_request_duration_seconds_bucket{{le=\"{bound}\"}} {count}"
                )),
                "storage timeout bands must remain distinct: {text}"
            );
            assert!(
                text.lines().any(|line| line
                    .starts_with("rollout_wal_flush_duration_seconds_bucket{")
                    && line.contains(&format!("le=\"{bound}\""))),
                "WAL flushes must use the same tail resolution: {text}"
            );
        }
        // Every application metric should carry HELP so a scrape is
        // interpretable without reading the source, and so Datadog's
        // OpenMetrics check can infer the right type.
        assert!(
            text.contains("# HELP rollout_add_duration_seconds"),
            "new metrics should be described; body: {text}"
        );

        // Latency histograms must not carry a `result` label. Failures belong on
        // counters: `result` on a histogram costs one series *per bucket* per
        // value, which in Datadog is one billed custom metric each.
        for line in text.lines() {
            if line.contains("_duration_seconds_bucket{") || line.contains("_seconds_sum{") {
                assert!(
                    !line.contains("result=\""),
                    "latency histograms must not carry a `result` label \
                     (use an errors counter instead): {line}"
                );
            }
        }

        // Gauges must not be named `_total`: Datadog infers a monotonic count
        // from that suffix, turning "how many exist now" into a nonsense rate.
        // The deprecated aliases are the documented exception.
        assert!(
            text.contains("# TYPE master_experiments gauge"),
            "gauge should be exported without a _total suffix; body: {text}"
        );

        // Preserve the previous fixture budget of 217. The four bounded WAL
        // append phases add exactly 100 series: each has 19 finite buckets,
        // +Inf/sum/count, one in-flight gauge and two flat outcome counters.
        // No dataset/shard IDs or result labels are added to histograms.
        // Keep this bound explicit so another label/bucket requires review.
        // The SQL fixture adds 13: one `mode` of the query latency histogram
        // (9 finite buckets, +Inf/sum/count) and one query counter series.
        // The SQL worker queue wait histogram adds 12 (9 finite buckets,
        // +Inf/sum/count; it has no labels).
        let series = text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
            .count();
        assert!(
            series <= 342,
            "metric cardinality regressed to {series} series (budget 342). Every series is a \
             billed custom metric in Datadog — prefer a counter label over a histogram label."
        );
    }
}
