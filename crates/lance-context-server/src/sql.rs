//! Read-only SQL over the registered stores, served by `lance-context-query`.
//!
//! Off unless `SQL_ENABLED=true`. When off, nothing here runs: no query
//! runtime starts and no SQL routes are mounted, so the server behaves exactly
//! as it does without this module.
//!
//! Each store registry becomes one SQL schema of the catalog
//! (`lance.rollout`, `lance.generic`, `lance.datagen`), and each registered
//! store one table whose data is the store's committed Lance dataset. The
//! registries stay authoritative: tables are resolved through them for every
//! query, and column schemas, fragments and versions come from the datasets'
//! manifests. Rows that are still in a store's write-ahead log (appended but
//! not yet merged into its dataset) are not visible to SQL.
//!
//! With `SQL_POOL`, the node is a member of a query pool: it serves an
//! internal worker endpoint that runs distributed tasks for every member,
//! runs large queries across the ready members (`execution: "streaming"`, or
//! `auto` above `SQL_SINGLE_MAX_ESTIMATED_SECONDS`), and forwards status,
//! result and cancel requests for other members' queries to their owners.
//! The worker endpoint can read anything this node's storage settings can
//! open, so it must only be reachable from the pool's network; set
//! `SQL_POOL_SECRET` so it also refuses calls from outside the pool.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

pub use crate::sql_registry::connect_registry;
use async_trait::async_trait;
use axum::Router;
use lance_context_core::StoreRegistry;
use lance_context_query::catalog::{DirectoryEntry, DirectoryResult, TableDirectory};
use lance_context_query::engine::{EngineConfig, QueryEngine};
use lance_context_query::error::{ErrorCode, QueryError};
use lance_context_query::history::{HistoryConfig, SeriesConfig, MIN_SAMPLE_BYTES};
use lance_context_query::pool::{NodePool, PoolConfig, PoolMember, PoolSecret, PROTOCOL_VERSION};
use lance_context_query::pool_registration::{RegistrationConfig, WorkerRegistry};
use lance_context_query::resources::{
    default_memory_limit, default_native_memory_limit, runtime_env_with_spill, CpuShare,
    ResourceConfig, SpillDirectories, SPILL_SWEEP_INTERVAL,
};
use lance_context_query::scales::{ObjectCompression, ScalesConfig, StageCacheConfig};
use lance_context_query::service::{
    validate_node_id, Compression, PoolSetup, QueryRuntime, QueryService, RaceConfig,
    ResultSpoolConfig, ServiceConfig, StreamingConfig,
};
use lance_context_query::source::{
    DatasetOpener, DatasetOpenerConfig, LanceDatasetOpener, SampleConfig, ScanConfig,
};
use lance_context_query::worker::WorkerConfig;

use crate::state::AppState;

/// SQL settings. Every setting has a default; only `SQL_ENABLED` is needed to
/// turn SQL on.
#[derive(Debug, Clone, clap::Args)]
pub struct SqlArgs {
    /// Serve read-only SQL (`POST /api/v1/sql` and `/api/v1/queries/...`)
    /// over the registered stores. Off by default.
    #[arg(long = "sql-enabled", env = "SQL_ENABLED", default_value_t = false)]
    pub sql_enabled: bool,
    /// This node's name in query ids, which the node pool maps to its
    /// address. Defaults to the instance id (`INSTANCE_ID` or `HOSTNAME`).
    #[arg(long = "sql-node-id", env = "SQL_NODE_ID")]
    pub sql_node_id: Option<String>,
    /// SQL catalog name of the store registries.
    #[arg(long = "sql-catalog", env = "SQL_CATALOG", default_value = "lance")]
    pub sql_catalog: String,
    /// Store kind that unqualified table names refer to.
    #[arg(
        long = "sql-default-schema",
        env = "SQL_DEFAULT_SCHEMA",
        default_value = "generic"
    )]
    pub sql_default_schema: String,
    /// Session time zone of every query.
    #[arg(
        long = "sql-time-zone",
        env = "SQL_TIME_ZONE",
        default_value = "+00:00"
    )]
    pub sql_time_zone: String,
    /// Worker threads of the dedicated query runtime; 0 means one per CPU.
    #[arg(long = "sql-threads", env = "SQL_THREADS", default_value_t = 0)]
    pub sql_threads: usize,
    /// Target partitions of query plans; 0 means the query thread count.
    #[arg(
        long = "sql-target-partitions",
        env = "SQL_TARGET_PARTITIONS",
        default_value_t = 0
    )]
    pub sql_target_partitions: usize,
    /// Target rows per batch.
    #[arg(
        long = "sql-batch-size",
        env = "SQL_BATCH_SIZE",
        default_value_t = 8192
    )]
    pub sql_batch_size: usize,
    /// Bytes of the query memory pool shared by every query on the node; 0
    /// means a quarter of the effective (cgroup or physical) memory limit.
    #[arg(
        long = "sql-memory-limit-bytes",
        env = "SQL_MEMORY_LIMIT_BYTES",
        default_value_t = 0
    )]
    pub sql_memory_limit_bytes: usize,
    /// Bytes of the memory pool one query may hold; 0 lets a query use the
    /// whole pool.
    #[arg(
        long = "sql-query-memory-limit-bytes",
        env = "SQL_QUERY_MEMORY_LIMIT_BYTES",
        default_value_t = 0
    )]
    pub sql_query_memory_limit_bytes: usize,
    /// Native Lance read, decode and index admission shared by SQL queries
    /// and worker tasks; 0 means one eighth of effective memory. Separate
    /// from SQL_MEMORY_LIMIT_BYTES and not a process RSS limit.
    #[arg(
        long = "sql-native-memory-limit-bytes",
        env = "SQL_NATIVE_MEMORY_LIMIT_BYTES",
        default_value_t = 0
    )]
    pub sql_native_memory_limit_bytes: usize,
    /// Bytes each Lance scan stream reads ahead of decoding. Every read is
    /// admitted against SQL_NATIVE_MEMORY_LIMIT_BYTES before it is issued, so
    /// the streams scanning at once must fit that budget. 0: Lance's
    /// LANCE_DEFAULT_IO_BUFFER_SIZE when set, otherwise each stream gets an
    /// equal share of half of the budget for four concurrent scans of
    /// SQL_TARGET_PARTITIONS streams, between 8 MiB and 512 MiB.
    #[arg(
        long = "sql-scan-io-buffer-bytes",
        env = "SQL_SCAN_IO_BUFFER_BYTES",
        default_value_t = 0
    )]
    pub sql_scan_io_buffer_bytes: u64,
    /// Directory for spill files; the OS temporary directory by default.
    /// Each server spills into a locked directory of its own in it, and
    /// removes the directories that stopped servers left there.
    #[arg(long = "sql-spill-dir", env = "SQL_SPILL_DIR")]
    pub sql_spill_dir: Option<String>,
    /// Bytes of spill files across all queries; 0 disables spilling.
    #[arg(
        long = "sql-spill-limit-bytes",
        env = "SQL_SPILL_LIMIT_BYTES",
        default_value_t = 10 * 1024 * 1024 * 1024
    )]
    pub sql_spill_limit_bytes: u64,
    /// Compression of spill files: none, lz4 or zstd, as for
    /// SQL_EXCHANGE_COMPRESSION. Compressed spills usually write and read
    /// fewer bytes, for the CPU time to compress and decompress them. Each
    /// node applies its own setting, to its queries and its worker's tasks.
    #[arg(
        long = "sql-spill-compression",
        env = "SQL_SPILL_COMPRESSION",
        default_value = "none"
    )]
    pub sql_spill_compression: String,
    /// Lance index cache shared by all queries.
    #[arg(
        long = "sql-index-cache-bytes",
        env = "SQL_INDEX_CACHE_BYTES",
        default_value_t = 512 * 1024 * 1024
    )]
    pub sql_index_cache_bytes: usize,
    /// Lance metadata cache shared by all queries.
    #[arg(
        long = "sql-metadata-cache-bytes",
        env = "SQL_METADATA_CACHE_BYTES",
        default_value_t = 256 * 1024 * 1024
    )]
    pub sql_metadata_cache_bytes: usize,
    /// Queries executing at once; 0 means one per CPU, at most 8.
    #[arg(
        long = "sql-max-running-queries",
        env = "SQL_MAX_RUNNING_QUERIES",
        default_value_t = 0
    )]
    pub sql_max_running_queries: usize,
    /// Queries waiting for an execution slot; more are rejected with 503.
    #[arg(
        long = "sql-max-queued-queries",
        env = "SQL_MAX_QUEUED_QUERIES",
        default_value_t = 64
    )]
    pub sql_max_queued_queries: usize,
    /// Running slots heavy queries leave to interactive ones; unset, a
    /// quarter of the running slots (one or two, none with one slot).
    #[arg(long = "sql-interactive-slots", env = "SQL_INTERACTIVE_SLOTS")]
    pub sql_interactive_slots: Option<usize>,
    /// Queries estimated to run within this many seconds, in the mode they
    /// run in, are interactive; the rest are heavy.
    #[arg(
        long = "sql-interactive-max-estimated-seconds",
        env = "SQL_INTERACTIVE_MAX_ESTIMATED_SECONDS",
        default_value_t = 10.0
    )]
    pub sql_interactive_max_estimated_seconds: f64,
    /// Hold a query until seven eighths of the memory pool can take the
    /// state its estimate says cannot spill, next to the running queries'
    /// estimates.
    #[arg(
        long = "sql-memory-admission",
        env = "SQL_MEMORY_ADMISSION",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub sql_memory_admission: bool,
    /// Queries holding results or execution state; more are rejected.
    #[arg(
        long = "sql-max-open-queries",
        env = "SQL_MAX_OPEN_QUERIES",
        default_value_t = 256
    )]
    pub sql_max_open_queries: usize,
    /// Deadline of a request without `timeout_ms`.
    #[arg(
        long = "sql-default-timeout-ms",
        env = "SQL_DEFAULT_TIMEOUT_MS",
        default_value_t = 300_000
    )]
    pub sql_default_timeout_ms: u64,
    /// Largest `timeout_ms` a request may set.
    #[arg(
        long = "sql-max-timeout-ms",
        env = "SQL_MAX_TIMEOUT_MS",
        default_value_t = 21_600_000
    )]
    pub sql_max_timeout_ms: u64,
    /// A query whose results nobody reads or polls for this long is expired.
    #[arg(
        long = "sql-result-idle-timeout-ms",
        env = "SQL_RESULT_IDLE_TIMEOUT_MS",
        default_value_t = 300_000
    )]
    pub sql_result_idle_timeout_ms: u64,
    /// On SIGTERM or Ctrl+C, how long open queries, and the tasks this node
    /// runs for other members' queries, may finish before they are
    /// cancelled. The node takes no new queries meanwhile.
    #[arg(
        long = "sql-drain-timeout-ms",
        env = "SQL_DRAIN_TIMEOUT_MS",
        default_value_t = 20_000
    )]
    pub sql_drain_timeout_ms: u64,
    /// Bounds of JSON results; larger results must be read as NDJSON.
    #[arg(
        long = "sql-json-max-rows",
        env = "SQL_JSON_MAX_ROWS",
        default_value_t = 100_000
    )]
    pub sql_json_max_rows: usize,
    #[arg(
        long = "sql-json-max-bytes",
        env = "SQL_JSON_MAX_BYTES",
        default_value_t = 64 * 1024 * 1024
    )]
    pub sql_json_max_bytes: usize,
    /// Persistent directory for bounded SQL diagnostics; unset disables history.
    #[arg(long = "sql-history-dir", env = "SQL_HISTORY_DIR")]
    pub sql_history_dir: Option<std::path::PathBuf>,
    #[arg(
        long = "sql-history-retention-seconds",
        env = "SQL_HISTORY_RETENTION_SECONDS",
        default_value_t = 86400
    )]
    pub sql_history_retention_seconds: u64,
    #[arg(
        long = "sql-history-max-records",
        env = "SQL_HISTORY_MAX_RECORDS",
        default_value_t = 10000
    )]
    pub sql_history_max_records: usize,
    #[arg(long = "sql-history-max-bytes", env = "SQL_HISTORY_MAX_BYTES", default_value_t = 512 * 1024 * 1024)]
    pub sql_history_max_bytes: u64,
    #[arg(long = "sql-history-record-bytes", env = "SQL_HISTORY_RECORD_BYTES", default_value_t = 256 * 1024)]
    pub sql_history_record_bytes: usize,
    /// Include bounded physical expressions/source names in history. May
    /// retain SQL literals and dataset URIs; disabled by default.
    #[arg(
        long = "sql-history-plan-details",
        env = "SQL_HISTORY_PLAN_DETAILS",
        default_value_t = false
    )]
    pub sql_history_plan_details: bool,
    /// How often the operators of a query submitted with
    /// `"history_samples": true` are sampled into its history record, from
    /// 100 to 60000; 0 keeps no samples. Needs SQL_HISTORY_DIR.
    #[arg(
        long = "sql-history-sample-interval-ms",
        env = "SQL_HISTORY_SAMPLE_INTERVAL_MS",
        default_value_t = 0
    )]
    pub sql_history_sample_interval_ms: u64,
    /// About the most a sampled query's samples take in its history record,
    /// at most half SQL_HISTORY_RECORD_BYTES; that half, up to 128 KiB, when
    /// unset. Past it, every other sample is dropped.
    #[arg(long = "sql-history-sample-bytes", env = "SQL_HISTORY_SAMPLE_BYTES")]
    pub sql_history_sample_bytes: Option<usize>,
    /// Directory for replayable results, which queries submitted with
    /// `"replayable": true` keep until they expire; unset disables them.
    /// Each process uses `<dir>/<node id>/<process instance>` and removes
    /// what earlier processes of its node left there when it starts.
    #[arg(long = "sql-result-spool-dir", env = "SQL_RESULT_SPOOL_DIR")]
    pub sql_result_spool_dir: Option<std::path::PathBuf>,
    /// Bytes this node's replayable results may hold on disk.
    #[arg(
        long = "sql-result-spool-bytes",
        env = "SQL_RESULT_SPOOL_BYTES",
        default_value_t = 10 * 1024 * 1024 * 1024
    )]
    pub sql_result_spool_bytes: u64,
    /// Bytes one replayable result may hold; 0 means a quarter of
    /// SQL_RESULT_SPOOL_BYTES.
    #[arg(
        long = "sql-result-spool-query-bytes",
        env = "SQL_RESULT_SPOOL_QUERY_BYTES",
        default_value_t = 0
    )]
    pub sql_result_spool_query_bytes: u64,
    /// Seconds a committed replayable result stays readable.
    #[arg(
        long = "sql-result-spool-ttl-seconds",
        env = "SQL_RESULT_SPOOL_TTL_SECONDS",
        default_value_t = 3600
    )]
    pub sql_result_spool_ttl_seconds: u64,
    /// Replayable results this node keeps at once.
    #[arg(
        long = "sql-result-spool-max-results",
        env = "SQL_RESULT_SPOOL_MAX_RESULTS",
        default_value_t = 1024
    )]
    pub sql_result_spool_max_results: usize,
    /// Which `auto` queries also run in the other of single and streaming
    /// when their first mode has not finished after SQL_RACE_DELAY_MS:
    /// `off`, `uncertain` (those whose plausible estimated range spans the
    /// single threshold) or `always`.
    #[arg(long = "sql-race", env = "SQL_RACE", default_value = "off")]
    pub sql_race: String,
    /// How long a racing query's first mode runs alone.
    #[arg(
        long = "sql-race-delay-ms",
        env = "SQL_RACE_DELAY_MS",
        default_value_t = 1000
    )]
    pub sql_race_delay_ms: u64,
    /// Result bytes each attempt of a racing query may hold before one is
    /// published.
    #[arg(
        long = "sql-race-buffer-bytes",
        env = "SQL_RACE_BUFFER_BYTES",
        default_value_t = 64 * 1024 * 1024
    )]
    pub sql_race_buffer_bytes: usize,
    /// Tables one query may bind.
    #[arg(
        long = "sql-max-tables-per-query",
        env = "SQL_MAX_TABLES_PER_QUERY",
        default_value_t = 256
    )]
    pub sql_max_tables_per_query: usize,
    /// Choose hash join build sides from estimates of every plan node (see
    /// docs/src/guide/sql.md); `false` keeps DataFusion's statistics.
    #[arg(
        long = "sql-cost-based-joins",
        env = "SQL_COST_BASED_JOINS",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub sql_cost_based_joins: bool,
    /// A hash join whose build input is estimated below this many bytes
    /// collects it into one hash table, broadcast to every task of a
    /// distributed plan; larger joins partition both inputs by key (see
    /// docs/src/guide/sql.md). 0 partitions every hash join that can be.
    #[arg(
        long = "sql-join-collect-max-bytes",
        env = "SQL_JOIN_COLLECT_MAX_BYTES",
        default_value_t = 1024 * 1024
    )]
    pub sql_join_collect_max_bytes: usize,
    /// The same limit in estimated rows, for build inputs without a byte
    /// estimate.
    #[arg(
        long = "sql-join-collect-max-rows",
        env = "SQL_JOIN_COLLECT_MAX_ROWS",
        default_value_t = 128 * 1024
    )]
    pub sql_join_collect_max_rows: usize,
    /// Lance scans apply the filters hash joins and top-k sorts derive while
    /// queries run (see docs/src/guide/sql.md).
    #[arg(
        long = "sql-runtime-filters",
        env = "SQL_RUNTIME_FILTERS",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub sql_runtime_filters: bool,
    /// Rows a scan of a large table reads from each sampled fragment to
    /// measure its filter's selectivity (see docs/src/guide/sql.md); 0
    /// disables sampling.
    #[arg(
        long = "sql-filter-sample-rows",
        env = "SQL_FILTER_SAMPLE_ROWS",
        default_value_t = 4096
    )]
    pub sql_filter_sample_rows: usize,
    /// Fragments one scan samples, spread over the table; 0 disables
    /// sampling.
    #[arg(
        long = "sql-filter-sample-fragments",
        env = "SQL_FILTER_SAMPLE_FRAGMENTS",
        default_value_t = 8
    )]
    pub sql_filter_sample_fragments: usize,
    /// Live rows below which a table's filters keep their guessed
    /// selectivity.
    #[arg(
        long = "sql-filter-sample-min-table-rows",
        env = "SQL_FILTER_SAMPLE_MIN_TABLE_ROWS",
        default_value_t = 1_000_000
    )]
    pub sql_filter_sample_min_table_rows: u64,
    /// Milliseconds one scan's sample may take before its guess is kept.
    #[arg(
        long = "sql-filter-sample-timeout-ms",
        env = "SQL_FILTER_SAMPLE_TIMEOUT_MS",
        default_value_t = 2000
    )]
    pub sql_filter_sample_timeout_ms: u64,
    /// The query pool this node belongs to: `;`-separated members, each
    /// `<node_id>=<http_url>,<worker_url>`, this node (`SQL_NODE_ID`)
    /// included. Every member lists the same pool. Unset: queries run on this
    /// node only.
    #[arg(long = "sql-pool", env = "SQL_POOL")]
    pub sql_pool: Option<String>,
    /// Register this node under this pool name in the existing ETCD_ENDPOINTS.
    /// SQL_POOL then contains only this node's advertised addresses.
    #[arg(long = "sql-pool-registry", env = "SQL_POOL_REGISTRY")]
    pub sql_pool_registry: Option<String>,
    /// Maximum discovered members, including this node (1..=4096).
    #[arg(
        long = "sql-pool-max-members",
        env = "SQL_POOL_MAX_MEMBERS",
        default_value_t = 256
    )]
    pub sql_pool_max_members: usize,
    /// Registration lease TTL; lost leases require a process restart.
    #[arg(
        long = "sql-registration-lease-seconds",
        env = "SQL_REGISTRATION_LEASE_SECONDS",
        default_value_t = 30
    )]
    pub sql_registration_lease_seconds: u64,
    /// Address of this node's worker endpoint. Defaults to every interface
    /// at the port of this node's worker URL.
    #[arg(long = "sql-worker-listen", env = "SQL_WORKER_LISTEN")]
    pub sql_worker_listen: Option<SocketAddr>,
    /// Secret every worker call between pool members carries (at least 16
    /// printable ASCII characters). Without it the worker endpoint accepts
    /// tasks from anyone who can reach it.
    #[arg(
        long = "sql-pool-secret",
        env = "SQL_POOL_SECRET",
        hide_env_values = true
    )]
    pub sql_pool_secret: Option<String>,
    /// Distributed tasks this node runs at once for all members' queries;
    /// additional requests use the bounded worker capacity queue.
    #[arg(
        long = "sql-worker-max-tasks",
        env = "SQL_WORKER_MAX_TASKS",
        default_value_t = 256
    )]
    pub sql_worker_max_tasks: usize,
    /// Waiting pipeline reservations and unreserved tasks per worker; zero
    /// refuses occupied capacity immediately (maximum 65536).
    #[arg(
        long = "sql-worker-max-queued",
        env = "SQL_WORKER_MAX_QUEUED",
        default_value_t = 64
    )]
    pub sql_worker_max_queued: usize,
    /// Maximum worker capacity wait, in milliseconds (1 to 300000).
    #[arg(
        long = "sql-worker-queue-wait-ms",
        env = "SQL_WORKER_QUEUE_WAIT_MS",
        default_value_t = 30_000
    )]
    pub sql_worker_queue_wait_ms: u64,
    /// The CPUs this node reports to the pool in its heartbeats, so that
    /// owners price members that share CPUs (one container's CPU quota, one
    /// host) as the CPUs they have: `auto` resolves them from the kernel
    /// (the binding cgroup CPU quota, the CPUs it may run on and the boot
    /// id), `off` reports none.
    #[arg(
        long = "sql-worker-cpus",
        env = "SQL_WORKER_CPUS",
        default_value = "auto"
    )]
    pub sql_worker_cpus: String,
    /// Tasks one stage of a distributed query may use; 0 means one per
    /// ready member.
    #[arg(
        long = "sql-stage-max-tasks",
        env = "SQL_STAGE_MAX_TASKS",
        default_value_t = 0
    )]
    pub sql_stage_max_tasks: usize,
    /// Estimated stored bytes one distributed scan task reads.
    #[arg(
        long = "sql-scan-bytes-per-task",
        env = "SQL_SCAN_BYTES_PER_TASK",
        default_value_t = 256 * 1024 * 1024
    )]
    pub sql_scan_bytes_per_task: usize,
    /// Optional pre-filter rows per distributed scan task as a CPU-work target;
    /// zero keeps byte-first sizing. Whole fragments remain indivisible.
    #[arg(
        long = "sql-scan-cpu-rows-per-task",
        env = "SQL_SCAN_CPU_ROWS_PER_TASK",
        default_value_t = 0
    )]
    pub sql_scan_cpu_rows_per_task: usize,
    /// Compression of the data a streaming query's tasks exchange: lz4,
    /// zstd (level 3) or none. A query's owner applies its own setting to
    /// all of the query's exchanges unless the request names a codec.
    #[arg(
        long = "sql-exchange-compression",
        env = "SQL_EXCHANGE_COMPRESSION",
        default_value = "lz4"
    )]
    pub sql_exchange_compression: String,
    /// Bytes the reader of a stage's tasks buffers per worker connection
    /// before it stops pulling from that worker (a soft limit: one larger
    /// message is still admitted).
    #[arg(
        long = "sql-exchange-buffer-bytes",
        env = "SQL_EXCHANGE_BUFFER_BYTES",
        default_value_t = 64 * 1024 * 1024
    )]
    pub sql_exchange_buffer_bytes: usize,
    /// Send the build input of a collected hash join to every task of the
    /// stage that probes it; `false` runs that stage as one task that reads
    /// the whole build input.
    #[arg(
        long = "sql-broadcast-joins",
        env = "SQL_BROADCAST_JOINS",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub sql_broadcast_joins: bool,
    /// Aggregate rows again above each hash repartition that feeds a
    /// network shuffle of a distributed query, so that groupings that reduce
    /// their input shuffle fewer rows.
    #[arg(
        long = "sql-partial-reduce",
        env = "SQL_PARTIAL_REDUCE",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    pub sql_partial_reduce: bool,
    /// Rows per batch that the worker stages of a distributed query
    /// produce, and so per shuffled message; 0 uses SQL_BATCH_SIZE.
    #[arg(
        long = "sql-shuffle-batch-size",
        env = "SQL_SHUFFLE_BATCH_SIZE",
        default_value_t = 0
    )]
    pub sql_shuffle_batch_size: usize,
    /// `auto` runs a query on its owner alone when its estimated time on
    /// one reference node is below this.
    #[arg(
        long = "sql-single-max-estimated-seconds",
        env = "SQL_SINGLE_MAX_ESTIMATED_SECONDS",
        default_value_t = 600.0
    )]
    pub sql_single_max_estimated_seconds: f64,
    /// Estimated single-node time above which a query would suit staged
    /// (`scales`) execution; until `auto` selects that mode such queries
    /// stream, and the routing decision says so.
    #[arg(
        long = "sql-streaming-max-estimated-seconds",
        env = "SQL_STREAMING_MAX_ESTIMATED_SECONDS",
        default_value_t = 3600.0
    )]
    pub sql_streaming_max_estimated_seconds: f64,
    /// Intermediate storage of staged (`scales`) execution: an object store
    /// URI (or a local directory every member shares) all pool members read
    /// and write, the same on every member. Unset: `scales` is unavailable.
    /// Opened with this node's storage credentials from the environment.
    #[arg(long = "sql-scales-storage", env = "SQL_SCALES_STORAGE")]
    pub sql_scales_storage: Option<String>,
    /// Compression of intermediate outputs: lz4, zstd or none.
    #[arg(
        long = "sql-scales-compression",
        env = "SQL_SCALES_COMPRESSION",
        default_value = "lz4"
    )]
    pub sql_scales_compression: String,
    /// Data plus index bytes one staged task attempt may publish.
    #[arg(
        long = "sql-scales-task-output-limit-bytes",
        env = "SQL_SCALES_TASK_OUTPUT_LIMIT_BYTES",
        default_value_t = 64 * 1024 * 1024 * 1024_u64
    )]
    pub sql_scales_task_output_limit_bytes: u64,
    /// Total attempted data, index and manifest writes per staged query.
    #[arg(
        long = "sql-scales-query-output-limit-bytes",
        env = "SQL_SCALES_QUERY_OUTPUT_LIMIT_BYTES",
        default_value_t = 64 * 1024 * 1024 * 1024_u64
    )]
    pub sql_scales_query_output_limit_bytes: u64,
    /// Concurrent intermediate-store reads across this node's staged queries.
    #[arg(
        long = "sql-scales-max-fetches",
        env = "SQL_SCALES_MAX_FETCHES",
        default_value_t = 8
    )]
    pub sql_scales_max_fetches: usize,
    /// Encoded frames one staged task attempt holds in memory so it can
    /// write each output partition's frames together, so readers fetch them
    /// in fewer requests; at most 1 GiB, 0 writes each frame as it is
    /// encoded.
    #[arg(
        long = "sql-scales-group-bytes",
        env = "SQL_SCALES_GROUP_BYTES",
        default_value_t = 32 * 1024 * 1024
    )]
    pub sql_scales_group_bytes: u64,
    /// Attempts a staged task gets before its query fails (1: no retries).
    #[arg(
        long = "sql-scales-task-attempts",
        env = "SQL_SCALES_TASK_ATTEMPTS",
        default_value_t = 3
    )]
    pub sql_scales_task_attempts: u32,
    /// Tasks of one staged query running at once; 0 means one per ready
    /// member when the query starts, or one per member if none is ready then.
    #[arg(
        long = "sql-scales-max-running-tasks",
        env = "SQL_SCALES_MAX_RUNNING_TASKS",
        default_value_t = 0
    )]
    pub sql_scales_max_running_tasks: usize,
    /// Run a staged stage that reads shuffled outputs as fewer tasks than
    /// planned, each covering consecutive planned tasks that together read
    /// at most this many committed (encoded) bytes; 0 keeps the planned
    /// tasks.
    #[arg(
        long = "sql-scales-coalesce-target-bytes",
        env = "SQL_SCALES_COALESCE_TARGET_BYTES",
        default_value_t = 0
    )]
    pub sql_scales_coalesce_target_bytes: u64,
    /// Build each partitioned hash join of a staged query from whichever
    /// input committed fewer bytes, swapping its inputs when the planned
    /// build input committed more.
    #[arg(
        long = "sql-scales-adaptive-joins",
        env = "SQL_SCALES_ADAPTIVE_JOINS",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    pub sql_scales_adaptive_joins: bool,
    /// Run no tasks for a staged stage whose committed inputs prove that it
    /// produces no rows, and commit it as empty.
    #[arg(
        long = "sql-scales-skip-empty-stages",
        env = "SQL_SCALES_SKIP_EMPTY_STAGES",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    pub sql_scales_skip_empty_stages: bool,
    /// Run a planned task of a staged stage that reads more than this many
    /// committed (encoded) bytes from a splittable input of its partitioned
    /// hash join, and more than SQL_SCALES_SKEW_FACTOR times that input's
    /// median task, as several tasks that each read a range of the input's
    /// producers; 0 never splits.
    #[arg(
        long = "sql-scales-skew-threshold-bytes",
        env = "SQL_SCALES_SKEW_THRESHOLD_BYTES",
        default_value_t = 0
    )]
    pub sql_scales_skew_threshold_bytes: u64,
    /// See SQL_SCALES_SKEW_THRESHOLD_BYTES.
    #[arg(
        long = "sql-scales-skew-factor",
        env = "SQL_SCALES_SKEW_FACTOR",
        default_value_t = 5,
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub sql_scales_skew_factor: u64,
    /// Run a stage of a staged query that computes the same rows as another
    /// of its stages (a subquery or common table expression read twice, for
    /// example) once, and let the consumers of both read its outputs.
    #[arg(
        long = "sql-scales-reuse-exchanges",
        env = "SQL_SCALES_REUSE_EXCHANGES",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    pub sql_scales_reuse_exchanges: bool,
    /// Compute a window without PARTITION BY that a staged query computes
    /// in its last stage (over the merged output of a sorted stage) over
    /// this many ranges of its sort key, one task each, when its functions
    /// and frames allow (row_number, rank, dense_rank, and running count,
    /// integer or decimal sum, min and max, without DISTINCT, IGNORE NULLS
    /// or FILTER); 0 or 1 computes such windows on the owner. Under a query
    /// memory limit, such a window also runs on the owner as planned when
    /// the owner could not start even one range in half the limit and the
    /// planned window needs less to start. Keep it modest: every range is a
    /// task, and the owner opens every range.
    #[arg(
        long = "sql-scales-range-window-tasks",
        env = "SQL_SCALES_RANGE_WINDOW_TASKS",
        default_value_t = 0
    )]
    pub sql_scales_range_window_tasks: usize,
    /// Committed outputs of reproducible stages this node keeps for later
    /// staged queries it owns that run an equal stage over the same table
    /// versions, in the same session settings and authorization scope (the
    /// stage cache), at most this many bytes; 0 disables the cache. Enabling
    /// it reuses exchanges within queries too.
    #[arg(
        long = "sql-scales-stage-cache-bytes",
        env = "SQL_SCALES_STAGE_CACHE_BYTES",
        default_value_t = 0
    )]
    pub sql_scales_stage_cache_bytes: u64,
    /// The most committed bytes of one stage the stage cache keeps; 0 for a
    /// quarter of SQL_SCALES_STAGE_CACHE_BYTES.
    #[arg(
        long = "sql-scales-stage-cache-entry-bytes",
        env = "SQL_SCALES_STAGE_CACHE_ENTRY_BYTES",
        default_value_t = 0
    )]
    pub sql_scales_stage_cache_entry_bytes: u64,
    /// Stage cache entries are not read once this old. Plus twice
    /// SQL_MAX_TIMEOUT_MS, it must be less than SQL_SCALES_RETENTION_SECONDS.
    #[arg(
        long = "sql-scales-stage-cache-ttl-seconds",
        env = "SQL_SCALES_STAGE_CACHE_TTL_SECONDS",
        default_value_t = 3600
    )]
    pub sql_scales_stage_cache_ttl_seconds: u64,
    /// Intermediate outputs a staged query left behind (its owner stopped
    /// before removing them) are removed once this old. Must exceed
    /// SQL_MAX_TIMEOUT_MS.
    #[arg(
        long = "sql-scales-retention-seconds",
        env = "SQL_SCALES_RETENTION_SECONDS",
        default_value_t = 86_400
    )]
    pub sql_scales_retention_seconds: u64,
    /// Faults to inject into staged execution on this node, for fault drills
    /// and tests: `seed=<n>,<point>=<rate>,...` (see the SQL guide). Only in
    /// builds with the `sql-fault-injection` feature.
    #[cfg(feature = "sql-fault-injection")]
    #[arg(long = "sql-scales-faults", env = "SQL_SCALES_FAULTS")]
    pub sql_scales_faults: Option<String>,
    /// Whether `auto` runs queries estimated at or above the streaming
    /// threshold in staged (`scales`) mode; otherwise they stream.
    #[arg(
        long = "sql-auto-scales",
        env = "SQL_AUTO_SCALES",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    pub sql_auto_scales: bool,
    /// Which end of an uncertain estimate `auto` routes on: expected, low
    /// or high.
    #[arg(
        long = "sql-routing-uncertainty",
        env = "SQL_ROUTING_UNCERTAINTY",
        default_value = "expected"
    )]
    pub sql_routing_uncertainty: String,
    /// Stage task caps a streaming query's topology is chosen among for the
    /// task slots and memory of the ready members, one task per ready
    /// member included; 1 plans every streaming query with one task per
    /// ready member at most.
    #[arg(
        long = "sql-routing-topology-candidates",
        env = "SQL_ROUTING_TOPOLOGY_CANDIDATES",
        default_value_t = 3
    )]
    pub sql_routing_topology_candidates: usize,
    /// Plans of a streaming query's hash joins its build strategy is chosen
    /// among, for its topology and the members' memory, the routed one
    /// included; 1 plans every streaming query's joins as routed.
    #[arg(
        long = "sql-routing-build-candidates",
        env = "SQL_ROUTING_BUILD_CANDIDATES",
        default_value_t = 3
    )]
    pub sql_routing_build_candidates: usize,
    /// The largest build side, in estimated bytes, another plan of a
    /// streaming query's hash joins may collect into one hash table in every
    /// task that reads it (default 256 MiB).
    #[arg(
        long = "sql-routing-build-collect-max-bytes",
        env = "SQL_ROUTING_BUILD_COLLECT_MAX_BYTES",
        default_value_t = 256 * 1024 * 1024
    )]
    pub sql_routing_build_collect_max_bytes: u64,
    /// Orders a streaming query's trees of three to eight inner joins are
    /// chosen among, for its topology, the routed one included; 1 (the
    /// default) joins every streaming query's inputs in the order DataFusion
    /// plans them.
    #[arg(
        long = "sql-routing-order-candidates",
        env = "SQL_ROUTING_ORDER_CANDIDATES",
        default_value_t = 1
    )]
    pub sql_routing_order_candidates: usize,
    /// Whether distributed candidates are priced on the CPUs the ready
    /// members report they share, and `auto` runs a query on one node when
    /// a distributed mode is estimated slower there; otherwise every member
    /// is priced as a reference node of its own.
    #[arg(
        long = "sql-routing-shared-cpus",
        env = "SQL_ROUTING_SHARED_CPUS",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub sql_routing_shared_cpus: bool,
    /// Whether a streaming query's tasks on members that share CPUs plan
    /// with the partitions the CPUs granted to each allow (a stage's CPUs
    /// over its tasks, rounded down to a power of two, at least two), when
    /// that is fewer than `SQL_TARGET_PARTITIONS`.
    #[arg(
        long = "sql-routing-granted-partitions",
        env = "SQL_ROUTING_GRANTED_PARTITIONS",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    pub sql_routing_granted_partitions: bool,
    /// A JSON file with the reference node routing estimates are expressed
    /// on (throughputs, overheads, operator weights); fields it leaves out
    /// keep their defaults.
    #[arg(long = "sql-cost-profile", env = "SQL_COST_PROFILE")]
    pub sql_cost_profile: Option<std::path::PathBuf>,
    /// Stored Lance bytes per second one reference node scans, for routing
    /// estimates (default 1 GiB/s; overrides SQL_COST_PROFILE).
    #[arg(
        long = "sql-reference-scan-bytes-per-second",
        env = "SQL_REFERENCE_SCAN_BYTES_PER_SECOND"
    )]
    pub sql_reference_scan_bytes_per_second: Option<f64>,
    /// Rows per second one reference node probes a hash join with, the unit
    /// of operator work in routing estimates (default 100 M/s; overrides
    /// SQL_COST_PROFILE).
    #[arg(
        long = "sql-reference-rows-per-second",
        env = "SQL_REFERENCE_ROWS_PER_SECOND"
    )]
    pub sql_reference_rows_per_second: Option<f64>,
}

/// The store registries as the SQL engine's table directory.
#[derive(Clone)]
pub struct RegistryDirectory {
    registries: BTreeMap<String, Arc<dyn StoreRegistry>>,
}

impl std::fmt::Debug for RegistryDirectory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegistryDirectory")
            .field("kinds", &self.registries.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl RegistryDirectory {
    pub fn new(registries: impl IntoIterator<Item = (String, Arc<dyn StoreRegistry>)>) -> Self {
        Self {
            registries: registries.into_iter().collect(),
        }
    }

    /// The server's rollout, generic and datagen registries.
    pub fn from_state(state: &AppState) -> Self {
        Self::new([
            ("rollout".to_string(), Arc::clone(&state.rollout_registry)),
            ("generic".to_string(), Arc::clone(&state.generic_registry)),
            ("datagen".to_string(), Arc::clone(&state.datagen_registry)),
        ])
    }

    fn registry(&self, kind: &str) -> DirectoryResult<&Arc<dyn StoreRegistry>> {
        self.registries.get(kind).ok_or_else(|| {
            QueryError::new(
                ErrorCode::InvalidSql,
                format!("unknown store kind {kind:?}"),
            )
            .into_datafusion()
        })
    }
}

fn unavailable<T>(kind: &str, error: impl std::fmt::Display) -> DirectoryResult<T> {
    Err(QueryError::new(
        ErrorCode::CatalogUnavailable,
        format!("the {kind} store registry cannot be read: {error}"),
    )
    .into_datafusion())
}

#[async_trait]
impl TableDirectory for RegistryDirectory {
    fn kinds(&self) -> Vec<String> {
        self.registries.keys().cloned().collect()
    }

    async fn list(&self, kind: &str) -> DirectoryResult<Vec<DirectoryEntry>> {
        let entries = match self.registry(kind)?.list().await {
            Ok(entries) => entries,
            Err(error) => return unavailable(kind, error),
        };
        Ok(entries
            .into_iter()
            .map(|entry| DirectoryEntry {
                name: entry.name,
                uri: entry.uri,
            })
            .collect())
    }

    async fn get(&self, kind: &str, name: &str) -> DirectoryResult<Option<DirectoryEntry>> {
        let entry = match self.registry(kind)?.get(name).await {
            Ok(entry) => entry,
            Err(error) => return unavailable(kind, error),
        };
        Ok(entry.map(|entry| DirectoryEntry {
            name: entry.name,
            uri: entry.uri,
        }))
    }
}

/// Start the SQL service if it is enabled. `instance_id` is the server's
/// resolved instance id, the default node id.
pub fn start(
    args: &SqlArgs,
    state: &AppState,
    instance_id: Option<String>,
    registry: Option<Arc<dyn WorkerRegistry>>,
) -> Result<Option<QueryService>, String> {
    if !args.sql_enabled {
        return Ok(None);
    }
    if args.sql_pool_registry.is_some() != registry.is_some() {
        return Err("SQL_POOL_REGISTRY requires its connected worker registry adapter".into());
    }
    let node_id = args
        .sql_node_id
        .clone()
        .or(instance_id)
        .unwrap_or_else(|| "local".to_string());
    validate_node_id(&node_id).map_err(|error| format!("SQL_NODE_ID: {}", error.message))?;
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = if args.sql_threads == 0 {
        cpus
    } else {
        args.sql_threads
    };
    let spill_compression =
        lance_context_query::engine::spill_compression(&args.sql_spill_compression)
            .map_err(|error| format!("SQL_SPILL_COMPRESSION: {}", error.message))?;
    let engine_config = EngineConfig {
        catalog: args.sql_catalog.clone(),
        default_schema: args.sql_default_schema.clone(),
        time_zone: args.sql_time_zone.clone(),
        target_partitions: if args.sql_target_partitions == 0 {
            threads
        } else {
            args.sql_target_partitions
        },
        batch_size: args.sql_batch_size,
        max_tables_per_query: args.sql_max_tables_per_query,
        cost_based_joins: args.sql_cost_based_joins,
        join_collect_max_bytes: args.sql_join_collect_max_bytes,
        join_collect_max_rows: args.sql_join_collect_max_rows,
        runtime_filters: args.sql_runtime_filters,
        spill_compression,
        query_memory_limit: (args.sql_query_memory_limit_bytes > 0)
            .then_some(args.sql_query_memory_limit_bytes),
        scan: ScanConfig {
            sample: SampleConfig {
                rows_per_fragment: args.sql_filter_sample_rows,
                fragments: args.sql_filter_sample_fragments,
                min_table_rows: args.sql_filter_sample_min_table_rows,
                timeout: Duration::from_millis(args.sql_filter_sample_timeout_ms),
            },
            ..Default::default()
        },
        ..Default::default()
    };
    let resources = ResourceConfig {
        memory_limit: if args.sql_memory_limit_bytes == 0 {
            default_memory_limit()
        } else {
            args.sql_memory_limit_bytes
        },
        spill_dirs: args.sql_spill_dir.iter().map(Into::into).collect(),
        spill_limit: args.sql_spill_limit_bytes,
    };
    let spill = SpillDirectories::for_config(&resources)
        .map_err(|error| error.message)?
        .map(Arc::new);
    let runtime_env =
        runtime_env_with_spill(&resources, spill.as_deref()).map_err(|error| error.message)?;
    let directory = RegistryDirectory::from_state(state);
    if !directory.kinds().contains(&engine_config.default_schema) {
        return Err(format!(
            "SQL_DEFAULT_SCHEMA {:?} is not a store kind; use one of {:?}",
            engine_config.default_schema,
            directory.kinds()
        ));
    }
    let native_memory_limit = if args.sql_native_memory_limit_bytes == 0 {
        default_native_memory_limit()
    } else {
        args.sql_native_memory_limit_bytes
    };
    let opener = LanceDatasetOpener::new(DatasetOpenerConfig {
        native_memory_limit,
        index_cache_bytes: args.sql_index_cache_bytes,
        metadata_cache_bytes: args.sql_metadata_cache_bytes,
        scan_io_buffer_bytes: (args.sql_scan_io_buffer_bytes > 0)
            .then_some(args.sql_scan_io_buffer_bytes),
        scan_partitions: engine_config.target_partitions,
        ..Default::default()
    });
    let scan_io_buffer_bytes = opener.scan_io_buffer_bytes();
    let engine = QueryEngine::new(
        engine_config,
        Arc::new(directory),
        Arc::new(opener),
        runtime_env,
    )
    .with_spill_directories(spill.clone());
    let mut config = ServiceConfig::new(node_id.clone());
    if args.sql_max_running_queries > 0 {
        config.max_running_queries = args.sql_max_running_queries;
    }
    config.max_queued_queries = args.sql_max_queued_queries;
    config.interactive_slots = args
        .sql_interactive_slots
        .unwrap_or_else(|| ServiceConfig::default_interactive_slots(config.max_running_queries));
    config.interactive_max_estimated_seconds = args.sql_interactive_max_estimated_seconds;
    config.memory_admission = args.sql_memory_admission;
    config.max_open_queries = args.sql_max_open_queries;
    config.default_timeout = Duration::from_millis(args.sql_default_timeout_ms);
    config.max_timeout = Duration::from_millis(args.sql_max_timeout_ms);
    config.result_idle_timeout = Duration::from_millis(args.sql_result_idle_timeout_ms);
    config.json_max_rows = args.sql_json_max_rows;
    config.json_max_bytes = args.sql_json_max_bytes;
    let sampling = args.sql_history_sample_interval_ms > 0;
    if args.sql_history_sample_bytes.is_some() && !sampling {
        return Err(
            "SQL_HISTORY_SAMPLE_BYTES needs SQL_HISTORY_SAMPLE_INTERVAL_MS: it bounds the \
             samples taken at that interval"
                .into(),
        );
    }
    if sampling && args.sql_history_dir.is_none() {
        return Err(
            "SQL_HISTORY_SAMPLE_INTERVAL_MS needs SQL_HISTORY_DIR: samples are kept in query \
             history"
                .into(),
        );
    }
    if sampling && args.sql_history_record_bytes < 2 * MIN_SAMPLE_BYTES {
        return Err(format!(
            "SQL_HISTORY_SAMPLE_INTERVAL_MS needs SQL_HISTORY_RECORD_BYTES of at least {}: \
             samples take at most half a history record, and at least {MIN_SAMPLE_BYTES} bytes",
            2 * MIN_SAMPLE_BYTES
        ));
    }
    config.history = args.sql_history_dir.as_ref().map(|directory| {
        let mut history = HistoryConfig::new(directory);
        history.retention = Duration::from_secs(args.sql_history_retention_seconds);
        history.max_records = args.sql_history_max_records;
        history.max_bytes = args.sql_history_max_bytes;
        history.max_record_bytes = args.sql_history_record_bytes;
        history.capture_plan_details = args.sql_history_plan_details;
        if sampling {
            let mut samples =
                SeriesConfig::new(Duration::from_millis(args.sql_history_sample_interval_ms));
            samples.max_bytes = args
                .sql_history_sample_bytes
                .unwrap_or_else(|| samples.max_bytes.min(history.max_record_bytes / 2));
            history.samples = Some(samples);
        }
        history
    });
    config.result_spool = result_spool_config(args);
    config.race = race_config(args)?;
    config.routing.single_max_estimated_seconds = args.sql_single_max_estimated_seconds;
    config.routing.streaming_max_estimated_seconds = args.sql_streaming_max_estimated_seconds;
    config.routing.auto_scales = args.sql_auto_scales;
    config.routing.uncertainty = args
        .sql_routing_uncertainty
        .parse()
        .map_err(|error| format!("SQL_ROUTING_UNCERTAINTY: {error}"))?;
    config.routing.topology_candidates = args.sql_routing_topology_candidates;
    config.routing.build_candidates = args.sql_routing_build_candidates;
    config.routing.build_collect_max_bytes = args.sql_routing_build_collect_max_bytes;
    config.routing.order_candidates = args.sql_routing_order_candidates;
    config.routing.shared_cpus = args.sql_routing_shared_cpus;
    config.routing.granted_partitions = args.sql_routing_granted_partitions;
    if let Some(path) = &args.sql_cost_profile {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("cannot read SQL_COST_PROFILE {}: {error}", path.display()))?;
        config.routing.reference = serde_json::from_str(&text)
            .map_err(|error| format!("invalid SQL_COST_PROFILE {}: {error}", path.display()))?;
    }
    let reference = &mut config.routing.reference;
    if let Some(bytes) = args.sql_reference_scan_bytes_per_second {
        reference.scan_bytes_per_second = bytes;
    }
    if let Some(rows) = args.sql_reference_rows_per_second {
        reference.operator_rows_per_second = rows;
    }
    if args.sql_reference_scan_bytes_per_second.is_some()
        || args.sql_reference_rows_per_second.is_some()
    {
        reference.description = format!(
            "{}; throughputs configured by SQL_REFERENCE_SCAN_BYTES_PER_SECOND and \
             SQL_REFERENCE_ROWS_PER_SECOND",
            reference.description
        );
    }
    config.validate().map_err(|error| error.message)?;
    let setup = pool_setup(args, &node_id, registry)?;
    let members = setup.as_ref().map_or(0, |setup| setup.pool.size());
    let runtime = QueryRuntime::dedicated("lance-query", threads)
        .map_err(|error| format!("cannot start the query runtime: {error}"))?;
    let service = match setup {
        Some(setup) => QueryService::with_pool(engine, runtime, config, setup),
        None => QueryService::new(engine, runtime, config),
    }
    .map_err(|error| error.message)?;
    // Removing a stopped server's spill files can take a while: never hold
    // up startup for it.
    if let Some(spill) = &spill {
        spill
            .sweep_in_background(SPILL_SWEEP_INTERVAL)
            .map_err(|error| format!("cannot start the spill directory sweep: {error}"))?;
    }
    tracing::info!(
        node_id = service.node_id(),
        instance = service.instance_id(),
        threads,
        memory_limit = resources.memory_limit,
        native_memory_limit,
        scan_io_buffer_bytes = ?scan_io_buffer_bytes,
        spill_dirs = ?spill.as_ref().map(|spill| spill.paths()),
        pool_members = members,
        "SQL query service enabled"
    );
    Ok(Some(service))
}

/// The result spool settings, when `SQL_RESULT_SPOOL_DIR` is set.
fn result_spool_config(args: &SqlArgs) -> Option<ResultSpoolConfig> {
    args.sql_result_spool_dir.as_ref().map(|directory| {
        let mut spool = ResultSpoolConfig::new(directory, args.sql_result_spool_bytes);
        if args.sql_result_spool_query_bytes > 0 {
            spool.max_query_bytes = args.sql_result_spool_query_bytes;
        }
        spool.ttl = Duration::from_secs(args.sql_result_spool_ttl_seconds);
        spool.max_results = args.sql_result_spool_max_results;
        spool
    })
}

/// The racing settings.
fn race_config(args: &SqlArgs) -> Result<RaceConfig, String> {
    Ok(RaceConfig {
        mode: args
            .sql_race
            .parse()
            .map_err(|error: QueryError| format!("SQL_RACE: {}", error.message))?,
        delay: Duration::from_millis(args.sql_race_delay_ms),
        buffer_bytes: args.sql_race_buffer_bytes,
    })
}

/// The query pool settings, when `SQL_POOL` is set; binds the worker
/// endpoint's listener so a taken address fails startup.
fn pool_setup(
    args: &SqlArgs,
    node_id: &str,
    registry: Option<Arc<dyn WorkerRegistry>>,
) -> Result<Option<PoolSetup>, String> {
    let spec = args.sql_pool.as_deref().map(str::trim).unwrap_or_default();
    if spec.is_empty() {
        if args.sql_pool_registry.is_some()
            || registry.is_some()
            || args.sql_pool_secret.is_some()
            || args.sql_worker_listen.is_some()
            || args.sql_scales_storage.is_some()
        {
            return Err(
                "SQL_POOL_SECRET, SQL_WORKER_LISTEN and SQL_SCALES_STORAGE need SQL_POOL"
                    .to_string(),
            );
        }
        return Ok(None);
    }
    let members = spec
        .split(';')
        .filter(|member| !member.trim().is_empty())
        .map(PoolMember::parse)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("SQL_POOL: {}", error.message))?;
    let mut config = PoolConfig::new(members);
    config.registration = registry.map(|registry| {
        let mut config = RegistrationConfig::new(registry);
        config.max_members = args.sql_pool_max_members;
        config
    });
    config.secret = args
        .sql_pool_secret
        .clone()
        .map(PoolSecret::new)
        .transpose()
        .map_err(|error| format!("SQL_POOL_SECRET: {}", error.message))?;
    let pool = NodePool::new(node_id, PROTOCOL_VERSION, config)
        .map_err(|error| format!("SQL_POOL: {}", error.message))?;
    let compression = args
        .sql_exchange_compression
        .parse::<Compression>()
        .map_err(|error| format!("SQL_EXCHANGE_COMPRESSION: {}", error.message))?;
    let mut streaming = StreamingConfig {
        max_tasks_per_stage: args.sql_stage_max_tasks,
        compression,
        connection_buffer_bytes: args.sql_exchange_buffer_bytes,
        broadcast_joins: args.sql_broadcast_joins,
        partial_reduce: args.sql_partial_reduce,
        shuffle_batch_size: args.sql_shuffle_batch_size,
        ..Default::default()
    };
    streaming.scan.bytes_per_task = args.sql_scan_bytes_per_task;
    streaming.scan.cpu_rows_per_task = args.sql_scan_cpu_rows_per_task;
    let cpus = match args.sql_worker_cpus.trim() {
        // Queries run on at most SQL_THREADS threads, or one per CPU.
        "auto" => CpuShare::detect(match args.sql_threads {
            0 => usize::MAX,
            threads => threads,
        }),
        "off" => None,
        other => {
            return Err(format!(
                "SQL_WORKER_CPUS: expected auto or off, not {other:?}"
            ))
        }
    };
    let worker = WorkerConfig {
        max_tasks: args.sql_worker_max_tasks,
        max_queued_requests: args.sql_worker_max_queued,
        max_queue_wait: Duration::from_millis(args.sql_worker_queue_wait_ms),
        cpus,
        ..Default::default()
    };
    let scales = match args.sql_scales_storage.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(uri) => {
            let mut scales = ScalesConfig::new(uri);
            scales.compression = args
                .sql_scales_compression
                .parse::<ObjectCompression>()
                .map_err(|error| format!("SQL_SCALES_COMPRESSION: {}", error.message))?;
            scales.task_attempts = args.sql_scales_task_attempts;
            scales.max_running_tasks = args.sql_scales_max_running_tasks;
            scales.adaptive.coalesce_target_bytes = args.sql_scales_coalesce_target_bytes;
            scales.adaptive.swap_join_inputs = args.sql_scales_adaptive_joins;
            scales.adaptive.skip_empty_stages = args.sql_scales_skip_empty_stages;
            scales.adaptive.skew_threshold_bytes = args.sql_scales_skew_threshold_bytes;
            scales.adaptive.skew_factor = args.sql_scales_skew_factor;
            scales.reuse_exchanges = args.sql_scales_reuse_exchanges;
            scales.range_window_tasks = args.sql_scales_range_window_tasks;
            scales.stage_cache = StageCacheConfig {
                max_bytes: args.sql_scales_stage_cache_bytes,
                max_entry_bytes: match args.sql_scales_stage_cache_entry_bytes {
                    0 => args.sql_scales_stage_cache_bytes / 4,
                    bytes => bytes,
                },
                ttl: Duration::from_secs(args.sql_scales_stage_cache_ttl_seconds),
            };
            scales.shuffle.max_task_output_bytes = args.sql_scales_task_output_limit_bytes;
            scales.max_query_output_bytes = args.sql_scales_query_output_limit_bytes;
            scales.shuffle.max_fetches = args.sql_scales_max_fetches;
            scales.shuffle.group_bytes = args.sql_scales_group_bytes;
            scales.retention = Duration::from_secs(args.sql_scales_retention_seconds);
            #[cfg(feature = "sql-fault-injection")]
            if let Some(spec) = &args.sql_scales_faults {
                let faults = lance_context_query::scales::SeededFaults::parse(spec)
                    .map_err(|error| format!("SQL_SCALES_FAULTS: {}", error.message))?;
                tracing::warn!(
                    spec = %spec,
                    "staged SQL execution injects faults (SQL_SCALES_FAULTS); never in production"
                );
                scales.faults = Some(std::sync::Arc::new(faults));
            }
            scales
                .validate()
                .map_err(|error| format!("SQL_SCALES_*: {}", error.message))?;
            Some(scales)
        }
    };
    let listen = match args.sql_worker_listen {
        Some(listen) => listen,
        None => {
            let url = &pool.self_member().worker_url;
            let port = url
                .port_or_known_default()
                .ok_or_else(|| format!("SQL_POOL: the worker URL {url} has no port"))?;
            SocketAddr::from(([0, 0, 0, 0], port))
        }
    };
    let listener = std::net::TcpListener::bind(listen)
        .map_err(|error| format!("cannot listen for query pool workers on {listen}: {error}"))?;
    if pool.config().secret.is_none() {
        tracing::warn!(
            %listen,
            "SQL_POOL_SECRET is not set: the query worker endpoint accepts tasks from \
             every client that can reach it"
        );
    }
    tracing::info!(
        %listen,
        members = pool.size(),
        version = PROTOCOL_VERSION,
        "query pool worker endpoint configured"
    );
    Ok(Some(PoolSetup {
        pool,
        worker,
        streaming,
        scales,
        listener,
    }))
}

/// Add the SQL routes to `router` when the service is enabled.
pub fn mount(router: Router, service: Option<&QueryService>) -> Router {
    match service {
        Some(service) => router.merge(lance_context_query::http::router(service.clone())),
        None => router,
    }
}

#[cfg(test)]
mod tests {
    fn start(
        args: &super::SqlArgs,
        state: &crate::state::AppState,
        instance_id: Option<String>,
    ) -> Result<Option<lance_context_query::service::QueryService>, String> {
        super::start(args, state, instance_id, None)
    }

    use std::sync::Arc;

    use axum::body::Body;
    use axum::extract::{Path, State};
    use axum::http::{Request, StatusCode};
    use axum::Json;
    use clap::Parser;
    use lance_context_api::{
        AddRowsRequest, ColumnSpec, ColumnType, CreateGenericStoreRequest, SchemaSpec, ID_COLUMN,
    };
    use serde_json::{json, Value};
    use tempfile::TempDir;
    use tower::ServiceExt;

    use lance_context_query::service::RaceMode;

    use super::*;
    use crate::routes;

    fn args(extra: &[&str]) -> SqlArgs {
        let mut argv = vec!["lance-context-server", "--data-dir", "/tmp/unused"];
        argv.extend_from_slice(extra);
        crate::config::ServerConfig::try_parse_from(argv)
            .unwrap()
            .sql
    }

    async fn test_state() -> (Arc<AppState>, TempDir) {
        let dir = TempDir::new().unwrap();
        let state = Arc::new(AppState::new_for_test(dir.path().to_path_buf()).await);
        (state, dir)
    }

    #[test]
    fn scan_work_targets_reach_the_shared_distributed_backend_configuration() {
        let defaults = args(&[]);
        assert_eq!(defaults.sql_scan_cpu_rows_per_task, 0);
        assert!(pool_setup(&defaults, "standalone", None).unwrap().is_none());
        let configured = args(&[
            "--sql-pool",
            "a=http://127.0.0.1:19000,http://127.0.0.1:19001",
            "--sql-worker-listen",
            "127.0.0.1:0",
            "--sql-scan-bytes-per-task",
            "1048576",
            "--sql-scan-cpu-rows-per-task",
            "4096",
        ]);
        let setup = pool_setup(&configured, "a", None).unwrap().unwrap();
        assert_eq!(setup.streaming.scan.bytes_per_task, 1_048_576);
        assert_eq!(setup.streaming.scan.cpu_rows_per_task, 4_096);
    }

    #[test]
    fn exchange_and_planner_options_reach_distributed_execution() {
        let streaming = |extra: &[&str]| {
            let mut argv = vec![
                "--sql-pool",
                "a=http://127.0.0.1:19000,http://127.0.0.1:19001",
                "--sql-worker-listen",
                "127.0.0.1:0",
            ];
            argv.extend_from_slice(extra);
            let setup = pool_setup(&args(&argv), "a", None).unwrap().unwrap();
            let streaming = setup.streaming;
            (
                streaming.connection_buffer_bytes,
                streaming.broadcast_joins,
                streaming.partial_reduce,
                streaming.shuffle_batch_size,
                streaming.compression,
            )
        };
        assert_eq!(streaming(&[]), (64 << 20, true, false, 0, Compression::Lz4));
        assert_eq!(
            streaming(&[
                "--sql-exchange-buffer-bytes",
                "1048576",
                "--sql-broadcast-joins",
                "false",
                "--sql-partial-reduce",
                "true",
                "--sql-shuffle-batch-size",
                "32768",
                "--sql-exchange-compression",
                "zstd",
            ]),
            (1 << 20, false, true, 32_768, Compression::Zstd)
        );
        assert_eq!(
            streaming(&["--sql-exchange-compression", "none"]).4,
            Compression::None
        );
    }

    #[test]
    fn stage_cache_settings_reach_staged_execution() {
        let cache = |extra: &[&str]| {
            let mut argv = vec![
                "--sql-pool",
                "a=http://127.0.0.1:19000,http://127.0.0.1:19001",
                "--sql-worker-listen",
                "127.0.0.1:0",
                "--sql-scales-storage",
                "/tmp/intermediate",
            ];
            argv.extend_from_slice(extra);
            let setup = pool_setup(&args(&argv), "a", None).unwrap().unwrap();
            let cache = setup.scales.unwrap().stage_cache;
            (cache.max_bytes, cache.max_entry_bytes, cache.ttl)
        };
        let hour = Duration::from_secs(3600);
        assert_eq!(cache(&[]), (0, 0, hour));
        // An entry may take a quarter of the cache unless set.
        assert_eq!(
            cache(&["--sql-scales-stage-cache-bytes", "1048576"]),
            (1_048_576, 262_144, hour)
        );
        assert_eq!(
            cache(&[
                "--sql-scales-stage-cache-bytes",
                "1048576",
                "--sql-scales-stage-cache-entry-bytes",
                "4096",
                "--sql-scales-stage-cache-ttl-seconds",
                "60",
            ]),
            (1_048_576, 4_096, Duration::from_secs(60))
        );
    }

    #[test]
    fn result_spool_settings_reach_the_service() {
        assert_eq!(result_spool_config(&args(&[])), None);
        let limits = |spool: ResultSpoolConfig| {
            (
                spool.max_bytes,
                spool.max_query_bytes,
                spool.ttl,
                spool.max_results,
            )
        };
        let spool = result_spool_config(&args(&["--sql-result-spool-dir", "/tmp/spool"])).unwrap();
        assert_eq!(spool.dir, std::path::PathBuf::from("/tmp/spool"));
        // A result may take a quarter of the spool unless set.
        assert_eq!(
            limits(spool),
            (10 << 30, 10 << 28, Duration::from_secs(3600), 1024)
        );
        let spool = result_spool_config(&args(&[
            "--sql-result-spool-dir",
            "/tmp/spool",
            "--sql-result-spool-bytes",
            "1048576",
            "--sql-result-spool-query-bytes",
            "4096",
            "--sql-result-spool-ttl-seconds",
            "60",
            "--sql-result-spool-max-results",
            "8",
        ]))
        .unwrap();
        assert_eq!(
            limits(spool),
            (1_048_576, 4_096, Duration::from_secs(60), 8)
        );
    }

    #[test]
    fn race_settings_reach_the_service() {
        assert_eq!(race_config(&args(&[])).unwrap(), RaceConfig::default());
        let race = race_config(&args(&[
            "--sql-race",
            "uncertain",
            "--sql-race-delay-ms",
            "250",
            "--sql-race-buffer-bytes",
            "4096",
        ]))
        .unwrap();
        assert_eq!(
            (race.mode, race.delay, race.buffer_bytes),
            (RaceMode::Uncertain, Duration::from_millis(250), 4096)
        );
        let error = race_config(&args(&["--sql-race", "sometimes"])).unwrap_err();
        assert!(error.contains("SQL_RACE"), "{error}");
    }

    #[test]
    fn range_window_tasks_reach_staged_execution() {
        let setup = |extra: &[&str]| {
            let mut argv = vec![
                "--sql-pool",
                "a=http://127.0.0.1:19000,http://127.0.0.1:19001",
                "--sql-worker-listen",
                "127.0.0.1:0",
                "--sql-scales-storage",
                "/tmp/intermediate",
            ];
            argv.extend_from_slice(extra);
            pool_setup(&args(&argv), "a", None)
                .map(|setup| setup.unwrap().scales.unwrap().range_window_tasks)
        };
        assert_eq!(setup(&[]), Ok(0));
        assert_eq!(setup(&["--sql-scales-range-window-tasks", "8"]), Ok(8));
        // A stage writes at most 4096 partitions.
        assert!(setup(&["--sql-scales-range-window-tasks", "4097"])
            .unwrap_err()
            .contains("ranges"));
    }

    async fn call(
        app: &Router,
        method: &str,
        uri: &str,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut request = Request::builder().method(method).uri(uri);
        let body = match body {
            Some(body) => {
                request = request.header("content-type", "application/json");
                Body::from(body.to_string())
            }
            None => Body::empty(),
        };
        let response = app
            .clone()
            .oneshot(request.body(body).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, value)
    }

    /// Submit `sql` and return its JSON result body.
    async fn query(app: &Router, sql: &str) -> (StatusCode, Value) {
        let (status, submitted) = call(app, "POST", "/api/v1/sql", Some(json!({"sql": sql}))).await;
        if status != StatusCode::ACCEPTED {
            return (status, submitted);
        }
        call(app, "GET", submitted["results_url"].as_str().unwrap(), None).await
    }

    async fn create_store(state: &Arc<AppState>, name: &str) {
        let spec = SchemaSpec::new(vec![
            (
                ID_COLUMN.to_string(),
                ColumnSpec::required(ColumnType::String { large: false }),
            ),
            (
                "user".to_string(),
                ColumnSpec::new(ColumnType::String { large: false }),
            ),
            (
                "blob".to_string(),
                ColumnSpec::new(ColumnType::Binary { blob: true }),
            ),
        ]);
        let _ = routes::generic::create_generic_store(
            State(state.clone()),
            Json(CreateGenericStoreRequest {
                name: name.to_string(),
                schema: spec,
                storage_options: None,
                seal_on_add: true,
            }),
        )
        .await
        .unwrap();
        let rows = (1..=3)
            .map(|i| {
                json!({"id": format!("r{i}"), "user": format!("u{i}"), "blob": [i, i]})
                    .as_object()
                    .unwrap()
                    .clone()
            })
            .collect();
        let _ = routes::generic::add_rows(
            State(state.clone()),
            Path(name.to_string()),
            Json(AddRowsRequest { rows }),
        )
        .await
        .unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sql_is_off_by_default_and_existing_routes_are_unchanged() {
        let (state, dir) = test_state().await;
        assert!(start(&args(&[]), &state, None).unwrap().is_none());
        let unused = dir.path().join("disabled-history");
        assert!(start(
            &args(&["--sql-history-dir", unused.to_str().unwrap()]),
            &state,
            None
        )
        .unwrap()
        .is_none());
        assert!(
            !unused.exists(),
            "disabled SQL must not open a history writer"
        );
        let spill = dir.path().join("disabled-spill");
        assert!(start(
            &args(&["--sql-spill-dir", spill.to_str().unwrap()]),
            &state,
            None
        )
        .unwrap()
        .is_none());
        assert!(
            !spill.exists(),
            "disabled SQL must not create spill directories"
        );
        let app = mount(routes::router().with_state(state.clone()), None);
        let (status, _) = call(
            &app,
            "POST",
            "/api/v1/sql",
            Some(json!({"sql": "SELECT 1"})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) = call(&app, "GET", "/api/v1/health", None).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn spill_directories_are_per_process_and_swept_in_the_background() {
        let (state, dir) = test_state().await;
        let spill = dir.path().join("spill");
        std::fs::create_dir(&spill).unwrap();
        // What a stopped server left: its directory, unlocked, with a file.
        let left = spill.join("lance-sql-spill-4242-0123456789abcdef");
        std::fs::create_dir_all(left.join("datafusion-x")).unwrap();
        std::fs::write(left.join("datafusion-x/.tmpA"), b"left").unwrap();
        let service = start(
            &args(&[
                "--sql-enabled",
                "--sql-threads",
                "2",
                "--sql-spill-dir",
                spill.to_str().unwrap(),
            ]),
            &state,
            None,
        )
        .unwrap()
        .unwrap();
        let engine = service.engine();
        let own = engine
            .spill_directories()
            .expect("the server's own spill directory")
            .paths();
        assert_eq!(own.len(), 1);
        let name = own[0].file_name().unwrap().to_str().unwrap();
        assert!(own[0].starts_with(&spill));
        assert!(
            name.starts_with(&format!("lance-sql-spill-{}-", std::process::id())),
            "{name}"
        );
        let temp = engine.runtime().disk_manager.temp_dir_paths();
        assert!(
            !temp.is_empty() && temp.iter().all(|path| path.starts_with(&own[0])),
            "{temp:?}"
        );
        // The sweep at startup runs on its own thread.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while left.exists() {
            assert!(std::time::Instant::now() < deadline, "not swept: {left:?}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(own[0].exists());
        service.shutdown();
        drop(service);

        // Spilling disabled: nothing is created.
        let unused = dir.path().join("no-spill");
        let service = start(
            &args(&[
                "--sql-enabled",
                "--sql-threads",
                "2",
                "--sql-spill-limit-bytes",
                "0",
                "--sql-spill-dir",
                unused.to_str().unwrap(),
            ]),
            &state,
            None,
        )
        .unwrap()
        .unwrap();
        assert!(service.engine().spill_directories().is_none());
        assert!(!unused.exists());
        service.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn spill_compression_reaches_the_engine() {
        use lance_context_query::engine::SpillCompression;

        let (state, dir) = test_state().await;
        let spill = dir.path().join("spill");
        std::fs::create_dir(&spill).unwrap();
        let spill = spill.to_str().unwrap();
        for (setting, expected) in [
            (None, SpillCompression::Uncompressed),
            (Some("none"), SpillCompression::Uncompressed),
            (Some("lz4"), SpillCompression::Lz4Frame),
            (Some("zstd"), SpillCompression::Zstd),
        ] {
            let mut argv = vec![
                "--sql-enabled",
                "--sql-threads",
                "2",
                "--sql-spill-dir",
                spill,
            ];
            if let Some(name) = setting {
                argv.extend(["--sql-spill-compression", name]);
            }
            let service = start(&args(&argv), &state, None).unwrap().unwrap();
            assert_eq!(
                service.engine().config().spill_compression,
                expected,
                "{setting:?}"
            );
            service.shutdown();
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sql_history_settings_persist_diagnostics_through_the_server_adapter() {
        let (state, dir) = test_state().await;
        let history_dir = dir.path().join("history");
        let settings = args(&[
            "--sql-enabled",
            "--sql-threads",
            "2",
            "--sql-node-id",
            "history-server",
            "--sql-history-dir",
            history_dir.to_str().unwrap(),
            "--sql-history-max-records",
            "3",
            "--sql-history-record-bytes",
            "4096",
            "--sql-history-max-bytes",
            "65536",
        ]);
        let service = start(&settings, &state, None).unwrap().unwrap();
        let app = mount(routes::router().with_state(state.clone()), Some(&service));
        let (status, result) = query(&app, "SELECT 7 AS private_alias").await;
        assert_eq!(status, StatusCode::OK, "{result}");
        let (status, page) = call(&app, "GET", "/api/v1/sql/history", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page["records"].as_array().unwrap().len(), 1);
        let id = page["records"][0]["query_id"].as_str().unwrap();
        let (status, history) =
            call(&app, "GET", &format!("/api/v1/queries/{id}/history"), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(history["summary"]["outcome"], "succeeded");
        assert_eq!(history["summary"]["delivery"], "delivered");
        assert!(!history.to_string().contains("private_alias"));
        assert!(history_dir
            .join(format!("node-history-server/{id}.json"))
            .is_file());
        let (status, _) = call(&app, "GET", "/api/v1/health", None).await;
        assert_eq!(status, StatusCode::OK);
        // A second process identity cannot take over the same node directory.
        assert!(start(&settings, &state, None)
            .unwrap_err()
            .contains("history"));
        service.drain(Duration::from_secs(2)).await;
    }

    /// Samples need history, within their bounds; a sampling node keeps
    /// them for the queries that ask.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sql_history_samples_need_history_within_their_bounds() {
        let (state, dir) = test_state().await;
        let history_dir = dir.path().join("history");
        let history_dir = history_dir.to_str().unwrap();
        let base = [
            "--sql-enabled",
            "--sql-threads",
            "2",
            "--sql-node-id",
            "samples-server",
        ];
        let settings = |extra: &[&str]| args(&[&base[..], extra].concat());
        let refused = |extra: &[&str]| match start(&settings(extra), &state, None) {
            Ok(_) => panic!("{extra:?} started"),
            Err(error) => error,
        };
        assert!(refused(&["--sql-history-sample-interval-ms", "250"]).contains("SQL_HISTORY_DIR"));
        assert!(refused(&["--sql-history-sample-bytes", "8192"])
            .contains("SQL_HISTORY_SAMPLE_BYTES needs SQL_HISTORY_SAMPLE_INTERVAL_MS"));
        let small_records = [
            "--sql-history-dir",
            history_dir,
            "--sql-history-record-bytes",
            "6000",
            "--sql-history-sample-interval-ms",
            "250",
        ];
        assert!(refused(&small_records).contains("SQL_HISTORY_RECORD_BYTES of at least 8192"));
        for extra in [
            &["--sql-history-sample-bytes", "8192"][..],
            &["--sql-history-sample-interval-ms", "10"],
            &["--sql-history-sample-interval-ms", "60001"],
            &[
                "--sql-history-sample-interval-ms",
                "250",
                "--sql-history-sample-bytes",
                "1024",
            ],
            &[
                "--sql-history-sample-interval-ms",
                "250",
                "--sql-history-record-bytes",
                "65536",
                "--sql-history-sample-bytes",
                "65536",
            ],
        ] {
            let extra = [&["--sql-history-dir", history_dir][..], extra].concat();
            assert!(
                refused(&extra).contains("SQL_HISTORY_SAMPLE_INTERVAL_MS"),
                "{extra:?}"
            );
        }

        let service = start(
            &settings(&[
                "--sql-history-dir",
                history_dir,
                "--sql-history-sample-interval-ms",
                "250",
            ]),
            &state,
            None,
        )
        .unwrap()
        .unwrap();
        let app = mount(routes::router().with_state(state.clone()), Some(&service));
        let (status, submitted) = call(
            &app,
            "POST",
            "/api/v1/sql",
            Some(json!({"sql": "SELECT 7 AS seven", "history_samples": true})),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{submitted}");
        let (status, result) = call(
            &app,
            "GET",
            submitted["results_url"].as_str().unwrap(),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        let id = submitted["query_id"].as_str().unwrap();
        service.flush_query_history(id).await.unwrap();
        let (status, history) =
            call(&app, "GET", &format!("/api/v1/queries/{id}/history"), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(history["series"]["version"], 6, "{history}");
        assert_eq!(history["series"]["requested_interval_ms"], 250, "{history}");
        assert!(!history["series"]["samples"].as_array().unwrap().is_empty());
        service.drain(Duration::from_secs(2)).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sql_native_memory_limit_is_enforced_without_limiting_store_writes() {
        let (state, _dir) = test_state().await;
        let service = start(
            &args(&[
                "--sql-enabled",
                "--sql-threads",
                "2",
                "--sql-native-memory-limit-bytes",
                "1",
            ]),
            &state,
            Some("pod-0".to_string()),
        )
        .unwrap()
        .unwrap();
        create_store(&state, "s1").await;
        // SQL reads committed snapshots, so publish the rows from the WAL
        // through the existing maintenance path before exercising the scan.
        let _ = routes::generic::merge_generic_wal(State(state.clone()), Path("s1".to_string()))
            .await
            .unwrap();
        let app = mount(routes::router().with_state(state.clone()), Some(&service));
        let (status, body) = query(&app, "SELECT id, user FROM s1").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert_eq!(body["error"]["code"], "resources_exhausted", "{body}");
        let (status, body) = query(&app, "SELECT 1").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        service.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sql_reads_registered_stores_through_their_registries() {
        let (state, _dir) = test_state().await;
        create_store(&state, "s1").await;
        let service = start(
            &args(&["--sql-enabled", "--sql-threads", "2"]),
            &state,
            Some("pod-0".to_string()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(service.node_id(), "pod-0");
        let app = mount(routes::router().with_state(state.clone()), Some(&service));

        // Existing routes are unaffected by mounting SQL.
        let (status, _) = call(&app, "GET", "/api/v1/health", None).await;
        assert_eq!(status, StatusCode::OK);
        let (status, stores) = call(&app, "GET", "/api/v1/generic", None).await;
        assert_eq!(status, StatusCode::OK, "{stores}");

        // Discovery goes through the registries.
        let (status, tables) = query(
            &app,
            "SELECT table_schema, table_name FROM information_schema.tables \
             WHERE table_catalog = 'lance' AND table_schema <> 'information_schema' \
             ORDER BY 1, 2",
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{tables}");
        assert_eq!(tables["rows"], json!([["generic", "s1"]]));

        // Appended rows are visible once merged into the store's dataset,
        // not while they are only in its write-ahead log.
        let (status, before) = query(&app, "SELECT count(*) FROM s1").await;
        assert_eq!(status, StatusCode::OK, "{before}");
        let before_count: u64 = before["rows"][0][0].as_str().unwrap().parse().unwrap();
        let _ = routes::generic::merge_generic_wal(State(state.clone()), Path("s1".to_string()))
            .await
            .unwrap();
        let (status, after) =
            query(&app, "SELECT id, user FROM lance.generic.s1 ORDER BY id").await;
        assert_eq!(status, StatusCode::OK, "{after}");
        assert_eq!(
            after["rows"],
            json!([["r1", "u1"], ["r2", "u2"], ["r3", "u3"]])
        );
        assert_eq!(before_count, 0, "unmerged WAL rows are not visible");
        // Blob columns read as their bytes.
        let (status, star) = query(&app, "SELECT * FROM s1 ORDER BY id").await;
        assert_eq!(status, StatusCode::OK, "{star}");
        assert_eq!(star["rows"][0], json!(["r1", "u1", "AQE="]));
        assert_eq!(star["schema"]["fields"][2]["encoding"], "base64");
        let bindings = after["bindings"].as_array().unwrap();
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0]["table"], "s1");

        let (status, missing) = query(&app, "SELECT * FROM generic.nope").await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{missing}");
        assert_eq!(missing["error"]["code"], "invalid_sql");

        // Deleting a store removes it from SQL as well.
        let _ = routes::generic::delete_generic_store(State(state.clone()), Path("s1".to_string()))
            .await
            .unwrap();
        let (status, gone) = query(&app, "SELECT count(*) FROM s1").await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{gone}");
        service.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn invalid_sql_settings_fail_startup() {
        let (state, _dir) = test_state().await;
        let error = start(
            &args(&["--sql-enabled", "--sql-default-schema", "nope"]),
            &state,
            None,
        )
        .unwrap_err();
        assert!(error.contains("SQL_DEFAULT_SCHEMA"), "{error}");
        let error = start(
            &args(&["--sql-enabled", "--sql-node-id", "bad/id"]),
            &state,
            None,
        )
        .unwrap_err();
        assert!(error.contains("SQL_NODE_ID"), "{error}");
        let history_dir = tempfile::tempdir().unwrap();
        for (setting, value) in [
            ("--sql-history-max-records", "0"),
            ("--sql-history-record-bytes", "1"),
            ("--sql-history-retention-seconds", "0"),
        ] {
            let error = start(
                &args(&[
                    "--sql-enabled",
                    "--sql-history-dir",
                    history_dir.path().to_str().unwrap(),
                    setting,
                    value,
                ]),
                &state,
                None,
            )
            .unwrap_err();
            assert!(error.contains("history"), "{setting}: {error}");
        }
    }

    /// A port nothing listens on right now.
    fn free_port() -> u16 {
        std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn invalid_pool_settings_fail_startup() {
        let (state, _dir) = test_state().await;
        let one = "a=http://127.0.0.1:1,http://127.0.0.1:2";
        let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let taken = taken.local_addr().unwrap().to_string();
        let free = format!("127.0.0.1:{}", free_port());
        let cases: Vec<(Vec<&str>, &str)> = vec![
            (
                vec!["--sql-scales-storage", "/tmp/intermediate"],
                "need SQL_POOL",
            ),
            (
                vec![
                    "--sql-pool",
                    one,
                    "--sql-scales-storage",
                    "/tmp/intermediate",
                    "--sql-scales-compression",
                    "brotli",
                ],
                "SQL_SCALES_COMPRESSION",
            ),
            (
                vec![
                    "--sql-pool",
                    one,
                    "--sql-scales-storage",
                    "/tmp/intermediate",
                    "--sql-scales-task-attempts",
                    "0",
                ],
                "at least one attempt",
            ),
            (
                vec![
                    "--sql-pool",
                    one,
                    "--sql-scales-storage",
                    "/tmp/intermediate",
                    "--sql-scales-task-output-limit-bytes",
                    "15",
                ],
                "between 16 bytes and 5 TiB",
            ),
            (
                vec![
                    "--sql-pool",
                    one,
                    "--sql-scales-storage",
                    "/tmp/intermediate",
                    "--sql-scales-query-output-limit-bytes",
                    "0",
                ],
                "query output limit must be positive",
            ),
            (
                vec![
                    "--sql-pool",
                    one,
                    "--sql-scales-storage",
                    "/tmp/intermediate",
                    "--sql-scales-max-fetches",
                    "0",
                ],
                "between 1 and 1024",
            ),
            (
                vec![
                    "--sql-pool",
                    one,
                    "--sql-scales-storage",
                    "/tmp/intermediate",
                    "--sql-scales-group-bytes",
                    "1073741825",
                ],
                "grouping budget must be at most 1 GiB",
            ),
            (
                vec![
                    "--sql-pool",
                    one,
                    "--sql-worker-listen",
                    &free,
                    "--sql-scales-storage",
                    "/tmp/intermediate",
                    "--sql-scales-retention-seconds",
                    "3600",
                ],
                "must exceed the longest query deadline",
            ),
            (
                vec![
                    "--sql-pool",
                    one,
                    "--sql-scales-storage",
                    "/tmp/intermediate",
                    "--sql-scales-stage-cache-bytes",
                    "1048576",
                    "--sql-scales-stage-cache-ttl-seconds",
                    "0",
                ],
                "positive entry size and time to live",
            ),
            (
                vec![
                    "--sql-pool",
                    one,
                    "--sql-worker-listen",
                    &free,
                    "--sql-scales-storage",
                    "/tmp/intermediate",
                    "--sql-scales-stage-cache-bytes",
                    "1048576",
                    "--sql-scales-stage-cache-ttl-seconds",
                    "86400",
                ],
                "stage cache's time to live",
            ),
            (vec!["--sql-pool", "nonsense"], "SQL_POOL"),
            (
                vec!["--sql-pool", "b=http://127.0.0.1:1,http://127.0.0.1:2"],
                "not a pool member",
            ),
            (
                vec!["--sql-pool", one, "--sql-pool-secret", "short"],
                "SQL_POOL_SECRET",
            ),
            (
                vec!["--sql-pool-secret", "0123456789abcdef"],
                "need SQL_POOL",
            ),
            (
                vec!["--sql-pool", one, "--sql-exchange-compression", "brotli"],
                "SQL_EXCHANGE_COMPRESSION",
            ),
            (
                vec!["--sql-spill-compression", "brotli"],
                "SQL_SPILL_COMPRESSION",
            ),
            (
                vec!["--sql-pool", one, "--sql-worker-listen", &taken],
                "cannot listen",
            ),
            (
                vec!["--sql-single-max-estimated-seconds=7200"],
                "routing thresholds",
            ),
            (
                vec!["--sql-reference-rows-per-second=0"],
                "operator_rows_per_second must be positive",
            ),
            (
                vec!["--sql-routing-uncertainty", "median"],
                "SQL_ROUTING_UNCERTAINTY",
            ),
            (
                vec!["--sql-routing-topology-candidates=0"],
                "at least one candidate",
            ),
            (
                vec!["--sql-cost-profile", "/nonexistent/profile.json"],
                "cannot read SQL_COST_PROFILE",
            ),
        ];
        for (extra, expected) in cases {
            let mut argv = vec!["--sql-enabled", "--sql-node-id", "a"];
            argv.extend(extra.iter().copied());
            let error = start(&args(&argv), &state, None).unwrap_err();
            assert!(error.contains(expected), "{extra:?}: {error}");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_pool_member_serves_its_worker_endpoint_and_streams_queries() {
        let (state, _dir) = test_state().await;
        create_store(&state, "s1").await;
        let _ = routes::generic::merge_generic_wal(State(state.clone()), Path("s1".to_string()))
            .await
            .unwrap();
        let port = free_port();
        let pool = format!("pod-0=http://127.0.0.1:1,http://127.0.0.1:{port}");
        let listen = format!("127.0.0.1:{port}");
        let intermediate = tempfile::tempdir().unwrap();
        let service = start(
            &args(&[
                "--sql-enabled",
                "--sql-threads",
                "2",
                "--sql-pool",
                &pool,
                "--sql-worker-listen",
                &listen,
                "--sql-pool-secret",
                "0123456789abcdef",
                "--sql-scales-storage",
                intermediate.path().to_str().unwrap(),
            ]),
            &state,
            Some("pod-0".to_string()),
        )
        .unwrap()
        .unwrap();
        let app = mount(routes::router().with_state(state.clone()), Some(&service));
        // The node probes its own worker endpoint, with the secret.
        let started = std::time::Instant::now();
        loop {
            let (status, body) = call(&app, "GET", "/api/v1/sql/pool", None).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            if body["members"][0]["state"] == "ready" {
                assert_eq!(body["node_id"], "pod-0");
                assert_eq!(body["members"][0]["this_node"], true);
                break;
            }
            assert!(
                started.elapsed() < std::time::Duration::from_secs(20),
                "{body}"
            );
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        let (status, submitted) = call(
            &app,
            "POST",
            "/api/v1/sql",
            Some(json!({"sql": "SELECT id FROM s1 ORDER BY id", "execution": "streaming"})),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{submitted}");
        assert_eq!(submitted["execution"]["mode"], "streaming", "{submitted}");
        let (status, result) = call(
            &app,
            "GET",
            submitted["results_url"].as_str().unwrap(),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["rows"], json!([["r1"], ["r2"], ["r3"]]));
        // Staged execution is available too.
        let (status, submitted) = call(
            &app,
            "POST",
            "/api/v1/sql",
            Some(json!({"sql": "SELECT id FROM s1 ORDER BY id", "execution": "scales"})),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{submitted}");
        assert_eq!(submitted["execution"]["mode"], "scales", "{submitted}");
        let (status, result) = call(
            &app,
            "GET",
            submitted["results_url"].as_str().unwrap(),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{result}");
        assert_eq!(result["rows"], json!([["r1"], ["r2"], ["r3"]]));
        // One ready member: auto runs locally.
        let (status, submitted) = call(
            &app,
            "POST",
            "/api/v1/sql",
            Some(json!({"sql": "SELECT 1"})),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{submitted}");
        assert_eq!(submitted["execution"]["mode"], "single", "{submitted}");
        service.shutdown();
    }
}
