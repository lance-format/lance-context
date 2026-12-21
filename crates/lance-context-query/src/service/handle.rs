//! Transient per-query state held by the query's owner.
//!
//! A handle tracks one query from submission until its results have been
//! delivered or discarded. Execution and result delivery are separate: the
//! producer task runs the plan and pushes batches into a bounded channel, and
//! one results request at a time reads them. Results are delivered at most
//! once; a bounded (JSON) read that does not finish keeps the batches it
//! received, so a later request can still read the complete result, but a
//! streaming read consumes them. A replayable query writes its batches to the
//! node's result spool instead, where any number of requests read them, from
//! any row, until they expire.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion::execution::memory_pool::MemoryPool;
use tokio::sync::{mpsc, OwnedMutexGuard, OwnedSemaphorePermit};
use tokio_util::sync::CancellationToken;

use super::id::QueryId;
use super::race::RaceInfo;
use super::routing::{Backend, DistributionInfo, RoutingDecision};
use super::spool::{ReplayInfo, Spool, SpoolReader};
use super::topology::AdmittedTopology;
use crate::catalog::TableBinding;
use crate::distributed::Compression;
use crate::engine::WorkEstimate;
use crate::error::{ErrorCode, QueryError};
use crate::history::{EventKind, Recorder};
use crate::resources::QueryMemoryPool;
use crate::result::SchemaInfo;
use crate::sql::StatementKind;

/// The result format a client prefers.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ResultFormat {
    /// One bounded JSON document.
    #[default]
    Json,
    /// Newline-delimited JSON records ending with `complete` or `error`.
    Ndjson,
}

/// Where a query is in its lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryState {
    /// Waiting for owner admission and complete streaming pipeline capacity.
    Queued,
    /// Executing.
    Running,
    /// Execution finished successfully; see `results` for delivery.
    Succeeded,
    /// Execution or delivery failed; see `error`.
    Failed,
    /// Cancelled by a client, a disconnect or node shutdown; see `error`.
    Cancelled,
    /// Reclaimed because its results were not fetched in time.
    Expired,
}

impl QueryState {
    /// No further execution will happen.
    pub fn is_terminal(self) -> bool {
        !matches!(self, Self::Queued | Self::Running)
    }
}

/// What happened to a query's results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliveryState {
    /// Not yet read; a results request may read them.
    Pending,
    /// A bounded (JSON) results request is reading them.
    Reading,
    /// A streaming (NDJSON) results request took them.
    Streaming,
    /// Every row and the final state were delivered.
    Delivered,
    /// The results were dropped: the query failed, was cancelled or expired,
    /// or its replayable result expired or was deleted.
    Discarded,
    /// A replayable query's results are committed to the node's result
    /// spool, where requests read them until `replay.expires_at`.
    Spooled,
}

/// Timings and counters of one query. Durations are milliseconds.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct QueryStats {
    /// Parsing, binding and planning. A racing query's alternative is
    /// planned while its primary runs, which this does not include; the
    /// race's event of its start says how long that took.
    pub planning_ms: f64,
    /// Waiting for owner admission and complete streaming pipeline capacity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queued_ms: Option<f64>,
    /// From the start of execution to the first non-empty batch.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_batch_ms: Option<f64>,
    /// From the start to the end of execution.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_ms: Option<f64>,
    /// Rows, batches and in-memory Arrow bytes the plan produced.
    pub rows: u64,
    pub batches: u64,
    pub bytes: u64,
    /// Rows handed to a results request.
    pub rows_delivered: u64,
    /// Distributed tasks the query ran, on any pool member.
    pub execution_tasks: u64,
    /// Those of them that ran on members other than the query's owner.
    pub remote_execution_tasks: u64,
    /// Task attempts that failed and ran again (staged execution only).
    pub task_retries: u64,
    /// Task placements that found no pool member ready to run tasks (as for
    /// a moment after the pool's membership changed) and waited for one
    /// (staged execution only).
    pub placement_waits: u64,
    /// Tasks that ran again because committed intermediate outputs were
    /// lost: the tasks that wrote them, and consumer tasks whose inputs that
    /// changed (staged execution only).
    pub recomputed_tasks: u64,
    /// Bytes the query's tasks exchanged over the network, or in staged
    /// execution wrote to the intermediate storage. Absent until a
    /// distributed query's task metrics arrive, and when some never do.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shuffle_bytes: Option<u64>,
    /// What a streaming query's exchanges cost, over all of its stages (see
    /// [`ExchangeStats`]); zeros for a query that ran on its owner alone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exchange: Option<ExchangeStats>,
    /// Data, index and manifest bytes charged to a staged query's write budget,
    /// including failed attempts. This is not current retained storage usage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub charged_output_bytes: Option<u64>,
    /// The stages of a distributed query, once its task metrics arrived.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub stages: Vec<StageStats>,
    /// What adaptive staged execution decided for the stages planned as
    /// several tasks, and for stages it ran as no tasks, when it is enabled.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub adaptive: Vec<AdaptiveStats>,
    /// How adaptive staged execution selected each partitioned hash join,
    /// when join selection is enabled.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub adaptive_joins: Vec<AdaptiveJoinStats>,
    /// The planned stages of a staged query that ran no tasks because they
    /// compute the same rows as another of its stages, whose outputs their
    /// consumers read, when exchange reuse is enabled.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub reused_stages: Vec<ReusedStageStats>,
    /// How the owner's stage cache served each stage of a staged query it
    /// may keep, when the cache is enabled.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cached_stages: Vec<CachedStageStats>,
    /// Where each stage of a staged query that routes the rows of a window
    /// to ranges of its sort key split them, when range windows are enabled.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub range_stages: Vec<RangeStageStats>,
    /// The windows of a staged query that could have run over ranges of
    /// their sort key but ran as planned, because the owner could not start
    /// one range in its memory and the planned window needs less to start,
    /// when range windows are enabled.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub kept_range_windows: Vec<KeptRangeWindowStats>,
    /// The most memory the query's operators held at once in this node's
    /// pool (for a distributed query, its part on the owner). For a racing
    /// query it counts both attempts and their race buffers, whichever won.
    pub peak_memory_bytes: u64,
}

/// What the tasks of one stage of a distributed query did.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct StageStats {
    pub stage: usize,
    pub tasks: usize,
    /// Tasks the stage was planned as, when adaptive staged execution ran
    /// it as other tasks (fewer when it coalesced them, more when it split
    /// skewed ones).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub planned_tasks: Option<usize>,
    /// Rows the stage's tasks produced, in total and for the tasks that
    /// produced the fewest and the most.
    pub output_rows: u64,
    pub min_task_rows: u64,
    pub max_task_rows: u64,
    /// Bytes the stage's consumers read from it over the network, or in
    /// staged execution the bytes it wrote to the intermediate storage.
    pub shuffle_bytes: u64,
    /// Operator time of the stage's tasks in whole milliseconds: DataFusion's
    /// `elapsed_compute` summed over each task's operators and partitions,
    /// in total and for the tasks with the least and the most, over the
    /// tasks that reported it. Absent when none did. Operator times can
    /// overlap; this is neither CPU nor wall time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_compute_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_task_compute_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_task_compute_ms: Option<u64>,
    /// Staged execution only: wall time of the shortest and the longest
    /// task in whole milliseconds, from the start of the attempt the stage
    /// committed to the owner receiving its output, over the tasks the
    /// query ran (absent for a stage read from the stage cache).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_task_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_task_ms: Option<u64>,
    /// Streaming execution only: what exchanging the stage's output cost
    /// its tasks and their consumers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exchange: Option<ExchangeStats>,
    /// Streaming execution only: how many workers the stage's tasks ran
    /// on, and the most tasks of the stage one worker ran. Absent when a
    /// task's worker is unknown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workers: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_worker_tasks: Option<usize>,
    /// Streaming execution only: the hash join tables the stage's tasks
    /// built, and those another task of the stage built again on the same
    /// worker. Absent for a stage without hash joins, or when a task's
    /// worker is unknown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub builds: Option<BuildStats>,
}

/// The hash join tables a stage's tasks built, from DataFusion's build
/// metrics (`build_input_rows`, `build_mem_used`, `build_time`). Every task
/// builds a collected build side whole (in a stage of several tasks, the
/// side is broadcast to them); a partitioned build side is built once per
/// partition, from that partition's rows only.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct BuildStats {
    /// Tables built: one per task and collected join, one per partition and
    /// partitioned join.
    pub builds: u64,
    /// Of `builds`, the tables of collected build sides.
    pub collected: u64,
    /// Build-side rows, the bytes the tables held, and the time building
    /// them took in whole milliseconds, over all builds.
    pub rows: u64,
    pub bytes: u64,
    pub ms: u64,
    /// Collected tables that another task of the stage had built on the
    /// same worker: for each join and worker, the tasks there that built
    /// its table, less one.
    pub repeated: u64,
    /// The bytes and build time of the repeated tables: for each join and
    /// worker, all builds but the largest. Building each table once per
    /// worker would have saved at least that much.
    pub repeated_bytes: u64,
    pub repeated_ms: u64,
}

/// What a streaming query's exchanges cost: the Arrow Flight messages
/// that consumers received from other tasks, and what producing and reading
/// them took. Times are whole milliseconds summed over connections and
/// partition streams, not wall time. Partitions a consumer reads on its own
/// worker are not exchanged over the network and count nowhere here.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct ExchangeStats {
    /// The codec of the query's exchanges (query totals only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compression: Option<Compression>,
    /// Messages consumers received.
    pub messages: u64,
    /// Their encoded size: the `shuffle_bytes`.
    pub wire_bytes: u64,
    /// Their size with each compressed buffer counted at its decoded length.
    /// A buffer that compression would not shrink is sent uncompressed, so
    /// incompressible data can count slightly fewer bytes than were sent.
    pub uncompressed_bytes: u64,
    /// Encoded messages the producing tasks queued for the network. More
    /// than the received bytes when a consumer stopped reading early.
    pub sent_bytes: u64,
    /// Producing tasks encoding their partitions (dictionary and view
    /// compaction, chunking, Arrow IPC encoding and compression) and waiting
    /// for sender memory and for room in their streams' queues.
    pub encode_ms: u64,
    pub send_wait_ms: u64,
    /// Consumers decoding received messages, decompression included.
    pub decode_ms: u64,
    /// Consumers waiting from requesting a task's partitions until their
    /// first message, for each later message, and paused because a
    /// connection's buffer was full.
    pub receive_start_ms: u64,
    pub receive_wait_ms: u64,
    pub receive_paused_ms: u64,
}

/// What adaptive staged execution decided for one stage, and why.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct AdaptiveStats {
    pub stage: usize,
    /// `coalesced` (it runs as fewer tasks), `split_skewed` (it split
    /// skewed tasks and grouped none), `inputs_at_target` (its planned tasks
    /// already read about the target each, and none was skewed),
    /// `not_skewed` (coalescing is off and none was skewed),
    /// `splits_sources` (its tasks split a scan), `task_dependent` (it reads
    /// an input coalesced by task or runs per-task plans),
    /// `no_shuffle_input`, `empty_inputs` (its committed inputs prove it
    /// produces no rows, so it ran no tasks; any stage, not only those
    /// planned as several tasks) or `decision_failed` (deciding failed, so
    /// it ran as planned; any stage).
    pub decision: &'static str,
    pub planned_tasks: usize,
    pub tasks: usize,
    /// Committed encoded bytes its shuffle reads select, in total and for
    /// the task that reads the most (stages that could be adapted).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_task_input_bytes: Option<u64>,
    /// The skewed planned tasks it split.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub splits: Vec<AdaptiveSplitStats>,
}

/// One skewed planned task that adaptive staged execution ran as several
/// tasks.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct AdaptiveSplitStats {
    pub planned_task: usize,
    /// The input stage whose producers its tasks divide, and how many tasks
    /// it runs as.
    pub input_stage: usize,
    pub parts: usize,
    /// Committed encoded bytes the planned task reads from that input, the
    /// median over the stage's planned tasks, and the most one of its tasks
    /// reads from that input.
    pub input_bytes: u64,
    pub median_bytes: u64,
    pub max_part_bytes: u64,
}

/// How adaptive staged execution selected one partitioned hash join.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct AdaptiveJoinStats {
    pub stage: usize,
    /// The join's position among its stage's partitioned hash joins,
    /// inputs before the joins that read them.
    pub join: usize,
    /// The join type as planned, such as `Inner` or `LeftAnti`.
    pub join_type: String,
    /// `swapped` (its planned build input committed more bytes, so the
    /// other input builds its table), `build_smaller`, `unknown_sizes` (an
    /// input scans, reads a broadcast, or filters or joins first) or
    /// `unswappable` (a null-aware anti join, a type without a mirror, or
    /// an output order the plan keeps).
    pub decision: &'static str,
    /// Committed encoded bytes of its planned build and probe inputs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub build_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probe_bytes: Option<u64>,
}

/// A planned stage of a staged query that ran no tasks: its consumers read
/// the committed outputs of an equal stage.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ReusedStageStats {
    pub stage: usize,
    /// The stage whose outputs its consumers read.
    pub reuses: usize,
}

/// How the stage cache served a stage of a staged query.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct CachedStageStats {
    pub stage: usize,
    /// `hit` (committed from a cache entry: it ran no tasks), `built` (it
    /// ran and was published), `not_cached` (it ran and did not fit),
    /// `adapted` (adaptive execution changed how it ran, so the cache does
    /// not keep it) or `uncached` (the cache was full of builds).
    pub outcome: &'static str,
    /// Whether the query first waited for another query's build of it.
    pub waited: bool,
}

/// Where a stage that routes the rows of a window to ranges of its sort
/// key split them.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RangeStageStats {
    pub stage: usize,
    /// The ranges, each computed by one task of the stage that reads it.
    pub ranges: usize,
    /// Split points chosen from a sample of its committed input: fewer than
    /// `ranges - 1` when the sampled keys repeat or are few, or when the
    /// owner could not hold the first batches of that many ranges in the
    /// query's memory (some ranges are then empty); none when choosing them
    /// failed.
    pub split_points: usize,
    /// Rows of its committed input whose keys were sampled.
    pub sampled_rows: u64,
    /// Whether choosing split points failed, so that every row went to the
    /// first range.
    pub failed: bool,
}

/// A window that could have run over ranges of its sort key, run as planned
/// because the owner could not start one range in half the query's memory
/// limit and the planned window needs less to start, as estimated when the
/// query was planned.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct KeptRangeWindowStats {
    /// The sorted stage whose merged outputs the window reads.
    pub stage: usize,
    /// The ranges it would have run over.
    pub ranges: usize,
    /// What the owner would hold to start one range.
    pub one_range_bytes: usize,
    /// What the planned window holds to start, estimated alike.
    pub planned_head_bytes: usize,
    /// Half the query's memory limit.
    pub memory_share_bytes: usize,
}

/// Where a query's tasks ran and what they exchanged.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExecutionCounters {
    pub execution_tasks: u64,
    pub remote_execution_tasks: u64,
    pub task_retries: u64,
    pub placement_waits: u64,
    pub recomputed_tasks: u64,
    pub shuffle_bytes: Option<u64>,
    pub exchange: Option<ExchangeStats>,
    pub charged_output_bytes: Option<u64>,
    pub stages: Vec<StageStats>,
    pub adaptive: Vec<AdaptiveStats>,
    pub adaptive_joins: Vec<AdaptiveJoinStats>,
    pub reused_stages: Vec<ReusedStageStats>,
    pub cached_stages: Vec<CachedStageStats>,
    pub range_stages: Vec<RangeStageStats>,
    pub kept_range_windows: Vec<KeptRangeWindowStats>,
}

impl ExecutionCounters {
    /// A query that runs on its owner alone.
    pub fn local() -> Self {
        Self {
            shuffle_bytes: Some(0),
            exchange: Some(ExchangeStats::default()),
            ..Default::default()
        }
    }
}

/// A table version a query is bound to.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct BindingInfo {
    pub catalog: String,
    pub schema: String,
    pub table: String,
    pub version: u64,
    /// Whether the request pinned this version; otherwise it was the latest
    /// committed version when the query was planned.
    pub pinned: bool,
}

impl From<&TableBinding> for BindingInfo {
    fn from(binding: &TableBinding) -> Self {
        Self {
            catalog: binding.table.catalog.clone(),
            schema: binding.table.schema.clone(),
            table: binding.table.table.clone(),
            version: binding.version,
            pinned: binding.pinned,
        }
    }
}

/// A classified error as reported to clients.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ErrorInfo {
    pub code: ErrorCode,
    pub message: String,
}

impl From<&QueryError> for ErrorInfo {
    fn from(error: &QueryError) -> Self {
        Self {
            code: error.code,
            message: error.message.clone(),
        }
    }
}

/// The node process that owns a query.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct OwnerInfo {
    pub node: String,
    pub instance: String,
}

/// A snapshot of one query, as reported by submit, status and cancel.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct QueryInfo {
    pub query_id: String,
    pub state: QueryState,
    pub results: DeliveryState,
    pub statement: StatementKind,
    pub execution: RoutingDecision,
    /// The format results are returned in when a request does not choose.
    pub format: ResultFormat,
    pub owner: OwnerInfo,
    /// RFC 3339 times.
    pub submitted_at: String,
    pub deadline: String,
    pub timeout_ms: u64,
    pub schema: SchemaInfo,
    pub bindings: Vec<BindingInfo>,
    pub estimate: WorkEstimate,
    pub stats: QueryStats,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorInfo>,
    /// A replayable query's spooled result.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replay: Option<ReplayInfo>,
    /// The attempts of a query submitted to race two modes (`SQL_RACE`),
    /// whether or not its alternative started (`alternative_started_ms`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub race: Option<RaceInfo>,
}

/// Immutable facts about a submitted query.
#[derive(Debug, Clone)]
pub(crate) struct QueryMeta {
    pub id: QueryId,
    pub kind: StatementKind,
    pub schema: SchemaRef,
    pub bindings: Vec<TableBinding>,
    pub routing: RoutingDecision,
    pub estimate: WorkEstimate,
    pub format: ResultFormat,
    pub submitted_at: SystemTime,
    pub timeout: Duration,
    pub planning: Duration,
    /// The query's view of the node's memory pool.
    pub memory: Arc<QueryMemoryPool>,
}

#[derive(Debug)]
struct Progress {
    state: QueryState,
    error: Option<QueryError>,
    delivery: DeliveryState,
    /// Keep the query cancellable and registered while its delivery record
    /// is being synced, before a terminal result is returned to the caller.
    finalizing: bool,
    last_activity: Instant,
    /// When the query started waiting for a slot: once it was admitted and,
    /// with durable history, recorded (see [`QueryHandle::start_queue_clock`]).
    queued: Instant,
    started: Option<Instant>,
    first_batch: Option<Instant>,
    finished: Option<Instant>,
    rows: u64,
    batches: u64,
    bytes: u64,
    rows_delivered: u64,
    counters: ExecutionCounters,
    /// The node's open-query slot, released as soon as the query no longer
    /// holds results.
    open_slot: Option<OwnedSemaphorePermit>,
    race: Option<RaceInfo>,
    /// A streaming query's topology as checked once node admission admitted
    /// it, and the distribution of the plan it runs when it was planned
    /// again.
    admitted: Option<(AdmittedTopology, Option<DistributionInfo>)>,
}

impl Progress {
    /// Whether the query holds no more transient results.
    fn settled(&self) -> bool {
        !self.finalizing
            && self.state.is_terminal()
            && matches!(
                self.delivery,
                DeliveryState::Delivered | DeliveryState::Discarded | DeliveryState::Spooled
            )
    }

    fn release_if_settled(&mut self) {
        if self.settled() {
            self.open_slot = None;
        }
    }
}

/// Batches produced by a query and not yet delivered.
#[derive(Debug)]
pub(crate) struct ResultReader {
    rx: mpsc::Receiver<RecordBatch>,
    /// Batches received by bounded reads that did not complete, in order.
    buffered: VecDeque<RecordBatch>,
}

impl ResultReader {
    pub fn new(rx: mpsc::Receiver<RecordBatch>) -> Self {
        Self {
            rx,
            buffered: VecDeque::new(),
        }
    }
}

/// One query's transient state.
#[derive(Debug)]
pub(crate) struct QueryHandle {
    pub meta: QueryMeta,
    pub submitted: Instant,
    pub deadline: Instant,
    pub cancel: CancellationToken,
    progress: Mutex<Progress>,
    results: Arc<tokio::sync::Mutex<Option<ResultReader>>>,
    /// A replayable query's result spool.
    spool: Option<Arc<Spool>>,
    history: OnceLock<Arc<Recorder>>,
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn rfc3339(time: SystemTime) -> String {
    chrono::DateTime::<chrono::Utc>::from(time).to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

impl QueryHandle {
    pub fn new(
        meta: QueryMeta,
        submitted: Instant,
        reader: ResultReader,
        spool: Option<Arc<Spool>>,
        open_slot: OwnedSemaphorePermit,
    ) -> Self {
        let deadline = submitted + meta.timeout;
        let distributed = meta
            .routing
            .distribution
            .as_ref()
            .is_some_and(|distribution| distribution.distributed);
        let counters = if distributed {
            ExecutionCounters::default()
        } else {
            ExecutionCounters::local()
        };
        Self {
            meta,
            submitted,
            deadline,
            cancel: CancellationToken::new(),
            progress: Mutex::new(Progress {
                state: QueryState::Queued,
                error: None,
                delivery: DeliveryState::Pending,
                finalizing: false,
                last_activity: Instant::now(),
                queued: Instant::now(),
                started: None,
                first_batch: None,
                finished: None,
                rows: 0,
                batches: 0,
                bytes: 0,
                rows_delivered: 0,
                counters,
                open_slot: Some(open_slot),
                race: None,
                admitted: None,
            }),
            results: Arc::new(tokio::sync::Mutex::new(Some(reader))),
            spool,
            history: OnceLock::new(),
        }
    }

    /// A replayable query's result spool.
    pub(crate) fn spool(&self) -> Option<&Arc<Spool>> {
        self.spool.as_ref()
    }

    /// Whether the query's replayable result is being written or readable,
    /// which keeps the handle registered after the query settled.
    pub(crate) fn holds_replay(&self) -> bool {
        self.spool.as_ref().is_some_and(|spool| spool.readable())
    }

    pub(crate) fn attach_history(&self, recorder: Arc<Recorder>) {
        self.history
            .set(recorder)
            .expect("one history recorder per query");
    }

    fn record_history(&self, kind: EventKind) {
        self.record_history_with_observer(kind, || {});
    }

    fn record_history_with_observer(&self, kind: EventKind, after_update: impl FnOnce()) {
        if let Some(history) = self.history.get() {
            // Settlement is permanent. Observe it before the recorder reads
            // the live state, so sealing cannot freeze an earlier running
            // snapshot when a terminal transition races with this update.
            let settled = self.settled();
            history.update(|| self.info(), kind);
            after_update();
            if settled {
                history.seal();
            }
        }
    }

    /// The query's operator samples so far, when it asked for them and has
    /// not settled.
    pub(crate) fn series(&self) -> Option<crate::history::SeriesBlock> {
        self.history.get()?.series()
    }

    pub(crate) async fn flush_history(&self) -> Result<(), QueryError> {
        if let Some(history) = self.history.get() {
            history.flush().await?;
        }
        Ok(())
    }

    pub(crate) async fn flush_completion_history(&self) -> Result<(), QueryError> {
        if self.history.get().is_none() {
            return Ok(());
        }
        if self.state() == QueryState::Succeeded {
            tokio::time::timeout_at(self.deadline.into(), self.flush_history())
                .await
                .map_err(|_| self.deadline_error())?
        } else {
            self.flush_history().await
        }
    }

    fn progress(&self) -> std::sync::MutexGuard<'_, Progress> {
        // A panic while holding this lock leaves plain data behind; keep
        // serving it rather than poisoning every later request.
        self.progress.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn info(&self) -> QueryInfo {
        let progress = self.progress();
        let since = |start: Instant, end: Option<Instant>| end.map(|end| ms(end - start));
        let stats = QueryStats {
            planning_ms: ms(self.meta.planning),
            queued_ms: progress
                .started
                .or(progress.finished)
                .map(|started| ms(started - progress.queued)),
            first_batch_ms: progress
                .started
                .and_then(|started| since(started, progress.first_batch)),
            execution_ms: progress
                .started
                .and_then(|started| since(started, progress.finished)),
            rows: progress.rows,
            batches: progress.batches,
            bytes: progress.bytes,
            rows_delivered: progress.rows_delivered,
            execution_tasks: progress.counters.execution_tasks,
            remote_execution_tasks: progress.counters.remote_execution_tasks,
            task_retries: progress.counters.task_retries,
            placement_waits: progress.counters.placement_waits,
            recomputed_tasks: progress.counters.recomputed_tasks,
            shuffle_bytes: progress.counters.shuffle_bytes,
            exchange: progress.counters.exchange.clone(),
            charged_output_bytes: progress.counters.charged_output_bytes,
            stages: progress.counters.stages.clone(),
            adaptive: progress.counters.adaptive.clone(),
            adaptive_joins: progress.counters.adaptive_joins.clone(),
            reused_stages: progress.counters.reused_stages.clone(),
            cached_stages: progress.counters.cached_stages.clone(),
            range_stages: progress.counters.range_stages.clone(),
            kept_range_windows: progress.counters.kept_range_windows.clone(),
            peak_memory_bytes: self.meta.memory.peak() as u64,
        };
        let mut execution = self.meta.routing.clone();
        if let Some((admitted, distribution)) = &progress.admitted {
            if let Some(topology) = &mut execution.topology {
                topology.admitted = Some(admitted.clone());
            }
            if let Some(distribution) = distribution {
                execution.distribution = Some(distribution.clone());
            }
        }
        QueryInfo {
            query_id: self.meta.id.to_string(),
            state: progress.state,
            results: progress.delivery,
            statement: self.meta.kind,
            execution,
            format: self.meta.format,
            owner: OwnerInfo {
                node: self.meta.id.node().to_string(),
                instance: self.meta.id.instance().to_string(),
            },
            submitted_at: rfc3339(self.meta.submitted_at),
            deadline: rfc3339(self.meta.submitted_at + self.meta.timeout),
            timeout_ms: u64::try_from(self.meta.timeout.as_millis()).unwrap_or(u64::MAX),
            schema: SchemaInfo::new(&self.meta.schema),
            bindings: self.meta.bindings.iter().map(BindingInfo::from).collect(),
            estimate: self.meta.estimate.clone(),
            stats,
            error: progress.error.as_ref().map(ErrorInfo::from),
            replay: self.spool.as_ref().map(|spool| spool.info()),
            race: progress.race.clone(),
        }
    }

    /// Report how the query's topology was checked once node admission
    /// admitted it, and the distribution of the plan it runs when it was
    /// planned again; its history records the decision.
    pub(crate) fn admit_topology(
        &self,
        admitted: AdmittedTopology,
        distribution: Option<DistributionInfo>,
    ) {
        self.progress().admitted = Some((admitted, distribution));
        if let Some(recorder) = self.history.get() {
            recorder.reroute(&self.info());
        }
    }

    /// The routing decision as the query's status reports it now.
    pub(crate) fn routing(&self) -> RoutingDecision {
        self.info().execution
    }

    /// Report a race between the query's attempts.
    pub(crate) fn begin_race(&self, race: RaceInfo) {
        self.progress().race = Some(race);
    }

    /// Update the report of the query's race, if it races.
    pub(crate) fn update_race(&self, update: impl FnOnce(&mut RaceInfo)) {
        if let Some(race) = self.progress().race.as_mut() {
            update(race);
        }
    }

    /// The attempt whose rows a racing query published.
    pub(crate) fn race_winner(&self) -> Option<Backend> {
        self.progress().race.as_ref().and_then(|race| race.winner)
    }

    /// The query's race as its status reports it now, if it races.
    pub(crate) fn race(&self) -> Option<RaceInfo> {
        self.progress().race.clone()
    }

    /// Whether the handle can be dropped from the live set.
    pub fn settled(&self) -> bool {
        self.progress().settled()
    }

    pub fn touch(&self) {
        self.progress().last_activity = Instant::now();
    }

    /// The error that ended the query, for a terminal unsuccessful state.
    pub fn terminal_error(&self) -> QueryError {
        let progress = self.progress();
        progress
            .error
            .clone()
            .unwrap_or_else(|| QueryError::new(ErrorCode::Cancelled, "the query was cancelled"))
    }

    pub fn deadline_error(&self) -> QueryError {
        QueryError::new(
            ErrorCode::DeadlineExceeded,
            format!(
                "the query did not complete within its {} ms deadline",
                self.meta.timeout.as_millis()
            ),
        )
    }

    /// Start the queue clock again, before the query is registered: the
    /// durable history's first record of the query, which submitting waits
    /// for, is part of submitting it, not of waiting for a slot.
    pub(crate) fn start_queue_clock(&self) {
        self.progress().queued = Instant::now();
    }

    /// Move from queued to running; false if the query already ended.
    pub fn start_running(&self) -> bool {
        let mut progress = self.progress();
        if progress.state != QueryState::Queued {
            return false;
        }
        progress.state = QueryState::Running;
        progress.started = Some(Instant::now());
        drop(progress);
        self.record_history(EventKind::Running);
        true
    }

    /// Where the query is in its lifecycle.
    pub fn state(&self) -> QueryState {
        self.progress().state
    }

    /// Record where the query's tasks ran and what they exchanged.
    pub fn record_counters(&self, counters: ExecutionCounters) {
        self.progress().counters = counters;
    }

    pub fn record_batch(&self, batch: &RecordBatch) {
        let mut progress = self.progress();
        if progress.first_batch.is_none() {
            progress.first_batch = Some(Instant::now());
        }
        progress.rows += batch.num_rows() as u64;
        progress.batches += 1;
        progress.bytes += batch.get_array_memory_size() as u64;
    }

    /// Record the end of execution. A failure discards the results.
    pub fn finish_execution(&self, result: Result<(), QueryError>) {
        let mut progress = self.progress();
        if progress.finished.is_none() {
            progress.finished = Some(Instant::now());
        }
        if progress.state.is_terminal() {
            drop(progress);
            self.record_history(EventKind::ExecutionFinished);
            return;
        }
        match result {
            Ok(()) => progress.state = QueryState::Succeeded,
            Err(error) => {
                Self::end(&mut progress, QueryState::Failed, error);
                drop(progress);
                self.cancel.cancel();
                self.record_history(EventKind::ExecutionFinished);
                return;
            }
        }
        progress.release_if_settled();
        drop(progress);
        self.record_history(EventKind::ExecutionFinished);
    }

    /// Record the success of a replayable query whose spool is written and
    /// durable: its results stay in the spool, so it settles without being
    /// read. Fails, leaving the query failed, if its history does not sync.
    pub async fn finish_spooled(&self) -> Result<(), QueryError> {
        {
            let mut progress = self.progress();
            if progress.finished.is_none() {
                progress.finished = Some(Instant::now());
            }
            if progress.state.is_terminal() {
                drop(progress);
                self.record_history(EventKind::ExecutionFinished);
                return Err(self.terminal_error());
            }
            progress.state = QueryState::Succeeded;
            progress.delivery = DeliveryState::Spooled;
            progress.finalizing = self.history.get().is_some();
            progress.release_if_settled();
        }
        let mut completion = DeliveryCompletion {
            handle: self,
            finished: false,
        };
        self.record_history(EventKind::ExecutionFinished);
        if let Err(error) = self.flush_completion_history().await {
            self.fail(error);
        }
        let mut progress = self.progress();
        completion.finished = true;
        if progress.state != QueryState::Succeeded || progress.delivery != DeliveryState::Spooled {
            return Err(progress.error.clone().unwrap_or_else(|| {
                QueryError::new(ErrorCode::Cancelled, "result completion was cancelled")
            }));
        }
        progress.finalizing = false;
        progress.release_if_settled();
        drop(progress);
        if let Some(history) = self.history.get() {
            history.seal();
        }
        Ok(())
    }

    /// Discard a replayable query's committed results. Returns whether it
    /// had committed results to discard.
    pub(crate) fn discard_spooled(&self, error: QueryError) -> bool {
        let Some(spool) = &self.spool else {
            return false;
        };
        let mut progress = self.progress();
        if progress.state != QueryState::Succeeded || progress.delivery != DeliveryState::Spooled {
            return false;
        }
        progress.delivery = DeliveryState::Discarded;
        drop(progress);
        spool.discard(error);
        true
    }

    fn end(progress: &mut Progress, state: QueryState, error: QueryError) {
        progress.state = state;
        progress.error = Some(error);
        // Before the race sees the end: the status a settled query is
        // retired with, its history and its result's final record report the
        // race ended from now on.
        if let Some(race) = progress.race.as_mut() {
            race.end();
        }
        if progress.delivery != DeliveryState::Delivered || progress.finalizing {
            progress.delivery = DeliveryState::Discarded;
        }
        progress.finalizing = false;
        if progress.finished.is_none() {
            progress.finished = Some(Instant::now());
        }
        progress.release_if_settled();
    }

    /// End the query unless it already ended or its results were delivered.
    /// Returns whether this call ended it.
    fn terminate(&self, state: QueryState, error: QueryError) -> bool {
        let mut progress = self.progress();
        let done = matches!(
            progress.state,
            QueryState::Failed | QueryState::Cancelled | QueryState::Expired
        ) || (matches!(
            progress.delivery,
            DeliveryState::Delivered | DeliveryState::Spooled
        ) && !progress.finalizing)
            // A committed replayable result that expired or was deleted.
            || (progress.state == QueryState::Succeeded
                && progress.delivery == DeliveryState::Discarded);
        if done {
            return false;
        }
        Self::end(&mut progress, state, error);
        drop(progress);
        self.cancel.cancel();
        self.record_history(match state {
            QueryState::Cancelled => EventKind::Cancelled,
            QueryState::Expired => EventKind::Expired,
            _ => EventKind::Failed,
        });
        true
    }

    pub fn fail(&self, error: QueryError) -> bool {
        self.terminate(QueryState::Failed, error)
    }

    pub fn cancel(&self, error: QueryError) -> bool {
        self.terminate(QueryState::Cancelled, error)
    }

    pub fn expire(&self, error: QueryError) -> bool {
        self.terminate(QueryState::Expired, error)
    }

    /// Enforce the deadline and the result idle timeout, and discard a
    /// replayable result that expired.
    pub fn maintain(&self, now: Instant, idle_timeout: Duration) {
        if let Some(spool) = self.spool.as_ref().filter(|spool| spool.expired(now)) {
            self.discard_spooled(spool.expired_error());
        }
        if now >= self.deadline {
            self.fail(self.deadline_error());
            return;
        }
        // A replayable query writes its results to the spool, not to a
        // reader, so it holds nothing an absent reader must release.
        let idle = self.spool.is_none() && {
            let progress = self.progress();
            progress.delivery == DeliveryState::Pending
                && !progress.settled()
                && now.saturating_duration_since(progress.last_activity) >= idle_timeout
        };
        if idle {
            self.expire(QueryError::new(
                ErrorCode::QueryExpired,
                format!(
                    "the query's results were not fetched within {} ms",
                    idle_timeout.as_millis()
                ),
            ));
        }
    }

    /// The error a results request gets for this query, if it cannot read.
    fn unreadable(progress: &Progress, error: Option<QueryError>) -> Option<QueryError> {
        match (progress.state, progress.delivery) {
            (QueryState::Failed | QueryState::Cancelled | QueryState::Expired, _) => {
                Some(error.unwrap_or_else(|| {
                    QueryError::new(ErrorCode::Cancelled, "the query was cancelled")
                }))
            }
            (_, DeliveryState::Delivered | DeliveryState::Streaming) => Some(QueryError::new(
                ErrorCode::ResultsConsumed,
                "the query's results were already consumed; results are delivered once",
            )),
            (_, DeliveryState::Reading) => Some(QueryError::new(
                ErrorCode::ResultsBusy,
                "another request is reading the query's results",
            )),
            (_, DeliveryState::Discarded) => Some(QueryError::new(
                ErrorCode::QueryExpired,
                "the query's results were discarded",
            )),
            (_, DeliveryState::Spooled) => Some(QueryError::new(
                ErrorCode::Internal,
                "a replayable result is read from its spool",
            )),
            (_, DeliveryState::Pending) => None,
        }
    }

    /// Start reading the results: a bounded read that keeps what it receives,
    /// or (`consume`) a stream that takes them.
    fn claim(
        self: &Arc<Self>,
        consume: bool,
    ) -> Result<OwnedMutexGuard<Option<ResultReader>>, QueryError> {
        let guard = Arc::clone(&self.results).try_lock_owned();
        let mut progress = self.progress();
        progress.last_activity = Instant::now();
        if let Some(error) = Self::unreadable(&progress, progress.error.clone()) {
            return Err(error);
        }
        let guard = match guard {
            Ok(guard) if guard.is_some() => guard,
            Ok(_) => {
                return Err(QueryError::new(
                    ErrorCode::ResultsConsumed,
                    "the query's results were already consumed; results are delivered once",
                ))
            }
            Err(_) => {
                return Err(QueryError::new(
                    ErrorCode::ResultsBusy,
                    "another request is reading the query's results",
                ))
            }
        };
        progress.delivery = if consume {
            DeliveryState::Streaming
        } else {
            DeliveryState::Reading
        };
        Ok(guard)
    }

    /// Mark the results delivered once the producer has finished; fails if
    /// the query did not succeed.
    async fn complete_delivery(&self, rows: usize) -> Result<QueryInfo, QueryError> {
        {
            let mut progress = self.progress();
            match progress.state {
                QueryState::Succeeded => {
                    progress.rows_delivered += rows as u64;
                    progress.delivery = DeliveryState::Delivered;
                    progress.finalizing = self.history.get().is_some();
                    progress.last_activity = Instant::now();
                    progress.release_if_settled();
                }
                QueryState::Queued | QueryState::Running => {
                    // The producer went away without recording an outcome.
                    let error = QueryError::new(
                        ErrorCode::Internal,
                        "query execution ended without a final state",
                    );
                    Self::end(&mut progress, QueryState::Failed, error.clone());
                    drop(progress);
                    self.cancel.cancel();
                    return Err(error);
                }
                QueryState::Failed | QueryState::Cancelled | QueryState::Expired => {
                    return Err(progress.error.clone().unwrap_or_else(|| {
                        QueryError::new(ErrorCode::Cancelled, "the query was cancelled")
                    }))
                }
            }
        }
        let mut completion = DeliveryCompletion {
            handle: self,
            finished: false,
        };
        self.record_history(EventKind::DeliveryFinished);
        if let Err(error) = self.flush_completion_history().await {
            self.fail(error);
        }
        {
            let mut progress = self.progress();
            if progress.state != QueryState::Succeeded
                || progress.delivery != DeliveryState::Delivered
            {
                completion.finished = true;
                return Err(progress.error.clone().unwrap_or_else(|| {
                    QueryError::new(ErrorCode::Cancelled, "result completion was cancelled")
                }));
            }
            progress.finalizing = false;
            progress.release_if_settled();
        }
        completion.finished = true;
        if let Some(history) = self.history.get() {
            history.seal();
        }
        Ok(self.info())
    }

    fn record_delivered(&self, rows: usize) {
        let mut progress = self.progress();
        progress.rows_delivered += rows as u64;
        progress.last_activity = Instant::now();
    }

    /// A bounded read that ended without delivering the results.
    fn release_read(&self) {
        let mut progress = self.progress();
        if progress.delivery == DeliveryState::Reading {
            progress.delivery = DeliveryState::Pending;
            progress.last_activity = Instant::now();
        }
    }
}

/// Cancellation during the new persistence await must not leave the results
/// marked delivered, or allow maintenance to publish a stale finished handle.
struct DeliveryCompletion<'a> {
    handle: &'a QueryHandle,
    finished: bool,
}

impl Drop for DeliveryCompletion<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.handle.cancel(QueryError::new(
                ErrorCode::Cancelled,
                "the results request stopped while recording completion",
            ));
        }
    }
}

/// Wait for the next batch from the producer, honoring cancellation and the
/// deadline. `Ok(None)` means the producer finished.
async fn receive(
    handle: &QueryHandle,
    reader: &mut ResultReader,
) -> Result<Option<RecordBatch>, QueryError> {
    tokio::select! {
        biased;
        _ = handle.cancel.cancelled() => Err(handle.terminal_error()),
        _ = tokio::time::sleep_until(handle.deadline.into()) => {
            handle.fail(handle.deadline_error());
            Err(handle.terminal_error())
        }
        batch = reader.rx.recv() => Ok(batch),
    }
}

/// A bounded read of a query's results. Batches it receives stay buffered in
/// the handle until the read completes, so an interrupted or rejected read
/// (for example one over the JSON limits) loses nothing. A read of a
/// replayable result reads the spool and changes nothing.
pub(crate) struct BoundedRead {
    source: ReadSource,
    completed: bool,
}

enum ReadSource {
    Live {
        handle: Arc<QueryHandle>,
        guard: OwnedMutexGuard<Option<ResultReader>>,
        cursor: usize,
    },
    Replay {
        handle: Arc<QueryHandle>,
        reader: SpoolReader,
    },
}

impl BoundedRead {
    pub fn new(handle: &Arc<QueryHandle>) -> Result<Self, QueryError> {
        let guard = handle.claim(false)?;
        Ok(Self {
            source: ReadSource::Live {
                handle: Arc::clone(handle),
                guard,
                cursor: 0,
            },
            completed: false,
        })
    }

    /// Read a replayable result from row `offset`.
    pub(crate) fn replay(
        handle: &Arc<QueryHandle>,
        spool: &Arc<Spool>,
        offset: u64,
    ) -> Result<Self, QueryError> {
        handle.touch();
        Ok(Self {
            source: ReadSource::Replay {
                handle: Arc::clone(handle),
                reader: spool.reader(offset)?,
            },
            completed: false,
        })
    }

    /// Whether this reads a replayable result, which can be read again.
    pub(crate) fn replayable(&self) -> bool {
        matches!(self.source, ReadSource::Replay { .. })
    }

    /// For a page of a replayable result that ends before row `next`, where
    /// the next page starts, if rows follow or may still be written; decided
    /// without reading them, so a page that ends where a running query has
    /// written so far does not wait for more.
    pub(crate) fn continues_at(&self, next: u64) -> Result<Option<u64>, QueryError> {
        match &self.source {
            ReadSource::Replay { reader, .. } => reader.spool().continues_at(next),
            ReadSource::Live { .. } => Ok(None),
        }
    }

    pub(crate) fn memory_pool(&self) -> Arc<dyn MemoryPool> {
        match &self.source {
            ReadSource::Live { handle, .. } | ReadSource::Replay { handle, .. } => {
                handle.meta.memory.clone()
            }
        }
    }

    /// The next batch, or `None` once the producer finished.
    pub async fn next(&mut self) -> Result<Option<RecordBatch>, QueryError> {
        let (handle, guard, cursor) = match &mut self.source {
            ReadSource::Replay { reader, .. } => return reader.next().await,
            ReadSource::Live {
                handle,
                guard,
                cursor,
            } => (handle, guard, cursor),
        };
        if handle.cancel.is_cancelled() {
            return Err(handle.terminal_error());
        }
        let Some(reader) = guard.as_mut() else {
            return Err(QueryError::new(
                ErrorCode::ResultsConsumed,
                "the query's results were already consumed",
            ));
        };
        if let Some(batch) = reader.buffered.get(*cursor) {
            *cursor += 1;
            return Ok(Some(batch.clone()));
        }
        match receive(handle, reader).await? {
            Some(batch) => {
                reader.buffered.push_back(batch.clone());
                *cursor += 1;
                Ok(Some(batch))
            }
            None => Ok(None),
        }
    }

    /// Finish after `next` returned `None` (or, for a replayable result,
    /// whenever the read stops): the results of a live read count as
    /// delivered and their buffers are released.
    pub async fn complete(mut self) -> Result<QueryInfo, QueryError> {
        self.completed = true;
        match &mut self.source {
            ReadSource::Replay { handle, .. } => Ok(handle.info()),
            ReadSource::Live { handle, guard, .. } => {
                let rows = guard.as_ref().map_or(0, |reader| {
                    reader.buffered.iter().map(|b| b.num_rows()).sum()
                });
                match handle.complete_delivery(rows).await {
                    Ok(info) => {
                        **guard = None;
                        Ok(info)
                    }
                    Err(error) => {
                        self.completed = false;
                        Err(error)
                    }
                }
            }
        }
    }
}

impl Drop for BoundedRead {
    fn drop(&mut self) {
        if let (false, ReadSource::Live { handle, .. }) = (self.completed, &self.source) {
            handle.release_read();
        }
    }
}

/// What a result stream yields.
#[derive(Debug)]
pub enum StreamEvent {
    Batch(RecordBatch),
    /// Every batch was delivered and the query succeeded.
    Complete(Box<QueryInfo>),
    /// The query failed, was cancelled or ran out of time; any rows already
    /// yielded are not a valid result.
    Failed(QueryError),
}

/// A streaming read that takes a query's results. Dropping it before it
/// yields a terminal event cancels the query. A stream of a replayable result
/// reads the spool from a row offset instead; stopping it changes nothing.
#[derive(Debug)]
pub struct ResultStream {
    source: StreamSource,
    done: bool,
}

#[derive(Debug)]
enum StreamSource {
    Live {
        handle: Arc<QueryHandle>,
        reader: ResultReader,
    },
    Replay {
        handle: Arc<QueryHandle>,
        reader: SpoolReader,
        /// The first row read.
        offset: u64,
        /// When the result stops being readable, or the latest it can.
        deadline: Instant,
        /// The spool's: cancelled when the result is discarded, so a read
        /// waiting on a slow client stops too.
        cancel: CancellationToken,
    },
}

impl ResultStream {
    pub(crate) fn new(handle: &Arc<QueryHandle>) -> Result<Self, QueryError> {
        let mut guard = handle.claim(true)?;
        let reader = guard.take().ok_or_else(|| {
            QueryError::new(
                ErrorCode::ResultsConsumed,
                "the query's results were already consumed",
            )
        })?;
        Ok(Self {
            source: StreamSource::Live {
                handle: Arc::clone(handle),
                reader,
            },
            done: false,
        })
    }

    /// Stream a replayable result from row `offset`.
    pub(crate) fn replay(
        handle: &Arc<QueryHandle>,
        spool: &Arc<Spool>,
        offset: u64,
    ) -> Result<Self, QueryError> {
        handle.touch();
        let reader = spool.reader(offset)?;
        Ok(Self {
            source: StreamSource::Replay {
                handle: Arc::clone(handle),
                reader,
                offset,
                deadline: spool.read_deadline(handle.deadline),
                cancel: spool.stopped(),
            },
            done: false,
        })
    }

    fn handle(&self) -> &Arc<QueryHandle> {
        match &self.source {
            StreamSource::Live { handle, .. } | StreamSource::Replay { handle, .. } => handle,
        }
    }

    pub fn query_id(&self) -> String {
        self.handle().meta.id.to_string()
    }

    /// The first row this stream reads of a replayable result.
    pub fn replay_offset(&self) -> Option<u64> {
        match &self.source {
            StreamSource::Live { .. } => None,
            StreamSource::Replay { offset, .. } => Some(*offset),
        }
    }

    pub fn schema(&self) -> SchemaRef {
        Arc::clone(&self.handle().meta.schema)
    }

    pub(crate) fn memory_pool(&self) -> Arc<dyn MemoryPool> {
        self.handle().meta.memory.clone()
    }

    /// The query's race as its status reports it now, if it races.
    pub(crate) fn race(&self) -> Option<RaceInfo> {
        self.handle().race()
    }

    pub(crate) fn cancellation_token(&self) -> CancellationToken {
        match &self.source {
            StreamSource::Live { handle, .. } => handle.cancel.clone(),
            StreamSource::Replay { cancel, .. } => cancel.clone(),
        }
    }

    /// The query's end-to-end deadline; for a replayable result, when it
    /// stops being readable.
    pub fn deadline(&self) -> Instant {
        match &self.source {
            StreamSource::Live { handle, .. } => handle.deadline,
            StreamSource::Replay { deadline, .. } => *deadline,
        }
    }

    #[cfg(test)]
    fn live_channel_closed(&self) -> bool {
        match &self.source {
            StreamSource::Live { reader, .. } => reader.rx.is_closed(),
            StreamSource::Replay { .. } => true,
        }
    }

    /// The next event; `None` after a terminal event.
    pub async fn next(&mut self) -> Option<StreamEvent> {
        if self.done {
            return None;
        }
        let (handle, reader) = match &mut self.source {
            StreamSource::Replay { handle, reader, .. } => {
                return Some(match reader.next().await {
                    Ok(Some(batch)) => StreamEvent::Batch(batch),
                    Ok(None) => {
                        self.done = true;
                        StreamEvent::Complete(Box::new(handle.info()))
                    }
                    Err(error) => {
                        self.done = true;
                        StreamEvent::Failed(error)
                    }
                });
            }
            StreamSource::Live { handle, reader } => (handle, reader),
        };
        let next = if handle.cancel.is_cancelled() {
            Err(handle.terminal_error())
        } else if let Some(batch) = reader.buffered.pop_front() {
            Ok(Some(batch))
        } else {
            receive(handle, reader).await
        };
        Some(match next {
            Ok(Some(batch)) => {
                handle.record_delivered(batch.num_rows());
                StreamEvent::Batch(batch)
            }
            Ok(None) => {
                let completion = handle.complete_delivery(0).await;
                self.done = true;
                match completion {
                    Ok(info) => StreamEvent::Complete(Box::new(info)),
                    Err(error) => StreamEvent::Failed(error),
                }
            }
            Err(error) => {
                self.done = true;
                StreamEvent::Failed(error)
            }
        })
    }

    /// Stop reading and cancel the query with `error`; a replayed read just
    /// stops.
    pub fn abandon(mut self, error: QueryError) {
        self.done = true;
        if let StreamSource::Live { handle, .. } = &self.source {
            handle.cancel(error);
        }
    }

    /// Stop reading and fail the query with `error`, unless it already
    /// ended. Returns the error the query ended with. A replayed read leaves
    /// the query unchanged and returns the reason this read stopped: the
    /// result's failure, deletion or expiry when it has one.
    pub fn fail(mut self, error: QueryError) -> QueryError {
        self.done = true;
        match &self.source {
            StreamSource::Live { handle, .. } => {
                handle.fail(error);
                handle.terminal_error()
            }
            StreamSource::Replay { reader, .. } => match reader.spool().error() {
                Some(error) => error,
                None if error.code == ErrorCode::DeadlineExceeded => QueryError::new(
                    ErrorCode::QueryExpired,
                    "the replayable result expired before this read finished",
                ),
                None => error,
            },
        }
    }
}

impl Drop for ResultStream {
    fn drop(&mut self) {
        if let (false, StreamSource::Live { handle, .. }) = (self.done, &self.source) {
            handle.cancel(QueryError::new(
                ErrorCode::Cancelled,
                "the result stream was closed before the query completed",
            ));
        }
    }
}

#[cfg(test)]
mod history_tests {
    use super::*;
    use crate::catalog::StaticDirectory;
    use crate::engine::{EngineConfig, QueryEngine, QueryRequest};
    use crate::history::{HistoryConfig, Outcome};
    use crate::service::{Found, QueryRuntime, QueryService, ServiceConfig, SubmitRequest};
    use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};
    use datafusion::execution::runtime_env::RuntimeEnv;

    async fn manual_history_handle(
        directory: &tempfile::TempDir,
    ) -> (QueryHandle, crate::history::History) {
        let engine = QueryEngine::new(
            EngineConfig::default(),
            Arc::new(StaticDirectory::new().with_kind("generic")),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Arc::new(RuntimeEnv::default()),
        );
        let prepared = engine
            .prepare(&QueryRequest {
                sql: "SELECT 1".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        let history =
            crate::history::History::open(HistoryConfig::new(directory.path()), "history-seal", 1)
                .unwrap();
        let (_tx, rx) = mpsc::channel(1);
        let open = Arc::new(tokio::sync::Semaphore::new(1))
            .try_acquire_owned()
            .unwrap();
        let handle = QueryHandle::new(
            QueryMeta {
                id: QueryId::new("history-seal", &crate::service::new_instance_id()),
                kind: prepared.kind(),
                schema: prepared.schema(),
                bindings: prepared.bindings().to_vec(),
                routing: RoutingDecision {
                    requested: crate::service::ExecutionMode::Single,
                    mode: crate::service::Backend::Single,
                    reason: "history ordering test".into(),
                    estimate: None,
                    candidates: Vec::new(),
                    warnings: Vec::new(),
                    distribution: None,
                    admission: None,
                    topology: None,
                    join_order: None,
                    build: None,
                    partitions: None,
                    cpus: None,
                },
                estimate: prepared.estimate(),
                format: ResultFormat::Json,
                submitted_at: SystemTime::now(),
                timeout: Duration::from_secs(30),
                planning: Duration::ZERO,
                memory: Arc::clone(prepared.memory()),
            },
            Instant::now(),
            ResultReader::new(rx),
            None,
            open,
        );
        let recorder = history
            .begin(&handle.info(), prepared.physical_plan(), None)
            .await
            .unwrap();
        handle.attach_history(recorder);
        assert!(handle.start_running());
        (handle, history)
    }

    #[tokio::test]
    async fn settlement_after_a_progress_snapshot_keeps_the_terminal_outcome_publishable() {
        for (state, code, event, outcome) in [
            (
                QueryState::Cancelled,
                ErrorCode::Cancelled,
                EventKind::Cancelled,
                Outcome::Cancelled,
            ),
            (
                QueryState::Failed,
                ErrorCode::DeadlineExceeded,
                EventKind::Failed,
                Outcome::Failed,
            ),
            (
                QueryState::Expired,
                ErrorCode::QueryExpired,
                EventKind::Expired,
                Outcome::Expired,
            ),
        ] {
            let directory = tempfile::tempdir().unwrap();
            let (handle, history) = manual_history_handle(&directory).await;
            // Sequence the exact race: a running snapshot is recorded; another
            // caller ends the live query, but has not yet recorded its outcome.
            handle.record_history_with_observer(EventKind::Running, || {
                QueryHandle::end(
                    &mut handle.progress(),
                    state,
                    QueryError::new(code, "terminal transition between snapshot and seal"),
                );
            });
            assert!(handle.settled());
            handle.record_history(event.clone());
            history.flush().await.unwrap();
            let record = history.read(&handle.meta.id.to_string()).await.unwrap();
            assert_eq!(record.summary.outcome, outcome);
            assert_eq!(record.summary.error_code, Some(code));
            assert_eq!(record.summary.delivery, "discarded");
            assert!(!record.summary.owner_lost);
            assert!(record.events.iter().any(|entry| entry.kind == event));
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancellation_during_completion_sync_does_not_publish_success() {
        let dir = tempfile::tempdir().unwrap();
        let engine = QueryEngine::new(
            EngineConfig::default(),
            Arc::new(StaticDirectory::new().with_kind("generic")),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Arc::new(RuntimeEnv::default()),
        );
        let mut config = ServiceConfig::new("history-cancel");
        config.history = Some(HistoryConfig::new(dir.path()));
        let service = QueryService::new(
            engine,
            QueryRuntime::dedicated("history-cancel", 2).unwrap(),
            config,
        )
        .unwrap();
        let submitted = service
            .submit(SubmitRequest {
                query: QueryRequest {
                    sql: "SELECT 1".into(),
                    ..Default::default()
                },
                ..Default::default()
            })
            .await
            .unwrap();
        let handle = match service.inner.find(&submitted.query_id).unwrap() {
            Found::Live(handle) => handle,
            _ => panic!("unread query must be live"),
        };
        let mut read = service.result_stream(&submitted.query_id).unwrap();
        assert!(matches!(read.next().await, Some(StreamEvent::Batch(_))));
        // Wait for execution's acknowledged snapshot and channel closure, so
        // the pause targets delivery, not producer completion.
        tokio::time::timeout(Duration::from_secs(5), async {
            while !read.live_channel_closed() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let resume = service.history().unwrap().pause_for_test().await;
        let completion = tokio::spawn(async move { read.next().await });
        tokio::time::timeout(Duration::from_secs(5), async {
            while !handle.progress().finalizing {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        service.run_maintenance();
        assert!(
            matches!(
                service.inner.find(&submitted.query_id).unwrap(),
                Found::Live(_)
            ),
            "maintenance must not retire an unacknowledged completion"
        );
        completion.abort();
        assert!(completion.await.unwrap_err().is_cancelled());
        assert_eq!(handle.info().state, QueryState::Cancelled);
        assert_eq!(handle.info().results, DeliveryState::Discarded);
        resume.send(()).unwrap();
        service
            .flush_query_history(&submitted.query_id)
            .await
            .unwrap();
        let history = service.query_history(&submitted.query_id).await.unwrap();
        assert_eq!(history.summary.outcome, Outcome::Cancelled);
        assert_eq!(history.summary.delivery, "discarded");
        service.shutdown();
    }

    /// With durable history, submitting waits for the query's first record;
    /// `queued_ms` counts only the wait for a slot after it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn queue_time_starts_after_the_history_records_the_query() {
        let dir = tempfile::tempdir().unwrap();
        let engine = QueryEngine::new(
            EngineConfig::default(),
            Arc::new(StaticDirectory::new().with_kind("generic")),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Arc::new(RuntimeEnv::default()),
        );
        let mut config = ServiceConfig::new("history-queue");
        config.history = Some(HistoryConfig::new(dir.path()));
        let service = QueryService::new(
            engine,
            QueryRuntime::dedicated("history-queue", 2).unwrap(),
            config,
        )
        .unwrap();
        // Hold the history writer, so that submitting waits for it.
        let resume = service.history().unwrap().pause_for_test().await;
        let submitting = {
            let service = service.clone();
            tokio::spawn(async move {
                service
                    .submit(SubmitRequest {
                        query: QueryRequest {
                            sql: "SELECT 1".into(),
                            ..Default::default()
                        },
                        ..Default::default()
                    })
                    .await
            })
        };
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            !submitting.is_finished(),
            "submitting waits for the history"
        );
        let resumed = Instant::now();
        resume.send(()).unwrap();
        let submitted = submitting.await.unwrap().unwrap();
        let queued = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                match service.status(&submitted.query_id).unwrap().stats.queued_ms {
                    Some(queued) => break queued,
                    None => tokio::time::sleep(Duration::from_millis(1)).await,
                }
            }
        })
        .await
        .unwrap();
        // The queue clock started after the writer resumed, so it cannot
        // include the 200 ms the history held the submission.
        let since_resumed = ms(resumed.elapsed());
        assert!(
            queued <= since_resumed,
            "queued for {queued} ms, but the history resumed {since_resumed} ms ago"
        );
        service.shutdown();
    }

    fn sampling_service(directory: &tempfile::TempDir, node: &str, samples: bool) -> QueryService {
        let engine = QueryEngine::new(
            EngineConfig::default(),
            Arc::new(StaticDirectory::new().with_kind("generic")),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Arc::new(RuntimeEnv::default()),
        );
        let mut history = HistoryConfig::new(directory.path());
        history.samples =
            samples.then(|| crate::history::SeriesConfig::new(Duration::from_millis(100)));
        let mut config = ServiceConfig::new(node);
        config.history = Some(history);
        QueryService::new(engine, QueryRuntime::dedicated(node, 2).unwrap(), config).unwrap()
    }

    /// A query that asks for samples keeps its operators' counters, ending
    /// with the rows its root returned, in its history record; other
    /// queries keep none, and a node that keeps no samples refuses to take
    /// them.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sampled_queries_keep_their_operators_counters() {
        let directory = tempfile::tempdir().unwrap();
        let service = sampling_service(&directory, "history-series", true);
        let request = |history_samples| SubmitRequest {
            query: QueryRequest {
                sql: "SELECT x FROM (VALUES (1), (2), (3)) AS t(x) WHERE x > 1 ORDER BY x".into(),
                ..Default::default()
            },
            history_samples,
            ..Default::default()
        };
        let mut ids = Vec::new();
        for history_samples in [true, false] {
            let submitted = service.submit(request(history_samples)).await.unwrap();
            let mut read = service.result_stream(&submitted.query_id).unwrap();
            let mut rows = 0;
            loop {
                match read.next().await.expect("a terminal event") {
                    StreamEvent::Batch(batch) => rows += batch.num_rows(),
                    StreamEvent::Complete(_) => break,
                    StreamEvent::Failed(error) => panic!("{error:?}"),
                }
            }
            assert_eq!(rows, 2);
            service
                .flush_query_history(&submitted.query_id)
                .await
                .unwrap();
            ids.push(submitted.query_id);
        }

        let (id, outcome, block) = service.query_series(&ids[0]).await.unwrap();
        assert_eq!(
            (id.as_str(), outcome),
            (ids[0].as_str(), Outcome::Succeeded)
        );
        assert_eq!(block.version, crate::history::SERIES_VERSION);
        assert_eq!(block.status, crate::history::SeriesStatus::Sampled);
        assert_eq!(block.plans.len(), 1, "{block:?}");
        assert_eq!(block.plans[0].reason, "execution");
        assert!(!block.plans[0].nodes.is_empty(), "{block:?}");
        assert!(!block.samples.is_empty(), "{block:?}");
        assert!(block.footer.taken >= block.samples.len() as u64);
        // Each sample lists the counters that changed: replayed, they end
        // with the root's two rows.
        let mut rows = std::collections::BTreeMap::new();
        for sample in &block.samples {
            for op in &sample.ops {
                rows.insert(op.0, op.1);
            }
        }
        assert_eq!(rows.get(&0), Some(&Some(2)), "{block:?}");
        // The record keeps them, as the export reads them.
        let record = service.query_history(&ids[0]).await.unwrap();
        assert_eq!(record.series.as_ref(), Some(&block));

        // A query that did not ask keeps none.
        let error = service.query_series(&ids[1]).await.unwrap_err();
        assert_eq!(error.code, ErrorCode::QueryNotFound);
        assert!(service
            .query_history(&ids[1])
            .await
            .unwrap()
            .series
            .is_none());
        service.shutdown();

        let directory = tempfile::tempdir().unwrap();
        let service = sampling_service(&directory, "history-unsampled", false);
        let error = service.submit(request(true)).await.unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidRequest);
        assert!(
            error.message.contains("SQL_HISTORY_SAMPLE_INTERVAL_MS"),
            "{error:?}"
        );
        service.shutdown();
    }
}
