//! Opt-in time series of the operators a query's owner executes.
//!
//! A query submitted with `"history_samples": true`, on a node whose history
//! keeps samples ([`super::HistoryConfig::samples`]), has a task on the query
//! runtime read the cumulative counters of the operators its owner runs,
//! once per interval, while it executes. The samples stay in memory within
//! their byte budget and join the query's history record in its final
//! write, when the query settles, so they add no history write. A sample
//! that cannot be taken leaves a gap; sampling never fails the query.
//!
//! The owner observes only what it executes from the plan it holds. A
//! streaming plan's stages run inside DataFusion Distributed's coordinator,
//! from its own copy of the plan, and on pool members; a staged plan's run
//! as staged tasks. Those subtrees are listed as unobserved, with a reason.
//! Each staged task attempt samples its own plan where it runs and returns
//! its samples with its report ([`super::tasks`]), keyed by stage, task and
//! attempt. Each streaming task samples its own plan where it runs, and the
//! owner reads the samples from its member once execution ends
//! ([`super::stream_tasks`]), keyed by stage and task.

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use datafusion::execution::disk_manager::DiskManager;
use datafusion::execution::memory_pool::MemoryPool;
use datafusion::physical_plan::metrics::MetricsSet;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{DistributedExec, FlightSendMetrics, NetworkBoundaryExt};
use serde::{Deserialize, Serialize};
use tokio::time::MissedTickBehavior;

use super::stream_tasks::{StreamTaskMissing, StreamTaskSeries};
use super::tasks::{TaskMissing, TaskSeries};
use super::types::{now_ms, Outcome};
use crate::error::QueryError;
use crate::scales::ScalesExec;

/// The version of [`SeriesBlock`] and of its JSONL export. Version 2 adds
/// the samples of staged task attempts; version 3 those of streaming tasks,
/// as `task` lines of their own kind; version 4 the process's Lance reads
/// to each sample's node figures, and version 5 what the process's Lance
/// native pools hold and the exchange counters of operators that read other
/// tasks' output; version 6 what a streaming task sent to the tasks reading
/// its partitions. Their other lines are version 1's.
pub const SERIES_VERSION: u32 = 6;
/// The version of the block a task reports to its owner. Its shape is the
/// same in versions 2 to 6, but for the node figures versions 4 and 5 add,
/// version 5's exchange counters and version 6's sent counters, which owners
/// of earlier versions ignore. So members write 2, which owners of any of
/// these versions read, and owners read all five.
pub(super) const TASK_BLOCK_VERSION: u32 = 2;
pub(super) const MIN_INTERVAL: Duration = Duration::from_millis(100);
pub(super) const MAX_INTERVAL: Duration = Duration::from_secs(60);
/// The least byte budget a query's samples may have.
pub const MIN_SAMPLE_BYTES: usize = 4096;
/// Samples a query keeps, whatever their size.
const MAX_SAMPLES: usize = 4096;
/// Operators a query's samples count.
const MAX_OPERATORS: usize = 256;
/// Gaps a query keeps: past them, the last gap absorbs the next.
const MAX_GAPS: usize = 256;
/// The least time between two samples the export gives rates over: samples
/// are timed in whole milliseconds, so the rounding stays within a tenth.
const MIN_RATE_MS: u64 = 10;
/// Staged task attempts and streaming tasks whose samples a query keeps.
const MAX_TASKS: usize = 512;

/// How a node samples the queries that ask for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeriesConfig {
    /// How often a sampled query's operators are read. Sampling that takes
    /// more than 2% of it doubles it, up to a minute.
    pub interval: Duration,
    /// About the most a query's samples take in its history record: past
    /// it, every other sample is dropped and the stride doubles.
    pub max_bytes: usize,
}

impl SeriesConfig {
    pub fn new(interval: Duration) -> Self {
        Self {
            interval,
            max_bytes: 128 * 1024,
        }
    }

    pub(super) fn validate(&self, max_record_bytes: usize) -> Result<(), QueryError> {
        if self.interval < MIN_INTERVAL
            || self.interval > MAX_INTERVAL
            || self.max_bytes < MIN_SAMPLE_BYTES
            || self.max_bytes > max_record_bytes / 2
        {
            return Err(QueryError::invalid_request(
                "invalid SQL history samples: the interval (SQL_HISTORY_SAMPLE_INTERVAL_MS) \
                 must be between 100 ms and 60 s, and the sample bytes \
                 (SQL_HISTORY_SAMPLE_BYTES) between 4 KiB and half the history record limit \
                 (SQL_HISTORY_RECORD_BYTES)",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeriesStatus {
    /// Every sample taken is kept, or every `stride`-th.
    Sampled,
    /// Some samples could not be taken (see `gaps`).
    Truncated,
    /// The history record's bound removed the samples.
    Shed,
}

/// A query's samples, as its history record keeps them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeriesBlock {
    pub version: u32,
    pub status: SeriesStatus,
    /// The interval asked for, and the one sampling ended with.
    pub requested_interval_ms: u64,
    pub interval_ms: u64,
    /// One sample in `stride` is kept, and the last.
    pub stride: u64,
    pub plans: Vec<SeriesPlan>,
    pub samples: Vec<Sample>,
    pub gaps: Vec<Gap>,
    pub unobserved: Vec<Unobserved>,
    pub footer: Footer,
    /// The staged task attempts the owner dispatched, in the order their
    /// reports (or failures) came, each with its own samples.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tasks: Vec<TaskSeries>,
    /// The streaming tasks the owner registered with pool members, each
    /// with the samples its member took. A binary that predates them
    /// ignores the field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub streaming: Vec<StreamTaskSeries>,
}

/// The operators one revision of the samples observes. Operator ids are the
/// ids of the history record's plan graphs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeriesPlan {
    pub revision: u32,
    pub reason: String,
    pub at_ms: u64,
    pub nodes: Vec<SeriesNode>,
    pub edges: Vec<Edge>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeriesNode {
    pub id: usize,
    pub operator: String,
    pub children: Vec<usize>,
    /// Whether the owner runs it from this plan, so its counters move.
    pub observed: bool,
}

/// `[parent, input, child, role]`: what flows into input `input` of
/// `parent` is the output of `child`, so the edge's samples are the child's.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Edge(pub usize, pub usize, pub usize, pub EdgeRole);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeRole {
    Input,
    /// The side a join collects first.
    Build,
    /// The side a join streams against what it collected.
    Probe,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sample {
    pub revision: u32,
    /// Since the query was submitted, on the owner's monotonic clock.
    pub at_ms: u64,
    /// The owner's wall clock, as history events record it.
    pub wall_ms: u64,
    /// The sequence of the query's last history event when it was taken.
    pub event_seq: u64,
    /// What taking it cost.
    pub cost_us: u64,
    pub node: NodeSample,
    /// The operators whose counters changed since the previous sample kept
    /// (all of them in a revision's first).
    pub ops: Vec<OpSample>,
    /// The operators reading other tasks' output whose exchange counters
    /// changed since the previous sample kept (all of them in a revision's
    /// first); absent before version 5.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exchanges: Vec<ExchangeSample>,
    /// What the task sent to the tasks reading its partitions so far: only
    /// in a streaming task's samples; absent before version 6.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sent: Option<SentSample>,
}

/// `[id, rows, bytes, batches, compute_ns, spilled_bytes]`, cumulative:
/// output rows, bytes and batches, compute time and bytes spilled. Null
/// when the operator does not count it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpSample(
    pub usize,
    pub Option<u64>,
    pub Option<u64>,
    pub Option<u64>,
    pub Option<u64>,
    pub Option<u64>,
);

impl OpSample {
    fn same_counts(&self, other: &Self) -> bool {
        (self.1, self.2, self.3, self.4, self.5) == (other.1, other.2, other.3, other.4, other.5)
    }
}

/// `[id, bytes, uncompressed_bytes, decode_ns, first_wait_ns, wait_ns,
/// paused_ns]`, cumulative, of an operator that reads other tasks' output
/// over the network (DataFusion Distributed's network shuffle, coalesce and
/// broadcast): the bytes it received as sent and without body compression,
/// the time it took to decode them (decompression included), the time until
/// each of its inputs sent a first message, the time it then waited for
/// later ones, and the time it stopped reading because its connection's
/// budget was full. Summed over its partitions and inputs; partitions read
/// on the same member count nothing. Null when the operator does not count
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExchangeSample(
    pub usize,
    pub Option<u64>,
    pub Option<u64>,
    pub Option<u64>,
    pub Option<u64>,
    pub Option<u64>,
    pub Option<u64>,
);

impl ExchangeSample {
    fn same_counts(&self, other: &Self) -> bool {
        (self.1, self.2, self.3, self.4, self.5, self.6)
            == (other.1, other.2, other.3, other.4, other.5, other.6)
    }
}

/// `[bytes, encode_ns, wait_ns]`, cumulative, of a streaming task sending
/// its partitions to the tasks that read them over the network (DataFusion
/// Distributed's Arrow Flight), over every request for them: the encoded
/// bytes it handed to the network, the time it spent encoding them (without
/// the time its plan took to produce their batches), and the time encoded
/// messages waited for memory before they were queued and for room in the
/// queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SentSample(pub u64, pub u64, pub u64);

/// The owner process and node when a sample was taken: shared by every
/// query on the node, not this query's alone, except `query_reserved_bytes`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeSample {
    /// The process's CPU time.
    pub cpu_ns: Option<u64>,
    /// The process's resident memory (Linux).
    pub rss_bytes: Option<u64>,
    /// The node's operator memory pool.
    pub pool_reserved_bytes: Option<u64>,
    /// This query's part of it.
    pub query_reserved_bytes: Option<u64>,
    /// What the process's Lance native pools hold; absent before version 5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_reserved_bytes: Option<u64>,
    /// The node's spill files.
    pub spill_bytes: Option<u64>,
    /// The process's Lance reads so far; absent before version 4.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lance: Option<LanceReads>,
}

/// What every Lance reader of the process has read so far, as Lance's I/O
/// schedulers count it: shared by every query in the process. The times are
/// summed over reads, so concurrent reads count more time than passed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanceReads {
    /// Bytes readers asked for, before nearby ranges were merged and large
    /// ones split.
    pub requested_bytes: u64,
    /// Bytes read from storage.
    pub read_bytes: u64,
    /// Bytes read for requests whose readers had stopped waiting for them
    /// (read-ahead a scan no longer wanted).
    pub discarded_bytes: u64,
    /// Reads from storage by size: at most 64 KiB, at most 1 MiB, at most
    /// 8 MiB, and larger.
    pub reads_by_size: [u64; 4],
    /// Time reads waited to be issued: for an I/O slot, the read-ahead
    /// budget and reads of higher priority.
    pub queue_ns: u64,
    /// Time reads then waited for native memory.
    pub reserve_ns: u64,
    /// Time reads then took in storage, retries included.
    pub read_ns: u64,
}

impl LanceReads {
    /// The process's totals now.
    pub(crate) fn now() -> Self {
        let detail = lance_io::scheduler::read_detail_counters();
        Self {
            requested_bytes: detail.requested_bytes,
            read_bytes: lance_io::scheduler::bytes_read_counter(),
            discarded_bytes: detail.discarded_bytes,
            reads_by_size: detail.reads_by_size,
            queue_ns: detail.queue_nanos,
            reserve_ns: detail.reserve_nanos,
            read_ns: detail.read_nanos,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gap {
    pub from_ms: u64,
    pub to_ms: u64,
    pub reason: GapReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GapReason {
    /// The sample came more than twice the interval after the previous one.
    Late,
    /// Reading the counters failed, and the sample was skipped.
    Failed,
}

/// A subtree of the plan whose counters the owner does not see move.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Unobserved {
    pub id: usize,
    pub reason: UnobservedReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnobservedReason {
    /// A streaming plan's stages: DataFusion Distributed's coordinator runs
    /// the head stage from its own copy, and pool members run the others.
    StreamingStages,
    /// A stage below a network boundary, which runs as remote tasks.
    RemoteTasks,
    /// A staged plan's stages, which run as staged tasks.
    StagedTasks,
    /// Operators past the bound on sampled operators.
    OperatorLimit,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Footer {
    /// Samples taken, including those not kept and those that failed.
    pub taken: u64,
    pub failed: u64,
    /// Times the samples kept were halved to fit their budget, and times the
    /// interval doubled because sampling took more than 2% of it.
    pub decimations: u32,
    pub backoffs: u32,
    /// Time spent sampling, and the longest sample.
    pub sampling_ns: u64,
    pub max_sample_ns: u64,
    /// Staged task attempts and streaming tasks not kept: past 512 of
    /// them, or once the record was settled.
    #[serde(default)]
    pub tasks_dropped: u64,
}

impl SeriesBlock {
    pub(super) fn new(config: &SeriesConfig) -> Self {
        Self {
            version: SERIES_VERSION,
            status: SeriesStatus::Sampled,
            requested_interval_ms: millis(config.interval),
            interval_ms: millis(config.interval),
            stride: 1,
            plans: Vec::new(),
            samples: Vec::new(),
            gaps: Vec::new(),
            unobserved: Vec::new(),
            footer: Footer::default(),
            tasks: Vec::new(),
            streaming: Vec::new(),
        }
    }

    /// Make the block smaller for a history record over its bound: the
    /// tasks' samples first, staged and streaming (halved, then dropped,
    /// then the task lines), then the owner's: halve them, then drop them,
    /// then the plans. False once nothing is left.
    pub(crate) fn shed(&mut self) -> bool {
        if self.shed_tasks() {
            return true;
        }
        if decimate(self) {
            return true;
        }
        if !self.samples.is_empty() || !self.gaps.is_empty() {
            self.samples.clear();
            self.gaps.clear();
            self.status = SeriesStatus::Shed;
        } else if !self.plans.is_empty() || !self.unobserved.is_empty() {
            self.plans.clear();
            self.unobserved.clear();
            self.status = SeriesStatus::Shed;
        } else {
            return false;
        }
        true
    }

    /// Shed the tasks' samples, staged and streaming: halve the largest
    /// task's, else drop every task's samples, else the task lines. False
    /// when there are none.
    fn shed_tasks(&mut self) -> bool {
        if let Some(largest) = self
            .tasks
            .iter_mut()
            .filter_map(|task| task.series.as_mut())
            .chain(
                self.streaming
                    .iter_mut()
                    .filter_map(|task| task.series.as_mut()),
            )
            .filter(|series| !series.samples.is_empty())
            .max_by_key(|series| series.samples.len())
        {
            if decimate(largest) {
                return true;
            }
        }
        let sampled = self.tasks.iter().any(|task| task.series.is_some())
            || self.streaming.iter().any(|task| task.series.is_some());
        if sampled {
            for task in &mut self.tasks {
                if task.series.take().is_some() {
                    task.missing = Some(TaskMissing::Shed);
                }
            }
            for task in &mut self.streaming {
                if task.series.take().is_some() {
                    task.missing = Some(StreamTaskMissing::Shed);
                }
            }
            return true;
        }
        let count = self.tasks.len() + self.streaming.len();
        if count == 0 {
            return false;
        }
        self.footer.tasks_dropped = self.footer.tasks_dropped.saturating_add(count as u64);
        self.tasks.clear();
        self.streaming.clear();
        true
    }

    /// The JSONL export: a header, the plans, the samples and gaps in time
    /// order, each staged task attempt's line with its own plan, samples and
    /// gaps, then each streaming task's (`"kind": "streaming"`), and a
    /// footer. With `deltas`, each sample also carries each operator's
    /// change since the previous sample of its revision (of its attempt, for
    /// a task's), flagged when a gap lies between them.
    pub fn lines(&self, query_id: &str, outcome: Outcome, deltas: bool) -> Vec<serde_json::Value> {
        let export = SeriesExport {
            deltas,
            ..SeriesExport::default()
        };
        self.export(query_id, outcome, export)
    }

    /// As [`SeriesBlock::lines`]. With `rates`, each sample also carries
    /// the time since the sample before (`elapsed_ms`), each operator's
    /// rates over it (per second, and its compute time per elapsed time)
    /// when its change is known, and the node's: CPU time per elapsed time,
    /// and the process's Lance reads per second and their waits per elapsed
    /// time. Rates need [`MIN_RATE_MS`] between the two samples.
    pub fn export(
        &self,
        query_id: &str,
        outcome: Outcome,
        export: SeriesExport,
    ) -> Vec<serde_json::Value> {
        let mut lines = self.owner_lines(query_id, export);
        for task in &self.tasks {
            lines.extend(task.lines(export));
        }
        for task in &self.streaming {
            lines.extend(task.lines(export));
        }
        let mut footer = serde_json::to_value(&self.footer).unwrap_or_default();
        footer["type"] = serde_json::json!("footer");
        footer["kept"] = serde_json::json!(self.samples.len());
        footer["unobserved"] = serde_json::to_value(&self.unobserved).unwrap_or_default();
        footer["tasks"] = serde_json::json!(self.tasks.len() + self.streaming.len());
        footer["streaming_tasks"] = serde_json::json!(self.streaming.len());
        footer["outcome"] = serde_json::json!(outcome);
        lines.push(footer);
        lines
    }

    /// The header, plans, samples and gaps, without the footer.
    pub(super) fn owner_lines(
        &self,
        query_id: &str,
        export: SeriesExport,
    ) -> Vec<serde_json::Value> {
        use serde_json::json;
        let mut lines = vec![json!({
            "type": "header",
            "version": self.version,
            "query_id": query_id,
            "clock": "owner_monotonic_ms_since_submit",
            "task_clock": "member_monotonic_ms_since_task_start",
            "status": self.status,
            "requested_interval_ms": self.requested_interval_ms,
            "interval_ms": self.interval_ms,
            "stride": self.stride,
            "ops": ["id", "rows", "bytes", "batches", "compute_ns", "spilled_bytes"],
            "exchanges": [
                "id",
                "bytes",
                "uncompressed_bytes",
                "decode_ns",
                "first_wait_ns",
                "wait_ns",
                "paused_ns"
            ],
            "sent": ["bytes", "encode_ns", "wait_ns"],
        })];
        for plan in &self.plans {
            let mut line = serde_json::to_value(plan).unwrap_or_default();
            line["type"] = json!("plan");
            lines.push(line);
        }
        let mut gaps = self.gaps.iter().peekable();
        let mut current: BTreeMap<usize, OpSample> = BTreeMap::new();
        let mut current_exchanges: BTreeMap<usize, ExchangeSample> = BTreeMap::new();
        let mut previous: Option<&Sample> = None;
        for sample in &self.samples {
            // Gaps in order of their start: a gap starts at a sample (or
            // is a failed sample's instant) and ends at a later one.
            while let Some(gap) = gaps.next_if(|gap| gap.from_ms < sample.at_ms) {
                let mut line = serde_json::to_value(gap).unwrap_or_default();
                line["type"] = json!("gap");
                lines.push(line);
            }
            let mut line = serde_json::to_value(sample).unwrap_or_default();
            line["type"] = json!("sample");
            if export.deltas || export.rates {
                let same_revision = previous.is_some_and(|last| last.revision == sample.revision);
                if !same_revision {
                    current.clear();
                    current_exchanges.clear();
                }
                let elapsed_ms = previous.map(|last| sample.at_ms.saturating_sub(last.at_ms));
                // Too close to the sample before, the rates would be off.
                let rated_ms = elapsed_ms.filter(|&elapsed| elapsed >= MIN_RATE_MS);
                let mut changes = Vec::new();
                let mut rates = Vec::new();
                for op in &sample.ops {
                    if let Some(before) = current.get(&op.0).filter(|_| same_revision) {
                        changes.push(json!([
                            op.0,
                            difference(op.1, before.1),
                            difference(op.2, before.2),
                            difference(op.3, before.3),
                            difference(op.4, before.4),
                            difference(op.5, before.5),
                        ]));
                        if let Some(elapsed) = rated_ms {
                            rates.push(json!([
                                op.0,
                                per_second(op.1, before.1, elapsed),
                                per_second(op.2, before.2, elapsed),
                                per_second(op.3, before.3, elapsed),
                                busy(op.4, before.4, elapsed),
                                per_second(op.5, before.5, elapsed),
                            ]));
                        }
                    }
                    current.insert(op.0, *op);
                }
                let mut exchange_changes = Vec::new();
                let mut exchange_rates = Vec::new();
                for exchange in &sample.exchanges {
                    let before = current_exchanges.get(&exchange.0).filter(|_| same_revision);
                    if let Some(before) = before {
                        exchange_changes.push(json!([
                            exchange.0,
                            difference(exchange.1, before.1),
                            difference(exchange.2, before.2),
                            difference(exchange.3, before.3),
                            difference(exchange.4, before.4),
                            difference(exchange.5, before.5),
                            difference(exchange.6, before.6),
                        ]));
                        if let Some(elapsed) = rated_ms {
                            exchange_rates.push(json!([
                                exchange.0,
                                per_second(exchange.1, before.1, elapsed),
                                per_second(exchange.2, before.2, elapsed),
                                busy(exchange.3, before.3, elapsed),
                                busy(exchange.4, before.4, elapsed),
                                busy(exchange.5, before.5, elapsed),
                                busy(exchange.6, before.6, elapsed),
                            ]));
                        }
                    }
                    current_exchanges.insert(exchange.0, *exchange);
                }
                let across_gap = previous.is_some_and(|last| {
                    self.gaps
                        .iter()
                        .any(|gap| gap.overlaps(last.at_ms, sample.at_ms))
                });
                // Only samples that list exchanges give theirs.
                let exchanged = !sample.exchanges.is_empty();
                // A streaming task's samples give what it sent, against the
                // sample before.
                let sent = sample.sent.map(|now| {
                    let then = previous
                        .filter(|_| same_revision)
                        .and_then(|last| last.sent);
                    (now, then)
                });
                if export.deltas {
                    line["deltas"] = json!(changes);
                    if exchanged {
                        line["exchange_deltas"] = json!(exchange_changes);
                    }
                    if let Some((now, then)) = sent {
                        line["sent_deltas"] = match then {
                            Some(then) => json!([
                                difference(Some(now.0), Some(then.0)),
                                difference(Some(now.1), Some(then.1)),
                                difference(Some(now.2), Some(then.2)),
                            ]),
                            None => serde_json::Value::Null,
                        };
                    }
                }
                if export.rates {
                    line["elapsed_ms"] = json!(elapsed_ms);
                    line["rates"] = json!(rates);
                    if exchanged {
                        line["exchange_rates"] = json!(exchange_rates);
                    }
                    if let Some((now, then)) = sent {
                        line["sent_rates"] = match (then, rated_ms) {
                            (Some(then), Some(elapsed)) => json!([
                                per_second(Some(now.0), Some(then.0), elapsed),
                                busy(Some(now.1), Some(then.1), elapsed),
                                busy(Some(now.2), Some(then.2), elapsed),
                            ]),
                            _ => serde_json::Value::Null,
                        };
                    }
                    line["node_rates"] = match (previous, rated_ms) {
                        (Some(last), Some(elapsed)) => {
                            node_rates(&sample.node, &last.node, elapsed)
                        }
                        _ => serde_json::Value::Null,
                    };
                }
                line["across_gap"] = json!(across_gap);
            }
            lines.push(line);
            previous = Some(sample);
        }
        for gap in gaps {
            let mut line = serde_json::to_value(gap).unwrap_or_default();
            line["type"] = json!("gap");
            lines.push(line);
        }
        lines
    }
}

impl Gap {
    /// Whether the gap lies (partly) between two samples taken at
    /// `from_ms` and `to_ms`. A failed sample's gap is an instant.
    fn overlaps(&self, from_ms: u64, to_ms: u64) -> bool {
        if self.from_ms == self.to_ms {
            from_ms <= self.from_ms && self.from_ms <= to_ms
        } else {
            self.from_ms < to_ms && self.to_ms > from_ms
        }
    }
}

/// The change of a counter per second over `elapsed_ms`, to the thousandth.
fn per_second(after: Option<u64>, before: Option<u64>, elapsed_ms: u64) -> Option<f64> {
    let change = i128::from(after?) - i128::from(before?);
    Some(thousandths(change as f64 * 1000.0 / elapsed_ms as f64))
}

/// The change of a time counter per elapsed time over `elapsed_ms`, to the
/// thousandth: how many threads (or reads) it kept busy on average.
fn busy(after_ns: Option<u64>, before_ns: Option<u64>, elapsed_ms: u64) -> Option<f64> {
    let change = i128::from(after_ns?) - i128::from(before_ns?);
    Some(thousandths(change as f64 / (elapsed_ms as f64 * 1e6)))
}

fn thousandths(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

/// The node's rates between two of its figures `elapsed_ms` apart: its
/// process's CPU time per elapsed time, and its Lance reads per second and
/// their waits per elapsed time (the reads waiting on average). Memory and
/// spill figures are levels, not counters: the samples give them.
fn node_rates(after: &NodeSample, before: &NodeSample, elapsed_ms: u64) -> serde_json::Value {
    use serde_json::json;
    let lance = after.lance.zip(before.lance).map(|(now, then)| {
        let reads = |lance: &LanceReads| lance.reads_by_size.iter().sum::<u64>();
        let rate = |now: u64, then: u64| per_second(Some(now), Some(then), elapsed_ms);
        let waiting = |now: u64, then: u64| busy(Some(now), Some(then), elapsed_ms);
        json!({
            "requested_bytes": rate(now.requested_bytes, then.requested_bytes),
            "read_bytes": rate(now.read_bytes, then.read_bytes),
            "discarded_bytes": rate(now.discarded_bytes, then.discarded_bytes),
            "reads": rate(reads(&now), reads(&then)),
            "queue": waiting(now.queue_ns, then.queue_ns),
            "reserve": waiting(now.reserve_ns, then.reserve_ns),
            "read": waiting(now.read_ns, then.read_ns),
        })
    });
    json!({
        "cpu": busy(after.cpu_ns, before.cpu_ns, elapsed_ms),
        "lance": lance,
    })
}

fn difference(after: Option<u64>, before: Option<u64>) -> Option<i64> {
    i64::try_from(i128::from(after?) - i128::from(before?)).ok()
}

/// Drop every other sample, keeping the last and each revision's last, and
/// carry a dropped sample's changes into the next kept one, so the counters
/// at every kept sample stay exact. Gives whether a sample was dropped; when
/// none can be, nothing changes.
fn decimate(block: &mut SeriesBlock) -> bool {
    let count = block.samples.len();
    let droppable = (0..count).any(|index| {
        !(count - 1 - index).is_multiple_of(2)
            && block.samples[index + 1].revision == block.samples[index].revision
    });
    if !droppable {
        return false;
    }
    let samples = std::mem::take(&mut block.samples);
    let revisions: Vec<u32> = samples.iter().map(|sample| sample.revision).collect();
    let mut kept = Vec::with_capacity(count / 2 + 1);
    let mut carried: Option<Sample> = None;
    for (index, mut sample) in samples.into_iter().enumerate() {
        if let Some(dropped) = carried.take() {
            for op in dropped.ops {
                if let Err(at) = sample.ops.binary_search_by_key(&op.0, |op| op.0) {
                    sample.ops.insert(at, op);
                }
            }
            for exchange in dropped.exchanges {
                let kept = &mut sample.exchanges;
                if let Err(at) = kept.binary_search_by_key(&exchange.0, |exchange| exchange.0) {
                    kept.insert(at, exchange);
                }
            }
        }
        let last_of_revision = revisions
            .get(index + 1)
            .is_none_or(|next| *next != sample.revision);
        if (count - 1 - index).is_multiple_of(2) || last_of_revision {
            kept.push(sample);
        } else {
            carried = Some(sample);
        }
    }
    block.samples = kept;
    block.stride = block.stride.saturating_mul(2);
    block.footer.decimations = block.footer.decimations.saturating_add(1);
    true
}

fn millis(duration: Duration) -> u64 {
    duration.as_millis().min(u128::from(u64::MAX)) as u64
}

/// Add `gap`, merged into the last when they touch, or when the gaps
/// reached their bound; gives the bytes it added.
fn push_gap(gaps: &mut Vec<Gap>, gap: Gap) -> usize {
    let full = gaps.len() >= MAX_GAPS;
    if let Some(last) = gaps.last_mut() {
        let touching = last.reason == gap.reason && gap.from_ms <= last.to_ms;
        if touching || full {
            last.to_ms = last.to_ms.max(gap.to_ms);
            if gap.reason == GapReason::Failed {
                last.reason = GapReason::Failed;
            }
            return 0;
        }
    }
    let bytes = serialized_bytes(&gap);
    gaps.push(gap);
    bytes
}

fn nanos(duration: Duration) -> u64 {
    duration.as_nanos().min(u128::from(u64::MAX)) as u64
}

fn serialized_bytes(value: &impl Serialize) -> usize {
    // One separator besides the value itself.
    serde_json::to_vec(value).map_or(0, |bytes| bytes.len()) + 1
}

/// What the JSONL export adds to each sample (see [`SeriesBlock::export`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SeriesExport {
    /// Each operator's change since the sample before.
    pub deltas: bool,
    /// The time since the sample before, and the operators' and the node's
    /// rates over it.
    pub rates: bool,
}

/// What the node reports beside the operators: the process's CPU time,
/// resident memory and Lance reads, what the node's pool, the query's view
/// of it and the process's Lance native pools hold, and the node's spill
/// files.
pub(crate) struct Probe {
    node: Option<Arc<dyn MemoryPool>>,
    query: Arc<dyn MemoryPool>,
    disk: Arc<DiskManager>,
    sent: Option<Arc<FlightSendMetrics>>,
}

impl Probe {
    pub(crate) fn new(
        node: Arc<dyn MemoryPool>,
        query: Arc<dyn MemoryPool>,
        disk: Arc<DiskManager>,
    ) -> Self {
        Self::with_optional_node(Some(node), query, disk)
    }

    /// Without `node`, the node's pool is not reported.
    pub(super) fn with_optional_node(
        node: Option<Arc<dyn MemoryPool>>,
        query: Arc<dyn MemoryPool>,
        disk: Arc<DiskManager>,
    ) -> Self {
        Self {
            node,
            query,
            disk,
            sent: None,
        }
    }

    /// Also report what `sent` counts: a streaming task's sending of its
    /// partitions.
    pub(super) fn with_sent(mut self, sent: Option<Arc<FlightSendMetrics>>) -> Self {
        self.sent = sent;
        self
    }

    fn sent(&self) -> Option<SentSample> {
        self.sent.as_ref().map(|sent| {
            SentSample(
                sent.bytes_sent() as u64,
                sent.encode_time_nanos() as u64,
                sent.send_wait_time_nanos() as u64,
            )
        })
    }

    fn read(&self) -> NodeSample {
        NodeSample {
            cpu_ns: process_cpu_ns(),
            rss_bytes: resident_bytes(),
            pool_reserved_bytes: self.node.as_ref().map(|node| node.reserved() as u64),
            query_reserved_bytes: Some(self.query.reserved() as u64),
            native_reserved_bytes: Some(crate::resources::native_reserved_bytes()),
            spill_bytes: Some(self.disk.used_disk_space()),
            lance: Some(LanceReads::now()),
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn process_cpu_ns() -> Option<u64> {
    let now = rustix::time::clock_gettime(rustix::time::ClockId::ProcessCPUTime);
    u64::try_from(now.tv_sec)
        .ok()?
        .checked_mul(1_000_000_000)?
        .checked_add(u64::try_from(now.tv_nsec).ok()?)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn process_cpu_ns() -> Option<u64> {
    None
}

#[cfg(target_os = "linux")]
fn resident_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmRSS:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
}

#[cfg(not(target_os = "linux"))]
fn resident_bytes() -> Option<u64> {
    None
}

/// One walk of the plan, in the pre-order of the history's plan graphs.
#[derive(Default)]
struct Walked {
    nodes: Vec<SeriesNode>,
    edges: Vec<Edge>,
    unobserved: Vec<Unobserved>,
    ops: Vec<OpSample>,
    exchanges: Vec<ExchangeSample>,
    sampled: usize,
}

/// The total of an operator's metrics named `name`, whatever their kind.
/// `MetricsSet::sum_by_name` leaves out DataFusion's typed counters (such as
/// `output_bytes` and `output_batches`) and custom metrics (such as the bytes
/// DataFusion Distributed counts), so it finds none of them.
fn total(metrics: &MetricsSet, name: &str) -> Option<u64> {
    let mut found = None;
    for value in metrics.iter().map(|metric| metric.value()) {
        if value.name() == name {
            let total = found.get_or_insert(0_u64);
            *total = total.saturating_add(value.as_usize() as u64);
        }
    }
    found
}

fn walk(plan: &Arc<dyn ExecutionPlan>, max_nodes: usize) -> Walked {
    fn visit(
        plan: &Arc<dyn ExecutionPlan>,
        observed: bool,
        walked: &mut Walked,
        max_nodes: usize,
    ) -> Option<usize> {
        if walked.nodes.len() >= max_nodes {
            return None;
        }
        let id = walked.nodes.len();
        let mut counted = observed;
        if observed && walked.sampled >= MAX_OPERATORS {
            if walked.sampled == MAX_OPERATORS {
                walked.unobserved.push(Unobserved {
                    id,
                    reason: UnobservedReason::OperatorLimit,
                });
                walked.sampled += 1;
            }
            counted = false;
        }
        if counted {
            walked.sampled += 1;
            if let Some(metrics) = plan.metrics() {
                walked.ops.push(OpSample(
                    id,
                    metrics.output_rows().map(|rows| rows as u64),
                    total(&metrics, "output_bytes"),
                    total(&metrics, "output_batches"),
                    metrics.elapsed_compute().map(|nanos| nanos as u64),
                    metrics.spilled_bytes().map(|bytes| bytes as u64),
                ));
                // DataFusion Distributed's readers of other tasks' output
                // count what they received, decoded and waited for.
                if plan.as_network_boundary().is_some() {
                    walked.exchanges.push(ExchangeSample(
                        id,
                        total(&metrics, "bytes_transferred"),
                        total(&metrics, "bytes_uncompressed"),
                        total(&metrics, "decode_time"),
                        total(&metrics, "receive_start_time"),
                        total(&metrics, "receive_wait_time"),
                        total(&metrics, "receive_paused_time"),
                    ));
                }
            }
        }
        walked.nodes.push(SeriesNode {
            id,
            operator: plan.name().chars().take(128).collect(),
            children: Vec::new(),
            observed: counted,
        });
        // The subtrees the owner does not run from this plan.
        let hidden = if !observed {
            None
        } else if plan.downcast_ref::<DistributedExec>().is_some() {
            Some(UnobservedReason::StreamingStages)
        } else if plan.downcast_ref::<ScalesExec>().is_some() {
            Some(UnobservedReason::StagedTasks)
        } else if plan.as_network_boundary().is_some() {
            Some(UnobservedReason::RemoteTasks)
        } else {
            None
        };
        let joins = matches!(
            plan.name(),
            "HashJoinExec" | "NestedLoopJoinExec" | "CrossJoinExec"
        );
        for (input, child) in plan.children().into_iter().enumerate() {
            let child_id = walked.nodes.len();
            if let Some(reason) = hidden.filter(|_| child_id < max_nodes) {
                walked.unobserved.push(Unobserved {
                    id: child_id,
                    reason,
                });
            }
            let Some(child_id) = visit(child, observed && hidden.is_none(), walked, max_nodes)
            else {
                break;
            };
            walked.nodes[id].children.push(child_id);
            let role = match (joins, input) {
                (true, 0) => EdgeRole::Build,
                (true, 1) => EdgeRole::Probe,
                _ => EdgeRole::Input,
            };
            walked.edges.push(Edge(id, input, child_id, role));
        }
        Some(id)
    }
    let mut walked = Walked::default();
    visit(plan, true, &mut walked, max_nodes);
    walked
}

/// A query's samples while it runs.
pub(crate) struct Series {
    config: SeriesConfig,
    /// The bound on the history's plan graphs, which operator ids follow.
    max_nodes: usize,
    /// When the query was submitted: samples are timed from it.
    submitted: Instant,
    /// The sequence of the query's last history event.
    events: Arc<AtomicU64>,
    state: Mutex<State>,
}

struct State {
    block: SeriesBlock,
    /// About what `block`'s plans and samples take serialized.
    bytes: usize,
    /// The counters each operator had in the last sample kept.
    last: BTreeMap<usize, OpSample>,
    /// The exchange counters each reader of other tasks' output had in the
    /// last sample kept.
    last_exchanges: BTreeMap<usize, ExchangeSample>,
    previous: Option<Instant>,
    interval: Duration,
    /// Set when the sampler stops: only its last sample is taken after.
    closing: bool,
    /// Set once the sampler took its last sample: no sample is taken after.
    done: bool,
    /// Set once the block is given to the query's final record: no task is
    /// kept after. Tasks are kept after sampling stops, since the owner
    /// reads the members' samples of a streaming query's tasks once its
    /// execution ended.
    closed: bool,
    /// Why the plan sampled is the one that executes.
    reason: String,
    /// About what the staged tasks' samples take serialized.
    task_bytes: usize,
}

impl Series {
    pub(crate) fn new(
        config: SeriesConfig,
        max_nodes: usize,
        submitted: Instant,
        events: Arc<AtomicU64>,
    ) -> Self {
        Self {
            config,
            max_nodes,
            submitted,
            events,
            state: Mutex::new(State {
                block: SeriesBlock::new(&config),
                bytes: 0,
                last: BTreeMap::new(),
                last_exchanges: BTreeMap::new(),
                previous: None,
                interval: config.interval,
                closing: false,
                done: false,
                closed: false,
                reason: String::new(),
                task_bytes: 0,
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }

    fn interval(&self) -> Duration {
        self.lock().interval
    }

    /// The samples so far.
    pub(crate) fn block(&self) -> SeriesBlock {
        self.lock().block.clone()
    }

    /// What each staged task attempt and streaming task of the query
    /// samples where it runs.
    pub(crate) fn task_sampling(&self) -> super::tasks::TaskSampling {
        super::tasks::TaskSampling::new(&self.config, self.max_nodes)
    }

    /// Milliseconds since the query was submitted, the samples' clock.
    pub(crate) fn since_submit_ms(&self) -> u64 {
        millis(self.submitted.elapsed())
    }

    /// Keep a staged task attempt within the tasks' budget, as much again
    /// as the owner's samples take (`SQL_HISTORY_SAMPLE_BYTES`): an attempt
    /// whose samples do not fit is kept with fewer, or with none, and one
    /// that does not fit even so is counted as dropped. Attempts are kept
    /// until the block is closed, also after sampling stops.
    pub(crate) fn add_task(&self, mut task: TaskSeries) {
        let mut state = self.lock();
        if state.closed || state.block.tasks.len() + state.block.streaming.len() >= MAX_TASKS {
            state.block.footer.tasks_dropped = state.block.footer.tasks_dropped.saturating_add(1);
            return;
        }
        let room = self.config.max_bytes.saturating_sub(state.task_bytes);
        let mut bytes = serialized_bytes(&task);
        while bytes > room {
            match task.series.as_mut().map(SeriesBlock::shed) {
                Some(true) => {}
                Some(false) => {
                    task.series = None;
                    task.missing = Some(TaskMissing::OwnerBudget);
                }
                None => {
                    state.block.footer.tasks_dropped =
                        state.block.footer.tasks_dropped.saturating_add(1);
                    return;
                }
            }
            bytes = serialized_bytes(&task);
        }
        state.task_bytes = state.task_bytes.saturating_add(bytes);
        state.block.tasks.push(task);
    }

    /// Keep a streaming task within the same budget as the staged task
    /// attempts, as [`Series::add_task`] keeps them.
    pub(crate) fn add_stream_task(&self, mut task: StreamTaskSeries) {
        let mut state = self.lock();
        if state.closed || state.block.tasks.len() + state.block.streaming.len() >= MAX_TASKS {
            state.block.footer.tasks_dropped = state.block.footer.tasks_dropped.saturating_add(1);
            return;
        }
        let room = self.config.max_bytes.saturating_sub(state.task_bytes);
        let mut bytes = serialized_bytes(&task);
        while bytes > room {
            match task.series.as_mut().map(SeriesBlock::shed) {
                Some(true) => {}
                Some(false) => {
                    task.series = None;
                    task.missing = Some(StreamTaskMissing::OwnerBudget);
                }
                None => {
                    state.block.footer.tasks_dropped =
                        state.block.footer.tasks_dropped.saturating_add(1);
                    return;
                }
            }
            bytes = serialized_bytes(&task);
        }
        state.task_bytes = state.task_bytes.saturating_add(bytes);
        state.block.streaming.push(task);
    }

    /// Read the counters of `plan`'s operators that the owner runs. `last`
    /// is the sample taken when execution ends, which is always kept.
    fn sample(&self, plan: &Arc<dyn ExecutionPlan>, probe: &Probe, last: bool) {
        let started = Instant::now();
        let walked = catch_unwind(AssertUnwindSafe(|| walk(plan, self.max_nodes)));
        let node = catch_unwind(AssertUnwindSafe(|| probe.read())).unwrap_or_default();
        let sent = catch_unwind(AssertUnwindSafe(|| probe.sent())).unwrap_or_default();
        let cost = started.elapsed();
        let at_ms = millis(started.saturating_duration_since(self.submitted));
        let mut state = self.lock();
        if state.done || (state.closing && !last) {
            return;
        }
        let state = &mut *state;
        let footer = &mut state.block.footer;
        footer.taken = footer.taken.saturating_add(1);
        footer.sampling_ns = footer.sampling_ns.saturating_add(nanos(cost));
        footer.max_sample_ns = footer.max_sample_ns.max(nanos(cost));
        let taken = footer.taken;
        if let Some(previous) = state.previous.replace(started) {
            if started.saturating_duration_since(previous) > state.interval * 2 {
                let gap = Gap {
                    from_ms: millis(previous.saturating_duration_since(self.submitted)),
                    to_ms: at_ms,
                    reason: GapReason::Late,
                };
                state.bytes += push_gap(&mut state.block.gaps, gap);
            }
        }
        let walked = match walked {
            Ok(walked) => walked,
            Err(_) => {
                state.block.footer.failed = state.block.footer.failed.saturating_add(1);
                state.block.status = SeriesStatus::Truncated;
                let gap = Gap {
                    from_ms: at_ms,
                    to_ms: at_ms,
                    reason: GapReason::Failed,
                };
                state.bytes += push_gap(&mut state.block.gaps, gap);
                return;
            }
        };
        if state.block.plans.is_empty() {
            let plan = SeriesPlan {
                revision: 1,
                reason: state.reason.clone(),
                at_ms,
                nodes: walked.nodes,
                edges: walked.edges,
            };
            state.bytes += serialized_bytes(&plan) + serialized_bytes(&walked.unobserved);
            state.block.plans.push(plan);
            state.block.unobserved = walked.unobserved;
        }
        if !last && !(taken - 1).is_multiple_of(state.block.stride) {
            return;
        }
        let first = state.last.is_empty();
        let ops: Vec<OpSample> = walked
            .ops
            .into_iter()
            .filter(|op| first || state.last.get(&op.0).is_none_or(|was| !was.same_counts(op)))
            .collect();
        for op in &ops {
            state.last.insert(op.0, *op);
        }
        let exchanges: Vec<ExchangeSample> = walked
            .exchanges
            .into_iter()
            .filter(|exchange| {
                first
                    || state
                        .last_exchanges
                        .get(&exchange.0)
                        .is_none_or(|was| !was.same_counts(exchange))
            })
            .collect();
        for exchange in &exchanges {
            state.last_exchanges.insert(exchange.0, *exchange);
        }
        let sample = Sample {
            revision: 1,
            at_ms,
            wall_ms: now_ms(),
            event_seq: self.events.load(Ordering::Acquire),
            cost_us: cost.as_micros().min(u128::from(u64::MAX)) as u64,
            node,
            ops,
            exchanges,
            sent,
        };
        state.bytes += serialized_bytes(&sample);
        state.block.samples.push(sample);
        while state.bytes > self.config.max_bytes || state.block.samples.len() > MAX_SAMPLES {
            if !decimate(&mut state.block) {
                break;
            }
            state.bytes = state
                .block
                .plans
                .iter()
                .map(serialized_bytes)
                .sum::<usize>()
                + serialized_bytes(&state.block.unobserved)
                + state
                    .block
                    .samples
                    .iter()
                    .map(serialized_bytes)
                    .sum::<usize>()
                + state.block.gaps.iter().map(serialized_bytes).sum::<usize>();
        }
        if cost * 50 > state.interval && state.interval < MAX_INTERVAL {
            state.interval = (state.interval * 2).min(MAX_INTERVAL);
            state.block.interval_ms = millis(state.interval);
            state.block.footer.backoffs = state.block.footer.backoffs.saturating_add(1);
        }
    }

    /// Stop sampling; samples taken after are ignored.
    fn finish(&self) {
        self.lock().done = true;
    }

    /// Stop sampling and give the samples, for the query's final record.
    pub(crate) fn close(&self) -> SeriesBlock {
        let mut state = self.lock();
        state.done = true;
        state.closed = true;
        state.block.clone()
    }
}

/// Samples a query's plan while it executes. Dropping it takes the last
/// sample, from the counters execution left, and stops sampling.
pub(crate) struct Sampler {
    series: Arc<Series>,
    plan: Weak<dyn ExecutionPlan>,
    probe: Arc<Probe>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl Sampler {
    /// Sample `plan`, which executes for `reason`, on the current runtime.
    /// The sampler holds the plan weakly: it never keeps an operator's state
    /// alive.
    pub(crate) fn start(
        series: Arc<Series>,
        plan: &Arc<dyn ExecutionPlan>,
        probe: Probe,
        reason: String,
    ) -> Self {
        Self::start_with(series, plan, probe, reason, false)
    }

    /// As [`Sampler::start`], with the first sample one interval from now,
    /// so a plan that ends sooner is sampled once, when it ends.
    pub(crate) fn start_after_interval(
        series: Arc<Series>,
        plan: &Arc<dyn ExecutionPlan>,
        probe: Probe,
        reason: String,
    ) -> Self {
        Self::start_with(series, plan, probe, reason, true)
    }

    fn start_with(
        series: Arc<Series>,
        plan: &Arc<dyn ExecutionPlan>,
        probe: Probe,
        reason: String,
        delay_first: bool,
    ) -> Self {
        series.lock().reason = reason;
        let plan = Arc::downgrade(plan);
        let probe = Arc::new(probe);
        let task = tokio::spawn(run(
            Arc::clone(&series),
            Weak::clone(&plan),
            Arc::clone(&probe),
            delay_first,
        ));
        Self {
            series,
            plan,
            probe,
            task: Some(task),
        }
    }

    /// Whether it samples, and the plan it samples is still held by what
    /// executes it.
    pub(crate) fn plan_alive(&self) -> bool {
        self.task.is_some() && self.plan.strong_count() > 0
    }

    pub(crate) fn stop(&mut self) {
        let Some(task) = self.task.take() else {
            return;
        };
        task.abort();
        self.series.lock().closing = true;
        if let Some(plan) = self.plan.upgrade() {
            self.series.sample(&plan, &self.probe, true);
        }
        self.series.finish();
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.stop();
    }
}

async fn run(
    series: Arc<Series>,
    plan: Weak<dyn ExecutionPlan>,
    probe: Arc<Probe>,
    delay_first: bool,
) {
    let mut interval = series.interval();
    let mut ticker = if delay_first {
        tokio::time::interval_at(tokio::time::Instant::now() + interval, interval)
    } else {
        tokio::time::interval(interval)
    };
    ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        ticker.tick().await;
        let Some(plan) = plan.upgrade() else {
            return;
        };
        series.sample(&plan, &probe, false);
        drop(plan);
        let next = series.interval();
        if next != interval {
            interval = next;
            ticker = tokio::time::interval_at(tokio::time::Instant::now() + interval, interval);
            ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_task_sent_is_exported_with_deltas_and_rates() {
        use serde_json::json;

        let mut block = SeriesBlock::new(&SeriesConfig::new(Duration::from_millis(100)));
        block.samples = vec![
            Sample {
                sent: Some(SentSample(0, 0, 0)),
                ..sample(0, &[(0, 1)])
            },
            Sample {
                sent: Some(SentSample(4000, 10_000_000, 50_000_000)),
                ..sample(100, &[(0, 2)])
            },
            // Too soon after the sample before for rates.
            Sample {
                sent: Some(SentSample(5000, 10_000_000, 50_000_000)),
                ..sample(105, &[(0, 3)])
            },
        ];
        // An owner's sample has none, and writes none.
        let written = serde_json::to_value(sample(0, &[(0, 1)])).unwrap();
        assert!(written.get("sent").is_none(), "{written}");
        let export = SeriesExport {
            deltas: true,
            rates: true,
        };
        let lines = block.export("node.instance.query", Outcome::Succeeded, export);
        assert_eq!(lines[0]["sent"], json!(["bytes", "encode_ns", "wait_ns"]));
        let samples: Vec<_> = lines
            .iter()
            .filter(|line| line["type"] == "sample")
            .collect();
        assert_eq!(samples[0]["sent"], json!([0, 0, 0]));
        assert!(samples[0]["sent_deltas"].is_null(), "{}", samples[0]);
        assert!(samples[0]["sent_rates"].is_null(), "{}", samples[0]);
        assert_eq!(
            samples[1]["sent_deltas"],
            json!([4000, 10_000_000, 50_000_000])
        );
        // 4000 bytes in 100 ms, encoding a tenth of it and waiting half.
        assert_eq!(samples[1]["sent_rates"], json!([40000.0, 0.1, 0.5]));
        assert_eq!(samples[2]["sent_deltas"], json!([1000, 0, 0]));
        assert!(samples[2]["sent_rates"].is_null(), "{}", samples[2]);
        // Without deltas or rates, a sample gives only its counters.
        let plain = block.export(
            "node.instance.query",
            Outcome::Succeeded,
            SeriesExport::default(),
        );
        let plain: Vec<_> = plain
            .iter()
            .filter(|line| line["type"] == "sample")
            .collect();
        assert_eq!(plain[1]["sent"], json!([4000, 10_000_000, 50_000_000]));
        assert!(plain[1].get("sent_deltas").is_none(), "{}", plain[1]);
        assert!(plain[1].get("sent_rates").is_none(), "{}", plain[1]);
    }

    #[test]
    fn operator_totals_count_every_kind_of_metric() {
        use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder};
        use datafusion_distributed::BytesCounterMetric;

        let set = ExecutionPlanMetricsSet::new();
        MetricBuilder::new(&set).output_bytes(0).add(300);
        MetricBuilder::new(&set).output_bytes(1).add(200);
        MetricBuilder::new(&set).output_batches(1).add(4);
        MetricBuilder::new(&set).counter("bytes_read", 0).add(7);
        MetricBuilder::new(&set)
            .subset_time("decode_time", 0)
            .add_duration(Duration::from_nanos(9));
        let mut metrics = set.clone_inner();
        metrics.push(BytesCounterMetric::new_metric("bytes_transferred", 40));
        metrics.push(BytesCounterMetric::new_metric("bytes_transferred", 2));
        // What DataFusion's own lookup by name misses.
        assert!(metrics.sum_by_name("output_bytes").is_none());
        assert!(metrics.sum_by_name("bytes_transferred").is_none());
        assert_eq!(total(&metrics, "output_bytes"), Some(500));
        assert_eq!(total(&metrics, "output_batches"), Some(4));
        assert_eq!(total(&metrics, "bytes_read"), Some(7));
        assert_eq!(total(&metrics, "decode_time"), Some(9));
        assert_eq!(total(&metrics, "bytes_transferred"), Some(42));
        assert_eq!(total(&metrics, "spilled_bytes"), None);
    }

    fn sample(at_ms: u64, ops: &[(usize, u64)]) -> Sample {
        Sample {
            revision: 1,
            at_ms,
            wall_ms: at_ms,
            event_seq: 1,
            cost_us: 1,
            node: NodeSample::default(),
            ops: ops
                .iter()
                .map(|&(id, rows)| OpSample(id, Some(rows), None, None, Some(rows * 10), None))
                .collect(),
            exchanges: Vec::new(),
            sent: None,
        }
    }

    /// Each operator's rows as of each sample, from the changes the samples
    /// list.
    fn replay(samples: &[Sample]) -> Vec<(u64, BTreeMap<usize, u64>)> {
        let mut current = BTreeMap::new();
        samples
            .iter()
            .map(|sample| {
                for op in &sample.ops {
                    current.insert(op.0, op.1.unwrap());
                }
                (sample.at_ms, current.clone())
            })
            .collect()
    }

    #[test]
    fn decimation_keeps_the_counters_of_every_sample_kept() {
        let mut block = SeriesBlock::new(&SeriesConfig::new(Duration::from_secs(1)));
        // Operator 0 changes in every sample, 1 in the second only, 2 in the
        // fourth only.
        block.samples = vec![
            sample(0, &[(0, 1), (1, 1), (2, 1)]),
            sample(1, &[(0, 2), (1, 5)]),
            sample(2, &[(0, 3)]),
            sample(3, &[(0, 4), (2, 7)]),
            sample(4, &[(0, 5)]),
            sample(5, &[(0, 6)]),
        ];
        let before = replay(&block.samples);
        decimate(&mut block);
        assert_eq!(block.stride, 2);
        assert_eq!(block.footer.decimations, 1);
        let kept: Vec<u64> = block.samples.iter().map(|sample| sample.at_ms).collect();
        assert_eq!(kept, [1, 3, 5]);
        let after = replay(&block.samples);
        for (at_ms, counters) in &after {
            let (_, expected) = before.iter().find(|(at, _)| at == at_ms).unwrap();
            assert_eq!(counters, expected, "at {at_ms}");
        }
        // The dropped first sample's operators moved to the second, which
        // now lists them all.
        assert_eq!(
            block.samples[0]
                .ops
                .iter()
                .map(|op| op.0)
                .collect::<Vec<_>>(),
            [0, 1, 2]
        );
        // Two samples become the last.
        block.samples.truncate(2);
        decimate(&mut block);
        assert_eq!(block.samples.len(), 1);
        assert_eq!(block.samples[0].at_ms, 3);
        assert_eq!(block.samples[0].ops.len(), 3);
    }

    #[test]
    fn shedding_halves_then_empties_then_drops_the_plans() {
        let mut block = SeriesBlock::new(&SeriesConfig::new(Duration::from_secs(1)));
        block.plans.push(SeriesPlan {
            revision: 1,
            reason: "execution".into(),
            at_ms: 0,
            nodes: Vec::new(),
            edges: Vec::new(),
        });
        block.samples = (0..4).map(|at| sample(at, &[(0, at)])).collect();
        assert!(block.shed());
        assert_eq!(block.samples.len(), 2);
        assert_eq!(block.status, SeriesStatus::Sampled);
        while block.samples.len() > 1 {
            assert!(block.shed());
        }
        assert!(block.shed());
        assert!(block.samples.is_empty());
        assert_eq!(block.status, SeriesStatus::Shed);
        assert!(block.shed());
        assert!(block.plans.is_empty());
        assert!(!block.shed());
    }

    #[test]
    fn shedding_ends_when_no_sample_can_be_dropped() {
        let mut block = SeriesBlock::new(&SeriesConfig::new(Duration::from_secs(1)));
        // Each sample is the last of its revision, so none can be dropped.
        block.samples = (0..3)
            .map(|at| Sample {
                revision: at as u32 + 1,
                ..sample(at, &[(0, at)])
            })
            .collect();
        assert!(!decimate(&mut block));
        assert_eq!(
            (block.samples.len(), block.stride, block.footer.decimations),
            (3, 1, 0)
        );
        assert!(block.shed());
        assert!(block.samples.is_empty());
        assert_eq!(block.status, SeriesStatus::Shed);
    }

    #[test]
    fn merged_and_failed_gaps_mark_every_change_they_span() {
        let mut block = SeriesBlock::new(&SeriesConfig::new(Duration::from_millis(100)));
        block.samples = [0, 100, 400, 700, 800, 1000]
            .into_iter()
            .enumerate()
            .map(|(index, at)| sample(at, &[(0, index as u64 + 1)]))
            .collect();
        // Two late ticks in a row merge; a sample failed at 900.
        let gap = |from_ms, to_ms, reason| Gap {
            from_ms,
            to_ms,
            reason,
        };
        push_gap(&mut block.gaps, gap(100, 400, GapReason::Late));
        push_gap(&mut block.gaps, gap(400, 700, GapReason::Late));
        push_gap(&mut block.gaps, gap(900, 900, GapReason::Failed));
        assert_eq!(block.gaps.len(), 2);
        let lines = block.lines("node.instance.query", Outcome::Succeeded, true);
        let kinds: Vec<&str> = lines
            .iter()
            .map(|line| line["type"].as_str().unwrap())
            .collect();
        assert_eq!(
            kinds,
            [
                "header", "sample", "sample", "gap", "sample", "sample", "sample", "gap", "sample",
                "footer"
            ]
        );
        let across: Vec<bool> = lines
            .iter()
            .filter(|line| line["type"] == "sample")
            .map(|line| line["across_gap"].as_bool().unwrap())
            .collect();
        assert_eq!(across, [false, false, true, true, false, true]);
    }

    #[test]
    fn the_export_orders_samples_and_gaps_and_gives_changes() {
        let mut block = SeriesBlock::new(&SeriesConfig::new(Duration::from_millis(100)));
        block.samples = vec![
            sample(0, &[(0, 1), (1, 1)]),
            sample(100, &[(0, 3)]),
            sample(400, &[(0, 4), (1, 2)]),
        ];
        block.gaps.push(Gap {
            from_ms: 100,
            to_ms: 400,
            reason: GapReason::Late,
        });
        let lines = block.lines("node.instance.query", Outcome::Succeeded, true);
        let kinds: Vec<&str> = lines
            .iter()
            .map(|line| line["type"].as_str().unwrap())
            .collect();
        assert_eq!(
            kinds,
            ["header", "sample", "sample", "gap", "sample", "footer"]
        );
        assert_eq!(lines[0]["version"], SERIES_VERSION);
        assert_eq!(lines[1]["deltas"], serde_json::json!([]));
        assert_eq!(
            lines[2]["deltas"],
            serde_json::json!([[0, 2, null, null, 20, null]])
        );
        assert_eq!(lines[2]["across_gap"], false);
        assert_eq!(
            lines[4]["deltas"],
            serde_json::json!([[0, 1, null, null, 10, null], [1, 1, null, null, 10, null]])
        );
        assert_eq!(lines[4]["across_gap"], true);
        assert_eq!(lines[5]["kept"], 3);
        assert_eq!(lines[5]["outcome"], "succeeded");
        // Unknown counters are null, never zero.
        assert_eq!(
            lines[1]["ops"][0],
            serde_json::json!([0, 1, null, null, 10, null])
        );
    }

    #[test]
    fn rates_divide_each_change_by_the_time_since_the_sample_before() {
        let mut block = SeriesBlock::new(&SeriesConfig::new(Duration::from_millis(100)));
        let node = |cpu_ns: u64, read_bytes: u64, queue_ns: u64| NodeSample {
            cpu_ns: Some(cpu_ns),
            rss_bytes: Some(1 << 20),
            lance: Some(LanceReads {
                read_bytes,
                reads_by_size: [read_bytes / 1024, 0, 0, 0],
                queue_ns,
                ..LanceReads::default()
            }),
            ..NodeSample::default()
        };
        block.samples = vec![
            Sample {
                node: node(0, 0, 0),
                ..sample(0, &[(0, 1), (1, 1)])
            },
            Sample {
                node: node(150_000_000, 4096, 50_000_000),
                ..sample(100, &[(0, 3)])
            },
            Sample {
                node: node(450_000_000, 4096, 50_000_000),
                ..sample(400, &[(0, 4), (1, 2)])
            },
            // Planned again: its operators' counters start over.
            Sample {
                revision: 2,
                node: node(650_000_000, 8192, 50_000_000),
                ..sample(500, &[(0, 1)])
            },
        ];
        let export = SeriesExport {
            deltas: false,
            rates: true,
        };
        let lines = block.export("node.instance.query", Outcome::Succeeded, export);
        let samples: Vec<&serde_json::Value> = lines
            .iter()
            .filter(|line| line["type"] == "sample")
            .collect();
        assert_eq!(samples.len(), 4);
        // Nothing before the first sample, and no deltas unless asked.
        assert_eq!(samples[0]["elapsed_ms"], serde_json::Value::Null);
        assert_eq!(samples[0]["rates"], serde_json::json!([]));
        assert_eq!(samples[0]["node_rates"], serde_json::Value::Null);
        assert!(samples[0].get("deltas").is_none());
        // Two rows and 20 ns of compute in 100 ms.
        assert_eq!(samples[1]["elapsed_ms"], 100);
        assert_eq!(
            samples[1]["rates"],
            serde_json::json!([[0, 20.0, null, null, 0.0, null]])
        );
        assert_eq!(
            samples[1]["node_rates"],
            serde_json::json!({
                "cpu": 1.5,
                "lance": {
                    "requested_bytes": 0.0, "read_bytes": 40960.0, "discarded_bytes": 0.0,
                    "reads": 40.0, "queue": 0.5, "reserve": 0.0, "read": 0.0,
                },
            })
        );
        // Over 300 ms, across nothing missing.
        assert_eq!(samples[2]["elapsed_ms"], 300);
        assert_eq!(
            samples[2]["rates"],
            serde_json::json!([
                [0, 3.333, null, null, 0.0, null],
                [1, 3.333, null, null, 0.0, null]
            ])
        );
        assert_eq!(samples[2]["node_rates"]["cpu"], 1.0);
        assert_eq!(samples[2]["node_rates"]["lance"]["read_bytes"], 0.0);
        assert_eq!(samples[2]["across_gap"], false);
        // A new revision has no operator rates yet; the node's go on.
        assert_eq!(samples[3]["elapsed_ms"], 100);
        assert_eq!(samples[3]["rates"], serde_json::json!([]));
        assert_eq!(samples[3]["node_rates"]["cpu"], 2.0);
        assert_eq!(samples[3]["node_rates"]["lance"]["read_bytes"], 40960.0);
        // A sample taken a few milliseconds after the one before has no
        // rates: whole milliseconds would make them off.
        let mut close = block.clone();
        close.samples.push(Sample {
            revision: 2,
            node: node(660_000_000, 8192, 50_000_000),
            ..sample(505, &[(0, 2)])
        });
        let lines = close.export("node.instance.query", Outcome::Succeeded, export);
        let last = &lines[lines.len() - 2];
        assert_eq!(last["elapsed_ms"], 5);
        assert_eq!(last["rates"], serde_json::json!([]));
        assert_eq!(last["node_rates"], serde_json::Value::Null);
        // Deltas and rates together.
        let both = block.export(
            "node.instance.query",
            Outcome::Succeeded,
            SeriesExport {
                deltas: true,
                rates: true,
            },
        );
        assert_eq!(
            both[2]["deltas"],
            serde_json::json!([[0, 2, null, null, 20, null]])
        );
        assert_eq!(both[2]["rates"], samples[1]["rates"]);
        // Without Lance reads (version 3), the node's CPU rate alone.
        let mut earlier = block.clone();
        for sample in &mut earlier.samples {
            sample.node.lance = None;
        }
        let lines = earlier.export("node.instance.query", Outcome::Succeeded, export);
        assert_eq!(
            lines[2]["node_rates"],
            serde_json::json!({"cpu": 1.5, "lance": null})
        );
        // `lines` gives what it gave before: deltas, and no rates.
        let plain = block.lines("node.instance.query", Outcome::Succeeded, true);
        assert!(plain[2].get("rates").is_none() && plain[2].get("elapsed_ms").is_none());
        assert_eq!(plain[2]["deltas"], both[2]["deltas"]);
    }

    #[test]
    fn exchange_counters_are_kept_and_exported_like_the_operators() {
        let exchange = |bytes: u64, wait_ns: u64| {
            ExchangeSample(
                3,
                Some(bytes),
                Some(bytes * 2),
                Some(bytes),
                Some(1_000_000),
                Some(wait_ns),
                Some(0),
            )
        };
        let mut block = SeriesBlock::new(&SeriesConfig::new(Duration::from_millis(100)));
        block.samples = vec![
            Sample {
                exchanges: vec![exchange(0, 0)],
                ..sample(0, &[(0, 1)])
            },
            // Unchanged, so not listed.
            sample(100, &[(0, 2)]),
            Sample {
                exchanges: vec![exchange(1000, 50_000_000)],
                ..sample(200, &[(0, 3)])
            },
            Sample {
                exchanges: vec![exchange(3000, 150_000_000)],
                ..sample(300, &[(0, 4)])
            },
        ];
        // A sample without them writes none.
        let written = serde_json::to_value(&block.samples[1]).unwrap();
        assert!(written.get("exchanges").is_none(), "{written}");
        let both = SeriesExport {
            deltas: true,
            rates: true,
        };
        let lines = block.export("node.instance.query", Outcome::Succeeded, both);
        assert_eq!(
            lines[0]["exchanges"],
            serde_json::json!([
                "id",
                "bytes",
                "uncompressed_bytes",
                "decode_ns",
                "first_wait_ns",
                "wait_ns",
                "paused_ns"
            ])
        );
        // The first lists them, with nothing before; the second none.
        assert_eq!(
            lines[1]["exchanges"],
            serde_json::json!([[3, 0, 0, 0, 1000000, 0, 0]])
        );
        assert_eq!(lines[1]["exchange_deltas"], serde_json::json!([]));
        assert_eq!(lines[1]["exchange_rates"], serde_json::json!([]));
        assert!(
            lines[2].get("exchange_deltas").is_none() && lines[2].get("exchange_rates").is_none()
        );
        // Changes since the sample that last listed them, over the time
        // since the sample before: they did not change in between.
        assert_eq!(
            lines[3]["exchange_deltas"],
            serde_json::json!([[3, 1000, 2000, 1000, 0, 50000000, 0]])
        );
        assert_eq!(
            lines[3]["exchange_rates"],
            serde_json::json!([[3, 10000.0, 20000.0, 0.0, 0.0, 0.5, 0.0]])
        );
        assert_eq!(
            lines[4]["exchange_rates"],
            serde_json::json!([[3, 20000.0, 40000.0, 0.0, 0.0, 1.0, 0.0]])
        );
        // Dropping a sample carries its counters into the next one kept.
        assert!(decimate(&mut block));
        assert_eq!(block.samples.len(), 2);
        assert_eq!(block.samples[0].exchanges, vec![exchange(0, 0)]);
        assert_eq!(
            block.samples[1].exchanges,
            vec![exchange(3000, 150_000_000)]
        );
    }

    #[test]
    fn node_figures_read_the_process_lance_reads() {
        // Version 3's node figures have none, and read the same.
        let earlier = r#"{"cpu_ns":1,"rss_bytes":2,"pool_reserved_bytes":3,"query_reserved_bytes":4,"spill_bytes":5}"#;
        let node: NodeSample = serde_json::from_str(earlier).unwrap();
        assert_eq!(node.lance, None);
        assert_eq!(node.native_reserved_bytes, None);
        assert_eq!(node.spill_bytes, Some(5));
        assert_eq!(serde_json::to_string(&node).unwrap(), earlier);
        // A sample reads them, and they only grow.
        let pool: Arc<dyn MemoryPool> = Arc::new(
            datafusion::execution::memory_pool::GreedyMemoryPool::new(1 << 20),
        );
        let disk = Arc::new(
            datafusion::execution::disk_manager::DiskManagerBuilder::default()
                .with_mode(datafusion::execution::disk_manager::DiskManagerMode::Disabled)
                .build()
                .unwrap(),
        );
        let probe = Probe::new(Arc::clone(&pool), pool, disk);
        assert!(probe.read().native_reserved_bytes.is_some());
        let first = probe.read().lance.unwrap();
        let second = probe.read().lance.unwrap();
        assert!(second.requested_bytes >= first.requested_bytes);
        assert!(second.read_bytes >= first.read_bytes);
        assert!(second.discarded_bytes >= first.discarded_bytes);
        assert!(second
            .reads_by_size
            .iter()
            .zip(first.reads_by_size)
            .all(|(later, earlier)| *later >= earlier));
        assert!(second.queue_ns >= first.queue_ns);
        assert!(second.reserve_ns >= first.reserve_ns);
        assert!(second.read_ns >= first.read_ns);
        let written = serde_json::to_value(NodeSample {
            lance: Some(second),
            ..NodeSample::default()
        })
        .unwrap();
        assert_eq!(
            written["lance"]["read_bytes"], second.read_bytes,
            "{written}"
        );
        assert_eq!(
            written["lance"]["reads_by_size"].as_array().unwrap().len(),
            4
        );
    }

    #[test]
    fn settings_are_bounded() {
        let config = SeriesConfig::new(Duration::from_secs(1));
        assert!(config.validate(256 * 1024).is_ok());
        for config in [
            SeriesConfig::new(Duration::from_millis(99)),
            SeriesConfig::new(Duration::from_secs(61)),
            SeriesConfig {
                max_bytes: 4095,
                ..config
            },
            SeriesConfig {
                max_bytes: 128 * 1024 + 1,
                ..config
            },
        ] {
            assert!(config.validate(256 * 1024).is_err(), "{config:?}");
        }
    }

    #[test]
    fn gaps_merge_when_they_touch_and_stay_bounded() {
        let gap = |from_ms, to_ms, reason| Gap {
            from_ms,
            to_ms,
            reason,
        };
        let mut gaps = Vec::new();
        assert!(push_gap(&mut gaps, gap(0, 300, GapReason::Late)) > 0);
        assert_eq!(push_gap(&mut gaps, gap(300, 700, GapReason::Late)), 0);
        assert!(push_gap(&mut gaps, gap(900, 900, GapReason::Failed)) > 0);
        assert_eq!(
            gaps,
            [
                gap(0, 700, GapReason::Late),
                gap(900, 900, GapReason::Failed)
            ]
        );
        // Alternating reasons never touch: past the bound, the last gap
        // absorbs the rest, failed if any of them failed.
        let end = 1000 + 10 * (2 * MAX_GAPS as u64 - 1);
        for at in (1000..=end).step_by(10) {
            let reason = if at % 20 == 0 {
                GapReason::Failed
            } else {
                GapReason::Late
            };
            push_gap(&mut gaps, gap(at, at, reason));
        }
        assert_eq!(gaps.len(), MAX_GAPS);
        let last = gaps.last().unwrap();
        assert_eq!((last.to_ms, last.reason), (end, GapReason::Failed));
    }

    #[test]
    fn tasks_are_kept_after_sampling_stops_until_the_block_closes() {
        let config = SeriesConfig::new(Duration::from_secs(1));
        let series = Series::new(config, 64, Instant::now(), Arc::new(AtomicU64::new(0)));
        // The owner's sampler stops when execution ends; it reads the
        // members' samples of a streaming query's tasks after that.
        series.finish();
        series.add_stream_task(StreamTaskSeries::new(
            1,
            0,
            2,
            true,
            0,
            1,
            StreamTaskMissing::NotCollected,
        ));
        series.add_task(TaskSeries::new(0, 0, 1, true, 0, 1));
        let block = series.close();
        assert_eq!(block.streaming.len(), 1);
        assert_eq!(block.tasks.len(), 1);
        assert_eq!(block.footer.tasks_dropped, 0);
        // Closed, it keeps no more.
        series.add_stream_task(StreamTaskSeries::new(
            1,
            1,
            2,
            true,
            0,
            1,
            StreamTaskMissing::NotCollected,
        ));
        let settled = series.close();
        assert_eq!(settled.streaming, block.streaming);
        assert_eq!(settled.footer.tasks_dropped, 1);
    }
}
