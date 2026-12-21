//! Versioned diagnostic records with default redaction and explicit bounds.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use super::series::{SeriesBlock, SeriesConfig};
use crate::error::{ErrorCode, QueryError};
use crate::service::{Backend, DeliveryState, QueryInfo, QueryState};

pub const FORMAT_VERSION: u32 = 1;

/// Limits apply separately to each node's history directory. The byte limit
/// includes a reserved temporary snapshot; the lock/catalog files add < 4 KiB.
#[derive(Debug, Clone)]
pub struct HistoryConfig {
    pub directory: PathBuf,
    pub retention: Duration,
    pub max_records: usize,
    pub max_bytes: u64,
    pub max_record_bytes: usize,
    pub max_events: usize,
    pub max_plan_nodes: usize,
    pub max_task_profiles: usize,
    /// Opt in to physical operator display text, including expressions and
    /// source names. It can contain SQL literals and dataset URIs.
    pub capture_plan_details: bool,
    /// Aggregate retained display bytes per plan, further limited to a
    /// quarter of max_record_bytes. Structure is captured independently.
    pub max_plan_detail_bytes: usize,
    /// Bounds queued and in-flight progress writes across the node. Each query
    /// keeps only its newest waiting snapshot and reserves a separate final slot.
    pub pending_writes: usize,
    /// Sample the operators of queries that ask for it (`"history_samples":
    /// true`) while they execute; off when `None`, which refuses such queries.
    pub samples: Option<SeriesConfig>,
}

impl HistoryConfig {
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        Self {
            directory: directory.into(),
            retention: Duration::from_secs(24 * 3600),
            max_records: 10_000,
            max_bytes: 512 * 1024 * 1024,
            max_record_bytes: 256 * 1024,
            max_events: 256,
            max_plan_nodes: 512,
            max_task_profiles: 512,
            capture_plan_details: false,
            max_plan_detail_bytes: 64 * 1024,
            pending_writes: 16,
            samples: None,
        }
    }

    pub fn validate(&self) -> Result<(), QueryError> {
        if self.directory.as_os_str().is_empty()
            || self.retention.is_zero()
            || !(1..=1_000_000).contains(&self.max_records)
            || self.max_record_bytes < 4096
            || self.max_record_bytes > 16 * 1024 * 1024
            || self.max_bytes < 2 * self.max_record_bytes as u64
            || !(2..=4096).contains(&self.max_events)
            || !(1..=4096).contains(&self.max_plan_nodes)
            || !(1..=4096).contains(&self.max_task_profiles)
            || !(1..=16 * 1024 * 1024).contains(&self.max_plan_detail_bytes)
            || !(1..=1024).contains(&self.pending_writes)
        {
            return Err(QueryError::invalid_request("invalid SQL history limits"));
        }
        if let Some(samples) = &self.samples {
            samples.validate(self.max_record_bytes)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
    Expired,
    /// The owner stopped before a durable execution outcome was observed.
    OwnerLost,
}

impl Outcome {
    pub fn is_terminal(self) -> bool {
        !matches!(self, Self::Queued | Self::Running)
    }
}

impl From<QueryState> for Outcome {
    fn from(state: QueryState) -> Self {
        match state {
            QueryState::Queued => Self::Queued,
            QueryState::Running => Self::Running,
            QueryState::Succeeded => Self::Succeeded,
            QueryState::Failed => Self::Failed,
            QueryState::Cancelled => Self::Cancelled,
            QueryState::Expired => Self::Expired,
        }
    }
}

/// Small list entries; detailed plans and events are read only on demand.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistorySummary {
    pub query_id: String,
    pub sequence: u64,
    pub revision: u64,
    pub submitted_at: String,
    pub updated_unix_ms: u64,
    pub outcome: Outcome,
    pub delivery: String,
    pub owner_lost: bool,
    pub mode: Backend,
    pub rows: u64,
    pub execution_ms: Option<f64>,
    pub error_code: Option<ErrorCode>,
}

impl HistorySummary {
    /// Whether delivery ended: the results were delivered or discarded, or
    /// a replayable query committed them to its spool (`spooled`), which a
    /// restart of the owner does not make unfinished.
    pub(crate) fn delivery_finished(&self) -> bool {
        matches!(
            self.delivery.as_str(),
            "delivered" | "discarded" | "spooled"
        )
    }

    pub(crate) fn new(info: &QueryInfo) -> Self {
        Self {
            query_id: info.query_id.clone(),
            sequence: 0,
            revision: 1,
            submitted_at: info.submitted_at.clone(),
            updated_unix_ms: now_ms(),
            outcome: info.state.into(),
            delivery: delivery(info.results).into(),
            owner_lost: false,
            mode: info.execution.mode,
            rows: info.stats.rows,
            execution_ms: info.stats.execution_ms,
            error_code: info.error.as_ref().map(|error| error.code),
        }
    }
}

fn delivery(state: DeliveryState) -> &'static str {
    match state {
        DeliveryState::Pending => "pending",
        DeliveryState::Reading => "reading",
        DeliveryState::Streaming => "streaming",
        DeliveryState::Delivered => "delivered",
        DeliveryState::Discarded => "discarded",
        DeliveryState::Spooled => "spooled",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    Submitted,
    Running,
    ExecutionFinished,
    DeliveryFinished,
    Cancelled,
    Expired,
    Failed,
    OwnerLost,
    StagePlanned,
    StageFinished,
    StageCommitted,
    TaskStarted,
    TaskFinished,
    TaskFailed,
    TaskRetried,
    Recomputed,
}

/// Events describe observations at the owner. Counts/timestamps are never
/// substituted for worker measurements that have not arrived.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryEvent {
    pub sequence: u64,
    pub observed_unix_ms: u64,
    pub kind: EventKind,
    pub stage: Option<usize>,
    pub task: Option<usize>,
    pub attempt: Option<String>,
    pub error_code: Option<ErrorCode>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanNode {
    pub id: usize,
    /// None is the coordinator stage; some local plans have no task stages.
    pub stage: Option<usize>,
    pub operator: String,
    /// Present only when capture_plan_details was explicitly enabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,
    pub partitions: usize,
    pub children: Vec<usize>,
    /// Numeric operator metrics, using DataFusion's names and units. Time
    /// values are nanoseconds. No labels or expression strings are retained.
    pub metrics: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageNode {
    /// None identifies the final coordinator stage.
    pub stage: Option<usize>,
    pub tasks: usize,
    pub inputs: Vec<usize>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanGraph {
    pub nodes: Vec<PlanNode>,
    pub stages: Vec<StageNode>,
    pub truncated: bool,
    /// A staged final plan reads committed outputs. Its stage graph also
    /// retains dependencies from the original dispatched plan.
    pub retained_lineage: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskProfile {
    pub stage: usize,
    pub task: String,
    pub attempt: Option<String>,
    pub output_rows: Option<u64>,
    pub exchange_bytes: Option<u64>,
    pub compute_nanos: Option<u64>,
    pub spill_bytes: Option<u64>,
    /// A streaming task's encoding of the partitions it sent over Arrow
    /// Flight, and its waits for sender memory and queue room. Records
    /// written before these were measured have neither.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encode_nanos: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub send_wait_nanos: Option<u64>,
    /// A streaming task's worker (its address), and the hash join tables
    /// the task built, as stage statistics count them: how many, the bytes
    /// they held and the time building them took. Builds are absent for a
    /// task of a stage without hash joins; records written before these
    /// were measured have none of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub builds: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_nanos: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryRecord {
    pub format_version: u32,
    pub summary: HistorySummary,
    /// True unless operator display text was explicitly enabled. Raw SQL,
    /// parameter arrays, result rows and arbitrary errors are always omitted.
    pub redacted: bool,
    pub routing: serde_json::Value,
    pub bindings: serde_json::Value,
    pub stats: serde_json::Value,
    pub initial_plan: PlanGraph,
    pub final_plan: Option<PlanGraph>,
    pub tasks: Vec<TaskProfile>,
    pub events: Vec<HistoryEvent>,
    pub dropped_events: u64,
    pub dropped_progress_writes: u64,
    pub truncated: bool,
    /// The operator samples of a query that asked for them, attached when
    /// its execution ended (see [`super::series`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub series: Option<SeriesBlock>,
}

impl HistoryRecord {
    pub(crate) fn update(&mut self, info: &QueryInfo) {
        let sequence = self.summary.sequence;
        let revision = self.summary.revision.saturating_add(1);
        self.summary = HistorySummary::new(info);
        self.summary.sequence = sequence;
        self.summary.revision = revision;
        self.stats = serde_json::to_value(&info.stats).unwrap_or_default();
    }

    pub(crate) fn owner_lost(&mut self) {
        self.summary.owner_lost = true;
        if !self.summary.outcome.is_terminal() {
            self.summary.outcome = Outcome::OwnerLost;
            self.summary.error_code = Some(ErrorCode::OwnerLost);
        }
        if !self.summary.delivery_finished() {
            self.summary.delivery = "discarded".into();
        }
        self.summary.updated_unix_ms = now_ms();
        self.summary.revision = self.summary.revision.saturating_add(1);
    }

    /// Preserve the outcome even if diagnostic detail exceeds its bound.
    pub(crate) fn bounded(&mut self, max: usize) -> Result<Vec<u8>, QueryError> {
        loop {
            let bytes = serde_json::to_vec(self).map_err(super::unavailable)?;
            if bytes.len() <= max {
                return Ok(bytes);
            }
            self.truncated = true;
            // Samples go first: they are the most detailed diagnostics.
            if self.series.as_mut().is_some_and(SeriesBlock::shed) {
                continue;
            }
            if self
                .initial_plan
                .nodes
                .iter()
                .any(|node| node.details.is_some())
                || self
                    .final_plan
                    .as_ref()
                    .is_some_and(|plan| plan.nodes.iter().any(|node| node.details.is_some()))
            {
                for plan in
                    std::iter::once(&mut self.initial_plan).chain(self.final_plan.iter_mut())
                {
                    for node in &mut plan.nodes {
                        node.details = None;
                    }
                    plan.truncated = true;
                }
            } else if self.events.len() > 1 {
                let remove = self.events.len() / 2;
                self.events.drain(..remove);
                self.dropped_events += remove as u64;
            } else if !self.tasks.is_empty() {
                self.tasks.truncate(self.tasks.len() / 2);
            } else if self
                .final_plan
                .as_ref()
                .is_some_and(|p| !p.nodes.is_empty() || !p.stages.is_empty())
            {
                self.final_plan = Some(PlanGraph {
                    truncated: true,
                    ..Default::default()
                });
            } else if !self.initial_plan.nodes.is_empty() || !self.initial_plan.stages.is_empty() {
                self.initial_plan = PlanGraph {
                    truncated: true,
                    ..Default::default()
                };
            } else if !self.bindings.is_null() {
                self.bindings = serde_json::Value::Null;
            } else if !self.stats.is_null() {
                self.stats = serde_json::Value::Null;
            } else if !self.routing.is_null() {
                self.routing = serde_json::Value::Null;
            } else {
                return Err(super::unavailable(
                    "history outcome exceeds its record limit",
                ));
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryPage {
    pub records: Vec<HistorySummary>,
    pub next_cursor: Option<String>,
}

pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u64::MAX as u128) as u64
}
