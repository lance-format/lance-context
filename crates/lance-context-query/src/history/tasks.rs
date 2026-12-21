//! The samples of a sampled query's staged task attempts.
//!
//! A staged task attempt of a query that asked for samples samples its own
//! plan where it runs, as the owner samples the plan it executes
//! ([`super::series`]), within a small budget ([`TaskSampling`]), and
//! returns the samples with its report: the `series` column of
//! [`crate::scales::written_schema`], set on one row. The owner keeps each
//! attempt, keyed by stage, task and attempt, with the samples it reported,
//! within a budget of their own beside the owner's samples; an attempt that
//! failed, or whose samples it could not keep, is kept with the reason.
//! Sampling never fails a task or its query.

use std::any::Any;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::{Duration, Instant};

use datafusion::execution::disk_manager::DiskManager;
use datafusion::execution::memory_pool::MemoryPool;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::FlightSendMetrics;
use serde::{Deserialize, Serialize};

use super::series::{
    Probe, Sampler, Series, SeriesBlock, SeriesConfig, SeriesExport, MAX_INTERVAL, MIN_INTERVAL,
    SERIES_VERSION, TASK_BLOCK_VERSION,
};
use crate::resources::QueryMemoryPool;

/// The least and the most one attempt's samples take serialized: an eighth
/// of the owner's sample budget, within these.
pub const MIN_TASK_SAMPLE_BYTES: usize = 2 * 1024;
pub const MAX_TASK_SAMPLE_BYTES: usize = 32 * 1024;
/// What a reported block takes beside the plans and samples its budget
/// counts: its settings, footer and closing sample.
const REPORT_SLACK_BYTES: usize = 2 * 1024;
/// The most a report's samples may take; a report carrying more has them
/// dropped as malformed.
pub const MAX_REPORTED_SAMPLE_BYTES: usize = MAX_TASK_SAMPLE_BYTES + 2 * REPORT_SLACK_BYTES;
/// The most nodes of a task's plan the samples describe.
const MAX_TASK_NODES: usize = 4096;

/// What a sampled query's staged task attempts and streaming tasks sample,
/// sent with each one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskSampling {
    /// How often the attempt's operators are read (the owner's interval).
    pub interval_ms: u64,
    /// About the most the attempt's samples take serialized.
    pub max_bytes: usize,
    /// The bound on the task plan's nodes, which operator ids follow.
    pub max_nodes: usize,
}

impl TaskSampling {
    pub(super) fn new(config: &SeriesConfig, max_nodes: usize) -> Self {
        Self {
            interval_ms: u64::try_from(config.interval.as_millis()).unwrap_or(u64::MAX),
            max_bytes: (config.max_bytes / 8).clamp(MIN_TASK_SAMPLE_BYTES, MAX_TASK_SAMPLE_BYTES),
            max_nodes: max_nodes.clamp(1, MAX_TASK_NODES),
        }
    }

    /// What the attempt samples with: the owner's settings, within the
    /// bounds every node keeps.
    fn config(&self) -> (SeriesConfig, usize) {
        let config = SeriesConfig {
            interval: Duration::from_millis(self.interval_ms).clamp(MIN_INTERVAL, MAX_INTERVAL),
            max_bytes: self
                .max_bytes
                .clamp(MIN_TASK_SAMPLE_BYTES, MAX_TASK_SAMPLE_BYTES),
        };
        (config, self.max_nodes.clamp(1, MAX_TASK_NODES))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    /// The attempt reported its output.
    Succeeded,
    /// The attempt failed; its task may have run again as another attempt.
    Failed,
}

/// Why an attempt's samples are not kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskMissing {
    /// The attempt failed: a failed attempt reports nothing.
    AttemptFailed,
    /// Its report carried none: its member could not take or send them.
    Unreported,
    /// Its report's samples could not be read, or were over their bound.
    Malformed,
    /// The query's attempts had used their budget for samples.
    OwnerBudget,
    /// The history record's bound removed them.
    Shed,
}

/// A staged task attempt the owner dispatched, with the samples it
/// reported.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskSeries {
    pub stage: usize,
    pub task: usize,
    pub attempt: u32,
    /// Whether the attempt ran on a member other than the owner.
    pub remote: bool,
    pub status: TaskStatus,
    /// When the owner dispatched the attempt, and when its report or its
    /// failure came: milliseconds since the query was submitted, the
    /// owner's samples' clock.
    pub dispatched_ms: u64,
    pub settled_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<TaskMissing>,
    /// The attempt's samples, timed from when it started on its member.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub series: Option<SeriesBlock>,
}

impl TaskSeries {
    /// Attempt `attempt` of task `task` of stage `stage`, as failed until
    /// [`TaskSeries::reported`]: a failed attempt reports no samples.
    pub(crate) fn new(
        stage: usize,
        task: usize,
        attempt: u32,
        remote: bool,
        dispatched_ms: u64,
        settled_ms: u64,
    ) -> Self {
        Self {
            stage,
            task,
            attempt,
            remote,
            status: TaskStatus::Failed,
            dispatched_ms,
            settled_ms: settled_ms.max(dispatched_ms),
            missing: Some(TaskMissing::AttemptFailed),
            series: None,
        }
    }

    /// The attempt reported, with the samples its report carried: none,
    /// or `malformed` when the report's could not be read.
    pub(crate) fn reported(mut self, samples: Option<&str>, malformed: bool) -> Self {
        self.status = TaskStatus::Succeeded;
        (self.series, self.missing) = match (samples, malformed) {
            (_, true) => (None, Some(TaskMissing::Malformed)),
            (None, false) => (None, Some(TaskMissing::Unreported)),
            (Some(text), false) => match parse(text) {
                Some(block) => (Some(block), None),
                None => (None, Some(TaskMissing::Malformed)),
            },
        };
        self
    }

    /// The attempt's lines of the JSONL export: a `task` line, then its
    /// plan, samples and gaps as `task_plan`, `task_sample` and `task_gap`
    /// lines with the attempt's stage, task and attempt. A task's samples
    /// carry no event sequence: the owner's history events are not the
    /// member's.
    pub(super) fn lines(&self, export: SeriesExport) -> Vec<serde_json::Value> {
        use serde_json::json;
        let mut task = json!({
            "type": "task",
            "stage": self.stage,
            "task": self.task,
            "attempt": self.attempt,
            "remote": self.remote,
            "status": self.status,
            "dispatched_ms": self.dispatched_ms,
            "settled_ms": self.settled_ms,
        });
        if let Some(missing) = self.missing {
            task["missing"] = json!(missing);
        }
        let keys = [
            ("stage", json!(self.stage)),
            ("task", json!(self.task)),
            ("attempt", json!(self.attempt)),
        ];
        sampled_lines(task, self.series.as_ref(), &keys, export)
    }
}

/// A task's `task` line, with what its samples kept, followed by its plan,
/// samples and gaps as `task_plan`, `task_sample` and `task_gap` lines that
/// carry `keys`. A task's samples carry no event sequence: the owner's
/// history events are not the member's.
pub(super) fn sampled_lines(
    mut task: serde_json::Value,
    block: Option<&SeriesBlock>,
    keys: &[(&str, serde_json::Value)],
    export: SeriesExport,
) -> Vec<serde_json::Value> {
    use serde_json::json;
    let Some(block) = block else {
        return vec![task];
    };
    task["series_status"] = json!(block.status);
    task["requested_interval_ms"] = json!(block.requested_interval_ms);
    task["interval_ms"] = json!(block.interval_ms);
    task["stride"] = json!(block.stride);
    task["kept"] = json!(block.samples.len());
    task["unobserved"] = serde_json::to_value(&block.unobserved).unwrap_or_default();
    task["footer"] = serde_json::to_value(&block.footer).unwrap_or_default();
    let mut lines = vec![task];
    // Past the owner's header: the plan, samples and gaps.
    for mut line in block.owner_lines("", export).into_iter().skip(1) {
        let kind = format!("task_{}", line["type"].as_str().unwrap_or_default());
        if let Some(fields) = line.as_object_mut() {
            fields.remove("event_seq");
        }
        line["type"] = json!(kind);
        for (key, value) in keys {
            line[*key] = value.clone();
        }
        lines.push(line);
    }
    lines
}

/// A reported block, if it is one a member sends: a version from the one
/// members write to this one, within its bound, one plan and no tasks of its
/// own.
pub(super) fn parse(text: &str) -> Option<SeriesBlock> {
    if text.len() > MAX_REPORTED_SAMPLE_BYTES {
        return None;
    }
    let block: SeriesBlock = serde_json::from_str(text).ok()?;
    ((TASK_BLOCK_VERSION..=SERIES_VERSION).contains(&block.version)
        && block.tasks.is_empty()
        && block.streaming.is_empty()
        && block.plans.len() <= 1)
        .then_some(block)
}

/// Samples a staged task attempt's (or a streaming task's) plan where it
/// runs. Dropped without [`TaskSampler::finish`] (the attempt failed), it
/// stops and its samples are gone.
pub(crate) struct TaskSampler {
    series: Arc<Series>,
    sampler: Sampler,
    max_bytes: usize,
}

impl TaskSampler {
    /// Sample `plan`, the attempt's, as `sampling` asks, on the current
    /// runtime. The first sample is one interval from now, so an attempt
    /// that ends sooner is sampled once, when it ends.
    pub(crate) fn start(
        sampling: &TaskSampling,
        plan: &Arc<dyn ExecutionPlan>,
        context: &TaskContext,
    ) -> Self {
        Self::start_on(
            sampling,
            plan,
            context.memory_pool(),
            Arc::clone(&context.runtime_env().disk_manager),
            None,
            "staged_task",
        )
    }

    /// As [`TaskSampler::start`], for a plan that executes for `reason`
    /// with `memory`, the task's view of its node's pool, and `disk`. A
    /// streaming task's samples also give what `sent` counts.
    pub(crate) fn start_on(
        sampling: &TaskSampling,
        plan: &Arc<dyn ExecutionPlan>,
        memory: &Arc<dyn MemoryPool>,
        disk: Arc<DiskManager>,
        sent: Option<Arc<FlightSendMetrics>>,
        reason: &str,
    ) -> Self {
        let (config, max_nodes) = sampling.config();
        let series = Arc::new(Series::new(
            config,
            max_nodes,
            Instant::now(),
            Arc::new(AtomicU64::new(0)),
        ));
        let probe = task_probe(memory, disk).with_sent(sent);
        let sampler =
            Sampler::start_after_interval(Arc::clone(&series), plan, probe, reason.to_string());
        Self {
            series,
            sampler,
            max_bytes: config.max_bytes + REPORT_SLACK_BYTES,
        }
    }

    /// Whether the plan it samples is still held by its task.
    pub(crate) fn running(&self) -> bool {
        self.sampler.plan_alive()
    }

    /// Take the last sample and give the samples as the attempt reports
    /// them: shed to fit their bound, or none when they cannot be.
    pub(crate) fn finish(mut self) -> Option<String> {
        self.sampler.stop();
        let mut block = self.series.close();
        block.version = TASK_BLOCK_VERSION;
        loop {
            let text = serde_json::to_string(&block).ok()?;
            if text.len() <= self.max_bytes {
                return Some(text);
            }
            if !block.shed() {
                return None;
            }
        }
    }
}

/// A task's probe: `memory` is the task's view of its node's pool, whose
/// node pool it reads too when it is a query's view.
fn task_probe(memory: &Arc<dyn MemoryPool>, disk: Arc<DiskManager>) -> Probe {
    let any: &dyn Any = &**memory;
    let node = any
        .downcast_ref::<QueryMemoryPool>()
        .map(|pool| Arc::clone(pool.node()));
    Probe::with_optional_node(node, Arc::clone(memory), disk)
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::datatypes::Schema;
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::physical_plan::empty::EmptyExec;

    use super::*;
    use crate::history::{Outcome, Sample, SeriesStatus};

    fn sampling() -> TaskSampling {
        TaskSampling::new(&SeriesConfig::new(Duration::from_millis(100)), 64)
    }

    #[test]
    fn attempts_sample_within_a_share_of_the_owner_budget() {
        let config = SeriesConfig::new(Duration::from_secs(1));
        assert_eq!(TaskSampling::new(&config, 512).max_bytes, 16 * 1024);
        let small = SeriesConfig {
            max_bytes: 4096,
            ..config
        };
        assert_eq!(
            TaskSampling::new(&small, 512).max_bytes,
            MIN_TASK_SAMPLE_BYTES
        );
        let large = SeriesConfig {
            max_bytes: 1 << 20,
            ..config
        };
        assert_eq!(
            TaskSampling::new(&large, 1 << 20).max_bytes,
            MAX_TASK_SAMPLE_BYTES
        );
        assert_eq!(TaskSampling::new(&large, 1 << 20).max_nodes, MAX_TASK_NODES);
        // A member keeps its own bounds, whatever the owner sends.
        let sent = TaskSampling {
            interval_ms: 1,
            max_bytes: usize::MAX,
            max_nodes: 0,
        };
        let (config, nodes) = sent.config();
        assert_eq!(config.interval, MIN_INTERVAL);
        assert_eq!(config.max_bytes, MAX_TASK_SAMPLE_BYTES);
        assert_eq!(nodes, 1);
    }

    #[test]
    fn only_a_member_block_within_its_bound_is_kept() {
        let entry = || TaskSeries::new(1, 2, 3, true, 10, 5);
        assert_eq!(entry().settled_ms, 10, "settled no earlier than dispatched");
        assert_eq!(entry().status, TaskStatus::Failed);
        assert_eq!(entry().missing, Some(TaskMissing::AttemptFailed));

        let mut block = SeriesBlock::new(&SeriesConfig::new(Duration::from_secs(1)));
        block.samples.push(Sample {
            revision: 1,
            at_ms: 5,
            wall_ms: 5,
            event_seq: 0,
            cost_us: 1,
            node: Default::default(),
            ops: Vec::new(),
            exchanges: Vec::new(),
            sent: None,
        });
        let text = serde_json::to_string(&block).unwrap();
        let kept = entry().reported(Some(&text), false);
        assert_eq!(kept.status, TaskStatus::Succeeded);
        assert_eq!(kept.missing, None);
        assert_eq!(kept.series.as_ref(), Some(&block));

        let unreported = entry().reported(None, false);
        assert_eq!(unreported.status, TaskStatus::Succeeded);
        assert_eq!(unreported.missing, Some(TaskMissing::Unreported));
        assert_eq!(
            entry().reported(Some(&text), true).missing,
            Some(TaskMissing::Malformed)
        );
        assert_eq!(
            entry().reported(Some("{"), false).missing,
            Some(TaskMissing::Malformed)
        );
        let mut nested = block.clone();
        nested.tasks.push(entry());
        let nested = serde_json::to_string(&nested).unwrap();
        assert_eq!(
            entry().reported(Some(&nested), false).missing,
            Some(TaskMissing::Malformed)
        );
        let mut other = block.clone();
        other.version = SERIES_VERSION + 1;
        let other = serde_json::to_string(&other).unwrap();
        assert_eq!(
            entry().reported(Some(&other), false).missing,
            Some(TaskMissing::Malformed)
        );
        // Members write version 2, and an owner reads 2 and its own.
        for version in [TASK_BLOCK_VERSION, SERIES_VERSION] {
            let mut known = block.clone();
            known.version = version;
            let known = serde_json::to_string(&known).unwrap();
            assert_eq!(entry().reported(Some(&known), false).missing, None);
        }
        let oversized = " ".repeat(MAX_REPORTED_SAMPLE_BYTES) + &text;
        assert_eq!(
            entry().reported(Some(&oversized), false).missing,
            Some(TaskMissing::Malformed)
        );
    }

    #[test]
    fn task_lines_follow_the_owner_lines_keyed_by_attempt() {
        let mut block = SeriesBlock::new(&SeriesConfig::new(Duration::from_secs(1)));
        let mut task = block.clone();
        task.samples.push(Sample {
            revision: 1,
            at_ms: 7,
            wall_ms: 7,
            event_seq: 0,
            cost_us: 1,
            node: Default::default(),
            ops: Vec::new(),
            exchanges: Vec::new(),
            sent: None,
        });
        let text = serde_json::to_string(&task).unwrap();
        block
            .tasks
            .push(TaskSeries::new(1, 0, 2, true, 3, 9).reported(Some(&text), false));
        block.tasks.push(TaskSeries::new(1, 1, 1, false, 4, 6));
        let lines = block.lines("node.instance.query", Outcome::Succeeded, true);
        let kinds: Vec<&str> = lines
            .iter()
            .map(|line| line["type"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, ["header", "task", "task_sample", "task", "footer"]);
        assert_eq!(lines[1]["attempt"], 2);
        assert_eq!(lines[1]["series_status"], "sampled");
        assert_eq!(lines[2]["at_ms"], 7);
        assert_eq!(lines[2]["stage"], 1);
        assert!(lines[2].get("event_seq").is_none());
        assert_eq!(lines[3]["status"], "failed");
        assert_eq!(lines[3]["missing"], "attempt_failed");
        assert_eq!(lines[4]["tasks"], 2);
    }

    #[test]
    fn shedding_takes_the_attempts_samples_before_the_owner_samples() {
        let mut block = SeriesBlock::new(&SeriesConfig::new(Duration::from_secs(1)));
        let sample = |at_ms| Sample {
            revision: 1,
            at_ms,
            wall_ms: at_ms,
            event_seq: 0,
            cost_us: 1,
            node: Default::default(),
            ops: Vec::new(),
            exchanges: Vec::new(),
            sent: None,
        };
        block.samples = (0..4).map(sample).collect();
        let mut task = SeriesBlock::new(&SeriesConfig::new(Duration::from_secs(1)));
        task.samples = (0..4).map(sample).collect();
        let text = serde_json::to_string(&task).unwrap();
        block
            .tasks
            .push(TaskSeries::new(0, 0, 1, true, 0, 1).reported(Some(&text), false));
        block.tasks.push(TaskSeries::new(0, 1, 1, true, 0, 1));
        // Halved while they can be, then dropped, then the attempts go.
        assert!(block.shed());
        assert_eq!(block.tasks[0].series.as_ref().unwrap().samples.len(), 2);
        assert!(block.shed());
        assert!(block.shed());
        assert_eq!(block.tasks[0].series, None);
        assert_eq!(block.tasks[0].missing, Some(TaskMissing::Shed));
        assert_eq!(block.tasks[1].missing, Some(TaskMissing::AttemptFailed));
        assert_eq!(block.samples.len(), 4, "the owner's samples are untouched");
        assert!(block.shed());
        assert!(block.tasks.is_empty());
        assert_eq!(block.footer.tasks_dropped, 2);
        assert!(block.shed());
        assert_eq!(block.samples.len(), 2);
        assert_eq!(block.status, SeriesStatus::Sampled);
    }

    #[test]
    fn the_owner_keeps_attempts_within_their_budget() {
        let config = SeriesConfig {
            interval: Duration::from_secs(1),
            max_bytes: 4096,
        };
        let series = Series::new(config, 64, Instant::now(), Arc::new(AtomicU64::new(0)));
        let mut task = SeriesBlock::new(&config);
        task.samples = (0..64)
            .map(|at_ms| Sample {
                revision: 1,
                at_ms,
                wall_ms: at_ms,
                event_seq: 0,
                cost_us: 1,
                node: Default::default(),
                ops: Vec::new(),
                exchanges: Vec::new(),
                sent: None,
            })
            .collect();
        let text = serde_json::to_string(&task).unwrap();
        assert!(text.len() > 4096);
        for attempt in 1..=3 {
            series
                .add_task(TaskSeries::new(0, 0, attempt, true, 0, 1).reported(Some(&text), false));
        }
        let block = series.close();
        // The first is halved to fit; the others get what room is left, as
        // fewer samples, none, or no entry at all.
        assert_eq!(block.tasks.len() as u64 + block.footer.tasks_dropped, 3);
        assert!(serde_json::to_vec(&block.tasks).unwrap().len() <= 4096 + 1);
        let first = block.tasks[0].series.as_ref().unwrap();
        assert!(first.samples.len() < 64 && first.stride > 1);
        assert!(block.tasks.iter().all(|task| task
            .series
            .as_ref()
            .is_none_or(|series| series.samples.len() < 64)));
        // Settled, it keeps no more.
        series.add_task(TaskSeries::new(0, 1, 1, true, 0, 1));
        let settled = series.close();
        assert_eq!(settled.tasks, block.tasks);
        assert_eq!(settled.footer.tasks_dropped, block.footer.tasks_dropped + 1);
    }

    #[tokio::test]
    async fn a_task_sampler_reports_its_plan_once_it_ends() {
        let plan: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::new(Schema::empty())));
        let pool: Arc<dyn MemoryPool> = Arc::new(QueryMemoryPool::new(
            Arc::new(GreedyMemoryPool::new(1 << 20)),
            None,
        ));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool))
            .build_arc()
            .unwrap();
        let context = TaskContext::default().with_runtime(runtime);
        let sampler = TaskSampler::start(&sampling(), &plan, &context);
        let text = sampler.finish().unwrap();
        assert!(text.len() <= MAX_REPORTED_SAMPLE_BYTES);
        let block = parse(&text).unwrap();
        assert_eq!(block.version, TASK_BLOCK_VERSION);
        assert_eq!(block.plans.len(), 1);
        assert_eq!(block.plans[0].reason, "staged_task");
        assert_eq!(block.plans[0].nodes[0].operator, "EmptyExec");
        // Sampled once, when it ended: before the first interval.
        assert_eq!(block.samples.len(), 1);
        let node = &block.samples[0].node;
        assert_eq!(node.pool_reserved_bytes, Some(0));
        assert_eq!(node.query_reserved_bytes, Some(0));
        assert!(node.lance.is_some(), "{node:?}");
        assert!(node.native_reserved_bytes.is_some(), "{node:?}");
    }
}
