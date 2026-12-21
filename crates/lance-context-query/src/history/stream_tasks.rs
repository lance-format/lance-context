//! The samples of a sampled query's streaming tasks.
//!
//! A streaming query's stages below its head run as tasks that DataFusion
//! Distributed's coordinator on the owner registers with pool members, the
//! owner included. When the query asked for samples, each registration
//! names the task and what to sample ([`crate::worker_series`]): its member
//! samples the task's plan where it runs, as a staged task attempt does
//! ([`super::tasks`]), takes the last sample when the task ends, and keeps
//! the samples until the owner reads them, once the query's execution
//! ends. The owner keeps each task it registered, keyed by stage and task,
//! with the samples its member took or the reason it has none, beside the
//! staged task attempts and within their budget. Sampling never fails a
//! task or its query.

use serde::{Deserialize, Serialize};

use super::series::{SeriesBlock, SeriesExport};
use super::tasks::{parse, sampled_lines};

/// Why a streaming task has no samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamTaskMissing {
    /// The owner did not read them: its member did not answer before the
    /// owner stopped waiting, or its answer could not be read.
    NotCollected,
    /// Its member does not keep streaming tasks' samples.
    Unsupported,
    /// Its member could not be read: it left the pool, or another process
    /// took its place.
    MemberLost,
    /// Its member had none: it did not sample the task (its plan never
    /// came, or the member was keeping as many tasks as it keeps), or could
    /// not keep its samples within its bounds.
    Unreported,
    /// Its samples could not be read, or were over their bound.
    Malformed,
    /// The query's tasks had used their budget for samples.
    OwnerBudget,
    /// The history record's bound removed them.
    Shed,
}

/// A streaming task the owner registered with a pool member, with the
/// samples its member took where it ran.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamTaskSeries {
    pub stage: usize,
    pub task: usize,
    /// The tasks of its stage.
    pub tasks: usize,
    /// Whether it ran on a member other than the owner.
    pub remote: bool,
    /// When the owner registered the task, and when it read its samples:
    /// milliseconds since the query was submitted, the owner's samples'
    /// clock.
    pub dispatched_ms: u64,
    pub settled_ms: u64,
    /// Whether the task had ended when its member gave its samples: the
    /// owner's stream for it had ended. A task that had not was sampled once
    /// more then.
    pub ended: bool,
    /// The operator the member ran as its own copy above the plan sampled
    /// (DataFusion Distributed's producer head: the repartition or
    /// broadcast that feeds the next stage), which no sample observes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<StreamTaskMissing>,
    /// The task's samples, timed from when its member decoded its plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub series: Option<SeriesBlock>,
}

impl StreamTaskSeries {
    /// Task `task` of the `tasks` of stage `stage`, registered at
    /// `dispatched_ms`, as missing `missing` until [`StreamTaskSeries::read`].
    pub(crate) fn new(
        stage: usize,
        task: usize,
        tasks: usize,
        remote: bool,
        dispatched_ms: u64,
        settled_ms: u64,
        missing: StreamTaskMissing,
    ) -> Self {
        Self {
            stage,
            task,
            tasks,
            remote,
            dispatched_ms,
            settled_ms: settled_ms.max(dispatched_ms),
            ended: false,
            head: None,
            missing: Some(missing),
            series: None,
        }
    }

    /// Its member gave what it kept of the task: whether the task `ended`,
    /// its producer `head`, and its samples, if any (`unreported`
    /// otherwise, and `malformed` when they cannot be read).
    pub(crate) fn read(mut self, ended: bool, head: Option<String>, samples: Option<&str>) -> Self {
        self.ended = ended;
        self.head = head.map(|head| head.chars().take(128).collect());
        (self.series, self.missing) = match samples {
            None => (None, Some(StreamTaskMissing::Unreported)),
            Some(text) => match parse(text) {
                Some(block) => (Some(block), None),
                None => (None, Some(StreamTaskMissing::Malformed)),
            },
        };
        self
    }

    /// The task's lines of the JSONL export: a `task` line with `"kind":
    /// "streaming"` and attempt 0, then its plan, samples and gaps as
    /// `task_plan`, `task_sample` and `task_gap` lines with its stage, task
    /// and attempt.
    pub(super) fn lines(&self, export: SeriesExport) -> Vec<serde_json::Value> {
        use serde_json::json;
        let mut task = json!({
            "type": "task",
            "kind": "streaming",
            "stage": self.stage,
            "task": self.task,
            "attempt": 0,
            "tasks": self.tasks,
            "remote": self.remote,
            "ended": self.ended,
            "dispatched_ms": self.dispatched_ms,
            "settled_ms": self.settled_ms,
        });
        if let Some(head) = &self.head {
            task["head"] = json!(head);
        }
        if let Some(missing) = self.missing {
            task["missing"] = json!(missing);
        }
        let keys = [
            ("kind", json!("streaming")),
            ("stage", json!(self.stage)),
            ("task", json!(self.task)),
            ("attempt", json!(0)),
        ];
        sampled_lines(task, self.series.as_ref(), &keys, export)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::history::series::{Series, SeriesConfig, SeriesStatus, SERIES_VERSION};
    use crate::history::tasks::TaskSeries;
    use crate::history::{Outcome, Sample};

    fn sample(at_ms: u64) -> Sample {
        Sample {
            revision: 1,
            at_ms,
            wall_ms: at_ms,
            event_seq: 0,
            cost_us: 1,
            node: Default::default(),
            ops: Vec::new(),
            exchanges: Vec::new(),
            sent: None,
        }
    }

    fn entry() -> StreamTaskSeries {
        StreamTaskSeries::new(2, 1, 4, true, 10, 5, StreamTaskMissing::NotCollected)
    }

    #[test]
    fn only_a_member_block_within_its_bound_is_kept() {
        assert_eq!(entry().settled_ms, 10, "settled no earlier than dispatched");
        assert_eq!(entry().missing, Some(StreamTaskMissing::NotCollected));
        let mut block = SeriesBlock::new(&SeriesConfig::new(Duration::from_secs(1)));
        block.samples.push(sample(5));
        let text = serde_json::to_string(&block).unwrap();

        let read = entry().read(true, Some("RepartitionExec".into()), Some(&text));
        assert!(read.ended);
        assert_eq!(read.head.as_deref(), Some("RepartitionExec"));
        assert_eq!(read.missing, None);
        assert_eq!(read.series.as_ref(), Some(&block));

        let unreported = entry().read(false, None, None);
        assert!(!unreported.ended);
        assert_eq!(unreported.missing, Some(StreamTaskMissing::Unreported));
        assert_eq!(
            entry().read(true, None, Some("{")).missing,
            Some(StreamTaskMissing::Malformed)
        );
        // A member's block holds no tasks of its own.
        let mut nested = block.clone();
        nested.streaming.push(entry());
        let nested = serde_json::to_string(&nested).unwrap();
        assert_eq!(
            entry().read(true, None, Some(&nested)).missing,
            Some(StreamTaskMissing::Malformed)
        );
        let mut other = block;
        other.version = SERIES_VERSION + 1;
        let other = serde_json::to_string(&other).unwrap();
        assert_eq!(
            entry().read(true, None, Some(&other)).missing,
            Some(StreamTaskMissing::Malformed)
        );
    }

    #[test]
    fn streaming_task_lines_follow_the_staged_ones() {
        let mut block = SeriesBlock::new(&SeriesConfig::new(Duration::from_secs(1)));
        let mut member = block.clone();
        member.samples.push(sample(7));
        let text = serde_json::to_string(&member).unwrap();
        block.tasks.push(TaskSeries::new(1, 0, 1, true, 3, 9));
        block
            .streaming
            .push(entry().read(true, Some("BroadcastExec".into()), Some(&text)));
        block.streaming.push(StreamTaskSeries::new(
            2,
            2,
            4,
            false,
            4,
            6,
            StreamTaskMissing::MemberLost,
        ));
        let lines = block.lines("node.instance.query", Outcome::Succeeded, true);
        let kinds: Vec<&str> = lines
            .iter()
            .map(|line| line["type"].as_str().unwrap())
            .collect();
        assert_eq!(
            kinds,
            ["header", "task", "task", "task_sample", "task", "footer"]
        );
        assert!(lines[1].get("kind").is_none(), "a staged attempt's line");
        assert_eq!(lines[2]["kind"], "streaming");
        assert_eq!(lines[2]["attempt"], 0);
        assert_eq!(lines[2]["head"], "BroadcastExec");
        assert_eq!(lines[2]["series_status"], "sampled");
        assert_eq!(lines[3]["kind"], "streaming");
        assert_eq!(lines[3]["stage"], 2);
        assert_eq!(lines[3]["task"], 1);
        assert_eq!(lines[3]["at_ms"], 7);
        assert!(lines[3].get("event_seq").is_none());
        assert_eq!(lines[4]["missing"], "member_lost");
        assert_eq!(lines[4]["remote"], false);
        assert_eq!(lines[5]["tasks"], 3);
        assert_eq!(lines[5]["streaming_tasks"], 2);
    }

    #[test]
    fn a_record_without_streaming_tasks_reads_as_before() {
        let block = SeriesBlock::new(&SeriesConfig::new(Duration::from_secs(1)));
        let text = serde_json::to_string(&block).unwrap();
        assert!(!text.contains("streaming"), "{text}");
        let read: SeriesBlock = serde_json::from_str(&text).unwrap();
        assert!(read.streaming.is_empty());
    }

    #[test]
    fn shedding_takes_streaming_samples_with_the_staged_ones() {
        let mut block = SeriesBlock::new(&SeriesConfig::new(Duration::from_secs(1)));
        block.samples = (0..4).map(sample).collect();
        let mut member = SeriesBlock::new(&SeriesConfig::new(Duration::from_secs(1)));
        member.samples = (0..4).map(sample).collect();
        let text = serde_json::to_string(&member).unwrap();
        block.streaming.push(entry().read(true, None, Some(&text)));
        block.streaming.push(StreamTaskSeries::new(
            2,
            2,
            4,
            true,
            0,
            1,
            StreamTaskMissing::Unsupported,
        ));
        // Halved while they can be, then dropped, then the tasks go.
        assert!(block.shed());
        assert_eq!(block.streaming[0].series.as_ref().unwrap().samples.len(), 2);
        assert!(block.shed());
        assert!(block.shed());
        assert_eq!(block.streaming[0].series, None);
        assert_eq!(block.streaming[0].missing, Some(StreamTaskMissing::Shed));
        assert_eq!(
            block.streaming[1].missing,
            Some(StreamTaskMissing::Unsupported)
        );
        assert_eq!(block.samples.len(), 4, "the owner's samples are untouched");
        assert!(block.shed());
        assert!(block.streaming.is_empty());
        assert_eq!(block.footer.tasks_dropped, 2);
        assert!(block.shed());
        assert_eq!(block.samples.len(), 2);
        assert_eq!(block.status, SeriesStatus::Sampled);
    }

    #[test]
    fn streaming_tasks_share_the_staged_attempts_budget() {
        let config = SeriesConfig {
            interval: Duration::from_secs(1),
            max_bytes: 4096,
        };
        let series = Series::new(config, 64, Instant::now(), Arc::new(AtomicU64::new(0)));
        let mut member = SeriesBlock::new(&config);
        member.samples = (0..64).map(sample).collect();
        let text = serde_json::to_string(&member).unwrap();
        assert!(text.len() > 4096);
        for task in 0..3 {
            series.add_stream_task(
                StreamTaskSeries::new(1, task, 3, true, 0, 1, StreamTaskMissing::NotCollected)
                    .read(true, None, Some(&text)),
            );
        }
        let block = series.close();
        // The first is halved to fit; the others get what room is left, as
        // fewer samples, none, or no entry at all.
        assert_eq!(block.streaming.len() as u64 + block.footer.tasks_dropped, 3);
        assert!(serde_json::to_vec(&block.streaming).unwrap().len() <= 4096 + 1);
        let first = block.streaming[0].series.as_ref().unwrap();
        assert!(first.samples.len() < 64 && first.stride > 1);
        // Settled, it keeps no more.
        series.add_stream_task(entry());
        let settled = series.close();
        assert_eq!(settled.streaming, block.streaming);
        assert_eq!(settled.footer.tasks_dropped, block.footer.tasks_dropped + 1);
    }
}
