//! Adaptive execution: before a stage first runs, decide from the committed
//! outputs of the stages it reads whether it runs as fewer tasks than
//! planned.
//!
//! A stage that reads only shuffled (and broadcast) outputs can run as
//! fewer tasks, each covering consecutive planned tasks ([`TaskGroups`]):
//! for each of its local partitions, an executing task reads the shuffle
//! partitions of every planned task in its group. Every shuffle input of the
//! stage uses the same groups, so rows with equal keys still meet in one
//! task partition. The decision is made once, from the committed generation
//! of every input, and kept for every later run of the stage (retries and
//! recomputation), so its manifests and lineage stay consistent.
//!
//! A stage whose tasks depend on which or how many tasks run is never
//! coalesced: it splits a source by task (scans), reads an input coalesced
//! by task, or runs a task-isolated union or per-task plan variants.
//!
//! A planned task of such a stage that reads far more from one input of its
//! partitioned hash join than that input's typical task can run as several
//! tasks instead, each reading a range of that input's producers (see the
//! `skew` module). Coalescing never groups a split task with others.
//!
//! The same decision point selects the build input of each partitioned hash
//! join from the bytes its inputs committed (see the `joins` module), and
//! runs no tasks for a stage its committed inputs prove empty (see the
//! `empty` module).

use std::mem::size_of;
use std::ops::Range;
use std::sync::Arc;

use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{DistributedLeafExec, NetworkBoundaryExt};

use super::super::exec::{
    ExchangeKind, MaterializedReadExec, ProducerRanges, TaskGroups, TaskVariantsExec,
};
use super::super::metadata::{Allocation, MetadataBudget};
use super::exchange_kind;
use crate::error::{ErrorCode, QueryError};

mod empty;
mod joins;
mod skew;

pub(super) use empty::produces_no_rows;
pub(super) use joins::select as select_joins;
pub use joins::{JoinDecision, JoinReason};
pub(super) use skew::SkewSettings;
pub use skew::SkewSplit;
use skew::Split;

/// Settings of adaptive staged execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdaptiveConfig {
    /// Run a stage that reads shuffled outputs as fewer tasks than planned,
    /// each covering consecutive planned tasks that together read at most
    /// this many committed (encoded) bytes; a planned task that alone reads
    /// more runs on its own. 0 never coalesces.
    pub coalesce_target_bytes: u64,
    /// Build each partitioned hash join's table from whichever input
    /// committed fewer bytes, swapping its inputs when the planned build
    /// input committed more.
    pub swap_join_inputs: bool,
    /// Run no tasks for a stage whose committed inputs prove that it
    /// produces no rows, and commit it as empty.
    pub skip_empty_stages: bool,
    /// Split a planned task that reads more than this many committed bytes
    /// from a splittable input of its partitioned hash join, and more than
    /// `skew_factor` times that input's median task, into tasks that each
    /// read a range of that input's producers (see the `skew` module). 0
    /// never splits.
    pub skew_threshold_bytes: u64,
    /// See `skew_threshold_bytes`.
    pub skew_factor: u64,
}

impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self {
            coalesce_target_bytes: 0,
            swap_join_inputs: false,
            skip_empty_stages: false,
            skew_threshold_bytes: 0,
            skew_factor: 5,
        }
    }
}

/// Why a stage runs as the tasks it does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaptiveReason {
    /// Consecutive planned tasks were grouped up to the target.
    Coalesced,
    /// Grouping would not reduce its tasks: each planned task reads about
    /// the target or more (and none was skewed).
    InputsAtTarget,
    /// Its tasks split a source (a scan) by task.
    SplitsSources,
    /// It reads an input coalesced by task, or runs a task-isolated union
    /// or per-task plan variants.
    TaskDependent,
    /// It reads no shuffled input.
    NoShuffleInput,
    /// Its committed inputs prove it produces no rows: it runs no tasks.
    EmptyInputs,
    /// Skewed planned tasks run as several tasks each; no planned tasks
    /// were grouped.
    SplitSkewed,
    /// No planned task was skewed, and coalescing is off.
    NotSkewed,
    /// The decision failed (what it needs could not be read or charged):
    /// the stage runs as planned, with its planned joins.
    DecisionFailed,
}

impl AdaptiveReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Coalesced => "coalesced",
            Self::InputsAtTarget => "inputs_at_target",
            Self::SplitsSources => "splits_sources",
            Self::TaskDependent => "task_dependent",
            Self::NoShuffleInput => "no_shuffle_input",
            Self::EmptyInputs => "empty_inputs",
            Self::SplitSkewed => "split_skewed",
            Self::NotSkewed => "not_skewed",
            Self::DecisionFailed => "decision_failed",
        }
    }
}

/// What adaptive execution decided for one stage planned as several tasks,
/// or for any stage it ran as no tasks, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdaptiveDecision {
    pub stage: usize,
    pub reason: AdaptiveReason,
    pub planned_tasks: usize,
    /// Tasks the stage runs as.
    pub tasks: usize,
    /// Committed encoded bytes the stage's shuffle reads select, in total
    /// (as planned: the parts of a split task each read its other inputs
    /// again) and for the executing task that reads the most; absent for a
    /// stage that cannot run as other tasks.
    pub input_bytes: Option<u64>,
    pub max_task_input_bytes: Option<u64>,
    /// The skewed planned tasks it split.
    pub splits: Vec<SkewSplit>,
}

impl AdaptiveDecision {
    /// A stage that runs no tasks: its committed inputs prove it empty.
    pub(super) fn empty(stage: usize, planned_tasks: usize) -> Self {
        Self {
            stage,
            reason: AdaptiveReason::EmptyInputs,
            planned_tasks,
            tasks: 0,
            input_bytes: None,
            max_task_input_bytes: None,
            splits: Vec::new(),
        }
    }

    /// A stage whose decision failed: it runs as planned.
    pub(super) fn failed(stage: usize, planned_tasks: usize) -> Self {
        Self::kept(stage, AdaptiveReason::DecisionFailed, planned_tasks)
    }

    fn kept(stage: usize, reason: AdaptiveReason, planned_tasks: usize) -> Self {
        Self {
            stage,
            reason,
            planned_tasks,
            tasks: planned_tasks,
            input_bytes: None,
            max_task_input_bytes: None,
            splits: Vec::new(),
        }
    }
}

/// The groups a stage runs as, with the memory charged for them.
#[derive(Debug)]
pub(super) struct Grouping {
    pub(super) groups: TaskGroups,
    /// The producers each executing task reads from each input that split
    /// groups split.
    pub(super) ranges: Vec<(usize, ProducerRanges)>,
    _memory: Allocation,
}

impl Grouping {
    /// The producer ranges of the reader of input stage `input`, if split
    /// groups split it.
    pub(super) fn ranges(&self, input: usize) -> Option<&ProducerRanges> {
        self.ranges
            .iter()
            .find(|(stage, _)| *stage == input)
            .map(|(_, ranges)| ranges)
    }
}

/// What adaptive execution may change in a stage's tasks.
#[derive(Debug, Clone, Copy)]
pub(super) struct TaskSettings {
    /// Group consecutive planned tasks up to this many committed bytes;
    /// `None` never groups.
    pub coalesce_target: Option<u64>,
    /// Split skewed planned tasks; only for a stage whose consumers read
    /// it through a shuffle, which reads any number of its tasks.
    pub skew: Option<SkewSettings>,
}

/// What adaptive execution changed in a stage, decided once before it
/// first runs: whether it runs at all, the planned tasks each of its tasks
/// covers, and its plan with swapped joins. All stay for every later run of
/// the stage.
#[derive(Debug, Default)]
pub(super) struct StageAdaptation {
    /// It runs no tasks and commits as empty.
    pub(super) empty: bool,
    pub(super) grouping: Option<Grouping>,
    pub(super) plan: Option<Arc<dyn ExecutionPlan>>,
}

/// A stage's adaptation as decided, with what to report about it once it
/// applies.
#[derive(Debug, Default)]
pub(super) struct Decided {
    pub(super) adaptation: StageAdaptation,
    /// Its joins' selections, when it selects them.
    pub(super) joins: Option<Vec<JoinDecision>>,
    pub(super) decision: Option<AdaptiveDecision>,
}

/// Why a stage with this plan cannot run as fewer tasks than planned, if
/// it cannot.
pub(super) fn ineligible(plan: &Arc<dyn ExecutionPlan>) -> Option<AdaptiveReason> {
    let mut shuffles = 0usize;
    let mut reason = None;
    let _ = plan.apply(|node| {
        if node.is_network_boundary() {
            match exchange_kind(node) {
                Ok(ExchangeKind::Shuffle) => shuffles += 1,
                Ok(ExchangeKind::Broadcast) => {}
                Ok(ExchangeKind::Coalesce) | Err(_) => {
                    reason = Some(AdaptiveReason::TaskDependent);
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
            // The stage below is another stage, with tasks of its own.
            return Ok(TreeNodeRecursion::Jump);
        }
        if node.downcast_ref::<DistributedLeafExec>().is_some() || node.children().is_empty() {
            reason = Some(AdaptiveReason::SplitsSources);
            return Ok(TreeNodeRecursion::Stop);
        }
        if node.downcast_ref::<TaskVariantsExec>().is_some()
            || node.name() == "ChildrenIsolatorUnionExec"
        {
            reason = Some(AdaptiveReason::TaskDependent);
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    reason.or((shuffles == 0).then_some(AdaptiveReason::NoShuffleInput))
}

/// Decide how stage `stage`, planned as `planned_tasks` tasks, runs.
/// `plan` is the stage's plan as planned (with any selected joins);
/// `readers` the same plan reading the committed generations of its inputs,
/// as planned.
pub(super) fn decide(
    stage: usize,
    plan: &Arc<dyn ExecutionPlan>,
    readers: impl FnOnce() -> Result<Arc<dyn ExecutionPlan>, QueryError>,
    planned_tasks: usize,
    settings: TaskSettings,
    metadata: &MetadataBudget,
) -> Result<(AdaptiveDecision, Option<Grouping>), QueryError> {
    if let Some(reason) = ineligible(plan) {
        return Ok((AdaptiveDecision::kept(stage, reason, planned_tasks), None));
    }
    let mut scratch = metadata.allocation();
    let readers = readers()?;
    let bytes = planned_input_bytes(&readers, planned_tasks, None, &mut scratch)?;
    let splits = match settings.skew {
        Some(skew) if planned_tasks >= 2 => {
            let mut inputs = Vec::new();
            for input in skew::splittable_inputs(plan) {
                let read = planned_input_bytes(&readers, planned_tasks, Some(input), &mut scratch)?;
                inputs.push((input, read));
            }
            let mut producers = metadata.allocation();
            skew::split_skewed(
                &inputs,
                skew,
                &mut |input, task| {
                    producer_bytes(&readers, input, task, planned_tasks, &mut producers)
                },
                &mut scratch,
            )?
        }
        _ => Vec::new(),
    };
    let mut split = scratch.vector::<Option<&Split>>(planned_tasks)?;
    split.resize(planned_tasks, None);
    for skewed in &splits {
        split[skewed.split.planned_task] = Some(skewed);
    }
    let boundaries = group(&bytes, settings.coalesce_target, &split, &mut scratch)?;
    let groups = boundaries.len() - 1;
    let mut parts = scratch.vector::<usize>(groups)?;
    let mut max_task_input_bytes = 0u64;
    for range in boundaries.windows(2) {
        let read = bytes[range[0]..range[1]]
            .iter()
            .fold(0u64, |total, read| total.saturating_add(*read));
        match split[range[0]] {
            Some(skewed) => {
                // Each part reads its share of the split input and all of
                // the planned task's other inputs.
                let others = read.saturating_sub(skewed.split.input_bytes);
                max_task_input_bytes =
                    max_task_input_bytes.max(others.saturating_add(skewed.split.max_part_bytes));
                parts.push(skewed.ranges.len());
            }
            None => {
                max_task_input_bytes = max_task_input_bytes.max(read);
                parts.push(1);
            }
        }
    }
    let input_bytes = bytes
        .iter()
        .fold(0u64, |total, read| total.saturating_add(*read));
    let tasks = parts.iter().sum();
    let coalesced = groups < planned_tasks;
    let mut decision = AdaptiveDecision {
        stage,
        reason: AdaptiveReason::InputsAtTarget,
        planned_tasks,
        tasks: planned_tasks,
        input_bytes: Some(input_bytes),
        max_task_input_bytes: Some(max_task_input_bytes),
        splits: Vec::new(),
    };
    if !coalesced && splits.is_empty() {
        if settings.coalesce_target.is_none() {
            decision.reason = AdaptiveReason::NotSkewed;
        }
        return Ok((decision, None));
    }
    decision.reason = if coalesced {
        AdaptiveReason::Coalesced
    } else {
        AdaptiveReason::SplitSkewed
    };
    decision.tasks = tasks;
    // The groups and producer ranges outlive this decision: charge what they
    // keep. Each is a shared slice with two reference counts; the groups
    // keep the first task of each group, and the task count, when a group
    // splits.
    let starts = if splits.is_empty() {
        0
    } else {
        parts.len() + 1
    };
    let mut inputs = scratch.vector::<usize>(splits.len())?;
    inputs.extend(splits.iter().map(|skewed| skewed.split.input));
    inputs.sort_unstable();
    inputs.dedup();
    let mut memory = metadata.allocation();
    memory.grow((boundaries.len() + 2 + starts + 2) * size_of::<usize>())?;
    memory.grow(
        inputs.len()
            * (size_of::<(usize, ProducerRanges)>()
                + tasks * size_of::<Option<Range<usize>>>()
                + 2 * size_of::<usize>()),
    )?;
    let groups = TaskGroups::with_parts(boundaries, &parts)?;
    let mut ranges = Vec::with_capacity(inputs.len());
    for input in inputs.iter().copied() {
        let mut read = scratch.vector::<Option<Range<usize>>>(tasks)?;
        for (group, count) in groups.parts().enumerate() {
            let planned = groups.boundaries()[group];
            match split[planned].filter(|skewed| count > 1 && skewed.split.input == input) {
                Some(skewed) => read.extend(skewed.ranges.iter().cloned().map(Some)),
                None => read.extend(std::iter::repeat_n(None, count)),
            }
        }
        ranges.push((input, ProducerRanges::new(&groups, read)?));
    }
    decision.splits = splits.iter().map(|skewed| skewed.split.clone()).collect();
    Ok((
        decision,
        Some(Grouping {
            groups,
            ranges,
            _memory: memory,
        }),
    ))
}

/// The committed encoded bytes each planned task of a stage selects from
/// its shuffle inputs (only from input stage `only`, if given): for each of
/// its partitions, the matching partition of every producer task.
fn planned_input_bytes(
    plan: &Arc<dyn ExecutionPlan>,
    tasks: usize,
    only: Option<usize>,
    memory: &mut Allocation,
) -> Result<Vec<u64>, QueryError> {
    let mut bytes = memory.vector::<u64>(tasks)?;
    bytes.resize(tasks, 0);
    let mut failure = None;
    let _ = plan.apply(|node| {
        let Some(reader) = node.downcast_ref::<MaterializedReadExec>() else {
            return Ok(TreeNodeRecursion::Continue);
        };
        let selected = only.is_none_or(|stage| reader.input().stage == stage);
        if reader.kind() == ExchangeKind::Shuffle && selected {
            let partitions = reader.properties().partitioning.partition_count();
            'tasks: for (task, total) in bytes.iter_mut().enumerate() {
                for partition in 0..partitions {
                    match reader.committed_input_statistics(task, tasks, partition) {
                        Ok(statistics) => {
                            *total = total.saturating_add(statistics.encoded_data_bytes);
                        }
                        Err(error) => {
                            failure = Some(error);
                            break 'tasks;
                        }
                    }
                }
            }
        }
        Ok(match failure {
            Some(_) => TreeNodeRecursion::Stop,
            None => TreeNodeRecursion::Jump,
        })
    });
    match failure {
        Some(error) => Err(error),
        None => Ok(bytes),
    }
}

/// The committed encoded bytes each producer of input stage `input` wrote
/// for planned task `task` of `tasks`, over all of the task's partitions.
fn producer_bytes(
    plan: &Arc<dyn ExecutionPlan>,
    input: usize,
    task: usize,
    tasks: usize,
    memory: &mut Allocation,
) -> Result<Vec<u64>, QueryError> {
    let mut reader = None;
    let _ = plan.apply(|node| match node.downcast_ref::<MaterializedReadExec>() {
        Some(read) if read.kind() == ExchangeKind::Shuffle && read.input().stage == input => {
            reader = Some(Arc::clone(node));
            Ok(TreeNodeRecursion::Stop)
        }
        Some(_) => Ok(TreeNodeRecursion::Jump),
        None => Ok(TreeNodeRecursion::Continue),
    });
    let reader = reader.ok_or_else(|| {
        QueryError::new(
            ErrorCode::Internal,
            format!("stage {input} has no shuffle reader to split"),
        )
    })?;
    let reader = reader
        .downcast_ref::<MaterializedReadExec>()
        .expect("found as a reader");
    let mut bytes = memory.vector::<u64>(reader.input().tasks.len())?;
    bytes.resize(reader.input().tasks.len(), 0);
    for partition in 0..reader.properties().partitioning.partition_count() {
        let written = reader.committed_producer_bytes(task, tasks, partition)?;
        for (total, written) in bytes.iter_mut().zip(written) {
            *total = total.saturating_add(written);
        }
    }
    Ok(bytes)
}

/// Boundaries of consecutive groups of planned tasks: a group grows until
/// the next planned task would take it over `target` bytes (with no target,
/// every planned task is its own group). Every group holds at least one
/// planned task, so a planned task that alone reads more than `target` runs
/// on its own, and so does every task that `split` splits.
fn group(
    bytes: &[u64],
    target: Option<u64>,
    split: &[Option<&Split>],
    memory: &mut Allocation,
) -> Result<Vec<usize>, QueryError> {
    let count = bytes.len().checked_add(1).ok_or_else(|| {
        QueryError::new(ErrorCode::Internal, "adaptive task group count overflow")
    })?;
    let mut boundaries = memory.vector::<usize>(count)?;
    boundaries.push(0);
    let mut group = 0u64;
    for (task, read) in bytes.iter().enumerate() {
        let start = boundaries[boundaries.len() - 1];
        let over =
            target.is_none_or(|target| group.checked_add(*read).is_none_or(|grown| grown > target));
        let alone = split[task].is_some() || (task > 0 && split[task - 1].is_some());
        if task > start && (over || alone) {
            boundaries.push(task);
            group = 0;
        }
        group = group.saturating_add(*read);
    }
    boundaries.push(bytes.len());
    Ok(boundaries)
}

#[cfg(test)]
mod tests;
