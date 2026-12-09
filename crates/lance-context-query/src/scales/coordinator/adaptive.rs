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
//! The same decision point selects the build input of each partitioned hash
//! join from the bytes its inputs committed (see the `joins` module), and
//! runs no tasks for a stage its committed inputs prove empty (see the
//! `empty` module).

use std::mem::size_of;
use std::sync::Arc;

use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{DistributedLeafExec, NetworkBoundaryExt};

use super::super::exec::{ExchangeKind, MaterializedReadExec, TaskGroups, TaskVariantsExec};
use super::super::metadata::{Allocation, MetadataBudget};
use super::exchange_kind;
use crate::error::{ErrorCode, QueryError};

mod empty;
mod joins;

pub(super) use empty::produces_no_rows;
pub(super) use joins::select as select_joins;
pub use joins::{JoinDecision, JoinReason};

/// Settings of adaptive staged execution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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
}

/// Why a stage runs as the tasks it does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaptiveReason {
    /// Consecutive planned tasks were grouped up to the target.
    Coalesced,
    /// Grouping would not reduce its tasks: each planned task reads about
    /// the target or more.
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
    /// and for the executing task that reads the most; absent for a stage
    /// that cannot run as fewer tasks.
    pub input_bytes: Option<u64>,
    pub max_task_input_bytes: Option<u64>,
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
        }
    }

    fn kept(stage: usize, reason: AdaptiveReason, planned_tasks: usize) -> Self {
        Self {
            stage,
            reason,
            planned_tasks,
            tasks: planned_tasks,
            input_bytes: None,
            max_task_input_bytes: None,
        }
    }
}

/// The groups a stage runs as, with the memory charged for them.
#[derive(Debug)]
pub(super) struct Grouping {
    pub(super) groups: TaskGroups,
    _memory: Allocation,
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
/// `plan` is the stage's plan as planned; `readers` the same plan reading
/// the committed generations of its inputs, as planned.
pub(super) fn decide(
    stage: usize,
    plan: &Arc<dyn ExecutionPlan>,
    readers: impl FnOnce() -> Result<Arc<dyn ExecutionPlan>, QueryError>,
    planned_tasks: usize,
    target: u64,
    metadata: &MetadataBudget,
) -> Result<(AdaptiveDecision, Option<Grouping>), QueryError> {
    if let Some(reason) = ineligible(plan) {
        return Ok((AdaptiveDecision::kept(stage, reason, planned_tasks), None));
    }
    let mut scratch = metadata.allocation();
    let bytes = planned_input_bytes(&readers()?, planned_tasks, &mut scratch)?;
    let boundaries = group(&bytes, target, &mut scratch)?;
    let input_bytes = bytes
        .iter()
        .fold(0u64, |total, read| total.saturating_add(*read));
    let max_task_input_bytes = boundaries
        .windows(2)
        .map(|range| {
            bytes[range[0]..range[1]]
                .iter()
                .fold(0u64, |total, read| total.saturating_add(*read))
        })
        .max()
        .unwrap_or(0);
    let tasks = boundaries.len() - 1;
    let mut decision = AdaptiveDecision {
        stage,
        reason: AdaptiveReason::InputsAtTarget,
        planned_tasks,
        tasks: planned_tasks,
        input_bytes: Some(input_bytes),
        max_task_input_bytes: Some(max_task_input_bytes),
    };
    if tasks == planned_tasks {
        return Ok((decision, None));
    }
    decision.reason = AdaptiveReason::Coalesced;
    decision.tasks = tasks;
    // The groups outlive this decision: charge what they keep (a shared
    // slice of the boundaries and its two reference counts).
    let mut memory = metadata.allocation();
    memory.grow((boundaries.len() + 2) * size_of::<usize>())?;
    let groups = TaskGroups::new(boundaries)?;
    Ok((
        decision,
        Some(Grouping {
            groups,
            _memory: memory,
        }),
    ))
}

/// The committed encoded bytes each planned task of a stage selects from
/// its shuffle inputs: for each of its partitions, the matching partition
/// of every producer task.
fn planned_input_bytes(
    plan: &Arc<dyn ExecutionPlan>,
    tasks: usize,
    memory: &mut Allocation,
) -> Result<Vec<u64>, QueryError> {
    let mut bytes = memory.vector::<u64>(tasks)?;
    bytes.resize(tasks, 0);
    let mut failure = None;
    let _ = plan.apply(|node| {
        let Some(reader) = node.downcast_ref::<MaterializedReadExec>() else {
            return Ok(TreeNodeRecursion::Continue);
        };
        if reader.kind() == ExchangeKind::Shuffle {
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

/// Boundaries of consecutive groups of planned tasks: a group grows until
/// the next planned task would take it over `target` bytes. Every group
/// holds at least one planned task, so a planned task that alone reads more
/// than `target` runs on its own.
fn group(bytes: &[u64], target: u64, memory: &mut Allocation) -> Result<Vec<usize>, QueryError> {
    let count = bytes.len().checked_add(1).ok_or_else(|| {
        QueryError::new(ErrorCode::Internal, "adaptive task group count overflow")
    })?;
    let mut boundaries = memory.vector::<usize>(count)?;
    boundaries.push(0);
    let mut group = 0u64;
    for (task, read) in bytes.iter().enumerate() {
        let start = boundaries[boundaries.len() - 1];
        let over = group.checked_add(*read).is_none_or(|grown| grown > target);
        if task > start && over {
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
