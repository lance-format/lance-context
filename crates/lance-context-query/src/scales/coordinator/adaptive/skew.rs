//! Skew splitting: a planned task of a stage that reads far more committed
//! bytes from one shuffled input than that input's typical task runs as
//! several tasks, its parts. Each part reads a consecutive range of that
//! input's producers and the planned task's whole share of every other input.
//!
//! Only a stage that joins shuffled inputs with one partitioned hash join
//! qualifies, and only an input whose rows the join returns or matches one
//! at a time: the left input of inner, left, left semi, left anti and left
//! mark joins, and the right input of inner, right, right semi, right anti
//! and right mark joins. Each row of the split input then meets the planned
//! task's whole other input in exactly one part, so the parts together
//! produce the rows the planned task would; unmatched rows of the other input
//! are never returned by these join types. Between the join and the stage's
//! output the plan may only project, filter, coalesce batches, repartition
//! and aggregate partially (a later stage finishes the aggregate), and the
//! split input reaches the join through projections, filters, batch
//! coalescing and repartitions alone. Null-aware anti joins never split.

use std::ops::Range;
use std::sync::Arc;

use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::JoinType;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::NetworkBoundaryExt;

use super::super::super::exec::ExchangeKind;
use super::super::super::metadata::Allocation;
use super::super::exchange_kind;
use crate::error::QueryError;

/// A skewed planned task that runs as several tasks, its parts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkewSplit {
    pub planned_task: usize,
    /// The input stage whose producers its parts divide, and how many
    /// parts it runs as.
    pub input: usize,
    pub parts: usize,
    /// Committed encoded bytes the planned task reads from that input, the
    /// median over the stage's planned tasks, and the most one part reads
    /// from it.
    pub input_bytes: u64,
    pub median_bytes: u64,
    pub max_part_bytes: u64,
}

/// A split, with the producers of its input each part reads, in part order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Split {
    pub split: SkewSplit,
    pub ranges: Vec<Range<usize>>,
}

/// When a planned task is skewed, and how large its parts are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) struct SkewSettings {
    /// A planned task is skewed on an input when it reads more than this
    /// many committed bytes from it...
    pub threshold: u64,
    /// ...and more than this many times the input's median task.
    pub factor: u64,
    /// Parts read about the median, the threshold or this many bytes (the
    /// coalescing target; 0 for none), whichever is most.
    pub target: u64,
}

/// Operators that treat each row on its own, so they treat the parts' rows
/// as they would treat the planned task's.
fn row_local(node: &Arc<dyn ExecutionPlan>) -> bool {
    node.downcast_ref::<ProjectionExec>().is_some()
        || node.downcast_ref::<FilterExec>().is_some()
        || node.downcast_ref::<RepartitionExec>().is_some()
        || node.name() == "CoalesceBatchesExec"
}

/// The input stages whose reads a skewed planned task of a stage with this
/// plan can divide among parts (see the module documentation).
pub(in super::super) fn splittable_inputs(plan: &Arc<dyn ExecutionPlan>) -> Vec<usize> {
    let mut node = plan;
    let join = loop {
        if let Some(join) = node.downcast_ref::<HashJoinExec>() {
            break join;
        }
        let partial = node
            .downcast_ref::<AggregateExec>()
            .is_some_and(|aggregate| *aggregate.mode() == AggregateMode::Partial);
        match node.children().as_slice() {
            [child] if row_local(node) || partial => node = *child,
            _ => return Vec::new(),
        }
    };
    if *join.partition_mode() != PartitionMode::Partitioned || join.null_aware {
        return Vec::new();
    }
    let (left, right) = match join.join_type() {
        JoinType::Inner => (true, true),
        JoinType::Left | JoinType::LeftSemi | JoinType::LeftAnti | JoinType::LeftMark => {
            (true, false)
        }
        JoinType::Right | JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark => {
            (false, true)
        }
        JoinType::Full => (false, false),
    };
    [(left, join.left()), (right, join.right())]
        .into_iter()
        .filter_map(|(splittable, input)| splittable.then(|| shuffled_stage(input)).flatten())
        // A stage that two readers read cannot be divided for one of them.
        .filter(|stage| reads(plan, *stage) == 1)
        .collect()
}

/// The stage `input` reads from a shuffle through row-local operators.
fn shuffled_stage(input: &Arc<dyn ExecutionPlan>) -> Option<usize> {
    let mut node = input;
    loop {
        if let Some(boundary) = node.as_network_boundary() {
            return matches!(exchange_kind(node), Ok(ExchangeKind::Shuffle))
                .then(|| boundary.input_stage().num());
        }
        match node.children().as_slice() {
            [child] if row_local(node) => node = *child,
            _ => return None,
        }
    }
}

/// How many network boundaries of the stage with plan `plan` read `stage`.
fn reads(plan: &Arc<dyn ExecutionPlan>, stage: usize) -> usize {
    let mut reads = 0;
    let _ = plan.apply(|node| {
        if let Some(boundary) = node.as_network_boundary() {
            if boundary.input_stage().num() == stage {
                reads += 1;
            }
            // The plan below belongs to another stage.
            return Ok(TreeNodeRecursion::Jump);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    reads
}

/// The skewed planned tasks of a stage and how each splits. `inputs` holds,
/// for each splittable input stage, the committed bytes each planned task
/// reads from it; `producer_bytes(input, task)` the bytes each producer of
/// `input` wrote for planned task `task`. A task skewed on several inputs
/// splits the one it reads most from. A task stays whole when it reads no
/// more than one part's bytes (the coalescing target can exceed what it
/// reads) or its skewed input came from one producer.
pub(super) fn split_skewed(
    inputs: &[(usize, Vec<u64>)],
    settings: SkewSettings,
    producer_bytes: &mut dyn FnMut(usize, usize) -> Result<Vec<u64>, QueryError>,
    memory: &mut Allocation,
) -> Result<Vec<Split>, QueryError> {
    let mut medians = memory.vector::<u64>(inputs.len())?;
    for (_, bytes) in inputs {
        medians.push(median(bytes, memory)?);
    }
    let tasks = inputs.first().map_or(0, |(_, bytes)| bytes.len());
    let mut splits = Vec::new();
    for task in 0..tasks {
        let skewed = inputs
            .iter()
            .zip(&medians)
            .filter(|((_, bytes), median)| {
                bytes[task] > settings.threshold
                    && bytes[task] > median.saturating_mul(settings.factor)
            })
            .max_by_key(|((_, bytes), _)| bytes[task]);
        let Some(((input, bytes), median)) = skewed else {
            continue;
        };
        let read = bytes[task];
        // A floor keeps a stage whose median task reads (almost) nothing
        // from splitting its tasks into a part per producer.
        let part = (*median)
            .max(settings.target)
            .max(settings.threshold)
            .max(1);
        let parts = usize::try_from(read.div_ceil(part)).unwrap_or(usize::MAX);
        if parts < 2 {
            continue;
        }
        let written = producer_bytes(*input, task)?;
        let ranges = producer_ranges(&written, parts, memory)?;
        if ranges.len() < 2 {
            continue;
        }
        let max_part_bytes = ranges
            .iter()
            .map(|range| {
                written[range.clone()]
                    .iter()
                    .fold(0u64, |total, bytes| total.saturating_add(*bytes))
            })
            .max()
            .unwrap_or(0);
        memory.grow(size_of::<Split>())?;
        splits.push(Split {
            split: SkewSplit {
                planned_task: task,
                input: *input,
                parts: ranges.len(),
                input_bytes: read,
                median_bytes: *median,
                max_part_bytes,
            },
            ranges,
        });
    }
    Ok(splits)
}

/// The lower median of `bytes`.
fn median(bytes: &[u64], memory: &mut Allocation) -> Result<u64, QueryError> {
    let mut sorted = memory.vector::<u64>(bytes.len())?;
    sorted.extend_from_slice(bytes);
    sorted.sort_unstable();
    Ok(sorted
        .get(sorted.len().saturating_sub(1) / 2)
        .copied()
        .unwrap_or(0))
}

/// At most `parts` consecutive, non-empty ranges of producers whose bytes
/// are about equal, covering every producer. Every range but a lone one
/// holds some bytes: a part that read none of the split input would read
/// the other inputs for nothing.
fn producer_ranges(
    bytes: &[u64],
    parts: usize,
    memory: &mut Allocation,
) -> Result<Vec<Range<usize>>, QueryError> {
    let parts = parts.min(bytes.len()).max(1);
    let mut ranges = memory.vector::<Range<usize>>(parts)?;
    let total: u128 = bytes.iter().map(|bytes| u128::from(*bytes)).sum();
    let (mut start, mut read, mut closed) = (0, 0u128, 0u128);
    for (producer, written) in bytes.iter().enumerate() {
        read += u128::from(*written);
        // Close a part once it reaches its share of the bytes, if it holds
        // some and the producers after it hold the rest.
        let share = (ranges.len() as u128 + 1) * total / parts as u128;
        if read >= share
            && read > closed
            && read < total
            && ranges.len() + 1 < parts
            && producer + 1 < bytes.len()
        {
            ranges.push(start..producer + 1);
            start = producer + 1;
            closed = read;
        }
    }
    if start < bytes.len() {
        ranges.push(start..bytes.len());
    }
    Ok(ranges)
}

#[cfg(test)]
mod tests;
