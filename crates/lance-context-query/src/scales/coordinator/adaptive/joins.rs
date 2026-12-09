//! Join selection from committed sizes: a partitioned hash join builds its
//! table from whichever input committed fewer bytes.
//!
//! The distributed planner picks a hash join's build (left) input from
//! estimates. Before a stage first runs, the encoded bytes its inputs
//! committed are known; when the planned build input of a partitioned hash
//! join reads more of them than its probe input, the join is swapped
//! ([`HashJoinExec::swap_inputs`]), so the smaller input is held in memory.
//! A swap keeps the join's type (mirrored), keys, filter, NULL equality and
//! output columns; both inputs stay partitioned as before, so each task
//! partition still joins matching hash buckets.
//!
//! Only an input that reads one shuffled stage through operators that keep
//! every row (projections, batch coalescing) has a committed size; a join
//! whose other input scans, reads a broadcast, filters or joins first keeps
//! its plan. Null-aware anti joins (`NOT IN`), join types without a mirror
//! and joins whose output order the plan relies on are never swapped.

use std::sync::Arc;

use datafusion::common::JoinType;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::{with_new_children_if_necessary, ExecutionPlan};
use datafusion_distributed::NetworkBoundaryExt;

use super::super::super::exec::ExchangeKind;
use super::super::exchange_kind;
use crate::error::{ErrorCode, QueryError};

/// Why a partitioned hash join builds from the input it does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinReason {
    /// Its planned build input committed more bytes than its probe input,
    /// so its inputs were swapped.
    Swapped,
    /// Its build input committed at most as many bytes as its probe input.
    BuildSmaller,
    /// An input's committed size is unknown: it scans, reads a broadcast,
    /// or filters, aggregates or joins rows before the join.
    UnknownSizes,
    /// It cannot be swapped: a null-aware anti join, a join type without a
    /// mirror, or a join whose output order the plan relies on.
    Unswappable,
}

impl JoinReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Swapped => "swapped",
            Self::BuildSmaller => "build_smaller",
            Self::UnknownSizes => "unknown_sizes",
            Self::Unswappable => "unswappable",
        }
    }
}

/// How one partitioned hash join of a stage was selected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinDecision {
    pub stage: usize,
    /// The join's position among the stage's partitioned hash joins,
    /// inputs before the joins that read them, left before right.
    pub join: usize,
    /// The join type as planned.
    pub join_type: JoinType,
    pub reason: JoinReason,
    /// Committed encoded bytes of the planned build and probe inputs.
    pub build_bytes: Option<u64>,
    pub probe_bytes: Option<u64>,
}

/// A stage plan with its swapped joins, if any join was swapped, and how each
/// partitioned hash join of the stage was selected.
type Selection = (Option<Arc<dyn ExecutionPlan>>, Vec<JoinDecision>);

/// Selects the build input of every partitioned hash join of stage `stage`:
/// the smaller committed input. `committed_bytes` returns the encoded bytes a
/// committed input stage wrote.
pub(in super::super) fn select(
    stage: usize,
    plan: &Arc<dyn ExecutionPlan>,
    committed_bytes: &dyn Fn(usize) -> Result<u64, QueryError>,
) -> Result<Selection, QueryError> {
    let mut decisions = Vec::new();
    let selected = rewrite(stage, plan, committed_bytes, &mut decisions)?;
    let swapped = decisions
        .iter()
        .any(|decision| decision.reason == JoinReason::Swapped);
    Ok((swapped.then_some(selected), decisions))
}

fn rewrite(
    stage: usize,
    node: &Arc<dyn ExecutionPlan>,
    committed_bytes: &dyn Fn(usize) -> Result<u64, QueryError>,
    decisions: &mut Vec<JoinDecision>,
) -> Result<Arc<dyn ExecutionPlan>, QueryError> {
    // The plan below a network boundary belongs to another stage.
    if node.is_network_boundary() {
        return Ok(Arc::clone(node));
    }
    let mut children = Vec::with_capacity(node.children().len());
    for child in node.children() {
        children.push(rewrite(stage, child, committed_bytes, decisions)?);
    }
    let node = with_new_children_if_necessary(Arc::clone(node), children)?;
    let Some(join) = node.downcast_ref::<HashJoinExec>() else {
        return Ok(node);
    };
    if *join.partition_mode() != PartitionMode::Partitioned {
        return Ok(node);
    }
    let build_bytes = shuffled_bytes(join.left(), committed_bytes)?;
    let probe_bytes = shuffled_bytes(join.right(), committed_bytes)?;
    let swappable = join.join_type().supports_swap()
        && !join.null_aware
        && join.properties().output_ordering().is_none();
    let mut reason = match (build_bytes, probe_bytes) {
        _ if !swappable => JoinReason::Unswappable,
        (Some(build), Some(probe)) if build > probe => JoinReason::Swapped,
        (Some(_), Some(_)) => JoinReason::BuildSmaller,
        _ => JoinReason::UnknownSizes,
    };
    let mut selected = Arc::clone(&node);
    if reason == JoinReason::Swapped {
        let swapped = fresh(join.swap_inputs(PartitionMode::Partitioned)?)?;
        // The swap restores the planned column order; a plan whose output
        // would differ anyway keeps its join.
        if swapped.schema() == node.schema() {
            selected = swapped;
        } else {
            reason = JoinReason::Unswappable;
        }
    }
    decisions.push(JoinDecision {
        stage,
        join: decisions.len(),
        join_type: *join.join_type(),
        reason,
        build_bytes,
        probe_bytes,
    });
    Ok(selected)
}

/// The committed encoded bytes `input` reads, when it reads one shuffled
/// stage through operators that keep every row.
fn shuffled_bytes(
    input: &Arc<dyn ExecutionPlan>,
    committed_bytes: &dyn Fn(usize) -> Result<u64, QueryError>,
) -> Result<Option<u64>, QueryError> {
    let mut node = input;
    loop {
        if let Some(boundary) = node.as_network_boundary() {
            return match exchange_kind(node)? {
                ExchangeKind::Shuffle => committed_bytes(boundary.input_stage().num()).map(Some),
                ExchangeKind::Broadcast | ExchangeKind::Coalesce => Ok(None),
            };
        }
        // Batch coalescing (deprecated in DataFusion 54, so matched by name)
        // regroups rows without changing them.
        let keeps_rows =
            node.downcast_ref::<ProjectionExec>().is_some() || node.name() == "CoalesceBatchesExec";
        match node.children().as_slice() {
            [child] if keeps_rows => node = *child,
            _ => return Ok(None),
        }
    }
}

/// `swapped` (a hash join, or the projection restoring its column order
/// over one) with fresh execution state: the swap copies the planned join's
/// build-side future, metrics and runtime filter, which belong to that join.
fn fresh(swapped: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>, QueryError> {
    if let Some(join) = swapped.downcast_ref::<HashJoinExec>() {
        return Ok(join.builder().reset_state().build_exec()?);
    }
    let restored = match swapped.children().as_slice() {
        [child] => child
            .downcast_ref::<HashJoinExec>()
            .map(|join| join.builder().reset_state().build_exec())
            .transpose()?,
        _ => None,
    };
    match restored {
        Some(join) => Ok(swapped.with_new_children(vec![join])?),
        None => Err(QueryError::new(
            ErrorCode::Internal,
            "a swapped hash join has an unexpected plan shape",
        )),
    }
}

#[cfg(test)]
mod tests;
