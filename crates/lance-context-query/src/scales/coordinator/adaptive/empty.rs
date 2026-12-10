//! Empty-stage elimination: a stage whose committed inputs prove that it
//! produces no rows runs no tasks.
//!
//! The proof is conservative. Starting from the committed row counts of the
//! stages it reads, it follows only operators that never produce a row from
//! no rows: projections, filters, sorts, limits, repartitions (by hash or
//! by sort-key range), windows, grouped aggregates (not global aggregates
//! or grouping sets, which return a row for empty input), unions of empty
//! inputs and joins whose preserved inputs are empty. Any other operator,
//! and any scan, counts as producing rows.

use std::sync::Arc;

use datafusion::common::JoinType;
use datafusion::physical_plan::aggregates::AggregateExec;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{
    CrossJoinExec, HashJoinExec, NestedLoopJoinExec, SortMergeJoinExec, SymmetricHashJoinExec,
};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::union::{InterleaveExec, UnionExec};
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::NetworkBoundaryExt;

use crate::error::QueryError;

/// Operators with one input that never produce a row from no rows.
const ROW_PRESERVING: &[&str] = &[
    "CoalesceBatchesExec",
    "CompactBatchesExec",
    "CoalescePartitionsExec",
    "CooperativeExec",
    "RepartitionExec",
    "RangeRouteExec",
    "SortExec",
    "SortPreservingMergeExec",
    "GlobalLimitExec",
    "LocalLimitExec",
    "BoundedWindowAggExec",
    "WindowAggExec",
    "UnnestExec",
];

/// Whether `plan`, a stage's plan, provably produces no rows, given
/// `committed_rows`, the rows each input stage it reads committed.
pub(in super::super) fn produces_no_rows(
    plan: &Arc<dyn ExecutionPlan>,
    committed_rows: &dyn Fn(usize) -> Result<u64, QueryError>,
) -> Result<bool, QueryError> {
    if let Some(boundary) = plan.as_network_boundary() {
        return Ok(committed_rows(boundary.input_stage().num())? == 0);
    }
    let children = plan.children();
    let empty = |child: &Arc<dyn ExecutionPlan>| produces_no_rows(child, committed_rows);
    let join = |join_type, left, right| join_is_empty(join_type, left, right, committed_rows);
    if let Some(hash) = plan.downcast_ref::<HashJoinExec>() {
        return join(*hash.join_type(), hash.left(), hash.right());
    }
    if let Some(merge) = plan.downcast_ref::<SortMergeJoinExec>() {
        return join(merge.join_type(), merge.left(), merge.right());
    }
    if let Some(nested) = plan.downcast_ref::<NestedLoopJoinExec>() {
        return join(*nested.join_type(), nested.left(), nested.right());
    }
    if let Some(symmetric) = plan.downcast_ref::<SymmetricHashJoinExec>() {
        return join(*symmetric.join_type(), symmetric.left(), symmetric.right());
    }
    if let Some(cross) = plan.downcast_ref::<CrossJoinExec>() {
        return join(JoinType::Inner, cross.left(), cross.right());
    }
    if plan.downcast_ref::<UnionExec>().is_some() || plan.downcast_ref::<InterleaveExec>().is_some()
    {
        for child in children {
            if !empty(child)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    if plan.downcast_ref::<EmptyExec>().is_some() {
        return Ok(true);
    }
    let preserves = if let Some(aggregate) = plan.downcast_ref::<AggregateExec>() {
        // A global aggregate, and the empty grouping set of CUBE, ROLLUP and
        // GROUPING SETS, return a row for no input.
        let group_by = aggregate.group_expr();
        !group_by.expr().is_empty() && !group_by.has_grouping_set()
    } else {
        plan.downcast_ref::<ProjectionExec>().is_some()
            || plan.downcast_ref::<FilterExec>().is_some()
            || ROW_PRESERVING.contains(&plan.name())
    };
    match children.as_slice() {
        [child] if preserves => empty(child),
        _ => Ok(false),
    }
}

/// Whether a join of `join_type` produces no rows: when an input whose rows
/// it can return unmatched, or every input it needs a match from, is empty.
fn join_is_empty(
    join_type: JoinType,
    left: &Arc<dyn ExecutionPlan>,
    right: &Arc<dyn ExecutionPlan>,
    committed_rows: &dyn Fn(usize) -> Result<u64, QueryError>,
) -> Result<bool, QueryError> {
    let empty = |child| produces_no_rows(child, committed_rows);
    Ok(match join_type {
        JoinType::Inner | JoinType::LeftSemi | JoinType::RightSemi => empty(left)? || empty(right)?,
        JoinType::Left | JoinType::LeftAnti | JoinType::LeftMark => empty(left)?,
        JoinType::Right | JoinType::RightAnti | JoinType::RightMark => empty(right)?,
        JoinType::Full => empty(left)? && empty(right)?,
    })
}

#[cfg(test)]
mod tests;
