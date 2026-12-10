//! Windows without PARTITION BY computed over ranges of their sort key.
//!
//! DataFusion computes a window without PARTITION BY over all its rows in
//! one partition: the head stage of a staged query merges the sorted
//! outputs of the stage below (S) and computes the window on the owner
//! alone. [`route_windows`] plans such a window as two more stages instead:
//!
//! - R reads S's tasks one to one and routes each row to one of the ranges
//!   ([`RangeRouteExec`]) by the longest ORDER BY prefix that all the
//!   window's expressions share. S no longer sorts.
//! - W runs one task per range: it sorts its range as the window requires
//!   and computes the window over it.
//! - The head reads W's outputs in range order and fixes up the window's
//!   columns ([`RangeConcatExec`]).
//!
//! The split points are chosen once, before R first runs, from a sample of
//! S's committed outputs, and kept in R's plan, so that retries and
//! recomputation route every row alike. Outputs that cannot be read (lost
//! ones, until lineage repair restores them for R) are left out of the
//! sample: split points chosen from the others' keys keep the result exact
//! and only make the ranges less even. When they cannot be chosen (none of
//! the sampled outputs can be read, or the sample does not fit the query's
//! memory), R routes every row to the first range: still exact, only not
//! parallel, and reported as a failed decision. Neither R (an operator the
//! reproducibility rules do not know) nor W (a window) is ever
//! reproducible, so neither is keyed, reused or cached.
//!
//! The head holds the first batch of every range that has rows before it
//! returns a row (so that a range that cannot start fails while the head
//! can still start again). Under a memory limit it starts the ranges in
//! order, [`FIRST_READS`] at a time, so that it reads only that many first
//! batches at once; with none, it starts them all at once, and the node's
//! fetch governor bounds how many read at a time. W returns its rows in
//! batches of the session's batch size that own their buffers
//! ([`CompactBatchesExec`]), and writes a frame of each, so its frames hold
//! that many rows at most, however long a run of peers the window returns
//! at once. So that the first batches and the reads fit, the decision lets
//! only as many ranges receive rows as the head can start in half the
//! query's memory limit, at least one; the other ranges stay empty. It
//! estimates W's frames from W's output schema: a row is as wide as the
//! sampled rows decode to, plus each window column's width by its type (a
//! `min` or `max` of strings or bytes as wide as the longest value its
//! argument takes in the sampled frames), and every frame adds each
//! column's array and the least of its buffers. The head holds each first
//! batch twice (its reader keeps the decoded batch, and the head charges it
//! until it returns it), and the indexes of the ranges' outputs; reading a
//! frame reserves up to about eleven times its size, plus the codec's
//! workspace.
//!
//! Even one range can be too much. The head reads W's frames, which carry
//! the window's columns, where the planned head reads S's narrower ones;
//! but it reads one W frame at a time, where the planned head merges every
//! partition of S at once and pays a frame read's fixed cost, the codec's
//! workspace, for each. So, under a finite memory limit and before any row
//! is known, [`route_windows`] estimates both with every column as narrow
//! as its type and nullability allow (a boolean or validity as a bit,
//! validity only where NULLs may be, strings and bytes as their offsets):
//! what the head holds to start one range whose first batch is full, and
//! what the planned head holds to start merging a full first batch of every
//! partition of S. When one range does not fit in half the limit and the
//! planned head needs less, the window stays as planned, and the
//! `ScalesExec` line of EXPLAIN reports it ([`KeptWindow`]); otherwise it
//! runs over ranges, and the decision gives one range every row when that
//! is all the head can start. Widths that only the rows show escape that
//! check: when wide strings or bytes make even one range too much, the
//! decision still gives one range every row, whatever the planned head
//! would need. The decision's estimate has its limits too: routed strings
//! and bytes count at their average width sampled, so a range of rows wider
//! than the average holds more than it is charged (the other half of the
//! limit absorbs some of it), and dictionaries, which W's batches can carry
//! larger than S's frames, are not counted.
//!
//! A window stays in the head, as planned, unless the result stays exact
//! and the plan reads no more than it must: no LIMIT or other fetch above
//! it (those stop reading early, while every range would run to its end),
//! an input that is exactly the merge of the sorted outputs of a stage of
//! at least two tasks, a routing key that is a prefix of that merge's
//! order, functions and frames that [`range_window`] fixes up, and no
//! aggregate with a FILTER, which datafusion-proto 54 drops when it encodes
//! a window for a task.

use std::sync::Arc;
use std::time::Duration;

use datafusion::arrow::array::{
    new_empty_array, new_null_array, Array, AsArray, OffsetSizeTrait, RecordBatch, UInt32Array,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::compute::take;
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{internal_err, Result};
use datafusion::execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{Partitioning, PhysicalExpr, PhysicalSortExpr};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::windows::{BoundedWindowAggExec, PlainAggregateWindowExpr};
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{
    NetworkBoundary, NetworkBoundaryExt, NetworkCoalesceExec, NetworkShuffleExec, Stage,
};
use futures::StreamExt;
use uuid::Uuid;

use super::{Coordinator, StagePlan};
use crate::error::{ErrorCode, QueryError};
use crate::scales::indexed::{frame_read_bytes, index_read_bytes};
use crate::scales::{
    choose_splitters, range_window, splitters_schema, CompactBatchesExec, ObjectCompression,
    PartitionObject, RangeConcatExec, RangeRouteExec, RangeWindow, ScalesStorage, StageManifest,
    OBJECT_READ_ATTEMPTS,
};

/// Frames of the routed stage's committed outputs read to choose split
/// points, at most.
const SAMPLE_FRAMES: u64 = 64;

/// Keys sampled per range, about, so that the ranges hold about equally
/// many rows.
const SAMPLE_ROWS_PER_RANGE: usize = 128;

/// Committed objects sampled at once.
const SAMPLE_READS: usize = 8;

/// The part of the query's memory limit (one in this many) that the head
/// may take to start the ranges that have rows: to hold their first
/// batches and their outputs' indexes, and to read [`FIRST_READS`] first
/// batches at once. The rest covers the rest of the head.
const FIRST_BATCHES_SHARE: usize = 2;

/// Ranges whose first batches the head reads at once, at most, in order,
/// under a memory limit.
const FIRST_READS: usize = 2;

/// Where a stage that routes the rows of a window to ranges of its sort key
/// splits them, chosen before it first runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeDecision {
    pub stage: usize,
    /// The ranges, each computed by one task of the stage that reads it.
    pub ranges: usize,
    /// The split points chosen: `ranges - 1`, or fewer when the sampled
    /// keys repeat or are few, or when the head could not start that many
    /// ranges with rows in its memory (some ranges are then empty); none
    /// when the decision failed.
    pub split_points: usize,
    /// Committed rows whose keys were sampled.
    pub sampled_rows: u64,
    /// Whether choosing the split points failed, so that every row went to
    /// the first range.
    pub failed: bool,
}

/// A window that ranges of its sort key could compute, kept in the head as
/// planned because the head could not start even one range in its share
/// of the query's memory limit ([`FIRST_BATCHES_SHARE`]), and the planned
/// head needs less to start, as estimated before any row is known with
/// every column as narrow as its type allows (see the module
/// documentation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct KeptWindow {
    /// The sorted stage whose merged outputs the window reads.
    pub(super) stage: usize,
    /// The ranges it would have run over.
    pub(super) ranges: usize,
    /// What the head would hold to start one range whose first batch is
    /// full.
    pub(super) one_range_bytes: usize,
    /// What the planned head holds to start merging a full first batch of
    /// every partition of the sorted stage: less than `one_range_bytes`.
    pub(super) planned_head_bytes: usize,
    /// The head's share of the query's memory limit: less than
    /// `one_range_bytes`.
    pub(super) share_bytes: usize,
}

/// `head`, a staged plan's head stage, with every window it can compute
/// over ranges of its sort key planned as stages that do (see the module
/// documentation), over `ranges` ranges, each returning batches of
/// `batch_rows` rows, which it writes with `compression`; new stages are
/// numbered after the plan's. Under a finite memory `limit`, the query's,
/// a window the head could not start one range of, and whose planned head
/// needs less to start, stays as planned, and is returned with the plan
/// ([`KeptWindow`]).
pub(super) fn route_windows(
    head: &Arc<dyn ExecutionPlan>,
    ranges: usize,
    batch_rows: usize,
    compression: ObjectCompression,
    limit: &MemoryLimit,
) -> Result<(Arc<dyn ExecutionPlan>, Vec<KeptWindow>)> {
    let planning = Planning {
        ranges,
        batch_rows,
        compression,
        share: match limit {
            MemoryLimit::Finite(limit) => Some(limit / FIRST_BATCHES_SHARE),
            MemoryLimit::Infinite | MemoryLimit::Unknown => None,
        },
    };
    let mut next = last_stage(head) + 1;
    let mut kept = Vec::new();
    let head = Arc::clone(head)
        .transform_down(|node| {
            // The stages below are not the head's; a fetch stops reading its
            // input early, which no range would.
            if node.fetch().is_some() || node.is_network_boundary() {
                return Ok(Transformed::new(node, false, TreeNodeRecursion::Jump));
            }
            match routed(&node, &planning, next)? {
                Routing::Routed(plan) => {
                    next += 2;
                    Ok(Transformed::new(plan, true, TreeNodeRecursion::Jump))
                }
                Routing::Kept(window) => {
                    kept.push(window);
                    Ok(Transformed::no(node))
                }
                Routing::Planned => Ok(Transformed::no(node)),
            }
        })?
        .data;
    Ok((head, kept))
}

/// How [`route_windows`] plans windows over ranges.
struct Planning {
    ranges: usize,
    /// Rows of a batch of a window stage.
    batch_rows: usize,
    /// Of the window stage's outputs.
    compression: ObjectCompression,
    /// The head's share of the query's memory limit, if finite.
    share: Option<usize>,
}

/// What planning a node as a window over ranges made of it.
enum Routing {
    /// The window, computed over ranges.
    Routed(Arc<dyn ExecutionPlan>),
    /// A window that ranges could compute, kept as planned.
    Kept(KeptWindow),
    /// Not a window that ranges compute: as planned.
    Planned,
}

/// The highest stage number in `plan`.
fn last_stage(plan: &Arc<dyn ExecutionPlan>) -> usize {
    let mut last = 0;
    let _ = plan.apply(|node| {
        if let Some(boundary) = node.as_network_boundary() {
            last = last.max(boundary.input_stage().num());
        }
        Ok(TreeNodeRecursion::Continue)
    });
    last
}

/// `node` computed over `planning.ranges` ranges by stages `num` (R) and
/// `num + 1` (W), when it is a window that can be, unless the head could
/// not start one range and the planned head needs less to start.
fn routed(node: &Arc<dyn ExecutionPlan>, planning: &Planning, num: usize) -> Result<Routing> {
    let &Planning {
        ranges,
        batch_rows,
        compression,
        share,
    } = planning;
    let Some(RangeWindow { keys, fixups }) = range_window(node.as_ref()) else {
        return Ok(Routing::Planned);
    };
    let Some(window) = node.downcast_ref::<BoundedWindowAggExec>() else {
        return Ok(Routing::Planned);
    };
    let Some(merge) = window.input().downcast_ref::<SortPreservingMergeExec>() else {
        return Ok(Routing::Planned);
    };
    let Some(boundary) = merge.input().downcast_ref::<NetworkCoalesceExec>() else {
        return Ok(Routing::Planned);
    };
    let Stage::Local(sorted) = boundary.input_stage() else {
        return Ok(Routing::Planned);
    };
    let ordering = merge.expr();
    // Ranges in order are sorted only by a prefix of the merge's order.
    let prefix = keys.len() <= ordering.len()
        && keys
            .iter()
            .zip(ordering.iter())
            .all(|(key, sort)| key == sort);
    if merge.fetch().is_some() || sorted.tasks < 2 || !prefix || filters_rows(window) {
        return Ok(Routing::Planned);
    }
    // Before any row is known, estimate what the head holds to start one
    // range whose first batch is full, every column of W as narrow as its
    // type allows. When that does not fit in its share of the memory limit,
    // the decision would give every row to one range, which reads W's wide
    // frames one at a time; the planned head merges S's narrower frames,
    // but every partition's at once, and pays a frame read's fixed cost
    // (the codec's workspace) for each. The window stays as planned only
    // when the planned head, estimated alike, needs less.
    if let Some(share) = share {
        let first = FirstBatches::at_least(node.schema(), batch_rows, compression);
        let one_range_bytes = first.charge(ranges, 1, batch_rows);
        if one_range_bytes > share {
            let sorted_frames =
                FirstBatches::at_least(merge.input().schema(), batch_rows, compression);
            let planned_head_bytes = sorted_frames.merging(
                merge.input().properties().partitioning.partition_count(),
                sorted.plan.properties().partitioning.partition_count(),
            );
            if planned_head_bytes < one_range_bytes {
                return Ok(Routing::Kept(KeptWindow {
                    stage: sorted.num,
                    ranges,
                    one_range_bytes,
                    planned_head_bytes,
                    share_bytes: share,
                }));
            }
        }
    }
    // W sorts each range, so S's tasks need not.
    let unsorted = match sorted.plan.downcast_ref::<SortExec>() {
        Some(sort) if sort.preserve_partitioning() && sort.fetch().is_none() => {
            Arc::clone(sort.input())
        }
        _ => Arc::clone(&sorted.plan),
    };
    let query = sorted.query_id;
    let source = NetworkCoalesceExec::try_new(unsorted, sorted.tasks, sorted.tasks)?;
    let source = numbered(&source, query, sorted.num, None)?;
    let schema = source.schema();
    let no_split_points = keys
        .iter()
        .map(|key| Ok(new_empty_array(&key.expr.data_type(&schema)?)))
        .collect::<Result<Vec<_>>>()?;
    let route: Arc<dyn ExecutionPlan> = Arc::new(RangeRouteExec::try_new(
        source,
        keys.clone(),
        no_split_points,
        ranges,
    )?);
    // W's task `i` reads range `i` of every R task. Equal keys share a range,
    // as hashing by them would share a partition.
    let hashed = RepartitionExec::try_new(
        Arc::clone(&route),
        Partitioning::Hash(keys.iter().map(|key| Arc::clone(&key.expr)).collect(), 1),
    )?;
    let shuffle = NetworkShuffleExec::try_new(Arc::new(hashed), sorted.tasks)?;
    let shuffle = numbered(&shuffle, query, num, Some(route))?;
    let sort: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new(ordering.clone(), shuffle));
    let windows = Arc::clone(node).with_new_children(vec![sort])?;
    // W writes a frame of each batch: no more rows than the ranges'
    // decision charges the head for reading.
    let windows: Arc<dyn ExecutionPlan> =
        Arc::new(CompactBatchesExec::try_new(windows, batch_rows)?);
    let windows = NetworkCoalesceExec::try_new(windows, ranges, 1)?;
    let windows = numbered(&windows, query, num + 1, None)?;
    // W's committed outputs need not be read together. Under a memory
    // limit, the head starts the ranges a few at a time, as the decision
    // charges it for; without one, it starts them all at once.
    let concat = RangeConcatExec::try_new(windows, fixups)?;
    let concat = match share {
        Some(_) => concat.with_ranges_at_once(FIRST_READS),
        None => concat,
    };
    Ok(Routing::Routed(Arc::new(concat)))
}

/// `boundary` reading stage `num` of query `query`, which runs `plan`
/// instead of the boundary's input when given.
fn numbered(
    boundary: &dyn NetworkBoundary,
    query: Uuid,
    num: usize,
    plan: Option<Arc<dyn ExecutionPlan>>,
) -> Result<Arc<dyn ExecutionPlan>> {
    let Stage::Local(stage) = boundary.input_stage() else {
        return internal_err!("a new network boundary has a local stage");
    };
    let mut stage = stage.clone();
    stage.query_id = query;
    stage.num = num;
    if let Some(plan) = plan {
        stage.plan = plan;
    }
    let boundary: Arc<dyn ExecutionPlan> = boundary.with_input_stage(Stage::Local(stage))?;
    Ok(boundary)
}

/// Whether an aggregate of `window` has a FILTER. datafusion-proto 54
/// encodes window aggregates without it, so a task would aggregate every
/// row. `PlainAggregateWindowExpr` keeps its filter private; its debug form
/// ends with it, and any other form counts as a filter.
fn filters_rows(window: &BoundedWindowAggExec) -> bool {
    window.window_expr().iter().any(|expr| {
        expr.as_any()
            .downcast_ref::<PlainAggregateWindowExpr>()
            .is_some_and(|aggregate| !format!("{aggregate:?}").ends_with(", filter: None }"))
    })
}

impl Coordinator {
    /// Choose, once and before it first runs, where the ranges `stage`
    /// routes rows to split, when it routes rows to ranges: from a sample of
    /// the committed outputs of the stage it reads, which has committed,
    /// leaving out those that cannot be read. A decision that fails because
    /// none of them can be read or the sample cannot be charged routes every
    /// row to the first range.
    pub(super) async fn route(
        &self,
        stage: &StagePlan,
        context: &Arc<TaskContext>,
        storage: &ScalesStorage,
    ) -> Result<(), QueryError> {
        let Some(route) = stage.plan.downcast_ref::<RangeRouteExec>() else {
            return Ok(());
        };
        if stage.routed.get().is_some() {
            return Ok(());
        }
        let decided =
            self.split(stage, route, context, storage)
                .await
                .and_then(|decided| {
                    match self
                        .runtime
                        .faults()
                        .and_then(|faults| faults.while_routing(&self.query, stage.num))
                    {
                        Some(error) => Err(error),
                        None => Ok(decided),
                    }
                });
        let (plan, decision) = match decided {
            Ok(decided) => decided,
            Err(error)
                if matches!(
                    error.code,
                    ErrorCode::IntermediateUnavailable
                        | ErrorCode::IntermediateMissing
                        | ErrorCode::ResourcesExhausted
                ) =>
            {
                tracing::warn!(
                    query = %self.query,
                    stage = stage.num,
                    code = error.code.as_str(),
                    error = %error.message,
                    "choosing the split points of a range stage failed: \
                     every row goes to its first range"
                );
                let failed = RangeDecision {
                    stage: stage.num,
                    ranges: route.ranges(),
                    split_points: 0,
                    sampled_rows: 0,
                    failed: true,
                };
                (Arc::clone(&stage.plan), failed)
            }
            Err(error) => return Err(error),
        };
        tracing::debug!(
            query = %self.query,
            stage = decision.stage,
            ranges = decision.ranges,
            split_points = decision.split_points,
            sampled_rows = decision.sampled_rows,
            "range stage decision"
        );
        self.progress.routed(decision);
        if stage.routed.set(plan).is_err() {
            return Err(QueryError::new(
                ErrorCode::Internal,
                format!("the ranges of stage {} were split twice", stage.num),
            ));
        }
        Ok(())
    }

    /// `stage`'s plan with split points chosen from a sample of the keys
    /// its input committed.
    async fn split(
        &self,
        stage: &StagePlan,
        route: &RangeRouteExec,
        context: &Arc<TaskContext>,
        storage: &ScalesStorage,
    ) -> Result<(Arc<dyn ExecutionPlan>, RangeDecision), QueryError> {
        let &[input] = &stage.inputs[..] else {
            return Err(QueryError::new(
                ErrorCode::Internal,
                format!("range stage {} reads one stage", stage.num),
            ));
        };
        let manifest = self.manifest(input)?;
        let (batches, window) = self.ranges_window(stage.num)?;
        let schema = route.input().schema();
        let keys_schema = splitters_schema(route.keys(), &schema)?;
        let sample = Sample {
            storage,
            schema,
            keys: route.keys(),
            keys_schema: Arc::clone(&keys_schema),
            values: variable_width_arguments(window),
            pool: context.memory_pool(),
        };
        let sampled = sample.keys(&manifest, route.ranges()).await?;
        if sampled.unreadable > 0 {
            tracing::debug!(
                query = %self.query,
                stage = stage.num,
                unreadable = sampled.unreadable,
                "outputs that cannot be read are left out of the sample of a range stage"
            );
        }
        // The sampled keys are the columns of their own batches.
        let keys: Vec<PhysicalSortExpr> = route
            .keys()
            .iter()
            .enumerate()
            .map(|(index, key)| {
                let column = Column::new(keys_schema.field(index).name(), index);
                PhysicalSortExpr::new(Arc::new(column), key.options)
            })
            .collect();
        let first = FirstBatches::new(
            window.schema(),
            window.input().schema().fields().len(),
            sampled.row_bytes(),
            &sampled.longest,
            batches.rows(),
            self.config.compression,
        );
        let ranges = affordable_ranges(
            route.ranges(),
            context.memory_pool().memory_limit(),
            manifest.rows(),
            &first,
        );
        if ranges < route.ranges() {
            tracing::debug!(
                query = %self.query,
                stage = stage.num,
                ranges = route.ranges(),
                affordable = ranges,
                "the head can start fewer ranges with rows than planned in its memory: \
                 the others stay empty"
            );
        }
        let splitters = choose_splitters(&keys, &keys_schema, &sampled.keys, ranges)?;
        let decision = RangeDecision {
            stage: stage.num,
            ranges: route.ranges(),
            split_points: splitters.first().map_or(0, |points| points.len()),
            sampled_rows: sampled
                .keys
                .iter()
                .map(|batch| batch.num_rows() as u64)
                .sum(),
            failed: false,
        };
        let plan = RangeRouteExec::try_new(
            Arc::clone(route.input()),
            route.keys().to_vec(),
            splitters,
            route.ranges(),
        )?;
        Ok((Arc::new(plan), decision))
    }

    /// The window that the stage reading range stage `num` computes over
    /// each range, and how that stage returns the window's rows.
    fn ranges_window(
        &self,
        num: usize,
    ) -> Result<(&CompactBatchesExec, &BoundedWindowAggExec), QueryError> {
        self.stages
            .iter()
            .find(|(_, stage)| stage.inputs.contains(&num))
            .and_then(|(_, stage)| {
                let batches = stage.plan.downcast_ref::<CompactBatchesExec>()?;
                let window = batches.input().downcast_ref::<BoundedWindowAggExec>()?;
                Some((batches, window))
            })
            .ok_or_else(|| {
                QueryError::new(
                    ErrorCode::Internal,
                    format!("no stage computes a window over the ranges of stage {num}"),
                )
            })
    }
}

/// For each output column of `window`, the argument whose values it takes
/// when their width varies (a `min` or `max` of strings or bytes).
fn variable_width_arguments(window: &BoundedWindowAggExec) -> Vec<Option<Arc<dyn PhysicalExpr>>> {
    window
        .window_expr()
        .iter()
        .map(|expr| {
            let varies = expr
                .field()
                .is_ok_and(|field| fixed_width(field.data_type()).is_none());
            if varies {
                expr.expressions().first().cloned()
            } else {
                None
            }
        })
        .collect()
}

/// Bytes of a value of `data_type` when all its values are as wide: none
/// for strings and bytes. A boolean takes a bit, counted as a byte.
fn fixed_width(data_type: &DataType) -> Option<usize> {
    match data_type {
        DataType::Boolean => Some(1),
        DataType::FixedSizeBinary(size) => usize::try_from(*size).ok(),
        data_type => data_type.primitive_width(),
    }
}

/// Decoded bytes per row, at most about, of a window output column of
/// `data_type` whose values are at most `longest` bytes long: its value,
/// with the offset or view of a value whose width varies, and a byte for
/// its validity bit.
fn window_column_bytes(data_type: &DataType, longest: usize) -> usize {
    let value = match data_type {
        DataType::Utf8 | DataType::Binary => longest.saturating_add(4),
        DataType::LargeUtf8 | DataType::LargeBinary => longest.saturating_add(8),
        DataType::Utf8View | DataType::BinaryView => longest.saturating_add(16),
        data_type => fixed_width(data_type).unwrap_or(longest),
    };
    value.saturating_add(1)
}

/// Decoded bits of a value of a column of `field`, at least: a boolean's
/// bit, the offset or view of a string or bytes, a fixed-width type's
/// width, none for other types, and a validity bit when it may be NULL.
fn least_column_bits(field: &Field) -> usize {
    let value = match field.data_type() {
        DataType::Boolean => 1,
        DataType::Utf8 | DataType::Binary => 32,
        DataType::LargeUtf8 | DataType::LargeBinary => 64,
        DataType::Utf8View | DataType::BinaryView => 128,
        data_type => fixed_width(data_type).map_or(0, |bytes| bytes.saturating_mul(8)),
    };
    value.saturating_add(usize::from(field.is_nullable()))
}

/// Decoded bytes of a frame of `schema` besides its rows': each column's
/// array, and the least of its buffers (a one-row array of NULLs has them).
fn frame_bytes(schema: &Schema) -> usize {
    schema
        .fields()
        .iter()
        .map(|field| new_null_array(field.data_type(), 1).get_array_memory_size())
        .fold(0, usize::saturating_add)
}

/// The bytes of the longest of `values`, strings or bytes; 0 for values of
/// other types.
fn longest_value(values: &dyn Array) -> usize {
    fn longest<O: OffsetSizeTrait>(offsets: &OffsetBuffer<O>) -> usize {
        offsets
            .windows(2)
            .map(|pair| (pair[1] - pair[0]).as_usize())
            .max()
            .unwrap_or(0)
    }
    // A view's low 32 bits are its value's length.
    let longest_view = |views: &[u128]| views.iter().map(|view| *view as u32 as usize).max();
    match values.data_type() {
        DataType::Utf8 => longest(values.as_string::<i32>().offsets()),
        DataType::LargeUtf8 => longest(values.as_string::<i64>().offsets()),
        DataType::Binary => longest(values.as_binary::<i32>().offsets()),
        DataType::LargeBinary => longest(values.as_binary::<i64>().offsets()),
        DataType::Utf8View => longest_view(values.as_string_view().views()).unwrap_or(0),
        DataType::BinaryView => longest_view(values.as_binary_view().views()).unwrap_or(0),
        _ => 0,
    }
}

/// What the head holds, at most about, to start the ranges of a window
/// stage (W): the first batch of each range that has rows, twice (its
/// reader keeps the decoded batch, and the head charges it until it returns
/// it), the frames it reads at once ([`FIRST_READS`]), and the indexes of
/// the ranges' outputs, which their readers hold.
#[derive(Debug, Clone)]
struct FirstBatches {
    /// Rows of a frame, at most: W writes a frame of each batch it returns
    /// ([`CompactBatchesExec`]).
    frame_rows: usize,
    /// Decoded bytes of a row of W, about.
    row_bytes: usize,
    /// Decoded bytes of a frame besides its rows' ([`frame_bytes`]).
    frame_bytes: usize,
    /// W's output schema, which every frame holds.
    schema: SchemaRef,
    compression: ObjectCompression,
}

impl FirstBatches {
    /// Estimated for W of output `schema`, whose first `routed` columns are
    /// those of the rows routed to the ranges and the rest the window's, from
    /// `row_bytes`, the decoded bytes of a sampled routed row, and `longest`,
    /// for each window column, the longest value sampled of the argument it
    /// takes its values from, if their width varies. W returns batches of
    /// `frame_rows` rows and writes them with `compression`.
    fn new(
        schema: SchemaRef,
        routed: usize,
        row_bytes: usize,
        longest: &[usize],
        frame_rows: usize,
        compression: ObjectCompression,
    ) -> Self {
        let window_bytes = schema.fields()[routed.min(schema.fields().len())..]
            .iter()
            .zip(longest.iter().copied().chain(std::iter::repeat(0)))
            .map(|(field, longest)| window_column_bytes(field.data_type(), longest))
            .fold(0, usize::saturating_add);
        Self {
            frame_rows: frame_rows.max(1),
            row_bytes: row_bytes.saturating_add(window_bytes),
            frame_bytes: frame_bytes(&schema),
            schema,
            compression,
        }
    }

    /// Estimated for frames of `schema` of `frame_rows` rows, written with
    /// `compression`, before any row is known: every column as narrow as
    /// its type and nullability allow ([`least_column_bits`]), so that
    /// rows count no more than [`Self::new`] counts them once sampled.
    fn at_least(schema: SchemaRef, frame_rows: usize, compression: ObjectCompression) -> Self {
        let row_bits = schema
            .fields()
            .iter()
            .map(|field| least_column_bits(field))
            .fold(0, usize::saturating_add);
        Self {
            frame_rows: frame_rows.max(1),
            row_bytes: row_bits / 8,
            frame_bytes: frame_bytes(&schema),
            schema,
            compression,
        }
    }

    /// Decoded bytes of `frames` frames of `rows` rows in all.
    fn decoded(&self, rows: usize, frames: usize) -> usize {
        rows.saturating_mul(self.row_bytes)
            .saturating_add(frames.saturating_mul(self.frame_bytes))
    }

    /// What reading `frames` frames of `rows` rows in all at once charges.
    /// A frame's charge grows by the same for every decoded byte
    /// ([`frame_read_bytes`]), so this is one frame's of all their bytes
    /// and the charge of an empty frame for each of the others.
    fn read(&self, rows: usize, frames: usize) -> usize {
        let read = |decoded| frame_read_bytes(decoded, &self.schema, self.compression);
        match frames {
            0 => 0,
            frames => {
                read(self.decoded(rows, frames)).saturating_add(read(0).saturating_mul(frames - 1))
            }
        }
    }

    /// What the head holds, at most about, to start `ranges` ranges when
    /// `with_rows` of them share `rows` rows.
    fn charge(&self, ranges: usize, with_rows: usize, rows: usize) -> usize {
        // A first batch holds a frame's rows at most, and they all hold
        // every row at most.
        let first_rows = rows.min(with_rows.saturating_mul(self.frame_rows));
        let held = self.decoded(first_rows, with_rows).saturating_mul(2);
        let reads = FIRST_READS.min(with_rows);
        let reading = self.read(rows.min(reads.saturating_mul(self.frame_rows)), reads);
        // Every range's output has an index of an entry per frame; frames
        // hold `frame_rows` rows but a range's last. An index's charge also
        // grows by the same for every frame.
        let frames = rows.div_ceil(self.frame_rows).saturating_add(with_rows);
        let indexes = index_read_bytes(frames, 1)
            .saturating_add(index_read_bytes(0, 1).saturating_mul(ranges.saturating_sub(1)));
        held.saturating_add(reading).saturating_add(indexes)
    }

    /// What a head that merges `inputs` outputs written in these frames
    /// holds, at most about, to start, estimated as [`Self::charge`]
    /// estimates one range's start: the first batch of each input, full,
    /// twice (its reader keeps the decoded batch, and the merge charges it
    /// until it has merged it), every first frame read at once, and the
    /// index each reader holds, of an output of `partitions` partitions of
    /// a frame each.
    fn merging(&self, inputs: usize, partitions: usize) -> usize {
        let held = self.decoded(self.frame_rows, 1).saturating_mul(2);
        let reading = self.read(self.frame_rows, 1);
        let index = index_read_bytes(partitions, partitions);
        held.saturating_add(reading)
            .saturating_add(index)
            .saturating_mul(inputs)
    }
}

/// The ranges, of `ranges`, that may receive the `rows` rows: as many as
/// the head can start in its share of the query's memory `limit`
/// ([`FIRST_BATCHES_SHARE`]), as `first` charges them, and at least one.
/// Every range may when the query has no limit, or when the head can start
/// them all however the rows fall into them.
fn affordable_ranges(ranges: usize, limit: MemoryLimit, rows: u64, first: &FirstBatches) -> usize {
    let MemoryLimit::Finite(limit) = limit else {
        return ranges;
    };
    let share = limit / FIRST_BATCHES_SHARE;
    let rows = usize::try_from(rows).unwrap_or(usize::MAX);
    // At most one range per row has any.
    let fits = |with_rows: usize| first.charge(ranges, with_rows.min(rows), rows) <= share;
    (2..=ranges)
        .take_while(|&with_rows| fits(with_rows))
        .last()
        .unwrap_or(1)
}

/// Keys sampled from a stage's committed outputs.
#[derive(Default)]
struct Sampled {
    keys: Vec<RecordBatch>,
    /// Rows of the frames the keys were taken from, and their decoded
    /// bytes.
    frame_rows: usize,
    frame_bytes: usize,
    /// For each of [`Sample::values`], the bytes of the longest value it
    /// took in those frames.
    longest: Vec<usize>,
    /// The keys' charge, which covers their row format too.
    memory: Vec<MemoryReservation>,
    /// Outputs to sample that could not be read.
    unreadable: usize,
}

impl Sampled {
    /// Decoded bytes of a sampled row, on average.
    fn row_bytes(&self) -> usize {
        match self.frame_rows {
            0 => 0,
            rows => self.frame_bytes.div_ceil(rows),
        }
    }
}

/// Samples the routing keys of a stage's committed outputs.
struct Sample<'a> {
    storage: &'a ScalesStorage,
    /// Of the committed outputs.
    schema: SchemaRef,
    keys: &'a [PhysicalSortExpr],
    /// Of the sampled keys: one column per key.
    keys_schema: SchemaRef,
    /// Values whose longest the sampled frames take is sampled too, where
    /// given: the arguments of the window's functions whose values vary in
    /// width.
    values: Vec<Option<Arc<dyn PhysicalExpr>>>,
    pool: &'a Arc<dyn MemoryPool>,
}

impl Sample<'_> {
    /// The keys of about `ranges` * [`SAMPLE_ROWS_PER_RANGE`] rows spread
    /// over all the rows `manifest` committed: those of the frames holding
    /// up to [`SAMPLE_FRAMES`] evenly spaced rows, each frame thinned to
    /// evenly spaced rows. Outputs that cannot be read, lost ones included,
    /// are left out unless none can be read: split points chosen from any
    /// of the keys keep the result exact, only the ranges less even.
    async fn keys(&self, manifest: &StageManifest, ranges: usize) -> Result<Sampled, QueryError> {
        let mut sampled = Sampled {
            longest: vec![0; self.values.len()],
            ..Sampled::default()
        };
        let total = manifest.rows();
        let frames = manifest
            .objects()
            .map(|object| object.batches)
            .sum::<u64>()
            .min(SAMPLE_FRAMES);
        if total == 0 || frames == 0 {
            return Ok(sampled);
        }
        let per_frame = (SAMPLE_ROWS_PER_RANGE * ranges).div_ceil(frames as usize);
        let mut positions = (0..frames)
            .map(|frame| {
                let middle = u128::from(2 * frame + 1) * u128::from(total) / u128::from(2 * frames);
                middle as u64
            })
            .peekable();
        let mut reads = Vec::new();
        let mut first = 0;
        for object in manifest.objects() {
            let end = first + object.rows;
            let mut picked = Vec::new();
            while let Some(position) = positions.next_if(|position| *position < end) {
                picked.push(position - first);
            }
            first = end;
            // Every staged task writes indexed outputs.
            if !picked.is_empty() && object.index.is_some() {
                reads.push(self.read(object, picked, per_frame));
            }
        }
        let mut reads = futures::stream::iter(reads).buffer_unordered(SAMPLE_READS);
        let (mut read_any, mut unreadable) = (false, None);
        while let Some(read) = reads.next().await {
            let read = match read {
                Ok(read) => read,
                Err(error)
                    if matches!(
                        error.code,
                        ErrorCode::IntermediateUnavailable | ErrorCode::IntermediateMissing
                    ) =>
                {
                    sampled.unreadable += 1;
                    unreadable.get_or_insert(error);
                    continue;
                }
                Err(error) => return Err(error),
            };
            read_any = true;
            sampled.keys.extend(read.keys);
            sampled.frame_rows += read.frame_rows;
            sampled.frame_bytes += read.frame_bytes;
            for (longest, read) in sampled.longest.iter_mut().zip(read.longest) {
                *longest = (*longest).max(read);
            }
            sampled.memory.extend(read.memory);
        }
        match unreadable {
            Some(error) if !read_any => Err(error),
            _ => Ok(sampled),
        }
    }

    /// The thinned keys of the frames of `object` holding its rows at
    /// `positions`. A read that fails for a reason another read may avoid
    /// starts again, as a consumer's does.
    async fn read(
        &self,
        object: &PartitionObject,
        positions: Vec<u64>,
        per_frame: usize,
    ) -> Result<Sampled, QueryError> {
        let mut failures = 0;
        loop {
            let memory = MemoryConsumer::new("ScalesRangeSample").register(self.pool);
            let mut sampled = Sampled {
                longest: vec![0; self.values.len()],
                ..Sampled::default()
            };
            let read = self
                .storage
                .read_indexed_frames(
                    object.clone(),
                    Arc::clone(&self.schema),
                    Arc::clone(self.pool),
                    &positions,
                    |frame| {
                        sampled.frame_rows += frame.num_rows();
                        sampled.frame_bytes += frame.get_array_memory_size();
                        for (longest, value) in sampled.longest.iter_mut().zip(&self.values) {
                            if let Some(value) = value {
                                let values =
                                    value.evaluate(&frame)?.into_array(frame.num_rows())?;
                                *longest = (*longest).max(longest_value(&values));
                            }
                        }
                        let keys = self.thin(&frame, per_frame)?;
                        // The batch, and the rows choosing split points
                        // makes of it.
                        memory.try_grow(2 * keys.get_array_memory_size())?;
                        sampled.keys.push(keys);
                        Ok(())
                    },
                )
                .await;
            let error = match read {
                Ok(()) => {
                    sampled.memory.push(memory);
                    return Ok(sampled);
                }
                Err(error) => QueryError::from_datafusion(&error),
            };
            failures += 1;
            if error.code != ErrorCode::IntermediateUnavailable || failures >= OBJECT_READ_ATTEMPTS
            {
                return Err(error);
            }
            tokio::time::sleep(Duration::from_millis(50 << failures)).await;
        }
    }

    /// The keys of up to `count` rows of `frame`, evenly spaced among them.
    /// They are copied, so the frame's buffers go with it.
    fn thin(&self, frame: &RecordBatch, count: usize) -> Result<RecordBatch> {
        let rows = frame.num_rows();
        let count = count.min(rows);
        // A batch's rows are numbered in 32 bits.
        let indices =
            UInt32Array::from_iter_values((0..count).map(|index| (index * rows / count) as u32));
        let columns = self
            .keys
            .iter()
            .map(|key| {
                let column = key.expr.evaluate(frame)?.into_array(rows)?;
                Ok(take(&column, &indices, None)?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(RecordBatch::try_new(
            Arc::clone(&self.keys_schema),
            columns,
        )?)
    }
}

#[cfg(test)]
mod tests;
