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
//! can still start again), and so reads all the ranges at once; reads of
//! committed outputs share the node's fetch limit anyway. So that those
//! reads fit, the decision lets only as many ranges receive rows as the
//! head can read the first batches of at once in half the query's memory
//! limit, estimated from the sampled rows' decoded size at the session's
//! batch size and from what a reader reserves to read and decode a frame
//! (up to about eleven times its batch, plus the codec's workspace); the
//! other ranges stay empty.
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

use datafusion::arrow::array::{new_empty_array, RecordBatch, UInt32Array};
use datafusion::arrow::compute::take;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{internal_err, Result};
use datafusion::execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{Partitioning, PhysicalSortExpr};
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
use crate::scales::indexed::frame_read_bytes;
use crate::scales::{
    choose_splitters, range_window, splitters_schema, PartitionObject, RangeConcatExec,
    RangeRouteExec, RangeWindow, ScalesStorage, StageManifest, OBJECT_READ_ATTEMPTS,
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
/// may take to read the first batches of the ranges that have rows at once.
/// The rest covers the window's columns, which widen the sampled rows, and
/// the rest of the head.
const FIRST_BATCHES_SHARE: usize = 2;

/// Where a stage that routes the rows of a window to ranges of its sort key
/// splits them, chosen before it first runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeDecision {
    pub stage: usize,
    /// The ranges, each computed by one task of the stage that reads it.
    pub ranges: usize,
    /// The split points chosen: `ranges - 1`, or fewer when the sampled
    /// keys repeat or are few, or when the head could not read the first
    /// batches of that many ranges at once in its memory (some ranges are
    /// then empty); none when the decision failed.
    pub split_points: usize,
    /// Committed rows whose keys were sampled.
    pub sampled_rows: u64,
    /// Whether choosing the split points failed, so that every row went to
    /// the first range.
    pub failed: bool,
}

/// `head`, a staged plan's head stage, with every window it can compute
/// over ranges of its sort key planned as stages that do (see the module
/// documentation), over `ranges` ranges; new stages are numbered after the
/// plan's.
pub(super) fn route_windows(
    head: &Arc<dyn ExecutionPlan>,
    ranges: usize,
) -> Result<Arc<dyn ExecutionPlan>> {
    let mut next = last_stage(head) + 1;
    Arc::clone(head)
        .transform_down(|node| {
            // The stages below are not the head's; a fetch stops reading its
            // input early, which no range would.
            if node.fetch().is_some() || node.is_network_boundary() {
                return Ok(Transformed::new(node, false, TreeNodeRecursion::Jump));
            }
            match routed(&node, ranges, next)? {
                Some(plan) => {
                    next += 2;
                    Ok(Transformed::new(plan, true, TreeNodeRecursion::Jump))
                }
                None => Ok(Transformed::no(node)),
            }
        })
        .map(|transformed| transformed.data)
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

/// `node` computed over `ranges` ranges by stages `num` (R) and `num + 1`
/// (W), when it is a window that can be.
fn routed(
    node: &Arc<dyn ExecutionPlan>,
    ranges: usize,
    num: usize,
) -> Result<Option<Arc<dyn ExecutionPlan>>> {
    let Some(RangeWindow { keys, fixups }) = range_window(node.as_ref()) else {
        return Ok(None);
    };
    let Some(window) = node.downcast_ref::<BoundedWindowAggExec>() else {
        return Ok(None);
    };
    let Some(merge) = window.input().downcast_ref::<SortPreservingMergeExec>() else {
        return Ok(None);
    };
    let Some(boundary) = merge.input().downcast_ref::<NetworkCoalesceExec>() else {
        return Ok(None);
    };
    let Stage::Local(sorted) = boundary.input_stage() else {
        return Ok(None);
    };
    let ordering = merge.expr();
    // Ranges in order are sorted only by a prefix of the merge's order.
    let prefix = keys.len() <= ordering.len()
        && keys
            .iter()
            .zip(ordering.iter())
            .all(|(key, sort)| key == sort);
    if merge.fetch().is_some() || sorted.tasks < 2 || !prefix || filters_rows(window) {
        return Ok(None);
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
    let windows = NetworkCoalesceExec::try_new(windows, ranges, 1)?;
    let windows = numbered(&windows, query, num + 1, None)?;
    Ok(Some(Arc::new(RangeConcatExec::try_new(windows, fixups)?)))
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
        let schema = route.input().schema();
        let keys_schema = splitters_schema(route.keys(), &schema)?;
        let sample = Sample {
            storage,
            schema,
            keys: route.keys(),
            keys_schema: Arc::clone(&keys_schema),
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
        let compression = self.config.compression;
        let ranges = affordable_ranges(
            route.ranges(),
            context.memory_pool().memory_limit(),
            manifest.rows(),
            sampled.row_bytes(),
            context.session_config().batch_size(),
            |bytes| frame_read_bytes(bytes, &sample.schema, compression),
        );
        if ranges < route.ranges() {
            tracing::debug!(
                query = %self.query,
                stage = stage.num,
                ranges = route.ranges(),
                affordable = ranges,
                "the head can read the first batches of fewer ranges than planned \
                 at once: the others stay empty"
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
}

/// The ranges, of `ranges`, that may receive rows: as many as the head can
/// read the first batches of at once in its share of the query's memory
/// `limit` ([`FIRST_BATCHES_SHARE`]). A first batch holds up to
/// `batch_size` of the `rows`, of `row_bytes` decoded bytes each, and
/// `frame` charges reading a batch by its decoded bytes: what its reader
/// reserves to read and decode it, which grows by the same for every byte
/// and covers what the reader and [`RangeConcatExec`] hold once it is
/// decoded. The rows are the routed stage's, sampled; the window's columns
/// widen them. Every range may when the query has no limit, or when the
/// first batches fit however the rows fall into the ranges.
fn affordable_ranges(
    ranges: usize,
    limit: MemoryLimit,
    rows: u64,
    row_bytes: usize,
    batch_size: usize,
    frame: impl Fn(usize) -> usize,
) -> usize {
    let MemoryLimit::Finite(limit) = limit else {
        return ranges;
    };
    let share = limit / FIRST_BATCHES_SHARE;
    let rows = usize::try_from(rows).unwrap_or(usize::MAX);
    // The first batches hold every row at most, and at most one range per
    // row has any: a frame of every row, and an empty one for each of the
    // others.
    let others = ranges.min(rows).saturating_sub(1);
    let every_row =
        frame(rows.saturating_mul(row_bytes)).saturating_add(frame(0).saturating_mul(others));
    if rows == 0 || every_row <= share {
        return ranges;
    }
    (share / frame(batch_size.saturating_mul(row_bytes)).max(1)).clamp(1, ranges)
}

/// Keys sampled from a stage's committed outputs.
#[derive(Default)]
struct Sampled {
    keys: Vec<RecordBatch>,
    /// Rows of the frames the keys were taken from, and their decoded
    /// bytes.
    frame_rows: usize,
    frame_bytes: usize,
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
        let mut sampled = Sampled::default();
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
            let mut sampled = Sampled::default();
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
