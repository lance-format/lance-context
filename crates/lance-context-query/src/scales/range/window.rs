//! Windows computed over each range separately.
//!
//! A window without PARTITION BY runs over all its rows in one partition.
//! When its input is routed to ranges by a prefix of the window's ORDER BY
//! ([`RangeRouteExec`](super::RangeRouteExec)), every range can compute the
//! window over its own rows, sorted as the window requires, and
//! [`RangeConcatExec`] reads the ranges in order and fixes up the window's
//! output columns ([`Fixup`]) so that they equal the window over all rows.
//! [`range_window`] tells which windows can run that way.
//!
//! The fix-ups are exact because rows equal in a window's ORDER BY, its
//! peers, have equal routing keys and so always share a range: peers never
//! span ranges. Every row of the earlier ranges therefore precedes a row's
//! peers, and a frame from UNBOUNDED PRECEDING to CURRENT ROW, in ROWS,
//! RANGE or GROUPS units, covers all of the earlier ranges plus exactly
//! what the same frame covers within the row's range alone. The last
//! output of the earlier ranges is thus the function over all their rows,
//! which the fix-ups combine with each range's own output. Only the order
//! among peers, which SQL leaves open, can differ from one partition's:
//! `row_number` and ROWS frames, which tell peers apart, count them in the
//! order the range's sort leaves them.

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, ArrowNativeTypeOp, ArrowPrimitiveType, AsArray, PrimitiveArray, RecordBatch,
    RecordBatchOptions,
};
use datafusion::arrow::compute::interleave_record_batch;
use datafusion::arrow::compute::kernels::cmp::{gt, lt};
use datafusion::arrow::compute::kernels::zip::zip;
use datafusion::arrow::datatypes::{
    DataType, Decimal128Type, Decimal256Type, Decimal32Type, Decimal64Type, Int64Type, SchemaRef,
    UInt64Type,
};
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::common::{internal_err, plan_err, Result, ScalarValue};
use datafusion::error::DataFusionError;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::functions_aggregate::count::Count;
use datafusion::functions_aggregate::min_max::{Max, Min};
use datafusion::functions_aggregate::sum::Sum;
use datafusion::functions_window::rank::Rank;
use datafusion::functions_window::row_number::RowNumber;
use datafusion::logical_expr::WindowFrameBound;
use datafusion::physical_expr::{Partitioning, PhysicalSortExpr};
use datafusion::physical_expr_common::physical_expr::is_volatile;
use datafusion::physical_plan::execution_plan::Boundedness;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::windows::{
    BoundedWindowAggExec, PlainAggregateWindowExpr, StandardWindowExpr, WindowExpr, WindowUDFExpr,
};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
};
use futures::{StreamExt, TryStreamExt};

/// How one window output column, computed over a single range, becomes the
/// output over all rows: each value is combined with the rows or the last
/// output of the earlier ranges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fixup {
    /// `row_number` and `rank`: add the number of rows of the earlier
    /// ranges.
    AddRows,
    /// `dense_rank`, `count` and `sum`: add the last output of the earlier
    /// ranges. A NULL on either side gives the other, and integers wrap on
    /// overflow, as DataFusion's `sum` does.
    AddLast,
    /// `min`: the lesser of the value and the last output of the earlier
    /// ranges; a NULL on either side gives the other.
    Min,
    /// `max`: the greater of the value and the last output of the earlier
    /// ranges; a NULL on either side gives the other.
    Max,
}

impl Fixup {
    /// Whether the fix-up applies to window outputs of `data_type`.
    fn supports(self, data_type: &DataType) -> bool {
        match self {
            Self::AddRows => *data_type == DataType::UInt64,
            Self::AddLast => {
                matches!(data_type, DataType::Int64 | DataType::UInt64) || data_type.is_decimal()
            }
            // The types Arrow orders exactly as DataFusion's min and max do,
            // floats included (both in IEEE 754 total order).
            Self::Min | Self::Max => {
                data_type.is_primitive()
                    || matches!(
                        data_type,
                        DataType::Boolean
                            | DataType::Utf8
                            | DataType::LargeUtf8
                            | DataType::Utf8View
                            | DataType::Binary
                            | DataType::LargeBinary
                            | DataType::BinaryView
                            | DataType::FixedSizeBinary(_)
                    )
            }
        }
    }

    /// Fix up `values`, one range's output, given the last output and the
    /// number of rows of the ranges before it.
    fn apply(self, values: &ArrayRef, last: &ScalarValue, rows: u64) -> Result<ArrayRef> {
        match self {
            Self::AddRows if rows == 0 => Ok(Arc::clone(values)),
            Self::AddRows => Ok(add::<UInt64Type>(values, rows)),
            _ if last.is_null() => Ok(Arc::clone(values)),
            Self::AddLast => {
                let last = last.to_array()?;
                Ok(match values.data_type() {
                    DataType::Int64 => add_last::<Int64Type>(values, &last),
                    DataType::UInt64 => add_last::<UInt64Type>(values, &last),
                    DataType::Decimal32(..) => add_last::<Decimal32Type>(values, &last),
                    DataType::Decimal64(..) => add_last::<Decimal64Type>(values, &last),
                    DataType::Decimal128(..) => add_last::<Decimal128Type>(values, &last),
                    DataType::Decimal256(..) => add_last::<Decimal256Type>(values, &last),
                    other => return internal_err!("no {self} fix-up for {other}"),
                })
            }
            Self::Min | Self::Max => {
                let last = last.to_scalar()?;
                // A NULL value compares to NULL and keeps the last output.
                let wins = if self == Self::Min {
                    lt(values, &last)?
                } else {
                    gt(values, &last)?
                };
                Ok(zip(&wins, values, &last)?)
            }
        }
    }
}

impl fmt::Display for Fixup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::AddRows => "add_rows",
            Self::AddLast => "add_last",
            Self::Min => "min",
            Self::Max => "max",
        })
    }
}

/// `values` plus `last`, the single value of an array of the same type.
fn add_last<T: ArrowPrimitiveType>(values: &ArrayRef, last: &ArrayRef) -> ArrayRef {
    add::<T>(values, last.as_primitive::<T>().value(0))
}

/// `values` plus `addend`, wrapping on overflow; a NULL value gives
/// `addend`. The values keep their type, decimal precision included.
fn add<T: ArrowPrimitiveType>(values: &ArrayRef, addend: T::Native) -> ArrayRef {
    let values = values.as_primitive::<T>();
    let sums = PrimitiveArray::<T>::from_iter_values(
        values
            .iter()
            .map(|value| value.map_or(addend, |value| value.add_wrapping(addend))),
    );
    Arc::new(sums.with_data_type(values.data_type().clone()))
}

/// How a window runs over ranges.
#[derive(Debug, Clone)]
pub struct RangeWindow {
    /// The routing key: the longest ORDER BY prefix that all the window's
    /// expressions share.
    pub keys: Vec<PhysicalSortExpr>,
    /// The fix-up of each window output column, in order; these are the
    /// window's last columns.
    pub fixups: Vec<Fixup>,
}

/// How `plan` runs over ranges, if it is a [`BoundedWindowAggExec`] whose
/// every expression the fix-ups make exact: `row_number`, `rank` and
/// `dense_rank`, and `count`, `sum` of integers or decimals, `min` and
/// `max` over a frame from UNBOUNDED PRECEDING to CURRENT ROW, without
/// DISTINCT or IGNORE NULLS. No expression may have a PARTITION BY, and
/// their ORDER BY must share a prefix whose keys are not volatile and
/// that the row format can route.
pub fn range_window(plan: &dyn ExecutionPlan) -> Option<RangeWindow> {
    let window = plan.downcast_ref::<BoundedWindowAggExec>()?;
    let exprs = window.window_expr();
    let mut keys = exprs.first()?.order_by().to_vec();
    for expr in exprs {
        if !expr.partition_by().is_empty() {
            return None;
        }
        let shared = keys
            .iter()
            .zip(expr.order_by())
            .take_while(|(key, order)| key == order)
            .count();
        keys.truncate(shared);
    }
    if keys.is_empty() || keys.iter().any(|key| is_volatile(&key.expr)) {
        return None;
    }
    let schema = window.input().schema();
    let types = keys
        .iter()
        .map(|key| key.expr.data_type(&schema).ok())
        .collect::<Option<Vec<_>>>()?;
    let fields: Vec<SortField> = keys
        .iter()
        .zip(&types)
        .map(|(key, data_type)| SortField::new_with_options(data_type.clone(), key.options))
        .collect();
    if !RowConverter::supports_fields(&fields) {
        return None;
    }
    // Split points come back from the row format, which decodes
    // dictionaries to their values' type: such keys cannot be routed.
    let decoded = RowConverter::new(fields)
        .ok()?
        .convert_rows(std::iter::empty())
        .ok()?;
    if decoded
        .iter()
        .zip(&types)
        .any(|(column, data_type)| column.data_type() != data_type)
    {
        return None;
    }
    let fixups = exprs
        .iter()
        .map(|expr| fixup(expr.as_ref()))
        .collect::<Option<Vec<_>>>()?;
    Some(RangeWindow { keys, fixups })
}

/// The fix-up of a window expression, if one makes it exact.
fn fixup(expr: &dyn WindowExpr) -> Option<Fixup> {
    let fixup = if let Some(standard) = expr.as_any().downcast_ref::<StandardWindowExpr>() {
        // These take no arguments, so neither their frame nor IGNORE NULLS
        // changes them.
        let function = standard
            .get_standard_func_expr()
            .as_any()
            .downcast_ref::<WindowUDFExpr>()?
            .fun()
            .inner();
        if function.is::<RowNumber>() {
            Fixup::AddRows
        } else {
            let rank = function.downcast_ref::<Rank>()?;
            if *rank == Rank::basic() {
                Fixup::AddRows
            } else if *rank == Rank::dense_rank() {
                Fixup::AddLast
            } else {
                return None;
            }
        }
    } else {
        let aggregate = expr.as_any().downcast_ref::<PlainAggregateWindowExpr>()?;
        let frame = aggregate.get_window_frame();
        let unbounded_start =
            matches!(&frame.start_bound, WindowFrameBound::Preceding(start) if start.is_null());
        let cumulative = unbounded_start && matches!(frame.end_bound, WindowFrameBound::CurrentRow);
        let function = aggregate.get_aggregate_expr();
        if !cumulative || function.is_distinct() || function.ignore_nulls() {
            return None;
        }
        let function = function.fun().inner();
        if function.is::<Count>() || function.is::<Sum>() {
            Fixup::AddLast
        } else if function.is::<Min>() {
            Fixup::Min
        } else if function.is::<Max>() {
            Fixup::Max
        } else {
            return None;
        }
    };
    // Sums of floats or durations are left out.
    fixup
        .supports(expr.field().ok()?.data_type())
        .then_some(fixup)
}

/// Reads the ranges of a window computed over each range separately as one
/// partition, in range order, with the window's output columns fixed up to
/// equal the window over all rows.
///
/// Input partition `i` is the window over range `i` alone, its rows sorted
/// as the window requires; the window's output columns are the input's last
/// columns, one per fix-up. The input must be bounded: each range is read
/// to its end before the next. The output is sorted as the window's input,
/// which its equivalence properties advertise; it does not maintain any
/// other order of its input, so a sort above is never pushed into the
/// ranges, where it would sort each range alone.
///
/// Before emitting anything, the output polls every range until its first
/// rows (its first batch that has any) or its end, and holds those batches
/// in its memory reservation, so that a range that cannot start fails the
/// output before its first row: a staged query's head, which reads the
/// ranges' committed outputs, can then still start again. The ranges are
/// polled together, so that they all start at once (ranges that one
/// [`RangeRouteExec`](super::RangeRouteExec) feeds directly must be, or it
/// stalls), unless [`Self::with_ranges_at_once`] bounds how many: then they
/// start in order, that many at a time, each polled until its first rows
/// or its end before the next starts in its place (a staged query's head
/// reads its ranges so, as committed outputs that need not be read
/// together, and so reads only that many first batches at once). Then the
/// output streams the ranges one after another. The memory held thus grows
/// with the ranges that have rows, one batch each, besides what reading
/// their first batches takes; whoever chooses the ranges keeps them few
/// enough for that (staged queries cap the ranges that receive rows by the
/// query's memory limit when they choose the split points).
#[derive(Debug)]
pub struct RangeConcatExec {
    input: Arc<dyn ExecutionPlan>,
    fixups: Vec<Fixup>,
    properties: Arc<PlanProperties>,
    /// Ranges started at once, at most, in order; all of them when `None`.
    at_once: Option<usize>,
}

impl RangeConcatExec {
    pub fn try_new(input: Arc<dyn ExecutionPlan>, fixups: Vec<Fixup>) -> Result<Self> {
        let schema = input.schema();
        let Some(first) = schema.fields().len().checked_sub(fixups.len()) else {
            return plan_err!(
                "{} window fix-ups for {} columns",
                fixups.len(),
                schema.fields().len()
            );
        };
        for (field, fixup) in schema.fields()[first..].iter().zip(&fixups) {
            if !fixup.supports(field.data_type()) {
                return plan_err!(
                    "no {fixup} fix-up for the window output {} of type {}",
                    field.name(),
                    field.data_type()
                );
            }
        }
        // A range that never ends would hold back every later range.
        if input.boundedness().is_unbounded() {
            return plan_err!(
                "the ranges of a RangeConcatExec must end, but its input is unbounded"
            );
        }
        // The ranges in order keep every range's ordering, but a constant
        // of each range need not be the same in all.
        let mut equivalences = input.equivalence_properties().clone();
        equivalences.clear_per_partition_constants();
        // It emits as its input does, once every range has started.
        let properties = Arc::new(PlanProperties::new(
            equivalences,
            Partitioning::UnknownPartitioning(1),
            input.pipeline_behavior(),
            Boundedness::Bounded,
        ));
        Ok(Self {
            input,
            fixups,
            properties,
            at_once: None,
        })
    }

    /// This output with at most `ranges` ranges (at least one) started at
    /// once, in order: only that many first batches are read at once. The
    /// ranges must not need to be read together.
    pub fn with_ranges_at_once(mut self, ranges: usize) -> Self {
        self.at_once = Some(ranges.max(1));
        self
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    pub fn fixups(&self) -> &[Fixup] {
        &self.fixups
    }

    /// Ranges started at once, at most; all of them when `None`.
    pub fn ranges_at_once(&self) -> Option<usize> {
        self.at_once
    }
}

impl DisplayAs for RangeConcatExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let fixups: Vec<String> = self.fixups.iter().map(ToString::to_string).collect();
        write!(
            f,
            "RangeConcatExec: ranges={}, fixups=[{}]",
            self.input.output_partitioning().partition_count(),
            fixups.join(", ")
        )
    }
}

impl ExecutionPlan for RangeConcatExec {
    fn name(&self) -> &str {
        "RangeConcatExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        // Only the window's own ordering, which routed the rows to the
        // ranges, holds across them (see the equivalence properties).
        vec![false]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return internal_err!("RangeConcatExec has one child, got {}", children.len());
        }
        let mut concat = Self::try_new(children.remove(0), self.fixups.clone())?;
        concat.at_once = self.at_once;
        Ok(Arc::new(concat))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!("RangeConcatExec has one partition, not {partition}");
        }
        let streams = (0..self.input.output_partitioning().partition_count())
            .map(|range| self.input.execute(range, Arc::clone(&context)))
            .collect::<Result<Vec<_>>>()?;
        let schema = self.input.schema();
        let first = schema.fields().len() - self.fixups.len();
        let columns = self
            .fixups
            .iter()
            .enumerate()
            .map(|(offset, &fixup)| {
                let last = ScalarValue::try_from(schema.field(first + offset).data_type())?;
                Ok(Column {
                    index: first + offset,
                    fixup,
                    before: last.clone(),
                    last,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let concat = Concat {
            unopened: Some(streams),
            at_once: self.at_once,
            ranges: VecDeque::new(),
            columns,
            rows_before: 0,
            rows: 0,
            reservation: MemoryConsumer::new("RangeConcatExec").register(context.memory_pool()),
            finished: false,
        };
        let batches = futures::stream::unfold(concat, |mut concat| async move {
            let next = concat.next().await?;
            Some((next, concat))
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, batches)))
    }
}

/// A window output column being fixed up.
struct Column {
    index: usize,
    fixup: Fixup,
    /// The last output of the ranges before the current one.
    before: ScalarValue,
    /// The last output so far.
    last: ScalarValue,
}

/// A range with rows, and its first batch with the memory it holds until
/// emitted.
struct Range {
    stream: SendableRecordBatchStream,
    first: Option<(RecordBatch, usize)>,
}

/// The output of a [`RangeConcatExec`].
struct Concat {
    /// Every range's stream, until the ranges are opened.
    unopened: Option<Vec<SendableRecordBatchStream>>,
    /// Ranges opened at once, at most; all of them when `None`.
    at_once: Option<usize>,
    /// The ranges with rows not yet read to their end, in order.
    ranges: VecDeque<Range>,
    columns: Vec<Column>,
    /// The rows of the ranges before the current one.
    rows_before: u64,
    /// The rows emitted so far.
    rows: u64,
    /// The first batches held.
    reservation: MemoryReservation,
    finished: bool,
}

impl Concat {
    async fn next(&mut self) -> Option<Result<RecordBatch>> {
        if self.finished {
            return None;
        }
        if let Some(streams) = self.unopened.take() {
            match open(streams, self.at_once, &self.reservation).await {
                Ok(ranges) => self.ranges = ranges,
                Err(error) => return Some(Err(self.fail(error))),
            }
        }
        loop {
            let Some(range) = self.ranges.front_mut() else {
                self.finished = true;
                self.reservation.free();
                return None;
            };
            let batch = if let Some((batch, size)) = range.first.take() {
                self.reservation.shrink(size);
                batch
            } else {
                match range.stream.next().await {
                    Some(Ok(batch)) => batch,
                    Some(Err(error)) => return Some(Err(self.fail(error))),
                    None => {
                        // The next range follows every row so far.
                        self.ranges.pop_front();
                        self.rows_before = self.rows;
                        for column in &mut self.columns {
                            column.before = column.last.clone();
                        }
                        continue;
                    }
                }
            };
            if batch.num_rows() == 0 {
                continue;
            }
            return Some(match self.fix(batch) {
                Ok(batch) => Ok(batch),
                Err(error) => Err(self.fail(error)),
            });
        }
    }

    /// Fix up a batch of the current range.
    fn fix(&mut self, batch: RecordBatch) -> Result<RecordBatch> {
        self.rows += batch.num_rows() as u64;
        if self.columns.is_empty() {
            return Ok(batch);
        }
        let mut arrays = batch.columns().to_vec();
        for column in &mut self.columns {
            let values = &arrays[column.index];
            let fixed = column
                .fixup
                .apply(values, &column.before, self.rows_before)?;
            column.last = ScalarValue::try_from_array(&fixed, fixed.len() - 1)?;
            arrays[column.index] = fixed;
        }
        Ok(RecordBatch::try_new(batch.schema(), arrays)?)
    }

    /// End the output with `error`: nothing follows it.
    fn fail(&mut self, error: DataFusionError) -> DataFusionError {
        self.finished = true;
        self.ranges.clear();
        self.reservation.free();
        error
    }
}

/// Poll every range until its first rows or its end, holding its first
/// batch with rows in `reservation`: the ranges that have rows, in order.
/// The ranges are polled together, or `at_once` at a time in order. An
/// empty batch does not start a range: a range that fails after one has not
/// shown that it can return rows.
async fn open(
    streams: Vec<SendableRecordBatchStream>,
    at_once: Option<usize>,
    reservation: &MemoryReservation,
) -> Result<VecDeque<Range>> {
    let starts: Vec<_> = streams
        .into_iter()
        .map(|stream| start(stream, reservation))
        .collect();
    let ranges = match at_once {
        None => futures::future::try_join_all(starts).await?,
        Some(at_once) => {
            futures::stream::iter(starts)
                .buffered(at_once)
                .try_collect::<Vec<_>>()
                .await?
        }
    };
    Ok(ranges.into_iter().flatten().collect())
}

/// `stream` polled until its first rows, held in `reservation`, or its end.
async fn start(
    mut stream: SendableRecordBatchStream,
    reservation: &MemoryReservation,
) -> Result<Option<Range>> {
    let first = loop {
        match stream.next().await.transpose()? {
            Some(batch) if batch.num_rows() == 0 => continue,
            first => break first,
        }
    };
    let Some(first) = first else {
        return Ok(None);
    };
    let size = first.get_array_memory_size();
    reservation.try_grow(size)?;
    Ok(Some(Range {
        stream,
        first: Some((first, size)),
    }))
}

/// Its input's rows, in order, in batches of `rows` rows each (the last of
/// each partition fewer) that own their buffers: larger input batches are
/// split and smaller ones combined, and every batch is copied, so that its
/// memory size follows its rows (a slice of a batch counts all of the
/// batch's buffers, and so does a view of a string). Dictionaries keep
/// their values.
///
/// The window stage of a window over ranges returns its rows through it:
/// a window returns the rows of a run of peers together, however many, and
/// as slices of the input it buffered, while the frames the stage writes,
/// which the head reads, must hold no more rows, nor charge more to read,
/// than the ranges' decision allows for (see the coordinator's `ranges`
/// module).
#[derive(Debug)]
pub struct CompactBatchesExec {
    input: Arc<dyn ExecutionPlan>,
    rows: usize,
}

impl CompactBatchesExec {
    pub fn try_new(input: Arc<dyn ExecutionPlan>, rows: usize) -> Result<Self> {
        if rows == 0 {
            return plan_err!("CompactBatchesExec needs batches of at least one row");
        }
        Ok(Self { input, rows })
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    /// Rows of a batch, at most.
    pub fn rows(&self) -> usize {
        self.rows
    }
}

impl DisplayAs for CompactBatchesExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CompactBatchesExec: rows={}", self.rows)
    }
}

impl ExecutionPlan for CompactBatchesExec {
    fn name(&self) -> &str {
        "CompactBatchesExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return internal_err!("CompactBatchesExec has one child, got {}", children.len());
        }
        Ok(Arc::new(Self::try_new(children.remove(0), self.rows)?))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let schema = self.schema();
        let compact = Compact {
            input: self.input.execute(partition, context)?,
            schema: Arc::clone(&schema),
            rows: self.rows,
            pending: VecDeque::new(),
            pending_rows: 0,
            ended: false,
        };
        let batches = futures::stream::unfold(compact, |mut compact| async move {
            let next = compact.next().await?;
            Some((next, compact))
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, batches)))
    }
}

/// The output of a [`CompactBatchesExec`].
struct Compact {
    input: SendableRecordBatchStream,
    schema: SchemaRef,
    rows: usize,
    /// Input rows not yet returned, in order.
    pending: VecDeque<RecordBatch>,
    pending_rows: usize,
    /// Whether the input ended.
    ended: bool,
}

impl Compact {
    async fn next(&mut self) -> Option<Result<RecordBatch>> {
        while !self.ended && self.pending_rows < self.rows {
            match self.input.next().await {
                Some(Ok(batch)) if batch.num_rows() == 0 => {}
                Some(Ok(batch)) => {
                    self.pending_rows += batch.num_rows();
                    self.pending.push_back(batch);
                }
                Some(Err(error)) => {
                    self.ended = true;
                    self.pending.clear();
                    self.pending_rows = 0;
                    return Some(Err(error));
                }
                None => self.ended = true,
            }
        }
        if self.pending_rows == 0 {
            return None;
        }
        let rows = self.rows.min(self.pending_rows);
        Some(self.take(rows))
    }

    /// The first `rows` pending rows (at most those pending), copied.
    fn take(&mut self, rows: usize) -> Result<RecordBatch> {
        // The rows come from the first `used` pending batches, the last of
        // them perhaps only in part.
        let mut indices = Vec::with_capacity(rows);
        let (mut used, mut taken) = (0, 0);
        while indices.len() < rows {
            let batch = &self.pending[used];
            taken = batch.num_rows().min(rows - indices.len());
            indices.extend((0..taken).map(|row| (used, row)));
            used += 1;
        }
        let batch = if self.schema.fields().is_empty() {
            let options = RecordBatchOptions::new().with_row_count(Some(rows));
            RecordBatch::try_new_with_options(Arc::clone(&self.schema), Vec::new(), &options)?
        } else {
            let batches: Vec<&RecordBatch> = self.pending.range(..used).collect();
            compact_views(interleave_record_batch(&batches, &indices)?)?
        };
        let last = &self.pending[used - 1];
        if taken < last.num_rows() {
            self.pending[used - 1] = last.slice(taken, last.num_rows() - taken);
            used -= 1;
        }
        self.pending.drain(..used);
        self.pending_rows -= rows;
        Ok(batch)
    }
}

/// `batch` with the buffers of its views of strings and bytes copied to
/// hold only the values it has.
fn compact_views(batch: RecordBatch) -> Result<RecordBatch> {
    if !batch.columns().iter().any(|column| {
        matches!(
            column.data_type(),
            DataType::Utf8View | DataType::BinaryView
        )
    }) {
        return Ok(batch);
    }
    let columns = batch
        .columns()
        .iter()
        .map(|column| match column.data_type() {
            DataType::Utf8View => Arc::new(column.as_string_view().gc()) as ArrayRef,
            DataType::BinaryView => Arc::new(column.as_binary_view().gc()),
            _ => Arc::clone(column),
        })
        .collect();
    Ok(RecordBatch::try_new(batch.schema(), columns)?)
}

#[cfg(test)]
mod tests;
