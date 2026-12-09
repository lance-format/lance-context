//! Range partitioning of rows by their sort keys.
//!
//! [`RangeRouteExec`] sends every input row to one of its output
//! partitions, the ranges, by where the row's sort key falls among
//! ascending split points: range `i` takes the keys after split point
//! `i - 1` up to and including split point `i`. Equal keys therefore always
//! share a range, and every key of a range sorts before every key of the
//! next, so sorting each range and reading the ranges in order sorts all the
//! rows. [`choose_splitters`] picks split points from a sample of the keys.
//! A window can then run over each range separately ([`range_window`],
//! [`RangeConcatExec`]).
//!
//! Keys compare as DataFusion sorts them: in each key's direction, with its
//! NULL placement, and floats in IEEE 754 total order (`-0.0` before `0.0`,
//! NaN after every number), as the Arrow row format encodes them.

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use datafusion::arrow::array::{ArrayRef, RecordBatch, UInt32Array};
use datafusion::arrow::compute::{take_record_batch, BatchCoalescer};
use datafusion::arrow::datatypes::{Field, Schema, SchemaRef};
use datafusion::arrow::row::{Row, RowConverter, Rows, SortField};
use datafusion::common::runtime::SpawnedTask;
use datafusion::common::{internal_err, plan_err, Result};
use datafusion::error::DataFusionError;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalSortExpr};
use datafusion::physical_plan::execution_plan::EmissionType;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
};
use futures::StreamExt;
use tokio::sync::mpsc;

use super::indexed::MAX_OUTPUT_PARTITIONS;

mod window;

pub use window::{range_window, CompactBatchesExec, Fixup, RangeConcatExec, RangeWindow};

/// Batches each range's channel holds before its producers wait.
const CHANNEL_BATCHES: usize = 2;

/// Routes rows to `ranges` output partitions by their sort keys.
///
/// The first output partition executed starts one producer per input
/// partition, which sends each batch's rows to their ranges through
/// channels of a few batches. A producer waits while the
/// channel of a range it has rows for is full, so the ranges must be read
/// together, as a stage reads all its output partitions: reading one range
/// to its end before executing the others stalls once the other channels
/// fill.
///
/// A range ends once every producer has routed all of its input partition.
/// A producer that fails ends every range with its error, and so does one
/// that stops early without an error (it panicked or was cancelled): the
/// rows it did not route would otherwise be missing from ranges that seem
/// complete.
#[derive(Debug)]
pub struct RangeRouteExec {
    input: Arc<dyn ExecutionPlan>,
    keys: Vec<PhysicalSortExpr>,
    /// Ascending split points: one array per key, all of one length, at
    /// most `ranges - 1`.
    splitters: Vec<ArrayRef>,
    ranges: usize,
    properties: Arc<PlanProperties>,
    /// Started by the first output partition executed.
    router: Mutex<Option<Arc<Router>>>,
}

impl RangeRouteExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        keys: Vec<PhysicalSortExpr>,
        splitters: Vec<ArrayRef>,
        ranges: usize,
    ) -> Result<Self> {
        if ranges == 0 || ranges > MAX_OUTPUT_PARTITIONS {
            return plan_err!(
                "a range partitioning has between 1 and {MAX_OUTPUT_PARTITIONS} ranges, not {ranges}"
            );
        }
        if keys.is_empty() {
            return plan_err!("a range partitioning needs at least one sort key");
        }
        let schema = input.schema();
        let converter = converter(&keys, &schema)?;
        if splitters.len() != keys.len() {
            return plan_err!(
                "a range partitioning by {} keys has split points of {} keys",
                keys.len(),
                splitters.len()
            );
        }
        for (key, column) in keys.iter().zip(&splitters) {
            let expected = key.expr.data_type(&schema)?;
            if column.data_type() != &expected {
                return plan_err!(
                    "split points of type {} for the sort key {} of type {expected}",
                    column.data_type(),
                    key.expr
                );
            }
        }
        let rows = converter.convert_columns(&splitters)?;
        if rows.num_rows() >= ranges {
            return plan_err!(
                "{} split points make more than {ranges} ranges",
                rows.num_rows()
            );
        }
        if (1..rows.num_rows()).any(|index| rows.row(index - 1) >= rows.row(index)) {
            return plan_err!("the split points of a range partitioning do not ascend");
        }
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            Partitioning::UnknownPartitioning(ranges),
            EmissionType::Incremental,
            input.boundedness(),
        ));
        Ok(Self {
            input,
            keys,
            splitters,
            ranges,
            properties,
            router: Mutex::new(None),
        })
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }

    pub fn keys(&self) -> &[PhysicalSortExpr] {
        &self.keys
    }

    pub fn splitters(&self) -> &[ArrayRef] {
        &self.splitters
    }

    pub fn ranges(&self) -> usize {
        self.ranges
    }

    /// The routes of a first output partition executed in `context`.
    fn start(&self, context: &Arc<TaskContext>) -> Result<Arc<Router>> {
        let mut router = self
            .router
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(router) = router.as_ref() {
            return Ok(Arc::clone(router));
        }
        let schema = self.input.schema();
        let splitter = Arc::new(Splitter::try_new(
            &self.keys,
            &schema,
            &self.splitters,
            self.ranges,
        )?);
        let (senders, receivers): (Vec<_>, Vec<_>) = (0..self.ranges)
            .map(|_| mpsc::channel(CHANNEL_BATCHES))
            .unzip();
        let routed = Arc::new(AtomicUsize::new(0));
        let mut producers = Vec::new();
        for partition in 0..self.input.output_partitioning().partition_count() {
            let stream = self.input.execute(partition, Arc::clone(context))?;
            producers.push(SpawnedTask::spawn(route(
                stream,
                Arc::clone(&splitter),
                senders.clone(),
                Arc::clone(&routed),
            )));
        }
        let started = Arc::new(Router {
            receivers: receivers
                .into_iter()
                .map(|receiver| Mutex::new(Some(receiver)))
                .collect(),
            routed,
            producers,
        });
        *router = Some(Arc::clone(&started));
        Ok(started)
    }
}

impl DisplayAs for RangeRouteExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keys: Vec<String> = self.keys.iter().map(ToString::to_string).collect();
        let points = self.splitters.first().map_or(0, |column| column.len());
        write!(
            f,
            "RangeRouteExec: keys=[{}], ranges={}, split_points={points}",
            keys.join(", "),
            self.ranges
        )
    }
}

impl ExecutionPlan for RangeRouteExec {
    fn name(&self) -> &str {
        "RangeRouteExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn maintains_input_order(&self) -> Vec<bool> {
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
            return internal_err!("RangeRouteExec has one child, got {}", children.len());
        }
        Ok(Arc::new(Self::try_new(
            children.remove(0),
            self.keys.clone(),
            self.splitters.clone(),
            self.ranges,
        )?))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition >= self.ranges {
            return internal_err!(
                "RangeRouteExec has {} ranges, not partition {partition}",
                self.ranges
            );
        }
        let router = self.start(&context)?;
        let Some(receiver) = router.receivers[partition]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        else {
            return internal_err!("range {partition} of RangeRouteExec was already executed");
        };
        let schema = self.input.schema();
        let reservation = MemoryConsumer::new(format!("RangeRouteExec[{partition}]"))
            .register(context.memory_pool());
        let state = RangeOutput {
            receiver,
            coalescer: BatchCoalescer::new(
                Arc::clone(&schema),
                context.session_config().batch_size(),
            ),
            reservation,
            finished: false,
            router,
        };
        let batches = futures::stream::unfold(state, |mut state| async move {
            let next = state.next().await?;
            Some((next, state))
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, batches)))
    }
}

/// The running routes: one producer per input partition, and the receiving
/// end of every range's channel until its output partition is executed.
/// Dropping the last reference stops the producers.
struct Router {
    receivers: Vec<Mutex<Option<mpsc::Receiver<Result<RecordBatch>>>>>,
    /// How many producers routed all of their input partition.
    routed: Arc<AtomicUsize>,
    producers: Vec<SpawnedTask<()>>,
}

impl fmt::Debug for Router {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Router")
            .field("ranges", &self.receivers.len())
            .finish()
    }
}

/// One output partition: the pieces of its range, coalesced into batches of
/// the session's size.
struct RangeOutput {
    receiver: mpsc::Receiver<Result<RecordBatch>>,
    coalescer: BatchCoalescer,
    /// The pieces held until a batch is complete.
    reservation: MemoryReservation,
    finished: bool,
    router: Arc<Router>,
}

impl RangeOutput {
    async fn next(&mut self) -> Option<Result<RecordBatch>> {
        loop {
            if let Some(batch) = self.coalescer.next_completed_batch() {
                let size = batch.get_array_memory_size();
                self.reservation.shrink(size.min(self.reservation.size()));
                return Some(Ok(batch));
            }
            if self.finished {
                self.reservation.free();
                return None;
            }
            let piece = match self.receiver.recv().await {
                Some(Ok(piece)) => piece,
                Some(Err(error)) => return Some(Err(self.fail(error))),
                None => {
                    // Every producer stopped, and the channel's closing
                    // orders their counts before this check. One that
                    // panicked or was cancelled did not count its input.
                    let routed = self.router.routed.load(Ordering::Acquire);
                    if routed < self.router.producers.len() {
                        return Some(Err(self.fail(DataFusionError::Execution(format!(
                            "RangeRouteExec routed only {routed} of its {} input partitions \
                             to their end: the other producers panicked or were cancelled",
                            self.router.producers.len()
                        )))));
                    }
                    // Every producer finished: flush what is left.
                    self.finished = true;
                    if let Err(error) = self.coalescer.finish_buffered_batch() {
                        return Some(Err(self.fail(error.into())));
                    }
                    continue;
                }
            };
            if let Err(error) = self.reservation.try_grow(piece.get_array_memory_size()) {
                return Some(Err(self.fail(error)));
            }
            if let Err(error) = self.coalescer.push_batch(piece) {
                return Some(Err(self.fail(error.into())));
            }
        }
    }

    /// End the output with `error`: nothing follows it.
    fn fail(&mut self, error: DataFusionError) -> DataFusionError {
        self.finished = true;
        self.coalescer = BatchCoalescer::new(self.coalescer.schema(), 1);
        self.reservation.free();
        error
    }
}

/// Read one input partition and send each row to its range, then count the
/// partition in `routed`.
async fn route(
    mut stream: SendableRecordBatchStream,
    splitter: Arc<Splitter>,
    senders: Vec<mpsc::Sender<Result<RecordBatch>>>,
    routed: Arc<AtomicUsize>,
) {
    while let Some(batch) = stream.next().await {
        let pieces = batch.and_then(|batch| splitter.split(&batch));
        let pieces = match pieces {
            Ok(pieces) => pieces,
            Err(error) => {
                // Every range ends with the error.
                let error = Arc::new(error);
                for sender in &senders {
                    let _ = sender
                        .send(Err(DataFusionError::Shared(Arc::clone(&error))))
                        .await;
                }
                return;
            }
        };
        for (range, piece) in pieces {
            // A range whose reader is gone takes no more rows.
            let _ = senders[range].send(Ok(piece)).await;
        }
        if senders.iter().all(|sender| sender.is_closed()) {
            return;
        }
    }
    // Before the senders drop, which can close the channels.
    routed.fetch_add(1, Ordering::Release);
}

/// Finds the range of every row of a batch.
struct Splitter {
    keys: Vec<PhysicalSortExpr>,
    converter: RowConverter,
    /// The split points in the row format.
    points: Rows,
    ranges: usize,
}

impl Splitter {
    fn try_new(
        keys: &[PhysicalSortExpr],
        schema: &Schema,
        splitters: &[ArrayRef],
        ranges: usize,
    ) -> Result<Self> {
        let converter = converter(keys, schema)?;
        let points = converter.convert_columns(splitters)?;
        Ok(Self {
            keys: keys.to_vec(),
            converter,
            points,
            ranges,
        })
    }

    /// The range of a key: the number of split points below it.
    fn range_of(&self, key: Row<'_>) -> usize {
        let (mut low, mut high) = (0, self.points.num_rows());
        while low < high {
            let middle = (low + high) / 2;
            if self.points.row(middle) < key {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        low
    }

    /// The batch's rows of each range that has any, in range order.
    fn split(&self, batch: &RecordBatch) -> Result<Vec<(usize, RecordBatch)>> {
        if batch.num_rows() == 0 {
            return Ok(Vec::new());
        }
        let columns = evaluate(&self.keys, batch)?;
        let keys = self.converter.convert_columns(&columns)?;
        let mut indices: Vec<Vec<u32>> = vec![Vec::new(); self.ranges];
        for (index, key) in keys.iter().enumerate() {
            indices[self.range_of(key)].push(index as u32);
        }
        indices
            .into_iter()
            .enumerate()
            .filter(|(_, rows)| !rows.is_empty())
            .map(|(range, rows)| {
                if rows.len() == batch.num_rows() {
                    return Ok((range, batch.clone()));
                }
                let piece = take_record_batch(batch, &UInt32Array::from(rows))?;
                Ok((range, piece))
            })
            .collect()
    }
}

/// The row format of `keys` over rows of `schema`.
fn converter(keys: &[PhysicalSortExpr], schema: &Schema) -> Result<RowConverter> {
    let fields = keys
        .iter()
        .map(|key| {
            Ok(SortField::new_with_options(
                key.expr.data_type(schema)?,
                key.options,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    if !RowConverter::supports_fields(&fields) {
        return plan_err!("the sort keys of a range partitioning cannot be compared as rows");
    }
    Ok(RowConverter::new(fields)?)
}

fn evaluate(keys: &[PhysicalSortExpr], batch: &RecordBatch) -> Result<Vec<ArrayRef>> {
    keys.iter()
        .map(|key| key.expr.evaluate(batch)?.into_array(batch.num_rows()))
        .collect()
}

/// Up to `ranges - 1` ascending split points that divide the keys of
/// `samples` (batches of the keys' input) into `ranges` ranges of about
/// equally many sampled rows; one array per key. Equal keys never yield
/// two split points, so heavily repeated keys give fewer, larger ranges.
pub fn choose_splitters(
    keys: &[PhysicalSortExpr],
    schema: &Schema,
    samples: &[RecordBatch],
    ranges: usize,
) -> Result<Vec<ArrayRef>> {
    let converter = converter(keys, schema)?;
    let mut rows = converter.empty_rows(0, 0);
    for batch in samples {
        converter.append(&mut rows, &evaluate(keys, batch)?)?;
    }
    let mut sorted: Vec<Row<'_>> = rows.iter().collect();
    sorted.sort_unstable();
    let mut points: Vec<Row<'_>> = Vec::new();
    if !sorted.is_empty() {
        for range in 1..ranges {
            let point = sorted[range * sorted.len() / ranges];
            if points.last() != Some(&point) {
                points.push(point);
            }
        }
    }
    Ok(converter.convert_rows(points)?)
}

/// The schema of split points: one nullable column per key.
pub fn splitters_schema(keys: &[PhysicalSortExpr], schema: &Schema) -> Result<SchemaRef> {
    let fields = keys
        .iter()
        .enumerate()
        .map(|(index, key)| {
            Ok(Field::new(
                format!("key{index}"),
                key.expr.data_type(schema)?,
                true,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Arc::new(Schema::new(fields)))
}

#[cfg(test)]
mod tests;
