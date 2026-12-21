//! Runtime filters: the filters operators above a scan derive from the rows
//! they see while the query runs, applied by the Lance scans below them.
//!
//! DataFusion's hash join builds a [`DynamicFilterPhysicalExpr`] over its
//! probe-side join keys from the rows it collected (the keys' bounds, and
//! their membership: a list of the values when there are few, otherwise a
//! lookup in the join's hash table) and pushes it to the scans below its
//! probe side. Every build partition waits until all of them have reported
//! before probing, so the filter is complete by the time a probe-side scan
//! is first polled, which is when [`LanceScanExec`](super::LanceScanExec)
//! opens its Lance scan. A top-k sort pushes a filter too, the bound a row
//! must beat to enter its top rows, which it tightens as rows arrive.
//!
//! When the scan opens, it takes each filter's current value apart:
//! comparisons of a column with a constant and lists of constants become
//! part of the Lance scan's own filter, so Lance decodes the other projected
//! columns only for the rows that pass. The rest of a complete filter (hash
//! table lookups, the per-partition `CASE` of partitioned joins, casts) is
//! evaluated on each batch the scan returns while it pays for itself (see
//! [`ResidualFilter`]): while the rows it removes would cost more on their
//! way to the join, which [`RuntimeFilterCarry`] estimates from the
//! operators in between, than evaluating it does, judged anew on each
//! window of rows. A filter that is not complete yet is evaluated on each
//! batch as it stands then. Every value a runtime filter takes only removes
//! rows the operator that built it would discard, so a scan may apply all,
//! some or none of them, at any time.
//!
//! The exception is a hash join whose result depends on probe rows with
//! NULL keys, which DataFusion 54 filters as it does any other:
//! [`NullEqualJoinFilters`] takes those joins' filters off the scans. Scans
//! therefore take runtime filters only in sessions that ask for them with
//! [`RuntimeFilterOptions`] and run that rule, as the query engine's do
//! (with [`RuntimeFilterCarry`]); in any other DataFusion session (whose
//! dynamic filters are on by default) they take none.
//!
//! Distributed tasks decode their plans on the workers that run them, where
//! a filter cannot reach a scan from the coordinator's plan: encoded scans
//! carry none, and a decoded join holds a copy of its filter that nothing
//! else holds. [`within_task`] makes each decoded task plan's joins and
//! top-k sorts push filters again, to the scans of the same task.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use arrow_array::{Array, BooleanArray, RecordBatch, UInt32Array, UInt64Array};
use arrow_buffer::{BooleanBuffer, BooleanBufferBuilder};
use arrow_schema::{DataType, SchemaRef};
use datafusion::arrow::compute::{filter_record_batch, take_record_batch};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{extensions_options, internal_err};
use datafusion::common::{Column as LogicalColumn, NullEquality, Result, ScalarValue};
use datafusion::config::{ConfigExtension, ConfigOptions};
use datafusion::logical_expr::{Expr, Operator};
use datafusion::physical_expr::expressions::{
    BinaryExpr, CaseExpr, Column, DynamicFilterPhysicalExpr, InListExpr, Literal,
};
use datafusion::physical_expr::{split_conjunction, PhysicalExpr};
use datafusion::physical_expr_common::physical_expr::snapshot_physical_expr;
use datafusion::physical_optimizer::filter_pushdown::FilterPushdown;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::joins::{
    CrossJoinExec, HashExpr, HashJoinExec, NestedLoopJoinExec, SortMergeJoinExec,
    SymmetricHashJoinExec,
};
use datafusion::physical_plan::metrics::{Count, Time};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::windows::{BoundedWindowAggExec, WindowAggExec};
use datafusion::physical_plan::{ColumnarValue, ExecutionPlan, Partitioning};
use futures::FutureExt;

use super::LanceScanExec;
use crate::cost::estimate::row_width;

extensions_options! {
    /// Whether Lance scans take the runtime filters operators above them
    /// push down. Only a session that also runs [`NullEqualJoinFilters`]
    /// may turn it on; without [`RuntimeFilterCarry`] after it, scans
    /// suspend the residual part of a filter after each trial.
    pub struct RuntimeFilterOptions {
        pub enabled: bool, default = false
    }
}

impl ConfigExtension for RuntimeFilterOptions {
    const PREFIX: &'static str = "lance_runtime_filters";
}

/// Whether scans in a session with `config` take runtime filters.
pub(crate) fn enabled(config: &ConfigOptions) -> bool {
    config
        .extensions
        .get::<RuntimeFilterOptions>()
        .is_some_and(|options| options.enabled)
}

/// Sets the DataFusion options that make operators push runtime filters to
/// match whether scans take them: those of joins and top-k sorts on or off
/// with the scans, those of `min`/`max` aggregations always off (see the
/// query engine's session).
pub(crate) fn configure(config: &mut ConfigOptions) {
    let enabled = enabled(config);
    let optimizer = &mut config.optimizer;
    optimizer.enable_dynamic_filter_pushdown = enabled;
    optimizer.enable_join_dynamic_filter_pushdown = enabled;
    optimizer.enable_topk_dynamic_filter_pushdown = enabled;
    optimizer.enable_aggregate_dynamic_filter_pushdown = false;
}

/// `plan`, a task plan a worker decoded, with runtime filters that work
/// within the task, when its session takes them (`config`).
///
/// The decoded plan's hash joins hold copies of their filters that nothing
/// else holds, so they compute none, and its Lance scans hold none. Its
/// leaves are network boundaries or committed outputs of other stages,
/// which pass no filter on, and its scans are those of this task. This
/// drops the joins' copies and runs DataFusion's post-optimization filter
/// pushdown again, so each join and top-k sort pushes a filter of its own
/// to the scans below it in the task, then [`NullEqualJoinFilters`] and
/// [`RuntimeFilterCarry`], as the query engine's sessions do. A filter
/// therefore only ever filters rows of the task attempt that built it, read
/// from the dataset version its query bound. Only the nodes change, not the
/// plan's shape, its partitioning or the rows each partition returns.
pub(crate) fn within_task(
    plan: Arc<dyn ExecutionPlan>,
    config: &ConfigOptions,
) -> Result<Arc<dyn ExecutionPlan>> {
    if !enabled(config) {
        return Ok(plan);
    }
    let mut config = config.clone();
    configure(&mut config);
    let plan = plan
        .transform_up(|node| {
            match node.downcast_ref::<HashJoinExec>() {
                // The copy's expression id is the coordinator's, which a
                // filter this process makes could share.
                Some(join) if join.dynamic_filter_expr().is_some() => {
                    node.reset_state().map(Transformed::yes)
                }
                _ => Ok(Transformed::no(node)),
            }
        })?
        .data;
    let plan = FilterPushdown::new_post_optimization().optimize(plan, &config)?;
    let plan = NullEqualJoinFilters.optimize(plan, &config)?;
    RuntimeFilterCarry.optimize(plan, &config)
}

/// The rows a scan partition evaluates a residual runtime filter on before
/// it judges whether the filter paid for itself on them, and again on each
/// such window while the filter stays on.
const TRIAL_ROWS: u64 = 65_536;

/// A filter that did not pay for a window of its rows is suspended for
/// [`TRIAL_ROWS`] of the scan's rows, twice as many each further window in
/// a row it does not pay for, up to 2^6 = 64 times as many.
const MAX_SUSPENSION_DOUBLINGS: u32 = 6;

/// The share of what a residual filter costs a row that the join that
/// built it would spend on the row: the join looks the row up in its own
/// partition's table, while the filter also routes the row to that
/// partition, compares it with the partition's bounds and combines the
/// results, in a table cache other partitions' tables compete for. At
/// TPC-H scale factor 100, the joins' probes cost 9 to 36 nanoseconds a row
/// where the filters of the same joins cost 25 to 54.
const PROBE_SHARE: f64 = 0.5;

/// What a row costs the operators between a scan and the join that built
/// one of its runtime filters, in nanoseconds ([`RuntimeFilterCarry`]):
/// medians over the operators of the 22 TPC-H queries at scale factor 100,
/// measured with `EXPLAIN ANALYZE` without runtime filters.
mod carry {
    /// A hash repartition hashes the row, and copies it into its
    /// partition's batch and on: 2.5 nanoseconds and 0.5 a byte (routing
    /// rows of 8 to 48 bytes took 5 to 19 nanoseconds, besides sending).
    pub const REPARTITION: f64 = 2.5;
    pub const REPARTITION_BYTE: f64 = 0.5;
    /// Another join probes its table with the row (3 to 210 nanoseconds,
    /// growing with the table).
    pub const PROBE: f64 = 25.0;
    /// Another join inserts the row into its table (31 to 216).
    pub const BUILD: f64 = 60.0;
    /// An aggregation (2 to 53 for partial ones), sort or window.
    pub const AGGREGATE: f64 = 30.0;
    /// Any other operator: a projection, a filter, a batch coalescer.
    pub const OTHER: f64 = 1.0;
}

/// The most partitions a partitioned join's filter is routed for.
const MAX_ROUTED_PARTITIONS: u64 = 1 << 16;

/// The CPU time of the calling thread. A filter's cost is the time the
/// thread spends evaluating it, which the clock overstates whenever the
/// thread waits for a core (the scan's threads share theirs with Lance's
/// decoding and the operators above).
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn thread_time() -> Duration {
    let now = rustix::time::clock_gettime(rustix::time::ClockId::ThreadCPUTime);
    Duration::new(
        u64::try_from(now.tv_sec).unwrap_or(0),
        u32::try_from(now.tv_nsec).unwrap_or(0),
    )
}

/// The time since the first call, where the thread's CPU time is not
/// available.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn thread_time() -> Duration {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed()
}

/// Whether a filter a parent pushed down is a runtime filter a scan may
/// apply: a dynamic filter over the scan's own columns.
pub(crate) fn accepts(filter: &Arc<dyn PhysicalExpr>, schema: &SchemaRef) -> bool {
    filter.downcast_ref::<DynamicFilterPhysicalExpr>().is_some() && columns_within(filter, schema)
}

fn columns_within(expr: &Arc<dyn PhysicalExpr>, schema: &SchemaRef) -> bool {
    let mut within = true;
    let _ = expr.apply(|node| {
        if let Some(column) = node.downcast_ref::<Column>() {
            within &= schema
                .fields()
                .get(column.index())
                .is_some_and(|field| field.name() == column.name());
        }
        Ok(if within {
            TreeNodeRecursion::Continue
        } else {
            TreeNodeRecursion::Stop
        })
    });
    within
}

/// Whether the operator that built a runtime filter will not change it any
/// more.
fn complete(filter: &Arc<dyn PhysicalExpr>) -> bool {
    filter
        .downcast_ref::<DynamicFilterPhysicalExpr>()
        .is_some_and(|dynamic| dynamic.wait_complete().now_or_never().is_some())
}

/// The runtime filters of one scan, as they stand when it opens.
#[derive(Debug, Default)]
pub(crate) struct OpenedFilters {
    /// The part Lance evaluates, to add to the scan's own filter.
    pub lance: Option<Expr>,
    /// The rest of the complete filters, evaluated on each batch the scan
    /// returns while they pay.
    pub residual: Vec<Residual>,
    /// The filters that are not complete yet, evaluated on each batch as
    /// they stand then.
    pub live: Vec<Arc<dyn PhysicalExpr>>,
    /// A filter is constantly false (the join's build side is empty): the
    /// scan returns no rows.
    pub empty: bool,
}

/// A part of a complete filter Lance does not evaluate.
#[derive(Debug, Clone)]
pub(crate) struct Residual {
    pub filter: Arc<dyn PhysicalExpr>,
    /// What a row the filter removes would cost the operators between the
    /// scan and the join that built the filter, in nanoseconds
    /// ([`RuntimeFilterCarry`]).
    pub carry: f64,
}

/// Take the current value of each runtime filter apart. `carry` holds what
/// a row costs on its way to the join that built a filter, by the filter's
/// expression id; a filter it does not know carries nothing.
pub(crate) fn open(
    filters: &[Arc<dyn PhysicalExpr>],
    carry: &HashMap<u64, f64>,
    schema: &SchemaRef,
) -> Result<OpenedFilters> {
    let mut opened = OpenedFilters::default();
    for filter in filters {
        let complete = complete(filter);
        let current = snapshot_physical_expr(Arc::clone(filter))?;
        let carry = filter
            .expression_id()
            .and_then(|id| carry.get(&id).copied())
            .unwrap_or(0.0);
        for conjunct in split_conjunction(&current) {
            match constant(conjunct) {
                Some(true) => continue,
                Some(false) => {
                    opened.empty = true;
                    continue;
                }
                None => {}
            }
            match to_lance(conjunct, schema) {
                Some(expr) => {
                    opened.lance = Some(match opened.lance.take() {
                        Some(lance) => lance.and(expr),
                        None => expr,
                    })
                }
                // The live filter covers what an incomplete one leaves.
                None if complete => opened.residual.push(Residual {
                    filter: Arc::clone(conjunct),
                    carry,
                }),
                None => {}
            }
        }
        if !complete {
            opened.live.push(Arc::clone(filter));
        }
    }
    Ok(opened)
}

/// The value of a boolean constant.
fn constant(expr: &Arc<dyn PhysicalExpr>) -> Option<bool> {
    match expr.downcast_ref::<Literal>()?.value() {
        ScalarValue::Boolean(Some(value)) => Some(*value),
        _ => None,
    }
}

/// A conjunct as a Lance filter: a comparison of one of the scan's columns
/// with a non-null constant of the column's type, or a list of such
/// constants. Anything else stays residual, and so do ranges over
/// floating-point columns: Lance's ZoneMap index orders NaN unlike
/// DataFusion (see `float_range` in provider.rs), while equality and lists
/// agree.
fn to_lance(expr: &Arc<dyn PhysicalExpr>, schema: &SchemaRef) -> Option<Expr> {
    let column_of = |expr: &Arc<dyn PhysicalExpr>| -> Option<(String, DataType)> {
        let column = expr.downcast_ref::<Column>()?;
        let field = schema.fields().get(column.index())?;
        (field.name() == column.name())
            .then(|| (column.name().to_string(), field.data_type().clone()))
    };
    let constant_of = |expr: &Arc<dyn PhysicalExpr>, data_type: &DataType| {
        let value = expr.downcast_ref::<Literal>()?.value();
        (!value.is_null() && value.data_type() == *data_type).then(|| value.clone())
    };
    let column_expr = |name: String| Expr::Column(LogicalColumn::new_unqualified(name));
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        let (name, value, op) = match column_of(binary.left()) {
            Some((name, data_type)) => {
                let value = constant_of(binary.right(), &data_type)?;
                (name, value, *binary.op())
            }
            None => {
                let (name, data_type) = column_of(binary.right())?;
                let value = constant_of(binary.left(), &data_type)?;
                (name, value, flip(*binary.op())?)
            }
        };
        if op != Operator::Eq && value.data_type().is_floating() {
            return None;
        }
        let column = column_expr(name);
        let value = Expr::Literal(value, None);
        return Some(match op {
            Operator::Eq => column.eq(value),
            Operator::Lt => column.lt(value),
            Operator::LtEq => column.lt_eq(value),
            Operator::Gt => column.gt(value),
            Operator::GtEq => column.gt_eq(value),
            _ => return None,
        });
    }
    if let Some(list) = expr.downcast_ref::<InListExpr>() {
        if list.negated() {
            return None;
        }
        let (name, data_type) = column_of(list.expr())?;
        let values = list
            .list()
            .iter()
            .map(|item| constant_of(item, &data_type).map(|value| Expr::Literal(value, None)))
            .collect::<Option<Vec<_>>>()?;
        return Some(column_expr(name).in_list(values, false));
    }
    None
}

/// The operator with its operands swapped.
fn flip(op: Operator) -> Option<Operator> {
    Some(match op {
        Operator::Eq => Operator::Eq,
        Operator::Lt => Operator::Gt,
        Operator::LtEq => Operator::GtEq,
        Operator::Gt => Operator::Lt,
        Operator::GtEq => Operator::LtEq,
        _ => return None,
    })
}

/// The metrics of a scan partition's runtime filters.
#[derive(Debug, Clone, Default)]
pub(crate) struct FilterMetrics {
    /// CPU time spent evaluating the filters Lance does not, and removing
    /// the rows they reject.
    pub time: Time,
    /// Times the partition stopped evaluating a residual filter: for a
    /// while when it did not pay, for good when it is not a predicate.
    pub suspended: Count,
    /// The scan's rows while a residual filter was suspended, summed over
    /// the filters.
    pub skipped_rows: Count,
}

/// Evaluates the runtime filters Lance does not on a scan partition's
/// batches: the residual parts of complete filters while they pay for
/// themselves, and the filters that are not complete yet as they stand.
///
/// Each filter reads only its own columns, of only the rows the filters
/// before it kept. Each residual filter's CPU time is measured, and on each
/// window of [`TRIAL_ROWS`] rows it evaluates, the filter is judged: it
/// paid if the rows it removed would have cost more on their way to the
/// join that built it, and in that join, than evaluating it did. A removed
/// row saves what the operators between the scan and the join would spend
/// on it (the filter's carry) and the join's lookup ([`PROBE_SHARE`] of
/// what the filter costs a row). A filter that did not pay is suspended
/// for a while ([`MAX_SUSPENSION_DOUBLINGS`]), then tried again: what a
/// filter costs varies along a scan, and its first batches can cost
/// several times its later ones while every partition starts at once (at
/// TPC-H scale factor 100, 70 to 210 nanoseconds a row against 17 to 50
/// from the fifth batch on). Filters on trial are evaluated first, then
/// the others in order of rows removed per nanosecond in their last window.
#[derive(Debug)]
pub(crate) struct ResidualFilter {
    stages: Vec<Stage>,
    live: Vec<Arc<dyn PhysicalExpr>>,
    /// The rows of the scan partition's batches so far.
    rows: u64,
    metrics: FilterMetrics,
}

impl ResidualFilter {
    pub fn new(opened: &OpenedFilters, metrics: FilterMetrics) -> Result<Self> {
        let stages = opened
            .residual
            .iter()
            .map(|residual| {
                Ok(Stage::new(
                    Projected::new(&residual.filter)?,
                    residual.carry,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            stages,
            live: opened.live.clone(),
            rows: 0,
            metrics,
        })
    }

    /// The batch without the rows a filter rejects; the number removed.
    pub fn apply(&mut self, batch: RecordBatch) -> Result<(RecordBatch, usize)> {
        let rows = batch.num_rows();
        if rows == 0 || (self.stages.is_empty() && self.live.is_empty()) {
            return Ok((batch, 0));
        }
        let start = self.rows;
        self.rows += rows as u64;
        let started = thread_time();
        let mut last = started;
        let mut selection = Selection::all(rows);
        let mut index = 0;
        while index < self.stages.len() && selection.kept > 0 {
            let stage = &mut self.stages[index];
            if stage.resume_at > start {
                self.metrics.skipped_rows.add(rows);
                index += 1;
                continue;
            }
            let Some(kept) = stage.filter.evaluate(&batch, &selection)? else {
                // Not a predicate after all: leave the rows to the operators.
                self.stages.remove(index);
                self.metrics.suspended.add(1);
                last = thread_time();
                continue;
            };
            let evaluated = selection.kept;
            selection.narrow(kept);
            let now = thread_time();
            let elapsed = now.saturating_sub(last);
            if stage.record(evaluated, selection.kept, elapsed, self.rows) {
                self.metrics.suspended.add(1);
            }
            last = now;
            index += 1;
        }
        self.stages.sort_by(|a, b| b.rank.total_cmp(&a.rank));
        let mut index = 0;
        while index < self.live.len() && selection.kept > 0 {
            let current = snapshot_physical_expr(Arc::clone(&self.live[index]))?;
            if constant(&current) == Some(true) {
                index += 1;
                continue;
            }
            match Projected::new(&current)?.evaluate(&batch, &selection)? {
                Some(kept) => {
                    selection.narrow(kept);
                    index += 1;
                }
                None => {
                    self.live.remove(index);
                }
            }
        }
        let Some(mask) = selection.mask else {
            self.metrics
                .time
                .add_duration(thread_time().saturating_sub(started));
            return Ok((batch, 0));
        };
        let filtered = filter_record_batch(&batch, &BooleanArray::new(mask, None))?;
        self.metrics
            .time
            .add_duration(thread_time().saturating_sub(started));
        let removed = rows - filtered.num_rows();
        Ok((filtered, removed))
    }
}

/// A residual filter, and what evaluating it cost and kept in its current
/// window of rows.
#[derive(Debug)]
struct Stage {
    filter: Projected,
    carry: f64,
    window: Window,
    /// Rows removed per nanosecond in the last window it paid for; infinite
    /// while on trial (its first window, and the first after a suspension).
    rank: f64,
    /// While suspended, the row of the scan partition it is tried again
    /// from (the first batch that starts there or later).
    resume_at: u64,
    /// The windows in a row it did not pay for.
    failures: u32,
}

/// The rows a filter evaluated and kept, and the CPU time it took.
#[derive(Debug, Default)]
struct Window {
    evaluated: u64,
    kept: u64,
    nanos: u64,
}

impl Stage {
    fn new(filter: Projected, carry: f64) -> Self {
        Self {
            filter,
            carry,
            window: Window::default(),
            rank: f64::INFINITY,
            resume_at: 0,
            failures: 0,
        }
    }

    /// Records evaluating the filter on a batch, after which the scan
    /// partition has returned `rows` rows. At the end of a window, judges
    /// whether the filter paid for it, and suspends it if not; returns
    /// whether it suspended it.
    fn record(&mut self, evaluated: usize, kept: usize, elapsed: Duration, rows: u64) -> bool {
        let window = &mut self.window;
        window.evaluated += evaluated as u64;
        window.kept += kept as u64;
        window.nanos = window
            .nanos
            .saturating_add(u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX));
        if window.evaluated < TRIAL_ROWS {
            return false;
        }
        let Window {
            evaluated,
            kept,
            nanos,
        } = std::mem::take(window);
        if pays(evaluated, kept, nanos, self.carry) {
            self.rank = (evaluated - kept) as f64 / nanos.max(1) as f64;
            self.failures = 0;
            return false;
        }
        self.resume_at = rows.saturating_add(suspension(self.failures));
        self.failures = self.failures.saturating_add(1);
        self.rank = f64::INFINITY;
        true
    }
}

/// The rows of the scan a filter that did not pay for `failures` windows
/// in a row before this one is suspended for.
fn suspension(failures: u32) -> u64 {
    TRIAL_ROWS << failures.min(MAX_SUSPENSION_DOUBLINGS)
}

/// Whether a filter that kept `kept` of `evaluated` rows in `nanos` of CPU
/// time pays for itself: each row it removes saves `carry` nanoseconds on
/// its way to the join that built the filter, and the join's lookup of the
/// row, which costs [`PROBE_SHARE`] of what the filter does per row.
fn pays(evaluated: u64, kept: u64, nanos: u64, carry: f64) -> bool {
    let cost = nanos as f64 / evaluated as f64;
    let removed = 1.0 - kept as f64 / evaluated as f64;
    removed * (cost * PROBE_SHARE + carry) >= cost
}

/// The most build rows whose keys DataFusion's hash join gives its filter
/// as a list of values (the default of
/// `datafusion.optimizer.hash_join_inlist_pushdown_max_distinct_values`),
/// which the scan makes part of Lance's own filter.
pub(crate) const LISTED_KEYS: f64 = 150.0;

/// The most a residual runtime filter cost a row at TPC-H scale factor 100,
/// in nanoseconds (see [`PROBE_SHARE`]).
const HIGHEST_COST: f64 = 54.0;

/// Whether a hash join's runtime filter that keeps `kept` of a scan's rows
/// is sure to remove the others: a list of values (`listed`) is part of
/// Lance's filter; any other filter stays on only while it pays for itself
/// ([`pays`]), which it does at the highest cost measured when what it
/// removes saves enough on its way to the join (`carry`, nanoseconds a row).
pub(crate) fn stays_on(kept: f64, carry: f64, listed: bool) -> bool {
    listed || (1.0 - kept) * (HIGHEST_COST * PROBE_SHARE + carry) >= HIGHEST_COST
}

/// A filter over the columns of a scan's batches it reads.
#[derive(Debug)]
struct Projected {
    /// Where its columns are in the scan's batches.
    columns: Vec<usize>,
    filter: Evaluator,
}

#[derive(Debug)]
enum Evaluator {
    Expr(Arc<dyn PhysicalExpr>),
    Routed(Routed),
}

impl Projected {
    fn new(filter: &Arc<dyn PhysicalExpr>) -> Result<Self> {
        let (columns, filter) = project(filter)?;
        let filter = match Routed::new(&filter) {
            Some(routed) => Evaluator::Routed(routed),
            None => Evaluator::Expr(filter),
        };
        Ok(Self { columns, filter })
    }

    /// Which of the rows `selection` keeps the filter keeps, one value per
    /// row; `None` when it does not evaluate to booleans.
    fn evaluate(
        &self,
        batch: &RecordBatch,
        selection: &Selection,
    ) -> Result<Option<BooleanBuffer>> {
        let input = selection.rows_of(batch, &self.columns)?;
        match &self.filter {
            Evaluator::Expr(filter) => keeps(filter.evaluate(&input)?, input.num_rows()),
            Evaluator::Routed(routed) => routed.evaluate(&input),
        }
    }
}

/// The columns `expr` reads, in order, and `expr` over a batch of only
/// those columns.
fn project(expr: &Arc<dyn PhysicalExpr>) -> Result<(Vec<usize>, Arc<dyn PhysicalExpr>)> {
    let mut columns = Vec::new();
    expr.apply(|node| {
        if let Some(column) = node.downcast_ref::<Column>() {
            columns.push(column.index());
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    columns.sort_unstable();
    columns.dedup();
    let projected = Arc::clone(expr)
        .transform_down(|node| {
            let Some(column) = node.downcast_ref::<Column>() else {
                return Ok(Transformed::no(node));
            };
            let Ok(position) = columns.binary_search(&column.index()) else {
                return internal_err!("column {column} of a runtime filter was not collected");
            };
            Ok(if position == column.index() {
                Transformed::no(node)
            } else {
                Transformed::yes(Arc::new(Column::new(column.name(), position)) as _)
            })
        })?
        .data;
    Ok((columns, projected))
}

/// The rows of a batch the filters evaluated so far keep.
struct Selection {
    /// `None` while they keep every row.
    mask: Option<BooleanBuffer>,
    kept: usize,
}

impl Selection {
    fn all(rows: usize) -> Self {
        Self {
            mask: None,
            kept: rows,
        }
    }

    /// The kept rows of `batch`'s `columns`.
    fn rows_of(&self, batch: &RecordBatch, columns: &[usize]) -> Result<RecordBatch> {
        let projected = batch.project(columns)?;
        Ok(match &self.mask {
            None => projected,
            Some(mask) => filter_record_batch(&projected, &BooleanArray::new(mask.clone(), None))?,
        })
    }

    /// Keep only the rows a filter keeps of those kept so far (`kept` has a
    /// value per kept row).
    fn narrow(&mut self, kept: BooleanBuffer) {
        let count = kept.count_set_bits();
        if count == self.kept {
            return;
        }
        self.mask = Some(match self.mask.take() {
            None => kept,
            Some(mask) => scatter(&mask, &kept),
        });
        self.kept = count;
    }
}

/// `mask` without the rows it selects that `kept` (a value per selected
/// row) does not keep.
fn scatter(mask: &BooleanBuffer, kept: &BooleanBuffer) -> BooleanBuffer {
    let mut narrowed = BooleanBufferBuilder::new(mask.len());
    narrowed.append_n(mask.len(), false);
    for (selected, row) in mask.set_indices().enumerate() {
        if kept.value(selected) {
            narrowed.set_bit(row, true);
        }
    }
    narrowed.finish()
}

/// The rows a filter's value keeps (not the NULL ones); `None` when it is
/// not boolean.
fn keeps(value: ColumnarValue, rows: usize) -> Result<Option<BooleanBuffer>> {
    let array = value.into_array(rows)?;
    let Some(values) = array.as_any().downcast_ref::<BooleanArray>() else {
        return Ok(None);
    };
    Ok(Some(match values.nulls() {
        Some(nulls) => values.values() & nulls.inner(),
        None => values.values().clone(),
    }))
}

/// A partitioned hash join's runtime filter, evaluated once per partition
/// on that partition's rows.
///
/// DataFusion builds it as `CASE hash % n WHEN 0 THEN <partition 0's
/// filter> ... ELSE false END`, over the hash it routes the join's rows by.
/// Its `CASE` compares every row with each partition in turn and copies
/// the rows left after each, which costs several times the lookups in the
/// partitions' tables (67 to 85 nanoseconds a row with 15 partitions,
/// against 16 to 31 routed).
#[derive(Debug)]
struct Routed {
    hash: Arc<dyn PhysicalExpr>,
    /// The filter of each partition's rows; a partition without one keeps
    /// them when `otherwise`.
    branches: Vec<Option<Arc<dyn PhysicalExpr>>>,
    otherwise: bool,
}

impl Routed {
    /// The filter routed by partition, if it is a partitioned join's.
    fn new(expr: &Arc<dyn PhysicalExpr>) -> Option<Self> {
        let case = expr.downcast_ref::<CaseExpr>()?;
        let base = case.expr()?.downcast_ref::<BinaryExpr>()?;
        if *base.op() != Operator::Modulo || base.left().downcast_ref::<HashExpr>().is_none() {
            return None;
        }
        let partitions = match base.right().downcast_ref::<Literal>()?.value() {
            ScalarValue::UInt64(Some(n)) if (1..=MAX_ROUTED_PARTITIONS).contains(n) => *n,
            _ => return None,
        };
        let otherwise = match case.else_expr() {
            Some(otherwise) => constant(otherwise)?,
            None => false,
        };
        let mut branches = vec![None; partitions as usize];
        for (when, then) in case.when_then_expr() {
            let ScalarValue::UInt64(Some(partition)) = when.downcast_ref::<Literal>()?.value()
            else {
                return None;
            };
            // No row's partition is past the last; of two equal ones, the
            // first applies.
            if *partition < partitions {
                branches[*partition as usize].get_or_insert_with(|| Arc::clone(then));
            }
        }
        Some(Self {
            hash: Arc::clone(base.left()),
            branches,
            otherwise,
        })
    }

    /// Which rows of `input` the filter keeps; `None` when a partition's
    /// filter does not evaluate to booleans.
    fn evaluate(&self, input: &RecordBatch) -> Result<Option<BooleanBuffer>> {
        let rows = input.num_rows();
        let hashes = self.hash.evaluate(input)?.into_array(rows)?;
        let Some(hashes) = hashes.as_any().downcast_ref::<UInt64Array>() else {
            return internal_err!("a hash join's routing hash is not UInt64");
        };
        let (order, starts) = route(hashes.values(), self.branches.len());
        let mut kept = BooleanBufferBuilder::new(rows);
        kept.append_n(rows, false);
        for (partition, branch) in self.branches.iter().enumerate() {
            let (start, end) = (starts[partition], starts[partition + 1]);
            if start == end {
                continue;
            }
            let indices = order.slice(start, end - start);
            let rows_of = indices.values();
            match branch {
                None if self.otherwise => {
                    rows_of
                        .iter()
                        .for_each(|row| kept.set_bit(*row as usize, true));
                }
                None => {}
                Some(branch) => {
                    let input = take_record_batch(input, &indices)?;
                    let Some(values) = keeps(branch.evaluate(&input)?, input.num_rows())? else {
                        return Ok(None);
                    };
                    values
                        .set_indices()
                        .for_each(|row| kept.set_bit(rows_of[row] as usize, true));
                }
            }
        }
        Ok(Some(kept.finish()))
    }
}

/// The rows of a batch grouped by partition (`hash % partitions`), and
/// where each partition's rows start, followed by the number of rows.
fn route(hashes: &[u64], partitions: usize) -> (UInt32Array, Vec<usize>) {
    let routes: Vec<usize> = hashes
        .iter()
        .map(|hash| (hash % partitions as u64) as usize)
        .collect();
    let mut counts = vec![0; partitions];
    for partition in &routes {
        counts[*partition] += 1;
    }
    let mut starts = Vec::with_capacity(partitions + 1);
    let mut total = 0;
    starts.push(0);
    for count in counts {
        total += count;
        starts.push(total);
    }
    let mut next = starts.clone();
    let mut order = vec![0u32; hashes.len()];
    for (row, partition) in routes.into_iter().enumerate() {
        order[next[partition]] = row as u32;
        next[partition] += 1;
    }
    (UInt32Array::from(order), starts)
}

/// Takes the runtime filters of hash joins that need their probe rows with
/// NULL keys off the Lance scans that took them.
///
/// DataFusion 54 builds a hash join's filter from its build side's keys
/// (their bounds, and their values or hash table) whatever the join does
/// with NULL keys, so the filter rejects every probe row with a NULL key. A
/// join that matches NULL to NULL (`EXCEPT`, `INTERSECT`, `IS NOT DISTINCT
/// FROM`) needs those rows to match its NULL keys, and the null-aware anti
/// join of `NOT IN` needs them to return nothing when the list holds a
/// NULL: `SELECT k FROM a EXCEPT SELECT k FROM b` returned a NULL that `b`
/// also has. The rule runs after DataFusion's own, once the filters reached
/// the scans, and finds a filter in the scans by its expression id, which
/// the copies a projection rewrites share.
#[derive(Debug, Default)]
pub struct NullEqualJoinFilters;

impl PhysicalOptimizerRule for NullEqualJoinFilters {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let mut needs_nulls = HashSet::new();
        plan.apply(|node| {
            if let Some(join) = node.downcast_ref::<HashJoinExec>() {
                if join.null_equality() == NullEquality::NullEqualsNull || join.null_aware {
                    needs_nulls.extend(
                        join.dynamic_filter_expr()
                            .and_then(|filter| filter.expression_id()),
                    );
                }
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        if needs_nulls.is_empty() {
            return Ok(plan);
        }
        plan.transform_up(|node| {
            let Some(scan) = node.downcast_ref::<LanceScanExec>() else {
                return Ok(Transformed::no(node));
            };
            let unsound = |filter: &Arc<dyn PhysicalExpr>| {
                filter
                    .expression_id()
                    .is_some_and(|id| needs_nulls.contains(&id))
            };
            Ok(match scan.without_runtime_filters(unsound) {
                Some(scan) => Transformed::yes(Arc::new(scan) as Arc<dyn ExecutionPlan>),
                None => Transformed::no(node),
            })
        })
        .map(|transformed| transformed.data)
    }

    fn name(&self) -> &str {
        "null_equal_join_filters"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Tells each Lance scan what a row its runtime filters remove would have
/// cost on its way to the join that built each filter, for
/// [`ResidualFilter`] to judge whether evaluating the filter pays.
///
/// A join's filter reaches the scans below its probe side through the
/// operators between them: hash repartitions, the probe or build sides of
/// other joins, aggregations by the join keys, projections. A row the
/// filter removes at the scan saves each of them their work on it (see
/// [`carry`]). One that reaches the join only through a repartition saves
/// it little more than the join's own lookup, which costs less than the
/// filter: a filter that only feeds its own join pays only for wide rows of
/// which it removes nearly all. The rule runs after the filters reached the
/// scans, and after [`NullEqualJoinFilters`].
#[derive(Debug, Default)]
pub struct RuntimeFilterCarry;

impl PhysicalOptimizerRule for RuntimeFilterCarry {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let carried = carry_down(plan, &HashMap::new(), &mut |leaf, carry| {
            let scan = leaf.downcast_ref::<LanceScanExec>()?;
            let scan = scan.with_runtime_filter_carry(carry)?;
            Some(Arc::new(scan) as Arc<dyn ExecutionPlan>)
        })?;
        Ok(carried.data)
    }

    fn name(&self) -> &str {
        "runtime_filter_carry"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// `node`, with each leaf replaced by what `leaf` makes of it (if anything)
/// given `carry`: for each join above the leaf with a runtime filter, the
/// filter's expression id and what a row costs between the leaf and the
/// join (whose own lookup [`PROBE_SHARE`] covers).
fn carry_down<F>(
    node: Arc<dyn ExecutionPlan>,
    carry: &HashMap<u64, f64>,
    leaf: &mut F,
) -> Result<Transformed<Arc<dyn ExecutionPlan>>>
where
    F: FnMut(&Arc<dyn ExecutionPlan>, &HashMap<u64, f64>) -> Option<Arc<dyn ExecutionPlan>>,
{
    let children = node.children();
    if children.is_empty() {
        return Ok(match leaf(&node, carry) {
            Some(replaced) => Transformed::yes(replaced),
            None => Transformed::no(node),
        });
    }
    // DataFusion pushes a hash join's filter to its probe (right) side.
    let filter = node
        .downcast_ref::<HashJoinExec>()
        .and_then(|join| join.dynamic_filter_expr())
        .and_then(|filter| filter.expression_id());
    let mut changed = false;
    let mut rebuilt = Vec::with_capacity(children.len());
    for (index, child) in children.into_iter().enumerate() {
        let cost = row_cost(&node, index);
        let mut below: HashMap<u64, f64> = carry
            .iter()
            .map(|(id, carry)| (*id, carry + cost))
            .collect();
        if let (1, Some(id)) = (index, filter) {
            below.insert(id, 0.0);
        }
        let child = carry_down(Arc::clone(child), &below, leaf)?;
        changed |= child.transformed;
        rebuilt.push(child.data);
    }
    if !changed {
        return Ok(Transformed::no(node));
    }
    node.with_new_children(rebuilt).map(Transformed::yes)
}

/// What `node` spends on a row from its child `index`, in nanoseconds.
fn row_cost(node: &Arc<dyn ExecutionPlan>, index: usize) -> f64 {
    if node.downcast_ref::<HashJoinExec>().is_some() {
        return if index == 0 {
            carry::BUILD
        } else {
            carry::PROBE
        };
    }
    if node.downcast_ref::<CrossJoinExec>().is_some()
        || node.downcast_ref::<NestedLoopJoinExec>().is_some()
        || node.downcast_ref::<SortMergeJoinExec>().is_some()
        || node.downcast_ref::<SymmetricHashJoinExec>().is_some()
    {
        return carry::PROBE;
    }
    if let Some(repartition) = node.downcast_ref::<RepartitionExec>() {
        return match repartition.partitioning() {
            Partitioning::Hash(..) => {
                carry::REPARTITION
                    + carry::REPARTITION_BYTE * row_width(&repartition.input().schema())
            }
            _ => carry::OTHER,
        };
    }
    if let Some(aggregate) = node.downcast_ref::<AggregateExec>() {
        // A final aggregation sees the partial ones' groups, not the rows.
        return match aggregate.mode() {
            AggregateMode::Final | AggregateMode::FinalPartitioned => carry::OTHER,
            _ => carry::AGGREGATE,
        };
    }
    if node.downcast_ref::<SortExec>().is_some()
        || node.downcast_ref::<BoundedWindowAggExec>().is_some()
        || node.downcast_ref::<WindowAggExec>().is_some()
    {
        return carry::AGGREGATE;
    }
    carry::OTHER
}

#[cfg(test)]
mod tests {
    use arrow_array::{Int32Array, Int64Array};
    use arrow_schema::{Field, Schema};
    use datafusion::common::JoinType;
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::physical_expr::expressions::{in_list, lit};
    use datafusion::physical_plan::collect;
    use datafusion::physical_plan::joins::{PartitionMode, SeededRandomState};
    use datafusion::prelude::SessionContext;

    use super::*;

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int32, true),
            Field::new("Id", DataType::Int64, false),
        ]))
    }

    fn column(name: &str, index: usize) -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new(name, index))
    }

    fn binary(
        left: Arc<dyn PhysicalExpr>,
        op: Operator,
        right: Arc<dyn PhysicalExpr>,
    ) -> Arc<dyn PhysicalExpr> {
        Arc::new(BinaryExpr::new(left, op, right))
    }

    /// A dynamic filter over `columns` whose value is `current`, complete
    /// when `complete` (as a hash join's when its probe side is polled).
    fn dynamic(
        current: Arc<dyn PhysicalExpr>,
        columns: Vec<Arc<dyn PhysicalExpr>>,
        complete: bool,
    ) -> Arc<DynamicFilterPhysicalExpr> {
        let filter = DynamicFilterPhysicalExpr::new(columns, lit(true));
        filter.update(current).unwrap();
        if complete {
            filter.mark_complete();
        }
        Arc::new(filter)
    }

    fn batch(schema: &SchemaRef, n: usize) -> RecordBatch {
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(Int32Array::from((0..n as i32).collect::<Vec<_>>())),
                Arc::new(Int64Array::from((0..n as i64).collect::<Vec<_>>())),
            ],
        )
        .unwrap()
    }

    #[test]
    fn bounds_and_lists_go_to_lance_and_the_rest_stays() {
        let schema = schema();
        let k = column("k", 0);
        let id = column("Id", 1);
        let bounds = binary(
            binary(Arc::clone(&k), Operator::GtEq, lit(3i32)),
            Operator::And,
            binary(lit(9i32), Operator::GtEq, Arc::clone(&k)),
        );
        let members =
            in_list(Arc::clone(&id), vec![lit(4i64), lit(7i64)], &false, &schema).unwrap();
        // A constant of another type than the column, and an expression
        // that is not a comparison with a constant, stay residual.
        let other_type = binary(Arc::clone(&k), Operator::Lt, lit(10i64));
        let arithmetic = binary(
            binary(Arc::clone(&id), Operator::Plus, lit(1i64)),
            Operator::Gt,
            lit(2i64),
        );
        let current = [
            bounds,
            members,
            Arc::clone(&other_type),
            Arc::clone(&arithmetic),
        ]
        .into_iter()
        .reduce(|a, b| binary(a, Operator::And, b))
        .unwrap();
        let filter: Arc<dyn PhysicalExpr> =
            dynamic(current, vec![Arc::clone(&k), Arc::clone(&id)], true);
        assert!(accepts(&filter, &schema));
        let opened = open(&[filter], &HashMap::new(), &schema).unwrap();
        assert!(!opened.empty && opened.live.is_empty());
        assert_eq!(
            opened.lance.as_ref().unwrap().to_string(),
            "k >= Int32(3) AND k <= Int32(9) AND Id IN ([Int64(4), Int64(7)])"
        );
        assert_eq!(opened.residual.len(), 2);
        assert_eq!(
            opened.residual[0].filter.to_string(),
            other_type.to_string()
        );
        assert_eq!(
            opened.residual[1].filter.to_string(),
            arithmetic.to_string()
        );
    }

    #[test]
    fn float_bounds_stay_residual_and_their_lists_go_to_lance() {
        // Lance's ZoneMap index orders NaN unlike DataFusion (`float_range`
        // in provider.rs): a join's bounds over float keys stay with the
        // scan, while its list and equalities still go to Lance.
        let schema: SchemaRef =
            Arc::new(Schema::new(vec![Field::new("x", DataType::Float64, true)]));
        let x = column("x", 0);
        let negative_nan = f64::from_bits(f64::NAN.to_bits() | (1 << 63));
        let lower = binary(Arc::clone(&x), Operator::GtEq, lit(negative_nan));
        let upper = binary(lit(f64::NAN), Operator::GtEq, Arc::clone(&x));
        let members = in_list(
            Arc::clone(&x),
            vec![lit(f64::NAN), lit(1.5f64)],
            &false,
            &schema,
        )
        .unwrap();
        let equal = binary(Arc::clone(&x), Operator::Eq, lit(1.5f64));
        let current = [Arc::clone(&lower), Arc::clone(&upper), members, equal]
            .into_iter()
            .reduce(|a, b| binary(a, Operator::And, b))
            .unwrap();
        let filter: Arc<dyn PhysicalExpr> = dynamic(current, vec![Arc::clone(&x)], true);
        let opened = open(&[filter], &HashMap::new(), &schema).unwrap();
        assert_eq!(
            opened.lance.as_ref().unwrap().to_string(),
            "x IN ([Float64(NaN), Float64(1.5)]) AND x = Float64(1.5)"
        );
        let residual: Vec<String> = opened
            .residual
            .iter()
            .map(|part| part.filter.to_string())
            .collect();
        assert_eq!(residual, vec![lower.to_string(), upper.to_string()]);
    }

    #[test]
    fn residual_parts_carry_their_filters_carry() {
        let schema = schema();
        let k = column("k", 0);
        let id = column("Id", 1);
        let parity = |remainder: i64| {
            binary(
                binary(Arc::clone(&id), Operator::Modulo, lit(2i64)),
                Operator::Eq,
                lit(remainder),
            )
        };
        let first: Arc<dyn PhysicalExpr> = dynamic(parity(1), vec![Arc::clone(&id)], true);
        let second: Arc<dyn PhysicalExpr> = dynamic(
            binary(
                binary(Arc::clone(&k), Operator::Lt, lit(5i32)),
                Operator::And,
                parity(0),
            ),
            vec![Arc::clone(&k), Arc::clone(&id)],
            true,
        );
        let third: Arc<dyn PhysicalExpr> = dynamic(parity(1), vec![Arc::clone(&id)], true);
        let carry = HashMap::from([
            (first.expression_id().unwrap(), 12.5),
            (second.expression_id().unwrap(), 80.0),
        ]);
        let opened = open(&[first, second, third], &carry, &schema).unwrap();
        // The bound goes to Lance; each filter's other parts carry its
        // carry, and a filter no join claimed carries nothing.
        assert_eq!(opened.lance.unwrap().to_string(), "k < Int32(5)");
        let carried: Vec<f64> = opened.residual.iter().map(|r| r.carry).collect();
        assert_eq!(carried, [12.5, 80.0, 0.0]);
    }

    #[test]
    fn constant_filters_and_foreign_columns() {
        let schema = schema();
        let k = column("k", 0);
        // An empty build side: nothing can match.
        let empty: Arc<dyn PhysicalExpr> = dynamic(lit(false), vec![Arc::clone(&k)], true);
        assert!(open(&[empty], &HashMap::new(), &schema).unwrap().empty);
        // Not updated yet: nothing to apply now, the filter stays live.
        let pending: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&k)],
            lit(true),
        ));
        let opened = open(&[pending], &HashMap::new(), &schema).unwrap();
        assert!(!opened.empty && opened.lance.is_none() && opened.residual.is_empty());
        assert_eq!(opened.live.len(), 1);
        // Static filters, and dynamic ones over other columns, are refused.
        assert!(!accepts(
            &binary(Arc::clone(&k), Operator::Gt, lit(1i32)),
            &schema
        ));
        let foreign: Arc<dyn PhysicalExpr> = dynamic(lit(true), vec![column("x", 5)], true);
        assert!(!accepts(&foreign, &schema));
        let renamed: Arc<dyn PhysicalExpr> = dynamic(lit(true), vec![column("id", 1)], true);
        assert!(!accepts(&renamed, &schema));
    }

    /// Residual filters whose removed rows would each cost `carry`
    /// nanoseconds on their way to the join.
    fn residual(
        filters: Vec<Arc<dyn PhysicalExpr>>,
        carry: f64,
        metrics: &FilterMetrics,
    ) -> ResidualFilter {
        let opened = OpenedFilters {
            residual: filters
                .into_iter()
                .map(|filter| Residual { filter, carry })
                .collect(),
            ..Default::default()
        };
        ResidualFilter::new(&opened, metrics.clone()).unwrap()
    }

    #[test]
    fn residual_filters_stay_while_they_pay() {
        let schema = schema();
        let trial = TRIAL_ROWS as usize;
        let metrics = FilterMetrics::default();
        // Keeps a tenth: when carrying a row costs enough, it stays on.
        let mut selective = residual(
            vec![binary(
                binary(column("Id", 1), Operator::Modulo, lit(10i64)),
                Operator::Eq,
                lit(0i64),
            )],
            1e12,
            &metrics,
        );
        let tenth = (0..trial).filter(|id| id % 10 == 0).count();
        for _ in 0..3 {
            let (kept, removed) = selective.apply(batch(&schema, trial)).unwrap();
            assert_eq!((kept.num_rows(), removed), (tenth, trial - tenth));
        }
        assert_eq!(metrics.suspended.value(), 0);
        assert!(metrics.time.value() > 0);
        // Keeps all but one row in a hundred: when carrying a row costs
        // nothing, it costs more than it saves, and is suspended after each
        // trial for the next window of the scan's rows, then twice as many.
        let mut wasteful = residual(
            vec![binary(
                binary(column("Id", 1), Operator::Modulo, lit(100i64)),
                Operator::NotEq,
                lit(0i64),
            )],
            0.0,
            &metrics,
        );
        let hundredth = trial.div_ceil(100);
        let (_, removed) = wasteful.apply(batch(&schema, trial)).unwrap();
        assert_eq!(removed, hundredth);
        assert_eq!(metrics.suspended.value(), 1);
        for rows in [1000, trial - 1000] {
            let (kept, removed) = wasteful.apply(batch(&schema, rows)).unwrap();
            assert_eq!((kept.num_rows(), removed), (rows, 0));
        }
        assert_eq!(metrics.skipped_rows.value(), trial);
        let (_, removed) = wasteful.apply(batch(&schema, trial)).unwrap();
        assert_eq!(removed, hundredth);
        assert_eq!(metrics.suspended.value(), 2);
        for _ in 0..2 {
            let (_, removed) = wasteful.apply(batch(&schema, trial)).unwrap();
            assert_eq!(removed, 0);
        }
        let (_, removed) = wasteful.apply(batch(&schema, trial)).unwrap();
        assert_eq!(removed, hundredth);
        assert_eq!(metrics.suspended.value(), 3);
        assert_eq!(metrics.skipped_rows.value(), 3 * trial);
    }

    #[test]
    fn filters_are_judged_on_each_window_and_tried_again_after_a_suspension() {
        // Removes 90% of the rows, each of which would cost 20 nanoseconds
        // on its way to the join: it pays at 30 nanoseconds a row (0.9 x
        // (15 + 20) = 31.5), not at 60 (0.9 x (30 + 20) = 45).
        let mut stage = Stage::new(Projected::new(&lit(true)).unwrap(), 20.0);
        let batch = TRIAL_ROWS / 8;
        let record = |stage: &mut Stage, rows: u64, per_row: u64, scanned: u64| {
            stage.record(
                rows as usize,
                (rows / 10) as usize,
                Duration::from_nanos(per_row * rows),
                scanned,
            )
        };
        // The first batches cost the most; the judgement waits for the
        // window's end.
        for n in 1..8 {
            assert!(!record(&mut stage, batch, 60, n * batch));
            assert_eq!(stage.rank, f64::INFINITY);
        }
        assert!(record(&mut stage, batch, 60, TRIAL_ROWS));
        assert_eq!(stage.resume_at, 2 * TRIAL_ROWS);
        // Tried again from there, the filter costs less and stays on,
        // ranked by rows removed per nanosecond.
        assert!(!record(&mut stage, TRIAL_ROWS, 30, 3 * TRIAL_ROWS));
        assert_eq!(stage.failures, 0);
        let removed = TRIAL_ROWS - TRIAL_ROWS / 10;
        assert_eq!(stage.rank, removed as f64 / (30 * TRIAL_ROWS) as f64);
        // Each window in a row it does not pay for doubles its suspension,
        // up to 64 windows of rows.
        let mut scanned = 3 * TRIAL_ROWS;
        for failures in 0..10 {
            scanned += TRIAL_ROWS;
            assert!(record(&mut stage, TRIAL_ROWS, 60, scanned));
            assert_eq!(stage.rank, f64::INFINITY);
            let suspended = stage.resume_at - scanned;
            assert_eq!(suspended, TRIAL_ROWS << failures.min(6));
            scanned = stage.resume_at;
        }
        assert_eq!(suspension(u32::MAX), 64 * TRIAL_ROWS);
    }

    #[test]
    fn filters_pay_when_the_rows_they_remove_cost_more_than_they_do() {
        let rows = TRIAL_ROWS;
        let nanos = |per_row: f64| (per_row * rows as f64) as u64;
        let kept = |share: f64| (share * rows as f64) as u64;
        // Rows of `bytes` routed by one hash repartition to the join.
        let routed = |bytes: f64| carry::REPARTITION + carry::REPARTITION_BYTE * bytes;
        // TPC-H Q4: lineitem's keys (8 bytes) go straight to the semi join
        // that built the filter, which removes 96% of them: the join's own
        // lookup and the routing it saves cost less than the filter.
        assert!(!pays(rows, kept(0.04), nanos(28.0), routed(8.0)));
        // Q3: lineitem's 40-byte rows, 99% removed, pay for the same filter.
        assert!(pays(rows, kept(0.01), nanos(30.0), routed(40.0)));
        // Q7: orders' rows on their way to another join's table pay for a
        // filter that removes 55% of them.
        assert!(pays(
            rows,
            kept(0.45),
            nanos(22.0),
            routed(16.0) + carry::BUILD + routed(24.0)
        ));
        // DataFusion's own `CASE` removing half; a cheap filter removing 5%.
        assert!(!pays(rows, kept(0.5), nanos(70.0), routed(48.0)));
        assert!(!pays(rows, kept(0.95), nanos(5.0), routed(48.0)));
        // Removing nothing never pays; removing everything pays when
        // carrying a row costs half the filter.
        assert!(!pays(rows, rows, nanos(1.0), 1e12));
        assert!(pays(rows, 0, nanos(20.0), 10.0));
        assert!(!pays(rows, 0, nanos(20.0), 9.0));
    }

    #[test]
    fn listed_filters_and_those_that_pay_at_the_highest_cost_stay_on() {
        // A list of values is part of Lance's filter, whatever it removes.
        assert!(stays_on(0.99, 0.0, true));
        // A residual filter that feeds only its own join does not pay at the
        // highest cost measured, even removing every row; one that removes
        // 92% of the rows on their way to another join's table does, and
        // one that removes 40% of them does not.
        assert!(!stays_on(0.0, 0.0, false));
        assert!(stays_on(0.08, carry::BUILD, false));
        assert!(!stays_on(0.6, carry::BUILD, false));
        // Whatever stays on at the highest cost pays at any lower one.
        for (kept, carry) in [(0.08, carry::BUILD), (0.2, 100.0), (0.5, 200.0)] {
            assert!(stays_on(kept, carry, false));
            let rows = TRIAL_ROWS;
            let left = (kept * rows as f64) as u64;
            for cost in [10.0, 25.0, HIGHEST_COST] {
                assert!(pays(rows, left, (cost * rows as f64) as u64, carry));
            }
        }
    }

    #[test]
    fn each_filter_reads_the_rows_the_ones_before_kept() {
        let schema = schema();
        let metrics = FilterMetrics::default();
        // Multiples of 3, then of 5 (on the other column), then below 600.
        let filters = vec![
            binary(
                binary(column("Id", 1), Operator::Modulo, lit(3i64)),
                Operator::Eq,
                lit(0i64),
            ),
            binary(
                binary(column("k", 0), Operator::Modulo, lit(5i32)),
                Operator::Eq,
                lit(0i32),
            ),
            binary(column("Id", 1), Operator::Lt, lit(600i64)),
        ];
        let mut residual = residual(filters, 1e12, &metrics);
        let (kept, removed) = residual.apply(batch(&schema, 3000)).unwrap();
        let expected: Vec<i64> = (0..600).filter(|id| id % 15 == 0).collect();
        assert_eq!(removed, 3000 - expected.len());
        let ids = kept
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(ids.values().to_vec(), expected);
        assert_eq!(kept.schema(), schema);
        // Filters that remove every row leave the rest unevaluated.
        let (kept, removed) = residual.apply(batch(&schema, 3000).slice(1, 2)).unwrap();
        assert_eq!((kept.num_rows(), removed), (0, 2));
    }

    /// DataFusion's routing hash of `k`, modulo `partitions`.
    fn partition_of_k(partitions: u64) -> Arc<dyn PhysicalExpr> {
        let hash: Arc<dyn PhysicalExpr> = Arc::new(HashExpr::new(
            vec![column("k", 0)],
            SeededRandomState::with_seed(0),
            "hash_repartition".to_string(),
        ));
        binary(
            hash,
            Operator::Modulo,
            lit(ScalarValue::UInt64(Some(partitions))),
        )
    }

    #[test]
    fn partitioned_filters_are_evaluated_by_partition() {
        let schema = schema();
        let partition = |p: u64| lit(ScalarValue::UInt64(Some(p)));
        let ids = (0..1000).step_by(3).map(|id| lit(id as i64)).collect();
        let branches = vec![
            (
                partition(0),
                binary(column("k", 0), Operator::Lt, lit(500i32)),
            ),
            (
                partition(2),
                in_list(column("Id", 1), ids, &false, &schema).unwrap(),
            ),
            (partition(3), lit(false)),
            // No row's partition is 7, and the first branch of 0 applies.
            (partition(7), lit(true)),
            (partition(0), lit(true)),
        ];
        let batch = batch(&schema, 2000);
        for otherwise in [None, Some(false), Some(true)] {
            let case: Arc<dyn PhysicalExpr> = Arc::new(
                CaseExpr::try_new(
                    Some(partition_of_k(4)),
                    branches.clone(),
                    otherwise.map(lit),
                )
                .unwrap(),
            );
            let routed = Routed::new(&case).expect("a partitioned join's filter");
            let expected = keeps(case.evaluate(&batch).unwrap(), batch.num_rows())
                .unwrap()
                .unwrap();
            assert_eq!(
                routed.evaluate(&batch).unwrap().unwrap(),
                expected,
                "{case}"
            );
            let kept = expected.count_set_bits();
            assert!(kept > 0 && kept < batch.num_rows(), "{case}: {kept}");
        }
        // A `CASE` over anything but DataFusion's routing hash is evaluated
        // as it is.
        let modulo = binary(column("Id", 1), Operator::Modulo, lit(4i64));
        let case: Arc<dyn PhysicalExpr> =
            Arc::new(CaseExpr::try_new(Some(modulo), vec![(lit(0i64), lit(true))], None).unwrap());
        assert!(Routed::new(&case).is_none());
    }

    #[tokio::test]
    async fn partitioned_joins_filters_are_routed() {
        // A partitioned join builds its table from multiples of 3 below 6,000
        // (about 500 keys a partition: a lookup in its table, not a list).
        let schema = schema();
        let source = |batch: RecordBatch| {
            let source =
                MemorySourceConfig::try_new_exec(&[vec![batch]], Arc::clone(&schema), None)
                    .unwrap();
            Arc::new(
                RepartitionExec::try_new(source, Partitioning::Hash(vec![column("k", 0)], 4))
                    .unwrap(),
            ) as Arc<dyn ExecutionPlan>
        };
        let build = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from_iter_values((0..2000).map(|i| i * 3))),
                Arc::new(Int64Array::from_iter_values(0..2000)),
            ],
        )
        .unwrap();
        let probe = batch(&schema, 8000);
        let filter = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![column("k", 0)],
            lit(true),
        ));
        let join = HashJoinExec::try_new(
            source(build),
            source(probe.clone()),
            vec![(column("k", 0), column("k", 0))],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )
        .unwrap()
        .with_dynamic_filter_expr(Arc::clone(&filter))
        .unwrap();
        let joined = collect(Arc::new(join), SessionContext::new().task_ctx())
            .await
            .unwrap();
        assert_eq!(
            joined.iter().map(RecordBatch::num_rows).sum::<usize>(),
            2000
        );
        let current = snapshot_physical_expr(filter).unwrap();
        let projected = Projected::new(&current).unwrap();
        assert!(
            matches!(projected.filter, Evaluator::Routed(_)),
            "{current}"
        );
        assert!(current.to_string().contains("hash_lookup"), "{current}");
        let routed = projected
            .evaluate(&probe, &Selection::all(probe.num_rows()))
            .unwrap()
            .unwrap();
        let expected = keeps(current.evaluate(&probe).unwrap(), probe.num_rows())
            .unwrap()
            .unwrap();
        assert_eq!(routed, expected);
        assert_eq!(expected.count_set_bits(), 2000);
    }

    #[test]
    fn filters_carry_what_the_operators_between_scan_and_join_spend() {
        // top: a partitioned join of A with (B join C), whose filter reaches
        // B through the inner join's build side and C through its probe
        // side; the inner join's filter reaches C directly.
        let schema = schema();
        let leaf = || {
            MemorySourceConfig::try_new_exec(&[vec![batch(&schema, 4)]], Arc::clone(&schema), None)
                .unwrap() as Arc<dyn ExecutionPlan>
        };
        let hashed = |input: Arc<dyn ExecutionPlan>| {
            Arc::new(
                RepartitionExec::try_new(input, Partitioning::Hash(vec![column("k", 0)], 4))
                    .unwrap(),
            ) as Arc<dyn ExecutionPlan>
        };
        let join = |build, probe, mode, filter: &Arc<DynamicFilterPhysicalExpr>| {
            Arc::new(
                HashJoinExec::try_new(
                    build,
                    probe,
                    vec![(column("k", 0), column("k", 0))],
                    None,
                    &JoinType::Inner,
                    Some(vec![2, 3]),
                    mode,
                    NullEquality::NullEqualsNothing,
                    false,
                )
                .unwrap()
                .with_dynamic_filter_expr(Arc::clone(filter))
                .unwrap(),
            ) as Arc<dyn ExecutionPlan>
        };
        let filter = || {
            Arc::new(DynamicFilterPhysicalExpr::new(
                vec![column("k", 0)],
                lit(true),
            ))
        };
        let (outer, inner) = (filter(), filter());
        let (a, b, c) = (leaf(), leaf(), leaf());
        let plan = join(
            hashed(Arc::clone(&a)),
            hashed(join(
                Arc::clone(&b),
                Arc::clone(&c),
                PartitionMode::CollectLeft,
                &inner,
            )),
            PartitionMode::Partitioned,
            &outer,
        );
        let mut seen = Vec::new();
        let carried = carry_down(plan, &HashMap::new(), &mut |leaf, carry| {
            let mut carry: Vec<(u64, f64)> = carry.iter().map(|(id, c)| (*id, *c)).collect();
            carry.sort_by_key(|(id, _)| *id);
            seen.push((Arc::as_ptr(leaf) as *const u8 as usize, carry));
            None
        })
        .unwrap();
        assert!(!carried.transformed);
        let at = |leaf: &Arc<dyn ExecutionPlan>| {
            let address = Arc::as_ptr(leaf) as *const u8 as usize;
            seen.iter()
                .find(|(seen, _)| *seen == address)
                .map(|(_, carry)| carry.clone())
                .unwrap()
        };
        let (outer, inner) = (
            outer.expression_id().unwrap(),
            inner.expression_id().unwrap(),
        );
        // The inner join outputs the probe side's two columns (12 bytes).
        let routed = carry::REPARTITION + carry::REPARTITION_BYTE * 12.0;
        assert!(at(&a).is_empty());
        assert_eq!(at(&b), [(outer, carry::BUILD + routed)]);
        let mut expected = vec![(outer, carry::PROBE + routed), (inner, 0.0)];
        expected.sort_by_key(|(id, _)| *id);
        assert_eq!(at(&c), expected);
    }

    #[test]
    fn live_filters_apply_their_value_on_each_batch() {
        let schema = schema();
        let k = column("k", 0);
        // A top-k bound that is not final: what it is when the scan opens
        // goes to Lance, and every later value applies to the batches.
        let filter = dynamic(
            binary(Arc::clone(&k), Operator::Lt, lit(900i32)),
            vec![Arc::clone(&k)],
            false,
        );
        let as_expr: Arc<dyn PhysicalExpr> = Arc::clone(&filter) as Arc<dyn PhysicalExpr>;
        let opened = open(&[Arc::clone(&as_expr)], &HashMap::new(), &schema).unwrap();
        assert_eq!(opened.lance.as_ref().unwrap().to_string(), "k < Int32(900)");
        assert!(opened.residual.is_empty());
        assert_eq!(opened.live.len(), 1);
        let mut residual = ResidualFilter::new(&opened, FilterMetrics::default()).unwrap();
        let (kept, removed) = residual.apply(batch(&schema, 1000)).unwrap();
        assert_eq!((kept.num_rows(), removed), (900, 100));
        filter
            .update(binary(Arc::clone(&k), Operator::Lt, lit(10i32)))
            .unwrap();
        // Live filters are never switched off, however much they keep.
        for _ in 0..3 {
            let (kept, removed) = residual.apply(batch(&schema, TRIAL_ROWS as usize)).unwrap();
            assert_eq!((kept.num_rows(), removed), (10, TRIAL_ROWS as usize - 10));
        }
    }
}
