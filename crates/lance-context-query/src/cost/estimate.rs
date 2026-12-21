//! Cardinality and size estimates of physical plan nodes.
//!
//! [`estimate_node`] estimates what one node produces from the estimates of
//! its children, bottom-up. Lance scans know their rows exactly (fragment
//! metadata, less deletions); everything a filter, join or aggregation does
//! to them is estimated with documented heuristics, because Lance keeps no
//! column statistics (distinct counts, value ranges) that would tell:
//!
//! - **Filters** keep a fraction of their input per conjunct: `=` 1/10,
//!   ranges 1/3 (a range on both sides of one column 1/4), `LIKE` 1/4,
//!   `IN (n values)` n/10 up to 1/2, `IS NULL` 1/20, other predicates 1/2;
//!   `OR` and `NOT` combine them as probabilities. A scan of a large table
//!   measures its pushed filter on a sample of the table instead (see
//!   [`crate::source::SampleConfig`]).
//! - **Equi-joins** are assumed to join a foreign key to a key: the side
//!   whose largest base table has fewer rows holds the key, and the join
//!   keeps every row of the other side whose key survived the key side's
//!   filters (`rows(foreign) * rows(key) / base rows(key)`). Semi and anti
//!   joins keep that fraction of their preserved side, or its complement;
//!   outer joins at least their preserved sides. Non-equi joins keep 1/10 of
//!   the Cartesian product.
//! - **Aggregations** without grouping produce one row; with grouping, the
//!   product of each key's guessed distinct count (from its type: two for a
//!   Boolean, 2,500 for a date, 1,000 for a string, every row for numbers
//!   and timestamps), at most their input.
//!
//! Each estimate carries its uncertainty as the spread `sigma` of a
//! log-normal error: the plausible range is `rows * e^(±sigma)`. Every
//! heuristic adds its own spread, and independent spreads add in
//! quadrature.

use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Schema};
use datafusion::common::JoinType;
use datafusion::logical_expr::{Expr, Operator};
use datafusion::physical_expr::expressions::{
    BinaryExpr, CastExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr, LikeExpr, Literal,
    NotExpr, TryCastExpr,
};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{
    CrossJoinExec, HashJoinExec, NestedLoopJoinExec, SortMergeJoinExec, SymmetricHashJoinExec,
};
use datafusion::physical_plan::placeholder_row::PlaceholderRowExec;
use datafusion::physical_plan::union::{InterleaveExec, UnionExec};
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};

use crate::source::LanceScanExec;

/// Spread of a guessed filter selectivity: within a factor of four.
pub const FILTER_SIGMA: f64 = std::f64::consts::LN_2 * 2.0;
/// Spread of a selectivity measured on a sample with at least
/// [`SAMPLE_MIN_MATCHES`] matching rows: within a factor of two, since the
/// sampled rows are the first of a few fragments, not random rows.
pub const SAMPLE_SIGMA: f64 = std::f64::consts::LN_2;
/// Matching rows below which a sampled selectivity keeps the spread of a
/// guess.
pub const SAMPLE_MIN_MATCHES: u64 = 10;
/// Spread of a join or grouping estimate made without distinct counts:
/// within a factor of ten.
pub const KEY_SIGMA: f64 = std::f64::consts::LN_10;
/// Spread of an operator the estimator does not know.
pub const UNKNOWN_SIGMA: f64 = std::f64::consts::LN_10;
/// Rows assumed for a leaf that reports none.
pub const UNKNOWN_LEAF_ROWS: f64 = 1_000_000.0;
/// Bytes assumed for a variable-width value (string, binary).
pub const VARIABLE_VALUE_BYTES: f64 = 24.0;

/// The heuristics an estimate depends on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct Basis {
    /// A filter's selectivity was guessed.
    pub guessed_selectivity: bool,
    /// A scan's filter selectivity was measured on a sample of its table.
    pub sampled_selectivity: bool,
    /// A join's output was estimated without key distinct counts.
    pub guessed_join: bool,
    /// A grouping's distinct count was guessed.
    pub guessed_groups: bool,
    /// Some input reported no row count, or an operator was unknown.
    pub unknown_input: bool,
}

impl Basis {
    pub(crate) fn union(self, other: Basis) -> Basis {
        Basis {
            guessed_selectivity: self.guessed_selectivity || other.guessed_selectivity,
            sampled_selectivity: self.sampled_selectivity || other.sampled_selectivity,
            guessed_join: self.guessed_join || other.guessed_join,
            guessed_groups: self.guessed_groups || other.guessed_groups,
            unknown_input: self.unknown_input || other.unknown_input,
        }
    }

    /// Whether the estimate involves no heuristic at all.
    pub fn is_exact(&self) -> bool {
        *self == Basis::default()
    }
}

/// What one plan node is estimated to produce.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeEstimate {
    /// Expected output rows.
    pub rows: f64,
    /// Log-normal spread of `rows` (0 for an exact count).
    pub sigma: f64,
    /// Expected output size in memory: rows times the row width.
    pub bytes: f64,
    /// Rows of the largest base table below the node, before filters. Joins
    /// use it to tell which side holds the key.
    pub base_rows: f64,
    pub basis: Basis,
}

impl NodeEstimate {
    /// An exact estimate of `rows` rows of `schema`.
    pub fn exact(rows: f64, schema: &Schema) -> Self {
        Self {
            rows,
            sigma: 0.0,
            bytes: rows * row_width(schema),
            base_rows: rows,
            basis: Basis::default(),
        }
    }

    /// An estimate for a node nothing is known about.
    pub fn unknown(schema: &Schema) -> Self {
        Self {
            rows: UNKNOWN_LEAF_ROWS,
            sigma: UNKNOWN_SIGMA * 2.0,
            bytes: UNKNOWN_LEAF_ROWS * row_width(schema),
            base_rows: UNKNOWN_LEAF_ROWS,
            basis: Basis {
                unknown_input: true,
                ..Default::default()
            },
        }
    }

    /// The low and high ends of the plausible range of `rows`.
    pub fn rows_range(&self) -> (f64, f64) {
        (
            self.rows * (-self.sigma).exp(),
            self.rows * self.sigma.exp(),
        )
    }

    /// The same estimate for a different row count and schema.
    fn with_rows(&self, rows: f64, schema: &Schema) -> Self {
        let rows = rows.max(0.0);
        Self {
            rows,
            bytes: rows * row_width(schema),
            ..self.clone()
        }
    }

    fn widened(mut self, sigma: f64) -> Self {
        self.sigma = combine_sigma(self.sigma, sigma);
        self
    }

    /// The same estimate for `fraction` of its rows, a fraction with its
    /// own spread `sigma`.
    pub(crate) fn keeping(&self, fraction: f64, sigma: f64) -> Self {
        let fraction = fraction.clamp(0.0, 1.0);
        Self {
            rows: self.rows * fraction,
            bytes: self.bytes * fraction,
            ..self.clone()
        }
        .widened(sigma)
    }

    /// This estimate, at most `bound` at `z` (spreads from the expected
    /// value): when its spread would take it past `bound` there, the spread
    /// is narrowed to reach it. For a part of `bound`'s rows, which a wide
    /// spread can otherwise take past all of them.
    pub(crate) fn at_most(self, bound: &Self, z: f64) -> Self {
        let at = |estimate: &Self| estimate.rows * (z * estimate.sigma).exp();
        if z <= 0.0 || self.rows <= 0.0 || at(&self) <= at(bound) {
            return self;
        }
        let sigma = bound.sigma + (bound.rows / self.rows).ln() / z;
        Self {
            sigma: sigma.max(0.0),
            ..self
        }
    }
}

/// Two independent log-normal spreads combined.
pub fn combine_sigma(a: f64, b: f64) -> f64 {
    (a * a + b * b).sqrt()
}

/// Estimated bytes of one row of `schema` in memory.
pub fn row_width(schema: &Schema) -> f64 {
    schema
        .fields()
        .iter()
        .map(|field| value_width(field.data_type()))
        .sum::<f64>()
        .max(1.0)
}

fn value_width(data_type: &DataType) -> f64 {
    match data_type {
        DataType::Null => 0.0,
        DataType::Boolean => 1.0,
        DataType::Utf8 | DataType::Binary => 4.0 + VARIABLE_VALUE_BYTES,
        DataType::LargeUtf8 | DataType::LargeBinary => 8.0 + VARIABLE_VALUE_BYTES,
        DataType::Utf8View | DataType::BinaryView => 16.0 + VARIABLE_VALUE_BYTES,
        DataType::Dictionary(key, value) => value_width(key) + value_width(value) / 8.0,
        DataType::List(field) | DataType::LargeList(field) | DataType::ListView(field) => {
            8.0 + 4.0 * value_width(field.data_type())
        }
        DataType::FixedSizeList(field, size) => *size as f64 * value_width(field.data_type()),
        DataType::Struct(fields) => fields.iter().map(|f| value_width(f.data_type())).sum(),
        DataType::Map(field, _) => 8.0 + 4.0 * value_width(field.data_type()),
        other => other.primitive_width().map_or(16.0, |width| width as f64),
    }
}

/// Estimate what `node` produces, given the estimates of its children in
/// the order of `node.children()`.
pub fn estimate_node(node: &dyn ExecutionPlan, children: &[NodeEstimate]) -> NodeEstimate {
    let schema = node.schema();
    let estimate = estimate_inner(node, children, &schema);
    // Every node with a fetch stops at it, whatever it is.
    match node.fetch() {
        Some(fetch) if (fetch as f64) < estimate.rows => {
            let mut capped = estimate.with_rows(fetch as f64, &schema);
            capped.sigma = 0.0_f64.max(capped.sigma.min(estimate.sigma));
            capped
        }
        _ => estimate,
    }
}

fn estimate_inner(
    node: &dyn ExecutionPlan,
    children: &[NodeEstimate],
    schema: &Schema,
) -> NodeEstimate {
    if let Some(scan) = node.downcast_ref::<LanceScanExec>() {
        return scan_estimate(scan, schema);
    }
    if node.downcast_ref::<EmptyExec>().is_some() {
        return NodeEstimate::exact(0.0, schema);
    }
    if node.downcast_ref::<PlaceholderRowExec>().is_some() {
        return NodeEstimate::exact(1.0, schema);
    }
    if let Some(filter) = node.downcast_ref::<FilterExec>() {
        let input = first(children, schema);
        let (selectivity, guessed) = physical_selectivity(filter.predicate().as_ref());
        let mut estimate = input.with_rows(input.rows * selectivity, schema);
        if guessed {
            estimate = estimate.widened(FILTER_SIGMA);
            estimate.basis.guessed_selectivity = true;
        }
        return estimate;
    }
    if let Some(aggregate) = node.downcast_ref::<AggregateExec>() {
        return aggregate_estimate(aggregate, first(children, schema), schema);
    }
    if let Some(join) = node.downcast_ref::<HashJoinExec>() {
        return equi_join(*join.join_type(), join.filter().is_some(), children, schema);
    }
    if let Some(join) = node.downcast_ref::<SortMergeJoinExec>() {
        return equi_join(join.join_type(), join.filter().is_some(), children, schema);
    }
    if let Some(join) = node.downcast_ref::<SymmetricHashJoinExec>() {
        return equi_join(*join.join_type(), join.filter().is_some(), children, schema);
    }
    if let Some(join) = node.downcast_ref::<NestedLoopJoinExec>() {
        return product_join(*join.join_type(), join.filter().is_some(), children, schema);
    }
    if node.downcast_ref::<CrossJoinExec>().is_some() {
        return product_join(JoinType::Inner, false, children, schema);
    }
    if node.downcast_ref::<UnionExec>().is_some() || node.downcast_ref::<InterleaveExec>().is_some()
    {
        return union_estimate(children, schema);
    }
    match children {
        // Leaves the estimator does not know: their own statistics, if any.
        [] => leaf_estimate(node, schema),
        // Repartitioning, coalescing, sorting, projecting, windows and
        // other single-input operators keep their input rows.
        [input] => input.with_rows(input.rows, schema),
        _ => {
            let mut estimate = union_estimate(children, schema).widened(UNKNOWN_SIGMA);
            estimate.basis.unknown_input = true;
            estimate
        }
    }
}

fn first(children: &[NodeEstimate], schema: &Schema) -> NodeEstimate {
    children
        .first()
        .cloned()
        .unwrap_or_else(|| NodeEstimate::unknown(schema))
}

fn leaf_estimate(node: &dyn ExecutionPlan, schema: &Schema) -> NodeEstimate {
    let rows = node
        .partition_statistics(None)
        .ok()
        .and_then(|statistics| statistics.num_rows.get_value().copied());
    match rows {
        Some(rows) => NodeEstimate::exact(rows as f64, schema),
        None => NodeEstimate::unknown(schema),
    }
}

fn scan_estimate(scan: &LanceScanExec, schema: &Schema) -> NodeEstimate {
    let spec = scan.spec();
    let Some(base) = scan.work().and_then(|work| work.rows()) else {
        return NodeEstimate::unknown(schema);
    };
    let base = base as f64;
    let mut estimate = NodeEstimate::exact(base, schema);
    if let Some(filter) = &spec.filter {
        let sample = scan.work().and_then(|work| work.filter_sample);
        if let Some(sample) = sample {
            estimate = estimate.with_rows(base * sample.selectivity(), schema);
            estimate = estimate.widened(if sample.matched >= SAMPLE_MIN_MATCHES {
                SAMPLE_SIGMA
            } else {
                FILTER_SIGMA
            });
            estimate.basis.sampled_selectivity = true;
        } else {
            let (selectivity, guessed) = logical_selectivity(filter);
            estimate = estimate.with_rows(base * selectivity, schema);
            if guessed {
                estimate = estimate.widened(FILTER_SIGMA);
                estimate.basis.guessed_selectivity = true;
            }
        }
    }
    if let Some(limit) = spec.limit {
        // Every partition stops at the limit.
        let partitions = spec
            .partitions
            .iter()
            .filter(|p| !p.is_empty())
            .count()
            .max(1);
        let bound = (limit * partitions) as f64;
        if bound < estimate.rows {
            estimate = estimate.with_rows(bound, schema);
        }
    }
    estimate
}

fn union_estimate(children: &[NodeEstimate], schema: &Schema) -> NodeEstimate {
    let rows: f64 = children.iter().map(|c| c.rows).sum();
    let sigma = children.iter().map(|c| c.sigma).fold(0.0, f64::max);
    let base_rows = children.iter().map(|c| c.base_rows).fold(0.0, f64::max);
    let basis = children
        .iter()
        .fold(Basis::default(), |basis, c| basis.union(c.basis));
    NodeEstimate {
        rows,
        sigma,
        bytes: rows * row_width(schema),
        base_rows,
        basis,
    }
}

/// The fraction of a key side's base table that survives below the join,
/// in `[0, 1]`.
fn surviving_fraction(side: &NodeEstimate) -> f64 {
    if side.base_rows <= 0.0 {
        return 0.0;
    }
    (side.rows / side.base_rows).clamp(0.0, 1.0)
}

/// The fraction of the rows of a scan of a table of `base_rows` rows that a
/// hash join's runtime filter keeps, the join's build side estimated as
/// `build`: as an equi-join keeps of its other side, the rows whose key
/// survived the build side's filters when the build side holds the key (its
/// largest table is the smaller), at most a row per build row when the
/// scan's table holds it, and every row when neither does.
pub(crate) fn runtime_filter_kept(build: &NodeEstimate, base_rows: f64) -> f64 {
    if build.base_rows < base_rows {
        surviving_fraction(build)
    } else if build.base_rows > base_rows {
        (build.rows / base_rows.max(1.0)).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// The rows an inner join of `left` and `right` on equal keys is estimated
/// to produce, before any other condition: the side with the smaller base
/// table holds the key (a foreign key joined to a key), so each row of the
/// other side finds the one partner that survived below the join; equal
/// base tables (a self-join) have no key side.
pub(crate) fn inner_join_rows(left: &NodeEstimate, right: &NodeEstimate) -> f64 {
    if right.base_rows < left.base_rows {
        left.rows * surviving_fraction(right)
    } else if left.base_rows < right.base_rows {
        right.rows * surviving_fraction(left)
    } else {
        left.rows.max(right.rows)
    }
}

fn equi_join(
    join_type: JoinType,
    filtered: bool,
    children: &[NodeEstimate],
    schema: &Schema,
) -> NodeEstimate {
    let [left, right] = children else {
        return NodeEstimate::unknown(schema);
    };
    // The side with the smaller base table holds the key (a foreign key
    // joined to a key); equal base tables (a self-join) have no key side.
    let key_side_is_right = right.base_rows < left.base_rows;
    let key_side_is_left = left.base_rows < right.base_rows;
    let inner = inner_join_rows(left, right);
    // The fraction of each side that finds a partner.
    let left_matched = if key_side_is_right {
        surviving_fraction(right)
    } else if key_side_is_left {
        (right.rows / left.base_rows.max(1.0)).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let right_matched = if key_side_is_left {
        surviving_fraction(left)
    } else if key_side_is_right {
        (left.rows / right.base_rows.max(1.0)).clamp(0.0, 1.0)
    } else {
        0.5
    };
    // A residual filter on the join keeps half of what the keys matched.
    let filter = if filtered { 0.5 } else { 1.0 };
    let rows = match join_type {
        JoinType::Inner => inner * filter,
        JoinType::Left => (inner * filter).max(left.rows),
        JoinType::Right => (inner * filter).max(right.rows),
        JoinType::Full => (inner * filter).max(left.rows).max(right.rows),
        JoinType::LeftSemi => left.rows * left_matched * filter,
        JoinType::RightSemi => right.rows * right_matched * filter,
        JoinType::LeftAnti => left.rows * (1.0 - left_matched * filter),
        JoinType::RightAnti => right.rows * (1.0 - right_matched * filter),
        JoinType::LeftMark => left.rows,
        JoinType::RightMark => right.rows,
    };
    joined(rows, left, right, schema, KEY_SIGMA)
}

fn product_join(
    join_type: JoinType,
    filtered: bool,
    children: &[NodeEstimate],
    schema: &Schema,
) -> NodeEstimate {
    let [left, right] = children else {
        return NodeEstimate::unknown(schema);
    };
    let fraction = if filtered { 0.1 } else { 1.0 };
    let product = left.rows * right.rows * fraction;
    let rows = match join_type {
        JoinType::Inner => product,
        JoinType::Left => product.max(left.rows),
        JoinType::Right => product.max(right.rows),
        JoinType::Full => product.max(left.rows).max(right.rows),
        JoinType::LeftSemi | JoinType::LeftAnti | JoinType::LeftMark => {
            left.rows * if filtered { 0.5 } else { 1.0 }
        }
        JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark => {
            right.rows * if filtered { 0.5 } else { 1.0 }
        }
    };
    let sigma = if filtered { KEY_SIGMA } else { 0.0 };
    joined(rows, left, right, schema, sigma)
}

fn joined(
    rows: f64,
    left: &NodeEstimate,
    right: &NodeEstimate,
    schema: &Schema,
    own_sigma: f64,
) -> NodeEstimate {
    let rows = rows.max(0.0);
    let sigma = combine_sigma(combine_sigma(left.sigma, right.sigma), own_sigma);
    let mut basis = left.basis.union(right.basis);
    if own_sigma > 0.0 {
        basis.guessed_join = true;
    }
    NodeEstimate {
        rows,
        sigma,
        bytes: rows * row_width(schema),
        base_rows: left.base_rows.max(right.base_rows),
        basis,
    }
}

fn aggregate_estimate(
    aggregate: &AggregateExec,
    input: NodeEstimate,
    schema: &Schema,
) -> NodeEstimate {
    let group_by = aggregate.group_expr();
    let partitions = aggregate
        .input()
        .output_partitioning()
        .partition_count()
        .max(1) as f64;
    let partial = matches!(aggregate.mode(), AggregateMode::Partial);
    if group_by.is_empty() {
        let rows = if partial { partitions } else { 1.0 };
        let mut estimate = input.with_rows(rows, schema);
        estimate.sigma = 0.0;
        return estimate;
    }
    let input_schema = aggregate.input_schema();
    let mut groups = 1.0_f64;
    for (expr, _) in group_by.expr() {
        groups *= distinct_guess(expr.as_ref(), &input_schema, &input);
        if groups >= input.rows {
            break;
        }
    }
    let sets = group_by.groups().len().max(1) as f64;
    let groups = (groups * sets)
        .min(input.rows * sets)
        .max(1.0_f64.min(input.rows));
    let rows = if partial {
        (groups * partitions).min(input.rows)
    } else {
        groups
    };
    let mut estimate = input.with_rows(rows, schema).widened(KEY_SIGMA);
    estimate.basis.guessed_groups = true;
    estimate
}

/// Guessed distinct values of a grouping key, from its type.
fn distinct_guess(expr: &dyn PhysicalExpr, input_schema: &Schema, input: &NodeEstimate) -> f64 {
    let every_row = input.rows.max(1.0);
    // Derived values (a year of a date, say) have few distinct values.
    if expr.downcast_ref::<ScalarFunctionExpr>().is_some() {
        return 100.0_f64.min(every_row);
    }
    let Ok(data_type) = expr.data_type(input_schema) else {
        return every_row;
    };
    let guess = match data_type {
        DataType::Boolean => 2.0,
        DataType::Int8 | DataType::UInt8 => 256.0,
        DataType::Int16 | DataType::UInt16 => 1_000.0,
        DataType::Date32 | DataType::Date64 => 2_500.0,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Dictionary(_, _) => {
            1_000.0
        }
        _ => every_row,
    };
    guess.min(every_row)
}

/// The selectivity of a physical predicate, and whether it was guessed.
pub fn physical_selectivity(predicate: &dyn PhysicalExpr) -> (f64, bool) {
    if let Some(literal) = predicate.downcast_ref::<Literal>() {
        return match literal.value() {
            datafusion::common::ScalarValue::Boolean(Some(true)) => (1.0, false),
            datafusion::common::ScalarValue::Boolean(_) => (0.0, false),
            _ => (0.5, true),
        };
    }
    if let Some(binary) = predicate.downcast_ref::<BinaryExpr>() {
        let op = *binary.op();
        return match op {
            Operator::And => {
                let left = physical_selectivity(binary.left().as_ref());
                let right = physical_selectivity(binary.right().as_ref());
                if physical_range_pair(binary) {
                    (0.25, true)
                } else {
                    (left.0 * right.0, left.1 || right.1)
                }
            }
            Operator::Or => {
                let left = physical_selectivity(binary.left().as_ref());
                let right = physical_selectivity(binary.right().as_ref());
                (left.0 + right.0 - left.0 * right.0, left.1 || right.1)
            }
            other => (comparison_selectivity(other), true),
        };
    }
    if let Some(not) = predicate.downcast_ref::<NotExpr>() {
        let (inner, guessed) = physical_selectivity(not.arg().as_ref());
        return (1.0 - inner, guessed);
    }
    if let Some(like) = predicate.downcast_ref::<LikeExpr>() {
        return (if like.negated() { 0.75 } else { 0.25 }, true);
    }
    if let Some(in_list) = predicate.downcast_ref::<InListExpr>() {
        let fraction = (in_list.list().len() as f64 * 0.1).min(0.5);
        return (
            if in_list.negated() {
                1.0 - fraction
            } else {
                fraction
            },
            true,
        );
    }
    if predicate.downcast_ref::<IsNullExpr>().is_some() {
        return (0.05, true);
    }
    if predicate.downcast_ref::<IsNotNullExpr>().is_some() {
        return (0.95, true);
    }
    if let Some(cast) = predicate.downcast_ref::<CastExpr>() {
        return physical_selectivity(cast.expr().as_ref());
    }
    if let Some(cast) = predicate.downcast_ref::<TryCastExpr>() {
        return physical_selectivity(cast.expr().as_ref());
    }
    (0.5, true)
}

/// Whether an `AND` bounds one column from both sides (`a >= x AND a < y`).
fn physical_range_pair(and: &BinaryExpr) -> bool {
    fn bound_column(expr: &Arc<dyn PhysicalExpr>) -> Option<(usize, bool)> {
        let binary = expr.downcast_ref::<BinaryExpr>()?;
        let lower = match binary.op() {
            Operator::Gt | Operator::GtEq => true,
            Operator::Lt | Operator::LtEq => false,
            _ => return None,
        };
        let column = binary.left().downcast_ref::<Column>()?;
        binary.right().downcast_ref::<Literal>()?;
        Some((column.index(), lower))
    }
    match (bound_column(and.left()), bound_column(and.right())) {
        (Some((a, lower_a)), Some((b, lower_b))) => a == b && lower_a != lower_b,
        _ => false,
    }
}

fn comparison_selectivity(op: Operator) -> f64 {
    match op {
        Operator::Eq | Operator::IsNotDistinctFrom => 0.1,
        Operator::NotEq | Operator::IsDistinctFrom => 0.9,
        Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq => 1.0 / 3.0,
        Operator::LikeMatch
        | Operator::ILikeMatch
        | Operator::RegexMatch
        | Operator::RegexIMatch => 0.25,
        Operator::NotLikeMatch
        | Operator::NotILikeMatch
        | Operator::RegexNotMatch
        | Operator::RegexNotIMatch => 0.75,
        _ => 0.5,
    }
}

/// The selectivity of a logical predicate (a scan's pushed filter), and
/// whether it was guessed. Same heuristics as [`physical_selectivity`].
pub fn logical_selectivity(predicate: &Expr) -> (f64, bool) {
    match predicate {
        Expr::Literal(datafusion::common::ScalarValue::Boolean(Some(true)), _) => (1.0, false),
        Expr::Literal(datafusion::common::ScalarValue::Boolean(_), _) => (0.0, false),
        Expr::BinaryExpr(binary) => match binary.op {
            Operator::And => {
                if logical_range_pair(&binary.left, &binary.right) {
                    return (0.25, true);
                }
                let left = logical_selectivity(&binary.left);
                let right = logical_selectivity(&binary.right);
                (left.0 * right.0, left.1 || right.1)
            }
            Operator::Or => {
                let left = logical_selectivity(&binary.left);
                let right = logical_selectivity(&binary.right);
                (left.0 + right.0 - left.0 * right.0, left.1 || right.1)
            }
            op => (comparison_selectivity(op), true),
        },
        Expr::Between(between) => (if between.negated { 0.75 } else { 0.25 }, true),
        Expr::Not(inner) => {
            let (selectivity, guessed) = logical_selectivity(inner);
            (1.0 - selectivity, guessed)
        }
        Expr::Like(like) | Expr::SimilarTo(like) => (if like.negated { 0.75 } else { 0.25 }, true),
        Expr::InList(in_list) => {
            let fraction = (in_list.list.len() as f64 * 0.1).min(0.5);
            (
                if in_list.negated {
                    1.0 - fraction
                } else {
                    fraction
                },
                true,
            )
        }
        Expr::IsNull(_) => (0.05, true),
        Expr::IsNotNull(_) => (0.95, true),
        Expr::IsTrue(_) | Expr::IsNotFalse(_) => (0.5, true),
        Expr::Cast(cast) => logical_selectivity(&cast.expr),
        Expr::TryCast(cast) => logical_selectivity(&cast.expr),
        Expr::Alias(alias) => logical_selectivity(&alias.expr),
        _ => (0.5, true),
    }
}

fn logical_range_pair(left: &Expr, right: &Expr) -> bool {
    fn bound_column(expr: &Expr) -> Option<(&datafusion::common::Column, bool)> {
        let Expr::BinaryExpr(binary) = expr else {
            return None;
        };
        let lower = match binary.op {
            Operator::Gt | Operator::GtEq => true,
            Operator::Lt | Operator::LtEq => false,
            _ => return None,
        };
        let (Expr::Column(column), Expr::Literal(..)) = (&*binary.left, &*binary.right) else {
            return None;
        };
        Some((column, lower))
    }
    match (bound_column(left), bound_column(right)) {
        (Some((a, lower_a)), Some((b, lower_b))) => a == b && lower_a != lower_b,
        _ => false,
    }
}

/// Estimates of every node of `plan`, bottom-up, keyed by the node's
/// position in a pre-order walk (the order `apply` visits nodes).
pub fn estimate_plan(plan: &Arc<dyn ExecutionPlan>) -> Vec<(Arc<dyn ExecutionPlan>, NodeEstimate)> {
    fn walk(
        node: &Arc<dyn ExecutionPlan>,
        out: &mut Vec<(Arc<dyn ExecutionPlan>, NodeEstimate)>,
    ) -> NodeEstimate {
        let index = out.len();
        // Reserve the node's slot so the list is in pre-order.
        out.push((Arc::clone(node), NodeEstimate::unknown(&node.schema())));
        let children: Vec<NodeEstimate> = node
            .children()
            .into_iter()
            .map(|child| walk(child, out))
            .collect();
        let estimate = estimate_node(node.as_ref(), &children);
        out[index].1 = estimate.clone();
        estimate
    }
    let mut out = Vec::new();
    walk(plan, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::datatypes::Field;
    use datafusion::logical_expr::{col, lit};

    fn schema() -> Schema {
        Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("s", DataType::Utf8, true),
        ])
    }

    #[test]
    fn widths_follow_the_types() {
        assert_eq!(row_width(&schema()), 8.0 + 4.0 + VARIABLE_VALUE_BYTES);
        let empty = Schema::empty();
        assert_eq!(row_width(&empty), 1.0);
    }

    #[test]
    fn logical_filters_combine_their_conjuncts() {
        let (eq, guessed) = logical_selectivity(&col("k").eq(lit(3)));
        assert!(guessed);
        assert!((eq - 0.1).abs() < 1e-9);
        let (and, _) = logical_selectivity(&col("k").eq(lit(3)).and(col("s").is_null()));
        assert!((and - 0.1 * 0.05).abs() < 1e-9);
        let (or, _) = logical_selectivity(&col("k").eq(lit(3)).or(col("k").eq(lit(4))));
        assert!((or - (0.1 + 0.1 - 0.01)).abs() < 1e-9);
        // A range on both sides of one column is one predicate.
        let (range, _) = logical_selectivity(&col("k").gt_eq(lit(1)).and(col("k").lt(lit(9))));
        assert!((range - 0.25).abs() < 1e-9);
        let (not, _) = logical_selectivity(&Expr::Not(Box::new(col("k").eq(lit(3)))));
        assert!((not - 0.9).abs() < 1e-9);
        assert_eq!(logical_selectivity(&lit(true)), (1.0, false));
    }

    #[test]
    fn foreign_keys_keep_the_rows_whose_key_survived() {
        let schema = schema();
        // 1,000 keys of which 100 survive a filter, joined to 60,000 rows.
        let keys = NodeEstimate {
            rows: 100.0,
            sigma: FILTER_SIGMA,
            bytes: 0.0,
            base_rows: 1_000.0,
            basis: Basis::default(),
        };
        let facts = NodeEstimate::exact(60_000.0, &schema);
        let inner = equi_join(
            JoinType::Inner,
            false,
            &[facts.clone(), keys.clone()],
            &schema,
        );
        assert!((inner.rows - 6_000.0).abs() < 1e-6, "{inner:?}");
        assert!(inner.basis.guessed_join);
        assert!(inner.sigma > FILTER_SIGMA);
        // Sides do not matter.
        let swapped = equi_join(
            JoinType::Inner,
            false,
            &[keys.clone(), facts.clone()],
            &schema,
        );
        assert!((swapped.rows - inner.rows).abs() < 1e-6);
        // Semi and anti joins split the preserved side.
        let semi = equi_join(
            JoinType::LeftSemi,
            false,
            &[facts.clone(), keys.clone()],
            &schema,
        );
        let anti = equi_join(
            JoinType::LeftAnti,
            false,
            &[facts.clone(), keys.clone()],
            &schema,
        );
        assert!((semi.rows + anti.rows - 60_000.0).abs() < 1e-6);
        // Outer joins keep their preserved side.
        let left = equi_join(JoinType::Left, false, &[facts.clone(), keys], &schema);
        assert!((left.rows - 60_000.0).abs() < 1e-6);
    }

    #[test]
    fn runtime_filters_keep_what_their_join_would() {
        // 100 of a 1,000-row key table's rows survive its filters.
        let keys = NodeEstimate {
            rows: 100.0,
            sigma: FILTER_SIGMA,
            bytes: 0.0,
            base_rows: 1_000.0,
            basis: Basis::default(),
        };
        // A scan of a larger table keeps the rows whose keys survived.
        assert!((runtime_filter_kept(&keys, 60_000.0) - 0.1).abs() < 1e-12);
        // A scan of the smaller table that holds the key keeps at most a row
        // per build row; of the same table, every row.
        assert!((runtime_filter_kept(&keys, 400.0) - 0.25).abs() < 1e-12);
        assert!((runtime_filter_kept(&keys, 50.0) - 1.0).abs() < 1e-12);
        assert_eq!(runtime_filter_kept(&keys, 1_000.0), 1.0);
        // The kept rows carry the fraction's spread with the scan's own.
        let scan = NodeEstimate::exact(60_000.0, &schema());
        let kept = scan.keeping(0.1, keys.sigma);
        assert!((kept.rows - 6_000.0).abs() < 1e-9, "{kept:?}");
        assert!((kept.bytes - scan.bytes * 0.1).abs() < 1e-9);
        assert_eq!(kept.base_rows, scan.base_rows);
        assert!((kept.sigma - FILTER_SIGMA).abs() < 1e-12);
        assert_eq!(scan.keeping(2.0, 0.0), scan);
    }

    #[test]
    fn kept_rows_never_exceed_the_rows_they_are_kept_from() {
        let scan = NodeEstimate::exact(60_000.0, &schema());
        // A third of the rows, with a spread of four times either way: the
        // upper end would be 4/3 of the scan.
        let kept = scan.keeping(1.0 / 3.0, FILTER_SIGMA);
        let high = |estimate: &NodeEstimate| estimate.rows * estimate.sigma.exp();
        assert!(high(&kept) > scan.rows);
        let capped = kept.clone().at_most(&scan, 1.0);
        assert!((high(&capped) - scan.rows).abs() < 1e-6, "{capped:?}");
        assert!((capped.rows - kept.rows).abs() < 1e-9);
        // The expected value and the lower end stay.
        assert_eq!(kept.clone().at_most(&scan, 0.0), kept);
        assert_eq!(kept.clone().at_most(&scan, -1.0), kept);
        // A tenth stays within the scan at its upper end.
        let tenth = scan.keeping(0.1, FILTER_SIGMA);
        assert_eq!(tenth.clone().at_most(&scan, 1.0), tenth);
    }

    #[test]
    fn uncertainty_adds_in_quadrature() {
        assert!((combine_sigma(3.0, 4.0) - 5.0).abs() < 1e-12);
        let estimate = NodeEstimate::exact(100.0, &schema()).widened(FILTER_SIGMA);
        let (low, high) = estimate.rows_range();
        assert!((low - 25.0).abs() < 1e-9 && (high - 400.0).abs() < 1e-9);
    }
}
