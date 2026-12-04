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
//! evaluated on each batch the scan returns, until it proves to keep almost
//! every row; a filter that is not complete yet is evaluated on each batch
//! as it stands then. Every value a runtime filter takes only removes rows
//! the operator that built it would discard, so a scan may apply all, some
//! or none of them, at any time.
//!
//! The exception is a hash join whose result depends on probe rows with
//! NULL keys, which DataFusion 54 filters as it does any other:
//! [`NullEqualJoinFilters`] takes those joins' filters off the scans. Scans
//! therefore take runtime filters only in sessions that ask for them with
//! [`RuntimeFilterOptions`] and run that rule, as the query engine's do; in
//! any other DataFusion session (whose dynamic filters are on by default)
//! they take none.

use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{Array, BooleanArray, RecordBatch};
use arrow_schema::{DataType, SchemaRef};
use datafusion::arrow::compute::{and, filter_record_batch};
use datafusion::common::extensions_options;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column as LogicalColumn, NullEquality, Result, ScalarValue};
use datafusion::config::{ConfigExtension, ConfigOptions};
use datafusion::logical_expr::{Expr, Operator};
use datafusion::physical_expr::expressions::{
    BinaryExpr, Column, DynamicFilterPhysicalExpr, InListExpr, Literal,
};
use datafusion::physical_expr::{split_conjunction, PhysicalExpr};
use datafusion::physical_expr_common::physical_expr::snapshot_physical_expr;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::joins::HashJoinExec;
use datafusion::physical_plan::{ColumnarValue, ExecutionPlan};
use futures::FutureExt;

use super::LanceScanExec;

extensions_options! {
    /// Whether Lance scans take the runtime filters operators above them
    /// push down. Only a session that also runs [`NullEqualJoinFilters`]
    /// may turn it on.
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

/// Rows a scan partition evaluates the residual parts of complete runtime
/// filters on before it judges whether they are worth evaluating.
const TRIAL_ROWS: usize = 65_536;

/// Residual filters keeping more than this share of the trial rows are
/// dropped for the rest of the partition: they cost more than they save.
const KEEP_LIMIT: f64 = 0.9;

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
    /// returns.
    pub residual: Vec<Arc<dyn PhysicalExpr>>,
    /// The filters that are not complete yet, evaluated on each batch as
    /// they stand then.
    pub live: Vec<Arc<dyn PhysicalExpr>>,
    /// A filter is constantly false (the join's build side is empty): the
    /// scan returns no rows.
    pub empty: bool,
}

/// Take the current value of each runtime filter apart.
pub(crate) fn open(filters: &[Arc<dyn PhysicalExpr>], schema: &SchemaRef) -> Result<OpenedFilters> {
    let mut opened = OpenedFilters::default();
    for filter in filters {
        let complete = complete(filter);
        let current = snapshot_physical_expr(Arc::clone(filter))?;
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
                None if complete => opened.residual.push(Arc::clone(conjunct)),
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
/// constants. Anything else stays residual.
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

/// Evaluates the runtime filters Lance does not on a scan partition's
/// batches: the residual parts of complete filters until they prove not to
/// be worth it, and the filters that are not complete yet as they stand.
#[derive(Debug)]
pub(crate) struct ResidualFilter {
    residual: Vec<Arc<dyn PhysicalExpr>>,
    live: Vec<Arc<dyn PhysicalExpr>>,
    evaluated: usize,
    kept: usize,
}

impl ResidualFilter {
    pub fn new(opened: &OpenedFilters) -> Self {
        Self {
            residual: opened.residual.clone(),
            live: opened.live.clone(),
            evaluated: 0,
            kept: 0,
        }
    }

    /// The batch without the rows a filter rejects; the number removed.
    pub fn apply(&mut self, batch: RecordBatch) -> Result<(RecordBatch, usize)> {
        let rows = batch.num_rows();
        if rows == 0 || (self.residual.is_empty() && self.live.is_empty()) {
            return Ok((batch, 0));
        }
        let residual = match mask(&self.residual, &batch)? {
            Some(Mask::Rows(mask)) => {
                self.evaluated += rows;
                self.kept += mask.true_count();
                if self.evaluated >= TRIAL_ROWS
                    && self.kept as f64 > KEEP_LIMIT * self.evaluated as f64
                {
                    self.residual.clear();
                }
                Some(mask)
            }
            Some(Mask::NotPredicate) => {
                // Not a predicate after all: leave the rows to the operators.
                self.residual.clear();
                None
            }
            None => None,
        };
        let mut live = Vec::with_capacity(self.live.len());
        for filter in &self.live {
            let current = snapshot_physical_expr(Arc::clone(filter))?;
            if constant(&current) != Some(true) {
                live.push(current);
            }
        }
        let live = match mask(&live, &batch)? {
            Some(Mask::Rows(mask)) => Some(mask),
            Some(Mask::NotPredicate) => {
                self.live.clear();
                None
            }
            None => None,
        };
        let mask = match (residual, live) {
            (Some(residual), Some(live)) => and(&residual, &live)?,
            (Some(mask), None) | (None, Some(mask)) => mask,
            (None, None) => return Ok((batch, 0)),
        };
        let filtered = filter_record_batch(&batch, &mask)?;
        let removed = rows - filtered.num_rows();
        Ok((filtered, removed))
    }
}

/// The rows a set of filters keeps.
enum Mask {
    Rows(BooleanArray),
    /// A filter does not evaluate to booleans.
    NotPredicate,
}

fn mask(filters: &[Arc<dyn PhysicalExpr>], batch: &RecordBatch) -> Result<Option<Mask>> {
    let mut mask: Option<BooleanArray> = None;
    for filter in filters {
        let values = match filter.evaluate(batch)? {
            ColumnarValue::Array(array) => array,
            ColumnarValue::Scalar(scalar) => scalar.to_array_of_size(batch.num_rows())?,
        };
        let Some(values) = values.as_any().downcast_ref::<BooleanArray>() else {
            return Ok(Some(Mask::NotPredicate));
        };
        mask = Some(match mask {
            None => values.clone(),
            Some(mask) => and(&mask, values)?,
        });
    }
    Ok(mask.map(Mask::Rows))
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

#[cfg(test)]
mod tests {
    use arrow_array::{Int32Array, Int64Array};
    use arrow_schema::{Field, Schema};
    use datafusion::physical_expr::expressions::{in_list, lit};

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
        let opened = open(&[filter], &schema).unwrap();
        assert!(!opened.empty && opened.live.is_empty());
        assert_eq!(
            opened.lance.as_ref().unwrap().to_string(),
            "k >= Int32(3) AND k <= Int32(9) AND Id IN ([Int64(4), Int64(7)])"
        );
        assert_eq!(opened.residual.len(), 2);
        assert_eq!(opened.residual[0].to_string(), other_type.to_string());
        assert_eq!(opened.residual[1].to_string(), arithmetic.to_string());
    }

    #[test]
    fn constant_filters_and_foreign_columns() {
        let schema = schema();
        let k = column("k", 0);
        // An empty build side: nothing can match.
        let empty: Arc<dyn PhysicalExpr> = dynamic(lit(false), vec![Arc::clone(&k)], true);
        assert!(open(&[empty], &schema).unwrap().empty);
        // Not updated yet: nothing to apply now, the filter stays live.
        let pending: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::clone(&k)],
            lit(true),
        ));
        let opened = open(&[pending], &schema).unwrap();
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

    #[test]
    fn residual_filters_remove_rows_until_they_stop_paying() {
        let schema = schema();
        let residual = |filter: Arc<dyn PhysicalExpr>| {
            ResidualFilter::new(&OpenedFilters {
                residual: vec![filter],
                ..Default::default()
            })
        };
        // Keeps a tenth: stays on.
        let mut selective = residual(binary(
            binary(column("Id", 1), Operator::Modulo, lit(10i64)),
            Operator::Eq,
            lit(0i64),
        ));
        let tenth = (0..TRIAL_ROWS).filter(|id| id % 10 == 0).count();
        for _ in 0..3 {
            let (kept, removed) = selective.apply(batch(&schema, TRIAL_ROWS)).unwrap();
            assert_eq!((kept.num_rows(), removed), (tenth, TRIAL_ROWS - tenth));
        }
        // Keeps all but one row in a hundred: switched off after the trial.
        let mut wasteful = residual(binary(
            binary(column("Id", 1), Operator::Modulo, lit(100i64)),
            Operator::NotEq,
            lit(0i64),
        ));
        let (_, removed) = wasteful.apply(batch(&schema, TRIAL_ROWS)).unwrap();
        assert_eq!(removed, TRIAL_ROWS.div_ceil(100));
        let (kept, removed) = wasteful.apply(batch(&schema, 1000)).unwrap();
        assert_eq!((kept.num_rows(), removed), (1000, 0));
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
        let opened = open(&[Arc::clone(&as_expr)], &schema).unwrap();
        assert_eq!(opened.lance.as_ref().unwrap().to_string(), "k < Int32(900)");
        assert!(opened.residual.is_empty());
        assert_eq!(opened.live.len(), 1);
        let mut residual = ResidualFilter::new(&opened);
        let (kept, removed) = residual.apply(batch(&schema, 1000)).unwrap();
        assert_eq!((kept.num_rows(), removed), (900, 100));
        filter
            .update(binary(Arc::clone(&k), Operator::Lt, lit(10i32)))
            .unwrap();
        // Live filters are never switched off, however much they keep.
        for _ in 0..3 {
            let (kept, removed) = residual.apply(batch(&schema, TRIAL_ROWS)).unwrap();
            assert_eq!((kept.num_rows(), removed), (10, TRIAL_ROWS - 10));
        }
    }
}
