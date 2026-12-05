//! Functions the engine's sessions register in place of DataFusion's own, to
//! work around defects of the DataFusion version the engine runs.
//!
//! [`replacements`] are `array_agg` and `string_agg`, never run in reverse
//! ([`Unreversed`]). Coordinators and workers both use them: a task plan
//! names its functions, and both sides resolve a name to the same behavior.

use std::sync::Arc;

use arrow_schema::{DataType, FieldRef};
use datafusion::common::{Result, ScalarValue};
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::execution::FunctionRegistry;
use datafusion::functions_aggregate::array_agg::array_agg_udaf;
use datafusion::functions_aggregate::string_agg::string_agg_udaf;
use datafusion::logical_expr::expr::{
    AggregateFunction, AggregateFunctionParams, WindowFunctionParams,
};
use datafusion::logical_expr::function::{
    AccumulatorArgs, AggregateFunctionSimplification, StateFieldsArgs,
};
use datafusion::logical_expr::utils::AggregateOrderSensitivity;
use datafusion::logical_expr::{
    Accumulator, AggregateUDF, AggregateUDFImpl, Documentation, Expr, GroupsAccumulator, Operator,
    ReversedUDAF, SetMonotonicity, Signature, StatisticsArgs,
};

/// The engine's replacements for DataFusion functions, under the same names.
pub fn replacements() -> Vec<Arc<AggregateUDF>> {
    [array_agg_udaf(), string_agg_udaf()]
        .iter()
        .map(|function| Arc::new(Unreversed::of(function)))
        .collect()
}

/// Add [`replacements`] to the aggregate functions of `builder`, after
/// DataFusion's, which they replace when the session is built.
pub fn replace_in(builder: &mut SessionStateBuilder) {
    builder
        .aggregate_functions()
        .get_or_insert_with(Vec::new)
        .extend(replacements());
}

/// Register [`replacements`] in `registry`, replacing DataFusion's.
pub fn register(registry: &mut dyn FunctionRegistry) -> Result<()> {
    for function in replacements() {
        registry.register_udaf(function)?;
    }
    Ok(())
}

/// An aggregate function that is never run in reverse, but otherwise the
/// function it wraps.
///
/// To share one sort among aggregates whose `ORDER BY`s are the reverse of
/// each other, DataFusion runs some of them in reverse: over rows sorted the
/// other way, reversing their result at the end. DataFusion 54's ordered
/// `array_agg`, which `string_agg` uses, then returns its partial results
/// reversed but their sort keys as they were, and merging partial results
/// interleaves them: `array_agg(id ORDER BY id DESC)` next to
/// `array_agg(id ORDER BY id)` returned `[100, 50, 200, 150, 300, 250]`
/// (`array_agg(DISTINCT ...)` ignores the reverse altogether). Without a
/// reverse, each such aggregate sorts its own rows.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Unreversed {
    inner: AggregateUDF,
}

impl Unreversed {
    /// `function`, never run in reverse.
    pub fn of(function: &AggregateUDF) -> AggregateUDF {
        AggregateUDF::new_from_impl(Self {
            inner: function.clone(),
        })
    }

    fn inner(&self) -> &Arc<dyn AggregateUDFImpl> {
        self.inner.inner()
    }
}

impl AggregateUDFImpl for Unreversed {
    fn name(&self) -> &str {
        self.inner().name()
    }

    fn aliases(&self) -> &[String] {
        self.inner().aliases()
    }

    fn schema_name(&self, params: &AggregateFunctionParams) -> Result<String> {
        self.inner().schema_name(params)
    }

    fn human_display(&self, params: &AggregateFunctionParams) -> Result<String> {
        self.inner().human_display(params)
    }

    fn window_function_schema_name(&self, params: &WindowFunctionParams) -> Result<String> {
        self.inner().window_function_schema_name(params)
    }

    fn display_name(&self, params: &AggregateFunctionParams) -> Result<String> {
        self.inner().display_name(params)
    }

    fn window_function_display_name(&self, params: &WindowFunctionParams) -> Result<String> {
        self.inner().window_function_display_name(params)
    }

    fn signature(&self) -> &Signature {
        self.inner().signature()
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        self.inner().return_type(arg_types)
    }

    fn return_field(&self, arg_fields: &[FieldRef]) -> Result<FieldRef> {
        self.inner().return_field(arg_fields)
    }

    fn is_nullable(&self) -> bool {
        self.inner().is_nullable()
    }

    fn accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        self.inner().accumulator(args)
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        self.inner().state_fields(args)
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        self.inner().groups_accumulator_supported(args)
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        self.inner().create_groups_accumulator(args)
    }

    fn create_sliding_accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        self.inner().create_sliding_accumulator(args)
    }

    fn with_beneficial_ordering(
        self: Arc<Self>,
        beneficial_ordering: bool,
    ) -> Result<Option<Arc<dyn AggregateUDFImpl>>> {
        Ok(Arc::clone(self.inner())
            .with_beneficial_ordering(beneficial_ordering)?
            .map(|function| {
                Arc::new(Self {
                    inner: AggregateUDF::new_from_shared_impl(function),
                }) as Arc<dyn AggregateUDFImpl>
            }))
    }

    fn order_sensitivity(&self) -> AggregateOrderSensitivity {
        self.inner().order_sensitivity()
    }

    fn simplify(&self) -> Option<AggregateFunctionSimplification> {
        self.inner().simplify()
    }

    fn simplify_expr_op_literal(
        &self,
        function: &AggregateFunction,
        arg: &Expr,
        op: Operator,
        literal: &Expr,
        arg_is_left: bool,
    ) -> Result<Option<Expr>> {
        self.inner()
            .simplify_expr_op_literal(function, arg, op, literal, arg_is_left)
    }

    fn reverse_expr(&self) -> ReversedUDAF {
        ReversedUDAF::NotSupported
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        self.inner().coerce_types(arg_types)
    }

    fn is_descending(&self) -> Option<bool> {
        self.inner().is_descending()
    }

    fn value_from_stats(&self, args: &StatisticsArgs) -> Option<ScalarValue> {
        self.inner().value_from_stats(args)
    }

    fn default_value(&self, data_type: &DataType) -> Result<ScalarValue> {
        self.inner().default_value(data_type)
    }

    fn supports_null_handling_clause(&self) -> bool {
        self.inner().supports_null_handling_clause()
    }

    fn supports_within_group_clause(&self) -> bool {
        self.inner().supports_within_group_clause()
    }

    fn set_monotonicity(&self, data_type: &DataType) -> SetMonotonicity {
        self.inner().set_monotonicity(data_type)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.inner().documentation()
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::{Field, Schema};
    use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};
    use datafusion::datasource::MemTable;
    use datafusion::prelude::{SessionConfig, SessionContext};

    use super::*;

    /// Ids 0..60 with `k = id % 3` and `s = 's<id>'`, in six partitions of
    /// two batches each, in an order that is no ordering of `id`.
    fn context(register_replacements: bool) -> SessionContext {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("id", DataType::Int64, false),
            Field::new("s", DataType::Utf8, false),
        ]));
        let batch = |ids: Vec<i64>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(
                        ids.iter().map(|id| id % 3).collect::<Vec<_>>(),
                    )),
                    Arc::new(Int64Array::from(ids.clone())),
                    Arc::new(StringArray::from(
                        ids.iter().map(|id| format!("s{id}")).collect::<Vec<_>>(),
                    )),
                ],
            )
            .unwrap()
        };
        let partitions: Vec<Vec<RecordBatch>> = (0..6)
            .map(|partition| {
                let ids: Vec<i64> = (0..10).map(|i| (i * 6 + partition * 7) % 60).collect();
                vec![batch(ids[5..].to_vec()), batch(ids[..5].to_vec())]
            })
            .collect();
        let config = SessionConfig::new().with_target_partitions(4);
        let ctx = SessionContext::new_with_config(config);
        if register_replacements {
            let mut state = ctx.state();
            register(&mut state).unwrap();
            let ctx = SessionContext::new_with_state(state);
            ctx.register_table(
                "t",
                Arc::new(MemTable::try_new(schema, partitions).unwrap()),
            )
            .unwrap();
            return ctx;
        }
        ctx.register_table(
            "t",
            Arc::new(MemTable::try_new(schema, partitions).unwrap()),
        )
        .unwrap();
        ctx
    }

    async fn rows(ctx: &SessionContext, sql: &str) -> Vec<String> {
        let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        let options = FormatOptions::default();
        let mut rows = Vec::new();
        for batch in &batches {
            let formatters: Vec<_> = batch
                .columns()
                .iter()
                .map(|column| ArrayFormatter::try_new(column.as_ref(), &options).unwrap())
                .collect();
            for row in 0..batch.num_rows() {
                let cells: Vec<String> = formatters
                    .iter()
                    .map(|formatter| formatter.value(row).to_string())
                    .collect();
                rows.push(cells.join("|"));
            }
        }
        rows.sort();
        rows
    }

    /// Ids `k, k + 3, ...` below 60, ascending or descending, formatted as
    /// `format` formats one.
    fn ids(k: i64, descending: bool, format: impl Fn(i64) -> String) -> Vec<String> {
        let mut ids: Vec<i64> = (0..60).filter(|id| id % 3 == k).collect();
        if descending {
            ids.reverse();
        }
        ids.into_iter().map(format).collect()
    }

    #[tokio::test]
    async fn ordered_aggregates_follow_their_own_order_next_to_reversed_ones() {
        let sql = "SELECT k, array_agg(id ORDER BY id), array_agg(id ORDER BY id DESC), \
                   string_agg(s, ',' ORDER BY id DESC), \
                   array_agg(DISTINCT id ORDER BY id DESC) \
                   FROM t GROUP BY k";
        let expected: Vec<String> = (0..3)
            .map(|k| {
                let list = |descending| {
                    format!("[{}]", ids(k, descending, |id| id.to_string()).join(", "))
                };
                let strings = ids(k, true, |id| format!("s{id}")).join(",");
                format!(
                    "{k}|{}|{}|{strings}|{}",
                    list(false),
                    list(true),
                    list(true)
                )
            })
            .collect();
        assert_eq!(rows(&context(true), sql).await, expected);
        // DataFusion's own functions return some of them in the wrong order.
        // Once they no longer do, the replacements can go.
        assert_ne!(rows(&context(false), sql).await, expected);
        // A single ordered aggregate, and one whose order is ascending
        // anyway, are unchanged.
        for sql in [
            "SELECT k, array_agg(id ORDER BY id DESC) FROM t GROUP BY k",
            "SELECT k, string_agg(s, ',' ORDER BY id), count(*) FROM t GROUP BY k",
            "SELECT array_agg(id ORDER BY id) FROM t WHERE k = 1",
        ] {
            assert_eq!(
                rows(&context(true), sql).await,
                rows(&context(false), sql).await,
                "{sql}"
            );
        }
    }
}
