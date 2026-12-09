//! Functions the engine's sessions register in place of DataFusion's own, to
//! work around defects of the DataFusion version the engine runs.
//!
//! [`replacements`] are `array_agg` and `string_agg`, never run in reverse
//! ([`Unreversed`]); [`scalar_replacements`] are the `to_timestamp`
//! functions, whose results always carry the session time zone they promise
//! ([`SessionZoned`]). Coordinators and workers both use them: a task plan
//! names its functions, and both sides resolve a name to the same behavior.

use std::sync::Arc;

use arrow_array::{make_array, Array, ArrayRef};
use arrow_schema::{DataType, FieldRef};
use datafusion::common::config::ConfigOptions;
use datafusion::common::{ExprSchema, Result, ScalarValue};
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::execution::FunctionRegistry;
use datafusion::functions::datetime::{
    to_timestamp, to_timestamp_micros, to_timestamp_millis, to_timestamp_nanos,
    to_timestamp_seconds,
};
use datafusion::functions_aggregate::array_agg::array_agg_udaf;
use datafusion::functions_aggregate::string_agg::string_agg_udaf;
use datafusion::logical_expr::expr::{
    AggregateFunction, AggregateFunctionParams, WindowFunctionParams,
};
use datafusion::logical_expr::function::{
    AccumulatorArgs, AggregateFunctionSimplification, StateFieldsArgs,
};
use datafusion::logical_expr::interval_arithmetic::Interval;
use datafusion::logical_expr::preimage::PreimageResult;
use datafusion::logical_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion::logical_expr::sort_properties::{ExprProperties, SortProperties};
use datafusion::logical_expr::utils::AggregateOrderSensitivity;
use datafusion::logical_expr::{
    Accumulator, AggregateUDF, AggregateUDFImpl, ColumnarValue, Documentation, Expr,
    ExpressionPlacement, GroupsAccumulator, Operator, ReturnFieldArgs, ReversedUDAF,
    ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, SetMonotonicity, Signature, StatisticsArgs,
    StructFieldMapping,
};

/// The engine's replacements for DataFusion functions, under the same names.
pub fn replacements() -> Vec<Arc<AggregateUDF>> {
    [array_agg_udaf(), string_agg_udaf()]
        .iter()
        .map(|function| Arc::new(Unreversed::of(function)))
        .collect()
}

/// The engine's replacements for DataFusion scalar functions, under the
/// same names: the `to_timestamp` functions. They take a session's time
/// zone when the session is built, as DataFusion's own do.
pub fn scalar_replacements() -> Vec<Arc<ScalarUDF>> {
    let config = ConfigOptions::default();
    [
        to_timestamp(&config),
        to_timestamp_seconds(&config),
        to_timestamp_millis(&config),
        to_timestamp_micros(&config),
        to_timestamp_nanos(&config),
    ]
    .iter()
    .map(|function| Arc::new(SessionZoned::of(function)))
    .collect()
}

/// Add [`replacements`] and [`scalar_replacements`] to the functions of
/// `builder`, after DataFusion's, which they replace when the session is
/// built.
pub fn replace_in(builder: &mut SessionStateBuilder) {
    builder
        .aggregate_functions()
        .get_or_insert_with(Vec::new)
        .extend(replacements());
    builder
        .scalar_functions()
        .get_or_insert_with(Vec::new)
        .extend(scalar_replacements());
}

/// Register [`replacements`] in `registry`, replacing DataFusion's. The
/// [`scalar_replacements`] take the time zone of the session being built,
/// so only [`replace_in`] adds them.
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

/// A scalar function whose array results carry the time zone its return
/// type promises, as its scalar results do; otherwise the function it
/// wraps.
///
/// DataFusion 54's `to_timestamp` functions return `Timestamp(unit, zone)`
/// in the session's time zone, which the engine always sets, and read
/// strings without an offset in that zone. For a column of strings they
/// return the right instants but without the zone (the array branches of
/// DataFusion's `datetime::common::handle` ignore the promised type), so
/// queries fail: debug builds with "Function 'to_timestamp' returned value
/// of type 'Timestamp(ns)' while the following type was promised at
/// planning time and expected: 'Timestamp(ns, "+00:00")'", and a projection
/// with "column types must match schema types". Such a result is given the
/// promised zone; the instants stay as they are.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SessionZoned {
    inner: ScalarUDF,
}

impl SessionZoned {
    /// `function`, with the promised time zone on its array results.
    pub fn of(function: &ScalarUDF) -> ScalarUDF {
        ScalarUDF::new_from_impl(Self {
            inner: function.clone(),
        })
    }

    fn inner(&self) -> &Arc<dyn ScalarUDFImpl> {
        self.inner.inner()
    }
}

/// Whether the arguments are a string value and formats, all scalars, where
/// the value is NULL or every format is: the result is NULL. DataFusion 54's
/// array branch returns NULL for such a row, and a NULL format is skipped,
/// but its scalar branch fails with an internal error ("a should not be
/// None", or "ret should not be None" when no format remains).
fn null_from_scalars(args: &[ColumnarValue]) -> bool {
    let null_string = |arg: &ColumnarValue| match arg {
        ColumnarValue::Scalar(scalar) => matches!(scalar.try_as_str(), Some(None)),
        ColumnarValue::Array(_) => false,
    };
    let string = |arg: &ColumnarValue| match arg {
        ColumnarValue::Scalar(scalar) => scalar.try_as_str().is_some(),
        ColumnarValue::Array(_) => false,
    };
    match args {
        [value, formats @ ..] if !formats.is_empty() => {
            args.iter().all(string) && (null_string(value) || formats.iter().all(null_string))
        }
        _ => false,
    }
}

/// `array` with the type `promised`, when `array` holds timestamps of the
/// promised unit without a time zone and `promised` has one. Timestamps
/// count from the epoch whatever their zone, so only the type changes.
fn with_promised_zone(array: ArrayRef, promised: &DataType) -> Result<ArrayRef> {
    match (array.data_type(), promised) {
        (DataType::Timestamp(unit, None), DataType::Timestamp(promised_unit, Some(_)))
            if unit == promised_unit =>
        {
            let data = array
                .to_data()
                .into_builder()
                .data_type(promised.clone())
                .build()?;
            Ok(make_array(data))
        }
        _ => Ok(array),
    }
}

impl ScalarUDFImpl for SessionZoned {
    fn name(&self) -> &str {
        self.inner().name()
    }

    fn display_name(&self, args: &[Expr]) -> Result<String> {
        #[allow(deprecated)]
        self.inner().display_name(args)
    }

    fn schema_name(&self, args: &[Expr]) -> Result<String> {
        self.inner().schema_name(args)
    }

    fn signature(&self) -> &Signature {
        self.inner().signature()
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        self.inner().return_type(arg_types)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        self.inner().return_field_from_args(args)
    }

    fn is_nullable(&self, args: &[Expr], schema: &dyn ExprSchema) -> bool {
        #[allow(deprecated)]
        self.inner().is_nullable(args, schema)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let promised = args.return_field.data_type().clone();
        if null_from_scalars(&args.args) {
            return Ok(ColumnarValue::Scalar(ScalarValue::try_from(&promised)?));
        }
        match self.inner().invoke_with_args(args)? {
            ColumnarValue::Array(array) => {
                Ok(ColumnarValue::Array(with_promised_zone(array, &promised)?))
            }
            scalar => Ok(scalar),
        }
    }

    /// The wrapped function as configured for the session, wrapped again:
    /// this is how a session gives the function its time zone.
    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        self.inner()
            .with_updated_config(config)
            .map(|function| Self::of(&function))
    }

    fn aliases(&self) -> &[String] {
        self.inner().aliases()
    }

    fn simplify(&self, args: Vec<Expr>, info: &SimplifyContext) -> Result<ExprSimplifyResult> {
        self.inner().simplify(args, info)
    }

    fn preimage(
        &self,
        args: &[Expr],
        lit_expr: &Expr,
        info: &SimplifyContext,
    ) -> Result<PreimageResult> {
        self.inner().preimage(args, lit_expr, info)
    }

    fn conditional_arguments<'a>(
        &self,
        args: &'a [Expr],
    ) -> Option<(Vec<&'a Expr>, Vec<&'a Expr>)> {
        self.inner().conditional_arguments(args)
    }

    fn short_circuits(&self) -> bool {
        self.inner().short_circuits()
    }

    fn evaluate_bounds(&self, input: &[&Interval]) -> Result<Interval> {
        self.inner().evaluate_bounds(input)
    }

    fn propagate_constraints(
        &self,
        interval: &Interval,
        inputs: &[&Interval],
    ) -> Result<Option<Vec<Interval>>> {
        self.inner().propagate_constraints(interval, inputs)
    }

    fn struct_field_mapping(
        &self,
        literal_args: &[Option<ScalarValue>],
    ) -> Option<StructFieldMapping> {
        self.inner().struct_field_mapping(literal_args)
    }

    fn output_ordering(&self, inputs: &[ExprProperties]) -> Result<SortProperties> {
        self.inner().output_ordering(inputs)
    }

    fn preserves_lex_ordering(&self, inputs: &[ExprProperties]) -> Result<bool> {
        self.inner().preserves_lex_ordering(inputs)
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        self.inner().coerce_types(arg_types)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.inner().documentation()
    }

    fn placement(&self, args: &[ExpressionPlacement]) -> ExpressionPlacement {
        self.inner().placement(args)
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::{Field, Schema, TimeUnit};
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
        let mut rows = render(&batches);
        rows.sort();
        rows
    }

    /// The rows of `batches`, in order, as `|`-separated cells.
    fn render(batches: &[RecordBatch]) -> Vec<String> {
        let options = FormatOptions::default().with_null("NULL");
        let mut rows = Vec::new();
        for batch in batches {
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

    /// Strings without an offset, `n` in order: whole and fractional
    /// seconds, a NULL, and an instant before the epoch.
    const TIMES: [(i64, Option<&str>); 4] = [
        (0, Some("2024-03-10T10:00:00")),
        (1, Some("2024-03-10T23:30:15.123456789")),
        (2, None),
        (3, Some("1969-12-31T23:59:59.5")),
    ];

    /// A session as the engine builds one, in time zone `zone`, with the
    /// engine's replacements or DataFusion's own functions, and the table
    /// `times` of [`TIMES`] in two partitions.
    fn zoned(zone: &str, replaced: bool) -> SessionContext {
        let mut config = SessionConfig::new().with_target_partitions(2);
        config.options_mut().execution.time_zone = Some(zone.to_string());
        let mut builder = SessionStateBuilder::new()
            .with_config(config)
            .with_default_features();
        if replaced {
            replace_in(&mut builder);
        }
        let ctx = SessionContext::new_with_state(builder.build());
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("s", DataType::Utf8, true),
        ]));
        let batch = |times: &[(i64, Option<&str>)]| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(times.iter().map(|(n, _)| *n))),
                    Arc::new(StringArray::from_iter(times.iter().map(|(_, s)| *s))),
                ],
            )
            .unwrap()
        };
        let partitions = vec![vec![batch(&TIMES[..2])], vec![batch(&TIMES[2..])]];
        ctx.register_table(
            "times",
            Arc::new(MemTable::try_new(schema, partitions).unwrap()),
        )
        .unwrap();
        ctx
    }

    /// The type of `sql`'s column `t`, and its rows in order.
    async fn typed_rows(ctx: &SessionContext, sql: &str) -> Result<(DataType, Vec<String>)> {
        let frame = ctx.sql(sql).await?;
        let data_type = frame
            .schema()
            .field_with_unqualified_name("t")?
            .data_type()
            .clone();
        Ok((data_type, render(&frame.collect().await?)))
    }

    /// The `to_timestamp` functions read a column of strings, with or
    /// without formats, in the session's time zone and return timestamps in
    /// that zone: row for row what the row's string returns as a literal,
    /// and NULL for a NULL. DataFusion's own functions fail on the column;
    /// literals and other arguments are unchanged.
    #[tokio::test]
    async fn timestamps_from_string_columns_carry_the_session_time_zone() {
        let functions = [
            ("to_timestamp", TimeUnit::Nanosecond),
            ("to_timestamp_seconds", TimeUnit::Second),
            ("to_timestamp_millis", TimeUnit::Millisecond),
            ("to_timestamp_micros", TimeUnit::Microsecond),
            ("to_timestamp_nanos", TimeUnit::Nanosecond),
        ];
        // A zone east of UTC, and the engine's default.
        for zone in ["+08:00", "+00:00"] {
            let replaced = zoned(zone, true);
            let own = zoned(zone, false);
            for (function, unit) in functions {
                let promised = DataType::Timestamp(unit, Some(zone.into()));
                for formats in ["", ", '%Y-%m-%dT%H:%M:%S%.f'"] {
                    let context = format!("{zone}: {function}(s{formats})");
                    let column =
                        format!("SELECT n, {function}(s{formats}) AS t FROM times ORDER BY n");
                    let (data_type, rows) = typed_rows(&replaced, &column)
                        .await
                        .unwrap_or_else(|error| panic!("{context}: {error}"));
                    assert_eq!(data_type, promised, "{context}");
                    let mut literals = Vec::new();
                    for (n, time) in TIMES {
                        // A NULL string is a NULL timestamp (literals below).
                        let Some(time) = time else {
                            literals.push(format!("{n}|NULL"));
                            continue;
                        };
                        let literal =
                            format!("SELECT {n} AS n, {function}('{time}'{formats}) AS t");
                        let typed = typed_rows(&replaced, &literal)
                            .await
                            .unwrap_or_else(|error| panic!("{literal}: {error}"));
                        assert_eq!(typed.0, promised, "{literal}");
                        assert_eq!(
                            typed,
                            typed_rows(&own, &literal).await.unwrap(),
                            "{literal}"
                        );
                        literals.extend(typed.1);
                    }
                    assert_eq!(rows, literals, "{context}");
                    // DataFusion's own functions return the column's
                    // timestamps without the zone, and the query fails.
                    // Once they no longer do, the replacements can go.
                    assert!(typed_rows(&own, &column).await.is_err(), "{context}");
                }
                // A NULL string with formats, or a string whose formats are
                // all NULL, is a NULL timestamp. DataFusion's own functions
                // fail on both with an internal error; a NULL format next to
                // a valid one is skipped by both.
                let null = "CAST(NULL AS VARCHAR)";
                for arguments in [
                    format!("{null}, '%Y-%m-%dT%H:%M:%S%.f'"),
                    format!("'2024-02-03T04:05:06', {null}"),
                    format!("{null}, {null}, {null}"),
                ] {
                    let literal = format!("SELECT 1 AS n, {function}({arguments}) AS t");
                    let typed = typed_rows(&replaced, &literal)
                        .await
                        .unwrap_or_else(|error| panic!("{zone}: {literal}: {error}"));
                    assert_eq!(typed, (promised.clone(), vec!["1|NULL".to_string()]));
                    assert!(
                        typed_rows(&own, &literal).await.is_err(),
                        "{zone}: {literal}"
                    );
                }
                let skipped = format!(
                    "SELECT {function}('2024-02-03T04:05:06', {null}, '%Y-%m-%dT%H:%M:%S%.f') AS t"
                );
                assert_eq!(
                    typed_rows(&replaced, &skipped).await.unwrap(),
                    typed_rows(&own, &skipped).await.unwrap(),
                    "{zone}: {skipped}"
                );
                // Other arguments (seconds since the epoch) are unchanged.
                let seconds = format!("SELECT n, {function}(n * 1000) AS t FROM times ORDER BY n");
                assert_eq!(
                    typed_rows(&replaced, &seconds).await.unwrap(),
                    typed_rows(&own, &seconds).await.unwrap(),
                    "{zone}: {seconds}"
                );
            }
        }
    }
}
