use std::sync::Arc;

use datafusion::arrow::array::{
    new_null_array, Array, ArrayRef, AsArray, Decimal128Array, Float64Array, Int32Array,
    Int64Array, RecordBatch, StringArray,
};
use datafusion::arrow::compute::{concat_batches, sort_to_indices, take_record_batch};
use datafusion::arrow::datatypes::{DataType, Field, Int64Type, Schema, SchemaRef, UInt64Type};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::datasource::MemTable;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::test::exec::MockExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::windows::WindowAggExec;
use datafusion::physical_plan::{collect, InputOrderMode};
use datafusion::prelude::{SessionConfig, SessionContext};

use super::super::{choose_splitters, RangeRouteExec};
use super::*;

const ROWS: i64 = 1000;

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("k", DataType::Int32, true),
        Field::new("s", DataType::Utf8, true),
        Field::new("x", DataType::Int32, true),
        Field::new("d", DataType::Decimal128(12, 2), true),
        Field::new("big", DataType::Int64, true),
        Field::new("f", DataType::Float64, true),
    ]))
}

/// The rows of `t`, ids shuffled. `k` repeats multiples of 10 below 70 and
/// `s` short strings, both with NULLs. `x` is NULL wherever `k` is NULL or
/// below 30, so running aggregates in the order of `k` start or end with
/// NULLs. Sums of `big`, near `i64::MAX` and `i64::MIN`, overflow; `f`
/// holds NaN, -0.0 and 0.0.
fn table() -> RecordBatch {
    let ids: Vec<i64> = (0..ROWS).map(|row| row * 389 % ROWS).collect();
    let k: Int32Array = ids
        .iter()
        .map(|id| (id % 11 != 0).then_some((id % 7 * 10) as i32))
        .collect();
    let s: StringArray = ids
        .iter()
        .map(|id| (id % 13 != 0).then(|| format!("s{}", id % 17)))
        .collect();
    let x: Int32Array = ids
        .iter()
        .map(|id| (id % 11 != 0 && id % 7 >= 3 && id % 4 != 0).then_some((id % 23 - 11) as i32))
        .collect();
    let d = ids
        .iter()
        .map(|id| {
            (id % 5 != 0).then_some(i128::from(id * 37 % 1000 - 500) * 100 + i128::from(id % 100))
        })
        .collect::<Decimal128Array>()
        .with_precision_and_scale(12, 2)
        .unwrap();
    let big: Int64Array = ids
        .iter()
        .map(|id| match id % 6 {
            0 => None,
            1 | 4 => Some(i64::MIN + id),
            _ => Some(i64::MAX - id),
        })
        .collect();
    let f: Float64Array = ids
        .iter()
        .map(|id| match id % 10 {
            0 => None,
            1 => Some(f64::NAN),
            2 => Some(-0.0),
            3 => Some(0.0),
            _ => Some((id % 37) as f64 / 4.0 - 4.0),
        })
        .collect();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(k),
            Arc::new(s),
            Arc::new(x),
            Arc::new(d),
            Arc::new(big),
            Arc::new(f),
        ],
    )
    .unwrap()
}

/// A session over `t` in one partition, with small batches so that ranges
/// span several.
fn session() -> SessionContext {
    let config = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(64);
    let ctx = SessionContext::new_with_config(config);
    let table = table();
    let batches = (0..table.num_rows())
        .step_by(150)
        .map(|start| table.slice(start, 150.min(table.num_rows() - start)))
        .collect();
    let provider = MemTable::try_new(schema(), vec![batches]).unwrap();
    ctx.register_table("t", Arc::new(provider)).unwrap();
    ctx
}

/// How a test splits a window's input into ranges.
#[derive(Debug)]
enum Ranges {
    One,
    /// Ranges of about equally many rows of `t`.
    Sampled(usize),
    /// Ranges split at [`gaps`]: the first or the last range and a middle
    /// one are empty.
    Gaps,
}

impl Ranges {
    /// The split points for `keys` over rows of `t`, and the ranges.
    fn split(&self, keys: &[PhysicalSortExpr]) -> (Vec<ArrayRef>, usize) {
        let (samples, ranges) = match self {
            Self::One => (Vec::new(), 1),
            Self::Sampled(ranges) => (vec![table()], *ranges),
            // A range more than points, so that every point splits.
            Self::Gaps => (vec![gaps()], gaps().num_rows() + 1),
        };
        let splitters = choose_splitters(keys, &schema(), &samples, ranges).unwrap();
        (splitters, ranges)
    }
}

/// Rows whose keys fall between and beyond those of `t`: no row of `t` has
/// a `k` of -5, 15, 17 or 65, or an `s` of "a", "s15a", "s15b" or "z". The
/// fourth row splits the rows with `k` = 40 or `s` = "s5" by their next key.
fn gaps() -> RecordBatch {
    let schema = schema();
    let columns = schema
        .fields()
        .iter()
        .map(|field| -> ArrayRef {
            match field.name().as_str() {
                "id" => Arc::new(Int64Array::from(vec![0, 0, 0, 500, 0])),
                "k" => Arc::new(Int32Array::from(vec![-5, 15, 17, 40, 65])),
                "s" => Arc::new(StringArray::from(vec!["a", "s15a", "s15b", "s5", "z"])),
                _ => new_null_array(field.data_type(), 5),
            }
        })
        .collect();
    RecordBatch::try_new(schema, columns).unwrap()
}

/// The plan of `sql` with its window over `ranges`: the window's input
/// routed by the routing key, each range sorted as the window requires and
/// windowed alone, and the ranges concatenated with the fix-ups.
async fn ranged_plan(ctx: &SessionContext, sql: &str, ranges: &Ranges) -> Arc<dyn ExecutionPlan> {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let mut windows = 0;
    let plan = plan
        .transform_up(|node| {
            let Some(window) = range_window(node.as_ref()) else {
                return Ok(Transformed::no(node));
            };
            windows += 1;
            let sort = node
                .downcast_ref::<BoundedWindowAggExec>()
                .unwrap()
                .input()
                .downcast_ref::<SortExec>()
                .expect("a sorted window input");
            assert_eq!(sort.input().schema().fields(), schema().fields());
            let (splitters, count) = ranges.split(&window.keys);
            let routed =
                RangeRouteExec::try_new(Arc::clone(sort.input()), window.keys, splitters, count)?;
            let sorted = SortExec::new(sort.expr().clone(), Arc::new(routed))
                .with_preserve_partitioning(true);
            let windowed = Arc::clone(&node).with_new_children(vec![Arc::new(sorted)])?;
            let concat: Arc<dyn ExecutionPlan> =
                Arc::new(RangeConcatExec::try_new(windowed, window.fixups)?);
            Ok(Transformed::yes(concat))
        })
        .unwrap()
        .data;
    assert_eq!(windows, 1, "{sql}");
    plan
}

/// The rows of `batches` in one batch, by id.
fn by_id(schema: &SchemaRef, batches: &[RecordBatch]) -> RecordBatch {
    let batch = concat_batches(schema, batches).unwrap();
    let order = sort_to_indices(batch.column_by_name("id").unwrap(), None, None).unwrap();
    take_record_batch(&batch, &order).unwrap()
}

/// Runs `sql` in one partition and over every kind of ranges, which must
/// give the same rows, in the window's order. `sql` selects `id` and the
/// window's dense_rank as `dr`.
async fn assert_ranges_match(ctx: &SessionContext, sql: &str) {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let schema = plan.schema();
    let expected = by_id(&schema, &collect(plan, ctx.task_ctx()).await.unwrap());
    for ranges in [
        Ranges::One,
        Ranges::Sampled(4),
        Ranges::Sampled(9),
        Ranges::Gaps,
    ] {
        let plan = ranged_plan(ctx, sql, &ranges).await;
        let batches = collect(plan, ctx.task_ctx()).await.unwrap();
        let actual = concat_batches(&schema, &batches).unwrap();
        let ranks = actual
            .column_by_name("dr")
            .unwrap()
            .as_primitive::<UInt64Type>();
        assert!(
            ranks.values().windows(2).all(|pair| pair[0] <= pair[1]),
            "{sql} over {ranges:?}: rows out of order"
        );
        assert_eq!(by_id(&schema, &[actual]), expected, "{sql} over {ranges:?}");
    }
}

/// Every direction and NULL placement; `ORDERS[3 - i]` reverses both.
const ORDERS: [&str; 4] = [
    "ASC NULLS FIRST",
    "ASC NULLS LAST",
    "DESC NULLS FIRST",
    "DESC NULLS LAST",
];

#[tokio::test]
async fn ranks_and_running_aggregates_over_ties_match_one_partition() {
    let ctx = session();
    for order in ORDERS {
        // The default frame: RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW.
        let over = format!("OVER (ORDER BY k {order})");
        let sql = format!(
            "SELECT *, rank() {over} AS r, dense_rank() {over} AS dr, count(*) {over} AS c, \
             count(x) {over} AS cx, sum(x) {over} AS sx, sum(big) {over} AS sb, \
             sum(d) {over} AS sd, min(x) {over} AS mnx, max(x) {over} AS mxx, \
             min(s) {over} AS mns, max(s) {over} AS mxs, min(f) {over} AS mnf, \
             max(f) {over} AS mxf FROM t"
        );
        assert_ranges_match(&ctx, &sql).await;
    }
}

#[tokio::test]
async fn row_numbers_and_rows_frames_match_one_partition() {
    let ctx = session();
    for order in ORDERS {
        let order_by = format!("ORDER BY k {order}, id");
        let rows = format!("OVER ({order_by} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)");
        let sql = format!(
            "SELECT *, row_number() OVER ({order_by}) AS rn, dense_rank() OVER ({order_by}) AS dr, \
             count(*) {rows} AS c, count(x) {rows} AS cx, sum(x) {rows} AS sx, \
             sum(big) {rows} AS sb, sum(d) {rows} AS sd, min(x) {rows} AS mnx, \
             max(d) {rows} AS mxd, min(f) {rows} AS mnf, max(s) {rows} AS mxs FROM t"
        );
        assert_ranges_match(&ctx, &sql).await;
    }
}

#[tokio::test]
async fn groups_and_range_frames_over_two_keys_match_one_partition() {
    let ctx = session();
    for (index, order) in ORDERS.into_iter().enumerate() {
        let other = ORDERS[3 - index];
        let order_by = format!("ORDER BY s {order}, k {other}");
        let groups =
            format!("OVER ({order_by} GROUPS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)");
        let sql = format!(
            "SELECT *, rank() OVER ({order_by}) AS r, dense_rank() OVER ({order_by}) AS dr, \
             count(*) {groups} AS c, count(x) {groups} AS cx, sum(big) {groups} AS sb, \
             sum(d) {groups} AS sd, min(d) {groups} AS mnd, max(f) {groups} AS mxf FROM t"
        );
        assert_ranges_match(&ctx, &sql).await;
        // FILTER drops rows from every frame alike.
        let order_by = format!("ORDER BY k {order}, s {other}");
        let range = format!("OVER ({order_by} RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)");
        let sql = format!(
            "SELECT *, dense_rank() OVER ({order_by}) AS dr, count(*) {range} AS c, \
             count(x) FILTER (WHERE k > 20) {range} AS cf, \
             sum(big) FILTER (WHERE s > 's3') {range} AS sbf, max(x) {range} AS mxx, \
             min(f) {range} AS mnf FROM t"
        );
        assert_ranges_match(&ctx, &sql).await;
    }
}

#[tokio::test]
async fn an_empty_input_gives_no_rows() {
    let ctx = session();
    let sql = "SELECT *, dense_rank() OVER (ORDER BY k) AS dr, sum(x) OVER (ORDER BY k) AS sx \
               FROM t WHERE id < 0";
    assert_ranges_match(&ctx, sql).await;
}

/// DataFusion's running sum wraps on overflow, and so does its fix-up.
#[tokio::test]
async fn running_sums_wrap_like_datafusion() {
    let table = table();
    let ids = table.column(0).as_primitive::<Int64Type>();
    let big = table.column(5).as_primitive::<Int64Type>();
    let mut rows: Vec<usize> = (0..table.num_rows()).collect();
    rows.sort_by_key(|&row| ids.value(row));
    let (mut total, mut wrapped) = (None::<i64>, false);
    let expected: Vec<Option<i64>> = rows
        .into_iter()
        .map(|row| {
            if big.is_valid(row) {
                let (sum, overflow) = total.unwrap_or(0).overflowing_add(big.value(row));
                wrapped |= overflow;
                total = Some(sum);
            }
            total
        })
        .collect();
    assert!(wrapped);
    let ctx = session();
    let sql = "SELECT *, dense_rank() OVER (ORDER BY id) AS dr, sum(big) OVER (ORDER BY id \
               ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS total FROM t";
    let one = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let ranged = ranged_plan(&ctx, sql, &Ranges::Sampled(5)).await;
    for plan in [one, ranged] {
        let schema = plan.schema();
        let batch = by_id(&schema, &collect(plan, ctx.task_ctx()).await.unwrap());
        let totals = batch.column_by_name("total").unwrap();
        let totals: Vec<Option<i64>> = totals.as_primitive::<Int64Type>().iter().collect();
        assert_eq!(totals, expected);
    }
}

fn numbers(values: std::ops::Range<i64>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
    RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from_iter_values(values))]).unwrap()
}

fn values(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_primitive::<Int64Type>()
                .values()
                .to_vec()
        })
        .collect()
}

#[tokio::test]
async fn ranges_are_read_in_order_as_one_partition() {
    let ranges = vec![
        vec![],
        vec![numbers(0..10), numbers(10..12)],
        vec![],
        vec![numbers(12..20)],
        vec![],
    ];
    let input = MemorySourceConfig::try_new_exec(&ranges, numbers(0..0).schema(), None).unwrap();
    let concat: Arc<dyn ExecutionPlan> =
        Arc::new(RangeConcatExec::try_new(input, Vec::new()).unwrap());
    assert_eq!(concat.output_partitioning().partition_count(), 1);
    let batches = collect(concat, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    assert_eq!(values(&batches), (0..20).collect::<Vec<_>>());
}

#[tokio::test]
async fn a_range_that_cannot_start_fails_before_any_output() {
    let schema = numbers(0..0).schema();
    let ranges = MemorySourceConfig::try_new_exec(
        &[vec![numbers(0..10)], vec![numbers(10..20)]],
        Arc::clone(&schema),
        None,
    )
    .unwrap();
    let lost = Err(DataFusionError::Execution("range 2 is lost".to_string()));
    let input =
        UnionExec::try_new(vec![ranges, Arc::new(MockExec::new(vec![lost], schema))]).unwrap();
    let concat = RangeConcatExec::try_new(input, Vec::new()).unwrap();
    let mut output = concat.execute(0, Arc::new(TaskContext::default())).unwrap();
    let error = output.next().await.unwrap().unwrap_err();
    assert!(error.to_string().contains("range 2 is lost"), "{error}");
    assert!(output.next().await.is_none());
}

#[tokio::test]
async fn first_batches_are_held_in_the_memory_pool() {
    let ranges = vec![
        vec![numbers(0..1000)],
        vec![numbers(1000..2000)],
        vec![numbers(2000..3000)],
    ];
    let sizes: Vec<usize> = ranges
        .iter()
        .map(|range| range[0].get_array_memory_size())
        .collect();
    let input = MemorySourceConfig::try_new_exec(&ranges, numbers(0..0).schema(), None).unwrap();
    let concat: Arc<dyn ExecutionPlan> =
        Arc::new(RangeConcatExec::try_new(input, Vec::new()).unwrap());
    let context = |limit: usize| {
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_limit(limit, 1.0)
            .build_arc()
            .unwrap();
        Arc::new(TaskContext::default().with_runtime(runtime))
    };
    // Too little memory for every first batch: the output fails first.
    let error = collect(Arc::clone(&concat), context(sizes[0] + sizes[1]))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("Resources exhausted"), "{error}");
    // The first batches of the later ranges are held until emitted.
    let context = context(sizes.iter().sum());
    let mut output = concat.execute(0, Arc::clone(&context)).unwrap();
    output.next().await.unwrap().unwrap();
    assert_eq!(context.memory_pool().reserved(), sizes[1] + sizes[2]);
    let mut batches = Vec::new();
    while let Some(batch) = output.next().await {
        batches.push(batch.unwrap());
    }
    assert_eq!(values(&batches), (1000..3000).collect::<Vec<_>>());
    assert_eq!(context.memory_pool().reserved(), 0);
}

#[test]
fn fixups_must_suit_the_window_columns() {
    let input: Arc<dyn ExecutionPlan> =
        MemorySourceConfig::try_new_exec(&[vec![numbers(0..3)]], numbers(0..0).schema(), None)
            .unwrap();
    // An Int64 column sums and compares, but does not number rows.
    RangeConcatExec::try_new(Arc::clone(&input), vec![Fixup::AddLast]).unwrap();
    RangeConcatExec::try_new(Arc::clone(&input), vec![Fixup::Max]).unwrap();
    assert!(RangeConcatExec::try_new(Arc::clone(&input), vec![Fixup::AddRows]).is_err());
    assert!(RangeConcatExec::try_new(input, vec![Fixup::AddLast, Fixup::AddLast]).is_err());
}

/// The window of `sql`'s plan.
async fn window(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let mut window = None;
    plan.apply(|node| {
        if node.is::<BoundedWindowAggExec>() || node.is::<WindowAggExec>() {
            window = Some(Arc::clone(node));
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    window.unwrap_or_else(|| panic!("no window in {sql}"))
}

#[tokio::test]
async fn supported_windows_route_by_their_order() {
    use Fixup::*;
    let ctx = session();
    let mut cases = vec![(
        "row_number() OVER (ORDER BY k, id), rank() OVER (ORDER BY k, id), \
         dense_rank() OVER (ORDER BY k, id)"
            .to_string(),
        vec![AddRows, AddRows, AddLast],
    )];
    for units in ["ROWS", "RANGE", "GROUPS"] {
        let over = format!(
            "OVER (ORDER BY k DESC, s {units} BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
        );
        cases.push((
            format!(
                "count(*) {over}, count(x) {over}, sum(x) {over}, sum(d) {over}, \
                 min(s) {over}, max(f) {over}"
            ),
            vec![AddLast, AddLast, AddLast, AddLast, Min, Max],
        ));
    }
    for (select, fixups) in cases {
        let window = window(&ctx, &format!("SELECT {select} FROM t")).await;
        let ranged = range_window(window.as_ref()).unwrap_or_else(|| panic!("{select}"));
        assert_eq!(ranged.fixups, fixups, "{select}");
        let order = window
            .downcast_ref::<BoundedWindowAggExec>()
            .unwrap()
            .window_expr()[0]
            .order_by()
            .to_vec();
        assert_eq!(ranged.keys, order, "{select}");
    }
}

#[tokio::test]
async fn the_routing_key_is_the_order_prefix_all_expressions_share() {
    let ctx = session();
    let by_k_id = window(&ctx, "SELECT *, row_number() OVER (ORDER BY k, id) FROM t").await;
    let by_k_s = window(&ctx, "SELECT *, count(x) OVER (ORDER BY k, s DESC) FROM t").await;
    let by_s = window(&ctx, "SELECT *, rank() OVER (ORDER BY s) FROM t").await;
    // One window of the expressions of two.
    let together = |first: &Arc<dyn ExecutionPlan>, second: &Arc<dyn ExecutionPlan>| {
        let first = first.downcast_ref::<BoundedWindowAggExec>().unwrap();
        let second = second.downcast_ref::<BoundedWindowAggExec>().unwrap();
        let exprs = first
            .window_expr()
            .iter()
            .chain(second.window_expr())
            .cloned()
            .collect();
        BoundedWindowAggExec::try_new(
            exprs,
            Arc::clone(first.input()),
            InputOrderMode::Sorted,
            false,
        )
        .unwrap()
    };
    let shared = range_window(&together(&by_k_id, &by_k_s)).unwrap();
    let k = by_k_id
        .downcast_ref::<BoundedWindowAggExec>()
        .unwrap()
        .window_expr()[0]
        .order_by()[0]
        .clone();
    assert_eq!(shared.keys, [k]);
    assert_eq!(shared.fixups, [Fixup::AddRows, Fixup::AddLast]);
    assert!(range_window(&together(&by_k_id, &by_s)).is_none());
}

#[tokio::test]
async fn other_windows_do_not_run_over_ranges() {
    let ctx = session();
    for select in [
        "row_number() OVER (PARTITION BY s ORDER BY k)",
        "row_number() OVER ()",
        "row_number() OVER (ORDER BY random())",
        "row_number() OVER (ORDER BY arrow_cast(s, 'Dictionary(Int32, Utf8)'))",
        "sum(x) OVER (ORDER BY k ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)",
        "sum(x) OVER (ORDER BY k ROWS BETWEEN UNBOUNDED PRECEDING AND 1 FOLLOWING)",
        "sum(x) OVER (ORDER BY k ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)",
        "sum(x) OVER (ORDER BY k ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)",
        "percent_rank() OVER (ORDER BY k)",
        "cume_dist() OVER (ORDER BY k)",
        "ntile(4) OVER (ORDER BY k)",
        "lag(x) OVER (ORDER BY k)",
        "lead(x) OVER (ORDER BY k)",
        "first_value(x) OVER (ORDER BY k)",
        "last_value(x) OVER (ORDER BY k)",
        "nth_value(x, 2) OVER (ORDER BY k)",
        "avg(x) OVER (ORDER BY k)",
        "sum(f) OVER (ORDER BY k)",
        "count(DISTINCT x) OVER (ORDER BY k)",
        "bool_and(x > 0) OVER (ORDER BY k)",
        "count(x) IGNORE NULLS OVER (ORDER BY k)",
        // One expression without a fix-up keeps the whole window together.
        "row_number() OVER (ORDER BY k), lag(x) OVER (ORDER BY k)",
    ] {
        let window = window(&ctx, &format!("SELECT {select} FROM t")).await;
        assert!(range_window(window.as_ref()).is_none(), "{select}");
        // Windows that need all their rows at once are refused for their
        // functions and frames as well.
        if let Some(unbounded) = window.downcast_ref::<WindowAggExec>() {
            let bounded = BoundedWindowAggExec::try_new(
                unbounded.window_expr().to_vec(),
                Arc::clone(unbounded.input()),
                InputOrderMode::Sorted,
                false,
            )
            .unwrap();
            assert!(range_window(&bounded).is_none(), "{select}");
        }
    }
}
