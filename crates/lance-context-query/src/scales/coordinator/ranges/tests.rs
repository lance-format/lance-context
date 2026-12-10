use datafusion::arrow::array::{
    ArrayRef, BooleanArray, Decimal128Array, Float64Array, Int64Array, StringArray,
    StringViewArray, UInt64Array,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::datasource::MemTable;
use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::physical_plan::displayable;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_distributed::{DistributedCodec, DistributedExec, DistributedExt};
use datafusion_proto::physical_plan::AsExecutionPlan;
use datafusion_proto::protobuf::PhysicalPlanNode;
use lance::io::ObjectStoreRegistry;
use prost::Message;
use url::Url;

use super::super::{stage_graph, ScalesConfig, ScalesExec, TaskPlacement};
use super::*;
use crate::codec::LanceQueryCodec;
use crate::scales::{
    AttemptId, CommittedTask, ExchangeKind, MaterializedReadExec, ObjectCompression, ScalesRuntime,
};
use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};

/// Rows of a batch of the window stages.
const BATCH_ROWS: usize = 8192;

/// The physical plan of `sql` over `t(k, v, f)` in two partitions, with the
/// input of every merge staged as the distributed planner stages it: a
/// stage of `tasks` tasks read through a coalescing boundary, numbered from
/// 1 bottom-up. Coalesced partitions are staged too, in one task.
async fn staged(sql: &str, tasks: usize) -> Arc<dyn ExecutionPlan> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("v", DataType::Int64, false),
        Field::new("f", DataType::Float64, false),
    ]));
    let batch = |start: i64| {
        let ids = start..start + 8;
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from_iter(
                ids.clone().map(|id| (id % 3 != 0).then_some(id % 5)),
            )),
            Arc::new(Int64Array::from_iter_values(ids.clone())),
            Arc::new(Float64Array::from_iter_values(
                ids.map(|id| id as f64 / 2.0),
            )),
        ];
        RecordBatch::try_new(Arc::clone(&schema), columns).unwrap()
    };
    let table = MemTable::try_new(Arc::clone(&schema), vec![vec![batch(0)], vec![batch(8)]]);
    let context = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(2));
    context
        .register_table("t", Arc::new(table.unwrap()))
        .unwrap();
    let plan = context
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let mut num = 0;
    plan.transform_up(|node| {
        let merged = node.downcast_ref::<SortPreservingMergeExec>().is_some();
        let [input] = node.children()[..] else {
            return Ok(Transformed::no(node));
        };
        if !(merged || node.name() == "CoalescePartitionsExec") || input.children().is_empty() {
            return Ok(Transformed::no(node));
        }
        num += 1;
        let tasks = if merged { tasks } else { 1 };
        let boundary = NetworkCoalesceExec::try_new(Arc::clone(input), tasks, 1)?;
        let boundary = numbered(&boundary, Uuid::nil(), num, None)?;
        node.with_new_children(vec![boundary]).map(Transformed::yes)
    })
    .unwrap()
    .data
}

fn shown(plan: &Arc<dyn ExecutionPlan>) -> String {
    displayable(plan.as_ref()).indent(true).to_string()
}

/// The names of `plan`'s operators above its network boundaries.
fn head_operators(plan: &Arc<dyn ExecutionPlan>) -> Vec<String> {
    let mut names = Vec::new();
    plan.apply(|node| {
        names.push(node.name().to_string());
        Ok(if node.is_network_boundary() {
            TreeNodeRecursion::Jump
        } else {
            TreeNodeRecursion::Continue
        })
    })
    .unwrap();
    names
}

/// Stage `num` of `plan`: its tasks and plan.
fn stage(plan: &Arc<dyn ExecutionPlan>, num: usize) -> (usize, Arc<dyn ExecutionPlan>) {
    let mut found = None;
    plan.apply(|node| {
        if let Some(Stage::Local(stage)) = node
            .as_network_boundary()
            .map(|boundary| boundary.input_stage())
        {
            if stage.num == num {
                found = Some((stage.tasks, Arc::clone(&stage.plan)));
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    found.unwrap_or_else(|| panic!("no stage {num} in\n{}", shown(plan)))
}

/// `head` with its windows over `ranges` ranges where they can be, with no
/// memory limit.
fn over_ranges(head: &Arc<dyn ExecutionPlan>, ranges: usize) -> Arc<dyn ExecutionPlan> {
    let (routed, kept) = route_windows(
        head,
        ranges,
        BATCH_ROWS,
        ObjectCompression::Lz4,
        &MemoryLimit::Infinite,
    )
    .unwrap();
    assert!(kept.is_empty(), "{kept:?}");
    routed
}

/// The window of `head` directly above its first merge.
fn merged_window(head: &Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    let mut found = None;
    head.apply(|node| {
        if node.downcast_ref::<BoundedWindowAggExec>().is_some()
            && node.children()[0]
                .downcast_ref::<SortPreservingMergeExec>()
                .is_some()
        {
            found = Some(Arc::clone(node));
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    found.unwrap()
}

#[tokio::test]
async fn windows_over_merged_sorted_stages_run_over_ranges() {
    for sql in [
        "SELECT k, rank() OVER (ORDER BY k NULLS FIRST), dense_rank() OVER (ORDER BY k NULLS FIRST) FROM t",
        "SELECT v, row_number() OVER (ORDER BY k DESC, v) FROM t",
        "SELECT v, count(*) OVER (ORDER BY k ROWS UNBOUNDED PRECEDING), \
         sum(v) OVER (ORDER BY k RANGE UNBOUNDED PRECEDING), \
         min(f) OVER (ORDER BY k GROUPS UNBOUNDED PRECEDING), max(v) OVER (ORDER BY k) FROM t",
        // Skipping rows reads them all.
        "SELECT v, row_number() OVER (ORDER BY f, v) FROM t OFFSET 1",
    ] {
        let head = staged(sql, 2).await;
        let routed = over_ranges(&head, 3);
        let context = format!("{sql}\n{}", shown(&routed));
        let window = merged_window(&head);
        let RangeWindow { keys, fixups } = range_window(window.as_ref()).unwrap();
        // The head reads the ranges' windows from stage 3, in order.
        let operators = head_operators(&routed);
        assert!(!operators.contains(&"BoundedWindowAggExec".into()), "{context}");
        let mut concat = None;
        routed
            .apply(|node| {
                if node.downcast_ref::<RangeConcatExec>().is_some() {
                    concat = Some(Arc::clone(node));
                }
                Ok(TreeNodeRecursion::Continue)
            })
            .unwrap();
        let concat = concat.unwrap_or_else(|| panic!("no RangeConcatExec: {context}"));
        assert_eq!(concat.schema(), window.schema(), "{context}");
        // With no memory limit, it starts every range at once.
        let starts = concat.downcast_ref::<RangeConcatExec>().unwrap();
        assert_eq!(starts.ranges_at_once(), None, "{context}");
        let exprs = window.downcast_ref::<BoundedWindowAggExec>().unwrap();
        assert_eq!(fixups.len(), exprs.window_expr().len(), "{context}");
        // Stage 3: one task per range sorts it and computes the window,
        // returned in batches of the session's size.
        let (tasks, batches) = stage(&routed, 3);
        assert_eq!(tasks, 3, "{context}");
        let batches = batches.downcast_ref::<CompactBatchesExec>().unwrap();
        assert_eq!(batches.rows(), BATCH_ROWS, "{context}");
        let windows = batches.input();
        assert!(windows.downcast_ref::<BoundedWindowAggExec>().is_some());
        let merge = window.children()[0]
            .downcast_ref::<SortPreservingMergeExec>()
            .unwrap();
        let sort = windows.children()[0].downcast_ref::<SortExec>().unwrap();
        assert_eq!(sort.expr(), merge.expr(), "{context}");
        assert!(!sort.preserve_partitioning(), "{context}");
        let shuffle = sort.input();
        assert!(shuffle.downcast_ref::<NetworkShuffleExec>().is_some());
        assert_eq!(shuffle.properties().partitioning.partition_count(), 1);
        // Stage 2: as many tasks as the sorted stage route its rows.
        let (tasks, route) = stage(&routed, 2);
        assert_eq!(tasks, 2, "{context}");
        let route = route.downcast_ref::<RangeRouteExec>().unwrap();
        assert_eq!(route.keys(), keys.as_slice(), "{context}");
        assert_eq!(route.ranges(), 3);
        assert!(route.splitters().iter().all(|points| points.is_empty()));
        // Stage 1, read task by task, no longer sorts.
        let source = route.input().as_network_boundary().unwrap();
        assert_eq!(source.input_stage().num(), 1);
        assert_eq!(source.input_stage().task_count(), 2);
        let (_, sorted) = stage(&routed, 1);
        assert!(sorted.downcast_ref::<SortExec>().is_none(), "{context}");
        // Neither new stage is reproducible; the source stays so.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let (stages, inputs) = stage_graph::collect(&routed, &pool).unwrap();
        assert_eq!(&*inputs, &[3]);
        let shape: Vec<(usize, ExchangeKind, bool)> = stages
            .iter()
            .map(|(num, stage)| (*num, stage.kind, stage.reproducible))
            .collect();
        assert_eq!(
            shape,
            [
                (1, ExchangeKind::Coalesce, true),
                (2, ExchangeKind::Shuffle, false),
                (3, ExchangeKind::Coalesce, false)
            ],
            "{context}"
        );
    }
}

/// Under a memory limit the head starts the ranges a few at a time, as the
/// decision charges it for; without one, it starts them all at once, as it
/// did before the decision charged it, and the node's fetch governor bounds
/// how many read at a time.
#[tokio::test]
async fn ranges_start_a_few_at_a_time_only_under_a_memory_limit() {
    let head = staged("SELECT v, row_number() OVER (ORDER BY k, v) FROM t", 2).await;
    for (name, limit, at_once) in [
        ("no limit", MemoryLimit::Infinite, None),
        ("an unknown limit", MemoryLimit::Unknown, None),
        (
            "a limit",
            MemoryLimit::Finite(usize::MAX),
            Some(FIRST_READS),
        ),
    ] {
        let (routed, kept) =
            route_windows(&head, 3, BATCH_ROWS, ObjectCompression::Lz4, &limit).unwrap();
        assert!(kept.is_empty(), "{name}: {kept:?}");
        let mut starts = Vec::new();
        routed
            .apply(|node| {
                if let Some(concat) = node.downcast_ref::<RangeConcatExec>() {
                    starts.push(concat.ranges_at_once());
                }
                Ok(TreeNodeRecursion::Continue)
            })
            .unwrap();
        assert_eq!(starts, [at_once], "{name}");
    }
}

#[tokio::test]
async fn other_windows_keep_their_plan() {
    for (sql, tasks) in [
        (
            "SELECT k, rank() OVER (PARTITION BY v ORDER BY k) FROM t",
            2,
        ),
        ("SELECT k, count(*) OVER () FROM t", 2),
        ("SELECT k, ntile(2) OVER (ORDER BY k) FROM t", 2),
        ("SELECT k, lag(v) OVER (ORDER BY k) FROM t", 2),
        ("SELECT k, avg(v) OVER (ORDER BY k) FROM t", 2),
        ("SELECT k, sum(f) OVER (ORDER BY k) FROM t", 2),
        ("SELECT k, first_value(v) OVER (ORDER BY k) FROM t", 2),
        (
            "SELECT k, sum(v) OVER (ORDER BY k ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) FROM t",
            2,
        ),
        // Limits stop reading early.
        ("SELECT k, rank() OVER (ORDER BY k) FROM t LIMIT 3", 2),
        (
            "SELECT v, row_number() OVER (ORDER BY k, v) AS r FROM t ORDER BY r LIMIT 3",
            2,
        ),
        // A sorted stage of one task.
        ("SELECT k, rank() OVER (ORDER BY k) FROM t", 1),
    ] {
        let head = staged(sql, tasks).await;
        let routed = over_ranges(&head, 3);
        assert_eq!(shown(&routed), shown(&head), "{sql}");
    }
    // A window whose input is not a staged merge.
    let head = staged("SELECT k, rank() OVER (ORDER BY k) FROM t", 2).await;
    let window = merged_window(&head);
    let merge = window.children()[0];
    let unstaged = Arc::clone(&window)
        .with_new_children(vec![Arc::clone(merge)
            .with_new_children(vec![Arc::clone(merge.children()[0].children()[0])])
            .unwrap()])
        .unwrap();
    assert_eq!(shown(&over_ranges(&unstaged, 3)), shown(&unstaged));
}

#[tokio::test]
async fn windows_with_a_filter_keep_their_plan() {
    // datafusion-proto encodes the window without its filter, so a task
    // would aggregate every row.
    for sql in [
        "SELECT k, count(*) FILTER (WHERE v > 3) OVER (ORDER BY k) FROM t",
        "SELECT k, rank() OVER (ORDER BY k), max(v) FILTER (WHERE f > 2) OVER (ORDER BY k) FROM t",
    ] {
        let filtered = staged(sql, 2).await;
        assert!(range_window(merged_window(&filtered).as_ref()).is_some());
        let routed = over_ranges(&filtered, 3);
        assert_eq!(shown(&routed), shown(&filtered), "{sql}");
    }
    let unfiltered = staged("SELECT k, count(*) OVER (ORDER BY k) FROM t", 2).await;
    let routed = over_ranges(&unfiltered, 3);
    assert!(head_operators(&routed).contains(&"RangeConcatExec".into()));
}

#[tokio::test]
async fn windows_above_a_routed_window_stay_in_the_head() {
    // The outer window reads the inner one's output, not a merge.
    let head = staged(
        "SELECT v, r, rank() OVER (ORDER BY r DESC) FROM \
         (SELECT v, rank() OVER (ORDER BY k) AS r FROM t)",
        2,
    )
    .await;
    let routed = over_ranges(&head, 4);
    let operators = head_operators(&routed);
    let window = operators
        .iter()
        .position(|name| name == "BoundedWindowAggExec");
    let concat = operators.iter().position(|name| name == "RangeConcatExec");
    assert!(window.is_some() && window < concat, "{operators:?}");
    // The new stages are numbered after the sorted stage.
    let (tasks, windows) = stage(&routed, 3);
    assert_eq!(tasks, 4);
    let batches = windows.downcast_ref::<CompactBatchesExec>().unwrap();
    assert!(batches
        .input()
        .downcast_ref::<BoundedWindowAggExec>()
        .is_some());
}

/// A window over the merged outputs of a stage, as [`staged`] plans it,
/// with ten window columns of eight bytes over `k` and `v`: its window
/// stage's rows are six times as wide as its sorted stage's.
fn wide_sql() -> String {
    let columns: Vec<String> = [
        "row_number()",
        "rank()",
        "dense_rank()",
        "count(*)",
        "count(k)",
        "sum(v)",
        "min(v)",
        "max(v)",
        "sum(k)",
        "max(k)",
    ]
    .iter()
    .map(|function| format!("{function} OVER (ORDER BY k, v)"))
    .collect();
    format!("SELECT v, {} FROM t", columns.join(", "))
}

/// What planning estimates, every column as narrow as its type allows,
/// that the head holds to start one range of `head`'s window over `ranges`
/// ranges, whose first batch is full; and that the planned head holds to
/// start merging the sorted stage's partitions, with a full first batch
/// each: each held twice, every first frame read at once, and each task's
/// index.
fn startup_bytes(
    head: &Arc<dyn ExecutionPlan>,
    ranges: usize,
    compression: ObjectCompression,
) -> (usize, usize) {
    let range = FirstBatches::at_least(merged_window(head).schema(), BATCH_ROWS, compression);
    // `k`, a validity bit, `v`, five window columns that are never NULL
    // and five that may be.
    assert_eq!(range.row_bytes, (65 + 64 + 5 * 64 + 5 * 65) / 8);
    let (tasks, sorted) = stage(head, 1);
    let partitions = sorted.properties().partitioning.partition_count();
    let frames = FirstBatches::at_least(sorted.schema(), BATCH_ROWS, compression);
    assert_eq!(frames.row_bytes, (65 + 64) / 8);
    let decoded = frames.decoded(BATCH_ROWS, 1);
    let start = 2 * decoded
        + frame_read_bytes(decoded, &sorted.schema(), compression)
        + index_read_bytes(partitions, partitions);
    (
        range.charge(ranges, 1, BATCH_ROWS),
        tasks * partitions * start,
    )
}

/// Under a memory limit, a window stays as planned when half the limit
/// cannot hold what the head would to start one range whose first batch
/// is full, and the planned head needs less to start (here, merging the
/// four partitions of a sorted stage six times narrower than the window
/// stage); it runs over ranges when half the limit can hold one range, or
/// with no limit.
#[tokio::test]
async fn windows_whose_planned_head_needs_less_than_one_range_stay_planned() {
    let head = staged(&wide_sql(), 2).await;
    let (one_range, planned) = startup_bytes(&head, 3, ObjectCompression::Lz4);
    assert!(planned < one_range, "{planned} {one_range}");
    let route = |limit: MemoryLimit| {
        route_windows(&head, 3, BATCH_ROWS, ObjectCompression::Lz4, &limit).unwrap()
    };
    for limit in [
        MemoryLimit::Infinite,
        MemoryLimit::Unknown,
        MemoryLimit::Finite(2 * one_range),
    ] {
        let (routed, kept) = route(limit);
        assert!(kept.is_empty(), "{kept:?}");
        assert!(head_operators(&routed).contains(&"RangeConcatExec".into()));
    }
    let (as_planned, kept) = route(MemoryLimit::Finite(2 * one_range - 1));
    assert_eq!(shown(&as_planned), shown(&head));
    assert_eq!(
        kept,
        [KeptWindow {
            stage: 1,
            ranges: 3,
            one_range_bytes: one_range,
            planned_head_bytes: planned,
            share_bytes: one_range - 1,
        }]
    );
}

/// The planned head pays a frame read's fixed cost, the codec's workspace,
/// for every partition of the sorted stage it merges, where one range pays
/// it once. With zstd's workspace (16 MiB), or with more partitions, the
/// planned head needs more than one range, and the window runs over ranges
/// even when half the limit cannot hold one: the decision then gives one
/// range every row.
#[tokio::test]
async fn windows_whose_planned_head_needs_more_than_one_range_run_over_ranges() {
    for (tasks, compression) in [
        (2, ObjectCompression::Zstd),
        (8, ObjectCompression::Lz4),
        (8, ObjectCompression::Zstd),
    ] {
        let head = staged(&wide_sql(), tasks).await;
        let (one_range, planned) = startup_bytes(&head, 3, compression);
        let context = format!("{tasks} tasks, {compression:?}: {one_range} {planned}");
        assert!(planned >= one_range, "{context}");
        let limit = MemoryLimit::Finite(2 * one_range - 1);
        let (routed, kept) = route_windows(&head, 3, BATCH_ROWS, compression, &limit).unwrap();
        assert!(kept.is_empty(), "{context}: {kept:?}");
        assert!(
            head_operators(&routed).contains(&"RangeConcatExec".into()),
            "{context}"
        );
    }
}

/// The `ScalesExec` line of EXPLAIN, and the query's progress (which its
/// stats report), say why a window that could run over ranges runs as
/// planned.
#[tokio::test]
async fn explain_and_progress_say_why_a_window_runs_as_planned() {
    #[derive(Debug)]
    struct Local(Url);

    impl TaskPlacement for Local {
        fn owner(&self) -> &Url {
            &self.0
        }

        fn ready_workers(&self) -> Vec<Url> {
            vec![self.0.clone()]
        }
    }

    let head = staged(&wide_sql(), 2).await;
    let plan: Arc<dyn ExecutionPlan> = Arc::new(DistributedExec::new(Arc::clone(&head)));
    let mut config = ScalesConfig::new("memory:///ranges");
    config.range_window_tasks = 3;
    let (one_range, planned) = startup_bytes(&head, 3, config.compression);
    let under = |limit: usize| {
        ScalesExec::try_new(
            &plan,
            "q",
            config.clone(),
            runtime(),
            Arc::new(Local(Url::parse("http://127.0.0.1:1234").unwrap())),
        )
        .unwrap()
        .with_range_windows(BATCH_ROWS, MemoryLimit::Finite(limit))
        .unwrap()
    };
    let kept = under(2 * one_range - 1);
    let line = displayable(&kept).one_line().to_string();
    assert!(
        line.contains(&format!(
            ", kept window over stage 1=[one_range_exceeds_memory, ranges=3, \
             one_range_bytes={one_range}, planned_head_bytes={planned}, \
             memory_share_bytes={}]",
            one_range - 1
        )),
        "{line}"
    );
    assert_eq!(
        kept.progress().snapshot().kept_windows,
        [KeptWindow {
            stage: 1,
            ranges: 3,
            one_range_bytes: one_range,
            planned_head_bytes: planned,
            share_bytes: one_range - 1,
        }]
    );
    let routed = under(2 * one_range);
    let line = displayable(&routed).one_line().to_string();
    assert!(!line.contains("kept window"), "{line}");
    assert!(routed.progress().snapshot().kept_windows.is_empty());
}

/// A window stage of `id` and `s`, routed, and `rn`, `c`, `d` and `m`,
/// the window's: `row_number`, `count`, a decimal `sum` and a `max` of `s`.
fn window_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("s", DataType::Utf8, true),
        Field::new("rn", DataType::UInt64, false),
        Field::new("c", DataType::Int64, false),
        Field::new("d", DataType::Decimal128(38, 10), true),
        Field::new("m", DataType::Utf8, true),
    ]))
}

/// `rows` rows of the window stage from `first`, `s` of up to `longest`
/// bytes (NULL every seventh row) and the window's columns over them, in
/// buffers of their own, as the stage returns them.
fn window_rows(first: i64, rows: usize, longest: usize) -> RecordBatch {
    let ids: Vec<i64> = (first..first + rows as i64).collect();
    let s: Vec<Option<String>> = ids
        .iter()
        .map(|id| (id % 7 != 0).then(|| "x".repeat(*id as usize * 37 % (longest + 1))))
        .collect();
    let mut max: Option<String> = None;
    let m: Vec<Option<String>> = s
        .iter()
        .map(|value| {
            if value > &max {
                max.clone_from(value);
            }
            max.clone()
        })
        .collect();
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(ids.clone())),
        Arc::new(StringArray::from(s)),
        Arc::new(UInt64Array::from_iter_values(1..=rows as u64)),
        Arc::new(Int64Array::from_iter_values(1..=rows as i64)),
        Arc::new(
            Decimal128Array::from_iter(ids.iter().map(|id| (id % 5 != 0).then_some(*id as i128)))
                .with_precision_and_scale(38, 10)
                .unwrap(),
        ),
        Arc::new(StringArray::from(m)),
    ];
    let batch = RecordBatch::try_new(window_schema(), columns).unwrap();
    let indices: Vec<(usize, usize)> = (0..rows).map(|row| (0, row)).collect();
    datafusion::arrow::compute::interleave_record_batch(&[&batch], &indices).unwrap()
}

/// `batch` after an Arrow IPC round trip with LZ4, as a reader decodes and
/// keeps it ([`crate::scales::storage::own_buffers`]).
fn decoded(batch: &RecordBatch) -> RecordBatch {
    use datafusion::arrow::ipc::reader::StreamReader;
    use datafusion::arrow::ipc::writer::{IpcWriteOptions, StreamWriter};
    use datafusion::arrow::ipc::CompressionType;
    let options = IpcWriteOptions::default()
        .try_with_compression(Some(CompressionType::LZ4_FRAME))
        .unwrap();
    let mut bytes = Vec::new();
    let mut writer =
        StreamWriter::try_new_with_options(&mut bytes, &batch.schema(), options).unwrap();
    writer.write(batch).unwrap();
    writer.finish().unwrap();
    drop(writer);
    let mut reader = StreamReader::try_new(std::io::Cursor::new(bytes), None).unwrap();
    crate::scales::storage::own_buffers(reader.next().unwrap().unwrap()).unwrap()
}

/// The estimate covers the window stage's frames, as written and as read:
/// a row is as wide as the sampled routed rows plus each window column's
/// width (a `max` of strings as wide as the longest sampled argument), and
/// each frame adds every column's fixed bytes. It stays within a small
/// factor of them.
#[test]
fn the_window_stages_frames_are_estimated_from_its_schema() {
    for (rows, longest) in [(100, 200), (1, 200), (100, 0), (8192, 40)] {
        let frame = window_rows(1, rows, longest);
        // The sample decodes whole frames of the routed columns.
        let routed = decoded(&frame.project(&[0, 1]).unwrap());
        let routed_row_bytes = routed.get_array_memory_size().div_ceil(rows);
        let first = FirstBatches::new(
            window_schema(),
            2,
            routed_row_bytes,
            &[0, 0, 0, longest],
            rows,
            ObjectCompression::Lz4,
        );
        let estimate = first.decoded(rows, 1);
        let context = format!("{rows} rows of up to {longest} bytes: estimate {estimate}");
        for batch in [&frame, &decoded(&frame)] {
            let bytes = batch.get_array_memory_size();
            assert!(bytes <= estimate, "{context}, frame {bytes}");
            assert!(estimate <= 2 * bytes + 1024, "{context}, frame {bytes}");
        }
    }
    // Narrow routed rows under many window columns: the routed rows'
    // width alone would miss most of the frame.
    let mut fields = vec![Field::new("id", DataType::Int64, false)];
    fields.extend((0..18).map(|column| Field::new(format!("w{column}"), DataType::UInt64, true)));
    let schema = Arc::new(Schema::new(fields));
    let mut columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(0..100))];
    columns.extend((0..18).map(|_| Arc::new(UInt64Array::from_iter_values(0..100)) as ArrayRef));
    let frame = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
    let routed_row_bytes = frame
        .project(&[0])
        .unwrap()
        .get_array_memory_size()
        .div_ceil(100);
    let first = FirstBatches::new(
        schema,
        1,
        routed_row_bytes,
        &[],
        100,
        ObjectCompression::Lz4,
    );
    let bytes = frame.get_array_memory_size();
    assert!(100 * routed_row_bytes < bytes / 10);
    let estimate = first.decoded(100, 1);
    assert!(
        bytes <= estimate && estimate <= 2 * bytes,
        "{bytes} {estimate}"
    );
    assert!(decoded(&frame).get_array_memory_size() <= estimate);
}

#[test]
fn window_columns_are_as_wide_as_their_type_or_longest_value() {
    assert_eq!(window_column_bytes(&DataType::UInt64, 1000), 9);
    assert_eq!(window_column_bytes(&DataType::Decimal128(38, 10), 0), 17);
    assert_eq!(window_column_bytes(&DataType::Boolean, 0), 2);
    assert_eq!(window_column_bytes(&DataType::FixedSizeBinary(5), 0), 6);
    assert_eq!(window_column_bytes(&DataType::Utf8, 30), 35);
    assert_eq!(window_column_bytes(&DataType::LargeBinary, 30), 39);
    assert_eq!(window_column_bytes(&DataType::Utf8View, 30), 47);
    let strings = StringArray::from(vec![Some("ab"), None, Some("abcd"), Some("")]);
    assert_eq!(longest_value(&strings), 4);
    assert_eq!(longest_value(&strings.slice(0, 2)), 2);
    let views = StringViewArray::from(vec![Some("a".repeat(40)), None, Some("b".into())]);
    assert_eq!(longest_value(&views), 40);
    assert_eq!(longest_value(&Int64Array::from(vec![1, 2])), 0);
}

/// Before any row is known, a column counts as narrow as its type and
/// nullability allow: a boolean or validity takes a bit, validity only
/// where NULLs may be, strings and bytes their offsets or views, and types
/// of no fixed width nothing more. So planning counts narrow routed rows
/// as the decision does once it has sampled them, or fewer bytes: fifty
/// booleans under a row number take 14 bytes a row, where a byte for
/// every boolean and every validity bitmap would take 109.
#[test]
fn planning_counts_columns_as_narrow_as_their_type_allows() {
    let bits = |data_type: DataType, nullable: bool| {
        least_column_bits(&Field::new("c", data_type, nullable))
    };
    assert_eq!(bits(DataType::Boolean, false), 1);
    assert_eq!(bits(DataType::Boolean, true), 2);
    assert_eq!(bits(DataType::Int8, false), 8);
    assert_eq!(bits(DataType::Int64, true), 65);
    assert_eq!(bits(DataType::Decimal128(38, 10), false), 128);
    assert_eq!(bits(DataType::FixedSizeBinary(5), false), 40);
    assert_eq!(bits(DataType::Utf8, true), 33);
    assert_eq!(bits(DataType::LargeBinary, false), 64);
    assert_eq!(bits(DataType::Utf8View, false), 128);
    assert_eq!(bits(DataType::new_list(DataType::Int64, true), true), 1);

    let mut fields: Vec<Field> = (0..50)
        .map(|column| Field::new(format!("b{column}"), DataType::Boolean, false))
        .collect();
    fields.push(Field::new("rn", DataType::UInt64, false));
    let schema = Arc::new(Schema::new(fields));
    let planning = FirstBatches::at_least(Arc::clone(&schema), BATCH_ROWS, ObjectCompression::Lz4);
    assert_eq!(planning.row_bytes, (50 + 64) / 8);
    // The decision samples the routed booleans' frames, decoded.
    let routed = RecordBatch::try_new(
        Arc::new(schema.project(&(0..50).collect::<Vec<_>>()).unwrap()),
        (0..50)
            .map(|column| {
                let values: Vec<bool> =
                    (0..BATCH_ROWS).map(|row| (row + column) % 3 == 0).collect();
                Arc::new(BooleanArray::from(values)) as ArrayRef
            })
            .collect(),
    )
    .unwrap();
    let sampled = decoded(&routed)
        .get_array_memory_size()
        .div_ceil(BATCH_ROWS);
    let decision = FirstBatches::new(
        Arc::clone(&schema),
        50,
        sampled,
        &[],
        BATCH_ROWS,
        ObjectCompression::Lz4,
    );
    assert!(
        planning.row_bytes <= decision.row_bytes,
        "{} {}",
        planning.row_bytes,
        decision.row_bytes
    );
    assert!(planning.charge(16, 1, BATCH_ROWS) <= decision.charge(16, 1, BATCH_ROWS));
}

/// What `first` charges to start `ranges` ranges that share `rows` rows,
/// every range of `with_rows` holding a first batch.
fn charged(first: &FirstBatches, ranges: usize, with_rows: usize, rows: usize) -> usize {
    first.charge(ranges, with_rows.min(rows), rows)
}

#[test]
fn only_ranges_the_head_can_start_in_half_the_limit_receive_rows() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("rn", DataType::UInt64, false),
    ]));
    // Rows of 16 sampled bytes and a row number, in frames of 1000 rows.
    let first = FirstBatches::new(
        Arc::clone(&schema),
        1,
        16,
        &[],
        1000,
        ObjectCompression::Lz4,
    );
    assert_eq!(first.row_bytes, 25);
    let decoded = 25_000 + frame_bytes(&schema);
    // The head holds each first batch twice, reads two at once, and holds
    // every range's index.
    let read = frame_read_bytes(decoded, &schema, ObjectCompression::Lz4);
    let index = |frames| index_read_bytes(frames, 1);
    assert_eq!(
        first.charge(64, 1, 1_000_000),
        2 * decoded + read + index(1001) + 63 * index(0)
    );
    assert_eq!(
        first.charge(64, 3, 1_000_000),
        6 * decoded + 2 * read + index(1003) + 63 * index(0)
    );
    let ranges =
        |limit: usize, rows: u64| affordable_ranges(64, MemoryLimit::Finite(limit), rows, &first);
    // As many ranges as half the limit starts, at least one.
    for with_rows in [2, 3, 10, 63] {
        let limit = 2 * charged(&first, 64, with_rows, 1_000_000);
        assert_eq!(ranges(limit, 1_000_000), with_rows);
        assert_eq!(ranges(limit - 2, 1_000_000), with_rows - 1);
    }
    assert_eq!(ranges(2 * charged(&first, 64, 1, 1_000_000), 1_000_000), 1);
    assert_eq!(ranges(1, 1_000_000), 1);
    // Ten rows reach ten ranges at most: every range once ten fit.
    let ten = 2 * charged(&first, 64, 10, 10);
    assert_eq!(ranges(ten, 10), 64);
    assert_eq!(ranges(ten - 2, 10), 9);
    // Without a limit, or without rows, every range.
    let all = |limit, rows| affordable_ranges(64, limit, rows, &first);
    assert_eq!(all(MemoryLimit::Infinite, u64::MAX), 64);
    assert_eq!(all(MemoryLimit::Unknown, u64::MAX), 64);
    assert_eq!(all(MemoryLimit::Finite(2 * 64 * index(0)), 0), 64);
    // Charges saturate rather than overflow.
    assert_eq!(all(MemoryLimit::Finite(usize::MAX), u64::MAX), 64);
    let huge = FirstBatches::new(schema, 1, usize::MAX, &[], 8192, ObjectCompression::Zstd);
    assert_eq!(
        affordable_ranges(64, MemoryLimit::Finite(usize::MAX), u64::MAX, &huge),
        1
    );
}

fn runtime() -> Arc<ScalesRuntime> {
    Arc::new(ScalesRuntime::new(
        Arc::new(ObjectStoreRegistry::default()),
        None,
    ))
}

/// `plan` with every network boundary replaced by a reader of an empty
/// committed stage, as a task decodes it.
fn reading(plan: &Arc<dyn ExecutionPlan>, runtime: &Arc<ScalesRuntime>) -> Arc<dyn ExecutionPlan> {
    Arc::clone(plan)
        .transform_down(|node| {
            let Some(boundary) = node.as_network_boundary() else {
                return Ok(Transformed::no(node));
            };
            let manifest = StageManifest {
                query: "q".into(),
                stage: boundary.input_stage().num(),
                generation: 0,
                tasks: Vec::new(),
            };
            let reader = MaterializedReadExec::decoded(
                super::super::exchange_kind(&node)?,
                "memory://ranges".into(),
                Arc::new(manifest),
                node.schema(),
                node.properties().partitioning.clone(),
                Arc::clone(runtime),
            );
            let reader: Arc<dyn ExecutionPlan> = Arc::new(reader);
            Ok(Transformed::new(reader, true, TreeNodeRecursion::Jump))
        })
        .unwrap()
        .data
}

#[tokio::test]
async fn routed_stages_keep_their_plans_once_encoded() {
    let head = staged(
        "SELECT v, rank() OVER (ORDER BY k DESC NULLS FIRST, v), \
         max(f) OVER (ORDER BY k DESC NULLS FIRST, v) FROM t",
        2,
    )
    .await;
    let routed = over_ranges(&head, 3);
    let runtime = runtime();
    let opener = Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default()));
    let config = SessionConfig::new().with_distributed_user_codec(
        LanceQueryCodec::new(opener).with_scales(Arc::clone(&runtime)),
    );
    let codec = DistributedCodec::new_combined_with_user(&config);
    let context = SessionContext::new_with_config(config.clone()).task_ctx();
    let route = stage(&routed, 2).1;
    let route = route.downcast_ref::<RangeRouteExec>().unwrap();
    // NULLs first, then descending `k`; ascending `v`.
    let split_points: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(vec![None, Some(4)])),
        Arc::new(Int64Array::from(vec![1, 2])),
    ];
    let route: Arc<dyn ExecutionPlan> = Arc::new(
        RangeRouteExec::try_new(
            reading(route.input(), &runtime),
            route.keys().to_vec(),
            split_points.clone(),
            3,
        )
        .unwrap(),
    );
    let windows = reading(&stage(&routed, 3).1, &runtime);
    for plan in [route, windows] {
        // As staged execution encodes the plans of its tasks: through the
        // encoder that refuses windows it would compute wrongly.
        let bytes = crate::codec::encode_plan(Arc::clone(&plan), &codec)
            .unwrap()
            .encode_to_vec();
        let decoded = PhysicalPlanNode::try_decode(&bytes)
            .unwrap()
            .try_into_physical_plan(&context, &codec)
            .unwrap();
        assert_eq!(shown(&decoded), shown(&plan));
        if let Some(route) = decoded.downcast_ref::<RangeRouteExec>() {
            assert_eq!(route.splitters(), split_points.as_slice());
        }
    }
}

/// Stage 1 of query `q`, committed in `storage` by a task per range of
/// `tasks`, each writing the range's keys as its one indexed output.
async fn committed(
    storage: &ScalesStorage,
    schema: &SchemaRef,
    pool: &Arc<dyn MemoryPool>,
    tasks: &[std::ops::Range<i64>],
) -> StageManifest {
    let mut committed = Vec::new();
    for (task, keys) in tasks.iter().enumerate() {
        let keys: ArrayRef = Arc::new(Int64Array::from_iter_values(keys.clone()));
        let batch = RecordBatch::try_new(Arc::clone(schema), vec![keys]).unwrap();
        let output =
            RecordBatchStreamAdapter::new(Arc::clone(schema), futures::stream::iter([Ok(batch)]));
        let attempt = AttemptId {
            query: "q".into(),
            stage: 1,
            task,
            attempt: 0,
        };
        let partitions = storage
            .write_indexed(
                &attempt,
                Arc::clone(schema),
                vec![Box::pin(output)],
                ObjectCompression::None,
                Arc::clone(pool),
            )
            .await
            .unwrap();
        committed.push(CommittedTask {
            task,
            attempt: 0,
            worker: "w".into(),
            partitions,
        });
    }
    StageManifest {
        query: "q".into(),
        stage: 1,
        generation: 0,
        tasks: committed,
    }
}

#[tokio::test]
async fn outputs_that_cannot_be_read_are_left_out_of_the_sample() {
    let dir = tempfile::tempdir().unwrap();
    let storage = ScalesStorage::open(
        Arc::new(ObjectStoreRegistry::default()),
        dir.path().to_str().unwrap(),
        None,
    )
    .await
    .unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
    let schema: SchemaRef = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    // Task `i` commits the keys from 100 * i.
    let manifest = committed(&storage, &schema, &pool, &[0..100, 100..200, 200..300]).await;
    let keys = [PhysicalSortExpr::new_default(Arc::new(Column::new("k", 0)))];
    let sample = Sample {
        storage: &storage,
        schema: Arc::clone(&schema),
        keys: &keys,
        keys_schema: splitters_schema(&keys, &schema).unwrap(),
        values: Vec::new(),
        pool: &pool,
    };
    // The tasks whose keys were sampled.
    let tasks = |sampled: &Sampled| -> Vec<i64> {
        let mut tasks: Vec<i64> = sampled
            .keys
            .iter()
            .flat_map(|batch| {
                let keys = batch.column(0).as_any().downcast_ref::<Int64Array>();
                keys.unwrap()
                    .values()
                    .iter()
                    .map(|key| key / 100)
                    .collect::<Vec<_>>()
            })
            .collect();
        tasks.sort_unstable();
        tasks.dedup();
        tasks
    };
    let all = sample.keys(&manifest, 2).await.unwrap();
    assert_eq!((tasks(&all), all.unreadable), (vec![0, 1, 2], 0));
    // Task 1's output is lost: the other tasks' keys are sampled.
    let path = |task: usize| manifest.tasks[task].partitions[0].path.clone();
    storage.remove_object(&path(1)).await.unwrap();
    let rest = sample.keys(&manifest, 2).await.unwrap();
    assert_eq!((tasks(&rest), rest.unreadable), (vec![0, 2], 1));
    // No output can be read: choosing the split points fails.
    for task in [0, 2] {
        storage.remove_object(&path(task)).await.unwrap();
    }
    let error = sample.keys(&manifest, 2).await.err().unwrap();
    assert_eq!(
        error.code,
        ErrorCode::IntermediateMissing,
        "{}",
        error.message
    );
    drop((all, rest));
    assert_eq!(pool.reserved(), 0);
}
