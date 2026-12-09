use datafusion::arrow::array::{ArrayRef, Float64Array, Int64Array};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::datasource::MemTable;
use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::physical_plan::displayable;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_distributed::{DistributedCodec, DistributedExt};
use datafusion_proto::physical_plan::AsExecutionPlan;
use datafusion_proto::protobuf::PhysicalPlanNode;
use lance::io::ObjectStoreRegistry;
use prost::Message;

use super::super::stage_graph;
use super::*;
use crate::codec::LanceQueryCodec;
use crate::scales::{
    AttemptId, CommittedTask, ExchangeKind, MaterializedReadExec, ObjectCompression, ScalesRuntime,
};
use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};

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
        let routed = route_windows(&head, 3).unwrap();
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
        let exprs = window.downcast_ref::<BoundedWindowAggExec>().unwrap();
        assert_eq!(fixups.len(), exprs.window_expr().len(), "{context}");
        // Stage 3: one task per range sorts it and computes the window.
        let (tasks, windows) = stage(&routed, 3);
        assert_eq!(tasks, 3, "{context}");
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
        let routed = route_windows(&head, 3).unwrap();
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
    assert_eq!(
        shown(&route_windows(&unstaged, 3).unwrap()),
        shown(&unstaged)
    );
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
        let routed = route_windows(&filtered, 3).unwrap();
        assert_eq!(shown(&routed), shown(&filtered), "{sql}");
    }
    let unfiltered = staged("SELECT k, count(*) OVER (ORDER BY k) FROM t", 2).await;
    let routed = route_windows(&unfiltered, 3).unwrap();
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
    let routed = route_windows(&head, 4).unwrap();
    let operators = head_operators(&routed);
    let window = operators
        .iter()
        .position(|name| name == "BoundedWindowAggExec");
    let concat = operators.iter().position(|name| name == "RangeConcatExec");
    assert!(window.is_some() && window < concat, "{operators:?}");
    // The new stages are numbered after the sorted stage.
    let (tasks, windows) = stage(&routed, 3);
    assert_eq!(tasks, 4);
    assert!(windows.downcast_ref::<BoundedWindowAggExec>().is_some());
}

#[test]
fn only_ranges_whose_first_batches_the_head_can_read_at_once_receive_rows() {
    // Reading a batch charges 4 times its bytes plus 100 kB: 500 kB for a
    // batch of 1000 rows of 100 bytes.
    let frame = |bytes: usize| bytes.saturating_mul(4).saturating_add(100_000);
    let ranges =
        |limit: MemoryLimit, rows: u64| affordable_ranges(64, limit, rows, 100, 1000, frame);
    // Without a limit, every range.
    assert_eq!(ranges(MemoryLimit::Infinite, u64::MAX), 64);
    assert_eq!(ranges(MemoryLimit::Unknown, u64::MAX), 64);
    // Every range when the first batches fit in half the limit however the
    // rows fall: 1000 rows in one batch (500 kB) and an empty batch for
    // each of the other 63 ranges (6.3 MB).
    assert_eq!(ranges(MemoryLimit::Finite(13_600_000), 1000), 64);
    // Otherwise as many as half the limit reads full first batches of.
    assert_eq!(ranges(MemoryLimit::Finite(13_599_999), 1000), 13);
    // Ten rows reach ten ranges at most (104 kB and 900 kB).
    assert_eq!(ranges(MemoryLimit::Finite(2_008_000), 10), 64);
    assert_eq!(ranges(MemoryLimit::Finite(2_007_999), 10), 2);
    assert_eq!(ranges(MemoryLimit::Finite(8_000_000), 1_000_000), 8);
    assert_eq!(ranges(MemoryLimit::Finite(8_999_999), u64::MAX), 8);
    assert_eq!(ranges(MemoryLimit::Finite(9_000_000), u64::MAX), 9);
    // At least one range, at most all of them.
    assert_eq!(ranges(MemoryLimit::Finite(1), u64::MAX), 1);
    assert_eq!(ranges(MemoryLimit::Finite(usize::MAX), u64::MAX), 64);
    // Charges saturate rather than overflow.
    let huge = affordable_ranges(
        64,
        MemoryLimit::Finite(usize::MAX),
        u64::MAX,
        usize::MAX,
        8192,
        frame,
    );
    assert_eq!(huge, 1);
    // Nothing sampled (no rows): every range.
    assert_eq!(
        affordable_ranges(64, MemoryLimit::Finite(1), 0, 0, 1000, frame),
        64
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
    let routed = route_windows(&head, 3).unwrap();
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
        let bytes = PhysicalPlanNode::try_from_physical_plan(Arc::clone(&plan), &codec)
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
