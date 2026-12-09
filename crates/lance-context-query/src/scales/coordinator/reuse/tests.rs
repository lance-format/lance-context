use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::{JoinType, NullEquality};
use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::expressions::{lit, BinaryExpr, Column, DynamicFilterPhysicalExpr};
use datafusion::physical_expr::{Partitioning, PhysicalExpr};
use datafusion::physical_plan::displayable;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::PartitionMode;
use datafusion::physical_plan::limit::GlobalLimitExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion_distributed::{
    DistributedExt, NetworkBoundary, NetworkCoalesceExec, NetworkShuffleExec,
};
use lance::io::ObjectStoreRegistry;

use super::super::stage_graph;
use super::*;
use crate::codec::LanceQueryCodec;
use crate::error::ErrorCode;
use crate::error::QueryError;
use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};

fn runtime() -> Arc<ScalesRuntime> {
    Arc::new(ScalesRuntime::new(
        Arc::new(ObjectStoreRegistry::default()),
        None,
    ))
}

/// A session with the codecs of staged tasks.
fn config(runtime: &Arc<ScalesRuntime>) -> SessionConfig {
    let opener = Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default()));
    SessionConfig::new()
        .with_distributed_user_codec(LanceQueryCodec::new(opener).with_scales(Arc::clone(runtime)))
}

fn pool() -> Arc<dyn MemoryPool> {
    Arc::new(GreedyMemoryPool::new(1 << 20))
}

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]))
}

fn column() -> Arc<dyn PhysicalExpr> {
    Arc::new(Column::new("k", 0))
}

/// Rows of `k` above `min`.
fn above(input: Arc<dyn ExecutionPlan>, min: i64) -> Arc<dyn ExecutionPlan> {
    let predicate = Arc::new(BinaryExpr::new(column(), Operator::Gt, lit(min)));
    Arc::new(FilterExec::try_new(predicate, input).unwrap())
}

fn scan() -> Arc<dyn ExecutionPlan> {
    Arc::new(EmptyExec::new(schema()))
}

fn numbered(boundary: Arc<dyn NetworkBoundary>, num: usize) -> Arc<dyn ExecutionPlan> {
    let Stage::Local(stage) = boundary.input_stage() else {
        panic!("a new boundary must contain a local stage");
    };
    let mut stage = stage.clone();
    stage.num = num;
    boundary.with_input_stage(Stage::Local(stage)).unwrap()
}

/// Stage `num` of `tasks` tasks running `plan`, read in full by one task.
fn coalesced(plan: Arc<dyn ExecutionPlan>, num: usize, tasks: usize) -> Arc<dyn ExecutionPlan> {
    numbered(
        Arc::new(NetworkCoalesceExec::try_new(plan, tasks, 1).unwrap()),
        num,
    )
}

/// Stage `num` of two tasks running `plan`, shuffled by `k`.
fn shuffled(plan: Arc<dyn ExecutionPlan>, num: usize) -> Arc<dyn ExecutionPlan> {
    let repartition =
        RepartitionExec::try_new(plan, Partitioning::Hash(vec![column()], 4)).unwrap();
    numbered(
        Arc::new(NetworkShuffleExec::try_new(Arc::new(repartition), 2).unwrap()),
        num,
    )
}

fn union(inputs: Vec<Arc<dyn ExecutionPlan>>) -> Arc<dyn ExecutionPlan> {
    UnionExec::try_new(inputs).unwrap()
}

/// The stage numbers `plan`'s boundaries read, without the stages below.
fn reads(plan: &Arc<dyn ExecutionPlan>) -> Vec<usize> {
    let mut stages = Vec::new();
    plan.apply(|node| {
        Ok(match node.as_network_boundary() {
            Some(boundary) => {
                stages.push(boundary.input_stage().num());
                TreeNodeRecursion::Jump
            }
            None => TreeNodeRecursion::Continue,
        })
    })
    .unwrap();
    stages
}

/// The plan of stage `num` as `plan` reads it.
fn stage_plan(plan: &Arc<dyn ExecutionPlan>, num: usize) -> Arc<dyn ExecutionPlan> {
    let mut found = None;
    plan.apply(|node| {
        if let Some(boundary) = node.as_network_boundary() {
            if let Stage::Local(stage) = boundary.input_stage() {
                if stage.num == num {
                    found = Some(Arc::clone(&stage.plan));
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    found.unwrap_or_else(|| panic!("no stage {num}"))
}

fn reuse(head: &Arc<dyn ExecutionPlan>) -> (Arc<dyn ExecutionPlan>, Vec<(usize, usize)>) {
    let runtime = runtime();
    let pool = pool();
    let ReusedPlan { head, reused, .. } =
        reuse_exchanges(head, &config(&runtime), &runtime, &pool).unwrap();
    assert_eq!(pool.reserved(), 0);
    let reused = reused
        .iter()
        .map(|reused| (reused.stage, reused.reuses))
        .collect();
    (head, reused)
}

#[test]
fn equal_stages_run_once_for_the_consumers_of_both() {
    let head = union(vec![
        coalesced(above(scan(), 1), 1, 2),
        coalesced(above(scan(), 1), 2, 2),
    ]);
    let (rewritten, reused) = reuse(&head);
    assert_eq!(reused, vec![(2, 1)]);
    assert_eq!(reads(&rewritten), vec![1, 1]);
    // The query's stage graph holds the stage once and the head reads it
    // through both boundaries.
    let pool = pool();
    let (stages, inputs) = stage_graph::collect(&rewritten, &pool).unwrap();
    assert_eq!(stages.keys().copied().collect::<Vec<_>>(), vec![1]);
    assert_eq!(&*inputs, &[1, 1]);
    assert!(stages.get(&1).unwrap().reproducible);
}

#[test]
fn stages_with_other_plans_or_tasks_run_each() {
    for head in [
        union(vec![
            coalesced(above(scan(), 1), 1, 2),
            coalesced(above(scan(), 2), 2, 2),
        ]),
        union(vec![
            coalesced(above(scan(), 1), 1, 2),
            coalesced(above(scan(), 1), 2, 3),
        ]),
    ] {
        let (rewritten, reused) = reuse(&head);
        assert_eq!(reused, vec![]);
        assert_eq!(
            reads(&rewritten),
            reads(&head),
            "{}",
            displayable(head.as_ref()).indent(true)
        );
    }
}

#[test]
fn stages_that_read_equal_stages_are_equal() {
    // Two copies of a two-stage subquery: both levels run once.
    let copy = |lower: usize, upper: usize| {
        coalesced(above(shuffled(above(scan(), 1), lower), 5), upper, 2)
    };
    let (rewritten, reused) = reuse(&union(vec![copy(1, 2), copy(3, 4)]));
    assert_eq!(reused, vec![(3, 1), (4, 2)]);
    assert_eq!(reads(&rewritten), vec![2, 2]);
    assert_eq!(reads(&stage_plan(&rewritten, 2)), vec![1]);

    // Subqueries that differ above an equal stage share only that stage.
    let differing = union(vec![
        coalesced(above(shuffled(above(scan(), 1), 1), 5), 2, 2),
        coalesced(above(shuffled(above(scan(), 1), 3), 6), 4, 2),
    ]);
    let (rewritten, reused) = reuse(&differing);
    assert_eq!(reused, vec![(3, 1)]);
    assert_eq!(reads(&rewritten), vec![2, 4]);
    assert_eq!(reads(&stage_plan(&rewritten, 2)), vec![1]);
    assert_eq!(reads(&stage_plan(&rewritten, 4)), vec![1]);
    let pool = pool();
    let (stages, _) = stage_graph::collect(&rewritten, &pool).unwrap();
    assert_eq!(stages.keys().copied().collect::<Vec<_>>(), vec![1, 2, 4]);
}

#[test]
fn nondeterminate_stages_and_the_stages_above_them_run_each() {
    let limited = || Arc::new(GlobalLimitExec::new(above(scan(), 1), 0, Some(10))) as _;
    // Limits keep whichever rows come first.
    let (rewritten, reused) = reuse(&union(vec![
        coalesced(limited(), 1, 2),
        coalesced(limited(), 2, 2),
    ]));
    assert_eq!(reused, vec![]);
    assert_eq!(reads(&rewritten), vec![1, 2]);
    // Equal stages above them read different runs.
    let above_limited =
        |lower: usize, upper: usize| coalesced(above(shuffled(limited(), lower), 5), upper, 2);
    let (rewritten, reused) = reuse(&union(vec![above_limited(1, 2), above_limited(3, 4)]));
    assert_eq!(reused, vec![]);
    assert_eq!(reads(&rewritten), vec![2, 4]);
}

#[test]
fn the_runtime_filters_of_joins_do_not_tell_equal_stages_apart() {
    // Each planned join holds a runtime filter of its own identity.
    let joined = |num: usize| {
        let join = HashJoinExec::try_new(
            above(scan(), 1),
            above(scan(), 2),
            vec![(column(), column())],
            None,
            &JoinType::Inner,
            None,
            PartitionMode::CollectLeft,
            NullEquality::NullEqualsNothing,
            false,
        )
        .unwrap()
        .with_dynamic_filter_expr(Arc::new(DynamicFilterPhysicalExpr::new(
            vec![column()],
            lit(true),
        )))
        .unwrap();
        coalesced(Arc::new(join), num, 2)
    };
    let (rewritten, reused) = reuse(&union(vec![joined(1), joined(2)]));
    assert_eq!(reused, vec![(2, 1)]);
    assert_eq!(reads(&rewritten), vec![1, 1]);
    // The stage that runs keeps its join's runtime filter.
    let plan = stage_plan(&rewritten, 1);
    let join = plan.downcast_ref::<HashJoinExec>().unwrap();
    assert!(join.dynamic_filter_expr().is_some());
}

#[test]
fn encoding_stages_is_bounded_by_the_query_pool() {
    let runtime = runtime();
    let head = union(vec![
        coalesced(above(scan(), 1), 1, 2),
        coalesced(above(scan(), 1), 2, 2),
    ]);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8));
    let error = reuse_exchanges(&head, &config(&runtime), &runtime, &pool).unwrap_err();
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::ResourcesExhausted,
        "{error}"
    );
    assert_eq!(pool.reserved(), 0);
}

fn keys(head: &Arc<dyn ExecutionPlan>) -> HashMap<usize, [u8; 32]> {
    let runtime = runtime();
    let pool = pool();
    reuse_exchanges(head, &config(&runtime), &runtime, &pool)
        .unwrap()
        .keys
}

/// A stage's key names what it computes, not its number: equal stages of two
/// queries have equal keys (what the stage cache looks them up by), and a
/// stage over a different input has a different key.
#[test]
fn keys_name_what_stages_compute_in_any_query() {
    let query = |input: usize, output: usize, min: i64| {
        coalesced(above(shuffled(above(scan(), min), input), 5), output, 2)
    };
    let first = keys(&query(1, 2, 1));
    let second = keys(&query(7, 9, 1));
    assert_eq!(first.len(), 2);
    assert_eq!(first[&1], second[&7]);
    assert_eq!(first[&2], second[&9]);
    let other = keys(&query(1, 2, 3));
    assert_ne!(first[&1], other[&1]);
    assert_ne!(first[&2], other[&2], "the stage above reads another input");

    // Nondeterminate stages have no key, nor have the stages above them.
    let limited = keys(&coalesced(
        above(
            shuffled(
                Arc::new(GlobalLimitExec::new(above(scan(), 1), 0, Some(3))),
                1,
            ),
            5,
        ),
        2,
        2,
    ));
    assert!(limited.is_empty(), "{limited:?}");
}
