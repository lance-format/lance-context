use std::mem::size_of;

use datafusion::arrow::datatypes::Schema;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::limit::GlobalLimitExec;
use datafusion::physical_plan::union::UnionExec;

use super::super::*;
use super::collect;

const LIMIT: usize = 64 * 1024;

fn pool(limit: usize) -> Arc<dyn MemoryPool> {
    Arc::new(GreedyMemoryPool::new(limit))
}

fn empty() -> Arc<dyn ExecutionPlan> {
    Arc::new(EmptyExec::new(Arc::new(Schema::empty())))
}

fn boundary(plan: Arc<dyn ExecutionPlan>, num: usize, tasks: usize) -> Arc<dyn ExecutionPlan> {
    let node = NetworkCoalesceExec::try_new(plan, 1, 1).unwrap();
    let Stage::Local(stage) = node.input_stage() else {
        panic!("a new boundary must contain a local stage");
    };
    let mut stage = stage.clone();
    stage.num = num;
    stage.tasks = tasks;
    node.with_input_stage(Stage::Local(stage)).unwrap()
}

fn graph() -> Arc<dyn ExecutionPlan> {
    let seven = boundary(empty(), 7, 3);
    let inputs =
        UnionExec::try_new(vec![Arc::clone(&seven), boundary(empty(), 2, 2), seven]).unwrap();
    UnionExec::try_new(vec![
        boundary(inputs, 42, 2),
        boundary(Arc::new(GlobalLimitExec::new(empty(), 0, Some(1))), 9, 1),
    ])
    .unwrap()
}

#[test]
fn control_empty_graph_remains_empty_and_releases_its_ownership() {
    let pool = pool(LIMIT);
    let (stages, inputs) = collect(&empty(), &pool).unwrap();
    assert_eq!(stages.keys().count(), 0);
    assert!(inputs.is_empty());
    drop((stages, inputs));
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn control_complete_graph_preserves_dependencies_tasks_and_replayability() {
    let pool = pool(LIMIT);
    let (stages, inputs) = collect(&graph(), &pool).unwrap();
    assert_eq!(
        stages.keys().copied().collect::<Vec<_>>(),
        vec![2, 7, 9, 42]
    );
    assert_eq!(&*inputs, &[42, 9]);
    assert_eq!(&*stages.get(&42).unwrap().inputs, &[7, 2, 7]);
    for (num, tasks, reproducible) in [(2, 2, true), (7, 3, true), (9, 1, false), (42, 2, true)] {
        let stage = stages.get(&num).unwrap();
        assert_eq!(stage.num, num);
        assert_eq!(stage.planned_tasks, tasks);
        assert_eq!(stage.kind, ExchangeKind::Coalesce);
        assert_eq!(stage.reproducible, reproducible);
    }
    assert!(stages.get(&100).is_none());
    drop((stages, inputs));
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn control_repeated_stage_replaces_the_index_but_keeps_all_input_references() {
    let pool = pool(LIMIT);
    let plan = UnionExec::try_new(vec![boundary(empty(), 7, 1), boundary(empty(), 7, 4)]).unwrap();
    let (stages, inputs) = collect(&plan, &pool).unwrap();
    assert_eq!(stages.keys().copied().collect::<Vec<_>>(), vec![7]);
    assert_eq!(&*inputs, &[7, 7]);
    assert_eq!(stages.get(&7).unwrap().planned_tasks, 4);
    drop((stages, inputs));
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn budget_refuses_a_graph_before_retaining_unadmitted_stages() {
    let pool = pool(1);
    let error =
        collect(&graph(), &pool).expect_err("stage graph containers must enter the query budget");
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn budget_retains_stage_containers_and_independent_head_inputs() {
    let pool = pool(LIMIT);
    let (stages, inputs) = collect(&graph(), &pool).unwrap();
    assert!(
        pool.reserved() >= 4 * size_of::<StagePlan>() + 5 * size_of::<usize>(),
        "stage entries and all direct dependencies must remain charged"
    );
    let charged = pool.reserved();
    drop(stages);
    assert!(pool.reserved() >= 2 * size_of::<usize>());
    assert!(pool.reserved() < charged);
    assert_eq!(&*inputs, &[42, 9]);
    drop(inputs);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn refusal_during_graph_growth_releases_every_partial_collection() {
    let measuring = pool(LIMIT);
    let small = collect(&boundary(empty(), 7, 1), &measuring).unwrap();
    let small_charge = measuring.reserved();
    assert!(small_charge > 0);
    drop(small);
    assert_eq!(measuring.reserved(), 0);
    let constrained = pool(small_charge);
    assert_eq!(
        collect(&graph(), &constrained).unwrap_err().code,
        ErrorCode::ResourcesExhausted
    );
    assert_eq!(constrained.reserved(), 0);
    let accepted = collect(&boundary(empty(), 7, 1), &constrained).unwrap();
    drop(accepted);
    assert_eq!(constrained.reserved(), 0);
}

#[test]
fn competing_graph_refusal_preserves_the_existing_graph_and_its_reservation() {
    let pool = pool(LIMIT);
    let (stages, inputs) = collect(&graph(), &pool).unwrap();
    let charged = pool.reserved();
    let other = MemoryConsumer::new("other query work").register(&pool);
    other.try_grow(LIMIT - charged).unwrap();
    assert_eq!(
        collect(&graph(), &pool).unwrap_err().code,
        ErrorCode::ResourcesExhausted
    );
    assert_eq!(pool.reserved(), LIMIT);
    drop(other);
    assert_eq!(pool.reserved(), charged);
    assert_eq!(&*stages.get(&42).unwrap().inputs, &[7, 2, 7]);
    assert_eq!(&*inputs, &[42, 9]);
    drop((stages, inputs));
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn cancellation_releases_a_graph_retained_across_execution_waits() {
    let pool = pool(LIMIT);
    let mut pending = Box::pin(async {
        let retained = collect(&graph(), &pool).unwrap();
        std::future::pending::<()>().await;
        drop(retained);
    });
    assert!(futures::poll!(&mut pending).is_pending());
    assert!(pool.reserved() > 0);
    drop(pending);
    assert_eq!(pool.reserved(), 0);
}
