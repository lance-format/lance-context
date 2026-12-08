use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use datafusion::arrow::datatypes::Schema;
use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::ExecutionPlan;
use tokio::sync::oneshot;

use super::*;
use crate::scales::coordinator::{ExchangeKind, StagePlan};

fn pool(limit: usize) -> Arc<dyn MemoryPool> {
    Arc::new(GreedyMemoryPool::new(limit))
}

fn plans(pool: &Arc<dyn MemoryPool>, graph: &[(usize, Vec<usize>)]) -> StagePlans {
    let mut stages = StagePlans::new(pool).unwrap();
    let plan: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::new(Schema::empty())));
    for (num, dependencies) in graph {
        let mut inputs = stages.inputs();
        for dependency in dependencies {
            stages.record_input(&mut inputs, *dependency).unwrap();
        }
        stages
            .insert(StagePlan {
                num: *num,
                tasks: 1,
                plan: Arc::clone(&plan),
                kind: ExchangeKind::Coalesce,
                inputs,
                reproducible: true,
            })
            .unwrap();
    }
    stages
}

#[tokio::test]
async fn dependencies_commit_once_before_consumers_with_duplicate_edges_and_roots() {
    let memory = pool(1024 * 1024);
    let graph = [
        (40, vec![20, 30]),
        (10, vec![]),
        (30, vec![10]),
        (20, vec![10, 10]),
        // An unreachable stored stage cannot cause work or an input error.
        (999, vec![888]),
    ];
    let stages = plans(&memory, &graph);
    let retained = memory.reserved();
    let order = Arc::new(Mutex::new(Vec::new()));
    run(&stages, &[40, 40], 2, &memory, |num| {
        let order = Arc::clone(&order);
        let dependencies = &graph.iter().find(|(id, _)| *id == num).unwrap().1;
        async move {
            let mut committed = order.lock().unwrap();
            assert!(dependencies.iter().all(|input| committed.contains(input)));
            assert!(!committed.contains(&num));
            committed.push(num);
            Ok(())
        }
    })
    .await
    .unwrap();
    let committed = order.lock().unwrap();
    assert_eq!(committed.len(), 4);
    assert_eq!(committed.first(), Some(&10));
    assert_eq!(committed.last(), Some(&40));
    assert_eq!(memory.reserved(), retained);
}

#[tokio::test]
async fn unknown_inputs_and_cycles_fail_before_starting_any_stage() {
    let memory = pool(1024 * 1024);
    for (graph, roots) in [
        (vec![(1, vec![])], vec![9]),
        (vec![(1, vec![9]), (3, vec![])], vec![1, 3]),
        (vec![(1, vec![2]), (2, vec![1]), (3, vec![])], vec![1, 3]),
        (vec![(1, vec![1])], vec![1]),
    ] {
        let stages = plans(&memory, &graph);
        let retained = memory.reserved();
        let starts = AtomicUsize::new(0);
        let error = run(&stages, &roots, 2, &memory, |_| {
            starts.fetch_add(1, Ordering::SeqCst);
            futures::future::ready(Ok(()))
        })
        .await
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::Internal);
        assert_eq!(starts.load(Ordering::SeqCst), 0);
        assert_eq!(memory.reserved(), retained);
    }
    assert_eq!(memory.reserved(), 0);
}

#[tokio::test]
async fn refusal_releases_partial_schedule_allocations_before_starting_work() {
    let source_memory = pool(1024 * 1024);
    let stages = plans(&source_memory, &[(10, vec![]), (20, vec![10, 10])]);
    let probe = pool(1024 * 1024);
    let schedule = Schedule::new(&stages, &[20], &probe).unwrap();
    let needed = probe.reserved();
    assert!(needed > 1);
    drop(schedule);
    assert_eq!(probe.reserved(), 0);
    for limit in [0, 1, needed / 2, needed - 1] {
        let memory = pool(limit);
        let starts = AtomicUsize::new(0);
        let error = run(&stages, &[20], 1, &memory, |_| {
            starts.fetch_add(1, Ordering::SeqCst);
            futures::future::ready(Ok(()))
        })
        .await
        .unwrap_err();
        assert_eq!(error.code, ErrorCode::ResourcesExhausted);
        assert_eq!(starts.load(Ordering::SeqCst), 0);
        assert_eq!(memory.reserved(), 0);
    }
}

#[tokio::test]
async fn a_large_ready_backlog_creates_only_the_stage_window_and_cancels_cleanly() {
    let memory = pool(4 * 1024 * 1024);
    let graph: Vec<_> = (0..4097).map(|num| (num, vec![])).collect();
    let stages = plans(&memory, &graph);
    let roots: Vec<_> = graph.iter().map(|(num, _)| *num).collect();
    let retained = memory.reserved();
    for limit in [0, 1, 4] {
        let starts = AtomicUsize::new(0);
        let mut running = Box::pin(run(&stages, &roots, limit, &memory, |_| {
            starts.fetch_add(1, Ordering::SeqCst);
            futures::future::pending::<Result<(), QueryError>>()
        }));
        for _ in 0..3 {
            assert!(futures::poll!(&mut running).is_pending());
            assert_eq!(starts.load(Ordering::SeqCst), limit.max(1));
        }
        assert!(memory.reserved() > retained);
        drop(running);
        assert_eq!(memory.reserved(), retained);
    }
}

#[tokio::test]
async fn a_finished_producer_refills_capacity_before_a_slow_sibling_finishes() {
    let memory = pool(1024 * 1024);
    let stages = plans(&memory, &[(1, vec![]), (2, vec![]), (3, vec![1])]);
    let retained = memory.reserved();
    let channels: Vec<_> = (0..3).map(|_| oneshot::channel()).collect();
    let (mut senders, mut receivers): (Vec<_>, Vec<_>) = channels
        .into_iter()
        .map(|(sender, receiver)| (Some(sender), Some(receiver)))
        .unzip();
    let starts = Arc::new(Mutex::new(Vec::new()));
    let roots = [2, 3];
    let mut running = Box::pin(run(&stages, &roots, 2, &memory, |num| {
        starts.lock().unwrap().push(num);
        let receiver = receivers[num - 1].take().unwrap();
        async move { receiver.await.unwrap() }
    }));
    assert!(futures::poll!(&mut running).is_pending());
    assert_eq!(*starts.lock().unwrap(), [1, 2]);
    senders[0].take().unwrap().send(Ok(())).unwrap();
    assert!(futures::poll!(&mut running).is_pending());
    assert_eq!(*starts.lock().unwrap(), [1, 2, 3]);
    senders[2].take().unwrap().send(Ok(())).unwrap();
    assert!(futures::poll!(&mut running).is_pending());
    senders[1].take().unwrap().send(Ok(())).unwrap();
    running.await.unwrap();
    assert_eq!(memory.reserved(), retained);
}

struct Active(Arc<AtomicUsize>);

impl Active {
    fn new(count: &Arc<AtomicUsize>) -> Self {
        count.fetch_add(1, Ordering::SeqCst);
        Self(Arc::clone(count))
    }
}

impl Drop for Active {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn a_failed_producer_drops_other_futures_without_starting_its_consumer() {
    let memory = pool(1024 * 1024);
    let stages = plans(&memory, &[(1, vec![]), (2, vec![]), (3, vec![1])]);
    let retained = memory.reserved();
    let channels: Vec<_> = (0..3).map(|_| oneshot::channel()).collect();
    let (mut senders, mut receivers): (Vec<_>, Vec<_>) = channels
        .into_iter()
        .map(|(sender, receiver)| (Some(sender), Some(receiver)))
        .unzip();
    let starts = Arc::new(Mutex::new(Vec::new()));
    let active = Arc::new(AtomicUsize::new(0));
    let roots = [2, 3];
    let mut running = Box::pin(run(&stages, &roots, 2, &memory, |num| {
        starts.lock().unwrap().push(num);
        let receiver = receivers[num - 1].take().unwrap();
        let active = Active::new(&active);
        async move {
            let _active = active;
            receiver.await.unwrap()
        }
    }));
    assert!(futures::poll!(&mut running).is_pending());
    assert_eq!(active.load(Ordering::SeqCst), 2);
    senders[0]
        .take()
        .unwrap()
        .send(Err(invalid("injected stage failure")))
        .unwrap();
    let error = running.await.unwrap_err();
    assert_eq!(error.message, "injected stage failure");
    assert_eq!(*starts.lock().unwrap(), [1, 2]);
    assert_eq!(active.load(Ordering::SeqCst), 0);
    assert_eq!(memory.reserved(), retained);
}

#[test]
fn competing_schedules_retain_their_shared_budget_until_drop() {
    let source_memory = pool(1024 * 1024);
    let stages = plans(&source_memory, &[(1, vec![]), (2, vec![1])]);
    let probe = pool(1024 * 1024);
    let schedule = Schedule::new(&stages, &[2], &probe).unwrap();
    let needed = probe.reserved();
    drop(schedule);
    assert_eq!(probe.reserved(), 0);
    let memory = pool(needed);
    let first = Schedule::new(&stages, &[2], &memory).unwrap();
    let error = Schedule::new(&stages, &[2], &memory).err().unwrap();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert_eq!(memory.reserved(), needed);
    drop(first);
    assert_eq!(memory.reserved(), 0);
    let next = Schedule::new(&stages, &[2], &memory).unwrap();
    assert_eq!(memory.reserved(), needed);
    drop(next);
    assert_eq!(memory.reserved(), 0);
}

#[tokio::test]
async fn an_empty_head_needs_no_schedule_allocation_or_callback() {
    let source_memory = pool(1024 * 1024);
    let stages = plans(&source_memory, &[(1, vec![2])]);
    let empty = pool(0);
    let starts = AtomicUsize::new(0);
    run(&stages, &[], 0, &empty, |_| {
        starts.fetch_add(1, Ordering::SeqCst);
        futures::future::ready(Ok(()))
    })
    .await
    .unwrap();
    assert_eq!(starts.load(Ordering::SeqCst), 0);
    assert_eq!(empty.reserved(), 0);
}
