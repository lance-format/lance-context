use datafusion::execution::memory_pool::GreedyMemoryPool;

use super::*;

fn pool(bytes: usize) -> Arc<dyn MemoryPool> {
    Arc::new(GreedyMemoryPool::new(bytes))
}

#[test]
fn complete_task_coverage_at_word_boundaries() {
    let pool = pool(1024);
    for tasks in [0, 1, 63, 64, 65, 127, 128, 129] {
        let empty = TaskSet::empty(tasks, &pool).unwrap();
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.iter().next(), None);
        drop(empty);
        let all = TaskSet::all(tasks, &pool).unwrap();
        assert_eq!(all.len(), tasks);
        assert!(all.iter().eq(0..tasks));
        assert_eq!(pool.reserved(), tasks.div_ceil(64) * size_of::<u64>());
        drop(all);
        assert_eq!(pool.reserved(), 0);
    }
}

#[test]
fn repeated_recovery_unions_are_complete_ordered_and_do_not_grow() {
    let pool = pool(48);
    let mut ran = TaskSet::empty(129, &pool).unwrap();
    let mut changed = TaskSet::empty(129, &pool).unwrap();
    for task in [128, 2, 0, 63] {
        assert!(ran.insert(task).unwrap());
        assert!(!ran.insert(task).unwrap());
    }
    for task in [127, 64, 63, 1] {
        changed.insert(task).unwrap();
    }
    let reserved = pool.reserved();
    for _ in 0..10 {
        ran.union_with(&changed).unwrap();
        assert_eq!(ran.len(), 7);
        assert!(ran.iter().eq([0, 1, 2, 63, 64, 127, 128]));
        assert_eq!(pool.reserved(), reserved);
    }
    drop((ran, changed));
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn shared_budget_refuses_clones_and_releases_each_retained_buffer() {
    let pool = pool(32);
    let mut original = TaskSet::empty(128, &pool).unwrap();
    original.insert(127).unwrap();
    let mut retained = original.try_clone().unwrap();
    retained.insert(0).unwrap();
    assert!(original.iter().eq([127]));
    assert!(retained.iter().eq([0, 127]));
    assert_eq!(pool.reserved(), 32);
    let error = retained.try_clone().unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert_eq!(pool.reserved(), 32);
    drop(original);
    assert_eq!(pool.reserved(), 16);
    let replacement = retained.try_clone().unwrap();
    drop(retained);
    assert_eq!(pool.reserved(), 16);
    assert!(replacement.iter().eq([0, 127]));
    drop(replacement);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn admission_refusal_and_empty_stages_release_all_memory() {
    let zero = pool(0);
    assert_eq!(TaskSet::all(0, &zero).unwrap().len(), 0);
    for tasks in [1, 65, usize::MAX] {
        let error = TaskSet::all(tasks, &zero).unwrap_err();
        assert_eq!(error.code, ErrorCode::ResourcesExhausted);
        assert_eq!(zero.reserved(), 0);
    }
    let short = pool(15);
    assert_eq!(
        TaskSet::all(128, &short).unwrap_err().code,
        ErrorCode::ResourcesExhausted
    );
    assert_eq!(short.reserved(), 0);
}

#[test]
fn invalid_task_ids_or_stage_sizes_cannot_change_membership() {
    let pool = pool(64);
    let mut tasks = TaskSet::empty(65, &pool).unwrap();
    tasks.insert(64).unwrap();
    for task in [65, usize::MAX] {
        assert_eq!(tasks.insert(task).unwrap_err().code, ErrorCode::Internal);
        assert!(tasks.iter().eq([64]));
        assert_eq!(tasks.len(), 1);
    }
    let other = TaskSet::all(64, &pool).unwrap();
    let reserved = pool.reserved();
    assert_eq!(
        tasks.union_with(&other).unwrap_err().code,
        ErrorCode::Internal
    );
    assert!(tasks.iter().eq([64]));
    assert_eq!(pool.reserved(), reserved);
}

#[tokio::test]
async fn cancellation_releases_task_sets_kept_by_suspended_recovery() {
    let pool = pool(128);
    let retained_pool = Arc::clone(&pool);
    let (ready, waiting) = tokio::sync::oneshot::channel();
    let task = tokio::spawn(async move {
        let tasks = TaskSet::all(512, &retained_pool).unwrap();
        let changed = tasks.try_clone().unwrap();
        ready.send(()).unwrap();
        std::future::pending::<()>().await;
        drop((tasks, changed));
    });
    waiting.await.unwrap();
    assert_eq!(pool.reserved(), 128);
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    assert_eq!(pool.reserved(), 0);
}
