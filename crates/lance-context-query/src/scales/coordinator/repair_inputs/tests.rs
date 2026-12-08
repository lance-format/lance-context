use std::sync::Arc;

use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};

use super::*;

const LIMIT: usize = 64 * 1024;

fn pool(limit: usize) -> Arc<dyn MemoryPool> {
    Arc::new(GreedyMemoryPool::new(limit))
}

#[test]
fn unused_collection_does_not_allocate_for_healthy_inputs() {
    let pool = pool(LIMIT);
    let budget = MetadataBudget::new(&pool).unwrap();
    let before = pool.reserved();
    let inputs = RepairInputs::new(usize::MAX, &budget);
    assert!(inputs.is_empty());
    assert_eq!(pool.reserved(), before);
    drop(inputs);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn budget_refuses_new_producer_when_only_its_task_bits_fit() {
    let pool = pool(LIMIT);
    let budget = MetadataBudget::new(&pool).unwrap();
    let unrelated = MemoryConsumer::new("other query work").register(&pool);
    unrelated
        .try_grow(LIMIT - pool.reserved() - size_of::<u64>())
        .unwrap();
    let before = pool.reserved();
    let mut inputs = RepairInputs::new(4, &budget);
    let error = inputs
        .insert(3, 0, || TaskSet::empty(1, &pool))
        .expect_err("repair input containers must enter the query budget");
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert!(inputs.is_empty());
    assert_eq!(pool.reserved(), before);
    drop(inputs);
    drop(unrelated);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn budget_retains_the_container_through_its_consuming_iterator() {
    let pool = pool(LIMIT);
    let budget = MetadataBudget::new(&pool).unwrap();
    let before = pool.reserved();
    let mut inputs = RepairInputs::new(2, &budget);
    inputs.insert(7, 0, || TaskSet::empty(1, &pool)).unwrap();
    inputs.insert(2, 0, || TaskSet::empty(1, &pool)).unwrap();
    let minimum = 2 * size_of::<(usize, TaskSet)>() + 2 * size_of::<u64>();
    assert!(
        pool.reserved() >= before + minimum,
        "producer containers must stay charged beyond their task bit sets"
    );
    let charged = pool.reserved();
    let mut iter = inputs.into_iter();
    drop(budget);
    assert_eq!(pool.reserved(), charged);
    let (stage, tasks) = iter.next().unwrap();
    assert_eq!(stage, 2);
    assert_eq!(pool.reserved(), charged);
    drop(iter);
    assert_eq!(pool.reserved(), size_of::<u64>());
    assert_eq!(tasks.iter().collect::<Vec<_>>(), vec![0]);
    drop(tasks);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn complete_producer_task_membership_and_order_are_preserved() {
    let pool = pool(LIMIT);
    let budget = MetadataBudget::new(&pool).unwrap();
    let mut inputs = RepairInputs::new(3, &budget);
    let mut created = 0;
    for (stage, task) in [(7, 0), (2, 5), (7, 3), (10, 2), (2, 1), (7, 0)] {
        inputs
            .insert(stage, task, || {
                created += 1;
                TaskSet::empty(8, &pool)
            })
            .unwrap();
    }
    assert_eq!(created, 3);
    let actual: Vec<_> = inputs
        .into_iter()
        .map(|(stage, tasks)| (stage, tasks.iter().collect::<Vec<_>>()))
        .collect();
    assert_eq!(
        actual,
        vec![(2, vec![1, 5]), (7, vec![0, 3]), (10, vec![2])]
    );
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn failed_growth_preserves_membership_and_releases_provisional_allocations() {
    let pool = pool(LIMIT);
    let budget = MetadataBudget::new(&pool).unwrap();
    let mut inputs = RepairInputs::new(3, &budget);
    inputs.insert(9, 0, || TaskSet::empty(1, &pool)).unwrap();
    let needed = 2 * size_of::<(usize, TaskSet)>() + size_of::<u64>();
    let unrelated = MemoryConsumer::new("other query work").register(&pool);
    unrelated
        .try_grow(LIMIT - pool.reserved() - needed + 1)
        .unwrap();
    let before = pool.reserved();
    assert_eq!(
        inputs
            .insert(2, 1, || TaskSet::empty(2, &pool))
            .unwrap_err()
            .code,
        ErrorCode::ResourcesExhausted,
        "old and new producer containers must fit simultaneously"
    );
    assert_eq!(pool.reserved(), before);
    inputs
        .insert(9, 0, || {
            panic!("existing producer must not be reconstructed")
        })
        .unwrap();
    assert_eq!(pool.reserved(), before);
    drop(unrelated);
    inputs.insert(2, 1, || TaskSet::empty(2, &pool)).unwrap();
    let actual: Vec<_> = inputs
        .into_iter()
        .map(|(stage, tasks)| (stage, tasks.iter().collect::<Vec<_>>()))
        .collect();
    assert_eq!(actual, vec![(2, vec![1]), (9, vec![0])]);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn failed_task_set_creation_or_membership_leaves_no_entry_or_charge() {
    let pool = pool(LIMIT);
    let budget = MetadataBudget::new(&pool).unwrap();
    let before = pool.reserved();
    let mut inputs = RepairInputs::new(2, &budget);
    let expected = QueryError::new(ErrorCode::ResourcesExhausted, "producer task set refused");
    assert_eq!(inputs.insert(1, 0, || Err(expected.clone())), Err(expected));
    assert!(inputs.is_empty());
    assert_eq!(pool.reserved(), before);
    assert_eq!(
        inputs
            .insert(2, 3, || TaskSet::empty(3, &pool))
            .unwrap_err()
            .code,
        ErrorCode::Internal
    );
    assert!(inputs.is_empty());
    assert_eq!(pool.reserved(), before);
    drop(inputs);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn input_count_limits_distinct_producers_without_losing_duplicate_reports() {
    let pool = pool(LIMIT);
    let budget = MetadataBudget::new(&pool).unwrap();
    for maximum in [0, 1, 3] {
        let before = pool.reserved();
        let mut inputs = RepairInputs::new(maximum, &budget);
        for stage in 0..maximum {
            inputs
                .insert(stage, 0, || TaskSet::empty(2, &pool))
                .unwrap();
        }
        let charged = pool.reserved();
        if maximum > 0 {
            inputs
                .insert(0, 1, || panic!("duplicate stage must reuse its task set"))
                .unwrap();
            assert_eq!(pool.reserved(), charged);
        }
        assert_eq!(
            inputs
                .insert(maximum, 0, || TaskSet::empty(1, &pool))
                .unwrap_err()
                .code,
            ErrorCode::Internal
        );
        assert_eq!(pool.reserved(), charged);
        drop(inputs);
        assert_eq!(pool.reserved(), before);
    }
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn cancellation_during_recomputation_releases_the_iterator_and_task_sets() {
    let pool = pool(LIMIT);
    let budget = MetadataBudget::new(&pool).unwrap();
    let mut retained = RepairInputs::new(1, &budget);
    retained.insert(10, 1, || TaskSet::empty(2, &pool)).unwrap();
    let before = pool.reserved();
    let mut pending = Box::pin(async {
        let mut cancelled = RepairInputs::new(2, &budget);
        cancelled.insert(2, 7, || TaskSet::empty(8, &pool)).unwrap();
        cancelled.insert(3, 6, || TaskSet::empty(8, &pool)).unwrap();
        for (_, tasks) in cancelled {
            std::future::pending::<()>().await;
            drop(tasks);
        }
    });
    assert!(futures::poll!(&mut pending).is_pending());
    assert!(pool.reserved() > before);
    drop(pending);
    assert_eq!(pool.reserved(), before);
    let actual: Vec<_> = retained
        .into_iter()
        .map(|(stage, tasks)| (stage, tasks.iter().collect::<Vec<_>>()))
        .collect();
    assert_eq!(actual, vec![(10, vec![1])]);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}
