use std::sync::Arc;

use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};

use super::*;

fn pool(limit: usize) -> Arc<dyn MemoryPool> {
    Arc::new(GreedyMemoryPool::new(limit))
}

fn missing(message: impl Into<String>) -> QueryError {
    QueryError::new(ErrorCode::IntermediateMissing, message)
}

#[test]
fn unused_collection_does_not_allocate_for_the_entire_task_backlog() {
    let pool = pool(1024);
    let budget = MetadataBudget::new(&pool).unwrap();
    let before = pool.reserved();
    let errors = RecoveryErrors::new(usize::MAX, &budget);
    assert!(errors.as_slice().is_empty());
    assert_eq!(errors.errors.capacity(), 0);
    assert_eq!(pool.reserved(), before);
    drop(errors);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn budget_refuses_retaining_a_report_larger_than_the_query_allowance() {
    let pool = pool(512);
    let budget = MetadataBudget::new(&pool).unwrap();
    let before = pool.reserved();
    let mut errors = RecoveryErrors::new(32, &budget);
    let error = errors
        .push(missing("damaged/object/".repeat(1024)))
        .expect_err("recovery error retention must enter the query budget");
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert!(errors.as_slice().is_empty());
    assert_eq!(pool.reserved(), before);
    drop(errors);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn budget_includes_unused_message_capacity_until_the_wave_is_dropped() {
    let pool = pool(16 * 1024);
    let budget = MetadataBudget::new(&pool).unwrap();
    let before = pool.reserved();
    let mut text = String::with_capacity(4096);
    text.push_str("damaged/object.arrow");
    let capacity = text.capacity();
    let original = text.as_ptr();
    let mut errors = RecoveryErrors::new(1, &budget);
    errors.push(missing(text)).unwrap();
    assert_eq!(errors.as_slice()[0].message.as_ptr(), original);
    assert!(
        pool.reserved() >= before + capacity,
        "the error's retained capacity must remain charged"
    );
    drop(errors);
    assert_eq!(pool.reserved(), before);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn complete_messages_are_moved_without_changing_damage_paths() {
    let pool = pool(64 * 1024);
    let budget = MetadataBudget::new(&pool).unwrap();
    let mut errors = RecoveryErrors::new(33, &budget);
    let expected: Vec<_> = (0..33)
        .map(|task| {
            missing(format!(
                "missing q/stage-{task}/part.arrow; damaged other/{task}.index"
            ))
        })
        .collect();
    for error in &expected {
        errors.push(error.clone()).unwrap();
    }
    assert_eq!(errors.as_slice(), expected);
    drop(errors);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn failed_buffer_growth_preserves_messages_and_releases_the_provisional_charge() {
    const LIMIT: usize = 16 * 1024;
    let pool = pool(LIMIT);
    let budget = MetadataBudget::new(&pool).unwrap();
    let mut errors = RecoveryErrors::new(3, &budget);
    errors.push(missing("first.arrow")).unwrap();
    assert_eq!(errors.errors.capacity(), 1);
    let incoming = missing("second.arrow");
    let needed = 2 * size_of::<QueryError>() + incoming.message.capacity();
    let unrelated = MemoryConsumer::new("other query work").register(&pool);
    unrelated
        .try_grow(LIMIT - pool.reserved() - needed + 1)
        .unwrap();
    let charged = pool.reserved();
    assert_eq!(
        errors.push(incoming).unwrap_err().code,
        ErrorCode::ResourcesExhausted,
        "the old and new error buffers must fit together"
    );
    assert_eq!(errors.as_slice(), &[missing("first.arrow")]);
    assert_eq!(pool.reserved(), charged);
    drop(unrelated);
    errors.push(missing("second.arrow")).unwrap();
    assert_eq!(
        errors.as_slice(),
        &[missing("first.arrow"), missing("second.arrow")]
    );
    drop(errors);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn task_count_limits_reports_and_an_empty_plan_accepts_none() {
    let pool = pool(4096);
    let budget = MetadataBudget::new(&pool).unwrap();
    for maximum in [0, 1, 3] {
        let before = pool.reserved();
        let mut errors = RecoveryErrors::new(maximum, &budget);
        for task in 0..maximum {
            errors.push(missing(format!("object-{task}"))).unwrap();
        }
        let charged = pool.reserved();
        assert_eq!(
            errors.push(missing("extra")).unwrap_err().code,
            ErrorCode::Internal
        );
        assert_eq!(errors.as_slice().len(), maximum);
        assert_eq!(pool.reserved(), charged);
        drop(errors);
        assert_eq!(pool.reserved(), before);
    }
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn cancellation_releases_one_wave_and_preserves_another_wave() {
    let pool = pool(64 * 1024);
    let budget = MetadataBudget::new(&pool).unwrap();
    let mut retained = RecoveryErrors::new(1, &budget);
    retained
        .push(missing("retained.arrow".repeat(128)))
        .unwrap();
    let before = pool.reserved();
    let mut pending = Box::pin(async {
        let mut cancelled = RecoveryErrors::new(8, &budget);
        for task in 0..8 {
            cancelled
                .push(missing(format!("cancelled/{task}/{}", "p".repeat(1024))))
                .unwrap();
        }
        std::future::pending::<()>().await;
        drop(cancelled);
    });
    assert!(futures::poll!(&mut pending).is_pending());
    assert!(pool.reserved() > before);
    drop(pending);
    assert_eq!(pool.reserved(), before);
    assert_eq!(retained.as_slice().len(), 1);
    drop(retained);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}
