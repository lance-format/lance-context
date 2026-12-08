use std::future::{pending, ready};
use std::mem::size_of_val;
use std::sync::atomic::{AtomicUsize, Ordering};

use datafusion::execution::memory_pool::GreedyMemoryPool;

use super::*;

fn pool(limit: usize) -> Arc<dyn MemoryPool> {
    Arc::new(GreedyMemoryPool::new(limit))
}

#[test]
fn budget_refusal_precedes_polling() {
    let pool = pool(0);
    let polls = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&polls);
    let work = async move {
        observed.fetch_add(1, Ordering::SeqCst);
        17
    };
    let error = admit(work, &pool).unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert_eq!(polls.load(Ordering::SeqCst), 0);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn budget_inline_state_remains_charged_until_cancellation() {
    let pool = pool(64 * 1024);
    let inline = [7u8; 4096];
    let work = async move {
        pending::<()>().await;
        std::hint::black_box(&inline)[0]
    };
    let expected = size_of_val(&work) + size_of::<AdmittedFuture<'_, u8>>();
    assert!(expected >= inline.len());
    let mut admitted = admit(work, &pool).unwrap();
    assert_eq!(pool.reserved(), expected);
    assert!(futures::poll!(&mut admitted).is_pending());
    assert_eq!(pool.reserved(), expected);
    drop(admitted);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn concurrent_frames_share_the_query_budget_and_release_independently() {
    let size = size_of::<std::future::Pending<()>>() + size_of::<AdmittedFuture<'_, ()>>();
    let pool = pool(size * 2);
    let first = admit(pending::<()>(), &pool).unwrap();
    let second = admit(pending::<()>(), &pool).unwrap();
    assert_eq!(pool.reserved(), size * 2);
    assert_eq!(
        admit(pending::<()>(), &pool).unwrap_err().code,
        ErrorCode::ResourcesExhausted
    );
    assert_eq!(pool.reserved(), size * 2);
    drop(first);
    assert_eq!(pool.reserved(), size);
    let third = admit(pending::<()>(), &pool).unwrap();
    assert_eq!(pool.reserved(), size * 2);
    drop(second);
    assert_eq!(pool.reserved(), size);
    drop(third);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn control_success_and_error_outputs_keep_their_values() {
    let pool = pool(4096);
    assert_eq!(admit(ready(42usize), &pool).unwrap().await, 42);
    assert_eq!(pool.reserved(), 0);
    let expected = QueryError::new(
        ErrorCode::IntermediateMissing,
        "the committed object is missing",
    );
    let error = admit(ready(Err::<(), _>(expected)), &pool)
        .unwrap()
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::IntermediateMissing);
    assert_eq!(error.message, "the committed object is missing");
    assert_eq!(pool.reserved(), 0);
}

struct DropProbe {
    pool: Arc<dyn MemoryPool>,
    observed: Arc<AtomicUsize>,
}

impl Future for DropProbe {
    type Output = ();

    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        Poll::Pending
    }
}

impl Drop for DropProbe {
    fn drop(&mut self) {
        self.observed.store(self.pool.reserved(), Ordering::SeqCst);
    }
}

#[tokio::test]
async fn captured_state_drops_before_the_reservation_with_or_without_polling() {
    for poll_first in [false, true] {
        let pool = pool(4096);
        let observed = Arc::new(AtomicUsize::new(0));
        let mut admitted = admit(
            DropProbe {
                pool: Arc::clone(&pool),
                observed: Arc::clone(&observed),
            },
            &pool,
        )
        .unwrap();
        let reserved = pool.reserved();
        assert!(reserved > 0);
        if poll_first {
            assert!(futures::poll!(&mut admitted).is_pending());
        }
        drop(admitted);
        assert_eq!(observed.load(Ordering::SeqCst), reserved);
        assert_eq!(pool.reserved(), 0);
    }
}

#[tokio::test]
async fn nested_refusal_keeps_the_parent_reservation_until_it_finishes() {
    let limit = 64 * 1024;
    let pool = pool(limit);
    let nested_pool = Arc::clone(&pool);
    let work = async move {
        let parent = nested_pool.reserved();
        let competing = MemoryConsumer::new("test competing work").register(&nested_pool);
        competing.try_grow(limit - parent).unwrap();
        let error = admit(pending::<()>(), &nested_pool).unwrap_err();
        assert_eq!(error.code, ErrorCode::ResourcesExhausted);
        drop(competing);
        assert_eq!(nested_pool.reserved(), parent);
        parent
    };
    let admitted = admit(work, &pool).unwrap();
    let parent = pool.reserved();
    assert!(parent > 0);
    assert_eq!(admitted.await, parent);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn control_borrowed_work_preserves_non_static_lifetimes() {
    let pool = pool(4096);
    let mut text = String::from("before");
    let work = async {
        tokio::task::yield_now().await;
        text.push_str(" after");
        text.len()
    };
    assert_eq!(admit(work, &pool).unwrap().await, 12);
    assert_eq!(text, "before after");
    assert_eq!(pool.reserved(), 0);
}
