use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use datafusion::arrow::array::{ArrayRef, BooleanArray, StringArray, UInt64Array};
use datafusion::arrow::datatypes::Schema;
use datafusion::error::DataFusionError;
use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{stream, StreamExt};
use tokio::sync::Notify;

use super::*;

fn batch(first: u64, rows: usize) -> RecordBatch {
    let columns: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from_iter_values(first..first + rows as u64)),
        Arc::new(StringArray::from(vec!["data.arrow"; rows])),
        Arc::new(UInt64Array::from(vec![8; rows])),
        Arc::new(UInt64Array::from(vec![1; rows])),
        Arc::new(UInt64Array::from(vec![1; rows])),
        Arc::new(StringArray::from(vec![None::<&str>; rows])),
        Arc::new(UInt64Array::from(vec![None::<u64>; rows])),
        Arc::new(UInt64Array::from(vec![None::<u64>; rows])),
        Arc::new(BooleanArray::from(vec![false; rows])),
        Arc::new(StringArray::from(vec![None::<&str>; rows])),
    ];
    RecordBatch::try_new(written_schema(), columns).unwrap()
}

fn pool() -> Arc<dyn MemoryPool> {
    Arc::new(GreedyMemoryPool::new(64 * 1024))
}

async fn collect(
    source: SendableRecordBatchStream,
    expected: usize,
    pool: &Arc<dyn MemoryPool>,
) -> Result<TaskReport> {
    TaskReport::admit(expected, pool)?.collect(source).await
}

struct Dropped(Arc<AtomicBool>);

impl Drop for Dropped {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn input(
    items: Vec<Result<RecordBatch>>,
    consumed: &Arc<AtomicUsize>,
    dropped: &Arc<AtomicBool>,
) -> SendableRecordBatchStream {
    let consumed = Arc::clone(consumed);
    let lifetime = Dropped(Arc::clone(dropped));
    let stream = stream::iter(items).inspect(move |_| {
        let _keep_alive = &lifetime;
        consumed.fetch_add(1, Ordering::SeqCst);
    });
    Box::pin(RecordBatchStreamAdapter::new(written_schema(), stream))
}

#[tokio::test]
async fn regression_zero_budget_refuses_before_polling_the_report() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(0));
    let consumed = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let source = input(vec![Ok(batch(0, 1))], &consumed, &dropped);
    let error = collect(source, 1, &pool)
        .await
        .expect_err("report collection must enter the query memory budget");
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::ResourcesExhausted
    );
    assert_eq!(consumed.load(Ordering::SeqCst), 0);
    assert!(dropped.load(Ordering::SeqCst));
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn regression_excess_rows_stop_consuming_the_report() {
    let pool = pool();
    let consumed = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let source = input(
        vec![Ok(batch(0, 1)), Ok(batch(1, 1)), Ok(batch(2, 1))],
        &consumed,
        &dropped,
    );
    let error = collect(source, 1, &pool).await.unwrap_err();
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::Internal
    );
    assert_eq!(
        consumed.load(Ordering::SeqCst),
        2,
        "stop at the first excess row"
    );
    assert!(dropped.load(Ordering::SeqCst));
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn split_reports_preserve_order_without_retaining_empty_frames() {
    let pool = pool();
    let consumed = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let first = batch(0, 1);
    let second = batch(1, 1);
    let source = input(
        vec![
            Ok(batch(0, 0)),
            Ok(first.clone()),
            Ok(batch(0, 0)),
            Ok(second.clone()),
        ],
        &consumed,
        &dropped,
    );
    let report = collect(source, 2, &pool).await.unwrap();
    assert_eq!(report.batches(), &[first, second]);
    assert_eq!(consumed.load(Ordering::SeqCst), 4);
    assert!(dropped.load(Ordering::SeqCst));
    drop(report);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn the_collection_keeps_its_reservation_until_it_drops() {
    let pool = pool();
    let consumed = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let source = input(vec![Ok(batch(0, 2))], &consumed, &dropped);
    let report = collect(source, 2, &pool).await.unwrap();
    assert!(pool.reserved() >= 2 * size_of::<RecordBatch>());
    assert_eq!(report.batches().len(), 1);
    assert!(dropped.load(Ordering::SeqCst));
    drop(report);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn incomplete_reports_and_wrong_schemas_fail_without_retained_memory() {
    for (value, expected, message) in [
        (batch(0, 1), 2, "not every planned output partition"),
        (
            RecordBatch::new_empty(Arc::new(Schema::empty())),
            1,
            "unexpected report schema",
        ),
    ] {
        let pool = pool();
        let consumed = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let source = input(vec![Ok(value)], &consumed, &dropped);
        let error = collect(source, expected, &pool).await.unwrap_err();
        assert!(error.to_string().contains(message));
        assert!(dropped.load(Ordering::SeqCst));
        assert_eq!(pool.reserved(), 0);
    }
}

#[tokio::test]
async fn upstream_errors_keep_their_type_and_release_the_collection() {
    let pool = pool();
    let consumed = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let source = input(
        vec![
            Ok(batch(0, 1)),
            Err(DataFusionError::Execution("upstream failure".into())),
        ],
        &consumed,
        &dropped,
    );
    let error = collect(source, 2, &pool).await.unwrap_err();
    assert!(matches!(error, DataFusionError::Execution(message) if message == "upstream failure"));
    assert!(dropped.load(Ordering::SeqCst));
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn cancellation_releases_buffered_reports_and_the_pending_source() {
    let pool = pool();
    let waiting = Arc::new(Notify::new());
    let dropped = Arc::new(AtomicBool::new(false));
    let notify = Arc::clone(&waiting);
    let lifetime = Dropped(Arc::clone(&dropped));
    let stream = stream::iter([Ok(batch(0, 1))])
        .chain(stream::once(async move {
            notify.notify_one();
            std::future::pending::<Result<RecordBatch>>().await
        }))
        .inspect(move |_| {
            let _keep_alive = &lifetime;
        });
    let source = Box::pin(RecordBatchStreamAdapter::new(written_schema(), stream));
    let memory = Arc::clone(&pool);
    let collecting = tokio::spawn(async move { collect(source, 2, &memory).await });
    waiting.notified().await;
    assert!(pool.reserved() >= 2 * size_of::<RecordBatch>());
    collecting.abort();
    assert!(collecting.await.unwrap_err().is_cancelled());
    assert!(dropped.load(Ordering::SeqCst));
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn invalid_partition_bounds_do_not_consume_the_stream() {
    for expected in [0, MAX_OUTPUT_PARTITIONS + 1] {
        let pool = pool();
        let consumed = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let source = input(vec![Ok(batch(0, 1))], &consumed, &dropped);
        assert!(collect(source, expected, &pool).await.is_err());
        assert_eq!(consumed.load(Ordering::SeqCst), 0);
        assert!(dropped.load(Ordering::SeqCst));
        assert_eq!(pool.reserved(), 0);
    }
}

#[tokio::test]
async fn immediately_ready_empty_frames_remain_cancellable() {
    let pool = pool();
    let waiting = Arc::new(Notify::new());
    let notify = Arc::clone(&waiting);
    let dropped = Arc::new(AtomicBool::new(false));
    let lifetime = Dropped(Arc::clone(&dropped));
    let mut consumed = 0;
    let empty = batch(0, 0);
    let stream = stream::repeat_with(move || {
        let _keep_alive = &lifetime;
        consumed += 1;
        if consumed == 8 {
            notify.notify_one();
        }
        Ok(empty.clone())
    });
    let source = Box::pin(RecordBatchStreamAdapter::new(written_schema(), stream));
    let memory = Arc::clone(&pool);
    let collecting = tokio::spawn(async move { collect(source, 1, &memory).await });
    waiting.notified().await;
    assert!(pool.reserved() >= size_of::<RecordBatch>());
    collecting.abort();
    assert!(collecting.await.unwrap_err().is_cancelled());
    assert!(dropped.load(Ordering::SeqCst));
    assert_eq!(pool.reserved(), 0);
}
