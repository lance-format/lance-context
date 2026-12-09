//! A staged task retried after Lance cleanup removed the version its query
//! bound: the retry never reads another version, and the query fails at
//! once, explicitly, without rows; a query of the version that replaced it
//! retries the same failures and succeeds.

use super::*;
use std::sync::OnceLock;

use arrow_array::RecordBatchIterator;
use lance::dataset::cleanup::{CleanupPolicyBuilder, RemovalStats};
use lance::dataset::{WriteMode, WriteParams};

/// Rows of the version that replaces the fixture's: ids from
/// `REPLACEMENT_START`, four fragments.
const REPLACEMENT_START: i64 = 5_000;
const REPLACEMENT_ROWS: usize = 40;

/// Fails the first attempt of every staged task with a retryable error,
/// once `uri` is set. The first such failure first overwrites the table at
/// `uri` and removes every older version, data files included, with Lance
/// cleanup: the retries find the version their query bound gone.
#[derive(Debug, Default)]
struct CleanupBeforeRetries {
    uri: OnceLock<String>,
    removed: OnceLock<RemovalStats>,
    failed: AtomicUsize,
}

impl FaultInjector for CleanupBeforeRetries {
    fn before_task(&self, attempt: &AttemptId) -> Option<QueryError> {
        let uri = self.uri.get()?;
        if attempt.attempt > 0 {
            return None;
        }
        self.removed.get_or_init(|| overwrite_and_clean_up(uri));
        self.failed.fetch_add(1, Ordering::SeqCst);
        Some(QueryError::new(
            ErrorCode::IntermediateUnavailable,
            format!("injected: {attempt} failed"),
        ))
    }
}

/// Overwrite the table at `uri` and remove every version but the new one,
/// as Lance cleanup does once they are old enough. Fault points are
/// synchronous, so this runs on a thread and runtime of its own.
fn overwrite_and_clean_up(uri: &str) -> RemovalStats {
    let uri = uri.to_string();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async move {
            let batch = common::rows(REPLACEMENT_START, REPLACEMENT_ROWS);
            let schema = batch.schema();
            let params = WriteParams {
                mode: WriteMode::Overwrite,
                max_rows_per_file: REPLACEMENT_ROWS / 4,
                ..Default::default()
            };
            let dataset = Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema),
                uri.as_str(),
                Some(params),
            )
            .await
            .unwrap();
            let policy = CleanupPolicyBuilder::default()
                .before_timestamp(chrono::Utc::now())
                .delete_unverified(true)
                .build();
            dataset.cleanup_with_policy(policy).await.unwrap()
        })
    })
    .join()
    .unwrap()
}

/// A staged query's tasks fail their first attempts; before the retries
/// run, the version the query bound is overwritten and cleaned up. The
/// retries fail the query at once with `source_unavailable`, naming the
/// version: no other version is read and no rows are returned. Binding the
/// removed version fails the same way, and a query of the new version
/// recovers from the same first-attempt failures.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_staged_retry_whose_bound_version_was_cleaned_up_fails_explicitly() {
    let intermediate = tempfile::tempdir().unwrap();
    let faults = Arc::new(CleanupBeforeRetries::default());
    let pool = Pool::start(PoolOptions {
        scales: Some(ScalesConfig {
            faults: Some(Arc::clone(&faults) as Arc<dyn FaultInjector>),
            ..scales_config(intermediate.path())
        }),
        ..Default::default()
    })
    .await;
    let uri = pool.fixture.dir.path().join("t.lance");
    let uri = uri.to_str().unwrap().to_string();
    let bound = Dataset::open(&uri).await.unwrap().version().version;
    faults.uri.set(uri.clone()).unwrap();

    let sql = "SELECT k, count(*), sum(v) FROM t GROUP BY k";
    let owner = &pool.nodes[0];
    let info = owner
        .service
        .submit(request(sql, ExecutionMode::Scales))
        .await
        .unwrap();
    assert!(info.execution.distribution.as_ref().unwrap().distributed);
    let started = Instant::now();
    let error = owner
        .service
        .collect(&info.query_id, 1_000_000, 1 << 30)
        .await
        .unwrap_err();
    // Explicit, and at once: not after the deadline or more attempts.
    assert!(
        started.elapsed() < Duration::from_secs(30),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(error.code, ErrorCode::SourceUnavailable, "{error:?}");
    assert!(
        error.message.contains(&format!("version {bound} of ")),
        "{error:?}"
    );
    assert!(error.message.contains("is unavailable"), "{error:?}");
    let removed = faults
        .removed
        .get()
        .expect("cleanup ran before the retries");
    assert!(removed.old_versions >= 1, "{removed:?}");
    assert!(removed.data_files_removed >= 1, "{removed:?}");
    assert!(faults.failed.load(Ordering::SeqCst) >= 1);
    let failed = owner.service.status(&info.query_id).unwrap();
    assert_eq!(failed.state, QueryState::Failed);
    assert_eq!(failed.bindings[0].version, bound);
    assert_eq!(
        failed.error.as_ref().unwrap().code,
        ErrorCode::SourceUnavailable
    );
    // The failed first attempts ran again; the retries' failure ended the
    // query without another attempt.
    assert!(failed.stats.task_retries >= 1, "{:?}", failed.stats);
    assert!(
        failed.stats.task_retries <= faults.failed.load(Ordering::SeqCst) as u64,
        "{:?}",
        failed.stats
    );

    // Binding the removed version fails the same way, on either member.
    for node in &pool.nodes {
        let mut pinned = request(sql, ExecutionMode::Scales);
        pinned.query.versions = vec![VersionPin {
            catalog: None,
            schema: None,
            table: "t".to_string(),
            version: bound,
        }];
        let error = run_request(node, pinned).await.unwrap_err();
        assert_eq!(error.code, ErrorCode::SourceUnavailable, "{error:?}");
        assert!(
            error.message.contains(&format!("version {bound} of ")),
            "{error:?}"
        );
    }

    // The latest version is the replacement; its tasks' failed first
    // attempts run again and the query returns the replacement's rows.
    let (info, rows) = run(
        owner,
        "SELECT count(*) AS n, sum(id) AS total FROM t",
        ExecutionMode::Scales,
    )
    .await
    .unwrap();
    assert!(info.bindings[0].version > bound);
    assert_ran_staged(&info);
    assert!(info.stats.task_retries >= 1, "{:?}", info.stats);
    let total: i64 = (REPLACEMENT_START..REPLACEMENT_START + REPLACEMENT_ROWS as i64).sum();
    assert_eq!(
        common::rendered_rows(&rows),
        vec![format!("{REPLACEMENT_ROWS}|{total}")]
    );
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}
