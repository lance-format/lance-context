use super::*;

const SQL: &str = "SELECT a.k, count(*) FROM t a JOIN t b ON a.id = b.id GROUP BY a.k";

#[derive(Debug, Default)]
struct Outputs(Mutex<Vec<StageManifest>>);

impl FaultInjector for Outputs {
    fn lost_after_commit(&self, manifest: &StageManifest) -> Vec<String> {
        self.0.lock().unwrap().push(manifest.clone());
        Vec::new()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn individually_legal_outputs_share_one_budget_across_workers_and_stages() {
    let intermediate = tempfile::tempdir().unwrap();
    let outputs = Arc::new(Outputs::default());
    let mut config = scales_config(intermediate.path());
    config.faults = Some(Arc::clone(&outputs) as Arc<dyn FaultInjector>);
    let pool = Pool::start(PoolOptions {
        scales: Some(config),
        ..Default::default()
    })
    .await;
    let (info, rows) = run(&pool.nodes[0], SQL, ExecutionMode::Scales)
        .await
        .unwrap();
    assert_ran_staged(&info);
    assert_eq!(
        common::row_multiset(&rows),
        common::row_multiset(&reference(SQL).await)
    );
    let charged = info.stats.charged_output_bytes.unwrap();
    let written = info.stats.shuffle_bytes.unwrap();
    assert!(charged > written, "manifests must also consume the budget");
    let largest_task = {
        let manifests = outputs.0.lock().unwrap();
        assert!(manifests.len() >= 2);
        manifests
            .iter()
            .flat_map(|stage| &stage.tasks)
            .map(|task| {
                task.partitions.iter().map(|part| part.bytes).sum::<u64>()
                    + task.partitions[0].index.as_ref().unwrap().bytes
            })
            .max()
            .unwrap()
    };
    let limit = written - 1;
    assert!(largest_task < limit);
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
    drop(pool);

    let mut config = scales_config(intermediate.path());
    config.max_query_output_bytes = limit;
    let pool = Pool::start(PoolOptions {
        scales: Some(config),
        ..Default::default()
    })
    .await;
    let owner = &pool.nodes[0].service;
    let submitted = owner
        .submit(request(SQL, ExecutionMode::Scales))
        .await
        .unwrap();
    let error = owner
        .collect(&submitted.query_id, 1_000_000, 1 << 30)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}");
    assert!(error.message.contains("scales query output"), "{error:?}");
    let failed = owner.status(&submitted.query_id).unwrap();
    assert_eq!(failed.state, QueryState::Failed);
    assert!(failed.stats.remote_execution_tasks > 0);
    assert_eq!(
        failed.stats.task_retries, 0,
        "a different worker cannot enlarge the query quota"
    );
    assert!(failed.stats.charged_output_bytes.unwrap() <= limit);
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
    run(&pool.nodes[0], "SELECT 1", ExecutionMode::Single)
        .await
        .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failed_attempts_consume_the_same_budget_as_retries() {
    let intermediate = tempfile::tempdir().unwrap();
    let mut config = scales_config(intermediate.path());
    config.compression = lance_context_query::scales::ObjectCompression::None;
    let pool = Pool::start(PoolOptions {
        scales: Some(config),
        ..Default::default()
    })
    .await;
    let (info, rows) = run(&pool.nodes[1], SQL, ExecutionMode::Scales)
        .await
        .unwrap();
    assert_eq!(
        common::row_multiset(&rows),
        common::row_multiset(&reference(SQL).await)
    );
    assert_ran_staged(&info);
    assert_eq!(info.stats.task_retries, 0);
    let successful_outputs = info.stats.charged_output_bytes.unwrap();
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
    drop(pool);

    // The budget covers a complete successful query including its manifests,
    // but not another set of failed attempts. Retries get no fresh quota.
    let faults = Arc::new(SeededFaults::new(
        7,
        FaultRates {
            after_write: 1.0,
            ..Default::default()
        },
        1,
    ));
    let mut config = faulty_scales_config(intermediate.path(), &faults);
    config.compression = lance_context_query::scales::ObjectCompression::None;
    config.max_query_output_bytes = successful_outputs;
    let pool = Pool::start(PoolOptions {
        scales: Some(config),
        ..Default::default()
    })
    .await;
    let owner = &pool.nodes[1].service;
    let submitted = owner
        .submit(request(SQL, ExecutionMode::Scales))
        .await
        .unwrap();
    let error = owner
        .collect(&submitted.query_id, 1_000_000, 1 << 30)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}");
    assert!(error.message.contains("scales query output"), "{error:?}");
    let failed = owner.status(&submitted.query_id).unwrap();
    assert_eq!(failed.state, QueryState::Failed);
    assert!(faults.injected().after_write > 0);
    assert!(failed.stats.task_retries > 0);
    assert!(failed.stats.charged_output_bytes.unwrap() <= successful_outputs);
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// Routing estimates what a staged query writes to intermediate storage
/// and checks it against the output limits: auto runs a query whose
/// estimate exceeds one in another mode and says why, and an explicit
/// scales request keeps its mode with a warning, failing as the limit
/// refuses its writes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn routing_keeps_staged_queries_within_their_output_limits() {
    let staged = |config: ScalesConfig| PoolOptions {
        single_max_estimated_seconds: 5_000.0,
        streaming_max_estimated_seconds: Some(5_001.0),
        auto_scales: true,
        scales: Some(config),
        ..Default::default()
    };
    let expected = common::row_multiset(&reference(SQL).await);
    let intermediate = tempfile::tempdir().unwrap();
    let mut config = scales_config(intermediate.path());
    config.compression = lance_context_query::scales::ObjectCompression::None;
    let pool = Pool::start(staged(config.clone())).await;
    let (info, rows) = run(&pool.nodes[0], SQL, ExecutionMode::Auto).await.unwrap();
    assert_eq!(info.execution.mode, Backend::Scales, "{:?}", info.execution);
    assert_ran_staged(&info);
    assert_eq!(common::row_multiset(&rows), expected);
    let scales = info
        .execution
        .candidates
        .iter()
        .find(|candidate| candidate.mode == Backend::Scales)
        .unwrap();
    let limits = scales.output_limits.unwrap();
    assert_eq!(limits.query_bytes, config.max_query_output_bytes);
    assert_eq!(limits.task_bytes, config.shuffle.max_task_output_bytes);
    assert_eq!(limits.task_attempts, config.task_attempts);
    let committed = scales.memory.as_ref().unwrap().committed.unwrap();
    let charged = info.stats.charged_output_bytes.unwrap() as f64;
    // Uncompressed outputs and their manifests, from the plan's estimates.
    assert!(
        charged / 8.0 <= committed.bytes && committed.bytes <= 8.0 * charged,
        "estimated {committed:?}, charged {charged}"
    );
    assert!(committed.task_bytes <= committed.bytes);
    for candidate in &info.execution.candidates {
        assert!(candidate.infeasible.is_none(), "{candidate:?}");
        let written = candidate.memory.as_ref().and_then(|held| held.committed);
        assert_eq!(written.is_some(), candidate.mode == Backend::Scales);
    }
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
    drop(pool);

    // A query limit below the estimate (and below what the query charges):
    // auto streams; explicit scales warns, runs staged and is refused.
    let limit = (committed.bytes.min(charged) / 2.0) as u64;
    let mut limited = config.clone();
    limited.max_query_output_bytes = limit;
    let pool = Pool::start(staged(limited)).await;
    let (info, rows) = run(&pool.nodes[0], SQL, ExecutionMode::Auto).await.unwrap();
    assert_eq!(
        info.execution.mode,
        Backend::Streaming,
        "{:?}",
        info.execution
    );
    assert!(
        info.execution
            .reason
            .contains("output limit (SQL_SCALES_QUERY_OUTPUT_LIMIT_BYTES), so the query runs in streaming mode"),
        "{}",
        info.execution.reason
    );
    assert_ran_distributed(&info);
    assert_eq!(common::row_multiset(&rows), expected);
    let owner = &pool.nodes[0].service;
    let submitted = owner
        .submit(request(SQL, ExecutionMode::Scales))
        .await
        .unwrap();
    let error = owner
        .collect(&submitted.query_id, 1_000_000, 1 << 30)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}");
    let failed = owner.status(&submitted.query_id).unwrap();
    assert_eq!(failed.execution.mode, Backend::Scales);
    assert!(
        failed.execution.warnings.iter().any(|warning| warning
            .starts_with("scales is estimated to write")
            && warning.ends_with("(SQL_SCALES_QUERY_OUTPUT_LIMIT_BYTES)")),
        "{:?}",
        failed.execution.warnings
    );
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
    drop(pool);

    // A task limit below one task's estimate: auto streams, naming it.
    let mut limited = config.clone();
    limited.shuffle.max_task_output_bytes = (committed.task_bytes / 2.0) as u64;
    let pool = Pool::start(staged(limited)).await;
    let (info, rows) = run(&pool.nodes[0], SQL, ExecutionMode::Auto).await.unwrap();
    assert_eq!(
        info.execution.mode,
        Backend::Streaming,
        "{:?}",
        info.execution
    );
    assert!(
        info.execution
            .reason
            .contains("a task attempt may write (SQL_SCALES_TASK_OUTPUT_LIMIT_BYTES)"),
        "{}",
        info.execution.reason
    );
    assert_eq!(common::row_multiset(&rows), expected);
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}
