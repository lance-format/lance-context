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
