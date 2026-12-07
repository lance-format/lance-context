//! Cross the worker codec with unequal UNION inputs, multiple local partitions,
//! an eligible task retry and loss of that task's committed shuffle index.

use std::collections::{BTreeSet, HashMap};

use super::*;

#[derive(Debug, Default)]
struct QueryTrace {
    failed: Option<AttemptId>,
    lost: bool,
    attempts: Vec<AttemptId>,
    commits: Vec<StageManifest>,
}

#[derive(Debug, Default)]
struct UnionRecoveryFaults(Mutex<HashMap<String, QueryTrace>>);

impl FaultInjector for UnionRecoveryFaults {
    fn before_task(&self, attempt: &AttemptId) -> Option<QueryError> {
        let mut queries = self.0.lock().unwrap();
        let trace = queries.entry(attempt.query.clone()).or_default();
        trace.attempts.push(attempt.clone());
        if trace.failed.is_none() {
            trace.failed = Some(attempt.clone());
            Some(QueryError::new(
                ErrorCode::ResourcesExhausted,
                "injected first task failure for UNION recovery",
            ))
        } else {
            None
        }
    }

    fn lost_after_commit(&self, manifest: &StageManifest) -> Vec<String> {
        let mut queries = self.0.lock().unwrap();
        let trace = queries.get_mut(&manifest.query).unwrap();
        trace.commits.push(manifest.clone());
        let failed = trace.failed.as_ref().unwrap();
        if trace.lost || manifest.stage != failed.stage {
            return Vec::new();
        }
        let task = manifest
            .tasks
            .iter()
            .find(|task| task.task == failed.task)
            .unwrap();
        assert!(
            task.attempt > failed.attempt,
            "the failed task must retry first"
        );
        let index = task.partitions[0].index.as_ref().unwrap().path.clone();
        trace.lost = true;
        vec![index]
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unequal_union_inputs_keep_partition_coverage_after_retry_and_recomputation() {
    let queries = [
        (
            common::Compare::Multiset,
            "SELECT k, count(*) FROM (SELECT k FROM t WHERE id < 500 \
             UNION ALL SELECT k FROM dim) GROUP BY k",
        ),
        (
            common::Compare::Ordered,
            "SELECT k, count(*), max(id) FROM (\
             SELECT k, id FROM t WHERE id < 500 \
             UNION ALL SELECT k, CAST(k AS BIGINT) AS id FROM dim \
             UNION ALL SELECT k, id FROM t WHERE id < 0) \
             GROUP BY k ORDER BY k NULLS FIRST LIMIT 17 OFFSET 3",
        ),
        (
            common::Compare::Ordered,
            "SELECT id AS value FROM t WHERE id < 120 \
             UNION ALL SELECT CAST(k AS BIGINT) AS value FROM dim \
             UNION ALL SELECT id AS value FROM t WHERE id < 0 \
             ORDER BY value NULLS FIRST",
        ),
    ];
    let mut observed_task_counts = BTreeSet::new();
    // The main fixture has uneven, partly indexed fragments and deletions;
    // dim has one fragment. Their branches therefore request different task
    // counts. Exercise both even and uneven local partition counts as well.
    for (nodes, target_partitions, cpu_target) in [(2, 2, 0), (3, 3, 0), (2, 3, 128)] {
        let intermediate = tempfile::tempdir().unwrap();
        let faults = Arc::new(UnionRecoveryFaults::default());
        let mut scales = scales_config(intermediate.path());
        scales.faults = Some(Arc::clone(&faults) as Arc<dyn FaultInjector>);
        let task_attempts = scales.task_attempts;
        let scan = (cpu_target > 0).then(|| {
            let mut config = LanceDistributedConfig::default();
            // These inputs are far below the byte target. Their live-row
            // target alone requests distribution and work balancing.
            config.bytes_per_task = usize::MAX;
            config.cpu_rows_per_task = cpu_target;
            config
        });
        let pool = Pool::start(PoolOptions {
            nodes,
            target_partitions,
            scan,
            scales: Some(scales),
            ..Default::default()
        })
        .await;
        for (index, (comparison, sql)) in queries.iter().enumerate() {
            let expected = reference(sql).await;
            // Compare the same bound Lance inputs through each explicit mode
            // before introducing staged retry/recomputation for that SQL.
            for mode in [ExecutionMode::Single, ExecutionMode::Streaming] {
                let (info, rows) = run(&pool.nodes[index % nodes], sql, mode)
                    .await
                    .unwrap_or_else(|error| {
                        panic!(
                            "{nodes} nodes, {target_partitions} partitions, {mode:?}, {sql}: {error}"
                        )
                    });
                common::assert_same_rows(*comparison, &rows, &expected, sql);
                match mode {
                    ExecutionMode::Single => assert_ran_locally(&info),
                    ExecutionMode::Streaming => assert_ran_distributed(&info),
                    _ => unreachable!(),
                }
                pool.wait_until_idle().await;
            }
            let (info, rows) = run(&pool.nodes[index % nodes], sql, ExecutionMode::Scales)
                .await
                .unwrap_or_else(|error| {
                    panic!("{nodes} nodes, {target_partitions} partitions, {sql}: {error}")
                });
            common::assert_same_rows(*comparison, &rows, &expected, sql);
            assert_ran_staged(&info);
            assert!(info.stats.task_retries > 0, "{sql}: {:?}", info.stats);
            assert!(info.stats.recomputed_tasks > 0, "{sql}: {:?}", info.stats);
            {
                let traces = faults.0.lock().unwrap();
                let trace = &traces[&info.query_id];
                let failed = trace.failed.as_ref().unwrap();
                assert!(trace.lost, "the committed index loss must occur");
                assert!(trace
                    .attempts
                    .iter()
                    .all(|attempt| attempt.attempt < task_attempts));
                assert!(
                    trace.attempts.iter().any(|attempt| {
                        attempt.stage == failed.stage
                            && attempt.task == failed.task
                            && attempt.attempt >= failed.attempt + 2
                    }),
                    "the same logical task must retry and then be recomputed"
                );
                assert!(
                    trace.commits.iter().any(|manifest| {
                        manifest.stage == failed.stage && manifest.generation > 0
                    }),
                    "recomputation must commit a new generation"
                );
                assert!(
                    trace
                        .commits
                        .iter()
                        .flat_map(|manifest| &manifest.tasks)
                        .any(|task| task.partitions.len() > 1),
                    "the test must execute tasks with multiple output partitions"
                );
                observed_task_counts
                    .extend(trace.commits.iter().map(|manifest| manifest.tasks.len()));
            }
            wait_until_removed(intermediate.path()).await;
            pool.wait_until_idle().await;
        }
    }
    assert!(
        observed_task_counts.len() > 1,
        "the UNION plans must exercise different stage task counts: {observed_task_counts:?}"
    );
}
