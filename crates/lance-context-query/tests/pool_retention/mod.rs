//! Different member lifetimes must not change an owner's output locations.

use super::*;

#[derive(Debug, Default)]
struct RetentionProbe(Mutex<Vec<StageManifest>>);

impl FaultInjector for RetentionProbe {
    fn lost_after_commit(&self, manifest: &StageManifest) -> Vec<String> {
        self.0.lock().unwrap().push(manifest.clone());
        Vec::new()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn staged_outputs_use_the_owner_retention_on_every_member() {
    let intermediate = tempfile::tempdir().unwrap();
    let probe = Arc::new(RetentionProbe::default());
    let mut scales = scales_config(intermediate.path());
    scales.faults = Some(probe.clone());
    // Both owners must retain outputs beyond the service's maximum query deadline.
    let retentions = vec![
        Duration::new(24 * 60 * 60, 123),
        Duration::new(48 * 60 * 60, 456),
    ];
    let pool = Pool::start(PoolOptions {
        scales: Some(scales),
        retentions: retentions.clone(),
        ..Default::default()
    })
    .await;
    let sql = "SELECT k, count(*), sum(v) FROM t GROUP BY k ORDER BY k NULLS FIRST";
    let expected = reference(sql).await;
    for (node, retention) in pool.nodes.iter().zip(retentions) {
        probe.0.lock().unwrap().clear();
        let (info, rows) = run(node, sql, ExecutionMode::Scales).await.unwrap();
        assert_ran_staged(&info);
        assert!(info.stats.remote_execution_tasks > 0, "{:?}", info.stats);
        common::assert_same_rows(common::Compare::Ordered, &rows, &expected, sql);
        let prefix = format!(
            "/=v1={}={:09}={}/",
            retention.as_secs(),
            retention.subsec_nanos(),
            info.query_id
        );
        let manifests = probe.0.lock().unwrap().clone();
        assert!(!manifests.is_empty());
        for manifest in manifests {
            assert_eq!(manifest.query, info.query_id.to_string());
            for task in manifest.tasks {
                for partition in task.partitions {
                    assert!(partition.path.contains(&prefix), "{}", partition.path);
                    assert!(partition.index.unwrap().path.contains(&prefix));
                }
            }
        }
        pool.wait_until_idle().await;
        wait_until_removed(intermediate.path()).await;
    }
}
