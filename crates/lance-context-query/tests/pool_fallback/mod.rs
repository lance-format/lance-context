//! The fallback for queries auto cannot estimate, on a member that cannot
//! run it: scales is the configured fallback, and a member without
//! intermediate storage streams such queries instead, and says why.

use super::*;

/// Grouped over every fragment of `t`: distributes in both distributed
/// modes.
const GROUPED: &str = "SELECT k, count(*), sum(v), min(s), max(d) FROM t GROUP BY k";

/// Scans that split by rows when their sizes are unknown, one task per
/// fragment, so the fallback modes distribute too.
fn unknown_size_scan() -> LanceDistributedConfig {
    let mut config = LanceDistributedConfig::default();
    config.bytes_per_task = 1;
    config.rows_per_task = 1;
    config
}

/// Scales is the fallback for unknown estimates, and node-1 has no
/// intermediate storage. A query whose scans do not know their sizes is not
/// estimated; on node-1 auto streams it over both members, as it streams an
/// estimated scales candidate there, instead of failing for want of a
/// scales backend, and the decision and EXPLAIN say why.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_scales_fallback_streams_on_a_member_without_intermediate_storage() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        unknown_estimate: Some(Backend::Scales),
        auto_scales: true,
        scan: Some(unknown_size_scan()),
        scales: Some(scales_config(intermediate.path())),
        unstaged: vec![1],
        ..Default::default()
    })
    .await;
    for node in &pool.nodes {
        node.opener.sizeless.store(true, Ordering::SeqCst);
    }
    let reason = "auto: the single-node estimate is unknown (a scan's stored size or row count \
                  is missing); the configured fallback scales would be used, but this node has \
                  no intermediate storage, so the query runs in streaming mode";
    let unstaged = &pool.nodes[1];
    let (info, rows) = run(unstaged, GROUPED, ExecutionMode::Auto).await.unwrap();
    assert_eq!(
        info.execution.mode,
        Backend::Streaming,
        "{:?}",
        info.execution
    );
    assert_eq!(info.execution.reason, reason);
    let estimate = info.execution.estimate.as_ref().unwrap();
    assert_eq!(estimate.single_node_seconds, None, "{estimate:?}");
    assert!(info.execution.candidates.is_empty(), "{:?}", info.execution);
    let distribution = info.execution.distribution.as_ref().unwrap();
    assert!(distribution.distributed, "{distribution:?}");
    assert_ran_distributed(&info);
    assert_eq!(
        common::row_multiset(&rows),
        common::row_multiset(&reference(GROUPED).await)
    );

    // EXPLAIN reports the same decision without running the query.
    let (info, batches) = run(unstaged, &format!("EXPLAIN {GROUPED}"), ExecutionMode::Auto)
        .await
        .unwrap();
    assert_eq!(info.execution.mode, Backend::Streaming);
    let explained = explain_rows(&batches);
    let routing = plan_of(&explained, "routing").unwrap();
    assert!(
        routing.starts_with(&format!(
            "mode: streaming (requested: auto)\nreason: {reason}\n"
        )),
        "{routing}"
    );
    pool.wait_until_idle().await;
}
