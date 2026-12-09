//! Routing contracts: an explicitly requested mode runs in that mode
//! whatever auto would select, and a mode this node cannot run fails or
//! warns instead of moving the query elsewhere; queries whose scans do not
//! know their sizes are not estimated, run in the configured fallback mode,
//! and the decision and EXPLAIN say why.

use super::*;

/// Grouped over every fragment of `t`: distributes in both distributed
/// modes.
const GROUPED: &str = "SELECT k, count(*), sum(v), min(s), max(d) FROM t GROUP BY k";

/// The reason routing gives when an unestimated query runs in `fallback`.
fn fallback_reason(fallback: Backend) -> String {
    format!(
        "auto: the single-node estimate is unknown (a scan's stored size or row count is \
         missing), so the configured fallback {fallback} is used"
    )
}

/// `info` ran as `mode` with its tasks on both members, or locally for
/// single execution.
fn assert_ran_distributed_as(info: &QueryInfo, mode: Backend, context: &str) {
    assert_eq!(info.execution.mode, mode, "{context}: {:?}", info.execution);
    match mode {
        Backend::Single => assert_ran_locally(info),
        Backend::Streaming => {
            let distribution = info.execution.distribution.as_ref().unwrap();
            assert!(distribution.distributed, "{context}: {distribution:?}");
            assert_ran_distributed(info);
        }
        Backend::Scales => assert_ran_staged(info),
    }
}

/// Run `sql` in every explicit mode and in auto on `node`: each explicit
/// mode runs as requested, says so and returns the reference rows, and
/// auto runs `sql` in `auto`.
async fn assert_explicit_modes_kept(node: &Node, sql: &str, auto: Backend) {
    let expected = common::row_multiset(&reference(sql).await);
    let (info, rows) = run(node, sql, ExecutionMode::Auto).await.unwrap();
    assert_eq!(info.execution.requested, ExecutionMode::Auto);
    assert!(
        info.execution.reason.starts_with("auto: estimated"),
        "{}",
        info.execution.reason
    );
    assert_ran_distributed_as(&info, auto, "auto");
    assert_eq!(common::row_multiset(&rows), expected, "auto");
    let auto_candidates = info.execution.candidates.clone();
    for (requested, mode, reason) in [
        (
            ExecutionMode::Single,
            Backend::Single,
            "single execution was requested",
        ),
        (
            ExecutionMode::Streaming,
            Backend::Streaming,
            "streaming execution was requested",
        ),
        (
            ExecutionMode::Scales,
            Backend::Scales,
            "scales execution was requested",
        ),
    ] {
        let context = format!("{requested:?} where auto selects {auto}");
        let (info, rows) = run(node, sql, requested)
            .await
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        assert_eq!(info.execution.requested, requested, "{context}");
        assert_eq!(info.execution.reason, reason, "{context}");
        assert_ran_distributed_as(&info, mode, &context);
        // The same candidates as auto weighed: only the selection differs.
        assert_eq!(info.execution.candidates, auto_candidates, "{context}");
        assert_eq!(common::row_multiset(&rows), expected, "{context}");
    }
}

/// An explicitly requested mode is never replaced by the one auto selects:
/// where auto runs a query locally, streaming and scales distribute it, and
/// where auto stages it, single runs it locally and streaming streams it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn explicit_modes_are_never_replaced_by_the_mode_auto_selects() {
    // Thresholds above every estimate: auto runs every query locally.
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        single_max_estimated_seconds: 1e12,
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    assert_explicit_modes_kept(&pool.nodes[1], GROUPED, Backend::Single).await;
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
    drop(pool);

    // t's scans estimate above the streaming threshold: auto stages them.
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        single_max_estimated_seconds: 5_000.0,
        streaming_max_estimated_seconds: Some(5_001.0),
        auto_scales: true,
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    assert_explicit_modes_kept(&pool.nodes[0], GROUPED, Backend::Scales).await;
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// A mode this node cannot run is never replaced by one it can: scales on a
/// member without intermediate storage fails explicitly (auto streams
/// instead, and says why), and the distributed modes requested while only
/// the owner is ready keep their mode, warn that they cannot spread, and
/// run as one task on the owner.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn infeasible_explicit_modes_fail_or_warn_and_are_never_replaced() {
    let intermediate = tempfile::tempdir().unwrap();
    let mut pool = Pool::start(PoolOptions {
        single_max_estimated_seconds: 5_000.0,
        streaming_max_estimated_seconds: Some(5_001.0),
        auto_scales: true,
        scales: Some(scales_config(intermediate.path())),
        // node-1 has no intermediate storage.
        unstaged: vec![1],
        ..Default::default()
    })
    .await;
    let expected = common::row_multiset(&reference(GROUPED).await);

    let error = run(&pool.nodes[1], GROUPED, ExecutionMode::Scales)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::UnsupportedMode, "{error:?}");
    assert_eq!(
        error.message,
        "scales execution is not available: this node has no query pool with intermediate \
         storage configured"
    );
    let (info, rows) = run(&pool.nodes[1], GROUPED, ExecutionMode::Auto)
        .await
        .unwrap();
    assert_eq!(
        info.execution.mode,
        Backend::Streaming,
        "{:?}",
        info.execution
    );
    assert!(
        info.execution
            .reason
            .ends_with("scales would be the candidate, but this node has no intermediate storage"),
        "{}",
        info.execution.reason
    );
    assert_ran_distributed(&info);
    assert_eq!(common::row_multiset(&rows), expected);
    pool.wait_until_idle().await;

    // Only the owner is ready.
    drop(pool.nodes.remove(1));
    pool.wait_until_ready(1).await;
    let owner = &pool.nodes[0];
    let (info, rows) = run(owner, GROUPED, ExecutionMode::Auto).await.unwrap();
    assert_eq!(info.execution.mode, Backend::Single);
    assert_eq!(
        info.execution.reason,
        "auto: 1 pool member(s) ready to run tasks, so the query runs locally"
    );
    assert_eq!(common::row_multiset(&rows), expected);
    for (requested, mode) in [
        (ExecutionMode::Streaming, Backend::Streaming),
        (ExecutionMode::Scales, Backend::Scales),
    ] {
        let context = format!("{requested:?} with one ready member");
        let infeasible = "needs at least 2 pool members ready to run tasks, and 1 are";
        let (info, rows) = run(owner, GROUPED, requested)
            .await
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        assert_eq!(info.execution.mode, mode, "{context}: {:?}", info.execution);
        assert_eq!(
            info.execution.reason,
            format!("{mode} execution was requested"),
            "{context}"
        );
        let candidate = info
            .execution
            .candidates
            .iter()
            .find(|candidate| candidate.mode == mode)
            .unwrap();
        assert_eq!(
            candidate.infeasible.as_deref(),
            Some(infeasible),
            "{context}"
        );
        assert!(
            info.execution
                .warnings
                .contains(&format!("{mode} {infeasible}")),
            "{context}: {:?}",
            info.execution.warnings
        );
        let distribution = info.execution.distribution.as_ref().unwrap();
        assert_eq!(distribution.ready_workers, 1, "{context}");
        assert!(!distribution.distributed, "{context}: {distribution:?}");
        assert_eq!(info.stats.remote_execution_tasks, 0, "{context}");
        assert_eq!(common::row_multiset(&rows), expected, "{context}");

        // EXPLAIN shows the requested mode and the warning.
        let (_, batches) = run(owner, &format!("EXPLAIN {GROUPED}"), requested)
            .await
            .unwrap();
        let explained = explain_rows(&batches);
        let routing = plan_of(&explained, "routing").unwrap();
        let requested_name = serde_json::to_value(requested).unwrap();
        assert!(
            routing.starts_with(&format!(
                "mode: {mode} (requested: {})\nreason: {mode} execution was requested\n",
                requested_name.as_str().unwrap()
            )),
            "{context}: {routing}"
        );
        assert!(
            routing.contains(&format!("\nwarning: {mode} {infeasible}")),
            "{context}: {routing}"
        );
        assert!(
            routing.ends_with("\ndistribution: one task on the owner; 1 ready members"),
            "{context}: {routing}"
        );
    }
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// Scans that split by rows when their sizes are unknown, one task per
/// fragment, so the fallback modes distribute too.
fn unknown_size_scan() -> LanceDistributedConfig {
    let mut config = LanceDistributedConfig::default();
    config.bytes_per_task = 1;
    config.rows_per_task = 1;
    config
}

/// A query whose scans do not all know their stored size is not estimated:
/// auto runs it in the configured fallback mode (single by default), and
/// the decision, its estimate and EXPLAIN say why. The same query with
/// sizes is estimated, and explicit modes are unaffected.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queries_without_scan_sizes_use_the_fallback_mode_and_say_so() {
    let expected = common::row_multiset(&reference(GROUPED).await);
    for fallback in [None, Some(Backend::Streaming), Some(Backend::Scales)] {
        let intermediate = tempfile::tempdir().unwrap();
        let pool = Pool::start(PoolOptions {
            unknown_estimate: fallback,
            // Scales can be the fallback only when auto selects scales.
            auto_scales: fallback == Some(Backend::Scales),
            scan: Some(unknown_size_scan()),
            scales: Some(scales_config(intermediate.path())),
            ..Default::default()
        })
        .await;
        let fallback = fallback.unwrap_or(Backend::Single);
        let receiver = &pool.nodes[1];

        // With sizes, the query is estimated.
        let (info, _) = run(receiver, GROUPED, ExecutionMode::Auto).await.unwrap();
        let estimate = info.execution.estimate.as_ref().unwrap();
        assert!(
            estimate.single_node_seconds.is_some(),
            "{fallback}: {estimate:?}"
        );
        assert_ne!(
            info.execution.reason,
            fallback_reason(fallback),
            "{fallback}"
        );

        for node in &pool.nodes {
            node.opener.sizeless.store(true, Ordering::SeqCst);
        }
        let context = format!("fallback {fallback}");
        let (info, rows) = run(receiver, GROUPED, ExecutionMode::Auto)
            .await
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        assert_eq!(
            info.execution.reason,
            fallback_reason(fallback),
            "{context}"
        );
        assert_ran_distributed_as(&info, fallback, &context);
        assert_eq!(common::row_multiset(&rows), expected, "{context}");
        let estimate = info.execution.estimate.as_ref().unwrap();
        assert_eq!(estimate.single_node_seconds, None, "{context}");
        assert_eq!(estimate.scan_bytes, None, "{context}");
        assert_eq!(estimate.scan_rows, info.estimate.rows, "{context}");
        assert!(estimate.scan_rows.is_some(), "{context}: {estimate:?}");
        assert_eq!(
            estimate.basis,
            "a scan's stored size or row count is unknown, so the query is not estimated",
            "{context}"
        );
        assert!(info.execution.candidates.is_empty(), "{context}");
        assert!(info.execution.warnings.is_empty(), "{context}");
        assert_eq!(info.estimate.bytes, None, "{context}");

        // EXPLAIN reports the same decision without running the query.
        let (info, batches) = run(receiver, &format!("EXPLAIN {GROUPED}"), ExecutionMode::Auto)
            .await
            .unwrap();
        assert_eq!(info.execution.mode, fallback, "{context}");
        assert_eq!(info.stats.execution_tasks, 0, "{context}");
        let explained = explain_rows(&batches);
        let routing = plan_of(&explained, "routing").unwrap();
        assert!(
            routing.starts_with(&format!(
                "mode: {fallback} (requested: auto)\nreason: {}\nestimate: unknown on one \
                 reference node; scans read unknown stored bytes and {} rows;",
                fallback_reason(fallback),
                info.estimate.rows.unwrap()
            )),
            "{context}: {routing}"
        );
        assert!(
            routing.contains(
                "\nestimate basis: a scan's stored size or row count is unknown, so the query \
                 is not estimated"
            ),
            "{context}: {routing}"
        );
        assert!(!routing.contains("candidates:"), "{context}: {routing}");

        // Explicit modes are unaffected by the missing sizes.
        let (info, rows) = run(receiver, GROUPED, ExecutionMode::Streaming)
            .await
            .unwrap();
        assert_eq!(info.execution.reason, "streaming execution was requested");
        assert_ran_distributed_as(&info, Backend::Streaming, &context);
        assert_eq!(common::row_multiset(&rows), expected, "{context}");
        wait_until_removed(intermediate.path()).await;
        pool.wait_until_idle().await;
    }
}
