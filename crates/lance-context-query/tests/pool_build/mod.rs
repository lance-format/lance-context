//! A streaming query's hash joins are planned again for its topology: a
//! join routed to partition both inputs collects its small build side
//! instead when the exchanges that saves outweigh the broadcast, and the
//! plan that runs has the stages predicted for it. One candidate keeps the
//! routed plan, and four members choose the build strategy for the tasks
//! per stage their topology took.

use lance_context_query::cost::{Boundary, JoinBuild};

use super::*;

/// A join whose build side, dim's rows of weight above 11, is a few dozen
/// rows, probed by every live row of t.
const DIMENSION: &str =
    "SELECT t.id, dim.label FROM t JOIN dim ON t.k = dim.k WHERE dim.weight > 11";
/// A join of two scans of t, grouped: its sides are the same size.
const JOINED: &str = "SELECT a.k, count(*) FROM t a JOIN t b ON a.k = b.k GROUP BY a.k";

/// Members whose joins are routed to partition (every build side is above
/// one byte), on a network slow enough that exchanges dominate estimates.
fn partitioning(nodes: usize) -> PoolOptions {
    PoolOptions {
        nodes,
        join_collect_max_bytes: Some(1),
        network_bytes_per_second: Some(0.01),
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_join_routed_to_partition_broadcasts_its_small_build_side_instead() {
    let expected = common::row_multiset(&reference(DIMENSION).await);
    let pool = Pool::start(partitioning(2)).await;
    let (info, rows) = run(&pool.nodes[0], DIMENSION, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    assert_eq!(info.execution.mode, Backend::Streaming);
    // Two members: the topology is the routed one, and the joins are
    // planned for its two tasks per stage.
    assert!(info.execution.topology.is_none(), "{:?}", info.execution);
    let build = info.execution.build.as_ref().unwrap();
    assert_eq!(build.tasks_per_stage, 2, "{build:?}");
    let builds = |variant: &lance_context_query::service::BuildVariant| {
        variant
            .joins
            .iter()
            .map(|join| join.build)
            .collect::<Vec<_>>()
    };
    assert_eq!(builds(&build.initial), vec![JoinBuild::Partitioned]);
    assert_eq!(build.initial.collect_max_bytes, 1);
    assert_eq!(
        builds(&build.chosen),
        vec![JoinBuild::Broadcast],
        "{build:?}"
    );
    assert!(
        build.chosen.collect_max_bytes as f64 > build.chosen.joins[0].build_bytes,
        "{build:?}"
    );
    assert!(
        build.chosen.topology.seconds < build.initial.topology.seconds * 0.9,
        "{build:?}"
    );
    assert!(build.chosen.planning_micros.is_some(), "{build:?}");
    assert!(
        build.reason.starts_with("collecting build sides below")
            && build
                .reason
                .contains("instead of collecting build sides below 1 B (joins: 1 partitioned)"),
        "{}",
        build.reason
    );
    assert_eq!(build.revalidated, Some(true), "{build:?}");
    assert!(!build.truncated);
    // The plan that ran broadcasts dim's rows, in the stages predicted.
    let distribution = info.execution.distribution.as_ref().unwrap();
    assert_eq!(distribution.stages, build.chosen.topology.stages);
    assert!(
        distribution
            .stages
            .iter()
            .any(|stage| stage.boundary == Some(Boundary::Broadcast)),
        "{distribution:?}"
    );
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_build_candidate_keeps_the_routed_joins() {
    let expected = common::row_multiset(&reference(DIMENSION).await);
    let pool = Pool::start(PoolOptions {
        build_candidates: Some(1),
        ..partitioning(2)
    })
    .await;
    let (info, rows) = run(&pool.nodes[0], DIMENSION, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    assert!(info.execution.build.is_none(), "{:?}", info.execution);
    let distribution = info.execution.distribution.as_ref().unwrap();
    assert!(
        distribution
            .stages
            .iter()
            .all(|stage| stage.boundary != Some(Boundary::Broadcast)),
        "{distribution:?}"
    );
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn explain_shows_the_join_builds_the_statement_would_run_with() {
    let pool = Pool::start(partitioning(2)).await;
    let (info, batches) = run(
        &pool.nodes[0],
        &format!("EXPLAIN {DIMENSION}"),
        ExecutionMode::Streaming,
    )
    .await
    .unwrap();
    let build = info.execution.build.as_ref().unwrap();
    assert_eq!(build.revalidated, Some(true), "{build:?}");
    let rows = explain_rows(&batches);
    let routing = plan_of(&rows, "routing").unwrap();
    assert!(
        routing.contains("build: collecting build sides below")
            && routing.contains("its plan has the predicted stages")
            && routing.contains("builds priced with up to 2 tasks per stage"),
        "{routing}"
    );
    // The explained plan is the one chosen: its join collects dim's rows.
    let physical = plan_of(&rows, "physical_plan").unwrap();
    assert!(
        physical.contains("HashJoinExec: mode=CollectLeft")
            && !physical.contains("mode=Partitioned"),
        "{physical}"
    );
    let distributed = plan_of(&rows, "distributed_plan").unwrap();
    assert!(distributed.contains("Broadcast"), "{distributed}");
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn four_members_plan_their_joins_for_the_chosen_topology() {
    let expected = common::row_multiset(&reference(JOINED).await);
    let pool = Pool::start(PoolOptions {
        nodes: 4,
        ..Default::default()
    })
    .await;
    let (info, rows) = run(&pool.nodes[0], JOINED, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    let topology = info.execution.topology.as_ref().unwrap();
    let build = info.execution.build.as_ref().unwrap();
    // The joins were priced with the tasks per stage the topology chose,
    // and the routed plan is the topology's.
    assert_eq!(build.tasks_per_stage, topology.chosen.tasks_per_stage);
    assert_eq!(build.initial.topology, topology.chosen);
    // The plan that ran is the chosen one, with its predicted stages.
    assert_ne!(
        build.revalidated,
        Some(false),
        "the chosen plan did not have its predicted stages: {build:?}"
    );
    let distribution = info.execution.distribution.as_ref().unwrap();
    assert_eq!(
        distribution.stages, build.chosen.topology.stages,
        "{build:?}"
    );
    if build.chosen != build.initial {
        assert_eq!(build.revalidated, Some(true), "{build:?}");
        assert!(
            build.chosen.topology.seconds < build.initial.topology.seconds,
            "{build:?}"
        );
    } else {
        assert_eq!(build.revalidated, None, "{build:?}");
    }
    pool.wait_until_idle().await;
}
