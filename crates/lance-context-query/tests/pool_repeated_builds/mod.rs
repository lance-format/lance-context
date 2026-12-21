//! The hash join tables a streaming stage's tasks built, by worker. Every
//! task of a stage builds a collected (broadcast) build side whole, so tasks
//! of one stage on one member build the same table again.

use super::*;

/// The broadcast join of the workers' tasks: each task scans its fragments
/// of `t` and builds the table of `dim`'s rows.
const SQL: &str = "SELECT t.id, dim.label FROM t JOIN dim ON t.k = dim.k WHERE dim.weight > 11";

/// The one stage whose tasks built hash join tables.
fn building_stage(info: &QueryInfo) -> &StageStats {
    let stages: Vec<&StageStats> = info
        .stats
        .stages
        .iter()
        .filter(|stage| stage.builds.is_some())
        .collect();
    assert_eq!(stages.len(), 1, "{:?}", info.stats);
    stages[0]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn each_member_builds_a_broadcast_table_once_by_default() {
    let expected = common::row_multiset(&reference(SQL).await);
    let pool = Pool::start(PoolOptions::default()).await;
    let (info, batches) = run(&pool.nodes[0], SQL, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_ran_distributed(&info);
    assert_eq!(common::row_multiset(&batches), expected);
    // One task of the stage on each of the two members.
    let stage = building_stage(&info);
    assert_eq!(
        (stage.tasks, stage.workers, stage.max_worker_tasks),
        (2, Some(2), Some(1)),
        "{stage:?}"
    );
    let builds = stage.builds.as_ref().unwrap();
    assert_eq!(
        (builds.builds, builds.collected, builds.repeated),
        (2, 2, 0),
        "{builds:?}"
    );
    assert!(builds.rows > 0 && builds.bytes > 0, "{builds:?}");
    assert_eq!(
        (builds.repeated_bytes, builds.repeated_ms),
        (0, 0),
        "{builds:?}"
    );
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tasks_of_one_stage_on_one_member_build_its_broadcast_table_again() {
    let expected = common::row_multiset(&reference(SQL).await);
    // Four tasks per stage on two members, and the routed join kept: two
    // tasks of the joining stage on each member, each building the table.
    let pool = Pool::start(PoolOptions {
        max_tasks_per_stage: Some(4),
        build_candidates: Some(1),
        ..Default::default()
    })
    .await;
    let (info, batches) = run(&pool.nodes[0], SQL, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_ran_distributed(&info);
    assert_eq!(common::row_multiset(&batches), expected);
    let stage = building_stage(&info);
    assert_eq!(
        (stage.tasks, stage.workers, stage.max_worker_tasks),
        (4, Some(2), Some(2)),
        "{stage:?}"
    );
    let builds = stage.builds.as_ref().unwrap();
    // Four builds of one table, two of them repeated on their member.
    assert_eq!(
        (builds.builds, builds.collected, builds.repeated),
        (4, 4, 2),
        "{builds:?}"
    );
    assert!(
        builds.repeated_bytes > 0 && builds.repeated_bytes * 2 <= builds.bytes,
        "{builds:?}"
    );
    assert!(builds.repeated_ms <= builds.ms, "{builds:?}");
    pool.wait_until_idle().await;
}
