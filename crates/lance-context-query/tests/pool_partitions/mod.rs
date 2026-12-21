//! A streaming query's tasks on members that share CPUs plan with the
//! partitions the CPUs granted to each allow: two members of one 8-CPU
//! pool grant each of a stage's two tasks four CPUs, so a query planned
//! with eight partitions runs its tasks with four, returns the same rows,
//! and its distributed plan has the stages predicted for it. EXPLAIN shows
//! the partitions and why. A stage task cap (`SQL_STAGE_MAX_TASKS`) grants
//! the CPUs to the tasks a stage runs. The policy is off by default;
//! members that share nothing, queries planned with no more partitions than
//! granted, and plans without stages keep the query's partitions.

use super::*;

const JOINED: &str = "SELECT a.k, count(*) FROM t a JOIN t b ON a.k = b.k GROUP BY a.k";

/// A member of an 8-CPU pool on a 96-CPU host, using all of the pool's
/// CPUs.
fn share() -> Option<CpuShare> {
    Some(CpuShare {
        millicpus: 8_000,
        host: CpuGroup {
            id: 1,
            millicpus: 96_000,
        },
        pool: CpuGroup {
            id: 7,
            millicpus: 8_000,
        },
    })
}

/// `nodes` members of one 8-CPU pool whose queries plan with eight
/// partitions, with the policy as `granted` sets it.
fn sharing(nodes: usize, granted: Option<bool>) -> PoolOptions {
    PoolOptions {
        nodes,
        target_partitions: 8,
        cpus: vec![share(); nodes],
        granted_partitions: granted,
        ..Default::default()
    }
}

/// Wait up to ten seconds until the first node has every member's CPU
/// report.
async fn wait_for_reports(pool: &Pool) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while pool.nodes[0]
            .service
            .pool_status()
            .iter()
            .any(|member| member.cpus.is_none() || member.available_slots.is_none())
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "the members' CPU reports never arrived: {:?}",
            pool.nodes[0].service.pool_status()
        )
    });
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tasks_on_members_that_share_cpus_run_the_partitions_granted_to_them() {
    let expected = common::row_multiset(&reference(JOINED).await);
    let pool = Pool::start(sharing(2, Some(true))).await;
    wait_for_reports(&pool).await;
    let (info, rows) = run(&pool.nodes[0], JOINED, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    assert_eq!(info.execution.mode, Backend::Streaming);
    let partitions = info.execution.partitions.as_ref().unwrap();
    assert_eq!(
        (
            partitions.tasks_per_stage,
            partitions.initial,
            partitions.chosen,
            partitions.revalidated
        ),
        (2, 8, 4, Some(true)),
        "{partitions:?}"
    );
    assert!(
        (partitions.cpus - 8.0).abs() < 1e-9 && (partitions.granted_cpus - 4.0).abs() < 1e-9,
        "{partitions:?}"
    );
    assert!(
        partitions
            .reason
            .starts_with("4 partitions per task instead of 8: each of the 2 tasks of a stage"),
        "{}",
        partitions.reason
    );
    assert!(partitions.planning_micros.is_some(), "{partitions:?}");
    let distribution = info.execution.distribution.as_ref().unwrap();
    assert!(distribution.distributed, "{distribution:?}");
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn explain_shows_the_partitions_the_statement_would_run_with() {
    let pool = Pool::start(sharing(2, Some(true))).await;
    wait_for_reports(&pool).await;
    let (info, batches) = run(
        &pool.nodes[0],
        &format!("EXPLAIN {JOINED}"),
        ExecutionMode::Streaming,
    )
    .await
    .unwrap();
    let partitions = info.execution.partitions.as_ref().unwrap();
    assert_eq!(
        (partitions.chosen, partitions.revalidated),
        (4, Some(true)),
        "{partitions:?}"
    );
    let rows = explain_rows(&batches);
    let routing = plan_of(&rows, "routing").unwrap();
    assert!(
        routing.contains(
            "partitions: 4 partitions per task instead of 8: each of the 2 tasks of a stage is \
             granted 4.00 of the 8.00 CPUs they run on; its plan has the predicted stages"
        ),
        "{routing}"
    );
    // The explained plan is the one chosen: it repartitions to four.
    let physical = plan_of(&rows, "physical_plan").unwrap();
    assert!(
        physical.contains("partitioning=Hash(")
            && physical.contains("], 4)")
            && !physical.contains("], 8)"),
        "{physical}"
    );
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queries_keep_their_partitions_unless_the_policy_grants_fewer() {
    let expected = common::row_multiset(&reference(JOINED).await);
    // Off, the default: the step does not run.
    let off = Pool::start(sharing(2, None)).await;
    wait_for_reports(&off).await;
    let (info, rows) = run(&off.nodes[0], JOINED, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    assert!(info.execution.partitions.is_none(), "{:?}", info.execution);
    assert!(info.execution.cpus.is_some(), "{:?}", info.execution);
    off.wait_until_idle().await;
    drop(off);

    // Members that report no CPUs share none.
    let apart = Pool::start(PoolOptions {
        nodes: 2,
        target_partitions: 8,
        granted_partitions: Some(true),
        ..Default::default()
    })
    .await;
    let (info, rows) = run(&apart.nodes[0], JOINED, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    assert!(info.execution.partitions.is_none(), "{:?}", info.execution);
    apart.wait_until_idle().await;
    drop(apart);

    // Four partitions are no more than the four CPUs granted to each task.
    let enough = Pool::start(PoolOptions {
        target_partitions: 4,
        ..sharing(2, Some(true))
    })
    .await;
    wait_for_reports(&enough).await;
    let (info, rows) = run(&enough.nodes[0], JOINED, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    let partitions = info.execution.partitions.as_ref().unwrap();
    assert_eq!(
        (
            partitions.initial,
            partitions.chosen,
            partitions.revalidated
        ),
        (4, 4, None),
        "{partitions:?}"
    );
    assert!(
        partitions
            .reason
            .starts_with("4 partitions per task as planned"),
        "{}",
        partitions.reason
    );
    assert_eq!(partitions.planning_micros, None, "{partitions:?}");
    enough.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn four_members_grant_the_tasks_per_stage_their_topology_chose() {
    let expected = common::row_multiset(&reference(JOINED).await);
    let pool = Pool::start(sharing(4, Some(true))).await;
    wait_for_reports(&pool).await;
    let (info, rows) = run(&pool.nodes[0], JOINED, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    let topology = info.execution.topology.as_ref().unwrap();
    // The most tasks one of the chosen topology's stages runs.
    let tasks = topology
        .chosen
        .stages
        .iter()
        .map(|stage| stage.tasks)
        .max()
        .unwrap();
    assert!(tasks <= topology.chosen.tasks_per_stage, "{topology:?}");
    let partitions = info.execution.partitions.as_ref().unwrap();
    assert_eq!(partitions.tasks_per_stage, tasks, "{partitions:?}");
    // The four members' 8 CPUs, among the stage's tasks: four CPUs each for
    // two tasks (four partitions), two for four (two partitions).
    let granted = 8.0 / tasks as f64;
    assert!(
        (partitions.granted_cpus - granted).abs() < 1e-9,
        "{partitions:?}"
    );
    let chosen = if granted >= 4.0 { 4 } else { 2 };
    assert_eq!(
        (
            partitions.initial,
            partitions.chosen,
            partitions.revalidated
        ),
        (8, chosen, Some(true)),
        "{partitions:?}"
    );
    pool.wait_until_idle().await;
}

/// With `SQL_STAGE_MAX_TASKS`, no topology is chosen and every stage runs at
/// most that many tasks: four members of one 8-CPU pool whose stages run two
/// tasks grant each of them four CPUs, not the two a task per member would
/// have.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stage_task_cap_grants_the_cpus_to_the_tasks_it_runs() {
    let expected = common::row_multiset(&reference(JOINED).await);
    let pool = Pool::start(PoolOptions {
        max_tasks_per_stage: Some(2),
        ..sharing(4, Some(true))
    })
    .await;
    wait_for_reports(&pool).await;
    let (info, rows) = run(&pool.nodes[0], JOINED, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    assert!(info.execution.topology.is_none(), "{:?}", info.execution);
    let distribution = info.execution.distribution.as_ref().unwrap();
    assert!(distribution.distributed, "{distribution:?}");
    assert_eq!(
        distribution.stages.iter().map(|stage| stage.tasks).max(),
        Some(2),
        "{distribution:?}"
    );
    let partitions = info.execution.partitions.as_ref().unwrap();
    assert_eq!(
        (
            partitions.tasks_per_stage,
            partitions.initial,
            partitions.chosen,
            partitions.revalidated
        ),
        (2, 8, 4, Some(true)),
        "{partitions:?}"
    );
    assert!(
        (partitions.cpus - 8.0).abs() < 1e-9 && (partitions.granted_cpus - 4.0).abs() < 1e-9,
        "{partitions:?}"
    );
    pool.wait_until_idle().await;
}

/// A streaming plan without stages, whose every scan fits in one task, runs
/// as one task on its owner, whose CPUs no other task of it shares: it keeps
/// the query's partitions, and the decision records no choice.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_plan_without_stages_keeps_its_partitions() {
    let expected = common::row_multiset(&reference(JOINED).await);
    let pool = Pool::start(PoolOptions {
        scan: Some(LanceDistributedConfig::default()),
        ..sharing(2, Some(true))
    })
    .await;
    wait_for_reports(&pool).await;
    let (info, rows) = run(&pool.nodes[0], JOINED, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    let distribution = info.execution.distribution.as_ref().unwrap();
    assert!(!distribution.distributed, "{distribution:?}");
    assert!(
        info.execution.partitions.is_none(),
        "{:?}",
        info.execution.partitions
    );
    pool.wait_until_idle().await;
}
