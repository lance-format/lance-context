//! Members report the CPUs they can use and the host and CPU pool they share
//! them through. Members of one CPU pool are priced on its CPUs: a streaming
//! query runs with fewer tasks per stage, which move fewer rows between them
//! on the same CPUs, and auto runs on one node a query that distributing
//! would slow. Members that share nothing, or report nothing, are priced as
//! before.

use super::*;

const GROUPED: &str = "SELECT k, count(*), sum(v) FROM t GROUP BY k";

/// A member of the CPU pool `pool` (15 CPUs) on the host `host` (96 CPUs),
/// using all of the pool's CPUs.
fn share(host: u64, pool: u64) -> Option<CpuShare> {
    Some(CpuShare {
        millicpus: 15_000,
        host: CpuGroup {
            id: host,
            millicpus: 96_000,
        },
        pool: CpuGroup {
            id: pool,
            millicpus: 15_000,
        },
    })
}

/// Wait up to ten seconds until `node` has every member's CPU report.
async fn wait_for_reports(pool: &Pool, node: usize) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while pool.nodes[node]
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
            pool.nodes[node].service.pool_status()
        )
    });
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn members_of_one_cpu_pool_stream_with_fewer_tasks_and_auto_runs_on_one_node() {
    let expected = common::row_multiset(&reference(GROUPED).await);
    let shared = Pool::start(PoolOptions {
        nodes: 4,
        cpus: vec![share(1, 7); 4],
        ..Default::default()
    })
    .await;
    wait_for_reports(&shared, 0).await;
    let status = shared.nodes[0].service.pool_status();
    assert!(
        status.iter().all(|member| member.cpus == share(1, 7)),
        "{status:?}"
    );

    // Streaming, as requested: four tasks per stage would run on one
    // member's CPUs and move more rows between them than two tasks.
    let (info, rows) = run(&shared.nodes[0], GROUPED, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    let cpus = info.execution.cpus.as_ref().unwrap();
    assert_eq!(
        (cpus.members, cpus.reported, cpus.pools, cpus.hosts),
        (4, 4, 1, 1),
        "{cpus:?}"
    );
    let topology = info.execution.topology.as_ref().unwrap();
    assert_eq!(topology.initial.tasks_per_stage, 4, "{topology:?}");
    assert_eq!(topology.chosen.tasks_per_stage, 2, "{topology:?}");
    assert!(
        topology.chosen.seconds < topology.initial.seconds,
        "{topology:?}"
    );
    assert!(
        topology
            .reason
            .starts_with("up to 2 tasks per stage instead of 4: it is estimated at"),
        "{}",
        topology.reason
    );
    assert_eq!(topology.revalidated, Some(true), "{topology:?}");
    let distribution = info.execution.distribution.as_ref().unwrap();
    assert_eq!(distribution.max_tasks_per_stage, Some(2));
    assert!(
        info.execution.warnings.iter().any(|warning| warning
            .starts_with("the ready members share CPUs, and streaming is estimated at")),
        "{:?}",
        info.execution.warnings
    );

    // Auto: a streaming candidate by its estimate, the query runs on one
    // node.
    let (info, rows) = run(&shared.nodes[0], GROUPED, ExecutionMode::Auto)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    assert_eq!(info.execution.mode, Backend::Single, "{:?}", info.execution);
    assert!(
        info.execution
            .reason
            .contains("; the ready members share CPUs, and streaming is estimated at")
            && info
                .execution
                .reason
                .ends_with(", so the query runs in single mode"),
        "{}",
        info.execution.reason
    );
    // The fixture's estimates are far beyond the deadline, which warns; the
    // query runs on one node, so nothing warns that it is slower there.
    assert!(
        !info
            .execution
            .warnings
            .iter()
            .any(|warning| warning.starts_with("the ready members share CPUs")),
        "{:?}",
        info.execution.warnings
    );

    // EXPLAIN says how the members share CPUs.
    let (_, batches) = run(
        &shared.nodes[0],
        &format!("EXPLAIN {GROUPED}"),
        ExecutionMode::Auto,
    )
    .await
    .unwrap();
    let rows = explain_rows(&batches);
    let text = plan_of(&rows, "routing").unwrap();
    assert!(
        text.contains(
            "cpus: 4 ready members, 4 of which reported their CPUs: 15.0 each on average, in 1 \
             CPU pool(s) on 1 host(s). A stage's tasks on all of them run on 1.00 members' worth \
             of CPUs, and two tasks on 1.00"
        ),
        "{text}"
    );
    shared.wait_until_idle().await;
    drop(shared);

    // With every member priced as a reference node (the policy off), auto
    // streams with a task per member, and the reports stay out of the
    // decision.
    let apart = Pool::start(PoolOptions {
        nodes: 4,
        cpus: vec![share(1, 7); 4],
        shared_cpus: Some(false),
        ..Default::default()
    })
    .await;
    wait_for_reports(&apart, 0).await;
    let (info, rows) = run(&apart.nodes[0], GROUPED, ExecutionMode::Auto)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    assert_eq!(
        info.execution.mode,
        Backend::Streaming,
        "{:?}",
        info.execution
    );
    assert!(info.execution.cpus.is_none(), "{:?}", info.execution);
    let topology = info.execution.topology.as_ref().unwrap();
    assert_eq!(topology.chosen, topology.initial, "{topology:?}");
    assert_eq!(topology.initial.tasks_per_stage, 4);
    apart.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn members_that_share_no_cpus_are_priced_as_before() {
    let expected = common::row_multiset(&reference(GROUPED).await);
    // Members on hosts of their own, and members that report nothing.
    for cpus in [(1..=4).map(|host| share(host, 7)).collect(), Vec::new()] {
        let reported = !cpus.is_empty();
        let pool = Pool::start(PoolOptions {
            nodes: 4,
            cpus,
            ..Default::default()
        })
        .await;
        if reported {
            wait_for_reports(&pool, 0).await;
        }
        let (info, rows) = run(&pool.nodes[0], GROUPED, ExecutionMode::Auto)
            .await
            .unwrap();
        assert_eq!(common::row_multiset(&rows), expected);
        assert_eq!(
            info.execution.mode,
            Backend::Streaming,
            "{:?}",
            info.execution
        );
        assert!(info.execution.cpus.is_none(), "{:?}", info.execution);
        let topology = info.execution.topology.as_ref().unwrap();
        assert_eq!(topology.chosen, topology.initial, "{topology:?}");
        assert_eq!(topology.initial.tasks_per_stage, 4);
        pool.wait_until_idle().await;
    }
}
