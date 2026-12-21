//! A streaming query's topology is chosen for the task slots of the ready
//! members: with room for up to one task per member in every stage it plans
//! as routed; on members whose slots cannot hold that pipeline, or whose
//! free slots another query holds, it plans with fewer tasks per stage
//! instead of failing or waiting. Two members leave nothing to choose.

use super::*;

/// A grouping, whose scan and final aggregation each run a task per member,
/// and a join of two scans, grouped.
const GROUPED: &str = "SELECT k, count(*), sum(v) FROM t GROUP BY k";
const JOINED: &str = "SELECT a.k, count(*) FROM t a JOIN t b ON a.k = b.k GROUP BY a.k";

fn slots(info: &QueryInfo) -> usize {
    info.execution
        .distribution
        .as_ref()
        .unwrap()
        .stages
        .iter()
        .map(|stage| stage.tasks)
        .sum()
}

/// The free task slots `node` last saw on the members: their probe
/// answers, not the queries it ran, tell it.
fn seen_free(pool: &Pool, node: usize) -> usize {
    pool.nodes[node]
        .service
        .pool_status()
        .iter()
        .map(|member| member.available_slots.unwrap_or(usize::MAX / 8))
        .sum()
}

/// Wait up to ten seconds until `node` sees `free` slots on the members.
async fn wait_until_seen_free(pool: &Pool, node: usize, free: usize) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while seen_free(pool, node) != free {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "free slots never read {free}: {:?}",
            pool.nodes[node].service.pool_status()
        )
    });
}

/// Wait up to ten seconds until a query waits for `node`'s admission. Every
/// query is `Queued` when submitted: whether it waits is decided once its
/// task first asks to run, so a slot freed before then admits it at once,
/// and it is not checked again.
async fn wait_until_waiting_for_admission(pool: &Pool, node: usize) {
    let service = &pool.nodes[node].service;
    tokio::time::timeout(Duration::from_secs(10), async {
        while service.queued_queries().iter().sum::<usize>() == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the query never waited for node admission");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn members_with_too_few_slots_stream_with_fewer_tasks_per_stage() {
    let expected = common::row_multiset(&reference(GROUPED).await);
    // Two members: nothing to choose.
    let two = Pool::start(PoolOptions::default()).await;
    let (info, rows) = run(&two.nodes[0], GROUPED, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    assert!(info.execution.topology.is_none(), "{:?}", info.execution);
    two.wait_until_idle().await;
    drop(two);

    // Four idle members with room: every stage runs a task per member, as
    // routed, and the plan has the predicted stages.
    let idle = Pool::start(PoolOptions {
        nodes: 4,
        ..Default::default()
    })
    .await;
    let (info, rows) = run(&idle.nodes[0], GROUPED, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    let topology = info.execution.topology.as_ref().unwrap();
    assert_eq!(topology.members, 4, "{topology:?}");
    assert_eq!(topology.chosen, topology.initial, "{topology:?}");
    assert_eq!(topology.initial.tasks_per_stage, 4);
    assert!(topology.reason.contains("as routed"), "{}", topology.reason);
    assert_eq!(topology.revalidated, None);
    assert!(!topology.alternatives.is_empty(), "{topology:?}");
    let distribution = info.execution.distribution.as_ref().unwrap();
    assert_eq!(distribution.max_tasks_per_stage, None);
    assert_eq!(distribution.stages, topology.initial.stages);
    assert!(
        distribution.stages.iter().all(|stage| stage.tasks == 4),
        "{distribution:?}"
    );
    let routed = slots(&info);
    assert_eq!(routed, topology.initial.task_slots);
    idle.wait_until_idle().await;
    drop(idle);

    // Four members with fewer slots in all than that pipeline needs: it
    // would fail; with fewer tasks per stage it fits them.
    let limits = vec![2, 2, 1, 1];
    let small = limits.iter().sum::<usize>();
    assert!(small < routed, "{small} slots, {routed} tasks");
    let tight = Pool::start(PoolOptions {
        nodes: 4,
        task_limits: limits.clone(),
        ..Default::default()
    })
    .await;
    let (info, rows) = run(&tight.nodes[0], GROUPED, ExecutionMode::Streaming)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    let topology = info.execution.topology.as_ref().unwrap();
    assert_eq!(topology.task_slots, small, "{topology:?}");
    assert!(
        topology.initial.infeasible.as_ref().is_some_and(|why| why
            == &format!("needs {routed} task slots, more than the {small} of the ready members")),
        "{topology:?}"
    );
    let chosen = &topology.chosen;
    assert!(chosen.tasks_per_stage < 4, "{topology:?}");
    assert!(
        chosen.task_slots <= small && chosen.fits_free_slots,
        "{topology:?}"
    );
    assert!(
        topology.reason.starts_with(&format!(
            "up to {} tasks per stage instead of 4: with up to 4 tasks per stage (one per ready \
             member) the query needs {routed} task slots",
            chosen.tasks_per_stage
        )),
        "{}",
        topology.reason
    );
    assert_eq!(topology.revalidated, Some(true), "{topology:?}");
    let distribution = info.execution.distribution.as_ref().unwrap();
    assert_eq!(
        distribution.max_tasks_per_stage,
        Some(chosen.tasks_per_stage)
    );
    assert_eq!(distribution.stages, chosen.stages);
    assert_eq!(slots(&info), chosen.task_slots);
    // EXPLAIN shows the choice, once the owner has seen the slots freed.
    wait_until_seen_free(&tight, 0, small).await;
    let (explained, batches) = run(
        &tight.nodes[0],
        &format!("EXPLAIN {GROUPED}"),
        ExecutionMode::Streaming,
    )
    .await
    .unwrap();
    let rows = explain_rows(&batches);
    let text = plan_of(&rows, "routing").unwrap();
    assert!(
        text.contains(&format!(
            "topology: up to {} tasks per stage instead of 4",
            chosen.tasks_per_stage
        )) && text.contains("; its plan has the predicted stages")
            && text.contains(&format!(
                "for 4 ready members with {small} of their {small} task slots free: up to 4 tasks \
                 per stage"
            )),
        "{text}"
    );
    assert_eq!(
        explained.execution.topology.as_ref().map(|t| &t.chosen),
        Some(chosen)
    );
    tight.wait_until_idle().await;
    drop(tight);

    // Planned as routed, the pipeline does not fit.
    let routed_only = Pool::start(PoolOptions {
        nodes: 4,
        task_limits: limits,
        topology_candidates: Some(1),
        ..Default::default()
    })
    .await;
    let error = run(&routed_only.nodes[0], GROUPED, ExecutionMode::Streaming)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}");
    assert!(
        error
            .message
            .contains(&format!("needs more than the {small} task slots")),
        "{error:?}"
    );
    routed_only.wait_until_idle().await;
}

/// Another query holds half of the members' slots: a pipeline that needs
/// more than the rest runs in them with fewer tasks per stage at once,
/// instead of waiting for the holding query's slots.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_busy_pool_streams_in_the_free_slots_instead_of_waiting() {
    let expected = common::row_multiset(&reference(JOINED).await);
    let pool = Pool::start(PoolOptions {
        nodes: 4,
        max_tasks: 4,
        ..Default::default()
    })
    .await;
    // The holding query's scans wait a minute once they open.
    for node in &pool.nodes {
        node.opener.delay_ms.store(60_000, Ordering::SeqCst);
    }
    let held = pool.nodes[0]
        .service
        .submit(request(GROUPED, ExecutionMode::Streaming))
        .await
        .unwrap();
    let holding = held
        .execution
        .topology
        .as_ref()
        .map(|topology| topology.chosen.task_slots)
        .unwrap();
    let free = 16 - holding;
    // The probing owner sees the holding pipeline's slots taken, and its
    // scans are open.
    wait_until_seen_free(&pool, 1, free).await;
    tokio::time::timeout(Duration::from_secs(10), async {
        while pool.nodes.iter().all(|node| node.opener.opens() == 0) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the holding query opened no scan");
    for node in &pool.nodes {
        node.opener.delay_ms.store(0, Ordering::SeqCst);
    }

    let started = Instant::now();
    let (info, rows) = tokio::time::timeout(
        Duration::from_secs(30),
        run(&pool.nodes[1], JOINED, ExecutionMode::Streaming),
    )
    .await
    .expect("the query waited for the holding query's slots")
    .unwrap();
    assert_eq!(common::row_multiset(&rows), expected);
    let topology = info.execution.topology.as_ref().unwrap();
    assert_eq!(topology.free_slots, free, "{topology:?}");
    assert!(!topology.initial.fits_free_slots, "{topology:?}");
    assert!(topology.initial.infeasible.is_none(), "{topology:?}");
    let chosen = &topology.chosen;
    assert!(
        chosen.tasks_per_stage < 4 && chosen.fits_free_slots,
        "{topology:?}"
    );
    assert!(
        topology.reason.contains(&format!(
            "the {free} free task slots of the ready members hold its {} tasks, not the {}",
            chosen.task_slots, topology.initial.task_slots
        )),
        "{}",
        topology.reason
    );
    assert_eq!(topology.revalidated, Some(true), "{topology:?}");
    assert_eq!(slots(&info), chosen.task_slots);
    assert!(started.elapsed() < Duration::from_secs(30));

    pool.nodes[0].service.cancel(&held.query_id).unwrap();
    pool.wait_until_idle_within(Duration::from_secs(70)).await;
}

/// A join whose results are not read: its execution pauses with its
/// results buffer full, holding its owner's running slot until it is
/// cancelled.
const HOLDING: &str = "SELECT a.id, b.id FROM t a JOIN t b ON a.k = b.k";

/// Four members of four task slots, and one running query per owner, so
/// that a query waits for node admission while another runs. Joins build
/// as routed: a query that runs other hash join builds keeps its plan once
/// admitted.
async fn one_running_query_per_owner() -> Pool {
    Pool::start(PoolOptions {
        nodes: 4,
        max_tasks: 4,
        max_running_queries: 1,
        build_candidates: Some(1),
        ..Default::default()
    })
    .await
}

/// Hold node 0's running slot with a single query whose results are not
/// read.
async fn hold_the_running_slot(pool: &Pool) -> QueryInfo {
    let service = &pool.nodes[0].service;
    let info = service
        .submit(request(HOLDING, ExecutionMode::Single))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        while service.status(&info.query_id).unwrap().state != QueryState::Running {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the holding query never ran");
    info
}

/// Hold slots of every member with a streaming query that node 1 owns,
/// whose scans wait a minute once they open, and return it and the free
/// slots it leaves, once node 0 sees them.
async fn hold_member_slots(pool: &Pool) -> (QueryInfo, usize) {
    for node in &pool.nodes {
        node.opener.delay_ms.store(60_000, Ordering::SeqCst);
    }
    let held = pool.nodes[1]
        .service
        .submit(request(GROUPED, ExecutionMode::Streaming))
        .await
        .unwrap();
    let holding = held
        .execution
        .topology
        .as_ref()
        .map(|topology| topology.chosen.task_slots)
        .unwrap();
    let free = 16 - holding;
    wait_until_seen_free(pool, 0, free).await;
    // Node 0 also opened the single query's scan.
    tokio::time::timeout(Duration::from_secs(10), async {
        while pool.nodes[1..].iter().all(|node| node.opener.opens() == 0) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the holding query opened no scan");
    for node in &pool.nodes {
        node.opener.delay_ms.store(0, Ordering::SeqCst);
    }
    (held, free)
}

/// A query that waited for node admission while the members' slots freed
/// runs with the topology they hold once it is admitted: routed while they
/// were busy, it was planned with fewer tasks per stage; admitted when they
/// are free, it is planned again with a task per member in each stage.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_admitted_query_runs_with_the_slots_freed_while_it_waited() {
    let expected = common::row_multiset(&reference(JOINED).await);
    let pool = one_running_query_per_owner().await;
    let holder = hold_the_running_slot(&pool).await;
    let (held, free) = hold_member_slots(&pool).await;

    let waiting = pool.nodes[0]
        .service
        .submit(request(JOINED, ExecutionMode::Streaming))
        .await
        .unwrap();
    assert_eq!(waiting.state, QueryState::Queued);
    wait_until_waiting_for_admission(&pool, 0).await;
    let topology = waiting.execution.topology.as_ref().unwrap();
    let planned = topology.chosen.tasks_per_stage;
    assert!(
        topology.free_slots == free
            && !topology.initial.fits_free_slots
            && planned < 4
            && topology.chosen.fits_free_slots,
        "{topology:?}"
    );
    assert_eq!(
        waiting
            .execution
            .distribution
            .as_ref()
            .unwrap()
            .max_tasks_per_stage,
        Some(planned)
    );
    // The members' slots free while it waits for node 0's running slot.
    pool.nodes[1].service.cancel(&held.query_id).unwrap();
    wait_until_seen_free(&pool, 0, 16).await;
    pool.nodes[0].service.cancel(&holder.query_id).unwrap();

    let (done, rows) = pool.nodes[0]
        .service
        .collect(&waiting.query_id, 1_000_000, 1 << 30)
        .await
        .unwrap();
    assert_eq!(done.state, QueryState::Succeeded);
    assert_eq!(common::row_multiset(&rows), expected);
    let topology = done.execution.topology.as_ref().unwrap();
    // The decision made when it was submitted stays.
    assert_eq!(topology.chosen.tasks_per_stage, planned);
    let admitted = topology.admitted.as_ref().expect("checked once admitted");
    assert_eq!(
        (admitted.members, admitted.task_slots, admitted.free_slots),
        (4, 16, 16),
        "{admitted:?}"
    );
    assert_eq!(admitted.tasks_per_stage, 4, "{admitted:?}");
    assert_eq!(admitted.replanned, Some(true), "{admitted:?}");
    assert!(
        admitted.reason.starts_with(
            "with 16 of the 16 task slots free once admitted: up to 4 tasks per stage (one per \
             ready member), as routed"
        ) && admitted
            .reason
            .ends_with(&format!("; it was planned with up to {planned}")),
        "{}",
        admitted.reason
    );
    // It ran the plan made again.
    let distribution = done.execution.distribution.as_ref().unwrap();
    assert_eq!(distribution.max_tasks_per_stage, None);
    assert_eq!(distribution.stages, topology.initial.stages);
    assert_eq!(slots(&done), topology.initial.task_slots);
    pool.wait_until_idle_within(Duration::from_secs(70)).await;
}

/// A query routed on an idle pool that waits for node admission while
/// another query takes the members' slots runs in the slots left free once
/// it is admitted, with fewer tasks per stage, instead of waiting for the
/// other query's slots.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_admitted_query_runs_in_the_slots_left_free_while_it_waited() {
    let expected = common::row_multiset(&reference(JOINED).await);
    let pool = one_running_query_per_owner().await;
    let holder = hold_the_running_slot(&pool).await;
    wait_until_seen_free(&pool, 0, 16).await;
    let waiting = pool.nodes[0]
        .service
        .submit(request(JOINED, ExecutionMode::Streaming))
        .await
        .unwrap();
    assert_eq!(waiting.state, QueryState::Queued);
    wait_until_waiting_for_admission(&pool, 0).await;
    let topology = waiting.execution.topology.as_ref().unwrap();
    assert_eq!(topology.chosen, topology.initial, "{topology:?}");
    assert!(topology.initial.fits_free_slots, "{topology:?}");

    // Another owner's query takes the members' slots while it waits.
    let (held, free) = hold_member_slots(&pool).await;
    assert!(
        free < topology.initial.task_slots,
        "{free} free slots hold its {} tasks",
        topology.initial.task_slots
    );
    pool.nodes[0].service.cancel(&holder.query_id).unwrap();

    let collected = tokio::time::timeout(
        Duration::from_secs(30),
        pool.nodes[0]
            .service
            .collect(&waiting.query_id, 1_000_000, 1 << 30),
    )
    .await;
    let Ok(collected) = collected else {
        panic!(
            "the query waited for the holding query's slots: {:?}",
            pool.nodes[0]
                .service
                .status(&waiting.query_id)
                .map(|info| info.execution)
        );
    };
    let (done, rows) = collected.unwrap();
    assert_eq!(done.state, QueryState::Succeeded);
    assert_eq!(common::row_multiset(&rows), expected);
    let topology = done.execution.topology.as_ref().unwrap();
    let admitted = topology.admitted.as_ref().expect("checked once admitted");
    assert_eq!(admitted.free_slots, free, "{admitted:?}");
    assert!(admitted.tasks_per_stage < 4, "{admitted:?}");
    assert_eq!(admitted.replanned, Some(true), "{admitted:?}");
    assert!(
        admitted.reason.contains(&format!(
            "the {free} free task slots of the ready members hold its"
        )),
        "{}",
        admitted.reason
    );
    let distribution = done.execution.distribution.as_ref().unwrap();
    assert_eq!(
        distribution.max_tasks_per_stage,
        Some(admitted.tasks_per_stage)
    );
    assert!(slots(&done) <= free, "{distribution:?}");
    // The holding query still runs.
    assert_eq!(
        pool.nodes[1].service.status(&held.query_id).unwrap().state,
        QueryState::Running
    );
    pool.nodes[1].service.cancel(&held.query_id).unwrap();
    pool.wait_until_idle_within(Duration::from_secs(70)).await;
}

/// EXPLAIN ANALYZE of a query that waited for node admission prints the
/// check once admitted, also when the query keeps its plan.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_analyzed_query_that_waited_prints_the_check_once_admitted() {
    let pool = one_running_query_per_owner().await;
    let holder = hold_the_running_slot(&pool).await;
    wait_until_seen_free(&pool, 0, 16).await;
    let sql = format!("EXPLAIN ANALYZE {JOINED}");
    let waiting = pool.nodes[0]
        .service
        .submit(request(&sql, ExecutionMode::Streaming))
        .await
        .unwrap();
    assert_eq!(waiting.state, QueryState::Queued);
    wait_until_waiting_for_admission(&pool, 0).await;
    pool.nodes[0].service.cancel(&holder.query_id).unwrap();

    let (done, batches) = pool.nodes[0]
        .service
        .collect(&waiting.query_id, 1_000_000, 1 << 30)
        .await
        .unwrap();
    assert_eq!(done.state, QueryState::Succeeded);
    let topology = done.execution.topology.as_ref().unwrap();
    let admitted = topology.admitted.as_ref().expect("checked once admitted");
    assert_eq!(admitted.replanned, None, "{admitted:?}");
    assert_eq!(
        admitted.tasks_per_stage, topology.chosen.tasks_per_stage,
        "{admitted:?}"
    );
    let analyzed = explain_rows(&batches)
        .into_iter()
        .map(|(_, plan)| plan)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        analyzed.contains(&format!(
            "topology once admitted, after waiting {} ms: as planned, with 16 of the 16 task \
             slots free once admitted",
            admitted.waited_ms
        )),
        "{analyzed}"
    );
    pool.wait_until_idle_within(Duration::from_secs(70)).await;
}
