//! Real HTTP/gRPC nodes with a controllable registration adapter. The server
//! integration tests additionally exercise the real etcd lease/CAS adapter.
use super::*;
use std::collections::BTreeMap;
use std::sync::Mutex;

use lance_context_query::error::QueryError;
use lance_context_query::pool_registration::{
    MembershipSnapshot, WorkerRegistration, WorkerRegistry,
};

#[derive(Debug, Default)]
struct Registry {
    state: Mutex<(u64, BTreeMap<String, WorkerRegistration>)>,
    unavailable: AtomicBool,
    stalled: AtomicBool,
    release_delay_ms: AtomicU64,
}

#[async_trait]
impl WorkerRegistry for Registry {
    async fn refresh(
        &self,
        local: &WorkerRegistration,
    ) -> std::result::Result<MembershipSnapshot, QueryError> {
        if self.stalled.load(Ordering::SeqCst) {
            std::future::pending::<()>().await;
        }
        if self.unavailable.load(Ordering::SeqCst) {
            return Err(QueryError::new(
                ErrorCode::PoolUnavailable,
                "injected registration outage",
            ));
        }
        let mut state = self.state.lock().unwrap();
        match state.1.get(&local.member.node_id) {
            Some(existing) if existing != local => {
                return Err(QueryError::new(
                    ErrorCode::PoolUnavailable,
                    "duplicate node name",
                ))
            }
            Some(_) => {}
            None => {
                state.0 += 1;
                state.1.insert(local.member.node_id.clone(), local.clone());
            }
        }
        Ok(MembershipSnapshot {
            revision: state.0,
            members: state.1.values().cloned().collect(),
            valid_until: Instant::now() + Duration::from_secs(3),
        })
    }

    async fn unregister(&self, local: &WorkerRegistration) -> std::result::Result<(), QueryError> {
        tokio::time::sleep(Duration::from_millis(
            self.release_delay_ms.load(Ordering::SeqCst),
        ))
        .await;
        let mut state = self.state.lock().unwrap();
        if state.1.get(&local.member.node_id) == Some(local) {
            state.1.remove(&local.member.node_id);
            state.0 += 1;
        }
        Ok(())
    }
}

async fn join(pool: &mut Pool, index: usize) {
    let http = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let member = PoolMember::parse(&format!(
        "node-{index}=http://{},http://{}",
        http.local_addr().unwrap(),
        worker.local_addr().unwrap()
    ))
    .unwrap();
    if index == pool.members.len() {
        pool.members.push(member);
    } else {
        pool.members[index] = member;
    }
    pool.nodes.push(
        start_node(
            &pool.fixture,
            &pool.members,
            index,
            http,
            worker,
            &pool.options,
        )
        .await,
    );
    pool.wait_until_ready(pool.nodes.len()).await;
}

async fn until(mut condition: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while !condition() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("registration state did not converge");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn registered_nodes_join_drain_and_restart_without_reconfiguring_their_peers() {
    let registry = Arc::new(Registry::default());
    let intermediate = tempfile::tempdir().unwrap();
    let mut pool = Pool::start(PoolOptions {
        registry: Some(registry.clone()),
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let sql = "SELECT id, k, v FROM t ORDER BY id";
    let expected = reference(sql).await;
    join(&mut pool, 2).await;
    for node in &pool.nodes {
        assert_eq!(node.service.pool().unwrap().config().members.len(), 1);
        for mode in [ExecutionMode::Streaming, ExecutionMode::Scales] {
            let (info, rows) = run(node, sql, mode).await.unwrap();
            assert!(info.stats.remote_execution_tasks > 0);
            assert_eq!(common::row_multiset(&rows), common::row_multiset(&expected));
        }
    }
    // Keep an old owner handle to check explicit process loss after restart.
    let old = pool
        .node("node-1")
        .service
        .submit(request("SELECT 1", ExecutionMode::Single))
        .await
        .unwrap();
    pool.node("node-1")
        .service
        .collect(&old.query_id, 10, 1024)
        .await
        .unwrap();
    let before = registry.state.lock().unwrap().1["node-1"].instance_id;

    // Drain while a real streaming graph is still opening its scans. Its
    // membership record and transport remain available until it stops.
    pool.node("node-1")
        .opener
        .delay_ms
        .store(300, Ordering::SeqCst);
    let active = pool
        .node("node-0")
        .service
        .submit(request(sql, ExecutionMode::Streaming))
        .await
        .unwrap();
    until(|| pool.node("node-1").service.running_tasks() > 0).await;
    pool.node("node-1").service.begin_drain();
    pool.wait_until_ready(2).await;
    assert!(registry.state.lock().unwrap().1.contains_key("node-1"));
    let (_, rows) = pool
        .node("node-0")
        .service
        .collect(&active.query_id, 1_000_000, 1 << 30)
        .await
        .unwrap();
    assert_eq!(common::row_multiset(&rows), common::row_multiset(&expected));
    pool.wait_until_idle().await;
    let index = pool
        .nodes
        .iter()
        .position(|node| node.id == "node-1")
        .unwrap();
    let retired = pool.nodes.remove(index);
    registry.release_delay_ms.store(100, Ordering::SeqCst);
    retired.service.drain(Duration::ZERO).await;
    assert!(!registry.state.lock().unwrap().1.contains_key("node-1"));
    registry.release_delay_ms.store(0, Ordering::SeqCst);
    drop(retired);
    until(|| {
        pool.nodes
            .iter()
            .all(|node| node.service.pool().unwrap().size() == 2)
    })
    .await;
    join(&mut pool, 1).await;
    assert_ne!(
        registry.state.lock().unwrap().1["node-1"].instance_id,
        before
    );
    let lost = pool
        .client
        .get(format!(
            "{}/api/v1/queries/{}",
            pool.node("node-0").base,
            old.query_id
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(lost.status(), StatusCode::GONE);
    assert_eq!(
        lost.json::<Value>().await.unwrap()["error"]["code"],
        "owner_lost"
    );
    for mode in [ExecutionMode::Streaming, ExecutionMode::Scales] {
        let (_, rows) = run(pool.node("node-1"), sql, mode).await.unwrap();
        assert_eq!(common::row_multiset(&rows), common::row_multiset(&expected));
    }
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn registry_outage_and_hung_refresh_stop_new_work_but_preserve_open_results() {
    let registry = Arc::new(Registry::default());
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        registry: Some(registry.clone()),
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let sql = "SELECT id, k, v FROM t ORDER BY id";
    let expected = reference(sql).await;
    for stalled in [false, true] {
        let active = pool.nodes[0]
            .service
            .submit(request(sql, ExecutionMode::Streaming))
            .await
            .unwrap();
        until(|| {
            pool.nodes
                .iter()
                .any(|node| node.service.running_tasks() > 0)
        })
        .await;
        if stalled {
            registry.stalled.store(true, Ordering::SeqCst);
        } else {
            registry.unavailable.store(true, Ordering::SeqCst);
        }
        until(|| {
            pool.nodes
                .iter()
                .all(|node| node.service.state() == NodeState::Unavailable)
        })
        .await;
        for node in &pool.nodes {
            let ready = pool
                .client
                .get(format!("{}/api/v1/sql/ready", node.base))
                .send()
                .await
                .unwrap();
            assert_eq!(ready.status(), StatusCode::SERVICE_UNAVAILABLE);
            let error = node
                .service
                .submit(request("SELECT 1", ExecutionMode::Single))
                .await
                .unwrap_err();
            assert_eq!(error.code, ErrorCode::PoolUnavailable);
        }
        let (_, rows) = pool.nodes[0]
            .service
            .collect(&active.query_id, 1_000_000, 1 << 30)
            .await
            .unwrap();
        assert_eq!(common::row_multiset(&rows), common::row_multiset(&expected));
        registry.unavailable.store(false, Ordering::SeqCst);
        registry.stalled.store(false, Ordering::SeqCst);
        pool.wait_until_ready(2).await;
        for mode in [ExecutionMode::Streaming, ExecutionMode::Scales] {
            let (_, rows) = run(&pool.nodes[1], sql, mode).await.unwrap();
            assert_eq!(common::row_multiset(&rows), common::row_multiset(&expected));
        }
    }
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// A staged task placed while no member is ready, as after the membership
/// changed until a probe shows the members observed the change, waits for
/// a member instead of failing the query.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn staged_tasks_wait_for_a_ready_member_across_a_membership_change() {
    let registry = Arc::new(Registry::default());
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        registry: Some(registry.clone()),
        scales: Some(scales_config(intermediate.path())),
        // While the silent member below is registered, each probe round
        // lasts the probe timeout (1 s), and its results apply only at its
        // end. A heartbeat lives the probe interval plus that timeout from
        // when its member answered: with the harness's 100 ms interval,
        // rounds follow each other at once, and members would be ready for
        // only ~100 ms of each second, which a waiting placement woken a
        // little late could miss every time. With an interval longer than
        // a round, each round's results apply about when the previous
        // ones expire, so members that observed the change stay ready from
        // one round to the next.
        probe_interval: Some(Duration::from_secs(2)),
        ..Default::default()
    })
    .await;
    let sql = "SELECT k, count(*), sum(v) FROM t GROUP BY k ORDER BY k";
    let expected = reference(sql).await;
    // The first stage's scans take a while, so the membership changes
    // while they run.
    for node in &pool.nodes {
        node.opener.delay_ms.store(300, Ordering::SeqCst);
    }
    let submitted = pool.nodes[0]
        .service
        .submit(request(sql, ExecutionMode::Scales))
        .await
        .unwrap();
    until(|| {
        pool.nodes
            .iter()
            .any(|node| node.service.running_tasks() > 0)
    })
    .await;

    // A member registers whose worker accepts connections but never
    // answers. The change discards every member's readiness, and each probe
    // round now lasts the probe timeout, so the later stages' tasks find no
    // member ready.
    let silent = [
        std::net::TcpListener::bind("127.0.0.1:0").unwrap(),
        std::net::TcpListener::bind("127.0.0.1:0").unwrap(),
    ];
    let joining = WorkerRegistration {
        member: PoolMember::parse(&format!(
            "node-2=http://{},http://{}",
            silent[0].local_addr().unwrap(),
            silent[1].local_addr().unwrap()
        ))
        .unwrap(),
        instance_id: uuid::Uuid::new_v4(),
        version: PROTOCOL_VERSION.to_string(),
    };
    {
        let mut state = registry.state.lock().unwrap();
        state.0 += 1;
        state.1.insert("node-2".to_string(), joining);
    }
    until(|| pool.nodes[0].service.pool().unwrap().size() == 3).await;
    for node in &pool.nodes {
        node.opener.delay_ms.store(0, Ordering::SeqCst);
    }

    let (done, rows) = pool.nodes[0]
        .service
        .collect(&submitted.query_id, 1_000_000, 1 << 30)
        .await
        .unwrap();
    assert_eq!(done.state, QueryState::Succeeded, "{:?}", done.error);
    assert_eq!(done.execution.mode, Backend::Scales);
    assert_eq!(common::row_multiset(&rows), common::row_multiset(&expected));
    assert!(done.stats.placement_waits > 0, "{:?}", done.stats);
    assert!(
        done.stats.execution_tasks
            >= done.execution.distribution.as_ref().unwrap().stages.len() as u64,
        "{:?}",
        done.stats
    );

    // The member leaves again, and the pool settles.
    {
        let mut state = registry.state.lock().unwrap();
        state.0 += 1;
        state.1.remove("node-2");
    }
    until(|| {
        pool.nodes
            .iter()
            .all(|node| node.service.pool().unwrap().size() == 2)
    })
    .await;
    pool.wait_until_ready(2).await;
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}
