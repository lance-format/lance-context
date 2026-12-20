use super::*;
use crate::pool_registration::WorkerRegistry;

#[derive(Debug)]
struct UnusedRegistry;

#[async_trait]
impl WorkerRegistry for UnusedRegistry {
    async fn refresh(&self, _: &WorkerRegistration) -> Result<MembershipSnapshot, QueryError> {
        unreachable!("these tests apply controlled registry snapshots")
    }

    async fn unregister(&self, _: &WorkerRegistration) -> Result<(), QueryError> {
        Ok(())
    }
}

fn record(id: &str, port: u16) -> WorkerRegistration {
    WorkerRegistration {
        member: PoolMember::parse(&format!(
            "{id}=http://127.0.0.1:{port},http://127.0.0.1:{}",
            port + 1
        ))
        .unwrap(),
        instance_id: Uuid::new_v4(),
        version: PROTOCOL_VERSION.into(),
    }
}

fn pool(local: &WorkerRegistration) -> Arc<NodePool> {
    let mut config = PoolConfig::new(vec![local.member.clone()]);
    let mut registration = RegistrationConfig::new(Arc::new(UnusedRegistry));
    registration.max_members = 3;
    config.registration = Some(registration);
    NodePool::new(&local.member.node_id, PROTOCOL_VERSION, config).unwrap()
}

fn snapshot(revision: u64, records: Vec<WorkerRegistration>) -> MembershipSnapshot {
    MembershipSnapshot {
        revision,
        members: records,
        valid_until: Instant::now() + Duration::from_secs(30),
    }
}

#[test]
fn registered_membership_rejects_stale_incomplete_and_duplicate_snapshots_atomically() {
    let a = record("a", 1000);
    let b = record("b", 2000);
    let pool = pool(&a);
    assert!(!pool.registration_ready());
    assert!(pool.ready_workers().is_empty());
    pool.apply_registration(&a, snapshot(10, vec![a.clone(), b.clone()]), Instant::now())
        .unwrap();
    assert!(pool.registration_ready());
    assert_eq!(pool.size(), 2);
    // Same revision refreshes freshness only with the same records.
    pool.apply_registration(&a, snapshot(10, vec![b.clone(), a.clone()]), Instant::now())
        .unwrap();
    let mut alias = record("c", 3000);
    alias.member.worker_url = b.member.worker_url.clone();
    let mut same_process = record("c", 3000);
    same_process.instance_id = b.instance_id;
    let mut invalid = record("c", 3000);
    invalid.instance_id = Uuid::nil();
    let mut credentials = record("c", 3000);
    credentials
        .member
        .http_url
        .set_username("credential")
        .unwrap();
    for bad in [
        snapshot(9, vec![a.clone(), b.clone()]),
        snapshot(10, vec![a.clone()]),
        snapshot(11, vec![]),
        snapshot(11, vec![b.clone()]),
        snapshot(11, vec![a.clone(), a.clone()]),
        snapshot(11, vec![a.clone(), b.clone(), alias]),
        snapshot(11, vec![a.clone(), b.clone(), same_process]),
        snapshot(11, vec![a.clone(), invalid]),
        snapshot(11, vec![a.clone(), credentials]),
        snapshot(
            11,
            vec![a.clone(), b.clone(), record("c", 3000), record("d", 4000)],
        ),
        MembershipSnapshot {
            valid_until: Instant::now(),
            ..snapshot(11, vec![a.clone()])
        },
    ] {
        assert!(pool.apply_registration(&a, bad, Instant::now()).is_err());
        assert_eq!(pool.registration_status().unwrap().revision, Some(10));
        assert_eq!(
            pool.members().collect::<Vec<_>>(),
            vec![a.member.clone(), b.member.clone()]
        );
    }
    pool.apply_registration(&a, snapshot(11, vec![a.clone()]), Instant::now())
        .unwrap();
    assert!(pool.member("b").is_none());
    assert_eq!(pool.self_member(), &a.member);
}

#[tokio::test]
async fn membership_churn_reclaims_cached_channels_and_keeps_task_snapshots() {
    let a = record("a", 1000);
    let b = record("b", 2000);
    let pool = pool(&a);
    pool.apply_registration(&a, snapshot(1, vec![a.clone(), b.clone()]), Instant::now())
        .unwrap();
    let old = pool.channels().snapshot();
    let old_url = pin_worker_url(b.member.worker_url.clone(), b.instance_id);
    let _active = old.channel(&old_url).unwrap();
    let _active_control = old.control_channel(&old_url).unwrap();
    for revision in 2..200 {
        let next = record("b", 2000 + revision as u16 * 2);
        pool.apply_registration(
            &a,
            snapshot(revision, vec![a.clone(), next.clone()]),
            Instant::now(),
        )
        .unwrap();
        let current = pin_worker_url(next.member.worker_url.clone(), next.instance_id);
        pool.channels().channel(&current).unwrap();
        pool.channels().control_channel(&current).unwrap();
        // A live task's original route remains authorized. New queries must
        // use the current membership, and arbitrary addresses stay refused.
        old.channel(&old_url).unwrap();
        old.control_channel(&old_url).unwrap();
        assert!(pool.channels().channel(&old_url).is_err());
        assert!(pool.channels().control_channel(&old_url).is_err());
        assert!(pool.channels.inner.channels.lock().unwrap().len() <= 3);
        assert!(pool.channels.inner.control_channels.lock().unwrap().len() <= 3);
        assert_eq!(pool.size(), 2);
    }
    assert!(old
        .channel(&Url::parse("http://127.0.0.1:9").unwrap())
        .is_err());
    assert!(old
        .control_channel(&Url::parse("http://127.0.0.1:9").unwrap())
        .is_err());
}

#[tokio::test]
async fn registration_expiry_is_enforced_without_a_running_refresh_or_probe_loop() {
    let a = record("a", 1000);
    let pool = pool(&a);
    let until = Instant::now() + Duration::from_millis(100);
    pool.apply_registration(
        &a,
        MembershipSnapshot {
            valid_until: until,
            ..snapshot(1, vec![a.clone()])
        },
        Instant::now(),
    )
    .unwrap();
    pool.probes.write().unwrap().insert(
        "a".into(),
        Probe {
            state: MemberState::Ready,
            observed_at: Some(Instant::now()),
            heartbeat: Some(WorkerHeartbeat {
                instance_id: a.instance_id,
                task_slots: 4,
                available_slots: 4,
                cpus: None,
            }),
            ..Default::default()
        },
    );
    assert_eq!(pool.ready_workers().len(), 1);
    pool.channels.registration().unwrap().unavailable().await;
    assert!(Instant::now() >= until);
    assert!(pool.ready_workers().is_empty());
    assert_eq!(pool.status()[0].state, MemberState::Unreachable);
    // A delayed RPC may not measure a new freshness window from receipt.
    let started = Instant::now() - Duration::from_secs(8);
    assert!(pool
        .apply_registration(&a, snapshot(2, vec![a.clone()]), started)
        .is_err());
}

#[tokio::test]
async fn registered_process_protocol_and_membership_must_match_the_actual_worker() {
    use crate::catalog::StaticDirectory;
    use crate::engine::{EngineConfig, QueryEngine};
    use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};
    use crate::worker::{NodeWorker, WorkerConfig};
    use datafusion::execution::runtime_env::RuntimeEnv;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a = record("a", 1000);
    let mut b = record("b", 2000);
    b.member.worker_url =
        Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
    let engine = QueryEngine::new(
        EngineConfig::default(),
        Arc::new(StaticDirectory::new()),
        Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
        Arc::new(RuntimeEnv::default()),
    );
    let remote_pool = pool(&b);
    let worker = NodeWorker::new(
        &engine,
        Some(remote_pool.channels()),
        WorkerConfig::default(),
    )
    .unwrap();
    let mut actual = b.clone();
    actual.instance_id = worker.instance_id();
    remote_pool
        .apply_registration(
            &actual,
            snapshot(1, vec![a.clone(), actual.clone()]),
            Instant::now(),
        )
        .unwrap();
    let stop = CancellationToken::new();
    let serving = worker.clone();
    let shutdown = stop.clone();
    let task = tokio::spawn(async move {
        serving.serve(listener, shutdown.cancelled()).await.unwrap();
    });
    let pool = pool(&a);
    pool.apply_registration(&a, snapshot(1, vec![a.clone(), b.clone()]), Instant::now())
        .unwrap();
    pool.probe().await;
    assert_eq!(pool.status()[1].state, MemberState::Incompatible);
    b.instance_id = worker.instance_id();
    pool.apply_registration(&a, snapshot(2, vec![a.clone(), b.clone()]), Instant::now())
        .unwrap();
    pool.probe().await;
    assert_eq!(pool.status()[1].state, MemberState::Ready);
    let old = pool.ready_workers();

    // This owner learns about a joining worker before the existing worker.
    // The existing process must synchronize its outbound allowlist before
    // it can receive a new graph involving that worker.
    let c = record("c", 3000);
    pool.apply_registration(
        &a,
        snapshot(3, vec![a.clone(), b.clone(), c.clone()]),
        Instant::now(),
    )
    .unwrap();
    assert!(pool.ready_workers().is_empty());
    pool.probe().await;
    assert_eq!(pool.status()[1].state, MemberState::Synchronizing);
    assert!(pool.ready_workers().is_empty());
    remote_pool
        .apply_registration(
            &actual,
            snapshot(2, vec![c.clone(), b.clone(), a.clone()]),
            Instant::now(),
        )
        .unwrap();
    pool.probe().await;
    assert_eq!(pool.status()[1].state, MemberState::Ready);
    assert_eq!(pool.ready_workers(), old);

    // Global registry revisions also advance for unrelated catalog writes.
    // Identical members in another order keep the same fingerprint/readiness.
    let membership_id = pool.registration_status().unwrap().membership_id;
    pool.apply_registration(
        &a,
        snapshot(4, vec![c, b.clone(), a.clone()]),
        Instant::now(),
    )
    .unwrap();
    assert_eq!(
        pool.registration_status().unwrap().membership_id,
        membership_id
    );
    assert_eq!(pool.ready_workers(), old);

    // Capture a probe against the old complete membership, then change the
    // registered incarnation before its network response can arrive. That
    // response must not restore the retired process's readiness.
    let probing = pool.probe();
    tokio::pin!(probing);
    assert!(futures::poll!(&mut probing).is_pending());
    let mut replacement = b.clone();
    replacement.instance_id = Uuid::new_v4();
    pool.apply_registration(
        &a,
        snapshot(5, vec![a.clone(), replacement]),
        Instant::now(),
    )
    .unwrap();
    probing.await;
    assert!(pool.ready_workers().is_empty());
    assert_eq!(pool.status()[1].state, MemberState::Unknown);
    b.version = "another-protocol".into();
    pool.apply_registration(&a, snapshot(6, vec![a.clone(), b.clone()]), Instant::now())
        .unwrap();
    assert!(pool.ready_workers().is_empty());
    pool.probe().await;
    assert_eq!(pool.status()[1].state, MemberState::Incompatible);
    assert_eq!(old.len(), 1);
    stop.cancel();
    tokio::time::timeout(Duration::from_secs(3), task)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_membership_change_is_probed_at_once_and_wakes_waiting_placements() {
    use crate::catalog::StaticDirectory;
    use crate::engine::{EngineConfig, QueryEngine};
    use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};
    use crate::worker::{NodeWorker, WorkerConfig};
    use datafusion::execution::runtime_env::RuntimeEnv;

    // b runs a real worker; nothing listens for a (this node) or c.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a = record("a", 1000);
    let mut b = record("b", 2000);
    b.member.worker_url =
        Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
    let engine = QueryEngine::new(
        EngineConfig::default(),
        Arc::new(StaticDirectory::new()),
        Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
        Arc::new(RuntimeEnv::default()),
    );
    let remote_pool = pool(&b);
    let worker = NodeWorker::new(
        &engine,
        Some(remote_pool.channels()),
        WorkerConfig::default(),
    )
    .unwrap();
    b.instance_id = worker.instance_id();
    remote_pool
        .apply_registration(&b, snapshot(1, vec![a.clone(), b.clone()]), Instant::now())
        .unwrap();
    let stop = CancellationToken::new();
    let serving = worker.clone();
    let shutdown = stop.clone();
    let server = tokio::spawn(async move {
        serving.serve(listener, shutdown.cancelled()).await.unwrap();
    });

    // This node's probe loop runs on its own only once an hour.
    let mut config = PoolConfig::new(vec![a.member.clone()]);
    config.probe_interval = Duration::from_secs(3600);
    let mut registration = RegistrationConfig::new(Arc::new(UnusedRegistry));
    registration.max_members = 3;
    config.registration = Some(registration);
    let pool = NodePool::new("a", PROTOCOL_VERSION, config).unwrap();
    pool.apply_registration(&a, snapshot(1, vec![a.clone(), b.clone()]), Instant::now())
        .unwrap();
    let probing = tokio::spawn(pool.probe_forever());
    let ready = pool.wait_ready_workers(Duration::from_secs(10)).await;
    assert_eq!(ready.len(), 1, "{:?}", pool.status());

    // c joins. The change is probed at once, not an hour later, and b,
    // which has not observed it yet, is not ready until it has.
    let c = record("c", 3000);
    pool.apply_registration(
        &a,
        snapshot(2, vec![a.clone(), b.clone(), c.clone()]),
        Instant::now(),
    )
    .unwrap();
    assert!(pool.ready_workers().is_empty());
    tokio::time::timeout(Duration::from_secs(10), async {
        while pool.status()[1].state != MemberState::Synchronizing {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the membership change was not probed at once");
    assert!(pool.ready_workers().is_empty());

    // A placement waiting for a ready member gets b once b observed the
    // change and the loop's next, sooner probe saw that.
    let waiting = {
        let pool = Arc::clone(&pool);
        tokio::spawn(async move { pool.wait_ready_workers(Duration::from_secs(60)).await })
    };
    remote_pool
        .apply_registration(
            &b,
            snapshot(2, vec![a.clone(), b.clone(), c.clone()]),
            Instant::now(),
        )
        .unwrap();
    let ready_again = tokio::time::timeout(Duration::from_secs(10), waiting)
        .await
        .expect("the waiting placement was not woken")
        .unwrap();
    assert_eq!(ready_again, ready);
    assert_eq!(pool.status()[1].state, MemberState::Ready);

    // When no member becomes ready, the wait ends at its bound.
    pool.apply_registration(
        &a,
        snapshot(3, vec![a.clone(), b.clone(), record("c", 3500)]),
        Instant::now(),
    )
    .unwrap();
    let started = Instant::now();
    assert!(pool
        .wait_ready_workers(Duration::from_millis(300))
        .await
        .is_empty());
    assert!(started.elapsed() >= Duration::from_millis(300));

    probing.abort();
    stop.cancel();
    tokio::time::timeout(Duration::from_secs(3), server)
        .await
        .unwrap()
        .unwrap();
}
