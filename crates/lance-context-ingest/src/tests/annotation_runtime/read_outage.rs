use super::*;
use std::sync::atomic::Ordering;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn idle_owner_resumes_after_wal_read_deadlines() -> Result<()> {
    let root = tempfile::tempdir()?;
    let mut cluster =
        network::Cluster::open_signed(root.path(), annotation_publication::one_shard()).await?;
    let storage = Storage::resolve(
        root.path().join("turns.lance").to_str().unwrap().into(),
        Default::default(),
        Arc::default(),
    )
    .await?;
    let limits = Limits {
        retained_bytes: 256 << 10,
        retained_entries: 128,
        value_bytes: 4096,
        readers: 16,
    };
    annotation_publication::seed_contract(
        &cluster,
        &storage,
        Service::contract(&binding(), &limits)?,
    )
    .await?;

    let proxy = lost_prepare::proxy::Proxy::open_idle_reads(&cluster, root.path()).await?;
    let direct = std::mem::replace(&mut cluster.client, proxy.client.clone());
    let (service, runtime) = owner(&cluster, &storage, &limits).await?;
    let original = annotation_publication::state(&cluster).await?;
    let lane = producer(&service, 1).await?;
    let update = request(
        &service,
        &lane,
        1,
        wire(&limits, &["T"], 1, Some("reviewed"), 0, None)?,
    )
    .await?;

    proxy.disconnect_controls.store(true, Ordering::SeqCst);
    let (stop, mut task) = run_owner(runtime);
    let submit = service.submit(&update, Duration::from_secs(10));
    tokio::pin!(submit);
    tokio::select! {
        result = &mut task => bail!("idle owner exited during a read outage: {result:?}"),
        result = &mut submit => bail!("mutation finished while the source was unreadable: {result:?}"),
        result = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let phases = service.phase_observation();
                if ["state", "annotation_observe"].into_iter()
                    .all(|name| phases.iter().any(|phase| phase.phase == name && phase.failed > 0))
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }) => result?,
    }
    proxy.disconnect_controls.store(false, Ordering::SeqCst);
    let accepted = submit.await?;
    assert_eq!(accepted.result, MutationResult::Applied);
    drained(&cluster, &service, accepted.index).await?;
    let final_state = annotation_publication::state(&cluster).await?;
    assert_eq!(original.authority, final_state.authority);
    let current = service.get("T", Duration::from_secs(5)).await?.unwrap();
    assert_eq!(current.status.as_deref(), Some("reviewed"));
    stop.send(()).unwrap();
    task.await??;
    cluster.client = direct;
    drop(proxy);
    cluster.shutdown().await
}
