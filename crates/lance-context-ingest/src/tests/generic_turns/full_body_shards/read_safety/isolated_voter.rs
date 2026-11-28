use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn full_body_reads_staging_and_lance_with_a_lagging_voter() -> Result<()> {
    tokio::time::timeout(Duration::from_secs(60), exercise()).await?
}

async fn exercise() -> Result<()> {
    let root = tempfile::tempdir()?;
    let layout = annotation_publication::one_shard();
    let input = body("session", "committed-with-isolated-voter", 73)?;
    let spec = TurnIngestionSpec::new(
        input.schema(),
        vec!["session_id".into(), "id".into()],
        "session_id",
    )?;
    let shard = Shard::for_session(&layout, &binding(), "session")?;
    let group = layout.group_for_bucket(shard.bucket)?;
    let mut c = network::Cluster::open_signed(root.path(), layout.clone()).await?;
    let storage = fixture::storage(root.path(), "bodies.lance").await?;
    crate::bootstrap::provision_body_shard(
        c.client.clone(),
        layout.clone(),
        binding(),
        storage.clone(),
        Identity {
            owner: Uuid::new_v4(),
            acquisition: Uuid::new_v4(),
            manifest: Uuid::new_v4(),
        },
        &fixture::limits(),
        shard,
        &spec,
    )
    .await?;
    let physical = Physical {
        binding: binding(),
        shard,
        storage,
    };
    let uploads = MergeMemoryBudget::new(32 << 20);
    let (service, mut runtime) = physical.owner(&c, &layout, &spec, uploads.clone()).await?;
    let owner = Owner::new(&runtime, keys()?, Default::default())?;
    let server = Server::start(owner.router()).await?;
    let forwarder = Forwarder::new(
        vec![(service.ingress().clone(), server.base.to_string())],
        keys()?,
        Default::default(),
        "test-only-token-012345678901234567890".into(),
    )?;
    let ingress = Server::start(forwarder.router()).await?;
    let journal = root.path().join("producer-journal");
    let writer = physical
        .client(&journal, ingress.base.clone(), &layout, &spec, 1)
        .await?;
    let lagging = c.isolate_source_follower(group).await?;
    let ack = writer.commit(0, physical.wire(&spec, &input)?).await?;
    let fetch = || Request::Fetch {
        group,
        index: ack.index,
    };
    let stale = c.client.request(lagging.id, fetch()).await?;
    assert!(
        matches!(stale.reply, Reply::Redirect { .. }),
        "{:?}",
        stale.reply
    );

    let apply_through = runtime.http_binding().2.max(ack.index);
    while service.observation().await.0.applied < apply_through {
        runtime.apply_once_for_test().await?;
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let applied = writer.wait_applied(0, &ack).await?;
    assert_eq!(applied.completion.index, ack.index);
    assert_eq!(applied.completion.result, MutationResult::Applied);
    assert_eq!(writer.selected_full_body().await?.rows, Some(0));
    http_check(&ingress.base, &spec, &input).await?;

    publish_and_retire(
        &c,
        &physical,
        &service,
        &mut runtime,
        ack.index,
        Some(lagging.id),
    )
    .await?;
    assert_eq!(writer.selected_full_body().await?.rows, Some(1));
    http_check(&ingress.base, &spec, &input).await?;
    let stale = c.client.request(lagging.id, fetch()).await?;
    assert!(
        matches!(stale.reply, Reply::Redirect { .. }),
        "{:?}",
        stale.reply
    );

    writer.shutdown().await?;
    forwarder.shutdown().await;
    ingress.shutdown().await?;
    owner.shutdown().await;
    server.shutdown().await?;
    drop((runtime, service));
    let isolated_id = lagging.id;
    lagging.shutdown().await?;
    c.shutdown().await?;

    let c = network::Cluster::open_signed(root.path(), layout.clone()).await?;
    let physical = Physical {
        storage: fixture::storage(root.path(), "bodies.lance").await?,
        ..physical
    };
    let (service, runtime) = physical.owner(&c, &layout, &spec, uploads).await?;
    let (stop, worker) = run_owner(runtime);
    check(&service, &spec, &input).await?;
    assert!(service.selected_full_body(DEADLINE).await?.through >= ack.index);
    // The restarted follower must eventually confirm retirement locally
    // instead of still reporting an unprocessed index.
    loop {
        if matches!(
            c.client.request(isolated_id, fetch()).await?.reply,
            Reply::Record(None)
        ) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    stop.send(()).unwrap();
    worker.await??;
    c.shutdown().await
}
