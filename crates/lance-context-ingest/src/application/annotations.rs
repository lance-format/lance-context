//! Authenticated process roles for an already provisioned annotation generation.
use super::*;
use crate::{
    annotations::{self, runtime},
    http::annotations::{Forwarder, Owner},
};
use axum::serve::ListenerExt;
use tokio::{sync::oneshot, task::JoinSet};

#[cfg(test)]
mod cache_tests;

fn owner_session(options: &config::Annotations) -> Arc<lance::session::Session> {
    // Both destinations share this session. Cache weights remain separate from
    // live staging and upload/apply/publication workspace reservations.
    Arc::new(lance::session::Session::new(
        options
            .index_cache_bytes
            .unwrap_or(lance::dataset::DEFAULT_INDEX_CACHE_SIZE),
        128 << 20,
        Arc::default(),
    ))
}

fn configure_http_stream(stream: &mut tokio::net::TcpStream) {
    // Send small acknowledgments and point responses without waiting for more
    // application data. Client sockets already disable Nagle's algorithm.
    if let Err(error) = stream.set_nodelay(true) {
        eprintln!("annotation HTTP TCP_NODELAY could not be enabled: {error}");
    }
}

/// Explicit offline handoff; normal owner/ingress startup never calls this.
pub async fn provision(config: &Config) -> Result<()> {
    config.validate()?;
    let a = config
        .annotations
        .as_ref()
        .context("annotation configuration missing")?;
    let table = &config.tables[0];
    let storage = Storage::resolve(
        table.uri.clone(),
        table.storage_options.clone(),
        Arc::new(lance::session::Session::default()),
    )
    .await?;
    if let Some(spec) = a.turns.as_ref().filter(|_| a.body.is_none()) {
        return bootstrap::provision_body_shard(
            config.client()?,
            Arc::new(config.layout.clone()),
            table.binding.clone(),
            storage,
            table.bootstrap.clone(),
            &a.staging,
            a.shard.context("full body shard missing")?,
            spec,
        )
        .await
        .map(|_| ());
    }
    if let Some(body) = &a.body {
        let body = Storage::resolve(
            body.uri.clone(),
            body.storage_options.clone(),
            storage.session.clone(),
        )
        .await?;
        if let Some(shard) = a.shard {
            if let Some(spec) = &a.turns {
                bootstrap::annotations::mixed::provision_turn_shard(
                    config.client()?,
                    Arc::new(config.layout.clone()),
                    table.binding.clone(),
                    storage,
                    body,
                    table.bootstrap.clone(),
                    a.staging.clone(),
                    shard,
                    spec,
                )
                .await?;
                return Ok(());
            }
            bootstrap::annotations::mixed::provision_shard(
                config.client()?,
                Arc::new(config.layout.clone()),
                table.binding.clone(),
                storage,
                body,
                table.bootstrap.clone(),
                a.staging.clone(),
                shard,
            )
            .await?;
            return Ok(());
        }
        bootstrap::annotations::mixed::provision(
            config.client()?,
            Arc::new(config.layout.clone()),
            table.binding.clone(),
            storage,
            body,
            table.bootstrap.clone(),
            a.staging.clone(),
        )
        .await?;
        return Ok(());
    }
    if let Some(source) = &a.projection {
        bootstrap::annotations::projection::provision(
            config.client()?,
            Arc::new(config.layout.clone()),
            table.binding.clone(),
            storage,
            table.bootstrap.clone(),
            source,
            a.staging.clone(),
            config.materializer_memory_bytes,
        )
        .await?;
        return Ok(());
    }
    let source = a
        .source
        .clone()
        .context("annotation handoff requires a persisted source snapshot")?;
    bootstrap::annotations::provision(
        config.client()?,
        Arc::new(config.layout.clone()),
        table.binding.clone(),
        storage,
        table.bootstrap.clone(),
        source,
        a.staging.clone(),
    )
    .await?;
    Ok(())
}

async fn connect(config: &Config) -> Result<Ingress> {
    config.validate()?;
    let options = config
        .annotations
        .as_ref()
        .context("annotation configuration missing")?;
    let client = config.client()?;
    let layout = Arc::new(config.layout.clone());
    let binding = config.tables[0].binding.clone();
    let budget = MergeMemoryBudget::new(config.ingress_memory_bytes);
    if let Some(shard) = options.shard {
        if let Some(spec) = &options.turns {
            if options.body.is_none() {
                return annotations::single_body::connect_ingress(
                    client,
                    layout,
                    binding,
                    &options.staging,
                    budget,
                    shard,
                    spec,
                )
                .await;
            }
            return annotations::mixed::connect_turn_ingress(
                client,
                layout,
                binding,
                &options.staging,
                budget,
                shard,
                spec,
            )
            .await;
        }
        annotations::mixed::connect_shard_ingress(
            client,
            layout,
            binding,
            &options.staging,
            budget,
            shard,
        )
        .await
    } else if options.body.is_some() {
        annotations::mixed::connect_ingress(client, layout, binding, &options.staging, budget).await
    } else {
        annotations::connect_ingress(client, layout, binding, &options.staging, budget).await
    }
}

async fn connect_routes(config: &Config) -> Result<Vec<(Ingress, String)>> {
    config.validate()?;
    let a = config
        .annotations
        .as_ref()
        .context("annotation configuration missing")?;
    if a.routes.is_empty() {
        ensure!(
            config.layout.buckets.len() == 1,
            "shared annotation ingress requires complete owner routes"
        );
        return Ok(vec![(connect(config).await?, a.owner_url.clone())]);
    }
    let client = config.client()?;
    let layout = Arc::new(config.layout.clone());
    let budget = MergeMemoryBudget::new(config.ingress_memory_bytes);
    let clusters = a
        .wal_clusters
        .iter()
        .map(|(name, wal)| Ok((name.clone(), (wal.client()?, Arc::new(wal.layout.clone())))))
        .collect::<Result<BTreeMap<_, _>>>()?;
    let mut routes = Vec::with_capacity(a.routes.len());
    for route in &a.routes {
        let (client, layout) = if let Some(name) = &route.wal_cluster {
            let (client, layout) = clusters
                .get(name)
                .context("unknown annotation WAL cluster")?;
            (client, layout)
        } else {
            (&client, &layout)
        };
        let ingress = if let Some(spec) = a.turns.as_ref().filter(|_| a.body.is_none()) {
            annotations::single_body::connect_ingress(
                client.clone(),
                layout.clone(),
                route.binding.clone(),
                &a.staging,
                budget.clone(),
                route.shard,
                spec,
            )
            .await?
        } else if let Some(spec) = &a.turns {
            annotations::mixed::connect_turn_ingress(
                client.clone(),
                layout.clone(),
                route.binding.clone(),
                &a.staging,
                budget.clone(),
                route.shard,
                spec,
            )
            .await?
        } else {
            annotations::mixed::connect_shard_ingress(
                client.clone(),
                layout.clone(),
                route.binding.clone(),
                &a.staging,
                budget.clone(),
                route.shard,
            )
            .await?
        };
        routes.push((ingress, route.owner_url.clone()));
    }
    Ok(routes)
}

/// Ingress opens neither Lance nor a staging view, and never takes an owner lease.
pub async fn serve_ingress(
    config: &Config,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<()> {
    let routes = connect_routes(config).await?;
    let options = config
        .http
        .as_ref()
        .context("annotation HTTP configuration missing")?;
    let auth = Arc::new(Authorization::load(&options.bearer_token_file)?);
    let token = config::read(&options.bearer_token_file, 4096)?;
    let gateway = Forwarder::new(
        routes,
        receipt_keys(options)?,
        options.options.clone(),
        std::str::from_utf8(&token)?.trim().to_owned(),
    )?;
    let app = gateway
        .router()
        .layer(middleware::from_fn_with_state(auth, authorize));
    let draining = gateway.clone();
    let serving = async move {
        axum::serve(listener.tap_io(configure_http_stream), app)
            .with_graceful_shutdown(async move {
                shutdown.await;
                draining.shutdown().await;
            })
            .await
    };
    tokio::pin!(serving);
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let result = loop {
        tokio::select! {
            result = &mut serving => break result,
            _ = tick.tick() => observe_ingress(&gateway),
        }
    };
    gateway.shutdown().await;
    observe_ingress(&gateway);
    result?;
    Ok(())
}

fn observe_ingress(gateway: &Forwarder) {
    eprintln!(
        "{}",
        serde_json::json!({"annotation_ingress": {
            "observed_unix_ms": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis()),
            "http": gateway.observation(),
        }})
    );
}

/// One process owns one table/shard. Competing starts must acquire the existing
/// etcd claim before a WAL epoch; lease loss stops this role instead of stealing
/// a new epoch or retrying a mutation. A supervisor can start a replacement.
pub async fn serve_owner(
    config: &Config,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<()> {
    let ingress = connect(config).await?;
    let options = config
        .http
        .as_ref()
        .context("annotation HTTP configuration missing")?;
    let auth = Arc::new(Authorization::load(&options.bearer_token_file)?);
    let keys = receipt_keys(options)?;
    let claims = config
        .etcd
        .as_ref()
        .context("annotation owner requires etcd")?
        .claims()
        .await?;
    let claim = claims
        .take(&ingress)
        .await?
        .context("annotation shard already claimed")?;
    let result = async {
        let acquisition = claim.acquisition(&ingress).await?.context("annotation claim expired")?;
        let table = &config.tables[0];
        let a = config.annotations.as_ref().unwrap();
        // Repeated publications leave file metadata cached after staging drains.
        // Bound that cache separately from live annotation generations.
        let storage = Storage::resolve(
            table.uri.clone(),
            table.storage_options.clone(),
            owner_session(a),
        ).await?;
        #[cfg(feature = "lance-io-metrics")]
        let read_providers = annotations::read_io::Providers::capture(&storage, a.body.as_ref().map(|body| body.uri.as_str()))?;
        let mut metadata_uploads = annotations::metadata_upload::Scope::install(&storage)?;
        let body = match &a.body {
            Some(body) => Some(Storage::resolve(body.uri.clone(), body.storage_options.clone(), storage.session.clone()).await?),
            None => None,
        };
        #[cfg(feature = "lance-io-metrics")]
        let read_io = annotations::read_io::Scope::install(&storage, body.as_ref(), read_providers)?;
        let configuration = runtime::Configuration {
                limits: a.staging.clone(),
                upload_budget: ingress.budget.clone(),
                apply_budget: MergeMemoryBudget::new(a.apply_memory_bytes),
                publication_budget: MergeMemoryBudget::new(config.materializer_memory_bytes),
                publication: config.worker.publication.clone(),
            };
        let (service, runtime) = if let Some(body) = body {
            if let Some(shard) = a.shard {
                if let Some(spec) = &a.turns {
                    runtime::Runtime::connect_turn_shard(ingress.client.clone(), ingress.layout.clone(),
                        table.binding.clone(), storage, body, configuration, acquisition, shard, spec).await?
                } else {
                runtime::Runtime::connect_mixed_shard(
                    ingress.client.clone(), ingress.layout.clone(), table.binding.clone(),
                    storage, body, configuration, acquisition, shard,
                ).await?
                }
            } else {
                runtime::Runtime::connect_mixed(
                    ingress.client.clone(), ingress.layout.clone(), table.binding.clone(),
                    storage, body, configuration, acquisition,
                ).await?
            }
        } else if let Some(spec) = &a.turns {
            runtime::Runtime::connect_body_shard(
                ingress.client.clone(), ingress.layout.clone(), table.binding.clone(),
                storage, configuration, acquisition,
                a.shard.context("full body shard missing")?, spec,
            ).await?
        } else {
            runtime::Runtime::connect(
                ingress.client.clone(), ingress.layout.clone(), table.binding.clone(),
                storage, configuration, acquisition,
            ).await?
        };
        let runtime = match &a.exclusive_reclamation {
            Some(options) => runtime.with_exclusive_reclamation(options.clone())?,
            None => runtime,
        };
        let owner = Owner::new(&runtime, keys, options.options.clone())?;
        metadata_uploads.start();
        let app = owner.router().layer(middleware::from_fn_with_state(auth, authorize));
        let (stop_http, stopped_http) = oneshot::channel();
        let (stop_runtime, stopped_runtime) = oneshot::channel();
        // JoinSet also aborts both role tasks if the parent is cancelled/panics.
        let mut tasks = JoinSet::new();
        tasks.spawn(async move {
            axum::serve(listener.tap_io(configure_http_stream), app).with_graceful_shutdown(async {
                let _ = stopped_http.await;
            }).await.context("annotation owner listener failed")
        });
        tasks.spawn(runtime.run(async { let _ = stopped_runtime.await; }));
        let monitor = async {
            let mut tick = tokio::time::interval(Duration::from_secs(1));
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tick.tick().await;
                if !claim.valid().await? {
                    break Err(anyhow::anyhow!("annotation owner lease lost"));
                }
                let (view, _) = service.observation().await;
                let pressure = service.apply_backpressure();
                let source = service.source_observation();
                let observed_unix_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
                #[cfg(feature = "lance-io-metrics")]
                eprintln!("{}", serde_json::json!({"annotation_read_io": {
                    "observed_unix_ms": observed_unix_ms, "classes": read_io.observation(),
                }}));
                eprintln!("{}", serde_json::json!({"annotation": {
                    "observed_unix_ms": observed_unix_ms,
                    "table": table.binding.table,
                    "bucket": service.bucket(),
                    "applied": view.applied, "materialized": view.materialized,
                    "active_entries": view.active_entries, "frozen_entries": view.frozen_entries,
                    "retained_bytes": view.retained_bytes, "source_records": source.records,
                    "source_bytes": source.bytes, "backpressured": pressure.is_some(),
                    "backpressure_reason": pressure,
                    "reclamation": service.reclamation_observation(),
                    "metadata_uploads": metadata_uploads.observation(),
                    "http": owner.observation(),
                    "phases": service.phase_observation().as_slice(),
                    "body_lookup": service.body_lookup_observation(),
                    "owner_batch": service.owner_batch_observation(),
                    "append_rpc": ingress.client.append_timings(),
                    "publisher_binding_rpc": ingress.client.publisher_binding_timings(),
                }}));
            }
        };
        let mut outcome = tokio::select! {
            _ = shutdown => Ok(()),
            result = monitor => result,
            result = tasks.join_next() => match result {
                Some(Ok(Err(error))) => Err(error),
                Some(Err(error)) => Err(error.into()),
                _ => Err(anyhow::anyhow!("annotation role stopped before shutdown")),
            },
        };
        metadata_uploads.cancel();
        // Keep the applier alive while admitted HTTP operations finish. No new
        // operations enter after shutdown starts; response buffers drain too.
        owner.shutdown().await;
        let _ = stop_http.send(());
        let _ = stop_runtime.send(());
        while let Some(result) = tasks.join_next().await {
            outcome = outcome.and(result.map_err(anyhow::Error::from).and_then(|r| r));
        }
        outcome
    }.await;
    let released = claim.release().await;
    result.and(released)
}
