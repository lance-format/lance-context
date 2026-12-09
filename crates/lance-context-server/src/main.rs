#![recursion_limit = "256"]

mod body_timeout;
mod config;
mod demand_publish;
use lance_context_server::drain;
mod error;
mod legacy_merge;
mod logging;
mod merge_execution;
mod routes;
mod sql;
mod sql_registry;
mod state;
mod store_timing;
mod sweeper;

use std::sync::Arc;

use clap::Parser;
use tokio::net::TcpListener;
use tower_http::trace::TraceLayer;

use lance_context_core::create_local_dir_if_needed;

use crate::config::ServerConfig;
use crate::state::AppState;

/// glibc's malloc keeps much of the memory that finished queries freed resident;
/// jemalloc returns it (see "Allocator" in docs/src/guide/sql.md).
#[cfg(all(feature = "jemalloc", not(target_env = "msvc")))]
#[global_allocator]
static ALLOCATOR: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

#[tokio::main]
async fn main() {
    logging::init();

    let config = ServerConfig::parse();
    let sql_args = config.sql.clone();
    let instance_id = config.resolved_instance_id();
    let body_idle_timeout = std::time::Duration::from_secs(config.request_body_idle_timeout_secs);
    let response_idle = std::time::Duration::from_secs(config.http_shutdown_response_idle_secs);
    let sql_drain_timeout = std::time::Duration::from_millis(config.sql.sql_drain_timeout_ms);
    let addr = format!("{}:{}", config.host, config.port);

    if let Err(e) = create_local_dir_if_needed(&config.data_dir) {
        tracing::error!(
            "Failed to create local data directory '{}': {}",
            config.data_dir,
            e
        );
        std::process::exit(1);
    }

    // Install before state and SQL pools can retain metric handles or emit
    // startup observations.
    let metrics_handle = lance_context_metrics::install_recorder()
        .with_extra_metrics(lance_context_core::flush_health::render);
    #[cfg(feature = "lance-io-metrics")]
    lance_context_core::metrics::describe_lance_io_metrics();

    let sql_registry = match sql::connect_registry(&sql_args, &config.etcd).await {
        Ok(registry) => registry,
        Err(error) => {
            tracing::error!(%error, "Failed to connect the SQL worker registry");
            std::process::exit(1);
        }
    };

    let state = match AppState::new(config).await {
        Ok(state) => Arc::new(state),
        Err(e) => {
            tracing::error!("Failed to initialize server state: {:?}", e);
            std::process::exit(1);
        }
    };

    // Opt-in SQL service; `None` (and no SQL routes) unless SQL_ENABLED.
    let sql_service = match sql::start(&sql_args, &state, instance_id, sql_registry) {
        Ok(service) => service,
        Err(e) => {
            tracing::error!("Failed to start the SQL service: {e}");
            std::process::exit(1);
        }
    };

    // Resolve persisted merge protocol independently of startup and ingestion.
    merge_execution::Executions::resolve_mode_in_background(state.clone());

    // Single process-wide WAL-cleanup sweeper (replaces one timer per store).
    // The handle is detached: it runs for the server's lifetime and stops when
    // the last `Arc<AppState>` is dropped.
    let _sweeper = state.spawn_global_sweeper();

    // Periodic MemWAL flush sweeper: bounds rollout read-after-write latency
    // without serializing concurrent appends. Detached for the server lifetime.
    let _flush_sweeper = state.spawn_flush_sweeper();

    // With both sweepers off nothing ever seals the active memtable, so rollout
    // appends stay durable-but-invisible until the process restarts and replays
    // the WAL. `cleanup_own_shard` flushes before merging, so the cleanup
    // sweeper alone is a sufficient fallback — but if neither runs, warn loudly
    // rather than leaving the operator to discover it as missing rows.
    if state.rollout_flush_interval_secs == 0 && state.rollout_cleanup_interval_secs == 0 {
        tracing::warn!(
            "ROLLOUT_FLUSH_INTERVAL_SECS=0 and ROLLOUT_CLEANUP_INTERVAL_SECS=0: \
             nothing will seal MemWAL memtables, so deferred-seal appends (rollout \
             and generic stores) will be durable but invisible to reads until this \
             process restarts. Pending WAL generations will also never be merged, \
             for every store kind. Set at least one of them to a non-zero interval."
        );
    }

    let app = sql::mount(
        routes::router().with_state(state.clone()),
        sql_service.as_ref(),
    )
    .merge(lance_context_metrics::metrics_router(metrics_handle))
    .layer(axum::middleware::from_fn_with_state(
        body_idle_timeout,
        body_timeout::guard_request_body,
    ))
    .layer(axum::middleware::from_fn(
        lance_context_metrics::http_metrics_layer,
    ))
    .layer(TraceLayer::new_for_http());

    tracing::info!("Starting lance-context-server on {}", addr);

    let listener = TcpListener::bind(&addr).await.unwrap();
    let shutdown_state = state.clone();
    let shutdown_sql = sql_service.clone();
    let result = drain::serve(listener, app, response_idle, async move {
        wait_for_shutdown_signal().await;
        // Merge executors stop at the signal, SQL or not.
        shutdown_state.merge_executions.begin_shutdown().await;
        // HTTP keeps serving while SQL drains: no new queries, but clients
        // read the results of open ones until they finish or the drain's
        // deadline. Queries still open then end with an explicit
        // `shutting_down` error, so their result streams finish before the
        // HTTP drain deadline.
        if let Some(service) = &shutdown_sql {
            service.drain(sql_drain_timeout).await;
        }
    })
    .await;

    // Accepted HTTP handlers, including those whose clients disconnected, have
    // joined before we close resident writers.
    state.merge_executions.shutdown().await;
    state.shutdown().await;
    result.expect("HTTP server failed");
}

#[cfg(unix)]
async fn wait_for_shutdown_signal() {
    use tokio::signal::unix::{signal as unix_signal, SignalKind};

    // Kubernetes and other process managers stop containers with SIGTERM.
    let mut sigterm =
        unix_signal(SignalKind::terminate()).expect("failed to install SIGTERM handler");

    tokio::select! {
        result = tokio::signal::ctrl_c() => {
            result.expect("failed to install Ctrl+C handler");
            tracing::info!(signal = "SIGINT", "Shutting down");
        }
        _ = sigterm.recv() => {
            tracing::info!(signal = "SIGTERM", "Shutting down");
        }
    }
}

#[cfg(not(unix))]
async fn wait_for_shutdown_signal() {
    tokio::signal::ctrl_c()
        .await
        .expect("failed to install Ctrl+C handler");
    tracing::info!(signal = "Ctrl+C", "Shutting down");
}
