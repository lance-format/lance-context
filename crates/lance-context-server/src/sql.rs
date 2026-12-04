//! Read-only SQL over the registered stores, served by `lance-context-query`.
//!
//! Off unless `SQL_ENABLED=true`. When off, nothing here runs: no query
//! runtime starts and no SQL routes are mounted, so the server behaves exactly
//! as it does without this module.
//!
//! Each store registry becomes one SQL schema of the catalog
//! (`lance.rollout`, `lance.generic`, `lance.datagen`), and each registered
//! store one table whose data is the store's committed Lance dataset. The
//! registries stay authoritative: tables are resolved through them for every
//! query, and column schemas, fragments and versions come from the datasets'
//! manifests. Rows that are still in a store's write-ahead log (appended but
//! not yet merged into its dataset) are not visible to SQL.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::Router;
use lance_context_core::StoreRegistry;
use lance_context_query::catalog::{DirectoryEntry, DirectoryResult, TableDirectory};
use lance_context_query::engine::{EngineConfig, QueryEngine};
use lance_context_query::error::{ErrorCode, QueryError};
use lance_context_query::resources::{default_memory_limit, runtime_env, ResourceConfig};
use lance_context_query::service::{validate_node_id, QueryRuntime, QueryService, ServiceConfig};
use lance_context_query::source::{DatasetOpenerConfig, LanceDatasetOpener};

use crate::state::AppState;

/// SQL settings. Every setting has a default; only `SQL_ENABLED` is needed to
/// turn SQL on.
#[derive(Debug, Clone, clap::Args)]
pub struct SqlArgs {
    /// Serve read-only SQL (`POST /api/v1/sql` and `/api/v1/queries/...`)
    /// over the registered stores. Off by default.
    #[arg(long = "sql-enabled", env = "SQL_ENABLED", default_value_t = false)]
    pub sql_enabled: bool,
    /// This node's name in query ids, which the node pool maps to its
    /// address. Defaults to the instance id (`INSTANCE_ID` or `HOSTNAME`).
    #[arg(long = "sql-node-id", env = "SQL_NODE_ID")]
    pub sql_node_id: Option<String>,
    /// SQL catalog name of the store registries.
    #[arg(long = "sql-catalog", env = "SQL_CATALOG", default_value = "lance")]
    pub sql_catalog: String,
    /// Store kind that unqualified table names refer to.
    #[arg(
        long = "sql-default-schema",
        env = "SQL_DEFAULT_SCHEMA",
        default_value = "generic"
    )]
    pub sql_default_schema: String,
    /// Session time zone of every query.
    #[arg(
        long = "sql-time-zone",
        env = "SQL_TIME_ZONE",
        default_value = "+00:00"
    )]
    pub sql_time_zone: String,
    /// Worker threads of the dedicated query runtime; 0 means one per CPU.
    #[arg(long = "sql-threads", env = "SQL_THREADS", default_value_t = 0)]
    pub sql_threads: usize,
    /// Target partitions of query plans; 0 means the query thread count.
    #[arg(
        long = "sql-target-partitions",
        env = "SQL_TARGET_PARTITIONS",
        default_value_t = 0
    )]
    pub sql_target_partitions: usize,
    /// Target rows per batch.
    #[arg(
        long = "sql-batch-size",
        env = "SQL_BATCH_SIZE",
        default_value_t = 8192
    )]
    pub sql_batch_size: usize,
    /// Bytes of the query memory pool shared by every query on the node; 0
    /// means a quarter of the effective (cgroup or physical) memory limit.
    #[arg(
        long = "sql-memory-limit-bytes",
        env = "SQL_MEMORY_LIMIT_BYTES",
        default_value_t = 0
    )]
    pub sql_memory_limit_bytes: usize,
    /// Directory for spill files; the OS temporary directory by default.
    #[arg(long = "sql-spill-dir", env = "SQL_SPILL_DIR")]
    pub sql_spill_dir: Option<String>,
    /// Bytes of spill files across all queries; 0 disables spilling.
    #[arg(
        long = "sql-spill-limit-bytes",
        env = "SQL_SPILL_LIMIT_BYTES",
        default_value_t = 10 * 1024 * 1024 * 1024
    )]
    pub sql_spill_limit_bytes: u64,
    /// Lance index cache shared by all queries.
    #[arg(
        long = "sql-index-cache-bytes",
        env = "SQL_INDEX_CACHE_BYTES",
        default_value_t = 512 * 1024 * 1024
    )]
    pub sql_index_cache_bytes: usize,
    /// Lance metadata cache shared by all queries.
    #[arg(
        long = "sql-metadata-cache-bytes",
        env = "SQL_METADATA_CACHE_BYTES",
        default_value_t = 256 * 1024 * 1024
    )]
    pub sql_metadata_cache_bytes: usize,
    /// Queries executing at once; 0 means one per CPU, at most 8.
    #[arg(
        long = "sql-max-running-queries",
        env = "SQL_MAX_RUNNING_QUERIES",
        default_value_t = 0
    )]
    pub sql_max_running_queries: usize,
    /// Queries waiting for an execution slot; more are rejected with 503.
    #[arg(
        long = "sql-max-queued-queries",
        env = "SQL_MAX_QUEUED_QUERIES",
        default_value_t = 64
    )]
    pub sql_max_queued_queries: usize,
    /// Queries holding results or execution state; more are rejected.
    #[arg(
        long = "sql-max-open-queries",
        env = "SQL_MAX_OPEN_QUERIES",
        default_value_t = 256
    )]
    pub sql_max_open_queries: usize,
    /// Deadline of a request without `timeout_ms`.
    #[arg(
        long = "sql-default-timeout-ms",
        env = "SQL_DEFAULT_TIMEOUT_MS",
        default_value_t = 300_000
    )]
    pub sql_default_timeout_ms: u64,
    /// Largest `timeout_ms` a request may set.
    #[arg(
        long = "sql-max-timeout-ms",
        env = "SQL_MAX_TIMEOUT_MS",
        default_value_t = 21_600_000
    )]
    pub sql_max_timeout_ms: u64,
    /// A query whose results nobody reads or polls for this long is expired.
    #[arg(
        long = "sql-result-idle-timeout-ms",
        env = "SQL_RESULT_IDLE_TIMEOUT_MS",
        default_value_t = 300_000
    )]
    pub sql_result_idle_timeout_ms: u64,
    /// Bounds of JSON results; larger results must be read as NDJSON.
    #[arg(
        long = "sql-json-max-rows",
        env = "SQL_JSON_MAX_ROWS",
        default_value_t = 100_000
    )]
    pub sql_json_max_rows: usize,
    #[arg(
        long = "sql-json-max-bytes",
        env = "SQL_JSON_MAX_BYTES",
        default_value_t = 64 * 1024 * 1024
    )]
    pub sql_json_max_bytes: usize,
    /// Tables one query may bind.
    #[arg(
        long = "sql-max-tables-per-query",
        env = "SQL_MAX_TABLES_PER_QUERY",
        default_value_t = 256
    )]
    pub sql_max_tables_per_query: usize,
}

/// The store registries as the SQL engine's table directory.
#[derive(Clone)]
pub struct RegistryDirectory {
    registries: BTreeMap<String, Arc<dyn StoreRegistry>>,
}

impl std::fmt::Debug for RegistryDirectory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegistryDirectory")
            .field("kinds", &self.registries.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl RegistryDirectory {
    pub fn new(registries: impl IntoIterator<Item = (String, Arc<dyn StoreRegistry>)>) -> Self {
        Self {
            registries: registries.into_iter().collect(),
        }
    }

    /// The server's rollout, generic and datagen registries.
    pub fn from_state(state: &AppState) -> Self {
        Self::new([
            ("rollout".to_string(), Arc::clone(&state.rollout_registry)),
            ("generic".to_string(), Arc::clone(&state.generic_registry)),
            ("datagen".to_string(), Arc::clone(&state.datagen_registry)),
        ])
    }

    fn registry(&self, kind: &str) -> DirectoryResult<&Arc<dyn StoreRegistry>> {
        self.registries.get(kind).ok_or_else(|| {
            QueryError::new(
                ErrorCode::InvalidSql,
                format!("unknown store kind {kind:?}"),
            )
            .into_datafusion()
        })
    }
}

fn unavailable<T>(kind: &str, error: impl std::fmt::Display) -> DirectoryResult<T> {
    Err(QueryError::new(
        ErrorCode::CatalogUnavailable,
        format!("the {kind} store registry cannot be read: {error}"),
    )
    .into_datafusion())
}

#[async_trait]
impl TableDirectory for RegistryDirectory {
    fn kinds(&self) -> Vec<String> {
        self.registries.keys().cloned().collect()
    }

    async fn list(&self, kind: &str) -> DirectoryResult<Vec<DirectoryEntry>> {
        let entries = match self.registry(kind)?.list().await {
            Ok(entries) => entries,
            Err(error) => return unavailable(kind, error),
        };
        Ok(entries
            .into_iter()
            .map(|entry| DirectoryEntry {
                name: entry.name,
                uri: entry.uri,
            })
            .collect())
    }

    async fn get(&self, kind: &str, name: &str) -> DirectoryResult<Option<DirectoryEntry>> {
        let entry = match self.registry(kind)?.get(name).await {
            Ok(entry) => entry,
            Err(error) => return unavailable(kind, error),
        };
        Ok(entry.map(|entry| DirectoryEntry {
            name: entry.name,
            uri: entry.uri,
        }))
    }
}

/// Start the SQL service if it is enabled. `instance_id` is the server's
/// resolved instance id, the default node id.
pub fn start(
    args: &SqlArgs,
    state: &AppState,
    instance_id: Option<String>,
) -> Result<Option<QueryService>, String> {
    if !args.sql_enabled {
        return Ok(None);
    }
    let node_id = args
        .sql_node_id
        .clone()
        .or(instance_id)
        .unwrap_or_else(|| "local".to_string());
    validate_node_id(&node_id).map_err(|error| format!("SQL_NODE_ID: {}", error.message))?;
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = if args.sql_threads == 0 {
        cpus
    } else {
        args.sql_threads
    };
    let engine_config = EngineConfig {
        catalog: args.sql_catalog.clone(),
        default_schema: args.sql_default_schema.clone(),
        time_zone: args.sql_time_zone.clone(),
        target_partitions: if args.sql_target_partitions == 0 {
            threads
        } else {
            args.sql_target_partitions
        },
        batch_size: args.sql_batch_size,
        max_tables_per_query: args.sql_max_tables_per_query,
        ..Default::default()
    };
    let resources = ResourceConfig {
        memory_limit: if args.sql_memory_limit_bytes == 0 {
            default_memory_limit()
        } else {
            args.sql_memory_limit_bytes
        },
        spill_dirs: args.sql_spill_dir.iter().map(Into::into).collect(),
        spill_limit: args.sql_spill_limit_bytes,
    };
    let runtime_env = runtime_env(&resources).map_err(|error| error.message)?;
    let directory = RegistryDirectory::from_state(state);
    if !directory.kinds().contains(&engine_config.default_schema) {
        return Err(format!(
            "SQL_DEFAULT_SCHEMA {:?} is not a store kind; use one of {:?}",
            engine_config.default_schema,
            directory.kinds()
        ));
    }
    let opener = LanceDatasetOpener::new(DatasetOpenerConfig {
        index_cache_bytes: args.sql_index_cache_bytes,
        metadata_cache_bytes: args.sql_metadata_cache_bytes,
        ..Default::default()
    });
    let engine = QueryEngine::new(
        engine_config,
        Arc::new(directory),
        Arc::new(opener),
        runtime_env,
    );
    let mut config = ServiceConfig::new(node_id);
    if args.sql_max_running_queries > 0 {
        config.max_running_queries = args.sql_max_running_queries;
    }
    config.max_queued_queries = args.sql_max_queued_queries;
    config.max_open_queries = args.sql_max_open_queries;
    config.default_timeout = Duration::from_millis(args.sql_default_timeout_ms);
    config.max_timeout = Duration::from_millis(args.sql_max_timeout_ms);
    config.result_idle_timeout = Duration::from_millis(args.sql_result_idle_timeout_ms);
    config.json_max_rows = args.sql_json_max_rows;
    config.json_max_bytes = args.sql_json_max_bytes;
    let runtime = QueryRuntime::dedicated("lance-query", threads)
        .map_err(|error| format!("cannot start the query runtime: {error}"))?;
    let service = QueryService::new(engine, runtime, config).map_err(|error| error.message)?;
    tracing::info!(
        node_id = service.node_id(),
        instance = service.instance_id(),
        threads,
        memory_limit = resources.memory_limit,
        "SQL query service enabled"
    );
    Ok(Some(service))
}

/// Add the SQL routes to `router` when the service is enabled.
pub fn mount(router: Router, service: Option<&QueryService>) -> Router {
    match service {
        Some(service) => router.merge(lance_context_query::http::router(service.clone())),
        None => router,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::body::Body;
    use axum::extract::{Path, State};
    use axum::http::{Request, StatusCode};
    use axum::Json;
    use clap::Parser;
    use lance_context_api::{
        AddRowsRequest, ColumnSpec, ColumnType, CreateGenericStoreRequest, SchemaSpec, ID_COLUMN,
    };
    use serde_json::{json, Value};
    use tempfile::TempDir;
    use tower::ServiceExt;

    use super::*;
    use crate::routes;

    fn args(extra: &[&str]) -> SqlArgs {
        let mut argv = vec!["lance-context-server", "--data-dir", "/tmp/unused"];
        argv.extend_from_slice(extra);
        crate::config::ServerConfig::try_parse_from(argv)
            .unwrap()
            .sql
    }

    async fn test_state() -> (Arc<AppState>, TempDir) {
        let dir = TempDir::new().unwrap();
        let state = Arc::new(AppState::new_for_test(dir.path().to_path_buf()).await);
        (state, dir)
    }

    async fn call(
        app: &Router,
        method: &str,
        uri: &str,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut request = Request::builder().method(method).uri(uri);
        let body = match body {
            Some(body) => {
                request = request.header("content-type", "application/json");
                Body::from(body.to_string())
            }
            None => Body::empty(),
        };
        let response = app
            .clone()
            .oneshot(request.body(body).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, value)
    }

    /// Submit `sql` and return its JSON result body.
    async fn query(app: &Router, sql: &str) -> (StatusCode, Value) {
        let (status, submitted) = call(app, "POST", "/api/v1/sql", Some(json!({"sql": sql}))).await;
        if status != StatusCode::ACCEPTED {
            return (status, submitted);
        }
        call(app, "GET", submitted["results_url"].as_str().unwrap(), None).await
    }

    async fn create_store(state: &Arc<AppState>, name: &str) {
        let spec = SchemaSpec::new(vec![
            (
                ID_COLUMN.to_string(),
                ColumnSpec::required(ColumnType::String { large: false }),
            ),
            (
                "user".to_string(),
                ColumnSpec::new(ColumnType::String { large: false }),
            ),
            (
                "blob".to_string(),
                ColumnSpec::new(ColumnType::Binary { blob: true }),
            ),
        ]);
        let _ = routes::generic::create_generic_store(
            State(state.clone()),
            Json(CreateGenericStoreRequest {
                name: name.to_string(),
                schema: spec,
                storage_options: None,
                seal_on_add: true,
            }),
        )
        .await
        .unwrap();
        let rows = (1..=3)
            .map(|i| {
                json!({"id": format!("r{i}"), "user": format!("u{i}"), "blob": [i, i]})
                    .as_object()
                    .unwrap()
                    .clone()
            })
            .collect();
        let _ = routes::generic::add_rows(
            State(state.clone()),
            Path(name.to_string()),
            Json(AddRowsRequest { rows }),
        )
        .await
        .unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sql_is_off_by_default_and_existing_routes_are_unchanged() {
        let (state, _dir) = test_state().await;
        assert!(start(&args(&[]), &state, None).unwrap().is_none());
        let app = mount(routes::router().with_state(state.clone()), None);
        let (status, _) = call(
            &app,
            "POST",
            "/api/v1/sql",
            Some(json!({"sql": "SELECT 1"})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) = call(&app, "GET", "/api/v1/health", None).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sql_reads_registered_stores_through_their_registries() {
        let (state, _dir) = test_state().await;
        create_store(&state, "s1").await;
        let service = start(
            &args(&["--sql-enabled", "--sql-threads", "2"]),
            &state,
            Some("pod-0".to_string()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(service.node_id(), "pod-0");
        let app = mount(routes::router().with_state(state.clone()), Some(&service));

        // Existing routes are unaffected by mounting SQL.
        let (status, _) = call(&app, "GET", "/api/v1/health", None).await;
        assert_eq!(status, StatusCode::OK);
        let (status, stores) = call(&app, "GET", "/api/v1/generic", None).await;
        assert_eq!(status, StatusCode::OK, "{stores}");

        // Discovery goes through the registries.
        let (status, tables) = query(
            &app,
            "SELECT table_schema, table_name FROM information_schema.tables \
             WHERE table_catalog = 'lance' AND table_schema <> 'information_schema' \
             ORDER BY 1, 2",
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{tables}");
        assert_eq!(tables["rows"], json!([["generic", "s1"]]));

        // Appended rows are visible once merged into the store's dataset,
        // not while they are only in its write-ahead log.
        let (status, before) = query(&app, "SELECT count(*) FROM s1").await;
        assert_eq!(status, StatusCode::OK, "{before}");
        let before_count: u64 = before["rows"][0][0].as_str().unwrap().parse().unwrap();
        let _ = routes::generic::merge_generic_wal(State(state.clone()), Path("s1".to_string()))
            .await
            .unwrap();
        let (status, after) =
            query(&app, "SELECT id, user FROM lance.generic.s1 ORDER BY id").await;
        assert_eq!(status, StatusCode::OK, "{after}");
        assert_eq!(
            after["rows"],
            json!([["r1", "u1"], ["r2", "u2"], ["r3", "u3"]])
        );
        assert_eq!(before_count, 0, "unmerged WAL rows are not visible");
        // Blob columns read as their bytes.
        let (status, star) = query(&app, "SELECT * FROM s1 ORDER BY id").await;
        assert_eq!(status, StatusCode::OK, "{star}");
        assert_eq!(star["rows"][0], json!(["r1", "u1", "AQE="]));
        assert_eq!(star["schema"]["fields"][2]["encoding"], "base64");
        let bindings = after["bindings"].as_array().unwrap();
        assert_eq!(bindings.len(), 1);
        assert_eq!(bindings[0]["table"], "s1");

        let (status, missing) = query(&app, "SELECT * FROM generic.nope").await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{missing}");
        assert_eq!(missing["error"]["code"], "invalid_sql");

        // Deleting a store removes it from SQL as well.
        let _ = routes::generic::delete_generic_store(State(state.clone()), Path("s1".to_string()))
            .await
            .unwrap();
        let (status, gone) = query(&app, "SELECT count(*) FROM s1").await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{gone}");
        service.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn invalid_sql_settings_fail_startup() {
        let (state, _dir) = test_state().await;
        let error = start(
            &args(&["--sql-enabled", "--sql-default-schema", "nope"]),
            &state,
            None,
        )
        .unwrap_err();
        assert!(error.contains("SQL_DEFAULT_SCHEMA"), "{error}");
        let error = start(
            &args(&["--sql-enabled", "--sql-node-id", "bad/id"]),
            &state,
            None,
        )
        .unwrap_err();
        assert!(error.contains("SQL_NODE_ID"), "{error}");
    }
}
