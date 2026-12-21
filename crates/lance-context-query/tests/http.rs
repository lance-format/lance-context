//! The REST SQL API end to end, over a real TCP listener with an ordinary HTTP
//! client: submission, request catalog and schema defaults, status, JSON and
//! NDJSON results, single consumption, JSON bounds, error codes and HTTP
//! statuses, owner checks, cancellation, client disconnects, deadlines, idle
//! expiry, admission limits, readiness, draining and shutdown, and replayable
//! results.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow_array::RecordBatch;
use datafusion::execution::runtime_env::RuntimeEnv;
use futures::StreamExt;
use lance_context_query::catalog::StaticDirectory;
use lance_context_query::engine::{EngineConfig, QueryEngine};
use lance_context_query::history::{HistoryConfig, SeriesConfig};
use lance_context_query::result::RowEncoder;
use lance_context_query::service::{
    NodeState, QueryRuntime, QueryService, ResultSpoolConfig, ServiceConfig,
};
use lance_context_query::source::{DatasetOpenerConfig, LanceDatasetOpener};
use reqwest::StatusCode;
use serde_json::{json, Value};
use tempfile::TempDir;

/// Effectively unbounded, lazily produced rows: a query over it runs until
/// it is cancelled or its consumer stops reading.
const ENDLESS: &str = "SELECT value FROM generate_series(1, 1000000000000)";

struct Fixture {
    dir: TempDir,
    t: String,
}

impl Fixture {
    async fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let t = dir.path().join("t.lance").to_str().unwrap().to_string();
        common::build(&t).await;
        let dim = dir.path().join("dim.lance");
        common::build_dim(dim.to_str().unwrap()).await;
        Self { dir, t }
    }

    fn engine(&self) -> QueryEngine {
        let directory = StaticDirectory::new()
            .with_table("generic", "t", &self.t)
            .with_table(
                "generic",
                "dim",
                self.dir.path().join("dim.lance").to_str().unwrap(),
            )
            .with_table(
                "rollout",
                "missing",
                self.dir.path().join("missing.lance").to_str().unwrap(),
            )
            .with_table(
                "rollout",
                "Exp-1",
                self.dir.path().join("dim.lance").to_str().unwrap(),
            );
        let config = EngineConfig {
            batch_size: 100,
            target_partitions: 2,
            ..Default::default()
        };
        QueryEngine::new(
            config,
            Arc::new(directory),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Arc::new(RuntimeEnv::default()),
        )
    }
}

fn config() -> ServiceConfig {
    let mut config = ServiceConfig::new("node-a");
    config.maintenance_interval = Duration::from_millis(20);
    config.result_buffer_batches = 2;
    config.ndjson_rows_per_record = 64;
    config
}

struct Server {
    base: String,
    service: QueryService,
    client: reqwest::Client,
    _fixture: Fixture,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl Server {
    async fn start(config: ServiceConfig) -> Self {
        let fixture = Fixture::new().await;
        let runtime = QueryRuntime::dedicated("query-http-test", 2).unwrap();
        let service = QueryService::new(fixture.engine(), runtime, config).unwrap();
        let app = lance_context_query::http::router::<()>(service.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Self {
            base,
            service,
            client: reqwest::Client::new(),
            _fixture: fixture,
            task,
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    async fn post(&self, body: Value) -> (StatusCode, Value) {
        let response = self
            .client
            .post(self.url("/api/v1/sql"))
            .json(&body)
            .send()
            .await
            .unwrap();
        let status = response.status();
        (status, response.json().await.unwrap())
    }

    /// Submit and expect success; returns the response body.
    async fn submit(&self, body: Value) -> Value {
        let (status, body) = self.post(body).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        body
    }

    async fn get(&self, path: &str) -> (StatusCode, Value) {
        let response = self.client.get(self.url(path)).send().await.unwrap();
        let status = response.status();
        (status, response.json().await.unwrap())
    }

    async fn delete(&self, path: &str) -> (StatusCode, Value) {
        let response = self.client.delete(self.url(path)).send().await.unwrap();
        let status = response.status();
        (status, response.json().await.unwrap())
    }

    async fn status(&self, submitted: &Value) -> Value {
        let (status, body) = self.get(submitted["status_url"].as_str().unwrap()).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        body
    }

    /// Read an NDJSON result to its end and return the parsed records.
    async fn ndjson(&self, path: &str) -> Vec<Value> {
        let response = self.client.get(self.url(path)).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()["content-type"].to_str().unwrap(),
            "application/x-ndjson"
        );
        let text = response.text().await.unwrap();
        assert!(text.ends_with('\n'), "every record ends with a newline");
        text.lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    /// Poll the status until `done` accepts it.
    async fn wait_for(&self, submitted: &Value, done: impl Fn(&Value) -> bool) -> Value {
        let start = Instant::now();
        loop {
            let status = self.status(submitted).await;
            if done(&status) {
                return status;
            }
            assert!(
                start.elapsed() < Duration::from_secs(20),
                "timed out waiting; last status {status}"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

/// The JSON rows the API returns for `batches`.
fn json_rows(batches: &[RecordBatch]) -> Vec<Value> {
    let mut rows = Vec::new();
    for batch in batches {
        let mut encoder = RowEncoder::try_new(batch).unwrap();
        for row in 0..batch.num_rows() {
            let mut out = Vec::new();
            encoder.write_row(row, &mut out).unwrap();
            rows.push(serde_json::from_slice(&out).unwrap());
        }
    }
    rows
}

async fn reference_rows(sql: &str) -> Vec<Value> {
    let batches = common::reference_context("t")
        .sql(sql)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    json_rows(&batches)
}

fn error_code(body: &Value) -> &str {
    body["error"]["code"].as_str().unwrap_or_default()
}

fn with_history(directory: &TempDir) -> ServiceConfig {
    let mut config = config();
    config.history = Some(HistoryConfig::new(directory.path()));
    config
}

async fn history_until(server: &Server, id: &str, outcome: &str) -> Value {
    let started = Instant::now();
    loop {
        let (status, record) = server.get(&format!("/api/v1/queries/{id}/history")).await;
        assert_eq!(status, StatusCode::OK, "{record}");
        if record["summary"]["outcome"] == outcome {
            return record;
        }
        assert!(started.elapsed() < Duration::from_secs(10), "{record}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn history_is_optional_and_disabled_requests_do_not_change_sql() {
    let server = Server::start(config()).await;
    let (status, body) = server.get("/api/v1/sql/history").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(error_code(&body), "query_not_found");
    let submitted = server.submit(json!({"sql": "SELECT 1"})).await;
    let (status, _) = server.get(submitted["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = server
        .get(&format!(
            "/api/v1/queries/{}/history",
            submitted["query_id"].as_str().unwrap()
        ))
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(error_code(&body), "query_not_found");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn history_retains_success_plans_and_versions_without_private_values() {
    let directory = tempfile::tempdir().unwrap();
    let mut config = with_history(&directory);
    config.routing.reference.description = "history-private-budget-description".into();
    let server = Server::start(config).await;
    let submitted = server.submit(json!({
        "sql": "SELECT id, $1 AS history_private_alias, 'history-private-literal' AS literal FROM t WHERE id < 3 ORDER BY id",
        "parameters": [{"type": "VARCHAR", "value": "history-private-parameter"}]
    })).await;
    let id = submitted["query_id"].as_str().unwrap();
    let (status, result) = server.get(submitted["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{result}");
    // The shared fixture deleted id=0 before building its current version.
    assert_eq!(
        result["rows"],
        json!([
            ["1", "history-private-parameter", "history-private-literal"],
            ["2", "history-private-parameter", "history-private-literal"]
        ])
    );
    let response = server
        .client
        .get(server.url(&format!("/api/v1/queries/{id}/history")))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["cache-control"], "no-store");
    let text = response.text().await.unwrap();
    for private in [
        "history-private-parameter",
        "history-private-literal",
        "history_private_alias",
        "history-private-budget-description",
        &server._fixture.t,
    ] {
        assert!(!text.contains(private), "history exposed {private}");
    }
    let record: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(record["summary"]["outcome"], "succeeded");
    assert_eq!(record["summary"]["delivery"], "delivered");
    assert_eq!(record["summary"]["rows"], 2);
    assert_eq!(record["redacted"], true);
    assert_eq!(record["bindings"], submitted["bindings"]);
    assert!(!record["initial_plan"]["nodes"]
        .as_array()
        .unwrap()
        .is_empty());
    assert!(!record["final_plan"]["nodes"].as_array().unwrap().is_empty());
    assert!(record["stats"]["queued_ms"].is_number());
    assert!(record["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["kind"] == "delivery_finished"));
    let (status, graph) = server.get(&format!("/api/v1/queries/{id}/stages")).await;
    assert_eq!(status, StatusCode::OK);
    assert!(!graph["initial"].as_array().unwrap().is_empty());
    let (status, page) = server.get("/api/v1/sql/history?limit=1").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(page["records"][0]["query_id"], id);
    assert!(page["next_cursor"].is_null());
    let (status, _) = server
        .post(json!({"sql": "SELEC private_invalid_text"}))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (_, page) = server.get("/api/v1/sql/history").await;
    assert_eq!(
        page["records"].as_array().unwrap().len(),
        1,
        "unaccepted SQL is not a history query"
    );
    server.service.history().unwrap().flush().await.unwrap();
    let stored =
        std::fs::read_to_string(directory.path().join(format!("node-node-a/{id}.json"))).unwrap();
    assert!(!stored.contains("history-private"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn history_records_cancellation_deadline_and_disconnected_delivery() {
    let directory = tempfile::tempdir().unwrap();
    let server = Server::start(with_history(&directory)).await;
    let submitted = server.submit(json!({"sql": ENDLESS})).await;
    let (status, _) = server
        .delete(submitted["status_url"].as_str().unwrap())
        .await;
    assert_eq!(status, StatusCode::OK);
    let record = history_until(
        &server,
        submitted["query_id"].as_str().unwrap(),
        "cancelled",
    )
    .await;
    assert_eq!(record["summary"]["error_code"], "cancelled");
    assert_eq!(record["summary"]["delivery"], "discarded");

    let submitted = server
        .submit(json!({"sql": ENDLESS, "timeout_ms": 600}))
        .await;
    let record = history_until(&server, submitted["query_id"].as_str().unwrap(), "failed").await;
    assert_eq!(record["summary"]["error_code"], "deadline_exceeded");
    assert_eq!(record["summary"]["delivery"], "discarded");

    let submitted = server
        .submit(json!({"sql": ENDLESS, "format": "ndjson"}))
        .await;
    let response = server
        .client
        .get(server.url(submitted["results_url"].as_str().unwrap()))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut stream = response.bytes_stream();
    stream.next().await.unwrap().unwrap();
    drop(stream);
    let record = history_until(
        &server,
        submitted["query_id"].as_str().unwrap(),
        "cancelled",
    )
    .await;
    assert_eq!(record["summary"]["delivery"], "discarded");
    assert!(!serde_json::to_string(&record).unwrap().contains(ENDLESS));
}

/// A query's samples export: its status, headers and JSON lines.
async fn series(server: &Server, id: &str, query: &str) -> (StatusCode, Vec<Value>, String) {
    let response = server
        .client
        .get(server.url(&format!("/api/v1/queries/{id}/series{query}")))
        .send()
        .await
        .unwrap();
    let status = response.status();
    if status == StatusCode::OK {
        assert_eq!(response.headers()["content-type"], "application/x-ndjson");
        assert_eq!(response.headers()["cache-control"], "no-store");
    }
    let text = response.text().await.unwrap();
    let lines = if status == StatusCode::OK {
        text.lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    } else {
        vec![serde_json::from_str(&text).unwrap()]
    };
    (status, lines, text)
}

fn samples(lines: &[Value]) -> usize {
    lines.iter().filter(|line| line["type"] == "sample").count()
}

/// Operator samples are opt-in per node and per query, and export as
/// versioned JSON lines (a header, the plan, the samples, and a footer with
/// the outcome), live while the query runs and from its record after.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn history_samples_export_as_versioned_json_lines() {
    let directory = tempfile::tempdir().unwrap();
    let mut config = with_history(&directory);
    if let Some(history) = config.history.as_mut() {
        history.samples = Some(SeriesConfig::new(Duration::from_millis(100)));
    }
    let server = Server::start(config).await;
    let submitted = server
        .submit(
            json!({"sql": "SELECT id FROM t WHERE id < 3 ORDER BY id", "history_samples": true}),
        )
        .await;
    let id = submitted["query_id"].as_str().unwrap();
    let (status, result) = server.get(submitted["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{result}");
    history_until(&server, id, "succeeded").await;
    let (status, lines, text) = series(&server, id, "?deltas=true").await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert!(!text.contains(&server._fixture.t), "{text}");
    assert_eq!(lines[0]["type"], "header", "{text}");
    assert_eq!(lines[0]["version"], 6, "{text}");
    assert_eq!(lines[0]["query_id"], id, "{text}");
    assert_eq!(lines[1]["type"], "plan", "{text}");
    assert!(samples(&lines) > 0, "{text}");
    // Each sample reads the process's Lance reads, which only grow; the last
    // comes once the scan of `t` read its fragments.
    let reads = lines
        .iter()
        .filter(|line| line["type"] == "sample")
        .map(|line| line["node"]["lance"]["read_bytes"].as_u64().unwrap())
        .collect::<Vec<_>>();
    assert!(reads.windows(2).all(|pair| pair[0] <= pair[1]), "{text}");
    assert!(reads.last().is_some_and(|&bytes| bytes > 0), "{text}");
    // And what the process's Lance native pools hold.
    assert!(
        lines
            .iter()
            .filter(|line| line["type"] == "sample")
            .all(|line| line["node"]["native_reserved_bytes"].is_u64()),
        "{text}"
    );
    assert!(lines
        .iter()
        .filter(|line| line["type"] == "sample")
        .all(|line| line["deltas"].is_array()));
    let footer = lines.last().unwrap();
    assert_eq!(footer["type"], "footer", "{text}");
    assert_eq!(footer["outcome"], "succeeded", "{text}");

    // A query that did not ask has none; a bad parameter is refused.
    let plain = server.submit(json!({"sql": "SELECT 1"})).await;
    let plain_id = plain["query_id"].as_str().unwrap();
    let (status, _) = server.get(plain["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    history_until(&server, plain_id, "succeeded").await;
    let (status, lines, _) = series(&server, plain_id, "").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(error_code(&lines[0]), "query_not_found");
    let (status, lines, _) = series(&server, id, "?deltas=maybe").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(error_code(&lines[0]), "invalid_request");
    let (status, lines, _) = series(&server, id, "?rates=maybe").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(error_code(&lines[0]), "invalid_request");
    // Rates: from the second sample on, the time since the one before and
    // the node's CPU and Lance read rates over it.
    let (status, lines, text) = series(&server, id, "?rates=true").await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let sampled: Vec<&Value> = lines
        .iter()
        .filter(|line| line["type"] == "sample")
        .collect();
    assert!(sampled
        .iter()
        .all(|line| line["rates"].is_array() && line.get("deltas").is_none()));
    assert!(sampled[0]["elapsed_ms"].is_null() && sampled[0]["node_rates"].is_null());
    // A sample taken less than 10 ms after the one before has none.
    for line in sampled[1..]
        .iter()
        .filter(|line| !line["node_rates"].is_null())
    {
        assert!(line["elapsed_ms"].as_u64().unwrap() >= 10, "{text}");
        assert!(line["node_rates"]["cpu"].as_f64().unwrap() >= 0.0, "{text}");
        assert!(
            line["node_rates"]["lance"]["read_bytes"].as_f64().unwrap() >= 0.0,
            "{text}"
        );
    }

    // While a query runs, its owner exports the samples so far; cancelled,
    // it keeps them.
    let endless = server
        .submit(json!({"sql": ENDLESS, "history_samples": true}))
        .await;
    let endless_id = endless["query_id"].as_str().unwrap();
    let started = Instant::now();
    loop {
        let (status, lines, text) = series(&server, endless_id, "").await;
        assert_eq!(status, StatusCode::OK, "{text}");
        if samples(&lines) >= 2 {
            assert_eq!(lines.last().unwrap()["outcome"], "running", "{text}");
            break;
        }
        assert!(started.elapsed() < Duration::from_secs(10), "{text}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let (status, _) = server.delete(endless["status_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    history_until(&server, endless_id, "cancelled").await;
    let (status, lines, text) = series(&server, endless_id, "").await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert!(samples(&lines) >= 2, "{text}");
    assert_eq!(lines.last().unwrap()["outcome"], "cancelled", "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn history_retains_expiry_and_rejects_bad_pages() {
    let directory = tempfile::tempdir().unwrap();
    let mut config = with_history(&directory);
    config.result_idle_timeout = Duration::from_millis(100);
    let server = Server::start(config).await;
    let submitted = server.submit(json!({"sql": "SELECT 1"})).await;
    let record = history_until(&server, submitted["query_id"].as_str().unwrap(), "expired").await;
    assert_eq!(record["summary"]["error_code"], "query_expired");
    for query in ["limit=0", "limit=101", "cursor=malformed", "unknown=true"] {
        let (status, body) = server.get(&format!("/api/v1/sql/history?{query}")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{query}: {body}");
        assert_eq!(error_code(&body), "invalid_request");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn history_write_failure_prevents_json_and_ndjson_success() {
    for format in ["json", "ndjson"] {
        let directory = tempfile::tempdir().unwrap();
        let server = Server::start(with_history(&directory)).await;
        let submitted = server
            .submit(json!({"sql": "SELECT 1", "format": format}))
            .await;
        let id = submitted["query_id"].as_str().unwrap();
        history_until(&server, id, "succeeded").await;
        server.service.history().unwrap().flush().await.unwrap();
        // The atomic writer must refuse this conflicting temporary path.
        // No query is writing progress now; delivery triggers the next write.
        let temporary = directory.path().join(format!("node-node-a/{id}.tmp"));
        std::fs::create_dir(&temporary).unwrap();
        let response = server
            .client
            .get(server.url(submitted["results_url"].as_str().unwrap()))
            .send()
            .await
            .unwrap();
        if format == "json" {
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                error_code(&response.json().await.unwrap()),
                "history_unavailable"
            );
        } else {
            assert_eq!(response.status(), StatusCode::OK);
            let body = response.text().await.unwrap();
            let records: Vec<Value> = body
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            assert!(
                records.iter().all(|record| record["type"] != "complete"),
                "{body}"
            );
            assert_eq!(records.last().unwrap()["type"], "error", "{body}");
            assert_eq!(error_code(records.last().unwrap()), "history_unavailable");
        }
        let info = server.service.status(id).unwrap();
        assert_eq!(info.state, lance_context_query::service::QueryState::Failed);
        let (status, _) = server.get("/api/v1/sql/ready").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        let (status, body) = server.post(json!({"sql": "SELECT 2"})).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error_code(&body), "history_unavailable");
        std::fs::remove_dir(temporary).unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn submit_status_and_json_results() {
    let server = Server::start(config()).await;
    let sql = "SELECT id, k, v, s, d FROM t WHERE id < $1 ORDER BY id";
    let response = server
        .client
        .post(server.url("/api/v1/sql"))
        .json(&json!({
            "sql": sql,
            "parameters": [{"type": "BIGINT", "value": 300}],
            "timeout_ms": 60000
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    let location = response.headers()["location"].to_str().unwrap().to_string();
    let submitted: Value = response.json().await.unwrap();
    let id = submitted["query_id"].as_str().unwrap();
    assert!(id.starts_with("node-a."), "{id}");
    assert_eq!(location, format!("/api/v1/queries/{id}"));
    assert_eq!(submitted["status_url"], location);
    assert_eq!(
        submitted["results_url"],
        format!("/api/v1/queries/{id}/results")
    );
    assert_eq!(submitted["statement"], "query");
    assert_eq!(submitted["execution"]["requested"], "auto");
    assert_eq!(submitted["execution"]["mode"], "single");
    assert!(submitted["execution"]["reason"].as_str().unwrap().len() > 10);
    assert_eq!(submitted["owner"]["node"], "node-a");
    assert_eq!(submitted["owner"]["instance"], server.service.instance_id());
    assert_eq!(submitted["timeout_ms"], 60000);
    assert_eq!(submitted["format"], "json");
    let fields = submitted["schema"]["fields"].as_array().unwrap();
    let encodings: Vec<_> = fields
        .iter()
        .map(|f| (f["name"].as_str().unwrap(), f["encoding"].as_str().unwrap()))
        .collect();
    assert_eq!(
        encodings,
        [
            ("id", "int-string"),
            ("k", "number"),
            ("v", "number"),
            ("s", "string"),
            ("d", "date")
        ]
    );
    let bindings = submitted["bindings"].as_array().unwrap();
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0]["catalog"], "lance");
    assert_eq!(bindings[0]["schema"], "generic");
    assert_eq!(bindings[0]["table"], "t");
    assert_eq!(bindings[0]["pinned"], false);
    assert!(bindings[0]["version"].as_u64().unwrap() > 1);
    assert!(submitted["estimate"]["fragments"].as_u64().unwrap() > 0);

    let (status, body) = server.get(submitted["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let expected = reference_rows(&sql.replace("$1", "300")).await;
    assert!(expected.len() > 200);
    assert_eq!(body["rows"].as_array().unwrap(), &expected);
    assert_eq!(body["row_count"], expected.len());
    assert_eq!(body["state"], "succeeded");
    assert_eq!(body["results"], "delivered");
    assert_eq!(body["stats"]["rows"], expected.len());
    assert_eq!(body["stats"]["rows_delivered"], expected.len());
    assert!(body["stats"]["execution_ms"].as_f64().is_some());
    assert!(body["stats"]["first_batch_ms"].as_f64().is_some());

    // Results are delivered once and never re-executed.
    let (status, again) = server.get(submitted["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(error_code(&again), "results_consumed");
    let (status, again) = server
        .get(&format!("/api/v1/queries/{id}/results?format=ndjson"))
        .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(error_code(&again), "results_consumed");

    // Status stays available after the handle is reclaimed.
    server.service.run_maintenance();
    assert_eq!(server.service.open_queries(), 0);
    let status = server.status(&submitted).await;
    assert_eq!(status["state"], "succeeded");
    assert_eq!(status["results"], "delivered");
    assert_eq!(status["stats"]["rows_delivered"], expected.len());
    // Cancelling a finished query changes nothing.
    let (code, cancelled) = server.delete(&location).await;
    assert_eq!(code, StatusCode::OK);
    assert_eq!(cancelled["state"], "succeeded");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn requests_override_the_default_catalog_and_schema() {
    let server = Server::start(config()).await;
    let sql = "SELECT k, label FROM \"Exp-1\" ORDER BY k";
    // The server's default schema (generic) has no such table.
    let (status, body) = server.post(json!({"sql": sql})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(error_code(&body), "invalid_sql");

    // rollout."Exp-1" is registered over the dim dataset.
    let qualified = server
        .submit(json!({"sql": "SELECT k, label FROM lance.generic.dim ORDER BY k"}))
        .await;
    let (status, expected) = server.get(qualified["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{expected}");
    assert_eq!(expected["row_count"], 60, "{expected}");

    // An unqualified name resolves in the request's default schema, with or
    // without the (only) catalog named explicitly.
    for request in [
        json!({"sql": sql, "default_schema": "rollout"}),
        json!({"sql": sql, "default_catalog": "lance", "default_schema": "rollout"}),
    ] {
        let submitted = server.submit(request.clone()).await;
        let bindings = submitted["bindings"].as_array().unwrap();
        assert_eq!(bindings.len(), 1, "{submitted}");
        assert_eq!(bindings[0]["catalog"], "lance", "{submitted}");
        assert_eq!(bindings[0]["schema"], "rollout", "{submitted}");
        assert_eq!(bindings[0]["table"], "Exp-1", "{submitted}");
        let (status, body) = server.get(submitted["results_url"].as_str().unwrap()).await;
        assert_eq!(status, StatusCode::OK, "{request}: {body}");
        assert_eq!(body["rows"], expected["rows"], "{request}");
    }

    // A qualified name keeps its own schema whatever the request's default.
    let submitted = server
        .submit(json!({"sql": "SELECT count(*) FROM generic.t", "default_schema": "rollout"}))
        .await;
    assert_eq!(submitted["bindings"][0]["schema"], "generic", "{submitted}");
    let (status, body) = server.get(submitted["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["rows"], json!([[common::live_count().to_string()]]));

    // Another catalog is refused, not ignored.
    let (status, body) = server
        .post(json!({"sql": sql, "default_catalog": "datafusion", "default_schema": "rollout"}))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(error_code(&body), "invalid_request");
}

/// A request may name the codec of its streaming exchanges. A query that
/// runs on one node exchanges nothing, so the codec changes neither its rows
/// nor what it reports.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_standalone_node_accepts_every_exchange_codec() {
    let server = Server::start(config()).await;
    let sql = "SELECT k, count(*) AS n FROM t GROUP BY k ORDER BY k";
    let expected = reference_rows(sql).await;
    for codec in ["lz4", "zstd", "none"] {
        let submitted = server
            .submit(json!({"sql": sql, "exchange_compression": codec}))
            .await;
        assert_eq!(submitted["execution"]["mode"], "single", "{submitted}");
        assert!(
            submitted["execution"]["distribution"]["exchange_compression"].is_null(),
            "{submitted}"
        );
        let (status, body) = server.get(submitted["results_url"].as_str().unwrap()).await;
        assert_eq!(status, StatusCode::OK, "{codec}: {body}");
        assert_eq!(body["rows"].as_array().unwrap(), &expected, "{codec}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ndjson_streams_every_batch_and_ends_with_complete() {
    let server = Server::start(config()).await;
    let sql = "SELECT * FROM t ORDER BY id DESC";
    let submitted = server.submit(json!({"sql": sql, "format": "ndjson"})).await;
    assert_eq!(submitted["format"], "ndjson");
    // Without a format parameter, results use the submitted format.
    let records = server
        .ndjson(submitted["results_url"].as_str().unwrap())
        .await;
    assert_eq!(records[0]["type"], "schema");
    assert_eq!(records[0]["query_id"], submitted["query_id"]);
    assert_eq!(records[0]["schema"], submitted["schema"]);
    let last = records.last().unwrap();
    assert_eq!(last["type"], "complete", "{last}");
    let mut rows = Vec::new();
    for record in &records[1..records.len() - 1] {
        assert_eq!(record["type"], "rows");
        let chunk = record["rows"].as_array().unwrap();
        assert!(!chunk.is_empty() && chunk.len() <= 64);
        rows.extend(chunk.iter().cloned());
    }
    let expected = reference_rows(sql).await;
    assert_eq!(rows, expected, "every row once, in the plan's order");
    assert_eq!(last["row_count"], expected.len());
    assert_eq!(last["stats"]["rows_delivered"], expected.len());
    assert!(records.len() > 10, "many rows records");

    let status = server.status(&submitted).await;
    assert_eq!(status["state"], "succeeded");
    assert_eq!(status["results"], "delivered");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn json_overflow_is_explicit_and_keeps_the_results() {
    let mut config = config();
    config.json_max_rows = 250;
    let server = Server::start(config).await;
    let sql = "SELECT id, s FROM t ORDER BY id";
    let submitted = server.submit(json!({"sql": sql})).await;
    let results = submitted["results_url"].as_str().unwrap();

    let (status, body) = server.get(results).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert_eq!(error_code(&body), "result_too_large");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("format=ndjson"));
    // Nothing was consumed by the rejected read.
    let status = server.status(&submitted).await;
    assert_eq!(status["results"], "pending");
    assert_eq!(status["stats"]["rows_delivered"], 0);

    let records = server.ndjson(&format!("{results}?format=ndjson")).await;
    let rows: Vec<Value> = records
        .iter()
        .filter(|r| r["type"] == "rows")
        .flat_map(|r| r["rows"].as_array().unwrap().clone())
        .collect();
    assert_eq!(rows, reference_rows(sql).await);
    assert_eq!(records.last().unwrap()["type"], "complete");

    // A small result still fits.
    let small = server
        .submit(json!({"sql": "SELECT count(*) AS n FROM t"}))
        .await;
    let (status, body) = server.get(small["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["rows"], json!([[common::live_count().to_string()]]));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn metadata_statements_over_http() {
    let server = Server::start(config()).await;
    for (sql, expected_rows) in [
        ("SHOW TABLES", None),
        (
            "SELECT table_schema, table_name FROM information_schema.tables \
             WHERE table_catalog = 'lance' AND table_schema = 'generic' ORDER BY table_name",
            Some(json!([["generic", "dim"], ["generic", "t"]])),
        ),
        (
            "SELECT column_name, data_type FROM information_schema.columns \
             WHERE table_name = 'dim' ORDER BY ordinal_position",
            Some(json!([
                ["k", "Int32"],
                ["label", "Utf8"],
                ["weight", "Float64"]
            ])),
        ),
    ] {
        let submitted = server.submit(json!({"sql": sql})).await;
        let (status, body) = server.get(submitted["results_url"].as_str().unwrap()).await;
        if sql.contains("information_schema.columns") {
            // The registered table whose dataset is missing makes a full
            // column listing fail explicitly rather than silently omitting it.
            assert_eq!(status, StatusCode::CONFLICT, "{body}");
            assert_eq!(error_code(&body), "source_unavailable");
            continue;
        }
        assert_eq!(status, StatusCode::OK, "{sql}: {body}");
        if let Some(expected) = expected_rows {
            assert_eq!(body["rows"], expected, "{sql}");
        } else {
            assert!(body["row_count"].as_u64().unwrap() >= 3, "{body}");
        }
    }

    let submitted = server
        .submit(json!({"sql": "EXPLAIN SELECT id FROM t WHERE k = 3"}))
        .await;
    assert_eq!(submitted["statement"], "explain");
    // The decision is the explained query's, and so is the estimate.
    let execution = &submitted["execution"];
    assert_eq!(execution["mode"], "single", "{submitted}");
    assert!(
        execution["reason"]
            .as_str()
            .unwrap()
            .contains("no query pool"),
        "{submitted}"
    );
    assert!(execution["estimate"]["scan_rows"].as_u64().unwrap() > 0);
    assert_eq!(submitted["estimate"]["scans"], 1, "{submitted}");
    let (status, body) = server.get(submitted["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    let plans = body["rows"].to_string();
    assert!(plans.contains("LanceScan"), "{plans}");
    let rows = body["rows"].as_array().unwrap();
    let routing = rows.last().unwrap();
    assert_eq!(routing[0], "routing", "{body}");
    let text = routing[1].as_str().unwrap();
    assert!(
        text.starts_with("mode: single (requested: auto)\nreason: auto: no query pool"),
        "{text}"
    );
    assert!(text.contains("\nestimate: "), "{text}");
    assert!(!plans.contains("distributed_plan"), "{plans}");

    let submitted = server
        .submit(json!({"sql": "EXPLAIN ANALYZE SELECT count(*) FROM t"}))
        .await;
    assert_eq!(submitted["statement"], "explain_analyze");
    let (status, body) = server.get(submitted["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK);
    assert!(body["rows"].to_string().contains("output_rows"), "{body}");
    let rows = body["rows"].as_array().unwrap();
    let routing = rows.last().unwrap();
    assert_eq!(routing[0], "routing", "{body}");
    assert!(
        routing[1].as_str().unwrap().starts_with("mode: single"),
        "{body}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn errors_have_stable_codes_and_statuses() {
    let server = Server::start(config()).await;
    for (body, status, code) in [
        (json!({"sql": "SELEC 1"}), 400, "invalid_sql"),
        (json!({"sql": "SELECT nope FROM t"}), 400, "invalid_sql"),
        (
            json!({"sql": "SELECT * FROM no_such_table"}),
            400,
            "invalid_sql",
        ),
        (json!({"sql": "DROP TABLE t"}), 400, "statement_not_allowed"),
        (
            json!({"sql": "SELECT 1; SELECT 2"}),
            400,
            "statement_not_allowed",
        ),
        (
            json!({"sql": "SELECT * FROM t TABLESAMPLE (10 PERCENT)"}),
            400,
            "unsupported_sql",
        ),
        (
            json!({"sql": "SELECT 1", "unknown": true}),
            400,
            "invalid_request",
        ),
        (json!({"query": "SELECT 1"}), 400, "invalid_request"),
        (
            json!({"sql": "SELECT $1", "parameters": [{"type": "INT", "value": "x"}]}),
            400,
            "invalid_request",
        ),
        (
            json!({"sql": "SELECT $1", "parameters": [{"typ": "INT", "value": 1}]}),
            400,
            "invalid_request",
        ),
        (
            json!({"sql": "SELECT $1", "parameters": 7}),
            400,
            "invalid_request",
        ),
        (json!({"sql": "SELECT $1"}), 400, "invalid_request"),
        (
            json!({"sql": "SELECT 1", "execution": "scales"}),
            400,
            "unsupported_mode",
        ),
        (
            json!({"sql": "SELECT 1", "execution": "streaming"}),
            400,
            "unsupported_mode",
        ),
        (
            json!({"sql": "SELECT 1", "execution": "fastest"}),
            400,
            "invalid_request",
        ),
        (
            json!({"sql": "SELECT 1", "exchange_compression": "brotli"}),
            400,
            "invalid_request",
        ),
        (
            json!({"sql": "SELECT 1", "exchange_compression": 3}),
            400,
            "invalid_request",
        ),
        (
            json!({"sql": "SELECT 1", "format": "csv"}),
            400,
            "invalid_request",
        ),
        (
            json!({"sql": "SELECT 1", "timeout_ms": 0}),
            400,
            "invalid_request",
        ),
        (
            json!({"sql": "SELECT 1", "timeout_ms": 100_000_000u64}),
            400,
            "invalid_request",
        ),
        (
            json!({"sql": "SELECT 1", "default_schema": "nope"}),
            400,
            "invalid_request",
        ),
        (
            json!({"sql": "SELECT 1", "versions": [{"table": "t", "version": 1, "x": 1}]}),
            400,
            "invalid_request",
        ),
        (
            json!({"sql": "SELECT count(*) FROM t", "versions": [{"schema": "rollout", "table": "t", "version": 1}]}),
            400,
            "invalid_request",
        ),
        (
            json!({"sql": "SELECT * FROM rollout.missing"}),
            409,
            "source_unavailable",
        ),
    ] {
        let (actual, response) = server.post(body.clone()).await;
        assert_eq!(actual.as_u16(), status, "{body}: {response}");
        assert_eq!(error_code(&response), code, "{body}: {response}");
        assert!(!response["error"]["message"].as_str().unwrap().is_empty());
    }
    // Failed submissions create no queries.
    assert_eq!(server.service.open_queries(), 0);

    // Bodies that are not JSON.
    let response = server
        .client
        .post(server.url("/api/v1/sql"))
        .header("content-type", "text/plain")
        .body("SELECT 1")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let response = server
        .client
        .post(server.url("/api/v1/sql"))
        .header("content-type", "application/json")
        .body("{not json")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: Value = response.json().await.unwrap();
    assert_eq!(error_code(&body), "invalid_request");

    // Unknown, malformed and foreign query ids.
    let instance = server.service.instance_id().to_string();
    let token = "0123456789abcdef0123456789abcdef";
    for (path, status, code) in [
        ("/api/v1/queries/nope".to_string(), 404, "query_not_found"),
        (
            format!("/api/v1/queries/node-a.{instance}.{token}"),
            404,
            "query_not_found",
        ),
        (
            format!("/api/v1/queries/node-a.{instance}.{token}/results"),
            404,
            "query_not_found",
        ),
        (
            format!("/api/v1/queries/node-a.0123456789ab.{token}"),
            410,
            "owner_lost",
        ),
        (
            format!("/api/v1/queries/node-a.0123456789ab.{token}/results"),
            410,
            "owner_lost",
        ),
        (
            format!("/api/v1/queries/node-b.{instance}.{token}"),
            502,
            "owner_unreachable",
        ),
    ] {
        let (actual, body) = server.get(&path).await;
        assert_eq!(actual.as_u16(), status, "{path}: {body}");
        assert_eq!(error_code(&body), code, "{path}");
    }
    let (status, body) = server
        .delete(&format!("/api/v1/queries/node-a.0123456789ab.{token}"))
        .await;
    assert_eq!(status.as_u16(), 410);
    assert_eq!(error_code(&body), "owner_lost");

    // An invalid results format.
    let submitted = server.submit(json!({"sql": "SELECT 1"})).await;
    let (status, body) = server
        .get(&format!(
            "{}?format=csv",
            submitted["results_url"].as_str().unwrap()
        ))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(error_code(&body), "invalid_request");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_stops_execution_and_discards_results() {
    let server = Server::start(config()).await;
    let submitted = server.submit(json!({"sql": ENDLESS})).await;
    // The query runs until its result buffer fills, then waits for a reader.
    server
        .wait_for(&submitted, |s| {
            s["state"] == "running" && s["stats"]["rows"].as_u64() > Some(0)
        })
        .await;
    assert_eq!(server.service.running_queries(), 1);

    let (status, cancelled) = server
        .delete(submitted["status_url"].as_str().unwrap())
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cancelled["state"], "cancelled");
    assert_eq!(cancelled["results"], "discarded");
    assert_eq!(cancelled["error"]["code"], "cancelled");
    let (status, body) = server.get(submitted["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(error_code(&body), "cancelled");

    // Execution stopped and released its slot and handle.
    let start = Instant::now();
    while server.service.running_queries() > 0 || server.service.open_queries() > 0 {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "query did not stop"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    // Cancelling again is harmless.
    let (status, again) = server
        .delete(submitted["status_url"].as_str().unwrap())
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(again["state"], "cancelled");
}

/// Far too many rows to finish, and none to return. A cross join returns a
/// batch for each row of its build side without reading a new batch, so the
/// query's tasks reach none of DataFusion's own yield points.
const MULTIPLYING: &str =
    "SELECT count(*) FROM t a, t b, t c, t d WHERE a.id + b.id + c.id + d.id < 0";

/// The tasks alive on the service's query runtime.
fn query_tasks(server: &Server) -> usize {
    server
        .service
        .runtime()
        .handle()
        .metrics()
        .num_alive_tasks()
}

/// Wait until the service runs no query and holds no open one, and its query
/// runtime runs no more tasks than it did before the query (`before`). The
/// service counts a query as stopped once its driver drops the result
/// stream; the partition tasks of the stream stop at their next yield.
async fn wait_until_stopped(server: &Server, before: usize) {
    let start = Instant::now();
    while server.service.running_queries() > 0
        || server.service.open_queries() > 0
        || query_tasks(server) > before
    {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "query did not stop: {} tasks on the query runtime, {before} before it",
            query_tasks(server)
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_stops_a_query_whose_joins_multiply_rows() {
    let server = Server::start(config()).await;
    let before = query_tasks(&server);
    let submitted = server.submit(json!({"sql": MULTIPLYING})).await;
    server
        .wait_for(&submitted, |s| s["state"] == "running")
        .await;
    // Its tasks take both threads of the query runtime.
    tokio::time::sleep(Duration::from_millis(500)).await;
    let (status, cancelled) = server
        .delete(submitted["status_url"].as_str().unwrap())
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cancelled["state"], "cancelled");
    // Execution stopped and released its slot, its handle and its tasks.
    wait_until_stopped(&server, before).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_deadline_stops_a_query_whose_joins_multiply_rows() {
    let server = Server::start(config()).await;
    let before = query_tasks(&server);
    let submitted = server
        .submit(json!({"sql": MULTIPLYING, "timeout_ms": 1000}))
        .await;
    let status = server
        .wait_for(&submitted, |s| {
            s["state"] != "queued" && s["state"] != "running"
        })
        .await;
    assert_eq!(status["state"], "failed", "{status}");
    assert_eq!(status["error"]["code"], "deadline_exceeded", "{status}");
    wait_until_stopped(&server, before).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_disconnected_stream_cancels_the_query() {
    let server = Server::start(config()).await;
    let submitted = server
        .submit(json!({"sql": ENDLESS, "format": "ndjson"}))
        .await;
    let response = server
        .client
        .get(server.url(submitted["results_url"].as_str().unwrap()))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.bytes_stream();
    let first = body.next().await.unwrap().unwrap();
    assert!(first.starts_with(b"{\"type\":\"schema\""));
    drop(body);

    let status = server
        .wait_for(&submitted, |s| s["state"] != "running")
        .await;
    assert_eq!(status["state"], "cancelled", "{status}");
    assert_eq!(status["results"], "discarded");
    assert!(status["error"]["message"]
        .as_str()
        .unwrap()
        .contains("disconnected"));
    let start = Instant::now();
    while server.service.running_queries() > 0 {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "query did not stop"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_that_fails_ends_with_an_error_record() {
    let server = Server::start(config()).await;
    let submitted = server
        .submit(json!({"sql": ENDLESS, "format": "ndjson", "timeout_ms": 400}))
        .await;
    let records = server
        .ndjson(submitted["results_url"].as_str().unwrap())
        .await;
    let last = records.last().unwrap();
    assert_eq!(last["type"], "error", "{last}");
    assert_eq!(last["error"]["code"], "deadline_exceeded");
    let rows: u64 = records
        .iter()
        .filter(|r| r["type"] == "rows")
        .map(|r| r["rows"].as_array().unwrap().len() as u64)
        .sum();
    assert_eq!(last["row_count"], rows);
    assert!(rows > 0);
    let status = server.status(&submitted).await;
    assert_eq!(status["state"], "failed");
    assert_eq!(status["error"]["code"], "deadline_exceeded");
}

/// Bound on each step of a streaming test that would otherwise wait forever:
/// generous, so that only a hang trips it.
const STEP_LIMIT: Duration = Duration::from_secs(60);

/// Run one step of a streaming test, failing with the query's status as the
/// service reports it (not over HTTP, which may be what is stuck) if the step
/// does not finish within [`STEP_LIMIT`].
async fn within<T>(
    server: &Server,
    submitted: &Value,
    step: &str,
    work: impl std::future::Future<Output = T>,
) -> T {
    match tokio::time::timeout(STEP_LIMIT, work).await {
        Ok(output) => output,
        Err(_) => {
            let id = submitted["query_id"].as_str().unwrap();
            let status = match server.service.status(id) {
                Ok(info) => serde_json::to_string(&info).unwrap(),
                Err(error) => format!("{error:?}"),
            };
            panic!("{step} did not finish within {STEP_LIMIT:?}; the service reports {status}")
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_its_reader_stalls_fails_at_the_deadline() {
    let server = Server::start(config()).await;
    let submitted = server
        .submit(json!({"sql": ENDLESS, "format": "ndjson", "timeout_ms": 400}))
        .await;
    // The stream has a client of its own, so that the status requests below
    // cannot wait behind it. hyper 1.10 can leave a connection marked ready
    // while a response is still arriving on it (hyperium/hyper#4207); the
    // pooled client then lends that connection to the next request, which is
    // written only once the response has been read: here never, since this
    // test reads the stream only after the status shows the query failed.
    let reader = reqwest::Client::new();
    let response = within(
        &server,
        &submitted,
        "the results request",
        reader
            .get(server.url(submitted["results_url"].as_str().unwrap()))
            .send(),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.bytes_stream();
    let mut text = within(&server, &submitted, "the first record", body.next())
        .await
        .unwrap()
        .unwrap()
        .to_vec();
    assert!(text.starts_with(b"{\"type\":\"schema\""));

    // The client stays connected but stops reading. Whether the deadline
    // finds the stream waiting on the client or on the query, the query
    // fails with the deadline (it is not reported as cancelled). The schema
    // can arrive before the query starts running, so wait for it to end
    // rather than to leave running.
    let status = within(
        &server,
        &submitted,
        "the query's end",
        server.wait_for(&submitted, |s| {
            !matches!(s["state"].as_str(), Some("queued" | "running"))
        }),
    )
    .await;
    assert_eq!(status["state"], "failed", "{status}");
    assert_eq!(status["error"]["code"], "deadline_exceeded");
    assert_eq!(status["results"], "discarded");

    // Reading again delivers what was sent and a final record that agrees
    // with the status.
    within(&server, &submitted, "the rest of the stream", async {
        while let Some(chunk) = body.next().await {
            text.extend_from_slice(&chunk.unwrap());
        }
    })
    .await;
    let records: Vec<Value> = text
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice(line).unwrap())
        .collect();
    let last = records.last().unwrap();
    assert_eq!(last["type"], "error", "{last}");
    assert_eq!(last["error"]["code"], "deadline_exceeded");
    let rows: u64 = records
        .iter()
        .filter(|r| r["type"] == "rows")
        .map(|r| r["rows"].as_array().unwrap().len() as u64)
        .sum();
    assert_eq!(last["row_count"], rows);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deadlines_and_idle_results_are_enforced() {
    let mut config = config();
    config.result_idle_timeout = Duration::from_millis(300);
    let server = Server::start(config).await;

    // A deadline that passes while nobody reads the results.
    let late = server
        .submit(json!({"sql": ENDLESS, "timeout_ms": 250}))
        .await;
    let status = server.wait_for(&late, |s| s["state"] == "failed").await;
    assert_eq!(status["error"]["code"], "deadline_exceeded");
    let (code, body) = server.get(late["results_url"].as_str().unwrap()).await;
    assert_eq!(code, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(error_code(&body), "deadline_exceeded");

    // A JSON read that is still waiting when the deadline passes.
    let waiting = server
        .submit(json!({"sql": ENDLESS, "timeout_ms": 300}))
        .await;
    let (code, body) = server.get(waiting["results_url"].as_str().unwrap()).await;
    assert!(
        code == StatusCode::GATEWAY_TIMEOUT || code == StatusCode::UNPROCESSABLE_ENTITY,
        "{code}: {body}"
    );

    // Results nobody fetches or polls for are reclaimed.
    let idle = server.submit(json!({"sql": "SELECT 1"})).await;
    tokio::time::sleep(Duration::from_millis(800)).await;
    let (code, body) = server.get(idle["results_url"].as_str().unwrap()).await;
    assert_eq!(code, StatusCode::GONE, "{body}");
    assert_eq!(error_code(&body), "query_expired");
    let status = server.status(&idle).await;
    assert_eq!(status["state"], "expired");
    assert_eq!(status["results"], "discarded");
    let start = Instant::now();
    while server.service.open_queries() > 0 {
        assert!(start.elapsed() < Duration::from_secs(10));
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admission_limits_reject_instead_of_queueing_without_bound() {
    let mut config = config();
    config.max_running_queries = 1;
    config.max_queued_queries = 1;
    let server = Server::start(config).await;

    // One running query, one queued, and the next is rejected.
    let first = server.submit(json!({"sql": ENDLESS})).await;
    server.wait_for(&first, |s| s["state"] == "running").await;
    let second = server.submit(json!({"sql": ENDLESS})).await;
    assert_eq!(second["state"], "queued");
    let response = server
        .client
        .post(server.url("/api/v1/sql"))
        .json(&json!({"sql": ENDLESS}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.headers()["retry-after"], "1");
    let body: Value = response.json().await.unwrap();
    assert_eq!(error_code(&body), "overloaded");

    // Cancelling the running query lets the queued one run.
    server.delete(first["status_url"].as_str().unwrap()).await;
    let status = server.wait_for(&second, |s| s["state"] == "running").await;
    assert!(status["stats"]["queued_ms"].as_f64().unwrap() > 0.0);
    server.delete(second["status_url"].as_str().unwrap()).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unread_results_count_against_the_open_query_limit() {
    let mut config = config();
    config.max_open_queries = 2;
    let server = Server::start(config).await;

    let first = server.submit(json!({"sql": "SELECT 1"})).await;
    let second = server.submit(json!({"sql": "SELECT 2"})).await;
    server.wait_for(&first, |s| s["state"] == "succeeded").await;
    server
        .wait_for(&second, |s| s["state"] == "succeeded")
        .await;
    let (status, body) = server.post(json!({"sql": "SELECT 3"})).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(error_code(&body), "overloaded");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("open queries"));

    // Reading the results releases the slot.
    let (status, body) = server.get(first["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["rows"], json!([["1"]]));
    let third = server.submit(json!({"sql": "SELECT 3"})).await;
    assert_eq!(third["state"], "queued");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_cancels_open_queries_and_rejects_new_ones() {
    let server = Server::start(config()).await;
    let running = server.submit(json!({"sql": ENDLESS})).await;
    server.wait_for(&running, |s| s["state"] == "running").await;
    server.service.shutdown();
    let status = server.status(&running).await;
    assert_eq!(status["state"], "cancelled");
    assert_eq!(status["error"]["code"], "shutting_down");
    let (code, body) = server.post(json!({"sql": "SELECT 1"})).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(error_code(&body), "shutting_down");
}

/// Drain `server`'s service for `timeout` in the background, returning how
/// long the drain took, once the node is draining.
async fn start_drain(server: &Server, timeout: Duration) -> tokio::task::JoinHandle<Duration> {
    let service = server.service.clone();
    let drain = tokio::spawn(async move {
        let started = Instant::now();
        service.drain(timeout).await;
        started.elapsed()
    });
    let start = Instant::now();
    while server.service.state() == NodeState::Ready {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "the drain never began"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    drain
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_draining_node_serves_its_open_queries_then_cancels_the_rest() {
    let server = Server::start(config()).await;
    let (status, ready) = server.get("/api/v1/sql/ready").await;
    assert_eq!(status, StatusCode::OK, "{ready}");
    assert_eq!(ready["state"], "ready");
    assert_eq!(ready["node_id"], "node-a");
    // A query whose results nobody has read yet, and one that runs until it
    // is cancelled.
    let finished = server
        .submit(json!({"sql": "SELECT id FROM t WHERE id < 5"}))
        .await;
    server
        .wait_for(&finished, |s| s["state"] == "succeeded")
        .await;
    let running = server.submit(json!({"sql": ENDLESS})).await;
    server.wait_for(&running, |s| s["state"] == "running").await;

    let drain = start_drain(&server, Duration::from_secs(2)).await;
    // Load balancers see the node is not ready, and new queries are refused.
    let (status, ready) = server.get("/api/v1/sql/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{ready}");
    assert_eq!(ready["state"], "draining");
    let (code, body) = server.post(json!({"sql": "SELECT 1"})).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(error_code(&body), "shutting_down");
    // Open queries go on: results can be read, and execution continues.
    let (status, body) = server.get(finished["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // The fixture deletes id 0.
    assert_eq!(body["rows"], json!([["1"], ["2"], ["3"], ["4"]]), "{body}");
    assert_eq!(server.status(&running).await["state"], "running");

    // At the deadline, what is still open is cancelled.
    let drained = drain.await.unwrap();
    assert!(drained >= Duration::from_secs(2), "{drained:?}");
    let status = server.status(&running).await;
    assert_eq!(status["state"], "cancelled", "{status}");
    assert_eq!(status["error"]["code"], "shutting_down");
    let (status, ready) = server.get("/api/v1/sql/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(ready["state"], "stopped");
    assert_eq!(server.service.state(), NodeState::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_drain_ends_once_no_query_is_open() {
    let server = Server::start(config()).await;
    let submitted = server
        .submit(json!({"sql": "SELECT id FROM t WHERE id < 5"}))
        .await;
    server
        .wait_for(&submitted, |s| s["state"] == "succeeded")
        .await;
    let drain = start_drain(&server, Duration::from_secs(600)).await;
    assert!(
        !drain.is_finished(),
        "unread results keep the drain waiting"
    );
    // Reading the last open query's results ends the drain.
    let (status, body) = server.get(submitted["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let drained = tokio::time::timeout(Duration::from_secs(60), drain)
        .await
        .expect("the drain ends once no query is open")
        .unwrap();
    assert!(drained < Duration::from_secs(60), "{drained:?}");
    assert_eq!(server.service.state(), NodeState::Stopped);
    assert_eq!(server.status(&submitted).await["state"], "succeeded");
    // Draining a stopped node does nothing more.
    server.service.drain(Duration::from_secs(600)).await;
    assert_eq!(server.service.state(), NodeState::Stopped);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn typed_values_round_trip_through_json() {
    let server = Server::start(config()).await;
    let submitted = server
        .submit(json!({
            "sql": "SELECT $big AS big, $dec AS dec, $ts AS ts, $bin AS bin, \
                    CAST(1.5 AS DOUBLE) / 0 AS inf, $txt AS txt, NULL AS nothing, \
                    [1, 2] AS list, named_struct('a', 1, 'b', 'x') AS obj",
            "parameters": {
                "big": {"type": "BIGINT", "value": "9007199254740993"},
                "dec": {"type": "DECIMAL(12, 3)", "value": "-12.345"},
                "ts": {"type": "Timestamp(µs, \"+00:00\")", "value": "2024-02-29T12:34:56.789012Z"},
                "bin": {"type": "BYTEA", "value": "AAH/"},
                "txt": {"type": "VARCHAR", "value": "line\nbreak \"quoted\" é"}
            }
        }))
        .await;
    let (status, body) = server.get(submitted["results_url"].as_str().unwrap()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["rows"],
        json!([[
            "9007199254740993",
            "-12.345",
            "2024-02-29T12:34:56.789012Z",
            "AAH/",
            "Infinity",
            "line\nbreak \"quoted\" é",
            null,
            ["1", "2"],
            {"a": "1", "b": "x"}
        ]])
    );
    let encodings: Vec<_> = body["schema"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["encoding"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        encodings,
        [
            "int-string",
            "decimal-string",
            "timestamp",
            "base64",
            "number",
            "string",
            "null",
            "array",
            "object"
        ]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn heavy_queries_leave_slots_to_interactive_ones() {
    // Endless queries: a series alone, and the series joined to every row of
    // `t`, estimated far longer. The threshold between the classes is set
    // between their estimates.
    const HEAVY: &str =
        "SELECT t.id, g.value FROM t CROSS JOIN generate_series(1, 1000000000000) g";
    let estimated = |submitted: &Value| {
        let execution = &submitted["execution"];
        execution["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .find(|candidate| candidate["mode"] == execution["mode"])
            .unwrap()["seconds"]
            .as_f64()
            .unwrap()
    };
    let probe = Server::start(config()).await;
    let mut seconds = Vec::new();
    for sql in [ENDLESS, HEAVY] {
        let submitted = probe.submit(json!({"sql": sql})).await;
        seconds.push(estimated(&submitted));
        probe
            .delete(submitted["status_url"].as_str().unwrap())
            .await;
    }
    assert!(seconds[0] < seconds[1], "{seconds:?}");
    drop(probe);

    let mut config = config();
    config.max_running_queries = 2;
    config.interactive_slots = 1;
    config.interactive_max_estimated_seconds = (seconds[0] * seconds[1]).sqrt();
    let server = Server::start(config).await;
    let first = server.submit(json!({"sql": HEAVY})).await;
    assert_eq!(first["execution"]["admission"]["class"], "heavy", "{first}");
    server.wait_for(&first, |s| s["state"] == "running").await;
    // The second slot is left to interactive queries.
    let second = server.submit(json!({"sql": HEAVY})).await;
    let quick = server.submit(json!({"sql": ENDLESS})).await;
    assert_eq!(
        quick["execution"]["admission"]["class"], "interactive",
        "{quick}"
    );
    server.wait_for(&quick, |s| s["state"] == "running").await;
    assert_eq!(server.status(&second).await["state"], "queued");
    assert_eq!(server.service.queued_queries(), [0, 1]);
    // When the running heavy query ends, the waiting one runs.
    server.delete(first["status_url"].as_str().unwrap()).await;
    let status = server.wait_for(&second, |s| s["state"] == "running").await;
    assert!(status["stats"]["queued_ms"].as_f64().unwrap() > 0.0);
    assert_eq!(server.service.queued_queries(), [0, 0]);
    for query in [&second, &quick] {
        server.delete(query["status_url"].as_str().unwrap()).await;
    }
}

// ---------------------------------------------------------------- replayable results

const ORDERED_IDS: &str = "SELECT id FROM t ORDER BY id";

fn with_spool(directory: &TempDir, change: impl FnOnce(&mut ResultSpoolConfig)) -> ServiceConfig {
    let mut config = config();
    let mut spool = ResultSpoolConfig::new(directory.path(), 64 << 20);
    change(&mut spool);
    config.result_spool = Some(spool);
    config
}

/// Files left in the spool directories of every process of `node-a`.
fn spooled_files(directory: &TempDir) -> usize {
    walk(&directory.path().join("node-a"))
}

fn walk(path: &std::path::Path) -> usize {
    match std::fs::read_dir(path) {
        Ok(entries) => entries
            .map(|entry| {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(&path)
                } else {
                    1
                }
            })
            .sum(),
        Err(_) => 0,
    }
}

/// Wait until no spool file is left and the node holds no spooled bytes:
/// a discarded result's files go once its query retired and its last
/// reader stopped.
async fn spool_emptied(server: &Server, directory: &TempDir) {
    let start = Instant::now();
    loop {
        let held = server.service.result_spool().unwrap();
        if spooled_files(directory) == 0 && held.bytes == 0 && held.results == 0 {
            return;
        }
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "the spool still holds {held:?} and {} files",
            spooled_files(directory)
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// Wait until the query's replayable result is committed.
async fn committed(server: &Server, submitted: &Value) -> Value {
    server
        .wait_for(submitted, |s| s["replay"]["state"] == "committed")
        .await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn replayable_results_are_read_again_from_any_row() {
    let spool = tempfile::tempdir().unwrap();
    let mut config = with_spool(&spool, |_| {});
    // One open query at a time: a committed result holds no open slot.
    config.max_open_queries = 1;
    let server = Server::start(config).await;
    let expected = reference_rows(ORDERED_IDS).await;
    let total = expected.len();
    let submitted = server
        .submit(json!({"sql": ORDERED_IDS, "replayable": true}))
        .await;
    let status = committed(&server, &submitted).await;
    assert_eq!(status["state"], "succeeded");
    assert_eq!(status["results"], "spooled");
    assert_eq!(status["replay"]["rows"], total);
    assert!(status["replay"]["expires_at"].is_string(), "{status}");
    assert_eq!(server.service.open_queries(), 0);
    let other = server.submit(json!({"sql": "SELECT 1"})).await;
    let (code, _) = server.get(other["results_url"].as_str().unwrap()).await;
    assert_eq!(code, StatusCode::OK);

    let results = submitted["results_url"].as_str().unwrap();
    // JSON, as often as asked.
    for _ in 0..2 {
        let (code, body) = server.get(results).await;
        assert_eq!(code, StatusCode::OK, "{body}");
        assert_eq!(body["rows"].as_array().unwrap(), &expected);
        assert_eq!(
            (body["offset"].as_u64(), body["row_count"].as_u64()),
            (Some(0), Some(total as u64))
        );
        assert!(body.get("next_offset").is_none(), "{body}");
        assert_eq!(body["results"], "spooled");
    }
    // NDJSON from the start and from a row in the middle.
    for offset in [0, 437] {
        let records = server
            .ndjson(&format!("{results}?format=ndjson&offset={offset}"))
            .await;
        assert_eq!(records[0]["type"], "schema");
        assert_eq!(records[0]["offset"], offset);
        let rows: Vec<Value> = records[1..records.len() - 1]
            .iter()
            .flat_map(|record| record["rows"].as_array().unwrap().clone())
            .collect();
        assert_eq!(rows, expected[offset..]);
        let last = records.last().unwrap();
        assert_eq!(last["type"], "complete", "{last}");
        assert_eq!(last["row_count"], total - offset);
    }
    // JSON pages.
    let mut paged = Vec::new();
    let mut offset = 0;
    let mut pages = 0;
    loop {
        let (code, page) = server
            .get(&format!("{results}?offset={offset}&limit=100"))
            .await;
        assert_eq!(code, StatusCode::OK, "{page}");
        assert_eq!(page["offset"], offset);
        let rows = page["rows"].as_array().unwrap();
        assert!(rows.len() <= 100);
        paged.extend(rows.iter().cloned());
        pages += 1;
        match page["next_offset"].as_u64() {
            Some(next) => {
                assert_eq!(rows.len(), 100);
                assert_eq!(next, offset + 100);
                offset = next;
            }
            None => break,
        }
    }
    assert_eq!(paged, expected);
    assert_eq!(pages, total.div_ceil(100));
    // The end of the result is an empty read; past it is an error.
    let (code, end) = server.get(&format!("{results}?offset={total}")).await;
    assert_eq!(code, StatusCode::OK, "{end}");
    assert_eq!(end["row_count"], 0);
    let (code, past) = server.get(&format!("{results}?offset={}", total + 1)).await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{past}");
    assert_eq!(error_code(&past), "invalid_request");

    let (_, pool) = server.get("/api/v1/sql/pool").await;
    assert_eq!(pool["result_spool"]["results"], 1, "{pool}");
    assert!(pool["result_spool"]["bytes"].as_u64() > Some(0), "{pool}");
    assert!(spooled_files(&spool) >= 2);

    // Deleting the result ends it, and the query keeps its success.
    let (code, deleted) = server
        .delete(submitted["status_url"].as_str().unwrap())
        .await;
    assert_eq!(code, StatusCode::OK, "{deleted}");
    assert_eq!(deleted["state"], "succeeded");
    assert_eq!(deleted["results"], "discarded");
    assert_eq!(deleted["replay"]["state"], "discarded");
    assert_eq!(
        deleted["replay"]["error"]["code"], "query_expired",
        "{deleted}"
    );
    let (code, gone) = server.get(results).await;
    assert_eq!(code, StatusCode::GONE, "{gone}");
    assert_eq!(error_code(&gone), "query_expired");
    spool_emptied(&server, &spool).await;
    // The retired query still says why its result is gone.
    let status = server.status(&submitted).await;
    assert_eq!(
        (&status["state"], &status["results"]),
        (&json!("succeeded"), &json!("discarded"))
    );
    let (code, gone) = server.get(results).await;
    assert_eq!(code, StatusCode::GONE, "{gone}");
    assert!(gone["error"]["message"]
        .as_str()
        .unwrap()
        .contains("deleted by request"));
    let (code, _) = server
        .delete(submitted["status_url"].as_str().unwrap())
        .await;
    assert_eq!(code, StatusCode::OK);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replayable_result_over_the_json_bounds_is_read_in_pages() {
    let spool = tempfile::tempdir().unwrap();
    let mut config = with_spool(&spool, |_| {});
    config.json_max_rows = 100;
    let server = Server::start(config).await;
    let expected = reference_rows(ORDERED_IDS).await;
    assert!(expected.len() > 100);
    let submitted = server
        .submit(json!({"sql": ORDERED_IDS, "replayable": true}))
        .await;
    committed(&server, &submitted).await;
    let results = submitted["results_url"].as_str().unwrap();
    let (code, body) = server.get(results).await;
    assert_eq!(code, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert_eq!(error_code(&body), "result_too_large");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("in pages with limit"));
    // Pages up to the JSON bound read the whole result, and a page past it
    // is refused.
    let mut rows = Vec::new();
    let mut next = Some(0);
    while let Some(offset) = next {
        let (code, page) = server
            .get(&format!("{results}?offset={offset}&limit=100"))
            .await;
        assert_eq!(code, StatusCode::OK, "{page}");
        rows.extend(page["rows"].as_array().unwrap().iter().cloned());
        next = page["next_offset"].as_u64();
    }
    assert_eq!(rows, expected);
    let (code, body) = server.get(&format!("{results}?limit=101")).await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{body}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn readers_follow_a_replayable_query_until_it_ends() {
    // A thousand rows at once, then a sum that does not finish.
    const STALLS: &str = "SELECT value FROM generate_series(1, 1000) \
         UNION ALL SELECT sum(value) FROM generate_series(1, 1000000000000)";
    let spool = tempfile::tempdir().unwrap();
    // Room for the thousand rows, not for ENDLESS.
    let server = Server::start(with_spool(&spool, |spool| {
        spool.max_query_bytes = 256 << 10;
    }))
    .await;
    let submitted = server
        .submit(json!({"sql": STALLS, "replayable": true, "format": "ndjson"}))
        .await;
    let status = server
        .wait_for(&submitted, |s| s["replay"]["rows"] == 1000)
        .await;
    assert_eq!(status["state"], "running");
    assert_eq!(status["replay"]["state"], "writing");
    // Readers follow the result while it is written, from any row.
    let results = submitted["results_url"].as_str().unwrap();
    let mut readers = Vec::new();
    for offset in [0u64, 600] {
        let response = server
            .client
            .get(server.url(&format!("{results}?offset={offset}")))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        readers.push((
            offset,
            tokio::spawn(async move { response.text().await.unwrap() }),
        ));
    }
    // Cancelling the query ends them once they read what was written.
    let (code, cancelled) = server
        .delete(submitted["status_url"].as_str().unwrap())
        .await;
    assert_eq!(code, StatusCode::OK, "{cancelled}");
    assert_eq!(cancelled["state"], "cancelled");
    assert_eq!(cancelled["results"], "discarded");
    for (offset, reader) in readers {
        let text = tokio::time::timeout(Duration::from_secs(30), reader)
            .await
            .expect("the read ends with the query")
            .unwrap();
        let records: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(records[0]["type"], "schema");
        assert_eq!(records[0]["offset"], offset);
        let rows: usize = records[1..records.len() - 1]
            .iter()
            .map(|record| record["rows"].as_array().unwrap().len())
            .sum();
        assert_eq!(rows as u64, 1000 - offset);
        let last = records.last().unwrap();
        assert_eq!(last["type"], "error", "{last}");
        assert_eq!(last["error"]["code"], "cancelled", "{last}");
        assert_eq!(last["row_count"], 1000 - offset);
    }
    let (code, body) = server.get(results).await;
    assert_eq!(code, StatusCode::CONFLICT, "{body}");
    assert_eq!(error_code(&body), "cancelled");
    spool_emptied(&server, &spool).await;

    // A result that outgrows the query's share of the spool fails the query.
    let submitted = server
        .submit(json!({"sql": ENDLESS, "replayable": true}))
        .await;
    // The query fails before its spool does.
    let status = server
        .wait_for(&submitted, |s| {
            s["state"] == "failed" && s["replay"]["state"] == "failed"
        })
        .await;
    assert_eq!(status["results"], "discarded");
    assert_eq!(status["error"]["code"], "resources_exhausted", "{status}");
    assert!(status["error"]["message"]
        .as_str()
        .unwrap()
        .contains("SQL_RESULT_SPOOL_QUERY_BYTES"));
    assert!(
        status["replay"]["bytes"].as_u64() <= Some(256 << 10),
        "{status}"
    );
    let (code, body) = server.get(submitted["results_url"].as_str().unwrap()).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(error_code(&body), "resources_exhausted");
    spool_emptied(&server, &spool).await;
    assert_eq!(server.service.open_queries(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn replayable_results_expire_and_go_with_the_node() {
    let spool = tempfile::tempdir().unwrap();
    let server = Server::start(with_spool(&spool, |spool| {
        spool.ttl = Duration::from_millis(400);
    }))
    .await;
    let submitted = server
        .submit(json!({"sql": ORDERED_IDS, "replayable": true}))
        .await;
    // The result may be committed and expire between two polls.
    let status = server
        .wait_for(&submitted, |s| s["results"] == "discarded")
        .await;
    assert_eq!(status["state"], "succeeded");
    assert_eq!(
        status["replay"]["error"]["code"], "query_expired",
        "{status}"
    );
    let (code, body) = server.get(submitted["results_url"].as_str().unwrap()).await;
    assert_eq!(code, StatusCode::GONE, "{body}");
    assert_eq!(error_code(&body), "query_expired");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("expired"));
    spool_emptied(&server, &spool).await;
    drop(server);

    // A stopping node discards the results it holds.
    let spool = tempfile::tempdir().unwrap();
    let server = Server::start(with_spool(&spool, |_| {})).await;
    let submitted = server
        .submit(json!({"sql": ORDERED_IDS, "replayable": true}))
        .await;
    committed(&server, &submitted).await;
    assert!(spooled_files(&spool) >= 2);
    server.service.shutdown();
    for _ in 0..2 {
        let (code, body) = server.get(submitted["results_url"].as_str().unwrap()).await;
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert_eq!(error_code(&body), "shutting_down");
        // Before and after the query retires.
        spool_emptied(&server, &spool).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn offsets_and_pages_need_replayable_results() {
    // A node without a spool refuses replayable queries.
    let server = Server::start(config()).await;
    let (code, body) = server
        .post(json!({"sql": "SELECT 1", "replayable": true}))
        .await;
    assert_eq!(code, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("SQL_RESULT_SPOOL_DIR"));
    drop(server);

    let spool = tempfile::tempdir().unwrap();
    let server = Server::start(with_spool(&spool, |_| {})).await;
    let submitted = server.submit(json!({"sql": ORDERED_IDS})).await;
    let results = submitted["results_url"].as_str().unwrap();
    for query in ["offset=1", "offset=0", "limit=10", "format=ndjson&offset=0"] {
        let (code, body) = server.get(&format!("{results}?{query}")).await;
        assert_eq!(code, StatusCode::BAD_REQUEST, "{query}: {body}");
        assert_eq!(error_code(&body), "invalid_request", "{query}");
    }
    // The refused requests left the results to read once.
    let (code, body) = server.get(results).await;
    assert_eq!(code, StatusCode::OK, "{body}");
    assert!(body.get("offset").is_none());

    let submitted = server
        .submit(json!({"sql": ORDERED_IDS, "replayable": true}))
        .await;
    committed(&server, &submitted).await;
    let results = submitted["results_url"].as_str().unwrap();
    for query in [
        "limit=0",
        "limit=100001",
        "format=ndjson&limit=10",
        "offset=-1",
    ] {
        let (code, body) = server.get(&format!("{results}?{query}")).await;
        assert_eq!(code, StatusCode::BAD_REQUEST, "{query}: {body}");
    }
}
