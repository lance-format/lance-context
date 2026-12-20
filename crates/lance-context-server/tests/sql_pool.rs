//! Two `lance-context-server` processes form a SQL query pool over a shared
//! data directory (and a shared intermediate directory for staged
//! execution). Each process originates distributed queries, streaming and
//! staged, whose tasks run in both processes; results match single-node
//! execution, staged queries remove their intermediate outputs, requests for
//! a query reach its owner through either process, losing a process is
//! explicit, and SIGTERM drains a process before it stops.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use lance_context_api::{
    AddRowsRequest, ColumnSpec, ColumnType, CreateGenericStoreRequest, SchemaSpec, ID_COLUMN,
};
use serde_json::{json, Value};
use tempfile::TempDir;

const SECRET: &str = "two-process-pool-secret";
const STORE: &str = "events";
const BATCHES: usize = 4;
const ROWS_PER_BATCH: usize = 500;
const GROUPS: [&str; 3] = ["a", "b", "c"];

#[cfg(unix)]
#[path = "sql_pool_registration/mod.rs"]
mod registration;

#[path = "sql_pool_exchange_codec/mod.rs"]
mod exchange_codec;

/// Queries both nodes originate; ordered, so results compare as rows.
const QUERIES: &[&str] = &[
    "SELECT count(*), sum(v), min(id), max(id) FROM events",
    "SELECT k % 7 AS g, count(*), sum(v), min(id) FROM events GROUP BY 1 ORDER BY 1",
    "SELECT a.k % 5 AS g, count(*), sum(b.v) FROM events a JOIN events b ON a.k = b.k \
     GROUP BY 1 ORDER BY 1",
    "SELECT id, k, v FROM events WHERE k % 97 = 0 ORDER BY id",
    "SELECT grp, count(DISTINCT k), max(v) FROM events GROUP BY grp ORDER BY grp",
    "SELECT id, row_number() OVER (PARTITION BY grp ORDER BY k, id) AS n FROM events \
     ORDER BY id LIMIT 40",
];

#[path = "sql_pool_ports/mod.rs"]
mod port_reservations;
use port_reservations::ReservedPort;

#[path = "sql_pool_scales_io/mod.rs"]
mod scales_io;

#[cfg(unix)]
#[path = "sql_pool_spill/mod.rs"]
mod spill_cleanup;

fn free_port() -> ReservedPort {
    ReservedPort::new()
}

#[test]
fn selected_pool_ports_remain_reserved_before_node_startup() {
    let http = free_port();
    let worker = free_port();
    assert_ne!(http.to_string(), worker.to_string());
    for port in [&http, &worker] {
        let rebound = std::net::TcpListener::bind(format!("127.0.0.1:{port}"));
        assert!(
            matches!(&rebound, Err(error) if error.kind() == std::io::ErrorKind::AddrInUse),
            "a selected pool port must remain reserved before its node starts"
        );
    }
}

#[test]
fn selected_pool_ports_exclude_an_existing_listener() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    assert_ne!(
        free_port().to_string(),
        listener.local_addr().unwrap().port().to_string()
    );
}

struct Node {
    id: String,
    base: String,
    log: PathBuf,
    child: Option<Child>,
}

impl Node {
    fn spawn(
        id: &str,
        data_dir: &Path,
        http_port: &ReservedPort,
        worker_port: &ReservedPort,
        pool: &str,
    ) -> Self {
        Self::spawn_with(id, data_dir, http_port, worker_port, pool, &[])
    }

    /// [`Node::spawn`] with more environment variables.
    fn spawn_with(
        id: &str,
        data_dir: &Path,
        http_port: &ReservedPort,
        worker_port: &ReservedPort,
        pool: &str,
        env: &[(&str, &str)],
    ) -> Self {
        let root = data_dir.parent().unwrap();
        let log = root.join(format!("{id}.log"));
        let mut output = std::fs::File::create(&log).unwrap();
        writeln!(
            output,
            "fixture {id}: HTTP={http_port}, worker={worker_port}"
        )
        .unwrap();
        http_port.release_for_startup();
        worker_port.release_for_startup();
        let child = Command::new(env!("CARGO_BIN_EXE_lance-context-server"))
            .args(["--host", "127.0.0.1", "--port", &http_port.to_string()])
            .arg("--data-dir")
            .arg(data_dir)
            .env("INSTANCE_ID", id)
            .env("SQL_ENABLED", "true")
            .env("SQL_NODE_ID", id)
            .env("SQL_THREADS", "2")
            .env("SQL_POOL", pool)
            .env("SQL_WORKER_LISTEN", format!("127.0.0.1:{worker_port}"))
            .env("SQL_POOL_SECRET", SECRET)
            .env("SQL_SCALES_STORAGE", root.join("intermediate"))
            // Every fragment asks for its own task, so scans spread over
            // both processes.
            .env("SQL_SCAN_BYTES_PER_TASK", "1")
            // Every query but metadata is "large" for auto.
            .env("SQL_SINGLE_MAX_ESTIMATED_SECONDS", "0.000000001")
            .env("TOKIO_WORKER_THREADS", "2")
            .env("RUST_LOG", "info")
            .envs(env.iter().copied())
            .stdin(Stdio::null())
            .stdout(output.try_clone().unwrap())
            .stderr(output)
            .spawn()
            .unwrap();
        Self {
            id: id.to_string(),
            base: format!("http://127.0.0.1:{http_port}"),
            log,
            child: Some(child),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    fn log_tail(&self) -> String {
        let log = std::fs::read_to_string(&self.log).unwrap_or_default();
        let lines: Vec<&str> = log.lines().collect();
        lines[lines.len().saturating_sub(40)..].join("\n")
    }

    fn kill(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    async fn wait_healthy(&mut self, client: &reqwest::Client) {
        let start = Instant::now();
        loop {
            if let Some(status) = self.child.as_mut().unwrap().try_wait().unwrap() {
                panic!("{} exited with {status}:\n{}", self.id, self.log_tail());
            }
            if let Ok(response) = client.get(self.url("/api/v1/health")).send().await {
                if response.status().is_success() {
                    return;
                }
            }
            assert!(
                start.elapsed() < Duration::from_secs(120),
                "{} did not become healthy:\n{}",
                self.id,
                self.log_tail()
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!(
                "{} process log before cleanup:\n{}",
                self.id,
                self.log_tail()
            );
        }
        self.kill();
    }
}

async fn send(request: reqwest::RequestBuilder) -> (reqwest::StatusCode, Value) {
    let response = request.send().await.unwrap();
    let status = response.status();
    let body = response.text().await.unwrap();
    (
        status,
        serde_json::from_str(&body).unwrap_or(Value::String(body)),
    )
}

async fn pool_status(client: &reqwest::Client, node: &Node) -> Value {
    let (status, body) = send(client.get(node.url("/api/v1/sql/pool"))).await;
    assert_eq!(status, 200, "{body}");
    body
}

async fn wait_until_ready(client: &reqwest::Client, nodes: &[&Node], ready: usize) {
    let start = Instant::now();
    for node in nodes {
        loop {
            let body = pool_status(client, node).await;
            let count = body["members"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|member| member["state"] == "ready")
                .count();
            if count == ready {
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(60),
                "{} sees {count} ready members, not {ready}: {body}",
                node.id
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
}

/// Submit through `node` and read the JSON result; returns the submit
/// response and the result.
async fn run(client: &reqwest::Client, node: &Node, sql: &str, execution: &str) -> (Value, Value) {
    let (status, submitted) = send(
        client
            .post(node.url("/api/v1/sql"))
            .json(&json!({"sql": sql, "execution": execution})),
    )
    .await;
    assert_eq!(status, 202, "{} {sql}: {submitted}", node.id);
    let (status, result) =
        send(client.get(node.url(submitted["results_url"].as_str().unwrap()))).await;
    assert_eq!(status, 200, "{} {sql}: {result}", node.id);
    (submitted, result)
}

/// A query that ran on its owner alone reports no tasks and no exchange.
fn assert_ran_locally(result: &Value) {
    let stats = &result["stats"];
    assert_eq!(stats["execution_tasks"], 0, "{stats}");
    assert_eq!(stats["remote_execution_tasks"], 0, "{stats}");
    assert_eq!(stats["shuffle_bytes"], 0, "{stats}");
    assert!(stats.get("stages").is_none(), "{stats}");
}

/// A distributed query placed tasks on the other process and read their
/// output over the network.
fn assert_ran_distributed(result: &Value) {
    let stats = &result["stats"];
    let tasks = stats["execution_tasks"].as_u64().unwrap();
    let remote = stats["remote_execution_tasks"].as_u64().unwrap();
    assert!(remote > 0 && remote < tasks, "{stats}");
    let stages = stats["stages"].as_array().unwrap();
    assert!(!stages.is_empty(), "{stats}");
    let per_stage: u64 = stages
        .iter()
        .map(|stage| stage["shuffle_bytes"].as_u64().unwrap())
        .sum();
    assert_eq!(stats["shuffle_bytes"].as_u64(), Some(per_stage), "{stats}");
    assert!(per_stage > 0, "{stats}");
}

/// `node`'s Prometheus exposition.
async fn scrape(client: &reqwest::Client, node: &Node) -> String {
    let response = client.get(node.url("/metrics")).send().await.unwrap();
    assert_eq!(response.status(), 200);
    response.text().await.unwrap()
}

/// The value of the series `name` with exactly `labels`.
fn sample(text: &str, name: &str, labels: &[(&str, &str)]) -> Option<f64> {
    text.lines()
        .filter(|line| !line.starts_with('#'))
        .find_map(|line| {
            let (series, value) = line.rsplit_once(' ')?;
            let (series_name, series_labels) = match series.split_once('{') {
                Some((series_name, rest)) => (series_name, rest.strip_suffix('}')?),
                None => (series, ""),
            };
            let found: Vec<&str> = series_labels
                .split(',')
                .filter(|pair| !pair.is_empty())
                .collect();
            let matches = series_name == name
                && found.len() == labels.len()
                && labels
                    .iter()
                    .all(|(key, value)| found.contains(&format!("{key}=\"{value}\"").as_str()));
            matches.then(|| value.parse().ok()).flatten()
        })
}

async fn tasks_admitted(client: &reqwest::Client, node: &Node) -> u64 {
    pool_status(client, node).await["worker"]["tasks_admitted"]
        .as_u64()
        .unwrap()
}

/// Create the store through `node` with `BATCHES` merged appends, so its
/// dataset has several fragments.
async fn create_store(client: &reqwest::Client, node: &Node) {
    let schema = SchemaSpec::new(vec![
        (
            ID_COLUMN.to_string(),
            ColumnSpec::required(ColumnType::String { large: false }),
        ),
        ("k".to_string(), ColumnSpec::new(ColumnType::Int64)),
        ("v".to_string(), ColumnSpec::new(ColumnType::Int64)),
        (
            "grp".to_string(),
            ColumnSpec::new(ColumnType::String { large: false }),
        ),
    ]);
    let request = CreateGenericStoreRequest {
        name: STORE.to_string(),
        schema,
        storage_options: None,
        seal_on_add: true,
    };
    let (status, body) = send(client.post(node.url("/api/v1/generic")).json(&request)).await;
    assert!(status.is_success(), "{body}");
    for batch in 0..BATCHES {
        let rows = (0..ROWS_PER_BATCH)
            .map(|i| {
                let n = batch * ROWS_PER_BATCH + i;
                json!({
                    "id": format!("r{n:06}"),
                    "k": (n * 7919) % 1000,
                    "v": n as i64 - 300,
                    "grp": GROUPS[n % 3],
                })
                .as_object()
                .unwrap()
                .clone()
            })
            .collect();
        let (status, body) = send(
            client
                .post(node.url(&format!("/api/v1/generic/{STORE}/rows")))
                .json(&AddRowsRequest { rows }),
        )
        .await;
        assert!(status.is_success(), "{body}");
        // The merge protocol is resolved in the background at startup.
        let start = Instant::now();
        loop {
            let (status, body) =
                send(client.post(node.url(&format!("/api/v1/generic/{STORE}/merge-wal")))).await;
            if status.is_success() {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(60), "{status} {body}");
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
}

/// Durable diagnostics survive an actual owner SIGKILL, without making its
/// result handles replayable. This is two processes on one host.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn query_history_survives_owner_crash_and_records_graceful_shutdown() {
    let dir = TempDir::new().unwrap();
    let data = dir.path().join("data");
    let history_dir = dir.path().join("history");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::create_dir_all(dir.path().join("intermediate")).unwrap();
    let ports: Vec<_> = (0..2).map(|_| (free_port(), free_port())).collect();
    let pool = ports
        .iter()
        .enumerate()
        .map(|(i, (http, worker))| {
            format!("node-{i}=http://127.0.0.1:{http},http://127.0.0.1:{worker}")
        })
        .collect::<Vec<_>>()
        .join(";");
    let settings = [
        ("SQL_HISTORY_DIR", history_dir.to_str().unwrap()),
        ("SQL_DRAIN_TIMEOUT_MS", "250"),
    ];
    let mut nodes: Vec<_> = ports
        .iter()
        .enumerate()
        .map(|(i, (http, worker))| {
            Node::spawn_with(&format!("node-{i}"), &data, http, worker, &pool, &settings)
        })
        .collect();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .unwrap();
    for node in &mut nodes {
        node.wait_healthy(&client).await;
    }
    wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
    create_store(&client, &nodes[0]).await;
    let mut finished = Vec::new();
    let mut expected = None;
    for mode in ["single", "streaming", "scales"] {
        let (submitted, result) = run(&client, &nodes[0], QUERIES[1], mode).await;
        if let Some(expected) = &expected {
            assert_eq!(&result["rows"], expected);
        } else {
            expected = Some(result["rows"].clone());
        }
        let id = submitted["query_id"].as_str().unwrap();
        let response = client
            .get(nodes[1].url(&format!("/api/v1/queries/{id}/history")))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(response.headers()["x-lance-query-owner"], "node-0");
        assert_eq!(response.headers()["cache-control"], "no-store");
        let history: Value = response.json().await.unwrap();
        assert_eq!(history["summary"]["outcome"], "succeeded");
        assert_eq!(history["summary"]["delivery"], "delivered");
        assert_eq!(history["bindings"], submitted["bindings"]);
        if mode != "single" {
            assert!(!history["tasks"].as_array().unwrap().is_empty());
        }
        if mode == "scales" {
            let tasks = history["tasks"].as_array().unwrap();
            assert!(tasks.iter().all(|task| task["attempt"].is_string()));
            assert!(tasks.iter().any(|task| task["compute_nanos"]
                .as_u64()
                .is_some_and(|value| value > 0)));
            assert!(tasks.iter().any(|task| task["spill_bytes"].is_u64()));
            assert!(!history["truncated"].as_bool().unwrap());
        }
        finished.push(submitted);
    }
    let endless = "SELECT value FROM generate_series(1, 1000000000000)";
    let (status, running) = send(
        client
            .post(nodes[0].url("/api/v1/sql"))
            .json(&json!({"sql": endless, "execution": "single"})),
    )
    .await;
    assert_eq!(status, 202, "{running}");
    let running_id = running["query_id"].as_str().unwrap();
    let start = Instant::now();
    loop {
        let (status, history) =
            send(client.get(nodes[0].url(&format!("/api/v1/queries/{running_id}/history")))).await;
        assert_eq!(status, 200);
        if history["summary"]["outcome"] == "running" {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(10), "{history}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let (status, pending) = send(
        client
            .post(nodes[0].url("/api/v1/sql"))
            .json(&json!({"sql": "SELECT 42", "execution": "single"})),
    )
    .await;
    assert_eq!(status, 202, "{pending}");
    let pending_id = pending["query_id"].as_str().unwrap();
    let start = Instant::now();
    loop {
        // The crash contract preserves an outcome already recorded on disk.
        // Volatile live status can precede the background history write.
        let (status, state) =
            send(client.get(nodes[0].url(&format!("/api/v1/queries/{pending_id}/history")))).await;
        assert_eq!(status, 200);
        if state["summary"]["outcome"] == "succeeded" {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(10), "{state}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    nodes[0].kill();
    let (status, error) =
        send(client.get(nodes[1].url(&format!("/api/v1/queries/{running_id}/history")))).await;
    assert_eq!(status, 502);
    assert_eq!(error["error"]["code"], "owner_unreachable");
    nodes[0] = Node::spawn_with("node-0", &data, &ports[0].0, &ports[0].1, &pool, &settings);
    nodes[0].wait_healthy(&client).await;
    wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
    for submitted in &finished {
        let id = submitted["query_id"].as_str().unwrap();
        let (status, history) =
            send(client.get(nodes[1].url(&format!("/api/v1/queries/{id}/history")))).await;
        assert_eq!(status, 200);
        assert_eq!(history["summary"]["outcome"], "succeeded");
        assert_eq!(history["summary"]["delivery"], "delivered");
        assert_eq!(history["summary"]["owner_lost"], false);
        assert_eq!(history["bindings"], submitted["bindings"]);
    }
    for submitted in finished.iter().chain([&running, &pending]) {
        for field in ["status_url", "results_url"] {
            let (status, body) =
                send(client.get(nodes[1].url(submitted[field].as_str().unwrap()))).await;
            assert_eq!(status, 410, "{body}");
            assert_eq!(body["error"]["code"], "owner_lost");
        }
    }
    for (submitted, outcome) in [(&running, "owner_lost"), (&pending, "succeeded")] {
        let id = submitted["query_id"].as_str().unwrap();
        let (status, history) =
            send(client.get(nodes[1].url(&format!("/api/v1/queries/{id}/history")))).await;
        assert_eq!(status, 200);
        assert_eq!(history["summary"]["outcome"], outcome);
        assert_eq!(history["summary"]["delivery"], "discarded");
        assert_eq!(history["summary"]["owner_lost"], true);
    }
    let (status, page) = send(client.get(nodes[0].url("/api/v1/sql/history?limit=2"))).await;
    assert_eq!(status, 200);
    let mut seen: Vec<_> = page["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|record| record["query_id"].as_str().unwrap().to_string())
        .collect();
    let mut cursor = page["next_cursor"].as_str().map(str::to_string);
    let (new, result) = run(&client, &nodes[0], QUERIES[1], "scales").await;
    assert_eq!(result["rows"], expected.unwrap());
    while let Some(next) = cursor {
        let (status, page) = send(
            client
                .get(nodes[0].url("/api/v1/sql/history"))
                .query(&[("limit", "2"), ("cursor", next.as_str())]),
        )
        .await;
        assert_eq!(status, 200, "{page}");
        seen.extend(
            page["records"]
                .as_array()
                .unwrap()
                .iter()
                .map(|record| record["query_id"].as_str().unwrap().to_string()),
        );
        cursor = page["next_cursor"].as_str().map(str::to_string);
    }
    assert_eq!(seen.len(), 5);
    let unique: std::collections::BTreeSet<_> = seen.iter().collect();
    assert_eq!(unique.len(), 5);
    assert!(!seen
        .iter()
        .any(|id| id == new["query_id"].as_str().unwrap()));

    let (status, shutdown) = send(
        client
            .post(nodes[0].url("/api/v1/sql"))
            .json(&json!({"sql": endless, "execution": "single"})),
    )
    .await;
    assert_eq!(status, 202, "{shutdown}");
    let pid = nodes[0].child.as_ref().unwrap().id().to_string();
    assert!(Command::new("kill")
        .args(["-TERM", pid.as_str()])
        .status()
        .unwrap()
        .success());
    let started = Instant::now();
    loop {
        if let Some(status) = nodes[0].child.as_mut().unwrap().try_wait().unwrap() {
            assert!(status.success(), "{}", nodes[0].log_tail());
            break;
        }
        assert!(
            started.elapsed() < Duration::from_secs(15),
            "{}",
            nodes[0].log_tail()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let id = shutdown["query_id"].as_str().unwrap();
    let stored: Value = serde_json::from_slice(
        &std::fs::read(history_dir.join(format!("node-node-0/{id}.json"))).unwrap(),
    )
    .unwrap();
    assert_eq!(stored["summary"]["outcome"], "cancelled");
    assert_eq!(stored["summary"]["error_code"], "shutting_down");
    assert_eq!(stored["summary"]["delivery"], "discarded");
    assert_eq!(stored["summary"]["owner_lost"], false);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_processes_share_distributed_queries() {
    let dir = TempDir::new().unwrap();
    let data_dir = dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    let intermediate = dir.path().join("intermediate");
    std::fs::create_dir_all(&intermediate).unwrap();
    let ports: Vec<_> = (0..2).map(|_| (free_port(), free_port())).collect();
    let pool = ports
        .iter()
        .enumerate()
        .map(|(i, (http, worker))| {
            format!("node-{i}=http://127.0.0.1:{http},http://127.0.0.1:{worker}")
        })
        .collect::<Vec<_>>()
        .join(";");
    let client = reqwest::Client::new();
    let mut nodes: Vec<Node> = ports
        .iter()
        .enumerate()
        .map(|(i, (http, worker))| {
            Node::spawn(&format!("node-{i}"), &data_dir, http, worker, &pool)
        })
        .collect();
    for node in &mut nodes {
        node.wait_healthy(&client).await;
    }
    wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
    create_store(&client, &nodes[0]).await;

    // Each process originates every query; the other process runs part of
    // it, and the rows equal single-node execution.
    let mut distributed = 0;
    for (origin, other) in [(0, 1), (1, 0)] {
        let (origin, other) = (&nodes[origin], &nodes[other]);
        let before = tasks_admitted(&client, other).await;
        for sql in QUERIES {
            let (_, expected) = run(&client, origin, sql, "single").await;
            assert_ran_locally(&expected);
            let (submitted, actual) = run(&client, origin, sql, "auto").await;
            let execution = &submitted["execution"];
            assert_eq!(execution["mode"], "streaming", "{sql}: {submitted}");
            if execution["distribution"]["distributed"] == true {
                distributed += 1;
                assert_ran_distributed(&actual);
            }
            eprintln!(
                "{} {sql:?}: {} {}",
                origin.id, execution["distribution"], actual["stats"]
            );
            assert_eq!(actual["rows"], expected["rows"], "{} {sql}", origin.id);
            assert_eq!(actual["row_count"], expected["row_count"]);
            assert!(!actual["rows"].as_array().unwrap().is_empty(), "{sql}");
            // Staged: every stage commits to the shared directory first.
            let (submitted, staged) = run(&client, origin, sql, "scales").await;
            let execution = &submitted["execution"];
            assert_eq!(execution["mode"], "scales", "{sql}: {submitted}");
            assert_eq!(
                execution["distribution"]["distributed"], true,
                "{submitted}"
            );
            assert_ran_distributed(&staged);
            assert_eq!(staged["stats"]["task_retries"], 0, "{}", staged["stats"]);
            assert_eq!(
                staged["rows"], expected["rows"],
                "{} scales {sql}",
                origin.id
            );
        }
        let after = tasks_admitted(&client, other).await;
        assert!(
            after > before,
            "{} ran no task for {}'s queries",
            other.id,
            origin.id
        );
    }
    // Four fragments and two ready members: every plan spreads its scans.
    assert_eq!(distributed, 2 * QUERIES.len());
    // Staged queries removed their intermediate outputs.
    let start = Instant::now();
    loop {
        let left: Vec<_> = std::fs::read_dir(&intermediate)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        if left.is_empty() {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(10), "{left:?}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // Each process exports what it ran and what its worker ran for the other.
    let (status, rejected) = send(
        client
            .post(nodes[0].url("/api/v1/sql"))
            .json(&json!({"sql": "SELEC 1"})),
    )
    .await;
    assert_eq!(status, 400, "{rejected}");
    for node in &nodes {
        let text = scrape(&client, node).await;
        let count = |name: &str, labels: &[(&str, &str)]| sample(&text, name, labels);
        let queries = QUERIES.len() as f64;
        for mode in ["single", "streaming", "scales"] {
            let succeeded = count(
                "sql_queries_total",
                &[("mode", mode), ("state", "succeeded")],
            );
            assert!(succeeded >= Some(queries), "{} {mode}: {text}", node.id);
        }
        assert!(
            text.contains("# HELP sql_queries_total SQL queries that finished"),
            "{text}"
        );
        assert!(
            text.contains("sql_query_duration_seconds_bucket{mode=\"streaming\",le=\"3600\"}"),
            "{text}"
        );
        for placement in ["owner", "remote"] {
            let tasks = count("sql_execution_tasks_total", &[("placement", placement)]);
            assert!(tasks > Some(0.0), "{} {placement}: {text}", node.id);
        }
        assert!(count("sql_shuffle_bytes_total", &[]) > Some(0.0), "{text}");
        let admitted = count("sql_worker_tasks_total", &[("outcome", "admitted")]);
        assert!(admitted > Some(0.0), "{} {text}", node.id);
        assert_eq!(count("sql_pool_ready_members", &[]), Some(2.0), "{text}");
        assert_eq!(count("sql_running_queries", &[]), Some(0.0), "{text}");
        // The node's memory footprint is exported with the query metrics.
        let rss = count("process_resident_memory_bytes", &[]);
        assert!(rss > Some(0.0), "{text}");
        eprintln!("{} rss_bytes={rss:?}", node.id);
    }
    let text = scrape(&client, &nodes[0]).await;
    assert_eq!(
        sample(&text, "sql_rejected_total", &[("code", "invalid_sql")]),
        Some(1.0),
        "{text}"
    );
    // Worker tasks end with their queries' streams, and nothing waits in the
    // worker's capacity queue afterwards. Every capacity request the queue
    // granted was timed.
    for node in &nodes {
        let start = Instant::now();
        loop {
            let text = scrape(&client, node).await;
            if sample(&text, "sql_worker_running_tasks", &[]) == Some(0.0)
                && sample(&text, "sql_worker_queued_requests", &[]) == Some(0.0)
            {
                assert_eq!(
                    sample(&text, "sql_worker_queued_task_slots", &[]),
                    Some(0.0),
                    "{text}"
                );
                let granted = sample(&text, "sql_worker_queue_wait_seconds_count", &[]);
                assert!(granted > Some(0.0), "{} {text}", node.id);
                assert!(
                    text.contains("# HELP sql_worker_queue_wait_seconds How long each capacity"),
                    "{text}"
                );
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(10), "{text}");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    // The data is what was written.
    let (_, total) = run(
        &client,
        &nodes[1],
        "SELECT count(*) FROM events",
        "streaming",
    )
    .await;
    assert_eq!(
        total["rows"],
        json!([[(BATCHES * ROWS_PER_BATCH).to_string()]])
    );

    // Requests for a query reach its owner through the other process.
    let (status, submitted) = send(
        client
            .post(nodes[0].url("/api/v1/sql"))
            .json(&json!({"sql": QUERIES[1], "execution": "streaming"})),
    )
    .await;
    assert_eq!(status, 202, "{submitted}");
    let status_path = submitted["status_url"].as_str().unwrap();
    let response = client.get(nodes[1].url(status_path)).send().await.unwrap();
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["x-lance-query-owner"], "node-0");
    let results_path = submitted["results_url"].as_str().unwrap();
    let (status, forwarded) = send(client.get(nodes[1].url(results_path))).await;
    assert_eq!(status, 200, "{forwarded}");
    let (_, expected) = run(&client, &nodes[0], QUERIES[1], "single").await;
    assert_eq!(forwarded["rows"], expected["rows"]);

    // Losing a process: its queries' requests fail explicitly, and the
    // survivor stops placing tasks on it and keeps answering.
    let (status, owned_by_1) = send(
        client
            .post(nodes[1].url("/api/v1/sql"))
            .json(&json!({"sql": "SELECT 1", "execution": "single"})),
    )
    .await;
    assert_eq!(status, 202, "{owned_by_1}");
    let before_restart = pool_status(&client, &nodes[0]).await;
    let old_instance = before_restart["members"][1]["instance_id"]
        .as_str()
        .expect("ready workers report a process identity")
        .to_string();
    assert!(before_restart["members"][1]["task_slots"].as_u64().unwrap() > 0);
    nodes[1].kill();
    let (status, body) =
        send(client.get(nodes[0].url(owned_by_1["status_url"].as_str().unwrap()))).await;
    assert_eq!(status, 502, "{body}");
    assert_eq!(body["error"]["code"], "owner_unreachable", "{body}");
    wait_until_ready(&client, &[&nodes[0]], 1).await;
    let (submitted, actual) = run(&client, &nodes[0], QUERIES[0], "auto").await;
    assert_eq!(submitted["execution"]["mode"], "single", "{submitted}");
    assert_ran_locally(&actual);
    let (_, expected) = run(&client, &nodes[0], QUERIES[0], "single").await;
    assert_eq!(actual["rows"], expected["rows"]);

    // Reusing both ports does not reuse the dead worker's incarnation or its
    // owner handles. New work recovers after the fresh process is discovered.
    nodes[1] = Node::spawn("node-1", &data_dir, &ports[1].0, &ports[1].1, &pool);
    nodes[1].wait_healthy(&client).await;
    wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
    let after_restart = pool_status(&client, &nodes[0]).await;
    assert_ne!(
        after_restart["members"][1]["instance_id"].as_str().unwrap(),
        old_instance
    );
    let (status, body) =
        send(client.get(nodes[0].url(owned_by_1["status_url"].as_str().unwrap()))).await;
    assert_eq!(status, 410, "{body}");
    assert_eq!(body["error"]["code"], "owner_lost", "{body}");
    let (_, expected) = run(&client, &nodes[0], QUERIES[1], "single").await;
    for mode in ["streaming", "scales"] {
        for node in &nodes {
            let (_, result) = run(&client, node, QUERIES[1], mode).await;
            assert_ran_distributed(&result);
            assert_eq!(result["rows"], expected["rows"]);
        }
    }
    let start = Instant::now();
    loop {
        let mut running = 0;
        let mut reservations = 0;
        for node in &nodes {
            let worker = pool_status(&client, node).await;
            running += worker["worker"]["running_tasks"].as_u64().unwrap();
            reservations += worker["worker"]["reservations"].as_u64().unwrap();
        }
        let outputs = std::fs::read_dir(&intermediate).unwrap().count();
        if running == 0 && reservations == 0 && outputs == 0 {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "after restart: {running} running tasks, {reservations} reservations, {outputs} intermediate query directories"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// A remote owner cannot bypass a worker's query or native allocation
/// budget. Streaming reports the refusal; replayable staged tasks can move
/// to the other process without duplicating output or leaking reservations.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn worker_memory_limits_are_enforced_across_processes() {
    for (limit, allowance) in [
        // The small recovery query needs room for its encoded [["1"]] rows.
        // Its eight-byte capacity still cannot hold the distributed aggregate.
        ("SQL_QUERY_MEMORY_LIMIT_BYTES", "8"),
        ("SQL_NATIVE_MEMORY_LIMIT_BYTES", "1"),
    ] {
        let dir = TempDir::new().unwrap();
        let data_dir = dir.path().join("data");
        let intermediate = dir.path().join("intermediate");
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&intermediate).unwrap();
        let ports: Vec<_> = (0..2).map(|_| (free_port(), free_port())).collect();
        let pool = ports
            .iter()
            .enumerate()
            .map(|(i, (http, worker))| {
                format!("node-{i}=http://127.0.0.1:{http},http://127.0.0.1:{worker}")
            })
            .collect::<Vec<_>>()
            .join(";");
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .unwrap();
        let mut nodes: Vec<Node> = ports
            .iter()
            .enumerate()
            .map(|(i, (http, worker))| {
                let env = if i == 1 {
                    vec![(limit, allowance)]
                } else {
                    vec![]
                };
                Node::spawn_with(&format!("node-{i}"), &data_dir, http, worker, &pool, &env)
            })
            .collect();
        for node in &mut nodes {
            node.wait_healthy(&client).await;
        }
        wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
        let startup_metrics = scrape(&client, &nodes[1]).await;
        for pool in ["operator", "native"] {
            assert_eq!(
                sample(
                    &startup_metrics,
                    "sql_memory_reserved_bytes",
                    &[("pool", pool)]
                ),
                Some(0.0),
                "{pool} reservations must be visible from server startup"
            );
            assert!(sample(
                &startup_metrics,
                "sql_memory_limit_bytes",
                &[("pool", pool)]
            )
            .is_some_and(|capacity| capacity > 0.0));
        }
        if limit == "SQL_NATIVE_MEMORY_LIMIT_BYTES" {
            assert_eq!(
                sample(
                    &startup_metrics,
                    "sql_memory_limit_bytes",
                    &[("pool", "native")]
                ),
                Some(1.0)
            );
        }
        create_store(&client, &nodes[0]).await;
        let sql = QUERIES[1];
        let (_, expected) = run(&client, &nodes[0], sql, "single").await;

        let admitted = tasks_admitted(&client, &nodes[1]).await;
        let (status, submitted) = send(
            client
                .post(nodes[0].url("/api/v1/sql"))
                .json(&json!({"sql": sql, "execution": "streaming"})),
        )
        .await;
        assert_eq!(status, 202, "{limit}: {submitted}");
        assert_eq!(submitted["execution"]["mode"], "streaming");
        let (status, result) =
            send(client.get(nodes[0].url(submitted["results_url"].as_str().unwrap()))).await;
        assert_eq!(status, 503, "{limit}: {result}");
        assert_eq!(result["error"]["code"], "resources_exhausted", "{result}");
        assert!(
            result["error"]["message"].as_str().unwrap().contains(limit),
            "{limit}: {result}"
        );
        assert!(tasks_admitted(&client, &nodes[1]).await > admitted);
        let (status, state) =
            send(client.get(nodes[1].url(submitted["status_url"].as_str().unwrap()))).await;
        assert_eq!(status, 200, "{state}");
        assert_eq!(state["state"], "failed", "{state}");

        // The constrained process participates, refuses its first attempts,
        // and the surviving attempts return exactly the single-mode rows.
        let (submitted, staged) = run(&client, &nodes[0], sql, "scales").await;
        assert_eq!(submitted["execution"]["mode"], "scales");
        assert_eq!(staged["rows"], expected["rows"], "{limit}: {staged}");
        assert!(staged["stats"]["task_retries"].as_u64().unwrap() > 0);
        let (_, recovered) = run(&client, &nodes[1], "SELECT 1", "single").await;
        assert_eq!(recovered["rows"], json!([["1"]]), "{limit}: {recovered}");

        let metrics = scrape(&client, &nodes[1]).await;
        let refused = sample(
            &metrics,
            "sql_memory_reservation_refusals_total",
            &[(
                "pool",
                if limit == "SQL_NATIVE_MEMORY_LIMIT_BYTES" {
                    "native"
                } else {
                    "operator"
                },
            )],
        )
        .expect("node pool refusal series must be exported");
        if limit == "SQL_NATIVE_MEMORY_LIMIT_BYTES" {
            assert!(refused > 0.0, "native admission refusals must be counted");
        } else {
            assert_eq!(
                refused, 0.0,
                "query-only refusals must not count as node refusals"
            );
        }

        let start = Instant::now();
        loop {
            let a = pool_status(&client, &nodes[0]).await;
            let b = pool_status(&client, &nodes[1]).await;
            let empty = std::fs::read_dir(&intermediate).unwrap().next().is_none();
            let metrics = scrape(&client, &nodes[1]).await;
            let reserved = sample(
                &metrics,
                "sql_memory_reserved_bytes",
                &[("pool", "operator")],
            );
            if a["worker"]["running_tasks"] == 0
                && b["worker"]["running_tasks"] == 0
                && a["worker"]["reservations"] == 0
                && b["worker"]["reservations"] == 0
                && empty
                && reserved == Some(0.0)
            {
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(15),
                "{limit}: outstanding tasks, memory or output: {a} {b}, empty={empty}, reserved={reserved:?}"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

/// A pipeline that cannot fit must fail before either process registers
/// partial work, even when both processes coordinate queries concurrently.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streaming_pipeline_capacity_is_reserved_across_processes() {
    let dir = TempDir::new().unwrap();
    let data_dir = dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(dir.path().join("intermediate")).unwrap();
    let ports: Vec<_> = (0..2).map(|_| (free_port(), free_port())).collect();
    let pool = ports
        .iter()
        .enumerate()
        .map(|(i, (http, worker))| {
            format!("node-{i}=http://127.0.0.1:{http},http://127.0.0.1:{worker}")
        })
        .collect::<Vec<_>>()
        .join(";");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .unwrap();
    let mut nodes: Vec<Node> = ports
        .iter()
        .enumerate()
        .map(|(i, (http, worker))| {
            Node::spawn_with(
                &format!("node-{i}"),
                &data_dir,
                http,
                worker,
                &pool,
                &[("SQL_WORKER_MAX_TASKS", "1")],
            )
        })
        .collect();
    for node in &mut nodes {
        node.wait_healthy(&client).await;
    }
    wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
    create_store(&client, &nodes[0]).await;
    let sql = QUERIES[2];
    let (_, expected) = run(&client, &nodes[0], sql, "single").await;
    let submit = |node: &Node| {
        send(client.post(node.url("/api/v1/sql")).json(&json!({
            "sql": sql, "execution": "streaming",
        })))
    };
    let (a, b) = tokio::join!(submit(&nodes[0]), submit(&nodes[1]));
    for (index, (status, submitted)) in [a, b].into_iter().enumerate() {
        assert_eq!(status, 202, "{submitted}");
        assert_eq!(submitted["execution"]["mode"], "streaming");
        let (status, result) =
            send(client.get(nodes[index].url(submitted["results_url"].as_str().unwrap()))).await;
        assert_eq!(status, 503, "{result}");
        assert_eq!(result["error"]["code"], "resources_exhausted", "{result}");
        assert!(result["error"]["message"]
            .as_str()
            .unwrap()
            .contains("pipeline"));
        let (status, state) =
            send(client.get(nodes[1 - index].url(submitted["status_url"].as_str().unwrap()))).await;
        assert_eq!(status, 200, "{state}");
        assert_eq!(state["state"], "failed", "{state}");
    }
    for node in &nodes {
        let state = pool_status(&client, node).await;
        assert_eq!(state["worker"]["tasks_admitted"], 0, "{state}");
        assert_eq!(state["worker"]["running_tasks"], 0, "{state}");
        assert_eq!(state["worker"]["reserved_tasks"], 0, "{state}");
        assert_eq!(state["worker"]["reservations"], 0, "{state}");
        let (_, actual) = run(&client, node, sql, "single").await;
        assert_eq!(actual["rows"], expected["rows"]);
    }
}

/// SIGTERM drains a member: it takes no new queries and tells the other
/// member, which places no new tasks on it, while the query it owns keeps
/// running with its result stream open. At the drain's deadline the query is
/// cancelled, its stream ends with a `shutting_down` record, and the process
/// exits cleanly.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sigterm_drains_a_member_before_it_stops() {
    // Longer than a probe interval (5 s) and its timeout (2 s), so the other
    // member sees the drain.
    const DRAIN: Duration = Duration::from_secs(12);
    let dir = TempDir::new().unwrap();
    let data_dir = dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(dir.path().join("intermediate")).unwrap();
    let ports: Vec<_> = (0..2).map(|_| (free_port(), free_port())).collect();
    let pool = ports
        .iter()
        .enumerate()
        .map(|(i, (http, worker))| {
            format!("node-{i}=http://127.0.0.1:{http},http://127.0.0.1:{worker}")
        })
        .collect::<Vec<_>>()
        .join(";");
    let client = reqwest::Client::new();
    let drain_ms = DRAIN.as_millis().to_string();
    let mut nodes = vec![
        Node::spawn("node-0", &data_dir, &ports[0].0, &ports[0].1, &pool),
        Node::spawn_with(
            "node-1",
            &data_dir,
            &ports[1].0,
            &ports[1].1,
            &pool,
            &[("SQL_DRAIN_TIMEOUT_MS", drain_ms.as_str())],
        ),
    ];
    for node in &mut nodes {
        node.wait_healthy(&client).await;
    }
    wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
    let (status, body) = send(client.get(nodes[1].url("/api/v1/sql/ready"))).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["state"], "ready", "{body}");

    // node-1 owns a query that would run for minutes, and its NDJSON result
    // stream is open when the signal arrives.
    let (status, submitted) = send(client.post(nodes[1].url("/api/v1/sql")).json(&json!({
        "sql": "SELECT count(*) FROM generate_series(1, 1000000000000)",
        "execution": "single",
    })))
    .await;
    assert_eq!(status, 202, "{submitted}");
    let results = format!(
        "{}?format=ndjson",
        submitted["results_url"].as_str().unwrap()
    );
    let response = client.get(nodes[1].url(&results)).send().await.unwrap();
    assert_eq!(response.status(), 200);
    let stream = tokio::spawn(async move { response.text().await.unwrap() });

    let pid = nodes[1].child.as_ref().unwrap().id().to_string();
    // The server can begin draining before the signal command returns.
    let signalled = Instant::now();
    let signal = Command::new("kill")
        .args(["-TERM", pid.as_str()])
        .status()
        .unwrap();
    assert!(signal.success());

    // Draining: not ready and no new queries, but HTTP serves, and the open
    // query runs on.
    loop {
        let (status, body) = send(client.get(nodes[1].url("/api/v1/sql/ready"))).await;
        if status == 503 {
            assert_eq!(body["state"], "draining", "{body}");
            break;
        }
        assert!(signalled.elapsed() < DRAIN / 2, "{status} {body}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let (status, body) = send(
        client
            .post(nodes[1].url("/api/v1/sql"))
            .json(&json!({"sql": "SELECT 1"})),
    )
    .await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["code"], "shutting_down", "{body}");
    let status_url = submitted["status_url"].as_str().unwrap();
    let (status, body) = send(client.get(nodes[0].url(status_url))).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["state"], "running", "{body}");
    // The other member's probe learns that node-1 drains.
    loop {
        let body = pool_status(&client, &nodes[0]).await;
        if body["members"][1]["state"] == "draining" {
            break;
        }
        assert!(signalled.elapsed() < DRAIN, "{body}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    // The deadline cancels the query, and its stream says so.
    let text = tokio::time::timeout(Duration::from_secs(120), stream)
        .await
        .expect("the stream ends at the drain's deadline")
        .unwrap();
    assert!(signalled.elapsed() >= DRAIN, "{:?}", signalled.elapsed());
    let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    assert_eq!(last["type"], "error", "{text}");
    assert_eq!(last["error"]["code"], "shutting_down", "{last}");
    // Then the process exits cleanly.
    let start = Instant::now();
    let exit = loop {
        if let Some(exit) = nodes[1].child.as_mut().unwrap().try_wait().unwrap() {
            break exit;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "{}",
            nodes[1].log_tail()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    assert!(exit.success(), "{exit}: {}", nodes[1].log_tail());
}

/// A streaming query whose every joined row costs string work: each
/// process's share of the join takes seconds in a debug build, so a member
/// is still working on it when it is killed.
const HEAVY_STREAMING: &str = "SELECT a.grp, count(*) AS n, \
     sum(length(concat(a.id, b.id, a.grp, b.grp))) AS chars \
     FROM events a CROSS JOIN events b GROUP BY a.grp ORDER BY a.grp";

/// `node`'s worker runs no task and holds no reservation or waiting request.
async fn worker_idle(client: &reqwest::Client, node: &Node) -> bool {
    let status = pool_status(client, node).await;
    let worker = &status["worker"];
    worker["running_tasks"] == 0
        && worker["reserved_tasks"] == 0
        && worker["reservations"] == 0
        && worker["queued_requests"] == 0
}

/// A member killed (SIGKILL) while it runs part of a streaming query that
/// spans both processes: the query fails explicitly (its NDJSON stream
/// ends with an error record, after no rows, and its status is failed with
/// the same code), not after a hang and not with partial results.
/// The owner releases the query's tasks and reservations. The killed member
/// restarts with the same identity and ports, rejoins as a new incarnation,
/// and the same streaming query returns single-node rows across both
/// processes.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_streaming_query_fails_explicitly_when_a_member_is_killed_and_succeeds_after_restart() {
    let dir = TempDir::new().unwrap();
    let data_dir = dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(dir.path().join("intermediate")).unwrap();
    let ports: Vec<_> = (0..2).map(|_| (free_port(), free_port())).collect();
    let pool = ports
        .iter()
        .enumerate()
        .map(|(i, (http, worker))| {
            format!("node-{i}=http://127.0.0.1:{http},http://127.0.0.1:{worker}")
        })
        .collect::<Vec<_>>()
        .join(";");
    let client = reqwest::Client::new();
    let mut nodes: Vec<Node> = ports
        .iter()
        .enumerate()
        .map(|(i, (http, worker))| {
            Node::spawn(&format!("node-{i}"), &data_dir, http, worker, &pool)
        })
        .collect();
    for node in &mut nodes {
        node.wait_healthy(&client).await;
    }
    wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
    create_store(&client, &nodes[0]).await;
    let started = Instant::now();
    let (_, expected) = run(&client, &nodes[0], HEAVY_STREAMING, "single").await;
    eprintln!("single: {:?}", started.elapsed());
    let old_instance = pool_status(&client, &nodes[0]).await["members"][1]["instance_id"]
        .as_str()
        .expect("ready workers report a process identity")
        .to_string();

    // node-0 owns the query and node-1 runs part of it; the NDJSON stream
    // is open when node-1 is killed.
    let (status, submitted) = send(client.post(nodes[0].url("/api/v1/sql")).json(&json!({
        "sql": HEAVY_STREAMING,
        "execution": "streaming",
    })))
    .await;
    assert_eq!(status, 202, "{submitted}");
    let execution = &submitted["execution"];
    assert_eq!(execution["mode"], "streaming", "{submitted}");
    assert_eq!(
        execution["distribution"]["distributed"], true,
        "{submitted}"
    );
    let results = format!(
        "{}?format=ndjson",
        submitted["results_url"].as_str().unwrap()
    );
    let response = client.get(nodes[0].url(&results)).send().await.unwrap();
    assert_eq!(response.status(), 200);
    let stream = tokio::spawn(async move { response.text().await.unwrap() });
    let start = Instant::now();
    while pool_status(&client, &nodes[1]).await["worker"]["running_tasks"] == 0 {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "node-1 ran no task"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let killed = Instant::now();
    nodes[1].kill();
    eprintln!("killed node-1 {:?} after submitting", start.elapsed());

    let text = tokio::time::timeout(Duration::from_secs(60), stream)
        .await
        .expect("the result stream ends once the member is lost")
        .unwrap();
    assert!(
        killed.elapsed() < Duration::from_secs(30),
        "{:?}",
        killed.elapsed()
    );
    let records: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let last = records.last().unwrap();
    assert_eq!(last["type"], "error", "{text}");
    assert!(
        records
            .iter()
            .all(|record| record["type"] != "rows" && record["type"] != "complete"),
        "{text}"
    );
    let code = last["error"]["code"].as_str().unwrap().to_string();
    assert!(
        !last["error"]["message"].as_str().unwrap().is_empty(),
        "{last}"
    );
    eprintln!("lost member error: {last}");
    let (status, failed) =
        send(client.get(nodes[0].url(submitted["status_url"].as_str().unwrap()))).await;
    assert_eq!(status, 200, "{failed}");
    assert_eq!(failed["state"], "failed", "{failed}");
    assert_eq!(failed["error"]["code"], code.as_str(), "{failed}");

    // The owner lets go of the query's tasks and reservations and stops
    // counting on the lost member.
    let start = Instant::now();
    while !worker_idle(&client, &nodes[0]).await {
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "the owner kept the failed query's work: {}",
            pool_status(&client, &nodes[0]).await
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(
        sample(
            &scrape(&client, &nodes[0]).await,
            "sql_running_queries",
            &[]
        ),
        Some(0.0)
    );
    wait_until_ready(&client, &[&nodes[0]], 1).await;

    // The same identity and ports: a new incarnation rejoins, and the same
    // query streams over both processes again.
    nodes[1] = Node::spawn("node-1", &data_dir, &ports[1].0, &ports[1].1, &pool);
    nodes[1].wait_healthy(&client).await;
    wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
    let after_restart = pool_status(&client, &nodes[0]).await;
    let new_instance = after_restart["members"][1]["instance_id"]
        .as_str()
        .expect("ready workers report a process identity");
    assert_ne!(new_instance, old_instance);
    let started = Instant::now();
    let (submitted, actual) = run(&client, &nodes[0], HEAVY_STREAMING, "streaming").await;
    eprintln!("streaming after restart: {:?}", started.elapsed());
    assert_eq!(submitted["execution"]["mode"], "streaming", "{submitted}");
    assert_ran_distributed(&actual);
    assert_eq!(actual["rows"], expected["rows"]);
    assert_eq!(actual["row_count"], expected["row_count"]);
    for node in &nodes {
        let start = Instant::now();
        while !worker_idle(&client, node).await {
            assert!(
                start.elapsed() < Duration::from_secs(15),
                "{} kept work after the query: {}",
                node.id,
                pool_status(&client, node).await
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

/// Only indexes disappear: data objects remain, so recovery must check both.
#[cfg(feature = "sql-fault-injection")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn committed_shuffle_indexes_are_recomputed_across_processes() {
    let dir = TempDir::new().unwrap();
    let data_dir = dir.path().join("data");
    let intermediate = dir.path().join("intermediate");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(&intermediate).unwrap();
    let ports: Vec<_> = (0..2).map(|_| (free_port(), free_port())).collect();
    let pool = ports
        .iter()
        .enumerate()
        .map(|(i, (http, worker))| {
            format!("node-{i}=http://127.0.0.1:{http},http://127.0.0.1:{worker}")
        })
        .collect::<Vec<_>>()
        .join(";");
    let client = reqwest::Client::new();
    let mut nodes: Vec<_> = ports
        .iter()
        .enumerate()
        .map(|(i, (http, worker))| {
            Node::spawn_with(
                &format!("node-{i}"),
                &data_dir,
                http,
                worker,
                &pool,
                &[
                    ("SQL_SCALES_FAULTS", "seed=17,lose_index=1"),
                    ("SQL_SCALES_MAX_FETCHES", "1"),
                    ("SQL_SCALES_TASK_OUTPUT_LIMIT_BYTES", "67108864"),
                ],
            )
        })
        .collect();
    for node in &mut nodes {
        node.wait_healthy(&client).await;
    }
    wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
    create_store(&client, &nodes[0]).await;
    for origin in 0..2 {
        let before = tasks_admitted(&client, &nodes[1 - origin]).await;
        for sql in [QUERIES[1], QUERIES[2], QUERIES[5]] {
            let (_, expected) = run(&client, &nodes[origin], sql, "single").await;
            let (_, actual) = run(&client, &nodes[origin], sql, "scales").await;
            assert_ran_distributed(&actual);
            assert_eq!(actual["rows"], expected["rows"], "{sql}");
            assert_eq!(actual["row_count"], expected["row_count"], "{sql}");
            assert!(
                actual["stats"]["recomputed_tasks"].as_u64().unwrap() > 0,
                "{actual}"
            );
            eprintln!(
                "lost indexes, origin {origin}, {sql:?}: {}",
                actual["stats"]
            );
        }
        assert!(tasks_admitted(&client, &nodes[1 - origin]).await > before);
    }
    let start = Instant::now();
    loop {
        let empty = std::fs::read_dir(&intermediate).unwrap().next().is_none();
        let mut idle = true;
        for node in &nodes {
            let status = pool_status(&client, node).await;
            idle &= status["worker"]["running_tasks"] == 0
                && status["worker"]["reserved_tasks"] == 0
                && status["worker"]["reservations"] == 0;
        }
        if empty && idle {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "index recovery did not release its tasks/outputs"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Occupied worker capacity queues streaming pipelines across two OS
/// processes. Cancellation removes pipeline and staged task waits, and query
/// deadlines remove waiting pipelines. Returning the
/// occupied slots permits a complete query and removes intermediate files.
#[cfg(feature = "sql-fault-injection")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn worker_capacity_waits_cancel_and_expire_across_processes() {
    let dir = TempDir::new().unwrap();
    let data_dir = dir.path().join("data");
    let intermediate = dir.path().join("intermediate");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(&intermediate).unwrap();
    let ports: Vec<_> = (0..2).map(|_| (free_port(), free_port())).collect();
    let pool = ports
        .iter()
        .enumerate()
        .map(|(index, (http, worker))| {
            format!("node-{index}=http://127.0.0.1:{http},http://127.0.0.1:{worker}")
        })
        .collect::<Vec<_>>()
        .join(";");
    let client = reqwest::Client::new();
    let mut nodes: Vec<_> = ports
        .iter()
        .enumerate()
        .map(|(index, (http, worker))| {
            Node::spawn_with(
                &format!("node-{index}"),
                &data_dir,
                http,
                worker,
                &pool,
                &[
                    ("SQL_WORKER_MAX_TASKS", "2"),
                    ("SQL_WORKER_MAX_QUEUED", "8"),
                    ("SQL_SCALES_FAULTS", "seed=1,slow=1,delay_ms=60000"),
                ],
            )
        })
        .collect();
    for node in &mut nodes {
        node.wait_healthy(&client).await;
    }
    wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
    create_store(&client, &nodes[0]).await;
    let sql = "SELECT count(*), sum(v) FROM events";
    let (_, expected) = run(&client, &nodes[0], sql, "single").await;

    // Two owners each dispatch a two-task scan stage. The seeded delay is
    // inside the admitted task, so all four real slots remain occupied.
    let mut held = Vec::new();
    for node in &nodes {
        let (status, submitted) = send(client.post(node.url("/api/v1/sql")).json(&json!({
            "sql": sql, "execution": "scales", "timeout_ms": 60000,
        })))
        .await;
        assert_eq!(status, 202, "{submitted}");
        held.push(submitted);
    }
    let start = Instant::now();
    loop {
        let a = pool_status(&client, &nodes[0]).await;
        let b = pool_status(&client, &nodes[1]).await;
        if a["worker"]["running_tasks"] == 2 && b["worker"]["running_tasks"] == 2 {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "did not fill capacity: {a} {b}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let before =
        tasks_admitted(&client, &nodes[0]).await + tasks_admitted(&client, &nodes[1]).await;

    for (origin, mode, expire) in [
        (0, "streaming", false),
        (1, "scales", false),
        (1, "streaming", true),
    ] {
        let (status, submitted) =
            send(client.post(nodes[origin].url("/api/v1/sql")).json(&json!({
                    "sql": sql, "execution": mode, "timeout_ms": if expire { 1200 } else { 30000 },
            })))
            .await;
        assert_eq!(status, 202, "{submitted}");
        let start = Instant::now();
        loop {
            let a = pool_status(&client, &nodes[0]).await;
            let b = pool_status(&client, &nodes[1]).await;
            let queued = a["worker"]["queued_requests"].as_u64().unwrap()
                + b["worker"]["queued_requests"].as_u64().unwrap();
            if queued == if mode == "scales" { 2 } else { 1 } {
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "no queued pipeline: {a} {b}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let (status, waiting) =
            send(client.get(nodes[1 - origin].url(submitted["status_url"].as_str().unwrap())))
                .await;
        assert_eq!(status, 200, "{waiting}");
        assert_eq!(
            waiting["state"],
            if mode == "scales" {
                "running"
            } else {
                "queued"
            },
            "{waiting}"
        );
        assert!(waiting["stats"]["execution_ms"].is_null(), "{waiting}");
        if expire {
            let (status, result) =
                send(client.get(nodes[1 - origin].url(submitted["results_url"].as_str().unwrap())))
                    .await;
            assert!(!status.is_success(), "{result}");
            assert_eq!(result["error"]["code"], "deadline_exceeded", "{result}");
        } else {
            let (status, cancelled) = send(
                client.delete(nodes[1 - origin].url(submitted["status_url"].as_str().unwrap())),
            )
            .await;
            assert_eq!(status, 200, "{cancelled}");
            assert_eq!(cancelled["state"], "cancelled", "{cancelled}");
        }
        let start = Instant::now();
        loop {
            let a = pool_status(&client, &nodes[0]).await;
            let b = pool_status(&client, &nodes[1]).await;
            if a["worker"]["queued_requests"] == 0 && b["worker"]["queued_requests"] == 0 {
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "abandoned wait did not leave: {a} {b}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            tasks_admitted(&client, &nodes[0]).await + tasks_admitted(&client, &nodes[1]).await,
            before,
            "a waiting pipeline started partial tasks"
        );
    }
    for (node, query) in nodes.iter().zip(held) {
        let (status, cancelled) =
            send(client.delete(node.url(query["status_url"].as_str().unwrap()))).await;
        assert_eq!(status, 200, "{cancelled}");
    }

    // Streaming does not use the staged fault hook. Returned capacity must
    // execute a complete distributed query, with all rows equal to single.
    let (_, actual) = run(&client, &nodes[1], sql, "streaming").await;
    assert_eq!(actual["rows"], expected["rows"]);
    assert_eq!(actual["row_count"], expected["row_count"]);
    assert_ran_distributed(&actual);
    let start = Instant::now();
    loop {
        let mut idle = std::fs::read_dir(&intermediate).unwrap().next().is_none();
        for node in &nodes {
            let state = pool_status(&client, node).await;
            idle &= state["worker"]["running_tasks"] == 0
                && state["worker"]["reserved_tasks"] == 0
                && state["worker"]["reservations"] == 0
                && state["worker"]["queued_requests"] == 0;
        }
        if idle {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "capacity test leaked tasks, reservations, waiters or output"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Staged queries across OS processes survive faults at every point and a
/// member killed while it runs a task. Needs a server built with the
/// `sql-fault-injection` feature:
/// `cargo test -p lance-context-server --features sql-fault-injection --test sql_pool`.
#[cfg(feature = "sql-fault-injection")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn staged_queries_survive_faults_and_a_killed_process() {
    // The same seeded faults in every process, so they make the same choices.
    const FAULTS: &str = "seed=5,before_task=0.15,while_writing=0.15,after_write=0.15,\
                          before_read=0.15,lose=0.3,duplicate=0.15";
    let dir = TempDir::new().unwrap();
    let data_dir = dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    let intermediate = dir.path().join("intermediate");
    std::fs::create_dir_all(&intermediate).unwrap();
    let ports: Vec<_> = (0..3).map(|_| (free_port(), free_port())).collect();
    let pool = ports
        .iter()
        .enumerate()
        .map(|(i, (http, worker))| {
            format!("node-{i}=http://127.0.0.1:{http},http://127.0.0.1:{worker}")
        })
        .collect::<Vec<_>>()
        .join(";");
    let client = reqwest::Client::new();
    let mut nodes: Vec<Node> = (0..2)
        .map(|i| {
            let (http, worker) = &ports[i];
            Node::spawn_with(
                &format!("node-{i}"),
                &data_dir,
                http,
                worker,
                &pool,
                &[("SQL_SCALES_FAULTS", FAULTS)],
            )
        })
        .collect();
    for node in &mut nodes {
        node.wait_healthy(&client).await;
    }
    wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
    create_store(&client, &nodes[0]).await;

    // Faults at every point: staged queries still return single-node rows.
    let mut recovered = 0;
    for sql in QUERIES {
        let (_, expected) = run(&client, &nodes[0], sql, "single").await;
        let (_, staged) = run(&client, &nodes[0], sql, "scales").await;
        let stats = &staged["stats"];
        assert_eq!(staged["rows"], expected["rows"], "{sql}: {stats}");
        let retries = stats["task_retries"].as_u64().unwrap();
        let recomputed = stats["recomputed_tasks"].as_u64().unwrap();
        eprintln!("faults {sql:?}: retries {retries}, recomputed {recomputed}");
        if retries + recomputed > 0 {
            recovered += 1;
        }
    }
    assert!(recovered > 0, "no query met a fault");

    // A third member whose first attempts wait a minute is killed while it
    // runs one; the query's tasks run again on the others.
    let (http, worker) = &ports[2];
    let mut slow = Node::spawn_with(
        "node-2",
        &data_dir,
        http,
        worker,
        &pool,
        &[("SQL_SCALES_FAULTS", "seed=1,slow=1,delay_ms=60000")],
    );
    slow.wait_healthy(&client).await;
    nodes.push(slow);
    wait_until_ready(&client, &[&nodes[0], &nodes[1], &nodes[2]], 3).await;
    let sql = QUERIES[2];
    let (_, expected) = run(&client, &nodes[0], sql, "single").await;
    let (status, submitted) = send(
        client
            .post(nodes[0].url("/api/v1/sql"))
            .json(&json!({"sql": sql, "execution": "scales"})),
    )
    .await;
    assert_eq!(status, 202, "{submitted}");
    let start = Instant::now();
    while pool_status(&client, &nodes[2]).await["worker"]["running_tasks"] == 0 {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "node-2 ran no task"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let killed = Instant::now();
    nodes[2].kill();
    let (status, result) =
        send(client.get(nodes[0].url(submitted["results_url"].as_str().unwrap()))).await;
    assert_eq!(status, 200, "{result}");
    assert!(
        killed.elapsed() < Duration::from_secs(30),
        "{:?}",
        killed.elapsed()
    );
    assert_eq!(result["rows"], expected["rows"], "{}", result["stats"]);
    assert!(
        result["stats"]["task_retries"].as_u64().unwrap() >= 1,
        "{}",
        result["stats"]
    );

    // Every staged query removed its intermediate outputs.
    let start = Instant::now();
    loop {
        let left: Vec<_> = std::fs::read_dir(&intermediate)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        if left.is_empty() {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(15), "{left:?}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Staged queries across OS processes, with every adaptive rule on and
/// equal stages run once, survive faults at every point, failed adaptive
/// decisions included, and return single-node rows: each stage commits as
/// the tasks its decision says, a stage whose decision failed runs as
/// planned, and a reused stage commits nothing while the stage it reuses
/// serves both consumers. First with stages coalesced, then with coalescing
/// off so skewed join tasks split. Needs a server built with the
/// `sql-fault-injection` feature.
#[cfg(feature = "sql-fault-injection")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_staged_queries_survive_faults_across_processes() {
    // The same seeded faults in every process, so they make the same choices.
    const FAULTS: &str = "seed=9,before_task=0.15,while_writing=0.15,after_write=0.15,\
                          before_read=0.15,lose=0.3,duplicate=0.15,adapt=0.3";
    // Nine rows of `a` in ten join the one row of `b` with v = 1; `pad` widens
    // them, so the hot task's committed bytes, not the fixed size of each
    // shuffled object, dominate what the join stage reads.
    const SKEWED: &str = "SELECT b.grp, count(*), sum(a.v), max(a.pad) FROM \
                          (SELECT CASE WHEN v % 10 = 0 THEN v ELSE 1 END AS hk, v, \
                          repeat(id, 4) AS pad FROM events) a \
                          JOIN (SELECT v, grp FROM events WHERE v < 300) b ON a.hk = b.v \
                          GROUP BY b.grp ORDER BY b.grp";
    const EMPTY: &str =
        "SELECT k % 7 AS g, count(*), sum(v) FROM events WHERE v < -1000 GROUP BY 1 ORDER BY 1";
    // Equal subqueries: two stages read the outputs of one, so an output lost
    // under one consumer is recomputed for both.
    const REUSED: &[&str] = &[
        "WITH t AS (SELECT k % 50 AS g, sum(v) AS total FROM events GROUP BY 1) \
         SELECT g, total FROM t WHERE total = (SELECT max(total) FROM t) ORDER BY g",
        "WITH t AS (SELECT k % 50 AS g, sum(v) AS total FROM events GROUP BY 1) \
         SELECT (SELECT max(total) FROM t) AS top, (SELECT min(total) FROM t) AS bottom",
    ];
    let dir = TempDir::new().unwrap();
    let data_dir = dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    let intermediate = dir.path().join("intermediate");
    std::fs::create_dir_all(&intermediate).unwrap();
    let client = reqwest::Client::new();
    for (phase, coalesce_target) in ["1073741824", "0"].into_iter().enumerate() {
        let ports: Vec<_> = (0..2).map(|_| (free_port(), free_port())).collect();
        let pool = ports
            .iter()
            .enumerate()
            .map(|(i, (http, worker))| {
                format!("node-{phase}-{i}=http://127.0.0.1:{http},http://127.0.0.1:{worker}")
            })
            .collect::<Vec<_>>()
            .join(";");
        let env = [
            ("SQL_SCALES_FAULTS", FAULTS),
            ("SQL_SCALES_COALESCE_TARGET_BYTES", coalesce_target),
            ("SQL_SCALES_ADAPTIVE_JOINS", "true"),
            ("SQL_SCALES_SKIP_EMPTY_STAGES", "true"),
            ("SQL_SCALES_SKEW_THRESHOLD_BYTES", "1"),
            ("SQL_SCALES_SKEW_FACTOR", "3"),
            ("SQL_SCALES_REUSE_EXCHANGES", "true"),
            // Every hash join partitions both inputs.
            ("SQL_JOIN_COLLECT_MAX_BYTES", "0"),
            ("SQL_JOIN_COLLECT_MAX_ROWS", "0"),
        ];
        let mut nodes: Vec<Node> = (0..2)
            .map(|i| {
                let (http, worker) = &ports[i];
                let id = format!("node-{phase}-{i}");
                Node::spawn_with(&id, &data_dir, http, worker, &pool, &env)
            })
            .collect();
        for node in &mut nodes {
            node.wait_healthy(&client).await;
        }
        wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
        if phase == 0 {
            create_store(&client, &nodes[0]).await;
        }
        // Each query of the second phase's skewed join is decided anew:
        // its split stage's decision fails in some runs only.
        let queries: Vec<&str> = if phase == 0 {
            [QUERIES, &[SKEWED, EMPTY][..], REUSED].concat().repeat(2)
        } else {
            [QUERIES, &[EMPTY][..], REUSED, &[SKEWED; 10][..]].concat()
        };
        let runs = queries.len();
        let mut decisions: Vec<String> = Vec::new();
        let mut recovered = 0;
        let mut reused = 0;
        for (n, sql) in queries.into_iter().enumerate() {
            let node = &nodes[n % 2];
            let (_, expected) = run(&client, node, sql, "single").await;
            let (_, staged) = run(&client, node, sql, "scales").await;
            let stats = &staged["stats"];
            assert_eq!(staged["rows"], expected["rows"], "{sql}: {stats}");
            for decision in stats["adaptive"].as_array().into_iter().flatten() {
                let committed = stats["stages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|stage| stage["stage"] == decision["stage"])
                    .unwrap_or_else(|| panic!("{sql}: {decision} was not committed: {stats}"));
                assert_eq!(committed["tasks"], decision["tasks"], "{sql}: {stats}");
                let name = decision["decision"].as_str().unwrap();
                if name == "decision_failed" {
                    assert_eq!(
                        decision["tasks"], decision["planned_tasks"],
                        "{sql}: {stats}"
                    );
                    assert!(committed.get("planned_tasks").is_none(), "{sql}: {stats}");
                }
                decisions.push(name.to_string());
            }
            let committed = stats["stages"].as_array().cloned().unwrap_or_default();
            let reuses = stats["reused_stages"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            for reuse in &reuses {
                assert!(
                    committed
                        .iter()
                        .all(|stage| stage["stage"] != reuse["stage"]),
                    "{sql}: {stats}"
                );
                assert!(
                    committed
                        .iter()
                        .any(|stage| stage["stage"] == reuse["reuses"]),
                    "{sql}: {stats}"
                );
            }
            assert_eq!(!reuses.is_empty(), REUSED.contains(&sql), "{sql}: {stats}");
            reused += reuses.len();
            let retries = stats["task_retries"].as_u64().unwrap();
            let recomputed = stats["recomputed_tasks"].as_u64().unwrap();
            if retries + recomputed > 0 {
                recovered += 1;
            }
        }
        let count = |name: &str| {
            decisions
                .iter()
                .filter(|decision| *decision == name)
                .count()
        };
        eprintln!(
            "adaptive faults across processes (coalescing target {coalesce_target}): \
             {recovered} of {runs} queries recovered; {reused} stages reused; \
             decisions {decisions:?}"
        );
        assert!(recovered > 0, "no query met a fault");
        assert!(
            count("decision_failed") > 0,
            "no decision failed: {decisions:?}"
        );
        if phase == 0 {
            assert!(count("coalesced") > 0, "{decisions:?}");
        } else {
            assert!(count("split_skewed") > 0, "{decisions:?}");
        }

        // Every staged query removed its intermediate outputs.
        let start = Instant::now();
        loop {
            let left: Vec<_> = std::fs::read_dir(&intermediate)
                .unwrap()
                .map(|entry| entry.unwrap().file_name())
                .collect();
            if left.is_empty() {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(15), "{left:?}");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        for node in &mut nodes {
            node.kill();
        }
    }
}
