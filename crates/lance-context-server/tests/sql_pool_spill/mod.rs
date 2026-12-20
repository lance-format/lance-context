//! A server killed while it spills leaves its spill files behind; a server
//! that starts on the same spill directory removes them, while the live
//! spill of another server sharing the directory survives.

use super::*;

/// A sort larger than the servers' 32 MiB pool, so it spills: the key is
/// not monotonic in `value`, and 4000037 is prime, so all keys differ and
/// the order is total. One sort key matters: before each spill, DataFusion
/// merges the buffered batches holding their keys too, as an array for one
/// key (twice the buffered data in all) but row-encoded for more (about
/// four times), which does not fit in the pool.
const SPILLING: &str = "SELECT value FROM generate_series(1, 4000000) \
                        ORDER BY (value * 7919) % 4000037";
const ROWS: u64 = 4_000_000;
/// The values with the smallest and the largest keys.
const FIRST: i64 = 3_613_621;
const LAST: i64 = 386_416;

/// The spill directory of process `pid` in `root`.
fn spill_dir_of(root: &Path, pid: u32) -> Option<PathBuf> {
    let prefix = format!("lance-sql-spill-{pid}-");
    std::fs::read_dir(root)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with(&prefix))
        })
}

/// The regular files under `path` with their sizes (none when it is gone).
fn files(path: &Path) -> Vec<(PathBuf, u64)> {
    let mut found = Vec::new();
    let mut pending = vec![path.to_path_buf()];
    while let Some(directory) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() {
                let size = entry.metadata().map_or(0, |metadata| metadata.len());
                found.push((entry.path(), size));
            }
        }
    }
    found
}

fn spilled(path: &Path) -> bool {
    files(path).iter().any(|(_, size)| *size > 0)
}

fn value(cell: &Value) -> Option<i64> {
    cell.as_i64()
        .or_else(|| cell.as_str().and_then(|text| text.parse().ok()))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_killed_servers_spill_files_are_removed_at_the_next_start_and_a_live_siblings_survive() {
    let dir = TempDir::new().unwrap();
    let data_dir = dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(dir.path().join("intermediate")).unwrap();
    let spill = dir.path().join("spill");
    let spill_setting = spill.to_str().unwrap().to_string();
    let settings = [
        ("SQL_SPILL_DIR", spill_setting.as_str()),
        ("SQL_MEMORY_LIMIT_BYTES", "33554432"),
        ("SQL_TARGET_PARTITIONS", "1"),
    ];
    let ports: Vec<_> = (0..2).map(|_| (free_port(), free_port())).collect();
    let pool = ports
        .iter()
        .enumerate()
        .map(|(i, (http, worker))| {
            format!("node-{i}=http://127.0.0.1:{http},http://127.0.0.1:{worker}")
        })
        .collect::<Vec<_>>()
        .join(";");
    let spawn = |i: usize| {
        Node::spawn_with(
            &format!("node-{i}"),
            &data_dir,
            &ports[i].0,
            &ports[i].1,
            &pool,
            &settings,
        )
    };
    let client = reqwest::Client::new();
    let mut nodes = vec![spawn(0), spawn(1)];
    for node in &mut nodes {
        node.wait_healthy(&client).await;
    }
    // A directory of each process's own, without files yet.
    let own: Vec<PathBuf> = nodes
        .iter()
        .map(|node| {
            let pid = node.child.as_ref().unwrap().id();
            spill_dir_of(&spill, pid).unwrap_or_else(|| panic!("no spill directory of {pid}"))
        })
        .collect();
    assert_ne!(own[0], own[1]);
    for path in &own {
        assert!(files(path).is_empty(), "{path:?}: {:?}", files(path));
    }

    // Each server sorts, and nobody reads the results yet, so the sorts'
    // spill files stay while the results wait.
    let mut results = Vec::new();
    let mut ids = Vec::new();
    for node in &nodes {
        let (status, submitted) = send(
            client
                .post(node.url("/api/v1/sql"))
                .json(&json!({"sql": SPILLING, "execution": "single"})),
        )
        .await;
        assert_eq!(status, 202, "{} {submitted}", node.id);
        results.push(format!(
            "{}?format=ndjson",
            submitted["results_url"].as_str().unwrap()
        ));
        ids.push(submitted["query_id"].as_str().unwrap().to_string());
    }
    let deadline = Instant::now() + Duration::from_secs(60);
    while !own.iter().all(|path| spilled(path)) {
        if Instant::now() >= deadline {
            let mut states = Vec::new();
            for (node, id) in nodes.iter().zip(&ids) {
                let (_, state) = send(client.get(node.url(&format!("/api/v1/queries/{id}")))).await;
                states.push(state);
            }
            panic!(
                "the sorts did not spill: {:?}\n{states:#?}\n{}\n{}",
                own.iter().map(|path| files(path)).collect::<Vec<_>>(),
                nodes[0].log_tail(),
                nodes[1].log_tail()
            );
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // Killed, node-0 cannot remove its files.
    nodes[0].kill();
    assert!(spilled(&own[0]), "{:?}", files(&own[0]));

    // node-0 starts again on the same directory: its startup sweep removes
    // the killed process's directory, not node-1's live one.
    nodes[0] = spawn(0);
    nodes[0].wait_healthy(&client).await;
    let pid = nodes[0].child.as_ref().unwrap().id();
    let restarted = spill_dir_of(&spill, pid).expect("the restarted server's directory");
    let deadline = Instant::now() + Duration::from_secs(30);
    while own[0].exists() {
        assert!(
            Instant::now() < deadline,
            "not swept: {:?}\n{}",
            files(&own[0]),
            nodes[0].log_tail()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(restarted.exists());
    assert!(spilled(&own[1]), "{:?}", files(&own[1]));
    let mut swept = (0.0, 0.0, 0.0);
    for node in &nodes {
        let text = scrape(&client, node).await;
        let read = |name: &str| sample(&text, name, &[]).unwrap_or(0.0);
        swept.0 += read("sql_spill_swept_directories_total");
        swept.1 += read("sql_spill_swept_bytes_total");
        swept.2 += read("sql_spill_sweep_errors_total");
    }
    assert_eq!(swept.0, 1.0, "{swept:?}");
    assert!(swept.1 > 0.0, "{swept:?}");
    assert_eq!(swept.2, 0.0, "{swept:?}");

    // node-1's spill was intact: its sort's result is complete and ordered.
    let text = client
        .get(nodes[1].url(&results[1]))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let records: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let last = records.last().unwrap();
    assert_eq!(last["type"], "complete", "{last}");
    assert_eq!(last["row_count"].as_u64(), Some(ROWS), "{last}");
    let rows: Vec<&Value> = records
        .iter()
        .filter(|record| record["type"] == "rows")
        .flat_map(|record| record["rows"].as_array().unwrap())
        .collect();
    assert_eq!(rows.len() as u64, ROWS);
    assert_eq!(value(&rows[0][0]), Some(FIRST), "{}", rows[0]);
    assert_eq!(value(&rows[rows.len() - 1][0]), Some(LAST));
    // The finished sort released its files.
    let deadline = Instant::now() + Duration::from_secs(10);
    while !files(&own[1]).is_empty() {
        assert!(Instant::now() < deadline, "{:?}", files(&own[1]));
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // Stopped with SIGTERM, node-1 exits and leaves no files.
    let pid = nodes[1].child.as_ref().unwrap().id().to_string();
    let signal = Command::new("kill")
        .args(["-TERM", pid.as_str()])
        .status()
        .unwrap();
    assert!(signal.success());
    let mut child = nodes[1].child.take().unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        assert!(Instant::now() < deadline, "node-1 did not exit");
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert!(status.success(), "{status}");
    assert!(files(&own[1]).is_empty(), "{:?}", files(&own[1]));
}
