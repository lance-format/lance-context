//! The exchange codec across processes. Each owner's
//! `SQL_EXCHANGE_COMPRESSION` applies to the exchanges of the queries it
//! owns, a request may name another codec, and every codec returns the same
//! rows. Each owner reports what its queries' exchanges cost and counts
//! their bytes by codec in its metrics.

use std::collections::BTreeMap;

use super::*;

const EXCHANGE_BYTES: &str = "sql_exchange_bytes_total";

/// Submit `sql` through `node` as a streaming query asking for `codec`, and
/// read the JSON result; returns the submit response and the result.
async fn run_with_codec(
    client: &reqwest::Client,
    node: &Node,
    sql: &str,
    codec: Option<&str>,
) -> (Value, Value) {
    let mut body = json!({"sql": sql, "execution": "streaming"});
    if let Some(codec) = codec {
        body["exchange_compression"] = json!(codec);
    }
    let (status, submitted) = send(client.post(node.url("/api/v1/sql")).json(&body)).await;
    assert_eq!(status, 202, "{} {body}: {submitted}", node.id);
    let (status, result) =
        send(client.get(node.url(submitted["results_url"].as_str().unwrap()))).await;
    assert_eq!(status, 200, "{} {body}: {result}", node.id);
    (submitted, result)
}

fn number(value: &Value, context: &str) -> u64 {
    value
        .as_u64()
        .unwrap_or_else(|| panic!("{context}: {value}"))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn owners_compress_their_exchanges_as_configured_and_count_them() {
    let dir = TempDir::new().unwrap();
    let data_dir = dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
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
    // node-0's queries use Zstandard unless they ask otherwise; node-1 keeps
    // the default.
    let owners = ["zstd", "lz4"];
    let mut nodes: Vec<Node> = ports
        .iter()
        .enumerate()
        .map(|(i, (http, worker))| {
            let env: &[(&str, &str)] = if i == 0 {
                &[("SQL_EXCHANGE_COMPRESSION", "zstd")]
            } else {
                &[]
            };
            Node::spawn_with(&format!("node-{i}"), &data_dir, http, worker, &pool, env)
        })
        .collect();
    for node in &mut nodes {
        node.wait_healthy(&client).await;
    }
    wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
    create_store(&client, &nodes[0]).await;

    // Received bytes each owner's queries exchanged, by codec and size.
    let mut counted = [BTreeMap::new(), BTreeMap::new()];
    for sql in [QUERIES[1], QUERIES[2], QUERIES[4]] {
        let (_, expected) = run(&client, &nodes[0], sql, "single").await;
        for (owner, node) in nodes.iter().enumerate() {
            for requested in [None, Some("lz4"), Some("zstd"), Some("none")] {
                let context = format!("{} asking for {requested:?}: {sql}", node.id);
                let (submitted, result) = run_with_codec(&client, node, sql, requested).await;
                assert_eq!(result["rows"], expected["rows"], "{context}");
                assert_ran_distributed(&result);
                let used = requested.unwrap_or(owners[owner]);
                assert_eq!(
                    submitted["execution"]["distribution"]["exchange_compression"], used,
                    "{context}: {submitted}"
                );
                let stats = &result["stats"];
                let exchange = &stats["exchange"];
                assert_eq!(exchange["compression"], used, "{context}: {stats}");
                let wire = number(&exchange["wire_bytes"], &context);
                let uncompressed = number(&exchange["uncompressed_bytes"], &context);
                assert_eq!(
                    Some(wire),
                    stats["shuffle_bytes"].as_u64(),
                    "{context}: {stats}"
                );
                assert!(
                    number(&exchange["messages"], &context) > 0,
                    "{context}: {stats}"
                );
                assert!(
                    number(&exchange["sent_bytes"], &context) >= wire,
                    "{context}: {stats}"
                );
                if used == "none" {
                    assert_eq!(uncompressed, wire, "{context}: {stats}");
                }
                for stage in stats["stages"].as_array().unwrap() {
                    let exchange = &stage["exchange"];
                    assert_eq!(
                        exchange["wire_bytes"], stage["shuffle_bytes"],
                        "{context}: {stage}"
                    );
                    assert!(exchange.get("compression").is_none(), "{context}: {stage}");
                }
                for (size, bytes) in [("wire", wire), ("uncompressed", uncompressed)] {
                    *counted[owner].entry((used, size)).or_insert(0) += bytes;
                }
            }
        }
    }

    // Each owner counted its own queries' bytes under the codec they used.
    // A query's metrics are recorded as it finishes, so wait for them.
    let start = Instant::now();
    loop {
        let mut found = [BTreeMap::new(), BTreeMap::new()];
        let mut texts = Vec::new();
        for (owner, node) in nodes.iter().enumerate() {
            let text = scrape(&client, node).await;
            for key in counted[owner].keys() {
                let (codec, size) = *key;
                let value = sample(
                    &text,
                    EXCHANGE_BYTES,
                    &[("compression", codec), ("size", size)],
                );
                found[owner].insert(*key, value.unwrap_or(0.0) as u64);
            }
            texts.push(text);
        }
        if found == counted {
            assert!(
                texts
                    .iter()
                    .all(|text| text.contains(&format!("# TYPE {EXCHANGE_BYTES} counter"))),
                "the series is described"
            );
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "exchanged bytes by codec: counted {found:?}, the queries reported {counted:?}"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}
