//! Actual server processes discover each other through lease-backed etcd
//! records. Every mutation is confined to this test's unique prefix/leases.

use super::*;
use etcd_client::{Client, GetOptions, KeyValue};

async fn records(client: &mut Client, prefix: &str) -> Vec<KeyValue> {
    client
        .get(prefix, Some(GetOptions::new().with_prefix()))
        .await
        .unwrap()
        .kvs()
        .to_vec()
}

async fn wait_state(client: &reqwest::Client, node: &Node, expected: &str) {
    let start = Instant::now();
    loop {
        let (status, body) = send(client.get(node.url("/api/v1/sql/ready"))).await;
        if body["state"] == expected {
            assert_eq!(status, if expected == "ready" { 200 } else { 503 });
            return;
        }
        assert!(start.elapsed() < Duration::from_secs(30), "{body}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

async fn wait_exit(node: &mut Node) {
    let start = Instant::now();
    loop {
        if let Some(exit) = node.child.as_mut().unwrap().try_wait().unwrap() {
            assert!(exit.success(), "{exit}: {}", node.log_tail());
            return;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "{}",
            node.log_tail()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn terminate(node: &Node) {
    assert!(Command::new("kill")
        .args(["-TERM", &node.child.as_ref().unwrap().id().to_string()])
        .status()
        .unwrap()
        .success());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires isolated ETCD_TEST_ENDPOINTS"]
async fn registered_processes_join_fence_restart_and_drain() {
    let started = Instant::now();
    let endpoints =
        std::env::var("ETCD_TEST_ENDPOINTS").unwrap_or_else(|_| "http://127.0.0.1:2379".into());
    let mut registry = Client::connect(endpoints.split(',').collect::<Vec<_>>(), None)
        .await
        .unwrap();
    let prefix = format!("/sql-registration-process/{}", uuid::Uuid::new_v4());
    let nodes_prefix = format!("{prefix}/sql/pools/test/nodes/");
    let env = [
        ("ETCD_ENDPOINTS", endpoints.as_str()),
        ("ETCD_PREFIX", prefix.as_str()),
        ("SQL_POOL_REGISTRY", "test"),
        ("SQL_POOL_MAX_MEMBERS", "3"),
        ("SQL_REGISTRATION_LEASE_SECONDS", "10"),
        ("SQL_DRAIN_TIMEOUT_MS", "12000"),
    ];
    let dir = TempDir::new().unwrap();
    let data_dir = dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(dir.path().join("intermediate")).unwrap();
    let ports: Vec<_> = (0..3).map(|_| (free_port(), free_port())).collect();
    let member = |id: &str, index: usize| {
        format!(
            "{id}=http://127.0.0.1:{},http://127.0.0.1:{}",
            ports[index].0, ports[index].1
        )
    };
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .unwrap();
    let mut first = Node::spawn_with(
        "node-0",
        &data_dir,
        &ports[0].0,
        &ports[0].1,
        &member("node-0", 0),
        &env,
    );
    first.wait_healthy(&client).await;
    wait_until_ready(&client, &[&first], 1).await;
    create_store(&client, &first).await;
    let sql = "SELECT id, k, v FROM events ORDER BY id";
    let (_, expected) = run(&client, &first, sql, "single").await;

    // Each process configures only itself. No existing configuration changes
    // when the second server joins, including its outbound worker allowlist.
    let mut second = Node::spawn_with(
        "node-1",
        &data_dir,
        &ports[1].0,
        &ports[1].1,
        &member("node-1", 1),
        &env,
    );
    second.wait_healthy(&client).await;
    wait_until_ready(&client, &[&first, &second], 2).await;
    eprintln!("registration {:?}: both nodes joined", started.elapsed());
    let initial = records(&mut registry, &nodes_prefix).await;
    assert_eq!(initial.len(), 2);
    let old = &initial[1];
    assert!(old.key().ends_with(b"/node-1") && old.lease() != 0);
    let old_record: Value = serde_json::from_slice(old.value()).unwrap();
    for node in [&first, &second] {
        let body = pool_status(&client, node).await;
        assert_eq!(body["registration"]["ready"], true, "{body}");
        for mode in ["streaming", "scales"] {
            let (_, result) = run(&client, node, sql, mode).await;
            assert_eq!(result["rows"], expected["rows"]);
            assert_ran_distributed(&result);
        }
    }

    // A competing process cannot steal the logical node name or its lease.
    let mut duplicate_env = env.to_vec();
    duplicate_env.push(("SQL_NODE_ID", "node-1"));
    let mut duplicate = Node::spawn_with(
        "duplicate",
        &data_dir,
        &ports[2].0,
        &ports[2].1,
        &member("node-1", 2),
        &duplicate_env,
    );
    duplicate.wait_healthy(&client).await;
    wait_state(&client, &duplicate, "unavailable").await;
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let body = pool_status(&client, &duplicate).await;
            if body["registration"]["error"]
                .as_str()
                .is_some_and(|error| error.contains("registered by another process"))
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    let (status, body) = send(
        client
            .post(duplicate.url("/api/v1/sql"))
            .json(&json!({"sql": "SELECT 1"})),
    )
    .await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["code"], "pool_unavailable", "{body}");
    let after_duplicate = records(&mut registry, &nodes_prefix).await;
    assert_eq!(after_duplicate.len(), 2);
    assert_eq!(after_duplicate[1].value(), old.value());
    assert_eq!(after_duplicate[1].lease(), old.lease());
    duplicate.kill();
    eprintln!(
        "registration {:?}: duplicate node refused",
        started.elapsed()
    );

    // Losing the published lease permanently fences new admission in that
    // process. Already accepted result handles still work on their owner.
    let (status, accepted) = send(client.post(second.url("/api/v1/sql")).json(&json!({
        "sql": "SELECT CAST(7 AS INT) AS value", "execution": "single",
    })))
    .await;
    assert_eq!(status, 202, "{accepted}");
    registry.lease_revoke(old.lease()).await.unwrap();
    wait_state(&client, &second, "unavailable").await;
    wait_until_ready(&client, &[&first], 1).await;
    let (status, result) =
        send(client.get(second.url(accepted["results_url"].as_str().unwrap()))).await;
    assert_eq!(status, 200, "{result}");
    assert_eq!(result["rows"], json!([[7]]));
    let (status, body) = send(
        client
            .post(second.url("/api/v1/sql"))
            .json(&json!({"sql": "SELECT 1"})),
    )
    .await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["code"], "pool_unavailable", "{body}");
    second.kill();
    eprintln!("registration {:?}: revoked node fenced", started.elapsed());

    // Restart at the same advertised addresses creates a new process UUID
    // and lease; forwarding an old handle reports owner loss explicitly.
    second = Node::spawn_with(
        "node-1",
        &data_dir,
        &ports[1].0,
        &ports[1].1,
        &member("node-1", 1),
        &env,
    );
    second.wait_healthy(&client).await;
    wait_until_ready(&client, &[&first, &second], 2).await;
    eprintln!("registration {:?}: replacement joined", started.elapsed());
    let restarted = records(&mut registry, &nodes_prefix).await;
    assert_eq!(restarted.len(), 2);
    let new_record: Value = serde_json::from_slice(restarted[1].value()).unwrap();
    assert_ne!(restarted[1].lease(), old.lease());
    assert_ne!(new_record["instance_id"], old_record["instance_id"]);
    let (status, body) =
        send(client.get(first.url(accepted["status_url"].as_str().unwrap()))).await;
    assert_eq!(status, 410, "{body}");
    assert_eq!(body["error"]["code"], "owner_lost", "{body}");
    for mode in ["streaming", "scales"] {
        let (_, result) = run(&client, &second, sql, mode).await;
        assert_eq!(result["rows"], expected["rows"]);
        assert_ran_distributed(&result);
    }

    // Drain keeps the registration alive while an accepted query's result
    // stream remains open. Lease revocation follows the end of draining.
    let (status, submitted) = send(client.post(second.url("/api/v1/sql")).json(&json!({
        "sql": "SELECT count(*) FROM generate_series(1, 1000000000000)",
        "execution": "single",
    })))
    .await;
    assert_eq!(status, 202, "{submitted}");
    let response = client
        .get(second.url(&format!(
            "{}?format=ndjson",
            submitted["results_url"].as_str().unwrap()
        )))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let stream = tokio::spawn(async move { response.text().await.unwrap() });
    terminate(&second);
    wait_state(&client, &second, "draining").await;
    eprintln!("registration {:?}: replacement draining", started.elapsed());
    let draining = records(&mut registry, &nodes_prefix).await;
    assert_eq!(draining.len(), 2);
    assert_eq!(draining[1].lease(), restarted[1].lease());
    wait_until_ready(&client, &[&first], 1).await;
    let text = tokio::time::timeout(Duration::from_secs(60), stream)
        .await
        .unwrap()
        .unwrap();
    let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    assert_eq!(last["type"], "error", "{text}");
    assert_eq!(last["error"]["code"], "shutting_down", "{text}");
    wait_exit(&mut second).await;
    eprintln!("registration {:?}: replacement exited", started.elapsed());
    tokio::time::timeout(Duration::from_secs(10), async {
        while records(&mut registry, &nodes_prefix).await.len() != 1 {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    wait_until_ready(&client, &[&first], 1).await;
    let (_, result) = run(&client, &first, sql, "single").await;
    assert_eq!(result["rows"], expected["rows"]);
    terminate(&first);
    wait_exit(&mut first).await;
    assert!(records(&mut registry, &nodes_prefix).await.is_empty());
}

/// A staged query keeps placing tasks while another registered member
/// drains on SIGTERM and its lease goes. The owner then discards every
/// member's readiness until a probe shows the members observed the change,
/// and the query's tasks wait for a ready member instead of failing. Needs
/// a server built with the `sql-fault-injection` feature.
#[cfg(feature = "sql-fault-injection")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires isolated ETCD_TEST_ENDPOINTS"]
async fn staged_queries_survive_a_registered_member_draining_away() {
    let endpoints =
        std::env::var("ETCD_TEST_ENDPOINTS").unwrap_or_else(|_| "http://127.0.0.1:2379".into());
    let mut registry = Client::connect(endpoints.split(',').collect::<Vec<_>>(), None)
        .await
        .unwrap();
    let prefix = format!("/sql-registration-drain/{}", uuid::Uuid::new_v4());
    let nodes_prefix = format!("{prefix}/sql/pools/test/nodes/");
    let env = [
        ("ETCD_ENDPOINTS", endpoints.as_str()),
        ("ETCD_PREFIX", prefix.as_str()),
        ("SQL_POOL_REGISTRY", "test"),
        ("SQL_POOL_MAX_MEMBERS", "3"),
        ("SQL_REGISTRATION_LEASE_SECONDS", "10"),
        ("SQL_DRAIN_TIMEOUT_MS", "12000"),
    ];
    // The first attempt of every task on the members that stay takes a
    // while, so the query still places tasks once the drained member's
    // lease is gone.
    let mut slow = env.to_vec();
    slow.push(("SQL_SCALES_FAULTS", "seed=1,slow=1,delay_ms=1500"));
    let dir = TempDir::new().unwrap();
    let data_dir = dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(dir.path().join("intermediate")).unwrap();
    let ports: Vec<_> = (0..3).map(|_| (free_port(), free_port())).collect();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .unwrap();
    let mut nodes = Vec::new();
    for (index, (http, worker)) in ports.iter().enumerate() {
        let id = format!("node-{index}");
        let mut node = Node::spawn_with(
            &id,
            &data_dir,
            http,
            worker,
            &format!("{id}=http://127.0.0.1:{http},http://127.0.0.1:{worker}"),
            if index < 2 {
                slow.as_slice()
            } else {
                env.as_slice()
            },
        );
        node.wait_healthy(&client).await;
        nodes.push(node);
    }
    wait_until_ready(&client, &[&nodes[0], &nodes[1], &nodes[2]], 3).await;
    assert_eq!(records(&mut registry, &nodes_prefix).await.len(), 3);
    create_store(&client, &nodes[0]).await;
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
    loop {
        let mut running = 0;
        for node in &nodes[..2] {
            running += pool_status(&client, node).await["worker"]["running_tasks"]
                .as_u64()
                .unwrap();
        }
        if running > 0 {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "the staged query ran no task"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    terminate(&nodes[2]);
    wait_exit(&mut nodes[2]).await;
    tokio::time::timeout(Duration::from_secs(10), async {
        while records(&mut registry, &nodes_prefix).await.len() != 2 {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("the drained member kept its registration");
    eprintln!("drain {:?}: node-2 left", start.elapsed());

    let (status, result) =
        send(client.get(nodes[0].url(submitted["results_url"].as_str().unwrap()))).await;
    assert_eq!(status, 200, "{result}");
    assert_eq!(result["rows"], expected["rows"], "{}", result["stats"]);
    eprintln!(
        "drain {:?}: staged query succeeded: {}",
        start.elapsed(),
        result["stats"]
    );

    // The two members that stay settle and run staged queries again.
    wait_until_ready(&client, &[&nodes[0], &nodes[1]], 2).await;
    let (_, again) = run(&client, &nodes[1], sql, "scales").await;
    assert_eq!(again["rows"], expected["rows"]);
    for node in &nodes[..2] {
        terminate(node);
    }
    for node in &mut nodes[..2] {
        wait_exit(node).await;
    }
    assert!(records(&mut registry, &nodes_prefix).await.is_empty());
}
