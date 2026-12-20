//! Staged queries count the requests of their intermediate storage in each
//! node's metrics, by the scope that made them.

use super::*;

/// The sum of the series `name` whose labels include all of `labels`.
fn total(text: &str, name: &str, labels: &[(&str, &str)]) -> f64 {
    text.lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| {
            let (series, value) = line.rsplit_once(' ')?;
            let (series_name, series_labels) = series.split_once('{')?;
            let series_labels = series_labels.strip_suffix('}')?;
            let matches = series_name == name
                && labels.iter().all(|(key, value)| {
                    series_labels
                        .split(',')
                        .any(|pair| pair == format!("{key}=\"{value}\""))
                });
            matches.then(|| value.parse::<f64>().ok()).flatten()
        })
        .sum()
}

const REQUESTS: &str = "sql_scales_io_requests_total";
const EVENTS: &str = "sql_scales_io_reader_events_total";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn staged_queries_count_their_intermediate_storage_requests() {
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
    for sql in [QUERIES[1], QUERIES[2]] {
        let (_, expected) = run(&client, &nodes[0], sql, "single").await;
        let (submitted, actual) = run(&client, &nodes[0], sql, "scales").await;
        assert_eq!(submitted["execution"]["mode"], "scales", "{submitted}");
        assert_eq!(actual["rows"], expected["rows"], "{sql}");
    }

    // A scope reaches the metrics when it ends: a task attempt's when the
    // attempt ends, a query's removal after the late write grace. Wait until
    // the removals were counted and two scrapes agree.
    let start = Instant::now();
    let mut previous = Vec::new();
    let texts = loop {
        let texts = vec![
            scrape(&client, &nodes[0]).await,
            scrape(&client, &nodes[1]).await,
        ];
        let removed: f64 = texts
            .iter()
            .map(|text| total(text, REQUESTS, &[("phase", "cleanup")]))
            .sum();
        let counts = |texts: &[String]| -> Vec<f64> {
            texts
                .iter()
                .map(|text| total(text, REQUESTS, &[]) + total(text, EVENTS, &[]))
                .collect()
        };
        if removed > 0.0 && counts(&texts) == counts(&previous) {
            break texts;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "intermediate storage requests did not settle:\n{}",
            texts.join("\n")
        );
        previous = texts;
        tokio::time::sleep(Duration::from_millis(500)).await;
    };
    let sum = |name: &str, labels: &[(&str, &str)]| -> u64 {
        texts
            .iter()
            .map(|text| total(text, name, labels))
            .sum::<f64>() as u64
    };
    let report = texts.join("\n");

    // Every reader checks the sizes of the data and index objects, passes
    // over the whole (small) index twice in one GET each, and fetches exactly
    // the bytes of the frames it delivers.
    for phase in ["task", "head"] {
        let opens = sum(EVENTS, &[("phase", phase), ("event", "open")]);
        assert!(opens > 0, "{phase}: {report}");
        for object in ["data", "index"] {
            let heads = sum(
                REQUESTS,
                &[("phase", phase), ("op", "head"), ("object", object)],
            );
            assert_eq!(heads, opens, "{phase} {object}: {report}");
        }
        let index_reads = sum(EVENTS, &[("phase", phase), ("event", "index_read")]);
        assert_eq!(index_reads, 2 * opens, "{phase}: {report}");
        let index_gets = sum(
            REQUESTS,
            &[("phase", phase), ("op", "ranged_get"), ("object", "index")],
        );
        assert_eq!(index_gets, 2 * opens, "{phase}: {report}");
        let data_bytes = sum(
            "sql_scales_io_get_bytes_total",
            &[("phase", phase), ("object", "data")],
        );
        let delivered = sum(
            "sql_scales_io_delivered_bytes_total",
            &[("phase", phase), ("delivery", "first")],
        );
        assert_eq!(data_bytes, delivered, "{phase}: {report}");
        assert!(delivered > 0, "{phase}: {report}");
    }
    // Each attempt writes its data and its index in one PUT each.
    let data_puts = sum(
        REQUESTS,
        &[("phase", "task"), ("op", "put"), ("object", "data")],
    );
    let index_puts = sum(
        REQUESTS,
        &[("phase", "task"), ("op", "put"), ("object", "index")],
    );
    assert!(data_puts > 0, "{report}");
    assert_eq!(data_puts, index_puts, "{report}");
    // Every request of a task attempt counts under its outcome.
    let task_requests = sum(REQUESTS, &[("phase", "task")]);
    let succeeded = sum(
        "sql_scales_attempt_io_requests_total",
        &[("outcome", "succeeded")],
    );
    assert_eq!(succeeded, task_requests, "{report}");
    // A local manifest commit writes a staging object and renames it.
    let manifests = sum(
        REQUESTS,
        &[
            ("phase", "coordinator"),
            ("op", "put"),
            ("object", "manifest"),
        ],
    );
    let renames = sum(
        REQUESTS,
        &[
            ("phase", "coordinator"),
            ("op", "rename"),
            ("object", "manifest"),
        ],
    );
    assert!(manifests > 0, "{report}");
    assert_eq!(renames, manifests, "{report}");
    // A local query directory goes in one removal per pass.
    assert!(
        sum(REQUESTS, &[("phase", "cleanup"), ("op", "delete_prefix")]) > 0,
        "{report}"
    );
    // Nothing failed, nothing was read twice.
    assert_eq!(
        sum("sql_scales_io_failed_requests_total", &[]),
        0,
        "{report}"
    );
    assert_eq!(sum(EVENTS, &[("event", "restart")]), 0, "{report}");
    assert_eq!(
        sum(
            "sql_scales_io_delivered_bytes_total",
            &[("delivery", "again")]
        ),
        0,
        "{report}"
    );
}
