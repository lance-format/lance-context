//! A scale-factor-0.01 fixture, generated, registered and queried end to end
//! through the REST API by the benchmark runner: every TPC-H query, in
//! single mode and distributed across a two-node pool (streaming and
//! staged), matches DataFusion run over the same rows in memory.
//!
//! The official answers are for scale factor 1; `official_answers_at_sf1`
//! (ignored by default, run it with `--release -- --ignored`) checks them,
//! and with `TPCH_SF1_ANSWERS=<dir>` another set of answers as well (for
//! instance DuckDB's published ones; see `Verify::answers_in`).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};
use datafusion::datasource::MemTable;
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::prelude::SessionContext;
use futures::TryStreamExt;
use lance_context_core::RolloutRegistry;
use lance_context_query::catalog::StaticDirectory;
use lance_context_query::engine::join_order::{self, Pricing};
use lance_context_query::engine::{EngineConfig, PreparedQuery, QueryEngine, QueryRequest};
use lance_context_query::pool::{MemberState, NodePool, PoolConfig, PoolMember, PROTOCOL_VERSION};
use lance_context_query::scales::{FaultInjector, FaultRates, ScalesConfig, SeededFaults};
use lance_context_query::service::{
    PoolSetup, QueryRuntime, QueryService, ServiceConfig, StreamingConfig,
};
use lance_context_query::source::{DatasetOpenerConfig, LanceDatasetOpener};
use lance_context_query::worker::WorkerConfig;
use lance_context_tpch::answers::{Answer, Cell};
use lance_context_tpch::client::{Client, Submission};
use lance_context_tpch::fixture::{self, FixtureOptions, Manifest};
use lance_context_tpch::generate;
use lance_context_tpch::queries::QUERIES;
use lance_context_tpch::run::{self, RunOptions, Sample, SampleSink, Verify};
use lance_context_tpch::schema::Table;

const SCALE_FACTOR: f64 = 0.01;

/// Rows of each table at scale factor 0.01 (dbgen's counts).
const ROWS: [(Table, u64); 8] = [
    (Table::Region, 5),
    (Table::Nation, 25),
    (Table::Supplier, 100),
    (Table::Customer, 1_500),
    (Table::Part, 2_000),
    (Table::PartSupp, 8_000),
    (Table::Orders, 15_000),
    (Table::LineItem, 60_175),
];

fn options(dir: &Path, scale_factor: f64) -> FixtureOptions {
    let mut options = FixtureOptions::new(dir.join("data").to_str().unwrap(), scale_factor);
    // Several fragments for the larger tables.
    options.rows_per_fragment = 5_000;
    options.concurrency = 4;
    options
}

/// Collects samples in memory.
#[derive(Default)]
struct Collect(Mutex<Vec<Sample>>);

impl SampleSink for Collect {
    fn write(&self, sample: &Sample) -> anyhow::Result<()> {
        self.0.lock().unwrap().push(sample.clone());
        Ok(())
    }
}

fn engine(manifest: &Manifest) -> QueryEngine {
    let directory = manifest
        .tables
        .iter()
        .fold(StaticDirectory::new(), |directory, table| {
            directory.with_table(fixture::REGISTRY_KIND, &table.name, &table.uri)
        });
    QueryEngine::new(
        EngineConfig {
            target_partitions: 4,
            ..Default::default()
        },
        Arc::new(directory),
        Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
        Arc::new(RuntimeEnv::default()),
    )
}

struct Node {
    base: String,
    service: QueryService,
    http: tokio::task::JoinHandle<()>,
}

impl Drop for Node {
    fn drop(&mut self) {
        self.http.abort();
    }
}

/// `nodes` in-process nodes over `manifest`'s tables, in one pool when
/// there are several, staging intermediate outputs in `intermediate`,
/// injecting `faults` into staged execution and reusing the equal stages of
/// staged queries when `reuse_exchanges`.
async fn start_nodes(
    manifest: &Manifest,
    nodes: usize,
    intermediate: Option<&Path>,
    faults: Option<&Arc<SeededFaults>>,
    reuse_exchanges: bool,
) -> Vec<Node> {
    let mut listeners = Vec::new();
    let mut members = Vec::new();
    for index in 0..nodes {
        let http = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        members.push(
            PoolMember::parse(&format!(
                "node-{index}=http://{},http://{}",
                http.local_addr().unwrap(),
                worker.local_addr().unwrap()
            ))
            .unwrap(),
        );
        listeners.push((http, worker));
    }
    let mut started = Vec::new();
    for (index, (http, worker)) in listeners.into_iter().enumerate() {
        let id = members[index].node_id.clone();
        let mut config = ServiceConfig::new(&id);
        config.ndjson_rows_per_record = 500;
        let runtime = QueryRuntime::dedicated(&format!("tpch-{id}"), 2).unwrap();
        let service = if nodes == 1 {
            QueryService::new(engine(manifest), runtime, config).unwrap()
        } else {
            let mut pool = PoolConfig::new(members.clone());
            pool.probe_interval = Duration::from_millis(100);
            let mut streaming = StreamingConfig::default();
            // A task per fragment, capped at the ready members.
            streaming.scan.bytes_per_task = 1;
            let setup = PoolSetup {
                pool: NodePool::new(&id, PROTOCOL_VERSION, pool).unwrap(),
                worker: WorkerConfig::default(),
                streaming,
                scales: intermediate.map(|dir| ScalesConfig {
                    faults: faults.map(|faults| Arc::clone(faults) as Arc<dyn FaultInjector>),
                    reuse_exchanges,
                    ..ScalesConfig::new(dir.to_str().unwrap().to_string())
                }),
                listener: worker,
            };
            QueryService::with_pool(engine(manifest), runtime, config, setup).unwrap()
        };
        let base = format!("http://{}", http.local_addr().unwrap());
        let app = lance_context_query::http::router::<()>(service.clone());
        let http = tokio::spawn(async move {
            axum::serve(http, app).await.unwrap();
        });
        started.push(Node {
            base,
            service,
            http,
        });
    }
    if nodes > 1 {
        let start = Instant::now();
        while !started.iter().all(|node| {
            node.service
                .pool_status()
                .iter()
                .filter(|member| member.state == MemberState::Ready)
                .count()
                == nodes
        }) {
            assert!(
                start.elapsed() < Duration::from_secs(20),
                "the pool did not converge"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
    started
}

/// Every query's results from DataFusion over the generated rows in memory.
async fn reference(scale_factor: f64) -> BTreeMap<u8, Answer> {
    let context = SessionContext::new();
    for table in Table::ALL {
        let batches: Vec<_> = generate::batches(table, scale_factor, 1, 1, 8_192).collect();
        let memory = MemTable::try_new(table.schema(), vec![batches]).unwrap();
        context
            .register_table(table.name(), Arc::new(memory))
            .unwrap();
    }
    // NULL as the runner's cells show it (Q17 is NULL at scale factor 0.01:
    // no part qualifies).
    let options = FormatOptions::default().with_null("NULL");
    let mut answers = BTreeMap::new();
    for query in QUERIES {
        let sql = query.sql_at(scale_factor);
        let batches = context.sql(&sql).await.unwrap().collect().await.unwrap();
        let schema = context.sql(&sql).await.unwrap().schema().inner().clone();
        let columns: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();
        let mut rows = Vec::new();
        for batch in &batches {
            let formatters: Vec<_> = batch
                .columns()
                .iter()
                .map(|column| ArrayFormatter::try_new(column.as_ref(), &options).unwrap())
                .collect();
            for row in 0..batch.num_rows() {
                rows.push(
                    formatters
                        .iter()
                        .map(|formatter| formatter.value(row).to_string())
                        .collect(),
                );
            }
        }
        answers.insert(query.number, Answer::new(columns, rows));
    }
    answers
}

fn run_options(nodes: &[Node], modes: &[&str], verify: Verify) -> RunOptions {
    RunOptions {
        label: "end-to-end".to_string(),
        endpoints: nodes.iter().map(|node| node.base.clone()).collect(),
        modes: modes.iter().map(|mode| mode.to_string()).collect(),
        queries: QUERIES.iter().map(|query| query.number).collect(),
        warmups: 0,
        iterations: 1,
        streams: 1,
        timeout: Duration::from_secs(300),
        verify,
        exchange_compression: None,
        history_samples: false,
    }
}

fn assert_all_right(samples: &[Sample]) {
    let wrong: Vec<String> = samples
        .iter()
        .filter(|sample| !sample.ok() || sample.verified != Some(true))
        .map(|sample| {
            format!(
                "{} Q{}: error {:?} mismatch {:?}",
                sample.mode, sample.query, sample.run.error, sample.mismatch
            )
        })
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fixture_is_committed_registered_and_described() {
    let dir = tempfile::tempdir().unwrap();
    let options = options(dir.path(), SCALE_FACTOR);
    let manifest = fixture::generate(&options).await.unwrap();
    assert_eq!(manifest.format, Manifest::FORMAT);
    assert_eq!(manifest.generator.name, "tpchgen");
    assert_eq!(manifest.generator.version, "4.0.0");
    assert!(!manifest.layout.data_storage_version.is_empty());
    for (table, rows) in ROWS {
        let info = manifest.table(table.name()).unwrap();
        assert_eq!(info.rows, rows, "{table}");
        // Version 1 creates the table, version 2 holds every row.
        assert_eq!(info.version, 2, "{table}");
        assert_eq!(info.parts, options.parts(table), "{table}");
        assert_eq!(info.fragments, info.parts as usize, "{table}");
        assert!(info.bytes > 0, "{table}");
        assert_eq!(info.columns.len(), table.schema().fields().len());
    }
    assert_eq!(manifest.table("lineitem").unwrap().fragments, 13);
    assert_eq!(manifest.table("region").unwrap().fragments, 1);

    // Registered for the server's SQL catalog.
    let registry = manifest.registry.clone().unwrap();
    assert!(registry.uri.ends_with("_registry.generic.lance"));
    let mut entries = RolloutRegistry::open_or_create(&registry.uri, None)
        .await
        .unwrap()
        .list()
        .await
        .unwrap();
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    let mut expected: Vec<(String, String)> = manifest
        .tables
        .iter()
        .map(|table| (table.name.clone(), table.uri.clone()))
        .collect();
    expected.sort();
    let registered: Vec<(String, String)> = entries
        .into_iter()
        .map(|entry| (entry.name, entry.uri))
        .collect();
    assert_eq!(registered, expected);

    // The manifest round-trips through its file.
    let path = dir.path().join("manifest.json");
    std::fs::write(&path, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
    assert_eq!(Manifest::read(&path).unwrap(), manifest);

    // Existing tables are kept unless replacement is asked for.
    let again = fixture::generate(&options).await.unwrap_err();
    assert!(format!("{again:#}").contains("--overwrite"), "{again:#}");
    let mut replace = options.clone();
    replace.overwrite = true;
    let replaced = fixture::generate(&replace).await.unwrap();
    for table in &replaced.tables {
        let before = manifest.table(&table.name).unwrap();
        assert_eq!(table.rows, before.rows);
        assert!(table.version > before.version);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn every_query_matches_the_reference_single_and_distributed() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = fixture::generate(&options(dir.path(), SCALE_FACTOR))
        .await
        .unwrap();
    let answers = Arc::new(reference(SCALE_FACTOR).await);
    assert_eq!(answers.len(), 22);
    assert!(answers.values().all(|answer| !answer.rows.is_empty()));

    // One node: single mode (and auto, which stays single without a pool).
    let nodes = start_nodes(&manifest, 1, None, None, false).await;
    let sink = Arc::new(Collect::default());
    let samples = run::run(
        &run_options(
            &nodes,
            &["single", "auto"],
            Verify::Answers(Arc::clone(&answers)),
        ),
        &manifest,
        sink.clone(),
    )
    .await
    .unwrap();
    assert_eq!(samples.len(), 44);
    assert_eq!(sink.0.lock().unwrap().len(), 44);
    assert_all_right(&samples);
    let schemas: BTreeMap<_, _> = samples
        .iter()
        .filter(|sample| sample.mode == "single")
        .map(|sample| (sample.query, sample.run.schema.clone()))
        .collect();
    assert_eq!(schemas.len(), 22);
    for sample in &samples {
        assert_eq!(sample.run.execution["mode"], "single", "Q{}", sample.query);
        // Each query's tables are pinned to the fixture's versions.
        let bindings = sample.run.bindings.as_array().unwrap();
        let query = &QUERIES[usize::from(sample.query) - 1];
        let fields = sample.run.schema["fields"].as_array().unwrap();
        assert_eq!(fields.len(), answers[&sample.query].columns.len());
        assert!(fields.iter().all(|field| field["type"].is_string()
            && field["nullable"].is_boolean()
            && field["encoding"].is_string()));
        assert_eq!(schemas[&sample.query], sample.run.schema);
        // The serialized artifact retains the actual scaled SQL and complete
        // result schema, even though row buffers/column names are transient.
        let stored = serde_json::to_value(sample).unwrap();
        assert_eq!(stored["sql"], query.sql_at(SCALE_FACTOR).as_ref());
        assert_eq!(stored["schema"], sample.run.schema);
        assert_eq!(bindings.len(), query.tables.len(), "Q{}", sample.query);
        assert!(bindings.iter().all(|binding| binding["version"] == 2));
        let stats = &sample.run.stats;
        assert!(stats["planning_ms"].as_f64().is_some());
        assert!(stats["execution_ms"].as_f64().is_some());
        assert_eq!(sample.run.row_count, stats["rows"].as_u64().unwrap());
        assert!(sample.run.total_ms >= sample.run.submit_ms);
    }
    // Historical samples remain readable, with unavailable evidence unknown.
    let mut legacy = serde_json::to_value(&samples[0]).unwrap();
    let fields = legacy.as_object_mut().unwrap();
    fields.remove("sql");
    fields.remove("schema");
    let legacy: run::Sample = serde_json::from_value(legacy).unwrap();
    assert!(legacy.ok());
    assert!(legacy.run.sql.is_none());
    assert!(legacy.run.schema.is_null());
    drop(nodes);

    // Two nodes: forced streaming and staged execution distribute the
    // queries; every result is still the reference's.
    let intermediate = dir.path().join("intermediate");
    std::fs::create_dir_all(&intermediate).unwrap();
    let nodes = start_nodes(&manifest, 2, Some(&intermediate), None, false).await;
    let options = run_options(
        &nodes,
        &["streaming", "scales"],
        Verify::Answers(Arc::clone(&answers)),
    );
    // What the run ran against: both nodes' pool diagnostics.
    let environment = run::environment(&options, &manifest, Some("test-revision"))
        .await
        .unwrap();
    assert_eq!(environment["engine_revision"], "test-revision");
    assert_eq!(
        environment["fixture"]["tables"].as_array().unwrap().len(),
        8
    );
    let endpoints = environment["endpoints"].as_array().unwrap();
    assert_eq!(endpoints.len(), 2);
    for (index, endpoint) in endpoints.iter().enumerate() {
        assert_eq!(endpoint["pool"]["node_id"], format!("node-{index}"));
        assert_eq!(endpoint["pool"]["members"].as_array().unwrap().len(), 2);
    }
    let samples = run::run(&options, &manifest, Arc::new(Collect::default()))
        .await
        .unwrap();
    assert_all_right(&samples);
    for sample in &samples {
        let query = &QUERIES[usize::from(sample.query) - 1];
        assert_eq!(
            sample.run.sql.as_deref(),
            Some(query.sql_at(SCALE_FACTOR).as_ref())
        );
        assert_eq!(
            schemas[&sample.query], sample.run.schema,
            "{} Q{}",
            sample.mode, sample.query
        );
    }
    for mode in ["streaming", "scales"] {
        let distributed: Vec<u8> = samples
            .iter()
            .filter(|sample| {
                sample.mode == mode
                    && sample.run.execution["mode"] == mode
                    && sample.run.stats["remote_execution_tasks"].as_u64() > Some(0)
            })
            .map(|sample| sample.query)
            .collect();
        assert!(
            distributed.len() >= 20,
            "{mode}: queries with remote tasks: {distributed:?}"
        );
    }
    // Staged queries remove their intermediate outputs when they end (in
    // the background, so the last query's may take a moment).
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
    // Both nodes owned queries.
    let owners: std::collections::BTreeSet<&str> = samples
        .iter()
        .filter_map(|sample| sample.run.owner["node"].as_str())
        .collect();
    assert_eq!(owners.len(), 2, "{owners:?}");

    // The summary totals the modes, which all succeeded.
    let summaries = run::summarize(&samples);
    assert_eq!(summaries.len(), 2);
    for summary in &summaries {
        assert!(summary.sum_of_medians_ms.is_some());
        assert_eq!(summary.queries.len(), 22);
    }
    drop(nodes);

    // Staged execution recovers from faults at every point (failed and
    // duplicated attempts, failed reads, lost committed outputs) with the
    // reference's results. The members make the same seeded choices.
    let faults = Arc::new(SeededFaults::new(
        23,
        FaultRates {
            before_task: 0.1,
            while_writing: 0.1,
            after_write: 0.1,
            before_read: 0.1,
            lose: 0.2,
            duplicate: 0.1,
            ..FaultRates::default()
        },
        1,
    ));
    let nodes = start_nodes(&manifest, 2, Some(&intermediate), Some(&faults), false).await;
    let samples = run::run(
        &run_options(&nodes, &["scales"], Verify::Answers(Arc::clone(&answers))),
        &manifest,
        Arc::new(Collect::default()),
    )
    .await
    .unwrap();
    assert_eq!(samples.len(), 22);
    assert_all_right(&samples);
    let count = |sample: &Sample, stat: &str| sample.run.stats[stat].as_u64().unwrap_or(0);
    let recovered = samples
        .iter()
        .filter(|sample| count(sample, "task_retries") + count(sample, "recomputed_tasks") > 0)
        .count();
    let injected = faults.injected();
    assert!(
        injected.before_task > 0
            && injected.while_writing > 0
            && injected.after_write > 0
            && injected.before_read > 0
            && injected.lost > 0
            && injected.duplicates > 0,
        "{injected:?}"
    );
    assert!(recovered >= 10, "only {recovered} queries recovered");
    println!("TPC-H under faults: {injected:?}; {recovered} of 22 queries recovered");
}

/// Streaming exchanges return the reference's answers with every codec a
/// run can ask for, and each distributed query reports the codec it used.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn every_query_matches_the_reference_with_every_exchange_codec() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = fixture::generate(&options(dir.path(), SCALE_FACTOR))
        .await
        .unwrap();
    let answers = Arc::new(reference(SCALE_FACTOR).await);
    let nodes = start_nodes(&manifest, 2, None, None, false).await;
    for codec in ["none", "lz4", "zstd"] {
        let options = RunOptions {
            exchange_compression: Some(codec.to_string()),
            ..run_options(
                &nodes,
                &["streaming"],
                Verify::Answers(Arc::clone(&answers)),
            )
        };
        let samples = run::run(&options, &manifest, Arc::new(Collect::default()))
            .await
            .unwrap();
        assert_eq!(samples.len(), 22, "{codec}");
        assert_all_right(&samples);
        let mut distributed = 0;
        for sample in &samples {
            let context = format!("{codec} Q{}", sample.query);
            assert_eq!(
                sample.exchange_compression.as_deref(),
                Some(codec),
                "{context}"
            );
            let distribution = &sample.run.execution["distribution"];
            if distribution["distributed"] == true {
                distributed += 1;
                assert_eq!(distribution["exchange_compression"], codec, "{context}");
            } else {
                assert!(
                    distribution["exchange_compression"].is_null(),
                    "{context}: {distribution}"
                );
            }
        }
        assert!(
            distributed >= 20,
            "{codec}: {distributed} distributed queries"
        );
    }
}

/// Staged execution that runs equal stages once: TPC-H Q15 reads its
/// revenue view twice, and Q2 and Q11 repeat joins in a subquery. Every
/// result is still the reference's, also when committed outputs are lost,
/// and every query reports what it reused consistently with what it ran.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn staged_queries_run_equal_stages_once() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = fixture::generate(&options(dir.path(), SCALE_FACTOR))
        .await
        .unwrap();
    let answers = Arc::new(reference(SCALE_FACTOR).await);
    let intermediate = dir.path().join("intermediate");
    std::fs::create_dir_all(&intermediate).unwrap();
    let faults = Arc::new(SeededFaults::new(
        29,
        FaultRates {
            before_read: 0.1,
            lose: 0.3,
            duplicate: 0.1,
            ..FaultRates::default()
        },
        1,
    ));
    for faults in [None, Some(&faults)] {
        let nodes = start_nodes(&manifest, 2, Some(&intermediate), faults, true).await;
        let samples = run::run(
            &run_options(&nodes, &["scales"], Verify::Answers(Arc::clone(&answers))),
            &manifest,
            Arc::new(Collect::default()),
        )
        .await
        .unwrap();
        assert_eq!(samples.len(), 22);
        assert_all_right(&samples);
        let mut reused = BTreeMap::new();
        for sample in &samples {
            let stats = &sample.run.stats;
            let Some(stages) = stats["reused_stages"].as_array() else {
                continue;
            };
            let committed: Vec<u64> = stats["stages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|stage| stage["stage"].as_u64().unwrap())
                .collect();
            for stage in stages {
                assert!(
                    !committed.contains(&stage["stage"].as_u64().unwrap()),
                    "Q{}: {stats}",
                    sample.query
                );
                assert!(
                    committed.contains(&stage["reuses"].as_u64().unwrap()),
                    "Q{}: {stats}",
                    sample.query
                );
            }
            reused.insert(sample.query, stages.len());
        }
        println!(
            "TPC-H staged with exchange reuse (faults: {}): reused stages by query {reused:?}",
            faults.is_some()
        );
        for query in [2, 11, 15] {
            assert!(reused.contains_key(&query), "Q{query}: {reused:?}");
        }
        if let Some(faults) = faults {
            assert!(faults.injected().lost > 0, "{:?}", faults.injected());
        }
        drop(nodes);
    }
}

/// The official answers at scale factor 1, on one node. Generates about
/// 1 GB; run with `cargo test -p lance-context-tpch --release -- --ignored`.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
#[ignore = "scale factor 1: about 1 GB and a minute in release builds"]
async fn official_answers_at_sf1() {
    let dir = tempfile::tempdir().unwrap();
    let mut options = options(dir.path(), 1.0);
    options.rows_per_fragment = 1 << 20;
    let manifest = fixture::generate(&options).await.unwrap();
    let nodes = start_nodes(&manifest, 1, None, None, false).await;
    let samples = run::run(
        &run_options(&nodes, &["single"], Verify::Official),
        &manifest,
        Arc::new(Collect::default()),
    )
    .await
    .unwrap();
    for sample in &samples {
        eprintln!(
            "Q{:<2} {:>9.1} ms  {:>6} rows  verified {:?}",
            sample.query, sample.run.total_ms, sample.run.row_count, sample.verified
        );
    }
    assert_all_right(&samples);

    // The official Q17 answer, 348406.02, is corrected to 348406.05: the
    // qualifying extended prices sum to exactly 2438842.38 (decimal
    // arithmetic), and 2438842.38 / 7 = 348406.0542857...
    let q17 = lance_context_tpch::queries::query(17).unwrap();
    let sum = q17.sql.replace(
        "sum(l_extendedprice) / 7.0 as avg_yearly",
        "sum(l_extendedprice) as total",
    );
    assert_ne!(sum, q17.sql);
    let client = Client::new(Duration::from_secs(10)).unwrap();
    let total = client
        .run(
            &nodes[0].base,
            &Submission {
                sql: sum,
                execution: "single".to_string(),
                timeout_ms: 300_000,
                versions: Vec::new(),
                exchange_compression: None,
                history_samples: false,
            },
        )
        .await;
    assert!(total.succeeded(), "{:?}", total.error);
    assert_eq!(total.rows, [[Cell::Text("2438842.38".to_string())]]);

    // Another engine's answers, when given: full Q11 keys and every digit
    // they print, within the last digit of the less precise value.
    if let Some(answers) = std::env::var_os("TPCH_SF1_ANSWERS") {
        let samples = run::run(
            &run_options(
                &nodes,
                &["single"],
                Verify::answers_in(Path::new(&answers)).unwrap(),
            ),
            &manifest,
            Arc::new(Collect::default()),
        )
        .await
        .unwrap();
        assert_eq!(samples.len(), QUERIES.len());
        assert_all_right(&samples);
        eprintln!(
            "all {} queries match the answers in {}",
            samples.len(),
            Path::new(&answers).display()
        );
    }
}

/// A query's rows as text cells, and its column names.
async fn cells(query: &PreparedQuery) -> (Vec<String>, Vec<Vec<Cell>>) {
    let batches: Vec<_> = query.execute().unwrap().try_collect().await.unwrap();
    let columns = query
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect();
    let options = FormatOptions::default().with_null("NULL");
    let mut rows = Vec::new();
    for batch in &batches {
        let formatters: Vec<_> = batch
            .columns()
            .iter()
            .map(|column| ArrayFormatter::try_new(column.as_ref(), &options).unwrap())
            .collect();
        for row in 0..batch.num_rows() {
            rows.push(
                formatters
                    .iter()
                    .map(|formatter| Cell::Text(formatter.value(row).to_string()))
                    .collect(),
            );
        }
    }
    (columns, rows)
}

/// Every order the join-order step may try for a TPC-H query's trees of
/// inner joins returns the query's rows: each query is planned again on one
/// node with each order estimated below the routed one (up to eight a
/// tree), and its rows are checked against the routed plan's.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_join_order_listed_returns_the_query_rows() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = fixture::generate(&options(dir.path(), SCALE_FACTOR))
        .await
        .unwrap();
    let engine = engine(&manifest);
    let pricing = Pricing {
        tasks: 2,
        collect_max_bytes: 256.0 * 1024.0 * 1024.0,
    };
    let mut listed = BTreeMap::new();
    let mut tried = 0;
    for query in QUERIES {
        let request = QueryRequest {
            sql: query.sql_at(SCALE_FACTOR).into_owned(),
            ..Default::default()
        };
        let prepared = engine.prepare(&request).await.unwrap();
        let (columns, rows) = cells(&prepared).await;
        let expected = Answer::from_rows(columns, &rows);
        let regions = prepared.join_regions().await.unwrap();
        let joins = prepared.join_planning();
        for (index, region) in regions.iter().enumerate() {
            let Ok(orders) = join_order::orders(&region.region, &region.estimates, pricing, 8)
            else {
                continue;
            };
            listed
                .entry(query.number)
                .or_insert_with(Vec::new)
                .push((region.region.describe_routed(), orders.found));
            for order in &orders.better {
                let mut chosen = vec![None; regions.len()];
                chosen[index] = Some(order.leaves.clone());
                let reordered = prepared.reordered(chosen, joins).await.unwrap();
                let (_, actual) = cells(&reordered).await;
                if let Err(mismatch) = expected.check(&actual, query.order_by) {
                    panic!(
                        "Q{} joined as {}: {}",
                        query.number,
                        region.region.describe(&order.leaves),
                        mismatch.0
                    );
                }
                tried += 1;
            }
        }
    }
    // The trees the design was made for are listed, with orders to try.
    for number in [5, 9] {
        let trees = listed
            .get(&number)
            .unwrap_or_else(|| panic!("Q{number}: {listed:?}"));
        assert!(
            trees.iter().any(|(_, found)| *found > 1),
            "Q{number}: {trees:?}"
        );
    }
    assert!(tried > 0, "{listed:?}");
}
