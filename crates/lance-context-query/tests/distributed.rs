//! DataFusion Distributed execution of Lance scans: two workers serve tasks
//! over loopback gRPC, results match the in-memory reference, every worker
//! reads data, and source failures on a worker reach the coordinator.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::common::Result;
use datafusion::error::DataFusionError;
use datafusion::execution::SessionStateBuilder;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_distributed::{
    display_plan_ascii, DistributedExec, DistributedExt, SessionStateBuilderExt, Worker,
    WorkerResolver,
};
use lance::Dataset;
use lance_context_query::codec::LanceQueryCodec;
use lance_context_query::distributed::{
    lance_desired_task_count, lance_scale_up_leaf_node, LanceDistributedConfig,
    LanceWorkerSessionBuilder,
};
use lance_context_query::error::SourceError;
use lance_context_query::source::{
    BoundDataset, DatasetOpener, DatasetOpenerConfig, LanceDatasetOpener, LanceSqlTableProvider,
    ScanConfig, VersionRef,
};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Server;
use url::Url;

const TABLE: &str = "t";

/// Counts the dataset versions a worker opens: one per executed, non-empty
/// scan partition. Optionally refuses every open.
#[derive(Debug)]
struct CountingOpener {
    inner: LanceDatasetOpener,
    opens: AtomicUsize,
    unavailable: bool,
}

impl CountingOpener {
    fn new(unavailable: bool) -> Self {
        Self {
            inner: LanceDatasetOpener::new(DatasetOpenerConfig::default()),
            opens: AtomicUsize::new(0),
            unavailable,
        }
    }

    fn opens(&self) -> usize {
        self.opens.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl DatasetOpener for CountingOpener {
    async fn open(&self, table: &str, reference: &VersionRef) -> Result<Arc<Dataset>> {
        self.opens.fetch_add(1, Ordering::SeqCst);
        if self.unavailable {
            return Err(SourceError::VersionUnavailable {
                table: table.to_string(),
                uri: reference.uri.clone(),
                version: reference.version,
                reason: "injected: storage unavailable on this worker".to_string(),
            }
            .into_datafusion());
        }
        self.inner.open(table, reference).await
    }

    async fn bind(&self, table: &str, uri: &str, version: Option<u64>) -> Result<BoundDataset> {
        self.inner.bind(table, uri, version).await
    }

    fn scan_io_buffer_bytes(&self) -> Option<u64> {
        self.inner.scan_io_buffer_bytes()
    }
}

#[derive(Clone)]
struct StaticWorkers(Vec<Url>);

impl WorkerResolver for StaticWorkers {
    fn get_urls(&self) -> Result<Vec<Url>, DataFusionError> {
        Ok(self.0.clone())
    }
}

/// Worker processes stand-ins: one gRPC server per worker on 127.0.0.1.
struct Cluster {
    urls: Vec<Url>,
    openers: Vec<Arc<CountingOpener>>,
    servers: Vec<JoinHandle<()>>,
}

impl Drop for Cluster {
    fn drop(&mut self) {
        for server in &self.servers {
            server.abort();
        }
    }
}

async fn start_cluster(unavailable: &[bool]) -> Cluster {
    let mut cluster = Cluster {
        urls: Vec::new(),
        openers: Vec::new(),
        servers: Vec::new(),
    };
    for &unavailable in unavailable {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let opener = Arc::new(CountingOpener::new(unavailable));
        let codec = Arc::new(LanceQueryCodec::new(Arc::clone(&opener) as _));
        let worker = Worker::from_session_builder(LanceWorkerSessionBuilder::new(codec));
        cluster.servers.push(tokio::spawn(async move {
            Server::builder()
                .add_service(worker.into_worker_server())
                .serve_with_incoming(TcpListenerStream::new(listener))
                .await
                .unwrap();
        }));
        cluster.urls.push(url);
        cluster.openers.push(opener);
    }
    cluster
}

/// A coordinator session that distributes Lance scans across `urls`.
async fn coordinator(uri: &str, urls: Vec<Url>) -> SessionContext {
    let opener: Arc<dyn DatasetOpener> =
        Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default()));
    // One byte per task: every multi-fragment scan asks for as many tasks as
    // it has fragments, which the planner caps at the worker count.
    let mut sizing = LanceDistributedConfig::default();
    sizing.bytes_per_task = 1;
    let config = SessionConfig::new()
        .with_target_partitions(4)
        .with_option_extension(sizing);
    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_config(config)
        .with_distributed_planner()
        .with_distributed_worker_resolver(StaticWorkers(urls))
        .with_distributed_user_codec(LanceQueryCodec::new(Arc::clone(&opener)))
        .with_distributed_desired_task_count_handler(lance_desired_task_count)
        .with_distributed_scale_up_leaf_node_handler(lance_scale_up_leaf_node)
        .build();
    let ctx = SessionContext::from(state);
    let dataset = Arc::new(Dataset::open(uri).await.unwrap());
    let provider = LanceSqlTableProvider::new(
        "lance.test.t",
        BoundDataset::new(uri, dataset),
        opener,
        ScanConfig::default(),
    );
    ctx.register_table(TABLE, Arc::new(provider)).unwrap();
    ctx
}

async fn physical_plan(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    ctx.sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
}

/// Queries that scan data in every task and must run as distributed plans.
const DISTRIBUTED: &[&str] = &[
    "SELECT * FROM t",
    "SELECT id, k FROM t WHERE k = 7",
    "SELECT id FROM t WHERE k IS NULL OR s LIKE 's1%'",
    "SELECT k, count(*), sum(v), min(s), max(d) FROM t GROUP BY k",
    "SELECT \"Mixed Case\", count(*) FROM t WHERE \"order\" > 1 GROUP BY \"Mixed Case\"",
    "SELECT DISTINCT s FROM t",
    "SELECT a.id, b.id FROM t a JOIN t b ON a.k = b.k AND a.id < b.id WHERE a.id < 100",
    "SELECT id FROM t WHERE k IN (SELECT k FROM t WHERE id = 33)",
    "SELECT id, row_number() OVER (PARTITION BY k ORDER BY id) FROM t",
    "SELECT id FROM t WHERE k = (SELECT max(k) FROM t)",
    "SELECT k FROM t WHERE id < 200 EXCEPT SELECT k FROM t WHERE id > 1000",
];

/// Queries compared in order.
const ORDERED: &[&str] = &[
    "SELECT id, v FROM t ORDER BY v DESC NULLS LAST, id LIMIT 7",
    "SELECT k, count(*) AS n FROM t GROUP BY k ORDER BY n DESC, k NULLS FIRST",
];

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_workers_match_the_reference() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    common::build(&uri).await;
    let cluster = start_cluster(&[false, false]).await;
    let ctx = coordinator(&uri, cluster.urls.clone()).await;
    let reference = common::reference_context(TABLE);

    for sql in DISTRIBUTED {
        let plan = physical_plan(&ctx, sql).await;
        let rendered = display_plan_ascii(plan.as_ref(), false);
        assert!(
            plan.downcast_ref::<DistributedExec>().is_some(),
            "{sql} was not distributed:\n{rendered}"
        );
        assert!(rendered.contains("LanceScanExec"), "{sql}:\n{rendered}");
        let actual = ctx.sql(sql).await.unwrap().collect().await;
        let actual = actual.unwrap_or_else(|e| panic!("{sql}: {e}\n{rendered}"));
        let expected = reference.sql(sql).await.unwrap().collect().await.unwrap();
        assert_eq!(
            common::row_multiset(&actual),
            common::row_multiset(&expected),
            "{sql}\n{rendered}"
        );
    }
    for sql in ORDERED {
        let actual = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        let expected = reference.sql(sql).await.unwrap().collect().await.unwrap();
        assert_eq!(
            common::rendered_rows(&actual),
            common::rendered_rows(&expected),
            "{sql}"
        );
    }
    // Statistics-only and empty results still come back correctly.
    for sql in [
        "SELECT count(*) FROM t",
        "SELECT count(*), sum(v) FROM t WHERE id < 0",
    ] {
        let actual = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        let expected = reference.sql(sql).await.unwrap().collect().await.unwrap();
        assert_eq!(
            common::rendered_rows(&actual),
            common::rendered_rows(&expected),
            "{sql}"
        );
    }

    for (worker, opener) in cluster.openers.iter().enumerate() {
        assert!(opener.opens() > 0, "worker {worker} executed no scan task");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn worker_source_errors_fail_the_query() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    common::build(&uri).await;
    // The second worker cannot read the bound version.
    let cluster = start_cluster(&[false, true]).await;
    let ctx = coordinator(&uri, cluster.urls.clone()).await;

    let sql = "SELECT k, sum(v) FROM t GROUP BY k";
    let plan = physical_plan(&ctx, sql).await;
    assert!(plan.downcast_ref::<DistributedExec>().is_some());
    let error = ctx.sql(sql).await.unwrap().collect().await.unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("injected: storage unavailable on this worker")
            && message.contains("lance.test.t"),
        "unexpected error: {message}"
    );
    assert!(cluster.openers[1].opens() > 0);
}
