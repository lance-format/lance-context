//! The query engine over a table directory: the SQL matrix through the
//! catalog (no in-memory preload), query-scoped version bindings, version
//! pins, discovery, EXPLAIN, read-only validation, error classification,
//! typed parameters, the session time zone, and IN lists combined by SQL's
//! NULL rules.

mod common;

use std::sync::Arc;

use arrow_array::RecordBatch;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_distributed::{DistributedCodec, DistributedExt};
use futures::TryStreamExt;
use lance::dataset::{Dataset, WriteMode, WriteParams};
use lance::io::ObjectStoreRegistry;
use lance_context_query::catalog::StaticDirectory;
use lance_context_query::codec::LanceQueryCodec;
use lance_context_query::engine::{
    EngineConfig, PreparedQuery, QueryEngine, QueryRequest, VersionPin,
};
use lance_context_query::error::{ErrorCode, QueryError};
use lance_context_query::scales::{
    AttemptId, MaterializeExec, ObjectCompression, ScalesRuntime, TaskOutputSpec,
};
use lance_context_query::source::{
    DatasetOpenerConfig, LanceDatasetOpener, LanceScanExec, RuntimeFilterOptions,
};
use lance_context_query::sql::{QueryParams, StatementKind};
use serde_json::json;
use tempfile::TempDir;

struct Fixture {
    dir: TempDir,
    t: String,
    dim: String,
    /// Version of `t` before its final deletion.
    t_before_last_delete: u64,
}

impl Fixture {
    async fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let t = dir.path().join("t.lance").to_str().unwrap().to_string();
        let dim = dir.path().join("dim.lance").to_str().unwrap().to_string();
        let dataset = common::build(&t).await;
        common::build_dim(&dim).await;
        Self {
            dir,
            t,
            dim,
            t_before_last_delete: dataset.version().version - 1,
        }
    }

    /// generic: t, dim; rollout: "Exp-1" (same data as t) and a registered
    /// table whose dataset does not exist; datagen: empty.
    fn directory(&self, with_missing: bool) -> StaticDirectory {
        let mut directory = StaticDirectory::new()
            .with_table("generic", "t", &self.t)
            .with_table("generic", "dim", &self.dim)
            .with_table("rollout", "Exp-1", &self.t)
            .with_kind("datagen");
        if with_missing {
            let missing = self.dir.path().join("missing.lance");
            directory = directory.with_table("rollout", "missing", missing.to_str().unwrap());
        }
        directory
    }

    fn engine_with(&self, config: EngineConfig, with_missing: bool) -> QueryEngine {
        QueryEngine::new(
            config,
            Arc::new(self.directory(with_missing)),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Arc::new(RuntimeEnv::default()),
        )
    }

    fn engine(&self) -> QueryEngine {
        self.engine_with(EngineConfig::default(), true)
    }
}

fn request(sql: &str) -> QueryRequest {
    QueryRequest {
        sql: sql.to_string(),
        ..Default::default()
    }
}

async fn collect(prepared: &PreparedQuery) -> Result<Vec<RecordBatch>, QueryError> {
    prepared
        .execute()?
        .try_collect()
        .await
        .map_err(|e| QueryError::from_datafusion(&e))
}

async fn run(engine: &QueryEngine, request: &QueryRequest) -> Result<Vec<RecordBatch>, QueryError> {
    let prepared = engine.prepare(request).await?;
    collect(&prepared).await
}

async fn rows(engine: &QueryEngine, sql: &str) -> Vec<String> {
    let batches = run(engine, &request(sql))
        .await
        .unwrap_or_else(|e| panic!("{sql}: {:?}: {}", e.code, e.message));
    common::rendered_rows(&batches)
}

async fn failure(engine: &QueryEngine, request: &QueryRequest) -> QueryError {
    match run(engine, request).await {
        Ok(batches) => panic!(
            "{} unexpectedly succeeded: {:?}",
            request.sql,
            common::rendered_rows(&batches)
        ),
        Err(error) => error,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sql_matrix_through_the_catalog_matches_the_reference() {
    let fixture = Fixture::new().await;
    let engine = fixture.engine();
    let reference = common::reference_context("t");

    for sql in common::UNORDERED.iter().chain(common::JOINS) {
        let actual = rows(&engine, sql).await;
        let expected = reference.sql(sql).await.unwrap().collect().await.unwrap();
        let mut actual = actual;
        actual.sort();
        assert_eq!(actual, common::row_multiset(&expected), "{sql}");
    }
    for sql in common::ORDERED {
        let actual = rows(&engine, sql).await;
        let expected = reference.sql(sql).await.unwrap().collect().await.unwrap();
        assert_eq!(actual, common::rendered_rows(&expected), "{sql}");
    }
    // Qualified and quoted names resolve to the same data.
    let expected = rows(&engine, "SELECT count(*), sum(v) FROM t").await;
    for sql in [
        "SELECT count(*), sum(v) FROM lance.generic.t",
        "SELECT count(*), sum(v) FROM generic.t",
        "SELECT count(*), sum(v) FROM \"lance\".\"generic\".\"t\"",
        "SELECT count(*), sum(v) FROM lance.rollout.\"Exp-1\"",
    ] {
        assert_eq!(rows(&engine, sql).await, expected, "{sql}");
    }
    let mut in_rollout = request("SELECT count(*), sum(v) FROM \"Exp-1\"");
    in_rollout.default_schema = Some("rollout".to_string());
    assert_eq!(
        common::rendered_rows(&run(&engine, &in_rollout).await.unwrap()),
        expected
    );
}

fn scan_versions(prepared: &PreparedQuery) -> Vec<(String, u64)> {
    let mut versions = Vec::new();
    prepared
        .physical_plan()
        .apply(|node| {
            if let Some(scan) = node.downcast_ref::<LanceScanExec>() {
                versions.push((scan.spec().table.clone(), scan.spec().dataset.version));
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
    versions
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_query_binds_each_table_once() {
    let fixture = Fixture::new().await;
    let engine = fixture.engine();
    let sql = "SELECT count(*), sum(a.v) FROM t a JOIN lance.generic.t b ON a.id = b.id \
               WHERE a.k IN (SELECT k FROM generic.t WHERE id < 500)";
    let prepared = engine.prepare(&request(sql)).await.unwrap();
    assert_eq!(prepared.bindings().len(), 1, "{:?}", prepared.bindings());
    let binding = &prepared.bindings()[0];
    assert_eq!(binding.table.sql_name(), "lance.generic.t");
    assert!(!binding.pinned);
    let versions = scan_versions(&prepared);
    assert_eq!(versions.len(), 3, "{versions:?}");
    assert!(versions
        .iter()
        .all(|(table, version)| table == "lance.generic.t" && *version == binding.version));

    // Commit new data after binding: the prepared query still reads its
    // version; a new query binds the new one.
    let before = rows(&engine, sql).await;
    let params = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };
    let reader = arrow_array::RecordBatchIterator::new(
        vec![Ok(common::rows(10_000, 100))],
        common::schema(),
    );
    Dataset::write(reader, fixture.t.as_str(), Some(params))
        .await
        .unwrap();
    assert_eq!(
        common::rendered_rows(&collect(&prepared).await.unwrap()),
        before
    );
    let again = engine.prepare(&request(sql)).await.unwrap();
    assert_eq!(again.bindings()[0].version, binding.version + 1);
    assert_ne!(
        common::rendered_rows(&collect(&again).await.unwrap()),
        before
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn requests_can_pin_versions() {
    let fixture = Fixture::new().await;
    let engine = fixture.engine();
    let pinned = |version: u64| QueryRequest {
        versions: vec![VersionPin {
            catalog: None,
            schema: None,
            table: "t".to_string(),
            version,
        }],
        ..request("SELECT count(*) FROM t")
    };

    // Before the final `id % 11` deletion only the earlier deletion applies.
    let expected = (0..common::TOTAL_IDS)
        .filter(|id| !(*id < common::APPENDED_AFTER_INDEX && id % 7 == 0))
        .count();
    let request = pinned(fixture.t_before_last_delete);
    let prepared = engine.prepare(&request).await.unwrap();
    assert_eq!(prepared.bindings()[0].version, fixture.t_before_last_delete);
    assert!(prepared.bindings()[0].pinned);
    assert_eq!(
        common::rendered_rows(&collect(&prepared).await.unwrap()),
        vec![expected.to_string()]
    );

    let error = failure(&engine, &pinned(999)).await;
    assert_eq!(
        error.code,
        ErrorCode::SourceUnavailable,
        "{}",
        error.message
    );

    let mut unknown = pinned(1);
    unknown.versions[0].schema = Some("nope".to_string());
    assert_eq!(
        engine.prepare(&unknown).await.err().unwrap().code,
        ErrorCode::InvalidRequest
    );
    let mut conflicting = pinned(1);
    conflicting.versions.push(VersionPin {
        catalog: Some("lance".to_string()),
        schema: Some("generic".to_string()),
        table: "t".to_string(),
        version: 2,
    });
    assert_eq!(
        engine.prepare(&conflicting).await.err().unwrap().code,
        ErrorCode::InvalidRequest
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn discovery_lists_without_opening_every_dataset() {
    let fixture = Fixture::new().await;
    let engine = fixture.engine();

    // The registered table whose dataset is missing does not break listing.
    let prepared = engine.prepare(&request("SHOW TABLES")).await.unwrap();
    assert_eq!(prepared.kind(), StatementKind::ShowTables);
    assert!(prepared.bindings().is_empty());
    let tables = common::rendered_rows(&collect(&prepared).await.unwrap());
    for expected in [
        "lance|generic|t|BASE TABLE",
        "lance|generic|dim|BASE TABLE",
        "lance|rollout|Exp-1|BASE TABLE",
        "lance|rollout|missing|BASE TABLE",
        "lance|information_schema|columns|VIEW",
    ] {
        assert!(
            tables.contains(&expected.to_string()),
            "{expected} in {tables:?}"
        );
    }

    let prepared = engine
        .prepare(&request("SHOW COLUMNS FROM t"))
        .await
        .unwrap();
    assert_eq!(prepared.kind(), StatementKind::ShowColumns);
    let columns = common::rendered_rows(&collect(&prepared).await.unwrap());
    assert_eq!(
        columns.len(),
        common::schema().fields().len(),
        "{columns:?}"
    );
    assert!(columns
        .iter()
        .all(|row| row.starts_with("lance|generic|t|")));
    assert_eq!(prepared.bindings().len(), 1);

    let describe = rows(&engine, "DESCRIBE lance.rollout.\"Exp-1\"").await;
    assert_eq!(describe.len(), common::schema().fields().len());
    assert!(
        describe[5].starts_with("Mixed Case|Utf8|NO"),
        "{describe:?}"
    );

    // information_schema.columns needs every table's schema: a broken
    // registration fails it explicitly...
    let error = failure(
        &engine,
        &request("SELECT * FROM information_schema.columns"),
    )
    .await;
    assert_eq!(
        error.code,
        ErrorCode::SourceUnavailable,
        "{}",
        error.message
    );
    // ...and without one it lists every column.
    let healthy = fixture.engine_with(EngineConfig::default(), false);
    let columns = rows(
        &healthy,
        "SELECT table_schema, table_name, count(*) FROM information_schema.columns \
         GROUP BY table_schema, table_name ORDER BY table_schema, table_name",
    )
    .await;
    assert_eq!(
        columns,
        vec!["generic|dim|3", "generic|t|7", "rollout|Exp-1|7"]
    );
    // Binding is bounded per query.
    let bounded = fixture.engine_with(
        EngineConfig {
            max_tables_per_query: 2,
            ..Default::default()
        },
        false,
    );
    let error = failure(
        &bounded,
        &request("SELECT * FROM information_schema.columns"),
    )
    .await;
    assert_eq!(error.code, ErrorCode::TooManyTables, "{}", error.message);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn explain_and_explain_analyze() {
    let fixture = Fixture::new().await;
    let engine = fixture.engine();

    let prepared = engine
        .prepare(&request(
            "EXPLAIN SELECT k, count(*) FROM t WHERE k < 5 GROUP BY k",
        ))
        .await
        .unwrap();
    assert_eq!(prepared.kind(), StatementKind::Explain);
    // The explained statement is planned as well, so it can be routed.
    let explained = prepared.explained().unwrap();
    assert_eq!(explained.kind(), StatementKind::Query);
    assert!(explained.explained().is_none());
    assert_eq!(explained.estimate().scans, 1);
    assert_eq!(prepared.estimate().scans, 0);
    assert_eq!(explained.bindings(), prepared.bindings());
    let text = common::rendered_rows(&collect(&prepared).await.unwrap()).join("\n");
    assert!(
        text.contains("LanceScanExec: table=lance.generic.t"),
        "{text}"
    );
    assert!(text.contains("filter=k < Int32(5)"), "{text}");

    let prepared = engine
        .prepare(&request("EXPLAIN SHOW TABLES"))
        .await
        .unwrap();
    assert_eq!(
        prepared.explained().unwrap().kind(),
        StatementKind::ShowTables
    );

    let prepared = engine
        .prepare(&request(
            "EXPLAIN ANALYZE SELECT count(*) FROM t WHERE k = 3",
        ))
        .await
        .unwrap();
    assert_eq!(prepared.kind(), StatementKind::ExplainAnalyze);
    // EXPLAIN ANALYZE runs its statement and is routed as itself.
    assert!(prepared.explained().is_none());
    assert_eq!(prepared.estimate().scans, 1);
    let text = common::rendered_rows(&collect(&prepared).await.unwrap()).join("\n");
    assert!(text.contains("LanceScanExec"), "{text}");
    assert!(text.contains("fragments_scanned="), "{text}");
    assert!(text.contains("output_rows="), "{text}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn only_one_read_only_statement_is_accepted() {
    let fixture = Fixture::new().await;
    let engine = fixture.engine();
    for sql in [
        "INSERT INTO t (id) VALUES (1)",
        "UPDATE t SET k = 1",
        "DELETE FROM t",
        "CREATE TABLE x AS SELECT 1",
        "CREATE VIEW v AS SELECT 1",
        "CREATE EXTERNAL TABLE x STORED AS CSV LOCATION '/tmp/x.csv'",
        "DROP TABLE t",
        "COPY t TO '/tmp/out.parquet'",
        "COPY (SELECT 1) TO '/tmp/out.csv'",
        "SET datafusion.execution.batch_size = 1",
        "RESET datafusion.execution.batch_size",
        "START TRANSACTION",
        "COMMIT",
        "PREPARE p AS SELECT 1",
        "EXECUTE p",
        "SELECT * INTO x FROM t",
        "EXPLAIN INSERT INTO t (id) VALUES (1)",
        "EXPLAIN ANALYZE CREATE TABLE x AS SELECT 1",
        "SELECT 1; SELECT 2",
    ] {
        let error = engine
            .prepare(&request(sql))
            .await
            .err()
            .unwrap_or_else(|| {
                panic!("{sql} was accepted");
            });
        assert_eq!(
            error.code,
            ErrorCode::StatementNotAllowed,
            "{sql}: {}",
            error.message
        );
    }
    for sql in ["", "  ;  "] {
        let error = engine.prepare(&request(sql)).await.err().unwrap();
        assert_eq!(
            error.code,
            ErrorCode::InvalidSql,
            "{sql:?}: {}",
            error.message
        );
    }
    // A trailing semicolon is still one statement.
    assert_eq!(rows(&engine, "SELECT 1;").await, vec!["1"]);
    // Grouping extensions, QUALIFY, DISTINCT ON and pipe syntax keep their
    // DataFusion semantics.
    assert_eq!(
        rows(&engine, "SELECT id FROM t GROUP BY ROLLUP(id)")
            .await
            .len(),
        1233
    );
    assert_eq!(
        rows(
            &engine,
            "SELECT id FROM t QUALIFY row_number() OVER (ORDER BY id) = 1"
        )
        .await,
        vec!["1"]
    );
    assert_eq!(
        rows(&engine, "SELECT DISTINCT ON (k) id FROM t ORDER BY k, id")
            .await
            .len(),
        51
    );
    assert_eq!(
        rows(&engine, "SELECT id FROM t |> ORDER BY id |> LIMIT 1").await,
        vec!["1"]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn errors_are_classified() {
    let fixture = Fixture::new().await;
    let engine = fixture.engine();
    for (sql, code) in [
        ("SELECT * FROM no_such_table", ErrorCode::InvalidSql),
        ("SELECT * FROM lance.nope.t", ErrorCode::InvalidSql),
        ("SELECT * FROM lance.rollout.exp_1", ErrorCode::InvalidSql),
        ("SELECT no_such_column FROM t", ErrorCode::InvalidSql),
        ("SELECT no_such_function(k) FROM t", ErrorCode::InvalidSql),
        ("SELEC 1", ErrorCode::InvalidSql),
        ("SELECT * FROM lance.rollout.Exp-1", ErrorCode::InvalidSql),
        ("SELECT k FROM t WHERE k = $1", ErrorCode::InvalidRequest),
        (
            "SELECT * FROM lance.rollout.missing",
            ErrorCode::SourceUnavailable,
        ),
        ("SELECT * FROM t FOR UPDATE", ErrorCode::UnsupportedSql),
        // Clauses DataFusion would silently ignore are rejected.
        (
            "SELECT * FROM t TABLESAMPLE SYSTEM (10)",
            ErrorCode::UnsupportedSql,
        ),
        (
            "SELECT k FROM t GROUP BY k WITH ROLLUP",
            ErrorCode::UnsupportedSql,
        ),
        (
            "SELECT * FROM t SETTINGS max_threads = 1",
            ErrorCode::UnsupportedSql,
        ),
        ("SELECT * FROM t WITH (NOLOCK)", ErrorCode::UnsupportedSql),
        ("SELECT * FROM t PREWHERE k = 1", ErrorCode::UnsupportedSql),
        (
            "EXPLAIN SELECT * FROM (SELECT * FROM t) TABLESAMPLE SYSTEM (1)",
            ErrorCode::UnsupportedSql,
        ),
        (
            "SELECT k FROM t ORDER BY k FETCH FIRST 3 ROWS WITH TIES",
            ErrorCode::UnsupportedSql,
        ),
        (
            "SELECT * FROM dim PIVOT (sum(weight) FOR k IN (1, 2))",
            ErrorCode::UnsupportedSql,
        ),
    ] {
        let error = failure(&engine, &request(sql)).await;
        assert_eq!(error.code, code, "{sql}: {}", error.message);
    }
    let mut unknown_schema = request("SELECT 1");
    unknown_schema.default_schema = Some("nope".to_string());
    assert_eq!(
        engine.prepare(&unknown_schema).await.err().unwrap().code,
        ErrorCode::InvalidRequest
    );
    let mut unknown_catalog = request("SELECT 1");
    unknown_catalog.default_catalog = Some("datafusion".to_string());
    assert_eq!(
        engine.prepare(&unknown_catalog).await.err().unwrap().code,
        ErrorCode::InvalidRequest
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_parameters_bind_before_planning() {
    let fixture = Fixture::new().await;
    let engine = fixture.engine();
    let with = |sql: &str, params: serde_json::Value| QueryRequest {
        params: Some(serde_json::from_value::<QueryParams>(params).unwrap()),
        ..request(sql)
    };
    let count = |rows: Vec<RecordBatch>| common::rendered_rows(&rows);

    let expected = rows(&engine, "SELECT count(*) FROM t WHERE k = 7").await;
    let positional = with(
        "SELECT count(*) FROM t WHERE k = $1",
        json!([{"type": "INT", "value": 7}]),
    );
    assert_eq!(count(run(&engine, &positional).await.unwrap()), expected);
    // The bound literal reaches the scan as an exact filter.
    let prepared = engine.prepare(&positional).await.unwrap();
    let filter = {
        let mut filter = None;
        prepared
            .physical_plan()
            .apply(|node| {
                if let Some(scan) = node.downcast_ref::<LanceScanExec>() {
                    filter = scan.spec().filter.clone();
                }
                Ok(TreeNodeRecursion::Continue)
            })
            .unwrap();
        filter.expect("pushed filter")
    };
    assert_eq!(filter.to_string(), "k = Int32(7)");

    let expected = rows(
        &engine,
        "SELECT count(*) FROM t WHERE v BETWEEN 10.5 AND 400 AND s = 's3' AND d < DATE '2019-06-01'",
    )
    .await;
    let named = with(
        "SELECT count(*) FROM t WHERE v BETWEEN $low AND $high AND s = $s AND d < $day",
        json!({
            "low": {"type": "DOUBLE", "value": 10.5},
            "high": {"type": "BIGINT", "value": "400"},
            "s": {"type": "VARCHAR", "value": "s3"},
            "day": {"type": "DATE", "value": "2019-06-01"}
        }),
    );
    assert_eq!(count(run(&engine, &named).await.unwrap()), expected);

    let big = with(
        "SELECT $1 + 0",
        json!([{"type": "BIGINT", "value": "9007199254740993"}]),
    );
    assert_eq!(
        count(run(&engine, &big).await.unwrap()),
        vec!["9007199254740993"]
    );

    let bad = with(
        "SELECT count(*) FROM t WHERE k = $1",
        json!([{"type": "INT", "value": "seven"}]),
    );
    let error = engine.prepare(&bad).await.err().unwrap();
    assert_eq!(error.code, ErrorCode::InvalidRequest, "{}", error.message);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_session_time_zone_is_configured() {
    let fixture = Fixture::new().await;
    let utc = fixture.engine();
    assert_eq!(
        rows(&utc, "SELECT arrow_typeof(now())").await,
        vec![r#"Timestamp(ns, "+00:00")"#]
    );
    let shifted = fixture.engine_with(
        EngineConfig {
            time_zone: "+08:00".to_string(),
            ..Default::default()
        },
        true,
    );
    assert_eq!(
        rows(&shifted, "SELECT arrow_typeof(now())").await,
        vec![r#"Timestamp(ns, "+08:00")"#]
    );
}

/// The side of the semi join below `plan` that DataFusion builds its hash
/// table on (a hash join's left input): `"aggregate"` when it is the
/// grouped subquery, `"join"` when it is the other join's output.
fn semi_join_build_side(plan: &Arc<dyn datafusion::physical_plan::ExecutionPlan>) -> &'static str {
    use datafusion::common::JoinType;
    use datafusion::physical_plan::aggregates::AggregateExec;
    use datafusion::physical_plan::joins::HashJoinExec;
    let mut side = "none";
    plan.apply(|node| {
        let Some(join) = node.downcast_ref::<HashJoinExec>() else {
            return Ok(TreeNodeRecursion::Continue);
        };
        if !matches!(join.join_type(), JoinType::LeftSemi | JoinType::RightSemi) {
            return Ok(TreeNodeRecursion::Continue);
        }
        let mut contains_join = false;
        let mut contains_aggregate = false;
        join.left().apply(|below| {
            contains_join |= below.downcast_ref::<HashJoinExec>().is_some();
            contains_aggregate |= below.downcast_ref::<AggregateExec>().is_some();
            Ok(TreeNodeRecursion::Continue)
        })?;
        side = match (contains_join, contains_aggregate) {
            (true, false) => "join",
            (false, true) => "aggregate",
            _ => "mixed",
        };
        Ok(TreeNodeRecursion::Stop)
    })
    .unwrap();
    side
}

/// The optimizer builds hash tables on the side of a join estimated to be
/// smaller, also when that side is another join or an aggregation (which
/// report no statistics of their own), and the results stay the same.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn joins_build_on_the_side_estimated_smaller() {
    let fixture = Fixture::new().await;
    let reference = common::reference_context("t");
    // A join's output semi-joined to a small grouped subquery (the shape of
    // TPC-H Q18).
    let sql = "SELECT t.k, count(*) AS n FROM t JOIN dim ON t.k = dim.k \
               WHERE t.id IN (SELECT id FROM t GROUP BY id HAVING max(v) > 700) \
               GROUP BY t.k";
    let expected =
        common::row_multiset(&reference.sql(sql).await.unwrap().collect().await.unwrap());

    let estimated = fixture.engine_with(EngineConfig::default(), false);
    let prepared = estimated.prepare(&request(sql)).await.unwrap();
    println!(
        "with estimates:\n{}",
        datafusion::physical_plan::displayable(prepared.physical_plan().as_ref()).indent(true)
    );
    assert_eq!(semi_join_build_side(prepared.physical_plan()), "aggregate");
    let mut actual = common::rendered_rows(&collect(&prepared).await.unwrap());
    actual.sort();
    assert_eq!(actual, expected);

    let plain = fixture.engine_with(
        EngineConfig {
            cost_based_joins: false,
            ..Default::default()
        },
        false,
    );
    let prepared = plain.prepare(&request(sql)).await.unwrap();
    println!(
        "without estimates:\n{}",
        datafusion::physical_plan::displayable(prepared.physical_plan().as_ref()).indent(true)
    );
    assert_eq!(semi_join_build_side(prepared.physical_plan()), "join");
    let mut actual = common::rendered_rows(&collect(&prepared).await.unwrap());
    actual.sort();
    assert_eq!(actual, expected);

    // The estimates themselves: scans are exact, the rest is marked guessed.
    let estimates = lance_context_query::cost::estimate_plan(prepared.physical_plan());
    for (node, estimate) in &estimates {
        if let Some(scan) = node.downcast_ref::<LanceScanExec>() {
            if scan.spec().filter.is_none() {
                assert!(estimate.basis.is_exact(), "{estimate:?}");
                assert_eq!(estimate.sigma, 0.0);
            }
        }
    }
    let (_, root) = &estimates[0];
    assert!(!root.basis.is_exact(), "{root:?}");
    assert!(root.rows >= 1.0, "{root:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plans_are_costed_in_every_mode() {
    use lance_context_query::cost::{Execution, PlanCost, ReferenceBudget, ScanSizing, StageShape};
    let fixture = Fixture::new().await;
    let engine = fixture.engine_with(EngineConfig::default(), false);
    let budget = ReferenceBudget::default();

    // A plain scan: exact, so its range is a point; it holds no state.
    let prepared = engine
        .prepare(&request("SELECT id, v FROM t"))
        .await
        .unwrap();
    let cost = PlanCost::of(prepared.physical_plan());
    assert!(cost.basis.is_exact(), "{:?}", cost.basis);
    assert_eq!(
        cost.scan_bytes,
        prepared.estimate().bytes.unwrap() as f64,
        "{cost:?}"
    );
    let single = cost.mode(&budget, Execution::Single, None);
    assert!(single.breakdown.scan > 0.0, "{single:?}");
    assert_eq!(single.low_seconds, single.seconds);
    assert_eq!(single.high_seconds, single.seconds);
    assert_eq!(single.memory.peak_bytes, 0.0);

    // A join with grouping: guessed, so it has a range; the join's build
    // side cannot spill, the grouping can.
    let sql = "SELECT t.k, count(*) AS n FROM t JOIN dim ON t.k = dim.k GROUP BY t.k";
    let prepared = engine.prepare(&request(sql)).await.unwrap();
    println!(
        "{}",
        datafusion::physical_plan::displayable(prepared.physical_plan().as_ref()).indent(true)
    );
    let cost = PlanCost::of(prepared.physical_plan());
    assert!(!cost.basis.is_exact(), "{:?}", cost.basis);
    let single = cost.mode(&budget, Execution::Single, None);
    println!("{single:?}");
    assert!(
        single.low_seconds < single.seconds && single.seconds < single.high_seconds,
        "{single:?}"
    );
    assert!(single.breakdown.compute + single.breakdown.serial > 0.0);
    assert!(single.memory.required_bytes > 0.0, "{single:?}");
    assert!(
        single.memory.peak_bytes > single.memory.required_bytes,
        "{single:?}"
    );
    // The build side (dim) is exact; the grouping is guessed.
    assert_eq!(
        single.high_memory.required_bytes,
        single.memory.required_bytes
    );
    assert!(single.high_memory.peak_bytes > single.memory.peak_bytes);
    assert_eq!(single.breakdown.spill, 0.0);
    // A pool that holds only the state that cannot spill spills the rest.
    let tight = cost.mode(
        &budget,
        Execution::Single,
        Some(single.memory.required_bytes),
    );
    assert!(
        (tight.memory.spill_bytes - (single.memory.peak_bytes - single.memory.required_bytes))
            .abs()
            < 1.0,
        "{tight:?}"
    );
    assert!(tight.breakdown.spill > 0.0);
    assert!(tight.seconds > single.seconds);

    // Distributed: the parallel work divides among the tasks of the stages
    // it runs in, stages cost their overhead, and staged exchanges go
    // through storage. At the default scan sizing these small scans run in
    // one task each, and so does every stage that reads them, so their
    // work does not divide; split by bytes, the scans of `t`'s fragments
    // run a task per member.
    let unsplit = cost.mode(&budget, Execution::Streaming { workers: 2 }, None);
    assert_eq!(
        unsplit.breakdown.compute, single.breakdown.compute,
        "{unsplit:?}"
    );
    let split = StageShape {
        scan: ScanSizing {
            bytes_per_task: 1,
            ..ScanSizing::default()
        },
        ..StageShape::default()
    };
    let distributed = |execution| cost.mode_with(&budget, execution, &split, None, None);
    let streaming = distributed(Execution::Streaming { workers: 2 });
    let staged = distributed(Execution::Staged { workers: 2 });
    assert!(
        streaming.breakdown.compute < single.breakdown.compute,
        "{streaming:?}"
    );
    assert!(streaming.breakdown.stages > 0.0);
    assert!(staged.breakdown.stages > streaming.breakdown.stages);
    if cost.exchanges > 0 {
        assert!(cost.exchange_bytes > 0.0);
        assert!(streaming.breakdown.exchange > 0.0);
        assert!(staged.breakdown.exchange > streaming.breakdown.exchange);
    }
    assert_eq!(single.breakdown.exchange, 0.0);
    assert_eq!(single.breakdown.stages, 0.0);
}

/// The filter sample of the scan of `t` in `prepared`, and the scan's
/// estimate.
fn scan_of_t(
    prepared: &PreparedQuery,
) -> (
    Option<lance_context_query::source::FilterSample>,
    lance_context_query::cost::NodeEstimate,
) {
    lance_context_query::cost::estimate_plan(prepared.physical_plan())
        .into_iter()
        .find_map(|(node, estimate)| {
            node.downcast_ref::<LanceScanExec>()
                .filter(|scan| scan.spec().table == "lance.generic.t")
                .map(|scan| (scan.work().and_then(|work| work.filter_sample), estimate))
        })
        .expect("a scan of t")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn large_scans_measure_their_filters_on_a_sample() {
    use lance_context_query::source::{SampleConfig, ScanConfig};
    use std::time::Duration;
    let fixture = Fixture::new().await;
    let engine = |sample: SampleConfig| {
        fixture.engine_with(
            EngineConfig {
                scan: ScanConfig {
                    sample,
                    ..Default::default()
                },
                ..Default::default()
            },
            false,
        )
    };
    // A range guessed to keep a third of the rows; it keeps most of them.
    let sql = "SELECT id FROM t WHERE k < 45";
    let live = common::live_count() as u64;
    let kept = (0..common::TOTAL_IDS)
        .filter(|id| common::live(*id) && id % 13 != 0 && id % 50 < 45)
        .count() as u64;
    assert!(kept * 2 > live, "{kept} of {live}");

    // Sampling every row of every fragment measures the selectivity exactly.
    let whole = engine(SampleConfig {
        rows_per_fragment: 4096,
        fragments: 64,
        min_table_rows: 0,
        timeout: Duration::from_secs(60),
    });
    let prepared = whole.prepare(&request(sql)).await.unwrap();
    let (sample, estimate) = scan_of_t(&prepared);
    let sample = sample.expect("a sample");
    assert_eq!((sample.matched, sample.rows), (kept, live));
    assert_eq!(estimate.rows, kept as f64, "{estimate:?}");
    assert!(estimate.basis.sampled_selectivity, "{estimate:?}");
    assert!(!estimate.basis.guessed_selectivity, "{estimate:?}");
    assert!(
        (estimate.sigma - std::f64::consts::LN_2).abs() < 1e-12,
        "{estimate:?}"
    );
    let text = datafusion::physical_plan::displayable(prepared.physical_plan().as_ref())
        .indent(true)
        .to_string();
    assert!(
        text.contains(&format!("filter_sample={kept}/{live}")),
        "{text}"
    );
    // Sampling changes estimates, not results.
    assert_eq!(
        common::rendered_rows(&collect(&prepared).await.unwrap()).len() as u64,
        kept
    );

    // A few rows of a few fragments: a sample of exactly those rows.
    let few = engine(SampleConfig {
        rows_per_fragment: 10,
        fragments: 3,
        min_table_rows: 0,
        timeout: Duration::from_secs(60),
    });
    let prepared = few.prepare(&request(sql)).await.unwrap();
    let (sample, estimate) = scan_of_t(&prepared);
    assert_eq!(sample.expect("a sample").rows, 30);
    assert!(estimate.basis.sampled_selectivity, "{estimate:?}");

    // Defaults leave tables below a million rows to the guess, and so do
    // samples that are disabled or run out of time.
    for sample in [
        SampleConfig::default(),
        SampleConfig {
            rows_per_fragment: 0,
            min_table_rows: 0,
            ..Default::default()
        },
        SampleConfig {
            min_table_rows: 0,
            timeout: Duration::ZERO,
            ..Default::default()
        },
    ] {
        let prepared = engine(sample.clone()).prepare(&request(sql)).await.unwrap();
        let (taken, estimate) = scan_of_t(&prepared);
        assert_eq!(taken, None, "{sample:?}");
        assert!(estimate.basis.guessed_selectivity, "{sample:?}");
        assert!(
            (estimate.rows - live as f64 / 3.0).abs() < 1.0,
            "{estimate:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queries_report_and_cap_their_memory() {
    let fixture = Fixture::new().await;
    let sql = "SELECT a.id, b.id FROM t a JOIN t b ON a.k = b.k";
    let engine = fixture.engine_with(EngineConfig::default(), false);
    let prepared = engine.prepare(&request(sql)).await.unwrap();
    assert_eq!(prepared.memory().peak(), 0);
    let batches = collect(&prepared).await.unwrap();
    assert!(batches.iter().map(|b| b.num_rows()).sum::<usize>() > 0);
    // The join's hash table was accounted to the query.
    assert!(prepared.memory().peak() > 0);

    // A limit below the hash table fails the query; a scan holds nothing.
    let limited = fixture.engine_with(
        EngineConfig {
            query_memory_limit: Some(1024),
            ..Default::default()
        },
        false,
    );
    let prepared = limited.prepare(&request(sql)).await.unwrap();
    let error = collect(&prepared).await.unwrap_err();
    assert_eq!(
        error.code,
        ErrorCode::ResourcesExhausted,
        "{}",
        error.message
    );
    assert!(
        error.message.contains("SQL_QUERY_MEMORY_LIMIT_BYTES"),
        "{}",
        error.message
    );
    let prepared = limited
        .prepare(&request("SELECT id FROM t WHERE k = 3"))
        .await
        .unwrap();
    assert!(!collect(&prepared).await.unwrap().is_empty());
}

/// The Lance scans of an executed plan: whether each applied runtime
/// filters, and the rows it returned.
fn scans_after_execution(prepared: &PreparedQuery) -> Vec<(String, bool, usize)> {
    scans_of(prepared.physical_plan())
}

/// [`scans_after_execution`] of `plan`.
fn scans_of(plan: &Arc<dyn ExecutionPlan>) -> Vec<(String, bool, usize)> {
    let mut scans = Vec::new();
    plan.apply(|node| {
        if let Some(scan) = node.downcast_ref::<LanceScanExec>() {
            let rows = scan
                .metrics()
                .and_then(|metrics| metrics.output_rows())
                .unwrap_or_default();
            scans.push((
                scan.spec().table.clone(),
                !scan.runtime_filters().is_empty(),
                rows,
            ));
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    scans
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn joins_filter_the_scans_of_their_probe_side_at_runtime() {
    let fixture = Fixture::new().await;
    let live = common::live_count();
    // A build side with few keys (dim rows of weight above 11: keys 46 to 59
    // but 54), which Lance filters as a list; and one with 188 keys (ids 1
    // to 199 whose v is not null), whose bounds Lance filters and whose
    // membership the scan evaluates on its batches.
    let cases = [
        "SELECT t.id, dim.label FROM t JOIN dim ON t.k = dim.k WHERE dim.weight > 11",
        "SELECT a.id, a.v FROM t a JOIN t b ON a.id = b.id WHERE b.v < 100",
    ];
    for sql in cases {
        let with = fixture.engine_with(EngineConfig::default(), false);
        let without = fixture.engine_with(
            EngineConfig {
                runtime_filters: false,
                ..Default::default()
            },
            false,
        );
        let filtered = with.prepare(&request(sql)).await.unwrap();
        let expected = without.prepare(&request(sql)).await.unwrap();
        let rows = common::row_multiset(&collect(&filtered).await.unwrap());
        assert!(!rows.is_empty(), "{sql}");
        assert_eq!(
            rows,
            common::row_multiset(&collect(&expected).await.unwrap()),
            "{sql}"
        );
        // Without: every scan of t returns every live row it reads.
        let unfiltered = scans_after_execution(&expected);
        assert!(unfiltered.iter().all(|(_, filtered, _)| !filtered), "{sql}");
        // With: the probe side's scan of t returns a small part of t.
        let scans = scans_after_execution(&filtered);
        let probes: Vec<_> = scans.iter().filter(|(_, filtered, _)| *filtered).collect();
        assert_eq!(probes.len(), 1, "{sql}: {scans:?}");
        let (table, _, returned) = probes[0];
        assert_eq!(table, "lance.generic.t", "{sql}");
        assert!(
            *returned > 0 && *returned * 5 < live,
            "{sql}: {returned} of {live}"
        );
        let plan = datafusion::physical_plan::displayable(filtered.physical_plan().as_ref())
            .indent(true)
            .to_string();
        assert!(plan.contains("runtime_filters=["), "{plan}");
        // The planner told the scan what its filter saves a row.
        assert!(plan.contains("runtime_filter_carry_ns=["), "{plan}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_node_memory_counts_the_rows_runtime_filters_remove() {
    use lance_context_query::cost::{Execution, PlanCost, ReferenceBudget};
    let fixture = Fixture::new().await;
    let live = common::live_count();
    let budget = ReferenceBudget::default();
    // dim's filter (the 13 keys of weight above 11) reaches the scan of t b,
    // the build side of the join with t a, which then builds on the rows
    // whose k survived. The optimizer builds each join on its narrower
    // input: t b's rows are narrower than t a's, and dim's than the join's.
    let sql = "SELECT a.id, a.v, a.s, dim.label FROM t b JOIN t a ON b.id = a.id \
               JOIN dim ON b.k = dim.k WHERE dim.weight > 11";
    // Joins that partition both inputs, and joins that collect their build
    // side.
    let partitioned = EngineConfig {
        join_collect_max_bytes: 0,
        join_collect_max_rows: 0,
        ..Default::default()
    };
    for (config, collects) in [(partitioned, false), (EngineConfig::default(), true)] {
        let with = fixture.engine_with(config.clone(), false);
        let without = fixture.engine_with(
            EngineConfig {
                runtime_filters: false,
                ..config
            },
            false,
        );
        let filtered = with.prepare(&request(sql)).await.unwrap();
        let plain = without.prepare(&request(sql)).await.unwrap();
        let plan = datafusion::physical_plan::displayable(filtered.physical_plan().as_ref())
            .indent(true)
            .to_string();
        assert_eq!(plan.contains("mode=CollectLeft"), collects, "{plan}");
        let cost = PlanCost::of(filtered.physical_plan());
        let single = cost.mode(&budget, Execution::Single, None);
        let reference = PlanCost::of(plain.physical_plan()).mode(&budget, Execution::Single, None);
        // The reference leaves runtime filters out: the same time and memory.
        assert_eq!(single.seconds, reference.seconds, "{plan}");
        assert_eq!(single.memory, reference.memory, "{plan}");
        assert_eq!(single.high_memory, reference.high_memory, "{plan}");
        // Distributed estimates leave them out: the same as without them.
        let streaming = cost.mode(&budget, Execution::Streaming { workers: 2 }, None);
        assert_eq!(streaming.reserved_memory, None);
        let unfiltered = PlanCost::of(plain.physical_plan()).mode(
            &budget,
            Execution::Streaming { workers: 2 },
            None,
        );
        assert_eq!(streaming.memory, unfiltered.memory, "{plan}");
        let counted = single.reserved_memory.expect("one node's reservation");
        let uncounted = reference.reserved_memory.expect("one node's reservation");
        // Either way, the filters do not change the answer.
        let rows = common::row_multiset(&collect(&filtered).await.unwrap());
        assert!(!rows.is_empty());
        assert_eq!(rows, common::row_multiset(&collect(&plain).await.unwrap()));
        let scans = scans_after_execution(&filtered);
        let executed = datafusion::physical_plan::display::DisplayableExecutionPlan::with_metrics(
            filtered.physical_plan().as_ref(),
        )
        .indent(true)
        .to_string();
        let of_t: Vec<_> = scans
            .iter()
            .filter(|(table, _, _)| table == "lance.generic.t")
            .collect();
        assert_eq!(of_t.len(), 2, "{scans:?}");
        assert!(of_t.iter().all(|(_, took, _)| *took), "{executed}");
        if collects {
            // The join with t a collects t b's partitions through a
            // CoalescePartitionsExec, which starts reading them when the plan
            // executes, before dim's join built its filter: the scan of t b
            // returns any part of t, and what the pool reserves counts
            // nothing there.
            assert_eq!(
                counted.required_bytes, uncounted.required_bytes,
                "{counted:?} {uncounted:?}\n{plan}"
            );
            continue;
        }
        // Partitioned, t b's scan opens once the join with t a is polled,
        // after dim's join built its filter: what the pool reserves counts
        // the rows it removes, as the join with t a holds a part of t.
        assert!(
            counted.required_bytes < uncounted.required_bytes,
            "{counted:?} {uncounted:?}\n{plan}"
        );
        let (low, high) = (
            single.low_reserved_memory.unwrap(),
            single.high_reserved_memory.unwrap(),
        );
        assert!(
            low.required_bytes <= counted.required_bytes
                && counted.required_bytes <= high.required_bytes,
            "{single:?}"
        );
        assert!(
            high.required_bytes <= reference.high_reserved_memory.unwrap().required_bytes,
            "{single:?} {reference:?}"
        );
        // The scans of t return a small part of it.
        for (_, _, returned) in of_t {
            assert!(*returned * 5 < live, "{scans:?} of {live}\n{executed}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn joins_that_need_null_keys_leave_their_scans_unfiltered() {
    // A join's runtime filter rejects every probe row with a NULL key (`k`
    // is NULL for ids divisible by 13). Joins that match NULL to NULL need
    // those rows to match their NULL keys, and the null-aware anti join of
    // `NOT IN` needs them to return nothing; with the filter, the EXCEPT
    // returned the NULL that both sides have.
    let fixture = Fixture::new().await;
    let engine = fixture.engine_with(EngineConfig::default(), false);
    let reference = common::reference_context("t");
    let cases = [
        "SELECT k FROM t WHERE id < 200 EXCEPT SELECT k FROM t WHERE id > 1000",
        "SELECT k FROM t WHERE id < 200 INTERSECT SELECT k FROM t WHERE id > 1000",
        "SELECT a.id, b.id FROM t a JOIN t b ON a.k IS NOT DISTINCT FROM b.k \
         WHERE a.id < 40 AND b.id > 1450",
        "SELECT id FROM t WHERE id < 60 AND k NOT IN \
         (SELECT k FROM t WHERE id > 1000 AND (k < 5 OR k IS NULL))",
    ];
    for sql in cases {
        let prepared = engine.prepare(&request(sql)).await.unwrap();
        let rows = common::row_multiset(&collect(&prepared).await.unwrap());
        let expected = reference.sql(sql).await.unwrap().collect().await.unwrap();
        assert_eq!(rows, common::row_multiset(&expected), "{sql}");
        let scans = scans_after_execution(&prepared);
        assert!(
            scans.iter().all(|(_, filtered, _)| !filtered),
            "{sql}: {scans:?}"
        );
    }
    // A join that does not match NULLs still filters its probe side.
    let sql = "SELECT a.id, b.id FROM t a JOIN t b ON a.k = b.k WHERE a.id < 40 AND b.id > 1450";
    let prepared = engine.prepare(&request(sql)).await.unwrap();
    let rows = common::row_multiset(&collect(&prepared).await.unwrap());
    let expected = reference.sql(sql).await.unwrap().collect().await.unwrap();
    assert_eq!(rows, common::row_multiset(&expected), "{sql}");
    let scans = scans_after_execution(&prepared);
    assert!(
        scans.iter().any(|(_, filtered, _)| *filtered),
        "{sql}: {scans:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn in_lists_over_one_column_combine_by_sql_null_rules() {
    // DataFusion 54.1's simplifier combined IN lists over one column as
    // sets, which holds only for lists of non-NULL literals and a non-NULL
    // column (vendor/datafusion-optimizer/BACKPORT.md). `k IN (1, 2) AND k
    // NOT IN (2, NULL)` became `k IN (1)`, though a NOT IN list with a NULL
    // is never true; and `k NOT IN (1) OR k NOT IN (2)` became true, also
    // for the rows where `k` is NULL and the predicate is. `k` is NULL on
    // every 13th id and indexed in the first fragments, `s` NULL on every
    // 19th. Each query returns what a predicate without lists to combine
    // returns.
    let fixture = Fixture::new().await;
    let engine = fixture.engine_with(EngineConfig::default(), false);
    let cases = [
        // Never true.
        (
            "SELECT id FROM t WHERE k IN (1, 2) AND k NOT IN (2, NULL)",
            "SELECT id FROM t WHERE false",
        ),
        (
            "SELECT id FROM t WHERE k NOT IN (2, NULL) AND k IN (1, 2)",
            "SELECT id FROM t WHERE false",
        ),
        (
            "SELECT id FROM t WHERE s IN ('s1', 's2') AND s NOT IN ('s2', NULL)",
            "SELECT id FROM t WHERE false",
        ),
        // True only where the list without a NULL is.
        (
            "SELECT id FROM t WHERE k NOT IN (1, NULL) OR k NOT IN (2)",
            "SELECT id FROM t WHERE k <> 2",
        ),
        // NULL, and so not true under NOT, where an IN list with a NULL
        // does not hold the value.
        (
            "SELECT id FROM t WHERE NOT (k IN (1, NULL) AND k IN (1, 2))",
            "SELECT id FROM t WHERE k NOT IN (1, 2)",
        ),
        // Lists with no value in common: NULL for a NULL `k`.
        (
            "SELECT id FROM t WHERE k NOT IN (1) OR k NOT IN (2)",
            "SELECT id FROM t WHERE k IS NOT NULL",
        ),
        (
            "SELECT id FROM t WHERE NOT (k IN (1) AND k IN (2))",
            "SELECT id FROM t WHERE k IS NOT NULL",
        ),
        (
            "SELECT id FROM t WHERE NOT (k IN (1, 2) AND k NOT IN (1, 2))",
            "SELECT id FROM t WHERE k IS NOT NULL",
        ),
        (
            "SELECT id, k IN (1) AND k IN (2) FROM t",
            "SELECT id, CASE WHEN k IS NULL THEN NULL ELSE false END FROM t",
        ),
        // Lists of values still combine.
        (
            "SELECT id FROM t WHERE k IN (1, 2) AND k NOT IN (2)",
            "SELECT id FROM t WHERE k = 1",
        ),
        (
            "SELECT id FROM t WHERE k NOT IN (1) AND k NOT IN (2)",
            "SELECT id FROM t WHERE k <> 1 AND k <> 2",
        ),
    ];
    for (sql, equivalent) in cases {
        let mut actual = rows(&engine, sql).await;
        let mut expected = rows(&engine, equivalent).await;
        actual.sort();
        expected.sort();
        assert_eq!(actual, expected, "{sql}");
        if !equivalent.ends_with("WHERE false") {
            assert!(!expected.is_empty(), "{equivalent}");
        }
    }
}

#[test]
fn in_list_combinations_keep_null_for_a_null_column() {
    // The forms the simplifier gives for IN lists over one column. The
    // vendored crate's unit tests pin them too, but that crate is outside
    // the workspace and its tests do not run with these. `k` and `o` are
    // nullable, `n` is not; lists of four are not shortened into
    // comparisons.
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::{DFSchema, ScalarValue};
    use datafusion::logical_expr::{col, in_list, lit, Expr};
    use datafusion::optimizer::simplify_expressions::{ExprSimplifier, SimplifyContext};

    let schema = Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("n", DataType::Int32, false),
        Field::new("o", DataType::Int32, true),
    ]);
    let simplifier = ExprSimplifier::new(
        SimplifyContext::builder()
            .with_schema(Arc::new(DFSchema::try_from(schema).unwrap()))
            .build(),
    );
    let simplify = |expr: Expr| simplifier.simplify(expr).unwrap();
    let list = |column: &str, items: &[Option<i32>], negated: bool| {
        let items = items.iter().map(|item| lit(ScalarValue::Int32(*item)));
        in_list(col(column), items.collect(), negated)
    };
    let null = || lit(ScalarValue::Boolean(None));
    let (one_to_four, five_to_eight) = (
        [Some(1), Some(2), Some(3), Some(4)],
        [Some(5), Some(6), Some(7), Some(8)],
    );

    // No value left: false (true for NOT IN), but NULL for a NULL column.
    let expr = list("k", &one_to_four, false).and(list("k", &five_to_eight, false));
    assert_eq!(simplify(expr), col("k").is_null().and(null()));
    let expr = list("n", &one_to_four, false).and(list("n", &five_to_eight, false));
    assert_eq!(simplify(expr), lit(false));
    let expr = list("k", &one_to_four, true).or(list("k", &five_to_eight, true));
    assert_eq!(simplify(expr), col("k").is_not_null().or(null()));
    let expr = list("n", &one_to_four, true).or(list("n", &five_to_eight, true));
    assert_eq!(simplify(expr), lit(true));
    let expr = list("k", &one_to_four[..3], false).and(list(
        "k",
        &[Some(1), Some(2), Some(3), Some(4), Some(5)],
        true,
    ));
    assert_eq!(simplify(expr), col("k").is_null().and(null()));
    // Values left: combined as before.
    let expr =
        list("k", &one_to_four, false).and(list("k", &[Some(4), Some(5), Some(6), Some(7)], false));
    assert_eq!(simplify(expr), col("k").eq(lit(4)));
    let expr = list("k", &one_to_four, false).and(list("k", &one_to_four[..3], true));
    assert_eq!(simplify(expr), col("k").eq(lit(4)));
    // A list with a NULL is not combined: `k NOT IN (5, 6, 7, NULL)` is
    // never true.
    let expr =
        list("k", &one_to_four, false).and(list("k", &[Some(5), Some(6), Some(7), None], true));
    assert_eq!(simplify(expr.clone()), expr);
    let expr = list("k", &[Some(1), Some(2), Some(3), None], true).or(list(
        "k",
        &[Some(2), Some(3), Some(4), Some(5)],
        true,
    ));
    assert_eq!(simplify(expr.clone()), expr);
    // Nor a list of anything but literals.
    let items = vec![lit(1), lit(2), lit(3), col("o")];
    let expr = in_list(col("k"), items, false).and(list("k", &one_to_four, true));
    assert_eq!(simplify(expr.clone()), expr);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sliding_min_and_max_are_null_over_frames_without_values() {
    // DataFusion 54.1's sliding MIN kept its last value once every value in
    // its frame had left it, so a frame of NULLs, or of rows a FILTER drops,
    // returned that value instead of NULL
    // (vendor/datafusion-functions-aggregate/BACKPORT.md). `k` is NULL on
    // every 13th id, `v` on every 17th and `s` on every 19th. Each window
    // over `t` returns what the same rows give without one.
    let fixture = Fixture::new().await;
    let engine = fixture.engine_with(EngineConfig::default(), false);
    let cases = [
        (
            "SELECT id, min(k) OVER (ORDER BY id ROWS BETWEEN CURRENT ROW AND CURRENT ROW) FROM t",
            "SELECT id, k FROM t",
        ),
        (
            "SELECT id, max(k) OVER (ORDER BY id ROWS BETWEEN CURRENT ROW AND CURRENT ROW) FROM t",
            "SELECT id, k FROM t",
        ),
        (
            "SELECT id, min(v) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 PRECEDING) FROM t",
            "SELECT id, lag(v) OVER (ORDER BY id) FROM t",
        ),
        (
            "SELECT id, min(s) OVER (PARTITION BY \"order\" ORDER BY id \
             ROWS BETWEEN CURRENT ROW AND CURRENT ROW) FROM t",
            "SELECT id, s FROM t",
        ),
        (
            "SELECT id, max(s) OVER (PARTITION BY \"order\" ORDER BY id \
             ROWS BETWEEN 1 PRECEDING AND 1 PRECEDING) FROM t",
            "SELECT id, lag(s) OVER (PARTITION BY \"order\" ORDER BY id) FROM t",
        ),
        (
            "SELECT id, min(k) FILTER (WHERE id % 2 = 0) OVER (ORDER BY id \
             ROWS BETWEEN CURRENT ROW AND CURRENT ROW) FROM t",
            "SELECT id, CASE WHEN id % 2 = 0 THEN k END FROM t",
        ),
        (
            "SELECT id, x, \
             min(x) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW), \
             max(x) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) \
             FROM (VALUES (1, 3), (2, NULL), (3, NULL), (4, 7)) AS u(id, x)",
            "VALUES (1, 3, 3, 3), (2, NULL, 3, 3), (3, NULL, NULL, NULL), (4, 7, 7, 7)",
        ),
    ];
    for (sql, equivalent) in cases {
        let mut actual = rows(&engine, sql).await;
        let mut expected = rows(&engine, equivalent).await;
        actual.sort();
        expected.sort();
        assert_eq!(actual, expected, "{sql}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn task_plans_filter_their_own_scans_where_they_run() {
    // A staged task's plan travels encoded, and its scans carry no runtime
    // filter. The worker that runs it decodes it: its joins and top-k sorts
    // push filters of their own to its scans when the query's session takes
    // them, and the plan returns the same rows either way.
    let fixture = Fixture::new().await;
    let engine = fixture.engine_with(EngineConfig::default(), false);
    let without = fixture.engine_with(
        EngineConfig {
            runtime_filters: false,
            ..Default::default()
        },
        false,
    );
    let runtime = Arc::new(ScalesRuntime::new(
        Arc::new(ObjectStoreRegistry::default()),
        None,
    ));
    let codecs = SessionConfig::new().with_distributed_user_codec(
        LanceQueryCodec::new(Arc::new(LanceDatasetOpener::new(
            DatasetOpenerConfig::default(),
        )))
        .with_scales(Arc::clone(&runtime)),
    );
    let spec = TaskOutputSpec {
        retention: std::time::Duration::from_secs(3600),
        output_budget: None,
        storage_uri: "memory://task-plans".into(),
        attempt: AttemptId {
            query: "node-0.q1".into(),
            stage: 1,
            task: 0,
            attempt: 0,
        },
        task_count: 1,
        compression: ObjectCompression::Lz4,
        samples: None,
    };
    let live = common::live_count();
    // (query, whether its plan filters a scan, whether the filter keeps
    // a small part of t)
    let cases = [
        (
            "SELECT t.id, dim.label FROM t JOIN dim ON t.k = dim.k WHERE dim.weight > 11",
            true,
            true,
        ),
        (
            "SELECT a.id, a.v FROM t a JOIN t b ON a.id = b.id WHERE b.v < 100",
            true,
            true,
        ),
        (
            "SELECT id, v FROM t ORDER BY v DESC, id LIMIT 3",
            true,
            false,
        ),
        // Joins that need NULL keys leave their scans unfiltered.
        (
            "SELECT a.id, b.id FROM t a JOIN t b ON a.k IS NOT DISTINCT FROM b.k \
             WHERE a.id < 40 AND b.id > 1450",
            false,
            false,
        ),
        (
            "SELECT k FROM t WHERE id < 200 EXCEPT SELECT k FROM t WHERE id > 1000",
            false,
            false,
        ),
        (
            "SELECT id FROM t WHERE id < 60 AND k NOT IN \
             (SELECT k FROM t WHERE id > 1000 AND (k < 5 OR k IS NULL))",
            false,
            false,
        ),
    ];
    for (sql, filtered, selective) in cases {
        let prepared = engine.prepare(&request(sql)).await.unwrap();
        let expected = without.prepare(&request(sql)).await.unwrap();
        let expected = common::row_multiset(&collect(&expected).await.unwrap());
        let head = MaterializeExec::try_new(
            Arc::clone(prepared.physical_plan()),
            &DistributedCodec::new_combined_with_user(&codecs),
            spec.clone(),
            Arc::clone(&runtime),
        )
        .unwrap();
        for takes in [true, false] {
            let mut options = RuntimeFilterOptions::default();
            options.enabled = takes;
            let context =
                SessionContext::new_with_config(codecs.clone().with_option_extension(options))
                    .task_ctx();
            let plan = head.decode_plan(&context).unwrap();
            let rows = datafusion::physical_plan::collect(Arc::clone(&plan), context)
                .await
                .unwrap();
            assert_eq!(common::row_multiset(&rows), expected, "{sql}: {takes}");
            let scans = scans_of(&plan);
            let probes: Vec<_> = scans.iter().filter(|(_, filtered, _)| *filtered).collect();
            if !(takes && filtered) {
                assert!(probes.is_empty(), "{sql}: {takes}: {scans:?}");
                continue;
            }
            assert_eq!(probes.len(), 1, "{sql}: {scans:?}");
            let (table, _, returned) = probes[0];
            assert_eq!(table, "lance.generic.t", "{sql}");
            if selective {
                assert!(
                    *returned > 0 && *returned * 5 < live,
                    "{sql}: {returned} of {live}"
                );
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn top_k_sorts_filter_their_scans_as_they_go() {
    let fixture = Fixture::new().await;
    // A top-k sort's filter changes while the scan runs: the scan applies
    // its value on each batch, and results do not change. Nulls sort first
    // in descending order, so the first case's bound is about nulls.
    // DataFusion's filters from min/max aggregations stay off: in
    // DataFusion 54 a partition that has aggregated no value yet resets the
    // shared min bound, and the filter then drops rows that change the
    // result (with them, and with scans passing on batches the runtime
    // filters emptied, the third case's min(id) came out 97 or 485, not 1).
    let cases = [
        ("SELECT id, v FROM t ORDER BY v DESC, id LIMIT 3", true),
        (
            "SELECT id, v FROM t ORDER BY v NULLS LAST, id DESC LIMIT 5",
            true,
        ),
        ("SELECT min(id), max(v), min(v) FROM t", false),
    ];
    for (sql, runtime_filtered) in cases {
        let with = fixture.engine_with(EngineConfig::default(), false);
        let without = fixture.engine_with(
            EngineConfig {
                runtime_filters: false,
                ..Default::default()
            },
            false,
        );
        let filtered = with.prepare(&request(sql)).await.unwrap();
        let expected = without.prepare(&request(sql)).await.unwrap();
        let rows = collect(&filtered).await.unwrap();
        assert_eq!(
            common::row_multiset(&rows),
            common::row_multiset(&collect(&expected).await.unwrap()),
            "{sql}"
        );
        let scans = scans_after_execution(&filtered);
        assert_eq!(
            scans.iter().any(|(_, filtered, _)| *filtered),
            runtime_filtered,
            "{sql}: {scans:?}"
        );
        let unfiltered = scans_after_execution(&expected);
        assert!(unfiltered.iter().all(|(_, filtered, _)| !filtered), "{sql}");
    }
}
