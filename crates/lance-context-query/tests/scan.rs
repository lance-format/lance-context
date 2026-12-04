//! Version-bound Lance scans: SQL results against an in-memory reference,
//! complete/disjoint task coverage, version binding, explicit source failures,
//! and codec round trips.

mod common;

use std::sync::Arc;

use arrow_array::{Int64Array, RecordBatch};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::error::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::{collect, ExecutionPlan, ExecutionPlanProperties};
use datafusion::prelude::SessionContext;
use datafusion_proto::physical_plan::PhysicalExtensionCodec;
use futures::TryStreamExt;
use lance::dataset::{Dataset, WriteMode, WriteParams};
use lance_context_query::codec::LanceQueryCodec;
use lance_context_query::error::SourceError;
use lance_context_query::source::{
    BoundDataset, DatasetOpener, DatasetOpenerConfig, LanceDatasetOpener, LanceScanExec,
    LanceScanSpec, LanceSqlTableProvider, ScanConfig, VersionRef,
};

const TABLE: &str = "t";

fn opener() -> Arc<LanceDatasetOpener> {
    Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default()))
}

async fn bind(uri: &str, version: Option<u64>) -> BoundDataset {
    let dataset = Dataset::open(uri).await.unwrap();
    let dataset = match version {
        Some(version) => dataset.checkout_version(version).await.unwrap(),
        None => dataset,
    };
    BoundDataset::new(uri, Arc::new(dataset))
}

fn context_for(bound: BoundDataset, opener: Arc<dyn DatasetOpener>) -> SessionContext {
    let ctx = SessionContext::new();
    let provider = LanceSqlTableProvider::new("lance.test.t", bound, opener, ScanConfig::default());
    ctx.register_table(TABLE, Arc::new(provider)).unwrap();
    ctx
}

async fn run(ctx: &SessionContext, sql: &str) -> Result<Vec<RecordBatch>, DataFusionError> {
    ctx.sql(sql).await?.collect().await
}

/// Queries whose results are compared as multisets.
const UNORDERED: &[&str] = &[
    "SELECT * FROM t",
    "SELECT id, k FROM t WHERE k = 7",
    "SELECT id FROM t WHERE k != 7",
    "SELECT id FROM t WHERE k < 10",
    "SELECT id FROM t WHERE k IN (1, 2, 49)",
    "SELECT id FROM t WHERE k NOT IN (1, 2, 49)",
    "SELECT id FROM t WHERE k IS NULL",
    "SELECT id FROM t WHERE k IS NOT NULL AND v > 100",
    "SELECT id FROM t WHERE k BETWEEN 10 AND 20 OR s = 's3'",
    "SELECT id FROM t WHERE NOT (k = 3)",
    "SELECT id, s FROM t WHERE s LIKE 's1%'",
    "SELECT id FROM t WHERE d >= DATE '2019-06-01'",
    "SELECT \"Mixed Case\", count(*) FROM t GROUP BY \"Mixed Case\"",
    "SELECT \"order\", sum(v) FROM t WHERE \"order\" > 2 GROUP BY \"order\"",
    "SELECT count(*) FROM t",
    "SELECT count(*) FROM t WHERE k = 3",
    "SELECT count(*), sum(v) FROM t WHERE id < 0",
    "SELECT * FROM t WHERE id < 0",
    "SELECT k, count(*), sum(v), min(s), max(d) FROM t GROUP BY k",
    "SELECT DISTINCT k FROM t",
    "SELECT a.id, b.id FROM t a JOIN t b ON a.k = b.k AND a.id < b.id WHERE a.id < 100",
    "SELECT a.id FROM t a LEFT JOIN t b ON a.k = b.k + 100 WHERE b.id IS NULL",
    "SELECT id FROM t WHERE k IN (SELECT k FROM t WHERE id = 33)",
    "SELECT id FROM t WHERE NOT EXISTS (SELECT 1 FROM t b WHERE b.k = t.k AND b.id < t.id)",
    "SELECT id, row_number() OVER (PARTITION BY k ORDER BY id) FROM t",
    "SELECT id FROM t WHERE k = (SELECT max(k) FROM t)",
    "WITH x AS (SELECT k, count(*) AS n FROM t GROUP BY k) SELECT k FROM x WHERE n > 25",
    "SELECT k FROM t WHERE id < 50 UNION SELECT k FROM t WHERE id > 1400",
    "SELECT k FROM t WHERE id < 200 EXCEPT SELECT k FROM t WHERE id > 1000",
];

/// Queries whose results are compared in order.
const ORDERED: &[&str] = &[
    "SELECT id, v FROM t ORDER BY v DESC NULLS LAST, id LIMIT 7",
    "SELECT id FROM t WHERE k = 5 ORDER BY id",
    "SELECT k, count(*) AS n FROM t GROUP BY k ORDER BY n DESC, k NULLS FIRST",
    "SELECT id FROM t ORDER BY id LIMIT 5 OFFSET 30",
];

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sql_over_bound_version_matches_in_memory_reference() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    common::build(&uri).await;
    let lance = context_for(bind(&uri, None).await, opener());
    let reference = common::reference_context(TABLE);

    for sql in UNORDERED {
        let actual = run(&lance, sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
        let expected = run(&reference, sql).await.unwrap();
        assert_eq!(
            common::row_multiset(&actual),
            common::row_multiset(&expected),
            "{sql}"
        );
    }
    for sql in ORDERED {
        let actual = run(&lance, sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
        let expected = run(&reference, sql).await.unwrap();
        assert_eq!(
            common::rendered_rows(&actual),
            common::rendered_rows(&expected),
            "{sql}"
        );
    }
    // LIMIT without ORDER BY may return any qualifying rows: check the count
    // and that every row qualifies.
    let limited = run(&lance, "SELECT id FROM t WHERE k = 5 LIMIT 3")
        .await
        .unwrap();
    let rows = common::row_multiset(&limited);
    assert_eq!(rows.len(), 3);
    let qualifying = common::row_multiset(
        &run(&reference, "SELECT id FROM t WHERE k = 5")
            .await
            .unwrap(),
    );
    assert!(rows.iter().all(|row| qualifying.contains(row)));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn only_exact_filters_are_pushed_into_the_scan() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    common::build(&uri).await;
    let lance = context_for(bind(&uri, None).await, opener());

    let plan_of = |sql: &'static str| {
        let lance = lance.clone();
        async move {
            let plan = lance
                .sql(sql)
                .await
                .unwrap()
                .create_physical_plan()
                .await
                .unwrap();
            let scan = find_scan(&plan).expect("plan contains a Lance scan");
            let filter = scan
                .downcast_ref::<LanceScanExec>()
                .unwrap()
                .spec()
                .filter
                .clone();
            let mut has_filter_exec = false;
            plan.apply(|node| {
                has_filter_exec |= node.name() == "FilterExec";
                Ok(TreeNodeRecursion::Continue)
            })
            .unwrap();
            (filter, has_filter_exec)
        }
    };

    // Deterministic predicates over the table's columns run inside Lance
    // (index lookups plus refinement) and are not re-evaluated above it.
    for sql in [
        "SELECT id FROM t WHERE k = 7",
        "SELECT id FROM t WHERE k IN (1, 2) AND s LIKE 's1%'",
        "SELECT id FROM t WHERE t.k IS NULL OR lower(s) = 's4'",
        "SELECT id FROM t WHERE \"Mixed Case\" = 'm1' AND \"order\" BETWEEN 1 AND 3",
    ] {
        let (filter, has_filter_exec) = plan_of(sql).await;
        assert!(filter.is_some(), "{sql}: filter not pushed");
        assert!(!has_filter_exec, "{sql}: filter evaluated twice");
    }
    // Volatile predicates stay above the scan.
    let (filter, has_filter_exec) = plan_of("SELECT id FROM t WHERE random() < 2.0").await;
    assert!(filter.is_none());
    assert!(has_filter_exec);
    // A mix pushes the exact conjunct and keeps the rest.
    let (filter, has_filter_exec) =
        plan_of("SELECT id FROM t WHERE k = 7 AND random() < 2.0").await;
    assert!(filter.is_some());
    assert!(has_filter_exec);
    let rows = run(&lance, "SELECT id FROM t WHERE k = 7 AND random() < 2.0")
        .await
        .unwrap();
    let expected = run(
        &common::reference_context(TABLE),
        "SELECT id FROM t WHERE k = 7",
    )
    .await
    .unwrap();
    assert_eq!(common::row_multiset(&rows), common::row_multiset(&expected));
}

fn find_scan(plan: &Arc<dyn ExecutionPlan>) -> Option<Arc<dyn ExecutionPlan>> {
    let mut found = None;
    plan.apply(|node| {
        if node.downcast_ref::<LanceScanExec>().is_some() {
            found = Some(Arc::clone(node));
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    found
}

async fn ids_of(plan: Arc<dyn ExecutionPlan>, ctx: Arc<TaskContext>) -> Vec<i64> {
    let mut ids = Vec::new();
    for partition in 0..plan.output_partitioning().partition_count() {
        let batches: Vec<RecordBatch> = plan
            .execute(partition, Arc::clone(&ctx))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        for batch in batches {
            let column = batch.column_by_name("id").unwrap();
            ids.extend(
                column
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values(),
            );
        }
    }
    ids
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn task_variants_cover_the_input_exactly_once() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    common::build(&uri).await;
    let lance = context_for(bind(&uri, None).await, opener());
    let reference = common::reference_context(TABLE);

    for filter in [
        "true",
        "k = 7",
        "k != 7",
        "k IS NULL",
        "k IN (3, 4) OR v > 500",
        "s = 's5'",
        "id < 0",
    ] {
        let sql = format!("SELECT id FROM t WHERE {filter}");
        let expected: Vec<i64> = {
            let batches = run(&reference, &sql).await.unwrap();
            let mut ids: Vec<i64> = batches
                .iter()
                .flat_map(|b| {
                    b.column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .values()
                        .to_vec()
                })
                .collect();
            ids.sort_unstable();
            ids
        };
        let plan = lance
            .sql(&sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let scan = find_scan(&plan).expect("plan contains a Lance scan");
        let scan = scan.downcast_ref::<LanceScanExec>().unwrap();
        for tasks in 1..=6 {
            let mut ids = Vec::new();
            let variants = scan.split_for_tasks(tasks).unwrap();
            assert_eq!(variants.len(), tasks);
            for variant in variants {
                assert_eq!(
                    variant.properties().partitioning.partition_count(),
                    scan.properties().partitioning.partition_count()
                );
                let variant: Arc<dyn ExecutionPlan> = Arc::new(variant);
                // The scan applies the exact pushed filter itself.
                ids.extend(ids_of(variant, lance.task_ctx()).await);
            }
            ids.sort_unstable();
            assert_eq!(ids, expected, "filter {filter} split into {tasks} tasks");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bound_version_ignores_later_commits() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    let dataset = common::build(&uri).await;
    let bound = bind(&uri, Some(dataset.version().version)).await;
    let opener = opener();
    let lance = context_for(bound.clone(), opener.clone());

    // Commit more rows and deletions after binding.
    let reader =
        arrow_array::RecordBatchIterator::new(vec![Ok(common::rows(5000, 50))], common::schema());
    let params = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };
    let mut latest = Dataset::write(reader, uri.as_str(), Some(params))
        .await
        .unwrap();
    latest.delete("id < 500").await.unwrap();
    assert!(latest.version().version > bound.reference.version);

    let reference = common::reference_context(TABLE);
    for sql in [
        "SELECT count(*), sum(v) FROM t",
        "SELECT id FROM t WHERE k = 7",
    ] {
        let actual = run(&lance, sql).await.unwrap();
        let expected = run(&reference, sql).await.unwrap();
        assert_eq!(
            common::row_multiset(&actual),
            common::row_multiset(&expected),
            "{sql}"
        );
    }

    // A fresh binding observes the new version.
    let fresh = context_for(bind(&uri, None).await, opener);
    let rows = run(&fresh, "SELECT count(*) FROM t WHERE id < 500")
        .await
        .unwrap();
    assert_eq!(common::rendered_rows(&rows), vec!["0".to_string()]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mismatched_and_missing_versions_fail_explicitly() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    let dataset = common::build(&uri).await;
    let reference = VersionRef::for_dataset(&uri, &dataset);
    let opener = opener();

    let wrong_manifest = VersionRef {
        manifest_timestamp_nanos: reference.manifest_timestamp_nanos + 1,
        ..reference.clone()
    };
    let error = opener
        .open("lance.test.t", &wrong_manifest)
        .await
        .unwrap_err();
    assert!(
        matches!(
            SourceError::find(&error),
            Some(SourceError::VersionMismatch { .. })
        ),
        "{error}"
    );

    let missing = VersionRef {
        version: reference.version + 100,
        ..reference.clone()
    };
    let error = opener.open("lance.test.t", &missing).await.unwrap_err();
    assert!(
        matches!(
            SourceError::find(&error),
            Some(SourceError::VersionUnavailable { .. })
        ),
        "{error}"
    );

    // A fragment that is not part of the bound version fails the scan.
    let spec = LanceScanSpec {
        table: "lance.test.t".to_string(),
        dataset: reference.clone(),
        columns: vec!["id".to_string()],
        filter: None,
        limit: None,
        partitions: vec![vec![dataset.manifest().fragments[0].id, 9_999]],
        schema: Arc::new(common::schema().project(&[0]).unwrap()),
        options: Default::default(),
    };
    let scan = Arc::new(LanceScanExec::new(spec, opener.clone(), None).unwrap());
    let error = collect(scan, Arc::new(TaskContext::default()))
        .await
        .unwrap_err();
    assert!(
        matches!(
            SourceError::find(&error),
            Some(SourceError::MissingFragment {
                fragment: 9_999,
                ..
            })
        ),
        "{error}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn missing_data_files_fail_instead_of_skipping() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    let dataset = common::build(&uri).await;
    let lance = context_for(bind(&uri, None).await, opener());

    let file = &dataset.manifest().fragments[0].files[0].path;
    std::fs::remove_file(dir.path().join("t.lance").join("data").join(file)).unwrap();

    let error = run(&lance, "SELECT sum(v) FROM t").await.unwrap_err();
    assert!(
        matches!(
            SourceError::find(&error),
            Some(SourceError::VersionUnavailable { .. })
        ),
        "expected an unavailable-version error, got {error}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn codec_round_trip_preserves_the_scan() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    common::build(&uri).await;
    let opener = opener();
    let lance = context_for(bind(&uri, None).await, opener.clone());
    let codec = LanceQueryCodec::new(opener);

    for sql in [
        "SELECT * FROM t",
        "SELECT id, s FROM t WHERE k IN (1, 2) AND s LIKE 's%' AND d < DATE '2019-09-01'",
        "SELECT id FROM t WHERE CAST(v AS BIGINT) % 3 = 1 OR \"Mixed Case\" = 'm2'",
        "SELECT count(*) FROM t WHERE k IS NULL OR v BETWEEN 10.5 AND 99.0",
        "SELECT id FROM t WHERE lower(s) = 's4' AND \"order\" <> 3",
        // Limited scans may return any qualifying rows; compare the spec only.
        "SELECT id FROM t WHERE k > 3 LIMIT 9",
    ] {
        let plan = lance
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let original = find_scan(&plan).expect("plan contains a Lance scan");
        let mut buf = Vec::new();
        codec.try_encode(Arc::clone(&original), &mut buf).unwrap();
        let decoded = codec.try_decode(&buf, &[], &lance.task_ctx()).unwrap();
        let original_scan = original.downcast_ref::<LanceScanExec>().unwrap();
        let decoded_scan = decoded.downcast_ref::<LanceScanExec>().unwrap();
        assert_eq!(decoded_scan.spec(), original_scan.spec(), "{sql}");
        if original_scan.spec().limit.is_some() {
            continue;
        }

        let mut expected = ids_or_counts(Arc::clone(&original), lance.task_ctx()).await;
        let mut actual = ids_or_counts(decoded, lance.task_ctx()).await;
        expected.sort();
        actual.sort();
        assert_eq!(actual, expected, "{sql}");
    }

    // Non-Lance nodes are left to other codecs, without touching the buffer.
    let other = lance
        .sql("SELECT 1")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let mut buf = Vec::new();
    assert!(codec.try_encode(other, &mut buf).is_err());
    assert!(buf.is_empty());
}

async fn ids_or_counts(plan: Arc<dyn ExecutionPlan>, ctx: Arc<TaskContext>) -> Vec<String> {
    let mut rows = Vec::new();
    for partition in 0..plan.output_partitioning().partition_count() {
        let batches: Vec<RecordBatch> = plan
            .execute(partition, Arc::clone(&ctx))
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let rendered = common::rendered_rows(&batches);
        if rendered.iter().all(String::is_empty) {
            rows.push(format!("rows={}", rendered.len()));
        } else {
            rows.extend(rendered);
        }
    }
    rows
}
