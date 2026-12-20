//! Version-bound Lance scans: SQL results against an in-memory reference,
//! complete/disjoint task coverage, version binding, explicit source failures,
//! and codec round trips.

mod common;

use std::sync::Arc;
use std::time::Duration;

use arrow_array::{Int64Array, RecordBatch};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::error::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::metrics::MetricValue;
use datafusion::physical_plan::{collect, ExecutionPlan, ExecutionPlanProperties};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_proto::physical_plan::PhysicalExtensionCodec;
use futures::TryStreamExt;
use lance::dataset::{Dataset, WriteMode, WriteParams};
use lance_context_query::codec::LanceQueryCodec;
use lance_context_query::error::{ErrorCode, QueryError, SourceError};
use lance_context_query::source::{
    BoundDataset, DatasetOpener, DatasetOpenerConfig, LanceDatasetOpener, LanceScanExec,
    LanceScanSpec, LanceSqlTableProvider, RuntimeFilterOptions, ScanConfig, VersionRef,
};
use lance_core::memory::{NativeMemoryKind, NativeMemoryPool};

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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_admission_cannot_be_bypassed_by_a_cached_foreign_handle() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    common::build(&uri).await;
    let bound = bind(&uri, None).await;
    let opener = Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig {
        native_memory_limit: 64 * 1024 * 1024,
        index_cache_bytes: 0,
        metadata_cache_bytes: 0,
        ..Default::default()
    }));
    opener
        .remember(&bound.reference, bound.dataset.clone())
        .await;
    let reopened = opener.open(TABLE, &bound.reference).await.unwrap();
    assert!(Arc::ptr_eq(&reopened.session(), opener.session()));
    assert!(!Arc::ptr_eq(&reopened, &bound.dataset));
    let pool = opener.native_memory().clone();
    let occupied = pool
        .try_reserve(NativeMemoryKind::Read, pool.limit() - pool.reserved())
        .unwrap();
    let ctx = context_for(bound, opener.clone());
    let sql = "SELECT id, k, v FROM t WHERE k < 10";
    let error = run(&ctx, sql).await.unwrap_err();
    let error = QueryError::from_datafusion(&error);
    assert_eq!(error.code, ErrorCode::ResourcesExhausted, "{error:?}");
    assert!(error.message.contains("SQL_NATIVE_MEMORY_LIMIT_BYTES"));
    drop(occupied);

    // The same version and SQL succeed after pressure is released, including
    // the partial scalar index and deletion masks in the fixture.
    let actual = run(&ctx, sql).await.unwrap();
    let expected = run(&common::reference_context(TABLE), sql).await.unwrap();
    assert_eq!(
        common::row_multiset(&actual),
        common::row_multiset(&expected)
    );
    assert!(pool.peak() > 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_a_scan_releases_its_native_allocations() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    common::build(&uri).await;
    let opener = Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig {
        native_memory_limit: 64 * 1024 * 1024,
        index_cache_bytes: 0,
        metadata_cache_bytes: 0,
        ..Default::default()
    }));
    let pool = opener.native_memory().clone();
    let ctx = context_for(opener.bind(TABLE, &uri, None).await.unwrap(), opener);
    let mut stream = ctx
        .sql("SELECT * FROM t")
        .await
        .unwrap()
        .execute_stream()
        .await
        .unwrap();
    let batch = stream.try_next().await.unwrap().unwrap();
    assert!(batch.num_rows() > 0);
    assert!(pool.peak() > 0, "the scan must use native admission");
    drop(stream);
    drop(batch);
    drop(ctx);
    tokio::time::timeout(Duration::from_secs(5), async {
        while pool.reserved() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "{} native bytes remain after scan cancellation",
            pool.reserved()
        )
    });
}

/// Four columns of 4 Mi distinct int64 values in one fragment: 128 MiB
/// that encoding cannot shrink. A column's encoder writes a page once it
/// holds more than 8 MiB, so the 8 MiB batches make two 16 MiB pages per
/// column.
async fn build_wide(uri: &str) {
    const ROWS: i64 = 4 << 20;
    const BATCH: i64 = 1 << 20;
    let schema = Arc::new(arrow_schema::Schema::new(
        ["a", "b", "c", "d"]
            .map(|name| arrow_schema::Field::new(name, arrow_schema::DataType::Int64, false))
            .to_vec(),
    ));
    let batches: Vec<_> = (0..ROWS / BATCH)
        .map(|batch| {
            let columns = (0..4u64)
                .map(|column| {
                    let values = (batch * BATCH..(batch + 1) * BATCH).map(|row| {
                        (row as u64 ^ (column << 60)).wrapping_mul(0x9E37_79B9_7F4A_7C15) as i64
                    });
                    Arc::new(Int64Array::from_iter_values(values)) as arrow_array::ArrayRef
                })
                .collect();
            Ok(RecordBatch::try_new(Arc::clone(&schema), columns).unwrap())
        })
        .collect();
    let params = WriteParams {
        max_rows_per_file: ROWS as usize,
        max_rows_per_group: ROWS as usize,
        ..Default::default()
    };
    let reader = arrow_array::RecordBatchIterator::new(batches, schema);
    Dataset::write(reader, uri, Some(params)).await.unwrap();
}

/// A scan whose consumer stops reads ahead until its I/O buffer is full, and
/// holds what it read in the native budget: the opener's buffer bounds it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stalled_scan_reads_ahead_only_its_io_buffer() {
    const MIB: usize = 1 << 20;
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("wide.lance").to_str().unwrap().to_string();
    build_wide(&uri).await;
    // Native memory the scan holds after its first batch, waiting until it
    // holds `until` or two seconds pass.
    let stalled = |io_buffer: u64, until: usize| {
        let uri = uri.clone();
        async move {
            let opener = Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig {
                native_memory_limit: 1 << 30,
                index_cache_bytes: 0,
                metadata_cache_bytes: 0,
                scan_io_buffer_bytes: Some(io_buffer),
                ..Default::default()
            }));
            assert_eq!(opener.scan_io_buffer_bytes(), Some(io_buffer));
            let pool = opener.native_memory().clone();
            let bound = opener.bind(TABLE, &uri, None).await.unwrap();
            // Small batches: what the scan decodes ahead stays within a page.
            let config = SessionConfig::new()
                .with_target_partitions(1)
                .with_batch_size(1024);
            let ctx = SessionContext::new_with_config(config);
            let provider =
                LanceSqlTableProvider::new("lance.test.t", bound, opener, ScanConfig::default());
            ctx.register_table(TABLE, Arc::new(provider)).unwrap();
            let mut stream = ctx
                .sql("SELECT a, b, c, d FROM t")
                .await
                .unwrap()
                .execute_stream()
                .await
                .unwrap();
            let batch = stream.try_next().await.unwrap().unwrap();
            assert!(batch.num_rows() > 0);
            let start = std::time::Instant::now();
            while pool.reserved() < until && start.elapsed() < Duration::from_secs(2) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            pool.peak()
        }
    };
    // Lance's own buffer for local files (512 MiB at 16 I/O threads) takes
    // in all 128 MiB.
    let unbounded = stalled(512 << 20, 120 * MIB).await;
    assert!(unbounded >= 120 * MIB, "{unbounded} bytes");
    // An 8 MiB buffer: the first page of every column, which the first
    // batch needs whatever the buffer (64 MiB), and at most the buffer more.
    let bounded = stalled(8 << 20, usize::MAX).await;
    assert!(bounded <= 72 * MIB, "{bounded} bytes");
}

/// Without a configured size, the opener gives each scan stream its share of
/// the native budget, unless Lance's LANCE_DEFAULT_IO_BUFFER_SIZE is set.
#[tokio::test]
async fn the_opener_sizes_scan_buffers_from_the_native_budget() {
    let opener = LanceDatasetOpener::new(DatasetOpenerConfig {
        native_memory_limit: 6 << 30,
        scan_partitions: 16,
        ..Default::default()
    });
    let expected = lance::dataset::scanner::get_default_io_buffer_size_override()
        .map_or(Some(48 << 20), |_| None);
    assert_eq!(opener.scan_io_buffer_bytes(), expected);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sql_over_bound_version_matches_in_memory_reference() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    common::build(&uri).await;
    let lance = context_for(bind(&uri, None).await, opener());
    let reference = common::reference_context(TABLE);

    for sql in common::UNORDERED {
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
    for sql in common::ORDERED {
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
async fn scans_take_runtime_filters_only_in_sessions_that_ask() {
    // DataFusion's dynamic filters are on by default, but a join's filter is
    // sound for a scan only with `NullEqualJoinFilters` (the query
    // engine's): scans take none unless the session asks.
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    common::build(&uri).await;
    let sql = "SELECT a.id FROM t a JOIN t b ON a.k = b.k WHERE b.id = 7";
    let filters = |plan: &Arc<dyn ExecutionPlan>| {
        let mut filters = 0;
        plan.apply(|node| {
            if let Some(scan) = node.downcast_ref::<LanceScanExec>() {
                filters += scan.runtime_filters().len();
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        filters
    };
    let plain = context_for(bind(&uri, None).await, opener());
    let plan = plain
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert_eq!(filters(&plan), 0);
    let mut options = RuntimeFilterOptions::default();
    options.enabled = true;
    let config = SessionConfig::new().with_option_extension(options);
    let asking = SessionContext::new_with_config(config);
    let provider = LanceSqlTableProvider::new(
        "lance.test.t",
        bind(&uri, None).await,
        opener(),
        ScanConfig::default(),
    );
    asking.register_table(TABLE, Arc::new(provider)).unwrap();
    let plan = asking
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert_eq!(filters(&plan), 1);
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn float_ranges_stay_above_the_scan() {
    // `fz` has a ZoneMap index on `x`, and its last fragment holds only NaN
    // and -NaN. Lance's ZoneMap orders NaN unlike DataFusion: answering a
    // range over `x`, it would skip that fragment, and for a -NaN lower
    // bound every other one too. Ranges over floats stay above the scan;
    // equality and lists still run in Lance, which answers them as
    // DataFusion does.
    let dir = tempfile::tempdir().unwrap();
    common::build_float_keys(dir.path()).await;
    let uri = dir.path().join("fz.lance").to_str().unwrap().to_string();
    let lance = SessionContext::new();
    let provider = LanceSqlTableProvider::new(
        "lance.test.fz",
        bind(&uri, None).await,
        opener(),
        ScanConfig::default(),
    );
    lance.register_table("fz", Arc::new(provider)).unwrap();
    let reference = common::reference_context(TABLE);
    // (query, whether Lance gets a filter, whether a filter stays above)
    for (sql, pushed, above) in [
        ("SELECT id FROM fz WHERE x > 50", false, true),
        (
            "SELECT id FROM fz WHERE CAST('NaN' AS DOUBLE) > x",
            false,
            true,
        ),
        (
            "SELECT id FROM fz WHERE x <= CAST('NaN' AS DOUBLE)",
            false,
            true,
        ),
        (
            "SELECT id FROM fz WHERE x >= -CAST('NaN' AS DOUBLE)",
            false,
            true,
        ),
        (
            "SELECT id FROM fz WHERE x BETWEEN -CAST('NaN' AS DOUBLE) AND 0",
            false,
            true,
        ),
        ("SELECT id FROM fz WHERE id >= 200 AND x < 0", true, true),
        (
            "SELECT id FROM fz WHERE x = CAST('NaN' AS DOUBLE)",
            true,
            false,
        ),
        (
            "SELECT id FROM fz WHERE x IN (1.5, -CAST('NaN' AS DOUBLE))",
            true,
            false,
        ),
    ] {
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
        assert_eq!(filter.is_some(), pushed, "{sql}: {filter:?}");
        assert_eq!(has_filter_exec, above, "{sql}");
        let rows = run(&lance, sql).await.unwrap();
        let expected = run(&reference, sql).await.unwrap();
        assert_eq!(
            common::row_multiset(&rows),
            common::row_multiset(&expected),
            "{sql}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_scan_reports_when_its_partitions_end_and_what_lance_read() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    common::build(&uri).await;
    let ctx = context_for(bind(&uri, None).await, opener());
    let plan = ctx
        .sql("SELECT id, v FROM t")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let rows: usize = collect(Arc::clone(&plan), ctx.task_ctx())
        .await
        .unwrap()
        .iter()
        .map(RecordBatch::num_rows)
        .sum();
    let scan = find_scan(&plan).unwrap();
    let partitions = scan.output_partitioning().partition_count();
    assert!(partitions > 1, "{partitions} partitions");
    let metrics = scan.metrics().unwrap();
    let sum = |name: &str| metrics.sum_by_name(name).map(|value| value.as_usize());
    // DataFusion's own output metrics have no names to sum by.
    assert_eq!(metrics.output_rows(), Some(rows));
    let builtin = |kind: fn(&MetricValue) -> bool| {
        metrics
            .sum(|metric| kind(metric.value()))
            .map(|value| value.as_usize())
    };
    assert!(builtin(|value| matches!(value, MetricValue::OutputBytes(_))).unwrap() > 0);
    assert!(builtin(|value| matches!(value, MetricValue::OutputBatches(_))).unwrap() > 0);
    // Every partition ended: the instance has its summary. Only partitions
    // that read count toward the window and tail, every one toward idle.
    let window = sum("scan_window_time").unwrap();
    let tail = sum("scan_tail_time").unwrap();
    assert!(window > 0 && tail <= window, "window {window} tail {tail}");
    assert!(sum("scan_idle_time").unwrap() <= window * partitions);
    assert!(sum("scan_start_skew_time").unwrap() <= window);
    assert!(sum("scan_wait_time").is_some());
    assert!(sum("scan_downstream_time").is_some());
    assert_eq!(sum("scan_partitions_unfinished"), Some(0));
    // What Lance's own plans read, which would not show otherwise: at least
    // the rows returned.
    assert!(sum("lance_rows_scanned").unwrap() >= rows);
    assert!(sum("lance_bytes_read").unwrap() > 0);
    assert!(sum("lance_iops").is_some() && sum("lance_task_wait_time").is_some());
    // What its reads asked for, how large they were and where their time
    // went. Every physical read of some bytes counts in one size.
    assert!(sum("lance_requested_bytes").unwrap() > 0);
    let reads: usize = [
        "lance_reads_le_64k",
        "lance_reads_le_1m",
        "lance_reads_le_8m",
        "lance_reads_gt_8m",
    ]
    .into_iter()
    .map(|name| sum(name).unwrap())
    .sum();
    assert!(
        reads > 0 && reads <= sum("lance_iops").unwrap(),
        "{reads} reads"
    );
    assert!(sum("lance_io_read_time").unwrap() > 0);
    assert!(sum("lance_io_queue_time").is_some() && sum("lance_io_reserve_time").is_some());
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

    // The scan applies each filter itself. Ranges over floats stay above it
    // (`float_ranges_stay_above_the_scan`), so the range here is over integers.
    for filter in [
        "true",
        "k = 7",
        "k != 7",
        "k IS NULL",
        "k IN (3, 4) OR id > 1000",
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
async fn row_sized_task_variants_keep_snapshot_coverage_across_the_codec() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
    let mut latest = common::build(&uri).await;
    let bound = bind(&uri, None).await;
    let version = bound.reference.clone();
    // The distributed variants must continue reading the selected version,
    // including its partial index and deletion masks, after another commit.
    latest.delete("id < 500").await.unwrap();
    assert!(latest.version().version > version.version);
    let opener = opener();
    let codec = LanceQueryCodec::new(opener.clone());
    let lance = context_for(bound, opener);
    let reference = common::reference_context(TABLE);
    // Ranges over floats stay above the scan, so the range here is over integers.
    for sql in [
        "SELECT id FROM t WHERE k IS NULL OR k < 10",
        "SELECT id FROM t WHERE s LIKE 's1%' OR id > 1000",
        "SELECT id FROM t WHERE id < 0",
    ] {
        let expected = run(&reference, sql).await.unwrap();
        let mut expected: Vec<i64> = expected
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        expected.sort_unstable();
        let plan = lance
            .sql(sql)
            .await
            .unwrap()
            .create_physical_plan()
            .await
            .unwrap();
        let scan = find_scan(&plan).unwrap();
        let scan = scan.downcast_ref::<LanceScanExec>().unwrap();
        for tasks in [1, 2, 6] {
            let variants = scan
                .split_for_tasks_with_work_targets(tasks, usize::MAX, 128)
                .unwrap();
            assert_eq!(variants.len(), tasks);
            let mut actual = Vec::new();
            for variant in variants {
                assert_eq!(variant.spec().dataset, version);
                assert_eq!(
                    variant.properties().partitioning.partition_count(),
                    scan.properties().partitioning.partition_count(),
                );
                let expected_spec = variant.spec().clone();
                let mut bytes = Vec::new();
                codec.try_encode(Arc::new(variant), &mut bytes).unwrap();
                let decoded = codec.try_decode(&bytes, &[], &lance.task_ctx()).unwrap();
                assert_eq!(
                    decoded.downcast_ref::<LanceScanExec>().unwrap().spec(),
                    &expected_spec
                );
                actual.extend(ids_of(decoded, lance.task_ctx()).await);
            }
            actual.sort_unstable();
            assert_eq!(actual, expected, "{sql}; {tasks} tasks");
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
