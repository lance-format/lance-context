//! Nested-loop joins whose build side does not fit in the query's memory.

use datafusion::physical_plan::displayable;

use super::*;

/// The joins' build side: `WIDE_ROWS` rows of `WIDTH` bytes (32 MiB).
const WIDE_ROWS: usize = 8192;
const WIDTH: usize = 4096;

/// Each side keeps its wide column, so the planner keeps the join as written,
/// its left side the build side. No pair matches; the condition is on the
/// narrow column, as a nested-loop join evaluates it on every pair of rows.
const LEFT_JOIN: &str = "SELECT a.id, b.id, octet_length(a.payload), octet_length(b.payload) \
                         FROM w a LEFT JOIN w b ON a.v > b.v + 100";
const INNER_JOIN: &str = "SELECT a.id, b.id, octet_length(a.payload), octet_length(b.payload) \
                          FROM w a JOIN w b ON a.v > b.v + 100";

/// A table of `WIDE_ROWS` rows with a `WIDTH`-byte string each, in four
/// files, so that its scans have four partitions.
async fn wide_table(root: &TempDir) -> String {
    let table = root.path().join("w.lance").to_str().unwrap().to_owned();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let pad = "x".repeat(WIDTH);
    let batches: Vec<_> = (0..WIDE_ROWS)
        .step_by(1024)
        .map(|start| {
            let range = start..start + 1024;
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(
                        range.clone().map(|id| id as i64),
                    )),
                    Arc::new(Int64Array::from_iter_values(
                        range.clone().map(|id| (id % 17) as i64),
                    )),
                    Arc::new(StringArray::from_iter_values(range.map(|_| pad.as_str()))),
                ],
            )
        })
        .collect();
    Dataset::write(
        RecordBatchIterator::new(batches, Arc::clone(&schema)),
        table.as_str(),
        Some(lance::dataset::WriteParams {
            max_rows_per_file: WIDE_ROWS / 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    table
}

/// An engine of four partitions whose queries may hold `query_memory`
/// bytes, on a node that can spill, and that node's runtime.
fn wide_engine(root: &TempDir, table: &str, query_memory: usize) -> (QueryEngine, Arc<RuntimeEnv>) {
    let runtime = runtime_env(&ResourceConfig {
        memory_limit: 4 * query_memory,
        spill_limit: 1 << 30,
        spill_dirs: vec![root.path().join("spill")],
    })
    .unwrap();
    let engine = QueryEngine::new(
        EngineConfig {
            target_partitions: 4,
            batch_size: 1024,
            query_memory_limit: Some(query_memory),
            ..Default::default()
        },
        Arc::new(StaticDirectory::new().with_table("generic", "w", table)),
        Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
        Arc::clone(&runtime),
    );
    (engine, runtime)
}

/// The query's rows: how many, the distinct ids of their left rows, and how
/// many have a right row.
async fn join_rows(prepared: &PreparedQuery) -> Result<(usize, usize, usize), QueryError> {
    let batches: Vec<RecordBatch> = prepared
        .execute()?
        .try_collect()
        .await
        .map_err(QueryError::from)?;
    let mut ids = std::collections::HashSet::new();
    let (mut rows, mut matched) = (0, 0);
    for batch in &batches {
        let left = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        for row in 0..batch.num_rows() {
            rows += 1;
            ids.insert(left.value(row));
            matched += usize::from(batch.column(1).is_valid(row));
        }
    }
    Ok((rows, ids.len(), matched))
}

/// `sql`, prepared, after checking that it plans a nested-loop join of
/// `join_type` with the wide side as its build side.
async fn nested_loop(engine: &QueryEngine, sql: &str, join_type: &str) -> PreparedQuery {
    let prepared = engine.prepare(&request(sql)).await.unwrap();
    let plan = displayable(prepared.physical_plan().as_ref())
        .indent(true)
        .to_string();
    assert!(
        plan.contains(&format!("NestedLoopJoinExec: join_type={join_type},")),
        "{plan}"
    );
    prepared
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nested_loop_build_sides_fit_in_memory_or_fail_the_query() {
    let root = tempfile::tempdir().unwrap();
    let table = wide_table(&root).await;

    // In memory, the left join returns every left row once, without a right
    // row.
    let (engine, runtime) = wide_engine(&root, &table, 128 * MIB);
    let prepared = nested_loop(&engine, LEFT_JOIN, "Left").await;
    assert_eq!(
        join_rows(&prepared).await.unwrap(),
        (WIDE_ROWS, WIDE_ROWS, 0)
    );
    drop(prepared);
    clean(&runtime).await;

    // Over the query's memory, a build side does not spill: the query fails
    // with resources_exhausted. DataFusion's fallback, which loads the build
    // side in chunks, returned every left row once per probe partition here.
    let (engine, runtime) = wide_engine(&root, &table, 16 * MIB);
    for (sql, join_type) in [(LEFT_JOIN, "Left"), (INNER_JOIN, "Inner")] {
        let prepared = nested_loop(&engine, sql, join_type).await;
        let error = join_rows(&prepared).await.unwrap_err();
        assert_eq!(
            error.code,
            ErrorCode::ResourcesExhausted,
            "{sql}: {error:?}"
        );
        assert!(
            error
                .message
                .contains("a nested-loop join's build side must fit in memory"),
            "{sql}: {error:?}"
        );
        assert!(
            error.message.contains("SQL_QUERY_MEMORY_LIMIT_BYTES"),
            "{sql}: {error:?}"
        );
        assert_eq!(spilled_bytes(&prepared, "NestedLoopJoinExec"), 0, "{sql}");
        drop(prepared);
        clean(&runtime).await;
    }
}
