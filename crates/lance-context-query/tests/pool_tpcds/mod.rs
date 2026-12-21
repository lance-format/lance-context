//! Representative TPC-DS queries over TPC-DS-shaped tables (see [`data`]),
//! in every mode, against the answers of SQLite, an engine that shares
//! nothing with DataFusion (`answers.json`, which `scripts/tpcds/answers.py`
//! computes from the tables [`dump_tables_for_the_answers`] writes). It is
//! the oracle for the SQL the generated cases (`pool_semantic`) do not
//! reach: CTEs, correlated scalar subqueries, windows over aggregates, a
//! FULL OUTER JOIN of aggregates, CASE inside aggregates, INTERSECT and
//! EXCEPT across sales channels, join predicates repeated inside
//! disjunctions, DECIMAL arithmetic, and ORDER BY with LIMIT over joins of
//! up to six tables. The queries are TPC-DS's, adapted to the part of its
//! schema the tables have and to SQL both engines run: no ROLLUP, no date
//! arithmetic, every ORDER BY a total order of the output, NULLS FIRST or
//! LAST spelled out where a key can be NULL (SQLite puts NULLs first in
//! ascending order, DataFusion last).
//!
//! Each query runs on a pool of two in `single`, `streaming` and `scales`:
//! over tables of many fragments with the engine's defaults and with
//! partitioned hash joins, and over tables of one fragment each. Every mode
//! must return SQLite's rows in SQLite's order (doubles within a relative
//! 1e-9, decimals within one unit of their last digit) with the same column
//! types in every mode, and over many fragments every query must run
//! distributed in `streaming` and staged in `scales`.

mod answers;
mod data;

use super::*;

use arrow_schema::DataType;

use crate::semantic::holds;

/// The queries, by their TPC-DS numbers.
const QUERIES: [(&str, &str); 21] = [
    ("q01", include_str!("queries/q01.sql")),
    ("q03", include_str!("queries/q03.sql")),
    ("q06", include_str!("queries/q06.sql")),
    ("q07", include_str!("queries/q07.sql")),
    ("q19", include_str!("queries/q19.sql")),
    ("q20", include_str!("queries/q20.sql")),
    ("q28", include_str!("queries/q28.sql")),
    ("q36", include_str!("queries/q36.sql")),
    ("q38", include_str!("queries/q38.sql")),
    ("q42", include_str!("queries/q42.sql")),
    ("q48", include_str!("queries/q48.sql")),
    ("q50", include_str!("queries/q50.sql")),
    ("q52", include_str!("queries/q52.sql")),
    ("q55", include_str!("queries/q55.sql")),
    ("q65", include_str!("queries/q65.sql")),
    ("q73", include_str!("queries/q73.sql")),
    ("q87", include_str!("queries/q87.sql")),
    ("q93", include_str!("queries/q93.sql")),
    ("q96", include_str!("queries/q96.sql")),
    ("q97", include_str!("queries/q97.sql")),
    ("q98", include_str!("queries/q98.sql")),
];

/// The tables changed since `answers.json` was written.
const STALE: &str = "the tables are not those answers.json was computed from: rerun \
                     `SQL_TPCDS_DUMP=<dir> cargo test -p lance-context-query --test pool -- \
                     --ignored tpcds::dump_tables_for_the_answers`, then \
                     `python3 scripts/tpcds/answers.py <dir>`";

/// Write the tables as `layout` says and run every query on a pool of two
/// with `options`, in every mode, against SQLite's answers.
async fn check(layout: data::Layout, setup: &'static str, options: PoolOptions) {
    let tables = data::generate();
    let answers = answers::Answers::load();
    assert_eq!(data::digest(&tables), answers.digest, "{STALE}");
    let dir = tempfile::tempdir().unwrap();
    let uris = data::write(&tables, dir.path(), layout).await;
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        tables: uris,
        ..options
    })
    .await;
    let mut failures = Vec::new();
    for (number, (name, sql)) in QUERIES.iter().enumerate() {
        let answer = answers.get(name);
        let node = &pool.nodes[number % pool.nodes.len()];
        let mut types: Option<Vec<DataType>> = None;
        for mode in [
            ExecutionMode::Single,
            ExecutionMode::Streaming,
            ExecutionMode::Scales,
        ] {
            let context = format!("{layout:?} ({setup}) {name}, {mode:?} on {}", node.id);
            let (info, batches) = match run(node, sql, mode).await {
                Ok(done) => done,
                Err(error) => {
                    failures.push(format!("{context}: {error:?}"));
                    continue;
                }
            };
            if let Some(batch) = batches.first() {
                let these: Vec<DataType> = batch
                    .schema()
                    .fields()
                    .iter()
                    .map(|field| field.data_type().clone())
                    .collect();
                match &types {
                    Some(first) if *first != these => failures.push(format!(
                        "{context}: column types {these:?}, where the first mode had {first:?}"
                    )),
                    Some(_) => {}
                    None => types = Some(these),
                }
            }
            if let Err(difference) = answers::compare(&batches, answer) {
                failures.push(format!("{context}: {difference}"));
            }
            if mode == ExecutionMode::Single {
                holds(&mut failures, &context, || assert_ran_locally(&info));
            } else if info.execution.distribution.as_ref().unwrap().distributed {
                if mode == ExecutionMode::Streaming {
                    holds(&mut failures, &context, || assert_ran_distributed(&info));
                } else {
                    holds(&mut failures, &context, || {
                        assert_ran_staged(&info);
                        assert_eq!(info.stats.task_retries, 0, "{:?}", info.stats);
                    });
                }
            } else {
                holds(&mut failures, &context, || assert_ran_locally(&info));
                if layout == data::Layout::Fragmented {
                    failures.push(format!("{context}: ran on its owner alone"));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} runs failed:\n{}",
        failures.len(),
        QUERIES.len() * 3,
        failures.join("\n")
    );
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[test]
fn the_answers_are_for_these_tables() {
    let answers = answers::Answers::load();
    assert_eq!(data::digest(&data::generate()), answers.digest, "{STALE}");
    for (name, _) in QUERIES {
        let answer = answers.get(name);
        assert!(!answer.columns.is_empty(), "{name}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tpcds_queries_match_sqlite_over_many_fragments() {
    check(data::Layout::Fragmented, "defaults", PoolOptions::default()).await;
}

/// Every hash join that can be partitioned is, with three partitions per
/// task and seven-row shuffle batches. Not with DataFusion Distributed's
/// partial reduce: a worker runs a stage headed by one with a repartition
/// above it that the coordinator's plan lacks, so the stage's operator
/// metrics land one operator lower, and q38's and q87's exchange checks
/// fail on the bytes their join stages report received.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tpcds_queries_match_sqlite_with_partitioned_joins_over_many_fragments() {
    check(
        data::Layout::Fragmented,
        "partitioned",
        PoolOptions {
            partition_joins: true,
            target_partitions: 3,
            shuffle_batch_size: 7,
            ..Default::default()
        },
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tpcds_queries_match_sqlite_over_one_fragment_per_table() {
    check(data::Layout::Compact, "defaults", PoolOptions::default()).await;
}

/// Write the tables' live rows under `SQL_TPCDS_DUMP` for
/// `scripts/tpcds/answers.py`, whenever the tables or the queries change.
#[test]
#[ignore = "writes the tables for scripts/tpcds/answers.py"]
fn dump_tables_for_the_answers() {
    let dir = std::env::var("SQL_TPCDS_DUMP").expect("SQL_TPCDS_DUMP names a directory");
    let dir = std::path::Path::new(&dir);
    std::fs::create_dir_all(dir).unwrap();
    let tables = data::generate();
    let mut names = String::new();
    for table in &tables {
        std::fs::write(
            dir.join(format!("{}.jsonl", table.name)),
            data::jsonl(table),
        )
        .unwrap();
        names.push_str(table.name);
        names.push('\n');
    }
    std::fs::write(dir.join("tables.txt"), names).unwrap();
    println!("digest {}", data::digest(&tables));
}
