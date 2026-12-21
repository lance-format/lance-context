//! Generated semantic cases with an independent oracle. Seeded tables vary
//! layouts (fragment sizes, appends, a scalar index over some fragments,
//! Lance file versions, deletions that empty a fragment), column widths and
//! types, key cardinalities, skew, NULLs and duplicate keys; generated
//! filters, aggregates, DISTINCT and set operations, joins, and IN, EXISTS
//! and NOT IN subqueries over them return, in every mode, the rows a plain
//! Rust oracle computes from the generated rows. Each query also returns the
//! same column types in every mode, and every query that reads a table of
//! several fragments, but those planned as one task, runs distributed in
//! `streaming` and staged in `scales`. Every profile runs with the engine's
//! defaults; two run again with partitioned hash joins, three partitions
//! per task, seven-row shuffle batches and DataFusion Distributed's partial
//! reduce.
//!
//! A failure names the profile, its seed, the case and the mode. The seed
//! of every profile can be replaced with `SQL_SEMANTIC_SEED` (decimal, or
//! hexadecimal after `0x`) to draw other tables and queries.

mod cases;
mod data;
mod oracle;
mod values;

use super::*;

use arrow_schema::DataType;
use data::{Profile, Rng};

/// Most rows a generated query may return; a larger one is drawn again.
const MAX_ROWS: usize = 20_000;

fn seeded(mut profile: Profile) -> Profile {
    if let Ok(seed) = std::env::var("SQL_SEMANTIC_SEED") {
        profile.seed = match seed.strip_prefix("0x") {
            Some(hex) => u64::from_str_radix(hex, 16),
            None => seed.parse(),
        }
        .unwrap_or_else(|error| panic!("SQL_SEMANTIC_SEED {seed}: {error}"));
    }
    profile
}

/// The engine's defaults: small hash-join inputs are collected and
/// broadcast.
fn defaults() -> (&'static str, PoolOptions) {
    ("defaults", PoolOptions::default())
}

/// Every hash join that can be partitioned is, with three partitions per
/// task, seven-row shuffle batches and DataFusion Distributed's partial
/// reduce.
fn partitioned() -> (&'static str, PoolOptions) {
    (
        "partitioned",
        PoolOptions {
            partition_joins: true,
            target_partitions: 3,
            shuffle_batch_size: 7,
            partial_reduce: true,
            ..Default::default()
        },
    )
}

/// Run `check`, one of the pool tests' assertions about a query, keeping
/// its panic message with `context` among `failures`.
fn holds(failures: &mut Vec<String>, context: &str, check: impl FnOnce()) {
    if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(check)) {
        let message = panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|text| text.to_string()))
            .unwrap_or_default();
        failures.push(format!("{context}: {message}"));
    }
}

/// Write `profile`'s tables, draw its queries, and run each on a pool of
/// two, configured as `configuration` says, in every mode against the
/// oracle.
async fn check(profile: Profile, configuration: (&'static str, PoolOptions)) {
    let (setup, options) = configuration;
    let partitioned = options.partition_joins;
    let profile = seeded(profile);
    let dir = tempfile::tempdir().unwrap();
    let tables = data::write(&profile, dir.path()).await;
    assert!(
        tables.facts.fragments >= 2,
        "{} seed {:#x}: facts has {} fragments",
        profile.name,
        profile.seed,
        tables.facts.fragments
    );
    // The queries draw from their own sequence, so the same tables can be
    // queried differently.
    let mut rng = Rng::new(profile.seed.rotate_left(32));
    let queries = cases::generate(&mut rng, &tables, &|query| {
        oracle::evaluate(query, &tables).len() <= MAX_ROWS
    });
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(scales_config(intermediate.path())),
        tables: tables.uris(),
        ..options
    })
    .await;
    let mut failures = Vec::new();
    for (number, query) in queries.iter().enumerate() {
        let sql = query.sql();
        let expected = oracle::evaluate(query, &tables);
        let node = &pool.nodes[number % pool.nodes.len()];
        let mut types: Option<Vec<DataType>> = None;
        for mode in [
            ExecutionMode::Single,
            ExecutionMode::Streaming,
            ExecutionMode::Scales,
        ] {
            let context = format!(
                "{} seed {:#x} ({setup}) case {number} ({}), {mode:?} on {}: {sql}",
                profile.name,
                profile.seed,
                query.family(),
                node.id
            );
            let (info, batches) = match run(node, &sql, mode).await {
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
            if let Err(difference) = values::same_rows(&values::rows(&batches), &expected) {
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
                if query.distributes(partitioned) {
                    failures.push(format!("{context}: ran on its owner alone"));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} runs failed:\n{}",
        failures.len(),
        queries.len() * 3,
        failures.join("\n")
    );
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn generated_queries_match_the_oracle_over_uneven_fragments() {
    check(data::uneven(), defaults()).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn generated_queries_match_the_oracle_over_a_hot_key_and_wide_strings() {
    check(data::hot_wide(), defaults()).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn generated_queries_match_the_oracle_over_mostly_null_nearly_unique_keys() {
    check(data::null_heavy(), defaults()).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn generated_queries_match_the_oracle_over_few_duplicated_keys() {
    check(data::few_keys(), defaults()).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn generated_queries_match_the_oracle_with_partitioned_joins_over_uneven_fragments() {
    check(data::uneven(), partitioned()).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn generated_queries_match_the_oracle_with_partitioned_joins_over_a_hot_key() {
    check(data::hot_wide(), partitioned()).await;
}
