//! Generated semantic cases with an independent oracle. Seeded tables vary
//! layouts (fragment sizes, appends, a scalar index over some fragments,
//! Lance file versions, deletions that empty a fragment), column widths and
//! types, key cardinalities, skew, NULLs and duplicate keys; generated
//! filters, aggregates, DISTINCT and set operations, joins, IN, EXISTS and
//! NOT IN subqueries, ORDER BY with LIMIT, window functions and star joins
//! over them return, in every mode, the rows a plain Rust oracle computes
//! from the generated rows (in its order, for ORDER BY). Each query also
//! returns the same column types in every mode, and every query that reads
//! a table of several fragments, but those planned as one task, runs
//! distributed in `streaming` and staged in `scales`. Every profile runs
//! with the engine's defaults; two run again with partitioned hash joins,
//! three partitions per task, seven-row shuffle batches and DataFusion
//! Distributed's partial reduce; and two with partitioned joins and staged
//! execution that adapts to what its stages committed: coalesced and split
//! tasks, swapped join inputs, skipped empty stages, reused exchanges, and
//! windows without PARTITION BY over ranges of their sort key.
//!
//! A failure names the profile, its seed, the case and the mode. The seed
//! of every profile can be replaced with `SQL_SEMANTIC_SEED` (decimal, or
//! hexadecimal after `0x`) to draw other tables and queries.

mod cases;
pub(crate) mod data;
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

/// A configuration the queries run under: the pool's options, and what
/// staged execution changes in its default configuration.
struct Setup {
    name: &'static str,
    options: PoolOptions,
    scales: fn(ScalesConfig) -> ScalesConfig,
    /// Whether staged stages can run as other tasks than planned.
    adapts: bool,
}

/// The engine's defaults: small hash-join inputs are collected and
/// broadcast.
fn defaults() -> Setup {
    Setup {
        name: "defaults",
        options: PoolOptions::default(),
        scales: |config| config,
        adapts: false,
    }
}

/// Every hash join that can be partitioned is, with three partitions per
/// task, seven-row shuffle batches and DataFusion Distributed's partial
/// reduce.
fn partitioned() -> Setup {
    Setup {
        name: "partitioned",
        options: PoolOptions {
            partition_joins: true,
            target_partitions: 3,
            shuffle_batch_size: 7,
            partial_reduce: true,
            ..Default::default()
        },
        scales: |config| config,
        adapts: false,
    }
}

/// Partitioned hash joins as [`partitioned`] has them, and staged execution
/// that adapts to what its stages committed: tasks coalesced up to 4 KiB of
/// input and split where one reads more than three times its stage's
/// median, join inputs swapped to build from the smaller, empty stages
/// skipped; stages that compute the same rows run once; and windows
/// without PARTITION BY in the head run over three ranges of their sort
/// key.
fn adaptive() -> Setup {
    Setup {
        name: "adaptive",
        options: PoolOptions {
            partition_joins: true,
            target_partitions: 3,
            shuffle_batch_size: 7,
            ..Default::default()
        },
        scales: |config| {
            let mut config = adaptive_config(config, 4096);
            config.reuse_exchanges = true;
            config.range_window_tasks = 3;
            config
        },
        adapts: true,
    }
}

/// Run `check`, one of the pool tests' assertions about a query, keeping
/// its panic message with `context` among `failures`.
pub(crate) fn holds(failures: &mut Vec<String>, context: &str, check: impl FnOnce()) {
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
/// two, configured as `setup` says, in every mode against the oracle.
async fn check(profile: Profile, setup: Setup) {
    let partitioned = setup.options.partition_joins;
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
        scales: Some((setup.scales)(scales_config(intermediate.path()))),
        tables: tables.uris(),
        ..setup.options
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
                "{} seed {:#x} ({}) case {number} ({}), {mode:?} on {}: {sql}",
                profile.name,
                profile.seed,
                setup.name,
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
            let rows = values::rows(&batches);
            let compared = if query.ordered() {
                values::same_ordered_rows(&rows, &expected)
            } else {
                values::same_rows(&rows, &expected)
            };
            if let Err(difference) = compared {
                failures.push(format!("{context}: {difference}"));
            }
            if mode == ExecutionMode::Single {
                holds(&mut failures, &context, || assert_ran_locally(&info));
            } else if info.execution.distribution.as_ref().unwrap().distributed {
                if mode == ExecutionMode::Streaming {
                    holds(&mut failures, &context, || assert_ran_distributed(&info));
                } else if setup.adapts {
                    // Stages run as their decisions say, not as planned.
                    holds(&mut failures, &context, || {
                        checked_decisions(&context, &info);
                        assert!(info.stats.execution_tasks > 0, "{:?}", info.stats);
                        assert_eq!(info.stats.task_retries, 0, "{:?}", info.stats);
                    });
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn generated_queries_match_the_oracle_with_adaptive_stages_over_a_hot_key() {
    check(data::hot_wide(), adaptive()).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn generated_queries_match_the_oracle_with_adaptive_stages_over_many_small_fragments() {
    check(data::null_heavy(), adaptive()).await;
}
