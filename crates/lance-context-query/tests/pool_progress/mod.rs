//! Progress-safe distributed execution: joins that wait for their build
//! inputs while their probe inputs back up, and global limits that are
//! satisfied long before their inputs end. Every worker connection buffers
//! one message at a time and worker stages send batches of 16 rows, so an
//! input that is not being read stops its producers almost at once. Each
//! query must end within [`BOUND`] (a deadlock would hang it), return the
//! reference's rows, and leave nothing behind ([`settled`]).
//!
//! Other progress cases have tests of their own: whole-pipeline
//! reservations (`streaming_reserves_all_pipeline_slots_before_registering_tasks`,
//! `the_task_limit_rejects_instead_of_queueing`), waiting for worker capacity
//! (`worker_waiting_preserves_queue_timing_cancellation_deadlines_and_mixed_mode_results`),
//! stalled and slow readers (`contract_matrix::stalled_ndjson_readers_*`,
//! `network_memory::*` in the worker lifecycle tests), and cancellation
//! (`cancelled_distributed_queries_release_their_tasks`).

use super::*;
use common::Compare;
use contract_matrix::{checked_backend, settled};

/// Generous: only a hang trips it.
const BOUND: Duration = Duration::from_secs(60);

/// Partitioned joins (no build input is broadcast), one message per worker
/// connection, and small shuffled batches.
fn tight(intermediate: &std::path::Path) -> PoolOptions {
    PoolOptions {
        partition_joins: true,
        connection_buffer_bytes: Some(1),
        shuffle_batch_size: 16,
        scales: Some(scales_config(intermediate)),
        ..Default::default()
    }
}

/// Run `sql` as `mode` on node `owner` and return its final status and
/// rows; fail with the query's status and every member's work if it has
/// not ended within [`BOUND`]. The query's own deadline is later, so a hang
/// is reported as one rather than as `deadline_exceeded`.
async fn run_bounded(
    pool: &Pool,
    owner: usize,
    sql: &str,
    mode: ExecutionMode,
    context: &str,
) -> (QueryInfo, Vec<arrow_array::RecordBatch>) {
    let node = &pool.nodes[owner];
    let submitted = SubmitRequest {
        timeout: Some(BOUND * 2),
        ..request(sql, mode)
    };
    let info = node
        .service
        .submit(submitted)
        .await
        .unwrap_or_else(|error| panic!("{context}: {error:?}"));
    let collected = tokio::time::timeout(
        BOUND,
        node.service.collect(&info.query_id, 10_000_000, 1 << 30),
    )
    .await;
    match collected {
        Ok(Ok((done, batches))) => {
            assert_eq!(done.state, QueryState::Succeeded, "{context}: {done:?}");
            // The decision is fixed at submission.
            assert_eq!(done.execution, info.execution, "{context}");
            checked_backend(context, mode, &done);
            (done, batches)
        }
        Ok(Err(error)) => panic!("{context}: {error:?}"),
        Err(_) => {
            let work: Vec<_> = pool
                .nodes
                .iter()
                .map(|node| {
                    (
                        node.id.clone(),
                        node.service.running_tasks(),
                        node.service.worker_stats(),
                    )
                })
                .collect();
            panic!(
                "{context}: no result within {BOUND:?}: {:?}; members' tasks: {work:?}",
                node.service.status(&info.query_id)
            )
        }
    }
}

/// Joins whose build input ends long after their probe input starts: the
/// build side is an aggregate over a join (it emits nothing until all of its
/// input is read), a join's output, or the whole of `t` for an outer join
/// that emits its unmatched rows only at the end. Meanwhile the probe
/// side's producers fill their one-message connections and wait. The
/// sums are of integers, so each mode's rows equal the reference's exactly.
const BUILD_WAITS: &[(Compare, &str)] = &[
    (
        Compare::Ordered,
        "SELECT b.k, count(*), sum(p.id) \
         FROM (SELECT a.k FROM t a JOIN t c ON a.k = c.k GROUP BY a.k) b \
         JOIN t p ON b.k = p.k GROUP BY b.k ORDER BY b.k",
    ),
    (
        Compare::Ordered,
        "SELECT a.k, count(b.id), sum(b.id) FROM t a \
         LEFT JOIN t b ON a.k = b.k AND b.v > 300 \
         GROUP BY a.k ORDER BY a.k NULLS FIRST",
    ),
    (
        Compare::Multiset,
        "SELECT x.id, y.id FROM t x \
         JOIN (SELECT a.k, a.id FROM t a JOIN t b ON a.id = b.id WHERE b.v > 100) y \
         ON x.k = y.k WHERE x.id < 200",
    ),
    (
        Compare::Ordered,
        "SELECT count(*), count(a.id), count(b.id), sum(a.id), sum(b.id) \
         FROM t a FULL OUTER JOIN t b ON a.k = b.k AND a.id < b.id",
    ),
];

/// Joins waiting for their build inputs complete in both distributed
/// modes, on either owner, with the reference's rows, and release their
/// tasks, reservations, buffers and outputs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn joins_waiting_for_their_build_inputs_complete_under_tight_buffers() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(tight(intermediate.path())).await;
    for (index, (compare, sql)) in BUILD_WAITS.iter().enumerate() {
        let expected = reference(sql).await;
        for mode in [ExecutionMode::Streaming, ExecutionMode::Scales] {
            let owner = index % pool.nodes.len();
            let context = format!("{mode:?} on node-{owner}: {sql}");
            let started = Instant::now();
            let (info, actual) = run_bounded(&pool, owner, sql, mode, &context).await;
            eprintln!("{context}: {:?}", started.elapsed());
            match mode {
                ExecutionMode::Streaming => assert_ran_distributed(&info),
                _ => assert_ran_staged(&info),
            }
            common::assert_same_rows(*compare, &actual, &expected, &context);
            // Returned batches keep their decoded memory charged until dropped.
            drop(actual);
            settled(&pool, intermediate.path(), &[]).await;
        }
    }
}

/// Limits over inputs far larger than the limit, and how many rows each
/// returns: a three-way cross join of `t` (1.7e9 rows), a three-way join
/// on `k` (about 7e5 rows) and a join on `k` past an offset. No order is
/// asked for, so any rows of the join are a correct result.
const SATISFIED_LIMITS: &[(&str, usize)] = &[
    (
        "SELECT a.k, b.k, c.k, a.id, b.id, c.id FROM t a CROSS JOIN t b CROSS JOIN t c LIMIT 5",
        5,
    ),
    (
        "SELECT a.k, b.k, c.k, a.id, b.id, c.id FROM t a \
         JOIN t b ON a.k = b.k JOIN t c ON b.k = c.k LIMIT 7",
        7,
    ),
    (
        "SELECT a.k, b.k, a.id, b.id FROM t a JOIN t b ON a.k = b.k LIMIT 3 OFFSET 2",
        3,
    ),
];

/// The rows of `batches` as integers (`NULL` as `None`).
fn integer_rows(batches: &[arrow_array::RecordBatch]) -> Vec<Vec<Option<i64>>> {
    common::rendered_rows(batches)
        .iter()
        .map(|row| {
            row.split('|')
                .map(|cell| (cell != "NULL").then(|| cell.parse().unwrap()))
                .collect()
        })
        .collect()
}

/// A satisfied limit ends a streaming query successfully and stops the
/// tasks still producing rows that no one needs: the query returns as many
/// rows as the limit asks for, each a row of the join (the keys of an
/// equi-join match, every id is live), and the pool settles although the
/// tasks feeding the limit could have run for hours. `auto` selects
/// streaming for these queries in this pool and keeps that contract.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn satisfied_global_limits_end_streaming_queries_and_their_producers() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(tight(intermediate.path())).await;
    for (index, (sql, limit)) in SATISFIED_LIMITS.iter().enumerate() {
        let equi_join = sql.contains(" ON ");
        for mode in [ExecutionMode::Streaming, ExecutionMode::Auto] {
            let owner = (index + usize::from(mode == ExecutionMode::Auto)) % pool.nodes.len();
            let context = format!("{mode:?} on node-{owner}: {sql}");
            let started = Instant::now();
            let (info, actual) = run_bounded(&pool, owner, sql, mode, &context).await;
            eprintln!("{context}: {:?}", started.elapsed());
            assert_eq!(info.execution.mode, Backend::Streaming, "{context}");
            assert!(
                info.execution
                    .distribution
                    .as_ref()
                    .is_some_and(|distribution| distribution.distributed),
                "{context}: {:?}",
                info.execution
            );
            let rows = integer_rows(&actual);
            drop(actual);
            assert_eq!(rows.len(), *limit, "{context}: {rows:?}");
            assert_eq!(info.stats.rows, *limit as u64, "{context}");
            for row in &rows {
                let (keys, ids) = row.split_at(row.len() / 2);
                assert!(
                    ids.iter().all(|id| id.is_some_and(common::live)),
                    "{context}: {row:?}"
                );
                if equi_join {
                    assert!(
                        keys.iter().all(|key| key.is_some() && *key == keys[0]),
                        "{context}: {row:?}"
                    );
                }
            }
            settled(&pool, intermediate.path(), &[]).await;
        }
    }
}

/// Limits whose rows are fixed by an order: a limited, ordered subquery
/// feeding a join, a top-k over a join past an offset, the most frequent
/// join keys, and a limited `IN` subquery. Each mode returns the
/// reference's rows in the reference's order.
const ORDERED_LIMITS: &[&str] = &[
    "SELECT x.id, b.id FROM (SELECT id, k FROM t ORDER BY id LIMIT 10) x \
     JOIN t b ON x.k = b.k ORDER BY x.id, b.id",
    "SELECT a.id, b.id FROM t a JOIN t b ON a.k = b.k \
     ORDER BY a.id DESC, b.id LIMIT 5 OFFSET 3",
    "SELECT a.k, count(*) AS n FROM t a JOIN t b ON a.k = b.k \
     GROUP BY a.k ORDER BY n DESC, a.k LIMIT 4",
    "SELECT id FROM t WHERE k IN (SELECT k FROM t WHERE id < 100 ORDER BY id LIMIT 3) \
     ORDER BY id LIMIT 20",
];

/// Ordered limits keep their rows in every distributed mode and under
/// `auto`, under the same tight buffers.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordered_limits_keep_their_rows_in_every_mode_under_tight_buffers() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(tight(intermediate.path())).await;
    for (index, sql) in ORDERED_LIMITS.iter().enumerate() {
        let expected = reference(sql).await;
        for mode in [
            ExecutionMode::Streaming,
            ExecutionMode::Scales,
            ExecutionMode::Auto,
        ] {
            let owner = index % pool.nodes.len();
            let context = format!("{mode:?} on node-{owner}: {sql}");
            let (_, actual) = run_bounded(&pool, owner, sql, mode, &context).await;
            common::assert_same_rows(Compare::Ordered, &actual, &expected, &context);
            drop(actual);
            settled(&pool, intermediate.path(), &[]).await;
        }
    }
}
