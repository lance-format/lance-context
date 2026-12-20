//! Distributed candidates' memory comes from the stages their plans would
//! run in. Routing predicts the stages DataFusion Distributed then plans
//! (the same numbers and task counts), streaming holds every stage's
//! exchange buffers at once on the members that run them, each member is
//! bounded by seven eighths of the smaller of its memory pool and the
//! query's limit, and the single-node estimate keeps its own memory.

use super::*;

use lance_context_query::cost::{Boundary, StageMemory};
use lance_context_query::service::Candidate;

/// Queries whose distributed plans take different shapes: a shuffle into a
/// final aggregation, a collected (broadcast) build side, an ordered merge
/// at the head, a union of two scans, a join of two scans of `t`, and a
/// union of aggregations of two tasks and of one (`dim` has one fragment),
/// whose one-task input runs in one of the union's tasks without its
/// shuffle.
const SHAPES: [&str; 6] = [
    "SELECT k, count(*), sum(v), min(s), max(d) FROM t GROUP BY k",
    "SELECT t.id, dim.label FROM t JOIN dim ON t.k = dim.k WHERE dim.weight > 11",
    "SELECT k, sum(v) FROM t GROUP BY k ORDER BY k",
    "SELECT k FROM t WHERE v > 10 UNION ALL SELECT k FROM t WHERE v <= 10",
    "SELECT a.k, count(*) FROM t a JOIN t b ON a.k = b.k GROUP BY a.k",
    "SELECT k, count(*) FROM t GROUP BY k UNION ALL SELECT k, count(*) FROM dim GROUP BY k",
];

fn candidate(info: &QueryInfo, mode: Backend) -> &Candidate {
    info.execution
        .candidates
        .iter()
        .find(|candidate| candidate.mode == mode)
        .unwrap_or_else(|| panic!("no {mode} candidate: {:?}", info.execution))
}

/// What `mode`'s candidate predicted its plan holds.
fn held(info: &QueryInfo, mode: Backend) -> &StageMemory {
    candidate(info, mode)
        .memory
        .as_ref()
        .unwrap_or_else(|| panic!("{mode} predicted no stages: {:?}", info.execution))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn routing_predicts_the_stages_streaming_plans() {
    for partition_joins in [false, true] {
        let pool = Pool::start(PoolOptions {
            partition_joins,
            ..Default::default()
        })
        .await;
        let owner = &pool.nodes[0];
        for sql in SHAPES {
            let context = format!("{sql} (partitioned joins: {partition_joins})");
            let expected = common::row_multiset(&reference(sql).await);
            let (info, rows) = run(owner, sql, ExecutionMode::Streaming)
                .await
                .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            assert_eq!(common::row_multiset(&rows), expected, "{context}");
            let distribution = info.execution.distribution.as_ref().unwrap();
            assert!(distribution.distributed, "{context}: {distribution:?}");
            let planned: Vec<(usize, usize)> = distribution
                .stages
                .iter()
                .map(|stage| (stage.stage, stage.tasks))
                .collect();
            let predicted: Vec<(usize, usize)> = held(&info, Backend::Streaming)
                .stages
                .iter()
                .map(|stage| (stage.stage, stage.tasks))
                .collect();
            assert_eq!(predicted, planned, "{context}: {:?}", info.execution);
            if partition_joins && sql.contains("JOIN dim") {
                assert!(
                    held(&info, Backend::Streaming)
                        .stages
                        .iter()
                        .all(|stage| stage.boundary != Boundary::Broadcast),
                    "{context}: {:?}",
                    info.execution
                );
            }
            // The single-node estimate is the reference: no stages, and the
            // routing estimate's own memory.
            let single = candidate(&info, Backend::Single);
            assert!(single.memory.is_none(), "{context}");
            let estimate = info.execution.estimate.as_ref().unwrap();
            assert_eq!(
                Some(single.required_bytes),
                estimate.memory.map(|memory| memory.required_bytes),
                "{context}"
            );
        }
        // EXPLAIN ANALYZE runs the stages of the statement it analyzes,
        // with the analysis in their head.
        let sql = format!("EXPLAIN ANALYZE {}", SHAPES[0]);
        let (info, _) = run(owner, &sql, ExecutionMode::Streaming)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        let distribution = info.execution.distribution.as_ref().unwrap();
        assert!(distribution.distributed, "{sql}: {distribution:?}");
        let planned: Vec<(usize, usize)> = distribution
            .stages
            .iter()
            .map(|stage| (stage.stage, stage.tasks))
            .collect();
        let predicted: Vec<(usize, usize)> = held(&info, Backend::Streaming)
            .stages
            .iter()
            .map(|stage| (stage.stage, stage.tasks))
            .collect();
        assert_eq!(predicted, planned, "{sql}: {:?}", info.execution);
        pool.wait_until_idle().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn members_hold_their_exchange_buffers_within_the_query_limit() {
    const LIMIT: usize = 256 << 20;
    // Each connection buffers a sixteenth of the query's limit.
    const BUFFER: f64 = (LIMIT / 16) as f64;
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        query_memory_limits: vec![Some(LIMIT), Some(LIMIT)],
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let owner = &pool.nodes[0];
    let sql = SHAPES[0];
    let (info, batches) = run(owner, &format!("EXPLAIN {sql}"), ExecutionMode::Streaming)
        .await
        .unwrap();
    // The engine's pool is unbounded: the query's limit sets every budget.
    let budget = (LIMIT - LIMIT / 8) as f64;
    for mode in [Backend::Single, Backend::Streaming, Backend::Scales] {
        assert_eq!(
            candidate(&info, mode).budget_bytes,
            Some(budget),
            "{mode}: {:?}",
            info.execution
        );
    }

    // Stage 1 shuffles into stage 2, which the head coalesces; each stage
    // runs a task on each member. Streaming holds both exchanges at once:
    // the owner reads both stages' two tasks, the other member stage 1's.
    let streaming = held(&info, Backend::Streaming);
    let shape: Vec<(usize, Boundary, usize)> = streaming
        .stages
        .iter()
        .map(|stage| (stage.stage, stage.boundary, stage.tasks))
        .collect();
    assert_eq!(
        shape,
        vec![(1, Boundary::Shuffle, 2), (2, Boundary::Coalesce, 2)],
        "{streaming:?}"
    );
    assert_eq!(streaming.tasks_at_once, 0);
    let state = 1024.0 * 1024.0;
    let owner_held = streaming.owner.required_bytes;
    let member_held = streaming.member.required_bytes;
    assert!(
        (4.0 * BUFFER..4.0 * BUFFER + state).contains(&owner_held),
        "{streaming:?}"
    );
    assert!(
        (2.0 * BUFFER..2.0 * BUFFER + state).contains(&member_held),
        "{streaming:?}"
    );
    assert_eq!(
        candidate(&info, Backend::Streaming).required_bytes,
        owner_held
    );

    // Staged execution holds the tasks a member runs at once, each with its
    // upload buffer, and the owner also the head.
    let staged = held(&info, Backend::Scales);
    assert!(staged.tasks_at_once >= 1, "{staged:?}");
    let upload =
        lance_context_query::scales::ShuffleConfig::default().attempt_buffer_bytes() as f64;
    assert!(staged.member.required_bytes >= upload, "{staged:?}");

    // EXPLAIN shows what each distributed candidate holds.
    let rows = explain_rows(&batches);
    let routing = plan_of(&rows, "routing").unwrap();
    for expected in [
        "streaming state: the owner holds ",
        "with every stage running at once, against a 224.0 MiB budget; one task of stage 1 \
         (shuffle, 2 tasks) ",
        ", stage 2 (coalesce, 2 tasks) ",
        "scales state: the owner holds ",
        "scales storage: about ",
        " written, at most ",
        " by one task (stage ",
        " task output limits; 3 attempts per task",
    ] {
        assert!(routing.contains(expected), "{expected:?} in {routing}");
    }
    assert!(!routing.contains("single state:"), "{routing}");
    assert!(!routing.contains("streaming storage:"), "{routing}");
}
