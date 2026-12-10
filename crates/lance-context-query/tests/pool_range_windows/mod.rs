//! Range windows: a window without PARTITION BY that a staged query computes
//! in its head runs over ranges of its sort key, one task per range, and
//! returns the reference's rows in every mode, with adaptive execution (the
//! window stage partly coalesced too) and the stage cache, under small
//! query memory limits (in the form planning chose for the owner's memory,
//! which runs wherever the planned window or one range runs), and through
//! faults.

use super::common::Compare::{Approximate, Multiset, Ordered};
use super::*;
use lance_context_query::scales::ObjectCompression;
use lance_context_query::service::{KeptRangeWindowStats, RangeStageStats};

/// Ranges of the tests' windows: more than their sorted stages' tasks.
const RANGES: usize = 3;

/// Windows that run over ranges: ranks over ties, NULLs first and last,
/// ascending and descending, over strings and several keys; running
/// aggregates in `ROWS` (over a unique order), `RANGE` and `GROUPS` frames;
/// filters that leave most ranges with few rows or none, or no rows at all;
/// a sort and skipped rows after the window; and a window over grouped rows.
const ROUTED: &[(common::Compare, &str)] = &[
    (
        Multiset,
        "SELECT id, rank() OVER (ORDER BY k NULLS FIRST), dense_rank() OVER (ORDER BY k NULLS FIRST) FROM t",
    ),
    (
        Multiset,
        "SELECT id, rank() OVER (ORDER BY k DESC NULLS LAST), dense_rank() OVER (ORDER BY k DESC) FROM t",
    ),
    (
        Multiset,
        "SELECT id, rank() OVER (ORDER BY s DESC NULLS FIRST), dense_rank() OVER (ORDER BY s DESC NULLS FIRST, \"order\") FROM t",
    ),
    (
        Multiset,
        "SELECT id, row_number() OVER (ORDER BY k NULLS FIRST, s DESC NULLS LAST, id) FROM t",
    ),
    (
        Multiset,
        "SELECT id, count(v) OVER (ORDER BY k, id ROWS UNBOUNDED PRECEDING), sum(id) OVER (ORDER BY k, id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) FROM t",
    ),
    (
        Multiset,
        "SELECT id, count(*) OVER (ORDER BY k RANGE UNBOUNDED PRECEDING), sum(k) OVER (ORDER BY k), min(v) OVER (ORDER BY k), max(s) OVER (ORDER BY k) FROM t",
    ),
    (
        Multiset,
        "SELECT id, count(s) OVER (ORDER BY d DESC GROUPS UNBOUNDED PRECEDING), min(id) OVER (ORDER BY d DESC GROUPS UNBOUNDED PRECEDING), max(v) OVER (ORDER BY d DESC GROUPS UNBOUNDED PRECEDING) FROM t",
    ),
    // Every key equal (and not a constant the optimizer removes): one range
    // holds every row.
    (
        Multiset,
        "SELECT id, rank() OVER (ORDER BY id >= 0), count(*) OVER (ORDER BY id >= 0) FROM t",
    ),
    (
        Multiset,
        "SELECT id, rank() OVER (ORDER BY k), sum(id) OVER (ORDER BY k) FROM t WHERE k > 45",
    ),
    (
        Multiset,
        "SELECT id, row_number() OVER (ORDER BY v NULLS FIRST, id) FROM t WHERE k IS NULL",
    ),
    (
        Multiset,
        "SELECT id, rank() OVER (ORDER BY k), max(id) OVER (ORDER BY k) FROM t WHERE id < 0",
    ),
    (
        Ordered,
        "SELECT id, row_number() OVER (ORDER BY k NULLS FIRST, id) FROM t OFFSET 1000",
    ),
    (
        Ordered,
        "SELECT id, rank() OVER (ORDER BY k) AS r FROM t ORDER BY r, id OFFSET 1000",
    ),
    (
        Multiset,
        "SELECT k, n, rank() OVER (ORDER BY n DESC) FROM (SELECT k, count(*) AS n FROM t GROUP BY k)",
    ),
];

/// Windows that keep their plan: limits, PARTITION BY, functions and frames
/// that ranges cannot fix up, and FILTER (which tasks would not receive).
const KEPT: &[(common::Compare, &str)] = &[
    (
        Ordered,
        "SELECT id, row_number() OVER (ORDER BY v DESC NULLS LAST, id) AS r FROM t ORDER BY r LIMIT 10",
    ),
    (
        Multiset,
        "SELECT count(*), max(r) FROM (SELECT rank() OVER (ORDER BY k) AS r FROM t LIMIT 5)",
    ),
    (
        Multiset,
        "SELECT id, rank() OVER (PARTITION BY \"order\" ORDER BY k) FROM t",
    ),
    (
        Multiset,
        "SELECT id, ntile(4) OVER (ORDER BY id), percent_rank() OVER (ORDER BY id) FROM t",
    ),
    (
        Multiset,
        "SELECT id, lag(v) OVER (ORDER BY id), first_value(s) OVER (ORDER BY id) FROM t",
    ),
    (
        Approximate,
        "SELECT id, sum(v) OVER (ORDER BY id), avg(id) OVER (ORDER BY id) FROM t",
    ),
    (
        Multiset,
        "SELECT id, sum(id) OVER (ORDER BY id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) FROM t",
    ),
    (
        Multiset,
        "SELECT id, count(*) FILTER (WHERE v > 100) OVER (ORDER BY k NULLS FIRST, id) FROM t",
    ),
];

/// Staged execution whose head windows run over [`RANGES`] ranges.
fn range_config(dir: &std::path::Path) -> ScalesConfig {
    ScalesConfig {
        range_window_tasks: RANGES,
        ..scales_config(dir)
    }
}

/// The distributed plan EXPLAIN shows for `sql` on `node`, without its
/// first line (the staged execution settings).
async fn explained(node: &Node, sql: &str) -> String {
    explained_parts(node, sql).await.1
}

/// The first line of the distributed plan EXPLAIN shows for `sql` on `node`
/// (the staged execution settings, and the decisions made planning it), and
/// the rest of it.
async fn explained_parts(node: &Node, sql: &str) -> (String, String) {
    let (_, batches) = run(node, &format!("EXPLAIN {sql}"), ExecutionMode::Scales)
        .await
        .unwrap();
    let rows = explain_rows(&batches);
    let plan = plan_of(&rows, "distributed_plan").unwrap();
    let (line, rest) = plan.split_once('\n').unwrap_or((plan, ""));
    (line.to_string(), rest.to_string())
}

/// The range decision of a staged query that routed its window over
/// [`RANGES`] ranges (see [`checked_ranges`]).
fn checked_range(context: &str, info: &QueryInfo) -> RangeStageStats {
    checked_ranges(context, info, RANGES)
}

/// The range decision of a staged query that routed its window over
/// `ranges` ranges, checked against the stages it committed: the routing
/// stage ran as planned, and the window stage as one task per range unless
/// adaptive execution coalesced it, both over the same rows.
fn checked_ranges(context: &str, info: &QueryInfo, ranges: usize) -> RangeStageStats {
    let stats = &info.stats;
    let [decision] = stats.range_stages.as_slice() else {
        panic!("{context}: one window should route its rows: {stats:?}");
    };
    assert_eq!(decision.ranges, ranges, "{context}: {decision:?}");
    assert!(decision.split_points < ranges, "{context}: {decision:?}");
    if decision.failed {
        assert_eq!(decision.split_points, 0, "{context}: {decision:?}");
        assert_eq!(decision.sampled_rows, 0, "{context}: {decision:?}");
    }
    let stage = |num: usize| stats.stages.iter().find(|stage| stage.stage == num);
    let route = stage(decision.stage).unwrap_or_else(|| panic!("{context}: {stats:?}"));
    let windows = stage(decision.stage + 1).unwrap_or_else(|| panic!("{context}: {stats:?}"));
    // Over no rows, adaptive execution runs neither stage.
    assert!(
        route.planned_tasks.is_none() || route.tasks == 0,
        "{context}: {route:?}"
    );
    assert_eq!(
        windows.planned_tasks.unwrap_or(windows.tasks),
        ranges,
        "{context}: {windows:?}"
    );
    // The routed rows are the windows' rows.
    assert_eq!(
        route.output_rows, windows.output_rows,
        "{context}: {stats:?}"
    );
    if decision.failed && windows.planned_tasks.is_none() {
        assert_eq!(windows.max_task_rows, windows.output_rows, "{context}");
    }
    decision.clone()
}

/// Windows over ranges return the reference's rows in every mode; staged,
/// they run as a routing stage and a stage of one task per range (shown by
/// EXPLAIN, `stats.range_stages` and EXPLAIN ANALYZE). Other windows keep
/// the plan they have with range windows off, and their rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn range_windows_match_the_reference_in_every_mode() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(range_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    let plain_intermediate = tempfile::tempdir().unwrap();
    let plain = Pool::start(PoolOptions {
        scales: Some(scales_config(plain_intermediate.path())),
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    let mut split = 0;
    for (routed, (compare, sql)) in ROUTED
        .iter()
        .map(|query| (true, query))
        .chain(KEPT.iter().map(|query| (false, query)))
    {
        let expected = reference(sql).await;
        for mode in [
            ExecutionMode::Single,
            ExecutionMode::Streaming,
            ExecutionMode::Scales,
        ] {
            let context = format!("{mode:?}: {sql}");
            let (info, rows) = run(receiver, sql, mode)
                .await
                .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            common::assert_same_rows(*compare, &rows, &expected, &context);
            if mode != ExecutionMode::Scales {
                assert!(info.stats.range_stages.is_empty(), "{context}");
                continue;
            }
            assert_ran_staged(&info);
            assert_eq!(info.stats.task_retries, 0, "{context}: {:?}", info.stats);
            if routed {
                let decision = checked_range(&context, &info);
                assert!(!decision.failed, "{context}: {decision:?}");
                split += usize::from(decision.split_points > 0);
            } else {
                assert!(info.stats.range_stages.is_empty(), "{context}");
            }
        }
        let plan = explained(receiver, sql).await;
        if routed {
            assert!(plan.contains("RangeRouteExec: keys=["), "{sql}\n{plan}");
            assert!(
                plan.contains(&format!("RangeConcatExec: ranges={RANGES}, fixups=[")),
                "{sql}\n{plan}"
            );
        } else {
            assert_eq!(plan, explained(&plain.nodes[1], sql).await, "{sql}");
        }
    }
    // Most windows' keys split into ranges.
    assert!(split * 2 > ROUTED.len(), "{split}");

    // EXPLAIN ANALYZE reports the decision.
    let sql = ROUTED[0].1;
    let (info, batches) = run(
        receiver,
        &format!("EXPLAIN ANALYZE {sql}"),
        ExecutionMode::Scales,
    )
    .await
    .unwrap();
    let decision = checked_range("EXPLAIN ANALYZE", &info);
    let analyzed = explain_rows(&batches)
        .into_iter()
        .map(|(_, plan)| plan)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        analyzed.contains(&format!(
            "range stage {}=[ranges={RANGES}, split_points={}, sampled_rows={}]",
            decision.stage, decision.split_points, decision.sampled_rows
        )),
        "{analyzed}"
    );
    wait_until_removed(intermediate.path()).await;
    wait_until_removed(plain_intermediate.path()).await;
    pool.wait_until_idle().await;
    plain.wait_until_idle().await;
}

/// With every adaptive rule and the stage cache, windows over ranges keep
/// their rows: the routing stage keeps its tasks (it reads its input task
/// by task), the window stage runs as one task over every range, stages
/// over no rows run no tasks, and the sorted stage below is served by the
/// cache when the query runs again, while the new stages never are.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn range_windows_keep_their_rows_with_adaptive_execution_and_the_stage_cache() {
    let intermediate = tempfile::tempdir().unwrap();
    let mut config = adaptive_config(range_config(intermediate.path()), u64::MAX);
    config.stage_cache = lance_context_query::scales::StageCacheConfig {
        max_bytes: 64 << 20,
        max_entry_bytes: 16 << 20,
        ttl: Duration::from_secs(3600),
    };
    let pool = Pool::start(PoolOptions {
        scales: Some(config),
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    let mut hits = 0;
    for (compare, sql) in ROUTED {
        let expected = reference(sql).await;
        for run_number in 0..2 {
            let context = format!("adaptive and cached, run {run_number}: {sql}");
            let (info, rows) = run(receiver, sql, ExecutionMode::Scales)
                .await
                .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            common::assert_same_rows(*compare, &rows, &expected, &context);
            let stats = &info.stats;
            // The second run samples the cached outputs of the sorted stage.
            let decision = checked_range(&context, &info);
            assert!(!decision.failed, "{context}: {decision:?}");
            let decided = |stage: usize| {
                stats
                    .adaptive
                    .iter()
                    .find(|decision| decision.stage == stage)
                    .map(|decision| decision.decision)
            };
            let empty = stats
                .stages
                .iter()
                .find(|stage| stage.stage == decision.stage - 1)
                .is_some_and(|stage| stage.output_rows == 0);
            if empty {
                assert_eq!(decided(decision.stage), Some("empty_inputs"), "{context}");
                assert_eq!(decided(decision.stage + 1), Some("empty_inputs"));
            } else {
                assert_eq!(
                    decided(decision.stage),
                    Some("task_dependent"),
                    "{context}: {stats:?}"
                );
                assert_eq!(decided(decision.stage + 1), Some("coalesced"), "{context}");
            }
            for cached in &stats.cached_stages {
                assert!(cached.stage < decision.stage, "{context}: {cached:?}");
                hits += usize::from(cached.outcome == "hit");
            }
        }
    }
    assert!(hits >= ROUTED.len(), "{hits}");
    // The cache keeps the sorted stages' outputs until it is cleared.
    super::stage_cache::clear(&pool, "node-1").await;
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// When choosing split points fails, every row goes to the first range: the
/// windows keep their rows, and the failure is reported.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failed_range_decisions_route_every_row_to_the_first_range() {
    let intermediate = tempfile::tempdir().unwrap();
    let faults = Arc::new(SeededFaults::new(
        7,
        FaultRates {
            adapt: 1.0,
            ..FaultRates::default()
        },
        1,
    ));
    let pool = Pool::start(PoolOptions {
        scales: Some(ScalesConfig {
            range_window_tasks: RANGES,
            ..faulty_scales_config(intermediate.path(), &faults)
        }),
        ..Default::default()
    })
    .await;
    let receiver = &pool.nodes[1];
    for (compare, sql) in ROUTED {
        let context = format!("failed decisions: {sql}");
        let (info, rows) = run(receiver, sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        common::assert_same_rows(*compare, &rows, &reference(sql).await, &context);
        assert_ran_staged(&info);
        let decision = checked_range(&context, &info);
        assert!(decision.failed, "{context}: {decision:?}");
    }
    assert_eq!(faults.injected().adapt, ROUTED.len() as u64);
    let (_, batches) = run(
        receiver,
        &format!("EXPLAIN ANALYZE {}", ROUTED[0].1),
        ExecutionMode::Scales,
    )
    .await
    .unwrap();
    let analyzed = explain_rows(&batches)
        .into_iter()
        .map(|(_, plan)| plan)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        analyzed.contains(&format!(
            "=[ranges={RANGES}, split_points=0, sampled_rows=0, failed]"
        )),
        "{analyzed}"
    );
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// Adaptive coalescing can run the window stage as fewer tasks than it has
/// ranges, each over consecutive ranges, and the windows keep their rows:
/// with coalescing targets from 1 KiB to 64 KiB, the window stages of six
/// ranges run as one task, as one per range, or partly coalesced, a task
/// over several of the ranges that received rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn partly_coalesced_window_stages_keep_their_rows() {
    let ranges = 2 * RANGES;
    let mut runs = Vec::new();
    for target in [1 << 10, 1 << 12, 1 << 14, 1 << 16] {
        let intermediate = tempfile::tempdir().unwrap();
        let mut config = adaptive_config(scales_config(intermediate.path()), target);
        config.range_window_tasks = ranges;
        let pool = Pool::start(PoolOptions {
            scales: Some(config),
            ..Default::default()
        })
        .await;
        for (compare, sql) in ROUTED {
            let context = format!("coalesced to {target} bytes: {sql}");
            let (info, rows) = run(&pool.nodes[1], sql, ExecutionMode::Scales)
                .await
                .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            common::assert_same_rows(*compare, &rows, &reference(sql).await, &context);
            let decision = checked_ranges(&context, &info, ranges);
            assert!(!decision.failed, "{context}: {decision:?}");
            let windows = info
                .stats
                .stages
                .iter()
                .find(|stage| stage.stage == decision.stage + 1)
                .unwrap_or_else(|| panic!("{context}: {:?}", info.stats));
            runs.push((target, decision.split_points, windows.tasks));
        }
        wait_until_removed(intermediate.path()).await;
        pool.wait_until_idle().await;
    }
    println!("(target, split points, window tasks): {runs:?}");
    // Some window stages ran as more than one task, but fewer than the
    // ranges that received rows.
    assert!(
        runs.iter()
            .any(|(_, split_points, tasks)| 1 < *tasks && *tasks <= *split_points),
        "(target, split points, window tasks): {runs:?}"
    );
}

/// Only as many ranges receive rows as the owner can start in half its
/// query memory limit: under a small limit, a window over wide rows routes
/// them to fewer ranges than an owner without a limit does, and keeps its
/// rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn only_ranges_whose_first_batches_fit_the_owner_receive_rows() {
    let ranges = 16;
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        // Tasks that need more than node-1's limit run again on node-0.
        query_memory_limits: vec![None, Some(2 << 20)],
        scales: Some(ScalesConfig {
            range_window_tasks: ranges,
            ..scales_config(intermediate.path())
        }),
        ..Default::default()
    })
    .await;
    // Every sorted row is a few hundred bytes wide, and its key unique.
    let sql = "SELECT id, w, row_number() OVER (ORDER BY k NULLS FIRST, id) \
               FROM (SELECT id, k, repeat(coalesce(s, 'x'), 100) AS w FROM t)";
    let expected = reference(sql).await;
    let mut split_points = Vec::new();
    for owner in &pool.nodes {
        let context = format!("owned by {}: {sql}", owner.id);
        let (info, rows) = run(owner, sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        common::assert_same_rows(Multiset, &rows, &expected, &context);
        let decision = checked_ranges(&context, &info, ranges);
        assert!(!decision.failed, "{context}: {decision:?}");
        split_points.push(decision.split_points);
    }
    println!("split points with no limit and under it: {split_points:?}");
    // Without a limit every range receives rows; under it, four: starting a
    // fifth (holding its first batch twice, besides reading two at once)
    // would not fit in half the limit. The split points are the cap's
    // arithmetic over a sample of fixed positions, so a cap that charged the
    // owner less would let more ranges receive rows.
    assert_eq!(split_points, [ranges - 1, 3]);
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// The window that EXPLAIN's first line shows kept as planned for the
/// owner's memory, if any, as its stats report it.
fn kept_window(line: &str) -> Option<KeptRangeWindowStats> {
    let (_, kept) = line.split_once("kept window over stage ")?;
    let (stage, kept) = kept.split_once("=[one_range_exceeds_memory, ")?;
    let (fields, _) = kept.split_once(']')?;
    let value = |name: &str| -> usize {
        fields
            .split(", ")
            .find_map(|field| field.strip_prefix(name)?.strip_prefix('='))
            .unwrap_or_else(|| panic!("no {name}: {line}"))
            .parse()
            .unwrap()
    };
    Some(KeptRangeWindowStats {
        stage: stage.parse().unwrap(),
        ranges: value("ranges"),
        one_range_bytes: value("one_range_bytes"),
        planned_head_bytes: value("planned_head_bytes"),
        memory_share_bytes: value("memory_share_bytes"),
    })
}

/// How a window ran under a limit: as planned, with range windows off or
/// kept as planned with them on, or over ranges with these split points
/// (none when the decision failed); with the owner's peak memory, or the
/// error.
#[derive(Debug)]
enum Ran {
    Planned {
        peak: u64,
    },
    Kept {
        peak: u64,
    },
    Routed {
        split_points: usize,
        failed: bool,
        peak: u64,
    },
    Failed(String),
}

impl Ran {
    /// The form it ran in and the owner's peak memory, or the error.
    fn summary(&self) -> String {
        match self {
            Ran::Planned { peak } => format!("as planned, peak {peak} B"),
            Ran::Kept { peak } => format!("kept as planned, peak {peak} B"),
            Ran::Routed {
                split_points,
                failed,
                peak,
            } => format!(
                "over {} ranges{}, peak {peak} B",
                split_points + 1,
                if *failed { " (decision failed)" } else { "" }
            ),
            Ran::Failed(error) => format!("failed: {error}"),
        }
    }
}

/// Narrow keys under many window columns: 18 window columns over a key of
/// one integer make the window stage's frames many times as wide as the
/// routed rows. With range windows on, planning keeps such a window as
/// planned when the owner could not start one range in half its limit and
/// the planned window needs less to start (EXPLAIN and
/// `stats.kept_range_windows` say why); otherwise the decision lets as many
/// ranges receive rows as the owner can start, down to one. The form it
/// chooses runs wherever the planned window (range windows off) or one
/// routed range runs:
///
/// - With lz4 and the sorted stage's 4 partitions (2 tasks of 2), one range
///   fails under 448 KiB and less, where the planned window runs: the
///   window stays as planned up to 640 KiB, and runs over more ranges as
///   the limit grows from 768 KiB.
/// - With lz4 and 16 partitions (target_partitions 8), the planned window
///   starts 16 first reads at once, each reserving lz4's 64 KiB workspace,
///   and fails under 512 KiB, where one range runs: the window runs over
///   ranges.
/// - With zstd, every first read reserves zstd's 16 MiB workspace, and the
///   planned window starts four at once: it fails under 24 MiB, where one
///   range runs, and the window runs over ranges.
///
/// Over 16 partitions and with zstd, under the smallest limits, the
/// decision's sample (up to eight reads at once, each reserving the codec's
/// workspace) may not fit either: the decision then fails and routes every
/// row to the first range, which is one range too.
///
/// Over 4 partitions the planned window's first reads always overlap: it
/// peaks on the owner at about 325 KB with lz4 (322,838 to 325,526 B
/// measured: it fails under 304 KiB and runs under 320 KiB by under 5 KB,
/// so the smallest limit here is 384 KiB) and at 67.2 MB with zstd. Over
/// 16, how many overlap depends on timing (it failed under 640 KiB once in
/// four runs, and peaked between 0.55 and 1 MB). So the planned window's
/// outcome is asserted only from limits where all its first reads fit with
/// room, and reported under the others. One routed range peaks at
/// 472,184 B with lz4 and 17,171,000 B with zstd.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn range_windows_run_wherever_the_planned_window_or_one_range_runs() {
    let ranges = 16;
    let mut columns = vec![
        "row_number() OVER (ORDER BY id)".to_string(),
        "rank() OVER (ORDER BY id)".to_string(),
        "dense_rank() OVER (ORDER BY id)".to_string(),
    ];
    for units in ["ROWS", "RANGE", "GROUPS"] {
        for function in ["count(*)", "count(id)", "sum(id)", "min(id)", "max(id)"] {
            columns.push(format!(
                "{function} OVER (ORDER BY id {units} UNBOUNDED PRECEDING)"
            ));
        }
    }
    let sql = format!("SELECT id, {} FROM t", columns.join(", "));
    let expected = reference(&sql).await;
    // The compression of staged outputs, target_partitions, the limits, and
    // the smallest of them from which the planned window must run.
    let cases: [(ObjectCompression, usize, &[usize], Option<usize>); 3] = [
        (
            ObjectCompression::Lz4,
            2,
            &[
                384 << 10,
                448 << 10,
                512 << 10,
                640 << 10,
                768 << 10,
                1 << 20,
                3 << 19,
                2 << 20,
                3 << 20,
                4 << 20,
                6 << 20,
            ],
            Some(384 << 10),
        ),
        (
            ObjectCompression::Lz4,
            8,
            &[512 << 10, 640 << 10, 768 << 10, 3 << 19],
            Some(3 << 19),
        ),
        (
            ObjectCompression::Zstd,
            2,
            &[24 << 20, 96 << 20],
            Some(96 << 20),
        ),
    ];
    // Per case and limit: how the planned window ran, then the window with
    // range windows on.
    let mut outcomes = Vec::new();
    for (compression, target_partitions, limits, _) in cases {
        for &limit in limits {
            let mut planned_stages = String::new();
            let mut ran = Vec::new();
            for range_window_tasks in [0, ranges] {
                let intermediate = tempfile::tempdir().unwrap();
                let pool = Pool::start(PoolOptions {
                    target_partitions,
                    query_memory_limits: vec![None, Some(limit)],
                    scales: Some(ScalesConfig {
                        range_window_tasks,
                        compression,
                        ..scales_config(intermediate.path())
                    }),
                    ..Default::default()
                })
                .await;
                let owner = &pool.nodes[1];
                let context = format!(
                    "{compression:?}, target_partitions {target_partitions}, \
                     {range_window_tasks} ranges under {limit} bytes"
                );
                let (line, stages) = explained_parts(owner, &sql).await;
                let kept = kept_window(&line);
                if range_window_tasks == 0 {
                    assert!(kept.is_none(), "{context}: {line}");
                    planned_stages = stages;
                } else if let Some(kept) = &kept {
                    // The owner could not start one range in half its
                    // limit, and the planned window needs less: EXPLAIN
                    // says so, and shows the planned window's stages.
                    assert_eq!(kept.ranges, ranges, "{context}: {line}");
                    assert_eq!(kept.memory_share_bytes, limit / 2, "{context}: {line}");
                    assert!(
                        kept.memory_share_bytes < kept.one_range_bytes
                            && kept.planned_head_bytes < kept.one_range_bytes,
                        "{context}: {line}"
                    );
                    assert_eq!(stages, planned_stages, "{context}");
                }
                let outcome = match run(owner, &sql, ExecutionMode::Scales).await {
                    Err(error) => Ran::Failed(format!("{error:?}")),
                    Ok((info, rows)) => {
                        common::assert_same_rows(Multiset, &rows, &expected, &context);
                        let stats = &info.stats;
                        let peak = stats.peak_memory_bytes;
                        assert!(peak <= limit as u64, "{context}: {peak}");
                        // The stats report the window kept as EXPLAIN does.
                        assert_eq!(
                            stats.kept_range_windows,
                            kept.iter().cloned().collect::<Vec<_>>(),
                            "{context}"
                        );
                        if range_window_tasks == 0 || kept.is_some() {
                            assert!(stats.range_stages.is_empty(), "{context}: {stats:?}");
                            if kept.is_some() {
                                Ran::Kept { peak }
                            } else {
                                Ran::Planned { peak }
                            }
                        } else {
                            let decision = checked_ranges(&context, &info, ranges);
                            Ran::Routed {
                                split_points: decision.split_points,
                                failed: decision.failed,
                                peak,
                            }
                        }
                    }
                };
                ran.push(outcome);
                wait_until_removed(intermediate.path()).await;
                pool.wait_until_idle().await;
            }
            let [planned, chosen] = <[Ran; 2]>::try_from(ran).unwrap();
            println!(
                "{compression:?}, target_partitions {target_partitions}, {limit} bytes: \
                 range windows off: {}; on: {}",
                planned.summary(),
                chosen.summary()
            );
            outcomes.push((compression, target_partitions, limit, planned, chosen));
        }
    }
    // With range windows on, the window runs under every limit: each is
    // one where the planned window or one routed range runs.
    let failed: Vec<_> = outcomes
        .iter()
        .filter(|outcome| matches!(outcome.4, Ran::Failed(_)))
        .collect();
    assert!(failed.is_empty(), "{sql}: {failed:#?}");
    for (compression, target_partitions, _, planned_runs_from) in cases {
        let case: Vec<_> = outcomes
            .iter()
            .filter(|outcome| (outcome.0, outcome.1) == (compression, target_partitions))
            .collect();
        let context = format!("{compression:?}, target_partitions {target_partitions}");
        // The planned window runs where all its first reads fit with room.
        let failed: Vec<_> = case
            .iter()
            .filter(|outcome| {
                planned_runs_from.is_some_and(|from| outcome.2 >= from)
                    && matches!(outcome.3, Ran::Failed(_))
            })
            .collect();
        assert!(failed.is_empty(), "{context}: {failed:#?}");
        // As planned under the smallest limits only, and over more ranges
        // under larger ones.
        let as_planned = case
            .iter()
            .take_while(|outcome| matches!(outcome.4, Ran::Kept { .. }))
            .count();
        let split_points: Vec<usize> = case[as_planned..]
            .iter()
            .map(|outcome| match outcome.4 {
                Ran::Routed { split_points, .. } => split_points,
                _ => panic!("{context}: {case:#?}"),
            })
            .collect();
        assert!(
            split_points.windows(2).all(|pair| pair[0] <= pair[1]),
            "{context}: {case:#?}"
        );
        if compression == ObjectCompression::Lz4 && target_partitions == 2 {
            // One range fails under the smallest limits, where the planned
            // window runs; one range only under the smallest of the others
            // (reading two first batches at once would not fit in half of
            // it), some but not all in between, and every range under the
            // largest. Every decision samples the routed rows.
            assert!(as_planned > 0, "{context}: {case:#?}");
            assert!(
                !case
                    .iter()
                    .any(|outcome| matches!(outcome.4, Ran::Routed { failed: true, .. })),
                "{context}: {case:#?}"
            );
            assert_eq!(split_points.first(), Some(&0), "{context}: {case:#?}");
            assert!(
                split_points
                    .iter()
                    .any(|&points| 0 < points && points < ranges - 1),
                "{context}: {case:#?}"
            );
            assert_eq!(
                split_points.last(),
                Some(&(ranges - 1)),
                "{context}: {case:#?}"
            );
        } else {
            // The planned window needs more to start than one range: never
            // kept, and one range under the smallest limit.
            assert_eq!(as_planned, 0, "{context}: {case:#?}");
            assert_eq!(split_points.first(), Some(&0), "{context}: {case:#?}");
        }
    }
}

/// Loses the committed outputs of every task of the stages numbered from
/// its first, once per stage and query.
#[derive(Debug)]
struct LoseStagesFrom(usize);

impl FaultInjector for LoseStagesFrom {
    fn lost_after_commit(&self, manifest: &StageManifest) -> Vec<String> {
        if manifest.generation > 0 || manifest.stage < self.0 {
            return Vec::new();
        }
        manifest
            .tasks
            .iter()
            .filter_map(|task| task.partitions.first())
            .map(|object| object.path.clone())
            .collect()
    }
}

/// Lost outputs of the routing and window stages are recomputed: the
/// routing stage with the split points it chose, and every window task that
/// read the lost generation again, since routing is not reproducible.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lost_outputs_of_range_stages_are_recomputed() {
    let intermediate = tempfile::tempdir().unwrap();
    // The sorted stage is stage 1: the new stages follow it.
    let faults = Arc::new(LoseStagesFrom(2));
    let mut config = range_config(intermediate.path());
    config.faults = Some(Arc::clone(&faults) as Arc<dyn FaultInjector>);
    let pool = Pool::start(PoolOptions {
        scales: Some(config),
        ..Default::default()
    })
    .await;
    for (compare, sql) in &ROUTED[..3] {
        let context = format!("lost range outputs: {sql}");
        let (info, rows) = run(&pool.nodes[0], sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        common::assert_same_rows(*compare, &rows, &reference(sql).await, &context);
        let decision = checked_range(&context, &info);
        assert_eq!(decision.stage, 2, "{context}");
        assert!(!decision.failed, "{context}: {decision:?}");
        // Every routing and window task ran again.
        let stats = &info.stats;
        assert!(
            stats.recomputed_tasks >= stats.stages[1].tasks as u64 + RANGES as u64,
            "{context}: {stats:?}"
        );
    }
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

/// Windows over ranges survive faults at every point, failed decisions
/// included: results stay the reference's, and each injected decision
/// failure is a reported one.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn range_windows_survive_faults_at_every_point() {
    let intermediate = tempfile::tempdir().unwrap();
    let faults = Arc::new(SeededFaults::new(
        19,
        FaultRates {
            before_task: 0.15,
            while_writing: 0.15,
            after_write: 0.15,
            before_read: 0.15,
            lose: 0.25,
            duplicate: 0.15,
            adapt: 0.3,
            ..FaultRates::default()
        },
        1,
    ));
    let pool = Pool::start(PoolOptions {
        scales: Some(ScalesConfig {
            range_window_tasks: RANGES,
            ..faulty_scales_config(intermediate.path(), &faults)
        }),
        ..Default::default()
    })
    .await;
    let (mut recovered, mut failed) = (0, 0);
    for (compare, sql) in ROUTED.iter().chain(ROUTED) {
        let context = format!("range faults: {sql}");
        let (info, rows) = run(&pool.nodes[1], sql, ExecutionMode::Scales)
            .await
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
        common::assert_same_rows(*compare, &rows, &reference(sql).await, &context);
        failed += u64::from(checked_range(&context, &info).failed);
        if info.stats.task_retries + info.stats.recomputed_tasks > 0 {
            recovered += 1;
        }
    }
    let injected = faults.injected();
    println!(
        "injected faults: {injected:?}; {recovered} queries recovered, {failed} decisions failed"
    );
    assert!(
        injected.before_task > 0
            && injected.while_writing > 0
            && injected.after_write > 0
            && injected.before_read > 0
            && injected.lost > 0
            && injected.duplicates > 0
            && injected.adapt > 0,
        "{injected:?}"
    );
    // Decisions also fail when none of the sampled inputs can be read (all
    // were lost); lost ones are otherwise left out of the sample.
    assert!(failed >= injected.adapt, "{failed} {injected:?}");
    assert!(
        recovered * 2 >= ROUTED.len(),
        "only {recovered} queries recovered"
    );
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}
