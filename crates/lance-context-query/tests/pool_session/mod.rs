//! Session settings of distributed queries: every task, on every member,
//! evaluates a query in its owner's session time zone, whatever the time
//! zone of the member that runs the task, and with the constants the owner
//! fixed when it planned the query (`now()`, `current_date`). Distributed
//! rows equal single execution's.

use super::*;
use arrow_array::{Array, Date32Array, Int64Array, RecordBatch, TimestampNanosecondArray};
use datafusion::arrow::datatypes::{DataType, TimeUnit};

/// The members' session time zones: node-0 is eight hours east of UTC,
/// node-1 is at UTC.
const ZONES: [&str; 2] = ["+08:00", "+00:00"];
const DAY_NANOS: i64 = 86_400_000_000_000;

/// Per row, the seconds of a wall-clock time without an offset (which
/// `to_unixtime` reads in the session time zone of the task that evaluates
/// it) minus the seconds of the same wall-clock time at UTC. The strings
/// are made from each row, so the tasks that scan the rows parse them.
const SHIFTED: &str = "SELECT k, count(*) AS n, min(shift) AS low, max(shift) AS high FROM (\
    SELECT k, \
    to_unixtime(concat('2024-03-10T', CAST(10 + id % 10 AS VARCHAR), ':00:00')) \
    - to_unixtime(concat('2024-03-10T', CAST(10 + id % 10 AS VARCHAR), ':00:00Z')) \
    AS shift FROM t) GROUP BY k ORDER BY k";

/// The query's constants, aggregated over the rows of every task.
const CONSTANTS: &str = "SELECT k, count(*) AS n, min(now()) AS first, max(now()) AS last, \
    min(current_date) AS today FROM t GROUP BY k ORDER BY k";

/// The time zone's offset from UTC, in seconds.
fn offset_seconds(zone: &str) -> i64 {
    match zone {
        "+08:00" => 8 * 3600,
        "+00:00" => 0,
        other => panic!("no offset for {other}"),
    }
}

fn now_nanos() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as i64
}

/// The values of column `name` of `batches`, which has no NULLs.
fn column<A: Array + Clone + 'static>(batches: &[RecordBatch], name: &str) -> Vec<A> {
    batches
        .iter()
        .map(|batch| {
            let column = batch.column_by_name(name).unwrap();
            assert_eq!(column.null_count(), 0, "{name}");
            column.as_any().downcast_ref::<A>().unwrap().clone()
        })
        .collect()
}

fn int64s(batches: &[RecordBatch], name: &str) -> Vec<i64> {
    column::<Int64Array>(batches, name)
        .iter()
        .flat_map(|array| array.values().to_vec())
        .collect()
}

fn instants(batches: &[RecordBatch], name: &str) -> Vec<i64> {
    column::<TimestampNanosecondArray>(batches, name)
        .iter()
        .flat_map(|array| array.values().to_vec())
        .collect()
}

fn dates(batches: &[RecordBatch], name: &str) -> Vec<i32> {
    column::<Date32Array>(batches, name)
        .iter()
        .flat_map(|array| array.values().to_vec())
        .collect()
}

/// The groups and their row counts, as rendered rows.
fn groups(batches: &[RecordBatch]) -> Vec<String> {
    let projected: Vec<RecordBatch> = batches
        .iter()
        .map(|batch| batch.project(&[0, 1]).unwrap())
        .collect();
    common::rendered_rows(&projected)
}

/// `info` ran in `mode`: on its owner alone, or with tasks on both members.
fn assert_ran_as(info: &QueryInfo, mode: ExecutionMode, context: &str) {
    match mode {
        ExecutionMode::Single => {
            assert_eq!(info.execution.mode, Backend::Single, "{context}");
            assert_ran_locally(info);
        }
        ExecutionMode::Streaming => {
            assert_eq!(info.execution.mode, Backend::Streaming, "{context}");
            let distribution = info.execution.distribution.as_ref().unwrap();
            assert!(distribution.distributed, "{context}: {distribution:?}");
            assert_ran_distributed(info);
        }
        _ => {
            assert_eq!(info.execution.mode, Backend::Scales, "{context}");
            assert_ran_staged(info);
        }
    }
}

/// Each member owns queries in its own session time zone; the other member
/// runs part of them. Wall-clock strings each task parses are read in the
/// owner's zone, not in the zone of the member that runs the task, and
/// `now()` and `current_date` are one instant and one date for the whole
/// query, in the owner's zone. Every distributed answer equals the owner's
/// single-node answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn distributed_tasks_use_the_owners_session_time_zone_and_query_constants() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        time_zones: ZONES.to_vec(),
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    // The reference session (UTC) shifts nothing: a shift below comes from
    // the session time zone.
    let shifts = int64s(&reference(SHIFTED).await, "low");
    assert!(shifts.iter().all(|shift| *shift == 0), "{shifts:?}");

    for (owner, zone) in pool.nodes.iter().zip(ZONES) {
        let expected_shift = -offset_seconds(zone);
        let (_, single) = run(owner, SHIFTED, ExecutionMode::Single).await.unwrap();
        let (_, single_constants) = run(owner, CONSTANTS, ExecutionMode::Single).await.unwrap();
        for mode in [
            ExecutionMode::Single,
            ExecutionMode::Streaming,
            ExecutionMode::Scales,
        ] {
            let context = format!("{} ({zone}) {mode:?}", owner.id);
            let (info, rows) = run(owner, SHIFTED, mode)
                .await
                .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            assert_ran_as(&info, mode, &context);
            for name in ["low", "high"] {
                let shifts = int64s(&rows, name);
                assert!(!shifts.is_empty(), "{context}");
                assert!(
                    shifts.iter().all(|shift| *shift == expected_shift),
                    "{context}: {name} {shifts:?}"
                );
            }
            assert_eq!(
                common::rendered_rows(&rows),
                common::rendered_rows(&single),
                "{context}"
            );

            let before = now_nanos();
            let (info, rows) = run(owner, CONSTANTS, mode)
                .await
                .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            let after = now_nanos();
            assert_ran_as(&info, mode, &context);
            assert_eq!(
                rows[0]
                    .schema()
                    .field_with_name("first")
                    .unwrap()
                    .data_type(),
                &DataType::Timestamp(TimeUnit::Nanosecond, Some(zone.into())),
                "{context}"
            );
            // One instant for every row of every task: the owner's start of
            // the query.
            let first = instants(&rows, "first");
            let instant = first[0];
            assert!(
                first
                    .iter()
                    .chain(&instants(&rows, "last"))
                    .all(|value| *value == instant),
                "{context}: {first:?}"
            );
            assert!(
                (before..=after).contains(&instant),
                "{context}: {instant} not in {before}..={after}"
            );
            // The date of that instant in the owner's zone.
            let day = (instant + offset_seconds(zone) * 1_000_000_000).div_euclid(DAY_NANOS) as i32;
            let days = dates(&rows, "today");
            assert!(
                days.iter().all(|value| *value == day),
                "{context}: {days:?}"
            );
            assert_eq!(groups(&rows), groups(&single_constants), "{context}");
        }
    }
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}
