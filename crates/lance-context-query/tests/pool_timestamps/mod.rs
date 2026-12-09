//! Timestamps from string columns: the `to_timestamp` functions read a
//! column's strings in the owner's session time zone, in every task on
//! every member, and return timestamps in that zone, as each string's
//! literal form does.

use super::*;
use arrow_array::RecordBatch;
use datafusion::arrow::datatypes::{DataType, TimeUnit};

/// node-0's session time zone is eight hours east of UTC; node-1 has the
/// engine's default, UTC.
const ZONES: [&str; 2] = ["+08:00", "+00:00"];

/// The functions, the unit of their timestamps, and the formats, if any,
/// that follow the string.
const FUNCTIONS: [(&str, TimeUnit, &str); 5] = [
    ("to_timestamp", TimeUnit::Nanosecond, ""),
    (
        "to_timestamp",
        TimeUnit::Nanosecond,
        ", '%Y-%m-%dT%H:%M:%S'",
    ),
    ("to_timestamp_seconds", TimeUnit::Second, ""),
    ("to_timestamp_millis", TimeUnit::Millisecond, ""),
    ("to_timestamp_micros", TimeUnit::Microsecond, ""),
];

/// Per group `h` of rows (`id % 10`), the lowest and highest timestamp
/// `function` returns for the rows' strings: hour `10 + h` of a day,
/// without an offset. The strings are made from each row, so the tasks
/// that scan the rows parse them.
fn column_sql(function: &str, formats: &str) -> String {
    format!(
        "SELECT h, min(v) AS low, max(v) AS high FROM (\
         SELECT id % 10 AS h, {function}(concat('2024-03-10T', CAST(10 + id % 10 AS VARCHAR), \
         ':00:00'){formats}) AS v FROM t) GROUP BY h ORDER BY h"
    )
}

/// Per group `h`, what `function` returns for the group's string as a
/// literal.
fn literal_sql(function: &str, formats: &str) -> String {
    let groups: Vec<String> = (0..10)
        .map(|h| {
            format!(
                "SELECT {h} AS h, {function}('2024-03-10T{}:00:00'{formats}) AS v",
                10 + h
            )
        })
        .collect();
    format!("{} ORDER BY h", groups.join(" UNION ALL "))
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

/// Each member owns queries in its own session time zone, node-0's eight
/// hours east of UTC and node-1's the default, UTC; the other member runs
/// part of the distributed ones. In single, streaming and staged execution,
/// the `to_timestamp` functions of a column of strings, with or without
/// formats, return per row the timestamp, in the owner's zone, that the
/// row's string returns as a literal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn timestamps_from_string_columns_carry_the_owners_time_zone() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        time_zones: vec![ZONES[0]],
        scales: Some(scales_config(intermediate.path())),
        ..Default::default()
    })
    .await;
    for (owner, zone) in pool.nodes.iter().zip(ZONES) {
        for (function, unit, formats) in FUNCTIONS {
            let promised = DataType::Timestamp(unit, Some(zone.into()));
            let context = format!("{} ({zone}): {function}(…{formats})", owner.id);
            let (_, literals) = run(
                owner,
                &literal_sql(function, formats),
                ExecutionMode::Single,
            )
            .await
            .unwrap_or_else(|error| panic!("{context}: {error:?}"));
            assert_eq!(
                literals[0].schema().field(1).data_type(),
                &promised,
                "{context}"
            );
            let expected = common::rendered_rows(&literals);
            assert_eq!(expected.len(), 10, "{context}");
            for mode in [
                ExecutionMode::Single,
                ExecutionMode::Streaming,
                ExecutionMode::Scales,
            ] {
                let context = format!("{context} {mode:?}");
                let (info, rows) = run(owner, &column_sql(function, formats), mode)
                    .await
                    .unwrap_or_else(|error| panic!("{context}: {error:?}"));
                assert_ran_as(&info, mode, &context);
                for column in [1, 2] {
                    assert_eq!(
                        rows[0].schema().field(column).data_type(),
                        &promised,
                        "{context}"
                    );
                    let projected: Vec<RecordBatch> = rows
                        .iter()
                        .map(|batch| batch.project(&[0, column]).unwrap())
                        .collect();
                    assert_eq!(common::rendered_rows(&projected), expected, "{context}");
                }
            }
        }
    }
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}
