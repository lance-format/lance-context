//! Shared fixtures: a Lance dataset with uneven fragments, deletions, NULLs,
//! duplicate keys and a scalar index that covers only some fragments.
#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{
    ArrayRef, Date32Array, Float64Array, Int32Array, Int64Array, RecordBatch, RecordBatchIterator,
    StringArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};
use datafusion::datasource::MemTable;
use datafusion::prelude::SessionContext;
use lance::dataset::{Dataset, WriteMode, WriteParams};
use lance::index::DatasetIndexExt;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_index::IndexType;

pub fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("k", DataType::Int32, true),
        Field::new("v", DataType::Float64, true),
        Field::new("s", DataType::Utf8, true),
        Field::new("d", DataType::Date32, false),
        Field::new("Mixed Case", DataType::Utf8, false),
        Field::new("order", DataType::Int32, false),
    ]))
}

/// Deterministic rows `[start, start + count)`.
pub fn rows(start: i64, count: usize) -> RecordBatch {
    let ids: Vec<i64> = (start..start + count as i64).collect();
    let column = |values: ArrayRef| values;
    RecordBatch::try_new(
        schema(),
        vec![
            column(Arc::new(Int64Array::from(ids.clone()))),
            column(Arc::new(Int32Array::from(
                ids.iter()
                    .map(|id| (id % 13 != 0).then_some((id % 50) as i32))
                    .collect::<Vec<_>>(),
            ))),
            column(Arc::new(Float64Array::from(
                ids.iter()
                    .map(|id| (id % 17 != 0).then_some(*id as f64 * 0.5))
                    .collect::<Vec<_>>(),
            ))),
            column(Arc::new(StringArray::from(
                ids.iter()
                    .map(|id| (id % 19 != 0).then(|| format!("s{}", id % 23)))
                    .collect::<Vec<_>>(),
            ))),
            column(Arc::new(Date32Array::from(
                ids.iter()
                    .map(|id| 18_000 + (id % 365) as i32)
                    .collect::<Vec<_>>(),
            ))),
            column(Arc::new(StringArray::from(
                ids.iter()
                    .map(|id| format!("m{}", id % 3))
                    .collect::<Vec<_>>(),
            ))),
            column(Arc::new(Int32Array::from(
                ids.iter().map(|id| (id % 5) as i32).collect::<Vec<_>>(),
            ))),
        ],
    )
    .unwrap()
}

async fn write(
    uri: &str,
    batch: RecordBatch,
    mode: WriteMode,
    max_rows_per_file: usize,
) -> Dataset {
    let schema = batch.schema();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let params = WriteParams {
        mode,
        max_rows_per_file,
        max_rows_per_group: 32,
        ..Default::default()
    };
    Dataset::write(reader, uri, Some(params)).await.unwrap()
}

/// Ids live in the final fixture version. The `id % 7` deletion runs before
/// ids `APPENDED_AFTER_INDEX..` exist, so it only removes earlier ids.
pub fn live(id: i64) -> bool {
    !(id < APPENDED_AFTER_INDEX && id % 7 == 0) && id % 11 != 0
}

/// First id appended after the scalar index was built.
pub const APPENDED_AFTER_INDEX: i64 = 1013;

pub const TOTAL_IDS: i64 = 1500;

/// Rows in the final fixture version.
pub fn live_count() -> usize {
    (0..TOTAL_IDS).filter(|id| live(*id)).count()
}

/// Build the fixture at `uri` and return the final dataset version.
///
/// Layout: 11 fragments of up to 97 rows plus a 13-row fragment (indexed by a
/// BTree on `k`), then three unindexed fragments appended after indexing.
/// Deletions hit both indexed and unindexed fragments.
pub async fn build(uri: &str) -> Dataset {
    write(uri, rows(0, 1000), WriteMode::Create, 97).await;
    let mut dataset = write(uri, rows(1000, 13), WriteMode::Append, 97).await;
    dataset.delete("id % 7 = 0").await.unwrap();
    dataset
        .create_index_builder(&["k"], IndexType::BTree, &ScalarIndexParams::default())
        .name("k_idx".to_string())
        .await
        .unwrap();
    let mut dataset = write(
        uri,
        rows(
            APPENDED_AFTER_INDEX,
            (TOTAL_IDS - APPENDED_AFTER_INDEX) as usize,
        ),
        WriteMode::Append,
        200,
    )
    .await;
    dataset.delete("id % 11 = 0").await.unwrap();
    dataset
}

/// Queries over `t` whose results are compared as multisets.
pub const UNORDERED: &[&str] = &[
    "SELECT * FROM t",
    "SELECT id, k FROM t WHERE k = 7",
    "SELECT id FROM t WHERE k != 7",
    "SELECT id FROM t WHERE k < 10",
    "SELECT id FROM t WHERE k IN (1, 2, 49)",
    "SELECT id FROM t WHERE k NOT IN (1, 2, 49)",
    "SELECT id FROM t WHERE k IS NULL",
    "SELECT id FROM t WHERE k IS NOT NULL AND v > 100",
    "SELECT id FROM t WHERE k BETWEEN 10 AND 20 OR s = 's3'",
    "SELECT id FROM t WHERE NOT (k = 3)",
    "SELECT id, s FROM t WHERE s LIKE 's1%'",
    "SELECT id FROM t WHERE d >= DATE '2019-06-01'",
    "SELECT \"Mixed Case\", count(*) FROM t GROUP BY \"Mixed Case\"",
    "SELECT \"order\", sum(v) FROM t WHERE \"order\" > 2 GROUP BY \"order\"",
    "SELECT count(*) FROM t",
    "SELECT count(*) FROM t WHERE k = 3",
    "SELECT count(*), sum(v) FROM t WHERE id < 0",
    "SELECT * FROM t WHERE id < 0",
    "SELECT k, count(*), sum(v), min(s), max(d) FROM t GROUP BY k",
    "SELECT DISTINCT k FROM t",
    "SELECT a.id, b.id FROM t a JOIN t b ON a.k = b.k AND a.id < b.id WHERE a.id < 100",
    "SELECT a.id FROM t a LEFT JOIN t b ON a.k = b.k + 100 WHERE b.id IS NULL",
    // The join projects no columns, and its stage returns none.
    "SELECT count(*) FROM (SELECT a.id FROM t a JOIN t b ON a.k = b.k LIMIT 10)",
    "SELECT id FROM t WHERE k IN (SELECT k FROM t WHERE id = 33)",
    "SELECT id FROM t WHERE NOT EXISTS (SELECT 1 FROM t b WHERE b.k = t.k AND b.id < t.id)",
    "SELECT id, row_number() OVER (PARTITION BY k ORDER BY id) FROM t",
    "SELECT id FROM t WHERE k = (SELECT max(k) FROM t)",
    "WITH x AS (SELECT k, count(*) AS n FROM t GROUP BY k) SELECT k FROM x WHERE n > 25",
    "SELECT k FROM t WHERE id < 50 UNION SELECT k FROM t WHERE id > 1400",
    "SELECT k FROM t WHERE id < 200 EXCEPT SELECT k FROM t WHERE id > 1000",
];

/// Queries over `t` whose results are compared in order.
pub const ORDERED: &[&str] = &[
    "SELECT id, v FROM t ORDER BY v DESC NULLS LAST, id LIMIT 7",
    "SELECT id FROM t WHERE k = 5 ORDER BY id",
    "SELECT k, count(*) AS n FROM t GROUP BY k ORDER BY n DESC, k NULLS FIRST",
    "SELECT id FROM t ORDER BY id LIMIT 5 OFFSET 30",
];

/// Queries joining `t` with `dim`, compared as multisets.
pub const JOINS: &[&str] = &[
    "SELECT t.id, dim.label FROM t JOIN dim ON t.k = dim.k WHERE t.id < 300",
    "SELECT dim.label, count(t.id) FROM dim LEFT JOIN t ON t.k = dim.k GROUP BY dim.label",
    "SELECT dim.k FROM dim WHERE NOT EXISTS (SELECT 1 FROM t WHERE t.k = dim.k)",
    "SELECT t.k, sum(t.v * dim.weight) FROM t JOIN dim USING (k) GROUP BY t.k HAVING count(*) > 20",
    "SELECT d.label, x.n FROM dim d JOIN (SELECT k, count(*) AS n FROM t GROUP BY k) x ON d.k = x.k",
    "SELECT k FROM t INTERSECT SELECT k FROM dim WHERE weight > 1.0",
    "SELECT id FROM t FULL OUTER JOIN dim ON t.k = dim.k AND t.id < 5 WHERE dim.k IS NULL AND t.id < 40",
];

/// How a query's rows are compared with the reference's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compare {
    /// As multisets of rendered rows.
    Multiset,
    /// Row by row, in order.
    Ordered,
    /// As multisets, with floating-point cells equal within a relative
    /// 1e-9: their last digits depend on the order rows were added in.
    Approximate,
}

/// Queries over `t` and `dim` whose results depend on how rows cross stage
/// boundaries: aggregates whose partial states differ from their results,
/// joins, DISTINCT and set operations, windows, global order, LIMIT and
/// OFFSET, over NULLs, duplicate and skewed keys, and empty inputs or
/// partitions. Each query is compared as its `Compare` says.
pub const CROSS_STAGE: &[(Compare, &str)] = &[
    // Aggregates.
    (
        Compare::Multiset,
        "SELECT k, avg(v), count(v), count(*) FROM t GROUP BY k",
    ),
    (
        Compare::Multiset,
        "SELECT k, sum(CAST(v AS DECIMAL(12, 2))), avg(CAST(v AS DECIMAL(12, 2))) FROM t GROUP BY k",
    ),
    (
        Compare::Multiset,
        "SELECT k, count(DISTINCT s), count(DISTINCT \"order\") FROM t GROUP BY k",
    ),
    (
        Compare::Multiset,
        "SELECT count(DISTINCT k), count(DISTINCT s), count(*) FROM t",
    ),
    (
        Compare::Multiset,
        "SELECT \"Mixed Case\", median(v), min(s), max(s), bool_or(k IS NULL) FROM t GROUP BY \"Mixed Case\"",
    ),
    (
        Compare::Multiset,
        "SELECT k, array_agg(id ORDER BY id), string_agg(s, ',' ORDER BY id DESC) FROM t WHERE id < 400 GROUP BY k",
    ),
    (
        Compare::Multiset,
        "SELECT \"order\", count(*) FILTER (WHERE v > 300), sum(v) FILTER (WHERE k IS NULL) FROM t GROUP BY \"order\"",
    ),
    (
        Compare::Multiset,
        "SELECT k % 3, \"order\", count(*), sum(v) FROM t GROUP BY CUBE (k % 3, \"order\")",
    ),
    (
        Compare::Multiset,
        "SELECT k FROM t GROUP BY k HAVING sum(v) > 9000 AND count(DISTINCT s) > 10",
    ),
    (
        Compare::Multiset,
        "SELECT id FROM t WHERE v > (SELECT avg(v) FROM t b WHERE b.k = t.k)",
    ),
    // Skew: one group holds nine rows in ten.
    (
        Compare::Multiset,
        "SELECT CASE WHEN id % 10 = 0 THEN id ELSE -1 END AS g, count(*), sum(v) FROM t GROUP BY 1",
    ),
    // Empty inputs, and inputs empty in all but a few partitions.
    (
        Compare::Multiset,
        "SELECT k, count(*) FROM t WHERE id < 0 GROUP BY k",
    ),
    (
        Compare::Multiset,
        "SELECT min(id), max(id), count(*), sum(v) FROM t WHERE id >= 1480",
    ),
    (
        Compare::Multiset,
        "SELECT k, count(*), max(v) FROM t WHERE id >= 1450 GROUP BY k",
    ),
    // DISTINCT and set operations.
    (Compare::Multiset, "SELECT DISTINCT s FROM t"),
    (
        Compare::Multiset,
        "SELECT DISTINCT k, \"order\" FROM t WHERE id < 700",
    ),
    (
        Compare::Multiset,
        "SELECT count(*) FROM (SELECT DISTINCT k, s FROM t)",
    ),
    (
        Compare::Multiset,
        "SELECT k, count(*) FROM (SELECT k FROM t WHERE id < 500 UNION ALL SELECT k FROM dim) GROUP BY k",
    ),
    (
        Compare::Multiset,
        "SELECT k FROM t WHERE id < 300 INTERSECT ALL SELECT k FROM t WHERE id > 1200",
    ),
    (
        Compare::Multiset,
        "SELECT k FROM t EXCEPT ALL SELECT k FROM dim",
    ),
    // Joins: duplicate, skewed and NULL keys; outer, semi and anti joins.
    (
        Compare::Multiset,
        "SELECT a.id, b.id FROM t a JOIN t b ON a.k = b.k WHERE a.id < 150 AND b.id < 150",
    ),
    (
        Compare::Multiset,
        "SELECT count(*), sum(a.v) FROM t a JOIN t b ON a.\"order\" = b.\"order\" WHERE a.id < 300",
    ),
    (
        Compare::Multiset,
        "SELECT count(*) FROM t a JOIN t b ON a.k IS NOT DISTINCT FROM b.k WHERE a.id < 100",
    ),
    (
        Compare::Multiset,
        "SELECT t.id, dim.k, dim.label FROM dim RIGHT JOIN t ON t.k = dim.k AND dim.weight > 5 WHERE t.id < 200",
    ),
    (
        Compare::Multiset,
        "SELECT a.k, b.k FROM (SELECT DISTINCT k FROM t WHERE id < 500) a FULL JOIN (SELECT k FROM dim WHERE k % 2 = 0) b ON a.k = b.k",
    ),
    (
        Compare::Multiset,
        "SELECT t.id, d2.label FROM t LEFT JOIN dim d1 ON t.k = d1.k LEFT JOIN dim d2 ON d1.k + 1 = d2.k WHERE t.id < 400",
    ),
    (
        Compare::Multiset,
        "SELECT t.id, dim.label FROM t JOIN dim ON t.k = dim.k AND t.v < dim.weight * 40",
    ),
    // `NOT IN` over a subquery with a NULL is never true.
    (
        Compare::Multiset,
        "SELECT id FROM t WHERE k NOT IN (SELECT k FROM t WHERE id BETWEEN 10 AND 20)",
    ),
    (
        Compare::Multiset,
        "SELECT id FROM t WHERE k NOT IN (SELECT k FROM t WHERE id BETWEEN 1 AND 6)",
    ),
    (
        Compare::Multiset,
        "SELECT dim.k, dim.label FROM dim WHERE dim.k IN (SELECT k FROM t WHERE v > 700)",
    ),
    (
        Compare::Multiset,
        "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM dim WHERE dim.k = t.k AND dim.weight IS NULL)",
    ),
    (
        Compare::Multiset,
        "SELECT id FROM t WHERE k IN (SELECT k FROM dim WHERE weight > 10) OR v < 20",
    ),
    (
        Compare::Multiset,
        "SELECT t.id, dim.k FROM t CROSS JOIN dim WHERE t.id < 30 AND dim.k < 3",
    ),
    (
        Compare::Multiset,
        "SELECT t.id, x.name FROM t JOIN (VALUES (1, 'one'), (2, 'two'), (NULL, 'none')) AS x(k, name) ON t.k = x.k",
    ),
    (
        Compare::Multiset,
        "SELECT t.id FROM t JOIN dim ON t.k = dim.k WHERE dim.k > 100",
    ),
    (
        Compare::Multiset,
        "SELECT t.id, x.k FROM t LEFT JOIN (SELECT k FROM dim WHERE k > 100) x ON t.k = x.k WHERE t.id < 50",
    ),
    // Windows: global and partitioned, ranks with ties, frames, offsets.
    (
        Compare::Multiset,
        "SELECT id, rank() OVER (ORDER BY k NULLS FIRST), dense_rank() OVER (ORDER BY k NULLS FIRST) FROM t",
    ),
    (
        Compare::Multiset,
        "SELECT id, sum(v) OVER (PARTITION BY k ORDER BY id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) FROM t",
    ),
    (
        Compare::Multiset,
        "SELECT id, lag(v) OVER (PARTITION BY \"order\" ORDER BY id), lead(s, 2) OVER (PARTITION BY \"order\" ORDER BY id) FROM t",
    ),
    (
        Compare::Multiset,
        "SELECT id, count(*) OVER (), sum(v) OVER (PARTITION BY \"Mixed Case\") FROM t",
    ),
    (
        Compare::Multiset,
        "SELECT id, row_number() OVER (PARTITION BY k ORDER BY id), sum(v) OVER (PARTITION BY \"order\" ORDER BY id) FROM t",
    ),
    (
        Compare::Multiset,
        "SELECT k, n, rank() OVER (ORDER BY n DESC, k) FROM (SELECT k, count(*) AS n FROM t GROUP BY k)",
    ),
    (
        Compare::Multiset,
        "SELECT id, ntile(4) OVER (ORDER BY id), first_value(id) OVER (PARTITION BY k ORDER BY v DESC NULLS LAST, id), last_value(id) OVER (PARTITION BY k ORDER BY id RANGE BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) FROM t",
    ),
    (
        Compare::Multiset,
        "SELECT id, k FROM (SELECT id, k, row_number() OVER (PARTITION BY k ORDER BY v DESC NULLS LAST, id) AS r FROM t) WHERE r <= 2",
    ),
    (
        Compare::Multiset,
        "SELECT id, row_number() OVER (ORDER BY id) FROM t WHERE id < 0",
    ),
    // LIMIT and OFFSET without an order over a join or an aggregation: only
    // how many rows is fixed.
    (
        Compare::Multiset,
        "SELECT count(*) FROM (SELECT t.id FROM t JOIN dim ON t.k = dim.k LIMIT 5 OFFSET 1000)",
    ),
    (
        Compare::Multiset,
        "SELECT count(*) FROM (SELECT k, count(*) FROM t GROUP BY k OFFSET 45)",
    ),
    (
        Compare::Multiset,
        "SELECT count(*) FROM (SELECT DISTINCT s FROM t LIMIT 1000)",
    ),
    (
        Compare::Multiset,
        "SELECT sum(v) FROM (SELECT v FROM t ORDER BY id DESC LIMIT 100)",
    ),
    (
        Compare::Multiset,
        "SELECT x.id, dim.label FROM (SELECT id, k FROM t ORDER BY id LIMIT 40) x JOIN dim USING (k)",
    ),
    // Global order.
    (Compare::Ordered, "SELECT * FROM t ORDER BY id"),
    (
        Compare::Ordered,
        "SELECT id, k, s FROM t ORDER BY k NULLS FIRST, s DESC NULLS LAST, id",
    ),
    (
        Compare::Ordered,
        "SELECT id, v FROM t ORDER BY v NULLS FIRST, id OFFSET 1220",
    ),
    (
        Compare::Ordered,
        "SELECT id FROM t WHERE id >= 1480 ORDER BY id DESC",
    ),
    (
        Compare::Ordered,
        "SELECT dim.label, sum(t.v) AS total FROM t JOIN dim USING (k) GROUP BY dim.label ORDER BY total DESC, dim.label LIMIT 3",
    ),
    (
        Compare::Ordered,
        "SELECT s, count(*) FROM t GROUP BY s ORDER BY count(*) DESC, s NULLS FIRST LIMIT 5 OFFSET 2",
    ),
    (
        Compare::Ordered,
        "SELECT DISTINCT ON (k) k, id, v FROM t ORDER BY k NULLS FIRST, id DESC",
    ),
    (
        Compare::Ordered,
        "SELECT id, row_number() OVER (ORDER BY v DESC NULLS LAST, id) AS r FROM t ORDER BY r LIMIT 10",
    ),
    // Floating-point results.
    (
        Compare::Approximate,
        "SELECT k, sum(v * 0.1), avg(v * 0.3) FROM t GROUP BY k",
    ),
    (
        Compare::Approximate,
        "SELECT \"order\", stddev(v), var_pop(v), corr(v, CAST(id AS DOUBLE)) FROM t GROUP BY \"order\"",
    ),
    (
        Compare::Approximate,
        "SELECT sum(t.v * dim.weight / 3) FROM t JOIN dim USING (k)",
    ),
];

/// Queries whose window aggregates with a FILTER clause run in the tasks of
/// a distributed plan, each with the first of them as DataFusion names it:
/// windows over partitions, cumulative and sliding frames, and one below a
/// join.
pub const TASK_WINDOW_FILTERS: &[(Compare, &str, &str)] = &[
    (
        Compare::Multiset,
        "SELECT id, count(*) FILTER (WHERE v > 300) OVER (PARTITION BY k) FROM t",
        "count(Int64(1)) FILTER (WHERE t.v > Int64(300)) PARTITION BY [t.k] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
    ),
    (
        Compare::Multiset,
        "SELECT id, sum(v) FILTER (WHERE \"order\" = 1) OVER (PARTITION BY k ORDER BY id) FROM t",
        "sum(t.v) FILTER (WHERE t.order = Int64(1)) PARTITION BY [t.k] ORDER BY [t.id ASC NULLS LAST] RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
    ),
    (
        Compare::Multiset,
        "SELECT id, min(v) FILTER (WHERE s IS NOT NULL) OVER (PARTITION BY \"order\" ORDER BY id ROWS BETWEEN 3 PRECEDING AND 1 FOLLOWING), max(id) FILTER (WHERE k > 25) OVER (PARTITION BY \"order\" ORDER BY id ROWS BETWEEN 3 PRECEDING AND 1 FOLLOWING) FROM t",
        "min(t.v) FILTER (WHERE t.s IS NOT NULL) PARTITION BY [t.order] ORDER BY [t.id ASC NULLS LAST] ROWS BETWEEN 3 PRECEDING AND 1 FOLLOWING",
    ),
    (
        Compare::Approximate,
        "SELECT id, avg(v) FILTER (WHERE k IS NULL) OVER (PARTITION BY \"Mixed Case\") FROM t",
        "avg(t.v) FILTER (WHERE t.k IS NULL) PARTITION BY [t.Mixed Case] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
    ),
    (
        Compare::Multiset,
        "SELECT DISTINCT x.k, x.c, dim.label FROM (SELECT k, count(*) FILTER (WHERE v > 300) OVER (PARTITION BY k) AS c FROM t) x JOIN dim ON x.k = dim.k",
        "count(Int64(1)) FILTER (WHERE t.v > Int64(300)) PARTITION BY [t.k] ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
    ),
];

/// Queries whose window aggregates with a FILTER clause run on the owner,
/// each with the first of them as DataFusion names it: windows over all
/// rows of the table (a plan that is not distributed) and of a distributed
/// aggregation (above every stage of the plan).
pub const OWNER_WINDOW_FILTERS: &[(Compare, &str, &str)] = &[
    (
        Compare::Multiset,
        "SELECT id, count(*) FILTER (WHERE v > 300) OVER (), sum(v) FILTER (WHERE k < 10) OVER () FROM t",
        "count(Int64(1)) FILTER (WHERE t.v > Int64(300)) ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
    ),
    (
        Compare::Multiset,
        "SELECT k, n, count(*) FILTER (WHERE n > 25) OVER (), sum(n) FILTER (WHERE k < 10) OVER () FROM (SELECT k, count(*) AS n FROM t GROUP BY k)",
        "count(Int64(1)) FILTER (WHERE n > Int64(25)) ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
    ),
];

/// Assert that `actual` has the rows of `expected`, compared as `compare`
/// says, and the same column types.
pub fn assert_same_rows(
    compare: Compare,
    actual: &[RecordBatch],
    expected: &[RecordBatch],
    context: &str,
) {
    let types = |batches: &[RecordBatch]| {
        batches.first().map(|batch| {
            batch
                .schema()
                .fields()
                .iter()
                .map(|field| field.data_type().clone())
                .collect::<Vec<_>>()
        })
    };
    if let (Some(actual), Some(expected)) = (types(actual), types(expected)) {
        assert_eq!(actual, expected, "column types: {context}");
    }
    match compare {
        Compare::Multiset => {
            assert_eq!(row_multiset(actual), row_multiset(expected), "{context}")
        }
        Compare::Ordered => {
            assert_eq!(rendered_rows(actual), rendered_rows(expected), "{context}")
        }
        Compare::Approximate => {
            let (actual, expected) = (row_multiset(actual), row_multiset(expected));
            assert_eq!(actual.len(), expected.len(), "{context}");
            for (actual, expected) in actual.iter().zip(&expected) {
                assert!(
                    rows_close(actual, expected),
                    "{context}: {actual} != {expected}"
                );
            }
        }
    }
}

/// Whether two rendered rows are equal but for floating-point cells within a
/// relative 1e-9 of each other.
fn rows_close(actual: &str, expected: &str) -> bool {
    let actual: Vec<&str> = actual.split('|').collect();
    let expected: Vec<&str> = expected.split('|').collect();
    actual.len() == expected.len()
        && actual.iter().zip(&expected).all(|(actual, expected)| {
            actual == expected
                || match (actual.parse::<f64>(), expected.parse::<f64>()) {
                    (Ok(actual), Ok(expected)) => {
                        let scale = actual.abs().max(expected.abs()).max(1.0);
                        (actual - expected).abs() <= 1e-9 * scale
                    }
                    _ => false,
                }
        })
}

pub fn dim_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("label", DataType::Utf8, false),
        Field::new("weight", DataType::Float64, true),
    ]))
}

/// Keys 0..60: some match `t.k` (0..50), some do not.
pub fn dim_batch() -> RecordBatch {
    let keys: Vec<i32> = (0..60).collect();
    RecordBatch::try_new(
        dim_schema(),
        vec![
            Arc::new(Int32Array::from(keys.clone())),
            Arc::new(StringArray::from(
                keys.iter()
                    .map(|k| format!("label-{}", k % 7))
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Float64Array::from(
                keys.iter()
                    .map(|k| (k % 9 != 0).then_some(*k as f64 / 4.0))
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap()
}

/// Write the `dim` table at `uri` as a single fragment.
pub async fn build_dim(uri: &str) -> Dataset {
    write(uri, dim_batch(), WriteMode::Create, 1024).await
}

/// A NaN with its sign bit set, which DataFusion orders before every other
/// value (and a plain NaN after every other value).
pub fn negative_nan() -> f64 {
    f64::from_bits(f64::NAN.to_bits() | (1 << 63))
}

pub fn float_key_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("x", DataType::Float64, false),
    ]))
}

fn float_key_batch(values: Vec<f64>) -> RecordBatch {
    let ids: Vec<i64> = (0..values.len() as i64).collect();
    RecordBatch::try_new(
        float_key_schema(),
        vec![
            Arc::new(Int64Array::from(ids)) as ArrayRef,
            Arc::new(Float64Array::from(values)),
        ],
    )
    .unwrap()
}

/// `fk`: one row per float key DataFusion orders specially, and one that
/// `fz` lacks (ids 0 NaN, 1 -NaN, 2 -0.0, 3 0.0, 4 1.5, 5 -2.5, 6 inf,
/// 7 -inf, 8 7.25, 9 42.0).
pub fn float_keys_batch() -> RecordBatch {
    float_key_batch(vec![
        f64::NAN,
        negative_nan(),
        -0.0,
        0.0,
        1.5,
        -2.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        7.25,
        42.0,
    ])
}

/// `fz`: twelve classes of 20 rows (ids `20c..20c+20` are class `c`) in
/// fragments of 40, so that the last fragment holds only NaN and -NaN.
pub fn zoned_batch() -> RecordBatch {
    let classes = [
        1.5,
        -2.5,
        -0.0,
        0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        3.0,
        100.0,
        -100.0,
        7.25,
        f64::NAN,
        negative_nan(),
    ];
    float_key_batch((0..240).map(|id| classes[id / 20]).collect())
}

/// Write `fk` and `fz` into `dir`, with a ZoneMap index on `fz.x`: Lance
/// answers ranges over `x` from zones of whole fragments, one of which
/// holds only NaN.
pub async fn build_float_keys(dir: &std::path::Path) {
    let uri = |name: &str| {
        dir.join(format!("{name}.lance"))
            .to_str()
            .unwrap()
            .to_string()
    };
    write(&uri("fk"), float_keys_batch(), WriteMode::Create, 1024).await;
    let mut zoned = write(&uri("fz"), zoned_batch(), WriteMode::Create, 40).await;
    zoned
        .create_index_builder(
            &["x"],
            IndexType::ZoneMap,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        )
        .name("x_zones".to_string())
        .await
        .unwrap();
}

/// The fixture's live rows as an in-memory reference table.
pub fn reference_batches() -> Vec<RecordBatch> {
    let all = rows(0, TOTAL_IDS as usize);
    let ids = all.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
    let mask: arrow_array::BooleanArray = ids.iter().map(|id| Some(live(id.unwrap()))).collect();
    vec![arrow_select::filter::filter_record_batch(&all, &mask).unwrap()]
}

/// An in-memory reference: the fixture's live rows as `table`, plus `dim`,
/// `fk` and `fz`, with the engine's replacements for DataFusion functions
/// that DataFusion 54 gets wrong (`lance_context_query::functions`, which
/// its own tests check against literal results).
pub fn reference_context(table: &str) -> SessionContext {
    let ctx = SessionContext::new();
    for function in lance_context_query::functions::replacements() {
        ctx.register_udaf(function.as_ref().clone());
    }
    let table_provider = MemTable::try_new(schema(), vec![reference_batches()]).unwrap();
    ctx.register_table(table, Arc::new(table_provider)).unwrap();
    let dim = MemTable::try_new(dim_schema(), vec![vec![dim_batch()]]).unwrap();
    ctx.register_table("dim", Arc::new(dim)).unwrap();
    for (name, batch) in [("fk", float_keys_batch()), ("fz", zoned_batch())] {
        let table = MemTable::try_new(float_key_schema(), vec![vec![batch]]).unwrap();
        ctx.register_table(name, Arc::new(table)).unwrap();
    }
    ctx
}

/// Render every row as a string, then sort: an order-insensitive multiset.
pub fn row_multiset(batches: &[RecordBatch]) -> Vec<String> {
    let mut rows = rendered_rows(batches);
    rows.sort();
    rows
}

/// Render every row as a string, preserving order.
pub fn rendered_rows(batches: &[RecordBatch]) -> Vec<String> {
    let options = FormatOptions::default().with_null("NULL");
    let mut rows = Vec::new();
    for batch in batches {
        let formatters: Vec<_> = batch
            .columns()
            .iter()
            .map(|c| ArrayFormatter::try_new(c.as_ref(), &options).unwrap())
            .collect();
        for row in 0..batch.num_rows() {
            let cells: Vec<String> = formatters
                .iter()
                .map(|f| f.value(row).to_string())
                .collect();
            rows.push(cells.join("|"));
        }
    }
    rows
}

/// Storage-option-free metadata for the fixture.
pub fn no_storage_options() -> Option<HashMap<String, String>> {
    None
}
