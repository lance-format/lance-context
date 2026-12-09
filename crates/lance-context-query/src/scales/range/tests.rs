use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, Float64Array, Int32Array, RecordBatch, StringArray,
};
use datafusion::arrow::compute::{concat_batches, SortOptions};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::row::{RowConverter, SortField};
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::execution::TaskContext;
use datafusion::physical_expr::expressions::col;
use datafusion::physical_expr::PhysicalSortExpr;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{collect_partitioned, ExecutionPlan};
use datafusion::prelude::SessionConfig;
use futures::TryStreamExt;

use super::*;

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("s", DataType::Utf8, true),
        Field::new("id", DataType::Int32, false),
    ]))
}

/// Rows `id` in `[start, start + count)`: `k` repeats in 0..7 with every
/// eleventh NULL, and `s` is a short string with every thirteenth NULL.
fn rows(start: i32, count: i32) -> RecordBatch {
    let ids: Vec<i32> = (start..start + count).collect();
    let k: Int32Array = ids
        .iter()
        .map(|id| (id % 11 != 0).then_some(id % 7))
        .collect();
    let s: StringArray = ids
        .iter()
        .map(|id| (id % 13 != 0).then(|| format!("s{}", (id * 7919) % 97)))
        .collect();
    RecordBatch::try_new(
        schema(),
        vec![Arc::new(k), Arc::new(s), Arc::new(Int32Array::from(ids))],
    )
    .unwrap()
}

fn input(partitions: Vec<Vec<RecordBatch>>, schema: SchemaRef) -> Arc<dyn ExecutionPlan> {
    MemorySourceConfig::try_new_exec(&partitions, schema, None).unwrap()
}

fn key(name: &str, schema: &Schema, descending: bool, nulls_first: bool) -> PhysicalSortExpr {
    PhysicalSortExpr {
        expr: col(name, schema).unwrap(),
        options: SortOptions {
            descending,
            nulls_first,
        },
    }
}

fn context(batch_size: usize) -> Arc<TaskContext> {
    Arc::new(
        TaskContext::default()
            .with_session_config(SessionConfig::new().with_batch_size(batch_size)),
    )
}

async fn route_all(plan: Arc<dyn ExecutionPlan>, batch_size: usize) -> Vec<Vec<RecordBatch>> {
    collect_partitioned(plan, context(batch_size))
        .await
        .unwrap()
}

/// The keys of a range's rows, in the row format, sorted.
fn sorted_keys(
    keys: &[PhysicalSortExpr],
    schema: &Schema,
    batches: &[RecordBatch],
) -> Vec<Vec<u8>> {
    let converter = super::converter(keys, schema).unwrap();
    let mut keys: Vec<Vec<u8>> = batches
        .iter()
        .flat_map(|batch| {
            let rows = converter
                .convert_columns(&super::evaluate(keys, batch).unwrap())
                .unwrap();
            rows.iter()
                .map(|row| row.as_ref().to_vec())
                .collect::<Vec<_>>()
        })
        .collect();
    keys.sort();
    keys
}

/// Each range's keys sort strictly before the next range's, and the ranges
/// hold exactly the input's rows.
fn assert_ranges(
    keys: &[PhysicalSortExpr],
    schema: &Schema,
    input: &[RecordBatch],
    output: &[Vec<RecordBatch>],
) {
    let mut previous: Option<Vec<u8>> = None;
    let mut all = Vec::new();
    for (range, batches) in output.iter().enumerate() {
        let keys = sorted_keys(keys, schema, batches);
        if let (Some(previous), Some(first)) = (&previous, keys.first()) {
            assert!(previous < first, "range {range} overlaps the one before");
        }
        if let Some(last) = keys.last() {
            previous = Some(last.clone());
        }
        all.extend(batches.iter().cloned());
    }
    let ids = |batches: &[RecordBatch]| {
        let mut ids: Vec<i32> = batches
            .iter()
            .flat_map(|batch| {
                let column = batch.column_by_name("id").unwrap();
                let ids = column.as_any().downcast_ref::<Int32Array>().unwrap();
                ids.values().to_vec()
            })
            .collect();
        ids.sort_unstable();
        ids
    };
    assert_eq!(ids(&all), ids(input), "the ranges lost or duplicated rows");
}

#[tokio::test]
async fn ranges_split_sorted_keys_and_keep_ties_together() {
    let schema = schema();
    let batches = vec![rows(0, 500), rows(500, 300), rows(800, 1)];
    let partitions = vec![batches[..2].to_vec(), batches[2..].to_vec()];
    for (descending, nulls_first) in [(false, false), (false, true), (true, false), (true, true)] {
        // Two keys: k, then s in the other direction.
        let keys = vec![
            key("k", &schema, descending, nulls_first),
            key("s", &schema, !descending, !nulls_first),
        ];
        let splitters = choose_splitters(&keys, &schema, &batches, 5).unwrap();
        assert_eq!(splitters.len(), 2);
        let points = splitters[0].len();
        assert!((1..=4).contains(&points), "{points} split points");
        let plan = Arc::new(
            RangeRouteExec::try_new(
                input(partitions.clone(), Arc::clone(&schema)),
                keys.clone(),
                splitters,
                5,
            )
            .unwrap(),
        );
        // A small batch size coalesces pieces across producers.
        let output = route_all(plan, 64).await;
        assert_eq!(output.len(), 5);
        assert_ranges(&keys, &schema, &batches, &output);
        // The pieces are coalesced: only a range's last batch is short.
        for batches in &output {
            let short = batches.iter().filter(|batch| batch.num_rows() < 64).count();
            assert!(
                short <= 1,
                "{:?}",
                batches
                    .iter()
                    .map(RecordBatch::num_rows)
                    .collect::<Vec<_>>()
            );
        }
    }
}

#[tokio::test]
async fn a_key_equal_to_a_split_point_goes_to_the_lower_range() {
    let schema = schema();
    let keys = vec![key("k", &schema, false, false)];
    // k = 3 is the only split point: range 0 takes k <= 3, range 1 the rest
    // and the NULLs (last).
    let splitters: Vec<ArrayRef> = vec![Arc::new(Int32Array::from(vec![3]))];
    let batch = rows(0, 200);
    let plan = Arc::new(
        RangeRouteExec::try_new(
            input(vec![vec![batch.clone()]], Arc::clone(&schema)),
            keys.clone(),
            splitters,
            3,
        )
        .unwrap(),
    );
    let output = route_all(plan, 8192).await;
    let k = |batches: &[RecordBatch]| -> Vec<Option<i32>> {
        batches
            .iter()
            .flat_map(|batch| {
                let k = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap();
                k.iter().collect::<Vec<_>>()
            })
            .collect()
    };
    assert!(k(&output[0])
        .iter()
        .all(|k| matches!(k, Some(k) if *k <= 3)));
    assert!(k(&output[0]).contains(&Some(3)));
    assert!(k(&output[1]).iter().all(|k| k.is_none_or(|k| k > 3)));
    assert!(k(&output[1]).contains(&None));
    // Fewer split points than ranges leave the last ranges empty.
    assert!(output[2].iter().all(|batch| batch.num_rows() == 0));
    assert_ranges(&keys, &schema, &[batch], &output);
}

#[tokio::test]
async fn equal_empty_and_unsplit_inputs() {
    let schema = schema();
    let keys = vec![key("k", &schema, false, true)];
    // All keys equal: one split point at most, and one range holds all.
    let same = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![4; 100])),
            Arc::new(StringArray::from(vec![Some("x"); 100])),
            Arc::new(Int32Array::from((0..100).collect::<Vec<_>>())),
        ],
    )
    .unwrap();
    let splitters = choose_splitters(&keys, &schema, std::slice::from_ref(&same), 4).unwrap();
    assert_eq!(splitters[0].len(), 1);
    let plan = Arc::new(
        RangeRouteExec::try_new(
            input(vec![vec![same.clone()]], Arc::clone(&schema)),
            keys.clone(),
            splitters,
            4,
        )
        .unwrap(),
    );
    let output = route_all(plan, 8192).await;
    let counts: Vec<usize> = output
        .iter()
        .map(|batches| batches.iter().map(RecordBatch::num_rows).sum())
        .collect();
    assert_eq!(counts, [100, 0, 0, 0]);
    // No samples: no split points, and every row in the first range.
    let none = choose_splitters(&keys, &schema, &[], 4).unwrap();
    assert_eq!(none[0].len(), 0);
    let batch = rows(0, 50);
    let plan = Arc::new(
        RangeRouteExec::try_new(
            input(vec![vec![batch.clone()]], Arc::clone(&schema)),
            keys.clone(),
            none.clone(),
            4,
        )
        .unwrap(),
    );
    let output = route_all(plan, 8192).await;
    assert_eq!(
        output[0].iter().map(RecordBatch::num_rows).sum::<usize>(),
        50
    );
    // An empty input: every range empty.
    let plan = Arc::new(
        RangeRouteExec::try_new(
            input(vec![vec![]], Arc::clone(&schema)),
            keys.clone(),
            none,
            2,
        )
        .unwrap(),
    );
    let output = route_all(plan, 8192).await;
    assert!(output.iter().flatten().all(|batch| batch.num_rows() == 0));
}

#[tokio::test]
async fn floats_route_in_total_order() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("f", DataType::Float64, true),
        Field::new("id", DataType::Int32, false),
    ]));
    let values = vec![
        Some(f64::NAN),
        Some(0.0),
        Some(-0.0),
        None,
        Some(1.5),
        Some(f64::NEG_INFINITY),
        Some(-0.0),
        Some(f64::NAN),
        Some(0.0),
        Some(f64::INFINITY),
    ];
    let n = values.len() as i32;
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Float64Array::from(values)),
            Arc::new(Int32Array::from((0..n).collect::<Vec<_>>())),
        ],
    )
    .unwrap();
    let keys = vec![key("f", &schema, false, false)];
    // Split at -0.0 and +0.0: -inf and -0.0 in range 0, +0.0 in range 1,
    // the rest (1.5, inf, NaN, NULL) in range 2.
    let splitters: Vec<ArrayRef> = vec![Arc::new(Float64Array::from(vec![-0.0, 0.0]))];
    let plan = Arc::new(
        RangeRouteExec::try_new(
            input(vec![vec![batch.clone()]], Arc::clone(&schema)),
            keys.clone(),
            splitters,
            3,
        )
        .unwrap(),
    );
    let output = route_all(plan, 8192).await;
    let counts: Vec<usize> = output
        .iter()
        .map(|batches| batches.iter().map(RecordBatch::num_rows).sum())
        .collect();
    assert_eq!(counts, [3, 2, 5]);
    let ranged: Vec<RecordBatch> = output
        .into_iter()
        .map(|batches| concat_batches(&schema, &batches).unwrap())
        .collect();
    assert_ranges(
        &keys,
        &schema,
        &[batch],
        &ranged
            .into_iter()
            .map(|batch| vec![batch])
            .collect::<Vec<_>>(),
    );
}

/// An input partition that returns its batch, and then panics or ends.
#[derive(Debug)]
struct Partition {
    batch: RecordBatch,
    panics: bool,
}

impl PartitionStream for Partition {
    fn schema(&self) -> &SchemaRef {
        self.batch.schema_ref()
    }

    fn execute(&self, _: Arc<TaskContext>) -> SendableRecordBatchStream {
        let batch = futures::stream::iter([Ok(self.batch.clone())]);
        let stream = if self.panics {
            batch
                .chain(futures::stream::once(async {
                    panic!("the input panicked")
                }))
                .boxed()
        } else {
            batch.boxed()
        };
        Box::pin(RecordBatchStreamAdapter::new(self.batch.schema(), stream))
    }
}

#[tokio::test]
async fn every_range_fails_when_a_producer_panics() {
    let schema = schema();
    let keys = vec![key("k", &schema, false, false)];
    let (first, second) = (rows(0, 100), rows(100, 100));
    let splitters = choose_splitters(&keys, &schema, &[first.clone(), second.clone()], 2).unwrap();
    // The first producer routes its batch, then panics; the second ends.
    let partitions: Vec<Arc<dyn PartitionStream>> = vec![
        Arc::new(Partition {
            batch: first,
            panics: true,
        }),
        Arc::new(Partition {
            batch: second,
            panics: false,
        }),
    ];
    let input = StreamingTableExec::try_new(Arc::clone(&schema), partitions, None, [], false, None)
        .unwrap();
    let plan = RangeRouteExec::try_new(Arc::new(input), keys, splitters, 2).unwrap();
    let context = context(8192);
    let ranges = (0..2)
        .map(|range| {
            let stream = plan.execute(range, Arc::clone(&context)).unwrap();
            stream.try_collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    // No range ends as if it held all its rows.
    let ranges = futures::future::join_all(ranges).await;
    for (range, result) in ranges.into_iter().enumerate() {
        let error = result
            .map(|batches| batches.iter().map(RecordBatch::num_rows).sum::<usize>())
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("routed only 1 of its 2 input partitions to their end"),
            "range {range}: {error}"
        );
    }
}

#[test]
fn split_points_are_checked() {
    let schema = schema();
    let keys = vec![key("k", &schema, false, false)];
    let plan = || input(vec![vec![rows(0, 10)]], Arc::clone(&schema));
    let attempt = |splitters: Vec<ArrayRef>, ranges: usize| {
        RangeRouteExec::try_new(plan(), keys.clone(), splitters, ranges).map(|_| ())
    };
    let points = |values: Vec<i32>| -> Vec<ArrayRef> { vec![Arc::new(Int32Array::from(values))] };
    attempt(points(vec![1, 2]), 3).unwrap();
    // Descending or repeated points, too many points, or none of the keys'
    // types are refused.
    assert!(attempt(points(vec![2, 1]), 3).is_err());
    assert!(attempt(points(vec![1, 1]), 3).is_err());
    assert!(attempt(points(vec![1, 2, 3]), 3).is_err());
    assert!(attempt(points(vec![]), 0).is_err());
    assert!(attempt(vec![Arc::new(StringArray::from(vec!["a"]))], 3).is_err());
    assert!(attempt(Vec::new(), 3).is_err());
    assert!(RangeRouteExec::try_new(plan(), Vec::new(), Vec::new(), 2).is_err());
    // The descending order of a key reverses which points ascend.
    let descending = vec![key("k", &schema, true, false)];
    RangeRouteExec::try_new(plan(), descending, points(vec![2, 1]), 3).unwrap();
}

#[test]
fn split_points_divide_samples_evenly() {
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(
            (0..1000).rev().collect::<Vec<_>>(),
        ))],
    )
    .unwrap();
    let keys = vec![key("v", &schema, false, false)];
    let splitters = choose_splitters(&keys, &schema, &[batch], 4).unwrap();
    let points = splitters[0].as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(points.values().to_vec(), [250, 500, 750]);
    // The row format of the points ascends.
    let converter = RowConverter::new(vec![SortField::new(DataType::Int32)]).unwrap();
    let rows = converter.convert_columns(&splitters).unwrap();
    assert!(rows.row(0) < rows.row(1) && rows.row(1) < rows.row(2));
}
