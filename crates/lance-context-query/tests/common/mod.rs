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
use lance_index::scalar::ScalarIndexParams;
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

/// The fixture's live rows as an in-memory reference table.
pub fn reference_batches() -> Vec<RecordBatch> {
    let all = rows(0, TOTAL_IDS as usize);
    let ids = all.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
    let mask: arrow_array::BooleanArray = ids.iter().map(|id| Some(live(id.unwrap()))).collect();
    vec![arrow_select::filter::filter_record_batch(&all, &mask).unwrap()]
}

pub fn reference_context(table: &str) -> SessionContext {
    let ctx = SessionContext::new();
    let table_provider = MemTable::try_new(schema(), vec![reference_batches()]).unwrap();
    ctx.register_table(table, Arc::new(table_provider)).unwrap();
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
