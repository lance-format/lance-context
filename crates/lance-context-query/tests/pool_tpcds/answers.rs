//! SQLite's answers to the queries (`answers.json`, written by
//! `scripts/tpcds/answers.py`), and the comparison of what a mode returned
//! with them.

use std::collections::HashMap;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Decimal128Type, Float32Type, Float64Type, Int16Type, Int32Type, Int64Type, Int8Type,
    UInt16Type, UInt32Type, UInt64Type, UInt8Type,
};
use arrow_array::{Array, RecordBatch};
use arrow_schema::DataType;
use serde_json::Value;

/// One query's answer: its column names and rows, in SQLite's order.
pub struct Answer {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Value>>,
}

pub struct Answers {
    /// [`super::data::digest`] of the tables the answers were computed from.
    pub digest: String,
    queries: HashMap<String, Answer>,
}

impl Answers {
    pub fn load() -> Self {
        let json: Value = serde_json::from_str(include_str!("answers.json")).unwrap();
        let queries = json["queries"]
            .as_object()
            .expect("answers.json has queries")
            .iter()
            .map(|(name, answer)| {
                let columns = answer["columns"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|column| column.as_str().unwrap().to_string())
                    .collect();
                let rows = answer["rows"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|row| row.as_array().unwrap().clone())
                    .collect();
                (name.clone(), Answer { columns, rows })
            })
            .collect();
        Self {
            digest: json["digest"].as_str().unwrap().to_string(),
            queries,
        }
    }

    pub fn get(&self, query: &str) -> &Answer {
        self.queries
            .get(query)
            .unwrap_or_else(|| panic!("answers.json has no {query}: regenerate it"))
    }
}

/// A cell of a mode's result. A decimal keeps its scale: it is right
/// within one unit of its last digit.
#[derive(Debug, Clone, PartialEq)]
enum Cell {
    Null,
    Int(i64),
    Float(f64),
    Decimal(f64, i8),
    Str(String),
}

#[allow(clippy::unnecessary_cast)]
fn cells(array: &dyn Array) -> Vec<Cell> {
    fn each(array: &dyn Array, cell: impl Fn(usize) -> Cell) -> Vec<Cell> {
        (0..array.len())
            .map(|row| {
                if array.is_null(row) {
                    Cell::Null
                } else {
                    cell(row)
                }
            })
            .collect()
    }
    macro_rules! integers {
        ($type:ty) => {{
            let typed = array.as_primitive::<$type>();
            each(array, |row| Cell::Int(typed.value(row) as i64))
        }};
    }
    match array.data_type() {
        DataType::Int8 => integers!(Int8Type),
        DataType::Int16 => integers!(Int16Type),
        DataType::Int32 => integers!(Int32Type),
        DataType::Int64 => integers!(Int64Type),
        DataType::UInt8 => integers!(UInt8Type),
        DataType::UInt16 => integers!(UInt16Type),
        DataType::UInt32 => integers!(UInt32Type),
        DataType::UInt64 => {
            let typed = array.as_primitive::<UInt64Type>();
            each(array, |row| {
                Cell::Int(i64::try_from(typed.value(row)).expect("a count within i64"))
            })
        }
        DataType::Float32 => {
            let typed = array.as_primitive::<Float32Type>();
            each(array, |row| Cell::Float(f64::from(typed.value(row))))
        }
        DataType::Float64 => {
            let typed = array.as_primitive::<Float64Type>();
            each(array, |row| Cell::Float(typed.value(row)))
        }
        DataType::Decimal128(_, scale) => {
            let scale = *scale;
            let typed = array.as_primitive::<Decimal128Type>();
            each(array, |row| {
                Cell::Decimal(
                    typed.value(row) as f64 / 10f64.powi(i32::from(scale)),
                    scale,
                )
            })
        }
        DataType::Utf8 => {
            let typed = array.as_string::<i32>();
            each(array, |row| Cell::Str(typed.value(row).to_string()))
        }
        DataType::LargeUtf8 => {
            let typed = array.as_string::<i64>();
            each(array, |row| Cell::Str(typed.value(row).to_string()))
        }
        DataType::Utf8View => {
            let typed = array.as_string_view();
            each(array, |row| Cell::Str(typed.value(row).to_string()))
        }
        other => panic!("no cell for a {other} column"),
    }
}

fn rows(batches: &[RecordBatch]) -> Vec<Vec<Cell>> {
    let mut rows = Vec::new();
    for batch in batches {
        let columns: Vec<Vec<Cell>> = batch
            .columns()
            .iter()
            .map(|array| cells(array.as_ref()))
            .collect();
        for row in 0..batch.num_rows() {
            rows.push(columns.iter().map(|column| column[row].clone()).collect());
        }
    }
    rows
}

/// Whether `actual` is within `unit` (a decimal's last digit; 0 for a
/// double) and a relative 1e-9 of `expected`: SQLite adds doubles, in
/// another order than DataFusion, where DataFusion adds exact decimals.
fn close(actual: f64, expected: f64, unit: f64) -> bool {
    (actual - expected).abs() <= unit + 1e-9 * actual.abs().max(expected.abs()).max(1.0)
}

fn matches(actual: &Cell, expected: &Value) -> bool {
    match (actual, expected) {
        (Cell::Null, Value::Null) => true,
        (Cell::Str(actual), Value::String(expected)) => actual == expected,
        (Cell::Int(actual), Value::Number(expected)) => {
            expected.as_i64() == Some(*actual)
                || expected
                    .as_f64()
                    .is_some_and(|expected| expected == *actual as f64)
        }
        (Cell::Float(actual), Value::Number(expected)) => {
            close(*actual, expected.as_f64().unwrap(), 0.0)
        }
        (Cell::Decimal(actual, scale), Value::Number(expected)) => close(
            *actual,
            expected.as_f64().unwrap(),
            10f64.powi(-i32::from(*scale)),
        ),
        _ => false,
    }
}

/// Whether `batches` hold `answer`'s rows in its order; where they first
/// differ otherwise.
pub fn compare(batches: &[RecordBatch], answer: &Answer) -> Result<(), String> {
    if let Some(batch) = batches.first() {
        if batch.num_columns() != answer.columns.len() {
            return Err(format!(
                "{} columns where SQLite has {:?}",
                batch.num_columns(),
                answer.columns
            ));
        }
    }
    let rows = rows(batches);
    if let Some(position) = rows
        .iter()
        .zip(&answer.rows)
        .position(|(actual, expected)| {
            actual.len() != expected.len()
                || !actual
                    .iter()
                    .zip(expected)
                    .all(|(actual, expected)| matches(actual, expected))
        })
    {
        return Err(format!(
            "row {position} is {:?} where SQLite has {:?} ({} rows, SQLite {})",
            rows[position],
            answer.rows[position],
            rows.len(),
            answer.rows.len()
        ));
    }
    if rows.len() != answer.rows.len() {
        return Err(format!(
            "{} rows where SQLite has {}, the same as far as both go",
            rows.len(),
            answer.rows.len()
        ));
    }
    Ok(())
}
