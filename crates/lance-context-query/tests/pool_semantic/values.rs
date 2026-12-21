//! Rows as plain values: what a mode returned, converted from Arrow, and
//! what the oracle expects, compared as multisets.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Float32Type, Float64Type, Int16Type, Int32Type, Int64Type, Int8Type, UInt16Type, UInt32Type,
    UInt64Type, UInt8Type,
};
use arrow_array::{Array, RecordBatch};
use arrow_schema::DataType;

/// One cell. Integers of every width are `Int`, floating-point numbers
/// `Float`, and strings of every Arrow type `Str`: the oracle does not know
/// which types a plan chose, and modes are compared with each other for
/// that.
#[derive(Debug, Clone)]
pub enum Val {
    Null,
    Int(i64),
    Float(f64),
    Str(String),
}

pub type Row = Vec<Val>;

impl Val {
    /// A floating-point value, with a negative zero made positive: SQL does
    /// not tell them apart.
    pub fn float(value: f64) -> Self {
        Val::Float(if value == 0.0 { 0.0 } else { value })
    }

    pub fn str(value: &str) -> Self {
        Val::Str(value.to_string())
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Val::Null)
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Val::Null => None,
            Val::Int(value) => Some(*value),
            other => panic!("not an integer: {other:?}"),
        }
    }

    pub fn as_float(&self) -> Option<f64> {
        match self {
            Val::Null => None,
            Val::Float(value) => Some(*value),
            other => panic!("not a floating-point number: {other:?}"),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Val::Null => None,
            Val::Str(value) => Some(value),
            other => panic!("not a string: {other:?}"),
        }
    }

    /// The value as a SQL literal.
    pub fn sql(&self) -> String {
        match self {
            Val::Null => "NULL".to_string(),
            Val::Int(value) => value.to_string(),
            // Debug keeps a fraction (`1.0`), so the literal is a double.
            Val::Float(value) => format!("{value:?}"),
            Val::Str(value) => format!("'{}'", value.replace('\'', "''")),
        }
    }
}

/// Equality as grouping, DISTINCT and set operations see it: NULLs are
/// equal to each other.
impl PartialEq for Val {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Val {}

impl Hash for Val {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Val::Null => {}
            Val::Int(value) => value.hash(state),
            Val::Float(value) => value.to_bits().hash(state),
            Val::Str(value) => value.hash(state),
        }
    }
}

/// A total order for sorting rows: NULLs first, then integers, numbers and
/// strings (a column holds one of them), strings by their bytes.
impl Ord for Val {
    fn cmp(&self, other: &Self) -> Ordering {
        fn rank(value: &Val) -> u8 {
            match value {
                Val::Null => 0,
                Val::Int(_) => 1,
                Val::Float(_) => 2,
                Val::Str(_) => 3,
            }
        }
        match (self, other) {
            (Val::Int(a), Val::Int(b)) => a.cmp(b),
            (Val::Float(a), Val::Float(b)) => a.total_cmp(b),
            (Val::Str(a), Val::Str(b)) => a.as_bytes().cmp(b.as_bytes()),
            _ => rank(self).cmp(&rank(other)),
        }
    }
}

impl PartialOrd for Val {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// SQL's comparison: unknown when either side is NULL. Integers and
/// floating-point numbers compare as numbers, strings by their bytes.
pub fn compare(a: &Val, b: &Val) -> Option<Ordering> {
    match (a, b) {
        (Val::Null, _) | (_, Val::Null) => None,
        (Val::Int(a), Val::Int(b)) => Some(a.cmp(b)),
        (Val::Float(a), Val::Float(b)) => a.partial_cmp(b),
        (Val::Int(a), Val::Float(b)) => (*a as f64).partial_cmp(b),
        (Val::Float(a), Val::Int(b)) => a.partial_cmp(&(*b as f64)),
        (Val::Str(a), Val::Str(b)) => Some(a.as_bytes().cmp(b.as_bytes())),
        _ => panic!("no comparison of {a:?} with {b:?}"),
    }
}

/// The rows of `batches`.
pub fn rows(batches: &[RecordBatch]) -> Vec<Row> {
    let mut rows = Vec::new();
    for batch in batches {
        let columns: Vec<Vec<Val>> = batch
            .columns()
            .iter()
            .map(|column| values(column.as_ref()))
            .collect();
        for row in 0..batch.num_rows() {
            rows.push(columns.iter().map(|column| column[row].clone()).collect());
        }
    }
    rows
}

/// The cells of one column.
#[allow(clippy::unnecessary_cast)]
fn values(array: &dyn Array) -> Vec<Val> {
    fn each(array: &dyn Array, cell: impl Fn(usize) -> Val) -> Vec<Val> {
        (0..array.len())
            .map(|row| {
                if array.is_null(row) {
                    Val::Null
                } else {
                    cell(row)
                }
            })
            .collect()
    }
    macro_rules! integers {
        ($type:ty) => {{
            let typed = array.as_primitive::<$type>();
            each(array, |row| Val::Int(typed.value(row) as i64))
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
                Val::Int(i64::try_from(typed.value(row)).expect("a count within i64"))
            })
        }
        DataType::Float32 => {
            let typed = array.as_primitive::<Float32Type>();
            each(array, |row| Val::float(f64::from(typed.value(row))))
        }
        DataType::Float64 => {
            let typed = array.as_primitive::<Float64Type>();
            each(array, |row| Val::float(typed.value(row)))
        }
        DataType::Utf8 => {
            let typed = array.as_string::<i32>();
            each(array, |row| Val::str(typed.value(row)))
        }
        DataType::LargeUtf8 => {
            let typed = array.as_string::<i64>();
            each(array, |row| Val::str(typed.value(row)))
        }
        DataType::Utf8View => {
            let typed = array.as_string_view();
            each(array, |row| Val::str(typed.value(row)))
        }
        other => panic!("no value for a {other} column"),
    }
}

/// Whether `actual` holds the rows of `expected` as multisets, with
/// floating-point cells equal within a relative 1e-9 (their last digits
/// could depend on the order rows were added in); what differs otherwise.
pub fn same_rows(actual: &[Row], expected: &[Row]) -> Result<(), String> {
    let mut actual = actual.to_vec();
    let mut expected = expected.to_vec();
    actual.sort();
    expected.sort();
    if actual.len() == expected.len()
        && actual
            .iter()
            .zip(&expected)
            .all(|(actual, expected)| rows_close(actual, expected))
    {
        return Ok(());
    }
    let mut counts: HashMap<&Row, i64> = HashMap::new();
    for row in &expected {
        *counts.entry(row).or_default() += 1;
    }
    for row in &actual {
        *counts.entry(row).or_default() -= 1;
    }
    let mut missing: Vec<&Row> = counts
        .iter()
        .filter(|(_, count)| **count > 0)
        .map(|(row, _)| *row)
        .collect();
    let mut unexpected: Vec<&Row> = counts
        .iter()
        .filter(|(_, count)| **count < 0)
        .map(|(row, _)| *row)
        .collect();
    missing.sort();
    unexpected.sort();
    Err(format!(
        "{} rows where the oracle has {}; {} rows missing, first {:?}; {} unexpected, first {:?}",
        actual.len(),
        expected.len(),
        missing.len(),
        &missing[..missing.len().min(5)],
        unexpected.len(),
        &unexpected[..unexpected.len().min(5)],
    ))
}

/// Whether `actual` holds the rows of `expected` in the same order, with
/// floating-point cells equal within a relative 1e-9; where they first
/// differ otherwise.
pub fn same_ordered_rows(actual: &[Row], expected: &[Row]) -> Result<(), String> {
    if let Some(position) = actual
        .iter()
        .zip(expected)
        .position(|(actual, expected)| !rows_close(actual, expected))
    {
        return Err(format!(
            "row {position} is {:?} where the oracle has {:?} ({} rows, the oracle {})",
            actual[position],
            expected[position],
            actual.len(),
            expected.len()
        ));
    }
    if actual.len() != expected.len() {
        return Err(format!(
            "{} rows where the oracle has {}, the same as far as both go",
            actual.len(),
            expected.len()
        ));
    }
    Ok(())
}

fn rows_close(actual: &Row, expected: &Row) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(actual, expected)| match (actual, expected) {
                (Val::Float(a), Val::Float(b)) => {
                    let scale = a.abs().max(b.abs()).max(1.0);
                    (a - b).abs() <= 1e-9 * scale
                }
                _ => actual == expected,
            })
}
