//! Checking results: against the official TPC-H answers at scale factor 1,
//! answer files from another engine, or another run's results.
//!
//! The official answers ship with `tpchgen` 4.0.0 (from the TPC-H tools'
//! `dbgen` distribution), computed with the validation parameters
//! [`crate::queries`] uses. Their column names are not reliable (`col6`,
//! truncated names), so columns are compared by position.
//!
//! Rules, stricter than TPC-H's own (clause 2.1.3.5 allows ±1% for averages
//! and ratios and ±100 for sums):
//!
//! - Row counts and column counts must be equal.
//! - Rows must come in the expected order, except that rows whose `ORDER BY`
//!   columns are all equal may come in any order among themselves.
//! - Text, dates and integers must be equal (ignoring the padding of the
//!   answer files).
//! - Two decimals must agree within one unit of the last digit of the less
//!   precise one, or exactly when it is an integer: the official answers
//!   print two decimals, so 25.52 matches 25.522005 within 0.01, and
//!   another engine's 25.522005853257337 matches it within 0.000001. The
//!   comparison is exact decimal arithmetic, with no floating point.
//! - A floating-point result must be within one unit of the expected value's
//!   last digit, or one part in 10⁹ of it, since summation order changes its
//!   last bits.
//!
//! # Corrections to the official answers
//!
//! The answers bundled with `tpchgen` agree with DuckDB's published
//! scale-factor-1 answers in every value but two, which [`Answer::sf1`]
//! corrects:
//!
//! - Q11: the bundled copy cuts `ps_partkey` to the first four characters of
//!   the key right-aligned to six (`1297` for 129760, ` 344` for 34452). The
//!   TPC-H tools' answer file has the full keys, as DuckDB's does. Results'
//!   keys are cut the same way before they are compared.
//! - Q17: the official answer is 348406.02 (in the TPC-H tools' file too),
//!   0.034 below the exact value: the qualifying extended prices sum to
//!   2438842.38, and 2438842.38 / 7 = 348406.0542857…, which is also
//!   DuckDB's answer. TPC-H's tolerances accept both; these rules do not, so
//!   the check expects 348406.05.

use std::fmt;

use serde_json::Value;

/// A result value as text, or as a float when it is one.
#[derive(Debug, Clone, PartialEq)]
pub enum Cell {
    Text(String),
    Float(f64),
    Null,
}

impl Cell {
    /// A value of a JSON result row (strings for 64-bit integers, decimals
    /// and dates; numbers for small integers and floats).
    pub fn from_json(value: &Value) -> Cell {
        match value {
            Value::Null => Cell::Null,
            Value::String(text) => Cell::Text(text.clone()),
            Value::Number(number) if number.is_i64() || number.is_u64() => {
                Cell::Text(number.to_string())
            }
            Value::Number(number) => Cell::Float(number.as_f64().unwrap_or(f64::NAN)),
            other => Cell::Text(other.to_string()),
        }
    }

    fn text(&self) -> String {
        match self {
            Cell::Text(text) => text.trim().to_string(),
            Cell::Float(value) => value.to_string(),
            Cell::Null => "NULL".to_string(),
        }
    }
}

impl fmt::Display for Cell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text())
    }
}

/// Expected results: column names and rows of text.
#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
    /// A column whose expected values are cut short.
    clipped: Option<Clipped>,
}

impl Answer {
    pub fn new(columns: Vec<String>, rows: Vec<Vec<String>>) -> Answer {
        Answer {
            columns,
            rows,
            clipped: None,
        }
    }

    /// The official answer to query `number` at scale factor 1, with the
    /// corrections in the module documentation.
    pub fn sf1(number: u8) -> Option<Answer> {
        let mut answer =
            tpchgen::q_and_a::answers_sf1::answer(i32::from(number)).map(Answer::parse)?;
        match number {
            11 => {
                answer.clipped = Some(Clipped {
                    column: 0,
                    width: 6,
                    keep: 4,
                })
            }
            17 if answer.rows == [["348406.02"]] => answer.rows[0][0] = "348406.05".to_string(),
            _ => {}
        }
        Some(answer)
    }

    /// Parse an answer file: a `|`-separated header line, then one line per
    /// row. Cells are trimmed of their padding, and a cell in double quotes
    /// is unquoted as in CSV (some of DuckDB's answer files quote values
    /// with a `#`, such as `"Brand#44"`; TPC-H text has no double quotes).
    pub fn parse(text: &str) -> Answer {
        let mut lines = text.lines().filter(|line| !line.trim().is_empty());
        let split = |line: &str| -> Vec<String> { line.split('|').map(unquote).collect() };
        let columns = lines.next().map(split).unwrap_or_default();
        Answer::new(columns, lines.map(split).collect())
    }

    /// Expected results from another run's rows.
    pub fn from_rows(columns: Vec<String>, rows: &[Vec<Cell>]) -> Answer {
        Answer::new(
            columns,
            rows.iter()
                .map(|row| row.iter().map(Cell::text).collect())
                .collect(),
        )
    }

    /// Check `actual` rows against this answer. `order_by` are the positions
    /// of the columns the query orders by.
    pub fn check(&self, actual: &[Vec<Cell>], order_by: &[usize]) -> Result<(), Mismatch> {
        match self.clipped {
            Some(clipped) => {
                let actual: Vec<Vec<Cell>> = actual.iter().map(|row| clipped.apply(row)).collect();
                self.check_rows(&actual, order_by)
            }
            None => self.check_rows(actual, order_by),
        }
    }

    fn check_rows(&self, actual: &[Vec<Cell>], order_by: &[usize]) -> Result<(), Mismatch> {
        if actual.len() != self.rows.len() {
            return Err(Mismatch::new(format!(
                "{} rows, expected {}",
                actual.len(),
                self.rows.len()
            )));
        }
        for (index, row) in actual.iter().enumerate() {
            if row.len() != self.columns.len() {
                return Err(Mismatch::new(format!(
                    "row {} has {} columns, expected {}",
                    index + 1,
                    row.len(),
                    self.columns.len()
                )));
            }
        }
        let key = |row: &[String]| -> Vec<String> {
            order_by.iter().map(|column| row[*column].clone()).collect()
        };
        let mut start = 0;
        while start < self.rows.len() {
            // A group: consecutive expected rows equal in the ordering
            // columns. Without ordering columns, the whole result.
            let mut end = start + 1;
            if order_by.is_empty() {
                end = self.rows.len();
            } else {
                while end < self.rows.len() && key(&self.rows[end]) == key(&self.rows[start]) {
                    end += 1;
                }
            }
            let group = &actual[start..end];
            let mut used = vec![false; group.len()];
            for (offset, expected) in self.rows[start..end].iter().enumerate() {
                let found = if row_matches(expected, &group[offset]) && !used[offset] {
                    Some(offset)
                } else {
                    (0..group.len())
                        .find(|&other| !used[other] && row_matches(expected, &group[other]))
                };
                match found {
                    Some(found) => used[found] = true,
                    None => {
                        let row = start + offset;
                        let actual: Vec<String> = actual[row].iter().map(Cell::text).collect();
                        return Err(Mismatch::new(format!(
                            "row {}: expected {expected:?}, found {actual:?}{}",
                            row + 1,
                            differing_columns(expected, &self.columns, &actual)
                        )));
                    }
                }
            }
            start = end;
        }
        Ok(())
    }
}

fn unquote(cell: &str) -> String {
    let cell = cell.trim();
    match cell
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
    {
        Some(quoted) => quoted.replace("\"\"", "\""),
        None => cell.to_string(),
    }
}

/// A column of expected values that keep only the first `keep` characters of
/// each value right-aligned to `width` characters: results are cut the same
/// way before they are compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Clipped {
    column: usize,
    width: usize,
    keep: usize,
}

impl Clipped {
    fn apply(&self, row: &[Cell]) -> Vec<Cell> {
        let mut row = row.to_vec();
        if let Some(cell) = row.get_mut(self.column) {
            let aligned = format!("{:>width$}", cell.text(), width = self.width);
            *cell = Cell::Text(aligned.chars().take(self.keep).collect());
        }
        row
    }
}

fn differing_columns(expected: &[String], columns: &[String], actual: &[String]) -> String {
    let differing: Vec<&str> = expected
        .iter()
        .zip(actual)
        .enumerate()
        .filter(|(_, (expected, actual))| expected != actual)
        .map(|(index, _)| columns.get(index).map_or("?", String::as_str))
        .collect();
    if differing.is_empty() {
        String::new()
    } else {
        format!(" (columns {})", differing.join(", "))
    }
}

/// Why results do not match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mismatch(pub String);

impl Mismatch {
    fn new(reason: String) -> Self {
        Self(reason)
    }
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Mismatch {}

fn row_matches(expected: &[String], actual: &[Cell]) -> bool {
    expected.len() == actual.len()
        && expected
            .iter()
            .zip(actual)
            .all(|(expected, actual)| cell_matches(expected, actual))
}

/// Whether `actual` matches the expected text `expected` under the rules in
/// the module documentation.
pub fn cell_matches(expected: &str, actual: &Cell) -> bool {
    let expected = expected.trim();
    match actual {
        Cell::Null => expected == "NULL",
        Cell::Text(text) => {
            let text = text.trim();
            text == expected
                || match (Decimal::parse(expected), Decimal::parse(text)) {
                    (Some(expected), Some(actual)) => expected.agrees_with(actual),
                    _ => false,
                }
        }
        Cell::Float(value) => {
            let (Ok(target), Some(decimal)) = (expected.parse::<f64>(), Decimal::parse(expected))
            else {
                return false;
            };
            let last_digit = if decimal.scale == 0 {
                0.0
            } else {
                10f64.powi(-(decimal.scale as i32))
            };
            let tolerance = last_digit.max(target.abs() * 1e-9);
            (value - target).abs() <= tolerance * (1.0 + 1e-12)
        }
    }
}

/// A plain decimal number: `mantissa / 10^scale`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Decimal {
    mantissa: i128,
    scale: u32,
}

impl Decimal {
    /// `[-]digits[.digits]`, with at most 36 digits.
    fn parse(text: &str) -> Option<Decimal> {
        let (negative, digits) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text.strip_prefix('+').unwrap_or(text)),
        };
        let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
        if whole.is_empty() && fraction.is_empty()
            || !whole
                .bytes()
                .chain(fraction.bytes())
                .all(|b| b.is_ascii_digit())
            || whole.len() + fraction.len() > 36
        {
            return None;
        }
        let mut mantissa: i128 = 0;
        for digit in whole.bytes().chain(fraction.bytes()) {
            mantissa = mantissa * 10 + i128::from(digit - b'0');
        }
        Some(Decimal {
            mantissa: if negative { -mantissa } else { mantissa },
            scale: fraction.len() as u32,
        })
    }

    /// Whether the two values are within one unit of the last digit of the
    /// less precise one, or equal when that one is an integer.
    fn agrees_with(self, other: Decimal) -> bool {
        let scale = self.scale.max(other.scale);
        let coarser = self.scale.min(other.scale);
        let rescale = |value: Decimal| {
            10i128
                .checked_pow(scale - value.scale)
                .and_then(|factor| value.mantissa.checked_mul(factor))
        };
        let unit = if coarser == 0 {
            Some(0)
        } else {
            10i128.checked_pow(scale - coarser)
        };
        let (Some(this), Some(other), Some(unit)) = (rescale(self), rescale(other), unit) else {
            return false;
        };
        this.checked_sub(other)
            .is_some_and(|difference| difference.abs() <= unit)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::queries::QUERIES;

    fn text(value: &str) -> Cell {
        Cell::Text(value.to_string())
    }

    #[test]
    fn every_official_answer_parses() {
        for query in QUERIES {
            let answer = Answer::sf1(query.number).unwrap();
            assert!(!answer.columns.is_empty());
            assert!(answer
                .rows
                .iter()
                .all(|row| row.len() == answer.columns.len()));
            if let Some(limit) = query.limit {
                assert!(answer.rows.len() <= limit, "Q{}", query.number);
            }
            for column in query.order_by {
                assert!(*column < answer.columns.len());
            }
        }
        let q1 = Answer::sf1(1).unwrap();
        assert_eq!(q1.columns[0], "l_returnflag");
        assert_eq!(q1.rows[0][..3], ["A", "F", "37734107.00"]);
        assert_eq!(Answer::sf1(18).unwrap().rows.len(), 57);
        assert!(Answer::sf1(23).is_none());
    }

    #[test]
    fn cells() {
        // Padding, exact text.
        assert!(cell_matches("  BUILDING ", &text("BUILDING")));
        assert!(!cell_matches("BUILDING", &text("BUILDINGS")));
        assert!(cell_matches("1995-03-05", &text("1995-03-05")));
        // Decimals within one unit of the last digit, without floats.
        assert!(cell_matches("56586554400.73", &text("56586554400.73")));
        assert!(cell_matches("56586554400.73", &text("56586554400.74")));
        assert!(!cell_matches("56586554400.73", &text("56586554400.75")));
        assert!(cell_matches("25.52", &text("25.522005")));
        assert!(cell_matches("0.05", &text("0.049985")));
        assert!(!cell_matches("0.05", &text("0.0389")));
        assert!(cell_matches("-12.10", &text("-12.1")));
        // ... of the less precise value's last digit.
        assert!(cell_matches("25.522005853257337", &text("25.522005")));
        assert!(cell_matches("25.522005853257337", &text("25.522006")));
        assert!(!cell_matches("25.522005853257337", &text("25.522007")));
        assert!(!cell_matches("25.522005853257337", &text("25.522004")));
        // Integers are exact.
        assert!(cell_matches("1478493", &text("1478493")));
        assert!(!cell_matches("1478493", &text("1478494")));
        assert!(cell_matches("1995", &text("1995.00")));
        assert!(!cell_matches("1995", &text("1995.01")));
        assert!(cell_matches("37734107", &text("37734107.00")));
        assert!(!cell_matches("37734107.00", &text("37734108")));
        // Floats: one unit of the last digit, or one part in 10^9.
        assert!(cell_matches(
            "348406.02",
            &Cell::Float(348_406.024_285_714_3)
        ));
        assert!(!cell_matches("348406.02", &Cell::Float(348_406.04)));
        assert!(cell_matches("0.03", &Cell::Float(0.034_4)));
        assert!(cell_matches("1995", &Cell::Float(1995.0)));
        assert!(!cell_matches("1995", &Cell::Float(1996.0)));
        assert!(cell_matches(
            "123456789012.3456789",
            &Cell::Float(123_456_789_012.345_8)
        ));
        assert!(!cell_matches("1.5", &Cell::Null));
        assert!(cell_matches("NULL", &Cell::Null));
        assert!(!cell_matches("abc", &Cell::Float(1.0)));
    }

    #[test]
    fn json_values() {
        assert_eq!(Cell::from_json(&json!("12.30")), text("12.30"));
        assert_eq!(Cell::from_json(&json!(7)), text("7"));
        assert_eq!(Cell::from_json(&json!(0.5)), Cell::Float(0.5));
        assert_eq!(Cell::from_json(&json!(null)), Cell::Null);
    }

    #[test]
    fn rows_in_order_with_ties_in_any_order() {
        let answer = Answer::parse(
            "name|count|value\n\
             a   |3    |1.00\n\
             b   |2    |2.00\n\
             c   |2    |3.00\n\
             d   |1    |4.00\n",
        );
        let row = |name: &str, count: &str, value: &str| vec![text(name), text(count), text(value)];
        let ordered = [
            row("a", "3", "1.00"),
            row("b", "2", "2.00"),
            row("c", "2", "3.00"),
            row("d", "1", "4.00"),
        ];
        // Ordered by count descending: b and c tie.
        assert_eq!(answer.check(&ordered, &[1]), Ok(()));
        let swapped = [
            ordered[0].clone(),
            ordered[2].clone(),
            ordered[1].clone(),
            ordered[3].clone(),
        ];
        assert_eq!(answer.check(&swapped, &[1]), Ok(()));
        // Ordered by name, nothing ties.
        let error = answer.check(&swapped, &[0]).unwrap_err();
        assert!(error.0.starts_with("row 2: expected"), "{error}");
        assert!(error.0.contains("columns name, value"), "{error}");
        let out_of_order = [
            ordered[3].clone(),
            ordered[1].clone(),
            ordered[2].clone(),
            ordered[0].clone(),
        ];
        assert!(answer.check(&out_of_order, &[1]).is_err());
        assert!(answer
            .check(&ordered[..3], &[1])
            .unwrap_err()
            .0
            .contains("3 rows, expected 4"));
        let changed = [
            ordered[0].clone(),
            ordered[1].clone(),
            row("c", "2", "3.02"),
            ordered[3].clone(),
        ];
        assert!(answer.check(&changed, &[1]).is_err());
        // A whole result with no order is compared as a set.
        let unordered = Answer::parse("v\n1\n2\n");
        assert_eq!(
            unordered.check(&[vec![text("2")], vec![text("1")]], &[]),
            Ok(())
        );
    }

    #[test]
    fn corrected_official_answers() {
        // Q11's keys are cut to the first four characters of six; results'
        // keys are cut the same way.
        let q11 = Answer::sf1(11).unwrap();
        assert_eq!(q11.rows.len(), 1048);
        assert_eq!(q11.rows[0], ["1297", "17538456.86"]);
        assert_eq!(q11.rows[4], ["344", "15983844.72"]);
        let key = |clipped: &str| text(&format!("{clipped:>4}00"));
        let mut actual: Vec<Vec<Cell>> = q11
            .rows
            .iter()
            .map(|row| vec![key(&row[0]), text(&row[1])])
            .collect();
        assert_eq!(q11.check(&actual, &[1]), Ok(()));
        actual[4][0] = text("35452");
        let error = q11.check(&actual, &[1]).unwrap_err();
        assert!(error.0.starts_with("row 5: expected"), "{error}");
        let full = Answer::parse("ps_partkey|value\n129760|1.00\n34452|2.00\n9403|3.00\n");
        let clipped = Answer {
            clipped: q11.clipped,
            ..Answer::parse("ps_partkey|value\n1297|1.00\n 344|2.00\n  94|3.00\n")
        };
        let rows: Vec<Vec<Cell>> = full
            .rows
            .iter()
            .map(|row| row.iter().map(|cell| text(cell)).collect())
            .collect();
        assert_eq!(clipped.check(&rows, &[1]), Ok(()));
        assert_eq!(full.check(&rows, &[1]), Ok(()));

        // Q17's official answer is 348406.02; the exact value, 2438842.38 / 7,
        // is 348406.0542857...
        assert!(tpchgen::q_and_a::answers_sf1::answer(17)
            .unwrap()
            .contains("348406.02"));
        let q17 = Answer::sf1(17).unwrap();
        assert_eq!(q17.rows, [["348406.05"]]);
        assert_eq!(
            q17.check(&[vec![Cell::Float(2_438_842.38 / 7.0)]], &[]),
            Ok(())
        );
        assert!(q17.check(&[vec![Cell::Float(348_406.02)]], &[]).is_err());

        // The others are as bundled.
        for number in (1..=22).filter(|number| ![11, 17].contains(number)) {
            let bundled = tpchgen::q_and_a::answers_sf1::answer(i32::from(number)).unwrap();
            assert_eq!(Answer::sf1(number), Some(Answer::parse(bundled)));
        }
    }

    #[test]
    fn quoted_cells() {
        let answer = Answer::parse(
            "s_name|numwait\n\"Supplier#000062538\"|24\n\"say \"\"hi\"\"\" |\"\"\n\"|1\n",
        );
        assert_eq!(answer.columns, ["s_name", "numwait"]);
        assert_eq!(
            answer.rows,
            [
                ["Supplier#000062538", "24"],
                ["say \"hi\"", ""],
                ["\"", "1"]
            ]
        );
    }

    #[test]
    fn answers_from_rows_round_trip() {
        let rows = vec![vec![text("x"), Cell::Float(0.25), Cell::Null]];
        let answer = Answer::from_rows(vec!["a".into(), "b".into(), "c".into()], &rows);
        assert_eq!(answer.rows, [["x", "0.25", "NULL"]]);
        assert_eq!(answer.check(&rows, &[]), Ok(()));
    }
}
