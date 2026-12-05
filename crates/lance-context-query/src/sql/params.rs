//! Typed query parameters.
//!
//! A request passes parameters separately from the SQL text, each with an
//! explicit type, and they are bound into the logical plan as typed literals
//! (`$1`, `$2`, ... positionally, or `$name` by name). Because binding happens
//! before planning, every node of a distributed query sees the same constants.
//!
//! Types are SQL names (`BIGINT`, `DOUBLE`, `VARCHAR`, `DATE`, `TIMESTAMP`,
//! `DECIMAL(p, s)`, `BOOLEAN`, `BYTEA`, ...) or Arrow type names as shown in
//! result schemas (`Int64`, `Timestamp(µs, "UTC")`, ...). Values are JSON:
//! integers may be JSON integers or strings (strings keep 64-bit values exact
//! for clients whose numbers are doubles); decimals, dates, times, timestamps
//! and intervals are strings; binary values are base64 strings; `null` is a
//! typed NULL.

use std::collections::{BTreeMap, HashMap};
use std::str::FromStr;

use arrow_schema::{DataType, TimeUnit};
use base64::Engine as _;
use datafusion::arrow::compute::CastOptions;
use datafusion::common::metadata::ScalarAndMetadata;
use datafusion::common::{ParamValues, ScalarValue};
use serde_json::Value;

use crate::error::QueryError;

/// One typed parameter.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TypedParam {
    /// SQL or Arrow type name.
    #[serde(rename = "type")]
    pub data_type: String,
    pub value: Value,
}

/// Query parameters: a list for `$1, $2, ...` or an object for `$name`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum QueryParams {
    Positional(Vec<TypedParam>),
    Named(BTreeMap<String, TypedParam>),
}

impl QueryParams {
    /// Parse request JSON: an array for `$1, $2, ...` or an object for
    /// `$name`, each value `{"type": ..., "value": ...}`. Errors name the
    /// parameter.
    pub fn from_json(value: Value) -> Result<Self, QueryError> {
        let typed = |label: String, value: Value| {
            serde_json::from_value::<TypedParam>(value).map_err(|error| {
                QueryError::invalid_request(format!(
                    "parameter {label}: {error}; expected {{\"type\": ..., \"value\": ...}}"
                ))
            })
        };
        match value {
            Value::Array(items) => items
                .into_iter()
                .enumerate()
                .map(|(index, item)| typed(format!("${}", index + 1), item))
                .collect::<Result<_, _>>()
                .map(Self::Positional),
            Value::Object(items) => items
                .into_iter()
                .map(|(name, item)| {
                    let label = format!("${}", name.strip_prefix('$').unwrap_or(&name));
                    typed(label, item).map(|param| (name, param))
                })
                .collect::<Result<_, _>>()
                .map(Self::Named),
            _ => Err(QueryError::invalid_request(
                "parameters must be an array (for $1, $2, ...) or an object (for $name)",
            )),
        }
    }

    /// Convert to DataFusion parameter values.
    pub fn to_param_values(&self) -> Result<ParamValues, QueryError> {
        match self {
            Self::Positional(params) => {
                let values = params
                    .iter()
                    .enumerate()
                    .map(|(index, param)| {
                        param.to_scalar().map_err(|error| {
                            QueryError::invalid_request(format!(
                                "parameter ${}: {}",
                                index + 1,
                                error.message
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(ParamValues::from(values))
            }
            Self::Named(params) => {
                let mut values = HashMap::with_capacity(params.len());
                for (name, param) in params {
                    let name = name.strip_prefix('$').unwrap_or(name);
                    let value = param.to_scalar().map_err(|error| {
                        QueryError::invalid_request(format!("parameter ${name}: {}", error.message))
                    })?;
                    values.insert(name.to_string(), ScalarAndMetadata::new(value, None));
                }
                Ok(ParamValues::Map(values))
            }
        }
    }
}

impl TypedParam {
    pub fn to_scalar(&self) -> Result<ScalarValue, QueryError> {
        let data_type = parse_type(&self.data_type)?;
        json_to_scalar(&self.value, &data_type)
    }
}

/// Parse a SQL or Arrow type name.
pub fn parse_type(name: &str) -> Result<DataType, QueryError> {
    let trimmed = name.trim();
    let upper = trimmed.to_ascii_uppercase();
    let sql = match upper.as_str() {
        "BOOLEAN" | "BOOL" => Some(DataType::Boolean),
        "TINYINT" => Some(DataType::Int8),
        "SMALLINT" => Some(DataType::Int16),
        "INT" | "INTEGER" => Some(DataType::Int32),
        "BIGINT" => Some(DataType::Int64),
        "REAL" | "FLOAT" => Some(DataType::Float32),
        "DOUBLE" | "DOUBLE PRECISION" => Some(DataType::Float64),
        "VARCHAR" | "TEXT" | "STRING" | "CHAR" => Some(DataType::Utf8),
        "DATE" => Some(DataType::Date32),
        "TIMESTAMP" => Some(DataType::Timestamp(TimeUnit::Nanosecond, None)),
        "BYTEA" | "BLOB" | "BINARY" | "VARBINARY" => Some(DataType::Binary),
        _ => None,
    };
    if let Some(data_type) = sql {
        return Ok(data_type);
    }
    for prefix in ["DECIMAL", "NUMERIC"] {
        if let Some(rest) = upper.strip_prefix(prefix) {
            let rest = rest.trim();
            if rest.is_empty() || rest.starts_with('(') {
                return parse_decimal(name, rest);
            }
        }
    }
    DataType::from_str(trimmed)
        .map_err(|error| QueryError::invalid_request(format!("unknown type {name:?}: {error}")))
}

fn parse_decimal(name: &str, args: &str) -> Result<DataType, QueryError> {
    let invalid = || QueryError::invalid_request(format!("invalid decimal type {name:?}"));
    let (precision, scale) = if args.is_empty() {
        (38u8, 0i8)
    } else {
        let inner = args
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .ok_or_else(invalid)?;
        let mut parts = inner.split(',').map(str::trim);
        let precision: u8 = parts
            .next()
            .and_then(|p| p.parse().ok())
            .ok_or_else(invalid)?;
        let scale: i8 = match parts.next() {
            Some(scale) => scale.parse().map_err(|_| invalid())?,
            None => 0,
        };
        if parts.next().is_some() {
            return Err(invalid());
        }
        (precision, scale)
    };
    match precision {
        1..=38 => Ok(DataType::Decimal128(precision, scale)),
        39..=76 => Ok(DataType::Decimal256(precision, scale)),
        _ => Err(invalid()),
    }
}

/// Convert a JSON value to a scalar of exactly `data_type`, failing instead of
/// truncating, rounding integers or wrapping on overflow.
pub fn json_to_scalar(value: &Value, data_type: &DataType) -> Result<ScalarValue, QueryError> {
    let mismatch =
        || QueryError::invalid_request(format!("value {value} cannot be converted to {data_type}"));
    let source = match value {
        Value::Null => {
            return ScalarValue::try_from(data_type).map_err(|error| {
                QueryError::invalid_request(format!("NULL of type {data_type}: {error}"))
            })
        }
        Value::Bool(value) => {
            if *data_type != DataType::Boolean {
                return Err(mismatch());
            }
            return Ok(ScalarValue::Boolean(Some(*value)));
        }
        Value::Number(number) => {
            if let Some(value) = number.as_i64() {
                ScalarValue::Int64(Some(value))
            } else if let Some(value) = number.as_u64() {
                ScalarValue::UInt64(Some(value))
            } else if data_type.is_floating() {
                ScalarValue::Float64(number.as_f64())
            } else {
                return Err(QueryError::invalid_request(format!(
                    "{value} is not an integer; pass exact {data_type} values as strings"
                )));
            }
        }
        Value::String(text) => match data_type {
            DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_) => {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(text)
                    .map_err(|error| {
                        QueryError::invalid_request(format!(
                            "binary values must be base64: {error}"
                        ))
                    })?;
                ScalarValue::Binary(Some(bytes))
            }
            _ => ScalarValue::Utf8(Some(text.clone())),
        },
        Value::Array(_) | Value::Object(_) => {
            return Err(QueryError::invalid_request(
                "array and object parameters are not supported",
            ))
        }
    };
    if source.data_type() == *data_type {
        return Ok(source);
    }
    let options = CastOptions {
        safe: false,
        ..Default::default()
    };
    source
        .cast_to_with_options(data_type, &options)
        .map_err(|error| {
            QueryError::invalid_request(format!(
                "value {value} cannot be converted to {data_type}: {error}"
            ))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn scalar(data_type: &str, value: Value) -> Result<ScalarValue, QueryError> {
        TypedParam {
            data_type: data_type.to_string(),
            value,
        }
        .to_scalar()
    }

    #[test]
    fn integers_are_exact() {
        assert_eq!(
            scalar("BIGINT", json!("9007199254740993")).unwrap(),
            ScalarValue::Int64(Some(9_007_199_254_740_993))
        );
        assert_eq!(
            scalar("Int64", json!(9_007_199_254_740_993i64)).unwrap(),
            ScalarValue::Int64(Some(9_007_199_254_740_993))
        );
        assert_eq!(
            scalar("UInt64", json!("18446744073709551615")).unwrap(),
            ScalarValue::UInt64(Some(u64::MAX))
        );
        assert_eq!(
            scalar("INT", json!(7)).unwrap(),
            ScalarValue::Int32(Some(7))
        );
        assert!(scalar("INT", json!(3_000_000_000i64)).is_err(), "overflow");
        assert!(scalar("INT", json!(1.5)).is_err(), "fraction");
        assert!(scalar("INT", json!(true)).is_err(), "boolean");
    }

    #[test]
    fn decimals_dates_and_timestamps_come_from_strings() {
        assert_eq!(
            scalar("DECIMAL(10, 2)", json!("12.34")).unwrap(),
            ScalarValue::Decimal128(Some(1234), 10, 2)
        );
        assert!(scalar("DECIMAL(10, 2)", json!(12.34)).is_err());
        assert_eq!(
            scalar("DATE", json!("2024-02-29")).unwrap(),
            ScalarValue::Date32(Some(19782))
        );
        assert_eq!(
            scalar("TIMESTAMP", json!("2024-01-01T00:00:01Z")).unwrap(),
            ScalarValue::TimestampNanosecond(Some(1_704_067_201_000_000_000), None)
        );
        assert!(scalar("DATE", json!("not a date")).is_err());
    }

    #[test]
    fn floats_booleans_binary_and_nulls() {
        assert_eq!(
            scalar("DOUBLE", json!(2.5)).unwrap(),
            ScalarValue::Float64(Some(2.5))
        );
        assert_eq!(
            scalar("DOUBLE", json!(2)).unwrap(),
            ScalarValue::Float64(Some(2.0))
        );
        assert!(matches!(
            scalar("DOUBLE", json!("NaN")).unwrap(),
            ScalarValue::Float64(Some(v)) if v.is_nan()
        ));
        assert_eq!(
            scalar("BOOLEAN", json!(false)).unwrap(),
            ScalarValue::Boolean(Some(false))
        );
        assert_eq!(
            scalar("BYTEA", json!("AAH/")).unwrap(),
            ScalarValue::Binary(Some(vec![0, 1, 255]))
        );
        assert_eq!(
            scalar("VARCHAR", Value::Null).unwrap(),
            ScalarValue::Utf8(None)
        );
        assert!(scalar("NoSuchType", json!(1)).is_err());
        assert!(scalar("BIGINT", json!([1])).is_err());
    }

    #[test]
    fn named_and_positional_lists() {
        let params: QueryParams = serde_json::from_value(json!([
            {"type": "BIGINT", "value": 1},
            {"type": "VARCHAR", "value": "x"}
        ]))
        .unwrap();
        let ParamValues::List(values) = params.to_param_values().unwrap() else {
            panic!("expected positional parameters");
        };
        assert_eq!(values.len(), 2);

        let params: QueryParams = serde_json::from_value(json!({
            "low": {"type": "DOUBLE", "value": 1.5},
            "$high": {"type": "DOUBLE", "value": 9}
        }))
        .unwrap();
        let ParamValues::Map(values) = params.to_param_values().unwrap() else {
            panic!("expected named parameters");
        };
        assert!(values.contains_key("low") && values.contains_key("high"));

        let bad: QueryParams =
            serde_json::from_value(json!([{"type": "INT", "value": "x"}])).unwrap();
        let error = bad.to_param_values().unwrap_err();
        assert!(
            error.message.starts_with("parameter $1:"),
            "{}",
            error.message
        );
    }
}
