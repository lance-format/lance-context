//! Lossless JSON encoding of Arrow data.
//!
//! Every result value is written so that a client can recover it exactly from
//! the JSON text and the column's Arrow type, without Arrow decoding and
//! without losing precision in clients whose numbers are IEEE doubles. The
//! `encoding` reported for each result field names the rule used:
//!
//! | encoding | Arrow types | JSON value |
//! | --- | --- | --- |
//! | `null` | `Null` | always `null` |
//! | `boolean` | `Boolean` | `true` / `false` |
//! | `number` | 8–32-bit integers, floats | number; non-finite floats are the strings `"NaN"`, `"Infinity"`, `"-Infinity"` |
//! | `int-string` | `Int64`, `UInt64`, `Duration(unit)` | base-10 integer string (durations count `unit`s) |
//! | `decimal-string` | `Decimal32/64/128/256` | exact decimal string with the type's scale, e.g. `"12.30"` |
//! | `string` | `Utf8`, `LargeUtf8`, `Utf8View` | string |
//! | `base64` | binary types | standard base64 with padding |
//! | `date` | `Date32`, `Date64` | `"YYYY-MM-DD"` (`Date64` with a time of day adds it) |
//! | `time` | `Time32`, `Time64` | `"HH:MM:SS[.fraction]"` |
//! | `timestamp` | `Timestamp(unit, tz)` | RFC 3339 with the zone's offset (`Z` for UTC) when the type has a time zone; without an offset when it has none. The fraction keeps the unit's precision. |
//! | `interval` | `Interval(...)` | object of the type's components: `{"months"}`, `{"days","milliseconds"}` or `{"months","days","nanoseconds"}` (nanoseconds as an integer string) |
//! | `array` | lists | array of the element encoding |
//! | `object` | `Struct` | object keyed by field name |
//! | `map` | `Map` | array of `[key, value]` pairs, in stored order |
//! | `display` | any other type | Arrow's display text, which may not be lossless |
//!
//! Dictionary-encoded columns use the encoding of their value type. A SQL
//! `NULL` is always JSON `null`. Rows are arrays in schema field order, so
//! duplicate column names are preserved.

use std::io::Write as _;

use arrow_array::cast::AsArray;
use arrow_array::types::*;
use arrow_array::BinaryViewArray;
use arrow_array::{
    Array, ArrowPrimitiveType, BooleanArray, FixedSizeBinaryArray, FixedSizeListArray,
    GenericBinaryArray, GenericListArray, GenericStringArray, MapArray, OffsetSizeTrait,
    PrimitiveArray, RecordBatch, StringViewArray, StructArray,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{ArrowError, DataType, Field, IntervalUnit, Schema, TimeUnit};
use base64::Engine as _;
use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};

/// How one field's values appear in JSON. See the module documentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum JsonEncoding {
    Null,
    Boolean,
    Number,
    IntString,
    DecimalString,
    String,
    Base64,
    Date,
    Time,
    Timestamp,
    Interval,
    Array,
    Object,
    Map,
    Display,
}

/// A result field as reported to clients.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct FieldInfo {
    pub name: String,
    /// The Arrow type, in the syntax typed parameters also accept.
    #[serde(rename = "type")]
    pub data_type: String,
    pub nullable: bool,
    pub encoding: JsonEncoding,
    /// Element, member or entry fields of nested types.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<FieldInfo>,
}

/// A result schema as reported to clients.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SchemaInfo {
    pub fields: Vec<FieldInfo>,
}

impl SchemaInfo {
    pub fn new(schema: &Schema) -> Self {
        Self {
            fields: schema.fields().iter().map(|f| field_info(f)).collect(),
        }
    }
}

fn field_info(field: &Field) -> FieldInfo {
    FieldInfo {
        name: field.name().clone(),
        data_type: field.data_type().to_string(),
        nullable: field.is_nullable(),
        encoding: encoding_of(field.data_type()),
        children: children_of(field.data_type()),
    }
}

fn children_of(data_type: &DataType) -> Vec<FieldInfo> {
    match data_type {
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::FixedSizeList(child, _)
        | DataType::Map(child, _) => vec![field_info(child)],
        DataType::Struct(fields) => fields.iter().map(|f| field_info(f)).collect(),
        DataType::Dictionary(_, value) => children_of(value),
        _ => Vec::new(),
    }
}

/// The JSON encoding used for values of `data_type`.
pub fn encoding_of(data_type: &DataType) -> JsonEncoding {
    match data_type {
        DataType::Null => JsonEncoding::Null,
        DataType::Boolean => JsonEncoding::Boolean,
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::Float16
        | DataType::Float32
        | DataType::Float64 => JsonEncoding::Number,
        DataType::Int64 | DataType::UInt64 | DataType::Duration(_) => JsonEncoding::IntString,
        DataType::Decimal32(..)
        | DataType::Decimal64(..)
        | DataType::Decimal128(..)
        | DataType::Decimal256(..) => JsonEncoding::DecimalString,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => JsonEncoding::String,
        DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::FixedSizeBinary(_) => JsonEncoding::Base64,
        DataType::Date32 | DataType::Date64 => JsonEncoding::Date,
        DataType::Time32(_) | DataType::Time64(_) => JsonEncoding::Time,
        DataType::Timestamp(..) => JsonEncoding::Timestamp,
        DataType::Interval(_) => JsonEncoding::Interval,
        DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(..) => {
            JsonEncoding::Array
        }
        DataType::Struct(_) => JsonEncoding::Object,
        DataType::Map(..) => JsonEncoding::Map,
        DataType::Dictionary(_, value) => encoding_of(value),
        _ => JsonEncoding::Display,
    }
}

/// Writes the rows of one batch as JSON arrays.
pub struct RowEncoder<'a> {
    columns: Vec<Box<dyn ValueEncoder + 'a>>,
}

impl<'a> RowEncoder<'a> {
    pub fn try_new(batch: &'a RecordBatch) -> Result<Self, ArrowError> {
        let columns = batch
            .columns()
            .iter()
            .map(|column| make_encoder(column.as_ref()))
            .collect::<Result<_, _>>()?;
        Ok(Self { columns })
    }

    /// Append row `row` as a JSON array to `out`.
    pub fn write_row(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        out.push(b'[');
        for (index, column) in self.columns.iter_mut().enumerate() {
            if index > 0 {
                out.push(b',');
            }
            column.write(row, out)?;
        }
        out.push(b']');
        Ok(())
    }
}

trait ValueEncoder {
    /// Write the value at `row`, which the caller has checked is not null.
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError>;
}

/// Writes `null` for null slots and delegates the rest.
struct Nullable<'a> {
    nulls: Option<NullBuffer>,
    inner: Box<dyn ValueEncoder + 'a>,
}

impl ValueEncoder for Nullable<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        if self.nulls.as_ref().is_some_and(|nulls| nulls.is_null(row)) {
            out.extend_from_slice(b"null");
            Ok(())
        } else {
            self.inner.write(row, out)
        }
    }
}

fn make_encoder<'a>(array: &'a dyn Array) -> Result<Box<dyn ValueEncoder + 'a>, ArrowError> {
    let inner: Box<dyn ValueEncoder + 'a> = match array.data_type() {
        DataType::Null => Box::new(NullEncoder),
        DataType::Boolean => Box::new(BooleanEncoder(array.as_boolean())),
        DataType::Int8 => Box::new(IntEncoder(array.as_primitive::<Int8Type>())),
        DataType::Int16 => Box::new(IntEncoder(array.as_primitive::<Int16Type>())),
        DataType::Int32 => Box::new(IntEncoder(array.as_primitive::<Int32Type>())),
        DataType::UInt8 => Box::new(IntEncoder(array.as_primitive::<UInt8Type>())),
        DataType::UInt16 => Box::new(IntEncoder(array.as_primitive::<UInt16Type>())),
        DataType::UInt32 => Box::new(IntEncoder(array.as_primitive::<UInt32Type>())),
        DataType::Int64 => Box::new(IntStringEncoder(array.as_primitive::<Int64Type>())),
        DataType::UInt64 => Box::new(IntStringEncoder(array.as_primitive::<UInt64Type>())),
        DataType::Duration(TimeUnit::Second) => {
            Box::new(IntStringEncoder(array.as_primitive::<DurationSecondType>()))
        }
        DataType::Duration(TimeUnit::Millisecond) => Box::new(IntStringEncoder(
            array.as_primitive::<DurationMillisecondType>(),
        )),
        DataType::Duration(TimeUnit::Microsecond) => Box::new(IntStringEncoder(
            array.as_primitive::<DurationMicrosecondType>(),
        )),
        DataType::Duration(TimeUnit::Nanosecond) => Box::new(IntStringEncoder(
            array.as_primitive::<DurationNanosecondType>(),
        )),
        DataType::Float16 => Box::new(Float16Encoder(array.as_primitive::<Float16Type>())),
        DataType::Float32 => Box::new(Float32Encoder(array.as_primitive::<Float32Type>())),
        DataType::Float64 => Box::new(Float64Encoder(array.as_primitive::<Float64Type>())),
        DataType::Utf8 => Box::new(StringEncoder(array.as_string::<i32>())),
        DataType::LargeUtf8 => Box::new(StringEncoder(array.as_string::<i64>())),
        DataType::Utf8View => Box::new(StringViewEncoder(array.as_string_view())),
        DataType::Binary => Box::new(BinaryEncoder(array.as_binary::<i32>())),
        DataType::LargeBinary => Box::new(BinaryEncoder(array.as_binary::<i64>())),
        DataType::BinaryView => Box::new(BinaryViewEncoder(array.as_binary_view())),
        DataType::FixedSizeBinary(_) => {
            Box::new(FixedSizeBinaryEncoder(array.as_fixed_size_binary()))
        }
        DataType::Decimal32(..)
        | DataType::Decimal64(..)
        | DataType::Decimal128(..)
        | DataType::Decimal256(..)
        | DataType::Date32
        | DataType::Date64
        | DataType::Time32(_)
        | DataType::Time64(_)
        | DataType::Timestamp(..) => Box::new(FormattedEncoder::try_new(array)?),
        DataType::Interval(IntervalUnit::YearMonth) => Box::new(IntervalYearMonthEncoder(
            array.as_primitive::<IntervalYearMonthType>(),
        )),
        DataType::Interval(IntervalUnit::DayTime) => Box::new(IntervalDayTimeEncoder(
            array.as_primitive::<IntervalDayTimeType>(),
        )),
        DataType::Interval(IntervalUnit::MonthDayNano) => Box::new(IntervalMonthDayNanoEncoder(
            array.as_primitive::<IntervalMonthDayNanoType>(),
        )),
        DataType::List(_) => Box::new(ListEncoder::<i32>::try_new(array.as_list::<i32>())?),
        DataType::LargeList(_) => Box::new(ListEncoder::<i64>::try_new(array.as_list::<i64>())?),
        DataType::FixedSizeList(..) => {
            Box::new(FixedSizeListEncoder::try_new(array.as_fixed_size_list())?)
        }
        DataType::Struct(_) => Box::new(StructEncoder::try_new(array.as_struct())?),
        DataType::Map(..) => Box::new(MapEncoder::try_new(array.as_map())?),
        DataType::Dictionary(..) => {
            let dictionary = array.as_any_dictionary();
            Box::new(DictionaryEncoder {
                keys: dictionary.normalized_keys(),
                values: make_encoder(dictionary.values().as_ref())?,
            })
        }
        _ => Box::new(FormattedEncoder::try_new(array)?),
    };
    Ok(Box::new(Nullable {
        nulls: array.logical_nulls(),
        inner,
    }))
}

struct NullEncoder;

impl ValueEncoder for NullEncoder {
    fn write(&mut self, _row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        out.extend_from_slice(b"null");
        Ok(())
    }
}

struct BooleanEncoder<'a>(&'a BooleanArray);

impl ValueEncoder for BooleanEncoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        out.extend_from_slice(if self.0.value(row) { b"true" } else { b"false" });
        Ok(())
    }
}

struct IntEncoder<'a, T: ArrowPrimitiveType>(&'a PrimitiveArray<T>);

impl<T> ValueEncoder for IntEncoder<'_, T>
where
    T: ArrowPrimitiveType,
    T::Native: itoa::Integer,
{
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        out.extend_from_slice(itoa::Buffer::new().format(self.0.value(row)).as_bytes());
        Ok(())
    }
}

struct IntStringEncoder<'a, T: ArrowPrimitiveType>(&'a PrimitiveArray<T>);

impl<T> ValueEncoder for IntStringEncoder<'_, T>
where
    T: ArrowPrimitiveType,
    T::Native: itoa::Integer,
{
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        out.push(b'"');
        out.extend_from_slice(itoa::Buffer::new().format(self.0.value(row)).as_bytes());
        out.push(b'"');
        Ok(())
    }
}

fn write_f64(value: f64, out: &mut Vec<u8>) {
    if value.is_finite() {
        out.extend_from_slice(ryu::Buffer::new().format_finite(value).as_bytes());
    } else {
        write_non_finite(value.is_nan(), value > 0.0, out);
    }
}

fn write_f32(value: f32, out: &mut Vec<u8>) {
    if value.is_finite() {
        out.extend_from_slice(ryu::Buffer::new().format_finite(value).as_bytes());
    } else {
        write_non_finite(value.is_nan(), value > 0.0, out);
    }
}

fn write_non_finite(nan: bool, positive: bool, out: &mut Vec<u8>) {
    out.extend_from_slice(if nan {
        b"\"NaN\""
    } else if positive {
        b"\"Infinity\""
    } else {
        b"\"-Infinity\""
    });
}

struct Float16Encoder<'a>(&'a PrimitiveArray<Float16Type>);

impl ValueEncoder for Float16Encoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        // Every half-precision value is exactly representable as an f32.
        write_f32(self.0.value(row).to_f32(), out);
        Ok(())
    }
}

struct Float32Encoder<'a>(&'a PrimitiveArray<Float32Type>);

impl ValueEncoder for Float32Encoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        write_f32(self.0.value(row), out);
        Ok(())
    }
}

struct Float64Encoder<'a>(&'a PrimitiveArray<Float64Type>);

impl ValueEncoder for Float64Encoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        write_f64(self.0.value(row), out);
        Ok(())
    }
}

/// Append `value` as a JSON string literal.
pub fn write_json_string(value: &str, out: &mut Vec<u8>) {
    // Serializing a `str` into a `Vec` cannot fail.
    let _ = serde_json::to_writer(&mut *out, value);
}

struct StringEncoder<'a, O: OffsetSizeTrait>(&'a GenericStringArray<O>);

impl<O: OffsetSizeTrait> ValueEncoder for StringEncoder<'_, O> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        write_json_string(self.0.value(row), out);
        Ok(())
    }
}

struct StringViewEncoder<'a>(&'a StringViewArray);

impl ValueEncoder for StringViewEncoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        write_json_string(self.0.value(row), out);
        Ok(())
    }
}

fn write_base64(bytes: &[u8], out: &mut Vec<u8>) {
    out.push(b'"');
    let start = out.len();
    out.resize(
        start + base64::encoded_len(bytes.len(), true).unwrap_or(0),
        0,
    );
    let written = base64::engine::general_purpose::STANDARD
        .encode_slice(bytes, &mut out[start..])
        .unwrap_or(0);
    out.truncate(start + written);
    out.push(b'"');
}

struct BinaryEncoder<'a, O: OffsetSizeTrait>(&'a GenericBinaryArray<O>);

impl<O: OffsetSizeTrait> ValueEncoder for BinaryEncoder<'_, O> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        write_base64(self.0.value(row), out);
        Ok(())
    }
}

struct BinaryViewEncoder<'a>(&'a BinaryViewArray);

impl ValueEncoder for BinaryViewEncoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        write_base64(self.0.value(row), out);
        Ok(())
    }
}

struct FixedSizeBinaryEncoder<'a>(&'a FixedSizeBinaryArray);

impl ValueEncoder for FixedSizeBinaryEncoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        write_base64(self.0.value(row), out);
        Ok(())
    }
}

/// Arrow's own formatting, quoted: exact for decimals, ISO 8601 / RFC 3339
/// for temporal types, and the display fallback for anything else.
struct FormattedEncoder<'a> {
    formatter: ArrayFormatter<'a>,
    text: String,
}

impl<'a> FormattedEncoder<'a> {
    fn try_new(array: &'a dyn Array) -> Result<Self, ArrowError> {
        let options = FormatOptions::default().with_display_error(false);
        Ok(Self {
            formatter: ArrayFormatter::try_new(array, &options)?,
            text: String::new(),
        })
    }
}

impl ValueEncoder for FormattedEncoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        self.text.clear();
        self.formatter
            .value(row)
            .write(&mut self.text)
            .map_err(|error| ArrowError::ComputeError(format!("cannot encode value: {error}")))?;
        write_json_string(&self.text, out);
        Ok(())
    }
}

struct IntervalYearMonthEncoder<'a>(&'a PrimitiveArray<IntervalYearMonthType>);

impl ValueEncoder for IntervalYearMonthEncoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        let _ = write!(out, "{{\"months\":{}}}", self.0.value(row));
        Ok(())
    }
}

struct IntervalDayTimeEncoder<'a>(&'a PrimitiveArray<IntervalDayTimeType>);

impl ValueEncoder for IntervalDayTimeEncoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        let value = self.0.value(row);
        let _ = write!(
            out,
            "{{\"days\":{},\"milliseconds\":{}}}",
            value.days, value.milliseconds
        );
        Ok(())
    }
}

struct IntervalMonthDayNanoEncoder<'a>(&'a PrimitiveArray<IntervalMonthDayNanoType>);

impl ValueEncoder for IntervalMonthDayNanoEncoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        let value = self.0.value(row);
        let _ = write!(
            out,
            "{{\"months\":{},\"days\":{},\"nanoseconds\":\"{}\"}}",
            value.months, value.days, value.nanoseconds
        );
        Ok(())
    }
}

struct ListEncoder<'a, O: OffsetSizeTrait> {
    array: &'a GenericListArray<O>,
    values: Box<dyn ValueEncoder + 'a>,
}

impl<'a, O: OffsetSizeTrait> ListEncoder<'a, O> {
    fn try_new(array: &'a GenericListArray<O>) -> Result<Self, ArrowError> {
        Ok(Self {
            array,
            values: make_encoder(array.values().as_ref())?,
        })
    }
}

impl<O: OffsetSizeTrait> ValueEncoder for ListEncoder<'_, O> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        let offsets = self.array.value_offsets();
        let (start, end) = (offsets[row].as_usize(), offsets[row + 1].as_usize());
        write_elements(self.values.as_mut(), start..end, out)
    }
}

struct FixedSizeListEncoder<'a> {
    size: usize,
    offset: usize,
    values: Box<dyn ValueEncoder + 'a>,
}

impl<'a> FixedSizeListEncoder<'a> {
    fn try_new(array: &'a FixedSizeListArray) -> Result<Self, ArrowError> {
        let size = usize::try_from(array.value_length()).unwrap_or(0);
        Ok(Self {
            size,
            offset: array.offset(),
            values: make_encoder(array.values().as_ref())?,
        })
    }
}

impl ValueEncoder for FixedSizeListEncoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        let start = (self.offset + row) * self.size;
        write_elements(self.values.as_mut(), start..start + self.size, out)
    }
}

fn write_elements(
    values: &mut dyn ValueEncoder,
    range: std::ops::Range<usize>,
    out: &mut Vec<u8>,
) -> Result<(), ArrowError> {
    out.push(b'[');
    for (position, index) in range.enumerate() {
        if position > 0 {
            out.push(b',');
        }
        values.write(index, out)?;
    }
    out.push(b']');
    Ok(())
}

struct StructEncoder<'a> {
    names: Vec<Vec<u8>>,
    members: Vec<Box<dyn ValueEncoder + 'a>>,
}

impl<'a> StructEncoder<'a> {
    fn try_new(array: &'a StructArray) -> Result<Self, ArrowError> {
        let names = array
            .fields()
            .iter()
            .map(|field| {
                let mut name = Vec::new();
                write_json_string(field.name(), &mut name);
                name.push(b':');
                name
            })
            .collect();
        let members = array
            .columns()
            .iter()
            .map(|column| make_encoder(column.as_ref()))
            .collect::<Result<_, _>>()?;
        Ok(Self { names, members })
    }
}

impl ValueEncoder for StructEncoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        out.push(b'{');
        for (index, (name, member)) in self.names.iter().zip(&mut self.members).enumerate() {
            if index > 0 {
                out.push(b',');
            }
            out.extend_from_slice(name);
            member.write(row, out)?;
        }
        out.push(b'}');
        Ok(())
    }
}

struct MapEncoder<'a> {
    array: &'a MapArray,
    keys: Box<dyn ValueEncoder + 'a>,
    values: Box<dyn ValueEncoder + 'a>,
}

impl<'a> MapEncoder<'a> {
    fn try_new(array: &'a MapArray) -> Result<Self, ArrowError> {
        Ok(Self {
            array,
            keys: make_encoder(array.keys().as_ref())?,
            values: make_encoder(array.values().as_ref())?,
        })
    }
}

impl ValueEncoder for MapEncoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        let offsets = self.array.value_offsets();
        let (start, end) = (offsets[row] as usize, offsets[row + 1] as usize);
        out.push(b'[');
        for (position, index) in (start..end).enumerate() {
            if position > 0 {
                out.push(b',');
            }
            out.push(b'[');
            self.keys.write(index, out)?;
            out.push(b',');
            self.values.write(index, out)?;
            out.push(b']');
        }
        out.push(b']');
        Ok(())
    }
}

struct DictionaryEncoder<'a> {
    keys: Vec<usize>,
    values: Box<dyn ValueEncoder + 'a>,
}

impl ValueEncoder for DictionaryEncoder<'_> {
    fn write(&mut self, row: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
        self.values.write(self.keys[row], out)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use arrow_array::builder::{Int32Builder, ListBuilder, MapBuilder, StringBuilder};
    use arrow_array::*;
    use arrow_buffer::{i256, IntervalDayTime, IntervalMonthDayNano};

    fn encode(array: ArrayRef) -> Vec<String> {
        let batch = RecordBatch::try_from_iter([("c", array)]).unwrap();
        let mut encoder = RowEncoder::try_new(&batch).unwrap();
        (0..batch.num_rows())
            .map(|row| {
                let mut out = Vec::new();
                encoder.write_row(row, &mut out).unwrap();
                let text = String::from_utf8(out).unwrap();
                // Every row must be valid JSON.
                serde_json::from_str::<serde_json::Value>(&text).unwrap();
                text.strip_prefix('[')
                    .and_then(|t| t.strip_suffix(']'))
                    .unwrap()
                    .to_string()
            })
            .collect()
    }

    #[test]
    fn scalars_are_lossless() {
        assert_eq!(
            encode(Arc::new(Int64Array::from(vec![
                Some(i64::MAX),
                None,
                Some(-9_007_199_254_740_993)
            ]))),
            ["\"9223372036854775807\"", "null", "\"-9007199254740993\""]
        );
        assert_eq!(
            encode(Arc::new(UInt64Array::from(vec![u64::MAX]))),
            ["\"18446744073709551615\""]
        );
        assert_eq!(
            encode(Arc::new(Int32Array::from(vec![i32::MIN, 7]))),
            ["-2147483648", "7"]
        );
        assert_eq!(
            encode(Arc::new(Float64Array::from(vec![
                0.1,
                1e300,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                -0.0
            ]))),
            [
                "0.1",
                "1e300",
                "\"NaN\"",
                "\"Infinity\"",
                "\"-Infinity\"",
                "-0.0"
            ]
        );
        assert_eq!(encode(Arc::new(Float32Array::from(vec![0.1f32]))), ["0.1"]);
        assert_eq!(
            encode(Arc::new(BooleanArray::from(vec![Some(true), None]))),
            ["true", "null"]
        );
        assert_eq!(
            encode(Arc::new(StringArray::from(vec!["a\"b\\\n\u{1}é"]))),
            ["\"a\\\"b\\\\\\n\\u0001é\""]
        );
        assert_eq!(
            encode(Arc::new(BinaryArray::from(vec![&[0u8, 1, 255][..]]))),
            ["\"AAH/\""]
        );
        assert_eq!(encode(Arc::new(NullArray::new(2))), ["null", "null"]);
    }

    #[test]
    fn decimals_and_temporals_are_exact_text() {
        let decimal = Decimal128Array::from(vec![Some(1230), Some(-5), None])
            .with_precision_and_scale(10, 2)
            .unwrap();
        assert_eq!(
            encode(Arc::new(decimal)),
            ["\"12.30\"", "\"-0.05\"", "null"]
        );
        let wide = Decimal256Array::from(vec![i256::from_i128(i128::MAX)])
            .with_precision_and_scale(76, 0)
            .unwrap();
        assert_eq!(
            encode(Arc::new(wide)),
            ["\"170141183460469231731687303715884105727\""]
        );
        assert_eq!(
            encode(Arc::new(Date32Array::from(vec![19782]))),
            ["\"2024-02-29\""]
        );
        assert_eq!(
            encode(Arc::new(TimestampNanosecondArray::from(vec![
                1_704_067_201_000_000_001
            ]))),
            ["\"2024-01-01T00:00:01.000000001\""]
        );
        assert_eq!(
            encode(Arc::new(
                TimestampMicrosecondArray::from(vec![1_704_067_201_500_000])
                    .with_timezone("+00:00")
            )),
            ["\"2024-01-01T00:00:01.500Z\""]
        );
        assert_eq!(
            encode(Arc::new(
                TimestampSecondArray::from(vec![1_704_067_201]).with_timezone("+08:00")
            )),
            ["\"2024-01-01T08:00:01+08:00\""]
        );
        assert_eq!(
            encode(Arc::new(Time64MicrosecondArray::from(vec![3_723_000_001]))),
            ["\"01:02:03.000001\""]
        );
        assert_eq!(
            encode(Arc::new(DurationMillisecondArray::from(vec![-1500]))),
            ["\"-1500\""]
        );
        assert_eq!(
            encode(Arc::new(IntervalMonthDayNanoArray::from(vec![
                IntervalMonthDayNano::new(1, 2, 3_000_000_000_000_000_001)
            ]))),
            ["{\"months\":1,\"days\":2,\"nanoseconds\":\"3000000000000000001\"}"]
        );
        assert_eq!(
            encode(Arc::new(IntervalDayTimeArray::from(vec![
                IntervalDayTime::new(3, 4)
            ]))),
            ["{\"days\":3,\"milliseconds\":4}"]
        );
    }

    #[test]
    fn nested_and_dictionary_values() {
        let mut lists = ListBuilder::new(Int32Builder::new());
        lists.append_value([Some(1), None, Some(3)]);
        lists.append_null();
        lists.append_value([]);
        assert_eq!(
            encode(Arc::new(lists.finish())),
            ["[1,null,3]", "null", "[]"]
        );

        let structs = StructArray::from(vec![
            (
                Arc::new(Field::new("x", DataType::Int64, true)),
                Arc::new(Int64Array::from(vec![Some(1), None])) as ArrayRef,
            ),
            (
                Arc::new(Field::new("y", DataType::Utf8, true)),
                Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef,
            ),
        ]);
        assert_eq!(
            encode(Arc::new(structs)),
            ["{\"x\":\"1\",\"y\":\"a\"}", "{\"x\":null,\"y\":\"b\"}"]
        );

        let mut maps = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
        maps.keys().append_value("k");
        maps.values().append_value(1);
        maps.keys().append_value("k");
        maps.values().append_null();
        maps.append(true).unwrap();
        assert_eq!(
            encode(Arc::new(maps.finish())),
            ["[[\"k\",1],[\"k\",null]]"]
        );

        let dictionary: DictionaryArray<Int8Type> = vec![Some("x"), None, Some("y"), Some("x")]
            .into_iter()
            .collect();
        assert_eq!(
            encode(Arc::new(dictionary)),
            ["\"x\"", "null", "\"y\"", "\"x\""]
        );

        // Slices encode the rows they show.
        let sliced = Int64Array::from(vec![1, 2, 3]).slice(1, 2);
        assert_eq!(encode(Arc::new(sliced)), ["\"2\"", "\"3\""]);
    }

    #[test]
    fn schema_reports_types_and_encodings() {
        let schema = Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("d", DataType::Decimal128(10, 2), true),
            Field::new_list("l", Field::new_list_field(DataType::Float64, true), true),
        ]);
        let info = serde_json::to_value(SchemaInfo::new(&schema)).unwrap();
        assert_eq!(
            info,
            serde_json::json!({"fields": [
                {"name": "id", "type": "Int64", "nullable": false, "encoding": "int-string"},
                {"name": "d", "type": "Decimal128(10, 2)", "nullable": true, "encoding": "decimal-string"},
                {"name": "l", "type": "List(Float64)", "nullable": true, "encoding": "array",
                 "children": [{"name": "item", "type": "Float64", "nullable": true, "encoding": "number"}]}
            ]})
        );
    }
}
