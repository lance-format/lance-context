//! Result encodings shared by transports.

pub mod json;

pub use json::{encoding_of, write_json_string, FieldInfo, JsonEncoding, RowEncoder, SchemaInfo};
