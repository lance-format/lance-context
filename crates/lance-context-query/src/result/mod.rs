//! Result encodings shared by transports.

mod buffer;

pub(crate) use buffer::{BufferRelease, EncodedBuffer};

pub mod json;

pub use json::{encoding_of, write_json_string, FieldInfo, JsonEncoding, RowEncoder, SchemaInfo};
