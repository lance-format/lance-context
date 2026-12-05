//! SQL front end: statement validation and typed parameters.

mod params;
mod validate;

pub use params::{json_to_scalar, parse_type, QueryParams, TypedParam};
pub use validate::{parse_read_only, StatementKind, ValidatedStatement, ALLOWED_STATEMENTS};
