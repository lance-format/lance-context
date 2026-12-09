//! TPC-H for the lance-context SQL engine: reproducible Lance fixtures, the
//! 22 queries, checks against the official answers, and a benchmark runner
//! that drives nodes through the REST SQL API.
//!
//! - [`schema`]: the eight tables and their Arrow schemas.
//! - [`generate`]: rows from `tpchgen` (identical to TPC-H `dbgen`) as
//!   record batches, in independently generated parts.
//! - [`fixture`]: the tables written as Lance datasets, committed,
//!   registered in a server data directory, and described by a manifest.
//! - [`queries`]: the 22 queries with the validation parameters, and their
//!   documented adaptations.
//! - [`answers`]: the official scale-factor-1 answers and the comparison
//!   rules.
//! - [`client`] and [`run`]: timed runs over REST, samples and summaries.
//! - [`calibrate`]: the routing cost model's reference node fitted to the
//!   execution times runs measured.
//! - [`compare`]: two runs compared query by query, with changes counted
//!   only beyond the runs' noise.

pub mod answers;
pub mod calibrate;
pub mod client;
pub mod compare;
pub mod fixture;
pub mod generate;
pub mod queries;
pub mod run;
pub mod schema;
