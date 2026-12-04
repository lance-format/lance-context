//! Read-only SQL query engine over registered Lance datasets.
//!
//! The engine is self-contained: it reads committed Lance dataset versions and
//! never writes to them. Module boundaries:
//!
//! - [`source`]: version-bound Lance scans: the dataset binding, the scan
//!   specification and leaf execution plan, fragment assignment, and the
//!   DataFusion table provider.
//! - [`codec`]: the physical extension codec that carries Lance scan leaves to
//!   remote workers.
//! - [`distributed`]: DataFusion Distributed (DFD) hooks that size and split
//!   Lance leaves across tasks.
//! - [`catalog`]: the SQL catalog over the store registries, with
//!   query-scoped version bindings.
//! - [`sql`]: read-only statement validation and typed parameters.
//! - [`engine`]: per-query sessions, planning and local execution.
//! - [`service`]: the in-process `QueryService`: submission, admission,
//!   execution backends and routing, deadlines, cancellation and
//!   single-consumption results, on a dedicated query runtime.
//! - [`result`]: lossless JSON encoding of results.
//! - [`resources`]: the node's shared query memory pool and spill budget.
//! - [`http`]: the REST adapter (`/api/v1/sql`, `/api/v1/queries/...`).

pub mod catalog;
pub mod codec;
pub mod distributed;
pub mod engine;
pub mod error;
pub mod http;
pub mod resources;
pub mod result;
pub mod service;
pub mod source;
pub mod sql;
