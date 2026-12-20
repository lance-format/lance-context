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
//!   Lance leaves across tasks, and the worker-side session of a task.
//! - [`pool`]: the static pool of homogeneous query nodes, member probing,
//!   and the worker resolution and connections distributed plans use.
//! - [`worker`]: the node's worker endpoint, which runs distributed tasks for
//!   every member's queries.
//! - [`catalog`]: the SQL catalog over the store registries, with
//!   query-scoped version bindings.
//! - [`sql`]: read-only statement validation and typed parameters.
//! - [`functions`]: the engine's replacements for DataFusion functions with
//!   defects in the DataFusion version it runs.
//! - [`cost`]: estimates of what plan nodes produce, which the optimizer
//!   chooses join build sides from.
//! - [`engine`]: per-query sessions, planning and local execution.
//! - [`service`]: the in-process `QueryService`: submission, admission,
//!   routing between the `single` and `streaming` backends, deadlines,
//!   cancellation and single-consumption results, on a dedicated query
//!   runtime.
//! - [`scales`]: staged execution: the intermediate storage of stage
//!   outputs, the task head that writes them and the leaves that read them.
//! - [`result`]: lossless JSON encoding of results.
//! - [`resources`]: the node's shared query memory pool and spill budget,
//!   and the locked spill directories that let a killed server's files be
//!   removed.
//! - [`http`]: the REST adapter (`/api/v1/sql`, `/api/v1/queries/...`).

pub mod catalog;
pub mod codec;
pub mod cost;
pub mod distributed;
pub mod engine;
pub mod error;
pub mod functions;
pub mod history;
pub mod http;
pub mod pool;
pub mod pool_registration;
pub mod resources;
pub mod result;
pub mod scales;
pub mod service;
pub mod source;
pub mod sql;
pub mod telemetry;
pub mod worker;
mod worker_protocol;
mod worker_reservations;
mod worker_series;
