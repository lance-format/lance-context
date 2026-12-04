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

pub mod codec;
pub mod distributed;
pub mod error;
pub mod source;
