//! Execution modes, backends and the routing decision.
//!
//! The decision is made after catalog/version binding and ordinary physical
//! planning, before execution or any distributed rewrite. `auto` is a policy
//! that selects one of the backends; an explicitly requested mode is never
//! silently replaced by another one.

use std::fmt;

use datafusion::execution::SendableRecordBatchStream;

use crate::engine::PreparedQuery;
use crate::error::{ErrorCode, QueryError};

/// The execution mode a request asks for.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    /// Let the node choose a backend.
    #[default]
    Auto,
    /// Local DataFusion execution on the receiving node.
    Single,
    /// Distributed execution with streaming Arrow exchanges between nodes.
    Streaming,
    /// Staged distributed execution with materialized, retryable stages.
    Scales,
}

/// A backend that executes queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    Single,
    Streaming,
    Scales,
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Single => "single",
            Self::Streaming => "streaming",
            Self::Scales => "scales",
        })
    }
}

/// Executes prepared queries in one mode.
pub trait ExecutionBackend: fmt::Debug + Send + Sync {
    fn backend(&self) -> Backend;

    /// Start executing `prepared`, streaming batches in the plan's output
    /// order.
    fn execute(&self, prepared: &PreparedQuery) -> Result<SendableRecordBatchStream, QueryError>;
}

/// Local DataFusion execution.
#[derive(Debug, Default)]
pub struct SingleBackend;

impl ExecutionBackend for SingleBackend {
    fn backend(&self) -> Backend {
        Backend::Single
    }

    fn execute(&self, prepared: &PreparedQuery) -> Result<SendableRecordBatchStream, QueryError> {
        prepared.execute()
    }
}

/// Which mode a query runs in, and why.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct RoutingDecision {
    /// The mode the request asked for.
    pub requested: ExecutionMode,
    /// The backend that runs the query.
    pub mode: Backend,
    pub reason: String,
}

/// Decide where a prepared query runs, given the backends this node has.
pub fn route(
    requested: ExecutionMode,
    _prepared: &PreparedQuery,
    streaming_available: bool,
) -> Result<RoutingDecision, QueryError> {
    let decision = |mode, reason: &str| RoutingDecision {
        requested,
        mode,
        reason: reason.to_string(),
    };
    match requested {
        ExecutionMode::Single => Ok(decision(Backend::Single, "single execution was requested")),
        ExecutionMode::Streaming if streaming_available => Ok(decision(
            Backend::Streaming,
            "streaming execution was requested",
        )),
        ExecutionMode::Streaming => Err(QueryError::new(
            ErrorCode::UnsupportedMode,
            "streaming execution is not available: this node has no distributed worker pool configured",
        )),
        ExecutionMode::Scales => Err(QueryError::new(
            ErrorCode::UnsupportedMode,
            "scales execution is not implemented yet",
        )),
        ExecutionMode::Auto => Ok(decision(
            Backend::Single,
            "auto: no distributed worker pool is configured, so the query runs locally",
        )),
    }
}
