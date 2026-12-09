//! Classified errors raised by the query engine.
//!
//! Engine errors travel inside [`DataFusionError::External`] so that DataFusion
//! operators propagate them unchanged; [`find_error`] recovers them from an
//! arbitrary DataFusion error chain, and [`QueryError::from_datafusion`] maps any
//! failure to a stable [`ErrorCode`].
//!
//! Distributed tasks send their errors to the coordinator as text, which
//! loses the error's type. Errors raised where a task may run are therefore
//! also wrapped in a context that names their code ([`wire_error`]); the
//! classification reads it back on the other side.

use std::error::Error;

use datafusion::error::DataFusionError;

/// Find an error of type `T` in an error chain, following [`Error::source`]
/// and Lance's transparent external-error wrapper.
pub fn find_error<'a, T: Error + 'static>(error: &'a (dyn Error + 'static)) -> Option<&'a T> {
    let mut current = error;
    loop {
        if let Some(found) = current.downcast_ref::<T>() {
            return Some(found);
        }
        // Lance's transparent External variant delegates `source()` to the
        // external error's own source, skipping the external error itself.
        // Its accessor also sees through shared Lance errors.
        if let Some(source) = current
            .downcast_ref::<lance_core::Error>()
            .and_then(lance_core::Error::external_source)
        {
            current = source.as_ref();
        } else {
            current = current.source()?;
        }
    }
}

/// A failure to read the exact source data a query was bound to.
///
/// A query never substitutes another version, skips a fragment, or retries
/// against the latest snapshot after one of these errors.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SourceError {
    /// A registered table's dataset cannot be opened to bind its latest
    /// version.
    #[error("table {table}: dataset {uri} is unavailable: {reason}")]
    DatasetUnavailable {
        table: String,
        uri: String,
        reason: String,
    },
    /// The bound dataset version (or one of its files) can no longer be opened,
    /// for example because storage cleanup removed it.
    #[error("table {table}: version {version} of {uri} is unavailable: {reason}")]
    VersionUnavailable {
        table: String,
        uri: String,
        version: u64,
        reason: String,
    },
    /// The dataset at the bound URI has a different manifest for the bound
    /// version number, for example because the dataset was deleted and
    /// recreated.
    #[error(
        "table {table}: {uri} version {version} does not match the bound manifest \
         (expected manifest timestamp {expected_timestamp_nanos}, found {found_timestamp_nanos})"
    )]
    VersionMismatch {
        table: String,
        uri: String,
        version: u64,
        expected_timestamp_nanos: u128,
        found_timestamp_nanos: u128,
    },
    /// A scan was assigned a fragment that is not part of the bound version.
    #[error("table {table}: fragment {fragment} is not part of {uri} version {version}")]
    MissingFragment {
        table: String,
        uri: String,
        version: u64,
        fragment: u64,
    },
    /// The scan produced data that does not match the bound schema.
    #[error("table {table}: scan returned an unexpected schema: {detail}")]
    SchemaMismatch { table: String, detail: String },
}

impl SourceError {
    /// Wrap this error for propagation through DataFusion, naming its code
    /// for coordinators that receive it from a remote task.
    pub fn into_datafusion(self) -> DataFusionError {
        DataFusionError::Context(
            format!("{WIRE_CONTEXT}{}", ErrorCode::SourceUnavailable.as_str()),
            Box::new(DataFusionError::External(Box::new(self))),
        )
    }

    /// Find a [`SourceError`] anywhere in a DataFusion error chain.
    pub fn find(error: &DataFusionError) -> Option<&SourceError> {
        find_error(error)
    }
}

/// Stable, transport-independent classification of a query failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    /// The request is malformed: options, parameters or version pins.
    InvalidRequest,
    /// The SQL does not parse or plan: syntax, unknown tables, columns or
    /// functions, type errors, unbound parameters.
    InvalidSql,
    /// Valid SQL that this engine or DataFusion does not support.
    UnsupportedSql,
    /// Anything other than one read-only query: writes, DDL, session or
    /// transaction statements, multiple statements.
    StatementNotAllowed,
    /// The query would bind more tables than a query may bind.
    TooManyTables,
    /// The table directory (store registry) could not be read.
    CatalogUnavailable,
    /// Worker membership or this process's registration lease is unavailable.
    PoolUnavailable,
    /// Source data could not be read exactly as bound: a dataset, version,
    /// fragment or file is unavailable or changed.
    SourceUnavailable,
    /// Memory or another resource limit was exceeded.
    ResourcesExhausted,
    /// The query was cancelled.
    Cancelled,
    /// The query's deadline passed.
    DeadlineExceeded,
    /// Execution failed for another reason.
    ExecutionFailed,
    /// An engine invariant was violated.
    Internal,
    /// The requested execution mode is not available on this node.
    UnsupportedMode,
    /// The node is at its query admission limits; retry later.
    Overloaded,
    /// The node is shutting down and accepts no new queries.
    ShuttingDown,
    /// No query with this id is known to its owner.
    QueryNotFound,
    /// The query's handle was reclaimed: its results were not fetched in
    /// time or its deadline passed after it finished; or its replayable
    /// result expired or was deleted.
    QueryExpired,
    /// The query's results were already consumed (or are being streamed to
    /// another request); results are delivered once and never re-executed.
    ResultsConsumed,
    /// Another request is reading the query's results right now.
    ResultsBusy,
    /// The result exceeds the bounded JSON limits; the results remain
    /// available as NDJSON.
    ResultTooLarge,
    /// The process that owned the query is gone (for example it restarted);
    /// its transient state no longer exists.
    OwnerLost,
    /// The query's owner node could not be reached.
    OwnerUnreachable,
    /// An intermediate output of staged execution is missing or damaged;
    /// the task that produced it must run again.
    IntermediateMissing,
    /// The intermediate storage of staged execution could not be read or
    /// written; the task may run again.
    IntermediateUnavailable,
    /// Configured diagnostic history could not be durably recorded or read.
    HistoryUnavailable,
}

impl ErrorCode {
    /// The `snake_case` name used on the wire.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InvalidRequest => "invalid_request",
            Self::InvalidSql => "invalid_sql",
            Self::UnsupportedSql => "unsupported_sql",
            Self::StatementNotAllowed => "statement_not_allowed",
            Self::TooManyTables => "too_many_tables",
            Self::CatalogUnavailable => "catalog_unavailable",
            Self::PoolUnavailable => "pool_unavailable",
            Self::SourceUnavailable => "source_unavailable",
            Self::ResourcesExhausted => "resources_exhausted",
            Self::Cancelled => "cancelled",
            Self::DeadlineExceeded => "deadline_exceeded",
            Self::ExecutionFailed => "execution_failed",
            Self::Internal => "internal",
            Self::UnsupportedMode => "unsupported_mode",
            Self::Overloaded => "overloaded",
            Self::ShuttingDown => "shutting_down",
            Self::QueryNotFound => "query_not_found",
            Self::QueryExpired => "query_expired",
            Self::ResultsConsumed => "results_consumed",
            Self::ResultsBusy => "results_busy",
            Self::ResultTooLarge => "result_too_large",
            Self::OwnerLost => "owner_lost",
            Self::OwnerUnreachable => "owner_unreachable",
            Self::IntermediateMissing => "intermediate_missing",
            Self::IntermediateUnavailable => "intermediate_unavailable",
            Self::HistoryUnavailable => "history_unavailable",
        }
    }

    /// The code named by its wire name.
    pub fn from_wire(name: &str) -> Option<Self> {
        serde_json::from_value(serde_json::Value::String(name.to_string())).ok()
    }
}

/// Prefix of the context [`wire_error`] wraps errors in.
const WIRE_CONTEXT: &str = "lance-context-query error ";

/// Wrap a classified error so that its code survives a trip from a remote
/// task to the coordinator (which only receives the error's text and
/// contexts).
pub fn wire_error(error: QueryError) -> DataFusionError {
    DataFusionError::Context(
        format!("{WIRE_CONTEXT}{}", error.code.as_str()),
        Box::new(error.into_datafusion()),
    )
}

/// The code and message of an error [`wire_error`] wrapped, possibly after
/// it crossed the network as text.
fn from_wire(error: &DataFusionError) -> Option<QueryError> {
    match error {
        DataFusionError::Context(context, inner) => {
            if let Some(code) = context
                .strip_prefix(WIRE_CONTEXT)
                .and_then(ErrorCode::from_wire)
            {
                // The message without DataFusion's prefix (`External error: `).
                return Some(QueryError::new(code, root(inner).message().into_owned()));
            }
            from_wire(inner)
        }
        DataFusionError::Diagnostic(_, inner) => from_wire(inner),
        DataFusionError::Shared(inner) => from_wire(inner),
        DataFusionError::Collection(errors) => errors.iter().find_map(from_wire),
        _ => None,
    }
}

/// A classified query failure.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct QueryError {
    pub code: ErrorCode,
    pub message: String,
}

impl QueryError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::InvalidRequest, message)
    }

    pub fn not_allowed(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::StatementNotAllowed, message)
    }

    /// Wrap this error for propagation through DataFusion.
    pub fn into_datafusion(self) -> DataFusionError {
        DataFusionError::External(Box::new(self))
    }

    /// Classify any DataFusion failure, keeping its message.
    pub fn from_datafusion(error: &DataFusionError) -> Self {
        if let Some(query) = find_error::<QueryError>(error) {
            return query.clone();
        }
        if let Some(wired) = from_wire(error) {
            return wired;
        }
        if let Some(source) = find_error::<SourceError>(error) {
            return Self::new(ErrorCode::SourceUnavailable, source.to_string());
        }
        let code = match root(error) {
            DataFusionError::SQL(..)
            | DataFusionError::Plan(_)
            | DataFusionError::SchemaError(..) => ErrorCode::InvalidSql,
            DataFusionError::NotImplemented(_) => ErrorCode::UnsupportedSql,
            DataFusionError::ResourcesExhausted(_) => ErrorCode::ResourcesExhausted,
            DataFusionError::Configuration(_) => ErrorCode::InvalidRequest,
            DataFusionError::Internal(_) => ErrorCode::Internal,
            _ => ErrorCode::ExecutionFailed,
        };
        Self::new(code, error.to_string())
    }
}

impl From<DataFusionError> for QueryError {
    fn from(error: DataFusionError) -> Self {
        Self::from_datafusion(&error)
    }
}

/// The innermost DataFusion error behind context and sharing wrappers.
fn root(error: &DataFusionError) -> &DataFusionError {
    match error {
        DataFusionError::Context(_, inner) | DataFusionError::Diagnostic(_, inner) => root(inner),
        DataFusionError::Shared(inner) => root(inner),
        DataFusionError::Collection(errors) => errors.first().map(root).unwrap_or(error),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_names_match_serialization() {
        for code in [
            ErrorCode::InvalidRequest,
            ErrorCode::InvalidSql,
            ErrorCode::UnsupportedSql,
            ErrorCode::StatementNotAllowed,
            ErrorCode::TooManyTables,
            ErrorCode::CatalogUnavailable,
            ErrorCode::PoolUnavailable,
            ErrorCode::SourceUnavailable,
            ErrorCode::ResourcesExhausted,
            ErrorCode::Cancelled,
            ErrorCode::DeadlineExceeded,
            ErrorCode::ExecutionFailed,
            ErrorCode::Internal,
            ErrorCode::UnsupportedMode,
            ErrorCode::Overloaded,
            ErrorCode::ShuttingDown,
            ErrorCode::QueryNotFound,
            ErrorCode::QueryExpired,
            ErrorCode::ResultsConsumed,
            ErrorCode::ResultsBusy,
            ErrorCode::ResultTooLarge,
            ErrorCode::OwnerLost,
            ErrorCode::OwnerUnreachable,
            ErrorCode::IntermediateMissing,
            ErrorCode::IntermediateUnavailable,
        ] {
            assert_eq!(serde_json::to_value(code).unwrap(), code.as_str());
            assert_eq!(ErrorCode::from_wire(code.as_str()), Some(code));
        }
        assert_eq!(ErrorCode::from_wire("nonsense"), None);
    }

    #[test]
    fn codes_survive_errors_sent_as_text() {
        let error = QueryError::new(ErrorCode::IntermediateMissing, "object p3 is gone");
        let local = wire_error(error.clone());
        assert_eq!(QueryError::from_datafusion(&local), error);
        // What a coordinator receives from a remote task: the contexts, and
        // every other error as its text only.
        fn as_text(error: &DataFusionError) -> DataFusionError {
            match error {
                DataFusionError::Context(context, inner) => {
                    DataFusionError::Context(context.clone(), Box::new(as_text(inner)))
                }
                other => DataFusionError::Execution(other.to_string()),
            }
        }
        let remote = DataFusionError::Context("reading stage 2".into(), Box::new(as_text(&local)));
        assert!(find_error::<QueryError>(&remote).is_none());
        let classified = QueryError::from_datafusion(&remote);
        assert_eq!(classified.code, ErrorCode::IntermediateMissing);
        assert!(
            classified.message.contains("object p3 is gone"),
            "{classified:?}"
        );
        // Unwrapped errors keep the ordinary classification.
        assert_eq!(
            QueryError::from_datafusion(&DataFusionError::Execution("boom".into())).code,
            ErrorCode::ExecutionFailed
        );
    }

    #[test]
    fn classification_sees_through_wrappers() {
        let source = SourceError::MissingFragment {
            table: "lance.generic.t".into(),
            uri: "memory://t".into(),
            version: 3,
            fragment: 9,
        };
        let wrapped = DataFusionError::Context(
            "scanning".into(),
            Box::new(DataFusionError::Shared(std::sync::Arc::new(
                source.clone().into_datafusion(),
            ))),
        );
        let error = QueryError::from_datafusion(&wrapped);
        assert_eq!(error.code, ErrorCode::SourceUnavailable);
        assert_eq!(error.message, source.to_string());
        assert_eq!(SourceError::find(&wrapped), Some(&source));

        let limit = QueryError::new(ErrorCode::TooManyTables, "too many").into_datafusion();
        assert_eq!(
            QueryError::from_datafusion(&DataFusionError::Collection(vec![limit])).code,
            ErrorCode::TooManyTables
        );
        let not_implemented = DataFusionError::Context(
            "planning".into(),
            Box::new(DataFusionError::NotImplemented("PIVOT".into())),
        );
        assert_eq!(
            QueryError::from_datafusion(&not_implemented).code,
            ErrorCode::UnsupportedSql
        );
    }

    #[test]
    fn query_errors_survive_transparent_and_shared_lance_wrappers() {
        let expected = QueryError::new(ErrorCode::ResourcesExhausted, "native admission refused");
        let native = lance_core::Error::external(Box::new(expected.clone()));
        let shared = lance_core::Error::Shared {
            source: std::sync::Arc::new(native),
        };
        let error = DataFusionError::Context(
            "decoding a scan".into(),
            Box::new(DataFusionError::External(Box::new(shared))),
        );
        assert_eq!(QueryError::from_datafusion(&error), expected);
    }
}
