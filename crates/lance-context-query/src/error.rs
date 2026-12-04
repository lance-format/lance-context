//! Classified errors raised by the query engine.
//!
//! These errors travel inside [`DataFusionError::External`] so that DataFusion
//! operators can propagate them unchanged. [`SourceError::find`] recovers the
//! classification from an arbitrary DataFusion error chain.

use datafusion::error::DataFusionError;

/// A failure to read the exact source data a query was bound to.
///
/// A query never substitutes another version, skips a fragment, or retries
/// against the latest snapshot after one of these errors.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SourceError {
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
    /// Wrap this error for propagation through DataFusion.
    pub fn into_datafusion(self) -> DataFusionError {
        DataFusionError::External(Box::new(self))
    }

    /// Find a [`SourceError`] anywhere in a DataFusion error chain.
    pub fn find(error: &DataFusionError) -> Option<&SourceError> {
        let mut current: &(dyn std::error::Error + 'static) = error;
        loop {
            if let Some(found) = current.downcast_ref::<SourceError>() {
                return Some(found);
            }
            if let Some(DataFusionError::External(inner)) =
                current.downcast_ref::<DataFusionError>()
            {
                if let Some(found) = inner.downcast_ref::<SourceError>() {
                    return Some(found);
                }
            }
            if let Some(DataFusionError::Shared(inner)) = current.downcast_ref::<DataFusionError>()
            {
                current = inner.as_ref();
                continue;
            }
            if let Some(DataFusionError::Context(_, inner)) =
                current.downcast_ref::<DataFusionError>()
            {
                current = inner.as_ref();
                continue;
            }
            current = current.source()?;
        }
    }
}
