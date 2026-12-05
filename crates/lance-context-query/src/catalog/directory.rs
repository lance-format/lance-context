//! The table directory: which tables exist and where their datasets live.

use std::collections::BTreeMap;
use std::fmt;

use async_trait::async_trait;
use datafusion::common::Result;

/// The result type of [`TableDirectory`] methods. Errors should be
/// [`QueryError`](crate::error::QueryError)s converted with `into_datafusion`,
/// such as [`ErrorCode::CatalogUnavailable`](crate::error::ErrorCode) when the
/// registry cannot be read.
pub type DirectoryResult<T> = Result<T>;

/// One registered table: its SQL name within a store kind and the URI of its
/// Lance dataset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectoryEntry {
    pub name: String,
    pub uri: String,
}

/// Names and locations of the tables the engine can query, grouped by store
/// kind. Implementations adapt an authoritative registry; the engine only
/// reads through this interface, and column schemas, fragments and versions
/// come from the datasets themselves.
#[async_trait]
pub trait TableDirectory: fmt::Debug + Send + Sync {
    /// Store kinds, each exposed as one SQL schema.
    fn kinds(&self) -> Vec<String>;

    /// Every table of `kind`, in any order. Used for discovery only.
    async fn list(&self, kind: &str) -> Result<Vec<DirectoryEntry>>;

    /// The table `name` of `kind`, or `None` when it is not registered.
    async fn get(&self, kind: &str, name: &str) -> Result<Option<DirectoryEntry>>;
}

/// A fixed in-memory directory, for tests and fixed deployments.
#[derive(Debug, Clone, Default)]
pub struct StaticDirectory {
    kinds: BTreeMap<String, BTreeMap<String, String>>,
}

impl StaticDirectory {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a kind with no tables.
    pub fn with_kind(mut self, kind: impl Into<String>) -> Self {
        self.kinds.entry(kind.into()).or_default();
        self
    }

    /// Add (or replace) table `name` of `kind`, stored at `uri`.
    pub fn with_table(
        mut self,
        kind: impl Into<String>,
        name: impl Into<String>,
        uri: impl Into<String>,
    ) -> Self {
        self.kinds
            .entry(kind.into())
            .or_default()
            .insert(name.into(), uri.into());
        self
    }
}

#[async_trait]
impl TableDirectory for StaticDirectory {
    fn kinds(&self) -> Vec<String> {
        self.kinds.keys().cloned().collect()
    }

    async fn list(&self, kind: &str) -> Result<Vec<DirectoryEntry>> {
        Ok(self
            .kinds
            .get(kind)
            .map(|tables| {
                tables
                    .iter()
                    .map(|(name, uri)| DirectoryEntry {
                        name: name.clone(),
                        uri: uri.clone(),
                    })
                    .collect()
            })
            .unwrap_or_default())
    }

    async fn get(&self, kind: &str, name: &str) -> Result<Option<DirectoryEntry>> {
        Ok(self
            .kinds
            .get(kind)
            .and_then(|tables| tables.get(name))
            .map(|uri| DirectoryEntry {
                name: name.to_string(),
                uri: uri.clone(),
            }))
    }
}
