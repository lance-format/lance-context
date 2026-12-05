//! Query-scoped table bindings.
//!
//! Each table a query references is bound to one dataset version the first
//! time the query resolves it. Every later reference in the same query
//! (aliases, repeated references, self-joins, subqueries) reuses that binding.
//! A multi-table query carries one version per table; this is a version vector,
//! not a cross-table transaction snapshot.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::future::Future;
use std::sync::Arc;

use datafusion::common::{Result, TableReference};
use tokio::sync::Mutex;

use crate::error::{ErrorCode, QueryError};
use crate::source::LanceSqlTableProvider;

/// A fully qualified SQL table name.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TableKey {
    pub catalog: String,
    pub schema: String,
    pub table: String,
}

impl TableKey {
    pub fn new(
        catalog: impl Into<String>,
        schema: impl Into<String>,
        table: impl Into<String>,
    ) -> Self {
        Self {
            catalog: catalog.into(),
            schema: schema.into(),
            table: table.into(),
        }
    }

    /// The SQL name, with identifiers quoted where SQL requires it.
    pub fn sql_name(&self) -> String {
        TableReference::full(
            self.catalog.as_str(),
            self.schema.as_str(),
            self.table.as_str(),
        )
        .to_quoted_string()
    }
}

impl fmt::Display for TableKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.sql_name())
    }
}

/// The dataset version one table is bound to in one query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableBinding {
    pub table: TableKey,
    pub uri: String,
    pub version: u64,
    pub manifest_timestamp_nanos: u128,
    /// Whether the request pinned this version; otherwise it was the latest
    /// committed version when the query bound the table.
    pub pinned: bool,
}

struct Bound {
    provider: Arc<LanceSqlTableProvider>,
    pinned: bool,
}

/// The tables one query has bound so far, plus the versions its request pins.
pub struct QueryBindings {
    pins: HashMap<TableKey, u64>,
    max_tables: usize,
    bound: Mutex<BTreeMap<TableKey, Bound>>,
}

impl fmt::Debug for QueryBindings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QueryBindings")
            .field("pins", &self.pins)
            .field("max_tables", &self.max_tables)
            .finish_non_exhaustive()
    }
}

impl QueryBindings {
    /// `pins` fixes versions for some tables; a query may bind at most
    /// `max_tables` tables.
    pub fn new(pins: HashMap<TableKey, u64>, max_tables: usize) -> Self {
        Self {
            pins,
            max_tables,
            bound: Mutex::new(BTreeMap::new()),
        }
    }

    /// The version the request pins for `table`, if any.
    pub fn pin(&self, table: &TableKey) -> Option<u64> {
        self.pins.get(table).copied()
    }

    /// The provider bound to `table`, binding it with `bind` on first use.
    ///
    /// `bind` receives the pinned version (if any) and returns `None` when the
    /// table does not exist. Resolution is serialized per query, so concurrent
    /// references to one table never bind two versions.
    pub async fn get_or_bind<F, Fut>(
        &self,
        table: TableKey,
        bind: F,
    ) -> Result<Option<Arc<LanceSqlTableProvider>>>
    where
        F: FnOnce(Option<u64>) -> Fut,
        Fut: Future<Output = Result<Option<Arc<LanceSqlTableProvider>>>>,
    {
        let mut bound = self.bound.lock().await;
        if let Some(existing) = bound.get(&table) {
            return Ok(Some(Arc::clone(&existing.provider)));
        }
        if bound.len() >= self.max_tables {
            return Err(QueryError::new(
                ErrorCode::TooManyTables,
                format!(
                    "binding {table} would exceed the limit of {} tables per query",
                    self.max_tables
                ),
            )
            .into_datafusion());
        }
        let pin = self.pin(&table);
        let provider = bind(pin).await?;
        if let Some(provider) = &provider {
            bound.insert(
                table,
                Bound {
                    provider: Arc::clone(provider),
                    pinned: pin.is_some(),
                },
            );
        }
        Ok(provider)
    }

    /// Pinned tables that the query has not bound, ordered by name.
    pub async fn unused_pins(&self) -> Vec<TableKey> {
        let bound = self.bound.lock().await;
        let mut unused: Vec<_> = self
            .pins
            .keys()
            .filter(|table| !bound.contains_key(*table))
            .cloned()
            .collect();
        unused.sort();
        unused
    }

    /// Every binding made so far, ordered by table name.
    pub async fn bindings(&self) -> Vec<TableBinding> {
        self.bound
            .lock()
            .await
            .iter()
            .map(|(table, bound)| {
                let reference = &bound.provider.bound().reference;
                TableBinding {
                    table: table.clone(),
                    uri: reference.uri.clone(),
                    version: reference.version,
                    manifest_timestamp_nanos: reference.manifest_timestamp_nanos,
                    pinned: bound.pinned,
                }
            })
            .collect()
    }
}
