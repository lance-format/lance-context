//! DataFusion catalog and schema providers over the table directory.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, RwLock};

use async_trait::async_trait;
use datafusion::catalog::{CatalogProvider, SchemaProvider, TableProvider};
use datafusion::common::Result;
use datafusion::logical_expr::TableType;

use super::bindings::{QueryBindings, TableKey};
use super::directory::TableDirectory;
use crate::source::{DatasetOpener, LanceSqlTableProvider, ScanConfig};

/// The table names that discovery queries (`SHOW TABLES`, `SHOW COLUMNS`,
/// `information_schema`) see in one query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ListingScope {
    /// Every registered table of every kind.
    All,
    /// Only these tables, when registered.
    Tables(Vec<TableKey>),
}

/// State shared by the schemas of one query's catalog.
struct CatalogContext {
    directory: Arc<dyn TableDirectory>,
    opener: Arc<dyn DatasetOpener>,
    bindings: Arc<QueryBindings>,
    scan: ScanConfig,
}

/// The SQL catalog seen by one query: one schema per store kind.
///
/// A catalog is created for each query, so its bindings and discovery listing
/// are query-scoped. The directory remains the authority for which tables
/// exist and the datasets for their schemas and versions.
pub struct LanceCatalog {
    name: String,
    schemas: BTreeMap<String, Arc<LanceSchema>>,
}

impl fmt::Debug for LanceCatalog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LanceCatalog")
            .field("name", &self.name)
            .field("schemas", &self.schemas.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl LanceCatalog {
    pub fn new(
        name: impl Into<String>,
        directory: Arc<dyn TableDirectory>,
        opener: Arc<dyn DatasetOpener>,
        bindings: Arc<QueryBindings>,
        scan: ScanConfig,
    ) -> Self {
        let name = name.into();
        let kinds = directory.kinds();
        let context = Arc::new(CatalogContext {
            directory,
            opener,
            bindings,
            scan,
        });
        let schemas = kinds
            .into_iter()
            .map(|kind| {
                let schema = LanceSchema {
                    catalog: name.clone(),
                    kind: kind.clone(),
                    context: Arc::clone(&context),
                    listing: RwLock::new(None),
                };
                (kind, Arc::new(schema))
            })
            .collect();
        Self { name, schemas }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether `kind` is one of this catalog's schemas.
    pub fn has_schema(&self, kind: &str) -> bool {
        self.schemas.contains_key(kind)
    }

    /// Load the table names that discovery queries see, for this query only.
    pub async fn load_listing(&self, scope: &ListingScope) -> Result<()> {
        for (kind, schema) in &self.schemas {
            let directory = &schema.context.directory;
            let names: BTreeSet<String> = match scope {
                ListingScope::All => directory
                    .list(kind)
                    .await?
                    .into_iter()
                    .map(|entry| entry.name)
                    .collect(),
                ListingScope::Tables(tables) => {
                    let mut names = BTreeSet::new();
                    for table in tables
                        .iter()
                        .filter(|t| t.catalog == self.name && &t.schema == kind)
                    {
                        if directory.get(kind, &table.table).await?.is_some() {
                            names.insert(table.table.clone());
                        }
                    }
                    names
                }
            };
            *schema
                .listing
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(names);
        }
        Ok(())
    }
}

impl CatalogProvider for LanceCatalog {
    fn schema_names(&self) -> Vec<String> {
        self.schemas.keys().cloned().collect()
    }

    fn schema(&self, name: &str) -> Option<Arc<dyn SchemaProvider>> {
        self.schemas
            .get(name)
            .map(|schema| Arc::clone(schema) as Arc<dyn SchemaProvider>)
    }
}

/// The tables of one store kind.
pub struct LanceSchema {
    catalog: String,
    kind: String,
    context: Arc<CatalogContext>,
    /// Table names for discovery, loaded only for queries that need them.
    listing: RwLock<Option<BTreeSet<String>>>,
}

impl fmt::Debug for LanceSchema {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LanceSchema")
            .field("catalog", &self.catalog)
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}

impl LanceSchema {
    fn listed(&self, name: &str) -> Option<bool> {
        self.listing
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .map(|names| names.contains(name))
    }
}

#[async_trait]
impl SchemaProvider for LanceSchema {
    fn table_names(&self) -> Vec<String> {
        self.listing
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .map(|names| names.iter().cloned().collect())
            .unwrap_or_default()
    }

    async fn table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        let key = TableKey::new(&self.catalog, &self.kind, name);
        let context = &self.context;
        let kind = &self.kind;
        let display = key.sql_name();
        let provider = context
            .bindings
            .get_or_bind(key, |pin| async move {
                let Some(entry) = context.directory.get(kind, name).await? else {
                    return Ok(None);
                };
                let bound = context.opener.bind(&display, &entry.uri, pin).await?;
                Ok(Some(Arc::new(LanceSqlTableProvider::new(
                    display,
                    bound,
                    Arc::clone(&context.opener),
                    context.scan.clone(),
                ))))
            })
            .await?;
        Ok(provider.map(|provider| provider as Arc<dyn TableProvider>))
    }

    async fn table_type(&self, name: &str) -> Result<Option<TableType>> {
        // Registered tables are base tables; answer without opening datasets.
        if self.listed(name) == Some(true) {
            return Ok(Some(TableType::Base));
        }
        Ok(self
            .context
            .directory
            .get(&self.kind, name)
            .await?
            .map(|_| TableType::Base))
    }

    fn table_exist(&self, name: &str) -> bool {
        self.listed(name) == Some(true)
    }
}
