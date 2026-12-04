//! A TPC-H fixture: the eight tables written as Lance datasets, committed,
//! registered for SQL and described by a manifest.
//!
//! Each table is written in parts generated in parallel. Every part becomes
//! one fragment (in part order, so `orders` and `lineitem` stay ordered by
//! order key), and all parts are committed together: an empty version 1
//! creates the table and version 2 holds every row. The manifest records
//! the generator, layout, versions and sizes, and is what a benchmark run
//! pins its queries to.
//!
//! Tables are registered in the `generic` store registry of a server's data
//! directory (`<data-dir>/_registry.generic.lance`), so a server started on
//! that directory, or already running on it, resolves `lineitem` and the
//! other unqualified names under its default schema. Registering replaces
//! existing entries of the same names: one TPC-H fixture per data directory
//! is visible at a time.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context as _};
use arrow_array::{RecordBatch, RecordBatchIterator};
use futures::{StreamExt, TryStreamExt};
use lance::dataset::statistics::DatasetStatisticsExt;
use lance::dataset::transaction::Transaction;
use lance::dataset::{CommitBuilder, Dataset, InsertBuilder, WriteMode, WriteParams};
use lance::io::{ObjectStoreParams, StorageOptionsAccessor};
use lance_context_core::{join_uri, RolloutRegistry};
use lance_file::version::LanceFileVersion;
use serde::{Deserialize, Serialize};

use crate::generate;
use crate::schema::Table;

/// The store kind the tables are registered under: the SQL schema that
/// resolves them.
pub const REGISTRY_KIND: &str = "generic";

/// How to generate and lay out a fixture.
#[derive(Debug, Clone)]
pub struct FixtureOptions {
    pub scale_factor: f64,
    /// The server data directory (local path or object-store URI) whose
    /// registry the tables are registered in.
    pub data_dir: String,
    /// Where the tables are written; `<data-dir>/tpch/sf<scale factor>` when
    /// `None`.
    pub location: Option<String>,
    /// Rows per part, and so per fragment, of the tables that can be split.
    pub rows_per_fragment: usize,
    /// Rows per generated record batch.
    pub batch_rows: usize,
    /// Parts generated and written at once.
    pub concurrency: usize,
    /// Lance file format version (`2.0`, `2.1`, `stable`, ...); Lance's
    /// default when `None`.
    pub data_storage_version: Option<String>,
    /// Object-store options (credentials, endpoint) for `data_dir` and
    /// `location`.
    pub storage_options: HashMap<String, String>,
    /// Replace tables that already exist instead of failing.
    pub overwrite: bool,
    /// Register the tables in the data directory's registry.
    pub register: bool,
}

impl FixtureOptions {
    pub fn new(data_dir: impl Into<String>, scale_factor: f64) -> Self {
        Self {
            scale_factor,
            data_dir: data_dir.into(),
            location: None,
            rows_per_fragment: 1 << 20,
            batch_rows: 8_192,
            concurrency: std::thread::available_parallelism().map_or(4, |n| n.get().min(16)),
            data_storage_version: None,
            storage_options: HashMap::new(),
            overwrite: false,
            register: true,
        }
    }

    /// Where the tables are written.
    pub fn location(&self) -> String {
        self.location.clone().unwrap_or_else(|| {
            join_uri(
                &join_uri(&self.data_dir, "tpch"),
                &format!("sf{}", self.scale_factor),
            )
        })
    }

    /// Parts `table` is generated in.
    pub fn parts(&self, table: Table) -> i32 {
        if !table.splittable() {
            return 1;
        }
        let rows = table.estimated_rows(self.scale_factor) as usize;
        rows.div_ceil(self.rows_per_fragment.max(1))
            .clamp(1, i32::MAX as usize) as i32
    }

    fn storage_options(&self) -> Option<HashMap<String, String>> {
        (!self.storage_options.is_empty()).then(|| self.storage_options.clone())
    }

    fn write_params(&self, mode: WriteMode) -> anyhow::Result<WriteParams> {
        let data_storage_version = self
            .data_storage_version
            .as_deref()
            .map(str::parse::<LanceFileVersion>)
            .transpose()
            .context("unknown Lance data storage version")?;
        Ok(WriteParams {
            mode,
            // A part is one fragment: parts of tables that cannot be split
            // exactly (lineitem follows orders) run slightly over.
            max_rows_per_file: self.rows_per_fragment.saturating_mul(2).max(1),
            data_storage_version,
            store_params: self.storage_options().map(|options| ObjectStoreParams {
                storage_options_accessor: Some(Arc::new(
                    StorageOptionsAccessor::with_static_options(options),
                )),
                ..Default::default()
            }),
            ..Default::default()
        })
    }
}

/// What a fixture holds and how it was made.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// Version of this manifest's format.
    pub format: u32,
    pub tool: Tool,
    pub generator: Generator,
    pub data_dir: String,
    pub location: String,
    /// The registry the tables were registered in, if they were.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registry: Option<Registry>,
    pub layout: Layout,
    pub tables: Vec<TableInfo>,
    /// RFC 3339.
    pub created_at: String,
    pub seconds: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tool {
    pub name: String,
    pub version: String,
}

/// The data generator. `tpchgen` is deterministic: the same version and
/// scale factor always produce the same rows (dbgen's fixed seeds).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Generator {
    pub name: String,
    pub version: String,
    pub scale_factor: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Registry {
    pub uri: String,
    pub kind: String,
}

/// How the tables are stored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Layout {
    pub rows_per_fragment: usize,
    pub batch_rows: usize,
    /// The Lance file format version the tables were written with.
    pub data_storage_version: String,
    /// Row order within and across fragments.
    pub order: String,
    pub compression: String,
    pub indexes: Vec<String>,
}

/// One table of a fixture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableInfo {
    pub name: String,
    pub uri: String,
    /// The committed version holding the rows.
    pub version: u64,
    pub rows: u64,
    pub fragments: usize,
    pub parts: i32,
    /// Stored bytes of all columns.
    pub bytes: u64,
    pub columns: Vec<ColumnInfo>,
    /// Generating, writing and committing the table.
    pub seconds: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnInfo {
    pub name: String,
    pub data_type: String,
    pub bytes: u64,
}

impl Manifest {
    /// The current manifest format.
    pub const FORMAT: u32 = 1;

    pub fn table(&self, name: &str) -> Option<&TableInfo> {
        self.tables.iter().find(|table| table.name == name)
    }

    /// The tables' versions, for pinning the queries that read them.
    pub fn versions(&self) -> HashMap<String, u64> {
        self.tables
            .iter()
            .map(|table| (table.name.clone(), table.version))
            .collect()
    }

    pub fn read(path: &std::path::Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("cannot read the manifest {}", path.display()))?;
        let manifest: Manifest = serde_json::from_str(&text)
            .with_context(|| format!("{} is not a TPC-H manifest", path.display()))?;
        if manifest.format != Self::FORMAT {
            bail!(
                "{} has manifest format {}, this tool reads {}",
                path.display(),
                manifest.format,
                Self::FORMAT
            );
        }
        Ok(manifest)
    }
}

/// Generate, write and (unless disabled) register every table.
pub async fn generate(options: &FixtureOptions) -> anyhow::Result<Manifest> {
    if options.scale_factor.is_nan() || options.scale_factor <= 0.0 {
        bail!("the scale factor must be positive");
    }
    if options.batch_rows == 0 || options.rows_per_fragment == 0 || options.concurrency == 0 {
        bail!("batch rows, rows per fragment and concurrency must be positive");
    }
    lance_context_core::create_local_dir_if_needed(&options.data_dir)
        .with_context(|| format!("cannot create {}", options.data_dir))?;
    let started = Instant::now();
    let created_at = chrono::Utc::now().to_rfc3339();
    let location = options.location();
    let mut tables = Vec::new();
    for table in Table::ALL {
        tables.push(write_table(options, &location, table).await?);
    }
    let data_storage_version = match tables.first() {
        Some(first) => {
            let dataset = open(options, &first.uri).await?;
            dataset.manifest().data_storage_format.version.to_string()
        }
        None => String::new(),
    };
    let registry = if options.register {
        Some(register(options, &tables).await?)
    } else {
        None
    };
    Ok(Manifest {
        format: Manifest::FORMAT,
        tool: Tool {
            name: env!("CARGO_PKG_NAME").to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        },
        generator: Generator {
            name: "tpchgen".to_string(),
            version: GENERATOR_VERSION.to_string(),
            scale_factor: options.scale_factor,
        },
        data_dir: options.data_dir.clone(),
        location,
        registry,
        layout: Layout {
            rows_per_fragment: options.rows_per_fragment,
            batch_rows: options.batch_rows,
            data_storage_version,
            order: "generator order: each table by its key (partsupp by part key, lineitem by \
                    order key); one fragment per part, in part order"
                .to_string(),
            compression: "Lance defaults".to_string(),
            indexes: Vec::new(),
        },
        tables,
        created_at,
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// The `tpchgen` version the rows come from; `Cargo.toml` pins it exactly.
pub const GENERATOR_VERSION: &str = "4.0.0";

async fn open(options: &FixtureOptions, uri: &str) -> anyhow::Result<Dataset> {
    let builder = lance::dataset::builder::DatasetBuilder::from_uri(uri);
    let builder = match options.storage_options() {
        Some(storage) => builder.with_storage_options(storage),
        None => builder,
    };
    builder
        .load()
        .await
        .with_context(|| format!("cannot open {uri}"))
}

async fn write_table(
    options: &FixtureOptions,
    location: &str,
    table: Table,
) -> anyhow::Result<TableInfo> {
    let started = Instant::now();
    let uri = join_uri(location, &format!("{}.lance", table.name()));
    let schema = table.schema();
    // Version 1: the empty table, so every part can be written against it.
    let mode = if options.overwrite {
        WriteMode::Overwrite
    } else {
        WriteMode::Create
    };
    let empty = RecordBatchIterator::new(
        vec![Ok(RecordBatch::new_empty(Arc::clone(&schema)))],
        Arc::clone(&schema),
    );
    let created = Dataset::write(empty, uri.as_str(), Some(options.write_params(mode)?))
        .await
        .with_context(|| {
            format!("cannot create {uri} (pass --overwrite to replace an existing table)")
        })?;
    let created = Arc::new(created);
    let parts = options.parts(table);
    let append = options.write_params(WriteMode::Append)?;
    let mut written: Vec<(i32, Transaction)> = futures::stream::iter(1..=parts)
        .map(|part| {
            let created = Arc::clone(&created);
            let append = &append;
            async move {
                let (scale_factor, batch_rows) = (options.scale_factor, options.batch_rows);
                let batches = tokio::task::spawn_blocking(move || {
                    generate::batches(table, scale_factor, part, parts, batch_rows)
                        .collect::<Vec<_>>()
                })
                .await
                .context("the generator panicked")?;
                if batches.is_empty() {
                    return Ok(None);
                }
                let transaction = InsertBuilder::new(created)
                    .with_params(append)
                    .execute_uncommitted(batches)
                    .await
                    .with_context(|| format!("cannot write part {part} of {table}"))?;
                anyhow::Ok(Some((part, transaction)))
            }
        })
        .buffer_unordered(options.concurrency)
        .try_filter_map(|written| async move { Ok(written) })
        .try_collect()
        .await?;
    written.sort_by_key(|(part, _)| *part);
    let transactions: Vec<Transaction> = written.into_iter().map(|(_, txn)| txn).collect();
    let committed = CommitBuilder::new(Arc::clone(&created))
        .execute_batch(transactions)
        .await
        .with_context(|| format!("cannot commit {table}"))?
        .dataset;
    let committed = Arc::new(committed);
    let rows = committed.count_rows(None).await? as u64;
    let stats = committed.calculate_data_stats().await?;
    let bytes_of: HashMap<u32, u64> = stats
        .fields
        .iter()
        .map(|field| (field.id, field.bytes_on_disk))
        .collect();
    let columns: Vec<ColumnInfo> = committed
        .schema()
        .fields
        .iter()
        .map(|field| ColumnInfo {
            name: field.name.clone(),
            data_type: field.data_type().to_string(),
            bytes: bytes_of.get(&(field.id as u32)).copied().unwrap_or(0),
        })
        .collect();
    Ok(TableInfo {
        name: table.name().to_string(),
        uri,
        version: committed.version().version,
        rows,
        fragments: committed.count_fragments(),
        parts,
        bytes: columns.iter().map(|column| column.bytes).sum(),
        columns,
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// Register `tables` in the data directory's `generic` registry.
async fn register(options: &FixtureOptions, tables: &[TableInfo]) -> anyhow::Result<Registry> {
    let uri = join_uri(
        &options.data_dir,
        &format!("_registry.{REGISTRY_KIND}.lance"),
    );
    let mut registry = RolloutRegistry::open_or_create(&uri, options.storage_options())
        .await
        .with_context(|| format!("cannot open the registry {uri}"))?;
    for table in tables {
        registry
            .upsert(&table.name, &table.uri)
            .await
            .with_context(|| format!("cannot register {} in {uri}", table.name))?;
    }
    Ok(Registry {
        uri,
        kind: REGISTRY_KIND.to_string(),
    })
}
