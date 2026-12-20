//! Query-scoped Lance dataset version bindings.
//!
//! A query binds every referenced table to one committed dataset version. The
//! binding travels to workers as a [`VersionRef`]; every node opens exactly that
//! version with its own storage configuration, and rejects a dataset whose
//! manifest differs from the one the coordinator bound.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use arrow_schema::{Schema, SchemaRef};
use async_trait::async_trait;
use datafusion::common::Result;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::scanner::get_default_io_buffer_size_override;
use lance::io::ObjectStoreRegistry;
use lance::session::Session;
use lance::Dataset;

use crate::error::{find_error, wire_error, QueryError, SourceError};
use crate::resources::{
    default_native_memory_limit, default_scan_io_buffer_bytes, LanceNativeMemoryPool,
};

/// One committed Lance dataset version selected for a query.
///
/// The URI is the registry's authoritative location; it carries no
/// credentials. The manifest timestamp distinguishes a version number that a
/// recreated dataset at the same URI might reuse.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VersionRef {
    pub uri: String,
    pub version: u64,
    pub manifest_timestamp_nanos: u128,
}

impl VersionRef {
    /// The reference for an opened dataset handle, using `uri` as the location.
    pub fn for_dataset(uri: impl Into<String>, dataset: &Dataset) -> Self {
        let manifest = dataset.manifest();
        Self {
            uri: uri.into(),
            version: manifest.version,
            manifest_timestamp_nanos: manifest.timestamp_nanos,
        }
    }

    /// Fail unless `dataset` is exactly this version.
    pub fn verify(&self, table: &str, dataset: &Dataset) -> Result<()> {
        let manifest = dataset.manifest();
        if manifest.version != self.version {
            return Err(SourceError::VersionUnavailable {
                table: table.to_string(),
                uri: self.uri.clone(),
                version: self.version,
                reason: format!("storage returned version {}", manifest.version),
            }
            .into_datafusion());
        }
        if manifest.timestamp_nanos != self.manifest_timestamp_nanos {
            return Err(SourceError::VersionMismatch {
                table: table.to_string(),
                uri: self.uri.clone(),
                version: self.version,
                expected_timestamp_nanos: self.manifest_timestamp_nanos,
                found_timestamp_nanos: manifest.timestamp_nanos,
            }
            .into_datafusion());
        }
        Ok(())
    }
}

impl fmt::Display for VersionRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@v{}", self.uri, self.version)
    }
}

/// A dataset version bound on the planning node, with its opened handle.
#[derive(Debug, Clone)]
pub struct BoundDataset {
    pub reference: VersionRef,
    pub dataset: Arc<Dataset>,
    /// Arrow schema of the bound version's user columns.
    pub schema: SchemaRef,
}

impl BoundDataset {
    /// Bind an opened dataset handle located at `uri`.
    pub fn new(uri: impl Into<String>, dataset: Arc<Dataset>) -> Self {
        let reference = VersionRef::for_dataset(uri, &dataset);
        let schema = Arc::new(Schema::from(dataset.schema()));
        Self {
            reference,
            dataset,
            schema,
        }
    }
}

/// Opens exact dataset versions with this node's storage configuration.
///
/// Implementations must never substitute another version: a missing or
/// different version is an error.
#[async_trait]
pub trait DatasetOpener: fmt::Debug + Send + Sync {
    /// Open `reference` for the table named `table` (used in errors).
    async fn open(&self, table: &str, reference: &VersionRef) -> Result<Arc<Dataset>>;

    /// Bind `table`, stored at `uri`, to `version`, or to the latest committed
    /// version when `version` is `None`. The manifest is always read from
    /// storage, so a binding never comes from a stale cache entry.
    async fn bind(&self, table: &str, uri: &str, version: Option<u64>) -> Result<BoundDataset>;

    /// Bytes each scan stream over a dataset this opener opened reads ahead
    /// of decoding; `None` keeps Lance's default.
    fn scan_io_buffer_bytes(&self) -> Option<u64> {
        None
    }

    /// The native memory pool that Lance's reads on datasets this opener
    /// opened are charged to, when it is bounded.
    fn native_memory_bytes(&self) -> Option<u64> {
        None
    }
}

/// Bounds for [`LanceDatasetOpener`]'s native allocations and caches.
#[derive(Debug, Clone)]
pub struct DatasetOpenerConfig {
    /// Node-local storage options (credentials, endpoints). Never serialized.
    pub storage_options: Option<HashMap<String, String>>,
    /// Maximum number of opened dataset versions kept for reuse.
    pub max_cached_versions: u64,
    /// Idle time after which an opened version is dropped.
    pub cached_version_idle: Duration,
    /// Lance index cache budget in bytes, shared by all queries on this node.
    pub index_cache_bytes: usize,
    /// Lance metadata cache budget in bytes, shared by all queries on this node.
    pub metadata_cache_bytes: usize,
    /// Native read, decode and index admission shared by all queries and
    /// worker tasks using this opener. Separate from DataFusion's pool.
    pub native_memory_limit: usize,
    /// Bytes each scan stream reads ahead of decoding (Lance's I/O buffer).
    /// Every read is admitted against `native_memory_limit` before it is
    /// issued, so the streams scanning at once must fit it. `None`: Lance's
    /// `LANCE_DEFAULT_IO_BUFFER_SIZE` when set, otherwise
    /// [`default_scan_io_buffer_bytes`] for `scan_partitions`.
    pub scan_io_buffer_bytes: Option<u64>,
    /// Streams of one scan (a query's target partitions), for the default
    /// I/O buffer.
    pub scan_partitions: usize,
}

impl Default for DatasetOpenerConfig {
    fn default() -> Self {
        Self {
            storage_options: None,
            max_cached_versions: 256,
            cached_version_idle: Duration::from_secs(600),
            index_cache_bytes: 512 * 1024 * 1024,
            metadata_cache_bytes: 256 * 1024 * 1024,
            native_memory_limit: default_native_memory_limit(),
            scan_io_buffer_bytes: None,
            scan_partitions: std::thread::available_parallelism().map_or(1, usize::from),
        }
    }
}

/// The default [`DatasetOpener`]: Lance's dataset builder with a bounded cache
/// of opened versions and one shared Lance session per node.
pub struct LanceDatasetOpener {
    storage_options: Option<HashMap<String, String>>,
    session: Arc<Session>,
    native_memory: Arc<LanceNativeMemoryPool>,
    scan_io_buffer_bytes: Option<u64>,
    cache: moka::future::Cache<(String, u64), Arc<Dataset>>,
}

impl fmt::Debug for LanceDatasetOpener {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LanceDatasetOpener")
            .field("has_storage_options", &self.storage_options.is_some())
            .field("cached_versions", &self.cache.entry_count())
            .field("native_memory", &self.native_memory)
            .field("scan_io_buffer_bytes", &self.scan_io_buffer_bytes)
            .finish()
    }
}

impl LanceDatasetOpener {
    pub fn new(config: DatasetOpenerConfig) -> Self {
        // Lance's defaults (6 GiB index + 1 GiB metadata) are outside
        // DataFusion's memory accounting, so size them explicitly.
        let native_memory = Arc::new(LanceNativeMemoryPool::new(config.native_memory_limit));
        let session = Session::new(
            config.index_cache_bytes,
            config.metadata_cache_bytes,
            Arc::new(ObjectStoreRegistry::default()),
        )
        .with_native_memory(native_memory.clone());
        let cache = moka::future::Cache::builder()
            .max_capacity(config.max_cached_versions)
            .time_to_idle(config.cached_version_idle)
            .build();
        // An operator's LANCE_DEFAULT_IO_BUFFER_SIZE stays Lance's to apply.
        let scan_io_buffer_bytes = config.scan_io_buffer_bytes.or_else(|| {
            get_default_io_buffer_size_override().is_none().then(|| {
                default_scan_io_buffer_bytes(config.native_memory_limit, config.scan_partitions)
            })
        });
        Self {
            storage_options: config.storage_options,
            session: Arc::new(session),
            native_memory,
            scan_io_buffer_bytes,
            cache,
        }
    }

    /// The Lance session shared by every dataset this opener loads.
    pub fn session(&self) -> &Arc<Session> {
        &self.session
    }

    /// Admission shared by every dataset opened on this SQL node.
    pub fn native_memory(&self) -> &Arc<LanceNativeMemoryPool> {
        &self.native_memory
    }

    /// Remember a dataset handle opened with this session at its version.
    /// Foreign handles are reopened on demand so their scans cannot bypass
    /// this node's native admission or cache limits.
    pub async fn remember(&self, reference: &VersionRef, dataset: Arc<Dataset>) {
        if !Arc::ptr_eq(&dataset.session(), &self.session) {
            return;
        }
        self.cache
            .insert((reference.uri.clone(), reference.version), dataset)
            .await;
    }

    async fn load(&self, uri: &str, version: Option<u64>) -> lance::Result<Arc<Dataset>> {
        let mut builder = DatasetBuilder::from_uri(uri).with_session(Arc::clone(&self.session));
        if let Some(version) = version {
            builder = builder.with_version(version);
        }
        if let Some(options) = &self.storage_options {
            builder = builder.with_storage_options(options.clone());
        }
        builder.load().await.map(Arc::new)
    }
}

#[async_trait]
impl DatasetOpener for LanceDatasetOpener {
    async fn open(&self, table: &str, reference: &VersionRef) -> Result<Arc<Dataset>> {
        let key = (reference.uri.clone(), reference.version);
        let dataset = self
            .cache
            .try_get_with(
                key.clone(),
                self.load(&reference.uri, Some(reference.version)),
            )
            .await
            .map_err(|error| {
                if let Some(error) = find_error::<QueryError>(error.as_ref()) {
                    return wire_error(error.clone());
                }
                SourceError::VersionUnavailable {
                    table: table.to_string(),
                    uri: reference.uri.clone(),
                    version: reference.version,
                    reason: error.to_string(),
                }
                .into_datafusion()
            })?;
        if let Err(error) = reference.verify(table, &dataset) {
            // Do not keep a handle that failed verification.
            self.cache.invalidate(&key).await;
            return Err(error);
        }
        Ok(dataset)
    }

    async fn bind(&self, table: &str, uri: &str, version: Option<u64>) -> Result<BoundDataset> {
        let dataset = self.load(uri, version).await.map_err(|error| {
            if let Some(error) = find_error::<QueryError>(&error) {
                return wire_error(error.clone());
            }
            let reason = error.to_string();
            match version {
                Some(version) => SourceError::VersionUnavailable {
                    table: table.to_string(),
                    uri: uri.to_string(),
                    version,
                    reason,
                },
                None => SourceError::DatasetUnavailable {
                    table: table.to_string(),
                    uri: uri.to_string(),
                    reason,
                },
            }
            .into_datafusion()
        })?;
        let bound = BoundDataset::new(uri, Arc::clone(&dataset));
        // Replace any cached handle for this version number: the fresh
        // manifest is authoritative.
        self.remember(&bound.reference, dataset).await;
        Ok(bound)
    }

    fn scan_io_buffer_bytes(&self) -> Option<u64> {
        self.scan_io_buffer_bytes
    }

    fn native_memory_bytes(&self) -> Option<u64> {
        Some(self.native_memory.limit() as u64)
    }
}
