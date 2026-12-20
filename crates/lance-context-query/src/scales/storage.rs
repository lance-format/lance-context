//! Shared storage of staged (`scales`) execution.
//!
//! Every task attempt writes one indexed Arrow IPC data object and its index
//! under a prefix of its own. The legacy per-partition helpers remain available
//! for low-level callers and old test fixtures:
//!
//! ```text
//! <root>/<query>/s<stage>/t<task>/a<attempt>/p<partition>.arrow
//! <root>/<query>/s<stage>/t<task>/a<attempt>/<write-uuid>/data.arrow
//! <root>/<query>/s<stage>/t<task>/a<attempt>/<write-uuid>/partitions.index
//! <root>/<query>/s<stage>/manifest.json         (generation 0)
//! <root>/<query>/s<stage>/manifest-g<n>.json    (generation n)
//! ```
//!
//! Attempts never share objects, so a retried, duplicated or late attempt
//! cannot overwrite the output another attempt reported. The coordinator
//! commits exactly one attempt per task, and consumers only read the objects
//! of committed attempts. When committed outputs are lost and their tasks
//! run again, the stage commits its next generation, which names the new
//! attempts. A query's prefix is removed when the query ends. Prefixes
//! that owners which stopped left behind are removed by the service's
//! monotonic retention sweep. Service queries encode their owner's retention
//! in the query directory; the public query ID and object contents are unchanged.
//! The explicit low-level [`ScalesStorage::sweep`] retains its timestamp contract.
//!
//! Indexed tasks use one encoder and a bounded multipart buffer per object;
//! part size follows the task byte ceiling and the store's part-count limit.
//! Reads use ranges of at most [`READ_CHUNK_BYTES`]. One batch frame, rather
//! than a complete partition, must fit the caller's memory budget. The legacy
//! per-partition writer uses [`WRITE_CHUNK_BYTES`] as its flush threshold.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use arrow_buffer::{bit_util, BooleanBuffer, Buffer, NullBuffer};
use arrow_ipc::reader::StreamDecoder;
use arrow_ipc::writer::{IpcWriteOptions, StreamWriter};
use arrow_ipc::CompressionType;
use datafusion::arrow::array::{make_array, ArrayData};
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::error::ArrowError;
use datafusion::arrow::record_batch::{RecordBatch, RecordBatchOptions};
use datafusion::common::DataFusionError;
use datafusion::execution::memory_pool::{MemoryPool, UnboundedMemoryPool};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt, TryStreamExt};
use lance::io::{ObjectStore, ObjectStoreParams, ObjectStoreRegistry, StorageOptionsAccessor};
use lance_io::traits::Writer;
use object_store::path::Path;
use object_store::PutPayload;
use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;

use crate::error::{wire_error, ErrorCode, QueryError};

use super::indexed::{PartitionIndex, ShuffleConfig};
use super::io::{Counting, IoCounters, ObjectKind, Op};

mod inventory;
mod manifest;
mod manifest_read;

#[cfg(test)]
mod cleanup_tests;
#[cfg(test)]
mod inventory_tests;

/// Encoded bytes buffered before they are handed to the object writer. The
/// writer collects its own upload parts, so this only needs to keep writes
/// from being tiny; every output partition of a task holds one such buffer.
pub const WRITE_CHUNK_BYTES: usize = 1024 * 1024;
/// Bytes requested per read of an intermediate object.
pub const READ_CHUNK_BYTES: usize = 8 * 1024 * 1024;

/// Compression of intermediate objects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectCompression {
    #[default]
    Lz4,
    Zstd,
    None,
}

impl ObjectCompression {
    pub(super) fn ipc(self) -> Option<CompressionType> {
        match self {
            Self::Lz4 => Some(CompressionType::LZ4_FRAME),
            Self::Zstd => Some(CompressionType::ZSTD),
            Self::None => None,
        }
    }
}

impl std::str::FromStr for ObjectCompression {
    type Err = QueryError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "lz4" => Ok(Self::Lz4),
            "zstd" => Ok(Self::Zstd),
            "none" => Ok(Self::None),
            other => Err(QueryError::invalid_request(format!(
                "unknown intermediate compression {other:?}; use lz4, zstd or none"
            ))),
        }
    }
}

/// One task attempt's output partition, as written.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionObject {
    /// Path of the object within the store (not a URI).
    pub path: String,
    /// Encoded data bytes belonging to this partition, excluding a shared index.
    pub bytes: u64,
    pub rows: u64,
    pub batches: u64,
    /// Present for a partition selected from a consolidated task data object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index: Option<PartitionIndex>,
}

impl PartitionObject {
    /// Physical objects that must survive for this logical partition to be
    /// readable. Consolidated data/index objects are shared by all partitions.
    pub fn stored_objects(&self) -> impl Iterator<Item = (&str, u64)> {
        std::iter::once((
            self.path.as_str(),
            self.index
                .as_ref()
                .map_or(self.bytes, |index| index.data_bytes),
        ))
        .chain(
            self.index
                .iter()
                .map(|index| (index.path.as_str(), index.bytes)),
        )
    }
}

/// Identifies one attempt of one task of one stage of one query.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AttemptId {
    pub query: String,
    pub stage: usize,
    pub task: usize,
    pub attempt: u32,
}

impl fmt::Display for AttemptId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} stage {} task {} attempt {}",
            self.query, self.stage, self.task, self.attempt
        )
    }
}

/// The committed output of a stage: for each task, the one attempt whose
/// output consumers read, and its objects by output partition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageManifest {
    pub query: String,
    pub stage: usize,
    /// 0 when the stage first commits; one more each time tasks whose
    /// committed outputs were lost ran again.
    #[serde(default)]
    pub generation: u32,
    pub tasks: Vec<CommittedTask>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommittedTask {
    pub task: usize,
    pub attempt: u32,
    /// The member that ran the attempt.
    pub worker: String,
    /// One object per output partition, in partition order.
    pub partitions: Vec<PartitionObject>,
}

impl StageManifest {
    pub fn rows(&self) -> u64 {
        self.objects().map(|object| object.rows).sum()
    }

    pub fn bytes(&self) -> u64 {
        self.tasks
            .iter()
            .map(|task| output_bytes(&task.partitions))
            .sum()
    }

    pub fn objects(&self) -> impl Iterator<Item = &PartitionObject> {
        self.tasks.iter().flat_map(|task| task.partitions.iter())
    }
}

/// Bytes written by one task, counting its shared index once.
pub(super) fn output_bytes(partitions: &[PartitionObject]) -> u64 {
    partitions.iter().map(|object| object.bytes).sum::<u64>()
        + partitions
            .first()
            .and_then(|object| object.index.as_ref())
            .map_or(0, |index| index.bytes)
}

/// Where staged execution keeps intermediate outputs: a prefix of shared
/// storage that every pool member can read and write with its own storage
/// options.
#[derive(Clone)]
pub struct ScalesStorage {
    pub(super) store: Arc<ObjectStore>,
    pub(super) root: Path,
    uri: String,
    write_chunk_bytes: usize,
    pub(super) read_chunk_bytes: usize,
    pub(super) shuffle: ShuffleConfig,
    pub(super) fetches: Arc<tokio::sync::Semaphore>,
    retention: Option<Duration>,
    /// The scope that counts the requests of this copy, whose `store`
    /// counts them; `unscoped` is the store before it did.
    io: Option<Arc<IoCounters>>,
    unscoped: Option<Arc<ObjectStore>>,
}

impl fmt::Debug for ScalesStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScalesStorage")
            .field("uri", &self.uri)
            .finish_non_exhaustive()
    }
}

impl ScalesStorage {
    /// Open the storage at `uri` (a local path or an object-store URI) with
    /// this node's storage options.
    pub async fn open(
        registry: Arc<ObjectStoreRegistry>,
        uri: &str,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<Self, QueryError> {
        let params = ObjectStoreParams {
            storage_options_accessor: storage_options.map(|options| {
                Arc::new(StorageOptionsAccessor::with_static_options(options.clone()))
            }),
            ..Default::default()
        };
        let (store, root) = ObjectStore::from_uri_and_params(registry, uri, &params)
            .await
            .map_err(|error| {
                QueryError::new(
                    ErrorCode::InvalidRequest,
                    format!("cannot open the intermediate storage {uri}: {error}"),
                )
            })?;
        Ok(Self {
            store,
            root,
            uri: uri.to_string(),
            write_chunk_bytes: WRITE_CHUNK_BYTES,
            read_chunk_bytes: READ_CHUNK_BYTES,
            shuffle: ShuffleConfig::default(),
            fetches: Arc::new(tokio::sync::Semaphore::new(
                ShuffleConfig::default().max_fetches,
            )),
            retention: None,
            io: None,
            unscoped: None,
        })
    }

    /// Set node-owned shuffle limits before sharing this store with readers.
    pub fn with_shuffle_config(mut self, config: ShuffleConfig) -> Result<Self, QueryError> {
        config.validate()?;
        self.fetches = Arc::new(tokio::sync::Semaphore::new(config.max_fetches));
        self.shuffle = config;
        Ok(self)
    }

    /// Write and read in chunks of these sizes instead of the defaults.
    pub fn with_chunk_sizes(mut self, write_chunk_bytes: usize, read_chunk_bytes: usize) -> Self {
        self.write_chunk_bytes = write_chunk_bytes.max(1);
        self.read_chunk_bytes = read_chunk_bytes.max(1);
        self
    }

    pub fn uri(&self) -> &str {
        &self.uri
    }

    /// Use the owner's retention in every query directory. The store and
    /// node-wide fetch semaphore remain shared with the original storage.
    /// A caller must bound the entire query lifetime below this duration,
    /// including queueing, retries and result delivery, and never reuse an ID.
    pub fn with_retention(mut self, retention: Duration) -> Result<Self, QueryError> {
        if retention.is_zero() {
            return Err(QueryError::invalid_request(
                "the retention of intermediate outputs must be positive",
            ));
        }
        self.retention = Some(retention);
        Ok(self)
    }

    /// A copy whose requests count in `io`, sharing everything else with
    /// this storage. Scopes replace each other: a request counts in one.
    pub(crate) fn with_io(&self, io: Arc<IoCounters>) -> Self {
        let unscoped = self
            .unscoped
            .clone()
            .unwrap_or_else(|| Arc::clone(&self.store));
        let mut store = ObjectStore::clone(&unscoped);
        store.apply_wrapper(&Counting(Arc::clone(&io)));
        Self {
            store: Arc::new(store),
            io: Some(io),
            unscoped: Some(unscoped),
            ..self.clone()
        }
    }

    /// The scope this copy's requests count in.
    pub(crate) fn io(&self) -> Option<&IoCounters> {
        self.io.as_deref()
    }

    /// Where a query's intermediate outputs live.
    pub fn query_prefix(&self, query: &str) -> Path {
        let directory = match self.retention {
            Some(retention) => super::retention::directory(query, retention),
            None => query.to_string(),
        };
        self.root.clone().join(directory)
    }

    /// Where an attempt writes output `partition`.
    pub fn partition_path(&self, attempt: &AttemptId, partition: usize) -> Path {
        self.attempt_prefix(attempt)
            .join(format!("p{partition}.arrow"))
    }

    pub(super) fn attempt_prefix(&self, attempt: &AttemptId) -> Path {
        self.query_prefix(&attempt.query)
            .join(format!("s{}", attempt.stage))
            .join(format!("t{}", attempt.task))
            .join(format!("a{}", attempt.attempt))
    }

    /// Where the objects and manifests of a stage live.
    pub fn stage_prefix(&self, query: &str, stage: usize) -> Path {
        self.query_prefix(query).join(format!("s{stage}"))
    }

    fn manifest_path(&self, query: &str, stage: usize, generation: u32) -> Path {
        let name = match generation {
            0 => "manifest.json".to_string(),
            generation => format!("manifest-g{generation}.json"),
        };
        self.stage_prefix(query, stage).join(name)
    }

    /// Write `stream` as one Arrow IPC stream at `path`, uploading as it is
    /// produced.
    pub async fn write_partition(
        &self,
        path: &Path,
        schema: SchemaRef,
        mut stream: SendableRecordBatchStream,
        compression: ObjectCompression,
    ) -> Result<PartitionObject, DataFusionError> {
        let options = IpcWriteOptions::default().try_with_compression(compression.ipc())?;
        let mut encoder = StreamWriter::try_new_with_options(Vec::new(), &schema, options)?;
        let mut writer = self
            .store
            .create(path)
            .await
            .map_err(|error| write_failure(path, error))?;
        let mut object = PartitionObject {
            path: path.to_string(),
            bytes: 0,
            rows: 0,
            batches: 0,
            index: None,
        };
        while let Some(batch) = stream.next().await {
            let batch = batch?;
            if batch.num_rows() == 0 {
                continue;
            }
            encoder.write(&batch)?;
            object.rows += batch.num_rows() as u64;
            object.batches += 1;
            if encoder.get_mut().len() >= self.write_chunk_bytes {
                let chunk = std::mem::take(encoder.get_mut());
                writer
                    .write_all(&chunk)
                    .await
                    .map_err(|error| write_failure(path, error))?;
                object.bytes += chunk.len() as u64;
            }
        }
        encoder.finish()?;
        let rest = encoder.into_inner()?;
        writer
            .write_all(&rest)
            .await
            .map_err(|error| write_failure(path, error))?;
        object.bytes += rest.len() as u64;
        Writer::shutdown(&mut writer)
            .await
            .map_err(|error| write_failure(path, error))?;
        Ok(object)
    }

    /// Read an object written by [`Self::write_partition`], in ranges of at
    /// most the read chunk size.
    pub fn read_partition(
        &self,
        object: &PartitionObject,
        schema: SchemaRef,
    ) -> SendableRecordBatchStream {
        if object.index.is_some() {
            // Low-level callers without a TaskContext own their memory policy.
            // Query execution always uses read_partition_with_memory below.
            return self.read_indexed(
                object.clone(),
                schema,
                Arc::new(UnboundedMemoryPool::default()),
                0,
            );
        }
        let store = Arc::clone(&self.store);
        let path = Path::from(object.path.as_str());
        let size = object.bytes as usize;
        let chunk = self.read_chunk_bytes;
        let decoded_path = path.clone();
        let stream = futures::stream::once(async move {
            let reader = store.open(&path).await.map_err(|error| {
                let missing = matches!(error, lance::Error::NotFound { .. });
                read_failure(&path, missing, error)
            })?;
            let actual = reader.size().await.map_err(|error| {
                let missing = matches!(error, object_store::Error::NotFound { .. });
                read_failure(&path, missing, error)
            })?;
            if actual != size {
                return Err(read_failure(
                    &path,
                    true,
                    format!("it has {actual} bytes, {size} were committed"),
                ));
            }
            let ranges = (0..size)
                .step_by(chunk)
                .map(move |start| start..(start + chunk).min(size));
            let chunks = futures::stream::iter(ranges).then(move |range| {
                let fetch = reader.get_range(range);
                let path = path.clone();
                async move {
                    fetch.await.map_err(|error| {
                        let missing = matches!(error, object_store::Error::NotFound { .. });
                        read_failure(&path, missing, error)
                    })
                }
            });
            let decoded = decode(chunks);
            // An object that does not decode is damaged: the task that
            // wrote it must run again, as for a missing one.
            Ok::<_, DataFusionError>(decoded.map_err(move |error| match error {
                DataFusionError::ArrowError(..) => read_failure(&decoded_path, true, error),
                error => error,
            }))
        })
        .try_flatten();
        Box::pin(RecordBatchStreamAdapter::new(schema, stream))
    }

    /// Read indexed output with the caller's shared per-query/node budget.
    pub fn read_partition_with_memory(
        &self,
        object: &PartitionObject,
        schema: SchemaRef,
        memory: Arc<dyn MemoryPool>,
    ) -> SendableRecordBatchStream {
        self.read_partition_again(object, schema, memory, 0)
    }

    /// [`Self::read_partition_with_memory`] for a read that starts over
    /// after an earlier one delivered `delivered` batches: the reader counts
    /// them as delivered again.
    pub(super) fn read_partition_again(
        &self,
        object: &PartitionObject,
        schema: SchemaRef,
        memory: Arc<dyn MemoryPool>,
        delivered: u64,
    ) -> SendableRecordBatchStream {
        if object.index.is_some() {
            self.read_indexed(object.clone(), schema, memory, delivered)
        } else {
            self.read_partition(object, schema)
        }
    }

    /// Commit a generation of a stage's manifest. Returns false when that
    /// generation was already committed (by a previous owner of the query);
    /// the committed one stands.
    pub async fn commit_manifest(&self, manifest: &StageManifest) -> Result<bool, QueryError> {
        self.commit_manifest_with_budget(manifest, None, None).await
    }

    pub(super) async fn commit_manifest_with_budget(
        &self,
        manifest: &StageManifest,
        budget: Option<&super::quota::StorageBudget>,
        memory: Option<&Arc<dyn MemoryPool>>,
    ) -> Result<bool, QueryError> {
        let path = self.manifest_path(&manifest.query, manifest.stage, manifest.generation);
        let body = match memory {
            Some(pool) => manifest::encode(manifest, pool)?,
            None => bytes::Bytes::from(serde_json::to_vec(manifest).map_err(|error| {
                QueryError::new(
                    ErrorCode::Internal,
                    format!("cannot encode a manifest: {error}"),
                )
            })?),
        };
        if let Some(budget) = budget {
            budget.debit(body.len() as u64)?;
        }
        match self
            .store
            .put_if_absent(&path, PutPayload::from(body))
            .await
        {
            Ok(()) => Ok(true),
            Err(object_store::Error::AlreadyExists { .. }) => Ok(false),
            Err(error) => Err(QueryError::new(
                ErrorCode::IntermediateUnavailable,
                format!(
                    "cannot commit the manifest of stage {}: {error}",
                    manifest.stage
                ),
            )),
        }
    }

    /// Read a committed generation of a stage's manifest.
    pub async fn read_manifest(
        &self,
        query: &str,
        stage: usize,
        generation: u32,
    ) -> Result<Option<StageManifest>, QueryError> {
        let path = self.manifest_path(query, stage, generation);
        match self.store.read_one_all(&path).await {
            Ok(bytes) => serde_json::from_slice(&bytes).map(Some).map_err(|error| {
                QueryError::new(
                    ErrorCode::Internal,
                    format!("the manifest of stage {stage} is unreadable: {error}"),
                )
            }),
            Err(lance::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(QueryError::new(
                ErrorCode::IntermediateUnavailable,
                format!("cannot read the manifest of stage {stage}: {error}"),
            )),
        }
    }

    /// The sizes of the objects under a stage's prefix, by path.
    pub async fn stage_objects(
        &self,
        query: &str,
        stage: usize,
    ) -> Result<HashMap<String, u64>, QueryError> {
        let prefix = self.stage_prefix(query, stage);
        self.store
            .list(Some(prefix.clone()))
            .map_ok(|meta| (meta.location.to_string(), meta.size))
            .try_collect()
            .await
            .map_err(|error| {
                QueryError::new(
                    ErrorCode::IntermediateUnavailable,
                    format!("cannot list intermediate objects under {prefix}: {error}"),
                )
            })
    }

    /// Delete one object (to inject the loss of a committed output).
    pub async fn remove_object(&self, path: &str) -> Result<(), QueryError> {
        match self.store.delete(&Path::from(path)).await {
            Ok(()) | Err(lance::Error::NotFound { .. }) => Ok(()),
            Err(error) => Err(QueryError::new(
                ErrorCode::IntermediateUnavailable,
                format!("cannot remove intermediate object {path}: {error}"),
            )),
        }
    }

    /// A local directory removal, which does not go through the store.
    fn count_removal(&self) {
        if let Some(io) = self.io() {
            io.request(Op::DeletePrefix, ObjectKind::Other);
        }
    }

    /// Remove an attempt's objects (an attempt that was not committed).
    pub async fn remove_attempt(&self, attempt: &AttemptId) -> Result<(), QueryError> {
        self.remove_prefix(self.attempt_prefix(attempt)).await
    }

    /// Remove every intermediate object of a query.
    pub async fn remove_query(&self, query: &str) -> Result<(), QueryError> {
        self.remove_prefix(self.query_prefix(query)).await
    }

    pub(super) async fn remove_prefix(&self, prefix: Path) -> Result<(), QueryError> {
        let removal = async {
            // Preserve the local provider's directory operation, including
            // rooted stores and file+uring implementations.
            if self.store.is_local() {
                self.count_removal();
                return match self.store.remove_dir_all(prefix.clone()).await {
                    Err(lance::Error::NotFound { .. }) => Ok(()),
                    result => result,
                };
            }
            let locations = self
                .store
                .list(Some(prefix.clone()))
                .map_ok(|meta| meta.location)
                .boxed();
            // Bound requests by the store's configured I/O parallelism and
            // discard completed keys immediately. A vanished object must not
            // abandon the remaining keys of a stale listing.
            self.store
                .remove_stream(locations)
                .try_for_each(|_| futures::future::ready(Ok(())))
                .await?;
            if self.store.scheme() == "file-object-store" {
                // This facade also materializes directories. Use the same
                // local operation as ObjectStore::remove_dir_all, without a
                // second listing that would collect every deletion receipt.
                let metrics = self.store.io_tracker().begin_io("delete");
                self.count_removal();
                let result = lance_io::local::remove_dir_all(&prefix);
                metrics.record(&result, 0);
                match result {
                    Err(lance::Error::NotFound { .. }) => (),
                    result => result?,
                }
            }
            Ok(())
        }
        .await;
        // Missing individual objects are handled by remove_stream. A listing
        // error must remain visible so an incomplete sweep can be retried.
        removal.map_err(|error| {
            QueryError::new(
                ErrorCode::IntermediateUnavailable,
                format!("cannot remove intermediate objects under {prefix}: {error}"),
            )
        })
    }

    /// Explicit low-level cleanup, including legacy directories. This is not
    /// the service's automatic sweep: the caller must establish that its rule
    /// and object timestamps cannot remove any live owner's required outputs.
    /// Remove the prefixes of queries as `rule` says: at once, once their
    /// newest object is older than `retention`, or not at all. Returns the
    /// queries removed.
    pub async fn sweep(
        &self,
        retention: Duration,
        rule: &(dyn Fn(&str) -> Sweep + Sync),
    ) -> Result<Vec<String>, QueryError> {
        let listing = self
            .store
            .list_with_delimiter(Some(&self.root))
            .await
            .map_err(|error| {
                QueryError::new(
                    ErrorCode::IntermediateUnavailable,
                    format!("cannot list intermediate storage {}: {error}", self.uri),
                )
            })?;
        let now = SystemTime::now();
        let mut removed = Vec::new();
        for prefix in listing.common_prefixes {
            let Some(query) = prefix.filename().map(str::to_string) else {
                continue;
            };
            let remove = match rule(&query) {
                Sweep::Keep => false,
                Sweep::Remove => true,
                Sweep::Expire => {
                    let newest = self
                        .store
                        .list(Some(prefix.clone()))
                        .try_fold(None::<SystemTime>, |newest, meta| async move {
                            let modified: SystemTime = meta.last_modified.into();
                            Ok(Some(newest.map_or(modified, |newest| newest.max(modified))))
                        })
                        .await
                        .map_err(|error| {
                            QueryError::new(
                                ErrorCode::IntermediateUnavailable,
                                format!("cannot list intermediate objects under {prefix}: {error}"),
                            )
                        })?;
                    newest.is_none_or(|newest| {
                        now.duration_since(newest).is_ok_and(|age| age >= retention)
                    })
                }
            };
            if remove {
                self.remove_prefix(prefix).await?;
                removed.push(query);
            }
        }
        Ok(removed)
    }
}

/// What [`ScalesStorage::sweep`] does with the objects of one query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sweep {
    /// Keep them: the query runs.
    Keep,
    /// Remove them once the newest is older than the retention, which
    /// exceeds every query's deadline: the query may run elsewhere.
    Expire,
    /// Remove them now: the query ended.
    Remove,
}

/// Decode an Arrow IPC stream from its bytes, as they arrive.
fn decode<S>(chunks: S) -> impl futures::Stream<Item = Result<RecordBatch, DataFusionError>>
where
    S: futures::Stream<Item = Result<bytes::Bytes, DataFusionError>> + Send + 'static,
{
    let state = (
        Box::pin(chunks),
        StreamDecoder::new(),
        Buffer::from_vec(Vec::<u8>::new()),
        false,
    );
    futures::stream::try_unfold(
        state,
        |(mut chunks, mut decoder, mut buffer, mut ended)| async move {
            loop {
                if !buffer.is_empty() {
                    if let Some(batch) = decoder.decode(&mut buffer)? {
                        let batch = own_buffers(batch)?;
                        return Ok(Some((batch, (chunks, decoder, buffer, ended))));
                    }
                    continue;
                }
                if ended {
                    decoder.finish()?;
                    return Ok(None);
                }
                match chunks.next().await {
                    Some(chunk) => buffer = Buffer::from(chunk?),
                    None => ended = true,
                }
            }
        },
    )
}

/// `batch`, with buffers that hold only its own bytes.
///
/// The IPC decoder returns a buffer stored without compression (every one
/// with `none`, and with lz4 or zstd those it would not shrink) as a slice
/// of the message or chunk it was read in. Memory accounting charges a
/// batch for the whole allocation behind each of its buffers, so such a
/// batch was charged that allocation once for each such buffer: the whole
/// chunk, up to [`READ_CHUNK_BYTES`], for a batch of a few kilobytes, and a
/// frame of many columns many times its size, more than its reader allows
/// for decoding it, so the frame was taken to be damaged. Operators that
/// keep their input, like the build side of a hash join, ran out of memory
/// they did not use, and the slice also kept the chunk alive. Each buffer
/// in an allocation larger than its own bytes need is copied; buffers the
/// decoder decompressed have allocations of their own and stay as they
/// are.
pub(super) fn own_buffers(batch: RecordBatch) -> Result<RecordBatch, ArrowError> {
    let data: Vec<ArrayData> = batch.columns().iter().map(|c| c.to_data()).collect();
    if !data.iter().any(borrows) {
        return Ok(batch);
    }
    let columns = data
        .into_iter()
        .map(|data| Ok(make_array(owned(data)?)))
        .collect::<Result<Vec<_>, ArrowError>>()?;
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    RecordBatch::try_new_with_options(batch.schema(), columns, &options)
}

/// Whether `buffer` lies in an allocation larger than its bytes need: a
/// slice of a larger buffer.
fn borrowed(buffer: &Buffer) -> bool {
    buffer.capacity() > bit_util::round_upto_multiple_of_64(buffer.len())
}

/// Whether a buffer of `data` or of its children is [`borrowed`].
fn borrows(data: &ArrayData) -> bool {
    data.buffers().iter().any(borrowed)
        || data.nulls().is_some_and(|nulls| borrowed(nulls.buffer()))
        || data.child_data().iter().any(borrows)
}

/// `data` with a copy of each [`borrowed`] buffer.
fn owned(data: ArrayData) -> Result<ArrayData, ArrowError> {
    if !borrows(&data) {
        return Ok(data);
    }
    let copy = |buffer: &Buffer| {
        if borrowed(buffer) {
            Buffer::from_slice_ref(buffer.as_slice())
        } else {
            buffer.clone()
        }
    };
    let buffers = data.buffers().iter().map(copy).collect();
    let nulls = data.nulls().map(|nulls| {
        NullBuffer::new(BooleanBuffer::new(
            copy(nulls.buffer()),
            nulls.offset(),
            nulls.len(),
        ))
    });
    let children = data
        .child_data()
        .iter()
        .map(|child| owned(child.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    data.into_builder()
        .buffers(buffers)
        .nulls(nulls)
        .child_data(children)
        .build()
}

/// A failed read of an intermediate object. When the object is missing or
/// damaged, the task that wrote it must run again; otherwise the reading
/// task may. The code survives the trip from a worker to the coordinator.
pub(super) fn read_failure(
    path: &Path,
    missing: bool,
    error: impl fmt::Display,
) -> DataFusionError {
    let code = if missing {
        ErrorCode::IntermediateMissing
    } else {
        ErrorCode::IntermediateUnavailable
    };
    wire_error(QueryError::new(
        code,
        format!("cannot read intermediate object {path}: {error}"),
    ))
}

/// A failed write of an intermediate object: the writing task may run again.
pub(super) fn write_failure(path: &Path, error: impl fmt::Display) -> DataFusionError {
    wire_error(QueryError::new(
        ErrorCode::IntermediateUnavailable,
        format!("cannot write intermediate object {path}: {error}"),
    ))
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{Int64Array, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::utils::memory::get_record_batch_memory_size;
    use datafusion::physical_plan::common::collect;

    use super::*;

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, true),
        ]))
    }

    fn batch(start: i64, rows: i64) -> RecordBatch {
        RecordBatch::try_new(
            schema(),
            vec![
                Arc::new(Int64Array::from_iter_values(start..start + rows)),
                Arc::new(StringArray::from_iter(
                    (start..start + rows).map(|i| (i % 3 != 0).then(|| format!("row-{i}"))),
                )),
            ],
        )
        .unwrap()
    }

    fn stream(batches: Vec<RecordBatch>) -> SendableRecordBatchStream {
        Box::pin(RecordBatchStreamAdapter::new(
            schema(),
            futures::stream::iter(batches.into_iter().map(Ok)),
        ))
    }

    async fn storage(dir: &std::path::Path) -> ScalesStorage {
        ScalesStorage::open(
            Arc::new(ObjectStoreRegistry::default()),
            dir.to_str().unwrap(),
            None,
        )
        .await
        .unwrap()
    }

    fn attempt(task: usize, attempt: u32) -> AttemptId {
        AttemptId {
            query: "node-1.abc.q1".into(),
            stage: 2,
            task,
            attempt,
        }
    }

    /// Batches read back are charged for their own bytes, not for the
    /// chunk they were read in (lz4 stores values it cannot shrink as they
    /// are, and `none` stores every value so).
    #[tokio::test]
    async fn read_batches_are_charged_for_their_own_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, true),
            Field::new("name", DataType::Utf8, false),
        ]));
        let mut state = 42u64;
        let mut random = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 11
        };
        let batches: Vec<RecordBatch> = (0..200)
            .map(|_| {
                let keys: Int64Array = (0..273)
                    .map(|i| (i % 50 != 0).then(|| random() as i64))
                    .collect();
                let names: StringArray = (0..273)
                    .map(|_| Some(format!("Customer#{:09}", random() % 15_000_000)))
                    .collect();
                RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(keys), Arc::new(names)])
                    .unwrap()
            })
            .collect();
        for compression in [
            ObjectCompression::Lz4,
            ObjectCompression::Zstd,
            ObjectCompression::None,
        ] {
            let storage = storage(dir.path()).await;
            let path = storage.partition_path(&attempt(0, 0), 7);
            let written = Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&schema),
                futures::stream::iter(batches.clone().into_iter().map(Ok)),
            ));
            let object = storage
                .write_partition(&path, Arc::clone(&schema), written, compression)
                .await
                .unwrap();
            assert!((object.bytes as usize) < READ_CHUNK_BYTES, "one chunk");
            let read = collect(storage.read_partition(&object, Arc::clone(&schema)))
                .await
                .unwrap();
            assert_eq!(read, batches, "{compression:?}");
            for (read, written) in read.iter().zip(&batches) {
                let charged = get_record_batch_memory_size(read);
                let own = get_record_batch_memory_size(written);
                assert!(
                    charged <= 2 * own + 1024,
                    "{compression:?}: a batch of {own} bytes was charged {charged}"
                );
            }
        }
    }

    #[tokio::test]
    async fn partitions_round_trip_in_chunks_with_every_codec() {
        let dir = tempfile::tempdir().unwrap();
        let batches = vec![
            batch(0, 100),
            batch(100, 0),
            batch(100, 1000),
            batch(1100, 7),
        ];
        for (compression, write_chunk, read_chunk) in [
            (ObjectCompression::Lz4, WRITE_CHUNK_BYTES, READ_CHUNK_BYTES),
            (ObjectCompression::Zstd, 64, 37),
            (ObjectCompression::None, 1, 1000),
        ] {
            let storage = storage(dir.path())
                .await
                .with_chunk_sizes(write_chunk, read_chunk);
            let path = storage.partition_path(&attempt(0, 0), 5);
            let object = storage
                .write_partition(&path, schema(), stream(batches.clone()), compression)
                .await
                .unwrap();
            assert_eq!(object.rows, 1107, "{compression:?}");
            // Empty batches are not written.
            assert_eq!(object.batches, 3);
            assert!(
                object.path.ends_with("node-1.abc.q1/s2/t0/a0/p5.arrow"),
                "{}",
                object.path
            );
            let read = collect(storage.read_partition(&object, schema()))
                .await
                .unwrap();
            let expected: Vec<_> = batches
                .iter()
                .filter(|b| b.num_rows() > 0)
                .cloned()
                .collect();
            assert_eq!(read, expected, "{compression:?}");
        }
    }

    #[tokio::test]
    async fn an_empty_partition_reads_back_empty() {
        let dir = tempfile::tempdir().unwrap();
        let storage = storage(dir.path()).await;
        let path = storage.partition_path(&attempt(1, 0), 0);
        let object = storage
            .write_partition(&path, schema(), stream(Vec::new()), ObjectCompression::Lz4)
            .await
            .unwrap();
        assert_eq!((object.rows, object.batches), (0, 0));
        assert!(object.bytes > 0);
        let read = collect(storage.read_partition(&object, schema()))
            .await
            .unwrap();
        assert!(read.is_empty());
    }

    #[tokio::test]
    async fn missing_or_damaged_objects_ask_for_the_producer_again() {
        let dir = tempfile::tempdir().unwrap();
        let storage = storage(dir.path()).await;
        let path = storage.partition_path(&attempt(0, 0), 0);
        let object = storage
            .write_partition(
                &path,
                schema(),
                stream(vec![batch(0, 10)]),
                ObjectCompression::Lz4,
            )
            .await
            .unwrap();
        // A committed size that does not match the object.
        let mut damaged = object.clone();
        damaged.bytes += 1;
        let error = collect(storage.read_partition(&damaged, schema()))
            .await
            .unwrap_err();
        assert_eq!(
            QueryError::from_datafusion(&error).code,
            ErrorCode::IntermediateMissing,
            "{error}"
        );
        storage.remove_attempt(&attempt(0, 0)).await.unwrap();
        let error = collect(storage.read_partition(&object, schema()))
            .await
            .unwrap_err();
        assert_eq!(
            QueryError::from_datafusion(&error).code,
            ErrorCode::IntermediateMissing,
            "{error}"
        );
        // Removing what is not there is not an error.
        storage.remove_attempt(&attempt(0, 0)).await.unwrap();
        storage.remove_query("never-ran").await.unwrap();
    }

    #[tokio::test]
    async fn damaged_objects_are_missing_and_listed_by_stage() {
        let dir = tempfile::tempdir().unwrap();
        let storage = storage(dir.path()).await;
        let id = AttemptId {
            query: "q".into(),
            stage: 3,
            task: 1,
            attempt: 0,
        };
        let path = storage.partition_path(&id, 0);
        let object = storage
            .write_partition(
                &path,
                schema(),
                stream(vec![batch(0, 100)]),
                ObjectCompression::None,
            )
            .await
            .unwrap();
        let listed = storage.stage_objects("q", 3).await.unwrap();
        assert_eq!(listed.get(&object.path), Some(&object.bytes), "{listed:?}");
        assert!(storage.stage_objects("q", 4).await.unwrap().is_empty());

        // Same size, other bytes: it does not decode.
        let file = std::path::Path::new("/").join(&object.path);
        let mut bytes = std::fs::read(&file).unwrap();
        let middle = bytes.len() / 2;
        bytes[middle..].fill(0xA5);
        std::fs::write(&file, &bytes).unwrap();
        let error = collect(storage.read_partition(&object, schema()))
            .await
            .unwrap_err();
        let classified = QueryError::from_datafusion(&error);
        assert_eq!(classified.code, ErrorCode::IntermediateMissing, "{error}");
        assert!(classified.message.contains(&object.path), "{classified:?}");

        storage.remove_object(&object.path).await.unwrap();
        assert!(storage.stage_objects("q", 3).await.unwrap().is_empty());
        storage.remove_object(&object.path).await.unwrap();
    }

    #[tokio::test]
    async fn the_first_manifest_committed_stands() {
        let dir = tempfile::tempdir().unwrap();
        let storage = storage(dir.path()).await;
        let manifest = |attempt: u32| StageManifest {
            query: "node-1.abc.q1".into(),
            stage: 2,
            generation: 0,
            tasks: vec![CommittedTask {
                task: 0,
                attempt,
                worker: "node-1".into(),
                partitions: vec![PartitionObject {
                    path: "x".into(),
                    bytes: 3,
                    rows: 2,
                    batches: 1,
                    index: None,
                }],
            }],
        };
        assert_eq!(
            storage.read_manifest("node-1.abc.q1", 2, 0).await.unwrap(),
            None
        );
        assert!(storage.commit_manifest(&manifest(1)).await.unwrap());
        assert!(!storage.commit_manifest(&manifest(2)).await.unwrap());
        assert_eq!(
            storage.read_manifest("node-1.abc.q1", 2, 0).await.unwrap(),
            Some(manifest(1))
        );
        assert_eq!((manifest(1).rows(), manifest(1).bytes()), (2, 3));
        // The next generation is committed beside the first.
        let next = StageManifest {
            generation: 1,
            ..manifest(3)
        };
        assert!(storage.commit_manifest(&next).await.unwrap());
        assert_eq!(
            storage.read_manifest("node-1.abc.q1", 2, 1).await.unwrap(),
            Some(next)
        );
        assert_eq!(
            storage.read_manifest("node-1.abc.q1", 2, 0).await.unwrap(),
            Some(manifest(1))
        );
    }

    #[tokio::test]
    async fn queries_are_removed_when_done_or_expired() {
        let dir = tempfile::tempdir().unwrap();
        let storage = storage(dir.path()).await;
        for query in ["old", "running", "done"] {
            let id = AttemptId {
                query: query.into(),
                stage: 1,
                task: 0,
                attempt: 0,
            };
            let path = storage.partition_path(&id, 0);
            storage
                .write_partition(
                    &path,
                    schema(),
                    stream(vec![batch(0, 1)]),
                    ObjectCompression::Lz4,
                )
                .await
                .unwrap();
        }
        storage.remove_query("done").await.unwrap();
        let removed = storage
            .sweep(Duration::from_secs(3600), &|_| Sweep::Expire)
            .await
            .unwrap();
        assert!(removed.is_empty(), "nothing is an hour old: {removed:?}");
        let running = |query: &str| {
            if query == "running" {
                Sweep::Keep
            } else {
                Sweep::Expire
            }
        };
        let removed = storage.sweep(Duration::ZERO, &running).await.unwrap();
        assert_eq!(removed, ["old"]);
        let left: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(left, ["running"]);
    }

    #[tokio::test]
    async fn ended_queries_are_removed_whatever_their_age() {
        let dir = tempfile::tempdir().unwrap();
        let storage = storage(dir.path()).await;
        for query in ["ended", "elsewhere", "running"] {
            let id = AttemptId {
                query: query.into(),
                stage: 1,
                task: 0,
                attempt: 0,
            };
            let path = storage.partition_path(&id, 0);
            storage
                .write_partition(
                    &path,
                    schema(),
                    stream(vec![batch(0, 1)]),
                    ObjectCompression::Lz4,
                )
                .await
                .unwrap();
        }
        let rule = |query: &str| match query {
            "ended" => Sweep::Remove,
            "running" => Sweep::Keep,
            _ => Sweep::Expire,
        };
        // Nothing is an hour old, but the ended query goes.
        let removed = storage
            .sweep(Duration::from_secs(3600), &rule)
            .await
            .unwrap();
        assert_eq!(removed, ["ended"]);
        let mut left: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(left, ["elsewhere", "running"]);
    }
}
