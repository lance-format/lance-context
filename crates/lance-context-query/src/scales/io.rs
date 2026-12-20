//! Request counting for the intermediate storage of staged execution.
//!
//! Staged execution reaches its intermediate storage through
//! `ScalesStorage::store.inner`, plus two local directory removals that are
//! counted where they happen. [`ScalesStorage::with_io`] gives one scope (a
//! task attempt, the head stage or the coordination of a query on its owner,
//! one cleanup, one retention pass) a copy of the storage whose store counts
//! every request in that scope's [`IoCounters`], by operation and object
//! kind, in relaxed atomics. The cached store, its client and other queries
//! are untouched. The reader adds what only it knows: the readers it opened,
//! its passes over an index, the frames it delivered and their bytes, and the
//! bytes it delivered again after a read started over.
//!
//! A scope reaches this node's metrics once, when its last user drops it.
//!
//! Not counted: retries inside the object store client, the pages of one
//! listing, and the per-partition objects of old manifests on local storage.
//!
//! [`ScalesStorage::with_io`]: super::ScalesStorage::with_io

use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use bytes::Bytes;
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt};
use lance_io::object_store::WrappingObjectStore;
use object_store::list::PaginatedListStore;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as StoreResult,
    UploadPart,
};

/// Where the requests of a scope come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Phase {
    /// One attempt of a staged task, on the node that runs it.
    Task,
    /// The head stage of a staged query, on its owner.
    Head,
    /// The coordination of a staged query on its owner: manifest commits
    /// and reads, repair listings and range sampling.
    Coordinator,
    /// One removal of an attempt's or a query's outputs.
    Cleanup,
    /// One pass of the retention sweep.
    Retention,
}

impl Phase {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Phase::Task => "task",
            Phase::Head => "head",
            Phase::Coordinator => "coordinator",
            Phase::Cleanup => "cleanup",
            Phase::Retention => "retention",
        }
    }
}

/// A request to the intermediate storage, as staged execution makes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Op {
    Put,
    MultipartCreate,
    MultipartPart,
    MultipartComplete,
    MultipartAbort,
    Get,
    RangedGet,
    Head,
    List,
    Delete,
    /// The removal of a local directory, in one operation.
    DeletePrefix,
    Copy,
    Rename,
}

pub(crate) const OPS: [Op; 13] = [
    Op::Put,
    Op::MultipartCreate,
    Op::MultipartPart,
    Op::MultipartComplete,
    Op::MultipartAbort,
    Op::Get,
    Op::RangedGet,
    Op::Head,
    Op::List,
    Op::Delete,
    Op::DeletePrefix,
    Op::Copy,
    Op::Rename,
];

impl Op {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Op::Put => "put",
            Op::MultipartCreate => "multipart_create",
            Op::MultipartPart => "multipart_part",
            Op::MultipartComplete => "multipart_complete",
            Op::MultipartAbort => "multipart_abort",
            Op::Get => "get",
            Op::RangedGet => "ranged_get",
            Op::Head => "head",
            Op::List => "list",
            Op::Delete => "delete",
            Op::DeletePrefix => "delete_prefix",
            Op::Copy => "copy",
            Op::Rename => "rename",
        }
    }
}

/// What a request is about, by the name of its object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ObjectKind {
    /// `data.arrow`, or a `p<n>.arrow` partition object of an old manifest.
    Data,
    /// `partitions.index`.
    Index,
    /// A stage manifest, or the staging object a local commit renames.
    Manifest,
    /// Anything else, listings and prefixes included.
    Other,
}

pub(crate) const KINDS: [ObjectKind; 4] = [
    ObjectKind::Data,
    ObjectKind::Index,
    ObjectKind::Manifest,
    ObjectKind::Other,
];

impl ObjectKind {
    pub(crate) fn of(path: &Path) -> Self {
        match path.filename() {
            Some("data.arrow") => ObjectKind::Data,
            Some("partitions.index") => ObjectKind::Index,
            Some(name) if name.starts_with("manifest") => ObjectKind::Manifest,
            Some(name)
                if name
                    .strip_prefix('p')
                    .and_then(|name| name.strip_suffix(".arrow"))
                    .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())) =>
            {
                ObjectKind::Data
            }
            _ => ObjectKind::Other,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            ObjectKind::Data => "data",
            ObjectKind::Index => "index",
            ObjectKind::Manifest => "manifest",
            ObjectKind::Other => "other",
        }
    }
}

/// Upper bounds of the request size buckets: a request of `n` bytes falls
/// in the first bucket whose bound is at least `n`, or in a last, unbounded
/// one.
pub const SIZE_BUCKETS: [u64; 10] = [
    256,
    1 << 10,
    4 << 10,
    16 << 10,
    64 << 10,
    256 << 10,
    1 << 20,
    4 << 20,
    16 << 20,
    64 << 20,
];

const BUCKETS: usize = SIZE_BUCKETS.len() + 1;

/// The `size` label of each bucket in this node's metrics.
pub(crate) const SIZE_LABELS: [&str; BUCKETS] = [
    "256B", "1KiB", "4KiB", "16KiB", "64KiB", "256KiB", "1MiB", "4MiB", "16MiB", "64MiB", "larger",
];

pub(crate) fn size_bucket(bytes: u64) -> usize {
    SIZE_BUCKETS.partition_point(|bound| *bound < bytes)
}

/// How a task attempt ended, for the requests of the attempts that could not
/// report them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Outcome {
    Cancelled = 0,
    Succeeded = 1,
    Failed = 2,
}

impl Outcome {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Outcome::Cancelled => "cancelled",
            Outcome::Succeeded => "succeeded",
            Outcome::Failed => "failed",
        }
    }
}

/// The requests of one scope, and what its readers delivered.
#[derive(Debug)]
pub(crate) struct IoCounters {
    phase: Phase,
    outcome: AtomicU8,
    requests: [[AtomicU64; KINDS.len()]; OPS.len()],
    failed: [AtomicU64; OPS.len()],
    requested_bytes: [AtomicU64; KINDS.len()],
    written_bytes: [AtomicU64; KINDS.len()],
    listed_objects: AtomicU64,
    get_sizes: [AtomicU64; BUCKETS],
    put_sizes: [AtomicU64; BUCKETS],
    readers: AtomicU64,
    empty_readers: AtomicU64,
    index_reads: AtomicU64,
    frames: AtomicU64,
    used_bytes: AtomicU64,
    reread_bytes: AtomicU64,
    read_restarts: AtomicU64,
}

fn add(counter: &AtomicU64, value: u64) {
    if value > 0 {
        counter.fetch_add(value, Ordering::Relaxed);
    }
}

impl IoCounters {
    pub(crate) fn new(phase: Phase) -> Arc<Self> {
        Arc::new(Self {
            phase,
            outcome: AtomicU8::new(Outcome::Cancelled as u8),
            requests: [const { [const { AtomicU64::new(0) }; KINDS.len()] }; OPS.len()],
            failed: [const { AtomicU64::new(0) }; OPS.len()],
            requested_bytes: [const { AtomicU64::new(0) }; KINDS.len()],
            written_bytes: [const { AtomicU64::new(0) }; KINDS.len()],
            listed_objects: AtomicU64::new(0),
            get_sizes: [const { AtomicU64::new(0) }; BUCKETS],
            put_sizes: [const { AtomicU64::new(0) }; BUCKETS],
            readers: AtomicU64::new(0),
            empty_readers: AtomicU64::new(0),
            index_reads: AtomicU64::new(0),
            frames: AtomicU64::new(0),
            used_bytes: AtomicU64::new(0),
            reread_bytes: AtomicU64::new(0),
            read_restarts: AtomicU64::new(0),
        })
    }

    #[cfg(test)]
    pub(crate) fn phase(&self) -> Phase {
        self.phase
    }

    /// A task attempt ended; one dropped before it ended counts as cancelled.
    pub(crate) fn finished(&self, succeeded: bool) {
        let outcome = if succeeded {
            Outcome::Succeeded
        } else {
            Outcome::Failed
        };
        self.outcome.store(outcome as u8, Ordering::Relaxed);
    }

    pub(crate) fn outcome(&self) -> Outcome {
        match self.outcome.load(Ordering::Relaxed) {
            1 => Outcome::Succeeded,
            2 => Outcome::Failed,
            _ => Outcome::Cancelled,
        }
    }

    pub(crate) fn request(&self, op: Op, kind: ObjectKind) {
        add(&self.requests[op as usize][kind as usize], 1);
    }

    pub(crate) fn failed(&self, op: Op) {
        add(&self.failed[op as usize], 1);
    }

    fn read(&self, kind: ObjectKind, bytes: u64) {
        add(&self.requested_bytes[kind as usize], bytes);
        add(&self.get_sizes[size_bucket(bytes)], 1);
    }

    fn written(&self, kind: ObjectKind, bytes: u64) {
        add(&self.written_bytes[kind as usize], bytes);
        add(&self.put_sizes[size_bucket(bytes)], 1);
    }

    /// A reader opened an object, `empty` when the partition it reads has no
    /// frames.
    pub(crate) fn reader_opened(&self, empty: bool) {
        add(&self.readers, 1);
        add(&self.empty_readers, u64::from(empty));
    }

    /// A reader started a pass over an index.
    pub(crate) fn index_read(&self) {
        add(&self.index_reads, 1);
    }

    /// A reader delivered a frame of `bytes`, `again` when an earlier read of
    /// the same object had delivered it.
    pub(crate) fn frame(&self, bytes: u64, again: bool) {
        add(&self.frames, 1);
        add(
            if again {
                &self.reread_bytes
            } else {
                &self.used_bytes
            },
            bytes,
        );
    }

    /// A read of an object started over after a failure another read may
    /// avoid.
    pub(crate) fn read_restarted(&self) {
        add(&self.read_restarts, 1);
    }

    pub(crate) fn summary(&self) -> IoSummary {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        IoSummary {
            requests: std::array::from_fn(|op| {
                std::array::from_fn(|kind| load(&self.requests[op][kind]))
            }),
            failed: std::array::from_fn(|op| load(&self.failed[op])),
            requested_bytes: std::array::from_fn(|kind| load(&self.requested_bytes[kind])),
            written_bytes: std::array::from_fn(|kind| load(&self.written_bytes[kind])),
            listed_objects: load(&self.listed_objects),
            get_sizes: std::array::from_fn(|bucket| load(&self.get_sizes[bucket])),
            put_sizes: std::array::from_fn(|bucket| load(&self.put_sizes[bucket])),
            readers: load(&self.readers),
            empty_readers: load(&self.empty_readers),
            index_reads: load(&self.index_reads),
            frames: load(&self.frames),
            used_bytes: load(&self.used_bytes),
            reread_bytes: load(&self.reread_bytes),
            read_restarts: load(&self.read_restarts),
        }
    }
}

impl Drop for IoCounters {
    fn drop(&mut self) {
        crate::telemetry::scales_io(self.phase, self.outcome(), &self.summary());
    }
}

/// The counts of one scope at one moment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IoSummary {
    /// Requests by [`Op`] and [`ObjectKind`], failed ones included.
    pub(crate) requests: [[u64; KINDS.len()]; OPS.len()],
    /// The requests of each [`Op`] that failed.
    pub(crate) failed: [u64; OPS.len()],
    /// The bytes the successful GETs returned, by [`ObjectKind`].
    pub(crate) requested_bytes: [u64; KINDS.len()],
    /// The bytes of the PUTs and multipart parts, by [`ObjectKind`].
    pub(crate) written_bytes: [u64; KINDS.len()],
    /// Objects the listings returned.
    pub(crate) listed_objects: u64,
    /// GETs by [`SIZE_BUCKETS`], the last one unbounded.
    pub(crate) get_sizes: [u64; BUCKETS],
    /// PUTs and parts by [`SIZE_BUCKETS`], the last one unbounded.
    pub(crate) put_sizes: [u64; BUCKETS],
    pub(crate) readers: u64,
    pub(crate) empty_readers: u64,
    pub(crate) index_reads: u64,
    pub(crate) frames: u64,
    pub(crate) used_bytes: u64,
    pub(crate) reread_bytes: u64,
    pub(crate) read_restarts: u64,
}

impl IoSummary {
    /// Requests of `op` on objects of `kind`.
    #[cfg(test)]
    pub(crate) fn requests(&self, op: Op, kind: ObjectKind) -> u64 {
        self.requests[op as usize][kind as usize]
    }

    pub(crate) fn total_requests(&self) -> u64 {
        self.requests.iter().flatten().sum()
    }
}

/// Counts the requests of a store in one scope.
#[derive(Debug)]
pub(crate) struct Counting(pub(crate) Arc<IoCounters>);

impl WrappingObjectStore for Counting {
    fn wrap(&self, _store_prefix: &str, original: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
        Arc::new(CountingStore {
            inner: original,
            io: Arc::clone(&self.0),
        })
    }

    // Staged execution never pages through a listing: keep the pushdown.
    fn wrap_paginated(
        &self,
        _store_prefix: &str,
        original: Arc<dyn PaginatedListStore>,
    ) -> Option<Arc<dyn PaginatedListStore>> {
        Some(original)
    }
}

#[derive(Debug)]
struct CountingStore {
    inner: Arc<dyn ObjectStore>,
    io: Arc<IoCounters>,
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Counting({})", self.inner)
    }
}

impl CountingStore {
    fn counted<T>(&self, op: Op, result: StoreResult<T>) -> StoreResult<T> {
        if result.is_err() {
            self.io.failed(op);
        }
        result
    }

    /// A listing, counted as one request, and the objects it returns.
    fn listing(
        &self,
        objects: BoxStream<'static, StoreResult<ObjectMeta>>,
    ) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.io.request(Op::List, ObjectKind::Other);
        let io = Arc::clone(&self.io);
        objects
            .inspect(move |object| match object {
                Ok(_) => add(&io.listed_objects, 1),
                Err(_) => io.failed(Op::List),
            })
            .boxed()
    }
}

#[async_trait::async_trait]
#[deny(clippy::missing_trait_methods)]
impl ObjectStore for CountingStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> StoreResult<PutResult> {
        let kind = ObjectKind::of(location);
        self.io.request(Op::Put, kind);
        self.io.written(kind, payload.content_length() as u64);
        let result = self.inner.put_opts(location, payload, opts).await;
        self.counted(Op::Put, result)
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> StoreResult<Box<dyn MultipartUpload>> {
        let kind = ObjectKind::of(location);
        self.io.request(Op::MultipartCreate, kind);
        let result = self.inner.put_multipart_opts(location, opts).await;
        let upload = self.counted(Op::MultipartCreate, result)?;
        Ok(Box::new(CountingUpload {
            inner: upload,
            io: Arc::clone(&self.io),
            kind,
        }))
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> StoreResult<GetResult> {
        let kind = ObjectKind::of(location);
        let op = if options.head {
            Op::Head
        } else if options.range.is_some() {
            Op::RangedGet
        } else {
            Op::Get
        };
        self.io.request(op, kind);
        let result = self.inner.get_opts(location, options).await;
        if let (Ok(response), false) = (&result, op == Op::Head) {
            self.io.read(
                kind,
                response.range.end.saturating_sub(response.range.start),
            );
        }
        self.counted(op, result)
    }

    // Counted as one ranged GET per range: staged execution does not use it,
    // and the store decides how it serves the ranges.
    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> StoreResult<Vec<Bytes>> {
        let kind = ObjectKind::of(location);
        for _ in ranges {
            self.io.request(Op::RangedGet, kind);
        }
        let result = self.inner.get_ranges(location, ranges).await;
        if let Ok(parts) = &result {
            for part in parts {
                self.io.read(kind, part.len() as u64);
            }
        }
        self.counted(Op::RangedGet, result)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, StoreResult<Path>>,
    ) -> BoxStream<'static, StoreResult<Path>> {
        // An error of the input (a listing) passes through the output: it is
        // not a failed deletion.
        let passed = Arc::new(AtomicU64::new(0));
        let io = Arc::clone(&self.io);
        let input = Arc::clone(&passed);
        let locations = locations
            .inspect(move |location| match location {
                Ok(path) => io.request(Op::Delete, ObjectKind::of(path)),
                Err(_) => add(&input, 1),
            })
            .boxed();
        let io = Arc::clone(&self.io);
        self.inner
            .delete_stream(locations)
            .inspect(move |deleted| {
                if deleted.is_err()
                    && passed
                        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
                        .is_err()
                {
                    io.failed(Op::Delete);
                }
            })
            .boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.listing(self.inner.list(prefix))
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.listing(self.inner.list_with_offset(prefix, offset))
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StoreResult<ListResult> {
        self.io.request(Op::List, ObjectKind::Other);
        let result = self.inner.list_with_delimiter(prefix).await;
        if let Ok(listed) = &result {
            add(&self.io.listed_objects, listed.objects.len() as u64);
        }
        self.counted(Op::List, result)
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> StoreResult<()> {
        self.io.request(Op::Copy, ObjectKind::of(from));
        let result = self.inner.copy_opts(from, to, options).await;
        self.counted(Op::Copy, result)
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> StoreResult<()> {
        self.io.request(Op::Rename, ObjectKind::of(from));
        let result = self.inner.rename_opts(from, to, options).await;
        self.counted(Op::Rename, result)
    }
}

#[derive(Debug)]
struct CountingUpload {
    inner: Box<dyn MultipartUpload>,
    io: Arc<IoCounters>,
    kind: ObjectKind,
}

#[async_trait::async_trait]
impl MultipartUpload for CountingUpload {
    fn put_part(&mut self, payload: PutPayload) -> UploadPart {
        self.io.request(Op::MultipartPart, self.kind);
        self.io.written(self.kind, payload.content_length() as u64);
        let io = Arc::clone(&self.io);
        self.inner
            .put_part(payload)
            .inspect(move |result| {
                if result.is_err() {
                    io.failed(Op::MultipartPart);
                }
            })
            .boxed()
    }

    async fn complete(&mut self) -> StoreResult<PutResult> {
        self.io.request(Op::MultipartComplete, self.kind);
        let result = self.inner.complete().await;
        if result.is_err() {
            self.io.failed(Op::MultipartComplete);
        }
        result
    }

    async fn abort(&mut self) -> StoreResult<()> {
        self.io.request(Op::MultipartAbort, self.kind);
        let result = self.inner.abort().await;
        if result.is_err() {
            self.io.failed(Op::MultipartAbort);
        }
        result
    }
}

#[cfg(test)]
#[path = "io/tests.rs"]
mod tests;
