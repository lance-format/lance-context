//! Replayable results: a node-local spool that keeps a query's complete result
//! on disk, so any request can read it again, from any row, until it expires.
//!
//! A query submitted as replayable writes its batches to its own spool
//! directory instead of a channel to one reader. Each batch is one frame: a
//! self-contained Arrow IPC stream (schema and batch), checked by its SHA-256
//! when read. Readers find frames through the spool's in-memory index, so they
//! can follow a query while it runs and skip whole frames to reach an offset.
//! When execution succeeds the data file is synced and `manifest.json`, the
//! committed description of the result (rows, bytes, frames and their
//! checksums), is written and synced before the result counts as committed.
//!
//! Bounds: every frame is charged against the node's spool budget and the
//! query's limit before it is written; a frame that does not fit fails the
//! query. A node keeps at most `max_results` spools. A committed spool is
//! readable for its time to live, counted from when it is published as
//! committed; expiry or deletion ends the reads still under way, and its files
//! go once the last reader stopped. A process removes the spools that earlier
//! processes of its node left behind when it starts.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant, SystemTime};

use arrow_array::RecordBatch;
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::SchemaRef;
use sha2::{Digest, Sha256};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use super::handle::ErrorInfo;
use super::id::QueryId;
use crate::error::{ErrorCode, QueryError};
use crate::result::SchemaInfo;

/// Name of a spool's data file.
const DATA_FILE: &str = "results.arrows";
/// Name of a committed spool's manifest.
const MANIFEST_FILE: &str = "manifest.json";
/// The longest time to live a result spool accepts: 30 days.
pub const MAX_RESULT_SPOOL_TTL: Duration = Duration::from_secs(30 * 24 * 3600);

/// Where a node keeps replayable results, and their bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResultSpoolConfig {
    /// Directory for the spools of the node processes that use it; each
    /// process keeps its own under `<dir>/<node id>/<process instance>`.
    pub dir: PathBuf,
    /// Bytes all of this node's spools may hold, committed or being written.
    pub max_bytes: u64,
    /// Bytes one query's spool may hold.
    pub max_query_bytes: u64,
    /// How long a committed result stays readable, at most
    /// [`MAX_RESULT_SPOOL_TTL`].
    pub ttl: Duration,
    /// Replayable results kept at once, being written or committed.
    pub max_results: usize,
}

impl ResultSpoolConfig {
    /// A spool of `max_bytes` in `dir`: a quarter of it for one query, a
    /// time to live of one hour and at most 1,024 results.
    pub fn new(dir: impl Into<PathBuf>, max_bytes: u64) -> Self {
        Self {
            dir: dir.into(),
            max_bytes,
            max_query_bytes: (max_bytes / 4).max(1),
            ttl: Duration::from_secs(3600),
            max_results: 1024,
        }
    }

    pub fn validate(&self) -> Result<(), QueryError> {
        if self.max_bytes == 0 || self.max_query_bytes == 0 {
            return Err(QueryError::invalid_request(
                "the result spool needs positive node and query byte limits",
            ));
        }
        if self.max_query_bytes > self.max_bytes {
            return Err(QueryError::invalid_request(format!(
                "the result spool's query limit ({} bytes) exceeds its node limit ({} bytes)",
                self.max_query_bytes, self.max_bytes
            )));
        }
        if self.ttl.is_zero() || self.max_results == 0 {
            return Err(QueryError::invalid_request(
                "the result spool's time to live and result count must be positive",
            ));
        }
        if self.ttl > MAX_RESULT_SPOOL_TTL {
            return Err(QueryError::invalid_request(format!(
                "the result spool's time to live ({} s) exceeds its maximum of {} s",
                self.ttl.as_secs(),
                MAX_RESULT_SPOOL_TTL.as_secs()
            )));
        }
        if self.dir.as_os_str().is_empty() {
            return Err(QueryError::invalid_request(
                "the result spool needs a directory",
            ));
        }
        Ok(())
    }
}

/// A node's result spool, as its pool status reports it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ResultSpoolStatus {
    pub max_bytes: u64,
    pub max_query_bytes: u64,
    pub max_results: usize,
    pub ttl_seconds: u64,
    /// Results being written or readable.
    pub results: usize,
    /// Bytes the node's spools hold, including results that expired or were
    /// deleted while their last reads finish.
    pub bytes: u64,
}

/// A replayable result as a query's status reports it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ReplayInfo {
    /// `writing` (execution is adding rows; readers follow it), `committed`
    /// (complete and readable until `expires_at`), `failed` (the query did
    /// not succeed) or `discarded` (it expired or was deleted).
    pub state: &'static str,
    /// Rows and encoded bytes spooled so far.
    pub rows: u64,
    pub bytes: u64,
    /// RFC 3339 time a committed result stops being readable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<String>,
    /// Why the result cannot be read: the error that failed the query, or
    /// why a discarded result went (it expired, was deleted, or its node is
    /// shutting down).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorInfo>,
}

fn rfc3339(time: SystemTime) -> String {
    chrono::DateTime::<chrono::Utc>::from(time).to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

fn io_error(context: &str, error: std::io::Error) -> QueryError {
    let code = if error.kind() == std::io::ErrorKind::StorageFull {
        ErrorCode::ResourcesExhausted
    } else {
        ErrorCode::Internal
    };
    QueryError::new(code, format!("result spool: {context}: {error}"))
}

fn joined<T>(result: Result<T, tokio::task::JoinError>) -> Result<T, QueryError> {
    result.map_err(|error| QueryError::new(ErrorCode::Internal, format!("result spool: {error}")))
}

/// One spooled batch.
#[derive(Debug, Clone, Copy)]
struct Frame {
    offset: u64,
    bytes: u64,
    rows: u64,
    sha256: [u8; 32],
}

#[derive(Debug, Clone)]
enum Status {
    Writing,
    Committed {
        expires: Instant,
        expires_at: SystemTime,
    },
    Failed(QueryError),
}

#[derive(Debug)]
struct State {
    status: Status,
    /// Why the result was discarded: it expired, was deleted, or its node is
    /// stopping. Reads stop, and new reads and writes are refused.
    discarded: Option<QueryError>,
    frames: Vec<Frame>,
    rows: u64,
    bytes: u64,
}

/// One query's spool, shared by its writer, the node's index and readers.
/// Dropping the last holder releases its bytes and removes its files.
pub(crate) struct Spool {
    token: String,
    dir: PathBuf,
    schema: SchemaRef,
    reserved: Arc<AtomicU64>,
    max_bytes: u64,
    max_query_bytes: u64,
    ttl: Duration,
    node: Weak<ResultSpools>,
    state: Mutex<State>,
    /// Bumped on every change readers wait for.
    changed: watch::Sender<u64>,
    /// Cancelled when the result is discarded, so reads that wait on
    /// something else, such as a slow client, stop too. A failed result
    /// lets its reads finish what was written first.
    stopped: CancellationToken,
}

impl std::fmt::Debug for Spool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.state();
        f.debug_struct("Spool")
            .field("dir", &self.dir)
            .field("status", &state.status)
            .field("rows", &state.rows)
            .field("bytes", &state.bytes)
            .finish_non_exhaustive()
    }
}

impl Drop for Spool {
    fn drop(&mut self) {
        let bytes = self
            .state
            .get_mut()
            .map_or_else(|poisoned| poisoned.into_inner().bytes, |state| state.bytes);
        self.reserved.fetch_sub(bytes, Ordering::AcqRel);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Spool {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn notify(&self) {
        self.changed.send_modify(|version| *version += 1);
    }

    /// The status a query reports for this spool.
    pub(crate) fn info(&self) -> ReplayInfo {
        let state = self.state();
        let (name, expires_at, error) = match (&state.status, &state.discarded) {
            (Status::Failed(error), _) => ("failed", None, Some(ErrorInfo::from(error))),
            (_, Some(error)) => ("discarded", None, Some(ErrorInfo::from(error))),
            (Status::Writing, None) => ("writing", None, None),
            (Status::Committed { expires_at, .. }, None) => {
                ("committed", Some(rfc3339(*expires_at)), None)
            }
        };
        ReplayInfo {
            state: name,
            rows: state.rows,
            bytes: state.bytes,
            expires_at,
            error,
        }
    }

    /// When reads of this result can stop waiting: its expiry once it is
    /// committed, otherwise `deadline` (the query's) plus its time to live.
    pub(crate) fn read_deadline(&self, deadline: Instant) -> Instant {
        match self.state().status {
            Status::Committed { expires, .. } => expires,
            _ => deadline + self.ttl,
        }
    }

    /// Whether a committed result reached its expiry at `now`.
    pub(crate) fn expired(&self, now: Instant) -> bool {
        let state = self.state();
        matches!(state.status, Status::Committed { expires, .. } if now >= expires)
            && state.discarded.is_none()
    }

    /// Whether the result is being written or can be read.
    pub(crate) fn readable(&self) -> bool {
        let state = self.state();
        !matches!(state.status, Status::Failed(_)) && state.discarded.is_none()
    }

    /// Cancelled when the result is discarded.
    pub(crate) fn stopped(&self) -> CancellationToken {
        self.stopped.clone()
    }

    /// Why reads under way stop at once: the result was discarded, or it
    /// expired.
    fn stopped_error(&self, state: &State) -> Option<QueryError> {
        if let Some(error) = &state.discarded {
            return Some(error.clone());
        }
        match state.status {
            Status::Committed { expires, .. } if Instant::now() >= expires => {
                Some(self.expired_error())
            }
            _ => None,
        }
    }

    /// Why the result cannot be read or written: its query failed, or reads
    /// stopped.
    fn unreadable(&self, state: &State) -> Option<QueryError> {
        match &state.status {
            Status::Failed(error) => Some(error.clone()),
            _ => self.stopped_error(state),
        }
    }

    /// The error a read that stopped early reports, if the result failed,
    /// was discarded or expired.
    pub(crate) fn error(&self) -> Option<QueryError> {
        self.unreadable(&self.state())
    }

    /// Where the rows after row `next` start: `Some(next)` while rows follow
    /// it or may still be written, `None` at the end of a committed result.
    /// Lets a page that ends at `next` decide without reading on. Fails as a
    /// read would.
    pub(crate) fn continues_at(&self, next: u64) -> Result<Option<u64>, QueryError> {
        let state = self.state();
        if let Some(error) = self.unreadable(&state) {
            return Err(error);
        }
        Ok(match state.status {
            Status::Committed { .. } if next >= state.rows => None,
            _ => Some(next),
        })
    }

    /// The error reads get once the result expired.
    pub(crate) fn expired_error(&self) -> QueryError {
        let ttl = if self.ttl.subsec_millis() == 0 {
            format!("{} s", self.ttl.as_secs())
        } else {
            format!("{} ms", self.ttl.as_millis())
        };
        QueryError::new(
            ErrorCode::QueryExpired,
            format!("the replayable result expired {ttl} after it was committed"),
        )
    }

    /// Charge `bytes` more to the query's limit and the node's budget,
    /// unless the result already failed or was discarded.
    fn reserve(&self, bytes: u64) -> Result<(), QueryError> {
        let mut state = self.state();
        if let Some(error) = self.unreadable(&state) {
            return Err(error);
        }
        if state.bytes.saturating_add(bytes) > self.max_query_bytes {
            return Err(QueryError::new(
                ErrorCode::ResourcesExhausted,
                format!(
                    "the replayable result exceeds the result spool's limit of {} bytes for \
                     one query (SQL_RESULT_SPOOL_QUERY_BYTES)",
                    self.max_query_bytes
                ),
            ));
        }
        let mut current = self.reserved.load(Ordering::Acquire);
        loop {
            if current.saturating_add(bytes) > self.max_bytes {
                return Err(QueryError::new(
                    ErrorCode::ResourcesExhausted,
                    format!(
                        "this node's result spool is full: {current} of {} bytes are held \
                         (SQL_RESULT_SPOOL_BYTES)",
                        self.max_bytes
                    ),
                ));
            }
            match self.reserved.compare_exchange_weak(
                current,
                current + bytes,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
        state.bytes += bytes;
        Ok(())
    }

    fn push(&self, frame: Frame) {
        let mut state = self.state();
        state.rows += frame.rows;
        state.frames.push(frame);
        drop(state);
        self.notify();
    }

    /// Mark the result committed: readable for its time to live from now.
    fn commit(&self) {
        let mut state = self.state();
        if matches!(state.status, Status::Writing) {
            state.status = Status::Committed {
                expires: Instant::now() + self.ttl,
                expires_at: SystemTime::now() + self.ttl,
            };
        }
        drop(state);
        self.notify();
    }

    /// End a spool that will not be committed; its readers get `error`.
    pub(crate) fn fail(&self, error: QueryError) {
        let mut state = self.state();
        if matches!(state.status, Status::Writing) {
            state.status = Status::Failed(error);
        }
        drop(state);
        self.notify();
        self.unregister();
    }

    /// End the reads of a result with `error`, refuse new reads and writes,
    /// and drop it from the node's index; its files go when its last reader
    /// stopped. A result discarded before it is published stays discarded.
    pub(crate) fn discard(&self, error: QueryError) {
        let mut state = self.state();
        if !matches!(state.status, Status::Failed(_)) {
            state.discarded.get_or_insert(error);
        }
        drop(state);
        self.stopped.cancel();
        self.notify();
        self.unregister();
    }

    fn unregister(&self) {
        if let Some(node) = self.node.upgrade() {
            node.remove(&self.token, self);
        }
    }

    /// A reader from row `offset`, or the error a new read gets: the
    /// query's failure, or why the result was discarded or expired.
    pub(crate) fn reader(self: &Arc<Self>, offset: u64) -> Result<SpoolReader, QueryError> {
        let state = self.state();
        if let Some(error) = self.unreadable(&state) {
            return Err(error);
        }
        if matches!(state.status, Status::Committed { .. }) && offset > state.rows {
            return Err(QueryError::invalid_request(format!(
                "offset {offset} is past the end of the result ({} rows)",
                state.rows
            )));
        }
        drop(state);
        Ok(SpoolReader {
            spool: Arc::clone(self),
            changed: self.changed.subscribe(),
            file: None,
            next_frame: 0,
            skip: offset,
        })
    }

    fn manifest(&self, query_id: &str, written_at: SystemTime) -> serde_json::Value {
        let state = self.state();
        let mut first_row = 0;
        let frames: Vec<serde_json::Value> = state
            .frames
            .iter()
            .map(|frame| {
                let entry = serde_json::json!({
                    "offset": frame.offset,
                    "bytes": frame.bytes,
                    "rows": frame.rows,
                    "first_row": first_row,
                    "sha256": hex(&frame.sha256),
                });
                first_row += frame.rows;
                entry
            })
            .collect();
        serde_json::json!({
            "version": 1,
            "query_id": query_id,
            "schema": SchemaInfo::new(&self.schema),
            "rows": state.rows,
            "bytes": state.bytes,
            "data": DATA_FILE,
            "frames": frames,
            "written_at": rfc3339(written_at),
            "ttl_ms": self.ttl.as_millis() as u64,
        })
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Encode one batch as a self-contained Arrow IPC stream.
fn encode_frame(batch: &RecordBatch) -> Result<Vec<u8>, QueryError> {
    let encode = || -> Result<Vec<u8>, arrow_schema::ArrowError> {
        let mut buffer = Vec::new();
        let mut writer = StreamWriter::try_new(&mut buffer, &batch.schema())?;
        writer.write(batch)?;
        writer.finish()?;
        drop(writer);
        Ok(buffer)
    };
    encode().map_err(|error| {
        QueryError::new(
            ErrorCode::Internal,
            format!("result spool: cannot encode a batch: {error}"),
        )
    })
}

/// Writes one query's batches to its spool.
#[derive(Debug)]
pub(crate) struct SpoolWriter {
    spool: Arc<Spool>,
    query_id: String,
    file: Option<File>,
    offset: u64,
    finished: bool,
}

impl SpoolWriter {
    pub(crate) fn spool(&self) -> &Arc<Spool> {
        &self.spool
    }

    /// Spool one batch: charge it, write it and make it readable.
    pub(crate) async fn append(&mut self, batch: &RecordBatch) -> Result<(), QueryError> {
        let encoded = encode_frame(batch)?;
        let bytes = encoded.len() as u64;
        self.spool.reserve(bytes)?;
        let sha256: [u8; 32] = Sha256::digest(&encoded).into();
        let mut file = self
            .file
            .take()
            .ok_or_else(|| QueryError::new(ErrorCode::Internal, "result spool: writer closed"))?;
        let (file, written) = joined(
            tokio::task::spawn_blocking(move || {
                let written = file.write_all(&encoded);
                (file, written)
            })
            .await,
        )?;
        self.file = Some(file);
        written.map_err(|error| io_error("cannot write the result", error))?;
        self.spool.push(Frame {
            offset: self.offset,
            bytes,
            rows: batch.num_rows() as u64,
            sha256,
        });
        self.offset += bytes;
        Ok(())
    }

    /// Sync the data and write the committed manifest. The result is not yet
    /// readable as committed: [`CommittedSpool::publish`] makes it so once the
    /// query's success is recorded. A failure fails the spool too.
    pub(crate) async fn commit(mut self) -> Result<CommittedSpool, QueryError> {
        let written = self.write_manifest().await;
        self.finished = true;
        match written {
            Ok(()) => Ok(CommittedSpool {
                spool: Arc::clone(&self.spool),
                published: false,
            }),
            Err(error) => {
                self.spool.fail(error.clone());
                Err(error)
            }
        }
    }

    /// Sync the data file, then write and sync the manifest.
    async fn write_manifest(&mut self) -> Result<(), QueryError> {
        let file = self
            .file
            .take()
            .ok_or_else(|| QueryError::new(ErrorCode::Internal, "result spool: writer closed"))?;
        let dir = self.spool.dir.clone();
        let manifest = self.spool.manifest(&self.query_id, SystemTime::now());
        let manifest = serde_json::to_vec_pretty(&manifest).unwrap_or_default();
        joined(
            tokio::task::spawn_blocking(move || -> std::io::Result<()> {
                file.sync_all()?;
                let staged = dir.join(format!("{MANIFEST_FILE}.tmp"));
                let mut output = File::create(&staged)?;
                output.write_all(&manifest)?;
                output.sync_all()?;
                std::fs::rename(&staged, dir.join(MANIFEST_FILE))?;
                File::open(&dir)?.sync_all()
            })
            .await,
        )?
        .map_err(|error| io_error("cannot commit the result", error))
    }

    /// End the spool without committing it.
    pub(crate) fn abort(mut self, error: QueryError) {
        self.finished = true;
        self.spool.fail(error);
    }
}

impl Drop for SpoolWriter {
    fn drop(&mut self) {
        if !self.finished {
            self.spool.fail(QueryError::new(
                ErrorCode::Cancelled,
                "the query stopped before its replayable result was committed",
            ));
        }
    }
}

/// A spool whose data and manifest are durable, waiting for the query's
/// success to be recorded.
#[derive(Debug)]
pub(crate) struct CommittedSpool {
    spool: Arc<Spool>,
    published: bool,
}

impl CommittedSpool {
    /// Make the result readable as committed for its time to live, which
    /// counts from now.
    pub(crate) fn publish(mut self) {
        self.published = true;
        self.spool.commit();
    }

    /// Drop the result: the query did not succeed after all.
    pub(crate) fn abort(mut self, error: QueryError) {
        self.published = true;
        self.spool.fail(error);
    }
}

impl Drop for CommittedSpool {
    fn drop(&mut self) {
        if !self.published {
            self.spool.fail(QueryError::new(
                ErrorCode::Cancelled,
                "the query did not record its success, so its replayable result was dropped",
            ));
        }
    }
}

/// Reads a spooled result from a row offset, following it while it is written.
#[derive(Debug)]
pub(crate) struct SpoolReader {
    spool: Arc<Spool>,
    changed: watch::Receiver<u64>,
    file: Option<File>,
    next_frame: usize,
    /// Rows still to skip to reach the requested offset.
    skip: u64,
}

impl SpoolReader {
    pub(crate) fn spool(&self) -> &Arc<Spool> {
        &self.spool
    }

    /// The next batch, `None` at the end of a committed result, or the error
    /// that ended the query.
    pub(crate) async fn next(&mut self) -> Result<Option<RecordBatch>, QueryError> {
        loop {
            // Mark the current version seen before reading the state, so a
            // change after this read wakes the wait below.
            self.changed.borrow_and_update();
            let (frame, status) = {
                let state = self.spool.state();
                if let Some(error) = self.spool.stopped_error(&state) {
                    return Err(error);
                }
                (
                    state.frames.get(self.next_frame).copied(),
                    state.status.clone(),
                )
            };
            if let Some(frame) = frame {
                self.next_frame += 1;
                if self.skip >= frame.rows {
                    self.skip -= frame.rows;
                    continue;
                }
                let batch = self.read(frame).await?;
                let skip = std::mem::take(&mut self.skip) as usize;
                if skip > 0 {
                    return Ok(Some(batch.slice(skip, batch.num_rows() - skip)));
                }
                return Ok(Some(batch));
            }
            match status {
                Status::Failed(error) => return Err(error),
                Status::Committed { .. } if self.skip > 0 => {
                    return Err(QueryError::invalid_request(format!(
                        "the offset is past the end of the result ({} rows)",
                        self.spool.state().rows
                    )))
                }
                Status::Committed { .. } => return Ok(None),
                Status::Writing => {
                    // The spool holds the sender, and this reader the spool.
                    let _ = self.changed.changed().await;
                }
            }
        }
    }

    async fn read(&mut self, frame: Frame) -> Result<RecordBatch, QueryError> {
        let file = match self.file.take() {
            Some(file) => file,
            None => {
                let path = self.spool.dir.join(DATA_FILE);
                joined(tokio::task::spawn_blocking(move || File::open(path)).await)?
                    .map_err(|error| io_error("cannot open the result", error))?
            }
        };
        let (file, bytes) = joined(
            tokio::task::spawn_blocking(move || {
                let mut file = file;
                let mut bytes = vec![0; frame.bytes as usize];
                let read = file
                    .seek(SeekFrom::Start(frame.offset))
                    .and_then(|_| file.read_exact(&mut bytes));
                (file, read.map(|()| bytes))
            })
            .await,
        )?;
        self.file = Some(file);
        let bytes = bytes.map_err(|error| io_error("cannot read the result", error))?;
        let damaged = |detail: String| {
            QueryError::new(
                ErrorCode::Internal,
                format!(
                    "result spool: the spooled result is damaged at byte {}: {detail}",
                    frame.offset
                ),
            )
        };
        let sha256: [u8; 32] = Sha256::digest(&bytes).into();
        if sha256 != frame.sha256 {
            return Err(damaged("its checksum does not match".into()));
        }
        let mut reader =
            StreamReader::try_new(Cursor::new(bytes), None).map_err(|e| damaged(e.to_string()))?;
        match reader.next() {
            Some(Ok(batch)) if batch.num_rows() as u64 == frame.rows => Ok(batch),
            Some(Ok(_)) => Err(damaged("its row count does not match".into())),
            Some(Err(error)) => Err(damaged(error.to_string())),
            None => Err(damaged("it holds no batch".into())),
        }
    }
}

/// The spools of this node process.
#[derive(Debug)]
pub(crate) struct ResultSpools {
    config: ResultSpoolConfig,
    /// `<dir>/<node id>/<instance>`.
    root: PathBuf,
    reserved: Arc<AtomicU64>,
    entries: Mutex<HashMap<String, Arc<Spool>>>,
}

impl ResultSpools {
    /// Prepare this process's spool directory, removing the spools earlier
    /// processes of `node` left: their queries ended with them.
    pub(crate) fn open(
        config: ResultSpoolConfig,
        node: &str,
        instance: &str,
    ) -> Result<Arc<Self>, QueryError> {
        config.validate()?;
        if matches!(node, "." | "..") || matches!(instance, "" | "." | "..") {
            return Err(QueryError::invalid_request(format!(
                "node id {node:?} cannot name a result spool directory"
            )));
        }
        let node_dir = config.dir.join(node);
        std::fs::create_dir_all(&node_dir)
            .map_err(|error| io_error("cannot create its directory", error))?;
        for entry in std::fs::read_dir(&node_dir)
            .map_err(|error| io_error("cannot list its directory", error))?
        {
            let entry = entry.map_err(|error| io_error("cannot list its directory", error))?;
            if entry.file_name() != instance {
                let path = entry.path();
                let removed = if path.is_dir() {
                    std::fs::remove_dir_all(&path)
                } else {
                    std::fs::remove_file(&path)
                };
                removed.map_err(|error| {
                    io_error(&format!("cannot remove {}", path.display()), error)
                })?;
            }
        }
        let root = node_dir.join(instance);
        std::fs::create_dir_all(&root)
            .map_err(|error| io_error("cannot create its directory", error))?;
        Ok(Arc::new(Self {
            config,
            root,
            reserved: Arc::new(AtomicU64::new(0)),
            entries: Mutex::new(HashMap::new()),
        }))
    }

    fn entries(&self) -> std::sync::MutexGuard<'_, HashMap<String, Arc<Spool>>> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The spool's limits and what it holds.
    pub(crate) fn status(&self) -> ResultSpoolStatus {
        ResultSpoolStatus {
            max_bytes: self.config.max_bytes,
            max_query_bytes: self.config.max_query_bytes,
            max_results: self.config.max_results,
            ttl_seconds: self.config.ttl.as_secs(),
            results: self.entries().len(),
            bytes: self.reserved.load(Ordering::Acquire),
        }
    }

    /// The directory of this process's spools.
    #[cfg(test)]
    pub(crate) fn root(&self) -> &std::path::Path {
        &self.root
    }

    /// Start the spool of query `id`.
    pub(crate) fn create(
        self: &Arc<Self>,
        id: &QueryId,
        schema: SchemaRef,
    ) -> Result<SpoolWriter, QueryError> {
        let token = id.token().to_string();
        // Counted again when registered; this check only avoids creating
        // files for a spool that will be refused.
        self.check_count(self.entries().len())?;
        let dir = self.root.join(&token);
        std::fs::create_dir(&dir).map_err(|error| io_error("cannot create a spool", error))?;
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(dir.join(DATA_FILE));
        let file = match file {
            Ok(file) => file,
            Err(error) => {
                let _ = std::fs::remove_dir_all(&dir);
                return Err(io_error("cannot create a spool", error));
            }
        };
        let (changed, _) = watch::channel(0);
        let spool = Arc::new(Spool {
            token: token.clone(),
            dir,
            schema,
            reserved: Arc::clone(&self.reserved),
            max_bytes: self.config.max_bytes,
            max_query_bytes: self.config.max_query_bytes,
            ttl: self.config.ttl,
            node: Arc::downgrade(self),
            state: Mutex::new(State {
                status: Status::Writing,
                discarded: None,
                frames: Vec::new(),
                rows: 0,
                bytes: 0,
            }),
            changed,
            stopped: CancellationToken::new(),
        });
        {
            let mut entries = self.entries();
            if let Err(error) = self.check_count(entries.len()) {
                drop(entries);
                // Dropping the spool removes its directory.
                drop(spool);
                return Err(error);
            }
            entries.insert(token, Arc::clone(&spool));
        }
        Ok(SpoolWriter {
            spool,
            query_id: id.to_string(),
            file: Some(file),
            offset: 0,
            finished: false,
        })
    }

    fn check_count(&self, held: usize) -> Result<(), QueryError> {
        if held >= self.config.max_results {
            return Err(QueryError::new(
                ErrorCode::Overloaded,
                format!(
                    "this node holds its maximum of {} replayable results \
                     (SQL_RESULT_SPOOL_MAX_RESULTS); delete results you no longer need, \
                     or retry later",
                    self.config.max_results
                ),
            ));
        }
        Ok(())
    }

    fn remove(&self, token: &str, spool: &Spool) {
        let mut entries = self.entries();
        if entries
            .get(token)
            .is_some_and(|entry| std::ptr::eq(Arc::as_ptr(entry), spool))
        {
            entries.remove(token);
        }
    }

    /// Discard every spool: the node is stopping.
    pub(crate) fn clear(&self) {
        let spools: Vec<Arc<Spool>> = self.entries().drain().map(|(_, spool)| spool).collect();
        for spool in spools {
            spool.discard(QueryError::new(
                ErrorCode::ShuttingDown,
                "the node is shutting down; its replayable results are gone",
            ));
        }
    }
}

#[cfg(test)]
mod tests;
