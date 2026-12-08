//! One turn buffer shared by every shard and lane. RAM entries hold a charge
//! from the caller pool; when the RAM budget (or the pool) is full, entries
//! spill to Arrow IPC files in the spill directory; when the spill budget is
//! full too, `push` waits. Per-shard FIFO order is preserved.
use std::{
    collections::{BTreeMap, VecDeque},
    path::PathBuf,
    sync::{Arc, Mutex},
};

use anyhow::{ensure, Context, Result};
use arrow_array::RecordBatch;
use lance_context_wal::replication::runtime::client::payload_memory::{Pool, Reservation};
use tokio::sync::Notify;

use super::metrics::{Metrics, PullReason, PullSnapshot};

enum Entry {
    Ram {
        seq: u64,
        queued_at: std::time::Instant,
        stamp: Option<super::CommitStamp>,
        batch: RecordBatch,
        bytes: usize,
        _charge: Arc<dyn Reservation>,
    },
    Spilled {
        seq: u64,
        queued_at: std::time::Instant,
        stamp: Option<super::CommitStamp>,
        path: PathBuf,
        rows: usize,
        bytes: usize,
        file_bytes: u64,
    },
}

impl Entry {
    fn rows(&self) -> usize {
        match self {
            Entry::Ram { batch, .. } => batch.num_rows(),
            Entry::Spilled { rows, .. } => *rows,
        }
    }
    fn seq(&self) -> u64 {
        match self {
            Entry::Ram { seq, .. } | Entry::Spilled { seq, .. } => *seq,
        }
    }
    fn bytes(&self) -> usize {
        match self {
            Entry::Ram { bytes, .. } | Entry::Spilled { bytes, .. } => *bytes,
        }
    }

    fn queued_at(&self) -> std::time::Instant {
        match self {
            Entry::Ram { queued_at, .. } | Entry::Spilled { queued_at, .. } => *queued_at,
        }
    }
}

#[derive(Default)]
struct State {
    queues: BTreeMap<u32, VecDeque<Entry>>,
    ram_bytes: usize,
    spill_bytes: u64,
    turns: usize,
    // Records pulled by a lane and not yet committed (or failed), keyed by
    // the lowest admission sequence they carry.
    in_flight: BTreeMap<u64, usize>,
    // Admission sequence of the latest pushed entry (0 = none yet).
    last_seq: u64,
    next_file: u64,
    failed: Option<Arc<anyhow::Error>>,
    closed: bool,
    // Fences/cuts currently waiting in `drained_through`, counted by their
    // admission sequence. Only their queued prefixes bypass coalescing.
    drain_waiters: BTreeMap<u64, usize>,
}

/// How long a lane waits for more turns of its shard before sending a record
/// that is still below `COALESCE_FILL` of the record cap. WAL capacity is
/// counted in records, so many small records exhaust it while bytes are tiny.
/// The reader never waits on this: pushes keep landing in the shared buffer.
pub(super) const COALESCE_WAIT: std::time::Duration = std::time::Duration::from_millis(250);
/// Fraction (1/n) of the record cap a lane tries to fill before sending.
const COALESCE_FILL: usize = 2;

pub(super) struct Buffer {
    memory: Arc<dyn Pool>,
    ram_budget: usize,
    dir: PathBuf,
    spill_budget: u64,
    metrics: Arc<Metrics>,
    state: Mutex<State>,
    // Wakes lanes (new turns) and senders/fences (space freed, drained).
    pushed: Notify,
    freed: Notify,
}

/// Turns pulled for one record; `done` must be called after commit.
pub(super) struct Pulled {
    pub batches: Vec<RecordBatch>,
    pub rows: usize,
    /// Lowest admission sequence in this record; pass it to `done`.
    pub min_seq: u64,
    pub stamps: Vec<super::CommitStamp>,
    pub diagnostic: PullSnapshot,
}

impl Buffer {
    pub fn new(
        memory: Arc<dyn Pool>,
        ram_budget: usize,
        dir: PathBuf,
        spill_budget: u64,
        metrics: Arc<Metrics>,
    ) -> Result<Self> {
        if spill_budget > 0 {
            std::fs::create_dir_all(&dir)
                .with_context(|| format!("create spill dir {}", dir.display()))?;
            // Spill is a cache of uncommitted input; a restart replays source.
            for entry in std::fs::read_dir(&dir)? {
                let path = entry?.path();
                if path.extension().is_some_and(|ext| ext == "spill") {
                    let _ = std::fs::remove_file(path);
                }
            }
        }
        Ok(Self {
            memory,
            ram_budget,
            dir,
            spill_budget,
            metrics,
            state: Mutex::default(),
            pushed: Notify::new(),
            freed: Notify::new(),
        })
    }

    pub fn register(&self, bucket: u32) {
        self.state.lock().unwrap().queues.entry(bucket).or_default();
    }

    pub fn has_shard(&self, bucket: u32) -> bool {
        self.state.lock().unwrap().queues.contains_key(&bucket)
    }

    pub fn commit_stamp(&self) -> Result<Option<super::CommitStamp>> {
        // Receipt backing, Arc header and the handles in the outstanding map and buffer.
        let bytes = std::mem::size_of::<super::CommitObservation>() + 6 * std::mem::size_of::<usize>();
        Ok(self.memory.try_reserve(bytes)?.map(|mut charge| {
            charge.set_backed_bytes(bytes);
            Arc::new(super::CommitObservation {
                time: Default::default(),
                parts: Mutex::new((1, None)),
                _charge: charge,
            })
        }))
    }

    pub async fn push_tracked(&self, bucket: u32, batch: RecordBatch, stamp: Option<super::CommitStamp>) -> Result<()> {
        let bytes = batch.get_array_memory_size();
        let rows = batch.num_rows();
        loop {
            let freed = self.freed.notified();
            tokio::pin!(freed);
            freed.as_mut().enable();
            let spill = {
                let mut state = self.state.lock().unwrap();
                check(&state)?;
                if state.ram_bytes + bytes <= self.ram_budget {
                    if let Some(mut charge) = self.memory.try_reserve(bytes)? {
                        charge.set_backed_bytes(bytes);
                        state.last_seq += 1;
                        let seq = state.last_seq;
                        state.ram_bytes += bytes;
                        state.turns += rows;
                        state
                            .queues
                            .get_mut(&bucket)
                            .context("unregistered shard")?
                            .push_back(Entry::Ram {
                                seq,
                                queued_at: std::time::Instant::now(),
                                stamp,
                                batch,
                                bytes,
                                _charge: Arc::from(charge),
                            });
                        self.metrics
                            .buffered(state.ram_bytes, state.spill_bytes, state.turns);
                        drop(state);
                        self.pushed.notify_waiters();
                        return Ok(());
                    }
                }
                // Encoded IPC is close to the in-memory size; reserve that.
                if self.spill_budget > 0 && state.spill_bytes + bytes as u64 <= self.spill_budget {
                    state.spill_bytes += bytes as u64;
                    state.next_file += 1;
                    Some(self.dir.join(format!("{:016}.spill", state.next_file)))
                } else {
                    None
                }
            };
            if let Some(path) = spill {
                let file_bytes = match write_spill(path.clone(), batch.clone()).await {
                    Ok(written) => written,
                    Err(error) => {
                        self.state.lock().unwrap().spill_bytes -= bytes as u64;
                        let _ = std::fs::remove_file(&path);
                        self.metrics.spill_error();
                        return Err(error);
                    }
                };
                let mut state = self.state.lock().unwrap();
                // Settle the reservation to the actual file size.
                state.spill_bytes = state.spill_bytes - bytes as u64 + file_bytes;
                state.turns += rows;
                state.last_seq += 1;
                let seq = state.last_seq;
                state
                    .queues
                    .get_mut(&bucket)
                    .context("unregistered shard")?
                    .push_back(Entry::Spilled {
                        seq,
                        queued_at: std::time::Instant::now(),
                        stamp,
                        path,
                        rows,
                        bytes,
                        file_bytes,
                    });
                self.metrics.spilled(file_bytes);
                self.metrics
                    .buffered(state.ram_bytes, state.spill_bytes, state.turns);
                drop(state);
                self.pushed.notify_waiters();
                return Ok(());
            }
            let _wait = self.metrics.backpressure();
            freed.await;
        }
    }

    /// Wait for turns of `bucket` and fill a record up to `max_rows`/`max_bytes`.
    /// RAM entries can share their backing arrays across adjacent records;
    /// spilled entries remain whole to avoid rereading the PVC. The first entry
    /// always fits: admission cuts oversized turns to the cap. Returns None when closed.
    pub async fn pull(
        &self,
        bucket: u32,
        max_rows: usize,
        max_bytes: usize,
    ) -> Result<Option<Pulled>> {
        // Coalesce small records for at most COALESCE_WAIT from the current
        // head's admission. Lanes share a queue: another lane can consume a
        // previously observed head, so a lane-local deadline can become stale.
        loop {
            let pushed = self.pushed.notified();
            tokio::pin!(pushed);
            pushed.as_mut().enable();
            let (taken, min_seq, linger, diagnostic) = {
                let mut state = self.state.lock().unwrap();
                check(&state)?;
                if state.closed {
                    return Ok(None);
                }
                let drain_through = state.drain_waiters.last_key_value().map(|(&seq, _)| seq);
                let queue = state
                    .queues
                    .get_mut(&bucket)
                    .context("unregistered shard")?;
                let draining = queue.front().is_some_and(|entry| {
                    drain_through.is_some_and(|seq| entry.seq() <= seq)
                });
                let linger_until = queue.front().map(|entry| entry.queued_at() + COALESCE_WAIT);
                let lingering = !draining
                    && linger_until.is_some_and(|until| std::time::Instant::now() < until);
                let queued_entries_before = queue.len();
                let head_age_seconds = queue
                    .front()
                    .map_or(0.0, |entry| entry.queued_at().elapsed().as_secs_f64());
                let mut ready = None;
                let mut reason = if draining {
                    PullReason::Drain
                } else if lingering {
                    PullReason::ReadyHalfFill
                } else {
                    PullReason::HeadAge
                };
                let mut linger = None;
                if lingering && !queue.is_empty() {
                    let (rows, bytes) = queue
                        .iter()
                        .fold((0usize, 0usize), |(r, b), e| (r + e.rows(), b + e.bytes()));
                    ready = Some((rows, bytes));
                    if rows < max_rows / COALESCE_FILL && bytes < max_bytes / COALESCE_FILL {
                        linger = linger_until;
                    }
                }
                let mut taken = Vec::new();
                let (mut rows, mut bytes) = (0usize, 0usize);
                let mut shared_ram_bytes = 0;
                while let Some(next) = queue.front().filter(|_| linger.is_none()) {
                    if rows == max_rows {
                        reason = PullReason::RowCap;
                        break;
                    }
                    if !taken.is_empty() && bytes + next.bytes() > max_bytes {
                        reason = PullReason::BackingByteCap;
                        break;
                    }
                    if rows + next.rows() > max_rows {
                        let Entry::Ram { seq, queued_at, stamp, batch, bytes: retained, _charge } =
                            queue.front_mut().unwrap()
                        else {
                            reason = PullReason::SpillRowBoundary;
                            break;
                        };
                        let count = max_rows - rows;
                        let head = batch.slice(0, count);
                        *batch = batch.slice(count, batch.num_rows() - count);
                        if let Some(stamp) = stamp {
                            stamp.split();
                        }
                        // Both slices retain the original backing allocation.
                        // Count the tail at its full size until it is pulled;
                        // the pool reservation itself is shared, not duplicated.
                        shared_ram_bytes += *retained;
                        taken.push(Entry::Ram {
                            seq: *seq,
                            queued_at: *queued_at,
                            stamp: stamp.clone(),
                            batch: head,
                            bytes: *retained,
                            _charge: _charge.clone(),
                        });
                        rows += count;
                        bytes += *retained;
                        reason = PullReason::RowCap;
                        break;
                    }
                    rows += next.rows();
                    bytes += next.bytes();
                    taken.push(queue.pop_front().unwrap());
                }
                if rows == max_rows {
                    reason = PullReason::RowCap;
                }
                let diagnostic = PullSnapshot {
                    reason,
                    rows,
                    backing_bytes: bytes,
                    max_rows,
                    max_backing_bytes: max_bytes,
                    draining,
                    head_age_seconds,
                    queued_entries_before,
                    queued_entries_after: queue.len(),
                    ready_rows: ready.map(|(rows, _)| rows),
                    ready_backing_bytes: ready.map(|(_, bytes)| bytes),
                    remaining_head_rows: queue.front().map(Entry::rows),
                    remaining_head_backing_bytes: queue.front().map(Entry::bytes),
                };
                state.ram_bytes += shared_ram_bytes;
                let min_seq = taken.first().map_or(0, Entry::seq);
                if !taken.is_empty() {
                    *state.in_flight.entry(min_seq).or_default() += 1;
                    state.turns -= rows;
                }
                (taken, min_seq, linger, diagnostic)
            };
            if let Some(until) = linger {
                let wait = until.saturating_duration_since(std::time::Instant::now());
                let _ = tokio::time::timeout(wait, pushed).await;
                continue;
            }
            if taken.is_empty() {
                pushed.await;
                continue;
            }
            let mut batches = Vec::with_capacity(taken.len());
            let mut rows = 0;
            let mut error = None;
            let mut stamps = Vec::new();
            for entry in taken {
                rows += entry.rows();
                match entry {
                    Entry::Ram {
                        batch,
                        bytes,
                        _charge, stamp,
                        ..
                    } => {
                        stamps.extend(stamp);
                        // The lane slot now covers these bytes.
                        self.state.lock().unwrap().ram_bytes -= bytes;
                        drop(_charge);
                        batches.push(batch);
                    }
                    Entry::Spilled {
                        path, file_bytes, stamp, ..
                    } => {
                        stamps.extend(stamp);
                        let read = if error.is_none() {
                            Some(read_spill(path.clone()).await)
                        } else {
                            None
                        };
                        let _ = std::fs::remove_file(&path);
                        self.state.lock().unwrap().spill_bytes -= file_bytes;
                        match read {
                            Some(Ok(mut read)) => batches.append(&mut read),
                            Some(Err(e)) => error = Some(e),
                            None => {}
                        }
                    }
                }
            }
            {
                let state = self.state.lock().unwrap();
                self.metrics
                    .buffered(state.ram_bytes, state.spill_bytes, state.turns);
            }
            self.freed.notify_waiters();
            if let Some(error) = error {
                self.fail(error);
                return Err(check(&self.state.lock().unwrap()).unwrap_err());
            }
            self.metrics.pulled(&diagnostic);
            return Ok(Some(Pulled {
                batches,
                rows,
                min_seq,
                stamps,
                diagnostic,
            }));
        }
    }

    /// The pulled record is committed (or the lane failed via `fail`).
    pub fn done(&self, min_seq: u64) {
        let mut state = self.state.lock().unwrap();
        if let Some(count) = state.in_flight.get_mut(&min_seq) {
            *count -= 1;
            if *count == 0 {
                state.in_flight.remove(&min_seq);
            }
        }
        drop(state);
        self.freed.notify_waiters();
    }

    /// Admission sequence of the latest admitted entry: a cut. Entries
    /// admitted later get a larger sequence.
    pub fn last_seq(&self) -> u64 {
        self.state.lock().unwrap().last_seq
    }

    pub fn fail(&self, error: anyhow::Error) {
        let mut state = self.state.lock().unwrap();
        // Keep the first failure as a typed chain (HTTP status, io kind,
        // AppendResponseError, ...) rather than flattened text, so every
        // later caller still sees the original cause through `source()`.
        state.failed.get_or_insert_with(|| Arc::new(error));
        drop(state);
        self.pushed.notify_waiters();
        self.freed.notify_waiters();
    }

    /// Durable quarantine for rows that could not become a WAL record. Lives
    /// next to the spill directory (same PVC) but is never cleared on start,
    /// so dropped rows can be inspected and re-ingested later.
    pub fn quarantine_dir(&self) -> PathBuf {
        self.dir.join("dropped")
    }

    /// The recorded first failure as a fresh error (fixed label, typed source).
    pub fn failure(&self) -> anyhow::Error {
        match check(&self.state.lock().unwrap()) {
            Err(error) => error,
            Ok(()) => anyhow::anyhow!("streaming producer failed"),
        }
    }

    /// Resolves when no turn is buffered and no pulled record is uncommitted.
    pub async fn drained(&self) -> Result<()> {
        self.drained_through(u64::MAX).await
    }

    /// Resolves when every entry admitted at or before `seq` is committed.
    /// Later entries may still be buffered or in flight: senders and lanes
    /// keep running while a cut drains.
    pub async fn drained_through(&self, seq: u64) -> Result<()> {
        loop {
            let freed = self.freed.notified();
            tokio::pin!(freed);
            freed.as_mut().enable();
            {
                let state = self.state.lock().unwrap();
                check(&state)?;
                ensure!(!state.closed, "streaming producer closed");
                let lanes_past = state.in_flight.keys().next().map_or(true, |&min| min > seq);
                // Per-shard queues are FIFO by admission sequence.
                let queues_past = state
                    .queues
                    .values()
                    .all(|queue| queue.front().map_or(true, |entry| entry.seq() > seq));
                if lanes_past && queues_past {
                    return Ok(());
                }
            }
            // Stop lanes from lingering on this cut's queued prefix.
            let _waiting = DrainWaiter::new(self, seq);
            freed.await;
        }
    }

    pub fn close(&self) {
        self.state.lock().unwrap().closed = true;
        self.pushed.notify_waiters();
        self.freed.notify_waiters();
    }

    pub fn clear_spill(&self) {
        let mut state = self.state.lock().unwrap();
        for queue in state.queues.values_mut() {
            for entry in queue.drain(..) {
                if let Entry::Spilled { path, .. } = entry {
                    let _ = std::fs::remove_file(path);
                }
            }
        }
        state.ram_bytes = 0;
        state.spill_bytes = 0;
        state.turns = 0;
    }
}

/// The producer's first failure. Display is fixed; the original typed chain
/// is reachable through `source()` for classification.
#[derive(Debug)]
pub struct ProducerFailed(Arc<anyhow::Error>);

impl std::fmt::Display for ProducerFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("streaming producer failed")
    }
}

impl std::error::Error for ProducerFailed {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        let inner: &anyhow::Error = &self.0;
        Some(AsRef::<dyn std::error::Error + 'static>::as_ref(inner))
    }
}

fn check(state: &State) -> Result<()> {
    if let Some(error) = &state.failed {
        return Err(ProducerFailed(error.clone()).into());
    }
    Ok(())
}

async fn write_spill(path: PathBuf, batch: RecordBatch) -> Result<u64> {
    tokio::task::spawn_blocking(move || -> Result<u64> {
        let file = std::fs::File::create(&path)
            .with_context(|| format!("create spill {}", path.display()))?;
        let mut writer = arrow_ipc::writer::FileWriter::try_new(
            std::io::BufWriter::new(file),
            batch.schema().as_ref(),
        )?;
        writer.write(&batch)?;
        writer.finish()?;
        // A cache of uncommitted input: no fsync, a restart replays source.
        let file = writer
            .into_inner()?
            .into_inner()
            .map_err(|e| e.into_error())?;
        Ok(file.metadata()?.len())
    })
    .await?
}

async fn read_spill(path: PathBuf) -> Result<Vec<RecordBatch>> {
    tokio::task::spawn_blocking(move || -> Result<Vec<RecordBatch>> {
        let file =
            std::fs::File::open(&path).with_context(|| format!("open spill {}", path.display()))?;
        let reader = arrow_ipc::reader::FileReader::try_new(std::io::BufReader::new(file), None)?;
        Ok(reader.collect::<std::result::Result<Vec<_>, _>>()?)
    })
    .await?
}

/// Counts a cut waiting in `drained_through`, also when its future is dropped.
struct DrainWaiter<'a> {
    buffer: &'a Buffer,
    seq: u64,
}

impl<'a> DrainWaiter<'a> {
    fn new(buffer: &'a Buffer, seq: u64) -> Self {
        *buffer.state.lock().unwrap().drain_waiters.entry(seq).or_default() += 1;
        buffer.pushed.notify_waiters();
        Self { buffer, seq }
    }
}

impl Drop for DrainWaiter<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.buffer.state.lock() {
            let count = state.drain_waiters.get_mut(&self.seq).unwrap();
            *count -= 1;
            if *count == 0 {
                state.drain_waiters.remove(&self.seq);
            }
        }
    }
}
