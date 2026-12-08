//! One task per lane: pull up to the record cap from the shared buffer,
//! encode, commit, record the pending Applied wait. The next record is pulled
//! and encoded while the current commit ACK is outstanding.
use std::{
    future::Future,
    sync::{atomic::Ordering, Arc},
    time::Instant,
};

use anyhow::{Context, Result};
use arrow_array::RecordBatch;
use lance_context_wal::replication::runtime::client::payload_memory::Reservation;

use super::metrics::{CommittedRecordSnapshot, PullSnapshot};
use super::{encode, Commit, LaneSlot, Shared, BACKOFF_MAX, BACKOFF_MIN};

impl Shared {
    /// Whether the WAL capacity gate is closed (lanes waiting).
    pub(super) fn capacity_gated(&self) -> bool {
        self.capacity.closed()
    }
}

pub(super) async fn run(
    shared: Arc<Shared>,
    slot: Arc<LaneSlot>,
    _slot_memory: Box<dyn Reservation>,
) {
    // The canonical journal admits exactly one unresolved intent per producer
    // lane and the owner validates `sequence == last + 1`, so commits on one
    // lane stay strictly serial. What can overlap is everything else: while
    // record N waits for its commit ACK, pull, concatenate, encode and hash
    // the keys of record N+1, so the lane starts the next append the moment
    // the ACK lands. The slot reservation covers both records.
    let bucket = slot.shard.bucket;
    let mut inflight: Option<tokio::task::JoinHandle<bool>> = None;
    loop {
        let idle = Instant::now();
        let pulled = match shared
            .buffer
            .pull(bucket, shared.max_rows, shared.max_bytes)
            .await
        {
            Ok(Some(pulled)) => pulled,
            Ok(None) | Err(_) => {
                // Closed or failed (fence/send surface failures).
                if let Some(task) = inflight.take() {
                    let _ = task.await;
                }
                return;
            }
        };
        shared.metrics.lane_idle(idle.elapsed());
        let min_seq = pulled.min_seq;
        let diagnostic = pulled.diagnostic;
        let prepared = prepare(&shared, &slot, pulled.batches, pulled.rows);
        // Previous commit must be ACKed before this one is staged.
        if let Some(task) = inflight.take() {
            if !task.await.unwrap_or(false) {
                shared.buffer.done(min_seq);
                return;
            }
        }
        let parts = match prepared {
            Ok(parts) => parts,
            Err(error) => {
                shared
                    .buffer
                    .fail(error.context("streaming lane prepare failed"));
                shared.buffer.done(min_seq);
                return;
            }
        };
        let all_rows_encoded = parts.iter().map(|part| part.1).sum::<usize>() == pulled.rows;
        let (shared2, slot2) = (shared.clone(), slot.clone());
        inflight = Some(tokio::spawn(async move {
            let mut result = Ok(());
            for (encoded, rows, keys) in parts {
                result = commit(&shared2, &slot2, min_seq, encoded, rows, keys, diagnostic).await;
                if result.is_err() {
                    break;
                }
            }
            // `done` runs here, not in the loop, so a lane blocked in `pull`
            // never delays the fence's view of this record.
            match result {
                Ok(()) => {
                    let committed_at = Instant::now();
                    if all_rows_encoded {
                        for stamp in pulled.stamps {
                            stamp.committed(committed_at);
                        }
                    }
                    shared2.buffer.done(min_seq);
                    true
                }
                Err(error) => {
                    shared2
                        .buffer
                        .fail(error.context("streaming lane commit failed"));
                    shared2.buffer.done(min_seq);
                    false
                }
            }
        }));
    }
}

type Part = (bytes::Bytes, usize, Vec<super::key_cache::Key>);

/// Concatenate, encode and key one pulled record, halving any part whose
/// encoded size exceeds the record cap (encoded-size oversize split).
/// Parts are returned in commit order.
///
/// A single row that still cannot become one WAL record (it encodes above
/// the cap, or fails to encode/key) is DROPPED with a WARN and a metric
/// instead of failing the lane: failing poisons the producer and the caller
/// replays the same input forever, so the whole source stops. A multi-row
/// part that fails to encode is halved to isolate the bad row.
fn prepare(
    shared: &Shared,
    slot: &LaneSlot,
    batches: Vec<RecordBatch>,
    rows: usize,
) -> Result<Vec<Part>> {
    let schema = shared.spec.body_schema().clone();
    let mut parts = if batches.len() == 1 {
        batches
    } else {
        match arrow_select::concat::concat_batches(&schema, &batches) {
            Ok(body) => vec![body],
            // Keep going per pulled batch; each is isolated below.
            Err(_) => batches,
        }
    };
    debug_assert_eq!(parts.iter().map(RecordBatch::num_rows).sum::<usize>(), rows);
    parts.reverse();
    let mut out = Vec::new();
    while let Some(part) = parts.pop() {
        if part.num_rows() == 0 {
            continue;
        }
        let encoded = match encode(shared, slot.shard, &part) {
            Ok(encoded) if encoded.len() <= shared.max_bytes => Ok(encoded),
            Ok(encoded) => Err(Some(encoded.len())),
            Err(_) => Err(None),
        };
        let keys = match &encoded {
            Ok(_) => match &shared.key_cache {
                Some(cache) => cache.batch_keys(slot.shard.bucket, &part, &shared.key_columns),
                None => Ok(Vec::new()),
            },
            Err(_) => Ok(Vec::new()),
        };
        match (encoded, keys) {
            (Ok(encoded), Ok(keys)) => out.push((encoded, part.num_rows(), keys)),
            (encoded, _) if part.num_rows() > 1 => {
                drop(encoded);
                shared.metrics.oversize_slice();
                let half = part.num_rows() / 2;
                // Push the tail first so the head commits first.
                parts.push(part.slice(half, part.num_rows() - half));
                parts.push(part.slice(0, half));
            }
            (encoded, keys) => {
                let reason = match (&encoded, &keys) {
                    (Err(Some(_)), _) => "exceeds_max_record_bytes",
                    (Err(None), _) => "encode_failed",
                    (Ok(_), _) => "key_failed",
                };
                let encoded_bytes = match &encoded {
                    Err(Some(bytes)) => Some(*bytes),
                    Ok(bytes) => Some(bytes.len()),
                    Err(None) => None,
                };
                drop(encoded);
                drop_row(shared, slot, &part, reason, encoded_bytes);
            }
        }
    }
    Ok(out)
}

/// Drop one row that cannot become a WAL record, so the lane keeps going
/// instead of poisoning the producer (which would replay the same input
/// forever). Logs one structured WARN with the row's key and sizes, counts it
/// in `dropped_rows`, and saves the original row as Arrow IPC (fsynced) under
/// the durable quarantine dir so it can be re-ingested or repaired later.
fn drop_row(
    shared: &Shared,
    slot: &LaneSlot,
    row: &RecordBatch,
    reason: &str,
    encoded_bytes: Option<usize>,
) {
    shared.metrics.dropped_row();
    let key: Vec<String> = shared
        .key_columns
        .iter()
        .map(|name| {
            row.column_by_name(name)
                .and_then(|array| {
                    array
                        .as_any()
                        .downcast_ref::<arrow_array::StringArray>()
                        .map(|array| array.value(0).to_owned())
                })
                .unwrap_or_default()
        })
        .collect();
    let saved = (|| -> Result<std::path::PathBuf> {
        let dir = shared.buffer.quarantine_dir();
        std::fs::create_dir_all(&dir)?;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let path = dir.join(format!(
            "{}-shard{}-{stamp}.arrow",
            shared.table, slot.shard.bucket
        ));
        let file = std::fs::File::create(&path)?;
        let mut writer = arrow_ipc::writer::FileWriter::try_new(
            std::io::BufWriter::new(file),
            row.schema().as_ref(),
        )?;
        writer.write(row)?;
        writer.finish()?;
        writer
            .into_inner()?
            .into_inner()
            .map_err(|error| error.into_error())?
            .sync_all()?;
        Ok(path)
    })();
    eprintln!(
        "{}",
        serde_json::json!({
            "operation": "streaming_row_dropped",
            "level": "WARN",
            "reason": reason,
            "tenant": shared.tenant,
            "table": shared.table,
            "shard": slot.shard.bucket,
            "key_columns": shared.key_columns,
            "key": key,
            "row_memory_bytes": row.get_array_memory_size(),
            "encoded_bytes": encoded_bytes,
            "max_record_bytes": shared.max_bytes,
            "dropped_rows_total": shared.metrics.snapshot().dropped_rows,
            "quarantine_path": saved.as_ref().ok().map(|path| path.display().to_string()),
            "quarantine_error": saved.as_ref().err().map(|error| format!("{error:#}")),
        })
    );
}

async fn commit(
    shared: &Shared,
    slot: &LaneSlot,
    seq: u64,
    body: bytes::Bytes,
    rows: usize,
    keys: Vec<super::key_cache::Key>,
    pull: PullSnapshot,
) -> Result<()> {
    let bytes = body.len();
    let started = Instant::now();
    let _in_flight = shared.metrics.in_flight(slot.index, slot.shard.bucket);
    let mut body = Some(body);
    let reply = retry_lane(shared, Some(slot.index), || {
        let body = body.take();
        async move {
            match body {
                Some(body) => slot.client.commit(slot.key, body).await,
                // A failed attempt left the exact intent staged: resend it.
                None => slot
                    .client
                    .resume_commit(slot.key)
                    .await?
                    .context("staged intent disappeared"),
            }
        }
    })
    .await
    .inspect_err(|_| shared.metrics.commit_failed())?;
    shared.metrics.committed(started.elapsed(), bytes, rows);
    shared.metrics.committed_record(
        slot.index,
        CommittedRecordSnapshot {
            stream: reply.meta.stream,
            producer: reply.meta.producer,
            sequence: reply.meta.sequence,
            bucket: reply.meta.bucket,
            wal_index: reply.index,
            admission_min_seq: seq,
            rows,
            encoded_bytes: bytes,
            pull,
        },
    );
    // A durably committed record is skipped on replay (CLAUDE design: insert
    // on WAL commit-ack, remove on Rejected). Its keys are removed again at
    // the fence if the owner Rejects it; a key wrongly skipped can only be one
    // whose record is already in the replicated WAL.
    if let Some(cache) = shared.key_cache.clone() {
        if !keys.is_empty() {
            let committed = keys.clone();
            tokio::task::spawn_blocking(move || {
                cache.insert(&committed, super::key_cache::Reason::Commit)
            })
            .await
            .map_err(|e| anyhow::anyhow!("commit cache insert task: {e}"))??;
        }
    }
    let mut pending = slot.pending.lock().unwrap();
    if let Some(last) = pending.back() {
        anyhow::ensure!(
            reply.index >= last.reply.index,
            "lane commit index regressed"
        );
    }
    pending.push_back(Commit {
        seq,
        reply,
        rows,
        keys,
    });
    Ok(())
}

/// Retry transient network ambiguity with bounded exponential backoff.
pub(super) async fn retry<T, F, Fut>(shared: &Shared, attempt: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    retry_lane(shared, None, attempt).await
}

/// Like [`retry`]; a commit lane (`lane = Some`) also passes the shared WAL
/// capacity gate before every attempt, so a capacity refusal on one lane
/// pauses all lanes instead of each lane hot-retrying into the same full
/// group.
pub(super) async fn retry_lane<T, F, Fut>(
    shared: &Shared,
    lane: Option<usize>,
    mut attempt: F,
) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    let mut delay = BACKOFF_MIN;
    loop {
        if let Some(lane) = lane {
            let (_, waited) = shared.capacity.admit(lane).await;
            if !waited.is_zero() {
                shared.metrics.capacity_wait(waited);
            }
        }
        let result = attempt().await;
        if let Err(error) = &result {
            shared.metrics.append_error(error);
        }
        match result {
            Ok(value) => {
                if lane.is_some() {
                    shared.capacity.passed();
                }
                return Ok(value);
            }
            // A draining owner closed admission for good: its incarnation will
            // never answer again, so a 503 `draining` is terminal, not network
            // ambiguity. Retrying it forever wedges `fence()` (and so the
            // host's shutdown) after the owner host began stopping. The staged
            // intent stays in the journal; a successor resumes it.
            Err(error) if owner_draining(&error) => {
                if lane.is_some() {
                    shared.capacity.passed();
                }
                return Err(error);
            }
            // WAL capacity refusal (retained records at max_records, retained
            // payload limit, pending/disk budget): never fatal and never a row
            // drop. The exact intent stays staged in the journal and is
            // resent; the lane holds its one record, so the shared buffer
            // fills, spills to the PVC and finally backpressures the reader.
            Err(error)
                if wal_backpressure(&error).is_some() && !shared.stop.load(Ordering::Acquire) =>
            {
                let code = wal_backpressure(&error).unwrap_or_default();
                shared.metrics.capacity_rejection();
                shared.metrics.retry();
                if lane.is_some() {
                    // The gate holds every lane; the next loop iteration waits.
                    let wait = shared.capacity.refused();
                    warn_backpressure(&code, wait);
                } else {
                    // Applied waits are not appends; keep their own backoff,
                    // but never shorter than the commit gate's first step.
                    warn_backpressure(&code, delay);
                    let started = Instant::now();
                    tokio::time::sleep(delay).await;
                    shared.metrics.capacity_wait(started.elapsed());
                    delay = (delay * 2).min(super::capacity::MAX_WAIT);
                }
            }
            Err(error) if (shared.transient)(&error) && !shared.stop.load(Ordering::Acquire) => {
                if lane.is_some() {
                    shared.capacity.passed();
                }
                shared.metrics.retry();
                tokio::time::sleep(delay).await;
                delay = (delay * 2).min(BACKOFF_MAX);
            }
            Err(error) => {
                if lane.is_some() {
                    shared.capacity.passed();
                }
                return Err(error);
            }
        }
    }
}

/// 503 codes the owner returns when the WAL refuses an append for capacity.
const WAL_BACKPRESSURE: [&str; 3] = ["request_capacity", "wal_disk_capacity", "wal_capacity"];

fn wal_backpressure(error: &anyhow::Error) -> Option<String> {
    error.chain().find_map(|cause| {
        if let Some(e) = cause.downcast_ref::<crate::http::journal::AppendResponseError>() {
            return (e.status == 503 && WAL_BACKPRESSURE.contains(&e.code.as_str()))
                .then(|| e.code.clone());
        }
        // In-process journal client: the same refusals as typed failures.
        match cause.downcast_ref::<crate::AppendFailure>()? {
            crate::AppendFailure::Capacity => Some("wal_capacity".to_owned()),
            crate::AppendFailure::PendingCapacityNotSubmitted => {
                Some("request_capacity".to_owned())
            }
            crate::AppendFailure::DiskBudgetNotSubmitted => Some("wal_disk_capacity".to_owned()),
            _ => None,
        }
    })
}

/// At most one WARN per 10 s per process; the retry counter counts all.
fn warn_backpressure(code: &str, delay: std::time::Duration) {
    use std::sync::atomic::AtomicU64;
    static LAST: AtomicU64 = AtomicU64::new(0);
    static SUPPRESSED: AtomicU64 = AtomicU64::new(0);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let last = LAST.load(Ordering::Relaxed);
    if now < last.saturating_add(10)
        || LAST
            .compare_exchange(last, now, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
    {
        SUPPRESSED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    eprintln!(
        "WARN streaming producer backpressured by WAL: code={code} retry_in_ms={} suppressed_since_last={}",
        delay.as_millis(),
        SUPPRESSED.swap(0, Ordering::Relaxed)
    );
}

/// The owner answered 503 `draining`: its HTTP gate is closed permanently.
fn owner_draining(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<crate::http::journal::AppendResponseError>()
            .is_some_and(|e| e.status == 503 && e.code == "draining")
    }) || error
        .downcast_ref::<crate::http::journal::AppendResponseError>()
        .is_some_and(|e| e.status == 503 && e.code == "draining")
}
