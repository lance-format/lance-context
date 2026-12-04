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

use super::{encode, Commit, LaneSlot, Shared, BACKOFF_MAX, BACKOFF_MIN};
use crate::annotations::row_parts;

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
                shared.buffer.fail(error.context("streaming lane prepare failed"));
                shared.buffer.done(min_seq);
                return;
            }
        };
        let (shared2, slot2) = (shared.clone(), slot.clone());
        inflight = Some(tokio::spawn(async move {
            let mut result: Result<u64> = Ok(0);
            // WAL indices of the committed earlier parts of a split row.
            let mut earlier = Vec::new();
            for (encoded, rows, keys) in parts {
                let position = row_parts::position(&encoded);
                let encoded = match position {
                    Some((index, total)) if index + 1 == total => {
                        row_parts::with_indices(&encoded, &earlier)
                    }
                    _ => encoded,
                };
                result = commit(&shared2, &slot2, min_seq, encoded, rows, keys).await;
                match (&result, position) {
                    (Ok(index), Some((part, total))) if part + 1 < total => earlier.push(*index),
                    (Ok(_), _) => earlier.clear(),
                    (Err(_), _) => break,
                }
            }
            let result = result.map(|_| ());
            // `done` runs here, not in the loop, so a lane blocked in `pull`
            // never delays the fence's view of this record.
            match result {
                Ok(()) => {
                    shared2.buffer.done(min_seq);
                    true
                }
                Err(error) => {
                    shared2.buffer.fail(error.context("streaming lane commit failed"));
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
/// A single row that encodes above the cap is cut into consecutive row-part
/// records (`annotations::row_parts`) that the owner reassembles; its key
/// rides on the final part only. A row that still cannot become WAL records
/// (more than `row_parts::MAX_PARTS` parts, or fails to encode/key) is DROPPED with a WARN and a metric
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
            // Over the cap: kept, a single row is split into row parts.
            Ok(encoded) => Err(Some(encoded)),
            Err(_) => Err(None),
        };
        let keys = match &encoded {
            Err(None) => Ok(Vec::new()),
            _ => match &shared.key_cache {
                Some(cache) => {
                    cache.batch_keys(slot.shard.bucket, &part, &shared.key_columns)
                }
                None => Ok(Vec::new()),
            },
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
            (Err(Some(encoded)), Ok(keys)) => {
                let pieces = row_hash(shared, &part)
                    .ok()
                    .and_then(|row| row_parts::split(&encoded, row, shared.max_bytes));
                match pieces {
                    Some(pieces) => {
                        shared.metrics.row_parts(pieces.len());
                        let last = pieces.len() - 1;
                        let mut keys = Some(keys);
                        for (index, piece) in pieces.into_iter().enumerate() {
                            if index == last {
                                out.push((piece, 1, keys.take().unwrap_or_default()));
                            } else {
                                out.push((piece, 0, Vec::new()));
                            }
                        }
                    }
                    None => {
                        let bytes = encoded.len();
                        drop(encoded);
                        drop_row(shared, slot, &part, "exceeds_max_row_parts", Some(bytes));
                    }
                }
            }
            (encoded, keys) => {
                let reason = match (&encoded, &keys) {
                    (_, Err(_)) => "key_failed",
                    (Err(None), _) => "encode_failed",
                    _ => "exceeds_max_record_bytes",
                };
                let encoded_bytes = match &encoded {
                    Ok(bytes) | Err(Some(bytes)) => Some(bytes.len()),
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

/// xxh3-128 of a row's key columns (no cache scope): identifies the row
/// across its part records.
fn row_hash(shared: &Shared, row: &RecordBatch) -> Result<[u8; 16]> {
    let values = shared
        .key_columns
        .iter()
        .map(|name| {
            Ok(row
                .column_by_name(name)
                .with_context(|| format!("key column {name} absent"))?
                .as_any()
                .downcast_ref::<arrow_array::StringArray>()
                .with_context(|| format!("key column {name} is not UTF8"))?
                .value(0))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(super::key_cache::key(&[0; 16], &values).to_le_bytes())
}

/// Returns the committed WAL index.
async fn commit(
    shared: &Shared,
    slot: &LaneSlot,
    seq: u64,
    body: bytes::Bytes,
    rows: usize,
    keys: Vec<super::key_cache::Key>,
) -> Result<u64> {
    let bytes = body.len();
    let started = Instant::now();
    let mut body = Some(body);
    let reply = retry(shared, || {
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
    .await?;
    shared.metrics.committed(started.elapsed(), bytes, rows);
    // A durably committed record is skipped on replay (CLAUDE design: insert
    // on WAL commit-ack, remove on Rejected). Its keys are removed again at
    // the fence if the owner Rejects it; a key wrongly skipped can only be one
    // whose record is already in the replicated WAL.
    if let Some(cache) = shared.key_cache.clone() {
        if !keys.is_empty() {
            let committed = keys.clone();
            tokio::task::spawn_blocking(move || cache.insert(&committed, super::key_cache::Reason::Commit))
                .await
                .map_err(|e| anyhow::anyhow!("commit cache insert task: {e}"))??;
        }
    }
    let mut pending = slot.pending.lock().unwrap();
    if let Some(last) = pending.back() {
        anyhow::ensure!(reply.index >= last.reply.index, "lane commit index regressed");
    }
    let index = reply.index;
    pending.push_back(Commit {
        seq,
        reply,
        rows,
        keys,
    });
    Ok(index)
}

/// Retry transient network ambiguity with bounded exponential backoff.
pub(super) async fn retry<T, F, Fut>(shared: &Shared, mut attempt: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    let mut delay = BACKOFF_MIN;
    loop {
        match attempt().await {
            Ok(value) => return Ok(value),
            // A draining owner closed admission for good: its incarnation will
            // never answer again, so a 503 `draining` is terminal, not network
            // ambiguity. Retrying it forever wedges `fence()` (and so the
            // host's shutdown) after the owner host began stopping. The staged
            // intent stays in the journal; a successor resumes it.
            Err(error) if owner_draining(&error) => return Err(error),
            Err(error) if (shared.transient)(&error) && !shared.stop.load(Ordering::Acquire) => {
                shared.metrics.retry();
                tokio::time::sleep(delay).await;
                delay = (delay * 2).min(BACKOFF_MAX);
            }
            Err(error) => return Err(error),
        }
    }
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
