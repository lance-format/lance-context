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

use super::{encode, Commit, LaneSlot, RowExceedsRecord, Shared, BACKOFF_MAX, BACKOFF_MIN};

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
            let mut result = Ok(());
            for (encoded, rows, keys) in parts {
                result = commit(&shared2, &slot2, min_seq, encoded, rows, keys).await;
                if result.is_err() {
                    break;
                }
            }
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
fn prepare(
    shared: &Shared,
    slot: &LaneSlot,
    batches: Vec<RecordBatch>,
    rows: usize,
) -> Result<Vec<Part>> {
    let schema = shared.spec.body_schema().clone();
    let body = if batches.len() == 1 {
        batches.into_iter().next().unwrap()
    } else {
        arrow_select::concat::concat_batches(&schema, &batches)?
    };
    debug_assert_eq!(body.num_rows(), rows);
    let mut out = Vec::new();
    let mut parts = vec![body];
    while let Some(part) = parts.pop() {
        let encoded = encode(shared, slot.shard, &part)?;
        if encoded.len() > shared.max_bytes {
            if part.num_rows() == 1 {
                return Err(RowExceedsRecord {
                    shard: slot.shard.bucket,
                    encoded_bytes: encoded.len(),
                    max_record_bytes: shared.max_bytes,
                }
                .into());
            }
            drop(encoded);
            shared.metrics.oversize_slice();
            let half = part.num_rows() / 2;
            // Push the tail first so the head commits first.
            parts.push(part.slice(half, part.num_rows() - half));
            parts.push(part.slice(0, half));
            continue;
        }
        let keys = match &shared.key_cache {
            Some(cache) => cache.batch_keys(slot.shard.bucket, &part, &shared.key_columns)?,
            None => Vec::new(),
        };
        out.push((encoded, part.num_rows(), keys));
    }
    Ok(out)
}

async fn commit(
    shared: &Shared,
    slot: &LaneSlot,
    seq: u64,
    body: bytes::Bytes,
    rows: usize,
    keys: Vec<super::key_cache::Key>,
) -> Result<()> {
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
    pending.push_back(Commit {
        seq,
        reply,
        rows,
        keys,
    });
    Ok(())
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
