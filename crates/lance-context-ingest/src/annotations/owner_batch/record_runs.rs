//! Load source records once, then merge compact, sorted body runs.
//! The existing all-RAM path runs first. This path batches spill writes and
//! never waits for admission while retaining another body or merge workspace.
use super::*;
use std::{cmp::Reverse, collections::BinaryHeap};

pub(super) enum Prepared {
    Runs(BodyMerge),
    Windows(KeyMerge),
}

struct Run {
    file: SpillFile,
    ranks: Vec<usize>,
    max_batch_bytes: usize,
}

// The fallback writes ordinals in bounded IPC batches, without materializing
// a second, full-size Vec<SortKey>. Include its encoding and file buffers.
const ORDINAL_WORKSPACE: usize = 2 * SPILL_IO_BUFFER + SPILL_BATCH_ROWS * 64;

/// Attempt the run path before emitting anything. Under admission pressure,
/// release its scratch files and bodies and retain the original ordered input.
pub(super) async fn prepare(
    service: &Service,
    frozen: &Frozen,
    mut merge: KeyMerge,
    schema: &SchemaRef,
) -> Result<Prepared> {
    let (options, dir) = {
        let batch = service.shared.write_batch.lock().unwrap();
        let batch = batch.as_ref().context("owner batch pipeline disabled")?;
        (batch.options.clone(), batch.dir.clone())
    };
    let Some(dir) = dir else {
        return Ok(Prepared::Windows(merge));
    };
    // Covers ordered pairs, the per-record map and run ordinal vectors.
    let Some(bytes) = (frozen.rows() as usize)
        .checked_mul(128)
        .and_then(|bytes| bytes.checked_add(ORDINAL_WORKSPACE))
    else {
        return Ok(Prepared::Windows(merge));
    };
    let Some(keys) = admit(service, bytes) else {
        return Ok(Prepared::Windows(merge));
    };
    let (ordered, mut keys) = tokio::task::spawn_blocking(move || {
        let mut ordered = Vec::new();
        while let Some(key) = merge.next()? {
            ordered.push((key.index, key.row));
        }
        anyhow::Ok((ordered, Arc::new(keys)))
    })
    .await
    .context("body run ordinal task failed")??;
    let prepared = build(
        service,
        frozen,
        schema,
        &options,
        &dir,
        &ordered,
        keys.clone(),
    )
    .await?;
    if let Some(runs) = prepared {
        // Formation has consumed `needed`, fetched bodies and gather rows.
        // Holding their 128-byte-per-row estimate throughout merge admission
        // could reject a merge even after every body run was written.
        let rank_bytes = runs
            .iter()
            .map(|run| run.ranks.capacity() * std::mem::size_of::<usize>())
            .sum::<usize>();
        let run_metadata = runs.capacity()
            * (std::mem::size_of::<Run>()
                + std::mem::size_of::<Cursor>()
                + std::mem::size_of::<(usize, usize)>())
            + runs
                .iter()
                .map(|run| run.file.path.as_os_str().len())
                .sum::<usize>();
        let ordered_bytes = ordered.capacity() * std::mem::size_of::<(u64, u32)>();
        Arc::get_mut(&mut keys)
            .expect("body run formation joined")
            .shrink_to(ordered_bytes + rank_bytes + run_metadata + ORDINAL_WORKSPACE);
        let largest = runs
            .iter()
            .map(|run| run.max_batch_bytes)
            .max()
            .unwrap_or(0)
            .max(1);
        let cursors: usize = runs
            .iter()
            .map(|run| {
                run.max_batch_bytes
                    .saturating_mul(2)
                    .saturating_add(SPILL_IO_BUFFER)
            })
            .sum();
        // Retain the cursor/decode allowance and the bounded output channel's
        // live batches. Releasing dead ordinal workspace is not permission to
        // stop accounting for buffers still used by the encoder.
        let workspace =
            cursors.saturating_add(largest.saturating_mul(2 * (WINDOW_PIPELINE_DEPTH + 4)));
        if let Some(charge) = admit(service, workspace) {
            drop(ordered);
            Arc::get_mut(&mut keys)
                .expect("body run formation joined")
                .shrink_to(rank_bytes + run_metadata);
            let chunk_rows = options.cluster_rows.max(1);
            let runs = tokio::task::spawn_blocking(move || {
                BodyMerge::open(
                    runs,
                    chunk_rows,
                    largest.saturating_mul(2),
                    Arc::new(charge),
                    keys,
                )
            })
            .await
            .context("body run open task failed")??;
            service
                .shared
                .batch_metrics
                .lock()
                .unwrap()
                .observed
                .write_record_runs += 1;
            return Ok(Prepared::Runs(runs));
        }
        service
            .shared
            .batch_metrics
            .lock()
            .unwrap()
            .observed
            .write_record_run_merge_admission_failures += 1;
        drop(runs);
        Arc::get_mut(&mut keys)
            .expect("body runs released")
            .shrink_to(ordered_bytes + ORDINAL_WORKSPACE);
    }
    service
        .shared
        .batch_metrics
        .lock()
        .unwrap()
        .observed
        .write_record_run_fallbacks += 1;
    // Retaining the whole ordinal vector would either lose its charge or
    // hold admission needed by the old path. Spill it in its existing order
    // and return the original bounded IPC cursor before releasing the charge.
    let original = tokio::task::spawn_blocking(move || {
        let _keys = keys;
        let schema = run_schema();
        let batches = ordered.chunks(SPILL_BATCH_ROWS).map(|chunk| {
            use arrow_array::{StringArray, UInt32Array, UInt64Array};
            Ok(RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringArray::from_iter_values(chunk.iter().map(|_| ""))),
                    Arc::new(StringArray::from_iter_values(chunk.iter().map(|_| ""))),
                    Arc::new(UInt64Array::from_iter_values(chunk.iter().map(|row| row.0))),
                    Arc::new(UInt32Array::from_iter_values(chunk.iter().map(|row| row.1))),
                ],
            )?)
        });
        let file = write_ipc(&dir, &schema, batches)?;
        drop(ordered);
        let reader = open_ipc(&file.path)?;
        let mut original = KeyMerge {
            _files: vec![file],
            sources: vec![RunSource::File {
                reader,
                cursor: None,
            }],
            heap: BinaryHeap::new(),
        };
        original.refill(0)?;
        anyhow::Ok(original)
    })
    .await
    .context("body run fallback spill task failed")??;
    Ok(Prepared::Windows(original))
}

fn admit(service: &Service, bytes: usize) -> Option<MergeReservation> {
    // MergeMemoryBudget admits an oversized sole holder. Scratch cannot use
    // that exception: decoding and the downstream writer still need space.
    let budget = &service.apply_budget;
    if bytes > budget.limit() || budget.reserved().saturating_add(bytes) > budget.limit() {
        return None;
    }
    budget.try_reserve(bytes)
}

#[allow(clippy::too_many_arguments)]
async fn build(
    service: &Service,
    frozen: &Frozen,
    schema: &SchemaRef,
    options: &Options,
    dir: &Path,
    ordered: &[(u64, u32)],
    keys: Arc<MergeReservation>,
) -> Result<Option<Vec<Run>>> {
    let mut needed = BTreeMap::<u64, Vec<(usize, u32)>>::new();
    for (rank, &(index, row)) in ordered.iter().enumerate() {
        needed.entry(index).or_default().push((rank, row));
    }
    let target = options
        .spill_bytes
        .min(service.apply_budget.limit() / 4)
        .max(1);
    let mut fetched = FetchedBodies::new();
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    let mut runs = Vec::new();
    for (index, selected) in needed {
        let meta = frozen
            .segment
            .metas
            .get(&index)
            .context("survivor metadata missing")?;
        let started = Instant::now();
        let mut body = service.try_refetch_bodies(index, meta.clone()).await?;
        let mut fetch_us = elapsed_us(started);
        if body.is_none() && !fetched.is_empty() {
            let Some(run) = flush(
                service,
                schema,
                dir,
                fetched,
                rows,
                bytes,
                options.cluster_rows,
                keys.clone(),
            )
            .await?
            else {
                return Ok(None);
            };
            runs.push(run);
            fetched = FetchedBodies::new();
            rows = Vec::new();
            bytes = 0;
            let started = Instant::now();
            body = service.try_refetch_bodies(index, meta.clone()).await?;
            fetch_us += elapsed_us(started);
        }
        let Some(body) = body else {
            return Ok(None);
        };
        {
            let mut metrics = service.shared.batch_metrics.lock().unwrap();
            metrics.add(|o| &mut o.write_refetch_us, fetch_us);
            metrics.add(|o| &mut o.write_fetch_wall_us, fetch_us);
            metrics.observed.refetched_records += 1;
            metrics.observed.refetched_bytes += meta.body_bytes;
        }
        bytes = bytes.saturating_add(
            body.0
                .iter()
                .map(RecordBatch::get_array_memory_size)
                .sum::<usize>(),
        );
        fetched.insert(index, body);
        rows.extend(selected.into_iter().map(|(rank, row)| (rank, index, row)));
        if bytes >= target {
            let Some(run) = flush(
                service,
                schema,
                dir,
                fetched,
                rows,
                bytes,
                options.cluster_rows,
                keys.clone(),
            )
            .await?
            else {
                return Ok(None);
            };
            runs.push(run);
            fetched = FetchedBodies::new();
            rows = Vec::new();
            bytes = 0;
        }
    }
    if !fetched.is_empty() {
        let Some(run) = flush(
            service,
            schema,
            dir,
            fetched,
            rows,
            bytes,
            options.cluster_rows,
            keys.clone(),
        )
        .await?
        else {
            return Ok(None);
        };
        runs.push(run);
    }
    Ok(Some(runs))
}

#[allow(clippy::too_many_arguments)]
async fn flush(
    service: &Service,
    schema: &SchemaRef,
    dir: &Path,
    fetched: FetchedBodies,
    mut rows: Vec<(usize, u64, u32)>,
    bytes: usize,
    chunk_rows: usize,
    keys: Arc<MergeReservation>,
) -> Result<Option<Run>> {
    let Some(workspace) = admit(service, bytes.saturating_add(2 * SPILL_IO_BUFFER)) else {
        return Ok(None);
    };
    let schema = schema.clone();
    let dir = dir.to_path_buf();
    let started = Instant::now();
    let (run, gather_us) = tokio::task::spawn_blocking(move || {
        // These guards stay with the blocking worker if its async caller exits.
        let _workspace = workspace;
        let _keys = keys;
        rows.sort_unstable_by_key(|row| row.0);
        let ranks = rows.iter().map(|row| row.0).collect();
        // Aim for MiB-sized IPC batches inside a large run file. A large single
        // row stays whole; its actual size is included in merge admission below.
        let per_batch = (rows.len().saturating_mul(1 << 20) / bytes.max(1))
            .max(1)
            .min(chunk_rows.max(1));
        let mut max_batch_bytes = 0;
        let mut gather_us = 0;
        let batches = rows.chunks(per_batch).map(|chunk| {
            let pairs: Vec<_> = chunk.iter().map(|&(_, index, row)| (index, row)).collect();
            let started = Instant::now();
            let batch = gather(&schema, &fetched, &pairs)?;
            gather_us += elapsed_us(started);
            max_batch_bytes = max_batch_bytes.max(batch.get_array_memory_size());
            Ok(batch)
        });
        let file = write_ipc(&dir, &schema, batches)?;
        anyhow::Ok((
            Run {
                file,
                ranks,
                max_batch_bytes,
            },
            gather_us,
        ))
    })
    .await
    .context("body run spill task failed")??;
    {
        let mut metrics = service.shared.batch_metrics.lock().unwrap();
        metrics.add(|o| &mut o.write_gather_us, gather_us);
        metrics.add(|o| &mut o.write_record_run_spill_us, elapsed_us(started));
        metrics.observed.write_record_run_spill_bytes += run.file.bytes;
    }
    Ok(Some(run))
}

struct Cursor {
    _file: SpillFile,
    reader: arrow_ipc::reader::FileReader<BufReader<std::fs::File>>,
    ranks: Vec<usize>,
    rank_at: usize,
    batch: Option<RecordBatch>,
    batch_id: usize,
    row: usize,
}

impl Cursor {
    fn load(&mut self) -> Result<()> {
        self.batch = self.reader.next().transpose()?;
        self.batch_id += 1;
        self.row = 0;
        if self.batch.is_none() {
            ensure!(
                self.rank_at == self.ranks.len(),
                "body run ended before its ordinals"
            );
        }
        Ok(())
    }
    fn advance(&mut self) -> Result<()> {
        self.rank_at += 1;
        self.row += 1;
        if self.row
            == self
                .batch
                .as_ref()
                .context("body run cursor empty")?
                .num_rows()
        {
            self.batch = None;
            self.load()?;
        }
        Ok(())
    }
}

pub(super) struct BodyMerge {
    cursors: Vec<Cursor>,
    heap: BinaryHeap<Reverse<(usize, usize)>>,
    chunk_rows: usize,
    retained_limit: usize,
    charge: Arc<MergeReservation>,
    _keys: Arc<MergeReservation>,
}

impl BodyMerge {
    fn open(
        runs: Vec<Run>,
        chunk_rows: usize,
        retained_limit: usize,
        charge: Arc<MergeReservation>,
        keys: Arc<MergeReservation>,
    ) -> Result<Self> {
        let mut cursors = Vec::new();
        let mut heap = BinaryHeap::new();
        for run in runs {
            let mut cursor = Cursor {
                reader: open_ipc(&run.file.path)?,
                _file: run.file,
                ranks: run.ranks,
                rank_at: 0,
                batch: None,
                batch_id: 0,
                row: 0,
            };
            cursor.load()?;
            if let Some(&rank) = cursor.ranks.first() {
                ensure!(cursor.batch.is_some(), "body run has no rows");
                heap.push(Reverse((rank, cursors.len())));
            }
            cursors.push(cursor);
        }
        Ok(Self {
            cursors,
            heap,
            chunk_rows,
            retained_limit,
            charge,
            _keys: keys,
        })
    }

    fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        let mut batches = Vec::new();
        let mut slots = BTreeMap::new();
        let mut indices = Vec::new();
        let mut retained = 0usize;
        while indices.len() < self.chunk_rows {
            let Some(&Reverse((_, source))) = self.heap.peek() else {
                break;
            };
            let cursor = &mut self.cursors[source];
            let batch = cursor
                .batch
                .as_ref()
                .context("body run missing current batch")?;
            let key = (source, cursor.batch_id);
            let slot = if let Some(&slot) = slots.get(&key) {
                slot
            } else {
                let size = batch.get_array_memory_size();
                if !indices.is_empty() && retained.saturating_add(size) > self.retained_limit {
                    break;
                }
                retained = retained.saturating_add(size);
                let slot = batches.len();
                batches.push(batch.clone());
                slots.insert(key, slot);
                slot
            };
            self.heap.pop();
            indices.push((slot, cursor.row));
            cursor.advance()?;
            if let Some(&rank) = cursor.ranks.get(cursor.rank_at) {
                self.heap.push(Reverse((rank, source)));
            }
        }
        if indices.is_empty() {
            return Ok(None);
        }
        let refs = batches.iter().collect::<Vec<_>>();
        Ok(Some(interleave_record_batch(&refs, &indices)?))
    }

    pub(super) async fn send(
        mut self,
        service: &Service,
        tx: &tokio::sync::mpsc::Sender<Result<(RecordBatch, WindowCharge)>>,
    ) -> Result<()> {
        loop {
            let (merge, batch, elapsed) = tokio::task::spawn_blocking(move || {
                let started = Instant::now();
                let batch = self.next_batch();
                (self, batch, elapsed_us(started))
            })
            .await
            .context("body run merge task failed")?;
            self = merge;
            let Some(batch) = batch? else {
                return Ok(());
            };
            {
                let mut metrics = service.shared.batch_metrics.lock().unwrap();
                metrics.observed.clustered_chunks += 1;
                // Merge includes IPC reads; do not report this as gather-only CPU.
                metrics.add(|o| &mut o.write_record_run_merge_us, elapsed);
            }
            let charge = WindowCharge {
                _bodies: FetchedBodies::new(),
                _merge: Some(self.charge.clone()),
            };
            if tx.send(Ok((batch, charge))).await.is_err() {
                return Ok(());
            }
        }
    }
}
