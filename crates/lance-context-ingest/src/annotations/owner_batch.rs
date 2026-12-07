//! Owner-side streaming batch pipeline for full-body first-create ingestion.
//!
//! Three stages overlap. None of them moves the ordered decision point:
//!
//! 1. **Collect** (`prefetch::prepare`, run by `pipeline::Ahead`): committed
//!    records are decoded once, their keys kept and bodies released at once.
//!    Bodies stay in the WAL. The key buffer is bounded by the key workspace
//!    (`KeyBound`) and the configured max wait (`coalesce` deadline).
//! 2. **Look up** (`pipeline::Query`): ONE historical lookup for the whole
//!    buffered id set, with the predicate on the indexed key columns so an
//!    available ZoneMap/Bloom index prunes fragments. While it runs, the
//!    successor `Ahead` keeps collecting the next batch.
//! 3. **Write** (`WriteBatch` + the publisher): ordered apply records only
//!    the surviving `(record, row)` ordinals of each committed request. The
//!    list spills to a caller directory (e.g. a PVC) when large. Publication
//!    external-sorts survivor keys by `(session_id, id)` across the whole
//!    frozen batch, reads bodies from the owner body store (fetched once at
//!    collect; WAL only on a miss) in key order, and writes
//!    ONE globally ordered fragment per published batch.
//!
//! Exactness is unchanged: ordered apply under the staging mutation gate
//! still decides first create per shard, and keys staged by earlier,
//! still unpublished batches are marked present when the lookup captures its
//! base. Applied progress and receipts move only at that ordered decision.
//! Source WAL records are retired only after the publication that contains
//! their survivors is selected, so recovery replays and rebuilds the lists.
use super::*;
use datafusion_common::arrow::compute::interleave_record_batch;
use arrow_array::Array as _;
use datafusion_common::DataFusionError;
use datafusion_physical_plan::{stream::RecordBatchStreamAdapter, SendableRecordBatchStream};
use std::{
    collections::BTreeMap,
    io::{BufReader, BufWriter},
    path::{Path, PathBuf},
    time::Instant,
};

mod record_runs;

/// Opt-in owner batch pipeline configuration.
#[derive(Clone, Debug)]
pub struct Options {
    /// Directory for write-batch spill files, normally on a caller PVC. A
    /// per-owner subdirectory is created and cleared at open. `None` keeps
    /// survivor lists in RAM (still keys-only, bodies remain in the WAL).
    /// Defaults to `$TMPDIR/lance-context-owner-batch`.
    pub spill_dir: Option<PathBuf>,
    /// Spill the in-RAM survivor list once it exceeds this many bytes.
    pub spill_bytes: usize,
    /// Publish once the write batch holds this many surviving rows, in
    /// addition to the publisher's existing source byte/record/wait triggers.
    pub target_rows: u64,
    /// Bound on decoded WAL payload bytes refetched together during
    /// publication. Output order is global regardless of this bound.
    pub refetch_bytes: u64,
    /// Retained for configuration compatibility. Publication now always
    /// orders the whole frozen batch by `(session_id, id)`.
    pub cluster_rows: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            // Default spill target is the process temp directory; hosts
            // should point this at a PVC via `with_owner_batch`.
            spill_dir: Some(std::env::temp_dir().join("lance-context-owner-batch")),
            spill_bytes: 64 << 20,
            target_rows: 1 << 20,
            refetch_bytes: 256 << 20,
            cluster_rows: 4096,
        }
    }
}

/// Surviving source rows of one committed request. Only ordinals are kept.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Survivors {
    pub index: u64,
    pub meta: BatchMeta,
    pub rows: Vec<u32>,
    /// (routing, id) of each survivor row, captured at apply time while the
    /// body is decoded, so publication never refetches bodies to sort keys.
    #[serde(default)]
    pub keys: Vec<(String, String)>,
}

impl Survivors {
    fn ram_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.rows.capacity() * std::mem::size_of::<u32>()
            + self
                .keys
                .iter()
                .map(|(r, i)| 48 + r.len() + i.len())
                .sum::<usize>()
    }
}

/// A spill file owned by exactly one active or frozen segment.
struct SpillFile {
    path: PathBuf,
    bytes: u64,
}

impl Drop for SpillFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[derive(Default)]
struct Segment {
    spilled: Vec<SpillFile>,
    ram: Vec<Survivors>,
    ram_bytes: usize,
    rows: u64,
    metas: BTreeMap<u64, BatchMeta>,
}

/// One frozen write batch, bound to exactly one frozen checkpoint.
pub(crate) struct Frozen {
    segment: Segment,
}

impl Frozen {
    pub fn rows(&self) -> u64 {
        self.segment.rows
    }
}

pub(crate) struct WriteBatch {
    pub(super) options: Options,
    dir: Option<PathBuf>,
    active: Segment,
    frozen: Option<Arc<Frozen>>,
}

impl WriteBatch {
    /// Create the owner's spill directory, discarding files of a previous
    /// incarnation. Those lists are rebuilt by WAL replay after recovery.
    pub fn open(options: Options, owner: &str) -> Result<Self> {
        ensure!(
            options.spill_bytes > 0 && options.refetch_bytes > 0 && options.target_rows > 0,
            "invalid owner batch options"
        );
        let dir = match &options.spill_dir {
            Some(root) => {
                let dir = root.join(owner);
                if dir.exists() {
                    std::fs::remove_dir_all(&dir)
                        .with_context(|| format!("clear write batch spill {}", dir.display()))?;
                }
                std::fs::create_dir_all(&dir)
                    .with_context(|| format!("create write batch spill {}", dir.display()))?;
                Some(dir)
            }
            None => None,
        };
        Ok(Self {
            options,
            dir,
            active: Segment::default(),
            frozen: None,
        })
    }

    /// Record one committed decision. Called in the synchronous apply handoff,
    /// so a cancelled step can never record a partial list. A spill failure
    /// stops the owner before progress or receipts advance; fenced recovery
    /// replays the WAL from the last publication and rebuilds the list.
    pub(super) fn record(&mut self, survivors: Survivors) -> Result<()> {
        self.active.rows += survivors.rows.len() as u64;
        if !survivors.rows.is_empty() {
            self.active
                .metas
                .insert(survivors.index, survivors.meta.clone());
        }
        self.active.ram_bytes += survivors.ram_bytes();
        self.active.ram.push(survivors);
        if self.active.ram_bytes >= self.options.spill_bytes {
            if let Some(dir) = &self.dir {
                let file = spill_survivors(dir, &self.active.ram)?;
                self.active.ram = Vec::new();
                self.active.ram_bytes = 0;
                self.active.spilled.push(file);
            }
        }
        Ok(())
    }

    pub fn rows(&self) -> u64 {
        self.active.rows + self.frozen.as_ref().map_or(0, |f| f.segment.rows)
    }

    /// Rows not yet frozen into a publication.
    pub fn active_rows(&self) -> u64 {
        self.active.rows
    }

    pub fn freeze(&mut self) -> Arc<Frozen> {
        assert!(self.frozen.is_none());
        let frozen = Arc::new(Frozen {
            segment: std::mem::take(&mut self.active),
        });
        self.frozen = Some(frozen.clone());
        frozen
    }

    pub fn is_current(&self, frozen: &Arc<Frozen>) -> bool {
        self.frozen.as_ref().is_some_and(|f| Arc::ptr_eq(f, frozen))
    }

    pub fn retire(&mut self, frozen: &Arc<Frozen>) {
        assert!(self.is_current(frozen));
        self.frozen = None;
    }

    /// Bytes held in RAM and on the spill directory, active plus frozen.
    pub fn bytes(&self) -> (u64, u64) {
        self.active
            .spilled
            .iter()
            .chain(self.frozen.iter().flat_map(|f| f.segment.spilled.iter()))
            .fold(
                (
                    (self.active.ram_bytes
                        + self.frozen.as_ref().map_or(0, |f| f.segment.ram_bytes))
                        as u64,
                    0u64,
                ),
                |(ram, disk), file| (ram, disk + file.bytes),
            )
    }

    /// Committed metadata of a deferred request, so a staged point read can
    /// refetch its body from the WAL. Metadata only; bounded by the source
    /// window of the active plus frozen generations.
    pub fn deferred(&self, index: u64) -> Option<BatchMeta> {
        self.active
            .metas
            .get(&index)
            .or_else(|| {
                self.frozen
                    .as_ref()
                    .and_then(|f| f.segment.metas.get(&index))
            })
            .cloned()
    }
}

// Spill files are Arrow IPC files. They are transient: the spill directory is
// cleared on `WriteBatch::open` and every file is removed when its owner
// drops, so no on-disk format compatibility is required.

const SPILL_IO_BUFFER: usize = 1 << 20;

/// Rows per Arrow batch in a spill file; bounds per-run merge memory.
const SPILL_BATCH_ROWS: usize = 8192;

/// Concurrent pass-1 spill file reads (each on a blocking thread).
const SPILL_READ_PARALLELISM: usize = 8;

/// One row per survivor row. `meta` (JSON `BatchMeta`) is non-null exactly on
/// the first row of each `Survivors` entry and marks entry boundaries.
/// `routing`/`id` are null when keys were not captured at apply time.
fn survivor_schema() -> arrow_schema::SchemaRef {
    use arrow_schema::{DataType, Field, Schema};
    Arc::new(Schema::new(vec![
        Field::new("index", DataType::UInt64, false),
        Field::new("row", DataType::UInt32, false),
        Field::new("routing", DataType::Utf8, true),
        Field::new("id", DataType::Utf8, true),
        Field::new("meta", DataType::Binary, true),
    ]))
}

fn run_schema() -> arrow_schema::SchemaRef {
    use arrow_schema::{DataType, Field, Schema};
    Arc::new(Schema::new(vec![
        Field::new("routing", DataType::Utf8, false),
        Field::new("id", DataType::Utf8, false),
        Field::new("index", DataType::UInt64, false),
        Field::new("row", DataType::UInt32, false),
    ]))
}

/// Write `batches` to a new IPC file in `dir`, fsynced.
fn write_ipc(
    dir: &Path,
    schema: &arrow_schema::SchemaRef,
    batches: impl IntoIterator<Item = Result<RecordBatch>>,
) -> Result<SpillFile> {
    let path = dir.join(format!("{}.arrow", Uuid::new_v4()));
    let file = std::fs::File::create(&path)
        .with_context(|| format!("create write batch spill {}", path.display()))?;
    // Own the path before writing so an error still removes a partial file.
    let mut owned = SpillFile { path, bytes: 0 };
    let mut writer = arrow_ipc::writer::FileWriter::try_new(
        BufWriter::with_capacity(SPILL_IO_BUFFER, file),
        schema.as_ref(),
    )?;
    for batch in batches {
        writer.write(&batch?)?;
    }
    writer.finish()?;
    let file = writer
        .into_inner()?
        .into_inner()
        .map_err(|e| e.into_error())?;
    file.sync_data()?;
    owned.bytes = file.metadata()?.len();
    Ok(owned)
}

fn open_ipc(
    path: &Path,
) -> Result<arrow_ipc::reader::FileReader<BufReader<std::fs::File>>> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("open write batch spill {}", path.display()))?;
    Ok(arrow_ipc::reader::FileReader::try_new(
        BufReader::with_capacity(SPILL_IO_BUFFER, file),
        None,
    )?)
}

fn spill_survivors(dir: &Path, entries: &[Survivors]) -> Result<SpillFile> {
    use arrow_array::builder::{BinaryBuilder, StringBuilder, UInt32Builder, UInt64Builder};
    let schema = survivor_schema();
    let mut batches = Vec::new();
    let mut index = UInt64Builder::new();
    let mut row = UInt32Builder::new();
    let mut routing = StringBuilder::new();
    let mut id = StringBuilder::new();
    let mut meta = BinaryBuilder::new();
    let mut pending = 0usize;
    for entry in entries {
        // Empty entries are skipped by pass 1 and carry no meta.
        if entry.rows.is_empty() {
            continue;
        }
        let captured = entry.keys.len() == entry.rows.len();
        let blob = serde_json::to_vec(&entry.meta)?;
        for (at, &r) in entry.rows.iter().enumerate() {
            index.append_value(entry.index);
            row.append_value(r);
            if captured {
                routing.append_value(&entry.keys[at].0);
                id.append_value(&entry.keys[at].1);
            } else {
                routing.append_null();
                id.append_null();
            }
            if at == 0 {
                meta.append_value(&blob);
            } else {
                meta.append_null();
            }
        }
        pending += entry.rows.len();
        if pending >= SPILL_BATCH_ROWS {
            pending = 0;
            batches.push(RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(index.finish()),
                    Arc::new(row.finish()),
                    Arc::new(routing.finish()),
                    Arc::new(id.finish()),
                    Arc::new(meta.finish()),
                ],
            )?);
        }
    }
    if pending > 0 {
        batches.push(RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(index.finish()),
                Arc::new(row.finish()),
                Arc::new(routing.finish()),
                Arc::new(id.finish()),
                Arc::new(meta.finish()),
            ],
        )?);
    }
    write_ipc(dir, &schema, batches.into_iter().map(Ok))
}

fn read_spill(path: &Path) -> Result<Vec<RecordBatch>> {
    Ok(open_ipc(path)?.collect::<std::result::Result<Vec<_>, _>>()?)
}

fn spill_run(dir: &Path, run: &[SortKey]) -> Result<SpillFile> {
    use arrow_array::{StringArray, UInt32Array, UInt64Array};
    let schema = run_schema();
    let batches = run.chunks(SPILL_BATCH_ROWS).map(|chunk| {
        Ok(RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from_iter_values(
                    chunk.iter().map(|k| k.routing.as_str()),
                )),
                Arc::new(StringArray::from_iter_values(
                    chunk.iter().map(|k| k.id.as_str()),
                )),
                Arc::new(UInt64Array::from_iter_values(chunk.iter().map(|k| k.index))),
                Arc::new(UInt32Array::from_iter_values(chunk.iter().map(|k| k.row))),
            ],
        )?)
    });
    write_ipc(dir, &schema, batches)
}

fn column<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> Result<&'a T> {
    batch
        .column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<T>())
        .with_context(|| format!("spill column {name} missing or mistyped"))
}

/// Push every survivor row with captured keys from spill batches into
/// `runs` and count it in `seen`, reading straight from the column arrays.
/// Returns the entries whose keys were not captured; the caller refetches
/// their bodies.
fn push_spilled(
    runs: &mut KeyRuns,
    seen: &mut BTreeMap<u64, u32>,
    batches: Vec<RecordBatch>,
) -> Result<Vec<Survivors>> {
    use arrow_array::{BinaryArray, StringArray, UInt32Array, UInt64Array};
    let mut missing = Vec::<Survivors>::new();
    // True while the current entry (started by a non-null meta) lacks keys.
    let mut uncaptured = false;
    for batch in &batches {
        let index = column::<UInt64Array>(batch, "index")?;
        let row = column::<UInt32Array>(batch, "row")?;
        let routing = column::<StringArray>(batch, "routing")?;
        let id = column::<StringArray>(batch, "id")?;
        let meta = column::<BinaryArray>(batch, "meta")?;
        for at in 0..batch.num_rows() {
            let i = index.value(at);
            let r = row.value(at);
            if meta.is_valid(at) {
                uncaptured = routing.is_null(at);
                if uncaptured {
                    missing.push(Survivors {
                        index: i,
                        meta: serde_json::from_slice(meta.value(at))?,
                        rows: Vec::new(),
                        keys: Vec::new(),
                    });
                }
            }
            if uncaptured {
                missing
                    .last_mut()
                    .context("spill row precedes its entry")?
                    .rows
                    .push(r);
                continue;
            }
            runs.push(SortKey {
                routing: routing.value(at).to_owned(),
                id: id.value(at).to_owned(),
                index: i,
                row: r,
            })?;
            *seen.entry(i).or_default() += 1;
        }
    }
    Ok(missing)
}

/// Same as `push_spilled` for in-RAM survivors (strings cloned once, the
/// frozen batch is shared).
fn push_ram(
    runs: &mut KeyRuns,
    seen: &mut BTreeMap<u64, u32>,
    entries: &[Survivors],
) -> Result<Vec<Survivors>> {
    let mut missing = Vec::new();
    for survivors in entries {
        if survivors.rows.is_empty() {
            continue;
        }
        if survivors.keys.len() != survivors.rows.len() {
            missing.push(survivors.clone());
            continue;
        }
        for (&row, (routing, id)) in survivors.rows.iter().zip(&survivors.keys) {
            runs.push(SortKey {
                routing: routing.clone(),
                id: id.clone(),
                index: survivors.index,
                row,
            })?;
        }
        *seen.entry(survivors.index).or_default() += survivors.rows.len() as u32;
    }
    Ok(missing)
}

/// Run a key push on a blocking thread so key run spill writes never stall
/// the async executor. `runs` and `seen` move in and back out.
async fn push_blocking(
    runs: KeyRuns,
    seen: BTreeMap<u64, u32>,
    push: impl FnOnce(&mut KeyRuns, &mut BTreeMap<u64, u32>) -> Result<Vec<Survivors>>
        + Send
        + 'static,
) -> Result<(KeyRuns, BTreeMap<u64, u32>, Vec<Survivors>)> {
    tokio::task::spawn_blocking(move || {
        let (mut runs, mut seen) = (runs, seen);
        let missing = push(&mut runs, &mut seen)?;
        anyhow::Ok((runs, seen, missing))
    })
    .await
    .map_err(|e| anyhow::anyhow!("key run task failed: {e}"))?
}

/// Admission point that prevented a sorted body run.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordRunRefusalStage {
    Ordinals,
    Refetch,
    FlushWorkspace,
    MergeWorkspace,
}

/// Snapshot of the existing apply budget when the run path falls back.
#[derive(Clone, Debug, Serialize)]
pub struct RecordRunRefusal {
    stage: RecordRunRefusalStage,
    workspace_bytes: Option<usize>,
    record_body_bytes: Option<u64>,
    reserved_bytes: usize,
    limit_bytes: usize,
}

/// Rolling stage metrics for the owner batch pipeline.
#[derive(Clone, Debug, Default, Serialize)]
pub struct OwnerBatchObservation {
    pub enabled: bool,
    /// Historical lookups issued by the pipeline and their keys.
    pub lookups: u64,
    pub lookup_keys: u64,
    pub last_keys_per_lookup: u64,
    pub max_keys_per_lookup: u64,
    pub keys_per_lookup: [u64; super::lookup_observation::KEYS_PER_WINDOW_BUCKETS],
    /// Lookups completed within the last 60 seconds at sampling time.
    pub lookups_per_minute: u64,
    /// Lookups that used at least one scalar index on a key column.
    pub indexed_lookups: u64,
    /// Fragments written by owner batch publication and their rows.
    pub fragments: u64,
    pub fragment_rows: u64,
    pub last_rows_per_fragment: u64,
    pub max_rows_per_fragment: u64,
    /// Refetched chunks that were clustered by (session_id, id).
    pub clustered_chunks: u64,
    /// Survivor records loaded for publication (body store or WAL).
    pub refetched_records: u64,
    pub refetched_bytes: u64,
    /// Fetch-once invariant: publication/read loads served by the owner body
    /// store vs. WAL refetches (misses) and their bytes. `body_store_refetch_bytes`
    /// should stay ~0 outside restarts.
    pub body_store_hits: u64,
    pub body_store_misses: u64,
    pub body_store_spilled_bytes: u64,
    pub body_store_refetch_bytes: u64,
    /// Current body store residency.
    pub body_store_ram_bytes: u64,
    pub body_store_pvc_bytes: u64,
    /// Current write batch, active plus frozen.
    pub write_batch_rows: u64,
    pub write_batch_ram_bytes: u64,
    pub write_batch_pvc_bytes: u64,
    pub max_write_batch_ram_bytes: u64,
    pub max_write_batch_pvc_bytes: u64,
    /// Cumulative wall time per stage (microseconds). Stages overlap, so
    /// these must not be summed into elapsed time.
    pub collect_us: u64,
    pub lookup_us: u64,
    pub decide_us: u64,
    pub write_us: u64,
    /// Write-stage breakdown (microseconds, cumulative). `write_key_runs_us`:
    /// pass 1 (spill reads, key extraction, run sort/merge setup).
    /// `write_refetch_us`: sum of per-record WAL body refetch time, incl.
    /// admission waits (overlapping fetches each count). `write_fetch_wall_us`:
    /// wall time of the fetch phases. `write_gather_us`: gather/interleave.
    /// `write_consumer_us`: time the Lance writer held each yielded batch
    /// (encode/upload) before pulling the next; the rest of `write_us` is the
    /// writer waiting on the survivor stream.
    pub write_key_runs_us: u64,
    pub write_refetch_us: u64,
    pub write_fetch_wall_us: u64,
    pub write_gather_us: u64,
    pub write_consumer_us: u64,
    /// Fragments initially admitted to the all-RAM vs bounded publication path.
    pub write_read_once: u64,
    pub write_windowed: u64,
    /// Windowed publications whose bodies were loaded once into sorted runs.
    pub write_record_runs: u64,
    /// Admission refused the run path before output; used the existing windows.
    pub write_record_run_fallbacks: u64,
    pub last_record_run_refusal: Option<RecordRunRefusal>,
    /// Run formation/spill and merge wall times (not CPU times).
    pub write_record_run_spill_us: u64,
    pub write_record_run_merge_us: u64,
    pub write_record_run_spill_bytes: u64,
    /// Commit (resolve prepared) total and its `checkpoint::load` base part.
    pub commit_us: u64,
    pub commit_base_us: u64,
    /// Inside the Lance commit: quorum manifest reads (count and time) and
    /// the manifest reservation round trip. `commit_us - commit_base_us -
    /// commit_catalog_read_us - commit_reserve_us` is object-store I/O
    /// (transaction/manifest writes, descriptor reads) and select/confirm.
    pub commit_catalog_reads: u64,
    pub commit_catalog_read_us: u64,
    pub commit_reserve_us: u64,
    /// Apply-side positions, backlog, rates, lookup and publish totals for
    /// this bucket owner. Filled at snapshot time; see `apply_progress`.
    pub apply_progress: super::ApplyProgressObservation,
}

#[derive(Default)]
pub(crate) struct Metrics {
    pub observed: OwnerBatchObservation,
    recent_lookups: std::collections::VecDeque<Instant>,
}

pub(super) fn elapsed_us(started: Instant) -> u64 {
    started.elapsed().as_micros().try_into().unwrap_or(u64::MAX)
}

impl Metrics {
    pub fn add(&mut self, field: fn(&mut OwnerBatchObservation) -> &mut u64, us: u64) {
        let slot = field(&mut self.observed);
        *slot = slot.saturating_add(us);
    }

    pub fn lookup(&mut self, keys: usize, elapsed_us: u64, indexed: bool) {
        let o = &mut self.observed;
        let keys = keys as u64;
        o.lookups += 1;
        o.lookup_keys = o.lookup_keys.saturating_add(keys);
        o.last_keys_per_lookup = keys;
        o.max_keys_per_lookup = o.max_keys_per_lookup.max(keys);
        o.keys_per_lookup[super::lookup_observation::keys_bucket(keys)] += 1;
        o.lookup_us = o.lookup_us.saturating_add(elapsed_us);
        o.indexed_lookups += u64::from(indexed);
        let now = Instant::now();
        self.recent_lookups.push_back(now);
        self.trim(now);
    }

    fn trim(&mut self, now: Instant) {
        while self
            .recent_lookups
            .front()
            .is_some_and(|t| now.duration_since(*t) > Duration::from_secs(60))
        {
            self.recent_lookups.pop_front();
        }
    }

    pub fn fragment(&mut self, rows: u64, elapsed_us: u64) {
        let o = &mut self.observed;
        o.fragments += 1;
        o.fragment_rows = o.fragment_rows.saturating_add(rows);
        o.last_rows_per_fragment = rows;
        o.max_rows_per_fragment = o.max_rows_per_fragment.max(rows);
        o.write_us = o.write_us.saturating_add(elapsed_us);
    }

    pub fn write_batch(&mut self, rows: u64, (ram, pvc): (u64, u64)) {
        let o = &mut self.observed;
        o.write_batch_rows = rows;
        o.write_batch_ram_bytes = ram;
        o.write_batch_pvc_bytes = pvc;
        o.max_write_batch_ram_bytes = o.max_write_batch_ram_bytes.max(ram);
        o.max_write_batch_pvc_bytes = o.max_write_batch_pvc_bytes.max(pvc);
    }

    pub fn snapshot(&mut self) -> OwnerBatchObservation {
        self.trim(Instant::now());
        self.observed.lookups_per_minute = self.recent_lookups.len() as u64;
        self.observed.clone()
    }
}

impl Service {
    pub(super) fn ensure_owner_batch_unstarted(&self) -> Result<()> {
        ensure!(
            self.is_single_body(),
            "owner batch pipeline requires full-body ingestion"
        );
        ensure!(
            self.shared.progress.borrow().through
                == self.shared.results.lock().unwrap().base.through
                && self.shared.frames.lock().unwrap().retained() == (0, 0)
                && self
                    .shared
                    .write_batch
                    .lock()
                    .unwrap()
                    .as_ref()
                    .is_none_or(|b| b.rows() == 0),
            "configure the owner batch pipeline before applying"
        );
        Ok(())
    }

    /// Enable (or reconfigure) the pipeline before the owner applies.
    pub(super) fn enable_owner_batch(&self, options: Options) -> Result<()> {
        self.ensure_owner_batch_unstarted()?;
        let owner = format!(
            "{}-{}-{}",
            self.ingress.scope.table,
            self.ingress.scope.incarnation,
            self.bucket()
        );
        // Drop the previous batch (and its spill directory) first.
        *self.shared.write_batch.lock().unwrap() = None;
        *self.shared.body_store.lock().unwrap() = None;
        let batch = WriteBatch::open(options, &owner)?;
        let store = super::body_store::BodyStore::open(batch.dir.as_deref(), self.apply_budget.clone())?;
        *self.shared.write_batch.lock().unwrap() = Some(batch);
        *self.shared.body_store.lock().unwrap() = Some(Arc::new(store));
        self.shared.batch_metrics.lock().unwrap().observed.enabled = true;
        Ok(())
    }

    pub(super) fn owner_batch(&self) -> bool {
        self.shared.write_batch.lock().unwrap().is_some()
    }

    pub fn owner_batch_observation(&self) -> OwnerBatchObservation {
        let mut metrics = self.shared.batch_metrics.lock().unwrap();
        if let Some(batch) = self.shared.write_batch.lock().unwrap().as_ref() {
            metrics.write_batch(batch.rows(), batch.bytes());
        }
        let (ram, pvc) = self.body_store_bytes();
        metrics.observed.body_store_ram_bytes = ram;
        metrics.observed.body_store_pvc_bytes = pvc;
        let mut observed = metrics.snapshot();
        drop(metrics);
        observed.apply_progress = self.apply_progress_observation();
        observed
    }

    pub(super) fn record_stage(&self, stage: Stage, started: Instant) {
        let us = started.elapsed().as_micros().try_into().unwrap_or(u64::MAX);
        let mut metrics = self.shared.batch_metrics.lock().unwrap();
        let o = &mut metrics.observed;
        let total = match stage {
            Stage::Collect => &mut o.collect_us,
            Stage::Decide => &mut o.decide_us,
        };
        *total = total.saturating_add(us);
    }

    /// Surviving rows not yet frozen into a publication (zero without a batch).
    pub(super) fn write_batch_rows(&self) -> u64 {
        self.shared
            .write_batch
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |b| b.active_rows())
    }

    /// Whether publication should run now because the write batch is large.
    pub(super) fn write_batch_full(&self) -> bool {
        self.shared
            .write_batch
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|b| b.active_rows() >= b.options.target_rows)
    }

    /// Load one committed body record (body store, else WAL), returning
    /// `None` on admission pressure.
    pub(super) async fn try_refetch_bodies(
        &self,
        index: u64,
        meta: BatchMeta,
    ) -> Result<Option<(Vec<RecordBatch>, MergeReservation)>> {
        // Owner body store first; the WAL is the source only on a miss.
        self.local_or_wal_bodies(index, meta).await
    }

    /// Stream exactly the frozen survivors in the stored full-body schema,
    /// ordered by `(session_id, id)` across the WHOLE frozen batch.
    ///
    /// Pass 1 refetches one committed record at a time, extracts the keys of
    /// its survivors and releases the body at once. Keys and ordinals form
    /// sorted runs bounded by `spill_bytes`, spilled to the write batch's spill
    /// directory. Pass 2 k-way merges the runs and refetches bodies in key
    /// order, in windows of at most `refetch_bytes` of distinct records. Under
    /// apply-memory pressure, emit the prefix that fits as a smaller Arrow
    /// batch and continue with its suffix in the same sorted fragment.
    pub(super) fn survivor_stream(
        &self,
        frozen: Arc<Frozen>,
        expected: BTreeMap<u64, u32>,
    ) -> Result<SendableRecordBatchStream> {
        let spec = self
            .ingress
            .turn_spec
            .clone()
            .context("missing body spec")?;
        let schema = single_body::storage_schema(&spec)?;
        let (options, dir) = {
            let guard = self.shared.write_batch.lock().unwrap();
            let batch = guard.as_ref().context("owner batch pipeline disabled")?;
            (batch.options.clone(), batch.dir.clone())
        };
        let service = self.clone();
        let value_bytes = self.limits.value_bytes;
        let stream_schema = schema.clone();
        let stream = async_stream::try_stream! {
            let schema = stream_schema;
            // Pass 1: sorted key runs from keys captured at apply time. Only
            // records without captured keys (older spills) refetch bodies.
            let pass1 = Instant::now();
            let mut runs = KeyRuns::new(dir.clone(), options.spill_bytes);
            let mut seen = BTreeMap::<u64, u32>::new();
            // Spill files are decoded on blocking threads, up to
            // SPILL_READ_PARALLELISM at once; captured keys are pushed (and
            // run spills written) on a blocking thread too. Push order does
            // not matter (runs are sorted) and `seen` stays exact.
            let mut missing = Vec::<Survivors>::new();
            {
                use futures::StreamExt;
                let paths: Vec<PathBuf> = frozen.segment.spilled.iter().map(|f| f.path.clone()).collect();
                let mut reads = futures::stream::iter(paths.into_iter().map(|path| async move {
                    tokio::task::spawn_blocking(move || read_spill(&path))
                        .await
                        .map_err(|e| anyhow::anyhow!("spill read task failed: {e}"))?
                }))
                .buffer_unordered(SPILL_READ_PARALLELISM);
                while let Some(entries) = reads.next().await {
                    let entries = entries.map_err(external)?;
                    let (r, s, m) = push_blocking(runs, seen, move |runs, seen| push_spilled(runs, seen, entries))
                        .await
                        .map_err(external)?;
                    runs = r;
                    seen = s;
                    missing.extend(m);
                }
                let ram_frozen = frozen.clone();
                let (r, s, m) = push_blocking(runs, seen, move |runs, seen| push_ram(runs, seen, &ram_frozen.segment.ram))
                    .await
                    .map_err(external)?;
                runs = r;
                seen = s;
                missing.extend(m);
            }
            // Records without captured keys (older spills) refetch bodies.
            for survivors in missing {
                let (bodies, reservation) =
                    refetch_waiting(&service, survivors.index, &survivors.meta).await.map_err(external)?;
                let body = spec.body_schema().clone();
                let mut locate = Locate::new(&bodies);
                for &row in &survivors.rows {
                    let (b, local) = locate.at(row).map_err(external)?;
                    let original = RecordBatch::try_new(body.clone(), bodies[b].columns().to_vec())
                        .map_err(|e| external(e.into()))?;
                    let id = spec.row_key(&original, local, value_bytes).map_err(external)?;
                    let routing = spec.routing_key(&id).map_err(external)?;
                    runs.push(SortKey { routing, id, index: survivors.index, row }).map_err(external)?;
                }
                *seen.entry(survivors.index).or_default() += survivors.rows.len() as u32;
                drop(bodies);
                drop(reservation);
            }
            if seen != expected {
                Err::<(), _>(external(anyhow::anyhow!(
                    "owner write batch differs from frozen first-create rows"
                )))?;
            }
            // Read-once fast path: when the whole generation's WAL bodies fit
            // half the apply budget, fetch each record exactly once, keep only
            // its survivor rows (compact), then emit them in key order. The
            // windowed path below re-read every record for every admission-
            // bounded prefix (live CLI: ~330 records, 6.7 GB refetched).
            let total_body: u64 = frozen.segment.metas.values().map(|m| m.body_bytes).sum();
            let upfront = if total_body > 0
                && total_body <= options.refetch_bytes
                && total_body.saturating_mul(2) <= service.apply_budget.limit() as u64
            {
                service.apply_budget.try_reserve(total_body as usize)
            } else {
                None
            };
            let read_once = upfront.is_some();
            let mut merge = tokio::task::spawn_blocking(move || runs.finish())
                .await
                .map_err(|e| external(anyhow::anyhow!("key run finish failed: {e}")))?
                .map_err(external)?;
            {
                let mut metrics = service.shared.batch_metrics.lock().unwrap();
                metrics.add(|o| &mut o.write_key_runs_us, elapsed_us(pass1));
                if read_once {
                    metrics.observed.write_read_once += 1;
                } else {
                    metrics.observed.write_windowed += 1;
                }
            }
            if let Some(_compact_charge) = upfront {
                use futures::StreamExt;
                let mut order = Vec::<(u64, u32)>::new();
                let mut needed = BTreeMap::<u64, Vec<u32>>::new();
                while let Some(key) = merge.next().map_err(external)? {
                    order.push((key.index, key.row));
                    needed.entry(key.index).or_default().push(key.row);
                }
                let mut fetches = futures::stream::iter(needed.into_iter().map(|(index, rows)| {
                    let service = service.clone();
                    let meta = frozen.segment.metas.get(&index).cloned();
                    let schema = schema.clone();
                    async move {
                        let meta = meta.context("survivor metadata missing")?;
                        let fetched = refetch_waiting(&service, index, &meta).await?;
                        let bytes = meta.body_bytes;
                        let single = BTreeMap::from([(index, fetched)]);
                        let pairs: Vec<(u64, u32)> = rows.iter().map(|row| (index, *row)).collect();
                        let gathered = Instant::now();
                        let compact = gather(&schema, &single, &pairs)?;
                        service.shared.batch_metrics.lock().unwrap().add(|o| &mut o.write_gather_us, elapsed_us(gathered));
                        drop(single);
                        anyhow::Ok((index, rows, compact, bytes))
                    }
                }))
                .buffer_unordered(WINDOW_FETCH_PARALLELISM);
                let fetch_wall = Instant::now();
                let mut batches = Vec::<RecordBatch>::new();
                let mut position = BTreeMap::<(u64, u32), (usize, usize)>::new();
                while let Some(next) = fetches.next().await {
                    let (index, rows, compact, bytes) = next.map_err(external)?;
                    {
                        let mut metrics = service.shared.batch_metrics.lock().unwrap();
                        metrics.observed.refetched_records += 1;
                        metrics.observed.refetched_bytes += bytes;
                    }
                    let slot = batches.len();
                    for (pos, row) in rows.into_iter().enumerate() {
                        position.insert((index, row), (slot, pos));
                    }
                    batches.push(compact);
                }
                service.shared.batch_metrics.lock().unwrap().add(|o| &mut o.write_fetch_wall_us, elapsed_us(fetch_wall));
                let refs = batches.iter().collect::<Vec<_>>();
                let chunk_rows = options.cluster_rows.max(1);
                for chunk in order.chunks(chunk_rows) {
                    let indices = chunk
                        .iter()
                        .map(|key| position.get(key).copied().context("survivor row missing"))
                        .collect::<Result<Vec<_>>>()
                        .map_err(external)?;
                    let gathered = Instant::now();
                    let batch = interleave_record_batch(&refs, &indices).map_err(|e| external(e.into()))?;
                    {
                        let mut metrics = service.shared.batch_metrics.lock().unwrap();
                        metrics.add(|o| &mut o.write_gather_us, elapsed_us(gathered));
                        metrics.observed.clustered_chunks += 1;
                    }
                    let held = Instant::now();
                    yield batch;
                    service.shared.batch_metrics.lock().unwrap().add(|o| &mut o.write_consumer_us, elapsed_us(held));
                }
            }
            if !read_once {
            // Pass 2: merge runs, refetch bodies in key order. A producer task
            // computes windows and fetches/gathers the next ones while the
            // writer encodes and uploads the current batch. Each sent batch
            // carries its source reservations, so apply_budget admission
            // still bounds memory; the channel depth bounds look-ahead.
            let (tx, mut rx) = tokio::sync::mpsc::channel(WINDOW_PIPELINE_DEPTH);
            let mut producer = AbortOnDrop(Some(tokio::spawn(produce_windows(
                service.clone(),
                frozen.clone(),
                merge,
                schema.clone(),
                options.refetch_bytes,
                tx,
            ))));
            loop {
                let Some(next) = rx.recv().await else {
                    if let Some(handle) = producer.0.take() {
                        if let Err(error) = handle.await {
                            Err::<(), _>(external(anyhow::anyhow!("owner window producer failed: {error}")))?;
                        }
                    }
                    break;
                };
                let (batch, fetched) = next.map_err(external)?;
                let held = Instant::now();
                yield batch;
                drop(fetched);
                service.shared.batch_metrics.lock().unwrap().add(|o| &mut o.write_consumer_us, elapsed_us(held));
            }
            }
        };
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

/// One survivor's global sort key and source ordinal.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SortKey {
    routing: String,
    id: String,
    index: u64,
    row: u32,
}
impl SortKey {
    fn bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.routing.len() + self.id.len()
    }
}

/// Sorted key runs: in RAM up to `limit` bytes, then spilled to `dir`.
struct KeyRuns {
    dir: Option<PathBuf>,
    limit: usize,
    current: Vec<SortKey>,
    current_bytes: usize,
    files: Vec<SpillFile>,
}
impl KeyRuns {
    fn new(dir: Option<PathBuf>, limit: usize) -> Self {
        Self {
            dir,
            limit,
            current: Vec::new(),
            current_bytes: 0,
            files: Vec::new(),
        }
    }
    fn push(&mut self, key: SortKey) -> Result<()> {
        self.current_bytes += key.bytes();
        self.current.push(key);
        if self.current_bytes >= self.limit {
            if let Some(dir) = &self.dir {
                let mut run = std::mem::take(&mut self.current);
                self.current_bytes = 0;
                run.sort_unstable();
                self.files.push(spill_run(dir, &run)?);
            }
        }
        Ok(())
    }
    fn finish(mut self) -> Result<KeyMerge> {
        self.current.sort_unstable();
        let mut sources = Vec::with_capacity(self.files.len() + 1);
        for file in &self.files {
            sources.push(RunSource::File {
                reader: open_ipc(&file.path)?,
                cursor: None,
            });
        }
        sources.push(RunSource::Ram(
            std::mem::take(&mut self.current).into_iter(),
        ));
        let mut merge = KeyMerge {
            _files: self.files,
            sources,
            heap: std::collections::BinaryHeap::new(),
        };
        for at in 0..merge.sources.len() {
            merge.refill(at)?;
        }
        Ok(merge)
    }
}

enum RunSource {
    /// A spilled run: IPC batches read one at a time, a cursor over the
    /// current batch's column arrays.
    File {
        reader: arrow_ipc::reader::FileReader<BufReader<std::fs::File>>,
        cursor: Option<RunCursor>,
    },
    Ram(std::vec::IntoIter<SortKey>),
}

/// Position in one spilled run batch.
struct RunCursor {
    routing: arrow_array::StringArray,
    id: arrow_array::StringArray,
    index: arrow_array::UInt64Array,
    row: arrow_array::UInt32Array,
    at: usize,
}
impl RunCursor {
    fn new(batch: RecordBatch) -> Result<Self> {
        Ok(Self {
            routing: column::<arrow_array::StringArray>(&batch, "routing")?.clone(),
            id: column::<arrow_array::StringArray>(&batch, "id")?.clone(),
            index: column::<arrow_array::UInt64Array>(&batch, "index")?.clone(),
            row: column::<arrow_array::UInt32Array>(&batch, "row")?.clone(),
            at: 0,
        })
    }
    /// The next key; strings are allocated only for the emitted SortKey.
    fn next(&mut self) -> Option<SortKey> {
        if self.at >= self.index.len() {
            return None;
        }
        let at = self.at;
        self.at += 1;
        Some(SortKey {
            routing: self.routing.value(at).to_owned(),
            id: self.id.value(at).to_owned(),
            index: self.index.value(at),
            row: self.row.value(at),
        })
    }
}

/// K-way merge of sorted runs; run files are removed when it drops.
struct KeyMerge {
    _files: Vec<SpillFile>,
    sources: Vec<RunSource>,
    heap: std::collections::BinaryHeap<std::cmp::Reverse<(SortKey, usize)>>,
}
impl KeyMerge {
    fn refill(&mut self, at: usize) -> Result<()> {
        let next = match &mut self.sources[at] {
            RunSource::File { reader, cursor } => loop {
                if let Some(c) = cursor {
                    if let Some(key) = c.next() {
                        break Some(key);
                    }
                }
                match reader.next() {
                    Some(batch) => *cursor = Some(RunCursor::new(batch?)?),
                    None => {
                        *cursor = None;
                        break None;
                    }
                }
            },
            RunSource::Ram(keys) => keys.next(),
        };
        if let Some(key) = next {
            self.heap.push(std::cmp::Reverse((key, at)));
        }
        Ok(())
    }
    fn next(&mut self) -> Result<Option<SortKey>> {
        let Some(std::cmp::Reverse((key, at))) = self.heap.pop() else {
            return Ok(None);
        };
        self.refill(at)?;
        Ok(Some(key))
    }
}

/// Map a record-level row ordinal to (batch, local row).
struct Locate {
    ends: Vec<u32>,
}
impl Locate {
    fn new(bodies: &[RecordBatch]) -> Self {
        let mut end = 0u32;
        Self {
            ends: bodies
                .iter()
                .map(|b| {
                    end += b.num_rows() as u32;
                    end
                })
                .collect(),
        }
    }
    fn at(&mut self, row: u32) -> Result<(usize, usize)> {
        let b = self.ends.partition_point(|end| *end <= row);
        ensure!(
            b < self.ends.len(),
            "write batch survivor exceeds its source rows"
        );
        let start = if b == 0 { 0 } else { self.ends[b - 1] };
        Ok((b, (row - start) as usize))
    }
}

type FetchedBodies = BTreeMap<u64, (Vec<RecordBatch>, MergeReservation)>;

/// Keep the source bodies or the admitted merge workspace alive through encoding.
struct WindowCharge {
    _bodies: FetchedBodies,
    _merge: Option<Arc<MergeReservation>>,
}

/// Gathered output batches the window producer may run ahead of the writer.
const WINDOW_PIPELINE_DEPTH: usize = 2;

/// Aborts the window producer when the survivor stream is dropped.
struct AbortOnDrop(Option<tokio::task::JoinHandle<()>>);
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

/// Windowed pass 2 producer: merge keys into windows of at most
/// `refetch_bytes` distinct records, fetch admission-bounded prefixes and
/// gather them in global key order. Each batch is sent with the reservations
/// of its source bodies; the consumer drops them after the writer took it.
async fn produce_windows(
    service: Service,
    frozen: Arc<Frozen>,
    mut merge: KeyMerge,
    schema: SchemaRef,
    refetch_bytes: u64,
    tx: tokio::sync::mpsc::Sender<Result<(RecordBatch, WindowCharge)>>,
) {
    let result = async {
        match record_runs::prepare(&service, &frozen, merge, &schema).await? {
            record_runs::Prepared::Runs(runs) => return runs.send(&service, &tx).await,
            record_runs::Prepared::Windows(original) => merge = original,
        }
        let mut pending: Option<SortKey> = None;
        loop {
            let mut window = Vec::<(u64, u32)>::new();
            let mut records = BTreeMap::<u64, BatchMeta>::new();
            let mut bytes = 0u64;
            loop {
                let next = match pending.take() {
                    Some(key) => Some(key),
                    None => merge.next()?,
                };
                let Some(key) = next else { break };
                if !records.contains_key(&key.index) {
                    let meta = frozen
                        .segment
                        .metas
                        .get(&key.index)
                        .cloned()
                        .context("survivor metadata missing")?;
                    if !records.is_empty() && bytes + meta.body_bytes > refetch_bytes {
                        pending = Some(key);
                        break;
                    }
                    bytes += meta.body_bytes;
                    records.insert(key.index, meta);
                }
                window.push((key.index, key.row));
            }
            if window.is_empty() {
                return anyhow::Ok(());
            }
            let mut start = 0;
            while start < window.len() {
                let fetch_wall = Instant::now();
                let (fetched, admitted) =
                    fetch_window_prefix(&service, &records, &window[start..]).await?;
                service.shared.batch_metrics.lock().unwrap().add(|o| &mut o.write_fetch_wall_us, elapsed_us(fetch_wall));
                let end = start + admitted;
                let gathered = Instant::now();
                let batch = gather(&schema, &fetched, &window[start..end])?;
                {
                    let mut metrics = service.shared.batch_metrics.lock().unwrap();
                    metrics.add(|o| &mut o.write_gather_us, elapsed_us(gathered));
                    metrics.observed.clustered_chunks += 1;
                }
                start = end;
                if tx.send(Ok((batch, WindowCharge { _bodies: fetched, _merge: None }))).await.is_err() {
                    // Consumer dropped the stream.
                    return anyhow::Ok(());
                }
            }
        }
    }
    .await;
    if let Err(error) = result {
        let _ = tx.send(Err(error)).await;
    }
}

async fn refetch_waiting(
    service: &Service,
    index: u64,
    meta: &BatchMeta,
) -> Result<(Vec<RecordBatch>, MergeReservation)> {
    let started = Instant::now();
    loop {
        if let Some(fetched) = service.try_refetch_bodies(index, meta.clone()).await? {
            service.shared.batch_metrics.lock().unwrap().add(|o| &mut o.write_refetch_us, elapsed_us(started));
            return Ok(fetched);
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Fetch a contiguous prefix of the sorted rows, keeping the decoded bodies
/// for that prefix until the caller has formed its output batch. Only the
/// first record can wait for admission, when the prefix holds no reservation.
async fn fetch_window_prefix(
    service: &Service,
    records: &BTreeMap<u64, BatchMeta>,
    sorted: &[(u64, u32)],
) -> Result<(BTreeMap<u64, (Vec<RecordBatch>, MergeReservation)>, usize)> {
    use futures::StreamExt;
    // Distinct records in first-use order.
    let mut order = Vec::<u64>::new();
    let mut set = std::collections::BTreeSet::new();
    for &(index, _) in sorted {
        if set.insert(index) {
            order.push(index);
        }
    }
    let mut held = BTreeMap::new();
    let mut fetched_bytes = 0;
    let Some(&first) = order.first() else {
        return Ok((held, 0));
    };
    // All records start concurrently without waiting and stop at the first
    // admission refusal (in sorted order). If even the first record was
    // refused, every other reservation is released and the first record
    // alone waits for admission, holding nothing, as before.
    // Owned inputs only: the future must not borrow from the iterator, or the
    // enclosing stream fails the higher-ranked Send/FnOnce bound.
    let mut all = Vec::with_capacity(order.len());
    for &index in &order {
        let meta = records.get(&index).context("sorted source record missing")?.clone();
        all.push((index, meta, service.clone()));
    }
    let mut rest = futures::stream::iter(all.into_iter().map(|(index, meta, service)| async move {
        let bytes = meta.body_bytes;
        let started = Instant::now();
        let fetched = service.try_refetch_bodies(index, meta).await?;
        service.shared.batch_metrics.lock().unwrap().add(|o| &mut o.write_refetch_us, elapsed_us(started));
        Ok::<_, anyhow::Error>((index, bytes, fetched))
    }))
    .buffered(WINDOW_FETCH_PARALLELISM);
    let mut refused = false;
    while let Some(next) = rest.next().await {
        let (index, bytes, fetched) = next?;
        match fetched {
            Some(fetched) if !refused => {
                fetched_bytes += bytes;
                held.insert(index, fetched);
            }
            _ => refused = true,
        }
    }
    drop(rest);
    if held.is_empty() {
        let meta = records.get(&first).context("sorted source record missing")?;
        fetched_bytes = meta.body_bytes;
        held.insert(first, refetch_waiting(service, first, meta).await?);
    }
    // Admit the longest sorted prefix whose records were all fetched.
    let admitted = sorted
        .iter()
        .take_while(|(index, _)| held.contains_key(index))
        .count();
    held.retain(|index, _| sorted[..admitted].iter().any(|(i, _)| i == index));
    let mut metrics = service.shared.batch_metrics.lock().unwrap();
    metrics.observed.refetched_records += held.len() as u64;
    metrics.observed.refetched_bytes += fetched_bytes;
    Ok((held, admitted))
}

/// Concurrent WAL body fetches per publication window.
const WINDOW_FETCH_PARALLELISM: usize = 64;

/// Copy the window's rows, in key order, into one storage-schema batch.
fn gather(
    schema: &SchemaRef,
    fetched: &BTreeMap<u64, (Vec<RecordBatch>, MergeReservation)>,
    window: &[(u64, u32)],
) -> Result<RecordBatch> {
    let mut batches = Vec::<RecordBatch>::new();
    let mut base = BTreeMap::<u64, (usize, Locate)>::new();
    for (&index, (bodies, _)) in fetched {
        base.insert(index, (batches.len(), Locate::new(bodies)));
        for batch in bodies {
            batches.push(RecordBatch::try_new(
                schema.clone(),
                batch.columns().to_vec(),
            )?);
        }
    }
    let order = window
        .iter()
        .map(|(index, row)| {
            let (first, locate) = base.get_mut(index).context("window record missing")?;
            let (b, local) = locate.at(*row)?;
            Ok((*first + b, local))
        })
        .collect::<Result<Vec<_>>>()?;
    let refs = batches.iter().collect::<Vec<_>>();
    Ok(interleave_record_batch(&refs, &order)?)
}

pub(super) enum Stage {
    Collect,
    Decide,
}

fn external(error: anyhow::Error) -> DataFusionError {
    DataFusionError::External(error.into())
}
