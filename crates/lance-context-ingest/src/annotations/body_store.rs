//! Owner-side body store: fetch each committed WAL body once.
//!
//! The owner batch collect stage decodes every committed record to extract
//! keys. Before this store, it then dropped the decoded bodies and the write
//! stage (`survivor_stream`) re-read every surviving record from the WAL at
//! publication. The store keeps those decoded bodies instead:
//!
//! * Keyed by WAL index and verified against `BatchMeta.digest` (and the full
//!   metadata) on every read, so a reused index can never serve a stale body.
//! * RAM is charged to the apply budget (`MergeMemoryBudget`). With executor
//!   admission, all owners share the actual pool and RAM bodies spill on its
//!   existing cache reclamation path. Standalone owners retain their half-budget
//!   cache policy so their independent apply/lookup budgets keep headroom.
//! * Over budget, bodies are spilled to `<owner spill dir>/bodies` as Arrow
//!   IPC files (the owner batch `spill_dir`, normally the executor PVC).
//! * Records whose ordered apply found no survivors are evicted at apply.
//!   Everything at or below a retired publication's sources is evicted when
//!   the publication is installed. The directory is cleared at open.
//! * A miss (restart, eviction race, spill I/O failure) falls back to the WAL
//!   fetch. The WAL stays the durability source; this is only a cache.
use super::*;
use std::{
    collections::BTreeMap,
    io::{BufReader, BufWriter},
    path::{Path, PathBuf},
};

const IO_BUFFER: usize = 1 << 20;

enum Body {
    Ram {
        batches: Vec<RecordBatch>,
        _reservation: MergeReservation,
    },
    Spilled {
        path: PathBuf,
        bytes: u64,
    },
}

struct Entry {
    meta: BatchMeta,
    body: Body,
}

impl Drop for Entry {
    fn drop(&mut self) {
        if let Body::Spilled { path, .. } = &self.body {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub(super) struct BodyStore {
    dir: Option<PathBuf>,
    budget: Arc<MergeMemoryBudget>,
    entries: Mutex<BTreeMap<u64, Entry>>,
    reclaiming: Mutex<()>,
}

pub(super) enum Lookup {
    Hit(Vec<RecordBatch>, MergeReservation),
    /// Present but the read workspace is not admitted now.
    Pressure,
    Miss,
}

impl BodyStore {
    /// `dir` is the owner's spill directory; `bodies/` below it is cleared.
    pub fn open(dir: Option<&Path>, budget: Arc<MergeMemoryBudget>) -> Result<Arc<Self>> {
        let dir = match dir {
            Some(root) => {
                let dir = root.join("bodies");
                if dir.exists() {
                    std::fs::remove_dir_all(&dir)
                        .with_context(|| format!("clear body store {}", dir.display()))?;
                }
                std::fs::create_dir_all(&dir)
                    .with_context(|| format!("create body store {}", dir.display()))?;
                Some(dir)
            }
            None => None,
        };
        let store = Arc::new(Self {
            dir,
            budget,
            entries: Mutex::new(BTreeMap::new()),
            reclaiming: Mutex::new(()),
        });
        let cache: Arc<dyn lance_context_core::merge_budget::MemoryCache> = store.clone();
        store.budget.register_cache(Arc::downgrade(&cache));
        Ok(store)
    }

    pub fn contains(&self, index: u64, meta: &BatchMeta) -> bool {
        self.entries
            .lock()
            .unwrap()
            .get(&index)
            .is_some_and(|e| e.meta == *meta)
    }

    /// Bytes in RAM and on the PVC.
    pub fn bytes(&self) -> (u64, u64) {
        self.entries
            .lock()
            .unwrap()
            .values()
            .fold((0, 0), |(ram, disk), e| match &e.body {
                Body::Ram { _reservation, .. } => (ram + _reservation.bytes() as u64, disk),
                Body::Spilled { bytes, .. } => (ram, disk + bytes),
            })
    }

    /// Keep a decoded body. Returns spilled bytes (0 when kept in RAM).
    /// Blocking file I/O; call from a blocking thread.
    pub fn put_blocking(
        &self,
        index: u64,
        meta: BatchMeta,
        batches: Vec<RecordBatch>,
        transferred: Option<MergeReservation>,
        _source: lance_context_core::merge_budget::MergeReservationHold,
    ) -> Result<u64> {
        if self.contains(index, &meta) {
            return Ok(0);
        }
        let size: usize = batches.iter().map(|b| b.get_array_memory_size()).sum();
        let limit = self.budget.limit();
        // Shared admission moves the decoded backing's existing charge here.
        // Never acquire another charge for the same Arrow allocation. Without
        // a transferable charge, keep the source hold through the PVC write.
        let reservation = if self.budget.uses_external_pool() {
            transferred
        } else if self.budget.reserved().saturating_add(size) <= limit / 2 {
            self.budget.try_reserve(size)
        } else {
            None
        };
        let (body, spilled) = match (reservation, &self.dir) {
            (Some(reservation), _) => (
                Body::Ram {
                    batches,
                    _reservation: reservation,
                },
                0,
            ),
            (None, Some(dir)) => {
                let path = dir.join(format!("{index}-{}.arrow", Uuid::new_v4()));
                let bytes = match write_ipc(&path, &batches) {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        let _ = std::fs::remove_file(&path);
                        return Err(error);
                    }
                };
                (Body::Spilled { path, bytes }, bytes)
            }
            // No PVC and no RAM: the WAL remains the source for this record.
            (None, None) => return Ok(0),
        };
        self.entries
            .lock()
            .unwrap()
            .insert(index, Entry { meta, body });
        Ok(spilled)
    }

    /// Read a stored body. A RAM hit shares the already-charged buffers; a
    /// spilled hit admits its decode workspace against the shared budget.
    pub async fn get(&self, index: u64, meta: &BatchMeta) -> Result<Lookup> {
        let spilled = {
            let entries = self.entries.lock().unwrap();
            let Some(entry) = entries.get(&index) else {
                return Ok(Lookup::Miss);
            };
            if entry.meta != *meta || entry.meta.digest != meta.digest {
                return Ok(Lookup::Miss);
            }
            match &entry.body {
                Body::Ram {
                    batches,
                    _reservation,
                } => {
                    // Evicting the cache entry must not release admission while
                    // a publication still retains its Arrow backing.
                    return Ok(Lookup::Hit(batches.clone(), _reservation.share()));
                }
                Body::Spilled { path, bytes } => (path.clone(), *bytes),
            }
        };
        let (path, bytes) = spilled;
        // Decoded IPC is about the file size; leave room for alignment.
        let Some(reservation) = self
            .budget
            .try_reserve((bytes as usize).saturating_mul(5) / 4)
        else {
            return Ok(Lookup::Pressure);
        };
        match tokio::task::spawn_blocking(move || read_ipc(&path)).await? {
            Ok(batches) => Ok(Lookup::Hit(batches, reservation)),
            // Spill file lost or corrupt: fall back to the WAL.
            Err(_) => {
                self.entries.lock().unwrap().remove(&index);
                Ok(Lookup::Miss)
            }
        }
    }

    pub fn remove(&self, index: u64) {
        let removed = self.entries.lock().unwrap().remove(&index);
        drop(removed);
    }

    /// Evict every body at or below `through` (published or superseded).
    pub fn retire_through(&self, through: u64) {
        let removed = {
            let mut entries = self.entries.lock().unwrap();
            let keep = entries.split_off(&through.saturating_add(1));
            std::mem::replace(&mut *entries, keep)
        };
        // File removal outside the lock.
        drop(removed);
    }
}

impl lance_context_core::merge_budget::MemoryCache for BodyStore {
    fn reclaim(&self, bytes: usize) {
        let Some(dir) = &self.dir else {
            return;
        };
        let Ok(_reclaiming) = self.reclaiming.try_lock() else {
            return;
        };
        let keys: Vec<_> = self
            .entries
            .lock()
            .unwrap()
            .iter()
            .filter_map(|(&index, entry)| matches!(&entry.body, Body::Ram { .. }).then_some(index))
            .collect();
        let mut spilled = 0usize;
        for index in keys {
            if spilled >= bytes {
                break;
            }
            let (meta, batches, hold, size) = {
                let entries = self.entries.lock().unwrap();
                let Some(entry) = entries.get(&index) else {
                    continue;
                };
                let Body::Ram {
                    batches,
                    _reservation,
                } = &entry.body
                else {
                    continue;
                };
                (
                    entry.meta.clone(),
                    batches.clone(),
                    _reservation.retain(),
                    _reservation.bytes(),
                )
            };
            // Do not hold the cache map lock over remote-PVC I/O. The backing
            // stays charged until both this write and any publication aliases
            // have released it. A concurrent retirement must not be reinserted.
            let path = dir.join(format!("{index}-{}.arrow", Uuid::new_v4()));
            let written = write_ipc(&path, &batches);
            drop(batches);
            let old = if let Ok(disk_bytes) = written {
                let mut entries = self.entries.lock().unwrap();
                entries
                    .get_mut(&index)
                    .filter(|entry| entry.meta == meta && matches!(&entry.body, Body::Ram { .. }))
                    .map(|entry| {
                        std::mem::replace(
                            &mut entry.body,
                            Body::Spilled {
                                path: path.clone(),
                                bytes: disk_bytes,
                            },
                        )
                    })
            } else {
                None
            };
            if old.is_some() {
                spilled = spilled.saturating_add(size);
            } else {
                let _ = std::fs::remove_file(path);
            }
            drop(old);
            drop(hold);
        }
    }
}

fn write_ipc(path: &Path, batches: &[RecordBatch]) -> Result<u64> {
    let schema = batches
        .first()
        .map(|b| b.schema())
        .unwrap_or_else(|| Arc::new(arrow_schema::Schema::empty()));
    let file = std::fs::File::create(path)
        .with_context(|| format!("create body spill {}", path.display()))?;
    let mut writer = arrow_ipc::writer::FileWriter::try_new(
        BufWriter::with_capacity(IO_BUFFER, file),
        schema.as_ref(),
    )?;
    for batch in batches {
        writer.write(batch)?;
    }
    writer.finish()?;
    let file = writer
        .into_inner()?
        .into_inner()
        .map_err(|e| e.into_error())?;
    Ok(file.metadata()?.len())
}

fn read_ipc(path: &Path) -> Result<Vec<RecordBatch>> {
    let file =
        std::fs::File::open(path).with_context(|| format!("open body spill {}", path.display()))?;
    let reader =
        arrow_ipc::reader::FileReader::try_new(BufReader::with_capacity(IO_BUFFER, file), None)?;
    reader
        .map(|b| b.map_err(Into::into))
        .collect::<Result<Vec<_>>>()
}

impl Service {
    fn body_store(&self) -> Option<Arc<BodyStore>> {
        self.shared.body_store.lock().unwrap().clone()
    }

    /// Collect stage: keep the decoded body of an owner batch record before
    /// its keys-only `drop_body`. Failure only costs a later WAL fetch.
    pub(super) async fn stash_body(&self, pending: &mut Pending) {
        let Some(store) = self.body_store() else {
            return;
        };
        let mixed::Decoded::Creates { bodies, .. } = &mut pending.decoded else {
            return;
        };
        if pending.keys_only || bodies.is_empty() || store.contains(pending.index, &pending.meta) {
            return;
        }
        let size = bodies.iter().map(RecordBatch::get_array_memory_size).sum();
        let mut transferred = pending._reservation.split_off(size);
        if let Some(charge) = &mut transferred {
            charge.set_backed_bytes(size);
        }
        let source = pending._reservation.retain();
        let (index, meta, batches) = (pending.index, pending.meta.clone(), std::mem::take(bodies));
        let put = tokio::task::spawn_blocking(move || {
            store.put_blocking(index, meta, batches, transferred, source)
        })
        .await;
        match put {
            Ok(Ok(spilled)) if spilled > 0 => {
                let mut metrics = self.shared.batch_metrics.lock().unwrap();
                metrics.observed.body_store_spilled_bytes = metrics
                    .observed
                    .body_store_spilled_bytes
                    .saturating_add(spilled);
            }
            Ok(Ok(_)) => {}
            Ok(Err(error)) => self.warn_body_store(&format!("body store spill failed: {error:#}")),
            Err(error) => self.warn_body_store(&format!("body store spill task failed: {error}")),
        }
    }

    /// Ordered apply decided this record; drop it unless it has survivors.
    pub(super) fn body_store_decided(&self, index: u64, survivors: bool) {
        if !survivors {
            if let Some(store) = self.body_store() {
                store.remove(index);
            }
        }
    }

    /// A publication containing every source at or below `through` is installed.
    pub(super) fn body_store_retire(&self, through: u64) {
        if let Some(store) = self.body_store() {
            store.retire_through(through);
        }
    }

    pub(super) fn body_store_bytes(&self) -> (u64, u64) {
        self.body_store().map_or((0, 0), |s| s.bytes())
    }

    /// Store first; the WAL only on a miss. `None` is admission pressure.
    pub(super) async fn local_or_wal_bodies(
        &self,
        index: u64,
        meta: BatchMeta,
    ) -> Result<Option<(Vec<RecordBatch>, MergeReservation)>> {
        if let Some(store) = self.body_store() {
            match store.get(index, &meta).await? {
                Lookup::Hit(batches, reservation) => {
                    let mut metrics = self.shared.batch_metrics.lock().unwrap();
                    metrics.observed.body_store_hits += 1;
                    return Ok(Some((batches, reservation)));
                }
                Lookup::Pressure => return Ok(None),
                Lookup::Miss => {}
            }
        }
        let Some(pending) = prefetch::fetch(self, index, meta.clone()).await? else {
            return Ok(None);
        };
        let mixed::Decoded::Creates { bodies, .. } = pending.decoded else {
            bail!("immutable body cannot contain patches");
        };
        {
            let mut metrics = self.shared.batch_metrics.lock().unwrap();
            metrics.observed.body_store_misses += 1;
            metrics.observed.body_store_refetch_bytes = metrics
                .observed
                .body_store_refetch_bytes
                .saturating_add(meta.body_bytes);
        }
        self.warn_body_store(&format!(
            "owner body store miss: refetching WAL record {index} ({} bytes)",
            meta.body_bytes
        ));
        Ok(Some((bodies, pending._reservation)))
    }

    /// At most one WARN per 30 s per owner; suppressed count is reported.
    fn warn_body_store(&self, message: &str) {
        let mut last = self.shared.body_store_warn.lock().unwrap();
        let now = std::time::Instant::now();
        last.1 += 1;
        if last
            .0
            .is_none_or(|at| now.duration_since(at) >= Duration::from_secs(30))
        {
            eprintln!(
                "WARN lance-context bucket {}: {message} ({} events since last warning)",
                self.bucket(),
                last.1
            );
            *last = (Some(now), 0);
        }
    }
}
