//! Process-local, per-table publication pipeline observations.
//!
//! Complements the aggregate [`super::observation::Counters`] phases with a
//! per-table view: per-stage counts/timings, last success, the current stage
//! and how long it has been running, close outcomes, and publication sizes.
//! Never read by publication logic.
use serde::Serialize;
use std::{
    collections::{BTreeMap, VecDeque},
    future::Future,
    sync::{Mutex, OnceLock},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use uuid::Uuid;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// Source selection plus durable plan record.
    Plan,
    /// Source pins on every selected group.
    Pin,
    /// Fetching one pinned WAL record (per record).
    Fetch,
    /// Durable `Prepare` record of the prepared descriptors.
    Apply,
    /// File materialization of the pinned plan (fetch + decode + blob write).
    Prepare,
    /// One Lance file-writer task.
    BlobWrite,
    /// Lance manifest commit of the fixed target.
    Commit,
    /// Catalog confirmation (installation) of the committed target.
    Install,
    /// Source closure of one group (retires WAL payload).
    Close,
    /// Durable `AdvancePublication` of the source cursors.
    Advance,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct StageView {
    pub started: u64,
    pub completed: u64,
    pub failed: u64,
    pub elapsed_ms: u64,
    pub max_elapsed_ms: u64,
    pub last_elapsed_ms: u64,
    pub last_success_unix_ms: Option<u64>,
    pub last_failure_unix_ms: Option<u64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TableView {
    pub stages: BTreeMap<Stage, StageView>,
    /// Most recently entered stage still running, and for how long.
    pub current_stage: Option<Stage>,
    pub current_stage_ms: Option<u64>,
    pub publications: u64,
    pub publications_last_minute: u64,
    pub last_publication_unix_ms: Option<u64>,
    pub ms_since_last_publication: Option<u64>,
    /// Totals and the last publication's size.
    pub records_total: u64,
    pub source_bytes_total: u64,
    pub rows_fetched_total: u64,
    pub last_records: u64,
    pub last_source_bytes: u64,
    /// WAL records retired by source closures of this table (equals selected
    /// records of closed publications).
    pub wal_records_retired_total: u64,
    pub last_wal_records_retired: u64,
    /// `close.closed`, `close.recovered`, `close.repin_ok`, `close.repin_failed`,
    /// `close.rejected`, `close.error`, `close.recover_failed`.
    pub close_outcomes: BTreeMap<&'static str, u64>,
}

#[derive(Default)]
struct Table {
    view: TableView,
    active: BTreeMap<Stage, (u64, Instant)>,
    recent: VecDeque<Instant>,
    last_publication: Option<Instant>,
}

fn registry() -> &'static Mutex<BTreeMap<Uuid, Table>> {
    static R: OnceLock<Mutex<BTreeMap<Uuid, Table>>> = OnceLock::new();
    R.get_or_init(Default::default)
}

fn with<T>(table: Uuid, f: impl FnOnce(&mut Table) -> T) -> T {
    let mut r = registry().lock().unwrap_or_else(|p| p.into_inner());
    f(r.entry(table).or_default())
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis().min(u64::MAX as u128) as u64)
}

fn ms(d: Duration) -> u64 {
    d.as_millis().min(u64::MAX as u128) as u64
}

pub(crate) struct Guard {
    table: Uuid,
    stage: Stage,
    start: Instant,
    ok: Option<bool>,
}

pub(crate) fn enter(table: Uuid, stage: Stage) -> Guard {
    let start = Instant::now();
    with(table, |t| {
        t.view.stages.entry(stage).or_default().started += 1;
        let a = t.active.entry(stage).or_insert((0, start));
        if a.0 == 0 {
            a.1 = start;
        }
        a.0 += 1;
    });
    Guard {
        table,
        stage,
        start,
        ok: None,
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        let elapsed = ms(self.start.elapsed());
        let ok = self.ok.unwrap_or(false);
        with(self.table, |t| {
            if let Some(a) = t.active.get_mut(&self.stage) {
                a.0 = a.0.saturating_sub(1);
                if a.0 == 0 {
                    t.active.remove(&self.stage);
                }
            }
            let s = t.view.stages.entry(self.stage).or_default();
            s.completed += 1;
            s.elapsed_ms = s.elapsed_ms.saturating_add(elapsed);
            s.max_elapsed_ms = s.max_elapsed_ms.max(elapsed);
            s.last_elapsed_ms = elapsed;
            if ok {
                s.last_success_unix_ms = Some(unix_ms());
            } else {
                s.failed += 1;
                s.last_failure_unix_ms = Some(unix_ms());
            }
        });
    }
}

pub(crate) async fn measure<T, E>(
    table: Uuid,
    stage: Stage,
    future: impl Future<Output = Result<T, E>>,
) -> Result<T, E> {
    let mut guard = enter(table, stage);
    let result = future.await;
    guard.ok = Some(result.is_ok());
    result
}

pub(crate) fn close_outcome(table: Uuid, name: &'static str) {
    with(table, |t| *t.view.close_outcomes.entry(name).or_default() += 1);
}

pub(crate) fn rows_fetched(table: Uuid, rows: usize) {
    with(table, |t| t.view.rows_fetched_total += rows as u64);
}

/// One advanced publication: its selected WAL records were retired.
pub(crate) fn published(table: Uuid, records: u64, source_bytes: u64) {
    let now = Instant::now();
    with(table, |t| {
        let v = &mut t.view;
        v.publications += 1;
        v.records_total += records;
        v.source_bytes_total = v.source_bytes_total.saturating_add(source_bytes);
        v.last_records = records;
        v.last_source_bytes = source_bytes;
        v.wal_records_retired_total += records;
        v.last_wal_records_retired = records;
        v.last_publication_unix_ms = Some(unix_ms());
        t.last_publication = Some(now);
        t.recent.push_back(now);
        while t
            .recent
            .front()
            .is_some_and(|at| now.duration_since(*at) > Duration::from_secs(60))
        {
            t.recent.pop_front();
        }
    });
}

/// Snapshot every table seen by this process.
pub fn observation() -> BTreeMap<Uuid, TableView> {
    let now = Instant::now();
    let r = registry().lock().unwrap_or_else(|p| p.into_inner());
    r.iter()
        .map(|(table, t)| {
            let mut v = t.view.clone();
            // The latest-started active stage is the one the table waits in.
            if let Some((stage, (_, since))) = t.active.iter().max_by_key(|(_, (_, at))| *at) {
                v.current_stage = Some(*stage);
                v.current_stage_ms = Some(ms(now.saturating_duration_since(*since)));
            }
            v.publications_last_minute = t
                .recent
                .iter()
                .filter(|at| now.duration_since(**at) <= Duration::from_secs(60))
                .count() as u64;
            v.ms_since_last_publication = t.last_publication.map(|at| ms(now.duration_since(at)));
            (*table, v)
        })
        .collect()
}
