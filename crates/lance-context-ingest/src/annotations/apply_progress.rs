//! Apply-side progress for one Turns bucket owner: WAL positions, backlog,
//! rates and the lookup/publish totals operators need in one place.
//!
//! Positions are WAL indexes. The WAL index space is shared by every bucket
//! of the replication group, so index deltas are an upper bound on this
//! bucket's record backlog, not an exact record count. Body bytes of the
//! committed-but-unapplied suffix are not tracked: the owner only sees
//! bounded metadata pages of it, never the whole suffix.
use super::*;
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ApplyProgressObservation {
    /// Seconds since this owner's service started.
    pub uptime_secs: f64,
    /// Highest committed (replica-applied) WAL index seen in a source page.
    pub committed_index: u64,
    /// Ordered-apply cut: every record at or below it is Applied/Rejected.
    pub applied_index: u64,
    /// Cut covered by the last installed publication.
    pub materialized_index: u64,
    /// `committed_index - applied_index`, in WAL index units (upper bound
    /// on this bucket's unapplied records; the index space is shared).
    pub apply_backlog_indexes: u64,
    /// `applied_index - materialized_index`, in WAL index units.
    pub publish_backlog_indexes: u64,
    /// Applied-but-unpublished data records and their body bytes (exact).
    pub publish_backlog_records: u64,
    pub publish_backlog_body_bytes: u64,
    /// Seconds since applied first trailed committed in the current lag
    /// episode (0 when caught up). An upper bound on the age of the oldest
    /// unapplied record; the WAL does not carry a commit timestamp.
    pub apply_lag_episode_secs: f64,
    /// Cumulative totals since owner start.
    pub applied_records: u64,
    pub rejected_records: u64,
    pub applied_body_bytes: u64,
    pub applied_rows: u64,
    pub inserted_rows: u64,
    pub duplicate_rows: u64,
    pub published_rows: u64,
    pub publications: u64,
    /// Rates since owner start (per second).
    pub applied_records_per_sec: f64,
    pub applied_rows_per_sec: f64,
    pub inserted_rows_per_sec: f64,
    pub duplicate_rows_per_sec: f64,
    pub published_rows_per_sec: f64,
    pub publications_per_sec: f64,
    /// Rates over the interval since the previous snapshot (per second).
    pub interval_secs: f64,
    pub interval_applied_records_per_sec: f64,
    pub interval_applied_rows_per_sec: f64,
    pub interval_inserted_rows_per_sec: f64,
    pub interval_duplicate_rows_per_sec: f64,
    pub interval_published_rows_per_sec: f64,
    pub interval_publications_per_sec: f64,
    pub lookup: ApplyLookupObservation,
    pub publish: ApplyPublishObservation,
}

/// History dedup lookups, copied from `body_lookup` and phase counters.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ApplyLookupObservation {
    pub completed_lookups: u64,
    /// In-flight `annotation_registration_lookup` phases (sampled gauge).
    pub active_lookups: u64,
    /// History lookup scans executing right now in this whole process
    /// (all owners on the executor), and the peak since process start.
    pub process_active_scans: u64,
    pub process_peak_scans: u64,
    /// Peak concurrent fragment streams observed in one scan.
    pub max_fragment_streams_peak: u64,
    /// Lookups that overlapped another native lookup of this owner.
    pub history_query_overlaps: u64,
    pub elapsed_us: u64,
    pub task_wait_time_ns: u64,
    pub fragments_scanned: u64,
    /// Base fragment count of the last lookup that started a scan.
    pub last_base_fragments: u64,
    pub filter_fragments: u64,
    pub filter_candidate_fragments: u64,
    pub filter_keys_pruned: u64,
    pub filter_build_us: u64,
    pub filter_cache_bytes: u64,
    pub ranges_scanned: u64,
    pub rows_scanned: u64,
    pub lance_bytes_read: u64,
    pub lance_requests: u64,
    /// Apply attempts whose lookup base changed under them (the
    /// `immutable_lookup_invalidated` path seen by the owner driver).
    pub invalidated_lookups: u64,
}

/// One phase's finished count and cumulative seconds.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PhaseTotal {
    pub count: u64,
    pub failed: u64,
    pub active: u64,
    pub secs: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ApplyPublishObservation {
    pub prepare: PhaseTotal,
    pub blob_write: PhaseTotal,
    pub commit: PhaseTotal,
    pub install: PhaseTotal,
    pub full_body_apply: PhaseTotal,
}

#[derive(Clone, Copy, Default)]
struct Totals {
    applied_records: u64,
    applied_rows: u64,
    inserted_rows: u64,
    duplicate_rows: u64,
    published_rows: u64,
    publications: u64,
}

pub(crate) struct Tracker {
    started: Instant,
    committed: u64,
    applied: u64,
    materialized: u64,
    lag_since: Option<Instant>,
    totals: Totals,
    rejected_records: u64,
    applied_body_bytes: u64,
    invalidated_lookups: u64,
    /// Applied, not yet materialized: (index, body_bytes, inserted rows).
    unpublished: VecDeque<(u64, u64, u64)>,
    unpublished_bytes: u64,
    previous: Option<(Instant, Totals)>,
}

impl Default for Tracker {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            committed: 0,
            applied: 0,
            materialized: 0,
            lag_since: None,
            totals: Totals::default(),
            rejected_records: 0,
            applied_body_bytes: 0,
            invalidated_lookups: 0,
            unpublished: VecDeque::new(),
            unpublished_bytes: 0,
            previous: None,
        }
    }
}

impl Tracker {
    fn update_lag(&mut self) {
        if self.committed > self.applied {
            self.lag_since.get_or_insert_with(Instant::now);
        } else {
            self.lag_since = None;
        }
    }

    pub fn committed(&mut self, index: u64) {
        self.committed = self.committed.max(index);
        self.update_lag();
    }

    /// Progress without a data record (control/foreign records skipped).
    pub fn advanced(&mut self, through: u64) {
        self.applied = self.applied.max(through);
        self.committed = self.committed.max(self.applied);
        self.update_lag();
    }

    pub fn applied(
        &mut self,
        index: u64,
        body_bytes: u64,
        rows: u64,
        inserted: Option<u64>,
        applied: bool,
    ) {
        if applied {
            let t = &mut self.totals;
            t.applied_records = t.applied_records.saturating_add(1);
            t.applied_rows = t.applied_rows.saturating_add(rows);
            if let Some(inserted) = inserted {
                t.inserted_rows = t.inserted_rows.saturating_add(inserted);
                t.duplicate_rows = t
                    .duplicate_rows
                    .saturating_add(rows.saturating_sub(inserted));
            }
            self.applied_body_bytes = self.applied_body_bytes.saturating_add(body_bytes);
            self.unpublished
                .push_back((index, body_bytes, inserted.unwrap_or(0)));
            self.unpublished_bytes = self.unpublished_bytes.saturating_add(body_bytes);
        } else {
            self.rejected_records = self.rejected_records.saturating_add(1);
        }
        self.advanced(index);
    }

    /// Seed positions with the cut recovered from the installed base.
    pub fn recovered(through: u64) -> Self {
        Self {
            committed: through,
            applied: through,
            materialized: through,
            ..Self::default()
        }
    }

    pub fn invalidated_lookup(&mut self) {
        self.invalidated_lookups = self.invalidated_lookups.saturating_add(1);
    }

    /// A publication covering `through` was installed. Published rows are
    /// the first-create (inserted) rows of the records it retired.
    pub fn published(&mut self, through: u64) {
        self.materialized = self.materialized.max(through);
        self.totals.publications = self.totals.publications.saturating_add(1);
        while self
            .unpublished
            .front()
            .is_some_and(|(i, _, _)| *i <= through)
        {
            let (_, bytes, rows) = self.unpublished.pop_front().unwrap();
            self.unpublished_bytes = self.unpublished_bytes.saturating_sub(bytes);
            self.totals.published_rows = self.totals.published_rows.saturating_add(rows);
        }
    }

    pub fn snapshot(
        &mut self,
        lookups: &BodyLookupObservation,
        phases: &[crate::materializer::observation::Observation],
    ) -> ApplyProgressObservation {
        let now = Instant::now();
        let uptime = now.duration_since(self.started).as_secs_f64();
        let rate = |n: u64, secs: f64| if secs > 0.0 { n as f64 / secs } else { 0.0 };
        let t = self.totals;
        let (interval, d) = match self.previous {
            Some((at, p)) => (
                now.duration_since(at).as_secs_f64(),
                Totals {
                    applied_records: t.applied_records - p.applied_records,
                    applied_rows: t.applied_rows - p.applied_rows,
                    inserted_rows: t.inserted_rows - p.inserted_rows,
                    duplicate_rows: t.duplicate_rows - p.duplicate_rows,
                    published_rows: t.published_rows - p.published_rows,
                    publications: t.publications - p.publications,
                },
            ),
            None => (uptime, t),
        };
        self.previous = Some((now, t));
        let phase = |name: &str| {
            phases
                .iter()
                .find(|p| p.phase == name)
                .map(|p| PhaseTotal {
                    count: p.completed,
                    failed: p.failed,
                    active: p.active,
                    secs: Duration::from_micros(p.elapsed_micros).as_secs_f64(),
                })
                .unwrap_or_default()
        };
        let lookup_phase = phase("annotation_registration_lookup");
        ApplyProgressObservation {
            uptime_secs: uptime,
            committed_index: self.committed,
            applied_index: self.applied,
            materialized_index: self.materialized,
            apply_backlog_indexes: self.committed.saturating_sub(self.applied),
            publish_backlog_indexes: self.applied.saturating_sub(self.materialized),
            publish_backlog_records: self.unpublished.len() as u64,
            publish_backlog_body_bytes: self.unpublished_bytes,
            apply_lag_episode_secs: self
                .lag_since
                .map_or(0.0, |at| now.duration_since(at).as_secs_f64()),
            applied_records: t.applied_records,
            rejected_records: self.rejected_records,
            applied_body_bytes: self.applied_body_bytes,
            applied_rows: t.applied_rows,
            inserted_rows: t.inserted_rows,
            duplicate_rows: t.duplicate_rows,
            published_rows: t.published_rows,
            publications: t.publications,
            applied_records_per_sec: rate(t.applied_records, uptime),
            applied_rows_per_sec: rate(t.applied_rows, uptime),
            inserted_rows_per_sec: rate(t.inserted_rows, uptime),
            duplicate_rows_per_sec: rate(t.duplicate_rows, uptime),
            published_rows_per_sec: rate(t.published_rows, uptime),
            publications_per_sec: rate(t.publications, uptime),
            interval_secs: interval,
            interval_applied_records_per_sec: rate(d.applied_records, interval),
            interval_applied_rows_per_sec: rate(d.applied_rows, interval),
            interval_inserted_rows_per_sec: rate(d.inserted_rows, interval),
            interval_duplicate_rows_per_sec: rate(d.duplicate_rows, interval),
            interval_published_rows_per_sec: rate(d.published_rows, interval),
            interval_publications_per_sec: rate(d.publications, interval),
            lookup: ApplyLookupObservation {
                completed_lookups: lookups.completed_lookups,
                active_lookups: lookup_phase.active,
                process_active_scans: crate::turn_ingestion::lookup_scan_concurrency().0 as u64,
                process_peak_scans: crate::turn_ingestion::lookup_scan_concurrency().1 as u64,
                max_fragment_streams_peak: lookups.max_fragment_streams_peak as u64,
                history_query_overlaps: lookups.history_query_overlaps,
                elapsed_us: lookups.elapsed_us,
                task_wait_time_ns: lookups.task_wait_time_ns.total,
                fragments_scanned: lookups.fragments_scanned.total,
                last_base_fragments: lookups.last_base_fragments,
                filter_fragments: lookups.filter_fragments,
                filter_candidate_fragments: lookups.filter_candidate_fragments,
                filter_keys_pruned: lookups.filter_keys_pruned,
                filter_build_us: lookups.filter_build_us,
                filter_cache_bytes: lookups.filter_cache_bytes,
                ranges_scanned: lookups.ranges_scanned.total,
                rows_scanned: lookups.rows_scanned.total,
                lance_bytes_read: lookups.lance_bytes_read,
                lance_requests: lookups.lance_requests,
                invalidated_lookups: self.invalidated_lookups,
            },
            publish: ApplyPublishObservation {
                prepare: phase("prepare"),
                blob_write: phase("blob_write"),
                commit: phase("commit"),
                install: phase("annotation_install_hold"),
                full_body_apply: phase("annotation_full_body_apply"),
            },
        }
    }
}

impl Service {
    /// Apply-side positions, backlog and rates for this bucket owner.
    /// Each call also advances the interval-rate baseline.
    /// Applied comes from the ordered-apply watch; positions are seeded
    /// with the recovered cut, so a restarted owner reports them at once.
    pub fn apply_progress_observation(&self) -> ApplyProgressObservation {
        let applied = self.shared.progress.borrow().through;
        let lookups = self.shared.body_lookups.lock().unwrap().clone();
        let phases = self.shared.phases.observation();
        let mut tracker = self.shared.apply_progress.lock().unwrap();
        tracker.advanced(applied);
        tracker.snapshot(&lookups, phases.as_slice())
    }
}
