//! Process-local retirement observations for `/status`.
//!
//! Nothing here is read by an apply decision, encoded into replicated state,
//! checkpoints or `Limits::identity`. Counters start at zero on every process
//! start and include entries replayed while reopening the local log.
use super::*;
use std::{
    collections::VecDeque,
    sync::{Mutex, OnceLock},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// Bound for the per-group (applied index, local apply time) samples. When
/// full, every other sample is dropped so the window coarsens instead of
/// shrinking. At one sample per second this covers > 1 h before coarsening.
const MAX_SAMPLES: usize = 4096;

#[derive(Clone, Debug, Default, Serialize)]
pub struct TableCounters {
    /// Data appends this leader refused before proposal because the group's
    /// unretired records reached `max_records` (early record backpressure).
    pub refused_at_record_cap: u64,
    pub retired_records: u64,
    pub retired_bytes: u64,
    pub retire_events: u64,
    pub last_retire_unix_ms: Option<u64>,
}

/// Cumulative since process start.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Counters {
    pub retired_records: u64,
    pub retired_bytes: u64,
    /// Closure applications that retired at least zero records (close/recover).
    pub retire_events: u64,
    pub last_retire_unix_ms: Option<u64>,
    /// Local apply -> retire latency of retired records, from apply samples.
    /// Records applied before this process started are not sampled.
    pub retire_latency_samples: u64,
    pub retire_latency_sum_ms: u64,
    pub retire_latency_max_ms: u64,
    /// `<command>.<outcome>`: close.closed, close.duplicate,
    /// close.rejected_{prefix,pending,closed,capacity}, recover.closed,
    /// recover_pinless.closed, recover.duplicate, recover.rejected_*,
    /// pin.pinned, pin.duplicate, pin.gap_admitted, pin.rejected_*.
    pub outcomes: BTreeMap<&'static str, u64>,
    /// Data appends refused before proposal at `max_records` (all tables).
    pub refused_at_record_cap: u64,
}

#[derive(Default)]
struct GroupMetrics {
    counters: Counters,
    tables: BTreeMap<Uuid, TableCounters>,
    samples: VecDeque<(u64, Instant)>,
}

fn registry() -> &'static Mutex<BTreeMap<u64, GroupMetrics>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<u64, GroupMetrics>>> = OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}

fn with<T>(group: u64, f: impl FnOnce(&mut GroupMetrics) -> T) -> T {
    let mut registry = registry().lock().unwrap_or_else(|p| p.into_inner());
    f(registry.entry(group).or_default())
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis().min(u64::MAX as u128) as u64)
}

fn ms(d: Duration) -> u64 {
    d.as_millis().min(u64::MAX as u128) as u64
}

impl GroupMetrics {
    /// Approximate local age of `index`, and whether it is only a lower bound
    /// (the index predates every retained sample).
    fn age(&self, index: u64, now: Instant) -> Option<(Duration, bool)> {
        let first = self.samples.front()?;
        let at = self.samples.partition_point(|(i, _)| *i <= index);
        Some(if at == 0 {
            (now.saturating_duration_since(first.1), true)
        } else {
            (now.saturating_duration_since(self.samples[at - 1].1), false)
        })
    }
}

/// Record that `index` was applied now. At most one sample per second.
pub(super) fn applied(group: u64, index: u64) {
    let now = Instant::now();
    with(group, |g| {
        if g
            .samples
            .back()
            .is_some_and(|(_, t)| now.saturating_duration_since(*t) < Duration::from_secs(1))
        {
            return;
        }
        if g.samples.len() >= MAX_SAMPLES {
            let mut keep = false;
            g.samples.retain(|_| {
                keep = !keep;
                keep
            });
        }
        g.samples.push_back((index, now));
    });
}

/// A data append was refused before proposal at the record cap.
pub(super) fn refused_records(group: u64, table: Uuid) {
    with(group, |g| {
        g.counters.refused_at_record_cap += 1;
        g.tables.entry(table).or_default().refused_at_record_cap += 1;
    });
}

pub(super) fn outcome(group: u64, name: &'static str) {
    with(group, |g| *g.counters.outcomes.entry(name).or_default() += 1);
}

pub(super) fn retired(group: u64, table: Uuid, records: &[(u64, BatchMeta)]) {
    let now = Instant::now();
    let unix = unix_ms();
    with(group, |g| {
        let bytes: u64 = records.iter().map(|(_, m)| m.body_bytes).sum();
        let mut latency = (0u64, 0u64, 0u64);
        for (index, _) in records {
            if let Some((age, false)) = g.age(*index, now) {
                let age = ms(age);
                latency.0 += 1;
                latency.1 = latency.1.saturating_add(age);
                latency.2 = latency.2.max(age);
            }
        }
        let c = &mut g.counters;
        c.retired_records += records.len() as u64;
        c.retired_bytes = c.retired_bytes.saturating_add(bytes);
        c.retire_events += 1;
        c.last_retire_unix_ms = Some(unix);
        c.retire_latency_samples += latency.0;
        c.retire_latency_sum_ms = c.retire_latency_sum_ms.saturating_add(latency.1);
        c.retire_latency_max_ms = c.retire_latency_max_ms.max(latency.2);
        let t = g.tables.entry(table).or_default();
        t.retired_records += records.len() as u64;
        t.retired_bytes = t.retired_bytes.saturating_add(bytes);
        t.retire_events += 1;
        t.last_retire_unix_ms = Some(unix);
    });
}

#[derive(Clone, Debug, Serialize)]
pub struct ClosureView {
    pub index: u64,
    pub pin_index: u64,
    pub plan_index: u64,
    pub after: u64,
    pub through: u64,
    pub version: u64,
    pub published_index: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct PinView {
    pub index: u64,
    pub plan_index: u64,
    pub read_version: u64,
    pub after: u64,
    pub through: u64,
    pub records: usize,
}

/// Per source table, derived from replicated state plus process counters.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SourceView {
    pub unretired_records: u64,
    pub unretired_bytes: u64,
    /// unretired_records / group max_records, 0..=1.
    pub share_of_record_cap: f64,
    /// Newest unretired accepted index of this table.
    pub newest_unretired_index: Option<u64>,
    /// committed - oldest unretired index of this table.
    pub oldest_unretired_index_distance: Option<u64>,
    pub oldest_unretired_index: Option<u64>,
    pub oldest_unretired_age_ms: Option<u64>,
    pub last_closure: Option<ClosureView>,
    pub pinned: bool,
    pub pin: Option<PinView>,
    /// committed - last closure through (or committed when never closed).
    pub retire_lag_index: u64,
    pub retired: TableCounters,
}

/// Per group, derived from replicated state plus process counters.
#[derive(Clone, Debug, Default, Serialize)]
pub struct GroupView {
    pub committed: u64,
    pub applied: u64,
    pub accepted_records: u64,
    pub accepted_bytes: u64,
    /// `Limits::max_records`; data appends are refused once
    /// `accepted_records` (+ in-flight) reaches it.
    pub max_records: u64,
    /// accepted_records / max_records, 0..=1.
    pub record_fill: f64,
    /// Table holding the most unretired records, and how many.
    pub top_source: Option<Uuid>,
    pub top_source_records: u64,
    pub oldest_unretired_index: Option<u64>,
    /// committed - oldest unretired accepted index.
    pub oldest_unretired_index_distance: Option<u64>,
    /// Local apply age of the oldest unretired record. When
    /// `oldest_unretired_age_lower_bound`, the record predates this process
    /// (or the sample window) and the real age is at least this value.
    pub oldest_unretired_age_ms: Option<u64>,
    pub oldest_unretired_age_lower_bound: bool,
    pub max_retire_lag_index: u64,
    pub producer_receipts: u64,
    /// `Limits::max_producers`; once `producer_receipts` reaches it, every
    /// append from a producer without a receipt commits `Applied::Capacity`
    /// regardless of `max_records`. Receipts are released by source closure.
    pub max_producers: u64,
    pub retired_boundaries: u64,
    pub pins: u64,
    pub closed_tables: u64,
    pub counters: Counters,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Observation {
    pub retirement: GroupView,
    pub sources: BTreeMap<Uuid, SourceView>,
}

impl Node {
    /// One pass over accepted metadata (bounded by `max_records`); no payload
    /// reads and no replicated writes.
    pub(crate) fn retirement_observation(&self, group: u64) -> Result<Observation> {
        let g = self.groups.get(&group).context("unhosted group")?;
        let committed = g.raw.store().durable_commit()?;
        let state = &g.state;
        let now = Instant::now();
        let registry = registry().lock().unwrap_or_else(|p| p.into_inner());
        let metrics = registry.get(&group);
        let age = |index: u64| metrics.and_then(|m| m.age(index, now));
        let mut sources: BTreeMap<Uuid, SourceView> = BTreeMap::new();
        let mut view = GroupView {
            committed,
            applied: state.applied,
            producer_receipts: state.producers.len() as u64,
            retired_boundaries: state.retired.len() as u64,
            pins: state.pins.len() as u64,
            closed_tables: state.closed.len() as u64,
            counters: metrics.map(|m| m.counters.clone()).unwrap_or_default(),
            ..Default::default()
        };
        for (&index, meta) in &state.accepted {
            if meta.kind != crate::record::RecordKind::Data {
                continue;
            }
            view.accepted_records += 1;
            view.accepted_bytes = view.accepted_bytes.saturating_add(meta.body_bytes);
            view.oldest_unretired_index.get_or_insert(index);
            let s = sources.entry(meta.stream).or_default();
            s.unretired_records += 1;
            s.unretired_bytes = s.unretired_bytes.saturating_add(meta.body_bytes);
            s.oldest_unretired_index.get_or_insert(index);
            s.newest_unretired_index = Some(index);
        }
        if let Some(oldest) = view.oldest_unretired_index {
            view.oldest_unretired_index_distance = Some(committed.saturating_sub(oldest));
            if let Some((a, lower)) = age(oldest) {
                view.oldest_unretired_age_ms = Some(ms(a));
                view.oldest_unretired_age_lower_bound = lower;
            }
        }
        for (table, closed) in &state.closed {
            let c = closed.permit.closure();
            sources.entry(*table).or_default().last_closure = Some(ClosureView {
                index: closed.index,
                pin_index: closed.pin_index,
                plan_index: c.plan_index,
                after: c.after,
                through: c.through,
                version: c.version,
                published_index: c.published_index,
            });
        }
        for (table, pin) in &state.pins {
            let s = pin.permit.selection();
            sources.entry(*table).or_default().pin = Some(PinView {
                index: pin.index,
                plan_index: s.plan_index,
                read_version: s.read_version,
                after: s.range.after,
                through: s.range.through,
                records: s.range.records.len(),
            });
        }
        if let Some(m) = metrics {
            for (table, counters) in &m.tables {
                sources.entry(*table).or_default().retired = counters.clone();
            }
        }
        view.max_records = self.limits.max_records;
        view.max_producers = self.limits.max_producers;
        let cap = self.limits.max_records.max(1) as f64;
        view.record_fill = view.accepted_records as f64 / cap;
        for (table, s) in &sources {
            if s.unretired_records > view.top_source_records {
                view.top_source = Some(*table);
                view.top_source_records = s.unretired_records;
            }
        }
        for s in sources.values_mut() {
            s.share_of_record_cap = s.unretired_records as f64 / cap;
            s.oldest_unretired_index_distance = s
                .oldest_unretired_index
                .map(|i| committed.saturating_sub(i));
            s.pinned = s.pin.is_some();
            s.retire_lag_index =
                committed.saturating_sub(s.last_closure.as_ref().map_or(0, |c| c.through));
            if s.unretired_records == 0 {
                // Nothing is waiting: an idle table is not lagging retirement.
                s.retire_lag_index = 0;
            }
            s.oldest_unretired_age_ms = s
                .oldest_unretired_index
                .and_then(|i| age(i))
                .map(|(a, _)| ms(a));
            view.max_retire_lag_index = view.max_retire_lag_index.max(s.retire_lag_index);
        }
        Ok(Observation {
            retirement: view,
            sources,
        })
    }
}
