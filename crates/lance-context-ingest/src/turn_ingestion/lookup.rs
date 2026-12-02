//! Bounded composite-key probes against the full body dataset.
use super::*;
use datafusion_physical_plan::ExecutionPlan;
use futures::TryStreamExt;
use lance::{
    dataset::scanner::DatasetRecordBatchStream,
    io::exec::filtered_read::{FilteredReadExec, FilteredReadThreadingMode},
    Dataset,
};
use lance_context_core::{MergeMemoryBudget, MergeReservation};
use lance_datafusion::exec::{
    collect_execution_metrics, execute_plan, ExecutionSummaryCounts, LanceExecutionOptions,
};
use lance_datafusion::utils::MetricsExt;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

const ADMITTED_SCAN_READAHEAD: usize = 8;
/// Default fragments read concurrently by a membership scan. Each fragment's
/// key columns are small (~200 KB per request on production tables), so the
/// scan is bound by object-store round trips, not bandwidth.
const LOOKUP_FRAGMENT_READAHEAD: usize = 128;
const MAX_KEY_BYTES: usize = 64 << 10;
const SCAN_BATCH_ROWS: usize = 2048;
#[cfg(test)]
mod tests;

/// Independent controls within an admitted, unordered membership scan, used
/// by a standalone lookup or an explicit ingestion Runtime builder override.
/// More task partitions also increase concurrent decode demand. The fragment
/// limit also applies when an indexed plan keeps a single task partition. Both
/// controls use the captured Dataset's existing shared native memory pool.
#[derive(Clone, Copy, Debug)]
pub struct TurnLookupParallelism {
    pub task_partitions: usize,
    pub fragment_readahead: usize,
}

impl TurnLookupParallelism {
    pub(crate) fn validate(self, session: &lance::session::Session) -> Result<()> {
        ensure!(
            self.task_partitions > 0 && self.fragment_readahead > 0,
            "body lookup parallelism must be nonzero"
        );
        ensure!(
            session.native_memory().is_some(),
            "explicit body lookup parallelism requires a shared native memory pool"
        );
        Ok(())
    }
}

/// One admitted lookup window. Projection counters describe returned key
/// batches; they are not physical object-store or HTTP bytes. Native counters
/// snapshot successful scans at lookup completion, including early exits.
/// They exclude work finishing later; a lookup that starts no scan has none.
#[derive(Clone, Debug, Default)]
pub struct TurnLookupObservation {
    pub requested_keys: usize,
    pub staged_keys: usize,
    /// Committed positive membership reused from the existing Session cache.
    pub cached_keys: usize,
    /// Exact distinct requested keys found in the captured base, excluding
    /// staged hits and projected cross-product candidates.
    pub history_hits: usize,
    /// Requested keys absent after a successful complete historical lookup.
    /// Admission failures, errors and cancellation do not produce this count.
    pub history_misses: usize,
    pub scans_started: u64,
    pub projected_rows: u64,
    pub projected_array_bytes: u64,
    pub elapsed_us: u64,
    /// Time since window preparation to the first returned key batch, including
    /// planning/waiting; absent for empty or staging-only results.
    pub first_result_us: Option<usize>,
    /// Maximum native scan partition count in this query's plan, not physical I/O.
    pub scan_partitions: usize,
    /// Peak owned fragment task producers in a parallel native scan, including
    /// opening files. Excludes already-issued decode and physical I/O lifetimes.
    pub fragment_streams_peak: Option<usize>,
    pub lance_bytes_read: Option<usize>,
    pub lance_requests: Option<usize>,
    pub lance_indices_loaded: Option<usize>,
    pub fragments_scanned: Option<usize>,
    pub ranges_scanned: Option<usize>,
    pub rows_scanned: Option<usize>,
    /// Native task-stream wait time in nanoseconds; this is not CPU time.
    pub task_wait_time_ns: Option<usize>,
    /// Primary-key columns covered by a scalar index (e.g. ZoneMap/Bloom)
    /// on the captured base when the scan was planned.
    pub indexed_key_columns: usize,
    /// The native plan consumed a scalar index input for the key filter.
    pub index_used: bool,
    /// Fragments in the captured base when the scan was planned.
    pub base_fragments: usize,
}

/// Key-only results for a bounded window on one captured base, augmented by
/// first creates proved by ordered application. The staging lookup guards
/// reuse of negative answers across publication.
pub struct TurnLookup {
    base: Arc<Dataset>,
    keys: BTreeMap<String, bool>,
    observation: TurnLookupObservation,
    _workspace: MergeReservation,
}

/// A bounded input window, before capturing the base and doing any native I/O.
pub(crate) struct PreparedTurnLookup {
    pub(crate) keys: BTreeMap<String, bool>,
    pub(crate) cached_keys: usize,
    pub(crate) native_running: Option<Arc<AtomicBool>>,
    workspace: MergeReservation,
    started: Instant,
}

impl TurnLookup {
    pub fn matches(&self, base: &Arc<Dataset>) -> bool {
        Arc::ptr_eq(&self.base, base)
    }

    pub fn get(&self, key: &str) -> Option<bool> {
        self.keys.get(key).copied()
    }

    /// Ordered apply can add proven positives while extending the covered cut.
    pub(crate) fn keys_mut(&mut self) -> &mut BTreeMap<String, bool> {
        &mut self.keys
    }

    pub fn observation(&self) -> &TurnLookupObservation {
        &self.observation
    }

    /// The exact dataset snapshot these answers were computed against.
    pub(crate) fn base(&self) -> &Arc<Dataset> {
        &self.base
    }

    /// Reuse the answers and workspace reservation for a follow-up lookup.
    /// Positive answers are kept; only absent keys are probed again.
    pub(crate) fn into_prepared(self) -> PreparedTurnLookup {
        PreparedTurnLookup {
            keys: self.keys,
            cached_keys: 0,
            native_running: None,
            workspace: self._workspace,
            started: Instant::now(),
        }
    }
}

/// Fragments of `current` that a full lookup on `previous` did not scan with
/// identical content. `None` means the delta cannot be reasoned about safely
/// (different table, version did not advance, legacy fragments without a
/// stable physical row count, a new or changed deletion file, which could
/// remove a previously found key); callers must then run a full lookup.
/// Compaction-rewritten fragments get new ids and are rescanned: correct, but
/// more work. Any same-id fragment whose files/deletions differ is rescanned.
pub(crate) fn delta_fragments(
    previous: &Dataset,
    current: &Dataset,
) -> Option<Vec<lance_table::format::Fragment>> {
    if previous.uri() != current.uri()
        || current.manifest().version <= previous.manifest().version
        || previous.schema() != current.schema()
    {
        return None;
    }
    let scanned = previous
        .fragments()
        .iter()
        .map(|fragment| (fragment.id, fragment))
        .collect::<std::collections::HashMap<_, _>>();
    let mut delta = Vec::new();
    for fragment in current.fragments().iter() {
        if fragment.physical_rows.is_none() {
            return None;
        }
        let old = scanned.get(&fragment.id);
        if old.is_some_and(|old| *old == fragment) {
            continue;
        }
        if fragment.deletion_file.is_some()
            && old.is_none_or(|old| old.deletion_file != fragment.deletion_file)
        {
            return None;
        }
        delta.push(fragment.clone());
    }
    Some(delta)
}

impl TurnIngestionSpec {
    pub(crate) fn lookup_workspace(&self, lengths: impl Iterator<Item = usize>) -> Result<usize> {
        let names = self
            .primary_key
            .iter()
            .try_fold(0usize, |total, name| {
                total.checked_add(name.len().checked_mul(8)?)
            })
            .context("body lookup field names overflow")?;
        let nodes = self
            .primary_key
            .len()
            .checked_add(1)
            .and_then(|columns| columns.checked_mul(512))
            .context("body lookup key columns overflow")?;
        lengths
            .into_iter()
            .try_fold(names, |total, length| {
                total
                    .checked_add(length.checked_mul(8)?)?
                    .checked_add(nodes)
            })
            .context("body lookup workspace overflow")
    }
    /// Resolve the entire admitted key window with one scan of one snapshot.
    /// The caller accumulates unresolved keys across incoming frames before
    /// calling; do not loop over arbitrarily small windows on a large base.
    ///
    /// Per-column membership predicates let Lance use available indices while
    /// avoiding a deep OR expression for composite keys. Their cross product
    /// can include other keys, so exact composite membership is checked below.
    /// Without an index this is one key-only streaming scan, irrespective of
    /// the number of requested keys. All hits end the scan early; misses require
    /// exhausting it. This existence query is not a historical uniqueness audit.
    ///
    /// `None` means workspace was not admitted, not that keys are absent. It
    /// never waits for admission while ordered apply holds other resources.
    /// Membership alone does not deduplicate concurrent writes. The caller must
    /// retain its protected read view and validate [`TurnLookup::matches`] before
    /// ordered application; this helper does not fence publication or file GC.
    /// Native scan errors propagate rather than becoming negative lookups.
    /// Lance scan/decoder workspace requires separate caller admission.
    pub async fn lookup_existing(
        &self,
        base: Arc<Dataset>,
        keys: &[&str],
        workspace: &Arc<MergeMemoryBudget>,
    ) -> Result<Option<TurnLookup>> {
        let Some(prepared) = self.prepare_lookup(keys, workspace)? else {
            return Ok(None);
        };
        Ok(Some(self.lookup_prepared(base, prepared).await?))
    }

    /// Compare parallelism on an already authorized, fixed snapshot using the
    /// same key admission, predicates, exact membership and early exit as normal
    /// ingestion. Only eligible unordered native reads change; indexed inputs,
    /// row streams and ranged reads retain their existing plans.
    ///
    /// This does not open a table, retain a GC lease, change owner defaults or
    /// create a separate memory pool. The caller must bind a captured key set to
    /// this exact base and retain its original host pool. Native refusal remains
    /// an error, never a successful miss. Values must be nonzero; actual
    /// read/decode allocations remain admitted by the caller's native pool.
    pub async fn lookup_existing_with_parallelism(
        &self,
        base: Arc<Dataset>,
        keys: &[&str],
        workspace: &Arc<MergeMemoryBudget>,
        parallelism: TurnLookupParallelism,
    ) -> Result<Option<TurnLookup>> {
        parallelism.validate(&base.session())?;
        let Some(prepared) = self.prepare_lookup(keys, workspace)? else {
            return Ok(None);
        };
        Ok(Some(
            self.lookup_prepared_with_parallelism(base, prepared, Some(parallelism))
                .await?,
        ))
    }

    pub(crate) fn prepare_lookup(
        &self,
        keys: &[&str],
        workspace: &Arc<MergeMemoryBudget>,
    ) -> Result<Option<PreparedTurnLookup>> {
        if keys.is_empty() {
            return Ok(None);
        }
        let started = Instant::now();
        ensure!(
            keys.iter()
                .all(|key| !key.is_empty() && key.len() <= MAX_KEY_BYTES),
            "body lookup key exceeds limit"
        );
        let bytes = self.lookup_workspace(keys.iter().map(|key| key.len()))?;
        if bytes > workspace.limit() {
            return Ok(None);
        }
        let Some(reservation) = workspace.try_reserve(bytes) else {
            return Ok(None);
        };
        Ok(Some(PreparedTurnLookup {
            keys: keys.iter().map(|key| ((*key).to_owned(), false)).collect(),
            cached_keys: 0,
            native_running: None,
            workspace: reservation,
            started,
        }))
    }

    pub(crate) async fn lookup_prepared(
        &self,
        base: Arc<Dataset>,
        prepared: PreparedTurnLookup,
    ) -> Result<TurnLookup> {
        self.lookup_prepared_with_parallelism(base, prepared, None)
            .await
    }

    pub(crate) async fn lookup_prepared_with_parallelism(
        &self,
        base: Arc<Dataset>,
        prepared: PreparedTurnLookup,
        parallelism: Option<TurnLookupParallelism>,
    ) -> Result<TurnLookup> {
        self.lookup_prepared_in(base, prepared, parallelism, None)
            .await
    }

    /// The same exact membership lookup restricted to `fragments` of `base`.
    /// Only keys still marked absent are probed; positives are preserved.
    /// Exact for `base` only when every other fragment was already scanned
    /// for these keys (see [`delta_fragments`]).
    pub(crate) async fn lookup_prepared_fragments(
        &self,
        base: Arc<Dataset>,
        prepared: PreparedTurnLookup,
        parallelism: Option<TurnLookupParallelism>,
        fragments: Vec<lance_table::format::Fragment>,
    ) -> Result<TurnLookup> {
        self.lookup_prepared_in(base, prepared, parallelism, Some(fragments))
            .await
    }

    async fn lookup_prepared_in(
        &self,
        base: Arc<Dataset>,
        prepared: PreparedTurnLookup,
        parallelism: Option<TurnLookupParallelism>,
        fragments: Option<Vec<lance_table::format::Fragment>>,
    ) -> Result<TurnLookup> {
        if let Some(parallelism) = parallelism {
            parallelism.validate(&base.session())?;
        }
        ensure!(
            arrow_schema::Schema::from(base.schema()) == *self.body_schema
                || arrow_schema::Schema::from(base.schema())
                    == *crate::annotations::single_body::storage_schema(self)?,
            "body lookup schema differs from its ingestion specification"
        );
        let PreparedTurnLookup {
            keys: mut requested,
            cached_keys,
            native_running,
            workspace: reservation,
            started,
        } = prepared;
        let known_keys = requested.values().filter(|present| **present).count();
        let staged_keys = known_keys - cached_keys;
        let mut remaining = requested.len() - known_keys;
        let mut observation = TurnLookupObservation {
            requested_keys: requested.len(),
            staged_keys,
            cached_keys,
            ..Default::default()
        };
        if remaining == 0 || fragments.as_ref().is_some_and(Vec::is_empty) {
            observation.history_misses = remaining;
            observation.elapsed_us = started.elapsed().as_micros().try_into().unwrap_or(u64::MAX);
            return Ok(TurnLookup {
                base,
                keys: requested,
                observation,
                _workspace: reservation,
            });
        }
        let mut column_values = vec![BTreeSet::new(); self.primary_key.len()];
        for (key, present) in &requested {
            if *present {
                continue;
            }
            for (values, value) in column_values.iter_mut().zip(self.key_values(key)?) {
                values.insert(value.into_owned());
            }
        }
        // Lead with the routing column. On a table clustered by it (sorted
        // compaction) its ZoneMap answers `IN` per zone and skips whole
        // fragments; the other members still refine, and exact composite
        // membership is checked below. Conjunct order does not change results.
        let routing = self.routing_column();
        let mut members = self
            .primary_key
            .iter()
            .zip(column_values)
            .collect::<Vec<_>>();
        members.sort_by_key(|(name, _)| name.as_str() != routing);
        let predicate = members
            .into_iter()
            .map(|(name, values)| {
                let values = values
                    .into_iter()
                    .map(|value| format!("'{}'", value.replace('\'', "''")))
                    .collect::<Vec<_>>()
                    .join(",");
                format!("`{}` IN ({values})", name.replace('`', "``"))
            })
            .collect::<Vec<_>>()
            .join(" AND ");
        let mut scan = base.scan();
        let restricted = fragments.is_some();
        if let Some(fragments) = fragments {
            observation.base_fragments = fragments.len();
            scan.with_fragments(fragments);
        }
        scan.project(
            &self
                .primary_key
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
        )?;
        scan.filter(&predicate)?;
        // The filter is a per-column IN list on exactly the key columns, so a
        // ZoneMap/Bloom index on any of them prunes fragments/zones before
        // reading. Enable scalar index use explicitly and record coverage.
        let indexed = indexed_key_columns(&base, &self.primary_key).await?;
        observation.indexed_key_columns = indexed;
        if !restricted {
            observation.base_fragments = base.get_fragments().len();
        }
        if indexed > 0 {
            scan.use_scalar_index(true);
        }
        let readahead = if base.session().native_memory().is_some() {
            // These are scanner targets, not a replacement for admission of
            // actual native pages. Keep the caller's pool and shared runtime.
            scan.batch_size_bytes(1 << 20).io_buffer_size(8 << 20);
            ADMITTED_SCAN_READAHEAD
        } else {
            1
        };
        scan.batch_size(SCAN_BATCH_ROWS)
            .batch_readahead(readahead)
            .fragment_readahead(parallelism.map_or(
                if readahead > 1 { LOOKUP_FRAGMENT_READAHEAD } else { 1 },
                |p| p.fragment_readahead,
            ));
        if readahead > 1 {
            scan.scan_in_order(false);
        }
        observation.scans_started = 1;
        // The owner uses this lifetime only to observe overlap of two native
        // lookup futures. It carries no validity or publication authority.
        let _activity = NativeActivity::start(native_running);
        // Keep the scanner's plan so an all-hit early exit can report work
        // without polling to EOF just to trigger its completion callback.
        // Preserve Scanner::execution_options and the logical schema adapter.
        let plan = scan.create_plan().await?;
        observation.index_used = uses_index(plan.as_ref());
        let plan = if readahead > 1 {
            parallel_membership_scan(plan, parallelism.map_or(LOOKUP_FRAGMENT_READAHEAD, |p| p.task_partitions))?
        } else {
            plan
        };
        let mut stream = DatasetRecordBatchStream::new(execute_plan(
            plan.clone(),
            LanceExecutionOptions {
                runtime_env: base.session().runtime_env(),
                batch_size: Some(SCAN_BATCH_ROWS),
                ..Default::default()
            },
        )?);
        while let Some(batch) = stream.try_next().await? {
            observation.first_result_us.get_or_insert_with(|| {
                started
                    .elapsed()
                    .as_micros()
                    .try_into()
                    .unwrap_or(usize::MAX)
            });
            observation.projected_rows = observation
                .projected_rows
                .saturating_add(batch.num_rows() as u64);
            observation.projected_array_bytes = observation
                .projected_array_bytes
                .saturating_add(batch.get_array_memory_size() as u64);
            let columns = batch
                .columns()
                .iter()
                .map(|column| {
                    column
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .context("invalid body key projection")
                })
                .collect::<Result<Vec<_>>>()?;
            for row in 0..batch.num_rows() {
                ensure!(
                    columns.iter().all(|column| !column.is_null(row)),
                    "null materialized body key"
                );
                let values = columns
                    .iter()
                    .map(|column| column.value(row))
                    .collect::<Vec<_>>();
                let key = self.business_key(&values, MAX_KEY_BYTES)?;
                if let Some(found) = requested.get_mut(&key) {
                    if !*found {
                        *found = true;
                        remaining -= 1;
                    }
                }
            }
            if remaining == 0 {
                break;
            }
        }
        drop(stream);
        observation.history_hits = requested.len() - known_keys - remaining;
        observation.history_misses = remaining;
        // One snapshot for either completion path. Do not wait for cancelled
        // background work: these are observed plan metrics, not all store I/O.
        let mut stats = ExecutionSummaryCounts::default();
        collect_execution_metrics(plan.as_ref(), &mut stats);
        collect_scan_activity(plan.as_ref(), &mut observation);
        drop(plan);
        observation.lance_bytes_read = Some(stats.bytes_read);
        observation.lance_requests = Some(stats.requests);
        observation.lance_indices_loaded = Some(stats.indices_loaded);
        observation.fragments_scanned = stats.all_counts.get("fragments_scanned").copied();
        observation.ranges_scanned = stats.all_counts.get("ranges_scanned").copied();
        observation.rows_scanned = stats.all_counts.get("rows_scanned").copied();
        observation.task_wait_time_ns = stats.all_times.get("task_wait_time").copied();
        observation.elapsed_us = started.elapsed().as_micros().try_into().unwrap_or(u64::MAX);
        Ok(TurnLookup {
            base,
            keys: requested,
            observation,
            _workspace: reservation,
        })
    }
}

/// Key columns with at least one scalar index segment on this base.
async fn indexed_key_columns(base: &Dataset, primary_key: &[String]) -> Result<usize> {
    use lance::index::DatasetIndexExt;
    let indices = base.load_indices().await?;
    let schema = base.schema();
    Ok(primary_key
        .iter()
        .filter(|name| {
            schema.field(name).is_some_and(|field| {
                indices
                    .iter()
                    .any(|index| index.fields.first() == Some(&field.id))
            })
        })
        .count())
}

fn uses_index(plan: &dyn ExecutionPlan) -> bool {
    if let Some(read) = plan.downcast_ref::<FilteredReadExec>() {
        if read.index_input().is_some() {
            return true;
        }
    }
    let name = plan.name();
    if name.contains("ScalarIndex") || name.contains("MaterializeIndex") {
        return true;
    }
    plan.children()
        .iter()
        .any(|child| uses_index(child.as_ref()))
}

/// Membership needs no row order. Use the native shared task stream so each
/// fragment is scanned once, with bounded readers and streaming result merging.
/// Keep indexed/row-stream/ranged reads on their original execution path: their
/// selectors can require a particular input partition or logical row order.
fn parallel_membership_scan(
    plan: Arc<dyn ExecutionPlan>,
    partitions: usize,
) -> Result<Arc<dyn ExecutionPlan>> {
    if let Some(read) = plan.downcast_ref::<FilteredReadExec>() {
        if read.index_input().is_some()
            || read.row_stream_input().is_some()
            || read.options().scan_range_before_filter.is_some()
            || read.options().scan_range_after_filter.is_some()
        {
            return Ok(plan);
        }
        let options = read
            .options()
            .clone()
            .with_threading_mode(FilteredReadThreadingMode::MultiplePartitions(partitions));
        return Ok(Arc::new(FilteredReadExec::try_new(
            read.dataset().clone(),
            options,
            None,
        )?));
    }
    let children = plan
        .children()
        .iter()
        .map(|child| parallel_membership_scan((*child).clone(), partitions))
        .collect::<Result<Vec<_>>>()?;
    if children.is_empty() {
        Ok(plan)
    } else {
        Ok(plan.with_new_children(children)?)
    }
}

fn collect_scan_activity(plan: &dyn ExecutionPlan, observation: &mut TurnLookupObservation) {
    if let Some(read) = plan.downcast_ref::<FilteredReadExec>() {
        let partitions = match read.options().threading_mode {
            FilteredReadThreadingMode::OnePartitionMultipleThreads(_) => 1,
            FilteredReadThreadingMode::MultiplePartitions(n) => n,
        };
        observation.scan_partitions = observation.scan_partitions.max(partitions);
        if partitions > 1 {
            if let Some(metrics) = read.metrics() {
                for (name, gauge) in metrics.iter_gauges() {
                    if name.as_ref() == "parallel_fragment_streams_peak" {
                        observation.fragment_streams_peak = Some(
                            observation
                                .fragment_streams_peak
                                .unwrap_or(0)
                                .max(gauge.value()),
                        );
                    }
                }
            }
        }
    }
    for child in plan.children() {
        collect_scan_activity(child.as_ref(), observation);
    }
}

struct NativeActivity(Option<Arc<AtomicBool>>);

impl NativeActivity {
    fn start(active: Option<Arc<AtomicBool>>) -> Self {
        if let Some(active) = &active {
            active.store(true, Ordering::Relaxed);
        }
        Self(active)
    }
}

impl Drop for NativeActivity {
    fn drop(&mut self) {
        if let Some(active) = &self.0 {
            active.store(false, Ordering::Relaxed);
        }
    }
}
