//! The version-bound Lance scan leaf.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::SchemaRef;
use datafusion::common::config::ConfigOptions;
use datafusion::common::stats::Precision;
use datafusion::common::{internal_err, Result, Statistics};
use datafusion::error::DataFusionError;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::filter_pushdown::{
    ChildPushdownResult, FilterPushdownPhase, FilterPushdownPropagation, PushedDown,
};
use datafusion::physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet, RecordOutput, Time,
};
use datafusion::physical_plan::stream::{EmptyRecordBatchStream, RecordBatchStreamAdapter};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
    PlanProperties,
};
use futures::{StreamExt, TryStreamExt};
use lance::Dataset;
use lance_table::format::Fragment;

use super::binding::{DatasetOpener, VersionRef};
use super::runtime_filter::{self, ResidualFilter};
use super::sample::FilterSample;
use super::spec::LanceScanSpec;
use super::split::{split_for_tasks_with_work_targets, FragmentWork};
use super::timeline::ScanTimeline;
use crate::error::{find_error, wire_error, QueryError, SourceError};

/// Planning-time work estimates for the fragments a scan reads.
///
/// Only the planning node has these; decoded worker copies do not need them.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanWork {
    /// One entry per fragment read by the scan, in any order.
    pub fragments: Vec<FragmentWork>,
    /// Estimated fraction of rows that pass the pushed filter; `None` when the
    /// scan has no filter.
    pub filter_selectivity: Option<f64>,
    /// The rows the pushed filter kept in a sample of the table, when the
    /// scan sampled it (see [`super::SampleConfig`]).
    pub filter_sample: Option<FilterSample>,
}

impl ScanWork {
    fn subset(&self, ids: &[u64]) -> Self {
        let wanted: std::collections::HashSet<u64> = ids.iter().copied().collect();
        Self {
            fragments: self
                .fragments
                .iter()
                .filter(|f| wanted.contains(&f.id))
                .copied()
                .collect(),
            filter_selectivity: self.filter_selectivity,
            filter_sample: self.filter_sample,
        }
    }

    /// Live rows before filtering, when every fragment records its row count.
    pub fn rows(&self) -> Option<u64> {
        self.fragments
            .iter()
            .map(|f| f.rows)
            .try_fold(0u64, |acc, rows| rows.map(|r| acc.saturating_add(r)))
    }

    /// Estimated stored bytes of the projected columns, when known.
    pub fn bytes(&self) -> Option<u64> {
        self.fragments
            .iter()
            .map(|f| f.bytes)
            .try_fold(0u64, |acc, bytes| bytes.map(|b| acc.saturating_add(b)))
    }
}

/// Scans one bound Lance dataset version.
///
/// Each output partition reads a fixed, disjoint set of fragments, so the
/// partitions of all task variants of one scan cover the scanned input exactly
/// once. The scan reports unknown partitioning and no output ordering: fragment
/// assignment is not a SQL key partitioning.
///
/// A scan also applies the runtime filters operators above it (hash joins,
/// top-k sorts) push down while the query runs (see
/// [`super::runtime_filter`]); they belong to the local plan, so they are
/// not encoded with the scan.
pub struct LanceScanExec {
    spec: Arc<LanceScanSpec>,
    opener: Arc<dyn DatasetOpener>,
    work: Option<Arc<ScanWork>>,
    runtime_filters: Vec<Arc<dyn PhysicalExpr>>,
    /// What a row a runtime filter removes would cost on its way to the
    /// join that built the filter, by the filter's expression id, in
    /// nanoseconds ([`super::RuntimeFilterCarry`]).
    runtime_filter_carry: HashMap<u64, f64>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
    /// When this instance's partitions start and end ([`super::timeline`]).
    timeline: OnceLock<Arc<ScanTimeline>>,
}

impl fmt::Debug for LanceScanExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LanceScanExec")
            .field("spec", &self.spec)
            .field("work", &self.work)
            .field("runtime_filters", &self.runtime_filters)
            .field("runtime_filter_carry", &self.runtime_filter_carry)
            .finish()
    }
}

impl LanceScanExec {
    /// Create a scan. `work` should be supplied on the planning node.
    pub fn new(
        spec: LanceScanSpec,
        opener: Arc<dyn DatasetOpener>,
        work: Option<ScanWork>,
    ) -> Result<Self> {
        if spec.partitions.is_empty() {
            return internal_err!(
                "LanceScanExec for {} needs at least one partition",
                spec.table
            );
        }
        let properties = PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&spec.schema)),
            Partitioning::UnknownPartitioning(spec.partitions.len()),
            EmissionType::Incremental,
            Boundedness::Bounded,
        );
        Ok(Self {
            spec: Arc::new(spec),
            opener,
            work: work.map(Arc::new),
            runtime_filters: Vec::new(),
            runtime_filter_carry: HashMap::new(),
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
            timeline: OnceLock::new(),
        })
    }

    /// The runtime filters this scan applies.
    pub fn runtime_filters(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.runtime_filters
    }

    /// What a row of this scan costs on its way to the join that built each
    /// of its runtime filters, by the filter's expression id, in nanoseconds
    /// ([`super::RuntimeFilterCarry`]).
    pub(crate) fn runtime_filter_carry(&self) -> &HashMap<u64, f64> {
        &self.runtime_filter_carry
    }

    /// This scan without the runtime filters `remove` picks, if it picks any.
    pub(crate) fn without_runtime_filters(
        &self,
        remove: impl Fn(&Arc<dyn PhysicalExpr>) -> bool,
    ) -> Option<Self> {
        if !self.runtime_filters.iter().any(&remove) {
            return None;
        }
        Some(LanceScanExec {
            spec: Arc::clone(&self.spec),
            opener: Arc::clone(&self.opener),
            work: self.work.clone(),
            runtime_filters: self
                .runtime_filters
                .iter()
                .filter(|filter| !remove(filter))
                .cloned()
                .collect(),
            runtime_filter_carry: self.runtime_filter_carry.clone(),
            properties: Arc::clone(&self.properties),
            metrics: ExecutionPlanMetricsSet::new(),
            timeline: OnceLock::new(),
        })
    }

    /// This scan with the carry of each of its runtime filters `carry`
    /// holds (by expression id), if that changes any.
    pub(crate) fn with_runtime_filter_carry(&self, carry: &HashMap<u64, f64>) -> Option<Self> {
        let mut known = self.runtime_filter_carry.clone();
        for id in self
            .runtime_filters
            .iter()
            .filter_map(|f| f.expression_id())
        {
            if let Some(value) = carry.get(&id) {
                known.insert(id, *value);
            }
        }
        if known == self.runtime_filter_carry {
            return None;
        }
        Some(LanceScanExec {
            spec: Arc::clone(&self.spec),
            opener: Arc::clone(&self.opener),
            work: self.work.clone(),
            runtime_filters: self.runtime_filters.clone(),
            runtime_filter_carry: known,
            properties: Arc::clone(&self.properties),
            metrics: ExecutionPlanMetricsSet::new(),
            timeline: OnceLock::new(),
        })
    }

    pub fn spec(&self) -> &LanceScanSpec {
        &self.spec
    }

    pub fn opener(&self) -> &Arc<dyn DatasetOpener> {
        &self.opener
    }

    pub fn work(&self) -> Option<&ScanWork> {
        self.work.as_deref()
    }

    /// Split this scan into `tasks` variants. Every variant keeps this scan's
    /// partition count and schema; together the variants read each fragment
    /// exactly once.
    pub fn split_for_tasks(&self, tasks: usize) -> Result<Vec<LanceScanExec>> {
        self.split_for_tasks_with_work_targets(tasks, 1, 0)
    }

    /// Split with explicit byte and CPU-row work targets. A zero row target
    /// keeps ordinary byte/row-fallback balancing. Targets size work; they do
    /// not change source versions, filters, schema or SQL partitioning.
    pub fn split_for_tasks_with_work_targets(
        &self,
        tasks: usize,
        bytes_per_task: usize,
        cpu_rows_per_task: usize,
    ) -> Result<Vec<LanceScanExec>> {
        let partitions = self.spec.partitions.len();
        let fragments: Vec<FragmentWork> = match &self.work {
            Some(work) => work.fragments.clone(),
            None => self
                .spec
                .fragment_ids()
                .map(|id| FragmentWork {
                    id,
                    rows: None,
                    bytes: None,
                })
                .collect(),
        };
        let assignment = split_for_tasks_with_work_targets(
            &fragments,
            tasks,
            partitions,
            bytes_per_task,
            cpu_rows_per_task,
        );
        super::split::verify_disjoint_cover(self.spec.fragment_ids(), assignment.iter().flatten())
            .map_err(|detail| {
                DataFusionError::Internal(format!(
                    "invalid fragment assignment for {}: {detail}",
                    self.spec.table
                ))
            })?;
        assignment
            .into_iter()
            .map(|task_partitions| {
                let ids: Vec<u64> = task_partitions.iter().flatten().copied().collect();
                let spec = LanceScanSpec {
                    partitions: task_partitions,
                    ..(*self.spec).clone()
                };
                let work = self.work.as_ref().map(|work| work.subset(&ids));
                LanceScanExec::new(spec, Arc::clone(&self.opener), work)
            })
            .collect()
    }

    fn statistics_for(&self, work: Option<&ScanWork>) -> Statistics {
        let mut statistics = Statistics::new_unknown(&self.spec.schema);
        let Some(work) = work else {
            return statistics;
        };
        let nonempty_partitions = self
            .spec
            .partitions
            .iter()
            .filter(|p| !p.is_empty())
            .count();
        let rows = match work.rows() {
            None => Precision::Absent,
            Some(rows) => match work.filter_selectivity {
                None => Precision::Exact(rows as usize),
                Some(guessed) => {
                    let selectivity = work
                        .filter_sample
                        .map_or(guessed, |sample| sample.selectivity());
                    Precision::Inexact(((rows as f64) * selectivity).ceil() as usize)
                }
            },
        };
        statistics.num_rows = match self.spec.limit {
            None => rows,
            Some(limit) => {
                let bound = limit.saturating_mul(nonempty_partitions.max(1));
                match rows {
                    Precision::Exact(rows) => Precision::Inexact(rows.min(bound)),
                    Precision::Inexact(rows) => Precision::Inexact(rows.min(bound)),
                    Precision::Absent => Precision::Inexact(bound),
                }
            }
        };
        statistics
    }
}

/// What Lance's own plan read for a partition, copied when the partition
/// ends: that plan runs inside the scan, not as its child, so its metrics
/// would not show. Prefixed, so they never add to another operator's.
struct LanceMetrics {
    bytes_read: Count,
    iops: Count,
    rows_scanned: Count,
    task_wait: Time,
    /// What its reads asked for, before nearby ranges were merged and large
    /// ones split; its reads by size; and the time they waited to be issued,
    /// for native memory, and for storage.
    requested_bytes: Count,
    reads_by_size: [Count; 4],
    io_queue: Time,
    io_reserve: Time,
    io_read: Time,
}

/// Lance's names of its reads by size, and the names they are copied to.
const READS_BY_SIZE: [(&str, &str); 4] = [
    ("reads_le_64k", "lance_reads_le_64k"),
    ("reads_le_1m", "lance_reads_le_1m"),
    ("reads_le_8m", "lance_reads_le_8m"),
    ("reads_gt_8m", "lance_reads_gt_8m"),
];

impl LanceMetrics {
    /// Nodes of Lance's plan read at most.
    const MAX_NODES: usize = 256;

    fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            bytes_read: MetricBuilder::new(metrics).counter("lance_bytes_read", partition),
            iops: MetricBuilder::new(metrics).counter("lance_iops", partition),
            rows_scanned: MetricBuilder::new(metrics).counter("lance_rows_scanned", partition),
            task_wait: MetricBuilder::new(metrics).subset_time("lance_task_wait_time", partition),
            requested_bytes: MetricBuilder::new(metrics)
                .counter("lance_requested_bytes", partition),
            reads_by_size: READS_BY_SIZE
                .map(|(_, name)| MetricBuilder::new(metrics).counter(name, partition)),
            io_queue: MetricBuilder::new(metrics).subset_time("lance_io_queue_time", partition),
            io_reserve: MetricBuilder::new(metrics).subset_time("lance_io_reserve_time", partition),
            io_read: MetricBuilder::new(metrics).subset_time("lance_io_read_time", partition),
        }
    }

    fn copy(&self, plan: &Arc<dyn ExecutionPlan>) {
        let mut pending = vec![Arc::clone(plan)];
        let mut visited = 0;
        while let Some(node) = pending.pop() {
            visited += 1;
            if visited > Self::MAX_NODES {
                return;
            }
            if let Some(metrics) = node.metrics() {
                let sum = |name: &str| metrics.sum_by_name(name).map_or(0, |v| v.as_usize());
                self.bytes_read.add(sum("bytes_read"));
                self.iops.add(sum("iops"));
                self.rows_scanned.add(sum("rows_scanned"));
                self.task_wait
                    .add_duration(Duration::from_nanos(sum("task_wait_time") as u64));
                self.requested_bytes.add(sum("requested_bytes"));
                for (&(lance, _), count) in READS_BY_SIZE.iter().zip(&self.reads_by_size) {
                    count.add(sum(lance));
                }
                for (name, time) in [
                    ("io_queue_nanos", &self.io_queue),
                    ("io_reserve_nanos", &self.io_reserve),
                    ("io_read_nanos", &self.io_read),
                ] {
                    time.add_duration(Duration::from_nanos(sum(name) as u64));
                }
            }
            pending.extend(node.children().into_iter().cloned());
        }
    }
}

impl DisplayAs for LanceScanExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        let spec = &self.spec;
        write!(
            f,
            "LanceScanExec: table={}, version={}, partitions={}, fragments={}",
            spec.table,
            spec.dataset.version,
            spec.partitions.len(),
            spec.fragment_count()
        )?;
        write!(f, ", projection=[{}]", spec.columns.join(", "))?;
        if let Some(filter) = &spec.filter {
            write!(f, ", filter={filter}")?;
        }
        if let Some(sample) = self.work.as_ref().and_then(|work| work.filter_sample) {
            write!(f, ", filter_sample={}/{}", sample.matched, sample.rows)?;
        }
        if let Some(limit) = spec.limit {
            write!(f, ", limit={limit}")?;
        }
        if !self.runtime_filters.is_empty() {
            let filters: Vec<String> = self.runtime_filters.iter().map(|f| f.to_string()).collect();
            write!(f, ", runtime_filters=[{}]", filters.join(", "))?;
            if !self.runtime_filter_carry.is_empty() {
                let carry: Vec<String> = self
                    .runtime_filters
                    .iter()
                    .map(|filter| {
                        filter
                            .expression_id()
                            .and_then(|id| self.runtime_filter_carry.get(&id))
                            .map_or_else(|| "-".to_string(), |carry| format!("{carry:.0}"))
                    })
                    .collect();
                write!(f, ", runtime_filter_carry_ns=[{}]", carry.join(", "))?;
            }
        }
        if matches!(t, DisplayFormatType::Verbose) {
            write!(f, ", uri={}", spec.dataset.uri)?;
            let sizes: Vec<String> = spec
                .partitions
                .iter()
                .map(|p| p.len().to_string())
                .collect();
            write!(f, ", fragments_per_partition=[{}]", sizes.join(", "))?;
        }
        Ok(())
    }
}

impl ExecutionPlan for LanceScanExec {
    fn name(&self) -> &str {
        "LanceScanExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return internal_err!("LanceScanExec does not accept children");
        }
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let Some(fragment_ids) = self.spec.partitions.get(partition).cloned() else {
            return internal_err!(
                "LanceScanExec for {}: partition {partition} out of range ({} partitions)",
                self.spec.table,
                self.spec.partitions.len()
            );
        };
        let schema = self.schema();
        let baseline = BaselineMetrics::new(&self.metrics, partition);
        let fragments_scanned =
            MetricBuilder::new(&self.metrics).counter("fragments_scanned", partition);
        let runtime_filtered =
            MetricBuilder::new(&self.metrics).counter("runtime_filtered_rows", partition);
        let filter_metrics = if self.runtime_filters.is_empty() {
            runtime_filter::FilterMetrics::default()
        } else {
            runtime_filter::FilterMetrics {
                time: MetricBuilder::new(&self.metrics)
                    .subset_time("runtime_filter_time", partition),
                suspended: MetricBuilder::new(&self.metrics)
                    .counter("runtime_filters_suspended", partition),
                skipped_rows: MetricBuilder::new(&self.metrics)
                    .counter("runtime_filter_skipped_rows", partition),
            }
        };
        let timeline = Arc::clone(self.timeline.get_or_init(|| {
            Arc::new(ScanTimeline::new(self.spec.partitions.len(), &self.metrics))
        }));
        if fragment_ids.is_empty() {
            baseline.done();
            return Ok(timeline.execute(partition, None, None, schema));
        }
        let runtime_filters = self.runtime_filters.clone();
        let runtime_filter_carry = self.runtime_filter_carry.clone();
        // Set when the scan opens, before its first batch.
        let residual = Arc::new(std::sync::OnceLock::<std::sync::Mutex<ResidualFilter>>::new());
        let opened_residual = Arc::clone(&residual);
        let lance_plan = Arc::new(OnceLock::<Arc<dyn ExecutionPlan>>::new());
        let opened_plan = Arc::clone(&lance_plan);

        let spec = Arc::clone(&self.spec);
        let opener = Arc::clone(&self.opener);
        let batch_size = spec
            .options
            .batch_size
            .unwrap_or_else(|| context.session_config().batch_size());
        let open = async move {
            // The joins above completed their filters before polling this
            // scan; an empty build side leaves nothing to read.
            let runtime =
                runtime_filter::open(&runtime_filters, &runtime_filter_carry, &spec.schema)?;
            if runtime.empty {
                let empty: SendableRecordBatchStream =
                    Box::pin(EmptyRecordBatchStream::new(Arc::clone(&spec.schema)));
                return Ok(empty);
            }
            let residual = ResidualFilter::new(&runtime, filter_metrics)?;
            let _ = opened_residual.set(std::sync::Mutex::new(residual));
            let dataset = opener.open(&spec.table, &spec.dataset).await?;
            let fragments = select_fragments(&spec, &dataset, &fragment_ids)?;
            fragments_scanned.add(fragments.len());
            let mut scanner = dataset.scan();
            scanner.with_fragments(fragments);
            scanner
                .project(&spec.columns)
                .map_err(|e| lance_error(&spec, e))?;
            let filter = match (spec.filter.clone(), runtime.lance) {
                (Some(filter), Some(runtime)) => Some(filter.and(runtime)),
                (filter, runtime) => filter.or(runtime),
            };
            if let Some(filter) = filter {
                scanner.filter_expr(filter);
            }
            if let Some(limit) = spec.limit {
                scanner
                    .limit(Some(limit as i64), None)
                    .map_err(|e| lance_error(&spec, e))?;
            }
            scanner.scan_in_order(false);
            scanner.batch_size(batch_size);
            if let Some(readahead) = spec.options.fragment_readahead {
                scanner.fragment_readahead(readahead);
            }
            // Lance admits each read against the node's native budget before
            // issuing it; a stream whose consumer falls behind reads until
            // this buffer is full.
            if let Some(bytes) = opener.scan_io_buffer_bytes() {
                scanner.io_buffer_size(bytes);
            }
            let plan = scanner
                .create_plan()
                .await
                .map_err(|e| lance_error(&spec, e))?;
            // Run Lance's plan under the caller's task context so its memory
            // use is accounted in the caller's pool.
            let plan: Arc<dyn ExecutionPlan> = if plan.output_partitioning().partition_count() == 1
            {
                plan
            } else {
                Arc::new(CoalescePartitionsExec::new(plan))
            };
            let _ = opened_plan.set(Arc::clone(&plan));
            let stream = plan.execute(0, context)?;
            Ok::<_, DataFusionError>(stream)
        };

        let table = self.spec.table.clone();
        let reference = self.spec.dataset.clone();
        let output_schema = Arc::clone(&schema);
        let stream = futures::stream::once(open)
            .try_flatten()
            .map(move |batch| -> Result<Option<RecordBatch>> {
                let batch = batch.map_err(|e| classify_scan_error(&table, &reference, e))?;
                let batch = conform_batch(&table, batch, &output_schema)?;
                let Some(filter) = residual.get() else {
                    (&batch).record_output(&baseline);
                    return Ok(Some(batch));
                };
                let (batch, removed) = filter
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .apply(batch)?;
                runtime_filtered.add(removed);
                // A batch the runtime filters emptied is not passed on.
                if removed > 0 && batch.num_rows() == 0 {
                    return Ok(None);
                }
                (&batch).record_output(&baseline);
                Ok(Some(batch))
            })
            .try_filter_map(|batch| futures::future::ready(Ok(batch)));
        let lance = LanceMetrics::new(&self.metrics, partition);
        let on_end = Box::new(move || {
            if let Some(plan) = lance_plan.get() {
                lance.copy(plan);
            }
        });
        let stream: SendableRecordBatchStream =
            Box::pin(RecordBatchStreamAdapter::new(Arc::clone(&schema), stream));
        Ok(timeline.execute(partition, Some(stream), Some(on_end), schema))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    /// Takes the runtime filters operators above push down (see
    /// [`super::runtime_filter`]); other filters were pushed into the scan
    /// when it was planned.
    fn handle_child_pushdown_result(
        &self,
        phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        config: &ConfigOptions,
    ) -> Result<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        if !matches!(phase, FilterPushdownPhase::Post) || !runtime_filter::enabled(config) {
            return Ok(FilterPushdownPropagation::all_unsupported(
                child_pushdown_result,
            ));
        }
        let mut accepted: Vec<Arc<dyn PhysicalExpr>> = Vec::new();
        let filters = child_pushdown_result
            .parent_filters
            .into_iter()
            .map(|pushed| {
                if !runtime_filter::accepts(&pushed.filter, &self.spec.schema) {
                    return PushedDown::No;
                }
                let known = self
                    .runtime_filters
                    .iter()
                    .chain(&accepted)
                    .any(|filter| Arc::ptr_eq(filter, &pushed.filter));
                if !known {
                    accepted.push(pushed.filter);
                }
                PushedDown::Yes
            })
            .collect();
        let propagation = FilterPushdownPropagation::with_parent_pushdown_result(filters);
        if accepted.is_empty() {
            return Ok(propagation);
        }
        let mut scan = LanceScanExec {
            spec: Arc::clone(&self.spec),
            opener: Arc::clone(&self.opener),
            work: self.work.clone(),
            runtime_filters: self.runtime_filters.clone(),
            runtime_filter_carry: self.runtime_filter_carry.clone(),
            properties: Arc::clone(&self.properties),
            metrics: ExecutionPlanMetricsSet::new(),
            timeline: OnceLock::new(),
        };
        scan.runtime_filters.extend(accepted);
        Ok(propagation.with_updated_node(Arc::new(scan) as Arc<dyn ExecutionPlan>))
    }

    fn partition_statistics(&self, partition: Option<usize>) -> Result<Arc<Statistics>> {
        let Some(work) = self.work.as_deref() else {
            return Ok(Arc::new(Statistics::new_unknown(&self.spec.schema)));
        };
        match partition {
            None => Ok(Arc::new(self.statistics_for(Some(work)))),
            Some(index) => {
                let Some(ids) = self.spec.partitions.get(index) else {
                    return internal_err!(
                        "LanceScanExec for {}: partition {index} out of range",
                        self.spec.table
                    );
                };
                Ok(Arc::new(self.statistics_for(Some(&work.subset(ids)))))
            }
        }
    }
}

/// Look up the assigned fragments in the bound version, failing on any id that
/// the version does not contain.
fn select_fragments(spec: &LanceScanSpec, dataset: &Dataset, ids: &[u64]) -> Result<Vec<Fragment>> {
    let manifest_fragments = dataset.manifest().fragments.as_ref();
    ids.iter()
        .map(|id| {
            manifest_fragments
                .iter()
                .find(|fragment| fragment.id == *id)
                .cloned()
                .ok_or_else(|| {
                    SourceError::MissingFragment {
                        table: spec.table.clone(),
                        uri: spec.dataset.uri.clone(),
                        version: spec.dataset.version,
                        fragment: *id,
                    }
                    .into_datafusion()
                })
        })
        .collect()
}

fn lance_error(spec: &LanceScanSpec, error: lance::Error) -> DataFusionError {
    classify_scan_error(
        &spec.table,
        &spec.dataset,
        DataFusionError::External(Box::new(error)),
    )
}

/// Preserve native admission errors across worker transport and report missing
/// objects read during a scan as an unavailable source version.
fn classify_scan_error(
    table: &str,
    reference: &VersionRef,
    error: DataFusionError,
) -> DataFusionError {
    if let Some(error) = find_error::<QueryError>(&error) {
        return wire_error(error.clone());
    }
    if SourceError::find(&error).is_some() {
        return error;
    }
    if find_error::<lance::Error>(&error).is_some_and(|e| e.is_not_found()) {
        return SourceError::VersionUnavailable {
            table: table.to_string(),
            uri: reference.uri.clone(),
            version: reference.version,
            reason: error.to_string(),
        }
        .into_datafusion();
    }
    error
}

/// Rebuild a Lance batch with the bound output schema, failing on any type
/// difference. Field metadata may differ; names, order and types may not.
fn conform_batch(table: &str, batch: RecordBatch, schema: &SchemaRef) -> Result<RecordBatch> {
    if batch.schema_ref() == schema {
        return Ok(batch);
    }
    let mismatch = |detail: String| {
        SourceError::SchemaMismatch {
            table: table.to_string(),
            detail,
        }
        .into_datafusion()
    };
    if batch.num_columns() != schema.fields().len() {
        return Err(mismatch(format!(
            "expected {} columns, got {}",
            schema.fields().len(),
            batch.num_columns()
        )));
    }
    for (column, field) in batch.columns().iter().zip(schema.fields()) {
        if column.data_type() != field.data_type() {
            return Err(mismatch(format!(
                "column {} has type {}, expected {}",
                field.name(),
                column.data_type(),
                field.data_type()
            )));
        }
    }
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    RecordBatch::try_new_with_options(Arc::clone(schema), batch.columns().to_vec(), &options)
        .map_err(|e| mismatch(e.to_string()))
}
