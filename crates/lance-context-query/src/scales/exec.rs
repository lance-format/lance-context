//! Plan nodes of staged (`scales`) execution.
//!
//! A staged task runs its stage's plan under a [`MaterializeExec`]: the head
//! executes every output partition of the stage as one task of the stage,
//! writes each partition to intermediate storage and returns what it wrote.
//! A stage reads the committed outputs of the stages below it through
//! [`MaterializedReadExec`] leaves, which take the place of DataFusion
//! Distributed's network boundaries and map consumer partitions to producer
//! outputs exactly as those boundaries do, so a staged plan has the same
//! stages, tasks and partitions as the streaming plan it came from.

use std::collections::HashMap;
use std::fmt;
use std::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use datafusion::arrow::array::{Array, BooleanArray, StringArray, UInt64Array};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{internal_err, Result};
use datafusion::error::DataFusionError;
use datafusion::execution::memory_pool::{MemoryPool, UnboundedMemoryPool};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::{EquivalenceProperties, Partitioning};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
};
use datafusion_distributed::{
    DistributedCodec, DistributedLeafExec, DistributedTaskContext, NetworkBoundaryExt,
};
use datafusion_proto::physical_plan::{AsExecutionPlan, PhysicalExtensionCodec};
use datafusion_proto::protobuf::PhysicalPlanNode;
use futures::{StreamExt, TryStreamExt};
use lance::io::ObjectStoreRegistry;
use prost::Message;
use serde::{Deserialize, Serialize};
use url::Url;

use super::faults::FaultInjector;
use super::indexed::{ShuffleConfig, MAX_OUTPUT_PARTITIONS};
use super::io::{IoCounters, Phase};
use super::measurements::{self, TaskMeasurements};
use super::metadata::{Allocation, MetadataBudget};
use super::quota::{OutputCharge, StorageBudgetRef, StorageBudgets};
use super::storage::{
    output_bytes, AttemptId, ObjectCompression, PartitionObject, ScalesStorage, StageManifest,
};
use crate::error::{wire_error, ErrorCode, QueryError};
use crate::history::{TaskSampler, TaskSampling, MAX_REPORTED_SAMPLE_BYTES};
use crate::source::within_task;

mod input_statistics;
mod object_selection;
mod task_groups;
mod worker_report;

pub use input_statistics::CommittedInputStatistics;
use object_selection::{Adaptation, SelectedObject, SelectedObjects};
pub use task_groups::{ProducerRanges, TaskGroups};
use worker_report::written_batch;

/// What a node needs to run staged plans: its own storage options for the
/// intermediate storage, and the stores it has opened. Plans name the
/// storage by URI only.
pub struct ScalesRuntime {
    registry: Arc<ObjectStoreRegistry>,
    storage_options: Option<HashMap<String, String>>,
    /// The only intermediate storage this node opens, when set.
    allowed_uri: Option<String>,
    /// Faults to inject (tests and fault drills only).
    faults: Option<Arc<dyn FaultInjector>>,
    stores: tokio::sync::Mutex<HashMap<String, ScalesStorage>>,
    shuffle: ShuffleConfig,
    /// Removals of ended queries' intermediate objects still to finish.
    removals: Arc<AtomicUsize>,
    budgets: Arc<StorageBudgets>,
}

/// A pending removal of intermediate objects, counted until dropped.
pub(crate) struct PendingRemoval(Arc<AtomicUsize>);

impl Drop for PendingRemoval {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl fmt::Debug for ScalesRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScalesRuntime")
            .field("allowed_uri", &self.allowed_uri)
            .field("has_storage_options", &self.storage_options.is_some())
            .field("faults", &self.faults)
            .finish_non_exhaustive()
    }
}

impl ScalesRuntime {
    pub fn new(
        registry: Arc<ObjectStoreRegistry>,
        storage_options: Option<HashMap<String, String>>,
    ) -> Self {
        Self {
            registry,
            storage_options,
            allowed_uri: None,
            faults: None,
            stores: tokio::sync::Mutex::new(HashMap::new()),
            shuffle: ShuffleConfig::default(),
            removals: Arc::default(),
            budgets: Arc::default(),
        }
    }

    /// How many removals of ended queries' intermediate objects are still to
    /// finish (a node that drains waits for them).
    pub fn pending_removals(&self) -> usize {
        self.removals.load(Ordering::SeqCst)
    }

    pub(crate) fn output_budgets(&self) -> Arc<StorageBudgets> {
        Arc::clone(&self.budgets)
    }

    /// Count a removal until the returned guard is dropped.
    pub(crate) fn removal(&self) -> PendingRemoval {
        self.removals.fetch_add(1, Ordering::SeqCst);
        PendingRemoval(Arc::clone(&self.removals))
    }

    /// Inject `faults` into the staged plans this node runs and coordinates.
    pub fn with_faults(mut self, faults: Option<Arc<dyn FaultInjector>>) -> Self {
        self.faults = faults;
        self
    }

    pub fn faults(&self) -> Option<&Arc<dyn FaultInjector>> {
        self.faults.as_ref()
    }

    /// Node-owned shuffle output and fetch limits.
    pub fn with_shuffle_config(mut self, config: ShuffleConfig) -> Self {
        self.shuffle = config;
        self
    }

    /// Open no intermediate storage but the one at `uri`, so plans other
    /// members send cannot make this node read or write anywhere else.
    pub fn restricted_to(mut self, uri: impl Into<String>) -> Self {
        self.allowed_uri = Some(uri.into());
        self
    }

    /// The intermediate storage at `uri`, opened once per node.
    pub async fn storage(&self, uri: &str) -> Result<ScalesStorage, QueryError> {
        if let Some(allowed) = &self.allowed_uri {
            if allowed != uri {
                return Err(QueryError::new(
                    ErrorCode::Internal,
                    format!(
                        "a staged plan names intermediate storage {uri}, but this node's is \
                         {allowed}; every pool member must configure the same intermediate \
                         storage"
                    ),
                ));
            }
        }
        let mut stores = self.stores.lock().await;
        if let Some(storage) = stores.get(uri) {
            return Ok(storage.clone());
        }
        let storage = ScalesStorage::open(
            Arc::clone(&self.registry),
            uri,
            self.storage_options.as_ref(),
        )
        .await?
        .with_shuffle_config(self.shuffle.clone())?;
        stores.insert(uri.to_string(), storage.clone());
        Ok(storage)
    }

    /// A query's view of the cached store, with its owner's lifetime contract.
    pub async fn query_storage(
        &self,
        uri: &str,
        retention: Duration,
    ) -> Result<ScalesStorage, QueryError> {
        self.storage(uri).await?.with_retention(retention)
    }
}

/// How a consumer stage reads a producer stage's outputs: the network
/// boundaries of DataFusion Distributed, with their partition mappings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExchangeKind {
    /// Hash partitioned: each producer task wrote `partitions × consumer
    /// tasks` partitions, and partition `i` of consumer task `c` is
    /// partition `c × partitions + i` of every producer task.
    Shuffle,
    /// Every consumer task reads every producer task's output: partition
    /// `i` of consumer task `c` is partition `(c × partitions + i) mod n` of
    /// every producer task that wrote `n` partitions.
    Broadcast,
    /// The producer tasks are divided among the consumer tasks in contiguous
    /// groups, and each consumer partition is one partition of one producer
    /// task of its group.
    Coalesce,
}

/// The contiguous group of producer tasks a coalescing consumer task reads,
/// as DataFusion Distributed's `NetworkCoalesceExec` assigns them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TaskGroup {
    start: usize,
    len: usize,
}

fn task_group(input_tasks: usize, task: usize, tasks: usize) -> TaskGroup {
    if tasks == 0 {
        return TaskGroup { start: 0, len: 0 };
    }
    let base = input_tasks / tasks;
    let extra = input_tasks % tasks;
    TaskGroup {
        start: task * base + task.min(extra),
        len: base + usize::from(task < extra),
    }
}

/// The producer tasks (of `input_tasks`) whose outputs consumer task `task`
/// (of `tasks`) reads.
pub fn producer_tasks_read(
    kind: ExchangeKind,
    input_tasks: usize,
    task: usize,
    tasks: usize,
) -> std::ops::Range<usize> {
    match kind {
        ExchangeKind::Shuffle | ExchangeKind::Broadcast => 0..input_tasks,
        ExchangeKind::Coalesce => {
            let group = task_group(input_tasks, task, tasks);
            group.start..group.start + group.len
        }
    }
}

/// The committed objects that partition `partition` (of `partitions`) of
/// consumer task `task` (of `tasks`) reads from `input`.
pub fn objects_for(
    kind: ExchangeKind,
    input: &StageManifest,
    partitions: usize,
    task: usize,
    tasks: usize,
    partition: usize,
) -> Result<Vec<PartitionObject>, QueryError> {
    Ok(
        object_selection::borrowed(kind, input, partitions, task, tasks, partition)?
            .cloned()
            .collect(),
    )
}

/// Reads the committed outputs of a producer stage, in place of the network
/// boundary that fed the consumer stage in the streaming plan. Reads that
/// fail for a passing reason are tried again ([`OBJECT_READ_ATTEMPTS`]).
pub struct MaterializedReadExec {
    kind: ExchangeKind,
    storage_uri: String,
    input: super::ManifestInput,
    properties: Arc<PlanProperties>,
    runtime: Arc<ScalesRuntime>,
    /// The planned consumer tasks each executing task covers, when adaptive
    /// execution runs the consumer stage as fewer tasks than planned.
    task_groups: Option<TaskGroups>,
    /// The producer stage's planned task count, when adaptive execution ran
    /// it as fewer tasks (a coalescing read lays partitions out by it).
    planned_input_tasks: Option<usize>,
    /// The producers each executing task reads, when split task groups of
    /// the consumer split this input.
    producer_ranges: Option<ProducerRanges>,
    metrics: ExecutionPlanMetricsSet,
}

impl fmt::Debug for MaterializedReadExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MaterializedReadExec")
            .field("kind", &self.kind)
            .field("stage", &self.input.stage)
            .field("input_tasks", &self.input.tasks.len())
            .field("task_groups", &self.task_groups)
            .field("planned_input_tasks", &self.planned_input_tasks)
            .field("producer_ranges", &self.producer_ranges)
            .finish_non_exhaustive()
    }
}

impl MaterializedReadExec {
    /// `properties` are those of the boundary this node replaces.
    pub fn new(
        kind: ExchangeKind,
        storage_uri: String,
        input: Arc<StageManifest>,
        properties: Arc<PlanProperties>,
        runtime: Arc<ScalesRuntime>,
    ) -> Self {
        Self::with_input(kind, storage_uri, input.into(), properties, runtime)
    }

    pub(in crate::scales) fn with_input(
        kind: ExchangeKind,
        storage_uri: String,
        input: super::ManifestInput,
        properties: Arc<PlanProperties>,
        runtime: Arc<ScalesRuntime>,
    ) -> Self {
        Self {
            kind,
            storage_uri,
            input,
            properties,
            runtime,
            task_groups: None,
            planned_input_tasks: None,
            producer_ranges: None,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// This reader for a consumer that runs as `groups.tasks()` tasks, each
    /// covering consecutive planned tasks. Only shuffle reads change.
    pub fn with_task_groups(mut self, groups: Option<TaskGroups>) -> Self {
        self.task_groups = groups;
        self
    }

    pub fn task_groups(&self) -> Option<&TaskGroups> {
        self.task_groups.as_ref()
    }

    /// This reader of a producer stage planned as `planned` tasks that ran
    /// as fewer. Only coalescing reads change: they keep the planned
    /// partition layout and leave the partitions of absent tasks empty.
    pub fn with_planned_input_tasks(mut self, planned: Option<usize>) -> Self {
        self.planned_input_tasks = planned;
        self
    }

    pub fn planned_input_tasks(&self) -> Option<usize> {
        self.planned_input_tasks
    }

    /// This shuffle reader for a consumer whose split task groups split this
    /// input: each part of a split group reads a range of its producers.
    pub fn with_producer_ranges(mut self, ranges: Option<ProducerRanges>) -> Self {
        self.producer_ranges = ranges;
        self
    }

    pub fn producer_ranges(&self) -> Option<&ProducerRanges> {
        self.producer_ranges.as_ref()
    }

    fn adaptation(&self) -> Adaptation<'_> {
        Adaptation {
            groups: self.task_groups.as_ref(),
            planned_producers: self.planned_input_tasks,
            producers: self.producer_ranges.as_ref(),
        }
    }

    /// The committed encoded bytes each producer wrote for one consumer
    /// partition, as this reader selects them, indexed by producer.
    pub fn committed_producer_bytes(
        &self,
        task: usize,
        tasks: usize,
        partition: usize,
    ) -> Result<Vec<u64>, QueryError> {
        let selected = SelectedObjects::adapted(
            self.kind,
            self.input.clone(),
            self.properties.partitioning.partition_count(),
            task,
            tasks,
            partition,
            self.adaptation(),
        )?;
        let mut bytes = vec![0u64; self.input.tasks.len()];
        for (producer, written) in selected.producer_bytes() {
            bytes[producer] = bytes[producer].saturating_add(written);
        }
        Ok(bytes)
    }

    /// A node decoded on another member: the boundary's schema and
    /// partitioning, without orderings (as DataFusion Distributed decodes
    /// its boundaries).
    pub fn decoded(
        kind: ExchangeKind,
        storage_uri: String,
        input: Arc<StageManifest>,
        schema: SchemaRef,
        partitioning: Partitioning,
        runtime: Arc<ScalesRuntime>,
    ) -> Self {
        Self::decoded_input(
            kind,
            storage_uri,
            input.into(),
            schema,
            partitioning,
            runtime,
        )
    }

    pub(crate) fn decoded_input(
        kind: ExchangeKind,
        storage_uri: String,
        input: super::ManifestInput,
        schema: SchemaRef,
        partitioning: Partitioning,
        runtime: Arc<ScalesRuntime>,
    ) -> Self {
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema),
            partitioning,
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self::with_input(kind, storage_uri, input, properties, runtime)
    }

    pub fn kind(&self) -> ExchangeKind {
        self.kind
    }

    pub fn storage_uri(&self) -> &str {
        &self.storage_uri
    }

    pub fn input(&self) -> &StageManifest {
        &self.input
    }

    /// Counts declared by this committed generation for one consumer partition.
    ///
    /// The task identity is explicit because it is supplied by the execution
    /// context, not stored in this plan. The same selection as `execute` is
    /// used without reading or cloning any partition objects. Encoded data
    /// bytes exclude shared indexes and do not estimate decoded memory.
    pub fn committed_input_statistics(
        &self,
        task: usize,
        tasks: usize,
        partition: usize,
    ) -> Result<CommittedInputStatistics, QueryError> {
        SelectedObjects::adapted(
            self.kind,
            self.input.clone(),
            self.properties.partitioning.partition_count(),
            task,
            tasks,
            partition,
            self.adaptation(),
        )?
        .statistics()
    }
}

impl DisplayAs for MaterializedReadExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[Stage {}] => MaterializedReadExec: kind={:?}, output_partitions={}, input_tasks={}, \
             rows={}, bytes={}",
            self.input.stage,
            self.kind,
            self.properties.partitioning.partition_count(),
            self.input.tasks.len(),
            self.input.rows(),
            self.input.bytes()
        )?;
        if let Some(groups) = &self.task_groups {
            write!(
                f,
                ", adaptive_tasks={} of {} planned",
                groups.tasks(),
                groups.planned()
            )?;
        }
        if let Some(planned) = self.planned_input_tasks {
            write!(f, ", planned_input_tasks={planned}")?;
        }
        if let Some(ranges) = &self.producer_ranges {
            let split = ranges
                .ranges()
                .iter()
                .filter(|range| range.is_some())
                .count();
            write!(f, ", split_reads={split}")?;
        }
        Ok(())
    }
}

impl ExecutionPlan for MaterializedReadExec {
    fn name(&self) -> &str {
        "MaterializedReadExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return internal_err!("MaterializedReadExec has no children");
        }
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let task = DistributedTaskContext::from_ctx(&context);
        let objects = SelectedObjects::adapted(
            self.kind,
            self.input.clone(),
            self.properties.partitioning.partition_count(),
            task.task_index,
            task.task_count,
            partition,
            self.adaptation(),
        )
        .map_err(wire_error)?;
        let statistics = objects.statistics().map_err(wire_error)?;
        MetricBuilder::new(&self.metrics)
            .counter("objects_read", partition)
            .add(statistics.partition_objects);
        // These describe the committed selection before I/O, not successfully
        // consumed rows/bytes. Omit an unrepresentable metric rather than wrap.
        for (name, value) in [
            ("bytes_read", statistics.encoded_data_bytes),
            ("committed_input_rows", statistics.rows),
        ] {
            if let Ok(value) = usize::try_from(value) {
                MetricBuilder::new(&self.metrics)
                    .counter(name, partition)
                    .add(value);
            }
        }
        let runtime = Arc::clone(&self.runtime);
        let uri = self.storage_uri.clone();
        let schema = self.schema();
        let memory = Arc::clone(context.memory_pool());
        let io = context.session_config().get_extension::<IoCounters>();
        let stream = futures::stream::once(async move {
            let mut storage = runtime.storage(&uri).await.map_err(wire_error)?;
            if let Some(io) = io {
                storage = storage.with_io(io);
            }
            let faults = runtime.faults().cloned();
            let reads = futures::stream::iter(objects)
                .map(move |object| {
                    read_object(
                        storage.clone(),
                        object,
                        Arc::clone(&schema),
                        faults.clone(),
                        Arc::clone(&memory),
                    )
                })
                .flatten();
            Ok::<_, DataFusionError>(reads)
        })
        .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

/// Reads of one committed object that fail for a reason another read may
/// avoid (`intermediate_unavailable`) are tried this many times in all.
pub const OBJECT_READ_ATTEMPTS: u32 = 3;

/// Read a committed object. A read that fails for a reason another read may
/// avoid starts again, skipping the batches already returned: objects are
/// immutable and decode to the same batches every time, so a consumer is
/// not disturbed by a storage hiccup even after it saw some of the rows.
/// Lost or damaged objects (`intermediate_missing`) fail at once; their
/// producer must run again.
fn read_object(
    storage: ScalesStorage,
    object: SelectedObject,
    schema: SchemaRef,
    faults: Option<Arc<dyn FaultInjector>>,
    memory: Arc<dyn MemoryPool>,
) -> futures::stream::BoxStream<'static, Result<RecordBatch>> {
    struct Read {
        storage: ScalesStorage,
        object: SelectedObject,
        schema: SchemaRef,
        faults: Option<Arc<dyn FaultInjector>>,
        memory: Arc<dyn MemoryPool>,
        batches: Option<futures::stream::BoxStream<'static, Result<RecordBatch>>>,
        returned: u64,
        skip: u64,
        failures: u32,
        ended: bool,
    }
    let read = Read {
        storage,
        object,
        schema,
        faults,
        memory,
        batches: None,
        returned: 0,
        skip: 0,
        failures: 0,
        ended: false,
    };
    futures::stream::unfold(read, |mut read| async move {
        if read.ended {
            return None;
        }
        loop {
            let batches = match &mut read.batches {
                Some(batches) => batches,
                None => {
                    let fault = read
                        .faults
                        .as_ref()
                        .and_then(|faults| faults.before_read(&read.object));
                    let batches = match fault {
                        Some(error) => futures::stream::once(async move {
                            Err::<RecordBatch, _>(wire_error(error))
                        })
                        .boxed(),
                        None => read
                            .storage
                            .read_partition_again(
                                &read.object,
                                Arc::clone(&read.schema),
                                Arc::clone(&read.memory),
                                read.returned,
                            )
                            .boxed(),
                    };
                    read.skip = read.returned;
                    read.batches.insert(batches)
                }
            };
            match batches.next().await {
                Some(Ok(_)) if read.skip > 0 => read.skip -= 1,
                Some(Ok(batch)) => {
                    read.returned += 1;
                    return Some((Ok(batch), read));
                }
                None => return None,
                Some(Err(error)) => {
                    let code = QueryError::from_datafusion(&error).code;
                    read.failures += 1;
                    if code != ErrorCode::IntermediateUnavailable
                        || read.failures >= OBJECT_READ_ATTEMPTS
                    {
                        read.ended = true;
                        return Some((Err(error), read));
                    }
                    tracing::warn!(
                        object = %read.object.path,
                        failures = read.failures,
                        error = %error,
                        "reading an intermediate object failed; reading it again"
                    );
                    if let Some(io) = read.storage.io() {
                        io.read_restarted();
                    }
                    read.batches = None;
                    tokio::time::sleep(std::time::Duration::from_millis(
                        50u64 << read.failures.min(5),
                    ))
                    .await;
                }
            }
        }
    })
    .boxed()
}

/// Where and as what a staged task writes its output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskOutputSpec {
    pub storage_uri: String,
    /// Owner's lifetime bound, independent of the worker's local settings.
    /// Must exceed the entire query deadline; never default a missing value.
    pub retention: Duration,
    pub attempt: AttemptId,
    /// Tasks of the stage; the task's index is `attempt.task`.
    pub task_count: usize,
    pub compression: ObjectCompression,
    /// QueryService tasks charge their owner's aggregate budget before writes.
    /// None is for independently used low-level materialization plans only.
    #[serde(default)]
    pub output_budget: Option<StorageBudgetRef>,
    /// Set for a query that asked for operator samples: the attempt samples
    /// its plan and reports the samples on its report's first row
    /// ([`crate::history::TaskSampler`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<TaskSampling>,
}

/// The schema of what [`MaterializeExec`] returns: one row per output
/// partition it wrote.
pub fn written_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("partition", DataType::UInt64, false),
        Field::new("path", DataType::Utf8, false),
        Field::new("bytes", DataType::UInt64, false),
        Field::new("rows", DataType::UInt64, false),
        Field::new("batches", DataType::UInt64, false),
        Field::new("index", DataType::Utf8, true),
        Field::new("compute_nanos", DataType::UInt64, true),
        Field::new("spill_bytes", DataType::UInt64, true),
        Field::new("metrics_truncated", DataType::Boolean, false),
        Field::new("series", DataType::Utf8, true),
    ]))
}

/// The objects a [`MaterializeExec`] reported writing, by partition. Every
/// partition from 0 must be reported exactly once.
pub fn written_objects(batches: &[RecordBatch]) -> Result<Vec<PartitionObject>, QueryError> {
    Ok(written_output(batches)?.partitions)
}

pub(super) struct WrittenOutput {
    pub partitions: Vec<PartitionObject>,
    pub measurements: TaskMeasurements,
    /// The attempt's operator samples, when it reported them. They are
    /// diagnostics: samples that cannot be read are dropped as malformed,
    /// not the report.
    pub series: Option<String>,
    pub series_malformed: bool,
}

/// Measurements describe the entire attempt and must agree across all rows,
/// including reports that Flight divided into several batches.
pub(super) fn written_output(batches: &[RecordBatch]) -> Result<WrittenOutput, QueryError> {
    // The existing low-level helper keeps its caller-owned allocation contract.
    // QueryService supplies its stage budget through written_output_with_memory.
    let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
    let budget = MetadataBudget::new(&pool)?;
    written_output_with_memory(batches, &mut budget.allocation())
}

pub(super) fn written_output_with_memory(
    batches: &[RecordBatch],
    memory: &mut Allocation,
) -> Result<WrittenOutput, QueryError> {
    let malformed = |detail: &str| {
        QueryError::new(
            ErrorCode::Internal,
            format!("a staged task reported its output malformed: {detail}"),
        )
    };
    let count = batches
        .iter()
        .try_fold(0usize, |total, batch| total.checked_add(batch.num_rows()))
        .filter(|count| *count <= MAX_OUTPUT_PARTITIONS)
        .ok_or_else(|| malformed("excessive partition count"))?;
    let mut objects: Vec<(u64, PartitionObject)> = memory.vector(count)?;
    let mut measurements = None;
    let mut series: Option<String> = None;
    let mut series_malformed = false;
    for batch in batches {
        if batch.schema() != written_schema()
            || batch
                .columns()
                .iter()
                .take(5)
                .any(|column| column.null_count() != 0)
            || batch.column(8).null_count() != 0
            || objects.len().saturating_add(batch.num_rows()) > MAX_OUTPUT_PARTITIONS
        {
            return Err(malformed(
                "unexpected schema, null fields or excessive partition count",
            ));
        }
        let column = |index: usize| batch.column(index).as_ref();
        let (Some(partition), Some(path), Some(bytes), Some(rows), Some(count), Some(index)) = (
            column(0).as_any().downcast_ref::<UInt64Array>(),
            column(1).as_any().downcast_ref::<StringArray>(),
            column(2).as_any().downcast_ref::<UInt64Array>(),
            column(3).as_any().downcast_ref::<UInt64Array>(),
            column(4).as_any().downcast_ref::<UInt64Array>(),
            column(5).as_any().downcast_ref::<StringArray>(),
        ) else {
            return Err(malformed("unexpected column types"));
        };
        let (Some(compute), Some(spill), Some(truncated), Some(samples)) = (
            column(6).as_any().downcast_ref::<UInt64Array>(),
            column(7).as_any().downcast_ref::<UInt64Array>(),
            column(8).as_any().downcast_ref::<BooleanArray>(),
            column(9).as_any().downcast_ref::<StringArray>(),
        ) else {
            return Err(malformed("unexpected measurement types"));
        };
        for row in 0..batch.num_rows() {
            // One row at most carries the samples, within their bound. They
            // are copied outside the metadata budget: they go to the query's
            // history, whose own budget bounds what it keeps.
            if samples.is_valid(row) {
                let text = samples.value(row);
                if series.is_some() || series_malformed || text.len() > MAX_REPORTED_SAMPLE_BYTES {
                    series = None;
                    series_malformed = true;
                } else {
                    series = Some(text.to_owned());
                }
            }
            let current = TaskMeasurements {
                compute_nanos: (!compute.is_null(row)).then(|| compute.value(row)),
                spill_bytes: (!spill.is_null(row)).then(|| spill.value(row)),
                truncated: truncated.value(row),
            };
            if (current.truncated
                && (current.compute_nanos.is_some() || current.spill_bytes.is_some()))
                || measurements.is_some_and(|previous| previous != current)
            {
                return Err(malformed("inconsistent attempt measurements"));
            }
            measurements = Some(current);
            objects.push((
                partition.value(row),
                PartitionObject {
                    path: memory.string(path.value(row))?,
                    bytes: bytes.value(row),
                    rows: rows.value(row),
                    batches: count.value(row),
                    index: if index.is_null(row) {
                        None
                    } else {
                        Some(memory.partition_index(index.value(row))?)
                    },
                },
            ));
        }
    }
    // Equal partition IDs are rejected below, so stability adds no semantics.
    // The in-place sort does not allocate another metadata buffer.
    objects.sort_unstable_by_key(|(partition, _)| *partition);
    for (index, (partition, _)) in objects.iter().enumerate() {
        if *partition != index as u64 {
            return Err(malformed("partitions missing or repeated"));
        }
    }
    if let Some((_, first)) = objects.first() {
        let mut total_bytes = 0u64;
        let mut total_rows = 0u64;
        let mut total_batches = 0u64;
        for (partition, object) in &objects {
            total_bytes = total_bytes
                .checked_add(object.bytes)
                .ok_or_else(|| malformed("output byte count overflow"))?;
            total_rows = total_rows
                .checked_add(object.rows)
                .ok_or_else(|| malformed("output row count overflow"))?;
            total_batches = total_batches
                .checked_add(object.batches)
                .ok_or_else(|| malformed("output batch count overflow"))?;
            match (&first.index, &object.index) {
                (Some(common), Some(index))
                    if object.path == first.path
                        && index.partition as u64 == *partition
                        && index.partitions == objects.len()
                        && index.path == common.path
                        && index.bytes == common.bytes
                        && index.data_bytes == common.data_bytes
                        && index.sha256 == common.sha256 => {}
                (None, None) => {}
                _ => return Err(malformed("inconsistent shared partition index")),
            }
        }
        if let Some(index) = &first.index {
            let expected_index_bytes = total_batches
                .checked_mul(super::indexed::ENTRY_BYTES as u64)
                .and_then(|bytes| bytes.checked_add(super::indexed::HEADER_BYTES as u64));
            if expected_index_bytes != Some(index.bytes)
                || total_bytes != index.data_bytes
                || total_rows < total_batches
                || total_bytes.checked_add(index.bytes).is_none()
                || objects.iter().any(|(_, object)| {
                    (object.batches == 0) != (object.rows == 0 && object.bytes == 0)
                        || object.rows < object.batches
                        || (object.batches > 0 && object.bytes < 8)
                })
            {
                return Err(malformed(
                    "shared partition index disagrees with output totals",
                ));
            }
        }
    }
    let temporary_bytes = objects.capacity() * size_of::<(u64, PartitionObject)>();
    let mut partitions = memory.vector(objects.len())?;
    for (_, object) in objects {
        partitions.push(object);
    }
    memory.shrink(temporary_bytes);
    Ok(WrittenOutput {
        partitions,
        measurements: measurements.unwrap_or_default(),
        series,
        series_malformed,
    })
}

/// The head of a staged task: runs the task's plan as task `attempt.task`
/// of `task_count` of its stage, writes every output partition of the plan
/// to intermediate storage and returns what it wrote, one row per partition
/// ([`written_schema`]).
///
/// The task's plan travels encoded (with DataFusion Distributed's codec and
/// the node's own), not as a child. DataFusion Distributed specializes the
/// plans it sends for the task it runs them as, and this node is sent as the
/// only task of a stage of its own, while the plan inside must run as its
/// task of its real stage: the scan assignment and union branches of that
/// task. The plan is decoded where it runs, with that node's codecs.
pub struct MaterializeExec {
    plan: Bytes,
    spec: TaskOutputSpec,
    /// The member the task is routed to (not sent with the task).
    worker: Option<Url>,
    capture_metrics: bool,
    runtime: Arc<ScalesRuntime>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl fmt::Debug for MaterializeExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MaterializeExec")
            .field("spec", &self.spec)
            .field("plan_bytes", &self.plan.len())
            .field("worker", &self.worker)
            .finish_non_exhaustive()
    }
}

impl MaterializeExec {
    /// A head for `plan`, the task's plan, already specialized for its task
    /// (see [`specialize_for_task`]); `codec` encodes it, refusing a plan
    /// the encoding would change ([`crate::codec::encode_plan`]).
    pub fn try_new(
        plan: Arc<dyn ExecutionPlan>,
        codec: &dyn PhysicalExtensionCodec,
        spec: TaskOutputSpec,
        runtime: Arc<ScalesRuntime>,
    ) -> Result<Self> {
        let plan = crate::codec::encode_plan(plan, codec)?.encode_to_vec();
        Ok(Self::encoded(Bytes::from(plan), spec, runtime))
    }

    /// A head for a task plan that is already encoded.
    pub fn encoded(plan: Bytes, spec: TaskOutputSpec, runtime: Arc<ScalesRuntime>) -> Self {
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(written_schema()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Self {
            plan,
            spec,
            worker: None,
            capture_metrics: false,
            runtime,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// Route the task to `worker`.
    pub fn with_worker(mut self, worker: Url) -> Self {
        self.worker = Some(worker);
        self
    }

    /// Capture optional numeric observations for the owner's bounded history.
    pub fn with_metrics_capture(mut self, enabled: bool) -> Self {
        self.capture_metrics = enabled;
        self
    }

    pub fn captures_metrics(&self) -> bool {
        self.capture_metrics
    }

    pub fn spec(&self) -> &TaskOutputSpec {
        &self.spec
    }

    pub fn worker(&self) -> Option<&Url> {
        self.worker.as_ref()
    }

    /// The task's plan, encoded.
    pub fn plan_bytes(&self) -> &Bytes {
        &self.plan
    }

    /// The task's plan as the task runs it: decoded with the codecs of
    /// `context`'s session, with the runtime filters its joins and top-k
    /// sorts push to its scans when the session's scans take them
    /// ([`RuntimeFilterOptions`](crate::source::RuntimeFilterOptions)).
    pub fn decode_plan(&self, context: &TaskContext) -> Result<Arc<dyn ExecutionPlan>> {
        let codec = DistributedCodec::new_combined_with_user(context.session_config());
        let plan =
            PhysicalPlanNode::try_decode(&self.plan)?.try_into_physical_plan(context, &codec)?;
        within_task(plan, context.session_config().options())
    }
}

impl DisplayAs for MaterializeExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MaterializeExec: stage={}, task={}/{}, attempt={}, plan_bytes={}",
            self.spec.attempt.stage,
            self.spec.attempt.task,
            self.spec.task_count,
            self.spec.attempt.attempt,
            self.plan.len()
        )?;
        if let Some(worker) = &self.worker {
            write!(f, ", worker={worker}")?;
        }
        Ok(())
    }
}

impl ExecutionPlan for MaterializeExec {
    fn name(&self) -> &str {
        "MaterializeExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return internal_err!("MaterializeExec has no children");
        }
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!("MaterializeExec has one partition, not {partition}");
        }
        let input = self.decode_plan(&context)?;
        // The attempt's requests, its readers' included, count in one scope.
        let io = IoCounters::new(Phase::Task);
        // Nodes of the stage (scan assignments, readers, union isolation)
        // see the task's place in its stage.
        let task_context = Arc::new(with_extension(
            &with_task(
                &context,
                DistributedTaskContext {
                    task_index: self.spec.attempt.task,
                    task_count: self.spec.task_count,
                },
            ),
            Arc::clone(&io),
        ));
        let spec = self.spec.clone();
        let capture_metrics = self.capture_metrics;
        let runtime = Arc::clone(&self.runtime);
        let written_rows = MetricBuilder::new(&self.metrics).output_rows(0);
        let written_bytes = MetricBuilder::new(&self.metrics).counter("bytes_written", 0);
        let attempt_io = Arc::clone(&io);
        let stream = futures::stream::once(async move {
            let budget = spec
                .output_budget
                .as_ref()
                .map(|reference| {
                    if reference.query != spec.attempt.query {
                        return Err(wire_error(QueryError::new(
                            ErrorCode::Internal,
                            "a staged output budget belongs to a different query",
                        )));
                    }
                    OutputCharge::new(runtime.output_budgets(), reference.clone(), &task_context)
                })
                .transpose()?;
            let faults = runtime.faults().cloned();
            if let Some(delay) = faults
                .as_ref()
                .and_then(|faults| faults.task_delay(&spec.attempt))
            {
                tokio::time::sleep(delay).await;
            }
            if let Some(error) = faults
                .as_ref()
                .and_then(|faults| faults.before_task(&spec.attempt))
            {
                return Err(wire_error(error));
            }
            let storage = runtime
                .query_storage(&spec.storage_uri, spec.retention)
                .await
                .map_err(wire_error)?
                .with_io(attempt_io);
            let schema = input.schema();
            let partitions = input.output_partitioning().partition_count();
            if partitions == 0 || partitions > MAX_OUTPUT_PARTITIONS {
                return Err(wire_error(QueryError::new(
                    ErrorCode::ResourcesExhausted,
                    "scales output partition count exceeds its bound",
                )));
            }
            // Poll every output, as a repartitioning head needs all outputs
            // consumed. One shared encoder/uploader drains their ready batches.
            let mut streams = Vec::with_capacity(partitions);
            for partition in 0..partitions {
                let mut stream = input.execute(partition, Arc::clone(&task_context))?;
                if let Some(faults) = &faults {
                    stream = failing_while_writing(stream, Arc::clone(faults), &spec, partition);
                }
                streams.push(stream);
            }
            let sampler = spec
                .samples
                .as_ref()
                .map(|sampling| TaskSampler::start(sampling, &input, &task_context));
            let objects = storage
                .write_indexed_with_budget(
                    &spec.attempt,
                    schema,
                    streams,
                    spec.compression,
                    Arc::clone(task_context.memory_pool()),
                    budget,
                )
                .await?;
            for object in objects.iter() {
                written_rows.add(object.rows as usize);
            }
            written_bytes.add(output_bytes(&objects) as usize);
            if let Some(error) = faults
                .as_ref()
                .and_then(|faults| faults.after_write(&spec.attempt))
            {
                return Err(wire_error(error));
            }
            let measurements = if capture_metrics {
                measurements::completed(&input, task_context.memory_pool())
            } else {
                TaskMeasurements::default()
            };
            let samples = sampler.and_then(TaskSampler::finish);
            let pool = task_context.memory_pool();
            match written_batch(&objects, measurements, samples.as_deref(), pool) {
                // Samples are diagnostics: a report that cannot carry them
                // goes without.
                Err(_) if samples.is_some() => written_batch(&objects, measurements, None, pool),
                written => written,
            }
        })
        .inspect(move |written| io.finished(written.is_ok()));
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            written_schema(),
            stream,
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

/// A stage's plan as task `task` of `task_count` runs it, in a form that
/// can be sent to a worker: each distributed leaf (which DataFusion
/// Distributed does not serialize) replaced by the variant (scan
/// assignment) of that task. A leaf under a union that isolates its
/// children runs as a task of its child's own task count, which only the
/// union knows when the task runs; such a leaf (its variant count differs
/// from the stage's task count) keeps every variant in a
/// [`TaskVariantsExec`], which chooses as the leaf itself would. The rest
/// of the plan follows the task context [`MaterializeExec`] sets.
pub fn specialize_for_task(
    plan: Arc<dyn ExecutionPlan>,
    task: usize,
    task_count: usize,
) -> Result<Arc<dyn ExecutionPlan>> {
    if task >= task_count {
        return internal_err!("task {task} of a stage of {task_count} tasks");
    }
    plan.transform_down(|node| {
        if node.is_network_boundary() {
            // The stages below are other stages, with tasks of their own.
            return Ok(Transformed::new(node, false, TreeNodeRecursion::Jump));
        }
        let Some(leaf) = node.downcast_ref::<DistributedLeafExec>() else {
            return Ok(Transformed::no(node));
        };
        let variants = leaf.variants();
        let specialized = if variants.len() == task_count {
            Arc::clone(&variants[task])
        } else {
            Arc::new(TaskVariantsExec::try_new(
                Arc::clone(leaf.original()),
                variants.to_vec(),
            )?) as Arc<dyn ExecutionPlan>
        };
        Ok(Transformed::new(specialized, true, TreeNodeRecursion::Jump))
    })
    .map(|transformed| transformed.data)
}

/// A distributed leaf with its per-task variants, choosing the variant of
/// the task it runs as when it executes, exactly as DataFusion
/// Distributed's leaf does: the original plan in a stage (or isolated union
/// child) of one task, otherwise the variant of the task's index. Unlike
/// that leaf, it can be sent to workers.
#[derive(Debug)]
pub struct TaskVariantsExec {
    /// The original plan, then the variants in task order.
    plans: Vec<Arc<dyn ExecutionPlan>>,
}

impl TaskVariantsExec {
    pub fn try_new(
        original: Arc<dyn ExecutionPlan>,
        variants: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Self> {
        if variants.is_empty() {
            return internal_err!("a distributed leaf has no task variants");
        }
        let mut plans = Vec::with_capacity(variants.len() + 1);
        plans.push(original);
        plans.extend(variants);
        Ok(Self { plans })
    }

    pub fn original(&self) -> &Arc<dyn ExecutionPlan> {
        &self.plans[0]
    }

    pub fn variants(&self) -> &[Arc<dyn ExecutionPlan>] {
        &self.plans[1..]
    }
}

impl DisplayAs for TaskVariantsExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TaskVariantsExec: variants={}", self.variants().len())
    }
}

impl ExecutionPlan for TaskVariantsExec {
    fn name(&self) -> &str {
        "TaskVariantsExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.original().properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.plans.iter().collect()
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.len() != self.plans.len() {
            return internal_err!(
                "TaskVariantsExec has {} children, got {}",
                self.plans.len(),
                children.len()
            );
        }
        let original = children.remove(0);
        Ok(Arc::new(Self::try_new(original, children)?))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let task = DistributedTaskContext::from_ctx(&context);
        if task.task_count == 1 {
            return self.original().execute(partition, context);
        }
        let Some(plan) = self.variants().get(task.task_index) else {
            return internal_err!(
                "task {} of {} has no variant among {}",
                task.task_index,
                task.task_count,
                self.variants().len()
            );
        };
        plan.execute(partition, context)
    }
}

/// `stream`, failing where `faults` say while output `partition` of the
/// attempt in `spec` is written.
fn failing_while_writing(
    stream: SendableRecordBatchStream,
    faults: Arc<dyn FaultInjector>,
    spec: &TaskOutputSpec,
    partition: usize,
) -> SendableRecordBatchStream {
    let schema = stream.schema();
    let attempt = spec.attempt.clone();
    let mut batches = 0u64;
    let failing = stream.map(move |batch| {
        let batch = batch?;
        batches += 1;
        match faults.while_writing(&attempt, partition, batches) {
            Some(error) => Err(wire_error(error)),
            None => Ok(batch),
        }
    });
    Box::pin(RecordBatchStreamAdapter::new(schema, failing))
}

/// A copy of `context` that tells the plan which task of its stage it runs.
fn with_task(context: &TaskContext, task: DistributedTaskContext) -> TaskContext {
    with_extension(context, Arc::new(task))
}

/// A copy of `context` whose session carries `extension`.
pub(super) fn with_extension<T: Send + Sync + 'static>(
    context: &TaskContext,
    extension: Arc<T>,
) -> TaskContext {
    TaskContext::new(
        context.task_id(),
        context.session_id(),
        context.session_config().clone().with_extension(extension),
        context.scalar_functions().clone(),
        context.higher_order_functions().clone(),
        context.aggregate_functions().clone(),
        context.window_functions().clone(),
        context.runtime_env(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scales::indexed::PartitionIndex;
    use crate::scales::storage::CommittedTask;

    fn written_batch(
        objects: &[PartitionObject],
        measurements: TaskMeasurements,
    ) -> Result<RecordBatch> {
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        worker_report::written_batch(objects, measurements, None, &pool)
    }

    fn manifest(tasks: usize, partitions: usize) -> StageManifest {
        StageManifest {
            query: "q".into(),
            stage: 3,
            generation: 0,
            tasks: (0..tasks)
                .map(|task| CommittedTask {
                    task,
                    attempt: 0,
                    worker: "w".into(),
                    partitions: (0..partitions)
                        .map(|partition| PartitionObject {
                            path: format!("t{task}/p{partition}"),
                            bytes: 1,
                            rows: 1,
                            batches: 1,
                            index: None,
                        })
                        .collect(),
                })
                .collect(),
        }
    }

    fn paths(objects: Vec<PartitionObject>) -> Vec<String> {
        objects.into_iter().map(|object| object.path).collect()
    }

    #[test]
    fn shuffles_read_one_partition_of_every_producer() {
        // 3 producer tasks wrote 2 partitions × 2 consumer tasks each.
        let input = manifest(3, 4);
        let read = |task, partition| {
            paths(objects_for(ExchangeKind::Shuffle, &input, 2, task, 2, partition).unwrap())
        };
        assert_eq!(read(0, 0), ["t0/p0", "t1/p0", "t2/p0"]);
        assert_eq!(read(0, 1), ["t0/p1", "t1/p1", "t2/p1"]);
        assert_eq!(read(1, 0), ["t0/p2", "t1/p2", "t2/p2"]);
        assert_eq!(read(1, 1), ["t0/p3", "t1/p3", "t2/p3"]);
        // Every producer partition is read exactly once.
        let mut all: Vec<String> = (0..2)
            .flat_map(|t| (0..2).flat_map(move |p| read(t, p)))
            .collect();
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 12);
        assert!(objects_for(ExchangeKind::Shuffle, &input, 3, 1, 2, 2).is_err());
        assert!(objects_for(ExchangeKind::Shuffle, &input, 2, 2, 2, 0).is_err());
    }

    #[test]
    fn broadcasts_give_every_consumer_task_everything() {
        // 2 producer tasks wrote 3 partitions each; 3 consumer partitions.
        let input = manifest(2, 3);
        for task in 0..4 {
            let mut all: Vec<String> = (0..3)
                .flat_map(|partition| {
                    paths(
                        objects_for(ExchangeKind::Broadcast, &input, 3, task, 4, partition)
                            .unwrap(),
                    )
                })
                .collect();
            all.sort();
            assert_eq!(all, ["t0/p0", "t0/p1", "t0/p2", "t1/p0", "t1/p1", "t1/p2"]);
        }
    }

    #[test]
    fn coalesces_divide_producers_into_contiguous_groups() {
        // 5 producer tasks of 2 partitions each into 2 consumer tasks: groups
        // of 3 and 2 tasks; partitions sized for the larger group.
        let input = manifest(5, 2);
        let read = |task, partition| {
            paths(objects_for(ExchangeKind::Coalesce, &input, 6, task, 2, partition).unwrap())
        };
        let first: Vec<_> = (0..6).flat_map(|p| read(0, p)).collect();
        assert_eq!(
            first,
            ["t0/p0", "t0/p1", "t1/p0", "t1/p1", "t2/p0", "t2/p1"]
        );
        let second: Vec<_> = (0..6).flat_map(|p| read(1, p)).collect();
        assert_eq!(second, ["t3/p0", "t3/p1", "t4/p0", "t4/p1"]);
        // One consumer task reads everything.
        let one: Vec<_> = (0..10)
            .flat_map(|p| paths(objects_for(ExchangeKind::Coalesce, &input, 10, 0, 1, p).unwrap()))
            .collect();
        assert_eq!(one.len(), 10);
        assert_eq!(task_group(5, 0, 2), TaskGroup { start: 0, len: 3 });
        assert_eq!(task_group(5, 1, 2), TaskGroup { start: 3, len: 2 });
        assert_eq!(task_group(4, 3, 4), TaskGroup { start: 3, len: 1 });
    }

    #[test]
    fn written_objects_round_trip() {
        let objects = vec![
            PartitionObject {
                path: "a".into(),
                bytes: 10,
                rows: 2,
                batches: 1,
                index: None,
            },
            PartitionObject {
                path: "b".into(),
                bytes: 0,
                rows: 0,
                batches: 0,
                index: None,
            },
        ];
        let batch = written_batch(&objects, TaskMeasurements::default()).unwrap();
        assert_eq!(
            written_objects(std::slice::from_ref(&batch)).unwrap(),
            objects
        );
        // A partition reported twice is rejected.
        assert!(written_objects(&[batch.clone(), batch]).is_err());
    }

    #[test]
    fn attempt_measurements_survive_partition_and_batch_boundaries_once() {
        let objects = manifest(1, 3).tasks.remove(0).partitions;
        for measurements in [
            TaskMeasurements::default(),
            TaskMeasurements {
                compute_nanos: Some(123),
                spill_bytes: Some(0),
                truncated: false,
            },
            TaskMeasurements {
                compute_nanos: None,
                spill_bytes: Some(456),
                truncated: false,
            },
            TaskMeasurements {
                truncated: true,
                ..TaskMeasurements::default()
            },
        ] {
            let batch = written_batch(&objects, measurements).unwrap();
            let split: Vec<_> = (0..batch.num_rows())
                .map(|row| batch.slice(row, 1))
                .collect();
            let reported = written_output(&split).unwrap();
            assert_eq!(reported.partitions, objects);
            assert_eq!(reported.measurements, measurements);
        }
    }

    #[test]
    fn inconsistent_measurements_and_old_report_schemas_are_rejected() {
        let objects = manifest(1, 2).tasks.remove(0).partitions;
        let absent = written_batch(&objects, TaskMeasurements::default()).unwrap();
        let reported = written_batch(
            &objects,
            TaskMeasurements {
                compute_nanos: Some(0),
                ..TaskMeasurements::default()
            },
        )
        .unwrap();
        assert!(written_output(&[absent.slice(0, 1), reported.slice(1, 1)]).is_err());
        assert!(written_output(&[absent.project(&[0, 1, 2, 3, 4, 5]).unwrap()]).is_err());
        // The report before samples, worker/13's, has nine columns.
        let unsampled = absent.project(&[0, 1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        assert!(written_output(&[unsampled]).is_err());
        let partial = written_batch(
            &objects,
            TaskMeasurements {
                compute_nanos: Some(123),
                truncated: true,
                ..TaskMeasurements::default()
            },
        )
        .unwrap();
        assert!(written_output(&[partial]).is_err());
    }

    #[test]
    fn indexed_reports_reject_mixed_outputs_missing_partitions_and_inconsistent_totals() {
        let index = PartitionIndex {
            path: "q/s1/t0/a0/id/partitions.index".into(),
            bytes: 96,
            sha256: [1; 32],
            data_bytes: 10,
            partition: 0,
            partitions: 2,
        };
        let objects = vec![
            PartitionObject {
                path: "q/s1/t0/a0/id/data.arrow".into(),
                bytes: 10,
                rows: 2,
                batches: 1,
                index: Some(index.clone()),
            },
            PartitionObject {
                path: "q/s1/t0/a0/id/data.arrow".into(),
                bytes: 0,
                rows: 0,
                batches: 0,
                index: Some(PartitionIndex {
                    partition: 1,
                    ..index
                }),
            },
        ];
        assert_eq!(
            written_objects(&[written_batch(&objects, TaskMeasurements::default()).unwrap()])
                .unwrap(),
            objects
        );
        for damage in 0..7 {
            let mut damaged = objects.clone();
            match damage {
                0 => {
                    damaged.pop();
                }
                1 => damaged[1].index = None,
                2 => damaged[1].path = "another-attempt/data.arrow".into(),
                3 => damaged[0].bytes -= 1,
                4 => damaged[0].batches += 1,
                5 => damaged[1].rows = 1,
                _ => damaged[1].index.as_mut().unwrap().sha256 = [2; 32],
            }
            assert!(
                written_objects(&[written_batch(&damaged, TaskMeasurements::default()).unwrap()])
                    .is_err(),
                "case {damage}"
            );
        }
        assert!(written_objects(&[RecordBatch::new_empty(Arc::new(Schema::empty()))]).is_err());
    }
}
