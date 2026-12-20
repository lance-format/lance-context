//! Staged (`scales`) execution building blocks: every task of a stage writes
//! its output partitions to intermediate storage under a `MaterializeExec`
//! (which carries the task's plan encoded and decodes it where it runs), and
//! `MaterializedReadExec` leaves read them back with the partition mapping
//! of the network boundary they replace (shuffle, broadcast, coalesce),
//! compared with executing the stage directly. Also per-task specialization
//! and the codec round trip of both nodes.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::common::{exec_err, Result};
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::expressions::col;
use datafusion::physical_expr::{EquivalenceProperties, Partitioning};
use datafusion::physical_plan::common;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    collect, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_distributed::{
    DistributedCodec, DistributedExt, DistributedLeafExec, DistributedTaskContext,
};
use datafusion_proto::physical_plan::PhysicalExtensionCodec;
use lance::io::ObjectStoreRegistry;
use lance_context_query::codec::LanceQueryCodec;
use lance_context_query::error::{ErrorCode, QueryError};
use lance_context_query::scales::{
    specialize_for_task, written_objects, AttemptId, CommittedTask, ExchangeKind, MaterializeExec,
    MaterializedReadExec, ObjectCompression, PartitionObject, ProducerRanges, ScalesRuntime,
    StageManifest, TaskGroups, TaskOutputSpec, TaskVariantsExec,
};
use lance_context_query::source::{DatasetOpenerConfig, LanceDatasetOpener};

const QUERY: &str = "node-0.abc.q7";
/// Partitions of the test leaf, and rows in each.
const LEAF_PARTITIONS: usize = 3;
const ROWS: i64 = 40;

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]))
}

/// A leaf whose rows depend on the task of the stage it runs in, as a
/// distributed scan's do: task `t` partition `p` yields the ids
/// `t × 1000 + p × 100 ..` (`ROWS` of them, in two batches).
#[derive(Debug)]
struct TaskSliceExec {
    properties: Arc<PlanProperties>,
}

impl TaskSliceExec {
    fn plan() -> Arc<dyn ExecutionPlan> {
        Arc::new(Self {
            properties: Arc::new(PlanProperties::new(
                EquivalenceProperties::new(schema()),
                Partitioning::UnknownPartitioning(LEAF_PARTITIONS),
                EmissionType::Incremental,
                Boundedness::Bounded,
            )),
        })
    }
}

impl DisplayAs for TaskSliceExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TaskSliceExec")
    }
}

impl ExecutionPlan for TaskSliceExec {
    fn name(&self) -> &str {
        "TaskSliceExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let task = DistributedTaskContext::from_ctx(&context);
        let start = task.task_index as i64 * 1000 + partition as i64 * 100;
        let batch = RecordBatch::try_new(
            schema(),
            vec![Arc::new(Int64Array::from_iter_values(start..start + ROWS))],
        )?;
        let batches = [batch.slice(0, 15), batch.slice(15, ROWS as usize - 15)];
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema(),
            futures::stream::iter(batches.map(Ok)),
        )))
    }
}

/// Encodes the test leaf.
#[derive(Debug)]
struct TaskSliceCodec;

impl PhysicalExtensionCodec for TaskSliceCodec {
    fn try_decode(
        &self,
        buf: &[u8],
        _inputs: &[Arc<dyn ExecutionPlan>],
        _ctx: &TaskContext,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if buf != b"task-slice" {
            return exec_err!("not a TaskSliceExec");
        }
        Ok(TaskSliceExec::plan())
    }

    fn try_encode(&self, node: Arc<dyn ExecutionPlan>, buf: &mut Vec<u8>) -> Result<()> {
        if node.downcast_ref::<TaskSliceExec>().is_none() {
            return exec_err!("not a TaskSliceExec");
        }
        buf.extend_from_slice(b"task-slice");
        Ok(())
    }
}

fn runtime() -> Arc<ScalesRuntime> {
    Arc::new(ScalesRuntime::new(
        Arc::new(ObjectStoreRegistry::default()),
        None,
    ))
}

fn opener() -> Arc<LanceDatasetOpener> {
    Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default()))
}

/// A node's session: the engine's codec with intermediate storage, and the
/// test leaf's.
fn config(runtime: &Arc<ScalesRuntime>) -> SessionConfig {
    SessionConfig::new()
        .with_distributed_user_codec(
            LanceQueryCodec::new(opener()).with_scales(Arc::clone(runtime)),
        )
        .with_distributed_user_codec(TaskSliceCodec)
}

/// A context that runs plans as task `task` of `tasks` of their stage.
fn task_context(runtime: &Arc<ScalesRuntime>, task: usize, tasks: usize) -> Arc<TaskContext> {
    let config = config(runtime).with_extension(Arc::new(DistributedTaskContext {
        task_index: task,
        task_count: tasks,
    }));
    SessionContext::new_with_config(config).task_ctx()
}

fn ids(batches: &[RecordBatch]) -> Vec<i64> {
    let mut ids: Vec<i64> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .to_vec()
        })
        .collect();
    ids.sort_unstable();
    ids
}

/// Builds a stage's plan. Every task runs a plan of its own, as each decodes
/// its copy: stateful nodes such as `RepartitionExec` run once.
type StagePlan = fn() -> Arc<dyn ExecutionPlan>;

/// Run every task of a stage under a `MaterializeExec` and commit what they
/// wrote.
async fn materialize(
    runtime: &Arc<ScalesRuntime>,
    uri: &str,
    stage: usize,
    tasks: usize,
    plan: StagePlan,
) -> StageManifest {
    let codec = DistributedCodec::new_combined_with_user(&config(runtime));
    let mut committed = Vec::new();
    for task in 0..tasks {
        let spec = TaskOutputSpec {
            retention: std::time::Duration::from_secs(7200),
            output_budget: None,
            storage_uri: uri.to_string(),
            attempt: AttemptId {
                query: QUERY.into(),
                stage,
                task,
                attempt: 0,
            },
            task_count: tasks,
            compression: ObjectCompression::Lz4,
            samples: None,
        };
        let head = Arc::new(
            MaterializeExec::try_new(
                specialize_for_task(plan(), task, tasks).unwrap(),
                &codec,
                spec,
                Arc::clone(runtime),
            )
            .unwrap()
            .with_metrics_capture(true),
        );
        // The head runs its plan as its own task, whatever the context says:
        // it is sent as the only task of a stage of its own.
        let written = collect(head, task_context(runtime, 0, 1)).await.unwrap();
        let partitions = written_objects(&written).unwrap();
        assert_eq!(
            partitions.len(),
            plan().properties().partitioning.partition_count()
        );
        committed.push(CommittedTask {
            task,
            attempt: 0,
            worker: "node-0".into(),
            partitions,
        });
    }
    let manifest = StageManifest {
        query: QUERY.into(),
        stage,
        generation: 0,
        tasks: committed,
    };
    let storage = runtime
        .query_storage(uri, std::time::Duration::from_secs(7200))
        .await
        .unwrap();
    assert!(storage.commit_manifest(&manifest).await.unwrap());
    manifest
}

/// What every (consumer task, partition) of a reader reads.
async fn read(
    runtime: &Arc<ScalesRuntime>,
    reader: &Arc<dyn ExecutionPlan>,
    tasks: usize,
) -> BTreeMap<(usize, usize), Vec<i64>> {
    let mut read = BTreeMap::new();
    let committed = reader.downcast_ref::<MaterializedReadExec>().unwrap();
    let mut expected_rows = 0;
    for task in 0..tasks {
        let context = task_context(runtime, task, tasks);
        for partition in 0..reader.properties().partitioning.partition_count() {
            let statistics = committed
                .committed_input_statistics(task, tasks, partition)
                .unwrap();
            let stream = reader.execute(partition, Arc::clone(&context)).unwrap();
            let rows = ids(&common::collect(stream).await.unwrap());
            assert_eq!(statistics.rows, rows.len() as u64);
            expected_rows += rows.len();
            assert_eq!(
                reader
                    .metrics()
                    .unwrap()
                    .sum_by_name("committed_input_rows")
                    .unwrap()
                    .as_usize(),
                expected_rows
            );
            read.insert((task, partition), rows);
        }
    }
    read
}

/// What every task of a stage produces in each partition, run directly.
async fn produced(
    runtime: &Arc<ScalesRuntime>,
    plan: StagePlan,
    tasks: usize,
) -> Vec<Vec<Vec<i64>>> {
    let mut produced = Vec::new();
    for task in 0..tasks {
        let plan = plan();
        let context = task_context(runtime, task, tasks);
        let mut partitions = Vec::new();
        for partition in 0..plan.properties().partitioning.partition_count() {
            let stream = plan.execute(partition, Arc::clone(&context)).unwrap();
            partitions.push(ids(&common::collect(stream).await.unwrap()));
        }
        produced.push(partitions);
    }
    produced
}

fn reader(
    kind: ExchangeKind,
    uri: &str,
    input: StageManifest,
    partitioning: Partitioning,
    runtime: &Arc<ScalesRuntime>,
) -> Arc<dyn ExecutionPlan> {
    Arc::new(MaterializedReadExec::decoded(
        kind,
        uri.to_string(),
        Arc::new(input),
        schema(),
        partitioning,
        Arc::clone(runtime),
    ))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shuffled_stage_outputs_reach_their_consumer_partitions() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let runtime = runtime();
    // 3 producer tasks hash partition for 2 consumer tasks of 2 partitions,
    // as DataFusion Distributed's shuffle stages do.
    let (producers, consumers, partitions) = (3, 2, 2);
    let key = || vec![col("id", &schema()).unwrap()];
    let plan: StagePlan = || {
        Arc::new(
            RepartitionExec::try_new(
                TaskSliceExec::plan(),
                Partitioning::Hash(vec![col("id", &schema()).unwrap()], 4),
            )
            .unwrap(),
        )
    };
    let manifest = materialize(&runtime, uri, 1, producers, plan).await;
    assert_eq!(
        manifest.rows(),
        (producers * LEAF_PARTITIONS) as u64 * ROWS as u64
    );
    let shuffle = reader(
        ExchangeKind::Shuffle,
        uri,
        manifest,
        Partitioning::Hash(key(), partitions),
        &runtime,
    );
    let read = read(&runtime, &shuffle, consumers).await;

    // Consumer partition i of task c holds partition c × 2 + i of every
    // producer task.
    let produced = produced(&runtime, plan, producers).await;
    for ((task, partition), ids) in &read {
        let mut expected: Vec<i64> = produced
            .iter()
            .flat_map(|outputs| outputs[task * partitions + partition].clone())
            .collect();
        expected.sort_unstable();
        assert_eq!(ids, &expected, "task {task} partition {partition}");
    }
    let mut all: Vec<i64> = read.into_values().flatten().collect();
    all.sort_unstable();
    let mut expected: Vec<i64> = produced.into_iter().flatten().flatten().collect();
    expected.sort_unstable();
    assert_eq!(all, expected);

    // Committed objects that disappeared ask for their producer again.
    let storage = runtime
        .query_storage(uri, std::time::Duration::from_secs(7200))
        .await
        .unwrap();
    storage
        .remove_attempt(&AttemptId {
            query: QUERY.into(),
            stage: 1,
            task: 1,
            attempt: 0,
        })
        .await
        .unwrap();
    let stream = shuffle
        .execute(0, task_context(&runtime, 0, consumers))
        .unwrap();
    let error = common::collect(stream).await.unwrap_err();
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::IntermediateMissing,
        "{error}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn broadcast_stage_outputs_reach_every_consumer_task() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let runtime = runtime();
    let plan: StagePlan = TaskSliceExec::plan;
    let manifest = materialize(&runtime, uri, 2, 2, plan).await;
    let broadcast = reader(
        ExchangeKind::Broadcast,
        uri,
        manifest,
        Partitioning::UnknownPartitioning(LEAF_PARTITIONS),
        &runtime,
    );
    let mut expected: Vec<i64> = produced(&runtime, plan, 2)
        .await
        .into_iter()
        .flatten()
        .flatten()
        .collect();
    expected.sort_unstable();
    let read = read(&runtime, &broadcast, 3).await;
    for task in 0..3 {
        let mut all: Vec<i64> = read
            .range((task, 0)..(task + 1, 0))
            .flat_map(|(_, ids)| ids.clone())
            .collect();
        all.sort_unstable();
        assert_eq!(all, expected, "consumer task {task}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn coalesced_stage_outputs_reach_one_consumer_task_each() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let runtime = runtime();
    let plan: StagePlan = TaskSliceExec::plan;
    // 5 producer tasks into 2 consumer tasks: groups of 3 and 2 tasks, and
    // partitions for the larger group.
    let manifest = materialize(&runtime, uri, 3, 5, plan).await;
    let coalesce = reader(
        ExchangeKind::Coalesce,
        uri,
        manifest,
        Partitioning::UnknownPartitioning(3 * LEAF_PARTITIONS),
        &runtime,
    );
    let produced = produced(&runtime, plan, 5).await;
    let read = read(&runtime, &coalesce, 2).await;
    for (task, group) in [(0, 0..3), (1, 3..5)] {
        for partition in 0..3 * LEAF_PARTITIONS {
            let producer = group.start + partition / LEAF_PARTITIONS;
            let expected = if producer < group.end {
                produced[producer][partition % LEAF_PARTITIONS].clone()
            } else {
                Vec::new()
            };
            assert_eq!(
                read[&(task, partition)],
                expected,
                "task {task} partition {partition}"
            );
        }
    }
}

#[tokio::test]
async fn tasks_run_their_own_scan_assignment() {
    let fixed = |start: i64| -> Arc<dyn ExecutionPlan> {
        let batch = RecordBatch::try_new(
            schema(),
            vec![Arc::new(Int64Array::from_iter_values(start..start + 3))],
        )
        .unwrap();
        MemorySourceConfig::try_new_exec(&[vec![batch]], schema(), None).unwrap()
    };
    let variants = vec![fixed(0), fixed(10), fixed(20)];
    let leaf: Arc<dyn ExecutionPlan> =
        Arc::new(DistributedLeafExec::try_new(fixed(-1), variants.clone()).unwrap());
    let predicate = datafusion::physical_expr::expressions::lit(true);
    let plan: Arc<dyn ExecutionPlan> = Arc::new(FilterExec::try_new(predicate, leaf).unwrap());
    for (task, variant) in variants.iter().enumerate() {
        let specialized = specialize_for_task(Arc::clone(&plan), task, 3).unwrap();
        assert!(
            Arc::ptr_eq(specialized.children()[0], variant),
            "task {task}"
        );
    }
    assert!(specialize_for_task(Arc::clone(&plan), 3, 3).is_err());

    // A leaf whose task count is not its stage's (under a union that
    // isolates its children) keeps its variants and chooses one when it
    // runs, from the task context the union gives it.
    let specialized = specialize_for_task(Arc::clone(&plan), 0, 2).unwrap();
    let chooser = specialized.children()[0]
        .downcast_ref::<TaskVariantsExec>()
        .unwrap();
    assert_eq!(chooser.variants().len(), 3);
    let runtime = runtime();
    for (task, start) in [(0, 0), (1, 10), (2, 20)] {
        let batches = collect(Arc::clone(&specialized), task_context(&runtime, task, 3))
            .await
            .unwrap();
        assert_eq!(
            ids(&batches),
            vec![start, start + 1, start + 2],
            "task {task}"
        );
    }
    // In a child of one task, the original plan runs.
    let batches = collect(Arc::clone(&specialized), task_context(&runtime, 0, 1))
        .await
        .unwrap();
    assert_eq!(ids(&batches), vec![-1, 0, 1]);
    // It travels to workers with its variants.
    let codec = LanceQueryCodec::new(opener()).with_scales(Arc::clone(&runtime));
    let node = Arc::clone(specialized.children()[0]);
    let mut buf = Vec::new();
    codec.try_encode(Arc::clone(&node), &mut buf).unwrap();
    let inputs: Vec<Arc<dyn ExecutionPlan>> = node.children().into_iter().cloned().collect();
    let context = SessionContext::new().task_ctx();
    let decoded = codec.try_decode(&buf, &inputs, &context).unwrap();
    let decoded = decoded.downcast_ref::<TaskVariantsExec>().unwrap();
    assert!(Arc::ptr_eq(decoded.original(), chooser.original()));
    assert_eq!(decoded.variants().len(), 3);
    assert!(codec.try_decode(&buf, &inputs[..3], &context).is_err());
}

#[tokio::test]
async fn committed_input_statistics_survive_codec_and_still_require_objects() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let runtime = runtime();
    let manifest = materialize(&runtime, uri, 17, 2, TaskSliceExec::plan).await;
    let original = reader(
        ExchangeKind::Coalesce,
        uri,
        manifest,
        Partitioning::UnknownPartitioning(LEAF_PARTITIONS),
        &runtime,
    );
    let before = original
        .downcast_ref::<MaterializedReadExec>()
        .unwrap()
        .committed_input_statistics(1, 2, 2)
        .unwrap();
    assert_eq!((before.stage, before.generation), (17, 0));
    assert_eq!(before.partition_objects, 1);
    assert_eq!(before.rows, ROWS as u64);
    assert!(before.encoded_data_bytes > 0);

    let codec = LanceQueryCodec::new(opener()).with_scales(Arc::clone(&runtime));
    let context = task_context(&runtime, 1, 2);
    let mut encoded = Vec::new();
    codec.try_encode(original, &mut encoded).unwrap();
    let decoded = codec.try_decode(&encoded, &[], &context).unwrap();
    let committed = decoded.downcast_ref::<MaterializedReadExec>().unwrap();
    assert_eq!(
        committed.committed_input_statistics(1, 2, 2).unwrap(),
        before
    );
    let results = read(&runtime, &decoded, 2).await;
    let expected = produced(&runtime, TaskSliceExec::plan, 2).await;
    for ((task, partition), rows) in results {
        assert_eq!(rows, expected[task][partition]);
    }

    let storage = runtime
        .query_storage(uri, std::time::Duration::from_secs(7200))
        .await
        .unwrap();
    storage
        .remove_attempt(&AttemptId {
            query: QUERY.into(),
            stage: 17,
            task: 1,
            attempt: 0,
        })
        .await
        .unwrap();
    // Statistics describe the committed generation. They neither prove file
    // availability nor let a required read silently skip a lost object.
    assert_eq!(
        committed.committed_input_statistics(1, 2, 2).unwrap(),
        before
    );
    let stream = decoded.execute(2, context).unwrap();
    let error = common::collect(stream).await.unwrap_err();
    assert_eq!(QueryError::from(error).code, ErrorCode::IntermediateMissing);
}

#[tokio::test]
async fn codec_round_trips_the_staged_nodes() {
    let runtime = runtime();
    let codec = LanceQueryCodec::new(opener()).with_scales(Arc::clone(&runtime));
    let context = SessionContext::new().task_ctx();

    let manifest = StageManifest {
        query: QUERY.into(),
        stage: 4,
        generation: 0,
        tasks: vec![CommittedTask {
            task: 0,
            attempt: 2,
            worker: "node-1".into(),
            partitions: Vec::new(),
        }],
    };
    let key = vec![col("id", &schema()).unwrap()];
    let original = MaterializedReadExec::decoded(
        ExchangeKind::Shuffle,
        "s3://bucket/scales".into(),
        Arc::new(manifest),
        schema(),
        Partitioning::Hash(key, 6),
        Arc::clone(&runtime),
    );
    let mut buf = Vec::new();
    codec.try_encode(Arc::new(original), &mut buf).unwrap();
    let decoded = codec.try_decode(&buf, &[], &context).unwrap();
    let decoded = decoded.downcast_ref::<MaterializedReadExec>().unwrap();
    assert_eq!(decoded.kind(), ExchangeKind::Shuffle);
    assert_eq!(decoded.storage_uri(), "s3://bucket/scales");
    assert_eq!(decoded.input().tasks[0].attempt, 2);
    assert_eq!(decoded.schema(), schema());
    assert_eq!(
        format!("{:?}", decoded.properties().partitioning),
        format!(
            "{:?}",
            Partitioning::Hash(vec![col("id", &schema()).unwrap()], 6)
        )
    );
    assert_eq!(decoded.task_groups(), None);
    assert_eq!(decoded.planned_input_tasks(), None);

    // Adaptive task groups and a coalesced producer's planned task count
    // travel with the reader.
    let groups = TaskGroups::new(vec![0, 2, 5]).unwrap();
    let adapted = MaterializedReadExec::decoded(
        ExchangeKind::Shuffle,
        "s3://bucket/scales".into(),
        Arc::new(StageManifest {
            query: QUERY.into(),
            stage: 4,
            generation: 0,
            tasks: Vec::new(),
        }),
        schema(),
        Partitioning::UnknownPartitioning(3),
        Arc::clone(&runtime),
    )
    .with_task_groups(Some(groups.clone()))
    .with_planned_input_tasks(Some(7));
    let mut buf = Vec::new();
    codec.try_encode(Arc::new(adapted), &mut buf).unwrap();
    let decoded = codec.try_decode(&buf, &[], &context).unwrap();
    let decoded = decoded.downcast_ref::<MaterializedReadExec>().unwrap();
    assert_eq!(decoded.task_groups(), Some(&groups));
    assert_eq!(decoded.planned_input_tasks(), Some(7));
    assert_eq!(decoded.producer_ranges(), None);

    // So do the parts of a split group and the producer ranges they read.
    let groups = TaskGroups::with_parts(vec![0, 2, 3, 5], &[1, 3, 1]).unwrap();
    let ranges = ProducerRanges::new(
        &groups,
        vec![None, Some(0..2), Some(2..3), Some(3..4), None],
    )
    .unwrap();
    let split = MaterializedReadExec::decoded(
        ExchangeKind::Shuffle,
        "s3://bucket/scales".into(),
        Arc::new(StageManifest {
            query: QUERY.into(),
            stage: 4,
            generation: 0,
            tasks: Vec::new(),
        }),
        schema(),
        Partitioning::UnknownPartitioning(3),
        Arc::clone(&runtime),
    )
    .with_task_groups(Some(groups.clone()))
    .with_producer_ranges(Some(ranges.clone()));
    let mut buf = Vec::new();
    codec.try_encode(Arc::new(split), &mut buf).unwrap();
    let decoded = codec.try_decode(&buf, &[], &context).unwrap();
    let decoded = decoded.downcast_ref::<MaterializedReadExec>().unwrap();
    assert_eq!(decoded.task_groups(), Some(&groups));
    assert_eq!(decoded.task_groups().unwrap().tasks(), 5);
    assert_eq!(decoded.producer_ranges(), Some(&ranges));
    assert_eq!(decoded.planned_input_tasks(), None);

    let spec = TaskOutputSpec {
        retention: std::time::Duration::from_secs(7200),
        output_budget: Some(lance_context_query::scales::StorageBudgetRef {
            owner: url::Url::parse("http://127.0.0.1:1234").unwrap(),
            query: QUERY.into(),
            token: uuid::Uuid::new_v4(),
        }),
        storage_uri: "s3://bucket/scales".into(),
        attempt: AttemptId {
            query: QUERY.into(),
            stage: 4,
            task: 3,
            attempt: 1,
        },
        task_count: 8,
        compression: ObjectCompression::Zstd,
        samples: Some(lance_context_query::history::TaskSampling {
            interval_ms: 250,
            max_bytes: 4096,
            max_nodes: 64,
        }),
    };
    let plan: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(schema()));
    let head = MaterializeExec::try_new(
        plan,
        &DistributedCodec::new_combined_with_user(&config(&runtime)),
        spec.clone(),
        Arc::clone(&runtime),
    )
    .unwrap()
    .with_metrics_capture(true);
    let plan_bytes = head.plan_bytes().clone();
    // The task's plan is not a child: it is not touched by the plans
    // around it.
    assert!(head.children().is_empty());
    let mut buf = Vec::new();
    codec.try_encode(Arc::new(head), &mut buf).unwrap();
    let decoded = codec.try_decode(&buf, &[], &context).unwrap();
    let decoded = decoded.downcast_ref::<MaterializeExec>().unwrap();
    assert_eq!(decoded.spec(), &spec);
    assert_eq!(decoded.plan_bytes(), &plan_bytes);
    assert!(decoded.captures_metrics());
    // The owner lifetime is mandatory, including for low-level codec users.
    let mut missing = serde_json::to_value(&spec).unwrap();
    missing.as_object_mut().unwrap().remove("retention");
    assert!(serde_json::from_value::<TaskOutputSpec>(missing).is_err());
    let task_plan = decoded.decode_plan(&context).unwrap();
    assert!(task_plan.downcast_ref::<EmptyExec>().is_some());

    // A node without intermediate storage cannot run staged plans.
    let error = LanceQueryCodec::new(opener())
        .try_decode(&buf, &[], &context)
        .unwrap_err();
    assert!(
        error.to_string().contains("staged (scales) execution"),
        "{error}"
    );
}

fn encoded_manifest_reader(runtime: &Arc<ScalesRuntime>, codec: &LanceQueryCodec) -> Vec<u8> {
    let input = StageManifest {
        query: QUERY.into(),
        stage: 4,
        generation: 1,
        tasks: vec![CommittedTask {
            task: 0,
            attempt: 2,
            worker: "node-1".into(),
            partitions: vec![PartitionObject {
                path: "manifest-lifetime/".repeat(512),
                bytes: 10,
                rows: 1,
                batches: 1,
                index: None,
            }],
        }],
    };
    let original = MaterializedReadExec::decoded(
        ExchangeKind::Shuffle,
        "memory://manifest-lifetime".into(),
        Arc::new(input),
        schema(),
        Partitioning::UnknownPartitioning(1),
        Arc::clone(runtime),
    );
    let mut encoded = Vec::new();
    codec.try_encode(Arc::new(original), &mut encoded).unwrap();
    encoded
}

#[test]
fn decoded_manifest_refuses_insufficient_query_memory() {
    let runtime = runtime();
    let codec = LanceQueryCodec::new(opener()).with_scales(Arc::clone(&runtime));
    let encoded = encoded_manifest_reader(&runtime, &codec);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1));
    let environment = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::clone(&pool))
        .build_arc()
        .unwrap();
    let context = SessionContext::new_with_config_rt(config(&runtime), environment).task_ctx();

    let error = codec
        .try_decode(&encoded, &[], &context)
        .expect_err("decoded manifest metadata must enter the worker query budget");
    assert_eq!(QueryError::from(error).code, ErrorCode::ResourcesExhausted);
    assert_eq!(
        pool.reserved(),
        0,
        "refusal must release all decode charges"
    );
}

#[test]
fn decoded_manifest_charge_survives_plan_drop_until_readers_are_dropped() {
    let runtime = runtime();
    let codec = LanceQueryCodec::new(opener()).with_scales(Arc::clone(&runtime));
    let encoded = encoded_manifest_reader(&runtime, &codec);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
    let environment = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::clone(&pool))
        .build_arc()
        .unwrap();
    let context = SessionContext::new_with_config_rt(config(&runtime), environment).task_ctx();
    let plan = codec.try_decode(&encoded, &[], &context).unwrap();
    let retained = pool.reserved();
    assert!(
        retained >= 8192,
        "the decoded path must retain its memory charge"
    );

    let first = plan.execute(0, Arc::clone(&context)).unwrap();
    let second = plan.execute(0, Arc::clone(&context)).unwrap();
    assert_eq!(
        pool.reserved(),
        retained,
        "readers share one metadata owner"
    );
    drop(plan);
    drop(first);
    assert_eq!(
        pool.reserved(),
        retained,
        "the remaining reader owns the charge"
    );
    drop(second);
    assert_eq!(pool.reserved(), 0);
}
