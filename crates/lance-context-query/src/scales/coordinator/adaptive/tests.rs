use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{Partitioning, PhysicalExpr};
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{
    BroadcastExec, NetworkBroadcastExec, NetworkCoalesceExec, NetworkShuffleExec,
};
use lance::io::ObjectStoreRegistry;

use super::*;
use crate::scales::storage::CommittedTask;
use crate::scales::{PartitionObject, ScalesRuntime, StageManifest};

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]))
}

fn empty() -> Arc<dyn ExecutionPlan> {
    Arc::new(EmptyExec::new(schema()))
}

fn shuffle(producers: usize) -> Arc<dyn ExecutionPlan> {
    let keys: Vec<Arc<dyn PhysicalExpr>> = vec![Arc::new(Column::new("k", 0))];
    let repartition = RepartitionExec::try_new(empty(), Partitioning::Hash(keys, 4)).unwrap();
    Arc::new(NetworkShuffleExec::try_new(Arc::new(repartition), producers).unwrap())
}

fn broadcast(producers: usize) -> Arc<dyn ExecutionPlan> {
    let head = Arc::new(BroadcastExec::new(empty(), 2));
    Arc::new(NetworkBroadcastExec::try_new(head, producers).unwrap())
}

fn coalesce(producers: usize) -> Arc<dyn ExecutionPlan> {
    Arc::new(NetworkCoalesceExec::try_new(empty(), producers, 1).unwrap())
}

fn union(inputs: Vec<Arc<dyn ExecutionPlan>>) -> Arc<dyn ExecutionPlan> {
    UnionExec::try_new(inputs).unwrap()
}

fn budget() -> MetadataBudget {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    MetadataBudget::new(&pool).unwrap()
}

#[test]
fn only_stages_reading_shuffled_outputs_can_run_as_fewer_tasks() {
    assert_eq!(ineligible(&shuffle(2)), None);
    assert_eq!(ineligible(&union(vec![shuffle(2), shuffle(3)])), None);
    // A broadcast is read whole by every task, however many run.
    assert_eq!(ineligible(&union(vec![shuffle(2), broadcast(2)])), None);
    assert_eq!(
        ineligible(&broadcast(2)),
        Some(AdaptiveReason::NoShuffleInput)
    );
    // Sources are split by task.
    assert_eq!(ineligible(&empty()), Some(AdaptiveReason::SplitsSources));
    assert_eq!(
        ineligible(&union(vec![shuffle(2), empty()])),
        Some(AdaptiveReason::SplitsSources)
    );
    // A coalesced input is assigned to consumer tasks by their number.
    assert_eq!(
        ineligible(&coalesce(2)),
        Some(AdaptiveReason::TaskDependent)
    );
    assert_eq!(
        ineligible(&union(vec![shuffle(2), coalesce(2)])),
        Some(AdaptiveReason::TaskDependent)
    );
}

fn boundaries(bytes: &[u64], target: u64) -> Vec<usize> {
    let metadata = budget();
    let mut memory = metadata.allocation();
    group(bytes, Some(target), &vec![None; bytes.len()], &mut memory).unwrap()
}

/// Coalescing settings: no skew splits.
fn coalescing(target: u64) -> TaskSettings {
    TaskSettings {
        coalesce_target: Some(target),
        skew: None,
    }
}

#[test]
fn consecutive_planned_tasks_are_grouped_up_to_the_target() {
    assert_eq!(boundaries(&[10, 10, 10, 10], 25), vec![0, 2, 4]);
    assert_eq!(boundaries(&[10, 10, 10, 10], 40), vec![0, 4]);
    assert_eq!(boundaries(&[10, 10, 10, 10], 9), vec![0, 1, 2, 3, 4]);
    // A planned task that alone reads more than the target runs on its own.
    assert_eq!(boundaries(&[1, 100, 1, 1], 10), vec![0, 1, 2, 4]);
    // Empty inputs coalesce into one task, even with no byte allowance.
    assert_eq!(boundaries(&[0, 0, 0], 0), vec![0, 3]);
    // Byte counts that overflow are over any target.
    assert_eq!(boundaries(&[u64::MAX, u64::MAX], u64::MAX), vec![0, 1, 2]);

    // A split task runs on its own; without a target nothing is grouped.
    let skewed = Split {
        split: SkewSplit {
            planned_task: 1,
            input: 3,
            parts: 2,
            input_bytes: 10,
            median_bytes: 1,
            max_part_bytes: 5,
        },
        ranges: vec![0..1, 1..2],
    };
    let split = [None, Some(&skewed), None, None];
    let metadata = budget();
    let mut memory = metadata.allocation();
    assert_eq!(
        group(&[1, 10, 1, 1], Some(40), &split, &mut memory).unwrap(),
        vec![0, 1, 2, 4]
    );
    assert_eq!(
        group(&[0, 0, 0], None, &[None; 3], &mut memory).unwrap(),
        vec![0, 1, 2, 3]
    );
}

/// A committed shuffle of `producers` tasks for a consumer planned as
/// `tasks` tasks of `partitions` partitions: global partition `g` of every
/// producer holds `g + 1` bytes.
fn shuffled(producers: usize, tasks: usize, partitions: usize) -> Arc<dyn ExecutionPlan> {
    let manifest = StageManifest {
        query: "adaptive".into(),
        stage: 3,
        generation: 0,
        tasks: (0..producers)
            .map(|task| CommittedTask {
                task,
                attempt: 0,
                worker: "worker".into(),
                partitions: (0..tasks * partitions)
                    .map(|global| PartitionObject {
                        path: format!("adaptive/s3/t{task}/p{global}"),
                        bytes: global as u64 + 1,
                        rows: 1,
                        batches: 1,
                        index: None,
                    })
                    .collect(),
            })
            .collect(),
    };
    Arc::new(MaterializedReadExec::decoded(
        ExchangeKind::Shuffle,
        "memory://adaptive".into(),
        Arc::new(manifest),
        schema(),
        Partitioning::UnknownPartitioning(partitions),
        Arc::new(ScalesRuntime::new(
            Arc::new(ObjectStoreRegistry::default()),
            None,
        )),
    ))
}

#[test]
fn committed_shuffle_bytes_decide_the_groups() {
    // Planned task t reads global partitions 2t and 2t + 1 of both
    // producers: 2 * ((2t + 1) + (2t + 2)) = 8t + 6 bytes.
    let readers = shuffled(2, 4, 2);
    let metadata = budget();
    let mut memory = metadata.allocation();
    assert_eq!(
        planned_input_bytes(&readers, 4, None, &mut memory).unwrap(),
        vec![6, 14, 22, 30]
    );
    // The same bytes, from the one input stage they come from.
    assert_eq!(
        planned_input_bytes(&readers, 4, Some(3), &mut memory).unwrap(),
        vec![6, 14, 22, 30]
    );
    assert_eq!(
        planned_input_bytes(&readers, 4, Some(2), &mut memory).unwrap(),
        vec![0; 4]
    );

    let (decision, adaptation) = decide(
        5,
        &shuffle(2),
        || Ok(Arc::clone(&readers)),
        4,
        coalescing(40),
        &metadata,
    )
    .unwrap();
    assert_eq!(
        decision,
        AdaptiveDecision {
            stage: 5,
            reason: AdaptiveReason::Coalesced,
            planned_tasks: 4,
            tasks: 3,
            input_bytes: Some(72),
            max_task_input_bytes: Some(30),
            splits: Vec::new(),
        }
    );
    assert_eq!(adaptation.unwrap().groups.boundaries(), &[0, 2, 3, 4]);

    // Every planned task already reads the target: the plan stands.
    let (decision, adaptation) = decide(
        5,
        &shuffle(2),
        || Ok(Arc::clone(&readers)),
        4,
        coalescing(6),
        &metadata,
    )
    .unwrap();
    assert_eq!(decision.reason, AdaptiveReason::InputsAtTarget);
    assert_eq!(decision.tasks, 4);
    assert_eq!(decision.max_task_input_bytes, Some(30));
    assert!(adaptation.is_none());

    // An ineligible stage is decided from its plan alone.
    let (decision, adaptation) = decide(
        5,
        &coalesce(2),
        || panic!("an ineligible stage reads no statistics"),
        4,
        coalescing(40),
        &metadata,
    )
    .unwrap();
    assert_eq!(decision.reason, AdaptiveReason::TaskDependent);
    assert_eq!((decision.tasks, decision.input_bytes), (4, None));
    assert!(adaptation.is_none());
}

#[test]
fn a_damaged_committed_shuffle_fails_the_decision() {
    // The producers wrote fewer partitions than four planned consumer tasks
    // of two partitions read.
    let readers = shuffled(2, 3, 2);
    let error = decide(5, &shuffle(2), || Ok(readers), 4, coalescing(40), &budget()).unwrap_err();
    assert_eq!(error.code, ErrorCode::Internal);
    assert!(error.message.contains("wrote 6 partitions"), "{error:?}");
}

#[test]
fn adaptive_metadata_is_admitted_and_released() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let metadata = MetadataBudget::new(&pool).unwrap();
    let baseline = pool.reserved();
    let readers = shuffled(2, 64, 1);
    let target = coalescing(u64::MAX);
    let (_, adaptation) = decide(5, &shuffle(2), || Ok(readers), 64, target, &metadata).unwrap();
    let adaptation = adaptation.unwrap();
    assert_eq!(adaptation.groups.boundaries(), &[0, 64]);
    // Only the groups stay charged once the per-task bytes are released:
    // two boundaries and the two reference counts of their shared slice,
    // and the two of the empty slice of group starts (no group splits).
    assert_eq!(pool.reserved() - baseline, 6 * std::mem::size_of::<usize>());
    drop(adaptation);
    assert_eq!(pool.reserved(), baseline);

    // A pool without room for the per-task bytes refuses the decision.
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(baseline + 64));
    let metadata = MetadataBudget::new(&pool).unwrap();
    let readers = shuffled(2, 64, 1);
    let error = decide(5, &shuffle(2), || Ok(readers), 64, target, &metadata).unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
}
