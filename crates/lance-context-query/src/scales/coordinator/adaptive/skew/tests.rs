use std::ops::Range;
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::{JoinType, NullEquality};
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::physical_expr::expressions::{Column, Literal};
use datafusion::physical_expr::{Partitioning, PhysicalExpr};
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::scalar::ScalarValue;
use datafusion_distributed::{
    BroadcastExec, NetworkBoundary, NetworkBroadcastExec, NetworkShuffleExec, Stage,
};

use super::super::super::super::metadata::MetadataBudget;
use super::*;
use crate::error::ErrorCode;

fn schema(side: &str) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new(format!("{side}_k"), DataType::Int64, true),
        Field::new(format!("{side}_v"), DataType::Utf8, true),
    ]))
}

fn numbered(boundary: Arc<dyn NetworkBoundary>, num: usize) -> Arc<dyn ExecutionPlan> {
    let Stage::Local(stage) = boundary.input_stage() else {
        panic!("a new boundary must contain a local stage");
    };
    let mut stage = stage.clone();
    stage.num = num;
    boundary.with_input_stage(Stage::Local(stage)).unwrap()
}

fn key(plan: &Arc<dyn ExecutionPlan>) -> Arc<dyn PhysicalExpr> {
    let name = plan.schema().field(0).name().clone();
    Arc::new(Column::new_with_schema(&name, &plan.schema()).unwrap())
}

/// A shuffled read of committed stage `stage`, with columns `<side>_k` and
/// `<side>_v`.
fn shuffled(side: &str, stage: usize) -> Arc<dyn ExecutionPlan> {
    let input: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(schema(side)));
    let repartition =
        RepartitionExec::try_new(Arc::clone(&input), Partitioning::Hash(vec![key(&input)], 4))
            .unwrap();
    numbered(
        Arc::new(NetworkShuffleExec::try_new(Arc::new(repartition), 2).unwrap()),
        stage,
    )
}

fn broadcast(side: &str, stage: usize) -> Arc<dyn ExecutionPlan> {
    let head = Arc::new(BroadcastExec::new(
        Arc::new(EmptyExec::new(schema(side))),
        4,
    ));
    numbered(
        Arc::new(NetworkBroadcastExec::try_new(head, 2).unwrap()),
        stage,
    )
}

fn hash_join(
    left: Arc<dyn ExecutionPlan>,
    right: Arc<dyn ExecutionPlan>,
    join_type: JoinType,
    mode: PartitionMode,
    null_aware: bool,
) -> Arc<dyn ExecutionPlan> {
    let on = vec![(key(&left), key(&right))];
    Arc::new(
        HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &join_type,
            None,
            mode,
            NullEquality::NullEqualsNothing,
            null_aware,
        )
        .unwrap(),
    )
}

fn partitioned(
    left: Arc<dyn ExecutionPlan>,
    right: Arc<dyn ExecutionPlan>,
    join_type: JoinType,
) -> Arc<dyn ExecutionPlan> {
    hash_join(left, right, join_type, PartitionMode::Partitioned, false)
}

fn filtered(input: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    let predicate = Arc::new(Literal::new(ScalarValue::Boolean(Some(true))));
    Arc::new(FilterExec::try_new(predicate, input).unwrap())
}

fn repartitioned(input: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    let keys = vec![key(&input)];
    Arc::new(RepartitionExec::try_new(input, Partitioning::Hash(keys, 3)).unwrap())
}

fn aggregated(input: Arc<dyn ExecutionPlan>, mode: AggregateMode) -> Arc<dyn ExecutionPlan> {
    let group_by = PhysicalGroupBy::new_single(vec![(key(&input), "k".to_string())]);
    let schema = input.schema();
    Arc::new(AggregateExec::try_new(mode, group_by, vec![], vec![], input, schema).unwrap())
}

fn budget() -> MetadataBudget {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    MetadataBudget::new(&pool).unwrap()
}

#[test]
fn inputs_whose_rows_the_join_returns_or_matches_alone_can_split() {
    let cases = [
        (JoinType::Inner, vec![1, 2]),
        (JoinType::Left, vec![1]),
        (JoinType::LeftSemi, vec![1]),
        (JoinType::LeftAnti, vec![1]),
        (JoinType::LeftMark, vec![1]),
        (JoinType::Right, vec![2]),
        (JoinType::RightSemi, vec![2]),
        (JoinType::RightAnti, vec![2]),
        (JoinType::RightMark, vec![2]),
        (JoinType::Full, vec![]),
    ];
    for (join_type, inputs) in cases {
        let plan = partitioned(shuffled("l", 1), shuffled("r", 2), join_type);
        assert_eq!(splittable_inputs(&plan), inputs, "{join_type}");
    }
    // Neither a collected join nor a null-aware anti join splits.
    let collected = hash_join(
        broadcast("l", 1),
        shuffled("r", 2),
        JoinType::Inner,
        PartitionMode::CollectLeft,
        false,
    );
    assert!(splittable_inputs(&collected).is_empty());
    let null_aware = hash_join(
        shuffled("l", 1),
        shuffled("r", 2),
        JoinType::LeftAnti,
        PartitionMode::Partitioned,
        true,
    );
    assert!(splittable_inputs(&null_aware).is_empty());
}

#[test]
fn only_row_local_operators_and_partial_aggregates_surround_a_split_join() {
    let join = || {
        partitioned(
            filtered(shuffled("l", 1)),
            shuffled("r", 2),
            JoinType::Inner,
        )
    };
    // The stage's output repartition, filters and partial aggregates treat
    // the parts' rows as they would treat the planned task's.
    let around = repartitioned(aggregated(filtered(join()), AggregateMode::Partial));
    assert_eq!(splittable_inputs(&around), vec![1, 2]);
    // A final aggregate in the stage would see each part's rows apart.
    let finished = aggregated(join(), AggregateMode::FinalPartitioned);
    assert!(splittable_inputs(&finished).is_empty());
    let single = aggregated(join(), AggregateMode::SinglePartitioned);
    assert!(splittable_inputs(&single).is_empty());
    // An input that does not reach the join through row-local operators
    // from a shuffle cannot split: a nested join's output, an aggregate, a
    // broadcast.
    let nested = partitioned(join(), shuffled("s", 3), JoinType::Inner);
    assert_eq!(splittable_inputs(&nested), vec![3]);
    let grouped = partitioned(
        aggregated(shuffled("l", 1), AggregateMode::FinalPartitioned),
        shuffled("r", 2),
        JoinType::Inner,
    );
    assert_eq!(splittable_inputs(&grouped), vec![2]);
    let replicated = partitioned(broadcast("l", 1), shuffled("r", 2), JoinType::Inner);
    assert_eq!(splittable_inputs(&replicated), vec![2]);
    // A stage two readers read cannot be divided for one of them.
    let twice = partitioned(shuffled("l", 1), shuffled("r", 1), JoinType::Inner);
    assert!(splittable_inputs(&twice).is_empty());
}

fn split(
    inputs: &[(usize, Vec<u64>)],
    settings: SkewSettings,
    producers: &[(usize, usize, Vec<u64>)],
) -> Vec<Split> {
    let budget = budget();
    let mut memory = budget.allocation();
    split_skewed(
        inputs,
        settings,
        &mut |input, task| {
            producers
                .iter()
                .find(|(stage, planned, _)| (*stage, *planned) == (input, task))
                .map(|(_, _, bytes)| bytes.clone())
                .ok_or_else(|| QueryError::new(ErrorCode::Internal, "unexpected producer read"))
        },
        &mut memory,
    )
    .unwrap()
}

const SETTINGS: SkewSettings = SkewSettings {
    threshold: 30,
    factor: 5,
    target: 0,
};

#[test]
fn skewed_tasks_split_their_skewed_input_into_balanced_producer_ranges() {
    // Planned task 2 reads ten times the median from input 1: parts of
    // the threshold's 30 bytes (more than the median) take four.
    let inputs = [(1, vec![10, 10, 100, 10]), (2, vec![5, 5, 5, 5])];
    let splits = split(&inputs, SETTINGS, &[(1, 2, vec![25, 25, 25, 25])]);
    assert_eq!(
        splits,
        vec![Split {
            split: SkewSplit {
                planned_task: 2,
                input: 1,
                parts: 4,
                input_bytes: 100,
                median_bytes: 10,
                max_part_bytes: 25,
            },
            ranges: vec![0..1, 1..2, 2..3, 3..4],
        }]
    );
    // Parts read the coalescing target when it is larger...
    let target = SkewSettings {
        target: 50,
        ..SETTINGS
    };
    let splits = split(&inputs, target, &[(1, 2, vec![25, 25, 30, 20])]);
    assert_eq!(splits[0].ranges, vec![0..2, 2..4]);
    assert_eq!(
        (splits[0].split.parts, splits[0].split.max_part_bytes),
        (2, 50)
    );
    // ...and a task that reads no more than one part's bytes stays whole.
    let whole = SkewSettings {
        target: 100,
        ..SETTINGS
    };
    assert!(split(&inputs, whole, &[]).is_empty());
    // A stage whose median task reads nothing splits into parts of the
    // threshold, not a part per producer.
    let idle = [(1, vec![0, 0, 90, 0])];
    let splits = split(&idle, SETTINGS, &[(1, 2, vec![10; 9])]);
    assert_eq!(splits[0].ranges, vec![0..3, 3..6, 6..9]);
    // A task skewed on both inputs splits the one it reads most from.
    let both = [(1, vec![10, 10, 100, 10]), (2, vec![5, 5, 300, 5])];
    let splits = split(&both, SETTINGS, &[(2, 2, vec![100, 100, 100])]);
    assert_eq!(
        (splits[0].split.input, splits[0].ranges.clone()),
        (2, vec![0..1, 1..2, 2..3])
    );
}

#[test]
fn tasks_below_the_threshold_or_factor_or_from_one_producer_keep_running_whole() {
    let none: &[(usize, usize, Vec<u64>)] = &[];
    // Below the threshold.
    assert!(split(&[(1, vec![1, 1, 25, 1])], SETTINGS, none).is_empty());
    // Below the factor times the median.
    assert!(split(&[(1, vec![30, 30, 120, 30])], SETTINGS, none).is_empty());
    // A single planned task is its own median.
    assert!(split(&[(1, vec![1000])], SETTINGS, none).is_empty());
    // Every byte came from one producer: no range divides them.
    let one = split(
        &[(1, vec![10, 10, 100, 10])],
        SETTINGS,
        &[(1, 2, vec![100])],
    );
    assert!(one.is_empty());
}

fn ranges(bytes: &[u64], parts: usize) -> Vec<Range<usize>> {
    let budget = budget();
    let mut memory = budget.allocation();
    producer_ranges(bytes, parts, &mut memory).unwrap()
}

#[test]
fn producer_ranges_cover_every_producer_in_balanced_consecutive_parts() {
    assert_eq!(ranges(&[90, 5, 5], 3), vec![0..1, 1..2, 2..3]);
    assert_eq!(ranges(&[10, 10, 10, 10, 10, 10], 3), vec![0..2, 2..4, 4..6]);
    assert_eq!(ranges(&[10, 10, 10, 10, 0, 0], 2), vec![0..2, 2..6]);
    // Never more parts than producers, never an empty part.
    assert_eq!(ranges(&[10, 10], 5), vec![0..1, 1..2]);
    assert_eq!(ranges(&[7], 4), vec![0..1]);
    // The bytes of one producer stay in one part.
    assert_eq!(ranges(&[0, 0, 30], 3), vec![0..3]);
    assert_eq!(ranges(&[30, 0, 0], 3), vec![0..3]);
    assert_eq!(ranges(&[0, 20, 0, 20, 0], 2), vec![0..2, 2..5]);
}
