use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::{JoinType, NullEquality};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{Partitioning, PhysicalExpr};
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::scalar::ScalarValue;
use datafusion_distributed::{
    BroadcastExec, NetworkBoundary, NetworkBroadcastExec, NetworkShuffleExec, Stage,
};

use super::*;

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

/// A shuffled read of committed stage `stage`, whose rows have columns
/// `<side>_k` and `<side>_v`.
fn shuffled(side: &str, stage: usize) -> Arc<dyn ExecutionPlan> {
    let keys: Vec<Arc<dyn PhysicalExpr>> = vec![Arc::new(Column::new(&format!("{side}_k"), 0))];
    let input = Arc::new(EmptyExec::new(schema(side)));
    let repartition = RepartitionExec::try_new(input, Partitioning::Hash(keys, 4)).unwrap();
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
    let left_key = left.schema().field(0).name().clone();
    let right_key = right.schema().field(0).name().clone();
    let on = vec![(
        Arc::new(Column::new_with_schema(&left_key, &left.schema()).unwrap())
            as Arc<dyn PhysicalExpr>,
        Arc::new(Column::new_with_schema(&right_key, &right.schema()).unwrap())
            as Arc<dyn PhysicalExpr>,
    )];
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

fn sizes(bytes: &[(usize, u64)]) -> impl Fn(usize) -> Result<u64, QueryError> {
    let bytes: HashMap<usize, u64> = bytes.iter().copied().collect();
    move |stage| {
        bytes.get(&stage).copied().ok_or_else(|| {
            QueryError::new(
                ErrorCode::Internal,
                format!("stage {stage} has not been committed"),
            )
        })
    }
}

fn the_join(plan: &Arc<dyn ExecutionPlan>) -> &HashJoinExec {
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        return join;
    }
    let [child] = plan.children()[..] else {
        panic!("expected a join, or one projection over a join: {plan:?}");
    };
    child
        .downcast_ref::<HashJoinExec>()
        .expect("a projection over a join")
}

fn boundary_stage(plan: &Arc<dyn ExecutionPlan>) -> usize {
    plan.as_network_boundary()
        .expect("a network boundary")
        .input_stage()
        .num()
}

#[test]
fn a_larger_planned_build_input_is_swapped_and_keeps_the_output() {
    for join_type in [
        JoinType::Inner,
        JoinType::Left,
        JoinType::Right,
        JoinType::Full,
        JoinType::LeftSemi,
        JoinType::RightSemi,
        JoinType::LeftAnti,
        JoinType::RightAnti,
    ] {
        let plan = partitioned(shuffled("l", 1), shuffled("r", 2), join_type);
        let (selected, decisions) = select(9, &plan, &sizes(&[(1, 900), (2, 100)])).unwrap();
        let selected = selected.unwrap_or_else(|| panic!("{join_type} was not swapped"));
        assert_eq!(selected.schema(), plan.schema(), "{join_type}");
        let swapped = the_join(&selected);
        assert_eq!(*swapped.join_type(), join_type.swap());
        assert_eq!(*swapped.partition_mode(), PartitionMode::Partitioned);
        assert_eq!(boundary_stage(swapped.left()), 2);
        assert_eq!(boundary_stage(swapped.right()), 1);
        assert_eq!(
            decisions,
            vec![JoinDecision {
                stage: 9,
                join: 0,
                join_type,
                reason: JoinReason::Swapped,
                build_bytes: Some(900),
                probe_bytes: Some(100),
            }]
        );
    }
}

#[test]
fn a_build_input_no_larger_than_the_probe_keeps_the_plan() {
    let plan = partitioned(shuffled("l", 1), shuffled("r", 2), JoinType::Inner);
    for (build, probe) in [(100, 900), (500, 500), (0, 0)] {
        let (selected, decisions) = select(3, &plan, &sizes(&[(1, build), (2, probe)])).unwrap();
        assert!(selected.is_none());
        assert_eq!(decisions.len(), 1);
        assert_eq!(decisions[0].reason, JoinReason::BuildSmaller);
        assert_eq!(
            (decisions[0].build_bytes, decisions[0].probe_bytes),
            (Some(build), Some(probe))
        );
    }
}

#[test]
fn only_inputs_that_keep_every_shuffled_row_have_a_size() {
    let sizes = sizes(&[(1, 900), (2, 100)]);
    // A projection keeps every row.
    let projected = Arc::new(
        ProjectionExec::try_new(
            vec![
                (
                    Arc::new(Column::new("l_k", 0)) as Arc<dyn PhysicalExpr>,
                    "l_k".to_string(),
                ),
                (
                    Arc::new(Column::new("l_v", 1)) as Arc<dyn PhysicalExpr>,
                    "l_v".to_string(),
                ),
            ],
            shuffled("l", 1),
        )
        .unwrap(),
    );
    let plan = partitioned(projected, shuffled("r", 2), JoinType::Inner);
    let (selected, decisions) = select(3, &plan, &sizes).unwrap();
    assert!(selected.is_some());
    assert_eq!(decisions[0].reason, JoinReason::Swapped);

    // A filter may drop most of them; a scan or a broadcast has no
    // committed size at all.
    let filtered: Arc<dyn ExecutionPlan> = Arc::new(
        FilterExec::try_new(
            Arc::new(datafusion::physical_expr::expressions::Literal::new(
                ScalarValue::Boolean(Some(true)),
            )),
            shuffled("l", 1),
        )
        .unwrap(),
    );
    let scan: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(schema("l")));
    for build in [filtered, scan, broadcast("l", 1)] {
        let plan = partitioned(build, shuffled("r", 2), JoinType::Inner);
        let (selected, decisions) = select(3, &plan, &sizes).unwrap();
        assert!(selected.is_none());
        assert_eq!(decisions[0].reason, JoinReason::UnknownSizes);
        assert_eq!(decisions[0].build_bytes, None);
        assert_eq!(decisions[0].probe_bytes, Some(100));
    }
}

#[test]
fn null_aware_anti_joins_and_unswappable_types_are_never_swapped() {
    let sizes = sizes(&[(1, 900), (2, 100)]);
    let not_in = hash_join(
        shuffled("l", 1),
        shuffled("r", 2),
        JoinType::LeftAnti,
        PartitionMode::Partitioned,
        true,
    );
    let (selected, decisions) = select(3, &not_in, &sizes).unwrap();
    assert!(selected.is_none());
    assert_eq!(decisions[0].reason, JoinReason::Unswappable);
    assert_eq!(
        (decisions[0].build_bytes, decisions[0].probe_bytes),
        (Some(900), Some(100))
    );
}

#[test]
fn only_partitioned_joins_of_this_stage_are_selected() {
    let sizes = sizes(&[(1, 900), (2, 100), (4, 10), (5, 1)]);
    // A collect-left join builds from a broadcast; it is not a candidate.
    let collect_left = hash_join(
        broadcast("l", 1),
        shuffled("r", 2),
        JoinType::Inner,
        PartitionMode::CollectLeft,
        false,
    );
    let (selected, decisions) = select(3, &collect_left, &sizes).unwrap();
    assert!(selected.is_none());
    assert!(decisions.is_empty());

    // A join below a boundary belongs to the stage that boundary reads.
    let below = partitioned(shuffled("l", 4), shuffled("r", 5), JoinType::Inner);
    let keys: Vec<Arc<dyn PhysicalExpr>> = vec![Arc::new(Column::new("l_k", 0))];
    let repartition = RepartitionExec::try_new(below, Partitioning::Hash(keys, 4)).unwrap();
    let reading = numbered(
        Arc::new(NetworkShuffleExec::try_new(Arc::new(repartition), 2).unwrap()),
        6,
    );
    let (selected, decisions) = select(7, &reading, &sizes).unwrap();
    assert!(selected.is_none());
    assert!(decisions.is_empty());
}

#[test]
fn every_partitioned_join_of_a_stage_is_selected_inputs_first() {
    // The lower join reads two shuffles; the upper one reads the lower
    // join's output, whose size is unknown, and a third shuffle.
    let lower = partitioned(shuffled("l", 1), shuffled("r", 2), JoinType::Inner);
    let upper = partitioned(lower, shuffled("u", 3), JoinType::Inner);
    let (selected, decisions) = select(8, &upper, &sizes(&[(1, 900), (2, 100), (3, 5)])).unwrap();
    let selected = selected.expect("the lower join is swapped");
    assert_eq!(selected.schema(), upper.schema());
    assert_eq!(
        decisions
            .iter()
            .map(|decision| (decision.join, decision.reason))
            .collect::<Vec<_>>(),
        vec![(0, JoinReason::Swapped), (1, JoinReason::UnknownSizes)]
    );
    let upper = the_join(&selected);
    assert_eq!(boundary_stage(upper.right()), 3);
    let lower = the_join(upper.left());
    assert_eq!(boundary_stage(lower.left()), 2);
}

#[test]
fn an_uncommitted_input_fails_the_selection() {
    let plan = partitioned(shuffled("l", 1), shuffled("r", 2), JoinType::Inner);
    let error = select(3, &plan, &sizes(&[(1, 900)])).unwrap_err();
    assert!(
        error.to_string().contains("stage 2 has not been committed"),
        "{error}"
    );
}
