use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::{JoinType, NullEquality};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{Partitioning, PhysicalExpr};
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy};
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::joins::{HashJoinExec, NestedLoopJoinExec, PartitionMode};
use datafusion::physical_plan::placeholder_row::PlaceholderRowExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{NetworkBoundary, NetworkShuffleExec, Stage};

use super::*;
use crate::error::ErrorCode;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]))
}

/// A shuffled read of committed stage `stage`.
fn shuffled(stage: usize) -> Arc<dyn ExecutionPlan> {
    let keys: Vec<Arc<dyn PhysicalExpr>> = vec![Arc::new(Column::new("k", 0))];
    let input = Arc::new(EmptyExec::new(schema()));
    let repartition = RepartitionExec::try_new(input, Partitioning::Hash(keys, 4)).unwrap();
    let boundary: Arc<dyn NetworkBoundary> =
        Arc::new(NetworkShuffleExec::try_new(Arc::new(repartition), 2).unwrap());
    let Stage::Local(local) = boundary.input_stage() else {
        panic!("a new boundary must contain a local stage");
    };
    let mut local = local.clone();
    local.num = stage;
    boundary.with_input_stage(Stage::Local(local)).unwrap()
}

/// A scan: a leaf whose rows are unknown.
fn scan() -> Arc<dyn ExecutionPlan> {
    Arc::new(PlaceholderRowExec::new(schema()))
}

fn join(
    left: Arc<dyn ExecutionPlan>,
    right: Arc<dyn ExecutionPlan>,
    join_type: JoinType,
) -> Arc<dyn ExecutionPlan> {
    let on = vec![(
        Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>,
        Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>,
    )];
    Arc::new(
        HashJoinExec::try_new(
            left,
            right,
            on,
            None,
            &join_type,
            None,
            PartitionMode::Partitioned,
            NullEquality::NullEqualsNothing,
            false,
        )
        .unwrap(),
    )
}

fn aggregate(input: Arc<dyn ExecutionPlan>, group_by: PhysicalGroupBy) -> Arc<dyn ExecutionPlan> {
    let schema = input.schema();
    Arc::new(
        AggregateExec::try_new(
            AggregateMode::Partial,
            group_by,
            vec![],
            vec![],
            input,
            schema,
        )
        .unwrap(),
    )
}

fn grouped() -> PhysicalGroupBy {
    PhysicalGroupBy::new_single(vec![(
        Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>,
        "k".to_string(),
    )])
}

fn rows(rows: &[(usize, u64)]) -> impl Fn(usize) -> Result<u64, QueryError> {
    let rows: HashMap<usize, u64> = rows.iter().copied().collect();
    move |stage| {
        rows.get(&stage).copied().ok_or_else(|| {
            QueryError::new(
                ErrorCode::Internal,
                format!("stage {stage} has not been committed"),
            )
        })
    }
}

/// Stage 1 committed no rows, stage 2 some.
fn empty(plan: &Arc<dyn ExecutionPlan>) -> bool {
    produces_no_rows(plan, &rows(&[(1, 0), (2, 5), (3, 0)])).unwrap()
}

#[test]
fn reads_of_empty_inputs_through_row_preserving_operators_are_empty() {
    assert!(empty(&shuffled(1)));
    assert!(!empty(&shuffled(2)));
    let keys: Vec<Arc<dyn PhysicalExpr>> = vec![Arc::new(Column::new("k", 0))];
    let repartitioned: Arc<dyn ExecutionPlan> =
        Arc::new(RepartitionExec::try_new(shuffled(1), Partitioning::Hash(keys, 2)).unwrap());
    assert!(empty(&repartitioned));
    assert!(empty(&aggregate(shuffled(1), grouped())));
    assert!(!empty(&aggregate(shuffled(2), grouped())));
    let no_rows: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(schema()));
    assert!(empty(&no_rows));
    // The query engine puts each nested-loop join and its probe side below a
    // `CooperativeExec` (`engine::cooperative`).
    let cooperative = |input: Arc<dyn ExecutionPlan>| -> Arc<dyn ExecutionPlan> {
        Arc::new(CooperativeExec::new(input))
    };
    assert!(empty(&cooperative(shuffled(1))));
    assert!(!empty(&cooperative(shuffled(2))));
    let nested = |left: Arc<dyn ExecutionPlan>, right: Arc<dyn ExecutionPlan>| {
        let join: Arc<dyn ExecutionPlan> = Arc::new(
            NestedLoopJoinExec::try_new(left, cooperative(right), None, &JoinType::Inner, None)
                .unwrap(),
        );
        cooperative(join)
    };
    assert!(empty(&nested(shuffled(2), shuffled(1))));
    assert!(!empty(&nested(shuffled(2), shuffled(2))));
}

#[test]
fn global_aggregates_grouping_sets_and_scans_may_produce_rows() {
    // A global aggregate returns one row for no input.
    assert!(!empty(&aggregate(shuffled(1), PhysicalGroupBy::default())));
    // So does the empty grouping set of `GROUP BY CUBE (k)`.
    let k = Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>;
    let null = Arc::new(Column::new("k", 0)) as Arc<dyn PhysicalExpr>;
    let cube = PhysicalGroupBy::new(
        vec![(k, "k".to_string())],
        vec![(null, "k".to_string())],
        vec![vec![false], vec![true]],
        true,
    );
    assert!(!empty(&aggregate(shuffled(1), cube)));
    assert!(!empty(&scan()));
    assert!(!empty(&aggregate(scan(), grouped())));
}

#[test]
fn unions_are_empty_only_when_every_input_is() {
    let union = |inputs| -> Arc<dyn ExecutionPlan> { UnionExec::try_new(inputs).unwrap() };
    assert!(empty(&union(vec![shuffled(1), shuffled(3)])));
    assert!(!empty(&union(vec![shuffled(1), shuffled(2)])));
    assert!(!empty(&union(vec![shuffled(1), scan()])));
}

#[test]
fn joins_are_empty_when_the_inputs_they_return_or_need_are() {
    let (none, some) = (shuffled(1), shuffled(2));
    let cases = [
        (JoinType::Inner, true, true),
        (JoinType::LeftSemi, true, true),
        (JoinType::RightSemi, true, true),
        (JoinType::Left, true, false),
        (JoinType::LeftAnti, true, false),
        (JoinType::LeftMark, true, false),
        (JoinType::Right, false, true),
        (JoinType::RightAnti, false, true),
        (JoinType::RightMark, false, true),
        (JoinType::Full, false, false),
    ];
    for (join_type, empty_left, empty_right) in cases {
        assert_eq!(
            empty(&join(Arc::clone(&none), Arc::clone(&some), join_type)),
            empty_left,
            "{join_type} with an empty left input"
        );
        assert_eq!(
            empty(&join(Arc::clone(&some), Arc::clone(&none), join_type)),
            empty_right,
            "{join_type} with an empty right input"
        );
        assert!(
            empty(&join(shuffled(1), shuffled(3), join_type)),
            "{join_type}"
        );
        assert!(
            !empty(&join(shuffled(2), shuffled(2), join_type)),
            "{join_type}"
        );
    }
    // An inner join with an empty input is empty whatever the other scans.
    assert!(empty(&join(scan(), shuffled(1), JoinType::Inner)));
    assert!(!empty(&join(scan(), shuffled(1), JoinType::Left)));
}

#[test]
fn an_uncommitted_input_fails_the_proof() {
    let error = produces_no_rows(&shuffled(7), &rows(&[])).unwrap_err();
    assert!(
        error.to_string().contains("stage 7 has not been committed"),
        "{error}"
    );
}
