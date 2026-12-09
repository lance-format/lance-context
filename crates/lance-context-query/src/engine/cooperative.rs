//! Yield points above the joins whose output is a product of their inputs,
//! and above the probe sides of nested-loop joins.

use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::Result;
use datafusion::config::ConfigOptions;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::joins::{CrossJoinExec, NestedLoopJoinExec};
use datafusion::physical_plan::ExecutionPlan;

/// Puts a [`CooperativeExec`] above every cross join and nested-loop join, and
/// above the probe side of every nested-loop join, so that each batch such a
/// join returns, and each batch a nested-loop join probes with, spends its
/// task's Tokio budget.
///
/// A task yields to the runtime when its budget is spent, and in DataFusion
/// only sources, spill readers, the Tokio channels that merge partitions and
/// `CooperativeExec` spend it. A cross join returns a batch for each row of
/// its build side and each batch of its probe side, so a task whose plan
/// multiplies rows this way (`SELECT count(*) FROM t a, t b, t c`) can run for
/// minutes without polling a source, and so without yielding. Until it yields,
/// the task keeps its runtime thread. A cancellation or deadline only stops it
/// at its next yield, and the runtime's other tasks wait. Among them is the
/// race loop of a raced query, which watches both attempts and cannot see a
/// cancellation, or the other attempt's rows, while the first attempt's tasks
/// hold every thread. Above the join, the wrapper makes the task yield after
/// at most 128 (Tokio's budget) of the batches the join returns.
///
/// A nested-loop join instead collects the pairs it accepts into batches of
/// the session's batch size. It probes one batch after another until it has
/// such a batch, its probe side is pending, or it has read that side to the
/// end. One that rejects every pair returns nothing before the end, so the
/// wrapper above it sees no batch, and its probe side need not spend the
/// budget either: the output of a repartition does not, nor does that of an
/// aggregation or a sort. `EnforceDistribution` puts a round-robin
/// repartition there when that side may hold more than a batch of rows and
/// has fewer partitions than the session's target, and on a multi-thread
/// runtime the repartition's input task, on another thread, can keep the
/// join's channel full. The wrapper above the probe side makes such a join
/// yield at least every 128 probe batches, each compared with the whole
/// build side. The build side is not wrapped: DataFusion Distributed's
/// `normalize_collect_joins` and `insert_broadcast_execs` look for a
/// `CoalescePartitionsExec` there.
///
/// The wrapper keeps its input's rows, partitioning and ordering, and
/// `datafusion-proto` encodes it, so tasks run it as planned.
#[derive(Debug, Default)]
pub struct CooperativeJoins;

impl PhysicalOptimizerRule for CooperativeJoins {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let plan = plan
            .transform_up(|node| {
                // A wrapper's input needs no second one.
                if node.downcast_ref::<CooperativeExec>().is_some() {
                    return Ok(Transformed::no(node));
                }
                let children = node.children();
                let wrap: Vec<bool> = children
                    .iter()
                    .enumerate()
                    .map(|(index, child)| needs_wrapper(&node, index, child))
                    .collect();
                if !wrap.contains(&true) {
                    return Ok(Transformed::no(node));
                }
                let children = children
                    .into_iter()
                    .zip(wrap)
                    .map(|(child, wrap)| {
                        let child = Arc::clone(child);
                        if wrap {
                            Arc::new(CooperativeExec::new(child)) as Arc<dyn ExecutionPlan>
                        } else {
                            child
                        }
                    })
                    .collect();
                Ok(Transformed::yes(node.with_new_children(children)?))
            })?
            .data;
        Ok(cooperative(plan))
    }

    fn name(&self) -> &str {
        "cooperative_joins"
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Whether `node` is a join that can return many batches for one batch it
/// reads.
fn multiplies(node: &Arc<dyn ExecutionPlan>) -> bool {
    node.downcast_ref::<CrossJoinExec>().is_some()
        || node.downcast_ref::<NestedLoopJoinExec>().is_some()
}

/// Whether `child`, input `index` of `node`, needs a [`CooperativeExec`] above
/// it: when it is such a join, or the probe side of a nested-loop join and not
/// a wrapper already.
fn needs_wrapper(
    node: &Arc<dyn ExecutionPlan>,
    index: usize,
    child: &Arc<dyn ExecutionPlan>,
) -> bool {
    // A nested-loop join's inputs are its build side, then its probe side.
    let probe = index == 1 && node.downcast_ref::<NestedLoopJoinExec>().is_some();
    multiplies(child) || (probe && child.downcast_ref::<CooperativeExec>().is_none())
}

/// `node` below a [`CooperativeExec`] when it is such a join.
fn cooperative(node: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    if multiplies(&node) {
        Arc::new(CooperativeExec::new(node))
    } else {
        node
    }
}

#[cfg(test)]
mod tests {
    use std::fmt;
    use std::sync::atomic::{AtomicBool, Ordering};

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::execution::TaskContext;
    use datafusion::logical_expr::{JoinType, Operator};
    use datafusion::physical_expr::expressions::{lit, BinaryExpr, Column};
    use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
    use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
    use datafusion::physical_plan::joins::utils::JoinFilter;
    use datafusion::physical_plan::limit::GlobalLimitExec;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::physical_plan::{
        displayable, DisplayAs, DisplayFormatType, PlanProperties, SendableRecordBatchStream,
    };
    use futures::StreamExt;

    use super::*;

    /// One batch of `rows` rows in a column named `name`.
    fn rows(name: &str, rows: i64) -> Arc<dyn ExecutionPlan> {
        let schema = Arc::new(Schema::new(vec![Field::new(name, DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from_iter_values(0..rows))],
        )
        .unwrap();
        MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap()
    }

    /// Returns its batches, in one partition, without ever being pending and
    /// without spending its task's Tokio budget, as the output of an
    /// aggregation or a sort does, or that of a repartition whose channel
    /// another thread keeps full.
    #[derive(Debug)]
    struct BudgetFreeExec {
        batches: Vec<RecordBatch>,
        properties: Arc<PlanProperties>,
    }

    impl BudgetFreeExec {
        /// `count` batches of one row each, numbered from 0 in a column named
        /// `name`.
        fn rows(name: &str, count: i64) -> Arc<dyn ExecutionPlan> {
            let schema = Arc::new(Schema::new(vec![Field::new(name, DataType::Int64, false)]));
            let batches = (0..count)
                .map(|row| {
                    let values = Int64Array::from_iter_values(row..row + 1);
                    RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(values)]).unwrap()
                })
                .collect();
            let properties = Arc::new(PlanProperties::new(
                EquivalenceProperties::new(schema),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Incremental,
                Boundedness::Bounded,
            ));
            Arc::new(Self {
                batches,
                properties,
            })
        }
    }

    impl DisplayAs for BudgetFreeExec {
        fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
            write!(f, "BudgetFreeExec: batches={}", self.batches.len())
        }
    }

    impl ExecutionPlan for BudgetFreeExec {
        fn name(&self) -> &str {
            "BudgetFreeExec"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            &self.properties
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            vec![]
        }

        fn with_new_children(
            self: Arc<Self>,
            _: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            Ok(self)
        }

        fn execute(&self, _: usize, _: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
            let batches = futures::stream::iter(self.batches.clone().into_iter().map(Ok));
            Ok(Box::pin(RecordBatchStreamAdapter::new(
                self.schema(),
                batches,
            )))
        }
    }

    /// An inner nested-loop join of `left`'s column `a` and `right`'s column
    /// `b` on `a + b < 0`, which no pair of their values satisfies.
    fn matching_nothing(
        left: Arc<dyn ExecutionPlan>,
        right: Arc<dyn ExecutionPlan>,
    ) -> Arc<dyn ExecutionPlan> {
        let a: Arc<dyn PhysicalExpr> = Arc::new(Column::new("a", 0));
        let b: Arc<dyn PhysicalExpr> = Arc::new(Column::new("b", 1));
        let sum = Arc::new(BinaryExpr::new(a, Operator::Plus, b));
        let filter = JoinFilter::new(
            Arc::new(BinaryExpr::new(sum, Operator::Lt, lit(0_i64))),
            JoinFilter::build_column_indices(vec![0], vec![0]),
            Arc::new(Schema::new(vec![
                Field::new("a", DataType::Int64, false),
                Field::new("b", DataType::Int64, false),
            ])),
        );
        Arc::new(
            NestedLoopJoinExec::try_new(left, right, Some(filter), &JoinType::Inner, None).unwrap(),
        )
    }

    /// The plan's operators, one per line, indented by depth.
    fn shape(plan: &Arc<dyn ExecutionPlan>) -> Vec<String> {
        displayable(plan.as_ref())
            .indent(false)
            .to_string()
            .lines()
            .map(|line| {
                let name = line.trim_start().split(':').next().unwrap_or_default();
                let depth = line.len() - line.trim_start().len();
                format!("{}{name}", " ".repeat(depth))
            })
            .collect()
    }

    fn optimize(plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        CooperativeJoins
            .optimize(plan, &ConfigOptions::default())
            .unwrap()
    }

    #[test]
    fn joins_and_nested_loop_probe_sides_get_a_yield_point_once() {
        let cross = Arc::new(CrossJoinExec::new(rows("a", 3), rows("b", 2)));
        let nested = Arc::new(
            NestedLoopJoinExec::try_new(cross, rows("c", 2), None, &JoinType::Inner, None).unwrap(),
        );
        let limit: Arc<dyn ExecutionPlan> = Arc::new(GlobalLimitExec::new(
            Arc::clone(&nested) as Arc<dyn ExecutionPlan>,
            0,
            Some(5),
        ));
        let expected = [
            "GlobalLimitExec",
            "  CooperativeExec",
            "    NestedLoopJoinExec",
            "      CooperativeExec",
            "        CrossJoinExec",
            "          DataSourceExec",
            "          DataSourceExec",
            "      CooperativeExec",
            "        DataSourceExec",
        ];
        let plan = optimize(limit);
        assert_eq!(shape(&plan), expected);
        // A join at the root is wrapped too.
        let root = optimize(nested);
        assert_eq!(
            shape(&root),
            expected[1..]
                .iter()
                .map(|line| &line[2..])
                .collect::<Vec<_>>()
        );
        // Optimizing again adds nothing.
        assert_eq!(shape(&optimize(Arc::clone(&plan))), expected);
        assert_eq!(shape(&optimize(Arc::clone(&root))), shape(&root));
        // A probe side that is such a join, or a wrapper already, gets one
        // wrapper, and a build side that is neither gets none.
        let probes = |probe: Arc<dyn ExecutionPlan>| -> Arc<dyn ExecutionPlan> {
            Arc::new(
                NestedLoopJoinExec::try_new(rows("a", 3), probe, None, &JoinType::Inner, None)
                    .unwrap(),
            )
        };
        let cross: Arc<dyn ExecutionPlan> =
            Arc::new(CrossJoinExec::new(rows("b", 2), rows("c", 2)));
        assert_eq!(
            shape(&optimize(probes(cross))),
            [
                "CooperativeExec",
                "  NestedLoopJoinExec",
                "    DataSourceExec",
                "    CooperativeExec",
                "      CrossJoinExec",
                "        DataSourceExec",
                "        DataSourceExec",
            ]
        );
        let wrapped: Arc<dyn ExecutionPlan> = Arc::new(CooperativeExec::new(rows("b", 2)));
        assert_eq!(
            shape(&optimize(probes(wrapped))),
            [
                "CooperativeExec",
                "  NestedLoopJoinExec",
                "    DataSourceExec",
                "    CooperativeExec",
                "      DataSourceExec",
            ]
        );
        // Other operators are left as they are.
        let scan = rows("a", 3);
        assert_eq!(shape(&optimize(Arc::clone(&scan))), shape(&scan));
    }

    /// Reads `plan` in a task of a one-thread runtime while a second task
    /// waits to run. Returns the batches read and whether the second task ran
    /// before the reader finished.
    async fn read_beside_another_task(plan: Arc<dyn ExecutionPlan>) -> (usize, bool) {
        let ran = Arc::new(AtomicBool::new(false));
        let reader = {
            let ran = Arc::clone(&ran);
            tokio::spawn(async move {
                let mut stream = plan.execute(0, Arc::new(TaskContext::default())).unwrap();
                let mut batches = 0;
                while let Some(batch) = stream.next().await {
                    batch.unwrap();
                    batches += 1;
                }
                (batches, ran.load(Ordering::SeqCst))
            })
        };
        let other = {
            let ran = Arc::clone(&ran);
            tokio::spawn(async move { ran.store(true, Ordering::SeqCst) })
        };
        let read = reader.await.unwrap();
        other.await.unwrap();
        read
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_task_reading_a_cross_join_lets_other_tasks_run() {
        // One batch for each of the 300 left rows: more than Tokio's budget of
        // 128, from two batches of input.
        let join = || Arc::new(CrossJoinExec::new(rows("a", 300), rows("b", 10)));
        // Without a yield point, the reader keeps the thread to the end. (If
        // DataFusion's joins start to spend the budget themselves, this rule
        // can go.)
        assert_eq!(read_beside_another_task(join()).await, (300, false));
        assert_eq!(
            read_beside_another_task(optimize(join())).await,
            (300, true)
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_task_reading_a_nested_loop_join_that_matches_nothing_lets_other_tasks_run() {
        // One row joined with 300 batches, more than Tokio's budget of 128,
        // that spend no budget. The join matches no pair, so it returns only
        // an empty batch, at the end.
        let join = || matching_nothing(rows("a", 1), BudgetFreeExec::rows("b", 300));
        // With a yield point above it only, the join probes every batch
        // within one poll, and the reader keeps the thread to the end.
        let above: Arc<dyn ExecutionPlan> = Arc::new(CooperativeExec::new(join()));
        assert_eq!(read_beside_another_task(above).await, (1, false));
        assert_eq!(read_beside_another_task(optimize(join())).await, (1, true));
    }
}
