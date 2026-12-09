//! Yield points above the joins whose output is a product of their inputs.

use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::Result;
use datafusion::config::ConfigOptions;
use datafusion::physical_optimizer::PhysicalOptimizerRule;
use datafusion::physical_plan::coop::CooperativeExec;
use datafusion::physical_plan::joins::{CrossJoinExec, NestedLoopJoinExec};
use datafusion::physical_plan::ExecutionPlan;

/// Puts a [`CooperativeExec`] above every cross join and nested-loop join, so
/// that each batch such a join returns spends its task's Tokio budget.
///
/// DataFusion yields to the runtime at its sources and exchanges, which spend
/// the budget for each batch they return. A cross join or a nested-loop join
/// returns one batch for each row of its build side and each batch of its
/// probe side, so a task whose plan multiplies rows this way
/// (`SELECT count(*) FROM t a, t b, t c`) can run for minutes without polling
/// a source, and so without yielding. Until it yields, the task keeps its
/// runtime thread. A cancellation or deadline only stops it at its next yield,
/// and the runtime's other tasks wait. Among them is the race loop of a raced
/// query, which watches both attempts and cannot see a cancellation, or the
/// other attempt's rows, while the first attempt's tasks hold every thread.
///
/// Below the wrapper, such a task yields after at most Tokio's budget of
/// batches (128). A nested-loop join that rejects every pair returns no batch,
/// but it reads its probe side batch by batch, and that side is a source, an
/// exchange or another wrapped join, which spend the budget.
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
                let wraps = node.downcast_ref::<CooperativeExec>().is_some();
                if wraps || !node.children().into_iter().any(multiplies) {
                    return Ok(Transformed::no(node));
                }
                let children = node
                    .children()
                    .into_iter()
                    .map(|child| cooperative(Arc::clone(child)))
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
    use std::sync::atomic::{AtomicBool, Ordering};

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::datasource::memory::MemorySourceConfig;
    use datafusion::execution::TaskContext;
    use datafusion::logical_expr::JoinType;
    use datafusion::physical_plan::displayable;
    use datafusion::physical_plan::limit::GlobalLimitExec;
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
    fn cross_and_nested_loop_joins_get_a_yield_point_once() {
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
            "      DataSourceExec",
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
}
