//! Numeric observations of a completed worker attempt, without retaining its plan.

use std::collections::HashSet;
use std::sync::Arc;

use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool};
use datafusion::physical_plan::ExecutionPlan;

const MAX_PLAN_NODES: usize = 1024;
const MAX_METRICS: usize = 16_384;
// Cover the bounded traversal, identity sets and retained metric handles.
// ExecutionPlan::metrics() also takes the operator's own handle snapshot;
// this allowance is not a bound on arbitrary operator implementations.
const SNAPSHOT_BYTES: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TaskMeasurements {
    pub compute_nanos: Option<u64>,
    pub spill_bytes: Option<u64>,
    pub truncated: bool,
}

impl TaskMeasurements {
    fn omitted() -> Self {
        Self {
            truncated: true,
            ..Self::default()
        }
    }
}

/// Sum reported operator counters once, after all output streams have ended.
/// Missing counters stay unknown. This is neither process CPU nor task wall
/// time: operator elapsed times can overlap. A failed optional observation
/// must not change the result of the task that just completed.
pub(super) fn completed(
    plan: &Arc<dyn ExecutionPlan>,
    memory: &Arc<dyn MemoryPool>,
) -> TaskMeasurements {
    let reservation = MemoryConsumer::new("scales task measurements").register(memory);
    if reservation.try_grow(SNAPSHOT_BYTES).is_err() {
        return TaskMeasurements::omitted();
    }
    let mut result = TaskMeasurements::default();
    let mut pending = vec![Arc::clone(plan)];
    let mut nodes = HashSet::new();
    let mut metric_ids = HashSet::new();
    // Keep deduplicated handles until the walk ends so an ephemeral metrics()
    // result cannot reuse an address from an earlier node's snapshot.
    let mut retained = Vec::new();
    let mut visited_metrics = 0;
    while let Some(node) = pending.pop() {
        if !nodes.insert(Arc::as_ptr(&node) as *const () as usize) {
            continue;
        }
        if nodes.len() > MAX_PLAN_NODES {
            return TaskMeasurements::omitted();
        }
        if let Some(metrics) = node.metrics() {
            for metric in metrics.iter() {
                visited_metrics += 1;
                if visited_metrics > MAX_METRICS {
                    return TaskMeasurements::omitted();
                }
                let total = match metric.value().name() {
                    "elapsed_compute" => &mut result.compute_nanos,
                    "spilled_bytes" => &mut result.spill_bytes,
                    _ => continue,
                };
                if !metric_ids.insert(Arc::as_ptr(metric) as usize) {
                    continue;
                }
                let Some(sum) = total
                    .unwrap_or(0)
                    .checked_add(metric.value().as_usize() as u64)
                else {
                    return TaskMeasurements::omitted();
                };
                *total = Some(sum);
                retained.push(Arc::clone(metric));
            }
        }
        let children = node.children();
        if pending.len().saturating_add(children.len()) > MAX_PLAN_NODES {
            return TaskMeasurements::omitted();
        }
        pending.extend(children.into_iter().rev().map(Arc::clone));
    }
    result
}

#[cfg(test)]
mod tests {
    use std::fmt;

    use datafusion::arrow::datatypes::Schema;
    use datafusion::common::Result;
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use datafusion::execution::{SendableRecordBatchStream, TaskContext};
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder, MetricsSet};
    use datafusion::physical_plan::{DisplayAs, DisplayFormatType, PlanProperties};

    use super::*;

    #[derive(Debug)]
    struct ReportedExec {
        empty: EmptyExec,
        inputs: Vec<Arc<dyn ExecutionPlan>>,
        metrics: MetricsSet,
    }

    impl DisplayAs for ReportedExec {
        fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "ReportedExec")
        }
    }

    impl ExecutionPlan for ReportedExec {
        fn name(&self) -> &str {
            "ReportedExec"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            self.empty.properties()
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            self.inputs.iter().collect()
        }

        fn with_new_children(
            self: Arc<Self>,
            children: Vec<Arc<dyn ExecutionPlan>>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            Ok(reported(children, self.metrics.clone()))
        }

        fn execute(
            &self,
            partition: usize,
            context: Arc<TaskContext>,
        ) -> Result<SendableRecordBatchStream> {
            self.empty.execute(partition, context)
        }

        fn metrics(&self) -> Option<MetricsSet> {
            Some(self.metrics.clone())
        }
    }

    fn reported(
        inputs: Vec<Arc<dyn ExecutionPlan>>,
        metrics: MetricsSet,
    ) -> Arc<dyn ExecutionPlan> {
        Arc::new(ReportedExec {
            empty: EmptyExec::new(Arc::new(Schema::empty())),
            inputs,
            metrics,
        })
    }

    fn memory(bytes: usize) -> Arc<dyn MemoryPool> {
        Arc::new(GreedyMemoryPool::new(bytes))
    }

    #[test]
    fn shared_plan_and_metric_handles_count_once_without_turning_unknown_into_zero() {
        let pool = memory(SNAPSHOT_BYTES);
        let unknown = reported(Vec::new(), MetricsSet::new());
        assert_eq!(completed(&unknown, &pool), TaskMeasurements::default());
        let metrics = ExecutionPlanMetricsSet::new();
        MetricBuilder::new(&metrics)
            .counter("elapsed_compute", 0)
            .add(41);
        MetricBuilder::new(&metrics)
            .counter("spilled_bytes", 0)
            .add(0);
        MetricBuilder::new(&metrics).output_rows(0).add(999);
        let leaf = reported(Vec::new(), metrics.clone_inner());
        let root = reported(
            vec![Arc::clone(&leaf), Arc::clone(&leaf)],
            metrics.clone_inner(),
        );
        let references = Arc::strong_count(&leaf);
        assert_eq!(
            completed(&root, &pool),
            TaskMeasurements {
                compute_nanos: Some(41),
                spill_bytes: Some(0),
                truncated: false
            }
        );
        assert_eq!(Arc::strong_count(&leaf), references);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn optional_observation_refuses_capacity_and_plan_size_without_retaining_memory() {
        let mut plan = reported(Vec::new(), MetricsSet::new());
        let refused = memory(SNAPSHOT_BYTES - 1);
        assert_eq!(completed(&plan, &refused), TaskMeasurements::omitted());
        assert_eq!(refused.reserved(), 0);
        for _ in 0..MAX_PLAN_NODES {
            plan = reported(vec![plan], MetricsSet::new());
        }
        let pool = memory(SNAPSHOT_BYTES);
        assert_eq!(completed(&plan, &pool), TaskMeasurements::omitted());
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn excessive_reported_metrics_are_unknown_not_partial_sums() {
        let metrics = ExecutionPlanMetricsSet::new();
        for partition in 0..=MAX_METRICS {
            MetricBuilder::new(&metrics)
                .counter("elapsed_compute", partition)
                .add(1);
        }
        let plan = reported(Vec::new(), metrics.clone_inner());
        let pool = memory(SNAPSHOT_BYTES);
        assert_eq!(completed(&plan, &pool), TaskMeasurements::omitted());
        assert_eq!(pool.reserved(), 0);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn overflow_cannot_wrap_a_reported_time() {
        let metrics = ExecutionPlanMetricsSet::new();
        MetricBuilder::new(&metrics)
            .counter("elapsed_compute", 0)
            .add(usize::MAX);
        MetricBuilder::new(&metrics)
            .counter("elapsed_compute", 1)
            .add(1);
        let plan = reported(Vec::new(), metrics.clone_inner());
        let pool = memory(SNAPSHOT_BYTES);
        assert_eq!(completed(&plan, &pool), TaskMeasurements::omitted());
        assert_eq!(pool.reserved(), 0);
    }
}
