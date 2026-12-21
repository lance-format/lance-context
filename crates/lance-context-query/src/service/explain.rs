//! How `EXPLAIN` reports routing.
//!
//! `EXPLAIN` and `EXPLAIN ANALYZE` output rows of `(plan_type, plan)`. The
//! service appends a `routing` row with the decision (mode, reason and
//! estimate) and, for a statement distributed across a pool (streaming or
//! staged), a `distributed_plan` row with its stages and their tasks.
//! `EXPLAIN ANALYZE` of a distributed statement already shows the plan with
//! its metrics, so it gets the `routing` row only.

use std::fmt::{self, Write as _};
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, StringArray};
use datafusion::arrow::compute::cast;
use datafusion::common::{internal_err, Result};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::EquivalenceProperties;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, Partitioning,
    PlanProperties, SendableRecordBatchStream,
};
use datafusion_distributed::display_plan_ascii;
use futures::StreamExt;

use super::build::BuildFinalization;
use super::order::JoinOrderFinalization;
use super::parallelism::PartitionFinalization;
use super::routing::{format_bytes, Backend, Candidate, RoutingDecision};
use super::topology::Finalization;
use crate::cost::StageMemory;
use crate::distributed::Compression;
use crate::error::{ErrorCode, QueryError};
use crate::scales::ScalesExec;

/// The rows `EXPLAIN` adds for a routing decision. `described` is the plan
/// the chosen backend made for the explained statement, when it describes
/// more than the ordinary physical plan (a distributed plan).
pub(crate) fn routing_rows(
    decision: &RoutingDecision,
    described: Option<&Arc<dyn ExecutionPlan>>,
) -> Vec<(String, String)> {
    let mut rows = vec![("routing".to_string(), describe(decision))];
    if let Some(plan) = described {
        let text = match plan.downcast_ref::<ScalesExec>() {
            Some(staged) => staged.display_stages(),
            None => display_plan_ascii(plan.as_ref(), false),
        };
        rows.push(("distributed_plan".to_string(), text));
    }
    rows
}

/// The decision as text: mode, reason, estimates, candidates, warnings and
/// distribution.
pub(crate) fn describe(decision: &RoutingDecision) -> String {
    let mut text = String::new();
    let requested = serde_json::to_value(decision.requested)
        .ok()
        .and_then(|value| value.as_str().map(str::to_string))
        .unwrap_or_default();
    let _ = writeln!(text, "mode: {} (requested: {requested})", decision.mode);
    let _ = writeln!(text, "reason: {}", decision.reason);
    if let Some(estimate) = &decision.estimate {
        let seconds = estimate
            .single_node_seconds
            .map_or("unknown".to_string(), |seconds| format!("{seconds:.3} s"));
        let range = match (estimate.low_seconds, estimate.high_seconds) {
            (Some(low), Some(high)) => format!(", plausibly {low:.3} s to {high:.3} s"),
            _ => String::new(),
        };
        let scanned = |value: Option<u64>| value.map_or("unknown".to_string(), |v| v.to_string());
        let _ = writeln!(
            text,
            "estimate: {seconds} on one reference node{range}; scans read {} stored bytes and \
             {} rows; {} joins, aggregations, sorts or windows",
            scanned(estimate.scan_bytes),
            scanned(estimate.scan_rows),
            estimate.heavy_operators,
        );
        if let Some(time) = &estimate.breakdown {
            let _ = writeln!(
                text,
                "estimate breakdown: scan {:.3} s, compute {:.3} s, serial {:.3} s, spill {:.3} \
                 s, output {:.3} s",
                time.scan, time.compute, time.serial, time.spill, time.output
            );
        }
        if let (Some(memory), Some(rows), Some(exchanged)) = (
            &estimate.memory,
            estimate.output_rows,
            estimate.exchange_bytes,
        ) {
            let _ = writeln!(
                text,
                "estimate state: {} that cannot spill, {} at the peak, {} spilled; about {rows:.0} \
                 rows returned; {} hash repartitions moving {}",
                format_bytes(memory.required_bytes),
                format_bytes(memory.peak_bytes),
                format_bytes(memory.spill_bytes),
                estimate.exchanges,
                format_bytes(exchanged),
            );
        }
        let _ = writeln!(text, "estimate basis: {}", estimate.basis);
    }
    if !decision.candidates.is_empty() {
        let candidates: Vec<String> = decision
            .candidates
            .iter()
            .map(|candidate| {
                let mut line = format!("{} {:.3} s", candidate.mode, candidate.seconds);
                if candidate.mode != Backend::Single {
                    line.push_str(&format!(" on {} members", candidate.workers));
                }
                if let Some(why) = &candidate.infeasible {
                    line.push_str(&format!(" (infeasible: {why})"));
                }
                line
            })
            .collect();
        let _ = writeln!(text, "candidates: {}", candidates.join("; "));
        if let Some(cpus) = &decision.cpus {
            let _ = writeln!(text, "cpus: {}", cpus.describe());
        }
        for candidate in &decision.candidates {
            if let Some(held) = &candidate.memory {
                let _ = writeln!(
                    text,
                    "{}",
                    describe_stage_memory(candidate.mode, held, candidate.budget_bytes)
                );
            }
            if let Some(storage) = describe_storage(candidate) {
                let _ = writeln!(text, "{storage}");
            }
        }
    }
    if let Some(topology) = &decision.topology {
        let _ = writeln!(text, "{}", describe_topology(topology));
    }
    if let Some(order) = &decision.join_order {
        let _ = writeln!(text, "{}", describe_order(order));
    }
    if let Some(build) = &decision.build {
        let _ = writeln!(text, "{}", describe_build(build));
    }
    if let Some(partitions) = &decision.partitions {
        let _ = writeln!(text, "{}", describe_partitions(partitions));
    }
    for warning in &decision.warnings {
        let _ = writeln!(text, "warning: {warning}");
    }
    if let Some(admitted) = &decision.admission {
        let memory = if admitted.memory_bytes > 0 {
            format!(
                "holding {} of the node's memory pool for state that cannot spill",
                format_bytes(admitted.memory_bytes as f64)
            )
        } else {
            "holding no memory budget".to_string()
        };
        let _ = writeln!(text, "admission: {}, {memory}", admitted.class);
    }
    if let Some(distribution) = &decision.distribution {
        let stages: Vec<String> = distribution
            .stages
            .iter()
            .map(|stage| format!("stage {} with {} tasks", stage.stage, stage.tasks))
            .collect();
        let shape = if distribution.distributed {
            stages.join(", ")
        } else {
            "one task on the owner".to_string()
        };
        let exchanges = match distribution.exchange_compression {
            Some(Compression::None) => "uncompressed exchanges; ".to_string(),
            Some(codec) => format!("{} exchanges; ", codec.as_str()),
            None => String::new(),
        };
        let _ = writeln!(
            text,
            "distribution: {shape}; {exchanges}{} ready members",
            distribution.ready_workers
        );
    }
    text.truncate(text.trim_end().len());
    text
}

/// How a streaming query's topology was chosen: the stage task cap it
/// plans with and why, and every cap priced.
fn describe_topology(topology: &Finalization) -> String {
    let chosen = (topology.chosen != topology.initial).then_some(&topology.chosen);
    let priced: Vec<String> = std::iter::once(&topology.initial)
        .chain(chosen)
        .chain(&topology.alternatives)
        .map(|priced| {
            let mut line = format!(
                "up to {} tasks per stage {:.3} s in {} task slots",
                priced.tasks_per_stage, priced.seconds, priced.task_slots
            );
            if let Some(why) = &priced.infeasible {
                line.push_str(&format!(" (infeasible: {why})"));
            } else if !priced.fits_free_slots {
                line.push_str(" (more than the free slots)");
            }
            line
        })
        .collect();
    let revalidated = match topology.revalidated {
        Some(true) => "; its plan has the predicted stages",
        _ => "",
    };
    let mut text = format!(
        "topology: {}{revalidated}\ntopologies priced in {} microseconds, for {} ready members \
         with {} of their {} task slots free: {}",
        topology.reason,
        topology.pricing_micros,
        topology.members,
        topology.free_slots,
        topology.task_slots,
        priced.join("; ")
    );
    if let Some(admitted) = &topology.admitted {
        let replanned = match admitted.replanned {
            Some(true) => "; planned again, its plan has the predicted stages",
            _ => "",
        };
        text.push_str(&format!(
            "\ntopology once admitted, after waiting {} ms: {}{replanned} (checked in {} \
             microseconds)",
            admitted.waited_ms, admitted.reason, admitted.micros
        ));
    }
    text
}

/// The order a streaming query joins its inputs in and why, its trees of
/// joins, and every order priced.
fn describe_order(order: &JoinOrderFinalization) -> String {
    let regions: Vec<String> = order
        .regions
        .iter()
        .map(|region| {
            let listed = match (&region.kept, region.orders) {
                (Some(why), _) => format!("kept: {why}"),
                (None, Some(orders)) => format!("{orders} orders on keys"),
                (None, None) => "not listed".to_string(),
            };
            format!("{} ({listed})", region.routed)
        })
        .collect();
    let chosen = order.reordered().then_some(&order.chosen);
    let priced: Vec<String> = std::iter::once(&order.initial)
        .chain(chosen)
        .chain(&order.alternatives)
        .map(|variant| {
            format!(
                "{} ({} of joins and exchanges): {}",
                variant.orders.join("; "),
                format_bytes(variant.proxy_bytes),
                super::order::describe_plans(variant)
            )
        })
        .collect();
    let revalidated = match order.revalidated {
        Some(true) => "; its plan has the predicted stages",
        _ => "",
    };
    format!(
        "join order: {}{revalidated}\njoin trees: {}; orders listed in {}, planned in {} and \
         priced in {} microseconds with up to {} tasks per stage: {}",
        order.reason,
        regions.join("; "),
        order.listing_micros,
        order.planning_micros,
        order.pricing_micros,
        order.tasks_per_stage,
        priced.join("; ")
    )
}

/// How a streaming query's hash joins build: the plan it runs and why, and
/// every plan priced.
fn describe_build(build: &BuildFinalization) -> String {
    let chosen = (build.chosen != build.initial).then_some(&build.chosen);
    let priced: Vec<String> = std::iter::once(&build.initial)
        .chain(chosen)
        .chain(&build.alternatives)
        .map(|variant| {
            let topology = &variant.topology;
            let mut line = format!(
                "{} {:.3} s, {} per member that cannot spill",
                super::build::describe(variant),
                topology.seconds,
                format_bytes(topology.required_bytes)
            );
            if let Some(why) = &topology.infeasible {
                line.push_str(&format!(" (infeasible: {why})"));
            } else if !topology.fits_free_slots {
                line.push_str(" (more than the free slots)");
            }
            line
        })
        .collect();
    let revalidated = match build.revalidated {
        Some(true) => "; its plan has the predicted stages",
        _ => "",
    };
    format!(
        "build: {}{revalidated}
builds priced with up to {} tasks per stage, planned in {} \
         and priced in {} microseconds: {}",
        build.reason,
        build.tasks_per_stage,
        build.planning_micros,
        build.pricing_micros,
        priced.join("; ")
    )
}

/// How many partitions a streaming query's tasks run, and why.
fn describe_partitions(partitions: &PartitionFinalization) -> String {
    let revalidated = match partitions.revalidated {
        Some(true) => "; its plan has the predicted stages",
        _ => "",
    };
    let timing = match (partitions.planning_micros, partitions.pricing_micros) {
        (Some(planning), Some(checking)) => format!(
            "; planned again in {planning} and its stages checked in {checking} microseconds"
        ),
        (Some(planning), None) => format!("; planned again in {planning} microseconds"),
        _ => String::new(),
    };
    format!("partitions: {}{revalidated}{timing}", partitions.reason)
}

/// What a distributed candidate holds, from the stages its plan would run
/// in: on the owner and the busiest other member, and in one task of each
/// stage below the head (none when it would not be distributed).
fn describe_stage_memory(mode: Backend, held: &StageMemory, budget: Option<f64>) -> String {
    let at_once = match held.tasks_at_once {
        0 => "every stage running at once".to_string(),
        1 => "one task at a time on each member".to_string(),
        tasks => format!("{tasks} tasks at once on each member"),
    };
    let budget = budget.map_or(String::new(), |budget| {
        format!(", against a {} budget", format_bytes(budget))
    });
    let stages: Vec<String> = held
        .stages
        .iter()
        .map(|stage| {
            format!(
                "stage {} ({}, {} tasks) {} ({})",
                stage.stage,
                stage.boundary.as_str(),
                stage.tasks,
                format_bytes(stage.task_required_bytes),
                format_bytes(stage.task_peak_bytes)
            )
        })
        .collect();
    let tasks = if stages.is_empty() {
        String::new()
    } else {
        format!("; one task of {}", stages.join(", "))
    };
    format!(
        "{mode} state: the owner holds {} that cannot spill ({} at the peak), the busiest other \
         member {} ({}), with {at_once}{budget}{tasks}",
        format_bytes(held.owner.required_bytes),
        format_bytes(held.owner.peak_bytes),
        format_bytes(held.member.required_bytes),
        format_bytes(held.member.peak_bytes),
    )
}

/// What a staged candidate is estimated to write to intermediate storage,
/// against what its query and each task attempt may write.
fn describe_storage(candidate: &Candidate) -> Option<String> {
    let committed = candidate.memory.as_ref()?.committed?;
    let mut line = format!(
        "{} storage: about {} written, at most {} by one task (stage {})",
        candidate.mode,
        format_bytes(committed.bytes),
        format_bytes(committed.task_bytes),
        committed.task_stage,
    );
    if let Some(limits) = candidate.output_limits {
        line.push_str(&format!(
            ", against the {} query and {} task output limits; {} attempts per task",
            format_bytes(limits.query_bytes as f64),
            format_bytes(limits.task_bytes as f64),
            limits.task_attempts
        ));
    }
    Some(line)
}

/// Whether a backend's plan for the explained statement is worth showing
/// beyond the ordinary physical plan `EXPLAIN` already prints.
pub(crate) fn shows_distribution(decision: &RoutingDecision) -> bool {
    matches!(decision.mode, Backend::Streaming | Backend::Scales)
        && decision
            .distribution
            .as_ref()
            .is_some_and(|distribution| distribution.distributed)
}

/// Streams an `EXPLAIN` plan's rows, then rows of its own.
#[derive(Debug)]
pub(crate) struct AppendRowsExec {
    input: Arc<dyn ExecutionPlan>,
    rows: RecordBatch,
    properties: Arc<PlanProperties>,
}

impl AppendRowsExec {
    /// `input` produces `(plan_type, plan)` rows in one partition.
    pub(crate) fn try_new(
        input: Arc<dyn ExecutionPlan>,
        rows: &[(String, String)],
    ) -> Result<Self, QueryError> {
        let schema = input.schema();
        if schema.fields().len() != 2 || input.output_partitioning().partition_count() != 1 {
            return Err(QueryError::new(
                ErrorCode::Internal,
                format!(
                    "cannot add rows to an EXPLAIN plan with schema {schema:?} and {} partitions",
                    input.output_partitioning().partition_count()
                ),
            ));
        }
        let column = |values: Vec<&str>, index: usize| -> Result<ArrayRef, QueryError> {
            let array: ArrayRef = Arc::new(StringArray::from(values));
            cast(&array, schema.field(index).data_type()).map_err(|error| {
                QueryError::new(
                    ErrorCode::Internal,
                    format!("cannot build EXPLAIN rows: {error}"),
                )
            })
        };
        let plan_types = column(rows.iter().map(|(kind, _)| kind.as_str()).collect(), 0)?;
        let plans = column(rows.iter().map(|(_, plan)| plan.as_str()).collect(), 1)?;
        let rows = RecordBatch::try_new(Arc::clone(&schema), vec![plan_types, plans]).map_err(
            |error| {
                QueryError::new(
                    ErrorCode::Internal,
                    format!("cannot build EXPLAIN rows: {error}"),
                )
            },
        )?;
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Ok(Self {
            input,
            rows,
            properties,
        })
    }

    /// The plan whose rows come first.
    pub(crate) fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }
}

impl DisplayAs for AppendRowsExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "AppendRowsExec: rows={}", self.rows.num_rows())
    }
}

impl ExecutionPlan for AppendRowsExec {
    fn name(&self) -> &str {
        "AppendRowsExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.try_into().map_err(|children: Vec<_>| {
            datafusion::common::DataFusionError::Internal(format!(
                "AppendRowsExec takes one child, got {}",
                children.len()
            ))
        })?;
        Ok(Arc::new(Self {
            input,
            rows: self.rows.clone(),
            properties: Arc::clone(&self.properties),
        }))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!("AppendRowsExec has one partition, not {partition}");
        }
        let input = self.input.execute(0, context)?;
        let rows = futures::stream::once(futures::future::ready(Ok(self.rows.clone())));
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.input.schema(),
            input.chain(rows),
        )))
    }
}
