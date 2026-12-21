use std::collections::BTreeMap;
use std::fmt::{self, Write};
use std::sync::Arc;

use datafusion::physical_plan::{displayable, ExecutionPlan};
use datafusion_distributed::NetworkBoundaryExt;

use super::{HistoryConfig, PlanGraph, PlanNode, StageNode};
use crate::scales::MaterializedReadExec;

/// Capture structure and numeric counters by default. DisplayAs is opt-in:
/// expression/field text can contain SQL literals and storage locations.
pub(crate) fn graph(plan: &Arc<dyn ExecutionPlan>, config: &HistoryConfig) -> PlanGraph {
    fn walk(
        plan: &Arc<dyn ExecutionPlan>,
        stage: Option<usize>,
        result: &mut PlanGraph,
        stages: &mut BTreeMap<Option<usize>, StageNode>,
        limit: usize,
        detail_bytes: &mut usize,
        details_enabled: bool,
    ) -> Option<usize> {
        if result.nodes.len() >= limit {
            result.truncated = true;
            return None;
        }
        let id = result.nodes.len();
        let mut metrics = BTreeMap::new();
        for metric in plan.metrics().unwrap_or_default().iter() {
            let name = metric.value().name();
            if numeric_metric(name) {
                let total = metrics.entry(name.to_string()).or_insert(0_u64);
                *total = total.saturating_add(metric.value().as_usize() as u64);
            }
        }
        let details = if *detail_bytes > 0 {
            let mut output = BoundedText {
                text: String::new(),
                left: *detail_bytes,
            };
            if write!(output, "{}", displayable(plan.as_ref()).one_line()).is_err() {
                result.truncated = true;
            }
            *detail_bytes = output.left;
            Some(output.text)
        } else {
            result.truncated |= details_enabled;
            None
        };
        result.nodes.push(PlanNode {
            id,
            stage,
            operator: plan.name().chars().take(128).collect(),
            details,
            partitions: plan.properties().partitioning.partition_count(),
            children: Vec::new(),
            metrics,
        });
        let input = plan
            .as_network_boundary()
            .map(|boundary| {
                let input = boundary.input_stage();
                (input.num(), input.task_count())
            })
            .or_else(|| {
                plan.downcast_ref::<MaterializedReadExec>()
                    .map(|read| (read.input().stage, read.input().tasks.len()))
            });
        let next_stage = if let Some((input, tasks)) = input {
            let parent = stages.entry(stage).or_insert_with(|| StageNode {
                stage,
                tasks: 1,
                inputs: Vec::new(),
            });
            if !parent.inputs.contains(&input) {
                parent.inputs.push(input);
            }
            stages.entry(Some(input)).or_insert_with(|| StageNode {
                stage: Some(input),
                tasks,
                inputs: Vec::new(),
            });
            Some(input)
        } else {
            stage
        };
        for child in plan.children() {
            if let Some(child) = walk(
                child,
                next_stage,
                result,
                stages,
                limit,
                detail_bytes,
                details_enabled,
            ) {
                result.nodes[id].children.push(child);
            } else {
                break;
            }
        }
        Some(id)
    }
    let mut result = PlanGraph::default();
    let mut stages = BTreeMap::from([(
        None,
        StageNode {
            stage: None,
            tasks: 1,
            inputs: Vec::new(),
        },
    )]);
    let mut detail_bytes = if config.capture_plan_details {
        config
            .max_plan_detail_bytes
            .min(config.max_record_bytes / 4)
    } else {
        0
    };
    walk(
        plan,
        None,
        &mut result,
        &mut stages,
        config.max_plan_nodes,
        &mut detail_bytes,
        config.capture_plan_details,
    );
    result.stages = stages.into_values().collect();
    result
}

/// Stop the formatter at a UTF-8 boundary instead of allocating an unbounded
/// plan string and truncating it afterwards.
struct BoundedText {
    text: String,
    left: usize,
}

impl Write for BoundedText {
    fn write_str(&mut self, value: &str) -> fmt::Result {
        let mut keep = value.len().min(self.left);
        while !value.is_char_boundary(keep) {
            keep -= 1;
        }
        self.text.push_str(&value[..keep]);
        self.left -= keep;
        if keep == value.len() {
            Ok(())
        } else {
            Err(fmt::Error)
        }
    }
}

pub(crate) fn numeric_metric(name: &str) -> bool {
    matches!(
        name,
        "output_rows"
            | "elapsed_compute"
            | "spill_count"
            | "spilled_bytes"
            | "spilled_rows"
            | "bytes_scanned"
            | "bytes_read"
            | "bytes_written"
            | "bytes_transferred"
            | "bytes_uncompressed"
            | "msg_count"
            | "decode_time"
            | "receive_start_time"
            | "receive_wait_time"
            | "receive_paused_time"
            | "input_rows"
            | "output_bytes"
            | "staging_time"
            | "fragments_scanned"
            | "runtime_filtered_rows"
            | "scan_wait_time"
            | "scan_downstream_time"
            | "scan_window_time"
            | "scan_tail_time"
            | "scan_idle_time"
            | "scan_start_skew_time"
            | "scan_partitions_unfinished"
            | "lance_bytes_read"
            | "lance_iops"
            | "lance_rows_scanned"
            | "lance_task_wait_time"
            | "lance_requested_bytes"
            | "lance_reads_le_64k"
            | "lance_reads_le_1m"
            | "lance_reads_le_8m"
            | "lance_reads_gt_8m"
            | "lance_io_queue_time"
            | "lance_io_reserve_time"
            | "lance_io_read_time"
    )
}
