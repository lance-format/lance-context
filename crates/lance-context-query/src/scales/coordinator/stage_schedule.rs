//! Admitted dependency state and a bounded window of initial stage futures.

use std::future::Future;
use std::sync::Arc;

use datafusion::execution::memory_pool::MemoryPool;
use futures::stream::FuturesUnordered;
use futures::{FutureExt, StreamExt};

use super::stage_graph::StagePlans;
use crate::error::{ErrorCode, QueryError};
use crate::scales::metadata::{Allocation, MetadataBudget};

#[derive(Debug)]
struct Node {
    num: usize,
    inputs: usize,
    remaining_inputs: usize,
    edge_start: usize,
    edge_end: usize,
    edge_cursor: usize,
    required: bool,
    finished: bool,
}

struct Schedule {
    nodes: Vec<Node>,
    dependants: Vec<usize>,
    ready: Vec<usize>,
    cursor: usize,
    remaining: usize,
    // Drop the admitted buffers before their shared reservation.
    _memory: Allocation,
}

fn invalid(message: impl Into<String>) -> QueryError {
    QueryError::new(ErrorCode::Internal, message)
}

fn index(nodes: &[Node], num: usize) -> Result<usize, QueryError> {
    nodes
        .binary_search_by_key(&num, |node| node.num)
        .map_err(|_| invalid(format!("stage {num} is unknown in the initial schedule")))
}

impl Schedule {
    fn new(
        stages: &StagePlans,
        inputs: &[usize],
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<Self, QueryError> {
        let budget = MetadataBudget::new(pool)?;
        let mut memory = budget.allocation();
        let mut nodes = memory.vector::<Node>(stages.keys().len())?;
        for (num, stage) in stages.iter() {
            nodes.push(Node {
                num: *num,
                inputs: stage.inputs.len(),
                remaining_inputs: stage.inputs.len(),
                edge_start: 0,
                edge_end: 0,
                edge_cursor: 0,
                required: false,
                finished: false,
            });
        }
        let mut ready = memory.vector::<usize>(nodes.len())?;
        // Reuse the fixed queue to discover the head's dependency closure.
        // A replaced or otherwise unreachable stored stage does no work.
        for num in inputs {
            let position = index(&nodes, *num)?;
            if !nodes[position].required {
                nodes[position].required = true;
                ready.push(position);
            }
        }
        let mut cursor = 0;
        while cursor < ready.len() {
            let position = ready[cursor];
            cursor += 1;
            let stage = stages.get(&nodes[position].num).expect("indexed stage");
            for input in stage.inputs.iter() {
                let dependency = index(&nodes, *input)?;
                if !nodes[dependency].required {
                    nodes[dependency].required = true;
                    ready.push(dependency);
                }
                nodes[dependency].edge_end =
                    nodes[dependency].edge_end.checked_add(1).ok_or_else(|| {
                        QueryError::new(
                            ErrorCode::ResourcesExhausted,
                            "stage schedule edge count overflow",
                        )
                    })?;
            }
        }
        let mut edge_count = 0usize;
        for node in &mut nodes {
            let end = edge_count.checked_add(node.edge_end).ok_or_else(|| {
                QueryError::new(
                    ErrorCode::ResourcesExhausted,
                    "stage schedule edge count overflow",
                )
            })?;
            node.edge_start = edge_count;
            node.edge_end = end;
            node.edge_cursor = edge_count;
            edge_count = end;
        }
        let mut dependants = memory.vector::<usize>(edge_count)?;
        dependants.resize(edge_count, 0);
        for (position, (_, stage)) in stages.iter().enumerate() {
            if !nodes[position].required {
                continue;
            }
            for input in stage.inputs.iter() {
                let dependency = index(&nodes, *input)?;
                let node = &mut nodes[dependency];
                dependants[node.edge_cursor] = position;
                node.edge_cursor += 1;
            }
        }
        let mut schedule = Self {
            nodes,
            dependants,
            ready,
            cursor: 0,
            remaining: 0,
            _memory: memory,
        };
        // Prove the closure acyclic before a callback can publish any output.
        // This walk and the real execution share the same admitted buffers.
        schedule.reset();
        while let Some(position) = schedule.next() {
            schedule.complete(position)?;
        }
        if schedule.remaining != 0 {
            return Err(invalid("the initial stage schedule contains a cycle"));
        }
        schedule.reset();
        Ok(schedule)
    }

    fn reset(&mut self) {
        self.ready.clear();
        self.cursor = 0;
        self.remaining = 0;
        for (position, node) in self.nodes.iter_mut().enumerate() {
            node.remaining_inputs = node.inputs;
            node.finished = false;
            if node.required {
                self.remaining += 1;
                if node.remaining_inputs == 0 {
                    self.ready.push(position);
                }
            }
        }
    }

    fn next(&mut self) -> Option<usize> {
        let position = self.ready.get(self.cursor).copied()?;
        self.cursor += 1;
        Some(position)
    }

    fn complete(&mut self, position: usize) -> Result<(), QueryError> {
        let node = &mut self.nodes[position];
        if !node.required || node.finished || node.remaining_inputs != 0 {
            return Err(invalid("a stage completed outside its readiness window"));
        }
        node.finished = true;
        self.remaining -= 1;
        for edge in node.edge_start..node.edge_end {
            let dependant = self.dependants[edge];
            let waiting = &mut self.nodes[dependant];
            waiting.remaining_inputs = waiting
                .remaining_inputs
                .checked_sub(1)
                .ok_or_else(|| invalid("a stage dependency completed twice"))?;
            if waiting.remaining_inputs == 0 {
                if self.ready.len() == self.nodes.len() {
                    return Err(invalid(
                        "the stage ready queue exceeded its admitted extent",
                    ));
                }
                self.ready.push(dependant);
            }
        }
        Ok(())
    }
}

/// A producer completes only after its successful output manifest is committed.
/// Initial dependencies run once; eligible retries and repairs stay within each
/// stage's existing contract rather than duplicating the dependency traversal.
pub(super) async fn run<F, Fut>(
    stages: &StagePlans,
    inputs: &[usize],
    limit: usize,
    pool: &Arc<dyn MemoryPool>,
    mut execute: F,
) -> Result<(), QueryError>
where
    F: FnMut(usize) -> Fut + Send,
    Fut: Future<Output = Result<(), QueryError>> + Send,
{
    if inputs.is_empty() {
        return Ok(());
    }
    let mut schedule = Schedule::new(stages, inputs, pool)?;
    let mut running = FuturesUnordered::new();
    while schedule.remaining != 0 {
        while running.len() < limit.max(1) {
            let Some(position) = schedule.next() else {
                break;
            };
            running
                .push(execute(schedule.nodes[position].num).map(move |result| (position, result)));
        }
        let (position, result) = running
            .next()
            .await
            .ok_or_else(|| invalid("the initial stage schedule cannot make progress"))?;
        result?;
        schedule.complete(position)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
