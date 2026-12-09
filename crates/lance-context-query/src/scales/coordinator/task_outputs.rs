//! Own admitted task metadata through collection, publication and recomputation.

use std::mem::size_of;
use std::ops::Deref;

use crate::error::{ErrorCode, QueryError};
use crate::scales::exec::WrittenOutput;
use crate::scales::measurements::TaskMeasurements;
use crate::scales::metadata::{Allocation, MetadataBudget};
use crate::scales::{CommittedTask, ManifestInput, PartitionIndex, PartitionObject, StageManifest};

#[derive(Debug)]
pub(super) struct TaskOutput {
    output: CommittedTask,
    pub(super) measurements: TaskMeasurements,
    memory: Allocation,
}

impl Deref for TaskOutput {
    type Target = CommittedTask;

    fn deref(&self) -> &Self::Target {
        &self.output
    }
}

impl TaskOutput {
    pub(super) fn new(
        task: usize,
        attempt: u32,
        worker: &str,
        report: WrittenOutput,
        memory: Allocation,
    ) -> Result<Self, QueryError> {
        let mut output = Self {
            output: CommittedTask {
                task,
                attempt,
                worker: String::new(),
                partitions: report.partitions,
            },
            measurements: report.measurements,
            memory,
        };
        output.output.worker = output.memory.string(worker)?;
        Ok(output)
    }

    fn transfer(self, memory: &mut Allocation) -> Result<CommittedTask, QueryError> {
        memory.absorb(self.memory)?;
        Ok(self.output)
    }
}

#[derive(Debug)]
pub(super) struct TaskOutputs {
    slots: Vec<Option<TaskOutput>>,
    count: usize,
    // Drop task metadata and the slot buffer before returning its admission.
    memory: Allocation,
}

fn invalid(message: impl Into<String>) -> QueryError {
    QueryError::new(ErrorCode::Internal, message)
}

impl TaskOutputs {
    pub(super) fn new(tasks: usize, budget: &MetadataBudget) -> Result<Self, QueryError> {
        let mut memory = budget.allocation();
        let mut slots = memory.vector(tasks)?;
        slots.resize_with(tasks, || None);
        Ok(Self {
            slots,
            count: 0,
            memory,
        })
    }

    pub(super) fn insert(&mut self, task: usize, output: TaskOutput) -> Result<(), QueryError> {
        let slot = self
            .slots
            .get_mut(task)
            .ok_or_else(|| invalid("completed task is outside its stage"))?;
        if output.task != task || slot.is_some() {
            return Err(invalid(
                "completed task is repeated or has a different identity",
            ));
        }
        *slot = Some(output);
        self.count += 1;
        Ok(())
    }

    pub(super) fn remove(&mut self, task: usize) -> Option<TaskOutput> {
        let output = self.slots.get_mut(task)?.take()?;
        self.count -= 1;
        Some(output)
    }

    pub(super) fn fresh(self, query: &str, stage: usize) -> Result<ManifestInput, QueryError> {
        if self.count != self.slots.len() {
            return Err(invalid("cannot publish an incomplete stage"));
        }
        self.build(query, stage, 0, None)
    }

    pub(super) fn recomputed(self, previous: &StageManifest) -> Result<ManifestInput, QueryError> {
        let generation = previous
            .generation
            .checked_add(1)
            .ok_or_else(|| invalid("stage manifest generation is exhausted"))?;
        if previous.tasks.len() != self.slots.len() {
            return Err(invalid("committed stage task count differs from its plan"));
        }
        self.build(&previous.query, previous.stage, generation, Some(previous))
    }

    fn build(
        mut self,
        query: &str,
        stage: usize,
        generation: u32,
        previous: Option<&StageManifest>,
    ) -> Result<ManifestInput, QueryError> {
        let query = self.memory.string(query)?;
        let mut tasks = self.memory.vector(self.slots.len())?;
        if let Some(previous) = previous {
            for task in &previous.tasks {
                let slot = self
                    .slots
                    .get_mut(task.task)
                    .ok_or_else(|| invalid("committed task is outside its stage"))?;
                let task = match slot.take() {
                    Some(output) => output.transfer(&mut self.memory)?,
                    None => clone_task(task, &mut self.memory)?,
                };
                tasks.push(task);
            }
            if self.slots.iter().any(Option::is_some) {
                return Err(invalid(
                    "recomputed task was absent from the committed stage",
                ));
            }
        } else {
            for slot in &mut self.slots {
                let output = slot
                    .take()
                    .ok_or_else(|| invalid("a completed stage is missing a task"))?;
                tasks.push(output.transfer(&mut self.memory)?);
            }
        }
        let slots = std::mem::take(&mut self.slots);
        let slot_bytes = slots.capacity() * size_of::<Option<TaskOutput>>();
        drop(slots);
        self.memory.shrink(slot_bytes);
        ManifestInput::constructed(
            StageManifest {
                query,
                stage,
                generation,
                tasks,
            },
            self.memory,
        )
    }
}

/// Generation 0 of `stage` of `query` with the committed tasks of a stage
/// cache entry: their objects stay in the entry's directory, and tasks this
/// query recomputes replace them in its later generations. The copy is
/// charged to `pool`.
pub(in crate::scales) fn cached_manifest(
    query: &str,
    stage: usize,
    tasks: &[CommittedTask],
    pool: &std::sync::Arc<dyn datafusion::execution::memory_pool::MemoryPool>,
) -> Result<ManifestInput, QueryError> {
    let mut memory = MetadataBudget::new(pool)?.allocation();
    let query = memory.string(query)?;
    let mut copied = memory.vector(tasks.len())?;
    for task in tasks {
        copied.push(clone_task(task, &mut memory)?);
    }
    ManifestInput::constructed(
        StageManifest {
            query,
            stage,
            generation: 0,
            tasks: copied,
        },
        memory,
    )
}

fn clone_task(task: &CommittedTask, memory: &mut Allocation) -> Result<CommittedTask, QueryError> {
    let worker = memory.string(&task.worker)?;
    let mut partitions = memory.vector(task.partitions.len())?;
    for object in &task.partitions {
        let path = memory.string(&object.path)?;
        let index = object
            .index
            .as_ref()
            .map(|index| {
                Ok::<_, QueryError>(PartitionIndex {
                    path: memory.string(&index.path)?,
                    bytes: index.bytes,
                    sha256: index.sha256,
                    data_bytes: index.data_bytes,
                    partition: index.partition,
                    partitions: index.partitions,
                })
            })
            .transpose()?;
        partitions.push(PartitionObject {
            path,
            bytes: object.bytes,
            rows: object.rows,
            batches: object.batches,
            index,
        });
    }
    Ok(CommittedTask {
        task: task.task,
        attempt: task.attempt,
        worker,
        partitions,
    })
}

#[cfg(test)]
mod tests;
