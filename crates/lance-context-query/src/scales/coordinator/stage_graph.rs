//! Admission for the retained stage index and its dependency vectors.

use std::mem::size_of;
use std::ops::Deref;
use std::sync::Arc;

use datafusion::execution::memory_pool::MemoryPool;
use datafusion::physical_plan::ExecutionPlan;

use super::StagePlan;
use crate::error::{ErrorCode, QueryError};
use crate::scales::metadata::{Allocation, MetadataBudget};

#[derive(Debug)]
pub(super) struct StageInputs {
    stages: Vec<usize>,
    // The dependency buffer may outlive the stage index, including at the head.
    memory: Allocation,
}

impl Deref for StageInputs {
    type Target = [usize];

    fn deref(&self) -> &Self::Target {
        &self.stages
    }
}

#[derive(Debug)]
pub(super) struct StagePlans {
    entries: Vec<StagePlan>,
    // Drop entries, their dependencies and the index before its reservation.
    memory: Allocation,
    budget: MetadataBudget,
}

/// Admit both buffers while growing. Moving entries preserves each input
/// vector's existing ownership; no physical plan or dependency list is cloned.
fn grow<T>(
    values: &mut Vec<T>,
    memory: &mut Allocation,
    budget: &MetadataBudget,
) -> Result<(), QueryError> {
    if values.len() < values.capacity() {
        return Ok(());
    }
    let capacity = values.capacity().checked_mul(2).ok_or_else(|| {
        QueryError::new(
            ErrorCode::ResourcesExhausted,
            "stage graph capacity overflow",
        )
    })?;
    let mut added = budget.allocation();
    let mut replacement = added.vector::<T>(capacity.max(1))?;
    memory.absorb(added)?;
    replacement.append(values);
    let previous = std::mem::replace(values, replacement);
    let released = previous.capacity() * size_of::<T>();
    drop(previous);
    memory.shrink(released);
    Ok(())
}

impl StagePlans {
    pub(super) fn new(pool: &Arc<dyn MemoryPool>) -> Result<Self, QueryError> {
        let budget = MetadataBudget::new(pool)?;
        Ok(Self {
            entries: Vec::new(),
            memory: budget.allocation(),
            budget,
        })
    }

    pub(super) fn inputs(&self) -> StageInputs {
        StageInputs {
            stages: Vec::new(),
            memory: self.budget.allocation(),
        }
    }

    pub(super) fn record_input(
        &self,
        inputs: &mut StageInputs,
        stage: usize,
    ) -> Result<(), QueryError> {
        grow(&mut inputs.stages, &mut inputs.memory, &self.budget)?;
        inputs.stages.push(stage);
        Ok(())
    }

    pub(super) fn insert(&mut self, stage: StagePlan) -> Result<(), QueryError> {
        match self
            .entries
            .binary_search_by_key(&stage.num, |entry| entry.num)
        {
            // Preserve the original stage map's replacement semantics.
            Ok(index) => self.entries[index] = stage,
            Err(index) => {
                grow(&mut self.entries, &mut self.memory, &self.budget)?;
                self.entries.insert(index, stage);
            }
        }
        Ok(())
    }

    pub(super) fn get(&self, num: &usize) -> Option<&StagePlan> {
        self.entries
            .binary_search_by_key(num, |stage| stage.num)
            .ok()
            .map(|index| &self.entries[index])
    }

    pub(super) fn keys(&self) -> impl ExactSizeIterator<Item = &usize> {
        self.entries.iter().map(|stage| &stage.num)
    }

    pub(super) fn iter(&self) -> impl ExactSizeIterator<Item = (&usize, &StagePlan)> + Clone {
        self.entries.iter().map(|stage| (&stage.num, stage))
    }
}

pub(super) fn collect(
    plan: &Arc<dyn ExecutionPlan>,
    pool: &Arc<dyn MemoryPool>,
) -> Result<(StagePlans, StageInputs), QueryError> {
    let mut stages = StagePlans::new(pool)?;
    let inputs = super::collect_stages(plan, &mut stages)
        .map_err(|error| QueryError::from_datafusion(&error))?;
    Ok((stages, inputs))
}

#[cfg(test)]
mod tests;
