//! Admitted producer/task membership retained across a repair's awaits.

use std::mem::size_of;

use super::task_set::TaskSet;
use crate::error::{ErrorCode, QueryError};
use crate::scales::metadata::{Allocation, MetadataBudget};

#[derive(Debug)]
pub(super) struct RepairInputs<'a> {
    entries: Vec<(usize, TaskSet)>,
    maximum: usize,
    budget: &'a MetadataBudget,
    // Drop the buffer and its task sets before releasing the buffer's charge.
    memory: Allocation,
}

impl<'a> RepairInputs<'a> {
    pub(super) fn new(maximum: usize, budget: &'a MetadataBudget) -> Self {
        Self {
            entries: Vec::new(),
            maximum,
            budget,
            memory: budget.allocation(),
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn insert(
        &mut self,
        stage: usize,
        task: usize,
        create: impl FnOnce() -> Result<TaskSet, QueryError>,
    ) -> Result<(), QueryError> {
        let position = match self.entries.binary_search_by_key(&stage, |(num, _)| *num) {
            Ok(position) => {
                self.entries[position].1.insert(task)?;
                return Ok(());
            }
            Err(position) => position,
        };
        if self.entries.len() == self.maximum {
            return Err(QueryError::new(
                ErrorCode::Internal,
                "more damaged producer stages than repair inputs",
            ));
        }

        // A producer's bit set admits its own allocation. On any failure here
        // it drops without changing the existing repair membership.
        let mut tasks = create()?;
        tasks.insert(task)?;
        if self.entries.len() == self.entries.capacity() {
            let capacity = self
                .entries
                .capacity()
                .checked_mul(2)
                .unwrap_or(self.maximum)
                .max(1)
                .min(self.maximum);
            let mut added = self.budget.allocation();
            // Both containers exist while growing; retain the old charge until
            // its allocation is dropped. No task bit set is cloned.
            let mut replacement = added.vector::<(usize, TaskSet)>(capacity)?;
            self.memory.absorb(added)?;
            replacement.append(&mut self.entries);
            let previous = std::mem::replace(&mut self.entries, replacement);
            let released = previous.capacity() * size_of::<(usize, TaskSet)>();
            drop(previous);
            self.memory.shrink(released);
        }
        // Keep the original BTreeMap's ascending producer order, with spare
        // capacity already admitted before insertion shifts the owned values.
        self.entries.insert(position, (stage, tasks));
        Ok(())
    }
}

pub(super) struct RepairInputIter {
    entries: std::vec::IntoIter<(usize, TaskSet)>,
    // The iterator owns the vector allocation across every recompute await.
    _memory: Allocation,
}

impl Iterator for RepairInputIter {
    type Item = (usize, TaskSet);

    fn next(&mut self) -> Option<Self::Item> {
        self.entries.next()
    }
}

impl IntoIterator for RepairInputs<'_> {
    type Item = (usize, TaskSet);
    type IntoIter = RepairInputIter;

    fn into_iter(self) -> Self::IntoIter {
        RepairInputIter {
            entries: self.entries.into_iter(),
            _memory: self.memory,
        }
    }
}

#[cfg(test)]
mod tests;
