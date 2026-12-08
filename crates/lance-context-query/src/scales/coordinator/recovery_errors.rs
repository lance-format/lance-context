//! Admit retained recovery diagnostics, including old/new buffer overlap.

use std::mem::size_of;

use crate::error::{ErrorCode, QueryError};
use crate::scales::metadata::{Allocation, MetadataBudget};

#[derive(Debug)]
pub(super) struct RecoveryErrors<'a> {
    errors: Vec<QueryError>,
    maximum: usize,
    budget: &'a MetadataBudget,
    // Drop messages and their container before releasing their reservation.
    memory: Allocation,
}

impl<'a> RecoveryErrors<'a> {
    pub(super) fn new(maximum: usize, budget: &'a MetadataBudget) -> Self {
        Self {
            errors: Vec::new(),
            maximum,
            budget,
            memory: budget.allocation(),
        }
    }

    pub(super) fn push(&mut self, error: QueryError) -> Result<(), QueryError> {
        if self.errors.len() == self.maximum {
            return Err(QueryError::new(
                ErrorCode::Internal,
                "more recovery errors than pending logical tasks",
            ));
        }
        // A task already constructed this error. Admit all of its retained
        // string capacity before adding it to the recovery wave; no copy or
        // truncation may discard a path used to identify damaged objects.
        let mut added = self.budget.allocation();
        added.grow(error.message.capacity())?;
        if self.errors.len() == self.errors.capacity() {
            let capacity = self
                .errors
                .capacity()
                .checked_mul(2)
                .unwrap_or(self.maximum)
                .max(1)
                .min(self.maximum);
            // Both buffers can exist while growing. Reserve the complete new
            // buffer before allocating it, keeping the old one charged until
            // its allocation is dropped. A refusal leaves prior errors intact.
            let mut replacement = added.vector::<QueryError>(capacity)?;
            self.memory.absorb(added)?;
            replacement.append(&mut self.errors);
            let previous = std::mem::replace(&mut self.errors, replacement);
            let released = previous.capacity() * size_of::<QueryError>();
            drop(previous);
            self.memory.shrink(released);
        } else {
            self.memory.absorb(added)?;
        }
        self.errors.push(error);
        Ok(())
    }

    pub(super) fn as_slice(&self) -> &[QueryError] {
        &self.errors
    }
}

#[cfg(test)]
mod tests;
