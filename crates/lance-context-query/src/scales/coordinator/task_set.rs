//! Fixed, admitted task membership for a stage's scheduling and recovery state.

use std::fmt;
use std::mem::size_of;
use std::sync::Arc;

use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};

use crate::error::{ErrorCode, QueryError};

pub(super) struct TaskSet {
    words: Vec<u64>,
    tasks: usize,
    len: usize,
    // Keep the reservation through moves, unions and recovery return values.
    // Each fallible clone admits its own independent buffer before copying.
    memory: MemoryReservation,
}

impl fmt::Debug for TaskSet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_set().entries(self.iter()).finish()
    }
}

impl TaskSet {
    pub(super) fn empty(tasks: usize, pool: &Arc<dyn MemoryPool>) -> Result<Self, QueryError> {
        Self::with_memory(tasks, MemoryConsumer::new("ScalesTaskSet").register(pool))
    }

    fn with_memory(tasks: usize, memory: MemoryReservation) -> Result<Self, QueryError> {
        let count = tasks.div_ceil(u64::BITS as usize);
        let required = count.checked_mul(size_of::<u64>()).ok_or_else(|| {
            QueryError::new(ErrorCode::ResourcesExhausted, "task set size overflow")
        })?;
        memory.try_grow(required).map_err(QueryError::from)?;
        let mut words = Vec::new();
        words.try_reserve_exact(count).map_err(|error| {
            QueryError::new(
                ErrorCode::ResourcesExhausted,
                format!("cannot allocate a task set: {error}"),
            )
        })?;
        let capacity = words
            .capacity()
            .checked_mul(size_of::<u64>())
            .ok_or_else(|| {
                QueryError::new(ErrorCode::ResourcesExhausted, "task set capacity overflow")
            })?;
        memory
            .try_grow(capacity - required)
            .map_err(QueryError::from)?;
        words.resize(count, 0);
        Ok(Self {
            words,
            tasks,
            len: 0,
            memory,
        })
    }

    pub(super) fn all(tasks: usize, pool: &Arc<dyn MemoryPool>) -> Result<Self, QueryError> {
        let mut set = Self::empty(tasks, pool)?;
        set.words.fill(u64::MAX);
        let tail = tasks % u64::BITS as usize;
        if tail != 0 {
            *set.words.last_mut().expect("a partial word exists") = (1u64 << tail) - 1;
        }
        set.len = tasks;
        Ok(set)
    }

    pub(super) fn try_clone(&self) -> Result<Self, QueryError> {
        let mut other = Self::with_memory(self.tasks, self.memory.new_empty())?;
        other.words.copy_from_slice(&self.words);
        other.len = self.len;
        Ok(other)
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn insert(&mut self, task: usize) -> Result<bool, QueryError> {
        if task >= self.tasks {
            return Err(QueryError::new(
                ErrorCode::Internal,
                format!("task {task} is outside this stage's {} tasks", self.tasks),
            ));
        }
        let mask = 1u64 << (task % u64::BITS as usize);
        let word = &mut self.words[task / u64::BITS as usize];
        let added = *word & mask == 0;
        *word |= mask;
        self.len += usize::from(added);
        Ok(added)
    }

    pub(super) fn union_with(&mut self, other: &Self) -> Result<(), QueryError> {
        if self.tasks != other.tasks {
            return Err(QueryError::new(
                ErrorCode::Internal,
                "cannot combine task sets with different stage sizes",
            ));
        }
        for (word, &added) in self.words.iter_mut().zip(&other.words) {
            self.len += (added & !*word).count_ones() as usize;
            *word |= added;
        }
        Ok(())
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(index, &word)| {
            let mut remaining = word;
            std::iter::from_fn(move || {
                if remaining == 0 {
                    return None;
                }
                let bit = remaining.trailing_zeros() as usize;
                remaining &= remaining - 1;
                Some(index * u64::BITS as usize + bit)
            })
        })
    }
}

#[cfg(test)]
mod tests;
