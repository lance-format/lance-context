//! Adaptive grouping of a staged consumer's planned tasks.
//!
//! A post-shuffle stage planned for `planned` tasks can run as fewer tasks:
//! executing task `t` reads the shuffle partitions of the consecutive planned
//! tasks `range(t)`, for each of its local partitions. Hash buckets stay
//! disjoint across local partitions, and every shuffle input of the stage
//! uses the same groups, so joins and final aggregates keep per-key semantics.

use std::ops::Range;
use std::sync::Arc;

use crate::error::{ErrorCode, QueryError};

/// Consecutive groups of planned tasks: `boundaries[t]..boundaries[t + 1]`
/// for executing task `t`. Starts at 0, ends at the planned task count and
/// strictly increases, so every planned task belongs to exactly one group.
#[derive(Clone, PartialEq, Eq)]
pub struct TaskGroups {
    boundaries: Arc<[usize]>,
}

impl std::fmt::Debug for TaskGroups {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TaskGroups")
            .field("tasks", &self.tasks())
            .field("planned", &self.planned())
            .finish()
    }
}

impl TaskGroups {
    pub fn new(boundaries: Vec<usize>) -> Result<Self, QueryError> {
        let invalid = |detail: &str| {
            QueryError::new(
                ErrorCode::Internal,
                format!("invalid adaptive task groups {boundaries:?}: {detail}"),
            )
        };
        if boundaries.len() < 2 {
            return Err(invalid("at least one group is required"));
        }
        if boundaries[0] != 0 {
            return Err(invalid("the first group must start at planned task 0"));
        }
        if boundaries.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid(
                "groups must be non-empty and in planned task order",
            ));
        }
        Ok(Self {
            boundaries: boundaries.into(),
        })
    }

    /// Tasks that execute.
    pub fn tasks(&self) -> usize {
        self.boundaries.len() - 1
    }

    /// Tasks the distributed planner planned.
    pub fn planned(&self) -> usize {
        self.boundaries[self.boundaries.len() - 1]
    }

    /// The planned tasks executing task `task` covers.
    pub fn range(&self, task: usize) -> Option<Range<usize>> {
        (task < self.tasks()).then(|| self.boundaries[task]..self.boundaries[task + 1])
    }

    pub fn boundaries(&self) -> &[usize] {
        &self.boundaries
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_cover_every_planned_task_once() {
        let groups = TaskGroups::new(vec![0, 3, 4, 7]).unwrap();
        assert_eq!(groups.tasks(), 3);
        assert_eq!(groups.planned(), 7);
        let covered: Vec<usize> = (0..groups.tasks())
            .flat_map(|task| groups.range(task).unwrap())
            .collect();
        assert_eq!(covered, (0..7).collect::<Vec<_>>());
        assert_eq!(groups.range(3), None);
    }

    #[test]
    fn malformed_groups_are_rejected() {
        for boundaries in [vec![], vec![0], vec![1, 2], vec![0, 2, 2], vec![0, 3, 1]] {
            assert!(
                TaskGroups::new(boundaries.clone()).is_err(),
                "{boundaries:?}"
            );
        }
    }
}
