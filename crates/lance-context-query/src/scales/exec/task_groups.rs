//! Adaptive grouping and splitting of a staged consumer's planned tasks.
//!
//! A post-shuffle stage planned for `planned` tasks can run as other tasks:
//! executing task `t` reads the shuffle partitions of the consecutive planned
//! tasks `range(t)`, for each of its local partitions. Hash buckets stay
//! disjoint across local partitions, and every shuffle input of the stage
//! uses the same groups, so joins and final aggregates keep per-key semantics.
//!
//! A group of one skewed planned task can run as several executing tasks,
//! its parts. Each part reads the planned task's partitions of every input,
//! but from the input that the group splits only a consecutive range of its
//! producers ([`ProducerRanges`]): the parts together read every row of the
//! split input once, and every row of the other inputs once each.

use std::ops::Range;
use std::sync::Arc;

use crate::error::{ErrorCode, QueryError};

/// Consecutive groups of planned tasks: `boundaries[g]..boundaries[g + 1]`
/// for group `g`. Starts at 0, ends at the planned task count and strictly
/// increases, so every planned task belongs to exactly one group. A group
/// runs as one executing task, or one of a single planned task as several
/// (its parts); executing tasks follow the groups in order.
#[derive(Clone, PartialEq, Eq)]
pub struct TaskGroups {
    boundaries: Arc<[usize]>,
    /// First executing task of each group, then the executing task count;
    /// empty when every group runs as one task.
    starts: Arc<[usize]>,
}

impl std::fmt::Debug for TaskGroups {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TaskGroups")
            .field("tasks", &self.tasks())
            .field("planned", &self.planned())
            .field(
                "split_groups",
                &self.parts().filter(|parts| *parts > 1).count(),
            )
            .finish()
    }
}

fn invalid(what: &str, detail: &str) -> QueryError {
    QueryError::new(
        ErrorCode::Internal,
        format!("invalid adaptive task groups {what}: {detail}"),
    )
}

impl TaskGroups {
    pub fn new(boundaries: Vec<usize>) -> Result<Self, QueryError> {
        let what = format!("{boundaries:?}");
        if boundaries.len() < 2 {
            return Err(invalid(&what, "at least one group is required"));
        }
        if boundaries[0] != 0 {
            return Err(invalid(
                &what,
                "the first group must start at planned task 0",
            ));
        }
        if boundaries.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid(
                &what,
                "groups must be non-empty and in planned task order",
            ));
        }
        Ok(Self {
            boundaries: boundaries.into(),
            starts: Arc::from([]),
        })
    }

    /// Groups of which group `g` runs as `parts[g]` executing tasks; only a
    /// group of one planned task runs as more than one.
    pub fn with_parts(boundaries: Vec<usize>, parts: &[usize]) -> Result<Self, QueryError> {
        let what = format!("{boundaries:?} in parts {parts:?}");
        let groups = Self::new(boundaries)?;
        if parts.len() != groups.boundaries.len() - 1 {
            return Err(invalid(&what, "every group needs its part count"));
        }
        if parts.iter().all(|parts| *parts == 1) {
            return Ok(groups);
        }
        let mut starts = Vec::with_capacity(parts.len() + 1);
        let mut next = 0usize;
        for (group, count) in parts.iter().enumerate() {
            if *count == 0 {
                return Err(invalid(&what, "a group runs as at least one task"));
            }
            if *count > 1 && groups.boundaries[group + 1] - groups.boundaries[group] != 1 {
                return Err(invalid(
                    &what,
                    "only a group of one planned task runs as several tasks",
                ));
            }
            starts.push(next);
            next = next
                .checked_add(*count)
                .ok_or_else(|| invalid(&what, "executing task count overflow"))?;
        }
        starts.push(next);
        Ok(Self {
            boundaries: groups.boundaries,
            starts: starts.into(),
        })
    }

    /// Tasks that execute.
    pub fn tasks(&self) -> usize {
        match self.starts.last() {
            Some(tasks) => *tasks,
            None => self.boundaries.len() - 1,
        }
    }

    /// Tasks the distributed planner planned.
    pub fn planned(&self) -> usize {
        self.boundaries[self.boundaries.len() - 1]
    }

    /// The group executing task `task` belongs to.
    fn group(&self, task: usize) -> Option<usize> {
        if task >= self.tasks() {
            return None;
        }
        if self.starts.is_empty() {
            return Some(task);
        }
        // The last group whose first task is at most `task`.
        Some(self.starts.partition_point(|start| *start <= task) - 1)
    }

    /// The planned tasks executing task `task` covers.
    pub fn range(&self, task: usize) -> Option<Range<usize>> {
        self.group(task)
            .map(|group| self.boundaries[group]..self.boundaries[group + 1])
    }

    /// Which part of its group executing task `task` is, and how many parts
    /// the group has, when the group runs as more than one task.
    pub fn part(&self, task: usize) -> Option<(usize, usize)> {
        let group = self.group(task)?;
        let (start, end) = (*self.starts.get(group)?, *self.starts.get(group + 1)?);
        (end - start > 1).then_some((task - start, end - start))
    }

    pub fn boundaries(&self) -> &[usize] {
        &self.boundaries
    }

    /// The executing tasks of each group, in group order.
    pub fn parts(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        let groups = self.boundaries.len() - 1;
        (0..groups).map(|group| match self.starts.get(group..group + 2) {
            Some([start, end]) => end - start,
            _ => 1,
        })
    }

    /// Whether some group runs as more than one task.
    pub fn splits(&self) -> bool {
        !self.starts.is_empty()
    }
}

/// The producers of one input that each executing task of a consumer reads,
/// for an input that split groups split. The parts of such a group read
/// consecutive, non-empty producer ranges from producer 0 on, and the last
/// part's range ends at the input's producer count (which only its reader
/// knows); every other executing task reads every producer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProducerRanges {
    ranges: Arc<[Option<Range<usize>>]>,
}

impl ProducerRanges {
    pub fn new(groups: &TaskGroups, ranges: Vec<Option<Range<usize>>>) -> Result<Self, QueryError> {
        let what = format!("{ranges:?}");
        let invalid = |detail: &str| {
            QueryError::new(
                ErrorCode::Internal,
                format!("invalid adaptive producer ranges {what} of {groups:?}: {detail}"),
            )
        };
        if ranges.len() != groups.tasks() {
            return Err(invalid("every executing task needs its range"));
        }
        if ranges.iter().all(Option::is_none) {
            return Err(invalid("no task reads a range of producers"));
        }
        for (task, range) in ranges.iter().enumerate() {
            match (groups.part(task), range) {
                (None, None) => {}
                (None, Some(_)) => {
                    return Err(invalid("only the parts of a split group read ranges"));
                }
                // Each part of a group splits the same input, or none does.
                (Some((part, _)), range) => {
                    let previous = (part > 0).then(|| &ranges[task - 1]);
                    match (previous, range) {
                        (None | Some(None), None) => {}
                        (Some(Some(_)), None) | (Some(None), Some(_)) => {
                            return Err(invalid("a split group splits one input in every part"));
                        }
                        (previous, Some(range)) => {
                            let start = previous
                                .and_then(Option::as_ref)
                                .map_or(0, |previous| previous.end);
                            if range.start != start || range.is_empty() {
                                return Err(invalid(
                                    "the parts read consecutive non-empty ranges from producer 0",
                                ));
                            }
                        }
                    }
                }
            }
        }
        Ok(Self {
            ranges: ranges.into(),
        })
    }

    /// The producers executing task `task` reads, when not all of them.
    pub fn range(&self, task: usize) -> Option<&Range<usize>> {
        self.ranges.get(task)?.as_ref()
    }

    pub fn ranges(&self) -> &[Option<Range<usize>>] {
        &self.ranges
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

    #[test]
    fn split_groups_run_their_planned_task_as_several_parts() {
        // Planned tasks 0 and 1 grouped, task 2 split in three, task 3 alone.
        let groups = TaskGroups::with_parts(vec![0, 2, 3, 4], &[1, 3, 1]).unwrap();
        assert_eq!(groups.tasks(), 5);
        assert_eq!(groups.planned(), 4);
        assert!(groups.splits());
        let ranges: Vec<_> = (0..5).map(|task| groups.range(task).unwrap()).collect();
        assert_eq!(ranges, vec![0..2, 2..3, 2..3, 2..3, 3..4]);
        let parts: Vec<_> = (0..5).map(|task| groups.part(task)).collect();
        assert_eq!(
            parts,
            vec![None, Some((0, 3)), Some((1, 3)), Some((2, 3)), None]
        );
        assert_eq!(groups.range(5), None);
        assert_eq!(groups.part(5), None);
        assert_eq!(groups.parts().collect::<Vec<_>>(), vec![1, 3, 1]);
        // Groups of one part each are plain groups.
        let plain = TaskGroups::with_parts(vec![0, 2, 3], &[1, 1]).unwrap();
        assert_eq!(plain, TaskGroups::new(vec![0, 2, 3]).unwrap());
        assert!(!plain.splits());
        assert_eq!(plain.part(0), None);
    }

    #[test]
    fn malformed_parts_are_rejected() {
        for (boundaries, parts) in [
            (vec![0, 2, 3], vec![1]),
            (vec![0, 2, 3], vec![0, 1]),
            (vec![0, 2, 3], vec![2, 1]),
            (vec![0, 1, 1], vec![2, 1]),
        ] {
            assert!(
                TaskGroups::with_parts(boundaries.clone(), &parts).is_err(),
                "{boundaries:?} {parts:?}"
            );
        }
    }

    #[test]
    fn producer_ranges_split_one_input_in_every_part_of_a_group() {
        // Executing tasks 0 and 1 split planned task 0, task 2 runs planned
        // task 1, tasks 3 to 5 split planned task 2.
        let groups = TaskGroups::with_parts(vec![0, 1, 2, 3], &[2, 1, 3]).unwrap();
        let ranges = ProducerRanges::new(
            &groups,
            vec![Some(0..2), Some(2..4), None, None, None, None],
        )
        .unwrap();
        assert_eq!(ranges.range(1), Some(&(2..4)));
        assert_eq!(ranges.range(3), None);
        assert_eq!(ranges.range(6), None);
        for malformed in [
            // A task without its range.
            vec![Some(0..2), Some(2..4), None, None, None],
            // No task reads a range.
            vec![None, None, None, None, None, None],
            // A group splits one input in every part.
            vec![Some(0..2), None, None, None, None, None],
            vec![None, Some(0..2), None, None, None, None],
            // Consecutive non-empty ranges from producer 0.
            vec![Some(1..2), Some(2..4), None, None, None, None],
            vec![Some(0..2), Some(3..4), None, None, None, None],
            vec![Some(0..2), Some(2..2), None, None, None, None],
            // Only the parts of a split group read ranges.
            vec![Some(0..2), Some(2..4), Some(0..1), None, None, None],
        ] {
            assert!(
                ProducerRanges::new(&groups, malformed.clone()).is_err(),
                "{malformed:?}"
            );
        }
    }
}
