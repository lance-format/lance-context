//! Complete, disjoint assignment of Lance fragments to tasks and partitions.
//!
//! Fragment assignment balances estimated work only. It never implies that a
//! partition holds particular SQL key values: Lance scans report unknown
//! partitioning, so relational operators above them still repartition as
//! their semantics require.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashSet};

use lance_table::format::Fragment;

/// Estimated work for one fragment of a bound dataset version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentWork {
    pub id: u64,
    /// Live rows (physical rows minus deletions), when the manifest records them.
    pub rows: Option<u64>,
    /// Estimated stored bytes of the projected columns, when file sizes are known.
    pub bytes: Option<u64>,
}

impl FragmentWork {
    /// Estimate the work of scanning `fragment`.
    ///
    /// `projected_fields` restricts the byte estimate to data files' share of
    /// the projected field ids; `None` counts every field. A data file's bytes
    /// are apportioned by field count, which is an estimate rather than the
    /// exact column size.
    pub fn of(fragment: &Fragment, projected_fields: Option<&HashSet<i32>>) -> Self {
        let rows = fragment.num_rows().map(|rows| rows as u64);
        let mut bytes = Some(0u64);
        for file in &fragment.files {
            let Some(size) = file.file_size_bytes.get() else {
                bytes = None;
                break;
            };
            let size = u64::from(size);
            let share = match projected_fields {
                None => size,
                Some(projected) => {
                    let total = file.fields.iter().filter(|id| **id >= 0).count() as u64;
                    let selected = file
                        .fields
                        .iter()
                        .filter(|id| projected.contains(id))
                        .count() as u64;
                    // A data file without user fields contributes nothing.
                    size.saturating_mul(selected)
                        .checked_div(total)
                        .unwrap_or(0)
                }
            };
            bytes = bytes.map(|b| b.saturating_add(share));
        }
        Self {
            id: fragment.id,
            rows,
            bytes,
        }
    }
}

/// Relative weight used for balancing: bytes when every fragment has a byte
/// estimate, else rows when every fragment has a row count, else equal weights.
fn weights(fragments: &[FragmentWork]) -> Vec<u64> {
    if fragments.iter().all(|f| f.bytes.is_some()) {
        fragments
            .iter()
            .map(|f| f.bytes.unwrap_or(0).max(1))
            .collect()
    } else if fragments.iter().all(|f| f.rows.is_some()) {
        fragments
            .iter()
            .map(|f| f.rows.unwrap_or(0).max(1))
            .collect()
    } else {
        vec![1; fragments.len()]
    }
}

/// Assign `fragments` to exactly `groups` disjoint groups that together cover
/// every fragment once.
///
/// Uses greedy longest-processing-time assignment on the estimated weights, so
/// a single oversized fragment can still dominate one group; fragments are the
/// unit of assignment. Ties break by fragment id and group index, so the result
/// is deterministic. Groups can be empty when there are fewer fragments than
/// groups; every group lists its fragment ids in ascending order.
pub fn split_fragments(fragments: &[FragmentWork], groups: usize) -> Vec<Vec<u64>> {
    let groups = groups.max(1);
    let mut result = vec![Vec::new(); groups];
    if fragments.is_empty() {
        return result;
    }
    let weights = weights(fragments);
    let mut order: Vec<usize> = (0..fragments.len()).collect();
    order.sort_by(|a, b| {
        weights[*b]
            .cmp(&weights[*a])
            .then(fragments[*a].id.cmp(&fragments[*b].id))
    });
    // Min-heap on (load, group index).
    let mut heap: BinaryHeap<Reverse<(u128, usize)>> =
        (0..groups).map(|group| Reverse((0u128, group))).collect();
    for index in order {
        let Reverse((load, group)) = heap.pop().expect("at least one group");
        result[group].push(fragments[index].id);
        heap.push(Reverse((load + weights[index] as u128, group)));
    }
    for group in &mut result {
        group.sort_unstable();
    }
    result
}

/// Assign fragments to `tasks` tasks, each with exactly `partitions` local
/// partitions. Every (task, partition) slot is disjoint and the slots together
/// cover every fragment once.
pub fn split_for_tasks(
    fragments: &[FragmentWork],
    tasks: usize,
    partitions: usize,
) -> Vec<Vec<Vec<u64>>> {
    let by_task = split_fragments(fragments, tasks);
    by_task
        .into_iter()
        .map(|ids| {
            let ids: HashSet<u64> = ids.into_iter().collect();
            let subset: Vec<FragmentWork> = fragments
                .iter()
                .filter(|f| ids.contains(&f.id))
                .copied()
                .collect();
            split_fragments(&subset, partitions)
        })
        .collect()
}

/// Check that `groups` cover `expected` exactly once each.
pub fn verify_disjoint_cover<'a>(
    expected: impl IntoIterator<Item = u64>,
    groups: impl IntoIterator<Item = &'a Vec<u64>>,
) -> Result<(), String> {
    let expected: BTreeSet<u64> = expected.into_iter().collect();
    let mut seen = BTreeSet::new();
    for id in groups.into_iter().flatten() {
        if !expected.contains(id) {
            return Err(format!("fragment {id} is not part of the scanned version"));
        }
        if !seen.insert(*id) {
            return Err(format!("fragment {id} is assigned more than once"));
        }
    }
    if let Some(missing) = expected.difference(&seen).next() {
        return Err(format!("fragment {missing} is not assigned"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn work(id: u64, bytes: Option<u64>, rows: Option<u64>) -> FragmentWork {
        FragmentWork { id, rows, bytes }
    }

    #[test]
    fn covers_every_fragment_once() {
        let fragments: Vec<_> = (0..37)
            .map(|id| work(id, Some(1 + (id * 7919) % 101), Some(10)))
            .collect();
        for groups in [1, 2, 3, 7, 36, 37, 40, 64] {
            let split = split_fragments(&fragments, groups);
            assert_eq!(split.len(), groups);
            verify_disjoint_cover(fragments.iter().map(|f| f.id), &split).unwrap();
        }
    }

    #[test]
    fn task_and_partition_slots_cover_every_fragment_once() {
        let fragments: Vec<_> = (0..23).map(|id| work(id * 3, Some(id + 1), None)).collect();
        for (tasks, partitions) in [(1, 1), (2, 4), (3, 3), (5, 8), (30, 2)] {
            let split = split_for_tasks(&fragments, tasks, partitions);
            assert_eq!(split.len(), tasks);
            assert!(split.iter().all(|task| task.len() == partitions));
            verify_disjoint_cover(fragments.iter().map(|f| f.id), split.iter().flatten()).unwrap();
        }
    }

    #[test]
    fn empty_input_yields_empty_groups() {
        let split = split_fragments(&[], 4);
        assert_eq!(split, vec![Vec::<u64>::new(); 4]);
        verify_disjoint_cover(std::iter::empty(), &split).unwrap();
        // Zero groups is treated as one.
        assert_eq!(split_fragments(&[], 0).len(), 1);
    }

    #[test]
    fn balances_by_bytes_and_is_deterministic() {
        let fragments = vec![
            work(1, Some(100), None),
            work(2, Some(60), None),
            work(3, Some(50), None),
            work(4, Some(40), None),
            work(5, Some(10), None),
        ];
        let split = split_fragments(&fragments, 2);
        assert_eq!(split, split_fragments(&fragments, 2));
        let load = |group: &Vec<u64>| -> u64 {
            group
                .iter()
                .map(|id| {
                    fragments
                        .iter()
                        .find(|f| f.id == *id)
                        .unwrap()
                        .bytes
                        .unwrap()
                })
                .sum()
        };
        let loads: Vec<u64> = split.iter().map(load).collect();
        assert_eq!(loads.iter().sum::<u64>(), 260);
        assert!(loads.iter().max().unwrap() - loads.iter().min().unwrap() <= 20);
    }

    #[test]
    fn falls_back_to_rows_then_equal_weights() {
        // One unknown size: balance by rows.
        let fragments = vec![
            work(1, None, Some(1_000)),
            work(2, Some(5), Some(10)),
            work(3, Some(5), Some(10)),
        ];
        let split = split_fragments(&fragments, 2);
        assert!(split.contains(&vec![1]));
        // Unknown rows and sizes: round-robin-like equal weights.
        let unknown: Vec<_> = (0..6).map(|id| work(id, None, None)).collect();
        let split = split_fragments(&unknown, 3);
        assert!(split.iter().all(|group| group.len() == 2));
    }

    #[test]
    fn detects_gaps_duplicates_and_foreign_fragments() {
        assert!(verify_disjoint_cover([1, 2, 3], &[vec![1, 2]]).is_err());
        assert!(verify_disjoint_cover([1, 2], &[vec![1, 2], vec![2]]).is_err());
        assert!(verify_disjoint_cover([1, 2], &[vec![1, 2, 9]]).is_err());
        assert!(verify_disjoint_cover([1, 2], &[vec![2], vec![1]]).is_ok());
    }
}
