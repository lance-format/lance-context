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
    split_weighted(
        fragments,
        groups,
        weights(fragments).into_iter().map(u128::from).collect(),
    )
}

fn split_weighted(fragments: &[FragmentWork], groups: usize, weights: Vec<u128>) -> Vec<Vec<u64>> {
    let groups = groups.max(1);
    let mut result = vec![Vec::new(); groups];
    if fragments.is_empty() {
        return result;
    }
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
        heap.push(Reverse((load.saturating_add(weights[index]), group)));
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
    split_tasks(fragments, tasks, partitions, split_fragments)
}

/// Balance both projected bytes and pre-filter live rows against explicit work
/// targets. Rows are a CPU-work proxy, not a measured cost or a hard per-task
/// bound: an indivisible fragment may exceed either target. Missing estimates
/// retain the ordinary bytes/rows/equal fallback without inventing statistics.
pub fn split_for_tasks_with_work_targets(
    fragments: &[FragmentWork],
    tasks: usize,
    partitions: usize,
    bytes_per_task: usize,
    cpu_rows_per_task: usize,
) -> Vec<Vec<Vec<u64>>> {
    split_tasks(fragments, tasks, partitions, |fragments, groups| {
        let weights = if cpu_rows_per_task > 0
            && fragments
                .iter()
                .all(|f| f.bytes.is_some() && f.rows.is_some())
        {
            fragments
                .iter()
                .map(|f| {
                    // A common denominator avoids rounding away small fragments.
                    (u128::from(f.bytes.unwrap_or(0)) * cpu_rows_per_task as u128)
                        .max(u128::from(f.rows.unwrap_or(0)) * bytes_per_task.max(1) as u128)
                        .max(1)
                })
                .collect()
        } else {
            weights(fragments).into_iter().map(u128::from).collect()
        };
        split_weighted(fragments, groups, weights)
    })
}

fn split_tasks(
    fragments: &[FragmentWork],
    tasks: usize,
    partitions: usize,
    split: impl Fn(&[FragmentWork], usize) -> Vec<Vec<u64>>,
) -> Vec<Vec<Vec<u64>>> {
    let by_task = split(fragments, tasks);
    by_task
        .into_iter()
        .map(|ids| {
            let ids: HashSet<u64> = ids.into_iter().collect();
            let subset: Vec<FragmentWork> = fragments
                .iter()
                .filter(|f| ids.contains(&f.id))
                .copied()
                .collect();
            split(&subset, partitions)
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
    fn work_targets_balance_row_skew_that_equal_bytes_cannot_show() {
        let fragments = vec![
            work(1, Some(100), Some(10_000)),
            work(2, Some(100), Some(1)),
            work(3, Some(100), Some(10_000)),
            work(4, Some(100), Some(1)),
        ];
        let byte_only = split_for_tasks(&fragments, 2, 1);
        let balanced = split_for_tasks_with_work_targets(&fragments, 2, 1, 1_000, 1_000);
        let rows = |tasks: &[Vec<Vec<u64>>]| -> Vec<u64> {
            tasks
                .iter()
                .map(|task| {
                    task.iter()
                        .flatten()
                        .map(|id| {
                            fragments
                                .iter()
                                .find(|f| f.id == *id)
                                .unwrap()
                                .rows
                                .unwrap()
                        })
                        .sum()
                })
                .collect()
        };
        assert_eq!(rows(&byte_only), vec![20_000, 2]);
        assert_eq!(rows(&balanced), vec![10_001, 10_001]);
        verify_disjoint_cover(fragments.iter().map(|f| f.id), balanced.iter().flatten()).unwrap();
        let mut reversed = fragments.clone();
        reversed.reverse();
        assert_eq!(
            balanced,
            split_for_tasks_with_work_targets(&reversed, 2, 1, 1_000, 1_000),
        );
    }

    #[test]
    fn work_targets_keep_default_and_missing_statistics_fallbacks() {
        let cases = [
            vec![work(0, Some(80), Some(1)), work(1, Some(2), Some(100))],
            vec![work(0, None, Some(80)), work(1, Some(2), Some(1))],
            vec![work(0, Some(80), None), work(1, Some(2), Some(1))],
            vec![work(0, None, None), work(1, Some(2), Some(1))],
        ];
        for fragments in cases {
            let original = split_for_tasks(&fragments, 3, 2);
            assert_eq!(
                split_for_tasks_with_work_targets(&fragments, 3, 2, 10, 0),
                original,
            );
            if fragments
                .iter()
                .any(|f| f.bytes.is_none() || f.rows.is_none())
            {
                assert_eq!(
                    split_for_tasks_with_work_targets(&fragments, 3, 2, 10, 1),
                    original,
                );
            }
        }
    }

    #[test]
    fn work_targets_cover_empty_oversized_and_extreme_fragments() {
        let fragments: Vec<_> = (0..7)
            .map(|id| work(id, Some(u64::MAX - id), Some(u64::MAX - id)))
            .collect();
        for (tasks, partitions) in [(0, 0), (1, 3), (3, 2), (10, 4)] {
            let split = split_for_tasks_with_work_targets(
                &fragments,
                tasks,
                partitions,
                usize::MAX,
                usize::MAX,
            );
            assert_eq!(split.len(), tasks.max(1));
            assert!(split.iter().all(|task| task.len() == partitions.max(1)));
            verify_disjoint_cover(fragments.iter().map(|f| f.id), split.iter().flatten()).unwrap();
        }
        let empty = split_for_tasks_with_work_targets(&[], 3, 2, 0, 1);
        assert_eq!(empty, vec![vec![Vec::<u64>::new(); 2]; 3]);
    }

    #[test]
    fn detects_gaps_duplicates_and_foreign_fragments() {
        assert!(verify_disjoint_cover([1, 2, 3], &[vec![1, 2]]).is_err());
        assert!(verify_disjoint_cover([1, 2], &[vec![1, 2], vec![2]]).is_err());
        assert!(verify_disjoint_cover([1, 2], &[vec![1, 2, 9]]).is_err());
        assert!(verify_disjoint_cover([1, 2], &[vec![2], vec![1]]).is_ok());
    }
}
