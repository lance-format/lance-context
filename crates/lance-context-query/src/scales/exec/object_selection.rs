//! Constant-size selection state over an immutable committed manifest.

use std::ops::{Deref, Range};

use super::{
    input_statistics, task_group, CommittedInputStatistics, ExchangeKind, PartitionObject,
    ProducerRanges, StageManifest, TaskGroups,
};
use crate::error::{ErrorCode, QueryError};
use crate::scales::ManifestInput;

/// How adaptive execution changed the tasks on either side of one read.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Adaptation<'a> {
    /// The planned consumer tasks each executing consumer task covers.
    pub groups: Option<&'a TaskGroups>,
    /// The producer's planned task count, when it ran as fewer tasks. A
    /// coalescing read keeps the partition layout of the planned count,
    /// which the boundary's partition count assumes.
    pub planned_producers: Option<usize>,
    /// The producers each consumer task reads, when split groups of the
    /// consumer split this input.
    pub producers: Option<&'a ProducerRanges>,
}

#[derive(Clone, Copy, Debug)]
enum Selection {
    /// `count` global indexes `index + k * stride`, each from the `producers`
    /// producers from `first` on (every producer unless a split task reads a
    /// range of them), in that order. One index unless adaptive task groups
    /// apply.
    Shuffle {
        index: usize,
        stride: usize,
        count: usize,
        first: usize,
        producers: usize,
    },
    Broadcast {
        index: usize,
        producers: usize,
    },
    One {
        producer: usize,
        partition: usize,
    },
    Empty,
}

impl Selection {
    fn new(
        kind: ExchangeKind,
        input: &StageManifest,
        partitions: usize,
        task: usize,
        tasks: usize,
        partition: usize,
        adaptation: Adaptation<'_>,
    ) -> Result<Self, QueryError> {
        let groups = adaptation.groups;
        let damaged = |detail: String| {
            QueryError::new(
                ErrorCode::Internal,
                format!(
                    "stage {} cannot feed partition {partition} of task {task} of {tasks}: {detail}",
                    input.stage
                ),
            )
        };
        if task >= tasks || partition >= partitions {
            return Err(damaged(format!("{partitions} partitions per task")));
        }
        if groups.is_some_and(|groups| groups.tasks() != tasks) {
            return Err(damaged("adaptive task groups of another task count".into()));
        }
        let producers = &input.tasks;
        // A split task reads a range of this input's producers; the last
        // part of its group reads through the last producer, so the parts
        // together read every producer once.
        let range = match adaptation.producers {
            None => None,
            Some(_) if kind != ExchangeKind::Shuffle || groups.is_none() => {
                return Err(damaged(
                    "only shuffle reads of adaptive task groups read producer ranges".into(),
                ));
            }
            Some(ranges) => ranges.range(task).map(|range| {
                let last = groups
                    .and_then(|groups| groups.part(task))
                    .is_some_and(|(part, parts)| part + 1 == parts);
                if range.end > producers.len() || (last && range.end != producers.len()) {
                    Err(damaged(format!(
                        "a split task reads producers {range:?} of {}",
                        producers.len()
                    )))
                } else {
                    Ok(range.clone())
                }
            }),
        }
        .transpose()?;
        match kind {
            ExchangeKind::Shuffle | ExchangeKind::Broadcast => {
                // A broadcast replica is the same for every consumer task, so
                // adaptive groups only change which shuffle partitions a task
                // reads: those of every planned task in its group.
                let (first, count) = match (kind, groups) {
                    (ExchangeKind::Shuffle, Some(groups)) => {
                        let planned = groups.range(task).expect("task checked above");
                        (planned.start, planned.len())
                    }
                    _ => (task, 1),
                };
                let index = partitions
                    .checked_mul(first)
                    .and_then(|offset| offset.checked_add(partition))
                    .ok_or_else(|| damaged("partition mapping overflow".into()))?;
                let last = partitions
                    .checked_mul(count - 1)
                    .and_then(|offset| offset.checked_add(index))
                    .ok_or_else(|| damaged("partition mapping overflow".into()))?;
                // Validate every producer before exposing any read. A malformed
                // later producer must not become an apparently successful prefix.
                for producer in producers {
                    let written = producer.partitions.len();
                    match kind {
                        ExchangeKind::Shuffle if last >= written => {
                            return Err(damaged(format!(
                                "task {} wrote {written} partitions",
                                producer.task
                            )));
                        }
                        ExchangeKind::Broadcast if written == 0 => {
                            return Err(damaged(format!(
                                "task {} wrote no partitions",
                                producer.task
                            )));
                        }
                        _ => {}
                    }
                }
                let range = range.unwrap_or(0..producers.len());
                Ok(match kind {
                    ExchangeKind::Shuffle => Self::Shuffle {
                        index,
                        stride: partitions,
                        count,
                        first: range.start,
                        producers: range.len(),
                    },
                    _ => Self::Broadcast {
                        index,
                        producers: producers.len(),
                    },
                })
            }
            ExchangeKind::Coalesce if groups.is_some() => Err(damaged(
                "a coalesced input cannot be read by adaptive task groups".into(),
            )),
            ExchangeKind::Coalesce => {
                let input_tasks = producers.len();
                // The boundary's partitions assume the planned producer count;
                // a producer stage that ran as fewer tasks leaves the
                // partitions of its absent tasks empty.
                let planned = adaptation.planned_producers.unwrap_or(input_tasks);
                if planned < input_tasks {
                    return Err(damaged(format!(
                        "{input_tasks} producer tasks of {planned} planned"
                    )));
                }
                let per_task = partitions / planned.div_ceil(tasks).max(1);
                if per_task == 0 {
                    return Err(damaged(format!("{input_tasks} producer tasks")));
                }
                let group = task_group(input_tasks, task, tasks);
                let offset = partition / per_task;
                if offset >= group.len {
                    // Smaller groups retain the same padded empty partitions.
                    return Ok(Self::Empty);
                }
                let producer = group.start + offset;
                let local = partition % per_task;
                if local >= producers[producer].partitions.len() {
                    return Err(damaged(format!(
                        "task {} wrote {} partitions",
                        producers[producer].task,
                        producers[producer].partitions.len()
                    )));
                }
                Ok(Self::One {
                    producer,
                    partition: local,
                })
            }
        }
    }

    fn len(self) -> usize {
        match self {
            Self::Shuffle {
                producers, count, ..
            } => producers * count,
            Self::Broadcast { producers, .. } => producers,
            Self::One { .. } => 1,
            Self::Empty => 0,
        }
    }

    fn position(self, input: &StageManifest, position: usize) -> (usize, usize) {
        match self {
            Self::Shuffle {
                index,
                stride,
                first,
                producers,
                ..
            } => (
                first + position % producers,
                index + (position / producers) * stride,
            ),
            Self::Broadcast { index, .. } => {
                (position, index % input.tasks[position].partitions.len())
            }
            Self::One {
                producer,
                partition,
            } => (producer, partition),
            Self::Empty => unreachable!("an empty selection has no positions"),
        }
    }

    fn object(self, input: &StageManifest, position: usize) -> &PartitionObject {
        let (producer, partition) = self.position(input, position);
        &input.tasks[producer].partitions[partition]
    }
}

/// Compatibility callers may explicitly collect clones. Execution uses the
/// owned iterator below, which holds only the manifest and a position range.
pub(super) fn borrowed(
    kind: ExchangeKind,
    input: &StageManifest,
    partitions: usize,
    task: usize,
    tasks: usize,
    partition: usize,
) -> Result<impl ExactSizeIterator<Item = &PartitionObject>, QueryError> {
    let selection = Selection::new(
        kind,
        input,
        partitions,
        task,
        tasks,
        partition,
        Adaptation::default(),
    )?;
    Ok((0..selection.len()).map(move |position| selection.object(input, position)))
}

#[derive(Debug)]
pub(super) struct SelectedObjects {
    input: ManifestInput,
    selection: Selection,
    positions: Range<usize>,
}

impl SelectedObjects {
    /// [`Self::adapted`] for a stage running exactly its planned tasks.
    #[cfg(test)]
    pub(super) fn new(
        kind: ExchangeKind,
        input: impl Into<ManifestInput>,
        partitions: usize,
        task: usize,
        tasks: usize,
        partition: usize,
    ) -> Result<Self, QueryError> {
        Self::adapted(
            kind,
            input,
            partitions,
            task,
            tasks,
            partition,
            Adaptation::default(),
        )
    }

    /// Selects the objects one consumer task partition reads. `adaptation`
    /// describes a consumer or producer stage that runs as fewer tasks than
    /// planned; the default selects the planned layout.
    pub(super) fn adapted(
        kind: ExchangeKind,
        input: impl Into<ManifestInput>,
        partitions: usize,
        task: usize,
        tasks: usize,
        partition: usize,
        adaptation: Adaptation<'_>,
    ) -> Result<Self, QueryError> {
        let input = input.into();
        let selection =
            Selection::new(kind, &input, partitions, task, tasks, partition, adaptation)?;
        Ok(Self {
            input,
            selection,
            positions: 0..selection.len(),
        })
    }

    pub(super) fn borrowed(&self) -> impl ExactSizeIterator<Item = &PartitionObject> {
        self.positions
            .clone()
            .map(move |position| self.selection.object(&self.input, position))
    }

    pub(super) fn statistics(&self) -> Result<CommittedInputStatistics, QueryError> {
        input_statistics::summarize(self.input.stage, self.input.generation, self.borrowed())
    }

    /// The producer and encoded data bytes of each selected object.
    pub(super) fn producer_bytes(&self) -> impl Iterator<Item = (usize, u64)> + '_ {
        self.positions.clone().map(move |position| {
            let (producer, partition) = self.selection.position(&self.input, position);
            (
                producer,
                self.input.tasks[producer].partitions[partition].bytes,
            )
        })
    }
}

impl Iterator for SelectedObjects {
    type Item = SelectedObject;

    fn next(&mut self) -> Option<Self::Item> {
        let position = self.positions.next()?;
        let (producer, partition) = self.selection.position(&self.input, position);
        Some(SelectedObject {
            input: self.input.clone(),
            producer,
            partition,
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.positions.size_hint()
    }
}

impl ExactSizeIterator for SelectedObjects {}
impl std::iter::FusedIterator for SelectedObjects {}

/// One active read keeps its original metadata alive, including across retries.
/// Advancing or dropping the stream releases this reference without path copies.
pub(super) struct SelectedObject {
    input: ManifestInput,
    producer: usize,
    partition: usize,
}

impl Deref for SelectedObject {
    type Target = PartitionObject;

    fn deref(&self) -> &Self::Target {
        &self.input.tasks[self.producer].partitions[self.partition]
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    use super::*;
    use crate::scales::storage::CommittedTask;

    fn manifest(tasks: usize, partitions: usize) -> Arc<StageManifest> {
        Arc::new(StageManifest {
            query: "selected".into(),
            stage: 9,
            generation: 3,
            tasks: (0..tasks)
                .map(|task| CommittedTask {
                    task,
                    attempt: 2,
                    worker: "worker".into(),
                    partitions: (0..partitions)
                        .map(|partition| PartitionObject {
                            path: format!("selected/s9/t{task}/a2/p{partition}"),
                            bytes: 10,
                            rows: 1,
                            batches: 1,
                            index: None,
                        })
                        .collect(),
                })
                .collect(),
        })
    }

    #[test]
    fn large_fanout_keeps_original_metadata_and_only_current_read_ownership() {
        let input = manifest(4097, 2);
        let mut selected =
            SelectedObjects::new(ExchangeKind::Shuffle, Arc::clone(&input), 2, 0, 1, 1).unwrap();
        assert_eq!(selected.len(), 4097);
        assert_eq!(Arc::strong_count(&input), 2);
        for task in 0..4097 {
            let object = selected.next().unwrap();
            assert!(std::ptr::eq(&*object, &input.tasks[task].partitions[1]));
            assert_eq!(Arc::strong_count(&input), 3);
            assert_eq!(selected.len(), 4096 - task);
            drop(object);
            assert_eq!(Arc::strong_count(&input), 2);
        }
        assert!(selected.next().is_none());
        assert!(selected.next().is_none());
        drop(selected);
        assert_eq!(Arc::strong_count(&input), 1);
    }

    #[test]
    fn broadcast_coalesce_and_padding_preserve_owned_selection_order() {
        let input = manifest(5, 2);
        let selected =
            SelectedObjects::new(ExchangeKind::Broadcast, Arc::clone(&input), 2, 3, 4, 1).unwrap();
        assert_eq!(selected.len(), 5);
        for (task, object) in selected.enumerate() {
            assert!(std::ptr::eq(&*object, &input.tasks[task].partitions[1]));
        }
        for (task, expected) in [(0, vec![0, 1, 2]), (1, vec![3, 4])] {
            let mut observed = Vec::new();
            for partition in 0..6 {
                let selected = SelectedObjects::new(
                    ExchangeKind::Coalesce,
                    Arc::clone(&input),
                    6,
                    task,
                    2,
                    partition,
                )
                .unwrap();
                for object in selected {
                    observed.push((object.producer, object.partition));
                }
            }
            let expected: Vec<_> = expected
                .into_iter()
                .flat_map(|task| [(task, 0), (task, 1)])
                .collect();
            assert_eq!(observed, expected);
        }
        let empty = manifest(0, 0);
        for kind in [
            ExchangeKind::Shuffle,
            ExchangeKind::Broadcast,
            ExchangeKind::Coalesce,
        ] {
            assert_eq!(
                SelectedObjects::new(kind, Arc::clone(&empty), 1, 0, 1, 0)
                    .unwrap()
                    .len(),
                0
            );
        }
    }

    #[test]
    fn invalid_late_producers_and_overflow_fail_before_returning_a_selection() {
        let mut input = manifest(2, 2);
        Arc::get_mut(&mut input).unwrap().tasks[1]
            .partitions
            .clear();
        for kind in [ExchangeKind::Shuffle, ExchangeKind::Broadcast] {
            let error = SelectedObjects::new(kind, Arc::clone(&input), 2, 0, 1, 0).unwrap_err();
            assert_eq!(error.code, ErrorCode::Internal);
            assert!(error.message.contains("task 1 wrote"));
            assert_eq!(Arc::strong_count(&input), 1);
        }
        let input = manifest(2, 2);
        for (partitions, task, tasks, partition) in [
            (0, 0, 1, 0),
            (1, 0, 0, 0),
            (2, 1, 1, 0),
            (2, 0, 1, 2),
            (usize::MAX, 2, 3, 0),
        ] {
            for kind in [ExchangeKind::Shuffle, ExchangeKind::Broadcast] {
                assert_eq!(
                    SelectedObjects::new(
                        kind,
                        Arc::clone(&input),
                        partitions,
                        task,
                        tasks,
                        partition
                    )
                    .unwrap_err()
                    .code,
                    ErrorCode::Internal
                );
                assert_eq!(Arc::strong_count(&input), 1);
            }
        }
    }

    fn adapted(
        kind: ExchangeKind,
        input: &Arc<StageManifest>,
        partitions: usize,
        task: usize,
        tasks: usize,
        partition: usize,
        adaptation: Adaptation<'_>,
    ) -> Result<Vec<(usize, usize)>, QueryError> {
        Ok(SelectedObjects::adapted(
            kind,
            Arc::clone(input),
            partitions,
            task,
            tasks,
            partition,
            adaptation,
        )?
        .map(|object| (object.producer, object.partition))
        .collect())
    }

    #[test]
    fn grouped_shuffle_reads_every_planned_task_of_its_group() {
        // Four planned consumer tasks of two partitions run as two, covering
        // planned tasks 0..3 and 3..4; three producers wrote 4 * 2 partitions.
        let input = manifest(3, 8);
        let groups = TaskGroups::new(vec![0, 3, 4]).unwrap();
        let grouped = Adaptation {
            groups: Some(&groups),
            planned_producers: None,
            producers: None,
        };
        let read = |task, partition| {
            adapted(
                ExchangeKind::Shuffle,
                &input,
                2,
                task,
                2,
                partition,
                grouped,
            )
            .unwrap()
        };
        // Partition 1 of task 0: global partitions 1, 3 and 5 of every producer.
        assert_eq!(
            read(0, 1),
            [
                (0, 1),
                (1, 1),
                (2, 1),
                (0, 3),
                (1, 3),
                (2, 3),
                (0, 5),
                (1, 5),
                (2, 5)
            ]
        );
        assert_eq!(read(1, 0), [(0, 6), (1, 6), (2, 6)]);
        // Every committed partition is read once, by the partition of its
        // planned task's local index.
        let mut all: Vec<_> = (0..2)
            .flat_map(|task| (0..2).flat_map(move |partition| read(task, partition)))
            .collect();
        all.sort();
        let expected: Vec<_> = (0..3)
            .flat_map(|producer| (0..8).map(move |partition| (producer, partition)))
            .collect();
        assert_eq!(all, expected);
        let statistics = SelectedObjects::adapted(
            ExchangeKind::Shuffle,
            Arc::clone(&input),
            2,
            0,
            2,
            1,
            grouped,
        )
        .unwrap()
        .statistics()
        .unwrap();
        assert_eq!((statistics.partition_objects, statistics.rows), (9, 9));

        // A staged broadcast writes the reader's partitions once; every task
        // reads them whole whatever the groups.
        assert_eq!(
            adapted(
                ExchangeKind::Broadcast,
                &manifest(3, 2),
                2,
                1,
                2,
                1,
                grouped
            )
            .unwrap(),
            [(0, 1), (1, 1), (2, 1)]
        );
        // Groups of another task count, groups beyond what the producers
        // wrote and grouped coalescing reads are refused.
        for (input, tasks, kind) in [
            (manifest(3, 8), 3, ExchangeKind::Shuffle),
            (manifest(3, 6), 2, ExchangeKind::Shuffle),
            (manifest(3, 8), 2, ExchangeKind::Coalesce),
        ] {
            let error = adapted(kind, &input, 2, 1, tasks, 0, grouped).unwrap_err();
            assert_eq!(error.code, ErrorCode::Internal, "{error:?}");
        }
    }

    #[test]
    fn coalescing_reads_of_a_coalesced_producer_keep_the_planned_layout() {
        // A producer planned as five tasks of two partitions ran as two. The
        // head (one task) declares 2 * 5 partitions; the last six are empty.
        let input = manifest(2, 2);
        let coalesced = Adaptation {
            groups: None,
            planned_producers: Some(5),
            producers: None,
        };
        let head: Vec<_> = (0..10)
            .map(|partition| {
                adapted(
                    ExchangeKind::Coalesce,
                    &input,
                    10,
                    0,
                    1,
                    partition,
                    coalesced,
                )
                .unwrap()
            })
            .collect();
        assert_eq!(head[..4], [[(0, 0)], [(0, 1)], [(1, 0)], [(1, 1)]]);
        assert!(head[4..].iter().all(Vec::is_empty));
        // Two consumer tasks of 2 * ceil(5 / 2) partitions read one producer
        // task each.
        for (task, producer) in [(0, 0), (1, 1)] {
            let read: Vec<_> = (0..6)
                .flat_map(|partition| {
                    adapted(
                        ExchangeKind::Coalesce,
                        &input,
                        6,
                        task,
                        2,
                        partition,
                        coalesced,
                    )
                    .unwrap()
                })
                .collect();
            assert_eq!(read, [(producer, 0), (producer, 1)]);
        }
        // More committed producer tasks than planned is damage.
        let error = adapted(
            ExchangeKind::Coalesce,
            &manifest(3, 2),
            10,
            0,
            1,
            0,
            Adaptation {
                groups: None,
                planned_producers: Some(2),
                producers: None,
            },
        )
        .unwrap_err();
        assert!(
            error.message.contains("3 producer tasks of 2 planned"),
            "{error:?}"
        );
    }

    #[test]
    fn dropping_a_queue_retains_only_the_outstanding_reader_then_releases_it() {
        let input = manifest(4097, 1);
        let weak = Arc::downgrade(&input);
        let mut first =
            SelectedObjects::new(ExchangeKind::Shuffle, Arc::clone(&input), 1, 0, 1, 0).unwrap();
        let second =
            SelectedObjects::new(ExchangeKind::Shuffle, Arc::clone(&input), 1, 0, 1, 0).unwrap();
        let reading = first.next().unwrap();
        drop(input);
        drop(first);
        assert_eq!(weak.strong_count(), 2);
        assert_eq!(second.len(), 4097);
        drop(second);
        assert_eq!(weak.strong_count(), 1);
        assert_eq!(reading.rows, 1);
        drop(reading);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn decoded_metadata_charge_survives_queue_drop_until_the_active_reader_ends() {
        let encoded = serde_json::to_string(&*manifest(1025, 1)).unwrap();
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
        let input = ManifestInput::decode(&encoded, &pool).unwrap();
        let retained = pool.reserved();
        assert!(retained > encoded.len());
        let mut queued = SelectedObjects::new(ExchangeKind::Shuffle, input, 1, 0, 1, 0).unwrap();
        let reading = queued.next().unwrap();
        drop(queued);
        assert_eq!(pool.reserved(), retained);
        assert_eq!(reading.rows, 1);
        drop(reading);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn split_tasks_read_consecutive_producer_ranges_of_the_split_input() {
        // Two planned consumer tasks of two partitions: planned task 0 runs
        // as two parts that split this input's four producers, planned task
        // 1 as one task reading every producer.
        let input = manifest(4, 4);
        let groups = TaskGroups::with_parts(vec![0, 1, 2], &[2, 1]).unwrap();
        let ranges = ProducerRanges::new(&groups, vec![Some(0..3), Some(3..4), None]).unwrap();
        let split = Adaptation {
            groups: Some(&groups),
            planned_producers: None,
            producers: Some(&ranges),
        };
        let read = |adaptation, task, partition| {
            adapted(
                ExchangeKind::Shuffle,
                &input,
                2,
                task,
                3,
                partition,
                adaptation,
            )
        };
        assert_eq!(read(split, 0, 1).unwrap(), [(0, 1), (1, 1), (2, 1)]);
        assert_eq!(read(split, 1, 1).unwrap(), [(3, 1)]);
        assert_eq!(read(split, 2, 0).unwrap(), [(0, 2), (1, 2), (2, 2), (3, 2)]);
        // The other inputs of a split task read every producer.
        let whole = Adaptation {
            producers: None,
            ..split
        };
        assert_eq!(read(whole, 1, 0).unwrap(), [(0, 0), (1, 0), (2, 0), (3, 0)]);
        // The last part reads through the last producer.
        let short = ProducerRanges::new(&groups, vec![Some(0..2), Some(2..3), None]).unwrap();
        let short = Adaptation {
            producers: Some(&short),
            ..split
        };
        let error = read(short, 1, 0).unwrap_err();
        assert!(
            error.to_string().contains("reads producers 2..3 of 4"),
            "{error}"
        );
        // Only shuffle reads of grouped consumers read producer ranges.
        assert!(adapted(ExchangeKind::Broadcast, &input, 2, 0, 3, 0, split).is_err());
        let ungrouped = Adaptation {
            groups: None,
            ..split
        };
        assert!(read(ungrouped, 0, 0).is_err());
    }
}
