//! Constant-size selection state over an immutable committed manifest.

use std::ops::{Deref, Range};

use super::{
    input_statistics, task_group, CommittedInputStatistics, ExchangeKind, PartitionObject,
    StageManifest,
};
use crate::error::{ErrorCode, QueryError};
use crate::scales::ManifestInput;

#[derive(Clone, Copy, Debug)]
enum Selection {
    Shuffle { index: usize, producers: usize },
    Broadcast { index: usize, producers: usize },
    One { producer: usize, partition: usize },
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
    ) -> Result<Self, QueryError> {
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
        let producers = &input.tasks;
        match kind {
            ExchangeKind::Shuffle | ExchangeKind::Broadcast => {
                let index = partitions
                    .checked_mul(task)
                    .and_then(|offset| offset.checked_add(partition))
                    .ok_or_else(|| damaged("partition mapping overflow".into()))?;
                // Validate every producer before exposing any read. A malformed
                // later producer must not become an apparently successful prefix.
                for producer in producers {
                    let written = producer.partitions.len();
                    match kind {
                        ExchangeKind::Shuffle if index >= written => {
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
                Ok(match kind {
                    ExchangeKind::Shuffle => Self::Shuffle {
                        index,
                        producers: producers.len(),
                    },
                    _ => Self::Broadcast {
                        index,
                        producers: producers.len(),
                    },
                })
            }
            ExchangeKind::Coalesce => {
                let input_tasks = producers.len();
                let per_task = partitions / input_tasks.div_ceil(tasks).max(1);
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
            Self::Shuffle { producers, .. } | Self::Broadcast { producers, .. } => producers,
            Self::One { .. } => 1,
            Self::Empty => 0,
        }
    }

    fn position(self, input: &StageManifest, position: usize) -> (usize, usize) {
        match self {
            Self::Shuffle { index, .. } => (position, index),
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
    let selection = Selection::new(kind, input, partitions, task, tasks, partition)?;
    Ok((0..selection.len()).map(move |position| selection.object(input, position)))
}

#[derive(Debug)]
pub(super) struct SelectedObjects {
    input: ManifestInput,
    selection: Selection,
    positions: Range<usize>,
}

impl SelectedObjects {
    pub(super) fn new(
        kind: ExchangeKind,
        input: impl Into<ManifestInput>,
        partitions: usize,
        task: usize,
        tasks: usize,
        partition: usize,
    ) -> Result<Self, QueryError> {
        let input = input.into();
        let selection = Selection::new(kind, &input, partitions, task, tasks, partition)?;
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
}
