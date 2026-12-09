use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::stats::Precision;
use datafusion::physical_expr::Partitioning;
use datafusion::physical_plan::ExecutionPlan;
use lance::io::ObjectStoreRegistry;

use super::CommittedInputStatistics;
use crate::error::ErrorCode;
use crate::scales::{
    CommittedTask, ExchangeKind, MaterializedReadExec, PartitionIndex, PartitionObject,
    ScalesRuntime, StageManifest,
};

fn manifest(rows: &[&[u64]]) -> StageManifest {
    StageManifest {
        query: "statistics-owner.instance.query".into(),
        stage: 7,
        generation: 3,
        tasks: rows
            .iter()
            .enumerate()
            .map(|(task, rows)| CommittedTask {
                task,
                attempt: 2,
                worker: "worker".into(),
                partitions: rows
                    .iter()
                    .enumerate()
                    .map(|(partition, rows)| PartitionObject {
                        path: format!("task-{task}/part-{partition}"),
                        bytes: rows * 10,
                        rows: *rows,
                        batches: u64::from(*rows != 0),
                        index: None,
                    })
                    .collect(),
            })
            .collect(),
    }
}

fn reader(
    kind: ExchangeKind,
    input: Arc<StageManifest>,
    partitions: usize,
) -> MaterializedReadExec {
    MaterializedReadExec::decoded(
        kind,
        "memory://committed-statistics".into(),
        input,
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, true)])),
        Partitioning::UnknownPartitioning(partitions),
        Arc::new(ScalesRuntime::new(
            Arc::new(ObjectStoreRegistry::default()),
            None,
        )),
    )
}

fn expected(objects: usize, rows: u64, bytes: u64) -> CommittedInputStatistics {
    CommittedInputStatistics {
        stage: 7,
        generation: 3,
        partition_objects: objects,
        rows,
        encoded_data_bytes: bytes,
    }
}

#[test]
fn shuffle_statistics_follow_the_concrete_task_and_local_partition() {
    let node = reader(
        ExchangeKind::Shuffle,
        Arc::new(manifest(&[&[1, 2, 3, 4], &[10, 20, 30, 40]])),
        2,
    );
    for (task, partition, rows, bytes) in [
        (0, 0, 11, 110),
        (0, 1, 22, 220),
        (1, 0, 33, 330),
        (1, 1, 44, 440),
    ] {
        assert_eq!(
            node.committed_input_statistics(task, 2, partition).unwrap(),
            expected(2, rows, bytes)
        );
    }
    // The plan has no bound task identity. Its generic DataFusion cardinality
    // cannot truthfully describe every one of the selections above.
    for partition in [None, Some(0), Some(1)] {
        let statistics = node.partition_statistics(partition).unwrap();
        assert_eq!(statistics.num_rows, Precision::Absent);
        assert_eq!(statistics.total_byte_size, Precision::Absent);
    }
}

#[test]
fn broadcast_statistics_count_each_consumers_selected_replicas() {
    let node = reader(
        ExchangeKind::Broadcast,
        Arc::new(manifest(&[&[1, 2], &[10, 20, 30]])),
        2,
    );
    for (task, partition, rows, bytes) in [
        (0, 0, 11, 110),
        (0, 1, 22, 220),
        (1, 0, 31, 310),
        (1, 1, 12, 120),
        (2, 0, 21, 210),
        (2, 1, 32, 320),
    ] {
        assert_eq!(
            node.committed_input_statistics(task, 3, partition).unwrap(),
            expected(2, rows, bytes)
        );
    }
}

#[test]
fn coalesced_statistics_preserve_unequal_groups_and_empty_padding() {
    let node = reader(
        ExchangeKind::Coalesce,
        Arc::new(manifest(&[&[1, 2], &[3, 4], &[5, 6], &[7, 8], &[9, 10]])),
        4,
    );
    for (task, rows) in [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 0, 0]]
        .into_iter()
        .enumerate()
    {
        for (partition, rows) in rows.into_iter().enumerate() {
            assert_eq!(
                node.committed_input_statistics(task, 3, partition).unwrap(),
                expected(usize::from(rows != 0), rows, rows * 10)
            );
        }
    }
}

#[test]
fn empty_selections_differ_from_selected_zero_row_objects() {
    for kind in [
        ExchangeKind::Shuffle,
        ExchangeKind::Broadcast,
        ExchangeKind::Coalesce,
    ] {
        let node = reader(kind, Arc::new(manifest(&[])), 4);
        assert_eq!(
            node.committed_input_statistics(2, 3, 3).unwrap(),
            expected(0, 0, 0)
        );
    }
    let mut input = manifest(&[&[0], &[0]]);
    input.tasks[0].partitions[0].bytes = 7;
    input.tasks[1].partitions[0].bytes = 9;
    let node = reader(ExchangeKind::Shuffle, Arc::new(input), 1);
    assert_eq!(
        node.committed_input_statistics(0, 1, 0).unwrap(),
        expected(2, 0, 16)
    );
}

#[test]
fn indexed_statistics_count_selected_data_without_shared_file_or_index_bytes() {
    let mut input = manifest(&[&[5, 7]]);
    for (partition, object) in input.tasks[0].partitions.iter_mut().enumerate() {
        object.path = "shared-data".into();
        object.index = Some(PartitionIndex {
            path: "shared-index".into(),
            bytes: 900,
            sha256: [0; 32],
            data_bytes: 120,
            partition,
            partitions: 2,
        });
    }
    let node = reader(ExchangeKind::Shuffle, Arc::new(input), 1);
    assert_eq!(
        node.committed_input_statistics(0, 2, 0).unwrap(),
        expected(1, 5, 50)
    );
    assert_eq!(
        node.committed_input_statistics(1, 2, 0).unwrap(),
        expected(1, 7, 70)
    );
}

#[test]
fn statistics_reject_invalid_or_incomplete_partition_mapping() {
    let node = reader(ExchangeKind::Shuffle, Arc::new(manifest(&[&[1]])), 1);
    for (task, tasks, partition) in [(0, 0, 0), (1, 1, 0), (0, 1, 1)] {
        assert_eq!(
            node.committed_input_statistics(task, tasks, partition)
                .unwrap_err()
                .code,
            ErrorCode::Internal
        );
    }
    for kind in [ExchangeKind::Shuffle, ExchangeKind::Broadcast] {
        let node = reader(kind, Arc::new(manifest(&[&[1], &[]])), 1);
        assert!(node.committed_input_statistics(0, 1, 0).is_err());
    }
}

#[test]
fn statistics_reject_row_and_encoded_byte_overflow() {
    let mut input = manifest(&[&[0], &[1]]);
    input.tasks[0].partitions[0].rows = u64::MAX;
    let node = reader(ExchangeKind::Shuffle, Arc::new(input), 1);
    let error = node.committed_input_statistics(0, 1, 0).unwrap_err();
    assert_eq!(error.code, ErrorCode::Internal);
    assert!(error.message.contains("rows overflow"));

    let mut input = manifest(&[&[0], &[1]]);
    input.tasks[0].partitions[0].bytes = u64::MAX;
    let node = reader(ExchangeKind::Shuffle, Arc::new(input), 1);
    let error = node.committed_input_statistics(0, 1, 0).unwrap_err();
    assert_eq!(error.code, ErrorCode::Internal);
    assert!(error.message.contains("encoded data bytes overflow"));
}

#[test]
fn retained_reader_statistics_stay_with_their_committed_generation() {
    let mut input = Arc::new(manifest(&[&[1]]));
    let old = reader(ExchangeKind::Shuffle, Arc::clone(&input), 1);
    let replacement = Arc::make_mut(&mut input);
    replacement.generation = 4;
    replacement.tasks[0].attempt = 3;
    replacement.tasks[0].partitions[0].rows = 9;
    replacement.tasks[0].partitions[0].bytes = 90;
    let new = reader(ExchangeKind::Shuffle, input, 1);
    assert_eq!(
        old.committed_input_statistics(0, 1, 0).unwrap(),
        expected(1, 1, 10)
    );
    let mut replacement = expected(1, 9, 90);
    replacement.generation = 4;
    assert_eq!(
        new.committed_input_statistics(0, 1, 0).unwrap(),
        replacement
    );
    assert_eq!(old.input().tasks[0].attempt, 2);
    assert_eq!(new.input().tasks[0].attempt, 3);
}
