use std::time::Duration;

use datafusion::arrow::array::{Array, Int32Array};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use lance::io::ObjectStoreRegistry;

use super::*;
use crate::scales::exec::written_output;
use crate::scales::indexed::{PartitionIndex, WrittenPartitions, ENTRY_BYTES, HEADER_BYTES};
use crate::scales::storage::{AttemptId, ObjectCompression, ScalesStorage};

fn pool(limit: usize) -> Arc<dyn MemoryPool> {
    Arc::new(GreedyMemoryPool::new(limit))
}

fn objects() -> Vec<PartitionObject> {
    ["", "data/quoted\"\\\n\0中文.arrow"]
        .into_iter()
        .map(|path| PartitionObject {
            path: path.into(),
            bytes: 8,
            rows: 1,
            batches: 1,
            index: None,
        })
        .collect()
}

fn exhausted_error(error: DataFusionError) {
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::ResourcesExhausted,
        "{error}"
    );
}

fn buffers(batch: &RecordBatch) -> Vec<Buffer> {
    batch
        .columns()
        .iter()
        .flat_map(|column| {
            let data = column.to_data();
            let mut buffers = data.buffers().to_vec();
            if let Some(nulls) = data.nulls() {
                buffers.push(nulls.buffer().clone());
            }
            buffers
        })
        .collect()
}

#[test]
fn worker_report_refuses_unadmitted_buffers_and_releases_errors() {
    let mut objects = objects();
    objects[1].path = "large".repeat(16 * 1024);
    for limit in [0, METADATA_BYTES - 1, 64 * 1024] {
        let memory = pool(limit);
        exhausted_error(
            written_batch(&objects, TaskMeasurements::default(), None, &memory).unwrap_err(),
        );
        assert_eq!(memory.reserved(), 0);
    }
}

#[test]
fn worker_report_preserves_empty_null_and_measurement_encodings() {
    let memory = pool(64 * 1024);
    let empty = written_batch(&[], TaskMeasurements::default(), None, &memory).unwrap();
    assert_eq!(empty.schema(), written_schema());
    assert_eq!(empty.num_rows(), 0);
    assert!(written_output(std::slice::from_ref(&empty))
        .unwrap()
        .partitions
        .is_empty());
    drop(empty);
    assert_eq!(memory.reserved(), 0);

    let objects = objects();
    for measurements in [
        TaskMeasurements::default(),
        TaskMeasurements {
            compute_nanos: Some(u64::MAX),
            spill_bytes: Some(0),
            truncated: false,
        },
        TaskMeasurements {
            compute_nanos: Some(7),
            spill_bytes: None,
            truncated: false,
        },
        TaskMeasurements {
            compute_nanos: None,
            spill_bytes: None,
            truncated: true,
        },
    ] {
        let batch = written_batch(&objects, measurements, None, &memory).unwrap();
        assert_eq!(batch.schema(), written_schema());
        assert_eq!(batch.column(5).null_count(), objects.len());
        let decoded = written_output(std::slice::from_ref(&batch)).unwrap();
        assert_eq!(decoded.partitions, objects);
        assert_eq!(decoded.measurements, measurements);
        drop(batch);
        assert_eq!(memory.reserved(), 0);
    }
}

#[test]
fn worker_report_preserves_indexed_metadata_and_escaped_json() {
    let memory = pool(64 * 1024);
    let objects: Vec<_> = (0..3)
        .map(|partition| {
            let nonempty = partition != 1;
            PartitionObject {
                path: "data/中文\".arrow".into(),
                bytes: if nonempty { 8 } else { 0 },
                rows: u64::from(nonempty),
                batches: u64::from(nonempty),
                index: Some(PartitionIndex {
                    path: "index/\"\\\n\0中文.index".into(),
                    bytes: (HEADER_BYTES + 2 * ENTRY_BYTES) as u64,
                    sha256: [255; 32],
                    data_bytes: 16,
                    partition,
                    partitions: 3,
                }),
            }
        })
        .collect();
    let measurements = TaskMeasurements {
        compute_nanos: Some(123),
        spill_bytes: Some(456),
        truncated: false,
    };
    let batch = written_batch(&objects, measurements, None, &memory).unwrap();
    let indexes = batch
        .column(5)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for (row, object) in objects.iter().enumerate() {
        assert_eq!(
            indexes.value(row),
            serde_json::to_string(object.index.as_ref().unwrap()).unwrap()
        );
    }
    let decoded = written_output(std::slice::from_ref(&batch)).unwrap();
    assert_eq!(decoded.partitions, objects);
    assert_eq!(decoded.measurements, measurements);
    drop(batch);
    assert_eq!(memory.reserved(), 0);
}

#[test]
fn worker_report_slices_and_clones_keep_one_charge() {
    let memory = pool(64 * 1024);
    let batch = written_batch(&objects(), TaskMeasurements::default(), None, &memory).unwrap();
    let charge = memory.reserved();
    assert!(charge >= batch.get_array_memory_size());
    let cloned = batch.clone();
    let sliced = batch.slice(1, 1);
    let array = sliced.column(1).slice(0, 1);
    let buffer = array.to_data().buffers()[1].clone();
    drop((batch, cloned, sliced));
    assert_eq!(memory.reserved(), charge);
    assert_eq!(
        array
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .value(0),
        objects()[1].path
    );
    drop(array);
    assert_eq!(memory.reserved(), charge);
    assert!(!buffer.is_empty());
    drop(buffer);
    assert_eq!(memory.reserved(), 0);
}

#[test]
fn worker_report_each_backing_and_null_buffer_retains_the_charge() {
    let memory = pool(64 * 1024);
    let mut objects = objects();
    // Both NULL and present index values exercise the independent validity
    // buffer; report-shape validation still belongs to the existing decoder.
    objects[1].index = Some(PartitionIndex {
        path: "index".into(),
        bytes: HEADER_BYTES as u64,
        sha256: [17; 32],
        data_bytes: 0,
        partition: 1,
        partitions: 2,
    });
    let batch = written_batch(&objects, TaskMeasurements::default(), None, &memory).unwrap();
    let count = buffers(&batch).len();
    assert!(count >= 14);
    drop(batch);
    assert_eq!(memory.reserved(), 0);
    for index in 0..count {
        let batch = written_batch(&objects, TaskMeasurements::default(), None, &memory).unwrap();
        let charge = memory.reserved();
        let mut backing = buffers(&batch);
        let retained = backing.swap_remove(index);
        drop((batch, backing));
        assert_eq!(memory.reserved(), charge, "buffer {index}");
        drop(retained);
        assert_eq!(memory.reserved(), 0, "buffer {index}");
    }
}

#[test]
fn worker_report_shared_budget_refusal_preserves_live_reports() {
    const LIMIT: usize = 128 * 1024;
    let memory = pool(LIMIT);
    let objects = objects();
    let first = written_batch(&objects, TaskMeasurements::default(), None, &memory).unwrap();
    let charge = memory.reserved();
    let other = MemoryConsumer::new("OtherTask").register(&memory);
    other.try_grow(LIMIT - charge - 1).unwrap();
    exhausted_error(
        written_batch(&objects, TaskMeasurements::default(), None, &memory).unwrap_err(),
    );
    assert_eq!(memory.reserved(), LIMIT - 1);
    assert_eq!(
        written_output(std::slice::from_ref(&first))
            .unwrap()
            .partitions,
        objects
    );
    drop(other);
    let second = written_batch(&objects, TaskMeasurements::default(), None, &memory).unwrap();
    assert_eq!(memory.reserved(), charge * 2);
    drop(first);
    assert_eq!(memory.reserved(), charge);
    drop(second);
    assert_eq!(memory.reserved(), 0);
}

#[test]
fn worker_report_rejects_offset_and_shape_overflow() {
    for (rows, paths, indexes) in [
        (1, i32::MAX as usize + 1, 0),
        (1, 0, i32::MAX as usize + 1),
        (MAX_OUTPUT_PARTITIONS + 1, 0, 0),
        (usize::MAX, usize::MAX, usize::MAX),
    ] {
        exhausted_error(Layout::new(rows, paths, indexes, 0).unwrap_err());
    }
    let mut encoded = EncodedSize {
        bytes: i32::MAX as usize,
        overflow: false,
    };
    assert!(encoded.write_all(b"x").is_err());
    assert!(encoded.overflow);
    assert_eq!(encoded.bytes, i32::MAX as usize);
}

async fn write(
    memory: &Arc<dyn MemoryPool>,
) -> (tempfile::TempDir, ScalesStorage, WrittenPartitions) {
    let dir = tempfile::tempdir().unwrap();
    let storage = ScalesStorage::open(
        Arc::new(ObjectStoreRegistry::default()),
        dir.path().to_str().unwrap(),
        None,
    )
    .await
    .unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new("i", DataType::Int32, true)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![Some(1), None, Some(3)]))],
    )
    .unwrap();
    let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        Arc::clone(&schema),
        futures::stream::iter([Ok(batch)]),
    ));
    let written = storage
        .write_indexed_with_budget(
            &AttemptId {
                query: "worker-report".into(),
                stage: 1,
                task: 0,
                attempt: 0,
            },
            schema,
            vec![stream],
            ObjectCompression::None,
            Arc::clone(memory),
            None,
        )
        .await
        .unwrap();
    (dir, storage, written)
}

#[tokio::test]
async fn worker_report_writer_metadata_survives_refusal_and_conversion() {
    const LIMIT: usize = 32 * 1024 * 1024;
    let memory = pool(LIMIT);
    let (_dir, storage, objects) = write(&memory).await;
    let metadata = memory.reserved();
    assert!(metadata > 0);
    let other = MemoryConsumer::new("OtherTask").register(&memory);
    other.try_grow(LIMIT - metadata - 1).unwrap();
    exhausted_error(
        written_batch(&objects, TaskMeasurements::default(), None, &memory).unwrap_err(),
    );
    assert_eq!(memory.reserved(), LIMIT - 1);
    assert_eq!(objects[0].rows, 3);
    drop(other);
    assert_eq!(memory.reserved(), metadata);
    let batch = written_batch(&objects, TaskMeasurements::default(), None, &memory).unwrap();
    let report_charge = memory.reserved() - metadata;
    assert!(report_charge >= batch.get_array_memory_size());
    assert_eq!(
        written_output(std::slice::from_ref(&batch))
            .unwrap()
            .partitions,
        objects.to_vec()
    );
    drop(objects);
    assert_eq!(memory.reserved(), report_charge);
    let retained = Arc::clone(batch.column(1));
    drop(batch);
    assert_eq!(memory.reserved(), report_charge);
    drop(retained);
    assert_eq!(memory.reserved(), 0);
    storage.remove_query("worker-report").await.unwrap();
}

#[tokio::test]
async fn worker_report_cancellation_drops_retained_report_state() {
    let memory = pool(64 * 1024);
    let batch = written_batch(&objects(), TaskMeasurements::default(), None, &memory).unwrap();
    let (ready, waiting) = tokio::sync::oneshot::channel();
    let task = tokio::spawn(async move {
        let retained = batch.slice(1, 1);
        ready.send(()).unwrap();
        std::future::pending::<()>().await;
        drop((batch, retained));
    });
    tokio::time::timeout(Duration::from_secs(5), waiting)
        .await
        .unwrap()
        .unwrap();
    assert!(memory.reserved() > 0);
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    assert_eq!(memory.reserved(), 0);
}

#[test]
fn worker_report_carries_samples_on_its_first_row() {
    let memory = pool(1 << 20);
    let samples = "{\"version\":2}";
    let batch = written_batch(
        &objects(),
        TaskMeasurements::default(),
        Some(samples),
        &memory,
    )
    .unwrap();
    let column = batch
        .column(9)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert!(column.is_valid(0) && column.is_null(1));
    assert_eq!(column.value(0), samples);
    let output = written_output(std::slice::from_ref(&batch)).unwrap();
    assert_eq!(output.series.as_deref(), Some(samples));
    assert!(!output.series_malformed);
    let unsampled = written_batch(&objects(), TaskMeasurements::default(), None, &memory).unwrap();
    assert_eq!(unsampled.column(9).null_count(), 2);
    let output = written_output(std::slice::from_ref(&unsampled)).unwrap();
    assert_eq!((output.series, output.series_malformed), (None, false));
    // Samples on several rows, or past their bound, are dropped as
    // malformed; the report stands.
    for column in [
        StringArray::from(vec![Some(samples), Some(samples)]),
        StringArray::from(vec![
            None,
            Some(" ".repeat(MAX_REPORTED_SAMPLE_BYTES + 1).as_str()),
        ]),
    ] {
        let mut columns = batch.columns().to_vec();
        columns[9] = Arc::new(column);
        let damaged = RecordBatch::try_new(written_schema(), columns).unwrap();
        let output = written_output(std::slice::from_ref(&damaged)).unwrap();
        assert_eq!((output.series, output.series_malformed), (None, true));
        assert_eq!(output.partitions, objects());
    }
    exhausted_error(Layout::new(1, 0, 0, MAX_REPORTED_SAMPLE_BYTES + 1).unwrap_err());
    // A report without rows has none to carry them.
    let empty = written_batch(&[], TaskMeasurements::default(), Some(samples), &memory).unwrap();
    assert_eq!(empty.num_rows(), 0);
}
