use std::sync::Arc;
use std::time::Duration;

use datafusion::arrow::array::{
    Array, ArrayRef, DictionaryArray, Float64Array, Int32Array, ListArray, StringArray,
};
use datafusion::arrow::datatypes::{DataType, Field, Int32Type, Schema, SchemaRef};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::common::collect;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt, TryStreamExt};
use lance::io::ObjectStoreRegistry;
use object_store::ObjectStoreExt;
use sha2::{Digest, Sha256};

use super::super::storage::{AttemptId, ObjectCompression, PartitionObject, ScalesStorage};
use super::{
    codec_bytes, frame_read_bytes, index_read_bytes, upload, Entry, Grouped, ShuffleConfig, Sink,
    ENTRY_BYTES, HEADER_BYTES, MAX_OUTPUT_PARTITIONS,
};
use crate::error::{ErrorCode, QueryError};

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new("i", DataType::Int32, true)]))
}

fn batch(values: Vec<Option<i32>>) -> RecordBatch {
    RecordBatch::try_new(schema(), vec![Arc::new(Int32Array::from(values))]).unwrap()
}

fn stream(schema: SchemaRef, batches: Vec<RecordBatch>) -> SendableRecordBatchStream {
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        futures::stream::iter(batches.into_iter().map(Ok)),
    ))
}

fn pool(limit: usize) -> Arc<dyn MemoryPool> {
    Arc::new(GreedyMemoryPool::new(limit))
}

fn attempt() -> AttemptId {
    AttemptId {
        query: "node.instance.query".into(),
        stage: 2,
        task: 1,
        attempt: 0,
    }
}

async fn storage(dir: &tempfile::TempDir) -> ScalesStorage {
    ScalesStorage::open(
        Arc::new(ObjectStoreRegistry::default()),
        dir.path().to_str().unwrap(),
        None,
    )
    .await
    .unwrap()
}

async fn write(
    storage: &ScalesStorage,
    schema: SchemaRef,
    batches: Vec<Vec<RecordBatch>>,
    compression: ObjectCompression,
    memory: Arc<dyn MemoryPool>,
) -> Vec<PartitionObject> {
    storage
        .write_indexed(
            &attempt(),
            Arc::clone(&schema),
            batches
                .into_iter()
                .map(|batches| stream(Arc::clone(&schema), batches))
                .collect(),
            compression,
            memory,
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn repeated_attempt_outputs_share_the_query_budget_and_keep_committed_bytes() {
    use crate::scales::quota::{OutputCharge, StorageBudgets};
    use crate::scales::storage::output_bytes;

    let reference_dir = tempfile::tempdir().unwrap();
    let reference = storage(&reference_dir).await;
    let rows = batch(vec![Some(1), None, Some(3)]);
    // Both data and index uploads reserve a part buffer and multipart metadata.
    // This test constrains output bytes, independently of encoder admission.
    let memory = pool(32 * 1024 * 1024);
    let objects = write(
        &reference,
        schema(),
        vec![vec![rows.clone()]],
        ObjectCompression::None,
        Arc::clone(&memory),
    )
    .await;
    let one_output = output_bytes(&objects);
    let limit = one_output * 2 - 1;

    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    let budgets = Arc::new(StorageBudgets::default());
    let registration = budgets.register(&attempt().query, limit).unwrap();
    let charge = OutputCharge::Local {
        registry: budgets,
        reference: registration.reference(url::Url::parse("http://127.0.0.1:1234").unwrap()),
    };
    let written = storage
        .write_indexed_with_budget(
            &attempt(),
            schema(),
            vec![stream(schema(), vec![rows.clone()])],
            ObjectCompression::None,
            Arc::clone(&memory),
            Some(charge.clone()),
        )
        .await
        .unwrap();
    assert_eq!(registration.budget().charged(), one_output);
    // Even another execution with the SAME attempt identity must be charged.
    let error = storage
        .write_indexed_with_budget(
            &attempt(),
            schema(),
            vec![stream(schema(), vec![rows])],
            ObjectCompression::None,
            Arc::clone(&memory),
            Some(charge),
        )
        .await
        .unwrap_err();
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::ResourcesExhausted
    );
    let files: Vec<_> = storage
        .store
        .inner
        .list(Some(&storage.root))
        .try_collect()
        .await
        .unwrap();
    let stored_bytes: u64 = files.iter().map(|file| file.size).sum();
    assert!(stored_bytes <= limit);
    assert_eq!(stored_bytes, registration.budget().charged());
    assert_eq!(written[0].rows, 3);
    assert!(storage
        .store
        .inner
        .head(&written[0].path.as_str().into())
        .await
        .is_ok());
    storage.remove_query(&attempt().query).await.unwrap();
    assert_eq!(registration.budget().charged(), stored_bytes);
    assert!(
        memory.reserved() > 0,
        "the worker still owns its report metadata"
    );
    drop(written);
    assert_eq!(memory.reserved(), 0);
}

#[tokio::test]
async fn manifest_publication_also_requires_query_output_capacity() {
    use crate::scales::quota::StorageBudgets;
    use crate::scales::StageManifest;

    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    let manifest = StageManifest {
        query: attempt().query,
        stage: 1,
        generation: 0,
        tasks: vec![],
    };
    let bytes = serde_json::to_vec(&manifest).unwrap().len() as u64;
    let budgets = Arc::new(StorageBudgets::default());
    let too_small = budgets.register(&manifest.query, bytes - 1).unwrap();
    let error = storage
        .commit_manifest_with_budget(&manifest, Some(too_small.budget()), None)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert!(storage
        .read_manifest(&manifest.query, 1, 0)
        .await
        .unwrap()
        .is_none());
    drop(too_small);
    let fits = budgets.register(&manifest.query, bytes).unwrap();
    assert!(storage
        .commit_manifest_with_budget(&manifest, Some(fits.budget()), None)
        .await
        .unwrap());
    assert_eq!(fits.budget().charged(), bytes);
    assert_eq!(
        storage.read_manifest(&manifest.query, 1, 0).await.unwrap(),
        Some(manifest)
    );
}

#[tokio::test]
async fn interleaved_and_empty_partitions_round_trip_with_two_objects() {
    let expected = vec![
        vec![
            batch(vec![Some(3), None, Some(1)]),
            batch(vec![Some(9), Some(4)]),
        ],
        vec![],
        vec![batch(vec![Some(8)]), batch(vec![Some(2), Some(2), None])],
        vec![batch(vec![])],
    ];
    for (compression, chunk) in [
        (ObjectCompression::None, 31),
        (ObjectCompression::Lz4, 97),
        (ObjectCompression::Zstd, 4096),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let storage = storage(&dir).await.with_chunk_sizes(64, chunk);
        let memory = pool(64 * 1024 * 1024);
        let objects = write(
            &storage,
            schema(),
            expected.clone(),
            compression,
            Arc::clone(&memory),
        )
        .await;
        assert_eq!(objects.len(), expected.len());
        assert_eq!(
            storage
                .stage_objects(&attempt().query, 2)
                .await
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            memory.reserved(),
            0,
            "successful upload released its working memory"
        );
        for (partition, object) in objects.iter().enumerate() {
            let read =
                collect(storage.read_partition_with_memory(object, schema(), Arc::clone(&memory)))
                    .await
                    .unwrap();
            let expected: Vec<_> = expected[partition]
                .iter()
                .filter(|batch| batch.num_rows() != 0)
                .cloned()
                .collect();
            assert_eq!(read, expected, "{compression:?}, partition {partition}");
            drop(read);
            assert_eq!(memory.reserved(), 0);
        }
    }
}

#[tokio::test]
async fn dictionaries_nested_values_and_large_strings_are_independent_frames() {
    let make = |words: [Option<&str>; 3]| {
        let dictionary: DictionaryArray<Int32Type> = words.into_iter().collect();
        let list = ListArray::from_iter_primitive::<Int32Type, _, _>([
            Some(vec![Some(4), None]),
            None,
            Some(vec![]),
        ]);
        let text = "long value ".repeat(4096);
        let strings = StringArray::from(vec![Some(text.as_str()), None, Some("")]);
        let columns: Vec<ArrayRef> = vec![Arc::new(dictionary), Arc::new(list), Arc::new(strings)];
        let schema = Arc::new(Schema::new(
            columns
                .iter()
                .enumerate()
                .map(|(i, column)| Field::new(format!("c{i}"), column.data_type().clone(), true))
                .collect::<Vec<_>>(),
        ));
        RecordBatch::try_new(schema, columns).unwrap()
    };
    let batches = vec![
        make([Some("first"), None, Some("first")]),
        make([Some("other"), Some("value"), None]),
    ];
    for compression in [
        ObjectCompression::None,
        ObjectCompression::Lz4,
        ObjectCompression::Zstd,
    ] {
        let dir = tempfile::tempdir().unwrap();
        let storage = storage(&dir).await.with_chunk_sizes(64, 4096);
        let memory = pool(64 * 1024 * 1024);
        let objects = write(
            &storage,
            batches[0].schema(),
            vec![batches.clone()],
            compression,
            Arc::clone(&memory),
        )
        .await;
        let read = collect(storage.read_partition_with_memory(
            &objects[0],
            batches[0].schema(),
            Arc::clone(&memory),
        ))
        .await
        .unwrap();
        assert_eq!(read, batches);
        drop(read);
        assert_eq!(memory.reserved(), 0);
    }
}

#[tokio::test]
async fn a_wide_task_does_not_create_per_partition_objects_or_upload_buffers() {
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    // The whole task fits this pool even with 128 outputs. One upload buffer
    // per output would exceed it before any useful data could be written.
    let memory = pool(24 * 1024 * 1024);
    let batches: Vec<_> = (0..128).map(|p| vec![batch(vec![Some(p)])]).collect();
    let objects = write(
        &storage,
        schema(),
        batches,
        ObjectCompression::Lz4,
        Arc::clone(&memory),
    )
    .await;
    assert_eq!(objects.len(), 128);
    assert_eq!(
        storage
            .stage_objects(&attempt().query, 2)
            .await
            .unwrap()
            .len(),
        2
    );
    assert_eq!(memory.reserved(), 0);
    let read =
        collect(storage.read_partition_with_memory(&objects[127], schema(), Arc::clone(&memory)))
            .await
            .unwrap();
    assert_eq!(read, vec![batch(vec![Some(127)])]);
}

#[tokio::test]
async fn an_all_empty_task_has_complete_readable_outputs() {
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    let memory = pool(32 * 1024 * 1024);
    let objects = write(
        &storage,
        schema(),
        vec![vec![], vec![]],
        ObjectCompression::Lz4,
        Arc::clone(&memory),
    )
    .await;
    assert_eq!(
        storage
            .stage_objects(&attempt().query, 2)
            .await
            .unwrap()
            .len(),
        2
    );
    for object in &objects {
        assert_eq!((object.bytes, object.rows, object.batches), (0, 0, 0));
        assert!(
            collect(storage.read_partition_with_memory(object, schema(), Arc::clone(&memory)))
                .await
                .unwrap()
                .is_empty()
        );
    }
    assert_eq!(memory.reserved(), 0);
}

#[tokio::test]
async fn memory_and_task_byte_limits_refuse_before_publication() {
    for (bytes, limit) in [(1, 64 * 1024 * 1024 * 1024), (32 * 1024 * 1024, 16)] {
        let dir = tempfile::tempdir().unwrap();
        let storage = storage(&dir)
            .await
            .with_shuffle_config(ShuffleConfig {
                max_task_output_bytes: limit,
                ..Default::default()
            })
            .unwrap();
        let memory = pool(bytes);
        let error = storage
            .write_indexed(
                &attempt(),
                schema(),
                vec![stream(schema(), vec![batch(vec![Some(7)])])],
                ObjectCompression::Lz4,
                Arc::clone(&memory),
            )
            .await
            .unwrap_err();
        assert_eq!(
            QueryError::from_datafusion(&error).code,
            ErrorCode::ResourcesExhausted
        );
        assert!(storage
            .stage_objects(&attempt().query, 2)
            .await
            .unwrap()
            .is_empty());
        assert_eq!(memory.reserved(), 0);
    }
}

#[tokio::test]
async fn excessive_partition_metadata_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    let memory = pool(32 * 1024 * 1024);
    let streams = (0..=MAX_OUTPUT_PARTITIONS)
        .map(|_| stream(schema(), vec![]))
        .collect();
    let error = storage
        .write_indexed(
            &attempt(),
            schema(),
            streams,
            ObjectCompression::Lz4,
            Arc::clone(&memory),
        )
        .await
        .unwrap_err();
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::ResourcesExhausted
    );
    assert_eq!(memory.reserved(), 0);
}

fn local(path: &str) -> std::path::PathBuf {
    std::path::Path::new("/").join(path)
}

#[tokio::test]
async fn missing_or_corrupt_data_and_indexes_cannot_finish_successfully() {
    for damage in 0..9 {
        let dir = tempfile::tempdir().unwrap();
        let storage = storage(&dir).await;
        let memory = pool(32 * 1024 * 1024);
        let mut objects = write(
            &storage,
            schema(),
            vec![vec![batch(vec![Some(3), None])]],
            ObjectCompression::None,
            Arc::clone(&memory),
        )
        .await;
        let object = &mut objects[0];
        let index = object.index.as_mut().unwrap();
        match damage {
            0 => storage.remove_object(&object.path).await.unwrap(),
            1 => storage.remove_object(&index.path).await.unwrap(),
            2 => {
                let path = local(&object.path);
                let mut bytes = std::fs::read(&path).unwrap();
                let middle = bytes.len() / 2;
                bytes[middle] ^= 1;
                std::fs::write(path, bytes).unwrap();
            }
            3 => {
                let path = local(&index.path);
                let mut bytes = std::fs::read(&path).unwrap();
                bytes[HEADER_BYTES + ENTRY_BYTES - 1] ^= 1;
                std::fs::write(path, bytes).unwrap();
            }
            4 => {
                // A structurally invalid producer report, even when its index
                // digest agrees: a range must not skip the start of the data.
                let path = local(&index.path);
                let mut bytes = std::fs::read(&path).unwrap();
                bytes[HEADER_BYTES + 16] = 1;
                index.sha256 = Sha256::digest(&bytes).into();
                std::fs::write(path, bytes).unwrap();
            }
            // Shorter objects than committed: a range past the end of the
            // data, part of the data, and part of the index.
            5 => std::fs::write(local(&object.path), b"").unwrap(),
            6 => {
                let path = local(&object.path);
                let bytes = std::fs::read(&path).unwrap();
                std::fs::write(path, &bytes[..bytes.len() / 2]).unwrap();
            }
            7 => {
                let path = local(&index.path);
                let bytes = std::fs::read(&path).unwrap();
                std::fs::write(path, &bytes[..HEADER_BYTES]).unwrap();
            }
            _ => object.rows += 1,
        }
        let error = storage
            .read_partition_with_memory(object, schema(), Arc::clone(&memory))
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert_eq!(
            QueryError::from_datafusion(&error).code,
            ErrorCode::IntermediateMissing,
            "case {damage}: {error}"
        );
        assert_eq!(memory.reserved(), 0);
    }
}

#[tokio::test]
async fn decoded_backing_remains_charged_through_clones_and_slices() {
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    let memory = pool(32 * 1024 * 1024);
    let objects = write(
        &storage,
        schema(),
        vec![vec![batch((0..100).map(Some).collect())]],
        ObjectCompression::None,
        Arc::clone(&memory),
    )
    .await;
    let mut read = storage.read_partition_with_memory(&objects[0], schema(), Arc::clone(&memory));
    let batch = read.next().await.unwrap().unwrap();
    let clone = batch.clone();
    let slice = clone.slice(20, 2);
    drop((batch, clone, read));
    assert!(memory.reserved() >= 400);
    drop(slice);
    assert_eq!(memory.reserved(), 0);
}

#[tokio::test]
async fn the_complete_index_is_verified_before_a_limit_can_take_the_first_batch() {
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await.with_chunk_sizes(64, 31);
    let memory = pool(32 * 1024 * 1024);
    let objects = write(
        &storage,
        schema(),
        vec![vec![batch(vec![Some(1)]), batch(vec![Some(2)])]],
        ObjectCompression::None,
        Arc::clone(&memory),
    )
    .await;
    let path = local(&objects[0].index.as_ref().unwrap().path);
    let mut bytes = std::fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    std::fs::write(path, bytes).unwrap();
    let mut read = storage.read_partition_with_memory(&objects[0], schema(), Arc::clone(&memory));
    let error = read.next().await.unwrap().unwrap_err();
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::IntermediateMissing
    );
    drop(read);
    assert_eq!(memory.reserved(), 0);
}

#[tokio::test]
async fn duplicate_execution_does_not_replace_previously_reported_objects() {
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    let memory = pool(32 * 1024 * 1024);
    let first = write(
        &storage,
        schema(),
        vec![vec![batch(vec![Some(1)])]],
        ObjectCompression::Lz4,
        Arc::clone(&memory),
    )
    .await;
    let second = write(
        &storage,
        schema(),
        vec![vec![batch(vec![Some(2)])]],
        ObjectCompression::Lz4,
        Arc::clone(&memory),
    )
    .await;
    assert_ne!(first[0].path, second[0].path);
    assert_eq!(
        storage
            .stage_objects(&attempt().query, 2)
            .await
            .unwrap()
            .len(),
        4
    );
    for (objects, value) in [(&first, 1), (&second, 2)] {
        let read =
            collect(storage.read_partition_with_memory(&objects[0], schema(), Arc::clone(&memory)))
                .await
                .unwrap();
        assert_eq!(read, vec![batch(vec![Some(value)])]);
    }
    storage.remove_attempt(&attempt()).await.unwrap();
    assert!(storage
        .stage_objects(&attempt().query, 2)
        .await
        .unwrap()
        .is_empty());
    assert_eq!(memory.reserved(), 0);
}

#[tokio::test]
async fn rewriting_a_pinned_index_between_batches_fails_explicitly() {
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await.with_chunk_sizes(64, 16);
    let memory = pool(32 * 1024 * 1024);
    let objects = write(
        &storage,
        schema(),
        vec![vec![batch(vec![Some(1)]), batch(vec![Some(2)])]],
        ObjectCompression::None,
        Arc::clone(&memory),
    )
    .await;
    let mut read = storage.read_partition_with_memory(&objects[0], schema(), Arc::clone(&memory));
    let first = read.next().await.unwrap().unwrap();
    assert_eq!(first, batch(vec![Some(1)]));
    let path = local(&objects[0].index.as_ref().unwrap().path);
    let bytes = std::fs::read(&path).unwrap();
    // Rewrite even identical bytes: the range reader must honor the original
    // immutable object identity, not combine reads from two versions.
    tokio::time::sleep(Duration::from_millis(2)).await;
    std::fs::write(path, bytes).unwrap();
    let error = read.next().await.unwrap().unwrap_err();
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::IntermediateMissing
    );
    drop((read, first));
    assert_eq!(memory.reserved(), 0);
}

#[tokio::test]
async fn a_read_holds_a_one_range_index_and_pins_its_data_at_the_first_frame() {
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    let memory = pool(32 * 1024 * 1024);
    let objects = write(
        &storage,
        schema(),
        vec![vec![batch(vec![Some(1)]), batch(vec![Some(2)])], vec![]],
        ObjectCompression::None,
        Arc::clone(&memory),
    )
    .await;
    let rewrite = |path: &str| {
        let path = local(path);
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(path, bytes).unwrap();
    };

    // The index arrived in one range: its second pass reads the bytes the
    // first checked, so rewriting the object after the first frame changes
    // nothing the read uses.
    let mut read = storage.read_partition_with_memory(&objects[0], schema(), Arc::clone(&memory));
    let first = read.next().await.unwrap().unwrap();
    tokio::time::sleep(Duration::from_millis(2)).await;
    rewrite(&objects[0].index.as_ref().unwrap().path);
    let second = read.next().await.unwrap().unwrap();
    assert_eq!(
        (first, second),
        (batch(vec![Some(1)]), batch(vec![Some(2)]))
    );
    assert!(read.next().await.is_none());
    drop(read);

    // The data object is pinned by the first frame's request: a rewrite,
    // even of identical bytes, fails the next request explicitly. A read
    // chunk of one frame fetches each frame in a request of its own, where
    // a larger one would fetch both adjacent frames in the first.
    let frame = index_entries(&objects[0])[0].3 as usize;
    let mut read = storage
        .clone()
        .with_chunk_sizes(crate::scales::WRITE_CHUNK_BYTES, frame)
        .read_partition_with_memory(&objects[0], schema(), Arc::clone(&memory));
    let first = read.next().await.unwrap().unwrap();
    tokio::time::sleep(Duration::from_millis(2)).await;
    rewrite(&objects[0].path);
    let error = read.next().await.unwrap().unwrap_err();
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::IntermediateMissing
    );
    drop((read, first));

    // A partition without frames reads only the checked index: its rows
    // (none) do not depend on the data object, which a partition with
    // frames still needs.
    storage.remove_object(&objects[1].path).await.unwrap();
    let empty =
        collect(storage.read_partition_with_memory(&objects[1], schema(), Arc::clone(&memory)))
            .await
            .unwrap();
    assert!(empty.is_empty());
    let error =
        collect(storage.read_partition_with_memory(&objects[0], schema(), Arc::clone(&memory)))
            .await
            .unwrap_err();
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::IntermediateMissing
    );
    assert_eq!(memory.reserved(), 0);
}

/// The entries of a task's index, in order: (partition, sequence, offset, bytes).
fn index_entries(object: &PartitionObject) -> Vec<(u64, u64, u64, u64)> {
    let bytes = std::fs::read(local(&object.index.as_ref().unwrap().path)).unwrap();
    bytes[HEADER_BYTES..]
        .as_chunks::<ENTRY_BYTES>()
        .0
        .iter()
        .map(|entry| {
            let entry = Entry::decode(entry);
            (entry.partition, entry.sequence, entry.offset, entry.bytes)
        })
        .collect()
}

#[tokio::test]
async fn a_task_writes_the_frames_of_a_partition_together() {
    use crate::scales::io::{IoCounters, ObjectKind, Op, Phase};

    let batches: Vec<Vec<RecordBatch>> = (0..3)
        .map(|partition| {
            (0..4)
                .map(|frame| batch(vec![Some(partition * 10 + frame)]))
                .collect()
        })
        .collect();
    for group_bytes in [0, ShuffleConfig::default().group_bytes] {
        let dir = tempfile::tempdir().unwrap();
        let storage = storage(&dir)
            .await
            .with_shuffle_config(ShuffleConfig {
                group_bytes,
                ..Default::default()
            })
            .unwrap();
        let memory = pool(64 * 1024 * 1024);
        let objects = write(
            &storage,
            schema(),
            batches.clone(),
            ObjectCompression::None,
            Arc::clone(&memory),
        )
        .await;
        // Frames follow each other in index order, and each partition's
        // keep their order, however they are grouped.
        let entries = index_entries(&objects[0]);
        let (mut end, mut next) = (0, [0; 3]);
        for &(partition, sequence, offset, bytes) in &entries {
            assert_eq!(offset, end, "{entries:?}");
            assert_eq!(sequence, next[partition as usize], "{entries:?}");
            end += bytes;
            next[partition as usize] += 1;
        }
        assert_eq!(next, [4, 4, 4]);
        let runs = 1 + entries
            .windows(2)
            .filter(|pair| pair[0].0 != pair[1].0)
            .count();
        if group_bytes > 0 {
            assert_eq!(runs, 3, "{entries:?}");
        }
        let frame = entries[0].3;
        for (partition, object) in objects.iter().enumerate() {
            // A reader fetches adjacent frames of its partition together, up
            // to its read chunk.
            for (chunk, most) in [(READ_CHUNK, 1), (frame as usize + 1, 4)] {
                let io = IoCounters::new(Phase::Task);
                let read = collect(
                    storage
                        .clone()
                        .with_chunk_sizes(64, chunk)
                        .with_io(Arc::clone(&io))
                        .read_partition_with_memory(object, schema(), Arc::clone(&memory)),
                )
                .await
                .unwrap();
                assert_eq!(read, batches[partition]);
                let gets = io.summary().requests(Op::RangedGet, ObjectKind::Data);
                if group_bytes > 0 {
                    assert_eq!(gets, most, "partition {partition}, chunk {chunk}");
                } else {
                    assert!((1..=4).contains(&gets), "{gets}");
                }
                assert_eq!(io.summary().frames, 4);
            }
        }
        assert_eq!(memory.reserved(), 0);
    }
}

#[tokio::test]
async fn a_reader_without_room_for_a_run_fetches_its_frames_one_by_one() {
    use crate::scales::io::{IoCounters, ObjectKind, Op, Phase};

    // Twelve frames of about 256 KiB in one partition: one run of 3 MiB.
    let frames: Vec<RecordBatch> = (0..12)
        .map(|value| batch(vec![Some(value); 64 * 1024]))
        .collect();
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    let objects = write(
        &storage,
        schema(),
        vec![frames.clone()],
        ObjectCompression::None,
        pool(64 * 1024 * 1024),
    )
    .await;
    // Fetching a frame alone takes about 2.8 MiB (its bytes, two copies
    // while they are read, and its codec allowance); the run, about 3 MiB
    // more.
    for (room, gets) in [(64 * 1024 * 1024, 1), (4 * 1024 * 1024, 12)] {
        let io = IoCounters::new(Phase::Task);
        let memory = pool(room);
        let mut read = storage
            .clone()
            .with_io(Arc::clone(&io))
            .read_partition_with_memory(&objects[0], schema(), Arc::clone(&memory));
        let mut expected = frames.iter();
        while let Some(batch) = read.try_next().await.unwrap() {
            assert_eq!(&batch, expected.next().unwrap());
        }
        assert!(expected.next().is_none());
        drop(read);
        assert_eq!(
            io.summary().requests(Op::RangedGet, ObjectKind::Data),
            gets,
            "room {room}"
        );
        assert_eq!(memory.reserved(), 0);
    }
}

#[tokio::test]
async fn a_reader_without_room_to_decode_a_later_frame_of_its_run_fetches_the_rest_alone() {
    use crate::scales::io::{IoCounters, ObjectKind, Op, Phase};

    // Twelve frames of about 256 KiB in one partition: one run of 3 MiB.
    let frames: Vec<RecordBatch> = (0..12)
        .map(|value| batch(vec![Some(value); 64 * 1024]))
        .collect();
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    let objects = write(
        &storage,
        schema(),
        vec![frames.clone()],
        ObjectCompression::None,
        pool(64 * 1024 * 1024),
    )
    .await;
    let object = &objects[0];
    let index = object.index.as_ref().unwrap();
    // Room for the index, the run, decoding one frame and one and a half
    // delivered batches.
    let frame = object.bytes as usize / frames.len();
    let decoding = 2 * frame + codec_bytes(&frames[0], ObjectCompression::None).unwrap();
    let index_memory = 2 * index.bytes as usize + std::mem::size_of::<u64>();
    let delivered = frames[0].get_array_memory_size();
    let room = index_memory + object.bytes as usize + decoding + delivered * 3 / 2;
    let io = IoCounters::new(Phase::Task);
    let memory = pool(room);
    let mut read = storage
        .clone()
        .with_io(Arc::clone(&io))
        .read_partition_with_memory(object, schema(), Arc::clone(&memory));
    // Keeping the first two batches leaves no room to decode the third
    // beside the run: the reader releases the run, which a lone frame does
    // not need, and fetches the last ten frames one by one.
    let mut kept = Vec::new();
    let mut expected = frames.iter();
    while let Some(batch) = read.try_next().await.unwrap() {
        assert_eq!(&batch, expected.next().unwrap());
        if kept.len() < 2 {
            kept.push(batch);
        }
    }
    assert!(expected.next().is_none());
    drop(read);
    assert_eq!(io.summary().requests(Op::RangedGet, ObjectKind::Data), 11);
    assert_eq!(io.summary().frames, 12);
    drop(kept);
    assert_eq!(memory.reserved(), 0);
}

#[tokio::test]
async fn grouping_never_fails_a_task_that_fits_without_it() {
    // Eight small frames, then a batch whose codec allowance needs the
    // memory the small frames are held in.
    let batches: Vec<RecordBatch> = (0..8)
        .map(|value| batch(vec![Some(value); 1024]))
        .chain(std::iter::once(batch(vec![Some(8); 256 * 1024])))
        .collect();
    let dir = tempfile::tempdir().unwrap();
    let ungrouped = storage(&dir)
        .await
        .with_shuffle_config(ShuffleConfig {
            group_bytes: 0,
            ..Default::default()
        })
        .unwrap();
    let grouped = storage(&dir).await;
    let try_write = |storage: &ScalesStorage, room: usize| {
        let storage = storage.clone();
        let batches = batches.clone();
        async move {
            storage
                .write_indexed(
                    &attempt(),
                    schema(),
                    vec![stream(schema(), batches)],
                    ObjectCompression::None,
                    pool(room),
                )
                .await
        }
    };
    // The least memory the task takes without grouping.
    let (mut refused, mut enough) = (0, 256 * 1024 * 1024);
    while refused + 1 < enough {
        let room = refused + (enough - refused) / 2;
        match try_write(&ungrouped, room).await {
            Ok(_) => enough = room,
            Err(error) => {
                assert_eq!(
                    QueryError::from_datafusion(&error).code,
                    ErrorCode::ResourcesExhausted
                );
                refused = room;
            }
        }
    }
    // Grouped, the task holds the small frames until the large batch has no
    // room to be encoded beside them; then it writes them and completes.
    let objects = try_write(&grouped, enough).await.unwrap();
    let read =
        collect(grouped.read_partition_with_memory(&objects[0], schema(), pool(256 * 1024 * 1024)))
            .await
            .unwrap();
    assert_eq!(read, batches);
}

const READ_CHUNK: usize = crate::scales::READ_CHUNK_BYTES;

/// A frame of `partition` whose bytes are `bytes` copies of its number.
fn held(partition: u64, sequence: u64, bytes: usize) -> (Entry, Vec<u8>) {
    let entry = Entry {
        partition,
        sequence,
        offset: 0,
        bytes: bytes as u64,
        rows: 1,
        decode_bytes: 1,
        sha256: [0; 32],
    };
    (entry, vec![partition as u8; bytes])
}

#[tokio::test]
async fn grouping_writes_the_fullest_partition_first_and_degrades_without_memory() {
    // (budget, run bytes, memory for held frames, pushes of (partition,
    // bytes)) -> write order of (partition, sequence).
    type Case = (
        usize,
        usize,
        usize,
        &'static [(u64, usize)],
        &'static [(u64, u64)],
    );
    let cases: [Case; 7] = [
        // Full at 30 bytes: partition 0 holds the most and is written first.
        (
            30,
            1000,
            1000,
            &[(0, 10), (1, 10), (0, 10), (2, 10)],
            &[(0, 0), (0, 1), (1, 0), (2, 0)],
        ),
        // A partition holding a run's bytes is written at once.
        (
            1000,
            20,
            1000,
            &[(0, 10), (1, 10), (0, 10), (1, 10)],
            &[(0, 0), (0, 1), (1, 0), (1, 1)],
        ),
        // A frame that would overfill its partition's run starts the next.
        (
            1000,
            25,
            1000,
            &[(1, 10), (1, 10), (1, 10), (0, 10)],
            &[(1, 0), (1, 1), (0, 0), (1, 2)],
        ),
        // Grouping off: each frame is written as it comes.
        (
            0,
            1000,
            1000,
            &[(0, 10), (1, 10), (0, 10), (2, 10)],
            &[(0, 0), (1, 0), (0, 1), (2, 0)],
        ),
        // Memory for one held frame: the next frame of another partition is
        // written at once, and a partition's held frames go before its next.
        (
            1000,
            1000,
            15,
            &[(0, 10), (1, 10), (0, 10), (2, 10)],
            &[(1, 0), (0, 0), (0, 1), (2, 0)],
        ),
        // A frame larger than the budget is written alone, after the frames
        // its partition holds; another partition keeps holding its own.
        (
            30,
            1000,
            1000,
            &[(0, 10), (1, 10), (0, 40), (1, 10)],
            &[(0, 0), (0, 1), (1, 0), (1, 1)],
        ),
        // So is a frame of a whole run.
        (
            1000,
            20,
            1000,
            &[(0, 10), (1, 10), (0, 20)],
            &[(0, 0), (0, 1), (1, 0)],
        ),
    ];
    for (budget, run, room, pushes, expected) in cases {
        let store: Arc<dyn object_store::ObjectStore> =
            Arc::new(object_store::memory::InMemory::new());
        let uploads = pool(64 * 1024 * 1024);
        let new = |name: &str| {
            upload::Upload::new(Arc::clone(&store), name.into(), 5 * 1024 * 1024, &uploads).unwrap()
        };
        let mut sink = Sink {
            data: new("task/data.arrow"),
            index: new("task/partitions.index"),
            digest: Sha256::new(),
        };
        let held_memory = pool(room);
        let mut grouped = Grouped::new(3, budget, run, &held_memory);
        let mut sequences = [0; 3];
        let mut sizes = std::collections::HashMap::new();
        for &(partition, bytes) in pushes {
            let sequence = sequences[partition as usize];
            sequences[partition as usize] += 1;
            sizes.insert((partition, sequence), bytes);
            let (entry, encoded) = held(partition, sequence, bytes);
            grouped
                .push(&mut sink, partition as usize, entry, encoded)
                .await
                .unwrap();
        }
        grouped.write_all(&mut sink).await.unwrap();
        assert_eq!(held_memory.reserved(), 0);
        sink.data.finish().await.unwrap();
        sink.index.finish().await.unwrap();
        let index = store
            .get(&"task/partitions.index".into())
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let order: Vec<(u64, u64)> = index
            .as_chunks::<ENTRY_BYTES>()
            .0
            .iter()
            .map(|entry| {
                let entry = Entry::decode(entry);
                (entry.partition, entry.sequence)
            })
            .collect();
        assert_eq!(order, expected, "budget {budget}, run {run}, room {room}");
        let data = store
            .get(&"task/data.arrow".into())
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let written: Vec<u8> = expected
            .iter()
            .flat_map(|key| vec![key.0 as u8; sizes[key]])
            .collect();
        assert_eq!(data.as_ref(), written.as_slice());
    }
}

#[tokio::test]
async fn a_failed_group_write_publishes_nothing_and_releases_its_memory() {
    use crate::scales::quota::{OutputCharge, StorageBudgets};
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Frames of a MiB in three partitions, grouped in 4 MiB, in parts of
    // 5 MiB: with at most 4 MiB held, the first part goes out by the ninth
    // of twelve frames, while a group is written and other partitions hold
    // frames, and the query's output budget refuses it.
    let big = |value| batch(vec![Some(value); 256 * 1024]);
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir)
        .await
        .with_shuffle_config(ShuffleConfig {
            max_task_output_bytes: 1024 * 1024 * 1024,
            group_bytes: 4 * 1024 * 1024,
            ..Default::default()
        })
        .unwrap();
    let budgets = Arc::new(StorageBudgets::default());
    let registration = budgets.register(&attempt().query, 4 * 1024 * 1024).unwrap();
    let charge = OutputCharge::Local {
        registry: budgets,
        reference: registration.reference(url::Url::parse("http://127.0.0.1:1234").unwrap()),
    };
    let memory = pool(256 * 1024 * 1024);
    let pulled = Arc::new(AtomicUsize::new(0));
    let streams = (0..3)
        .map(|partition| {
            let pulled = Arc::clone(&pulled);
            let frames = (0..4).map(move |frame| {
                pulled.fetch_add(1, Ordering::SeqCst);
                Ok(big(partition * 4 + frame))
            });
            Box::pin(RecordBatchStreamAdapter::new(
                schema(),
                futures::stream::iter(frames),
            )) as SendableRecordBatchStream
        })
        .collect();
    let error = storage
        .write_indexed_with_budget(
            &attempt(),
            schema(),
            streams,
            ObjectCompression::None,
            Arc::clone(&memory),
            Some(charge),
        )
        .await
        .unwrap_err();
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::ResourcesExhausted
    );
    // It failed writing a group, not the frames left at the end.
    assert!(pulled.load(Ordering::SeqCst) < 12);
    // The aborted upload and the held frames leave nothing behind.
    tokio::time::timeout(Duration::from_secs(5), async {
        while memory.reserved() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the failed task released its memory");
    let files: Vec<_> = storage
        .store
        .inner
        .list(Some(&storage.root))
        .try_collect()
        .await
        .unwrap_or_default();
    assert!(files.is_empty(), "{files:?}");
}

#[tokio::test]
async fn cancelling_a_task_that_holds_frames_releases_them() {
    /// Cancel a task of `storage` whose input stalls after three frames;
    /// return what it reserved then.
    async fn cancel_stalled(storage: &ScalesStorage) -> usize {
        let memory = pool(64 * 1024 * 1024);
        let (sent, all_sent) = tokio::sync::oneshot::channel::<()>();
        let frames = futures::stream::iter((0..3).map(|value| Ok(batch(vec![Some(value)]))));
        // After its frames, the input waits forever.
        let stalled = futures::stream::once(async move {
            let _ = sent.send(());
            futures::future::pending::<datafusion::common::Result<RecordBatch>>().await
        });
        let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema(),
            frames.chain(stalled),
        ));
        let task = {
            let storage = storage.clone();
            let memory = Arc::clone(&memory);
            tokio::spawn(async move {
                storage
                    .write_indexed(
                        &attempt(),
                        schema(),
                        vec![input],
                        ObjectCompression::None,
                        memory,
                    )
                    .await
            })
        };
        tokio::time::timeout(Duration::from_secs(5), all_sent)
            .await
            .unwrap()
            .unwrap();
        let reserved = memory.reserved();
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert_eq!(memory.reserved(), 0);
        reserved
    }

    let dir = tempfile::tempdir().unwrap();
    let ungrouped = storage(&dir)
        .await
        .with_shuffle_config(ShuffleConfig {
            group_bytes: 0,
            ..Default::default()
        })
        .unwrap();
    let grouped = storage(&dir).await;
    // A task that writes each frame as it comes holds none; a grouping one
    // holds its three frames, and releases them when it is cancelled.
    let unheld = cancel_stalled(&ungrouped).await;
    let held = cancel_stalled(&grouped).await;
    assert!(held > unheld, "{held} <= {unheld}");
    let files: Vec<_> = grouped
        .store
        .inner
        .list(Some(&grouped.root))
        .try_collect()
        .await
        .unwrap_or_default();
    assert!(files.is_empty(), "{files:?}");
}

#[tokio::test]
async fn waiting_fetch_cancellation_releases_memory_and_queue_position() {
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir)
        .await
        .with_shuffle_config(ShuffleConfig {
            max_fetches: 1,
            ..Default::default()
        })
        .unwrap();
    let memory = pool(32 * 1024 * 1024);
    let objects = write(
        &storage,
        schema(),
        vec![vec![batch(vec![Some(8)])]],
        ObjectCompression::Lz4,
        Arc::clone(&memory),
    )
    .await;
    let held = storage.fetches.clone().acquire_owned().await.unwrap();
    let read = storage.read_partition_with_memory(&objects[0], schema(), Arc::clone(&memory));
    let task = tokio::spawn(collect(read));
    tokio::time::timeout(Duration::from_secs(2), async {
        while memory.reserved() == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(!task.is_finished());
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    assert_eq!(memory.reserved(), 0);
    drop(held);
    let read =
        collect(storage.read_partition_with_memory(&objects[0], schema(), Arc::clone(&memory)))
            .await
            .unwrap();
    assert_eq!(read, vec![batch(vec![Some(8)])]);
    drop(read);
    assert_eq!(storage.fetches.available_permits(), 1);
    assert_eq!(memory.reserved(), 0);
}

#[test]
fn multipart_capacity_and_configuration_are_explicit() {
    for bytes in [16, 64 * 1024 * 1024 * 1024, super::MAX_TASK_BYTES] {
        let config = ShuffleConfig {
            max_task_output_bytes: bytes,
            ..Default::default()
        };
        config.validate().unwrap();
        assert!(config.part_bytes() as u64 >= super::MIN_PART_BYTES);
        assert!(bytes.div_ceil(config.part_bytes() as u64) < super::upload::MAX_PARTS as u64);
    }
    for config in [
        ShuffleConfig {
            max_task_output_bytes: 0,
            ..Default::default()
        },
        ShuffleConfig {
            max_task_output_bytes: super::MAX_TASK_BYTES + 1,
            ..Default::default()
        },
        ShuffleConfig {
            max_fetches: 0,
            ..Default::default()
        },
        ShuffleConfig {
            max_fetches: 1025,
            ..Default::default()
        },
    ] {
        assert!(config.validate().is_err());
    }
}

#[test]
fn an_encoded_frame_cannot_grow_past_its_admission() {
    let batch = batch(vec![Some(1), None]);
    let error = super::encode_frame(&batch, ObjectCompression::None, 32).unwrap_err();
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::ResourcesExhausted
    );
    let bytes = super::encode_frame(&batch, ObjectCompression::None, 1024 * 1024).unwrap();
    let reader =
        arrow_ipc::reader::StreamReader::try_new(std::io::Cursor::new(bytes), None).unwrap();
    assert_eq!(
        reader.collect::<std::result::Result<Vec<_>, _>>().unwrap(),
        vec![batch]
    );
}

#[tokio::test]
async fn unrelated_partition_sequence_damage_is_detected_before_the_first_batch() {
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    let memory = pool(32 * 1024 * 1024);
    let mut objects = write(
        &storage,
        schema(),
        vec![vec![batch(vec![Some(1)])], vec![batch(vec![Some(2)])]],
        ObjectCompression::None,
        Arc::clone(&memory),
    )
    .await;
    let index = objects[0].index.as_mut().unwrap();
    let path = local(&index.path);
    let mut bytes = std::fs::read(&path).unwrap();
    let mut changed = false;
    for entry in bytes[HEADER_BYTES..].as_chunks_mut::<ENTRY_BYTES>().0 {
        if u64::from_le_bytes(entry[..8].try_into().unwrap()) == 1 {
            entry[8..16].copy_from_slice(&5u64.to_le_bytes());
            changed = true;
        }
    }
    assert!(changed);
    // Even a producer report with a matching digest must be structurally valid.
    index.sha256 = Sha256::digest(&bytes).into();
    std::fs::write(path, bytes).unwrap();
    let mut read = storage.read_partition_with_memory(&objects[0], schema(), Arc::clone(&memory));
    let error = read.next().await.unwrap().unwrap_err();
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::IntermediateMissing
    );
    drop(read);
    assert_eq!(memory.reserved(), 0);
}

/// The decoder returns a buffer stored without compression (every one with
/// none, and with lz4 or zstd those the codec would not shrink) as a slice
/// of the frame's message, which each such buffer counted whole: a frame of
/// many columns counted many times its size, and past its reader's
/// allowance for decoding it, the frame was taken to be damaged.
#[tokio::test]
async fn frames_of_many_columns_are_charged_for_their_own_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    // Random values, a third of them null, in 19 columns: no codec shrinks
    // their validity.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let fields: Vec<Field> = (0..19)
        .map(|column| Field::new(format!("c{column}"), DataType::Float64, true))
        .collect();
    let schema = Arc::new(Schema::new(fields));
    let columns: Vec<ArrayRef> = (0..19)
        .map(|_| {
            let values = (0..100).map(|_| {
                let bits = random();
                (bits % 3 != 0).then(|| f64::from_bits(bits >> 2))
            });
            Arc::new(Float64Array::from_iter(values)) as ArrayRef
        })
        .collect();
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
    let own = batch.get_array_memory_size();
    for compression in [
        ObjectCompression::None,
        ObjectCompression::Lz4,
        ObjectCompression::Zstd,
    ] {
        let objects = write(
            &storage,
            Arc::clone(&schema),
            vec![vec![batch.clone()]],
            compression,
            pool(64 * 1024 * 1024),
        )
        .await;
        // It reads within what a head starting a range charges for reading it.
        let limit = index_read_bytes(1, 1) + frame_read_bytes(own, &schema, compression) + 4096;
        let memory = pool(limit);
        let read = collect(storage.read_partition_with_memory(
            &objects[0],
            Arc::clone(&schema),
            Arc::clone(&memory),
        ))
        .await
        .unwrap_or_else(|error| panic!("{compression:?}: {error}"));
        assert_eq!(read, std::slice::from_ref(&batch), "{compression:?}");
        // The reader charges the batch it returned until it is dropped.
        let charged = memory.reserved();
        assert!(
            charged <= own + 1024,
            "{compression:?}: a batch of {own} bytes was charged {charged}"
        );
    }
}

/// Without compression every buffer is stored as it is, so a frame of more
/// than eight buffers (five nullable columns here) counted more than eight
/// times its size once decoded, past its reader's allowance, and a frame of
/// a full batch could not be read.
#[tokio::test]
async fn uncompressed_frames_of_many_columns_can_be_read() {
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    let fields: Vec<Field> = (0..5)
        .map(|column| Field::new(format!("c{column}"), DataType::Int32, true))
        .collect();
    let schema = Arc::new(Schema::new(fields));
    let columns: Vec<ArrayRef> = (0..5)
        .map(|column| {
            let values = (0..8192).map(|row| (row % 5 != column).then_some(row));
            Arc::new(Int32Array::from_iter(values)) as ArrayRef
        })
        .collect();
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
    let objects = write(
        &storage,
        Arc::clone(&schema),
        vec![vec![batch.clone()]],
        ObjectCompression::None,
        pool(64 * 1024 * 1024),
    )
    .await;
    let memory = pool(64 * 1024 * 1024);
    let read = collect(storage.read_partition_with_memory(
        &objects[0],
        Arc::clone(&schema),
        Arc::clone(&memory),
    ))
    .await
    .unwrap();
    assert_eq!(read, std::slice::from_ref(&batch));
    let own = batch.get_array_memory_size();
    let charged = memory.reserved();
    assert!(
        charged <= own + 1024,
        "a batch of {own} bytes was charged {charged}"
    );
}

#[tokio::test]
async fn only_the_frames_holding_sampled_rows_are_read() {
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    let memory = pool(32 * 1024 * 1024);
    // Partition 1's frames hold its rows 0..2, 2..5 and 5..6, interleaved
    // with partition 0's in the task's data object.
    let frames = vec![
        vec![batch(vec![Some(0)]), batch(vec![Some(1)])],
        vec![
            batch(vec![Some(10), Some(11)]),
            batch(vec![Some(12), None, Some(14)]),
            batch(vec![Some(15)]),
        ],
    ];
    let objects = write(
        &storage,
        schema(),
        frames,
        ObjectCompression::None,
        Arc::clone(&memory),
    )
    .await;
    let read = |positions: Vec<u64>| {
        let (storage, object, memory) = (&storage, objects[1].clone(), Arc::clone(&memory));
        async move {
            let mut read = Vec::new();
            storage
                .read_indexed_frames(object, schema(), memory, &positions, |frame| {
                    let values = frame.column(0).as_any().downcast_ref::<Int32Array>();
                    read.push(values.unwrap().iter().collect::<Vec<_>>());
                    Ok(())
                })
                .await
                .unwrap();
            read
        }
    };
    assert_eq!(
        read(vec![0, 1, 5]).await,
        [vec![Some(10), Some(11)], vec![Some(15)]]
    );
    assert_eq!(read(vec![4]).await, [vec![Some(12), None, Some(14)]]);
    assert!(read(Vec::new()).await.is_empty());
    assert_eq!(memory.reserved(), 0);
}

#[tokio::test]
async fn reading_a_frame_takes_about_its_estimated_charge() {
    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    let schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int32, false),
        Field::new("s", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values(0..100)),
            Arc::new(StringArray::from_iter_values(
                (0..100).map(|row| format!("{row:0>200}")),
            )),
        ],
    )
    .unwrap();
    let decoded = batch.get_array_memory_size();
    // The index of one frame, read in two buffers, and a word per partition.
    let index = index_read_bytes(1, 1);
    assert_eq!(index, 2 * (HEADER_BYTES + ENTRY_BYTES) + 8);
    for compression in [
        ObjectCompression::None,
        ObjectCompression::Lz4,
        ObjectCompression::Zstd,
    ] {
        let objects = write(
            &storage,
            Arc::clone(&schema),
            vec![vec![batch.clone()]],
            compression,
            pool(64 * 1024 * 1024),
        )
        .await;
        let read = |limit: usize| {
            collect(storage.read_partition_with_memory(
                &objects[0],
                Arc::clone(&schema),
                pool(limit),
            ))
        };
        // The estimate, with a page for the frame's IPC messages, is enough.
        let estimate = frame_read_bytes(decoded, &schema, compression);
        let batches = read(index + estimate + 4096).await.unwrap();
        assert_eq!(batches.len(), 1, "{compression:?}");
        // Four times the batch is not: decoding alone reserves the codec's
        // allowance, eight times the batch plus its workspace.
        let error = read(index + 4 * decoded).await.unwrap_err().to_string();
        assert!(
            error.contains("ScalesShuffleDecode"),
            "{compression:?}: {error}"
        );
    }
}

#[tokio::test]
async fn shuffle_requests_follow_the_index_geometry() {
    use crate::scales::io::{IoCounters, ObjectKind, Op, Phase};
    use crate::scales::READ_CHUNK_BYTES;

    let dir = tempfile::tempdir().unwrap();
    let storage = storage(&dir).await;
    let memory = pool(64 * 1024 * 1024);
    let written = IoCounters::new(Phase::Task);
    // Two frames for partition 0, none for partition 1, one for partition 2.
    let objects = write(
        &storage.with_io(Arc::clone(&written)),
        schema(),
        vec![
            vec![batch(vec![Some(1), Some(2)]), batch(vec![Some(3)])],
            vec![],
            vec![batch(vec![None])],
        ],
        ObjectCompression::None,
        Arc::clone(&memory),
    )
    .await;
    assert_eq!(
        objects
            .iter()
            .map(|object| object.batches)
            .collect::<Vec<_>>(),
        [2, 0, 1]
    );
    let index = objects[0].index.clone().unwrap();
    assert_eq!(index.bytes, (HEADER_BYTES + 3 * ENTRY_BYTES) as u64);
    let writes = written.summary();
    // Below the part size, each object is one conditional PUT.
    assert_eq!(writes.requests(Op::Put, ObjectKind::Data), 1);
    assert_eq!(writes.requests(Op::Put, ObjectKind::Index), 1);
    assert_eq!(writes.total_requests(), 2);
    assert_eq!(writes.written_bytes, [index.data_bytes, index.bytes, 0, 0]);

    for chunk in [READ_CHUNK_BYTES, 37] {
        let reader = storage.clone().with_chunk_sizes(1 << 20, chunk);
        let chunk = chunk as u64;
        for object in &objects {
            let io = IoCounters::new(Phase::Task);
            let batches = collect(reader.with_io(Arc::clone(&io)).read_partition_with_memory(
                object,
                schema(),
                Arc::clone(&memory),
            ))
            .await
            .unwrap();
            assert_eq!(batches.len() as u64, object.batches);
            let reads = io.summary();
            // Every reader passes over the whole index twice, an empty
            // partition included: an index of one read chunk is fetched once
            // and held for the second pass, a larger one fetched again. The
            // first request of each object checks its size and pins its
            // version, so no HEAD is needed; a reader fetches only its frames.
            let ranges = index.bytes.div_ceil(chunk);
            let index_reads = if ranges == 1 { 1 } else { 2 };
            let index_gets = index_reads * ranges;
            assert_eq!(reads.requests(Op::Head, ObjectKind::Data), 0);
            assert_eq!(reads.requests(Op::Head, ObjectKind::Index), 0);
            assert_eq!(reads.requests(Op::RangedGet, ObjectKind::Index), index_gets);
            let data_gets = reads.requests(Op::RangedGet, ObjectKind::Data);
            if chunk == READ_CHUNK_BYTES as u64 {
                // The task wrote each partition's frames together: one range.
                assert_eq!(data_gets, u64::from(object.batches > 0));
            } else {
                assert!(data_gets >= object.bytes.div_ceil(chunk));
            }
            assert_eq!(reads.total_requests(), index_gets + data_gets);
            assert_eq!(
                reads.requested_bytes,
                [object.bytes, index_reads * index.bytes, 0, 0]
            );
            assert_eq!(reads.readers, 1);
            assert_eq!(reads.empty_readers, u64::from(object.batches == 0));
            assert_eq!(reads.index_reads, index_reads);
            assert_eq!(reads.frames, object.batches);
            assert_eq!((reads.used_bytes, reads.reread_bytes), (object.bytes, 0));
            assert_eq!(reads.failed, [0; 13]);
        }
    }

    // A read that starts over after delivering a frame delivers it again.
    let io = IoCounters::new(Phase::Task);
    let batches = collect(storage.with_io(Arc::clone(&io)).read_partition_again(
        &objects[0],
        schema(),
        Arc::clone(&memory),
        1,
    ))
    .await
    .unwrap();
    assert_eq!(batches.len(), 2);
    let reads = io.summary();
    assert_eq!(reads.frames, 2);
    assert!(reads.reread_bytes > 0 && reads.used_bytes > 0);
    assert_eq!(reads.reread_bytes + reads.used_bytes, objects[0].bytes);
}

#[test]
fn an_attempt_buffers_the_frames_it_groups_beside_its_uploads() {
    let grouped = ShuffleConfig::default();
    let ungrouped = ShuffleConfig {
        group_bytes: 0,
        ..ShuffleConfig::default()
    };
    assert_eq!(
        grouped.attempt_buffer_bytes(),
        ungrouped.attempt_buffer_bytes() + grouped.group_bytes
    );
    assert!(ungrouped.attempt_buffer_bytes() > 0);
}
