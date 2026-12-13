//! Compaction must not turn incremental BTree maintenance into a full rescan.
use std::fmt;
use std::sync::{Arc, Mutex};

use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field, Schema};
use lance::dataset::index::frag_reuse::cleanup_frag_reuse_index;
use lance::dataset::optimize::{compact_files, CompactionOptions};
use lance::dataset::{UpdateBuilder, WriteMode, WriteParams};
use lance::index::DatasetIndexExt;
use lance::Dataset;
use lance_context_core::{StorageBase, StorageBaseOptions};
use lance_index::{optimize::OptimizeOptions, scalar::ScalarIndexParams, IndexType};
use lance_table::feature_flags::frag_reuse_with_stable_row_ids_enabled;
use tracing::{field, span, Event, Metadata, Subscriber};

#[derive(Debug, Default)]
struct Execution {
    plan: String,
    rows: u64,
    message: String,
}

impl field::Visit for Execution {
    fn record_u64(&mut self, field: &field::Field, value: u64) {
        if field.name() == "output_rows" {
            self.rows = value;
        }
    }
    fn record_str(&mut self, field: &field::Field, value: &str) {
        match field.name() {
            "plan_summary" => self.plan = value.to_owned(),
            "message" => self.message = value.to_owned(),
            _ => {}
        }
    }
    fn record_debug(&mut self, field: &field::Field, value: &dyn fmt::Debug) {
        self.record_str(field, &format!("{value:?}"));
    }
}

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<Execution>>>);

impl Capture {
    fn take(&self) -> Vec<Execution> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

impl Subscriber for Capture {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.is_event()
            && (metadata.target() == "lance::execution"
                || *metadata.level() <= tracing::Level::WARN)
    }
    fn event(&self, event: &Event<'_>) {
        let mut execution = Execution::default();
        event.record(&mut execution);
        self.0.lock().unwrap().push(execution);
    }
    fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
        unreachable!("capture enables only events")
    }
    fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
    fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
    fn enter(&self, _: &span::Id) {}
    fn exit(&self, _: &span::Id) {}
}

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]))
}

async fn write(uri: &str, values: Vec<i32>, mode: WriteMode, stable_ids: bool) -> Dataset {
    let batch = RecordBatch::try_new(schema(), vec![Arc::new(Int32Array::from(values))]).unwrap();
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema()),
        uri,
        Some(WriteParams {
            mode,
            enable_stable_row_ids: stable_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn values(dataset: &Dataset, indexed: bool) -> Vec<i32> {
    let mut scan = dataset.scan();
    scan.filter("id >= 0").unwrap().use_scalar_index(indexed);
    if indexed {
        scan.fast_search();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("@id_idx(BTree)"), "{plan}");
    }
    let batch = scan.try_into_batch().await.unwrap();
    let mut values = batch
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .to_vec();
    values.sort_unstable();
    values
}

async fn maintain(
    uri: &str,
    key_entrypoint: bool,
    capture: &Capture,
    expected_scan_rows: u64,
) -> Dataset {
    let dataset = Dataset::open(uri).await.unwrap();
    let mut store =
        StorageBase::from_dataset_for_read(dataset, StorageBaseOptions::new(schema(), "id"))
            .unwrap();
    let before = store.version();
    capture.take();
    if key_entrypoint {
        let prepared = store.prepare_key_index().await.unwrap();
        assert_eq!(Dataset::open(uri).await.unwrap().version().version, before);
        store.commit_prepared_key_index(prepared).await.unwrap();
    } else {
        let prepared = store
            .prepare_index_optimization(vec!["id_idx".into()])
            .await
            .unwrap();
        assert_eq!(Dataset::open(uri).await.unwrap().version().version, before);
        store
            .commit_prepared_index_optimization(prepared)
            .await
            .unwrap();
    }
    let executions = capture.take();
    // Measure the executed scan, not dataset_version (which is also retained
    // by native merges), or the final row count (which a full rebuild preserves).
    let scanned: u64 = executions
        .iter()
        .filter(|e| e.plan.contains("Read"))
        .map(|e| e.rows)
        .sum();
    assert_eq!(
        scanned, expected_scan_rows,
        "old data was rescanned: {executions:?}"
    );
    assert!(
        !executions
            .iter()
            .any(|e| e.message.contains("rebuilding this index")),
        "{executions:?}"
    );
    if expected_scan_rows > 0 {
        assert!(
            executions
                .iter()
                .any(|e| e.plan.contains("SortPreservingMerge")),
            "old sorted pages must be reused: {executions:?}"
        );
    }
    let current = Dataset::open(uri).await.unwrap();
    assert_eq!(values(&current, true).await, values(&current, false).await);
    println!(
        "key={key_entrypoint} snapshot={} scanned={scanned} indexed_rows={}",
        current.version().version,
        values(&current, true).await.len()
    );
    current
}

async fn unreadable_index_fails_preparation(key_entrypoint: bool, capture: &Capture) {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = write(uri, vec![10, 20], WriteMode::Create, false).await;
    dataset
        .create_index_builder(&["id"], IndexType::BTree, &ScalarIndexParams::default())
        .name("id_idx".into())
        .await
        .unwrap();
    let original_uuid = dataset.load_indices().await.unwrap()[0].uuid.to_string();
    write(uri, vec![30, 40], WriteMode::Append, false).await;

    // Hide only this fixture's index files. Fresh handles must really try to
    // open the existing segment, rather than reuse a cached reader.
    let indices = dir.path().join("_indices");
    let unavailable = dir.path().join("unavailable-indices");
    std::fs::rename(&indices, &unavailable).unwrap();
    let store = StorageBase::from_dataset_for_read(
        Dataset::open(uri).await.unwrap(),
        StorageBaseOptions::new(schema(), "id"),
    )
    .unwrap();
    let before = store.version();
    let result = if key_entrypoint {
        store.prepare_key_index().await.map(|_| ())
    } else {
        store
            .prepare_index_optimization(vec!["id_idx".into()])
            .await
            .map(|_| ())
    };
    let error = result.expect_err("unreadable planned BTree work must not report success");
    assert!(error.to_string().contains(&original_uuid), "{error}");
    assert_eq!(Dataset::open(uri).await.unwrap().version().version, before);

    // Once the index is readable again, retry uses the original sorted pages
    // and publishes complete coverage without a full rebuild.
    if indices.exists() {
        // The direct builder may have staged the new fragment before opening
        // the missing old segment. Only this fixture's uncommitted files exist
        // here; the original files remain in `unavailable`.
        std::fs::remove_dir_all(&indices).unwrap();
    }
    std::fs::rename(&unavailable, &indices).unwrap();
    let recovered = maintain(uri, key_entrypoint, capture, 2).await;
    assert_eq!(values(&recovered, true).await, vec![10, 20, 30, 40]);
}

async fn migrate_native_index(key_entrypoint: bool, stable_ids: bool, capture: &Capture) {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let mut dataset = write(uri, vec![10, 20], WriteMode::Create, stable_ids).await;
    dataset
        .create_index_builder(&["id"], IndexType::BTree, &ScalarIndexParams::default())
        .name("id_idx".into())
        .await
        .unwrap();
    let original_version = dataset.load_indices().await.unwrap()[0].dataset_version;
    write(uri, vec![30, 40], WriteMode::Append, stable_ids).await;
    let mut dataset = write(uri, vec![50, 60], WriteMode::Append, stable_ids).await;
    dataset
        .optimize_indices(&OptimizeOptions::merge(usize::MAX))
        .await
        .unwrap();
    assert_eq!(
        dataset.load_indices().await.unwrap()[0].dataset_version,
        original_version,
        "fixture must use the currently deployed native version semantics"
    );
    let native_snapshot = dataset.version().version;
    let before = values(&dataset, true).await;

    if !stable_ids || frag_reuse_with_stable_row_ids_enabled() {
        let metrics = compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 1000,
                defer_index_remap: true,
                excluded_fragment_ids: vec![0],
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(metrics.fragments_removed, 2);
        assert_eq!(metrics.fragments_added, 1);

        // Compaction alone is still a no-op for a covered single BTree. Its
        // old pages continue to need the mapping until an actual merge.
        let compacted_version = dataset.version().version;
        dataset = maintain(uri, key_entrypoint, capture, 0).await;
        assert_eq!(dataset.version().version, compacted_version);
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        assert!(!dataset
            .frag_reuse_index()
            .await
            .unwrap()
            .unwrap()
            .details
            .versions
            .is_empty());
    }

    write(uri, vec![70, 80], WriteMode::Append, stable_ids).await;
    let read_version = Dataset::open(uri).await.unwrap().version().version;
    let mut dataset = maintain(uri, key_entrypoint, capture, 2).await;
    assert_eq!(
        dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .find(|index| index.name == "id_idx")
            .unwrap()
            .dataset_version,
        read_version
    );
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert!(dataset
        .frag_reuse_index()
        .await
        .unwrap()
        .is_none_or(|fri| fri.details.versions.is_empty()));
    let old = Dataset::open(uri)
        .await
        .unwrap()
        .checkout_version(native_snapshot)
        .await
        .unwrap();
    assert_eq!(values(&old, true).await, before);
    assert_eq!(
        values(&dataset, true).await,
        vec![10, 20, 30, 40, 50, 60, 70, 80]
    );
    println!("key={key_entrypoint} stable_ids={stable_ids} native migration reused old pages");
}

#[tokio::test]
async fn native_reuse_survives_repeated_compaction_deletes_and_updates() {
    // This integration executable owns its subscriber, including events from
    // Lance's background tasks. The cases run sequentially within this test.
    let capture = Capture::default();
    tracing::subscriber::set_global_default(capture.clone()).unwrap();
    for key_entrypoint in [false, true] {
        unreadable_index_fails_preparation(key_entrypoint, &capture).await;
        for stable_ids in [false, true] {
            migrate_native_index(key_entrypoint, stable_ids, &capture).await;
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let mut dataset = write(uri, vec![10, 20], WriteMode::Create, stable_ids).await;
            dataset
                .create_index_builder(&["id"], IndexType::BTree, &ScalarIndexParams::default())
                .name("id_idx".into())
                .await
                .unwrap();
            write(uri, vec![30, 40], WriteMode::Append, stable_ids).await;
            write(uri, vec![50, 60], WriteMode::Append, stable_ids).await;
            let mut dataset = maintain(uri, key_entrypoint, &capture, 4).await;
            let mut retained = Vec::new();
            for round in 0..3 {
                retained.push((dataset.version().version, values(&dataset, true).await));
                if round == 1 {
                    dataset.delete("id = 30").await.unwrap();
                }
                let before_compaction = dataset.version().version;
                let result = compact_files(
                    &mut dataset,
                    CompactionOptions {
                        target_rows_per_fragment: 1000,
                        defer_index_remap: true,
                        excluded_fragment_ids: vec![0],
                        ..Default::default()
                    },
                    None,
                )
                .await;
                if stable_ids && !frag_reuse_with_stable_row_ids_enabled() {
                    // Lance 14 only permits this combination in debug builds.
                    // Release must reject it without publishing a new manifest;
                    // keep testing incremental updates after that rejection.
                    let error = result.expect_err("unsupported stable-ID remapping must fail");
                    assert!(
                        matches!(&error, lance::Error::NotSupported { .. }),
                        "{error}"
                    );
                    assert!(error.to_string().contains("stable row IDs"), "{error}");
                    let fresh = Dataset::open(uri).await.unwrap();
                    assert_eq!(fresh.version().version, before_compaction);
                    assert_eq!(values(&fresh, true).await, retained.last().unwrap().1);
                    assert_eq!(values(&fresh, false).await, retained.last().unwrap().1);
                    println!("key={key_entrypoint} stable-ID deferred remapping rejected without publication");
                    dataset = fresh;
                    break;
                }
                let metrics = result.unwrap();
                assert_eq!(metrics.fragments_removed, 2);
                assert_eq!(metrics.fragments_added, 1);
                write(
                    uri,
                    vec![70 + round * 20, 80 + round * 20],
                    WriteMode::Append,
                    stable_ids,
                )
                .await;
                dataset = maintain(uri, key_entrypoint, &capture, 2).await;
                cleanup_frag_reuse_index(&mut dataset).await.unwrap();
                assert!(
                    dataset
                        .frag_reuse_index()
                        .await
                        .unwrap()
                        .is_none_or(|fri| fri.details.versions.is_empty()),
                    "materialized BTree pages no longer need the old remapping history"
                );
                // Fresh sessions must still serve snapshots predating later
                // appends, deletion masks, compactions, and cleanup attempts.
                for (version, expected) in &retained {
                    let fresh = Dataset::open(uri)
                        .await
                        .unwrap()
                        .checkout_version(*version)
                        .await
                        .unwrap();
                    assert_eq!(&values(&fresh, true).await, expected);
                }
            }
            // Rewriting an indexed value must index the replacement row,
            // without rereading the unaffected old fragments.
            UpdateBuilder::new(Arc::new(dataset))
                .update_where("id = 20")
                .unwrap()
                .set("id", "120")
                .unwrap()
                .build()
                .unwrap()
                .execute()
                .await
                .unwrap();
            let dataset = maintain(uri, key_entrypoint, &capture, 1).await;
            let current = values(&dataset, true).await;
            assert!(!current.contains(&20));
            assert!(current.contains(&120));
            let version = dataset.version().version;
            assert_eq!(
                maintain(uri, key_entrypoint, &capture, 0)
                    .await
                    .version()
                    .version,
                version,
                "a fully covered single segment must remain a no-op"
            );
        }
    }
}
