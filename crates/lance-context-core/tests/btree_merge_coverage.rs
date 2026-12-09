//! Rewriting BTree pages must not turn stale index values into current ones.
use std::sync::Arc;

use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field, Schema};
use lance::dataset::optimize::{compact_files, CompactionOptions};
use lance::dataset::transaction::{DataOverlayGroup, Operation};
use lance::dataset::{WriteDestination, WriteParams};
use lance::index::DatasetIndexExt;
use lance::Dataset;
use lance_file::writer::FileWriterOptions;
use lance_index::{scalar::ScalarIndexParams, IndexType};
use lance_io::utils::CachedFileSize;
use lance_table::feature_flags::{can_write_dataset, FLAG_UNSTABLE_DATA_OVERLAY_FILES};
use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
use lance_table::format::{DataFile, IndexMetadata};
use roaring::RoaringBitmap;

async fn table(uri: &str) -> Dataset {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..18)),
            Arc::new(Int32Array::from_iter_values((0..18).map(|id| id * 10))),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: 6,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // A committed index makes compaction record the deferred row mapping.
    dataset
        .create_index_builder(&["id"], IndexType::BTree, &ScalarIndexParams::default())
        .name("id_idx".into())
        .await
        .unwrap();
    dataset
}

async fn commit(dataset: Dataset, operation: Operation) -> Dataset {
    let version = dataset.version().version;
    Dataset::commit(
        WriteDestination::Dataset(Arc::new(dataset)),
        operation,
        Some(version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap()
}

async fn overlay(dataset: Dataset) -> Dataset {
    let field = dataset.schema().field("val").unwrap().id;
    let schema = dataset.schema().project_by_ids(&[field], true);
    let format = dataset.manifest().data_storage_format.lance_file_format();
    let path = dataset.data_dir().join("value-overlay.lance");
    let output = dataset
        .object_store(None)
        .await
        .unwrap()
        .create(&path)
        .await
        .unwrap();
    let mut writer =
        lance_file::versions::create_writer(format, output, schema, FileWriterOptions::default())
            .unwrap();
    writer
        .write_column(0, Arc::new(Int32Array::from(vec![999])))
        .await
        .unwrap();
    let summary = writer.finish().await.unwrap();
    let mut file = DataFile::new_unstarted("value-overlay.lance", format);
    file.fields = writer
        .field_id_to_column_indices()
        .iter()
        .map(|(field, _)| *field as i32)
        .collect::<Vec<_>>()
        .into();
    file.column_indices = writer
        .field_id_to_column_indices()
        .iter()
        .map(|(_, column)| *column as i32)
        .collect::<Vec<_>>()
        .into();
    file.file_size_bytes = CachedFileSize::new(summary.size_bytes);
    commit(
        dataset,
        Operation::DataOverlay {
            groups: vec![DataOverlayGroup {
                fragment_id: 2,
                overlays: vec![DataOverlayFile {
                    data_file: file,
                    coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([0])),
                    committed_version: 0,
                }],
            }],
        },
    )
    .await
}

async fn replace_column(dataset: Dataset) -> Dataset {
    let schema = dataset.schema().project(&["val"]).unwrap();
    let batch = RecordBatch::try_new(
        Arc::new(Schema::from(&schema)),
        vec![Arc::new(Int32Array::from(vec![999; 6]))],
    )
    .unwrap();
    let replacement = dataset
        .get_fragment(2)
        .unwrap()
        .write_columns(futures::stream::iter([Ok(batch)]), &schema)
        .await
        .unwrap();
    commit(
        dataset,
        Operation::DataReplacement {
            replacements: vec![replacement],
        },
    )
    .await
}

async fn stage(dataset: &mut Dataset, registered: bool) -> Vec<IndexMetadata> {
    let index = dataset
        .create_index_builder(&["val"], IndexType::BTree, &ScalarIndexParams::default())
        .name("val_idx".into())
        .execute_uncommitted()
        .await
        .unwrap();
    if registered {
        dataset
            .commit_existing_index_segments("val_idx", "val", vec![index])
            .await
            .unwrap();
        dataset.load_indices_by_name("val_idx").await.unwrap()
    } else {
        vec![index]
    }
}

async fn ids(dataset: &Dataset, value: i32, indexed: bool) -> Vec<i32> {
    let mut scan = dataset.scan();
    scan.project(&["id"]).unwrap();
    scan.filter(&format!("val = {value}")).unwrap();
    scan.use_scalar_index(indexed);
    let batch = scan.try_into_batch().await.unwrap();
    let mut result = batch
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .to_vec();
    result.sort_unstable();
    result
}

async fn unsupported_overlay_rejects_index_publication() {
    let dir = tempfile::tempdir().unwrap();
    let mut dataset = table(dir.path().to_str().unwrap()).await;
    let source = stage(&mut dataset, false).await;
    // The raw transaction constructs an overlay manifest even when a release
    // client cannot subsequently write it. Publishing index pages must retain
    // that capability gate, after the coverage validation succeeds.
    let mut dataset = overlay(dataset).await;
    let before = dataset.version().version;
    let merged = dataset.merge_existing_index_segments(source).await.unwrap();
    assert_eq!(
        merged.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 1]))
    );
    let error = dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .expect_err("unsupported overlay datasets must reject index publication");
    assert!(
        matches!(error, lance::Error::NotSupported { .. }),
        "{error}"
    );
    assert_eq!(dataset.version().version, before);
    assert_eq!(dataset.latest_version_id().await.unwrap(), before);
    println!("unsupported overlay publication rejected without advancing the manifest");
}

#[tokio::test]
async fn merging_keeps_stale_values_off_the_index_path() {
    let overlays_enabled = can_write_dataset(FLAG_UNSTABLE_DATA_OVERLAY_FILES);
    if !overlays_enabled {
        unsupported_overlay_rejects_index_publication().await;
    }
    let mut cases = 0;
    for registered in [false, true] {
        for compact in [false, true] {
            for change in ["overlay", "replace", "restore_overlay", "restore_delete"] {
                // Debug enables overlays; release can exercise the same cases
                // with LANCE_ENABLE_UNSTABLE_DATA_OVERLAY_FILES explicitly set.
                if !overlays_enabled && matches!(change, "overlay" | "restore_overlay") {
                    continue;
                }
                let dir = tempfile::tempdir().unwrap();
                let mut dataset = table(dir.path().to_str().unwrap()).await;
                let before_change = dataset.version().version;
                match change {
                    "restore_overlay" => dataset = overlay(dataset).await,
                    "restore_delete" => {
                        dataset.delete("id = 12").await.unwrap();
                    }
                    _ => {}
                }
                let mut source = stage(&mut dataset, registered).await;
                match change {
                    "overlay" => dataset = overlay(dataset).await,
                    "replace" => dataset = replace_column(dataset).await,
                    _ => {
                        dataset = dataset.checkout_version(before_change).await.unwrap();
                        dataset.restore().await.unwrap();
                    }
                }
                let expected_coverage = if compact {
                    let result = compact_files(
                        &mut dataset,
                        CompactionOptions {
                            target_rows_per_fragment: 1000,
                            defer_index_remap: true,
                            excluded_fragment_ids: vec![2],
                            ..Default::default()
                        },
                        None,
                    )
                    .await
                    .unwrap();
                    assert_eq!(result.fragments_removed, 2);
                    assert_eq!(result.fragments_added, 1);
                    dataset
                        .get_fragments()
                        .iter()
                        .map(|fragment| fragment.id() as u32)
                        .filter(|id| *id != 2)
                        .collect::<RoaringBitmap>()
                } else {
                    RoaringBitmap::from_iter([0, 1])
                };
                if registered && !change.starts_with("restore_") {
                    source = dataset.load_indices_by_name("val_idx").await.unwrap();
                }
                let before_merge = dataset.version().version;
                let merged = dataset.merge_existing_index_segments(source).await.unwrap();
                assert_eq!(merged.dataset_version, before_merge);
                assert_eq!(merged.fragment_bitmap.as_ref(), Some(&expected_coverage));
                if registered && change == "overlay" {
                    // The direct publisher must also refuse to silently drop
                    // previously registered coverage. After verifying that
                    // guard, replace only this fixture's index definition so
                    // reads exercise the merged pages plus the scan fallback.
                    let error = dataset
                        .commit_existing_index_segments("val_idx", "val", vec![merged.clone()])
                        .await
                        .expect_err("partial replacement must not orphan registered coverage");
                    assert!(
                        error.to_string().contains("would orphan fragments"),
                        "{error}"
                    );
                    assert_eq!(dataset.version().version, before_merge);
                    dataset.drop_index("val_idx").await.unwrap();
                }
                dataset
                    .commit_existing_index_segments("val_idx", "val", vec![merged])
                    .await
                    .unwrap();
                let current = Dataset::open(dir.path().to_str().unwrap()).await.unwrap();
                let mut scan = current.scan();
                scan.filter("val = 0").unwrap().use_scalar_index(true);
                let plan = scan.explain_plan(false).await.unwrap();
                assert!(plan.contains("@val_idx(BTree)"), "{plan}");
                for value in (0..18).map(|id| id * 10).chain([999]) {
                    assert_eq!(
                        ids(&current, value, true).await,
                        ids(&current, value, false).await,
                        "registered={registered} compact={compact} change={change} value={value}"
                    );
                }
                cases += 1;
            }
        }
    }
    println!("validated {cases} coverage cases; overlays_enabled={overlays_enabled}");
}
