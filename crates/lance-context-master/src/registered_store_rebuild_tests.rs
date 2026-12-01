use super::*;
use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field};
use lance::dataset::{WriteMode, WriteParams};
use lance_context_core::merge_write_scope::{CommitAuthorizer, MergeWriteScope};
use lance_context_core::CompactionConfig;
use lance_index::{scalar::ScalarIndexParams, IndexType};

const COLUMNS: [&str; 3] = ["event_id", "item_id", "parent_item_id"];

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(
        COLUMNS
            .iter()
            .map(|name| Field::new(*name, DataType::Int32, false))
            .collect::<Vec<_>>(),
    ))
}

async fn append(uri: &str, values: std::ops::Range<i32>, mode: WriteMode) -> lance::Dataset {
    let values: Vec<_> = values.collect();
    let batch = RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int32Array::from(values.clone())),
            Arc::new(Int32Array::from(
                values.iter().map(|i| i / 4).collect::<Vec<_>>(),
            )),
            Arc::new(Int32Array::from(
                values.iter().map(|i| i / 16).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    lance::Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema()),
        uri,
        Some(WriteParams {
            mode,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn fixture() -> (tempfile::TempDir, StorageBase) {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    append(uri, 0..64, WriteMode::Create).await;
    for fragment in 1..16 {
        append(uri, fragment * 64..(fragment + 1) * 64, WriteMode::Append).await;
    }
    let mut dataset = lance::Dataset::open(uri).await.unwrap();
    for column in COLUMNS {
        dataset
            .create_index_builder(&[column], IndexType::BTree, &ScalarIndexParams::default())
            .name(format!("{column}_idx"))
            .await
            .unwrap();
    }
    let store = StorageBase::from_dataset(dataset, StorageBaseOptions::new(schema(), "event_id"))
        .await
        .unwrap();
    assert!(store
        .dataset()
        .load_indices()
        .await
        .unwrap()
        .iter()
        .any(|i| i.fields.is_empty() && i.name.to_lowercase().contains("wal")));
    assert!(!index_work(&store, KeyIndexType::Btree)
        .await
        .unwrap()
        .needed());
    (dir, store)
}

async fn compact(store: &mut StorageBase) {
    let prepared = store
        .prepare_compaction(CompactionConfig {
            min_fragments: 2,
            target_rows_per_fragment: 100_000,
            max_source_fragments: Some(8),
            num_threads: Some(1),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(
        store
            .commit_prepared_compaction(prepared)
            .await
            .unwrap()
            .fragments_removed
            > 0
    );
}

async fn history_len(dataset: &lance::Dataset) -> usize {
    dataset
        .frag_reuse_index()
        .await
        .unwrap()
        .map_or(0, |h| h.details.versions.len())
}

async fn reopen_snapshot(dataset: &lance::Dataset) -> lance::Dataset {
    // Use a fresh session so a warm page/remap cache cannot hide a history
    // cleanup error when checking a retained version.
    lance::Dataset::open(dataset.uri())
        .await
        .unwrap()
        .checkout_version(dataset.version_id())
        .await
        .unwrap()
}

async fn verify_reads(dataset: &lance::Dataset, extra: bool, deleted: bool) {
    for (column, value, count) in [
        ("event_id", 7, usize::from(!deleted)),
        ("event_id", 935, 1),
        ("event_id", 1024, usize::from(extra)),
        ("item_id", 7, 4),
        ("item_id", 235, 4),
        ("parent_item_id", 7, 16),
        ("parent_item_id", 55, 16),
    ] {
        let mut scan = dataset.scan();
        scan.filter(&format!("{column} = {value}")).unwrap();
        scan.project(&["event_id"]).unwrap();
        scan.fast_search();
        let plan = scan.create_plan().await.unwrap();
        let mut pending = vec![plan.as_ref()];
        let mut used_index = false;
        while let Some(node) = pending.pop() {
            used_index |= node
                .downcast_ref::<lance::io::exec::scalar_index::ScalarIndexExec>()
                .is_some();
            pending.extend(node.children().into_iter().map(|child| child.as_ref()));
        }
        assert!(used_index, "{column} must use its BTree");
        assert_eq!(
            scan.try_into_batch().await.unwrap().num_rows(),
            count,
            "{column}={value}"
        );
    }
}

#[derive(Debug)]
struct NoPreparationCommit;
impl CommitAuthorizer for NoPreparationCommit {
    fn authorize<'a>(
        &'a self,
        _resource: &'a str,
        _version: u64,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async { Err(lance::Error::io("unexpected preparation commit")) })
    }
}

async fn prepare_without_commit(uri: &str) -> PreparedIndexes {
    let before = lance::Dataset::open(uri).await.unwrap().version_id();
    let scope = MergeWriteScope::with_preparation_authorizer(Arc::new(NoPreparationCommit));
    let prepared = scope
        .run(async {
            let dataset = StorageBase::load_with_options(uri, None, None)
                .await
                .unwrap();
            let store = StorageBase::from_dataset_for_read(
                dataset,
                StorageBaseOptions::new(schema(), "event_id"),
            )
            .unwrap();
            prepare_index_rebuilds(&store, KeyIndexType::Btree)
                .await
                .unwrap()
        })
        .await;
    assert!(scope.completed_steps() > 0);
    assert_eq!(
        lance::Dataset::open(uri).await.unwrap().version_id(),
        before
    );
    prepared
}

#[tokio::test]
async fn full_rebuild_after_compaction_then_incremental_sweeps() {
    for prepared in [false, true] {
        let (dir, mut store) = fixture().await;
        let original = store.dataset().clone();
        compact(&mut store).await;
        compact(&mut store).await;
        let compacted = store.dataset().clone();
        compacted
            .tags()
            .create("before-rebuild", compacted.version_id())
            .await
            .unwrap();
        let old_indexes = compacted.load_indices().await.unwrap();
        assert_eq!(history_len(&compacted).await, 2);
        assert!(
            !index_work(&store, KeyIndexType::Btree)
                .await
                .unwrap()
                .needed(),
            "logical coverage is complete even though old addresses need remapping"
        );
        if prepared {
            let work = prepare_without_commit(dir.path().to_str().unwrap()).await;
            commit_prepared_indexes(&mut store, work).await.unwrap();
        } else {
            rebuild_indexes(&mut store, KeyIndexType::Btree)
                .await
                .unwrap();
        }
        let indexes = store.dataset().load_indices().await.unwrap();
        for column in COLUMNS {
            let name = format!("{column}_idx");
            let old = old_indexes.iter().find(|index| index.name == name).unwrap();
            let rebuilt = indexes.iter().find(|index| index.name == name).unwrap();
            assert_ne!(rebuilt.uuid, old.uuid, "{name} must be fully replaced");
            assert!(store
                .dataset()
                .get_fragments()
                .iter()
                .all(|fragment| rebuilt
                    .fragment_bitmap
                    .as_ref()
                    .unwrap()
                    .contains(fragment.id() as u32)));
        }
        assert_eq!(history_len(store.dataset()).await, 0);
        verify_reads(store.dataset(), false, false).await;
        verify_reads(&reopen_snapshot(&compacted).await, false, false).await;
        verify_reads(&reopen_snapshot(&original).await, false, false).await;

        let version = store.version();
        let work = prepare_indexes(&store, KeyIndexType::Btree).await.unwrap();
        commit_prepared_indexes(&mut store, work).await.unwrap();
        maintain_indexes(&mut store, KeyIndexType::Btree)
            .await
            .unwrap();
        assert_eq!(
            store.version(),
            version,
            "covered periodic sweeps must not commit"
        );
        assert_eq!(store.dataset().load_indices().await.unwrap(), indexes);

        append(dir.path().to_str().unwrap(), 1024..1088, WriteMode::Append).await;
        store.reload().await.unwrap();
        assert_eq!(
            index_work(&store, KeyIndexType::Btree)
                .await
                .unwrap()
                .extend
                .len(),
            3
        );
        if prepared {
            let work = prepare_indexes(&store, KeyIndexType::Btree).await.unwrap();
            commit_prepared_indexes(&mut store, work).await.unwrap();
        } else {
            maintain_indexes(&mut store, KeyIndexType::Btree)
                .await
                .unwrap();
        }
        verify_reads(store.dataset(), true, false).await;
        assert!(!index_work(&store, KeyIndexType::Btree)
            .await
            .unwrap()
            .needed());
        assert_eq!(store.dataset().count_rows(None).await.unwrap(), 1088);
    }
}

#[tokio::test]
async fn prepared_full_rebuild_preserves_concurrent_append_and_delete() {
    let (dir, mut store) = fixture().await;
    compact(&mut store).await;
    let snapshot = store.dataset().clone();
    let uri = dir.path().to_str().unwrap();
    let work = prepare_without_commit(uri).await;
    append(uri, 1024..1088, WriteMode::Append).await;
    lance::Dataset::open(uri)
        .await
        .unwrap()
        .delete("event_id = 7")
        .await
        .unwrap();
    commit_prepared_indexes(&mut store, work).await.unwrap();
    assert_eq!(store.dataset().count_rows(None).await.unwrap(), 1087);
    for column in COLUMNS {
        assert_eq!(
            store
                .dataset()
                .unindexed_fragments(&format!("{column}_idx"))
                .await
                .unwrap()
                .len(),
            1,
            "append during the build is left for incremental maintenance"
        );
    }
    maintain_indexes(&mut store, KeyIndexType::Btree)
        .await
        .unwrap();
    verify_reads(store.dataset(), true, true).await;
    verify_reads(&reopen_snapshot(&snapshot).await, false, false).await;
}

#[tokio::test]
async fn prepared_full_rebuild_rejects_rewritten_source_or_replaced_index() {
    for rewrite in [true, false] {
        let (dir, mut store) = fixture().await;
        let uri = dir.path().to_str().unwrap();
        let work = prepare_without_commit(uri).await;
        if rewrite {
            compact(&mut store).await;
        } else {
            lance::Dataset::open(uri)
                .await
                .unwrap()
                .create_index_builder(
                    &["event_id"],
                    IndexType::BTree,
                    &ScalarIndexParams::default(),
                )
                .name("event_id_idx".into())
                .replace(true)
                .await
                .unwrap();
        }
        let before = lance::Dataset::open(uri).await.unwrap().version_id();
        let error = commit_prepared_indexes(&mut store, work)
            .await
            .expect_err("stale build must fail");
        let expected = if rewrite {
            "index source fragment changed; reprepare"
        } else {
            "index metadata changed; reprepare"
        };
        assert!(error.to_string().contains(expected), "{error}");
        assert_eq!(
            lance::Dataset::open(uri).await.unwrap().version_id(),
            before
        );
        store.reload().await.unwrap();
        verify_reads(store.dataset(), false, false).await;
    }
}

#[tokio::test]
async fn full_rebuild_preserves_configured_primary_type() {
    for kind in [KeyIndexType::Btree, KeyIndexType::Zonemap] {
        let dir = tempfile::tempdir().unwrap();
        let dataset = append(dir.path().to_str().unwrap(), 0..64, WriteMode::Create).await;
        let mut options = StorageBaseOptions::new(schema(), "event_id");
        options.key_index_type = kind;
        let mut store = StorageBase::from_dataset(dataset, options).await.unwrap();
        rebuild_indexes(&mut store, kind).await.unwrap();
        let before = store.dataset().load_indices().await.unwrap();
        let before = before.iter().find(|index| index.fields == [0]).unwrap();
        let old_uuid = before.uuid;
        let old_details = before.index_details.clone();
        rebuild_indexes(&mut store, kind).await.unwrap();
        let after = store.dataset().load_indices().await.unwrap();
        let after = after.iter().find(|index| index.fields == [0]).unwrap();
        assert_ne!(after.uuid, old_uuid);
        assert_eq!(after.index_details, old_details);
        assert_eq!(
            store
                .dataset()
                .count_rows(Some("event_id = 7".into()))
                .await
                .unwrap(),
            1
        );
        let version = store.version();
        maintain_indexes(&mut store, kind).await.unwrap();
        assert_eq!(store.version(), version);
    }
}
