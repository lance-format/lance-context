//! Retain a registered table's exact post-index version before its task completes.
use std::collections::BTreeSet;

use lance::{index::DatasetIndexExt, Dataset, Error, Result};
use lance_context_core::{KeyIndexType, StorageBase};

use crate::{registered_store, state::MasterState};

pub(crate) async fn prepare(state: &MasterState, target: &str, tag: &str) -> Result<u64> {
    if state.registered_target(target).is_none()
        || !matches!(state.config.key_index_type, KeyIndexType::Btree)
    {
        return Err(Error::invalid_input(
            "index snapshots require a registered table with BTree key indexes",
        ));
    }
    let uri = state
        .target_uri(target)
        .await?
        .ok_or_else(|| Error::invalid_input("unknown snapshot target"))?;
    let mut store = registered_store::open(state, &uri).await?;
    index_and_tag(&mut store, tag).await
}

// The scheduler retains table ownership throughout indexing and tag publication.
// Business writers must be quiescent: this is not a distributed write barrier.
async fn index_and_tag(store: &mut StorageBase, tag: &str) -> Result<u64> {
    lance::dataset::refs::check_valid_tag(tag)?;
    match store.dataset().tags().get_version(tag).await {
        Ok(version) => {
            validate_coverage(&store.dataset().checkout_version(version).await?).await?;
            return Ok(version); // Recover a lost task response without moving its tag.
        }
        Err(Error::RefNotFound { .. }) => {}
        Err(error) => return Err(error),
    }
    // Refresh before planning a new snapshot; retries above keep their retained version.
    store.refresh_latest().await?;
    if store.pending_wal_generations().await? != 0 {
        return Err(Error::invalid_input(
            "index snapshot requires all published WAL to be merged",
        ));
    }
    registered_store::maintain_indexes(store, KeyIndexType::Btree).await?;
    let dataset = store.dataset();
    validate_coverage(dataset).await?;
    let version = dataset.version().version;
    // Never reload latest here: it may name fragments this build did not index.
    // Index and tag commits are separate; a failed tag write never reports success.
    match dataset.tags().create(tag, version).await {
        Ok(()) => Ok(version),
        Err(Error::RefConflict { .. }) => {
            let retained = dataset.tags().get_version(tag).await?;
            validate_coverage(&dataset.checkout_version(retained).await?).await?;
            Ok(retained)
        }
        Err(error) => Err(error),
    }
}

async fn validate_coverage(dataset: &Dataset) -> Result<()> {
    let indices = dataset.load_indices().await?;
    let names: BTreeSet<_> = indices
        .iter()
        .filter(|index| {
            index
                .index_details
                .as_ref()
                .is_some_and(|details| details.type_url.ends_with("BTreeIndexDetails"))
        })
        .map(|index| &index.name)
        .collect();
    if names.is_empty() {
        return Err(Error::invalid_input(
            "index snapshot requires a BTree index",
        ));
    }
    for name in names {
        let covered = dataset.get_fragments().iter().all(|fragment| {
            u32::try_from(fragment.id()).ok().is_some_and(|id| {
                indices
                    .iter()
                    .filter(|index| &index.name == name)
                    .any(|index| {
                        index
                            .fragment_bitmap
                            .as_ref()
                            .is_some_and(|bitmap| bitmap.contains(id))
                    })
            })
        });
        if !covered {
            return Err(Error::invalid_input(format!(
                "index snapshot requires full BTree coverage for {name}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field, Schema};
    use lance::dataset::{WriteMode, WriteParams};
    use lance_context_core::{CompactionConfig, StorageBaseOptions};
    use lance_index::{optimize::OptimizeOptions, scalar::ScalarIndexParams, IndexType};
    use std::sync::Arc;

    #[tokio::test]
    async fn index_snapshot_keeps_its_commit_across_later_writes_and_retry() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("key", DataType::Int32, false)]));
        let rows = |value| {
            RecordBatchIterator::new(
                vec![Ok(RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(Int32Array::from(vec![value]))],
                )
                .unwrap())],
                schema.clone(),
            )
        };
        let original = Dataset::write(rows(1), uri, None).await.unwrap();
        let before = original.version().version;
        let mut store =
            StorageBase::from_dataset(original, StorageBaseOptions::new(schema.clone(), "key"))
                .await
                .unwrap();
        let version = index_and_tag(&mut store, "resume-test").await.unwrap();
        assert!(version > before);
        let indexed = Dataset::open(uri).await.unwrap();
        let indices = indexed.load_indices().await.unwrap();
        assert_eq!(
            index_and_tag(&mut store, "resume-unchanged").await.unwrap(),
            version,
            "a new snapshot tag must reuse fully covered indexes"
        );
        let unchanged = Dataset::open(uri).await.unwrap();
        assert_eq!(unchanged.version().version, version);
        assert_eq!(unchanged.load_indices().await.unwrap(), indices);
        let later = Dataset::write(
            rows(2),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert!(validate_coverage(&later).await.is_err());
        assert_eq!(
            index_and_tag(&mut store, "resume-test").await.unwrap(),
            version
        );
        let pinned = later.checkout_version(version).await.unwrap();
        assert_eq!(pinned.count_rows(None).await.unwrap(), 1);
        assert_eq!(later.count_rows(None).await.unwrap(), 2);
        validate_coverage(&pinned).await.unwrap();
        // A new task opens latest before planning its incremental maintenance.
        store.refresh_latest().await.unwrap();
        let extended = index_and_tag(&mut store, "resume-next").await.unwrap();
        assert!(extended > later.version().version);
        let snapshot = later.checkout_version(extended).await.unwrap();
        assert_eq!(snapshot.count_rows(None).await.unwrap(), 2);
        validate_coverage(&snapshot).await.unwrap();
        let key = snapshot.load_indices_by_name("id_idx").await.unwrap();
        assert_eq!(key.len(), 1);
        assert!(
            key[0].dataset_version < later.version().version,
            "extend the existing sorted index instead of rebuilding it"
        );
        assert_eq!(
            later.tags().get_version("resume-test").await.unwrap(),
            version
        );
    }

    #[tokio::test]
    async fn index_snapshot_reuses_secondary_deltas_and_compacted_indexes() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int32, false),
            Field::new("value", DataType::Int32, false),
        ]));
        let rows = |value| {
            RecordBatchIterator::new(
                vec![Ok(RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int32Array::from(vec![value])),
                        Arc::new(Int32Array::from(vec![value * 10])),
                    ],
                )
                .unwrap())],
                schema.clone(),
            )
        };
        let mut dataset = Dataset::write(rows(1), uri, None).await.unwrap();
        dataset
            .create_index_builder(&["value"], IndexType::BTree, &ScalarIndexParams::default())
            .await
            .unwrap();
        let mut store =
            StorageBase::from_dataset(dataset, StorageBaseOptions::new(schema.clone(), "key"))
                .await
                .unwrap();
        // Create the missing primary while retaining the existing secondary.
        let first = index_and_tag(&mut store, "resume-first").await.unwrap();
        let mut appended = Dataset::write(
            rows(2),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        appended
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        for name in ["id_idx", "value_idx"] {
            assert_eq!(appended.load_indices_by_name(name).await.unwrap().len(), 2);
        }
        // The store is deliberately stale. Refresh before planning a new tag,
        // then merge the already covered deltas without rebuilding either index.
        let merged = index_and_tag(&mut store, "resume-merged").await.unwrap();
        for name in ["id_idx", "value_idx"] {
            let indices = store.dataset().load_indices_by_name(name).await.unwrap();
            assert_eq!(indices.len(), 1);
            assert!(indices[0].dataset_version < appended.version().version);
        }
        let compacted = store
            .compact(Some(CompactionConfig {
                target_rows_per_fragment: 1024,
                ..Default::default()
            }))
            .await
            .unwrap();
        assert!(compacted.fragments_removed > 0);
        let version = store.version();
        let indices = store.dataset().load_indices().await.unwrap();
        assert_eq!(
            index_and_tag(&mut store, "resume-compacted").await.unwrap(),
            version,
            "compaction's fragment remapping must not force a new index build"
        );
        assert_eq!(store.dataset().load_indices().await.unwrap(), indices);

        // Subsequent extension must retain the remapping needed by old snapshots.
        Dataset::write(
            rows(3),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let extended = index_and_tag(&mut store, "resume-extended").await.unwrap();
        for (tag, version, count) in [
            ("resume-first", first, 1),
            ("resume-merged", merged, 2),
            ("resume-compacted", version, 2),
            ("resume-extended", extended, 3),
        ] {
            let latest = Dataset::open(uri).await.unwrap();
            assert_eq!(latest.tags().get_version(tag).await.unwrap(), version);
            let snapshot = latest.checkout_version(version).await.unwrap();
            validate_coverage(&snapshot).await.unwrap();
            for (column, index) in [("key", "id_idx"), ("value", "value_idx")] {
                let mut scan = snapshot.scan();
                scan.filter(&format!("{column} >= 0"))
                    .unwrap()
                    .fast_search();
                let plan = scan.explain_plan(false).await.unwrap();
                assert!(plan.contains(&format!("@{index}(BTree)")), "{plan}");
                assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), count);
            }
        }
    }
}
