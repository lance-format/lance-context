//! Maintenance of registered tables using their persisted schema and indexes.

use std::{collections::BTreeMap, sync::Arc};

use arrow_schema::Schema;
use chrono::Utc;
use lance::index::{DatasetIndexExt, DatasetIndexInternalExt};
use lance::Result;
use lance_context_core::{
    KeyIndexType, PreparedIndexOptimization, PreparedKeyIndex, StorageBase, StorageBaseOptions,
};
use lance_index::optimize::OptimizeOptions;

use crate::{state::MasterState, stats_store::StatRow};

pub(crate) async fn open(state: &MasterState, uri: &str) -> Result<StorageBase> {
    let dataset = StorageBase::load_with_options(uri, None, state.rollout_session.clone()).await?;
    let schema = Arc::new(Schema::from(dataset.schema()));
    let keys: Vec<_> = schema
        .fields()
        .iter()
        .filter(|field| {
            field
                .metadata()
                .get("lance-schema:unenforced-primary-key")
                .is_some_and(|v| v == "true")
        })
        .collect();
    if keys.len() != 1 {
        return Err(lance::Error::invalid_input(
            "maintenance requires one declared primary key",
        ));
    }
    let key_column = keys[0].name().to_string();
    let mut options = StorageBaseOptions::new(schema, key_column);
    options.session = state.rollout_session.clone();
    options.key_index_type = state.config.key_index_type;
    options.pending_generations_max = Some(0);
    // Metadata inspection and index preparation must not initialize a WAL index
    // before table ownership. Maintenance only needs the existing base handle.
    StorageBase::from_dataset_for_read(dataset, options)
}

#[derive(Default)]
pub(crate) struct IndexWork {
    create_key: bool,
    extend: Vec<String>,
}

impl IndexWork {
    pub(crate) fn needed(&self) -> bool {
        self.create_key || !self.extend.is_empty()
    }
}

/// Inspect index metadata, including Lance's fragment-reuse mapping and the union
/// of same-name deltas. This never scans table rows or observes worker WAL.
pub(crate) async fn index_work(store: &StorageBase, key_type: KeyIndexType) -> Result<IndexWork> {
    let dataset = store.dataset();
    let key_id = dataset
        .schema()
        .field(store.key_column())
        .ok_or_else(|| lance::Error::invalid_input("missing declared key column"))?
        .id;
    let key_details = match key_type {
        KeyIndexType::Btree => "BTreeIndexDetails",
        KeyIndexType::Zonemap => "ZoneMapIndexDetails",
    };
    let mut work = IndexWork {
        create_key: true,
        ..Default::default()
    };
    let mut names = BTreeMap::new();
    for index in dataset.load_indices().await?.iter() {
        let (segments, optimizable) = names.entry(index.name.clone()).or_insert((0_usize, true));
        // A named optimization rejects the whole group if any segment carries
        // covering fields. Still recognize a covering primary below: replacing
        // it would silently discard its carried columns.
        *optimizable &= index.covering_fields.is_empty();
        let Some(details) = &index.index_details else {
            continue;
        };
        let is_key = index
            .fields
            .iter()
            .copied()
            .filter(|id| !index.covering_fields.contains(id))
            .eq([key_id])
            && details.type_url.ends_with(key_details);
        work.create_key &= !is_key;
        if is_key || details.type_url.ends_with("BTreeIndexDetails") {
            *segments += 1;
        }
    }
    for (name, (segments, optimizable)) in names {
        if !optimizable || segments == 0 {
            continue;
        }
        // Reuse existing segments, including fully covered deltas. Only a
        // covered single segment can skip Lance's incremental merge entirely.
        if segments > 1 || !dataset.unindexed_fragments(&name).await?.is_empty() {
            work.extend.push(name);
        }
    }
    Ok(work)
}

/// Create a missing configured key index; reuse and merge existing indexes
/// when coverage is incomplete or they have multiple segments.
/// Callers hold the existing maintenance fence; a queued task rechecks current
/// coverage so another index task completing first cannot force a rebuild.
pub(crate) async fn maintain_indexes(
    store: &mut StorageBase,
    key_type: KeyIndexType,
) -> Result<()> {
    // Use the same reusable segment builder in both execution modes. Inline
    // callers retain table ownership while preparing and publishing the files.
    let prepared = prepare_indexes(store, key_type).await?;
    commit_prepared_indexes(store, prepared).await
}

pub(crate) struct PreparedIndexes {
    key: Option<PreparedKeyIndex>,
    updates: Option<PreparedIndexOptimization>,
}

/// Use the same coverage plan as ordinary execution, but build files before
/// acquiring the table writer. Reuse existing segments and build uncovered rows;
/// only an index Lance cannot safely reuse is replaced.
pub(crate) async fn prepare_indexes(
    store: &StorageBase,
    key_type: KeyIndexType,
) -> Result<PreparedIndexes> {
    let mut work = index_work(store, key_type).await?;
    let key = if work.create_key {
        let key = store.prepare_key_index().await?;
        // The configured primary may replace an index of the wrong type.
        // Do not also extend the definition that this commit will replace.
        work.extend.retain(|name| name != key.name());
        Some(key)
    } else {
        None
    };
    let updates = if work.extend.is_empty() {
        None
    } else {
        Some(store.prepare_index_optimization(work.extend).await?)
    };
    Ok(PreparedIndexes { key, updates })
}

pub(crate) async fn commit_prepared_indexes(
    store: &mut StorageBase,
    prepared: PreparedIndexes,
) -> Result<()> {
    if let Some(key) = prepared.key {
        store.commit_prepared_key_index(key).await?;
    }
    if let Some(updates) = prepared.updates {
        store.commit_prepared_index_optimization(updates).await?;
    }
    // Index publication defines success. Reclaiming unused remap history is
    // separate maintenance and must not turn a committed index into a failure.
    Ok(())
}

/// Reclaim only history no current index needs. Run in its own fenced
/// maintenance execution after index publication has completed: a cleanup
/// commit can fail or need reconciliation without changing the index outcome.
/// Older snapshots retain their original manifests and mappings.
pub(crate) async fn cleanup_index_remapping(store: &StorageBase) -> Result<()> {
    let mut dataset = store.dataset().clone();
    lance::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut dataset).await
}

/// Return the exact post-index handle; callers can retain it without opening latest.
pub(crate) async fn indexed_dataset(store: &StorageBase) -> Result<lance::Dataset> {
    let mut dataset = store.dataset().clone();
    let names = dataset
        .load_indices()
        .await?
        .iter()
        .filter(|index| {
            index
                .index_details
                .as_ref()
                .is_some_and(|details| details.type_url.ends_with("BTreeIndexDetails"))
        })
        .map(|index| index.name.clone())
        .collect();
    dataset
        .optimize_indices(&OptimizeOptions::merge(usize::MAX).index_names(names))
        .await?;
    Ok(dataset)
}

/// Observe only metadata; a cold master must not claim any worker's WAL shard.
pub(crate) async fn observe(
    state: &MasterState,
    name: &str,
    uri: &str,
    previous: Option<&StatRow>,
) -> Result<(StatRow, bool, usize)> {
    tokio::time::timeout(std::time::Duration::from_secs(60), async {
        let store = open(state, uri).await?;
        let version = store.version() as i64;
        let (pending, shard_max) = store.pending_wal_generation_counts().await?;
        let pending = pending as i64;
        if let Some(previous) = previous.filter(|row| row.uri == uri && row.version == version) {
            let mut row = previous.clone();
            row.uri = uri.into();
            row.pending_wal_generations = pending;
            row.scanned_at = Utc::now().timestamp_millis();
            return Ok((row, true, shard_max));
        }
        Ok((
            StatRow {
                name: name.into(),
                uri: uri.into(),
                version,
                row_count: store.dataset().count_rows(None).await? as i64,
                fragment_count: store.compaction_stats().total_fragments as i64,
                last_updated: store.dataset().manifest.timestamp().timestamp_millis(),
                pending_wal_generations: pending,
                last_compaction: previous.map_or(StatRow::NO_COMPACTION, |row| row.last_compaction),
                total_compactions: previous.map_or(0, |row| row.total_compactions),
                scanned_at: Utc::now().timestamp_millis(),
            },
            false,
            shard_max,
        ))
    })
    .await
    .map_err(|_| lance::Error::io(format!("observe timed out for store '{name}'")))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field};
    use clap::Parser;
    use lance::dataset::{Dataset, WriteParams};

    async fn maintain_test_indexes(
        store: &mut StorageBase,
        kind: KeyIndexType,
        prepared: bool,
    ) -> Result<()> {
        if prepared {
            let work = prepare_indexes(store, kind).await?;
            commit_prepared_indexes(store, work).await?;
        } else {
            maintain_indexes(store, kind).await?;
        }
        cleanup_index_remapping(store).await?;
        store.reload().await
    }

    #[tokio::test]
    async fn index_maintenance_extends_all_btrees_and_skips_covered_tables() {
        check_all_btrees(false).await;
    }

    #[tokio::test]
    async fn prepared_index_maintenance_extends_all_btrees_and_skips_covered_tables() {
        check_all_btrees(true).await;
    }

    async fn check_all_btrees(prepared: bool) {
        use lance::dataset::WriteMode;
        use lance_index::{scalar::ScalarIndexParams, IndexType};

        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("event_id", DataType::Int32, false),
            Field::new("item_id", DataType::Int32, false),
            Field::new("parent_item_id", DataType::Int32, false),
        ]));
        let rows = |value| {
            RecordBatchIterator::new(
                vec![Ok(RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int32Array::from(vec![value])),
                        Arc::new(Int32Array::from(vec![value / 2])),
                        Arc::new(Int32Array::from(vec![0])),
                    ],
                )
                .unwrap())],
                schema.clone(),
            )
        };
        let mut dataset = Dataset::write(rows(1), uri, None).await.unwrap();
        for column in ["item_id", "parent_item_id"] {
            dataset
                .create_index_builder(&[column], IndexType::BTree, &ScalarIndexParams::default())
                .await
                .unwrap();
        }
        // Both secondary indexes need extension while the primary is missing.
        // The prepared publisher must safely commit both kinds of work.
        dataset = Dataset::write(
            rows(0),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let mut store =
            StorageBase::from_dataset(dataset, StorageBaseOptions::new(schema.clone(), "event_id"))
                .await
                .unwrap();
        assert!(
            index_work(&store, KeyIndexType::Btree)
                .await
                .unwrap()
                .create_key
        );
        maintain_test_indexes(&mut store, KeyIndexType::Btree, prepared)
            .await
            .unwrap();
        let version = store.version();
        let fragments = store
            .dataset()
            .get_fragments()
            .iter()
            .map(|f| f.id())
            .collect::<Vec<_>>();
        let indices = store.dataset().load_indices().await.unwrap();
        let btree_count = |indices: &[lance_table::format::IndexMetadata]| {
            indices
                .iter()
                .filter(|index| {
                    index
                        .index_details
                        .as_ref()
                        .is_some_and(|details| details.type_url.ends_with("BTreeIndexDetails"))
                })
                .count()
        };
        assert_eq!(btree_count(&indices), 3);
        assert!(!index_work(&store, KeyIndexType::Btree)
            .await
            .unwrap()
            .needed());
        maintain_test_indexes(&mut store, KeyIndexType::Btree, prepared)
            .await
            .unwrap();
        assert_eq!(store.version(), version, "covered table must not commit");
        assert_eq!(store.dataset().load_indices().await.unwrap(), indices);

        Dataset::write(
            rows(2),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        store.reload().await.unwrap();
        let work = index_work(&store, KeyIndexType::Btree).await.unwrap();
        assert!(!work.create_key);
        assert_eq!(
            work.extend.len(),
            3,
            "primary and both secondary indexes need new coverage"
        );
        let before_extension = store.version();
        maintain_test_indexes(&mut store, KeyIndexType::Btree, prepared)
            .await
            .unwrap();
        // With no remapping, a segment merge retains its source version. A
        // full rebuild would stamp before_extension, despite returning the same rows.
        for index in store
            .dataset()
            .load_indices()
            .await
            .unwrap()
            .iter()
            .filter(|index| {
                index
                    .index_details
                    .as_ref()
                    .is_some_and(|details| details.type_url.ends_with("BTreeIndexDetails"))
            })
        {
            assert!(
                index.dataset_version < before_extension,
                "reuse existing sorted BTree segments"
            );
        }
        assert!(!index_work(&store, KeyIndexType::Btree)
            .await
            .unwrap()
            .needed());
        assert_eq!(store.dataset().count_rows(None).await.unwrap(), 3);
        assert_eq!(
            store.dataset().get_fragments().len(),
            3,
            "indexing must not compact data"
        );
        assert_eq!(store.dataset().get_fragments()[0].id(), fragments[0]);

        // Coverage is a union across deltas, not a requirement that each delta
        // cover the entire table. Reuse and merge fully covered deltas too.
        let mut dataset = Dataset::write(
            rows(3),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        assert!(btree_count(&dataset.load_indices().await.unwrap()) > 3);
        store.reload().await.unwrap();
        let version = store.version();
        assert!(index_work(&store, KeyIndexType::Btree)
            .await
            .unwrap()
            .needed());
        maintain_test_indexes(&mut store, KeyIndexType::Btree, prepared)
            .await
            .unwrap();
        assert!(store.version() > version);
        assert_eq!(
            btree_count(&store.dataset().load_indices().await.unwrap()),
            3
        );
        assert!(!index_work(&store, KeyIndexType::Btree)
            .await
            .unwrap()
            .needed());

        // Compaction alone does not invalidate a reusable index. Lance accounts
        // for its fragment-reuse mapping when reporting logical coverage.
        let config = lance_context_core::CompactionConfig {
            target_rows_per_fragment: 1024,
            ..Default::default()
        };
        let compacted = if prepared {
            let files = store.prepare_compaction(config).await.unwrap();
            store.commit_prepared_compaction(files).await.unwrap()
        } else {
            store.compact(Some(config)).await.unwrap()
        };
        assert!(compacted.fragments_removed > 0);
        let version = store.version();
        let indexes = store.dataset().load_indices().await.unwrap();
        maintain_test_indexes(&mut store, KeyIndexType::Btree, prepared)
            .await
            .unwrap();
        assert_eq!(
            store.version(),
            version,
            "compaction must not force a rebuild"
        );
        assert_eq!(store.dataset().load_indices().await.unwrap(), indexes);
        for filter in [
            "event_id IN (0, 1, 2, 3)",
            "item_id IN (0, 1)",
            "parent_item_id = 0",
        ] {
            assert_eq!(
                store
                    .dataset()
                    .count_rows(Some(filter.into()))
                    .await
                    .unwrap(),
                4
            );
        }

        // Native incremental optimization retains its source build version.
        // Cleanup must keep the history it still needs, without changing
        // indexed reads through the current or retained pre-update snapshot.
        for value in 4..7 {
            let retained = store.dataset().clone();
            assert!(!retained
                .frag_reuse_index()
                .await
                .unwrap()
                .unwrap()
                .details
                .versions
                .is_empty());
            Dataset::write(
                rows(value),
                uri,
                Some(WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            store.reload().await.unwrap();
            maintain_test_indexes(&mut store, KeyIndexType::Btree, prepared)
                .await
                .unwrap();
            assert!(
                !store
                    .dataset()
                    .frag_reuse_index()
                    .await
                    .unwrap()
                    .unwrap()
                    .details
                    .versions
                    .is_empty(),
                "native reuse must retain history required by its source build version"
            );
            assert!(
                !index_work(&store, KeyIndexType::Btree)
                    .await
                    .unwrap()
                    .needed(),
                "reuse must preserve full index coverage"
            );
            for column in ["event_id", "item_id", "parent_item_id"] {
                let filter = format!("{column} >= 0");
                assert_eq!(
                    store
                        .dataset()
                        .count_rows(Some(filter.clone()))
                        .await
                        .unwrap(),
                    value as usize + 1
                );
                assert_eq!(
                    retained.count_rows(Some(filter.clone())).await.unwrap(),
                    value as usize
                );
                for (dataset, expected) in [
                    (store.dataset(), value as usize + 1),
                    (&retained, value as usize),
                ] {
                    let mut scan = dataset.scan();
                    scan.filter(&filter).unwrap().fast_search();
                    assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), expected);
                }
            }
            let config = lance_context_core::CompactionConfig {
                target_rows_per_fragment: 1024,
                ..Default::default()
            };
            let compacted = if prepared {
                let files = store.prepare_compaction(config).await.unwrap();
                store.commit_prepared_compaction(files).await.unwrap()
            } else {
                store.compact(Some(config)).await.unwrap()
            };
            assert!(compacted.fragments_removed > 0);
        }
    }

    #[tokio::test]
    async fn index_maintenance_preserves_covering_groups() {
        check_covering_groups(false).await;
    }

    #[tokio::test]
    async fn prepared_index_maintenance_preserves_covering_groups() {
        check_covering_groups(true).await;
    }

    async fn check_covering_groups(prepared: bool) {
        use lance::dataset::{
            transaction::{Operation, Transaction},
            write::CommitBuilder,
            WriteMode,
        };
        use lance_index::{scalar::ScalarIndexParams, IndexType};

        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("event_id", DataType::Int32, false),
            Field::new("item_id", DataType::Int32, false),
        ]));
        let rows = |value| {
            let values = Arc::new(Int32Array::from(vec![value]));
            RecordBatchIterator::new(
                vec![Ok(
                    RecordBatch::try_new(schema.clone(), vec![values; 2]).unwrap()
                )],
                schema.clone(),
            )
        };
        let mut dataset = Dataset::write(rows(0), uri, None).await.unwrap();
        for column in ["event_id", "item_id"] {
            dataset
                .create_index_builder(&[column], IndexType::BTree, &ScalarIndexParams::default())
                .await
                .unwrap();
        }
        dataset = Dataset::write(
            rows(1),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let current = dataset.load_indices_by_name("event_id_idx").await.unwrap();
        assert_eq!(current.len(), 2);
        let carried = dataset.schema().field("item_id").unwrap().id;
        // Like Lance's covering-index tests, declare carried fields directly:
        // this version has no builder that writes or preserves their values.
        let covering: Vec<_> = current
            .iter()
            .cloned()
            .map(|mut index| {
                index.fields.push(carried);
                index.covering_fields = vec![carried];
                index
            })
            .collect();
        let transaction = Transaction::new(
            dataset.manifest.version,
            Operation::CreateIndex {
                new_indices: covering.clone(),
                removed_indices: current.to_vec(),
            },
            None,
        );
        CommitBuilder::new(Arc::new(dataset))
            .execute(transaction)
            .await
            .unwrap();
        let dataset = Dataset::open(uri).await.unwrap();
        let covering = dataset.load_indices_by_name("event_id_idx").await.unwrap();
        let mut store = StorageBase::from_dataset_for_read(
            dataset,
            StorageBaseOptions::new(schema, "event_id"),
        )
        .unwrap();
        maintain_test_indexes(&mut store, KeyIndexType::Btree, prepared)
            .await
            .unwrap();
        assert_eq!(
            store
                .dataset()
                .load_indices_by_name("event_id_idx")
                .await
                .unwrap(),
            covering
        );
        assert_eq!(
            store
                .dataset()
                .load_indices_by_name("item_id_idx")
                .await
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            store
                .dataset()
                .count_rows(Some("item_id IN (0, 1)".into()))
                .await
                .unwrap(),
            2
        );
        let version = store.version();
        maintain_test_indexes(&mut store, KeyIndexType::Btree, prepared)
            .await
            .unwrap();
        assert_eq!(
            store.version(),
            version,
            "unsupported groups must not trigger replacement"
        );
    }

    #[tokio::test]
    async fn index_maintenance_honors_configured_key_type() {
        check_key_types(false).await;
    }

    #[tokio::test]
    async fn prepared_index_maintenance_honors_configured_key_type() {
        check_key_types(true).await;
    }

    async fn check_key_types(prepared: bool) {
        use lance::dataset::WriteMode;
        for key_type in [KeyIndexType::Btree, KeyIndexType::Zonemap] {
            let dir = tempfile::tempdir().unwrap();
            let uri = dir.path().to_str().unwrap();
            let schema = Arc::new(Schema::new(vec![Field::new(
                "sequence",
                DataType::Int32,
                false,
            )]));
            let rows = || {
                RecordBatchIterator::new(
                    vec![Ok(RecordBatch::try_new(
                        schema.clone(),
                        vec![Arc::new(Int32Array::from(vec![1]))],
                    )
                    .unwrap())],
                    schema.clone(),
                )
            };
            let dataset = Dataset::write(rows(), uri, None).await.unwrap();
            let mut options = StorageBaseOptions::new(schema.clone(), "sequence");
            options.key_index_type = key_type;
            let mut store = StorageBase::from_dataset(dataset, options).await.unwrap();
            maintain_test_indexes(&mut store, key_type, prepared)
                .await
                .unwrap();
            Dataset::write(
                rows(),
                uri,
                Some(WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            store.reload().await.unwrap();
            let work = index_work(&store, key_type).await.unwrap();
            assert!(!work.create_key);
            assert_eq!(work.extend.len(), 1);
            maintain_test_indexes(&mut store, key_type, prepared)
                .await
                .unwrap();
            assert!(!index_work(&store, key_type).await.unwrap().needed());
            let version = store.version();
            maintain_test_indexes(&mut store, key_type, prepared)
                .await
                .unwrap();
            assert_eq!(store.version(), version);

            // Switching the primary type replaces id_idx. A prepared bundle
            // must not also extend its obsolete definition under that name.
            Dataset::write(
                rows(),
                uri,
                Some(WriteParams {
                    mode: WriteMode::Append,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let next_type = match key_type {
                KeyIndexType::Btree => KeyIndexType::Zonemap,
                KeyIndexType::Zonemap => KeyIndexType::Btree,
            };
            let mut options = StorageBaseOptions::new(schema.clone(), "sequence");
            options.key_index_type = next_type;
            let mut store = StorageBase::from_dataset(Dataset::open(uri).await.unwrap(), options)
                .await
                .unwrap();
            assert!(index_work(&store, next_type).await.unwrap().create_key);
            maintain_test_indexes(&mut store, next_type, prepared)
                .await
                .unwrap();
            assert!(!index_work(&store, next_type).await.unwrap().needed());
        }
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn registered_store_rejects_missing_or_composite_primary_keys() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = crate::config::MasterConfig::parse_from([
            "test",
            "--data-dir",
            dir.path().to_str().unwrap(),
            "--managed-store-kind",
            "events",
            "--etcd-prefix",
            &format!("/registered-schema/{}", lance_context_core::generate_id()),
            "--etcd-endpoints",
            &std::env::var("ETCD_TEST_ENDPOINTS").unwrap(),
        ]);
        let state = MasterState::new(cfg).await.unwrap();
        for declared_keys in [0, 2] {
            let schema = Arc::new(Schema::new(
                (0..2)
                    .map(|i| {
                        let field = Field::new(format!("key_{i}"), DataType::Int32, false);
                        if i < declared_keys {
                            field.with_metadata(
                                [("lance-schema:unenforced-primary-key".into(), "true".into())]
                                    .into(),
                            )
                        } else {
                            field
                        }
                    })
                    .collect::<Vec<_>>(),
            ));
            let uri = format!("{}/invalid-{declared_keys}.lance", dir.path().display());
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(RecordBatch::new_empty(schema.clone()))], schema),
                &uri,
                None,
            )
            .await
            .unwrap();
            let before = Dataset::open(&uri).await.unwrap().version().version;
            let error = match open(&state, &uri).await {
                Ok(_) => panic!("accepted {declared_keys} primary keys"),
                Err(error) => error,
            };
            assert!(error
                .to_string()
                .contains("requires one declared primary key"));
            assert_eq!(Dataset::open(&uri).await.unwrap().version().version, before);
        }
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn registry_uri_change_refreshes_same_version_statistics() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = crate::config::MasterConfig::parse_from([
            "test",
            "--data-dir",
            dir.path().to_str().unwrap(),
            "--managed-store-kind",
            "events",
            "--etcd-prefix",
            &format!("/registered-observe/{}", lance_context_core::generate_id()),
            "--etcd-endpoints",
            &std::env::var("ETCD_TEST_ENDPOINTS").unwrap(),
        ]);
        let state = MasterState::new(cfg).await.unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("key", DataType::Int32, false)
            .with_metadata(
                [("lance-schema:unenforced-primary-key".into(), "true".into())].into(),
            )]));
        let mut rows = Vec::new();
        for count in [1, 3] {
            let uri = dir
                .path()
                .join(format!("table-{count}"))
                .to_str()
                .unwrap()
                .to_string();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from_iter_values(0..count))],
            )
            .unwrap();
            Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
                &uri,
                Some(WriteParams {
                    max_rows_per_file: 1,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            state
                .managed_registry
                .as_ref()
                .unwrap()
                .upsert("table", &uri)
                .await
                .unwrap();
            let resolved = state.target_uri("events:table").await.unwrap().unwrap();
            let (row, reused, _) = observe(&state, "events:table", &resolved, rows.last())
                .await
                .unwrap();
            assert!(!reused);
            assert_eq!(row.row_count, i64::from(count));
            assert_eq!(row.fragment_count, i64::from(count));
            assert_eq!(row.uri, uri);
            rows.push(row);
        }
        assert_eq!(rows[0].version, rows[1].version);
        let (_, reused, _) = observe(&state, "events:table", &rows[1].uri, Some(&rows[1]))
            .await
            .unwrap();
        assert!(reused);
    }
}
