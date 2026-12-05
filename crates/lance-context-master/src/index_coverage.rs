//! On-demand base-manifest/index metadata only. Never observes WAL or row data.
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::Json;
use serde_json::{json, Value};

use crate::error::MasterError;
use crate::state::MasterState;

// Bound concurrent metadata opens independently of normal reads and scheduling.
// No waiting queue, fleet scan, stats-table update or periodic background work.
pub(super) static LOOKUP: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);

#[cfg(test)]
pub(super) static ROUTE_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

pub(crate) async fn handler(
    State(state): State<Arc<MasterState>>,
    Path(name): Path<String>,
) -> Result<(StatusCode, Json<Value>), MasterError> {
    lance_context_core::validate_store_name(&name).map_err(MasterError::InvalidRequest)?;
    let Ok(_permit) = LOOKUP.try_acquire() else {
        return Ok((
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"error":"index metadata lookup busy"})),
        ));
    };
    let result = tokio::time::timeout(Duration::from_secs(10), read(&state.rollout_uri(&name)))
        .await
        .map_err(|_| MasterError::Internal("index metadata lookup deadline exceeded".into()))?
        .map_err(|_| MasterError::Internal("index metadata lookup failed".into()))?;
    Ok((
        StatusCode::OK,
        Json(json!({"target":name,"snapshot":result})),
    ))
}

#[derive(Default)]
struct Coverage {
    covered: HashSet<u64>,
    unknown: BTreeSet<&'static str>,
    deltas: usize,
    min_version: Option<u64>,
    max_version: Option<u64>,
}

/// A retained history is not proof that a particular index still needs a remap.
/// Decode inline metadata only; never open external history or row-address maps.
#[derive(serde::Serialize)]
struct FragmentReuseHistory {
    metadata_present: bool,
    state: &'static str,
    index_version: Option<i32>,
    retained_steps: Option<usize>,
    details_location: Option<&'static str>,
    unknown_reason: Option<&'static str>,
}

fn fragment_reuse_history(indices: &[lance_table::format::IndexMetadata]) -> FragmentReuseHistory {
    use lance_table::format::pb::{
        fragment_reuse_index_details::Content, FragmentReuseIndexDetails,
    };

    let mut history = FragmentReuseHistory {
        metadata_present: false,
        state: "absent",
        index_version: None,
        retained_steps: Some(0),
        details_location: None,
        unknown_reason: None,
    };
    let mut entries = indices
        .iter()
        .filter(|index| index.name == lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME);
    let Some(index) = entries.next() else {
        return history;
    };
    history.metadata_present = true;
    history.state = "unknown";
    history.index_version = Some(index.index_version);
    history.retained_steps = None;
    if entries.next().is_some() {
        history.unknown_reason = Some("multiple_metadata_entries");
        return history;
    }
    if !matches!(index.index_version, 0 | 1) {
        history.unknown_reason = Some("unsupported_format");
        return history;
    }
    let Some(details) = &index.index_details else {
        history.unknown_reason = Some("missing_details");
        return history;
    };
    // Lance normally stores histories above 200 KiB externally. Keep malformed
    // or unusually large inline metadata from adding unbounded decoding work.
    if details.value.len() > 256 * 1024 {
        history.unknown_reason = Some("inline_details_limit");
        return history;
    }
    let Ok(details) = details.to_msg::<FragmentReuseIndexDetails>() else {
        history.unknown_reason = Some("invalid_details");
        return history;
    };
    match details.content {
        Some(Content::Inline(content)) => {
            history.details_location = Some("inline");
            if index.index_version == 0 && !content.transitions.is_empty() {
                history.unknown_reason = Some("inconsistent_format");
                return history;
            }
            let steps = content.legacy_versions.len() + content.transitions.len();
            history.retained_steps = Some(steps);
            history.state = if steps == 0 { "empty" } else { "retained" };
        }
        Some(Content::External(_)) => {
            history.details_location = Some("external");
            history.unknown_reason = Some("external_details_not_loaded");
        }
        None => history.unknown_reason = Some("missing_history_content"),
    }
    history
}

async fn read(uri: &str) -> lance::Result<Value> {
    read_metadata(uri, Some("id")).await
}

pub(super) async fn read_all(uri: &str) -> lance::Result<Value> {
    read_metadata(uri, None).await
}

fn fraction(covered: u64, total: u64) -> Option<f64> {
    (total > 0).then(|| covered as f64 / total as f64)
}

fn manifest_rows(fragment: &lance_table::format::Fragment) -> Option<u64> {
    let physical = fragment.physical_rows?;
    let deleted = match &fragment.deletion_file {
        None => 0,
        Some(file) => file.num_deleted_rows?,
    };
    physical.checked_sub(deleted).map(|rows| rows as u64)
}

async fn read_metadata(uri: &str, column: Option<&str>) -> lance::Result<Value> {
    // One immutable base version. Never scan rows, open WAL, create a writer,
    // or load index payloads to fill in missing legacy metadata.
    let dataset = lance::Dataset::open(uri).await?;
    let fragments = dataset.manifest().fragments.as_ref();
    let active: BTreeMap<u64, Option<u64>> = fragments
        .iter()
        .map(|fragment| (fragment.id, manifest_rows(fragment)))
        .collect();
    let rows = active
        .values()
        .try_fold(0_u64, |sum, rows| sum.checked_add((*rows)?));
    let selected_id = column
        .map(|name| {
            dataset
                .schema()
                .field(name)
                .map(|field| field.id)
                .ok_or_else(|| lance::Error::invalid_input("missing requested index column"))
        })
        .transpose()?;
    // DatasetIndexExt::load_indices can open fragment-reuse or legacy vector
    // files. Keep this diagnostic bounded to manifest metadata instead.
    let object_store = dataset.object_store(None).await?;
    let indices = lance_table::io::manifest::read_manifest_indexes(
        object_store.as_ref(),
        dataset.manifest_location(),
        dataset.manifest(),
    )
    .await?;
    let history = fragment_reuse_history(&indices);
    // Cleanup can leave an empty system-index entry. Its presence alone must
    // not hide otherwise known coverage. Retained/unknown history stays
    // conservative: resolving its effect would require index reads.
    let needs_translation = history.retained_steps != Some(0);
    // Union deltas, intersecting with this version's live fragments. Keep
    // differently keyed indexes separate even if their names are malformed.
    let mut groups: BTreeMap<(String, &'static str, Vec<i32>), Coverage> = BTreeMap::new();
    for index in indices.iter() {
        let fields: Vec<_> = index
            .fields
            .iter()
            .copied()
            .filter(|id| !index.covering_fields.contains(id))
            .collect();
        if fields.is_empty() || selected_id.is_some_and(|id| fields != [id]) {
            continue;
        }
        let kind = match index
            .index_details
            .as_ref()
            .map(|details| details.type_url.as_str())
        {
            Some(kind) if kind.ends_with("BTreeIndexDetails") => "btree",
            Some(kind) if kind.ends_with("ZoneMapIndexDetails") => "zonemap",
            _ => "unknown",
        };
        let key = (index.name.clone(), kind, fields);
        if groups.len() >= 64 && !groups.contains_key(&key) {
            return Err(lance::Error::invalid_input(
                "too many indexes for bounded metadata report",
            ));
        }
        let coverage = groups.entry(key).or_default();
        coverage.deltas += 1;
        coverage.min_version = Some(
            coverage
                .min_version
                .map_or(index.dataset_version, |version| {
                    version.min(index.dataset_version)
                }),
        );
        coverage.max_version = Some(
            coverage
                .max_version
                .map_or(index.dataset_version, |version| {
                    version.max(index.dataset_version)
                }),
        );
        if needs_translation {
            coverage
                .unknown
                .insert("fragment_reuse_translation_required");
        }
        match &index.fragment_bitmap {
            Some(bitmap) => {
                for fragment in active.keys() {
                    match u32::try_from(*fragment) {
                        Ok(id) if bitmap.contains(id) => {
                            coverage.covered.insert(*fragment);
                        }
                        Ok(_) => {}
                        Err(_) => {
                            coverage.unknown.insert("fragment_id_out_of_range");
                        }
                    }
                }
            }
            None => {
                coverage.unknown.insert("missing_fragment_bitmap");
            }
        }
    }
    let indices: Vec<_> = groups.into_iter().map(|((name, kind, fields), coverage)| {
        let known = coverage.unknown.is_empty();
        let covered_rows = if known {
            coverage.covered.iter().try_fold(0_u64, |sum, id| sum.checked_add(active[id]?))
        } else { None };
        let uncovered_rows = rows.zip(covered_rows).and_then(|(total, covered)| total.checked_sub(covered));
        let columns: Vec<_> = fields.iter().map(|id|
            dataset.schema().field_by_id(*id).map(|field| field.name.clone())).collect();
        json!({
            "name": name, "kind": kind, "field_ids": fields, "columns": columns,
            "deltas": coverage.deltas, "coverage_known": known,
            "row_coverage_known": known && rows.is_some() && covered_rows.is_some(),
            "unknown_reasons": coverage.unknown,
            "covered_fragments": known.then_some(coverage.covered.len()),
            "uncovered_fragments": known.then_some(active.len() - coverage.covered.len()),
            "fragment_coverage_fraction": known.then(|| fraction(coverage.covered.len() as u64, active.len() as u64)).flatten(),
            "covered_rows": covered_rows, "uncovered_rows": uncovered_rows,
            "row_coverage_fraction": rows.zip(covered_rows).and_then(|(total, covered)| fraction(covered, total)),
            "min_index_dataset_version": coverage.min_version,
            "max_index_dataset_version": coverage.max_version,
        })
    }).collect();
    let schema = arrow_schema::Schema::from(dataset.schema());
    let columns: Vec<_> = schema.fields().iter().map(|field| field.name()).collect();
    let primary_key_columns: Vec<_> = schema
        .fields()
        .iter()
        .filter(|field| {
            field
                .metadata()
                .get("lance-schema:unenforced-primary-key")
                .is_some_and(|v| v == "true")
        })
        .map(|field| field.name())
        .collect();
    let mut result = json!({
        "base_version": dataset.version().version,
        "observed_at_ms": chrono::Utc::now().timestamp_millis(),
        "fragment_count": active.len(), "rows_from_manifest": rows,
        "columns": columns, "primary_key_columns": primary_key_columns,
        "fragment_reuse_translation_required": needs_translation,
        "fragment_reuse_history": history,
        "scope": "base manifest and index metadata only; no row or WAL scan",
    });
    result[if column.is_some() {
        "key_indices"
    } else {
        "indices"
    }] = json!(indices);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_context_core::{KeyIndexType, RolloutStore, RolloutStoreOptions};

    #[tokio::test]
    async fn metadata_coverage_recognizes_cleaned_inline_history() {
        let dir = tempfile::TempDir::new().unwrap();
        let uri = dir.path().to_str().unwrap();
        let mut store = RolloutStore::open_with_options(
            uri,
            RolloutStoreOptions {
                merge_after_generations: Some(0),
                key_index_type: KeyIndexType::Btree,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        for i in 0..3 {
            let dto = serde_json::from_value(
                json!({"id":format!("row-{i}"),"rollout_id":"r","content":"payload"}),
            )
            .unwrap();
            store
                .add(&[lance_context_core::rollout_record_from_add_request(&dto)])
                .await
                .unwrap();
            store.cleanup_own_shard().await.unwrap();
        }
        store.create_id_key_index().await.unwrap();
        let before = read(uri).await.unwrap();
        assert_eq!(before["fragment_reuse_history"]["state"], "absent");
        let metrics = store
            .compact(Some(lance_context_core::CompactionConfig {
                min_fragments: 2,
                target_rows_per_fragment: 1024,
                ..Default::default()
            }))
            .await
            .unwrap();
        assert!(metrics.fragments_removed > 0);
        let retained = read(uri).await.unwrap();
        assert_eq!(retained["fragment_reuse_history"]["state"], "retained");
        assert!(
            retained["fragment_reuse_history"]["retained_steps"]
                .as_u64()
                .unwrap()
                > 0
        );
        assert_eq!(retained["key_indices"][0]["coverage_known"], false);

        // A real index refresh and cleanup can leave an empty FRI entry. The
        // diagnostic must recognize it without query-facing index loading.
        store.create_id_key_index().await.unwrap();
        let mut dataset = lance::Dataset::open(uri).await.unwrap();
        lance::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut dataset)
            .await
            .unwrap();
        let version = dataset.version().version;
        let cleared = read(uri).await.unwrap();
        assert_eq!(cleared["fragment_reuse_history"]["metadata_present"], true);
        assert_eq!(cleared["fragment_reuse_history"]["state"], "empty");
        assert_eq!(cleared["fragment_reuse_history"]["retained_steps"], 0);
        assert_eq!(cleared["fragment_reuse_translation_required"], false);
        assert_eq!(cleared["key_indices"][0]["coverage_known"], true);
        assert_eq!(cleared["key_indices"][0]["row_coverage_fraction"], 1.0);
        assert_eq!(cleared["base_version"], version);
        assert_eq!(
            lance::Dataset::open(uri).await.unwrap().version().version,
            version,
            "the diagnostic must not publish metadata"
        );
        store.close().await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn metadata_coverage_route_is_bounded_and_validates_names() {
        use axum::{body::Body, http::Request};
        use clap::Parser;
        use tower::ServiceExt;
        let _guard = ROUTE_TEST_LOCK.lock().await;
        let dir = tempfile::TempDir::new().unwrap();
        let mut config = crate::config::MasterConfig::parse_from(["test"]);
        config.data_dir = dir.path().to_string_lossy().into_owned();
        config.etcd.etcd_endpoints = std::env::var("ETCD_TEST_ENDPOINTS")
            .unwrap()
            .split(',')
            .map(str::to_owned)
            .collect();
        config.etcd.etcd_prefix =
            format!("/index-coverage-test/{}", lance_context_core::generate_id());
        config.worker_endpoints.clear();
        config.stats_scan_interval_secs = 0;
        let state = MasterState::new(config).await.unwrap();
        let mut store = RolloutStore::open(&state.rollout_uri("hot")).await.unwrap();
        let router = crate::routes::api_router().with_state(state);
        let request = |name: &str| {
            Request::builder()
                .uri(format!("/experiments/{name}/key-index-coverage"))
                .body(Body::empty())
                .unwrap()
        };
        let permit = LOOKUP.acquire().await.unwrap();
        let response = router.clone().oneshot(request("hot")).await.unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        drop(permit);
        let response = router.clone().oneshot(request("hot")).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
            .await
            .unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["target"], "hot");
        assert_eq!(value["snapshot"]["fragment_count"], 0);
        assert_eq!(value["snapshot"]["key_indices"], json!([]));
        let response = router.oneshot(request("_registry")).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        store.close().await.unwrap();
    }

    #[tokio::test]
    async fn registered_coverage_unions_deltas_and_counts_live_rows_without_index_reads() {
        use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
        use arrow_schema::{DataType, Field, Schema};
        use lance::dataset::{
            transaction::Operation, transaction::Transaction, CommitBuilder, WriteMode, WriteParams,
        };
        use lance::index::DatasetIndexExt;
        use lance_index::{scalar::ScalarIndexParams, IndexType};

        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("event_id", DataType::Int32, false).with_metadata(
                [("lance-schema:unenforced-primary-key".into(), "true".into())].into(),
            ),
            Field::new("item_id", DataType::Int32, false),
        ]));
        let rows = |values: Vec<i32>| {
            let column = Arc::new(Int32Array::from(values));
            RecordBatchIterator::new(
                vec![Ok(RecordBatch::try_new(
                    schema.clone(),
                    vec![column.clone(), column],
                )
                .unwrap())],
                schema.clone(),
            )
        };
        let mut dataset = lance::Dataset::write(rows(vec![0]), uri, None)
            .await
            .unwrap();
        assert_eq!(read_all(uri).await.unwrap()["indices"], json!([]));
        for column in ["event_id", "item_id"] {
            dataset
                .create_index_builder(&[column], IndexType::BTree, &ScalarIndexParams::default())
                .await
                .unwrap();
        }
        dataset = lance::Dataset::write(
            rows((1..10).collect()),
            uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset.delete("event_id = 9").await.unwrap();

        let object_store = dataset.object_store(None).await.unwrap();
        let raw = lance_table::io::manifest::read_manifest_indexes(
            object_store.as_ref(),
            dataset.manifest_location(),
            dataset.manifest(),
        )
        .await
        .unwrap();
        let mut delta = raw
            .iter()
            .find(|index| index.fields == [0])
            .unwrap()
            .clone();
        // A metadata-only delta with no payload files. Reading the diagnostic
        // must not open it. Include a retired fragment ID and duplicate coverage
        // of the first fragment to catch double-counting of same-name deltas.
        delta.uuid = lance_context_core::new_uuid();
        delta.files = None;
        delta.fragment_bitmap = Some([0, 1, 999].into_iter().collect());
        let version = dataset.version().version;
        let dataset = CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                version,
                Operation::CreateIndex {
                    new_indices: vec![delta],
                    removed_indices: vec![],
                },
                None,
            ))
            .await
            .unwrap();
        let report = read_all(uri).await.unwrap();
        assert_eq!(report["base_version"], dataset.version().version);
        assert_eq!(report["fragment_count"], 2);
        assert_eq!(report["rows_from_manifest"], 9);
        assert_eq!(report["primary_key_columns"], json!(["event_id"]));
        let indices = report["indices"].as_array().unwrap();
        assert_eq!(indices.len(), 2);
        let event = indices
            .iter()
            .find(|index| index["columns"] == json!(["event_id"]))
            .unwrap();
        assert_eq!(event["deltas"], 2);
        assert_eq!(event["covered_fragments"], 2);
        assert_eq!(event["covered_rows"], 9);
        assert_eq!(event["row_coverage_fraction"], 1.0);
        let item = indices
            .iter()
            .find(|index| index["columns"] == json!(["item_id"]))
            .unwrap();
        assert_eq!(item["covered_rows"], 1);
        assert_eq!(item["uncovered_rows"], 8);
        assert_eq!(item["fragment_coverage_fraction"], 0.5);
        assert_eq!(item["row_coverage_fraction"], 1.0 / 9.0);
        assert_eq!(
            lance::Dataset::open(uri).await.unwrap().version().version,
            report["base_version"]
        );

        let mut fragment = dataset.manifest().fragments[1].clone();
        assert_eq!(manifest_rows(&fragment), Some(8));
        fragment.deletion_file.as_mut().unwrap().num_deleted_rows = None;
        assert_eq!(manifest_rows(&fragment), None);
        fragment.deletion_file.as_mut().unwrap().num_deleted_rows = Some(10);
        assert_eq!(
            manifest_rows(&fragment),
            None,
            "invalid counts must not underflow"
        );
        fragment.deletion_file = None;
        fragment.physical_rows = None;
        assert_eq!(manifest_rows(&fragment), None);
        assert_eq!(
            fraction(0, 0),
            None,
            "empty tables do not imply index coverage"
        );
    }

    #[tokio::test]
    async fn metadata_coverage_reports_partial_indexes_without_writes() {
        for kind in [KeyIndexType::Btree, KeyIndexType::Zonemap] {
            let dir = tempfile::TempDir::new().unwrap();
            let uri = dir.path().to_str().unwrap();
            let mut store = RolloutStore::open_with_options(
                uri,
                RolloutStoreOptions {
                    merge_after_generations: Some(0),
                    key_index_type: kind,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
            for i in 0..2 {
                let dto = serde_json::from_value(
                    json!({"id":format!("row-{i}"),"rollout_id":"r","content":"payload"}),
                )
                .unwrap();
                store
                    .add(&[lance_context_core::rollout_record_from_add_request(&dto)])
                    .await
                    .unwrap();
                store.cleanup_own_shard().await.unwrap();
                if i == 0 {
                    store.create_id_key_index().await.unwrap();
                }
            }
            let before = lance::Dataset::open(uri).await.unwrap().version().version;
            let report = read(uri).await.unwrap();
            assert_eq!(report["base_version"], before);
            assert_eq!(report["fragment_count"], 2);
            let indices = report["key_indices"].as_array().unwrap();
            assert_eq!(indices.len(), 1);
            assert_eq!(indices[0]["kind"], kind.as_str());
            assert_eq!(indices[0]["coverage_known"], true);
            assert_eq!(indices[0]["covered_fragments"], 1);
            assert_eq!(indices[0]["uncovered_fragments"], 1);
            assert_eq!(
                lance::Dataset::open(uri).await.unwrap().version().version,
                before
            );
            assert_eq!(store.pending_wal_generations().await.unwrap(), 0);
            assert_eq!(store.list(None, None).await.unwrap().len(), 2);
            store.close().await.unwrap();

            // Metadata-only negative fixture: deliberately publish a legacy FRI
            // entry with no mapping file. A query-facing load_indices would try
            // to open the mapping; this diagnostic must report unknown without
            // it. Version 1 is a tagged history in Lance 14 and cannot be forged
            // through CreateIndex; this fixture exercises the legacy file reader.
            let dataset = Arc::new(lance::Dataset::open(uri).await.unwrap());
            let object_store = dataset.object_store(None).await.unwrap();
            let raw = lance_table::io::manifest::read_manifest_indexes(
                object_store.as_ref(),
                dataset.manifest_location(),
                dataset.manifest(),
            )
            .await
            .unwrap();
            let mut mapping = raw.iter().find(|i| !i.fields.is_empty()).unwrap().clone();
            mapping.uuid = lance_context_core::new_uuid();
            mapping.name = lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME.into();
            mapping.fields.clear();
            mapping.covering_fields.clear();
            mapping.fragment_bitmap = None;
            mapping.index_details = None;
            mapping.index_version = 0;
            mapping.files = None;
            let transaction = lance::dataset::transaction::Transaction::new(
                dataset.version().version,
                lance::dataset::transaction::Operation::CreateIndex {
                    new_indices: vec![mapping],
                    removed_indices: vec![],
                },
                None,
            );
            let changed = lance::dataset::CommitBuilder::new(dataset)
                .execute(transaction)
                .await
                .unwrap();
            let report = read(uri).await.unwrap();
            assert_eq!(report["fragment_reuse_translation_required"], true);
            assert_eq!(report["fragment_reuse_history"]["state"], "unknown");
            assert_eq!(
                report["fragment_reuse_history"]["unknown_reason"],
                "missing_details"
            );
            assert_eq!(report["key_indices"][0]["coverage_known"], false);
            assert!(report["key_indices"][0]["covered_fragments"].is_null());
            assert!(
                lance::index::DatasetIndexExt::load_indices(&changed)
                    .await
                    .is_err(),
                "the missing FRI mapping must be needed by the query-facing loader"
            );
        }
    }
}
