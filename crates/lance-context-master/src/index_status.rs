//! On-demand indexing diagnostics for registered and built-in tables.
use std::{sync::Arc, time::Duration};

use axum::extract::{Path, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use tokio::time::{timeout_at, Instant};

use crate::{error::MasterError, index_coverage, state::MasterState};

pub(crate) async fn handler(
    State(state): State<Arc<MasterState>>,
    Path(target): Path<String>,
) -> Response {
    let mut response = lookup(&state, &target)
        .await
        .unwrap_or_else(IntoResponse::into_response);
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

async fn lookup(state: &MasterState, target: &str) -> Result<Response, MasterError> {
    // Validate the logical name before touching either registry or storage.
    // Unknown kind prefixes fail validation instead of becoming physical paths.
    let name = state
        .registered_target(target)
        .map(|(_, name)| name)
        .or_else(|| target.strip_prefix("generic:"))
        .unwrap_or(target);
    lance_context_core::validate_store_name(name).map_err(MasterError::InvalidRequest)?;
    let Ok(_permit) = index_coverage::LOOKUP.try_acquire() else {
        return Ok((
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"error": "index metadata lookup busy"})),
        )
            .into_response());
    };
    let deadline = Instant::now() + Duration::from_secs(10);
    let uri = timeout_at(deadline, state.target_uri(target))
        .await
        .map_err(|_| MasterError::Unavailable("registry lookup deadline exceeded".into()))?
        .map_err(|error| {
            tracing::warn!(%target, %error, "index status registry lookup failed");
            MasterError::Unavailable("registry lookup failed".into())
        })?
        .ok_or_else(|| MasterError::NotFound("maintenance target does not exist".into()))?;
    // Preserve whichever source is available during a storage/etcd outage.
    // These are independently observed snapshots, not a cross-system transaction.
    let (snapshot, maintenance) = tokio::join!(
        timeout_at(deadline, index_coverage::read_all(&uri)),
        timeout_at(deadline, state.task_store.index_status(target)),
    );
    let mut errors = Vec::new();
    let snapshot = component(target, "snapshot", snapshot, &mut errors);
    let maintenance = component(target, "maintenance", maintenance, &mut errors);
    let status = if errors.is_empty() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    Ok((
        status,
        Json(json!({
            "target": target,
            "snapshot": snapshot,
            "maintenance": maintenance,
            "errors": errors,
        })),
    )
        .into_response())
}

fn component<T>(
    target: &str,
    name: &str,
    result: Result<lance::Result<T>, tokio::time::error::Elapsed>,
    errors: &mut Vec<Value>,
) -> Option<T> {
    let reason = match result {
        Ok(Ok(value)) => return Some(value),
        Err(_) => "deadline_exceeded",
        Ok(Err(error)) => {
            tracing::warn!(%target, component = name, %error, "index status lookup failed");
            "lookup_failed"
        }
    };
    errors.push(json!({"component": name, "reason": reason}));
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field, Schema};
    use axum::{body::Body, http::Request};
    use clap::Parser;
    use tower::ServiceExt;

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn index_status_resolves_registry_and_preserves_partial_diagnostics() {
        let _guard = index_coverage::ROUTE_TEST_LOCK.lock().await;
        let dir = tempfile::tempdir().unwrap();
        let mut config = crate::config::MasterConfig::parse_from(["test"]);
        config.data_dir = dir.path().to_string_lossy().into_owned();
        config.managed_store_kind = Some("datagen".into());
        config.etcd.etcd_endpoints = std::env::var("ETCD_TEST_ENDPOINTS")
            .unwrap()
            .split(',')
            .map(str::to_owned)
            .collect();
        config.etcd.etcd_prefix =
            format!("/index-status-route/{}", lance_context_core::generate_id());
        config.worker_endpoints.clear();
        config.stats_scan_interval_secs = 0;
        let state = MasterState::new(config).await.unwrap();
        // The registered URI intentionally differs from every built-in path.
        let uri = dir
            .path()
            .join("elsewhere.lance")
            .to_string_lossy()
            .into_owned();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "event_id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1]))])
            .unwrap();
        let dataset = lance::Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &uri,
            None,
        )
        .await
        .unwrap();
        for registry in [
            &state.registry,
            &state.generic_registry,
            state.managed_registry.as_ref().unwrap(),
        ] {
            registry.upsert("events", &uri).await.unwrap();
        }
        let router = crate::routes::api_router().with_state(state.clone());
        let request = |target: &str| {
            Request::builder()
                .uri(format!("/experiments/{target}/index-status"))
                .body(Body::empty())
                .unwrap()
        };
        for target in ["events", "generic:events", "datagen:events"] {
            let response = router.clone().oneshot(request(target)).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()[header::CACHE_CONTROL], "no-store");
            let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
                .await
                .unwrap();
            let report: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(report["target"], target);
            assert_eq!(
                report["snapshot"]["base_version"],
                dataset.version().version
            );
            assert_eq!(report["snapshot"]["columns"], json!(["event_id"]));
            assert_eq!(report["snapshot"]["indices"], json!([]));
            assert_eq!(
                report["maintenance"]["queued_index_tasks"]["exact_count"],
                0
            );
            assert_eq!(report["errors"], json!([]));
        }
        assert_eq!(
            lance::Dataset::open(&uri).await.unwrap().version().version,
            dataset.version().version
        );
        for target in [
            "datagen:_registry",
            "generic:_stats",
            "datagen:..",
            "unknown:events",
            "datagen:events%2Fchild",
        ] {
            assert_eq!(
                router
                    .clone()
                    .oneshot(request(target))
                    .await
                    .unwrap()
                    .status(),
                StatusCode::BAD_REQUEST
            );
        }
        assert_eq!(
            router
                .clone()
                .oneshot(request("datagen:missing"))
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        let permit = index_coverage::LOOKUP.acquire().await.unwrap();
        assert_eq!(
            router
                .clone()
                .oneshot(request("datagen:events"))
                .await
                .unwrap()
                .status(),
            StatusCode::TOO_MANY_REQUESTS
        );
        drop(permit);
        state
            .managed_registry
            .as_ref()
            .unwrap()
            .upsert("broken", &format!("{uri}-missing"))
            .await
            .unwrap();
        let response = router.oneshot(request("datagen:broken")).await.unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let report: Value = serde_json::from_slice(&body).unwrap();
        assert!(report["snapshot"].is_null());
        assert!(report["maintenance"].is_object());
        assert_eq!(
            report["errors"],
            json!([{"component": "snapshot", "reason": "lookup_failed"}])
        );
    }
}
