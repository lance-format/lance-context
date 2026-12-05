//! Extension methods keep their HTTP semantics without creating metric labels.
use axum::{
    body::{to_bytes, Body},
    http::{Method, Request},
    middleware,
    routing::any,
    Router,
};
use lance_context_metrics::{http_metrics_layer, install_recorder, metrics_router};
use tower::ServiceExt;

#[tokio::test]
async fn extension_methods_share_a_bounded_label_and_reach_the_handler_unchanged() {
    let app = Router::new()
        .route(
            "/probe",
            any(|method: Method| async move { method.to_string() }),
        )
        .merge(metrics_router(install_recorder()))
        .layer(middleware::from_fn(http_metrics_layer));
    for method in ["CUSTOM-ONE", "CUSTOM-TWO", "GET"] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri("/probe")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        assert_eq!(to_bytes(response.into_body(), 1024).await.unwrap(), method);
    }
    let response = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = String::from_utf8(
        to_bytes(response.into_body(), 1 << 20)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    for (method, count) in [("OTHER", 2), ("GET", 1)] {
        assert!(
            body.lines()
                .any(|line| line.starts_with("http_requests_total{")
                    && line.contains(&format!("method=\"{method}\""))
                    && line.contains("path=\"/probe\"")
                    && line.ends_with(&format!(" {count}"))),
            "{body}"
        );
    }
    assert!(!body.contains("CUSTOM-ONE"), "{body}");
    assert!(!body.contains("CUSTOM-TWO"), "{body}");
}
