//! The REST adapter: Axum handlers over the in-process [`QueryService`].
//!
//! | Endpoint | Behavior |
//! | --- | --- |
//! | `POST /api/v1/sql` | Parse, bind, plan and submit one read-only statement; `202 Accepted` with the query id, schema, bound versions, execution mode and reason, and status/results URLs. |
//! | `GET /api/v1/queries/{id}` | Status, structured error and statistics. |
//! | `GET /api/v1/queries/{id}/results` | The results, once: bounded JSON by default, or NDJSON with `format=ndjson`. A replayable result is read again on every request, from row `offset`, in JSON pages of `limit` rows. |
//! | `DELETE /api/v1/queries/{id}` | Cancel: stop execution and discard undelivered results, or delete a replayable result. |
//! | `GET /api/v1/sql/pool` | Diagnostics: this node and the state of every query pool member. |
//! | `GET /api/v1/sql/ready` | Readiness: `200` while the node takes queries, `503` once it drains or has stopped. |
//!
//! Every node accepts every request. A status, results or cancel request for
//! a query owned by another pool member is forwarded to that member's HTTP
//! API and its response streamed back unchanged (forwarded once; only to
//! configured members). An owner that cannot be reached fails the request
//! with `502 owner_unreachable`; an owner process that restarted answers
//! `410 owner_lost`.
//!
//! Errors are `{"error": {"code": "...", "message": "..."}}` with an HTTP
//! status derived from the code. Values use the lossless encodings documented
//! in [`crate::result::json`].
//!
//! JSON results are bounded by rows and bytes. A result over the bounds fails
//! with `422 result_too_large` instead of being truncated, and remains
//! available as NDJSON. NDJSON results are one JSON object per line: a
//! `schema` record, `rows` records, and a final `complete` or `error` record.
//! A stream without a final `complete` record is not a successful result,
//! whatever its HTTP status.
//!
//! A query submitted with `"replayable": true` keeps its result in the node's
//! result spool until `replay.expires_at` in its status. Each results request
//! reads it from row `offset` (0 by default): an interrupted NDJSON stream is
//! resumed from the rows it delivered, and JSON reads it in pages, each
//! naming the `next_offset` while rows remain.

use std::convert::Infallible;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{OriginalUri, Path, Query, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use tokio::sync::mpsc;
use url::Url;

use crate::distributed::Compression;
use crate::engine::{QueryRequest, VersionPin};
use crate::error::{ErrorCode, QueryError};
use crate::pool::MemberStatus;
use crate::result::{BufferRelease, EncodedBuffer, RowEncoder, SchemaInfo};
use crate::service::{
    ErrorInfo, ExecutionMode, NodeState, Owner, QueryInfo, QueryService, ResultFormat,
    ResultSpoolStatus, ResultStream, StreamEvent, SubmitRequest,
};
use crate::sql::QueryParams;
use crate::worker::WorkerStats;

/// Path prefix of every route.
pub const API_PREFIX: &str = "/api/v1";

const NDJSON: &str = "application/x-ndjson";

/// Marks a request forwarded to a query's owner, naming the forwarding node.
pub const FORWARDED_BY: &str = "x-lance-query-forwarded-by";
/// Names the node that answered a forwarded request.
pub const ANSWERED_BY: &str = "x-lance-query-owner";

/// Bound on forwarded status and cancel requests. Result requests are bounded
/// by the query's deadline at the owner instead.
const FORWARD_TIMEOUT: Duration = Duration::from_secs(30);

/// The SQL routes, to merge into a node's router.
pub fn router<S>(service: QueryService) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    let forwarder = Forwarder::new(service.node_id());
    Router::new()
        .route("/api/v1/sql", post(submit))
        .route("/api/v1/sql/pool", get(pool))
        .route(
            "/api/v1/sql/cache",
            get(stage_cache).delete(clear_stage_cache),
        )
        .route("/api/v1/sql/ready", get(ready))
        .route("/api/v1/sql/history", get(history_list))
        .route("/api/v1/queries/{id}", get(status).delete(cancel))
        .route("/api/v1/queries/{id}/results", get(results))
        .route("/api/v1/queries/{id}/history", get(history_detail))
        .route("/api/v1/queries/{id}/stages", get(history_stages))
        .route("/api/v1/queries/{id}/series", get(history_series))
        .with_state(Api { service, forwarder })
}

#[derive(Clone)]
struct Api {
    service: QueryService,
    forwarder: Forwarder,
}

/// Forwards requests to the pool member that owns a query.
///
/// A result body stays open for as long as its reader takes. hyper's HTTP/1
/// client can mark a connection ready while a response is still streaming on
/// it (hyperium/hyper#4207), and the connection pool then hands it to the next
/// request, which waits until that response ends. So control requests
/// (status, cancel, history) never share a pool with result requests, and
/// result requests do not pool at all: each has a connection of its own,
/// closed when its body ends.
#[derive(Clone)]
struct Forwarder {
    /// Control requests: short bodies on pooled connections.
    control: reqwest::Client,
    /// Result requests: one new connection each.
    results: reqwest::Client,
    node_id: String,
}

impl Forwarder {
    fn new(node_id: &str) -> Self {
        // The clients differ only in pooling.
        let builder = || {
            reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(2))
                .tcp_keepalive(Duration::from_secs(30))
                .redirect(reqwest::redirect::Policy::none())
        };
        Self {
            control: builder().build().unwrap_or_default(),
            results: builder()
                .pool_max_idle_per_host(0)
                .build()
                .unwrap_or_default(),
            node_id: node_id.to_string(),
        }
    }

    /// Send the request to `owner` and stream its response back.
    ///
    /// A `bounded` request is a control request, limited to
    /// [`FORWARD_TIMEOUT`]. A result request has no bound but the connect
    /// timeout: a header or read timeout would cut off healthy results, since
    /// a JSON result's head is sent only once the owner holds the whole
    /// result, and an NDJSON stream may be idle between rows, both for up to
    /// the query's deadline, which the owner enforces.
    async fn forward(
        &self,
        node: &str,
        http_url: &Url,
        method: Method,
        path_and_query: &str,
        bounded: bool,
    ) -> Result<Response, QueryError> {
        let url = format!(
            "{}{}",
            http_url.as_str().trim_end_matches('/'),
            path_and_query
        );
        let client = if bounded {
            &self.control
        } else {
            &self.results
        };
        let mut request = client
            .request(method, &url)
            .header(FORWARDED_BY, &self.node_id);
        if bounded {
            request = request.timeout(FORWARD_TIMEOUT);
        }
        let response = request.send().await.map_err(|error| {
            QueryError::new(
                ErrorCode::OwnerUnreachable,
                format!("the query's owner node {node:?} cannot be reached at {url}: {error}"),
            )
        })?;
        let mut forwarded = Response::builder().status(response.status().as_u16());
        for name in [
            header::CONTENT_TYPE,
            header::LOCATION,
            header::RETRY_AFTER,
            header::CACHE_CONTROL,
        ] {
            if let Some(value) = response.headers().get(name.as_str()) {
                if let Ok(value) = HeaderValue::from_bytes(value.as_bytes()) {
                    forwarded = forwarded.header(name, value);
                }
            }
        }
        if let Ok(value) = HeaderValue::from_str(node) {
            forwarded = forwarded.header(HeaderName::from_static(ANSWERED_BY), value);
        }
        forwarded
            .body(Body::from_stream(response.bytes_stream()))
            .map_err(|error| QueryError::new(ErrorCode::Internal, error.to_string()))
    }
}

impl Api {
    /// The owner's response when another node owns query `id`; `None` when
    /// this node does.
    async fn route_to_owner(
        &self,
        id: &str,
        method: Method,
        uri: &OriginalUri,
        headers: &HeaderMap,
        bounded: bool,
    ) -> Result<Option<Response>, QueryError> {
        let (node, http_url) = match self.service.owner(id)? {
            Owner::Local => return Ok(None),
            Owner::Remote { node, http_url } => (node, http_url),
        };
        if let Some(from) = headers.get(FORWARDED_BY) {
            // Membership differs between the two nodes; never forward twice.
            return Err(QueryError::new(
                ErrorCode::OwnerUnreachable,
                format!(
                    "query {id} is owned by node {node:?}, but this request was forwarded here \
                     by {:?}; it is not forwarded again",
                    from.to_str().unwrap_or("?")
                ),
            ));
        }
        let path_and_query = uri
            .0
            .path_and_query()
            .map(|path| path.as_str())
            .unwrap_or_else(|| uri.0.path());
        self.forwarder
            .forward(&node, &http_url, method, path_and_query, bounded)
            .await
            .map(Some)
    }
}

/// `POST /api/v1/sql` request body.
#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SqlRequest {
    sql: String,
    /// `[{"type": ..., "value": ...}, ...]` for `$1, $2, ...`, or
    /// `{"name": {"type": ..., "value": ...}}` for `$name`.
    #[serde(default)]
    parameters: Option<serde_json::Value>,
    #[serde(default)]
    format: ResultFormat,
    #[serde(default)]
    execution: ExecutionMode,
    #[serde(default)]
    timeout_ms: Option<u64>,
    #[serde(default)]
    default_catalog: Option<String>,
    #[serde(default)]
    default_schema: Option<String>,
    #[serde(default)]
    versions: Vec<VersionPin>,
    /// Keep the result in the node's result spool to read it again.
    #[serde(default)]
    replayable: bool,
    /// Sample the query's operators into its history record, which
    /// `GET /api/v1/queries/{id}/series` exports.
    #[serde(default)]
    history_samples: bool,
    /// `lz4`, `zstd` or `none` for this query's streaming exchanges instead
    /// of the node's `SQL_EXCHANGE_COMPRESSION`.
    #[serde(default)]
    exchange_compression: Option<Compression>,
}

#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ResultsParams {
    #[serde(default)]
    format: Option<ResultFormat>,
    /// First row of a replayable result to read.
    #[serde(default)]
    offset: Option<u64>,
    /// Rows of one JSON page of a replayable result.
    #[serde(default)]
    limit: Option<usize>,
}

/// An error response.
struct ApiError(QueryError);

impl From<QueryError> for ApiError {
    fn from(error: QueryError) -> Self {
        Self(error)
    }
}

/// The HTTP status for an error code.
pub fn http_status(code: ErrorCode) -> StatusCode {
    match code {
        ErrorCode::InvalidRequest
        | ErrorCode::InvalidSql
        | ErrorCode::UnsupportedSql
        | ErrorCode::StatementNotAllowed
        | ErrorCode::TooManyTables
        | ErrorCode::UnsupportedMode => StatusCode::BAD_REQUEST,
        ErrorCode::QueryNotFound => StatusCode::NOT_FOUND,
        ErrorCode::ResultsConsumed
        | ErrorCode::ResultsBusy
        | ErrorCode::Cancelled
        | ErrorCode::SourceUnavailable => StatusCode::CONFLICT,
        ErrorCode::QueryExpired | ErrorCode::OwnerLost => StatusCode::GONE,
        ErrorCode::ResultTooLarge => StatusCode::UNPROCESSABLE_ENTITY,
        ErrorCode::CatalogUnavailable
        | ErrorCode::PoolUnavailable
        | ErrorCode::ResourcesExhausted
        | ErrorCode::Overloaded
        | ErrorCode::IntermediateMissing
        | ErrorCode::IntermediateUnavailable
        | ErrorCode::HistoryUnavailable
        | ErrorCode::ShuttingDown => StatusCode::SERVICE_UNAVAILABLE,
        ErrorCode::OwnerUnreachable => StatusCode::BAD_GATEWAY,
        ErrorCode::DeadlineExceeded => StatusCode::GATEWAY_TIMEOUT,
        ErrorCode::ExecutionFailed | ErrorCode::Internal => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

#[derive(serde::Serialize)]
struct ErrorBody<'a> {
    error: &'a ErrorInfo,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let info = ErrorInfo::from(&self.0);
        let mut response = (
            http_status(info.code),
            [(header::CONTENT_TYPE, "application/json")],
            serde_json::to_vec(&ErrorBody { error: &info }).unwrap_or_default(),
        )
            .into_response();
        if matches!(info.code, ErrorCode::Overloaded | ErrorCode::ShuttingDown) {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
        }
        response
    }
}

fn status_url(id: &str) -> String {
    format!("{API_PREFIX}/queries/{id}")
}

fn results_url(id: &str) -> String {
    format!("{API_PREFIX}/queries/{id}/results")
}

/// A query's status with links.
#[derive(serde::Serialize)]
struct QueryResponse<'a> {
    #[serde(flatten)]
    info: &'a QueryInfo,
    status_url: String,
    results_url: String,
}

fn query_response(status: StatusCode, info: &QueryInfo) -> Response {
    let body = QueryResponse {
        info,
        status_url: status_url(&info.query_id),
        results_url: results_url(&info.query_id),
    };
    let mut response = (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        serde_json::to_vec(&body).unwrap_or_default(),
    )
        .into_response();
    if status == StatusCode::ACCEPTED {
        if let Ok(location) = HeaderValue::from_str(&body.status_url) {
            response.headers_mut().insert(header::LOCATION, location);
        }
    }
    response
}

fn is_json(headers: &HeaderMap) -> bool {
    let Some(content_type) = headers.get(header::CONTENT_TYPE) else {
        return true;
    };
    let Ok(content_type) = content_type.to_str() else {
        return false;
    };
    let mime = content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    mime == "application/json" || (mime.starts_with("application/") && mime.ends_with("+json"))
}

/// Who a request acts for: a digest of its `Authorization` headers, so that
/// staged queries share stage cache entries only between requests that
/// present the same credentials. The credentials themselves are not kept.
fn authorization_scope(headers: &HeaderMap) -> Option<String> {
    use sha2::{Digest, Sha256};
    let mut values = headers.get_all(header::AUTHORIZATION).iter().peekable();
    values.peek()?;
    let mut digest = Sha256::new();
    digest.update(b"lance-context authorization scope v1\0");
    for value in values {
        digest.update((value.len() as u64).to_le_bytes());
        digest.update(value.as_bytes());
    }
    Some(
        digest
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
    )
}

async fn submit(
    State(Api { service, .. }): State<Api>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    if !is_json(&headers) {
        return Err(QueryError::invalid_request(
            "the request body must be JSON (Content-Type: application/json)",
        )
        .into());
    }
    let request: SqlRequest = serde_json::from_slice(&body)
        .map_err(|error| QueryError::invalid_request(format!("invalid request body: {error}")))?;
    let params = request.parameters.map(QueryParams::from_json).transpose()?;
    let submit = SubmitRequest {
        query: QueryRequest {
            sql: request.sql,
            params,
            default_catalog: request.default_catalog,
            default_schema: request.default_schema,
            versions: request.versions,
            authorization_scope: authorization_scope(&headers),
            exchange_compression: request.exchange_compression,
        },
        execution: request.execution,
        timeout: request.timeout_ms.map(Duration::from_millis),
        format: request.format,
        replayable: request.replayable,
        history_samples: request.history_samples,
    };
    let info = service.submit(submit).await?;
    Ok(query_response(StatusCode::ACCEPTED, &info))
}

/// `GET /api/v1/sql/pool` response.
#[derive(serde::Serialize)]
struct PoolResponse {
    node_id: String,
    instance: String,
    /// Whether this node takes queries.
    state: NodeState,
    /// This node's worker endpoint: tasks it runs for any member's queries.
    worker: WorkerStats,
    members: Vec<MemberStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    registration: Option<crate::pool_registration::RegistrationStatus>,
    /// This node's stage cache, when enabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    stage_cache: Option<crate::scales::StageCacheStatus>,
    /// This node's result spool, when replayable results are enabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    result_spool: Option<ResultSpoolStatus>,
}

async fn pool(State(Api { service, .. }): State<Api>) -> Response {
    let body = PoolResponse {
        node_id: service.node_id().to_string(),
        instance: service.instance_id().to_string(),
        state: service.state(),
        worker: service.worker_stats().unwrap_or_default(),
        members: service.pool_status(),
        registration: service.pool().and_then(|pool| pool.registration_status()),
        stage_cache: service.stage_cache(),
        result_spool: service.result_spool(),
    };
    json_response(StatusCode::OK, &body)
}

fn stage_cache_disabled() -> ApiError {
    QueryError::new(
        ErrorCode::UnsupportedMode,
        "this node has no stage cache: it is disabled, or the node runs no staged queries",
    )
    .into()
}

/// `GET /api/v1/sql/cache`: this node's stage cache.
async fn stage_cache(State(Api { service, .. }): State<Api>) -> Result<Response, ApiError> {
    let status = service.stage_cache().ok_or_else(stage_cache_disabled)?;
    Ok(json_response(StatusCode::OK, &status))
}

/// `DELETE /api/v1/sql/cache` response.
#[derive(serde::Serialize)]
struct ClearedResponse {
    /// Published entries no query reads any more; their outputs go once the
    /// queries reading them end.
    cleared: usize,
}

/// `DELETE /api/v1/sql/cache`: stop serving every entry of this node's
/// stage cache.
async fn clear_stage_cache(State(Api { service, .. }): State<Api>) -> Result<Response, ApiError> {
    let cleared = service
        .clear_stage_cache()
        .ok_or_else(stage_cache_disabled)?;
    Ok(json_response(StatusCode::OK, &ClearedResponse { cleared }))
}

/// `GET /api/v1/sql/ready` response.
#[derive(serde::Serialize)]
struct ReadyResponse {
    node_id: String,
    instance: String,
    state: NodeState,
    #[serde(skip_serializing_if = "Option::is_none")]
    history: Option<&'static str>,
}

/// Readiness for load balancers: `200` while the node takes queries, `503`
/// while registration is unavailable, once it drains (it still serves the
/// queries it has), or after it stops.
async fn ready(State(Api { service, .. }): State<Api>) -> Response {
    let state = service.state();
    let history = service.history().ok().map(|history| {
        if history.check_health().is_ok() {
            "ready"
        } else {
            "unavailable"
        }
    });
    let status = match state {
        NodeState::Ready if history == Some("unavailable") => StatusCode::SERVICE_UNAVAILABLE,
        NodeState::Ready => StatusCode::OK,
        NodeState::Draining | NodeState::Stopped | NodeState::Unavailable => {
            StatusCode::SERVICE_UNAVAILABLE
        }
    };
    let body = ReadyResponse {
        node_id: service.node_id().to_string(),
        instance: service.instance_id().to_string(),
        state,
        history,
    };
    json_response(status, &body)
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct HistoryParams {
    #[serde(default = "history_page_size")]
    limit: usize,
    cursor: Option<String>,
}

fn history_page_size() -> usize {
    50
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SeriesParams {
    /// Add to each sample its operators' changes since the sample before.
    #[serde(default)]
    deltas: bool,
    /// Add to each sample the time since the sample before, and the
    /// operators' and the node's rates over it.
    #[serde(default)]
    rates: bool,
}

fn history_response(body: &impl serde::Serialize) -> Response {
    let mut response = json_response(StatusCode::OK, body);
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

async fn history_list(
    State(Api { service, .. }): State<Api>,
    params: Result<Query<HistoryParams>, axum::extract::rejection::QueryRejection>,
) -> Result<Response, ApiError> {
    let Query(params) = params.map_err(|error| QueryError::invalid_request(error.to_string()))?;
    Ok(history_response(
        &service.history_page(params.limit, params.cursor).await?,
    ))
}

async fn history_detail(
    State(api): State<Api>,
    Path(id): Path<String>,
    uri: OriginalUri,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if let Some(response) = api
        .route_to_owner(&id, Method::GET, &uri, &headers, true)
        .await?
    {
        return Ok(response);
    }
    Ok(history_response(&api.service.query_history(&id).await?))
}

/// `GET /api/v1/queries/{id}/series`: a sampled query's operator samples
/// as JSON lines (see [`crate::history::SeriesBlock::lines`]).
async fn history_series(
    State(api): State<Api>,
    Path(id): Path<String>,
    uri: OriginalUri,
    headers: HeaderMap,
    params: Result<Query<SeriesParams>, axum::extract::rejection::QueryRejection>,
) -> Result<Response, ApiError> {
    if let Some(response) = api
        .route_to_owner(&id, Method::GET, &uri, &headers, true)
        .await?
    {
        return Ok(response);
    }
    let Query(params) = params.map_err(|error| {
        QueryError::invalid_request(format!(
            "invalid query string: {error}; use deltas and rates, each true or false"
        ))
    })?;
    let (query_id, outcome, block) = api.service.query_series(&id).await?;
    let mut body = Vec::new();
    let export = crate::history::SeriesExport {
        deltas: params.deltas,
        rates: params.rates,
    };
    for line in block.export(&query_id, outcome, export) {
        serde_json::to_writer(&mut body, &line).map_err(|error| {
            QueryError::new(
                ErrorCode::Internal,
                format!("cannot encode the samples: {error}"),
            )
        })?;
        body.push(b'\n');
    }
    let mut response = (StatusCode::OK, body).into_response();
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(NDJSON));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(response)
}

async fn history_stages(
    State(api): State<Api>,
    Path(id): Path<String>,
    uri: OriginalUri,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if let Some(response) = api
        .route_to_owner(&id, Method::GET, &uri, &headers, true)
        .await?
    {
        return Ok(response);
    }
    let record = api.service.query_history(&id).await?;
    Ok(history_response(&serde_json::json!({
        "query_id": record.summary.query_id, "revision": record.summary.revision,
        "initial": record.initial_plan.stages,
        "final": record.final_plan.as_ref().map(|plan| &plan.stages),
        "tasks": record.tasks, "stats": record.stats.get("stages"),
        "truncated": record.truncated || record.initial_plan.truncated
            || record.final_plan.as_ref().is_some_and(|plan| plan.truncated),
    })))
}

fn json_response(status: StatusCode, body: &impl serde::Serialize) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        serde_json::to_vec(body).unwrap_or_default(),
    )
        .into_response()
}

async fn status(
    State(api): State<Api>,
    Path(id): Path<String>,
    uri: OriginalUri,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if let Some(response) = api
        .route_to_owner(&id, Method::GET, &uri, &headers, true)
        .await?
    {
        return Ok(response);
    }
    let info = api.service.status(&id)?;
    if info.state.is_terminal() {
        api.service.flush_query_history(&id).await?;
    }
    Ok(query_response(StatusCode::OK, &info))
}

async fn cancel(
    State(api): State<Api>,
    Path(id): Path<String>,
    uri: OriginalUri,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    if let Some(response) = api
        .route_to_owner(&id, Method::DELETE, &uri, &headers, true)
        .await?
    {
        return Ok(response);
    }
    let info = api.service.cancel(&id)?;
    api.service.flush_query_history(&id).await?;
    Ok(query_response(StatusCode::OK, &info))
}

async fn results(
    State(api): State<Api>,
    Path(id): Path<String>,
    uri: OriginalUri,
    headers: HeaderMap,
    params: Result<Query<ResultsParams>, axum::extract::rejection::QueryRejection>,
) -> Result<Response, ApiError> {
    if let Some(response) = api
        .route_to_owner(&id, Method::GET, &uri, &headers, false)
        .await?
    {
        return Ok(response);
    }
    let service = api.service;
    let Query(params) = params.map_err(|error| {
        QueryError::invalid_request(format!(
            "invalid query string: {}; use format=json or format=ndjson, and offset and \
             limit for replayable results",
            error.body_text()
        ))
    })?;
    let format = match params.format {
        Some(format) => format,
        None => service.results_format(&id)?,
    };
    match format {
        ResultFormat::Json => json_results(service, id, params.offset, params.limit).await,
        ResultFormat::Ndjson if params.limit.is_some() => Err(QueryError::invalid_request(
            "limit pages JSON results; an NDJSON stream reads to the end",
        )
        .into()),
        ResultFormat::Ndjson => ndjson_results(&service, &id, params.offset),
    }
}

/// The JSON document of a complete result, or of one page of a replayable
/// result, or an error if it exceeds the bounds; encoding runs on the query
/// runtime.
async fn json_results(
    service: QueryService,
    id: String,
    offset: Option<u64>,
    limit: Option<usize>,
) -> Result<Response, ApiError> {
    let max_rows = service.config().json_max_rows;
    let max_bytes = service.config().json_max_bytes;
    if let Some(limit) = limit {
        if limit == 0 || limit > max_rows {
            return Err(QueryError::invalid_request(format!(
                "limit must be between 1 and this node's JSON row limit of {max_rows}"
            ))
            .into());
        }
    }
    // Pages and offsets belong to replayable results; other results refuse
    // them before they are read.
    let mut read = service.bounded_read_from(&id, offset, limit.is_some())?;
    let start = read.replayable().then(|| offset.unwrap_or(0));
    let memory = read.memory_pool();
    let results_url = results_url(&id);
    let task = service.runtime().spawn_scoped(async move {
        let too_large = || {
            let alternative = if start.is_some() {
                format!(
                    "read it in pages with limit, or as a stream: GET {results_url}?format=ndjson"
                )
            } else {
                format!("it is still available as a stream: GET {results_url}?format=ndjson")
            };
            QueryError::new(
                ErrorCode::ResultTooLarge,
                format!(
                    "the result exceeds the JSON limits of {max_rows} rows and {max_bytes} \
                     bytes; it was not truncated and {alternative}"
                ),
            )
        };
        let classify = |error: QueryError| {
            if error.code == ErrorCode::ResultTooLarge {
                too_large()
            } else {
                error
            }
        };
        let mut rows = EncodedBuffer::new(&memory, Some(max_bytes));
        rows.append(b"[").map_err(&classify)?;
        let mut row_count = 0usize;
        // Where the next page starts, when a full page has rows after it.
        let mut next_offset = None;
        'read: loop {
            if let (Some(limit), Some(start)) = (limit, start) {
                if row_count == limit {
                    // The page ended with a batch: whether rows follow is
                    // known without reading them.
                    next_offset = read.continues_at(start + row_count as u64)?;
                    break;
                }
            }
            let Some(batch) = read.next().await? else {
                break;
            };
            let mut encoder = RowEncoder::try_new(&batch).map_err(encoding_error)?;
            for row in 0..batch.num_rows() {
                if Some(row_count) == limit {
                    next_offset = start.map(|start| start + row_count as u64);
                    break 'read;
                }
                if row_count == max_rows {
                    return Err(too_large());
                }
                if row_count > 0 {
                    rows.append(b",").map_err(&classify)?;
                }
                let result = encoder.write_row_to(row, &mut rows);
                rows.check(result).map_err(&classify)?;
                row_count += 1;
            }
        }
        rows.append(b"]").map_err(classify)?;
        let info = read.complete().await?;
        Ok::<_, QueryError>((info, rows.into_bytes(), row_count, next_offset))
    });
    let (info, rows, row_count, next_offset) = task
        .await
        .map_err(|error| QueryError::new(ErrorCode::Internal, error.to_string()))??;

    #[derive(serde::Serialize)]
    struct Envelope<'a> {
        #[serde(flatten)]
        info: &'a QueryInfo,
        /// First row of this read of a replayable result.
        #[serde(skip_serializing_if = "Option::is_none")]
        offset: Option<u64>,
        row_count: usize,
        /// Where the next page starts, while rows remain.
        #[serde(skip_serializing_if = "Option::is_none")]
        next_offset: Option<u64>,
    }
    let mut body = serde_json::to_vec(&Envelope {
        info: &info,
        offset: start,
        row_count,
        next_offset,
    })
    .map_err(|error| QueryError::new(ErrorCode::Internal, error.to_string()))?;
    // Splice the pre-encoded rows in as the last member.
    body.pop();
    body.extend_from_slice(b",\"rows\":");
    // Keep the row buffer's admission and avoid copying it into the envelope.
    // Query metadata is independent of the bounded row-payload buffer.
    let content_length = body.len() + rows.len() + 1;
    let body = Body::from_stream(futures::stream::iter([
        Ok::<_, Infallible>(Bytes::from(body)),
        Ok(rows),
        Ok(Bytes::from_static(b"}")),
    ]));
    let mut response = (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "application/json"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
        .into_response();
    response.headers_mut().insert(
        header::CONTENT_LENGTH,
        HeaderValue::from_str(&content_length.to_string())
            .map_err(|error| QueryError::new(ErrorCode::Internal, error.to_string()))?,
    );
    Ok(response)
}

fn encoding_error(error: arrow_schema::ArrowError) -> QueryError {
    QueryError::new(
        ErrorCode::ExecutionFailed,
        format!("cannot encode the result as JSON: {error}"),
    )
}

/// Stream the results as NDJSON, a replayable result from row `offset`.
/// Errors before the stream starts are HTTP errors; after that, the final
/// record reports the outcome.
fn ndjson_results(
    service: &QueryService,
    id: &str,
    offset: Option<u64>,
) -> Result<Response, ApiError> {
    let stream = service.result_stream_from(id, offset)?;
    let (tx, mut rx) = mpsc::channel::<Bytes>(4);
    let rows_per_record = service.config().ndjson_rows_per_record;
    service
        .runtime()
        .spawn(write_ndjson(stream, tx, rows_per_record));
    let body = Body::from_stream(futures::stream::poll_fn(move |cx| {
        rx.poll_recv(cx).map(|chunk| chunk.map(Ok::<_, Infallible>))
    }));
    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, NDJSON),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
        .into_response())
}

fn record(value: &impl serde::Serialize) -> Bytes {
    let mut line = serde_json::to_vec(value).unwrap_or_default();
    line.push(b'\n');
    Bytes::from(line)
}

#[derive(serde::Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Record<'a> {
    Schema {
        query_id: &'a str,
        schema: SchemaInfo,
        /// First row of this read of a replayable result.
        #[serde(skip_serializing_if = "Option::is_none")]
        offset: Option<u64>,
    },
    Complete {
        query_id: &'a str,
        row_count: u64,
        stats: &'a crate::service::QueryStats,
        /// A racing query's race, as its status reports it.
        #[serde(skip_serializing_if = "Option::is_none")]
        race: Option<&'a crate::service::RaceInfo>,
    },
    Error {
        query_id: &'a str,
        row_count: u64,
        error: ErrorInfo,
        /// A racing query's race, as its status reported it when the record
        /// was written.
        #[serde(skip_serializing_if = "Option::is_none")]
        race: Option<crate::service::RaceInfo>,
    },
}

/// Why a stream stopped early.
enum Stop {
    /// The client went away.
    Disconnected,
    /// The deadline passed while a record was waiting to be sent.
    Deadline,
    /// Cancellation or an execution failure while waiting on a slow client.
    Cancelled,
}

/// How long the final record of a stream may wait for the client.
const FINAL_RECORD_GRACE: Duration = Duration::from_secs(2);

/// Send one rows record, unless the client disconnects or the deadline
/// passes first.
async fn send(
    tx: &mpsc::Sender<Bytes>,
    chunk: Bytes,
    deadline: tokio::time::Instant,
    cancel: &tokio_util::sync::CancellationToken,
) -> Result<(), Stop> {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(Stop::Cancelled),
        _ = tokio::time::sleep_until(deadline) => Err(Stop::Deadline),
        sent = tx.send(chunk) => sent.map_err(|_| Stop::Disconnected),
    }
}

/// Send the final record. It may fail to reach a client that went away or
/// stopped reading; the query's status records the outcome either way.
async fn send_final(tx: &mpsc::Sender<Bytes>, chunk: Bytes) {
    let _ = tokio::time::timeout(FINAL_RECORD_GRACE, tx.send(chunk)).await;
}

async fn write_ndjson(stream: ResultStream, tx: mpsc::Sender<Bytes>, rows_per_record: usize) {
    let query_id = stream.query_id();
    let deadline = tokio::time::Instant::from_std(stream.deadline());
    let outcome = write_records(&query_id, stream, &tx, rows_per_record, deadline).await;
    match outcome {
        Ok(()) => {}
        Err((stream, Stop::Disconnected, _)) => stream.abandon(QueryError::new(
            ErrorCode::Cancelled,
            "the client disconnected from the result stream",
        )),
        Err((stream, Stop::Cancelled, row_count)) => {
            let race = stream.race();
            let error = stream.fail(QueryError::new(
                ErrorCode::Cancelled,
                "the query stopped before its results were delivered",
            ));
            let line = record(&Record::Error {
                query_id: &query_id,
                row_count,
                error: ErrorInfo::from(&error),
                race,
            });
            send_final(&tx, line).await;
        }
        Err((stream, Stop::Deadline, row_count)) => {
            // The query fails as it would at its deadline anywhere else, and
            // the final record reports what the status reports.
            let race = stream.race();
            let error = stream.fail(QueryError::new(
                ErrorCode::DeadlineExceeded,
                "the query's deadline passed before its results were delivered",
            ));
            let line = record(&Record::Error {
                query_id: &query_id,
                row_count,
                error: ErrorInfo::from(&error),
                race,
            });
            send_final(&tx, line).await;
        }
    }
}

async fn write_records(
    query_id: &str,
    mut stream: ResultStream,
    tx: &mpsc::Sender<Bytes>,
    rows_per_record: usize,
    deadline: tokio::time::Instant,
) -> Result<(), (ResultStream, Stop, u64)> {
    let memory = stream.memory_pool();
    let cancel = stream.cancellation_token();
    let release = std::sync::Arc::new(BufferRelease::default());
    let schema = record(&Record::Schema {
        query_id,
        schema: SchemaInfo::new(&stream.schema()),
        offset: stream.replay_offset(),
    });
    if let Err(stop) = send(tx, schema, deadline, &cancel).await {
        return Err((stream, stop, 0));
    }
    let mut row_count = 0u64;
    loop {
        let event = tokio::select! {
            biased;
            _ = tx.closed() => return Err((stream, Stop::Disconnected, row_count)),
            event = stream.next() => event,
        };
        match event {
            Some(StreamEvent::Batch(batch)) => {
                let mut start = 0;
                while start < batch.num_rows() {
                    if cancel.is_cancelled() {
                        return Err((stream, Stop::Cancelled, row_count));
                    }
                    let (line, rows) = loop {
                        // Register before trying to allocate, so a concurrent
                        // last-body-clone drop cannot lose the wakeup.
                        let released = release.notification().notified();
                        tokio::pin!(released);
                        released.as_mut().enable();
                        // Snapshot before admission: the last old body may be
                        // released between a refusal and observing that error.
                        let can_release = release.has_pending();
                        let encoded = encode_record(&batch, start, rows_per_record, &memory)
                            .or_else(|error| {
                                // Multiple rows may exceed the remaining pool
                                // even though the next single row can progress.
                                if error.code == ErrorCode::ResourcesExhausted
                                    && rows_per_record > 1
                                {
                                    encode_record(&batch, start, 1, &memory)
                                } else {
                                    Err(error)
                                }
                            });
                        match encoded {
                            Ok((line, rows)) => break (line.into_tracked_bytes(&release), rows),
                            Err(error)
                                if error.code == ErrorCode::ResourcesExhausted && can_release =>
                            {
                                // A slow reader may still own the memory it
                                // dequeued. Wait for backing release, bounded
                                // by the original deadline and cancellation.
                                tokio::select! {
                                    biased;
                                    _ = cancel.cancelled() => return Err((stream, Stop::Cancelled, row_count)),
                                    _ = tx.closed() => return Err((stream, Stop::Disconnected, row_count)),
                                    _ = tokio::time::sleep_until(deadline) => return Err((stream, Stop::Deadline, row_count)),
                                    _ = released => {}
                                }
                            }
                            Err(error) => {
                                let race = stream.race();
                                let error = stream.fail(error);
                                let line = record(&Record::Error {
                                    query_id,
                                    row_count,
                                    error: ErrorInfo::from(&error),
                                    race,
                                });
                                send_final(tx, line).await;
                                return Ok(());
                            }
                        }
                    };
                    if let Err(stop) = send(tx, line, deadline, &cancel).await {
                        return Err((stream, stop, row_count));
                    }
                    start += rows;
                    row_count += rows as u64;
                }
            }
            Some(StreamEvent::Complete(info)) => {
                let line = record(&Record::Complete {
                    query_id,
                    row_count,
                    stats: &info.stats,
                    race: info.race.as_ref(),
                });
                send_final(tx, line).await;
                return Ok(());
            }
            Some(StreamEvent::Failed(error)) => {
                let line = record(&Record::Error {
                    query_id,
                    row_count,
                    error: ErrorInfo::from(&error),
                    race: stream.race(),
                });
                send_final(tx, line).await;
                return Ok(());
            }
            None => return Ok(()),
        }
    }
}

/// A soft byte target supplements the row target. A larger single row may
/// still be emitted if its buffer fits the query/node memory allowance.
const NDJSON_TARGET_BYTES: usize = 1024 * 1024;

/// Encode one record, then let its sender apply backpressure before encoding
/// the next. Never collect all records of a potentially large Arrow batch.
fn encode_record(
    batch: &arrow_array::RecordBatch,
    start: usize,
    rows_per_record: usize,
    memory: &std::sync::Arc<dyn datafusion::execution::memory_pool::MemoryPool>,
) -> Result<(EncodedBuffer, usize), QueryError> {
    let mut encoder = RowEncoder::try_new(batch).map_err(encoding_error)?;
    let target_bytes = match memory.memory_limit() {
        datafusion::execution::memory_pool::MemoryLimit::Finite(bytes) => {
            // Leave room for the four queued records, the body reader and
            // execution state. An indivisible row may exceed this soft target.
            NDJSON_TARGET_BYTES.min((bytes / 16).max(1))
        }
        _ => NDJSON_TARGET_BYTES,
    };
    let mut line = EncodedBuffer::new(memory, None);
    line.append(br#"{"type":"rows","rows":["#)?;
    let end = start.saturating_add(rows_per_record).min(batch.num_rows());
    let mut rows = 0;
    for row in start..end {
        if rows > 0 {
            line.append(b",")?;
        }
        let result = encoder.write_row_to(row, &mut line);
        line.check(result)?;
        rows += 1;
        if line.len() >= target_bytes {
            break;
        }
    }
    line.append(b"]}\n")?;
    Ok((line, rows))
}

#[cfg(test)]
mod forward_tests;
#[cfg(test)]
mod result_buffers_tests;
