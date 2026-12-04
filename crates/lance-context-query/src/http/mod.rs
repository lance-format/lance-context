//! The REST adapter: Axum handlers over the in-process [`QueryService`].
//!
//! | Endpoint | Behavior |
//! | --- | --- |
//! | `POST /api/v1/sql` | Parse, bind, plan and submit one read-only statement; `202 Accepted` with the query id, schema, bound versions, execution mode and reason, and status/results URLs. |
//! | `GET /api/v1/queries/{id}` | Status, structured error and statistics. |
//! | `GET /api/v1/queries/{id}/results` | The results, once: bounded JSON by default, or NDJSON with `format=ndjson`. |
//! | `DELETE /api/v1/queries/{id}` | Cancel: stop execution and discard undelivered results. |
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

use std::convert::Infallible;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use tokio::sync::mpsc;

use crate::engine::{QueryRequest, VersionPin};
use crate::error::{ErrorCode, QueryError};
use crate::result::{RowEncoder, SchemaInfo};
use crate::service::{
    ErrorInfo, ExecutionMode, QueryInfo, QueryService, ResultFormat, ResultStream, StreamEvent,
    SubmitRequest,
};
use crate::sql::QueryParams;

/// Path prefix of every route.
pub const API_PREFIX: &str = "/api/v1";

const NDJSON: &str = "application/x-ndjson";

/// The SQL routes, to merge into a node's router.
pub fn router<S>(service: QueryService) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new()
        .route("/api/v1/sql", post(submit))
        .route("/api/v1/queries/{id}", get(status).delete(cancel))
        .route("/api/v1/queries/{id}/results", get(results))
        .with_state(service)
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
}

#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ResultsParams {
    #[serde(default)]
    format: Option<ResultFormat>,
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
        | ErrorCode::ResourcesExhausted
        | ErrorCode::Overloaded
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

async fn submit(
    State(service): State<QueryService>,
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
        },
        execution: request.execution,
        timeout: request.timeout_ms.map(Duration::from_millis),
        format: request.format,
    };
    let info = service.submit(submit).await?;
    Ok(query_response(StatusCode::ACCEPTED, &info))
}

async fn status(
    State(service): State<QueryService>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    let info = service.status(&id)?;
    Ok(query_response(StatusCode::OK, &info))
}

async fn cancel(
    State(service): State<QueryService>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    let info = service.cancel(&id)?;
    Ok(query_response(StatusCode::OK, &info))
}

async fn results(
    State(service): State<QueryService>,
    Path(id): Path<String>,
    params: Result<Query<ResultsParams>, axum::extract::rejection::QueryRejection>,
) -> Result<Response, ApiError> {
    let Query(params) = params.map_err(|error| {
        QueryError::invalid_request(format!(
            "invalid query string: {}; use format=json or format=ndjson",
            error.body_text()
        ))
    })?;
    let format = match params.format {
        Some(format) => format,
        None => service.results_format(&id)?,
    };
    match format {
        ResultFormat::Json => json_results(service, id).await,
        ResultFormat::Ndjson => ndjson_results(&service, &id),
    }
}

/// The JSON document of a complete result, or an error if it exceeds the
/// bounds; encoding runs on the query runtime.
async fn json_results(service: QueryService, id: String) -> Result<Response, ApiError> {
    let mut read = service.bounded_read(&id)?;
    let max_rows = service.config().json_max_rows;
    let max_bytes = service.config().json_max_bytes;
    let results_url = results_url(&id);
    let task = service.runtime().spawn_scoped(async move {
        let too_large = || {
            QueryError::new(
                ErrorCode::ResultTooLarge,
                format!(
                    "the result exceeds the JSON limits of {max_rows} rows and {max_bytes} \
                     bytes; it was not truncated and is still available as a stream: \
                     GET {results_url}?format=ndjson"
                ),
            )
        };
        let mut rows = vec![b'['];
        let mut row_count = 0usize;
        while let Some(batch) = read.next().await? {
            let mut encoder = RowEncoder::try_new(&batch).map_err(encoding_error)?;
            for row in 0..batch.num_rows() {
                if row_count > 0 {
                    rows.push(b',');
                }
                encoder.write_row(row, &mut rows).map_err(encoding_error)?;
                row_count += 1;
                if row_count > max_rows || rows.len() > max_bytes {
                    return Err(too_large());
                }
            }
        }
        rows.push(b']');
        let info = read.complete()?;
        Ok::<_, QueryError>((info, rows, row_count))
    });
    let (info, rows, row_count) = task
        .await
        .map_err(|error| QueryError::new(ErrorCode::Internal, error.to_string()))??;

    #[derive(serde::Serialize)]
    struct Envelope<'a> {
        #[serde(flatten)]
        info: &'a QueryInfo,
        row_count: usize,
    }
    let mut body = serde_json::to_vec(&Envelope {
        info: &info,
        row_count,
    })
    .map_err(|error| QueryError::new(ErrorCode::Internal, error.to_string()))?;
    // Splice the pre-encoded rows in as the last member.
    body.pop();
    body.extend_from_slice(b",\"rows\":");
    body.extend_from_slice(&rows);
    body.push(b'}');
    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "application/json"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
        .into_response())
}

fn encoding_error(error: arrow_schema::ArrowError) -> QueryError {
    QueryError::new(
        ErrorCode::ExecutionFailed,
        format!("cannot encode the result as JSON: {error}"),
    )
}

/// Stream the results as NDJSON. Errors before the stream starts are HTTP
/// errors; after that, the final record reports the outcome.
fn ndjson_results(service: &QueryService, id: &str) -> Result<Response, ApiError> {
    let stream = service.result_stream(id)?;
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
    },
    Complete {
        query_id: &'a str,
        row_count: u64,
        stats: &'a crate::service::QueryStats,
    },
    Error {
        query_id: &'a str,
        row_count: u64,
        error: ErrorInfo,
    },
}

/// Why a stream stopped early.
enum Stop {
    /// The client went away.
    Disconnected,
    /// The deadline passed while a record was waiting to be sent.
    Deadline,
}

/// How long the final record of a stream may wait for the client.
const FINAL_RECORD_GRACE: Duration = Duration::from_secs(2);

/// Send one rows record, unless the client disconnects or the deadline
/// passes first.
async fn send(
    tx: &mpsc::Sender<Bytes>,
    chunk: Bytes,
    deadline: tokio::time::Instant,
) -> Result<(), Stop> {
    tokio::select! {
        sent = tx.send(chunk) => sent.map_err(|_| Stop::Disconnected),
        _ = tokio::time::sleep_until(deadline) => Err(Stop::Deadline),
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
        Err((stream, Stop::Deadline, row_count)) => {
            // The query fails as it would at its deadline anywhere else, and
            // the final record reports what the status reports.
            let error = stream.fail(QueryError::new(
                ErrorCode::DeadlineExceeded,
                "the query's deadline passed before its results were delivered",
            ));
            let line = record(&Record::Error {
                query_id: &query_id,
                row_count,
                error: ErrorInfo::from(&error),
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
    let schema = record(&Record::Schema {
        query_id,
        schema: SchemaInfo::new(&stream.schema()),
    });
    if let Err(stop) = send(tx, schema, deadline).await {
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
                let lines = match encode_rows(&batch, rows_per_record) {
                    Ok(lines) => lines,
                    Err(error) => {
                        let line = record(&Record::Error {
                            query_id,
                            row_count,
                            error: ErrorInfo::from(&error),
                        });
                        stream.abandon(error);
                        send_final(tx, line).await;
                        return Ok(());
                    }
                };
                for (line, rows) in lines {
                    if let Err(stop) = send(tx, line, deadline).await {
                        return Err((stream, stop, row_count));
                    }
                    row_count += rows as u64;
                }
            }
            Some(StreamEvent::Complete(info)) => {
                let line = record(&Record::Complete {
                    query_id,
                    row_count,
                    stats: &info.stats,
                });
                send_final(tx, line).await;
                return Ok(());
            }
            Some(StreamEvent::Failed(error)) => {
                let line = record(&Record::Error {
                    query_id,
                    row_count,
                    error: ErrorInfo::from(&error),
                });
                send_final(tx, line).await;
                return Ok(());
            }
            None => return Ok(()),
        }
    }
}

/// `rows` records of at most `rows_per_record` rows, with their row counts.
fn encode_rows(
    batch: &arrow_array::RecordBatch,
    rows_per_record: usize,
) -> Result<Vec<(Bytes, usize)>, QueryError> {
    let mut encoder = RowEncoder::try_new(batch).map_err(encoding_error)?;
    let mut lines = Vec::new();
    let mut start = 0;
    while start < batch.num_rows() {
        let end = (start + rows_per_record).min(batch.num_rows());
        let mut line = br#"{"type":"rows","rows":["#.to_vec();
        for row in start..end {
            if row > start {
                line.push(b',');
            }
            encoder.write_row(row, &mut line).map_err(encoding_error)?;
        }
        line.extend_from_slice(b"]}\n");
        lines.push((Bytes::from(line), end - start));
        start = end;
    }
    Ok(lines)
}
