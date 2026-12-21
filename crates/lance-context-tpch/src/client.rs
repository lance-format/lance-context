//! Running one query through the REST SQL API and timing it.
//!
//! A run submits the statement (`POST /api/v1/sql`), then reads its results
//! as NDJSON (`GET /api/v1/queries/{id}/results?format=ndjson`) until the
//! final record. The client measures the submission round trip (parsing,
//! binding, planning and admission), the time to the first rows and the
//! end-to-end time to the final record; the server's statistics in the
//! final record give its planning, queueing, first-batch and execution
//! times and what the query read, produced and exchanged.

use std::time::{Duration, Instant};

use anyhow::Context as _;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::answers::Cell;

/// How long past a query's deadline the client waits for its final
/// record before giving up on the node.
const CLIENT_GRACE: Duration = Duration::from_secs(60);

/// One statement to run.
#[derive(Debug, Clone, Serialize)]
pub struct Submission {
    pub sql: String,
    /// `auto`, `single`, `streaming` or `scales`.
    pub execution: String,
    pub timeout_ms: u64,
    /// `{"table": ..., "version": ...}` pins.
    pub versions: Vec<Value>,
    /// `lz4`, `zstd` or `none` for the query's exchanges instead of the
    /// node's setting.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exchange_compression: Option<String>,
    /// Ask the owner to sample the query's operators into its history
    /// record; the nodes need `SQL_HISTORY_SAMPLE_INTERVAL_MS`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub history_samples: bool,
}

impl Submission {
    /// The `POST /api/v1/sql` body.
    pub fn body(&self) -> Value {
        let mut body = json!({
            "sql": self.sql,
            "execution": self.execution,
            "format": "ndjson",
            "timeout_ms": self.timeout_ms,
        });
        if !self.versions.is_empty() {
            body["versions"] = Value::Array(self.versions.clone());
        }
        if let Some(codec) = &self.exchange_compression {
            body["exchange_compression"] = Value::String(codec.clone());
        }
        if self.history_samples {
            body["history_samples"] = Value::Bool(true);
        }
        body
    }
}

/// What happened to one run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QueryRun {
    pub endpoint: String,
    /// Exact submitted statement, including scale-dependent parameters.
    /// Absent in samples written by older clients.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sql: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_id: Option<String>,
    /// The submission's HTTP status.
    pub http_status: u16,
    /// The backend that ran the query and why, as the server decided.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub execution: Value,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub owner: Value,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub bindings: Value,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub estimate: Value,
    /// Complete schema received in the NDJSON stream, including types and
    /// encodings. Absent before a schema arrives and in older samples.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub schema: Value,
    /// Submission round trip.
    pub submit_ms: f64,
    /// From submission to the first rows received.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_rows_ms: Option<f64>,
    /// From submission to the final record (or the failure).
    pub total_ms: f64,
    pub row_count: u64,
    /// Bytes of NDJSON received.
    pub result_bytes: u64,
    /// The server's statistics from the final record.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub stats: Value,
    /// The race of a query submitted to race, from the final record: its
    /// primary and alternative modes, when the alternative started (absent
    /// when it did not), the winner and what happened. Absent when the query
    /// was not submitted to race, and in samples written by older clients.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub race: Value,
    /// Set when the run failed: the server's error, or what the client saw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<Value>,
    #[serde(skip)]
    pub columns: Vec<String>,
    #[serde(skip)]
    pub rows: Vec<Vec<Cell>>,
}

impl QueryRun {
    pub fn succeeded(&self) -> bool {
        self.error.is_none()
    }

    /// The error's code, when the server reported one.
    pub fn error_code(&self) -> Option<&str> {
        self.error.as_ref()?.get("code")?.as_str()
    }
}

/// An HTTP client for one or more SQL endpoints.
#[derive(Debug, Clone)]
pub struct Client {
    http: reqwest::Client,
}

impl Client {
    pub fn new(connect_timeout: Duration) -> anyhow::Result<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(connect_timeout)
            .build()
            .context("cannot build the HTTP client")?;
        Ok(Self { http })
    }

    /// `GET path` on `endpoint` as JSON, or what went wrong.
    pub async fn get_json(&self, endpoint: &str, path: &str) -> Value {
        let url = format!("{}{path}", endpoint.trim_end_matches('/'));
        let response = match self.http.get(&url).send().await {
            Ok(response) => response,
            Err(error) => return json!({"error": format!("{error:#}")}),
        };
        let status = response.status();
        match response.json::<Value>().await {
            Ok(body) if status.is_success() => body,
            Ok(body) => json!({"error": format!("{url} answered {status}"), "body": body}),
            Err(error) => json!({"error": format!("{url}: {error:#}")}),
        }
    }

    /// Run `submission` on the node at `endpoint` (`http://host:port`).
    /// Failures of the query are reported in the run; only failures of this
    /// client are errors.
    pub async fn run(&self, endpoint: &str, submission: &Submission) -> QueryRun {
        let started = Instant::now();
        let mut run = QueryRun {
            endpoint: endpoint.to_string(),
            sql: Some(submission.sql.clone()),
            ..Default::default()
        };
        // The server ends every query by its deadline; a node that stops
        // answering without closing the connection must not hang the run.
        let limit = Duration::from_millis(submission.timeout_ms).saturating_add(CLIENT_GRACE);
        match tokio::time::timeout(
            limit,
            self.submit_and_read(endpoint, submission, started, &mut run),
        )
        .await
        {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                run.error.get_or_insert_with(
                    || json!({"code": "client_error", "message": format!("{error:#}")}),
                );
            }
            Err(_) => {
                run.error = Some(json!({
                    "code": "client_timeout",
                    "message": format!(
                        "no final record {} s after submission",
                        limit.as_secs()
                    ),
                }));
            }
        }
        run.total_ms = millis(started.elapsed());
        run
    }

    async fn submit_and_read(
        &self,
        endpoint: &str,
        submission: &Submission,
        started: Instant,
        run: &mut QueryRun,
    ) -> anyhow::Result<()> {
        let endpoint = endpoint.trim_end_matches('/');
        let body = submission.body();
        let response = self
            .http
            .post(format!("{endpoint}/api/v1/sql"))
            .json(&body)
            .send()
            .await
            .context("cannot submit")?;
        run.http_status = response.status().as_u16();
        let accepted: Value = response
            .json()
            .await
            .context("unreadable submission response")?;
        run.submit_ms = millis(started.elapsed());
        if run.http_status != 202 {
            run.error = Some(accepted.get("error").cloned().unwrap_or(accepted));
            return Ok(());
        }
        run.query_id = accepted["query_id"].as_str().map(str::to_string);
        run.execution = accepted["execution"].clone();
        run.owner = accepted["owner"].clone();
        run.bindings = accepted["bindings"].clone();
        run.estimate = accepted["estimate"].clone();
        let results = accepted["results_url"]
            .as_str()
            .context("the submission response has no results_url")?;
        let response = self
            .http
            .get(format!("{endpoint}{results}?format=ndjson"))
            .send()
            .await
            .context("cannot request the results")?;
        let status = response.status();
        if !status.is_success() {
            let body: Value = response.json().await.unwrap_or(Value::Null);
            run.error = Some(body.get("error").cloned().unwrap_or_else(
                || json!({"code": "http_status", "message": format!("results answered {status}")}),
            ));
            return Ok(());
        }
        let mut stream = response.bytes_stream();
        let mut pending: Vec<u8> = Vec::new();
        let mut finished = false;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("the results stream broke")?;
            run.result_bytes += chunk.len() as u64;
            pending.extend_from_slice(&chunk);
            while let Some(end) = pending.iter().position(|byte| *byte == b'\n') {
                let line: Vec<u8> = pending.drain(..=end).collect();
                finished |= self.record(&line[..end], started, run)?;
            }
        }
        if !pending.is_empty() {
            finished |= self.record(&pending, started, run)?;
        }
        if !finished {
            run.error = Some(json!({
                "code": "incomplete_results",
                "message": "the results stream ended without a complete or error record",
            }));
        }
        Ok(())
    }

    /// Handle one NDJSON record; whether it was the final one.
    fn record(&self, line: &[u8], started: Instant, run: &mut QueryRun) -> anyhow::Result<bool> {
        if line.iter().all(u8::is_ascii_whitespace) {
            return Ok(false);
        }
        let record: Value = serde_json::from_slice(line).context("an unreadable NDJSON record")?;
        match record["type"].as_str() {
            Some("schema") => {
                run.schema = record["schema"].clone();
                run.columns = run.schema["fields"]
                    .as_array()
                    .map(|fields| {
                        fields
                            .iter()
                            .map(|field| field["name"].as_str().unwrap_or_default().to_string())
                            .collect()
                    })
                    .unwrap_or_default();
                Ok(false)
            }
            Some("rows") => {
                let rows = record["rows"].as_array().map(Vec::as_slice).unwrap_or(&[]);
                if !rows.is_empty() && run.first_rows_ms.is_none() {
                    run.first_rows_ms = Some(millis(started.elapsed()));
                }
                for row in rows {
                    let cells = row.as_array().map(Vec::as_slice).unwrap_or(&[]);
                    run.rows.push(cells.iter().map(Cell::from_json).collect());
                }
                Ok(false)
            }
            Some("complete") => {
                run.row_count = record["row_count"].as_u64().unwrap_or_default();
                run.stats = record["stats"].clone();
                run.race = record["race"].clone();
                Ok(true)
            }
            Some("error") => {
                run.row_count = record["row_count"].as_u64().unwrap_or_default();
                run.error = Some(record["error"].clone());
                run.race = record["race"].clone();
                Ok(true)
            }
            other => anyhow::bail!("an NDJSON record of unknown type {other:?}"),
        }
    }
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The run that `records`, read as NDJSON lines, make.
    fn read(records: &[Value]) -> QueryRun {
        let client = Client::new(Duration::from_secs(1)).unwrap();
        let mut run = QueryRun::default();
        for record in records {
            let line = serde_json::to_vec(record).unwrap();
            client.record(&line, Instant::now(), &mut run).unwrap();
        }
        run
    }

    #[tokio::test]
    async fn final_records_carry_the_race_of_a_racing_query() {
        let race = json!({
            "primary": "single",
            "alternative": "streaming",
            "delay_ms": 1000,
            "state": "decided",
            "alternative_started_ms": 1001,
            "winner": "streaming",
            "events": ["streaming started", "streaming finished first"],
        });
        let run = read(&[
            json!({"type": "schema", "query_id": "q", "schema": {"fields": [{"name": "n"}]}}),
            json!({"type": "rows", "rows": [["1"]]}),
            json!({"type": "complete", "query_id": "q", "row_count": 1, "stats": {"rows": 1},
                   "race": race}),
        ]);
        assert!(run.succeeded());
        assert_eq!(run.race, race);
        // The sample keeps it.
        let sample = serde_json::to_value(&run).unwrap();
        assert_eq!(sample["race"], race);
        let read_back: QueryRun = serde_json::from_value(sample).unwrap();
        assert_eq!(read_back.race, race);

        // An error record carries the race as it was when the query failed.
        let interrupted = json!({
            "primary": "streaming",
            "alternative": "single",
            "delay_ms": 0,
            "state": "racing",
            "alternative_started_ms": 0,
        });
        let failed = read(&[json!({
            "type": "error",
            "query_id": "q",
            "row_count": 0,
            "error": {"code": "cancelled", "message": "the query was cancelled"},
            "race": interrupted,
        })]);
        assert_eq!(failed.error_code(), Some("cancelled"));
        assert_eq!(failed.race, interrupted);

        // A query that did not race has none, and its sample says nothing of
        // racing; samples of older clients read without one.
        let plain = read(&[json!({
            "type": "complete",
            "query_id": "q",
            "row_count": 0,
            "stats": {},
        })]);
        assert!(plain.race.is_null());
        assert!(serde_json::to_value(&plain).unwrap().get("race").is_none());
        let older: QueryRun = serde_json::from_value(json!({
            "endpoint": "http://node",
            "http_status": 202,
            "submit_ms": 1.0,
            "total_ms": 2.0,
            "row_count": 0,
            "result_bytes": 0,
        }))
        .unwrap();
        assert!(older.race.is_null());
    }
}
