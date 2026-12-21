//! Benchmark runs: the selected queries in each mode, repeated, verified,
//! with every sample kept and a summary of them.
//!
//! Modes run one after another. Within a mode, `streams` query streams run
//! at once (1 for isolated runs); each stream runs every selected query in
//! its own order (stream `s` starts at the `s`-th query), first `warmups`
//! times unmeasured, then `iterations` times. Queries go to the endpoints
//! in turn, so with several nodes each one owns some of the queries.
//!
//! Every run, warm-up or not, is verified when a reference is given, and is
//! written to the samples file as soon as it finishes. Failed runs
//! (errors, timeouts, wrong results) are samples too; the summary counts
//! them and leaves a mode's total undefined when any query failed.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{bail, Context as _};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::answers::Answer;
use crate::client::{Client, QueryRun, Submission};
use crate::fixture::Manifest;
use crate::queries::{self, Query};

/// What results are checked against.
#[derive(Debug, Clone, PartialEq)]
pub enum Verify {
    None,
    /// The official answers; only for scale factor 1.
    Official,
    /// The results of the first run of this mode, which must be the first
    /// mode run.
    Mode(String),
    /// Given answers, by query number (for instance another engine's
    /// results at the fixture's scale factor). Queries without one fail
    /// verification.
    Answers(Arc<BTreeMap<u8, Answer>>),
}

impl Verify {
    /// Answers from `dir`: one file per query, `q<N>.out` or `q<N>.csv`
    /// (`q1.out`, `q01.out`, `q1.csv` or `q01.csv`), in the format of the
    /// TPC-H tools' answers and DuckDB's published ones: a `|`-separated
    /// header line, then one line per row.
    pub fn answers_in(dir: &Path) -> anyhow::Result<Verify> {
        let mut answers = BTreeMap::new();
        for query in queries::QUERIES {
            let candidates: Vec<_> = ["out", "csv"]
                .iter()
                .flat_map(|extension| {
                    [
                        dir.join(format!("q{}.{extension}", query.number)),
                        dir.join(format!("q{:02}.{extension}", query.number)),
                    ]
                })
                .collect();
            if let Some(path) = candidates.iter().find(|path| path.exists()) {
                let text = std::fs::read_to_string(path)
                    .with_context(|| format!("cannot read {}", path.display()))?;
                answers.insert(query.number, Answer::parse(&text));
            }
        }
        if answers.is_empty() {
            bail!("{} has no q<N>.out or q<N>.csv answer files", dir.display());
        }
        Ok(Verify::Answers(Arc::new(answers)))
    }
}

impl std::str::FromStr for Verify {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        match text {
            "none" => Ok(Verify::None),
            "official" => Ok(Verify::Official),
            _ => {
                if let Some(mode) = text.strip_prefix("mode:").filter(|mode| !mode.is_empty()) {
                    return Ok(Verify::Mode(mode.to_string()));
                }
                if let Some(dir) = text.strip_prefix("answers:").filter(|dir| !dir.is_empty()) {
                    return Verify::answers_in(Path::new(dir))
                        .map_err(|error| format!("{error:#}"));
                }
                Err(format!(
                    "{text:?} is not a reference: use none, official, mode:<mode> or \
                     answers:<directory>"
                ))
            }
        }
    }
}

/// How to run a benchmark.
#[derive(Debug, Clone)]
pub struct RunOptions {
    pub label: String,
    pub endpoints: Vec<String>,
    pub modes: Vec<String>,
    pub queries: Vec<u8>,
    pub warmups: usize,
    pub iterations: usize,
    pub streams: usize,
    pub timeout: Duration,
    pub verify: Verify,
    /// `lz4`, `zstd` or `none` for every query's exchanges instead of the
    /// nodes' setting; `None` leaves it to the nodes.
    pub exchange_compression: Option<String>,
    /// Ask the owners to sample every query's operators into its history
    /// record (`history_samples`).
    pub history_samples: bool,
}

/// One run of one query.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sample {
    pub label: String,
    pub mode: String,
    pub query: u8,
    pub stream: usize,
    /// Counted from 0 within the warm-ups and within the measured runs.
    pub iteration: usize,
    pub warmup: bool,
    /// RFC 3339.
    pub started_at: String,
    #[serde(flatten)]
    pub run: QueryRun,
    /// The exchange compression the run asked for; absent when it left it to
    /// the nodes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange_compression: Option<String>,
    /// Whether the results matched the reference; absent without one, or
    /// when the run failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mismatch: Option<String>,
}

impl Sample {
    /// Whether the run succeeded and, if checked, was right.
    pub fn ok(&self) -> bool {
        self.run.succeeded() && self.verified != Some(false)
    }
}

/// Where samples go as they finish.
pub trait SampleSink: Send + Sync {
    fn write(&self, sample: &Sample) -> anyhow::Result<()>;
}

/// Samples as JSON lines.
pub struct JsonLines<W: std::io::Write + Send>(pub Mutex<W>);

impl<W: std::io::Write + Send> SampleSink for JsonLines<W> {
    fn write(&self, sample: &Sample) -> anyhow::Result<()> {
        let mut out = self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        serde_json::to_writer(&mut *out, sample)?;
        out.write_all(b"\n")?;
        out.flush()?;
        Ok(())
    }
}

/// What a run ran against, to keep with its samples: the engine revision
/// (as the operator states it), each endpoint's pool diagnostics (node,
/// instance, members and their versions), the client host, the fixture's
/// tables and versions, and the run's options.
pub async fn environment(
    options: &RunOptions,
    manifest: &Manifest,
    engine_revision: Option<&str>,
) -> anyhow::Result<Value> {
    let client = Client::new(Duration::from_secs(10))?;
    let mut endpoints = Vec::new();
    for endpoint in &options.endpoints {
        endpoints.push(json!({
            "endpoint": endpoint,
            "pool": client.get_json(endpoint, "/api/v1/sql/pool").await,
        }));
    }
    let tables: Vec<Value> = manifest
        .tables
        .iter()
        .map(|table| {
            json!({
                "name": table.name,
                "uri": table.uri,
                "version": table.version,
                "rows": table.rows,
                "fragments": table.fragments,
                "bytes": table.bytes,
            })
        })
        .collect();
    Ok(json!({
        "created_at": chrono::Utc::now().to_rfc3339(),
        "label": options.label,
        "engine_revision": engine_revision,
        "tool": {"name": env!("CARGO_PKG_NAME"), "version": env!("CARGO_PKG_VERSION")},
        "fixture": {
            "generator": manifest.generator,
            "layout": manifest.layout,
            "location": manifest.location,
            "tables": tables,
        },
        "endpoints": endpoints,
        "client": host(),
        "options": {
            "modes": options.modes,
            "queries": options.queries,
            "warmups": options.warmups,
            "iterations": options.iterations,
            "streams": options.streams,
            "timeout_ms": u64::try_from(options.timeout.as_millis()).unwrap_or(u64::MAX),
            "exchange_compression": options.exchange_compression,
            "history_samples": options.history_samples,
            "verify": match &options.verify {
                Verify::None => "none".to_string(),
                Verify::Official => "official".to_string(),
                Verify::Mode(mode) => format!("mode:{mode}"),
                Verify::Answers(answers) => format!("answers ({} queries)", answers.len()),
            },
        },
    }))
}

/// The client host: name, CPUs this process may use, and memory.
fn host() -> Value {
    let hostname = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .map(|name| name.trim().to_string())
        .ok();
    let memory_bytes = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|info| {
            info.lines()
                .find_map(|line| line.strip_prefix("MemTotal:"))
                .and_then(|value| {
                    value
                        .trim()
                        .trim_end_matches("kB")
                        .trim()
                        .parse::<u64>()
                        .ok()
                })
                .map(|kib| kib * 1024)
        });
    json!({
        "hostname": hostname,
        "available_parallelism": std::thread::available_parallelism().map(|n| n.get()).ok(),
        "memory_bytes": memory_bytes,
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
    })
}

/// Run the benchmark; every sample goes to `sink` as it finishes and is
/// returned at the end.
pub async fn run(
    options: &RunOptions,
    manifest: &Manifest,
    sink: Arc<dyn SampleSink>,
) -> anyhow::Result<Vec<Sample>> {
    if options.endpoints.is_empty() || options.modes.is_empty() || options.queries.is_empty() {
        bail!("a run needs endpoints, modes and queries");
    }
    if options.streams == 0 || options.warmups + options.iterations == 0 {
        bail!("a run needs at least one stream and one run per query");
    }
    match &options.verify {
        Verify::Official if manifest.generator.scale_factor != 1.0 => bail!(
            "the official answers are for scale factor 1, the fixture's is {}",
            manifest.generator.scale_factor
        ),
        Verify::Mode(mode) if options.modes.first() != Some(mode) => {
            bail!("the reference mode {mode} must be the first mode run")
        }
        _ => {}
    }
    let selected: Vec<&'static Query> = options
        .queries
        .iter()
        .map(|number| queries::query(*number).context("unknown query"))
        .collect::<anyhow::Result<_>>()?;
    let client = Client::new(Duration::from_secs(10))?;
    let versions = manifest.versions();
    let scale_factor = manifest.generator.scale_factor;
    let references: Arc<Mutex<HashMap<u8, Answer>>> = Arc::default();
    let mut samples = Vec::new();
    for mode in &options.modes {
        let reference_mode =
            matches!(&options.verify, Verify::Mode(reference) if reference == mode);
        let streams = (0..options.streams).map(|stream| {
            let client = client.clone();
            let selected = selected.clone();
            let versions = versions.clone();
            let references = Arc::clone(&references);
            let sink = Arc::clone(&sink);
            async move {
                let mut samples = Vec::new();
                let mut order = selected;
                let start = stream % order.len();
                order.rotate_left(start);
                for (warmup, runs) in [(true, options.warmups), (false, options.iterations)] {
                    for iteration in 0..runs {
                        for (position, query) in order.iter().enumerate() {
                            let endpoint = &options.endpoints
                                [(stream + position + iteration) % options.endpoints.len()];
                            let mut submission = submission(
                                query,
                                scale_factor,
                                mode,
                                options.timeout,
                                &versions,
                                options.exchange_compression.as_deref(),
                            )?;
                            submission.history_samples = options.history_samples;
                            let started_at = chrono::Utc::now().to_rfc3339();
                            let mut run = client.run(endpoint, &submission).await;
                            let (verified, mismatch) = check(
                                &options.verify,
                                reference_mode,
                                query,
                                &mut run,
                                &references,
                            );
                            run.rows = Vec::new();
                            let sample = Sample {
                                label: options.label.clone(),
                                mode: mode.clone(),
                                query: query.number,
                                stream,
                                iteration,
                                warmup,
                                started_at,
                                run,
                                exchange_compression: options.exchange_compression.clone(),
                                verified,
                                mismatch,
                            };
                            sink.write(&sample)?;
                            samples.push(sample);
                        }
                    }
                }
                anyhow::Ok(samples)
            }
        });
        for stream in futures::future::try_join_all(streams).await? {
            samples.extend(stream);
        }
    }
    Ok(samples)
}

fn submission(
    query: &Query,
    scale_factor: f64,
    mode: &str,
    timeout: Duration,
    versions: &HashMap<String, u64>,
    exchange_compression: Option<&str>,
) -> anyhow::Result<Submission> {
    let pins = query
        .tables
        .iter()
        .map(|table| {
            let version = versions
                .get(table.name())
                .with_context(|| format!("the manifest has no table {table}"))?;
            Ok(json!({"table": table.name(), "version": version}))
        })
        .collect::<anyhow::Result<Vec<Value>>>()?;
    Ok(Submission {
        sql: query.sql_at(scale_factor).into_owned(),
        execution: mode.to_string(),
        timeout_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
        versions: pins,
        exchange_compression: exchange_compression.map(str::to_string),
        history_samples: false,
    })
}

/// Verify one run's rows; `(verified, mismatch)`.
fn check(
    verify: &Verify,
    reference_mode: bool,
    query: &Query,
    run: &mut QueryRun,
    references: &Mutex<HashMap<u8, Answer>>,
) -> (Option<bool>, Option<String>) {
    if !run.succeeded() {
        return (None, None);
    }
    let reference = match verify {
        Verify::None => return (None, None),
        Verify::Official => Answer::sf1(query.number),
        Verify::Answers(answers) => answers.get(&query.number).cloned(),
        Verify::Mode(_) => {
            let mut references = references
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if reference_mode && !references.contains_key(&query.number) {
                // The reference mode's first successful run is the
                // reference; its own later runs are checked against it.
                references.insert(
                    query.number,
                    Answer::from_rows(run.columns.clone(), &run.rows),
                );
                return (None, None);
            }
            references.get(&query.number).cloned()
        }
    };
    let Some(reference) = reference else {
        return (
            Some(false),
            Some(format!("no reference results for Q{}", query.number)),
        );
    };
    match reference.check(&run.rows, query.order_by) {
        Ok(()) => (Some(true), None),
        Err(mismatch) => (Some(false), Some(mismatch.0)),
    }
}

/// Statistics of a set of measurements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spread {
    pub count: usize,
    pub median: f64,
    pub min: f64,
    pub max: f64,
    pub p25: f64,
    pub p75: f64,
}

impl Spread {
    pub fn of(values: &[f64]) -> Option<Spread> {
        if values.is_empty() {
            return None;
        }
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        let at = |fraction: f64| {
            let position = fraction * (sorted.len() - 1) as f64;
            let (low, high) = (position.floor() as usize, position.ceil() as usize);
            sorted[low] + (sorted[high] - sorted[low]) * (position - low as f64)
        };
        Some(Spread {
            count: sorted.len(),
            median: at(0.5),
            min: sorted[0],
            max: sorted[sorted.len() - 1],
            p25: at(0.25),
            p75: at(0.75),
        })
    }
}

/// One query in one mode, over its measured runs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuerySummary {
    pub query: u8,
    pub runs: usize,
    pub failures: usize,
    /// Runs whose results did not match the reference.
    pub wrong: usize,
    /// Error codes of the failures, with their counts.
    pub errors: BTreeMap<String, usize>,
    /// The backends that ran the query, with their counts.
    pub backends: BTreeMap<String, usize>,
    /// End-to-end times of the successful runs (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_ms: Option<Spread>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub submit_ms: Option<Spread>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_rows_ms: Option<Spread>,
    /// Server-side times of the successful runs (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planning_ms: Option<Spread>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queued_ms: Option<Spread>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_ms: Option<Spread>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_batch_ms: Option<Spread>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shuffle_bytes: Option<Spread>,
    /// Tasks of the distributed plan, and those of them that ran on other
    /// nodes: zero when the query ran on its owner alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_tasks: Option<Spread>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_execution_tasks: Option<Spread>,
    /// What the successful runs' streaming exchanges cost (`stats.exchange`):
    /// a spread for each of its numbers that the runs reported.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub exchange: BTreeMap<String, Spread>,
    pub rows: u64,
}

/// The numbers of a query's `stats.exchange`.
const EXCHANGE_STATS: [&str; 10] = [
    "messages",
    "wire_bytes",
    "uncompressed_bytes",
    "sent_bytes",
    "encode_ms",
    "send_wait_ms",
    "decode_ms",
    "receive_start_ms",
    "receive_wait_ms",
    "receive_paused_ms",
];

/// One mode over all its queries.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModeSummary {
    pub label: String,
    pub mode: String,
    pub queries: Vec<QuerySummary>,
    pub failed_queries: Vec<u8>,
    /// Sum of the queries' median end-to-end times (ms); only when every
    /// query succeeded in every measured run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sum_of_medians_ms: Option<f64>,
}

/// Summarize the measured (non-warm-up) samples, per label and mode.
pub fn summarize(samples: &[Sample]) -> Vec<ModeSummary> {
    let mut groups: BTreeMap<(String, String), BTreeMap<u8, Vec<&Sample>>> = BTreeMap::new();
    let mut order: Vec<(String, String)> = Vec::new();
    for sample in samples.iter().filter(|sample| !sample.warmup) {
        let key = (sample.label.clone(), sample.mode.clone());
        if !groups.contains_key(&key) {
            order.push(key.clone());
        }
        groups
            .entry(key)
            .or_default()
            .entry(sample.query)
            .or_default()
            .push(sample);
    }
    order
        .into_iter()
        .map(|key| {
            let queries: Vec<QuerySummary> = groups[&key]
                .iter()
                .map(|(query, samples)| summarize_query(*query, samples))
                .collect();
            let failed_queries: Vec<u8> = queries
                .iter()
                .filter(|query| query.failures > 0 || query.wrong > 0)
                .map(|query| query.query)
                .collect();
            let sum_of_medians_ms = failed_queries.is_empty().then(|| {
                queries
                    .iter()
                    .filter_map(|query| query.total_ms.as_ref().map(|spread| spread.median))
                    .sum()
            });
            ModeSummary {
                label: key.0,
                mode: key.1,
                queries,
                failed_queries,
                sum_of_medians_ms,
            }
        })
        .collect()
}

fn summarize_query(query: u8, samples: &[&Sample]) -> QuerySummary {
    let ok: Vec<&&Sample> = samples.iter().filter(|sample| sample.ok()).collect();
    let mut errors = BTreeMap::new();
    for sample in samples.iter().filter(|sample| !sample.run.succeeded()) {
        let code = sample.run.error_code().unwrap_or("unknown").to_string();
        *errors.entry(code).or_insert(0) += 1;
    }
    let mut backends = BTreeMap::new();
    for sample in samples {
        let backend = sample.run.execution["mode"]
            .as_str()
            .unwrap_or("none")
            .to_string();
        *backends.entry(backend).or_insert(0) += 1;
    }
    let spread = |pick: &dyn Fn(&Sample) -> Option<f64>| {
        Spread::of(
            &ok.iter()
                .filter_map(|sample| pick(sample))
                .collect::<Vec<_>>(),
        )
    };
    let stat = |name: &'static str| {
        move |sample: &Sample| sample.run.stats.get(name).and_then(Value::as_f64)
    };
    QuerySummary {
        query,
        runs: samples.len(),
        failures: samples
            .iter()
            .filter(|sample| !sample.run.succeeded())
            .count(),
        wrong: samples
            .iter()
            .filter(|sample| sample.verified == Some(false))
            .count(),
        errors,
        backends,
        total_ms: spread(&|sample| Some(sample.run.total_ms)),
        submit_ms: spread(&|sample| Some(sample.run.submit_ms)),
        first_rows_ms: spread(&|sample| sample.run.first_rows_ms),
        planning_ms: spread(&stat("planning_ms")),
        queued_ms: spread(&stat("queued_ms")),
        execution_ms: spread(&stat("execution_ms")),
        first_batch_ms: spread(&stat("first_batch_ms")),
        shuffle_bytes: spread(&stat("shuffle_bytes")),
        execution_tasks: spread(&stat("execution_tasks")),
        remote_execution_tasks: spread(&stat("remote_execution_tasks")),
        exchange: EXCHANGE_STATS
            .into_iter()
            .filter_map(|name| {
                let values = spread(&|sample| {
                    sample
                        .run
                        .stats
                        .get("exchange")
                        .and_then(|exchange| exchange.get(name))
                        .and_then(Value::as_f64)
                })?;
                Some((name.to_string(), values))
            })
            .collect(),
        rows: ok.first().map_or(0, |sample| sample.run.row_count),
    }
}

/// A plain-text table of summaries.
pub fn render(summaries: &[ModeSummary]) -> String {
    let mut text = String::new();
    for summary in summaries {
        text.push_str(&format!(
            "{} / {}: {}\n",
            summary.label,
            summary.mode,
            match summary.sum_of_medians_ms {
                Some(total) => format!("sum of medians {:.1} ms", total),
                None => format!("FAILED queries {:?}", summary.failed_queries),
            }
        ));
        text.push_str(
            "  query   runs  fail  wrong  median ms     min ms     max ms  exec ms   tasks  backend\n",
        );
        for query in &summary.queries {
            let ms = |spread: &Option<Spread>, pick: fn(&Spread) -> f64| {
                spread
                    .as_ref()
                    .map_or("-".to_string(), |spread| format!("{:.1}", pick(spread)))
            };
            // Median tasks / median remote tasks.
            let tasks = match (&query.execution_tasks, &query.remote_execution_tasks) {
                (Some(tasks), Some(remote)) => format!("{}/{}", tasks.median, remote.median),
                _ => "-".to_string(),
            };
            text.push_str(&format!(
                "  Q{:<5} {:>5} {:>5} {:>6} {:>10} {:>10} {:>10} {:>8} {:>7}  {}\n",
                query.query,
                query.runs,
                query.failures,
                query.wrong,
                ms(&query.total_ms, |s| s.median),
                ms(&query.total_ms, |s| s.min),
                ms(&query.total_ms, |s| s.max),
                ms(&query.execution_ms, |s| s.median),
                tasks,
                query
                    .backends
                    .iter()
                    .map(|(backend, count)| format!("{backend}×{count}"))
                    .collect::<Vec<_>>()
                    .join(" "),
            ));
            for (code, count) in &query.errors {
                text.push_str(&format!("         error {code} ×{count}\n"));
            }
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spreads() {
        assert_eq!(Spread::of(&[]), None);
        let spread = Spread::of(&[4.0, 1.0, 3.0, 2.0]).unwrap();
        assert_eq!((spread.median, spread.min, spread.max), (2.5, 1.0, 4.0));
        assert_eq!((spread.p25, spread.p75), (1.75, 3.25));
        assert_eq!(Spread::of(&[7.0]).unwrap().median, 7.0);
    }

    #[test]
    fn references() {
        assert_eq!("none".parse::<Verify>(), Ok(Verify::None));
        assert_eq!("official".parse::<Verify>(), Ok(Verify::Official));
        assert_eq!(
            "mode:single".parse::<Verify>(),
            Ok(Verify::Mode("single".into()))
        );
        assert!("mode:".parse::<Verify>().is_err());
        assert!("duckdb".parse::<Verify>().is_err());

        let dir = tempfile::tempdir().unwrap();
        let error = Verify::answers_in(dir.path()).unwrap_err().to_string();
        assert!(error.contains("no q<N>.out or q<N>.csv"), "{error}");
        std::fs::write(dir.path().join("q1.out"), "a  |b\n x |1.00\n").unwrap();
        std::fs::write(dir.path().join("q06.csv"), "revenue\n123141078.2283\n").unwrap();
        std::fs::write(dir.path().join("q7.txt"), "ignored\n").unwrap();
        let reference = format!("answers:{}", dir.path().display());
        let Ok(Verify::Answers(answers)) = reference.parse::<Verify>() else {
            panic!("{reference} does not parse");
        };
        assert_eq!(answers.keys().copied().collect::<Vec<_>>(), [1, 6]);
        assert_eq!(answers[&1].rows, [["x", "1.00"]]);
        assert_eq!(answers[&6].columns, ["revenue"]);
    }

    fn sample(mode: &str, query: u8, warmup: bool, total_ms: f64, error: Option<&str>) -> Sample {
        Sample {
            label: "test".into(),
            mode: mode.into(),
            query,
            stream: 0,
            iteration: 0,
            warmup,
            started_at: String::new(),
            run: QueryRun {
                total_ms,
                error: error.map(|code| json!({"code": code})),
                execution: json!({"mode": mode}),
                ..Default::default()
            },
            exchange_compression: None,
            verified: error.is_none().then_some(true),
            mismatch: None,
        }
    }

    /// A run that asks for a codec sends it with every query and records it
    /// with every sample; samples written before the option still parse.
    #[test]
    fn exchange_compression_is_submitted_and_recorded() {
        let mut versions = HashMap::new();
        for table in [
            "lineitem", "orders", "customer", "nation", "region", "part", "partsupp", "supplier",
        ] {
            versions.insert(table.to_string(), 1);
        }
        let query = crate::queries::query(3).unwrap();
        let timeout = Duration::from_secs(5);
        let plain = submission(query, 1.0, "streaming", timeout, &versions, None).unwrap();
        assert!(plain.body().get("exchange_compression").is_none());
        let zstd = submission(query, 1.0, "streaming", timeout, &versions, Some("zstd")).unwrap();
        assert_eq!(zstd.body()["exchange_compression"], "zstd");
        assert_eq!(zstd.body()["execution"], "streaming");

        let mut recorded = sample("streaming", 3, false, 1.0, None);
        recorded.exchange_compression = Some("none".to_string());
        let line = serde_json::to_value(&recorded).unwrap();
        assert_eq!(line["exchange_compression"], "none");
        let back: Sample = serde_json::from_value(line.clone()).unwrap();
        assert_eq!(back.exchange_compression.as_deref(), Some("none"));
        let mut older = line;
        older
            .as_object_mut()
            .unwrap()
            .remove("exchange_compression");
        let older: Sample = serde_json::from_value(older).unwrap();
        assert_eq!(older.exchange_compression, None);
    }

    /// Operator samples are asked for only when the run asks for them.
    #[test]
    fn history_samples_are_asked_for_only_when_set() {
        let versions: HashMap<String, u64> = ["lineitem", "orders", "customer"]
            .into_iter()
            .map(|table| (table.to_string(), 1))
            .collect();
        let query = crate::queries::query(3).unwrap();
        let timeout = Duration::from_secs(5);
        let mut sampled = submission(query, 1.0, "streaming", timeout, &versions, None).unwrap();
        assert!(sampled.body().get("history_samples").is_none());
        sampled.history_samples = true;
        assert_eq!(sampled.body()["history_samples"], true);
    }

    #[test]
    fn summaries_skip_warmups_and_total_only_complete_modes() {
        let mut distributed = sample("streaming", 1, false, 12.0, None);
        distributed.run.stats = json!({
            "execution_tasks": 19,
            "remote_execution_tasks": 7,
            "exchange": {"compression": "zstd", "wire_bytes": 300, "uncompressed_bytes": 1200},
        });
        let samples = vec![
            sample("single", 1, true, 900.0, None),
            sample("single", 1, false, 10.0, None),
            sample("single", 1, false, 30.0, None),
            sample("single", 2, false, 5.0, None),
            distributed,
            sample("streaming", 2, false, 1.0, Some("deadline_exceeded")),
        ];
        let summaries = summarize(&samples);
        assert_eq!(summaries.len(), 2);
        let single = &summaries[0];
        assert_eq!(single.mode, "single");
        assert_eq!(single.queries[0].runs, 2);
        assert_eq!(single.queries[0].total_ms.as_ref().unwrap().median, 20.0);
        assert_eq!(single.sum_of_medians_ms, Some(25.0));
        let streaming = &summaries[1];
        assert_eq!(streaming.failed_queries, [2]);
        assert_eq!(streaming.sum_of_medians_ms, None);
        assert_eq!(streaming.queries[1].errors["deadline_exceeded"], 1);
        // A spread for each exchange number the runs reported.
        let exchange = &streaming.queries[0].exchange;
        assert_eq!(
            exchange.keys().collect::<Vec<_>>(),
            ["uncompressed_bytes", "wire_bytes"]
        );
        assert_eq!(exchange["wire_bytes"].median, 300.0);
        assert_eq!(exchange["uncompressed_bytes"].median, 1200.0);
        assert!(single.queries[0].exchange.is_empty());
        let table = render(&summaries);
        assert!(table.contains("FAILED queries [2]"), "{table}");
        // Tasks and remote tasks, or `-` without statistics.
        assert!(table.contains("    19/7  streaming×1"), "{table}");
        assert!(table.contains("       -  single×2"), "{table}");
    }
}
