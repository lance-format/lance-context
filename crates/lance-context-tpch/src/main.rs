//! `lance-context-tpch`: generate TPC-H fixtures and benchmark SQL nodes.
//!
//! ```text
//! lance-context-tpch generate --data-dir DIR --scale-factor 1 --manifest sf1.json
//! lance-context-tpch run --endpoint http://127.0.0.1:3000 --manifest sf1.json \
//!     --modes single,auto,streaming --verify official --out samples.jsonl
//! lance-context-tpch summarize samples.jsonl
//! lance-context-tpch compare before.jsonl after.jsonl --fail-on-regression
//! lance-context-tpch calibrate samples.jsonl --profile profile.json
//! lance-context-tpch query 15
//! ```

use std::collections::HashMap;
use std::fs::File;
use std::io::BufRead as _;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{bail, Context as _};
use clap::{Parser, Subcommand};
use lance_context_query::cost::ReferenceBudget;
use lance_context_tpch::calibrate;
use lance_context_tpch::compare::{self, NoiseRule};
use lance_context_tpch::fixture::{self, FixtureOptions, Manifest};
use lance_context_tpch::queries;
use lance_context_tpch::run::{self, JsonLines, RunOptions, Sample, Verify};

#[derive(Parser)]
#[command(
    version,
    about = "TPC-H fixtures and benchmarks for the lance-context SQL engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Generate the eight tables as Lance datasets and register them.
    Generate {
        /// The server data directory (path or object-store URI).
        #[arg(long)]
        data_dir: String,
        #[arg(long, default_value_t = 1.0)]
        scale_factor: f64,
        /// Where to write the tables; `<data-dir>/tpch/sf<scale factor>`
        /// by default.
        #[arg(long)]
        location: Option<String>,
        #[arg(long, default_value_t = 1 << 20)]
        rows_per_fragment: usize,
        #[arg(long, default_value_t = 8_192)]
        batch_rows: usize,
        /// Parts generated and written at once.
        #[arg(long)]
        concurrency: Option<usize>,
        /// Lance file format version, e.g. 2.0 or 2.1.
        #[arg(long)]
        data_storage_version: Option<String>,
        /// Object-store option `key=value`; repeatable.
        #[arg(long = "storage-option", value_parser = key_value)]
        storage_options: Vec<(String, String)>,
        #[arg(long)]
        overwrite: bool,
        /// Write the tables without registering them.
        #[arg(long)]
        no_register: bool,
        /// Where to write the manifest (a local file).
        #[arg(long)]
        manifest: PathBuf,
    },
    /// Run queries through the REST API and record every run.
    Run {
        /// A node's HTTP base URL; repeat for several nodes.
        #[arg(long = "endpoint", required = true)]
        endpoints: Vec<String>,
        #[arg(long)]
        manifest: PathBuf,
        /// Execution modes, run in this order.
        #[arg(long, value_delimiter = ',', default_value = "single")]
        modes: Vec<String>,
        /// Query numbers: `all`, or a list such as `1,3,5-7`.
        #[arg(long, default_value = "all")]
        queries: String,
        #[arg(long, default_value_t = 1)]
        warmups: usize,
        #[arg(long, default_value_t = 3)]
        iterations: usize,
        /// Concurrent query streams (1 for isolated runs).
        #[arg(long, default_value_t = 1)]
        streams: usize,
        /// Deadline of each query.
        #[arg(long, default_value_t = 3_600)]
        timeout_secs: u64,
        /// `none`, `official` (scale factor 1) or `mode:<mode>`.
        #[arg(long, default_value = "none")]
        verify: Verify,
        #[arg(long, default_value = "run")]
        label: String,
        /// The samples file (JSON lines), appended to.
        #[arg(long)]
        out: PathBuf,
        /// Where to write the summary (JSON).
        #[arg(long)]
        summary: Option<PathBuf>,
        /// Where to write what the run ran against (JSON).
        #[arg(long)]
        environment: Option<PathBuf>,
        /// The revision the nodes' binaries were built from, recorded in
        /// the environment.
        #[arg(long)]
        engine_revision: Option<String>,
        /// Compress every query's exchanges with `lz4`, `zstd` or `none`
        /// instead of the nodes' setting, to compare codecs on the same
        /// processes.
        #[arg(long, value_parser = ["lz4", "zstd", "none"])]
        exchange_compression: Option<String>,
        /// Ask the owners to sample every query's operators into its
        /// history record; the nodes need `SQL_HISTORY_SAMPLE_INTERVAL_MS`
        /// and `SQL_HISTORY_DIR`.
        #[arg(long)]
        history_samples: bool,
    },
    /// Summarize samples files.
    Summarize {
        files: Vec<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Compare two runs query by query: each query's median end-to-end
    /// time, with a change counted only beyond the runs' noise.
    Compare {
        /// The base run's samples file.
        base: PathBuf,
        /// The new run's samples file.
        new: PathBuf,
        /// The smallest relative change of a median that counts.
        #[arg(long, default_value_t = 0.05)]
        min_change: f64,
        /// A change counts only beyond this multiple of the larger relative
        /// spread, (max - min) / median, of the query's measured runs in
        /// the two runs.
        #[arg(long, default_value_t = 2.0)]
        spread_factor: f64,
        /// Where to write the comparison (JSON).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Exit with an error when a query got slower beyond the noise, or
        /// fails in the new run but not in the base run.
        #[arg(long)]
        fail_on_regression: bool,
    },
    /// Fit the routing cost model's reference node to measured runs, and
    /// write it as a profile for `SQL_COST_PROFILE`.
    Calibrate {
        /// Samples files of runs whose server reported estimate breakdowns.
        files: Vec<PathBuf>,
        /// The reference the runs estimated with (their `SQL_COST_PROFILE`);
        /// the engine's default otherwise.
        #[arg(long)]
        base: Option<PathBuf>,
        /// Only runs in these modes (the modes that ran); all by default.
        #[arg(long, value_delimiter = ',')]
        modes: Vec<String>,
        /// How strongly each multiplier is pulled toward 1, against the
        /// squared log errors of the queries.
        #[arg(long, default_value_t = 0.1)]
        ridge: f64,
        /// Where to write the calibrated profile (JSON).
        #[arg(long)]
        profile: Option<PathBuf>,
        /// Where to write the calibration report (JSON).
        #[arg(long)]
        report: Option<PathBuf>,
    },
    /// Print a query's text.
    Query {
        number: u8,
        /// The fixture's scale factor (Q11 depends on it).
        #[arg(long, default_value_t = 1.0)]
        scale_factor: f64,
    },
}

fn key_value(text: &str) -> Result<(String, String), String> {
    text.split_once('=')
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .ok_or_else(|| format!("{text:?} is not key=value"))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Generate {
            data_dir,
            scale_factor,
            location,
            rows_per_fragment,
            batch_rows,
            concurrency,
            data_storage_version,
            storage_options,
            overwrite,
            no_register,
            manifest,
        } => {
            let mut options = FixtureOptions::new(data_dir, scale_factor);
            options.location = location;
            options.rows_per_fragment = rows_per_fragment;
            options.batch_rows = batch_rows;
            if let Some(concurrency) = concurrency {
                options.concurrency = concurrency;
            }
            options.data_storage_version = data_storage_version;
            options.storage_options = storage_options.into_iter().collect::<HashMap<_, _>>();
            options.overwrite = overwrite;
            options.register = !no_register;
            let generated = fixture::generate(&options).await?;
            let text = serde_json::to_string_pretty(&generated)?;
            std::fs::write(&manifest, format!("{text}\n"))
                .with_context(|| format!("cannot write {}", manifest.display()))?;
            for table in &generated.tables {
                eprintln!(
                    "{:<9} {:>12} rows {:>5} fragments {:>14} bytes  version {}  {:.1} s",
                    table.name,
                    table.rows,
                    table.fragments,
                    table.bytes,
                    table.version,
                    table.seconds
                );
            }
            eprintln!(
                "scale factor {} in {:.1} s; manifest {}",
                scale_factor,
                generated.seconds,
                manifest.display()
            );
        }
        Command::Run {
            endpoints,
            manifest,
            modes,
            queries,
            warmups,
            iterations,
            streams,
            timeout_secs,
            verify,
            label,
            out,
            summary,
            environment,
            engine_revision,
            exchange_compression,
            history_samples,
        } => {
            let manifest = Manifest::read(&manifest)?;
            let queries = queries::parse_selection(&queries).map_err(anyhow::Error::msg)?;
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&out)
                .with_context(|| format!("cannot open {}", out.display()))?;
            let sink = Arc::new(JsonLines(Mutex::new(file)));
            let options = RunOptions {
                label,
                endpoints,
                modes,
                queries,
                warmups,
                iterations,
                streams,
                timeout: Duration::from_secs(timeout_secs),
                verify,
                exchange_compression,
                history_samples,
            };
            if let Some(path) = environment {
                let described =
                    run::environment(&options, &manifest, engine_revision.as_deref()).await?;
                let text = serde_json::to_string_pretty(&described)?;
                std::fs::write(&path, format!("{text}\n"))
                    .with_context(|| format!("cannot write {}", path.display()))?;
            }
            let samples = run::run(&options, &manifest, sink).await?;
            report(&samples, summary)?;
            if samples.iter().any(|sample| !sample.warmup && !sample.ok()) {
                bail!(
                    "some runs failed or returned wrong results; see {}",
                    out.display()
                );
            }
        }
        Command::Summarize { files, out } => {
            report(&read_samples(&files)?, out)?;
        }
        Command::Compare {
            base,
            new,
            min_change,
            spread_factor,
            out,
            fail_on_regression,
        } => {
            if !(min_change.is_finite() && min_change >= 0.0)
                || !(spread_factor.is_finite() && spread_factor >= 0.0)
            {
                bail!("--min-change and --spread-factor must be finite and not negative");
            }
            let rule = NoiseRule {
                min_change,
                spread_factor,
            };
            let base = run::summarize(&read_samples(std::slice::from_ref(&base))?);
            let new = run::summarize(&read_samples(std::slice::from_ref(&new))?);
            let comparison = compare::compare(&base, &new, rule);
            print!("{}", compare::render(&comparison));
            if let Some(out) = out {
                let text = serde_json::to_string_pretty(&comparison)?;
                std::fs::write(&out, format!("{text}\n"))
                    .with_context(|| format!("cannot write {}", out.display()))?;
            }
            if comparison.modes.is_empty() {
                bail!("the runs have no label and mode in common");
            }
            if fail_on_regression && comparison.regressed() {
                bail!("queries regressed beyond the noise; see the report above");
            }
        }
        Command::Calibrate {
            files,
            base,
            modes,
            ridge,
            profile,
            report,
        } => {
            let base = match base {
                Some(path) => {
                    let text = std::fs::read_to_string(&path)
                        .with_context(|| format!("cannot read {}", path.display()))?;
                    serde_json::from_str::<ReferenceBudget>(&text)
                        .with_context(|| format!("invalid profile {}", path.display()))?
                }
                None => ReferenceBudget::default(),
            };
            let observations: Vec<_> = calibrate::observations(&read_samples(&files)?)
                .into_iter()
                .filter(|o| modes.is_empty() || modes.contains(&o.mode))
                .collect();
            if observations.is_empty() {
                bail!("no measured run reports an estimate breakdown");
            }
            let calibration = calibrate::calibrate(&observations, ridge, &base);
            print!("{}", calibrate::render(&calibration));
            if let Some(invalid) = calibration.profile.invalid() {
                bail!("the calibrated profile is unusable: {invalid}");
            }
            if let Some(path) = profile {
                let text = serde_json::to_string_pretty(&calibration.profile)?;
                std::fs::write(&path, format!("{text}\n"))
                    .with_context(|| format!("cannot write {}", path.display()))?;
            }
            if let Some(path) = report {
                let text = serde_json::to_string_pretty(&calibration)?;
                std::fs::write(&path, format!("{text}\n"))
                    .with_context(|| format!("cannot write {}", path.display()))?;
            }
        }
        Command::Query {
            number,
            scale_factor,
        } => {
            let query = queries::query(number).context("queries are numbered 1 to 22")?;
            print!("{}", query.sql_at(scale_factor));
        }
    }
    Ok(())
}

fn read_samples(files: &[PathBuf]) -> anyhow::Result<Vec<Sample>> {
    let mut samples = Vec::new();
    for path in files {
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        for (number, line) in std::io::BufReader::new(file).lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let sample: Sample = serde_json::from_str(&line)
                .with_context(|| format!("{}:{} is not a sample", path.display(), number + 1))?;
            samples.push(sample);
        }
    }
    Ok(samples)
}

fn report(samples: &[Sample], out: Option<PathBuf>) -> anyhow::Result<()> {
    let summaries = run::summarize(samples);
    print!("{}", run::render(&summaries));
    if let Some(out) = out {
        let text = serde_json::to_string_pretty(&summaries)?;
        std::fs::write(&out, format!("{text}\n"))
            .with_context(|| format!("cannot write {}", out.display()))?;
    }
    Ok(())
}
