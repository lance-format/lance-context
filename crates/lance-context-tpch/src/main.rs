//! `lance-context-tpch`: generate TPC-H fixtures and benchmark SQL nodes.
//!
//! ```text
//! lance-context-tpch generate --data-dir DIR --scale-factor 1 --manifest sf1.json
//! lance-context-tpch run --endpoint http://127.0.0.1:3000 --manifest sf1.json \
//!     --modes single,auto,streaming --verify official --out samples.jsonl
//! lance-context-tpch summarize samples.jsonl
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
    },
    /// Summarize samples files.
    Summarize {
        files: Vec<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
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
            let mut samples = Vec::new();
            for path in &files {
                let file =
                    File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
                for (number, line) in std::io::BufReader::new(file).lines().enumerate() {
                    let line = line?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    let sample: Sample = serde_json::from_str(&line).with_context(|| {
                        format!("{}:{} is not a sample", path.display(), number + 1)
                    })?;
                    samples.push(sample);
                }
            }
            report(&samples, out)?;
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
