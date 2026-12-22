//! DataFusion Distributed hooks for Lance scan leaves.
//!
//! The desired-task-count handler sizes a stage from the scan's estimated
//! bytes and optional pre-filter row target; the scale-up handler splits the
//! leaf into per-task variants with disjoint fragment assignments that cover
//! the whole input.

use std::sync::Arc;

use async_trait::async_trait;
use datafusion::common::{extensions_options, Result};
use datafusion::config::{ConfigExtension, SpillCompression};
use datafusion::error::DataFusionError;
use datafusion::execution::config::SessionConfig;
use datafusion::execution::SessionState;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{
    DesiredTaskCountEvent, DesiredTaskCountEventResponse, DistributedExt, DistributedLeafExec,
    FlightSendMetrics, ScaleUpLeafNodeEvent, ScaleUpLeafNodeEventResponse, WorkerPlanRewriteEvent,
    WorkerPlanRewriteEventResponse, WorkerQueryContext, WorkerSessionBuilder,
};

use crate::codec::LanceQueryCodec;
use crate::error::QueryError;
use crate::pool::PoolChannels;
use crate::resources::QueryMemoryRegistry;
use crate::source::{configure_runtime_filters, within_task, LanceScanExec, RuntimeFilterOptions};
use crate::worker_series::{TaskSamples, WorkerTaskSeries};

/// How a streaming query's exchanges compress Arrow Flight messages. The
/// query's owner chooses it for every exchange of the query; readers decode
/// any of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Compression {
    #[default]
    Lz4,
    /// Zstandard at level 3, which Arrow IPC fixes.
    Zstd,
    None,
}

impl Compression {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lz4 => "lz4",
            Self::Zstd => "zstd",
            Self::None => "none",
        }
    }
}

impl std::str::FromStr for Compression {
    type Err = QueryError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "lz4" => Ok(Self::Lz4),
            "zstd" => Ok(Self::Zstd),
            "none" => Ok(Self::None),
            other => Err(QueryError::invalid_request(format!(
                "unknown exchange compression {other:?}; use lz4, zstd or none"
            ))),
        }
    }
}

extensions_options! {
    /// Distributed sizing of Lance scans.
    pub struct LanceDistributedConfig {
        /// Estimated stored bytes of projected columns that one task should
        /// scan. Larger scans request proportionally more tasks.
        pub bytes_per_task: usize, default = 256 * 1024 * 1024
        /// Live rows one task should scan when byte sizes are unknown.
        pub rows_per_task: usize, default = 8 * 1024 * 1024
        /// Optional pre-filter live-row target, even when byte estimates are
        /// available. A CPU-work proxy; zero keeps byte-first sizing.
        pub cpu_rows_per_task: usize, default = 0
        /// Tasks requested for a scan whose size is entirely unknown.
        pub unknown_size_tasks: usize, default = 1
    }
}

impl ConfigExtension for LanceDistributedConfig {
    const PREFIX: &'static str = "lance_scan";
}

fn config(session_config: &SessionConfig) -> LanceDistributedConfig {
    session_config
        .options()
        .extensions
        .get::<LanceDistributedConfig>()
        .cloned()
        .unwrap_or_default()
}

/// The number of tasks a Lance scan asks for: proportional to its estimated
/// size and optional pre-filter row target, at least one, and never more than
/// its fragment count (fragments are the unit of assignment). A row target is
/// a work proxy, not a measured CPU time or a per-task memory guarantee.
pub fn desired_task_count(scan: &LanceScanExec, cfg: &LanceDistributedConfig) -> usize {
    let fragments = scan.spec().fragment_count();
    if fragments <= 1 {
        return 1;
    }
    let by_work = scan.work().and_then(|work| {
        if let Some(bytes) = work.bytes() {
            Some(
                usize::try_from(bytes.div_ceil(cfg.bytes_per_task.max(1) as u64))
                    .unwrap_or(usize::MAX),
            )
        } else {
            work.rows().map(|rows| {
                usize::try_from(rows.div_ceil(cfg.rows_per_task.max(1) as u64))
                    .unwrap_or(usize::MAX)
            })
        }
    });
    let by_rows = if cfg.cpu_rows_per_task > 0 {
        scan.work().and_then(|work| work.rows()).map(|rows| {
            usize::try_from(rows.div_ceil(cfg.cpu_rows_per_task as u64)).unwrap_or(usize::MAX)
        })
    } else {
        None
    };
    by_work
        .unwrap_or(cfg.unknown_size_tasks)
        .max(by_rows.unwrap_or(0))
        .clamp(1, fragments)
}

/// [`datafusion_distributed::DesiredTaskCountHandler`] for [`LanceScanExec`].
pub fn lance_desired_task_count(
    event: DesiredTaskCountEvent,
) -> Option<Result<DesiredTaskCountEventResponse>> {
    let scan = event.plan.downcast_ref::<LanceScanExec>()?;
    let tasks = desired_task_count(scan, &config(event.session_config));
    Some(Ok(DesiredTaskCountEventResponse::desired(tasks)))
}

/// [`datafusion_distributed::ScaleUpLeafNodeHandler`] for [`LanceScanExec`].
pub fn lance_scale_up_leaf_node(
    event: ScaleUpLeafNodeEvent,
) -> Option<Result<ScaleUpLeafNodeEventResponse>> {
    let scan = event.plan.downcast_ref::<LanceScanExec>()?;
    let config = config(event.session_config);
    let result = scan
        .split_for_tasks_with_work_targets(
            event.task_count,
            config.bytes_per_task,
            config.cpu_rows_per_task,
        )
        .and_then(|variants| {
            let variants = variants
                .into_iter()
                .map(|variant| Arc::new(variant) as Arc<dyn ExecutionPlan>);
            let leaf = DistributedLeafExec::try_new(Arc::clone(event.plan), variants)?;
            Ok(ScaleUpLeafNodeEventResponse::new(Arc::new(leaf)))
        });
    Some(result)
}

extensions_options! {
    /// Session settings the coordinator fixes for every task of a query. DFD
    /// worker sessions start from DataFusion's defaults, so settings that
    /// affect results (the time zone of time functions) travel with each task.
    pub struct LanceSessionOptions {
        /// Session time zone, e.g. `+00:00`.
        pub time_zone: String, default = "+00:00".to_string()
        /// Logical SQL query id for diagnostics and shared worker budgets.
        pub query_id: String, default = String::new()
    }
}

impl ConfigExtension for LanceSessionOptions {
    const PREFIX: &'static str = "lance_query";
}

/// Set by the worker endpoint on a task it has no slot for.
pub const TASK_REJECTED_HEADER: &str = "x-lance-query-task-rejected";

/// Builds the session each worker task runs in: DataFusion defaults plus this
/// engine's codec (registered at the same codec position as on coordinators),
/// the coordinator's session options (with whether scans take runtime
/// filters, which the task plan's joins and top-k sorts then push to the
/// task's scans) and the pool's worker connections. A
/// task the worker endpoint had no slot for fails here with
/// `resources_exhausted`, which reaches the coordinator as such. A sampled
/// query's streaming task has its plan sampled where it runs
/// ([`crate::worker_series`]).
#[derive(Clone)]
pub struct LanceWorkerSessionBuilder {
    codec: Arc<LanceQueryCodec>,
    channels: Option<PoolChannels>,
    max_tasks: Option<usize>,
    memory: Option<Arc<QueryMemoryRegistry>>,
    task_series: Option<Arc<WorkerTaskSeries>>,
    spill_compression: SpillCompression,
}

impl std::fmt::Debug for LanceWorkerSessionBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LanceWorkerSessionBuilder")
            .field("channels", &self.channels)
            .field("max_tasks", &self.max_tasks)
            .field("memory", &self.memory)
            .field("spill_compression", &self.spill_compression)
            .finish()
    }
}

impl LanceWorkerSessionBuilder {
    pub fn new(codec: Arc<LanceQueryCodec>) -> Self {
        Self {
            codec,
            channels: None,
            max_tasks: None,
            memory: None,
            task_series: None,
            spill_compression: SpillCompression::Uncompressed,
        }
    }

    /// Connect to other workers only through `channels`.
    pub fn with_channels(mut self, channels: PoolChannels) -> Self {
        self.channels = Some(channels);
        self
    }

    /// The task limit named in rejections.
    pub fn with_task_limit(mut self, max_tasks: usize) -> Self {
        self.max_tasks = Some(max_tasks);
        self
    }

    pub(crate) fn with_query_memory(mut self, memory: Arc<QueryMemoryRegistry>) -> Self {
        self.memory = Some(memory);
        self
    }

    /// Sample sampled queries' streaming tasks into `series`.
    pub(crate) fn with_task_series(mut self, series: Arc<WorkerTaskSeries>) -> Self {
        self.task_series = Some(series);
        self
    }

    /// Tasks spill with `compression`, this node's setting.
    pub fn with_spill_compression(mut self, compression: SpillCompression) -> Self {
        self.spill_compression = compression;
        self
    }
}

#[async_trait]
impl WorkerSessionBuilder for LanceWorkerSessionBuilder {
    async fn build_session_state(
        &self,
        ctx: WorkerQueryContext,
    ) -> Result<SessionState, DataFusionError> {
        if let Some(reason) = ctx.headers.get(TASK_REJECTED_HEADER) {
            if reason == "registration" {
                return Err(crate::error::wire_error(crate::error::QueryError::new(
                    crate::error::ErrorCode::PoolUnavailable,
                    "worker registration is unavailable or expired",
                )));
            }
            if reason == "reservation" || reason == "draining" {
                return Err(DataFusionError::ResourcesExhausted(
                    if reason == "reservation" {
                        "the worker rejected a missing, expired, exhausted or mismatched pipeline reservation"
                    } else {
                        "the worker is draining and rejects new unreserved tasks"
                    }.to_string(),
                ));
            }
            let limit = self.max_tasks.map_or_else(
                || "its maximum number of".to_string(),
                |max| format!("its maximum of {max}"),
            );
            return Err(DataFusionError::ResourcesExhausted(format!(
                "a query pool worker is running {limit} tasks; retry later"
            )));
        }
        let mut builder = ctx
            .builder
            .with_distributed_user_codec_arc(Arc::clone(&self.codec) as _)
            .with_distributed_option_extension_from_headers::<LanceSessionOptions>(&ctx.headers)?
            .with_distributed_option_extension_from_headers::<RuntimeFilterOptions>(&ctx.headers)?;
        if let Some(channels) = &self.channels {
            builder = builder.with_distributed_channel_resolver(channels.snapshot());
        }
        crate::functions::replace_in(&mut builder);
        let config = builder.config().get_or_insert_default();
        if let Some(channels) = &self.channels {
            *config = config.clone().with_extension(Arc::new(channels.snapshot()));
        }
        let options = config
            .options()
            .extensions
            .get::<LanceSessionOptions>()
            .cloned()
            .unwrap_or_default();
        tracing::debug!(query = %options.query_id, "starting a distributed task");
        config.options_mut().execution.time_zone = Some(options.time_zone);
        configure_runtime_filters(config.options_mut());
        // Tasks spill as this node's own queries do.
        config.options_mut().execution.spill_compression = self.spill_compression;
        let runtime = match &self.memory {
            Some(memory) => Some(
                memory
                    .runtime(&options.query_id)
                    .map_err(crate::error::wire_error)?,
            ),
            None => None,
        };
        // A sampled query's streaming task: its plan, as decoded and
        // rewritten for the task, is sampled in the query's runtime.
        let sampled = self
            .task_series
            .clone()
            .zip(TaskSamples::from_headers(&ctx.headers))
            .zip(runtime.clone());
        builder = builder.with_distributed_worker_plan_rewrite_handler(
            move |event: WorkerPlanRewriteEvent<'_>| {
                let plan = within_task(event.plan, event.session_config.options())?;
                if let Some(((series, samples), runtime)) = &sampled {
                    // DataFusion Distributed counts what sending the task's
                    // partitions costs in the task's session.
                    let sent = event.session_config.get_extension::<FlightSendMetrics>();
                    series.register(samples, &plan, runtime, sent);
                }
                Ok(WorkerPlanRewriteEventResponse::new(plan))
            },
        );
        if let Some(runtime) = runtime {
            builder = builder.with_runtime_env(runtime);
        }
        Ok(builder.build())
    }
}

#[cfg(test)]
mod tests {
    use datafusion::execution::runtime_env::RuntimeEnv;

    use super::*;
    use crate::error::{ErrorCode, QueryError};
    use crate::source::{
        DatasetOpenerConfig, FragmentWork, LanceDatasetOpener, LanceScanSpec, ScanWork, VersionRef,
    };

    fn sizing_scan(rows: Option<u64>, bytes: Option<u64>) -> LanceScanExec {
        LanceScanExec::new(
            LanceScanSpec {
                table: "sizing".into(),
                dataset: VersionRef {
                    uri: "memory://sizing".into(),
                    version: 1,
                    manifest_timestamp_nanos: 1,
                },
                columns: Vec::new(),
                filter: None,
                limit: None,
                partitions: vec![vec![0, 1, 2, 3]],
                schema: Arc::new(arrow_schema::Schema::empty()),
                options: Default::default(),
            },
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Some(ScanWork {
                fragments: (0..4).map(|id| FragmentWork { id, rows, bytes }).collect(),
                // Selective output does not remove the CPU work of scanning
                // and evaluating the filter over its input rows.
                filter_selectivity: Some(0.0),
                filter_sample: None,
            }),
        )
        .unwrap()
    }

    #[test]
    fn scan_work_sizing_counts_rows_even_when_projected_bytes_are_small() {
        let scan = sizing_scan(Some(1_000), Some(10));
        let mut cfg = LanceDistributedConfig {
            bytes_per_task: usize::MAX,
            ..Default::default()
        };
        assert_eq!(desired_task_count(&scan, &cfg), 1);
        cfg.cpu_rows_per_task = 2_500;
        assert_eq!(desired_task_count(&scan, &cfg), 2);
        cfg.cpu_rows_per_task = 1;
        assert_eq!(desired_task_count(&scan, &cfg), 4);
        cfg.cpu_rows_per_task = usize::MAX;
        assert_eq!(desired_task_count(&scan, &cfg), 1);
    }

    #[test]
    fn scan_work_sizing_preserves_unknown_statistics_and_fallbacks() {
        let mut cfg = LanceDistributedConfig {
            bytes_per_task: usize::MAX,
            cpu_rows_per_task: 2_500,
            unknown_size_tasks: 3,
            ..Default::default()
        };
        assert_eq!(desired_task_count(&sizing_scan(Some(1_000), None), &cfg), 2);
        assert_eq!(desired_task_count(&sizing_scan(None, Some(10)), &cfg), 1);
        assert_eq!(desired_task_count(&sizing_scan(None, None), &cfg), 3);
        cfg.cpu_rows_per_task = 0;
        cfg.rows_per_task = 1_000;
        assert_eq!(desired_task_count(&sizing_scan(Some(1_000), None), &cfg), 4);
    }

    #[test]
    fn scan_work_sizing_clamps_extreme_statistics_and_zero_byte_targets() {
        let scan = sizing_scan(Some(u64::MAX), Some(u64::MAX));
        let cfg = LanceDistributedConfig {
            bytes_per_task: 0,
            cpu_rows_per_task: 1,
            ..Default::default()
        };
        assert_eq!(desired_task_count(&scan, &cfg), 4);
        let empty = sizing_scan(Some(0), Some(0));
        assert_eq!(desired_task_count(&empty, &cfg), 1);
    }

    #[tokio::test]
    async fn worker_sessions_cannot_omit_the_query_identity_to_bypass_its_budget() {
        let codec = Arc::new(LanceQueryCodec::new(Arc::new(LanceDatasetOpener::new(
            DatasetOpenerConfig::default(),
        ))));
        let memory = Arc::new(QueryMemoryRegistry::new(
            Arc::new(RuntimeEnv::default()),
            Some(1),
        ));
        let error = LanceWorkerSessionBuilder::new(codec)
            .with_query_memory(memory)
            .build_session_state(WorkerQueryContext::default())
            .await
            .unwrap_err();
        assert_eq!(QueryError::from(error).code, ErrorCode::InvalidRequest);
    }

    /// A worker's task sessions spill with the node's compression.
    #[tokio::test]
    async fn worker_tasks_spill_with_the_nodes_compression() {
        let codec = Arc::new(LanceQueryCodec::new(Arc::new(LanceDatasetOpener::new(
            DatasetOpenerConfig::default(),
        ))));
        for compression in [
            SpillCompression::Uncompressed,
            SpillCompression::Lz4Frame,
            SpillCompression::Zstd,
        ] {
            let state = LanceWorkerSessionBuilder::new(Arc::clone(&codec))
                .with_spill_compression(compression)
                .build_session_state(WorkerQueryContext::default())
                .await
                .unwrap();
            assert_eq!(
                state.config().options().execution.spill_compression,
                compression
            );
        }
    }

    /// A codec has one name, the same in configuration, requests and what
    /// a query reports.
    #[test]
    fn exchange_codecs_parse_and_serialize_by_name() {
        assert_eq!(Compression::default(), Compression::Lz4);
        for codec in [Compression::Lz4, Compression::Zstd, Compression::None] {
            let name = codec.as_str();
            assert_eq!(name.parse::<Compression>().unwrap(), codec);
            assert_eq!(
                serde_json::to_value(codec).unwrap(),
                serde_json::json!(name)
            );
            assert_eq!(
                serde_json::from_value::<Compression>(serde_json::json!(name)).unwrap(),
                codec
            );
        }
        for name in ["LZ4", "gzip", ""] {
            let error = name.parse::<Compression>().unwrap_err();
            assert_eq!(error.code, ErrorCode::InvalidRequest, "{name}");
            assert!(serde_json::from_value::<Compression>(serde_json::json!(name)).is_err());
        }
    }
}
