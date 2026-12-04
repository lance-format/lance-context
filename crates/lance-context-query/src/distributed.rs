//! DataFusion Distributed hooks for Lance scan leaves.
//!
//! The desired-task-count handler sizes a stage from the scan's estimated
//! bytes; the scale-up handler splits the leaf into per-task variants with
//! disjoint fragment assignments that cover the whole input.

use std::sync::Arc;

use async_trait::async_trait;
use datafusion::common::{extensions_options, Result};
use datafusion::config::ConfigExtension;
use datafusion::error::DataFusionError;
use datafusion::execution::config::SessionConfig;
use datafusion::execution::SessionState;
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{
    DesiredTaskCountEvent, DesiredTaskCountEventResponse, DistributedExt, DistributedLeafExec,
    ScaleUpLeafNodeEvent, ScaleUpLeafNodeEventResponse, WorkerQueryContext, WorkerSessionBuilder,
};

use crate::codec::LanceQueryCodec;
use crate::source::LanceScanExec;

extensions_options! {
    /// Distributed sizing of Lance scans.
    pub struct LanceDistributedConfig {
        /// Estimated stored bytes of projected columns that one task should
        /// scan. Larger scans request proportionally more tasks.
        pub bytes_per_task: usize, default = 256 * 1024 * 1024
        /// Live rows one task should scan when byte sizes are unknown.
        pub rows_per_task: usize, default = 8 * 1024 * 1024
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
/// size, at least one, and never more than its fragment count (fragments are
/// the unit of assignment).
pub fn desired_task_count(scan: &LanceScanExec, cfg: &LanceDistributedConfig) -> usize {
    let fragments = scan.spec().fragment_count();
    if fragments <= 1 {
        return 1;
    }
    let by_work = scan.work().and_then(|work| {
        if let Some(bytes) = work.bytes() {
            Some(bytes.div_ceil(cfg.bytes_per_task.max(1) as u64) as usize)
        } else {
            work.rows()
                .map(|rows| rows.div_ceil(cfg.rows_per_task.max(1) as u64) as usize)
        }
    });
    by_work
        .unwrap_or(cfg.unknown_size_tasks)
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
    let result = scan.split_for_tasks(event.task_count).and_then(|variants| {
        let variants = variants
            .into_iter()
            .map(|variant| Arc::new(variant) as Arc<dyn ExecutionPlan>);
        let leaf = DistributedLeafExec::try_new(Arc::clone(event.plan), variants)?;
        Ok(ScaleUpLeafNodeEventResponse::new(Arc::new(leaf)))
    });
    Some(result)
}

/// Builds the session each worker task runs in: DataFusion defaults plus this
/// engine's codec, registered at the same codec position as on coordinators.
#[derive(Debug, Clone)]
pub struct LanceWorkerSessionBuilder {
    codec: Arc<LanceQueryCodec>,
}

impl LanceWorkerSessionBuilder {
    pub fn new(codec: Arc<LanceQueryCodec>) -> Self {
        Self { codec }
    }
}

#[async_trait]
impl WorkerSessionBuilder for LanceWorkerSessionBuilder {
    async fn build_session_state(
        &self,
        ctx: WorkerQueryContext,
    ) -> Result<SessionState, DataFusionError> {
        Ok(ctx
            .builder
            .with_distributed_user_codec_arc(Arc::clone(&self.codec) as _)
            .build())
    }
}
