//! Staged distributed execution (`scales`).
//!
//! A staged query is planned exactly like a streaming one: the routed plan
//! goes to DataFusion Distributed's planner, with the same task sizing and
//! scan assignments. Instead of streaming every stage at once, its owner
//! then runs the stages bottom-up with [`ScalesExec`], each stage's tasks
//! writing their outputs to the intermediate storage every member shares,
//! and runs the head stage itself over the committed outputs. A plan whose
//! every stage fits one task runs as one task on the owner, as in streaming
//! mode, and the routing decision reports that.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::physical_plan::ExecutionPlan;
use datafusion_distributed::{DistributedExec, RouteTasksEvent, RouteTasksEventResponse};
use futures::future::BoxFuture;
use url::Url;

use super::routing::{Backend, ExecutionBackend, PlannedExecution};
use super::streaming::{describe, PoolContext};
use crate::engine::PreparedQuery;
use crate::error::{ErrorCode, QueryError};
use crate::pool::NodePool;
use crate::scales::{
    MaterializeExec, ScalesConfig, ScalesExec, ScalesRuntime, StageCache, TaskPlacement,
};

/// Places staged tasks on the pool's ready members.
struct PoolPlacement {
    pool: Arc<NodePool>,
    owner: Url,
}

impl fmt::Debug for PoolPlacement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PoolPlacement")
            .field("owner", &self.owner)
            .finish_non_exhaustive()
    }
}

impl TaskPlacement for PoolPlacement {
    fn owner(&self) -> &Url {
        &self.owner
    }

    fn ready_workers(&self) -> Vec<Url> {
        self.pool.ready_workers()
    }

    fn wait_ready_workers(&self) -> BoxFuture<'_, Vec<Url>> {
        Box::pin(self.pool.wait_ready_workers(self.pool.placement_wait()))
    }

    fn members(&self) -> usize {
        self.pool.size()
    }
}

/// Routes the one-task query of a staged task to the member its head names.
fn route_staged_task(
    event: RouteTasksEvent<'_>,
) -> Option<datafusion::common::Result<RouteTasksEventResponse>> {
    let head = event.plan.downcast_ref::<MaterializeExec>()?;
    let Some(worker) = head.worker() else {
        return Some(Err(QueryError::new(
            ErrorCode::Internal,
            "a staged task was not placed on a member",
        )
        .into_datafusion()));
    };
    Some(Ok(RouteTasksEventResponse::new(vec![
        worker.clone();
        event.task_count
    ])))
}

/// Staged execution across the pool's ready members.
pub struct ScalesBackend {
    context: PoolContext,
    config: ScalesConfig,
    runtime: Arc<ScalesRuntime>,
    /// This node's stage cache, when enabled.
    cache: Option<Arc<StageCache>>,
}

impl fmt::Debug for ScalesBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScalesBackend")
            .field("node", &self.context.pool.self_id())
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl ScalesBackend {
    pub(crate) fn new(
        context: PoolContext,
        config: ScalesConfig,
        runtime: Arc<ScalesRuntime>,
        cache: Option<Arc<StageCache>>,
    ) -> Self {
        Self {
            context,
            config,
            runtime,
            cache,
        }
    }
}

/// The digest of what decides the rows and layout of a staged query's
/// stages besides their plans, which stage keys digest (with the versions
/// of the tables they read): the session's options, the functions it may
/// call, the staged execution settings and whom the query acts for.
fn cache_scope(prepared: &PreparedQuery, config: &ScalesConfig) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let state = prepared.session().state();
    let mut options: Vec<String> = state
        .config()
        .options()
        .entries()
        .into_iter()
        .map(|entry| format!("{}={:?}", entry.key, entry.value))
        .collect();
    options.sort();
    let mut functions: Vec<String> = state
        .scalar_functions()
        .iter()
        .map(|(name, udf)| format!("scalar {name} {:?}", udf.signature()))
        .chain(
            state
                .aggregate_functions()
                .iter()
                .map(|(name, udaf)| format!("aggregate {name} {:?}", udaf.signature())),
        )
        .chain(
            state
                .window_functions()
                .iter()
                .map(|(name, udwf)| format!("window {name} {:?}", udwf.signature())),
        )
        .collect();
    functions.sort();
    let settings = [
        format!("storage {}", config.storage_uri),
        format!("compression {:?}", config.compression),
        format!("shuffle {:?}", config.shuffle),
        format!("adaptive {:?}", config.adaptive),
        match prepared.authorization_scope() {
            Some(scope) => format!("principal {scope}"),
            None => "anonymous".to_owned(),
        },
    ];
    let mut digest = Sha256::new();
    for field in std::iter::once("lance-context stage cache scope v1")
        .chain(options.iter().map(String::as_str))
        .chain(std::iter::once("functions"))
        .chain(functions.iter().map(String::as_str))
        .chain(std::iter::once("settings"))
        .chain(settings.iter().map(String::as_str))
    {
        digest.update((field.len() as u64).to_le_bytes());
        digest.update(field.as_bytes());
    }
    digest.finalize().into()
}

#[async_trait]
impl ExecutionBackend for ScalesBackend {
    fn backend(&self) -> Backend {
        Backend::Scales
    }

    async fn plan(
        &self,
        prepared: &PreparedQuery,
        query_id: &str,
    ) -> Result<PlannedExecution, QueryError> {
        let ready_workers = self.context.pool.ready_workers().len();
        let state = self
            .context
            .state(prepared, query_id, route_staged_task, None)?;
        let plan = self
            .context
            .distribute(prepared, &state, Backend::Scales)
            .await?;
        let mut distribution = describe(&plan, ready_workers);
        if !distribution.distributed {
            return Ok(PlannedExecution::new(
                plan,
                state.task_ctx(),
                Some(distribution),
            ));
        }
        let placement: Arc<dyn TaskPlacement> = Arc::new(PoolPlacement {
            pool: Arc::clone(&self.context.pool),
            owner: self.context.self_url.clone(),
        });
        // The coordinator of the distributed plan (under EXPLAIN ANALYZE's
        // node, for example) is replaced by the staged coordinator.
        let mut progress = None;
        let cache = self
            .cache
            .as_ref()
            .map(|cache| (Arc::clone(cache), cache_scope(prepared, &self.config)));
        let staged = plan
            .transform_down(|node| {
                if node.downcast_ref::<DistributedExec>().is_none() {
                    return Ok(Transformed::no(node));
                }
                if progress.is_some() {
                    return Err(QueryError::new(
                        ErrorCode::Internal,
                        "a staged plan has more than one distributed coordinator",
                    )
                    .into_datafusion());
                }
                let mut staged = ScalesExec::try_new(
                    &node,
                    query_id,
                    self.config.clone(),
                    Arc::clone(&self.runtime),
                    Arc::clone(&placement),
                )?
                .with_range_windows(
                    state.config().batch_size(),
                    state.runtime_env().memory_pool.memory_limit(),
                )?;
                // The stage cache keys stages as exchange reuse does.
                if self.config.reuse_exchanges || cache.is_some() {
                    staged = staged
                        .with_exchange_reuse(state.config(), &state.runtime_env().memory_pool)?;
                }
                if let Some((cache, scope)) = &cache {
                    staged = staged.with_stage_cache(Arc::clone(cache), *scope);
                }
                progress = Some(Arc::clone(staged.progress()));
                Ok(Transformed::new(
                    Arc::new(staged) as Arc<dyn ExecutionPlan>,
                    true,
                    TreeNodeRecursion::Jump,
                ))
            })
            .map_err(QueryError::from)?
            .data;
        let Some(progress) = progress else {
            return Err(QueryError::new(
                ErrorCode::Internal,
                "a distributed plan has no distributed coordinator",
            ));
        };
        // The stages that run: a reused stage's consumers read another.
        distribution.stages = describe(&staged, ready_workers).stages;
        Ok(
            PlannedExecution::new(staged, state.task_ctx(), Some(distribution))
                .with_scales_progress(progress),
        )
    }
}
