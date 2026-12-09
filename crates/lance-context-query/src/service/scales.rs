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
use url::Url;

use super::routing::{Backend, ExecutionBackend, PlannedExecution};
use super::streaming::{describe, PoolContext};
use crate::engine::PreparedQuery;
use crate::error::{ErrorCode, QueryError};
use crate::pool::NodePool;
use crate::scales::{MaterializeExec, ScalesConfig, ScalesExec, ScalesRuntime, TaskPlacement};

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
    ) -> Self {
        Self {
            context,
            config,
            runtime,
        }
    }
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
        let state = self.context.state(prepared, query_id, route_staged_task)?;
        let plan = self.context.distribute(prepared, &state).await?;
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
                )?;
                if self.config.reuse_exchanges {
                    staged = staged
                        .with_exchange_reuse(state.config(), &state.runtime_env().memory_pool)?;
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
