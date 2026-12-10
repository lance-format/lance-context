//! Exchange reuse: a staged query runs each of its distinct reproducible
//! stages once.
//!
//! The distributed planner plans a stage for every network boundary, so a
//! subquery or common table expression that a query reads twice (the revenue
//! view of TPC-H Q15, for example) becomes two stages that compute the same
//! rows. Before the query runs, its plan is rewritten bottom-up: a stage
//! whose exchange, planned tasks and plan equal those of a stage met before,
//! once the stages below both were rewritten the same way, is replaced by
//! that stage. Its consumers then read the outputs that stage commits, and it
//! never runs.
//!
//! Two plans are equal when they encode to the same bytes (their SHA-256
//! digests and lengths match) with the codecs that encode the query's tasks,
//! with each boundary below replaced by the stage it reads, each distributed
//! leaf by its scan for every task (as [`TaskVariantsExec`]), and without the
//! runtime filters of hash joins: a filter has an identity of its own, and
//! equal plans compute equal filters. Equal bytes are equal tasks: every
//! task of a stage runs its plan specialized to its own scans. They name
//! the tables with their bound versions, the projections, filters and
//! expressions, the fragments each task scans, and the partitioning of the
//! stage's output.
//!
//! Only reproducible stages are reused: [`super::determinate`] stages whose
//! inputs are reproducible too. Both consumers of a reused stage keep what
//! they read when it is recomputed after lost outputs, because its tasks
//! write the same rows again; a stage that may write other rows each time it
//! runs would leave two consumers with two different runs of one task. A
//! stage the codecs cannot encode is never reused.

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{internal_err, Result};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool};
use datafusion::physical_plan::joins::HashJoinExec;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::SessionConfig;
use datafusion_distributed::{DistributedCodec, DistributedLeafExec, NetworkBoundaryExt, Stage};
use datafusion_proto::physical_plan::ComposedPhysicalExtensionCodec;
use prost::Message;
use sha2::{Digest, Sha256};

use super::super::exec::{ExchangeKind, MaterializedReadExec, ScalesRuntime, TaskVariantsExec};
use super::super::storage::StageManifest;
use super::{determinate, exchange_kind};

/// A planned stage that runs no tasks: it computes the same rows as another
/// stage of its query, whose committed outputs its consumers read instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReusedStage {
    /// The stage as planned.
    pub stage: usize,
    /// The stage whose outputs its consumers read.
    pub reuses: usize,
}

/// What makes two stages run the same tasks.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct StageKey {
    kind: ExchangeKind,
    tasks: usize,
    plan_bytes: usize,
    plan_sha256: [u8; 32],
}

impl StageKey {
    /// The key as one digest: what the stages above encode in place of the
    /// stage, and what the stage cache looks stages up by.
    fn digest(&self) -> [u8; 32] {
        let kind: u8 = match self.kind {
            ExchangeKind::Shuffle => 0,
            ExchangeKind::Broadcast => 1,
            ExchangeKind::Coalesce => 2,
        };
        let mut hasher = Sha256::new();
        hasher.update(b"lance-context staged stage v1");
        hasher.update([kind]);
        hasher.update((self.tasks as u64).to_le_bytes());
        hasher.update((self.plan_bytes as u64).to_le_bytes());
        hasher.update(self.plan_sha256);
        hasher.finalize().into()
    }
}

/// What [`reuse_exchanges`] found: the head as it runs, the stages that do
/// not run, and the key digest of every reproducible stage that runs.
#[derive(Debug)]
pub(in crate::scales) struct ReusedPlan {
    pub head: Arc<dyn ExecutionPlan>,
    pub reused: Vec<ReusedStage>,
    pub keys: HashMap<usize, [u8; 32]>,
}

/// `head`, a staged query's head stage, with every boundary reading the
/// stage that runs in place of the one it read, and the stages that do not
/// run, by planned stage number. `config` holds the codecs of the query's
/// tasks; encoding a stage's plan holds its size in `pool`.
pub(in crate::scales) fn reuse_exchanges(
    head: &Arc<dyn ExecutionPlan>,
    config: &SessionConfig,
    runtime: &Arc<ScalesRuntime>,
    pool: &Arc<dyn MemoryPool>,
) -> Result<ReusedPlan> {
    let mut rewriter = Rewriter {
        codec: DistributedCodec::new_combined_with_user(config),
        runtime,
        pool,
        first: HashMap::new(),
        stages: HashMap::new(),
        keys: HashMap::new(),
        reused: Vec::new(),
    };
    let head = rewriter.rewrite(Arc::clone(head))?;
    let mut reused = rewriter.reused;
    reused.sort_by_key(|reused| reused.stage);
    Ok(ReusedPlan {
        head,
        reused,
        keys: rewriter.keys,
    })
}

struct Rewriter<'a> {
    codec: ComposedPhysicalExtensionCodec,
    runtime: &'a Arc<ScalesRuntime>,
    pool: &'a Arc<dyn MemoryPool>,
    /// The first stage met with each key.
    first: HashMap<StageKey, usize>,
    /// Every stage met that runs, as it runs, and whether it is
    /// reproducible, by stage number.
    stages: HashMap<usize, (Stage, bool)>,
    /// The key digest of every reproducible stage that runs and has a key.
    keys: HashMap<usize, [u8; 32]>,
    reused: Vec<ReusedStage>,
}

impl Rewriter<'_> {
    /// `plan` (one stage's plan, without the stages below) with each
    /// boundary reading the stage that runs in place of the one it read.
    fn rewrite(&mut self, plan: Arc<dyn ExecutionPlan>) -> Result<Arc<dyn ExecutionPlan>> {
        plan.transform_down(|node| {
            let Some(boundary) = node.as_network_boundary() else {
                return Ok(Transformed::no(node));
            };
            let runs = self.stage(boundary.input_stage(), exchange_kind(&node)?)?;
            let boundary = boundary.with_input_stage(runs)?;
            let boundary: Arc<dyn ExecutionPlan> = boundary;
            // The stage's own plan was rewritten above.
            Ok(Transformed::new(boundary, true, TreeNodeRecursion::Jump))
        })
        .map(|transformed| transformed.data)
    }

    /// The stage that runs in place of `input`, read through a boundary of
    /// `kind`: the first equal stage met, or `input` itself with the stages
    /// below it rewritten.
    fn stage(&mut self, input: &Stage, kind: ExchangeKind) -> Result<Stage> {
        let Stage::Local(stage) = input else {
            return internal_err!("a staged plan's stages must be local");
        };
        if let Some((runs, _)) = self.stages.get(&stage.num) {
            return Ok(runs.clone());
        }
        let plan = self.rewrite(Arc::clone(&stage.plan))?;
        let reproducible = determinate(&plan) && self.inputs_reproducible(&plan);
        if reproducible {
            if let Some(key) = self.key(&plan, kind, stage.tasks)? {
                if let Some(first) = self.first.get(&key) {
                    let (runs, _) = &self.stages[first];
                    self.reused.push(ReusedStage {
                        stage: stage.num,
                        reuses: runs.num(),
                    });
                    return Ok(runs.clone());
                }
                self.keys.insert(stage.num, key.digest());
                self.first.insert(key, stage.num);
            }
        }
        let mut runs = stage.clone();
        runs.plan = plan;
        let runs = Stage::Local(runs);
        self.stages.insert(stage.num, (runs.clone(), reproducible));
        Ok(runs)
    }

    /// Whether every stage `plan` reads is reproducible.
    fn inputs_reproducible(&self, plan: &Arc<dyn ExecutionPlan>) -> bool {
        let mut reproducible = true;
        let _ = plan.apply(|node| {
            let Some(boundary) = node.as_network_boundary() else {
                return Ok(TreeNodeRecursion::Continue);
            };
            reproducible = self
                .stages
                .get(&boundary.input_stage().num())
                .is_some_and(|(_, reproducible)| *reproducible);
            Ok(if reproducible {
                TreeNodeRecursion::Jump
            } else {
                TreeNodeRecursion::Stop
            })
        });
        reproducible
    }

    /// The key of a stage with this plan (its boundaries already read the
    /// stages that run), or `None` when the codecs cannot encode it
    /// faithfully or a stage it reads has no key. Each boundary is encoded as
    /// the key of the stage it reads, so equal stages have equal keys in
    /// every query.
    fn key(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        kind: ExchangeKind,
        tasks: usize,
    ) -> Result<Option<StageKey>> {
        let mut unkeyed = false;
        let comparable = Arc::clone(plan).transform_down(|node| {
            if let Some(boundary) = node.as_network_boundary() {
                let Some(digest) = self.keys.get(&boundary.input_stage().num()) else {
                    unkeyed = true;
                    return Ok(Transformed::new(node, false, TreeNodeRecursion::Stop));
                };
                let input = StageManifest {
                    query: hex(digest),
                    stage: 0,
                    generation: 0,
                    tasks: Vec::new(),
                };
                let reader = MaterializedReadExec::decoded(
                    exchange_kind(&node)?,
                    String::new(),
                    Arc::new(input),
                    node.schema(),
                    node.properties().partitioning.clone(),
                    Arc::clone(self.runtime),
                );
                let reader: Arc<dyn ExecutionPlan> = Arc::new(reader);
                return Ok(Transformed::new(reader, true, TreeNodeRecursion::Jump));
            }
            if let Some(leaf) = node.downcast_ref::<DistributedLeafExec>() {
                // What each task scans (DataFusion Distributed does not
                // encode its leaves).
                let leaf = TaskVariantsExec::try_new(
                    Arc::clone(leaf.original()),
                    leaf.variants().to_vec(),
                )?;
                let leaf: Arc<dyn ExecutionPlan> = Arc::new(leaf);
                return Ok(Transformed::new(leaf, true, TreeNodeRecursion::Jump));
            }
            match node.downcast_ref::<HashJoinExec>() {
                Some(join) if join.dynamic_filter_expr().is_some() => {
                    node.reset_state().map(Transformed::yes)
                }
                _ => Ok(Transformed::no(node)),
            }
        });
        let Ok(comparable) = comparable else {
            return Ok(None);
        };
        if unkeyed {
            return Ok(None);
        }
        // A plan the encoding would change (a window aggregate with FILTER)
        // is not encoded, so equal keys always mean equal plans.
        let Ok(node) = crate::codec::encode_plan(comparable.data, &self.codec) else {
            return Ok(None);
        };
        let plan_bytes = node.encoded_len();
        let memory = MemoryConsumer::new("ScalesExchangeReuse").register(self.pool);
        memory.try_grow(plan_bytes)?;
        let plan_sha256 = Sha256::digest(node.encode_to_vec()).into();
        Ok(Some(StageKey {
            kind,
            tasks,
            plan_bytes,
            plan_sha256,
        }))
    }
}

fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests;
