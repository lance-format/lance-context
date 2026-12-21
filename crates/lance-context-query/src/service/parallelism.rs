//! How many partitions each task of a streaming query runs, chosen for the
//! CPUs its tasks are granted once its topology, join order and hash join
//! builds are (see [`super::topology`], [`super::order`] and
//! [`super::build`]).
//!
//! DataFusion plans a query's operators with up to the session's target
//! partitions (`SQL_TARGET_PARTITIONS`), set for the CPUs of one node, and
//! runs each partition as a task of the node's runtime, so that one query
//! keeps the node's CPUs busy. A streaming query runs a task of each of its
//! stages on each member it distributes to, all at once, every one with as
//! many partitions. Members that share CPUs (a CPU pool or a host, see
//! [`crate::cost::cpus`]) run the partitions of all of their tasks on the
//! same CPUs: several times more runnable partitions than CPUs, whose work
//! is interleaved, and which a CPU quota throttles together.
//!
//! So when the ready members share CPUs, a streaming query's tasks may plan
//! with the partitions the CPUs granted to each allow
//! ([`RoutingPolicy::granted_partitions`]): the CPUs of the reference nodes
//! a stage's tasks run on ([`CpuSpread::nodes`], a member's mean CPUs each),
//! divided among the most tasks one of the query's predicted stages runs
//! (one per ready member, or as the topology or `SQL_STAGE_MAX_TASKS` caps
//! them), rounded down to a power of two, and at least two. When that is
//! fewer partitions than the query plans with, the query is planned again
//! with them from its optimized plan, reading no data
//! ([`PreparedQuery::replanned_with_partitions`]), keeping the join order
//! and hash join builds chosen for it. The plan replaces the one the steps
//! before chose unless it has another schema or output ordering, or would
//! run in other stages. A plan without stages runs as one task on its owner
//! and keeps its partitions.
//!
//! The cost model prices fewer partitions as cores left idle, and does not
//! price several tasks' partitions contending for the same CPUs, so the
//! choice follows the CPUs granted, not the model; the estimates, the mode,
//! the topology and the state the query holds stay those of the plan the
//! steps before chose, and a race runs the routed plan on one node.
//! Planning again stops after [`REPLANNING`] or at the deadline. The plan
//! DataFusion Distributed makes from the chosen plan must have the stages
//! predicted for the plan it replaces; otherwise the query is planned as
//! the steps before chose it.

use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};
use url::Url;

use super::routing::{Backend, Capacity, RoutingDecision, RoutingPolicy, StageInfo};
use super::topology::{price, StageCap, Topology};
use crate::cost::{CpuSpread, PlanCost};
use crate::engine::PreparedQuery;
use crate::error::QueryError;

/// The longest one query plans again with other partitions.
pub const REPLANNING: Duration = Duration::from_millis(250);

/// How many partitions a streaming query's tasks run, and why.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct PartitionFinalization {
    /// The most tasks one stage runs.
    pub tasks_per_stage: usize,
    /// The CPUs those tasks run on: the reference nodes' worth of the
    /// members' CPUs they share, a member's mean CPUs each.
    pub cpus: f64,
    /// The CPUs each task is granted: `cpus` over `tasks_per_stage`.
    pub granted_cpus: f64,
    /// Partitions per task the query was planned with, and the partitions
    /// it runs.
    pub initial: usize,
    pub chosen: usize,
    pub reason: String,
    /// Microseconds the query took to plan again, and its plan to check.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub planning_micros: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pricing_micros: Option<u64>,
    /// Whether the distributed plan made with the chosen partitions had the
    /// stages predicted for it. When it did not, the query was planned as
    /// the steps before chose it, which is then the chosen one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revalidated: Option<bool>,
    /// The stage task cap the query is planned with: the topology's, or one
    /// task per ready member (which `SQL_STAGE_MAX_TASKS` may cap further).
    #[serde(skip)]
    stage_cap: usize,
    /// The stages predicted for the plan the query runs.
    #[serde(skip)]
    stages: Vec<StageInfo>,
}

impl PartitionFinalization {
    /// The stage task cap and stages the chosen partitions' plan is planned
    /// with, when they are not the ones the query was planned with.
    pub fn cap(&self) -> Option<StageCap> {
        (self.chosen != self.initial).then(|| StageCap {
            tasks_per_stage: self.stage_cap,
            stages: self.stages.clone(),
        })
    }

    /// Record whether the chosen partitions' distributed plan had the
    /// stages predicted for it (`held`).
    pub fn planned(&mut self, held: bool) {
        if self.chosen == self.initial {
            return;
        }
        self.revalidated = Some(held);
        if !held {
            self.reason.push_str(&format!(
                "; its distributed plan did not have the stages predicted for it, so the query \
                 was planned with {} as before",
                self.initial
            ));
            self.chosen = self.initial;
        }
    }
}

/// Choose the partitions each task of `prepared` runs, which `decision`
/// routed to stream on `members` (each ready member's URL and task slots, in
/// all and free), as the steps before planned it (`prepared` is the plan
/// they chose, and `priced` its topology, when it is not the routed plan or
/// when a step priced it). `capacity` is what routing priced with;
/// `remaining` is the time left before the deadline; `replan` plans the
/// query again with other partitions per task. Returns the choice, and the
/// plan with the chosen partitions when they are not the query's. `None`
/// when there is nothing to choose: another mode, a statement without an
/// estimate, the policy off, fewer than two ready members, members that do
/// not share CPUs, a query planned with two partitions or fewer, or a plan
/// without stages (it runs as one task on its owner).
#[allow(clippy::too_many_arguments)]
pub(super) async fn finalize<R, F>(
    decision: &RoutingDecision,
    prepared: &PreparedQuery,
    capacity: &Capacity<'_>,
    members: &[(Url, usize, usize)],
    policy: &RoutingPolicy,
    remaining: Option<Duration>,
    priced: Option<&Topology>,
    replan: R,
) -> Option<(PartitionFinalization, Option<PreparedQuery>)>
where
    R: FnOnce(usize) -> F,
    F: Future<Output = Result<PreparedQuery, QueryError>>,
{
    // EXPLAIN shows the plan the statement it explains would run.
    let target = prepared.explained().unwrap_or(prepared);
    let estimated = decision
        .estimate
        .as_ref()
        .is_some_and(|estimate| estimate.single_node_seconds.is_some());
    let ready = members.len();
    let initial = target.target_partitions();
    let cpus = capacity.cpus?;
    if decision.mode != Backend::Streaming
        || !estimated
        || !policy.granted_partitions
        || ready < 2
        || initial <= 2
    {
        return None;
    }
    // The stage task cap the query is planned with.
    let stage_cap = decision
        .topology
        .as_ref()
        .map_or(ready, |topology| topology.chosen.tasks_per_stage)
        .clamp(1, ready);
    let checked = Instant::now();
    let plan = target.physical_plan();
    let task_slots = members
        .iter()
        .fold(0usize, |n, (_, total, _)| n.saturating_add(*total));
    let free_slots = members
        .iter()
        .fold(0usize, |n, (_, _, free)| n.saturating_add(*free));
    let stages_of = |plan: &Arc<dyn ExecutionPlan>| {
        price(
            &PlanCost::of(plan),
            stage_cap,
            capacity,
            policy,
            task_slots,
            free_slots,
        )
        .stages
    };
    // The stages predicted for the plan the steps before chose.
    let stages = match priced {
        Some(priced) => priced.stages.clone(),
        None => match &decision.topology {
            Some(topology) if !topology.chosen.stages.is_empty() => topology.chosen.stages.clone(),
            _ => stages_of(plan),
        },
    };
    let mut pricing = checked.elapsed();
    // The most tasks one stage runs (as `SQL_STAGE_MAX_TASKS` caps them
    // too); a plan without stages runs as one task on its owner.
    let tasks = stages.iter().map(|stage| stage.tasks).max()?.max(1);
    let (shared, granted) = granted_cpus(cpus, tasks);
    let partitions = granted_partitions(granted, initial);
    let mut finalization = PartitionFinalization {
        tasks_per_stage: tasks,
        cpus: shared,
        granted_cpus: granted,
        initial,
        chosen: initial,
        reason: String::new(),
        planning_micros: None,
        pricing_micros: Some(micros_of(pricing)),
        revalidated: None,
        stage_cap,
        stages: Vec::new(),
    };
    let grant = format!(
        "each of the {tasks} tasks of a stage is granted {granted:.2} of the {shared:.2} CPUs \
         they run on"
    );
    if partitions >= initial {
        finalization.reason = format!("{initial} partitions per task as planned: {grant}");
        return Some((finalization, None));
    }
    let started = Instant::now();
    let limit = remaining.map_or(REPLANNING, |left| left.min(REPLANNING));
    let variant = match tokio::time::timeout(limit, replan(partitions)).await {
        Ok(Ok(variant)) => variant,
        Ok(Err(error)) => {
            finalization.planning_micros = Some(micros_of(started.elapsed()));
            finalization.reason = format!(
                "{initial} partitions per task as planned: {grant}, but planning the query \
                 with {partitions} failed: {}",
                error.message
            );
            return Some((finalization, None));
        }
        Err(_) => {
            finalization.planning_micros = Some(micros_of(started.elapsed()));
            finalization.reason = format!(
                "{initial} partitions per task as planned: {grant}, but planning the query \
                 with {partitions} stopped at its time limit"
            );
            return Some((finalization, None));
        }
    };
    finalization.planning_micros = Some(micros_of(started.elapsed()));
    let checked = Instant::now();
    let variant_plan = variant.explained().unwrap_or(&variant).physical_plan();
    let same_output = *variant_plan.schema() == *plan.schema()
        && variant_plan.output_ordering() == plan.output_ordering();
    let same_stages = same_output && stages_of(variant_plan) == stages;
    pricing += checked.elapsed();
    finalization.pricing_micros = Some(micros_of(pricing));
    if !same_output {
        finalization.reason = format!(
            "{initial} partitions per task as planned: {grant}, but the query planned with \
             {partitions} has another schema or output ordering"
        );
        return Some((finalization, None));
    }
    if !same_stages {
        finalization.reason = format!(
            "{initial} partitions per task as planned: {grant}, but the query planned with \
             {partitions} would run in other stages"
        );
        return Some((finalization, None));
    }
    finalization.chosen = partitions;
    finalization.stages = stages;
    finalization.reason = format!("{partitions} partitions per task instead of {initial}: {grant}");
    Some((finalization, Some(variant)))
}

fn micros_of(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

/// The CPUs `tasks` tasks of one stage run on, as `cpus` spreads them (the
/// reference nodes' worth of the members' CPUs they share, a member's mean
/// CPUs each), and the CPUs each is granted.
fn granted_cpus(cpus: &CpuSpread, tasks: usize) -> (f64, f64) {
    let shared = cpus.member_cpus * cpus.nodes(tasks);
    (shared, shared / tasks.max(1) as f64)
}

/// The partitions per task `granted` CPUs allow: the largest power of two
/// at most `granted`, and at least two; `initial`, the partitions the query
/// plans with, when that is not fewer (whether or not `initial` is a power
/// of two).
fn granted_partitions(granted: f64, initial: usize) -> usize {
    let mut partitions = 2usize;
    while partitions < initial && ((partitions * 2) as f64) <= granted {
        partitions *= 2;
    }
    partitions.min(initial)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::{CpuGroup, CpuShare};

    /// A member with `millicpus` of a pool of as many on a host of 96 CPUs.
    fn member(host: u64, pool: u64, millicpus: u32) -> Option<CpuShare> {
        Some(CpuShare {
            millicpus,
            host: CpuGroup {
                id: host,
                millicpus: 96_000,
            },
            pool: CpuGroup {
                id: pool,
                millicpus,
            },
        })
    }

    #[test]
    fn tasks_sharing_a_pool_are_granted_its_cpus_between_them() {
        // Two members in one 15-CPU pool: two tasks share 15 CPUs.
        let two = CpuSpread::of(&[member(1, 7, 15_000); 2]).unwrap();
        let (shared, granted) = granted_cpus(&two, 2);
        assert!((shared - 15.0).abs() < 1e-9, "{shared}");
        assert!((granted - 7.5).abs() < 1e-9, "{granted}");
        // Four members: four tasks share them.
        let four = CpuSpread::of(&[member(1, 7, 15_000); 4]).unwrap();
        let (_, granted) = granted_cpus(&four, 4);
        assert!((granted - 3.75).abs() < 1e-9, "{granted}");
        // Two of the four members' tasks share the same pool's CPUs.
        let (_, granted) = granted_cpus(&four, 2);
        assert!((granted - 7.5).abs() < 1e-9, "{granted}");
        // Two pools of 8 CPUs on two hosts, two members each: four tasks
        // run on both pools.
        let pools = CpuSpread::of(&[
            member(1, 7, 8_000),
            member(1, 7, 8_000),
            member(2, 9, 8_000),
            member(2, 9, 8_000),
        ])
        .unwrap();
        let (shared, granted) = granted_cpus(&pools, 4);
        assert!((shared - 16.0).abs() < 1e-9, "{shared}");
        assert!((granted - 4.0).abs() < 1e-9, "{granted}");
    }

    #[test]
    fn the_granted_cpus_round_down_to_a_power_of_two_of_at_least_two() {
        assert_eq!(granted_partitions(7.5, 16), 4);
        assert_eq!(granted_partitions(8.0, 16), 8);
        assert_eq!(granted_partitions(3.75, 16), 2);
        assert_eq!(granted_partitions(4.0, 16), 4);
        assert_eq!(granted_partitions(1.0, 16), 2);
        assert_eq!(granted_partitions(0.0, 16), 2);
        assert_eq!(granted_partitions(7.5, 12), 4);
        assert_eq!(granted_partitions(7.5, 6), 4);
        assert_eq!(granted_partitions(3.75, 3), 2);
        // The query's partitions when the power of two is not fewer, whether
        // or not they are a power of two.
        assert_eq!(granted_partitions(64.0, 16), 16);
        assert_eq!(granted_partitions(4.0, 4), 4);
        assert_eq!(granted_partitions(16.0, 12), 12);
        assert_eq!(granted_partitions(64.0, 12), 12);
        assert_eq!(granted_partitions(7.5, 3), 3);
    }

    #[test]
    fn a_choice_that_did_not_hold_falls_back_to_the_partitions_planned() {
        let mut finalization = PartitionFinalization {
            tasks_per_stage: 2,
            cpus: 15.0,
            granted_cpus: 7.5,
            initial: 16,
            chosen: 4,
            reason: "4 partitions per task instead of 16".to_string(),
            planning_micros: Some(10),
            pricing_micros: Some(10),
            revalidated: None,
            stage_cap: 2,
            stages: Vec::new(),
        };
        assert_eq!(finalization.cap().map(|cap| cap.tasks_per_stage), Some(2));
        let mut held = finalization.clone();
        held.planned(true);
        assert_eq!((held.chosen, held.revalidated), (4, Some(true)));
        finalization.planned(false);
        assert_eq!(finalization.chosen, 16);
        assert_eq!(finalization.revalidated, Some(false));
        assert!(finalization.reason.ends_with("planned with 16 as before"));
        assert_eq!(finalization.cap(), None);
        // A query that keeps its partitions records nothing.
        let mut kept = finalization.clone();
        kept.revalidated = None;
        kept.planned(false);
        assert_eq!(kept.revalidated, None);
    }
}
