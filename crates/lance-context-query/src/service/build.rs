//! How a streaming query's hash joins hold their build sides, chosen once
//! its topology is (see [`super::topology`]).
//!
//! DataFusion collects a hash join's build input into one hash table when
//! the input is estimated below a threshold (`SQL_JOIN_COLLECT_MAX_BYTES`),
//! and otherwise partitions both inputs by key. DataFusion Distributed
//! sends a collected build side whole to every task of the join's stage (a
//! broadcast), unless the join emits build rows, which it then partitions
//! after all. A broadcast moves the build side once for every task and
//! holds it whole in each; partitioning moves both inputs once and divides
//! the table among the tasks. Which is cheaper depends on the tasks a stage
//! runs, the sizes of the two sides and the memory the members have, none
//! of which the threshold, fixed for every query before routing, knows.
//!
//! So once a streaming query's tasks per stage are chosen, other thresholds
//! are tried, at most [`RoutingPolicy::build_candidates`] in all with the
//! routed one. The joins a threshold decides are those whose collected
//! build side would be broadcast; ordered by the estimated bytes of that
//! side, which is what the threshold is compared with (the estimates of
//! [`crate::cost`] are the statistics DataFusion plans joins on), a
//! threshold between two of them collects the smaller ones and partitions
//! the others. Besides the routed threshold, these are tried: the one whose
//! joins are estimated to move the fewest bytes, of those whose tables fit
//! the memory each member has for state that cannot spill, and the one that
//! collects the most joins that fit; or, when the routed plan does not fit,
//! the one that partitions the fewest joins to fit, and then collecting
//! none. No join estimated above [`RoutingPolicy::build_collect_max_bytes`]
//! is collected that the routed threshold does not collect. Each
//! threshold's plan is made again from the query's optimized plan, reading
//! no data ([`PreparedQuery::replanned_with`]), and priced with the cost
//! model with the chosen tasks per stage, as topologies are; a plan whose
//! joins build as another's do, or whose schema or output ordering differ,
//! is not priced. Among the plans the query can run with, those whose
//! tasks fit the free task slots come first, then those estimated to
//! finish before the deadline. Of these, another plan replaces the routed
//! one only when it is estimated at least [`HYSTERESIS`] faster at the end
//! of the range routing uses, so that close estimates do not flip the
//! choice from one run to the next.
//!
//! Planning again stops after [`REPLANNING`] or at the deadline. The plan
//! DataFusion Distributed makes from the chosen plan must have the stages,
//! and the boundaries between them, predicted for it; otherwise the query
//! is planned as routed. The mode and the routed estimates stay the routed
//! plan's, and a race runs the routed plan on one node.

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::physical_plan::joins::HashJoinExec;
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};
use url::Url;

use super::admission::memory_budget;
use super::routing::{format_bytes, Backend, Capacity, RoutingDecision, RoutingPolicy};
use super::topology::{price, StageCap, Topology};
use crate::cost::model::hash_tables_bytes;
use crate::cost::stages::broadcast_safe;
use crate::cost::{estimate_plan, hash_join_build, JoinBuild, NodeEstimate, PlanCost};
use crate::engine::{JoinPlanning, PreparedQuery};
use crate::error::QueryError;

/// The longest one query plans again for other hash join builds.
pub const REPLANNING: Duration = Duration::from_millis(250);

/// The share of the routed plan's estimate another plan must save to
/// replace it.
pub const HYSTERESIS: f64 = 0.1;

/// One hash join of a plan, and how it holds its build side.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct JoinInfo {
    /// The estimated bytes of its build input.
    pub build_bytes: f64,
    pub build: JoinBuild,
}

/// A plan of a streaming query's hash joins, as priced.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct BuildVariant {
    /// Build inputs estimated below these bytes are collected
    /// (DataFusion's `hash_join_single_partition_threshold`).
    pub collect_max_bytes: usize,
    /// The plan's hash joins, outermost first.
    pub joins: Vec<JoinInfo>,
    /// Microseconds the plan took to make again; absent for the routed
    /// plan.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub planning_micros: Option<u64>,
    /// The plan priced with the chosen tasks per stage.
    #[serde(flatten)]
    pub topology: Topology,
}

/// How a streaming query's hash joins hold their build sides.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct BuildFinalization {
    /// The most tasks one stage runs, which every plan was priced with.
    pub tasks_per_stage: usize,
    /// The state that cannot spill each member may hold, when that is
    /// bounded (as [`super::routing::Candidate::budget_bytes`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_bytes: Option<f64>,
    /// The routed plan.
    pub initial: BuildVariant,
    /// The plan the query runs.
    pub chosen: BuildVariant,
    /// The other plans priced.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<BuildVariant>,
    pub reason: String,
    /// Microseconds the other plans took to make, and all of them to
    /// price.
    pub planning_micros: u64,
    pub pricing_micros: u64,
    /// Whether planning stopped at its time limit or the deadline before
    /// every threshold was tried.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    /// Whether the distributed plan made from a chosen plan other than the
    /// routed one had the stages predicted for it. When it did not, the
    /// query was planned as routed, which is then the chosen one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revalidated: Option<bool>,
}

impl BuildFinalization {
    /// The stage task cap and the stages the chosen plan is planned with,
    /// when it is not the routed one.
    pub fn cap(&self) -> Option<StageCap> {
        (self.chosen != self.initial).then(|| StageCap {
            tasks_per_stage: self.tasks_per_stage,
            stages: self.chosen.topology.stages.clone(),
        })
    }

    /// Record whether the chosen plan's distributed plan had the stages
    /// predicted for it (`held`).
    pub fn planned(&mut self, held: bool) {
        if self.chosen == self.initial {
            return;
        }
        self.revalidated = Some(held);
        if !held {
            self.reason.push_str(
                "; its distributed plan did not have the stages predicted for it, so the query \
                 was planned as routed",
            );
            let chosen = std::mem::replace(&mut self.chosen, self.initial.clone());
            self.alternatives.insert(0, chosen);
        }
    }
}

/// Choose how `prepared`, which `decision` routed to stream on `members`
/// (each ready member's URL and task slots, in all and free), holds its
/// hash joins' build sides, with the tasks per stage of the decision's
/// topology. `capacity` is what routing priced with; `remaining` is the
/// time left before the deadline; `priced` is `prepared`'s plan priced with
/// those tasks per stage when it is not the plan routing priced (the query
/// joined in another order, see [`super::order`]); `replan` plans the
/// query again with other join thresholds. Returns the choice, and the
/// chosen plan when it is not the routed one. `None` when there is nothing
/// to choose: another mode, a statement without an estimate, a single
/// candidate allowed, fewer than two ready members, broadcasts off,
/// thresholds that decide nothing
/// ([`PreparedQuery::joins_follow_planning`]) or a routed threshold of 0,
/// or no join a threshold decides.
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
) -> Option<(BuildFinalization, Option<PreparedQuery>)>
where
    R: Fn(JoinPlanning) -> F,
    F: Future<Output = Result<PreparedQuery, QueryError>>,
{
    // EXPLAIN shows the plan the statement it explains would run.
    let target = prepared.explained().unwrap_or(prepared);
    let estimated = decision
        .estimate
        .as_ref()
        .is_some_and(|estimate| estimate.single_node_seconds.is_some());
    let ready = members.len();
    let routed = target.join_planning();
    let broadcasts = capacity.stages.broadcast_joins;
    if decision.mode != Backend::Streaming
        || !estimated
        || policy.build_candidates < 2
        || ready < 2
        || !broadcasts
        || routed.collect_max_bytes == 0
        || !target.joins_follow_planning()
    {
        return None;
    }
    let started = Instant::now();
    let plan = target.physical_plan();
    let joins = eligible(plan, policy);
    if joins.is_empty() {
        return None;
    }
    let tasks = decision
        .topology
        .as_ref()
        .map_or(ready, |topology| topology.chosen.tasks_per_stage);
    let task_slots = members
        .iter()
        .fold(0usize, |n, (_, total, _)| n.saturating_add(*total));
    let free_slots = members
        .iter()
        .fold(0usize, |n, (_, _, free)| n.saturating_add(*free));
    let topology_of = |plan: &Arc<dyn ExecutionPlan>| {
        price(
            &PlanCost::of(plan),
            tasks,
            capacity,
            policy,
            task_slots,
            free_slots,
        )
    };
    let initial = BuildVariant {
        collect_max_bytes: routed.collect_max_bytes,
        joins: plan_joins(plan, broadcasts),
        planning_micros: None,
        topology: match (priced, &decision.topology) {
            (Some(priced), _) => priced.clone(),
            // Step 1 priced the routed plan with these tasks per stage.
            (None, Some(topology)) => topology.chosen.clone(),
            (None, None) => topology_of(plan),
        },
    };
    let budget = member_budget(capacity);
    let thresholds = thresholds(
        &joins,
        routed.collect_max_bytes,
        tasks,
        initial.topology.required_bytes,
        budget,
        policy.build_collect_max_bytes,
        policy.build_candidates - 1,
    );
    let limit = remaining.map_or(REPLANNING, |left| left.min(REPLANNING));
    let mut pricing = started.elapsed();
    let mut planning = Duration::ZERO;
    let mut truncated = false;
    let mut seen = vec![signature(&initial.joins)];
    let mut priced = Vec::new();
    let mut plans = Vec::new();
    for threshold in thresholds {
        let Some(left) = limit
            .checked_sub(started.elapsed())
            .filter(|left| !left.is_zero())
        else {
            truncated = true;
            break;
        };
        let options = JoinPlanning {
            collect_max_bytes: threshold,
            collect_max_rows: if threshold == 0 {
                0
            } else {
                routed.collect_max_rows
            },
        };
        let planned = Instant::now();
        let variant = match tokio::time::timeout(left, replan(options)).await {
            Ok(Ok(variant)) => variant,
            Ok(Err(error)) => {
                planning += planned.elapsed();
                tracing::info!(
                    collect_max_bytes = threshold,
                    error = %error.message,
                    "planning a query's hash joins with another threshold failed"
                );
                continue;
            }
            Err(_) => {
                planning += planned.elapsed();
                truncated = true;
                break;
            }
        };
        let micros = planned.elapsed();
        planning += micros;
        let priced_at = Instant::now();
        let variant_plan = variant.explained().unwrap_or(&variant).physical_plan();
        let joins = plan_joins(variant_plan, broadcasts);
        let signature = signature(&joins);
        let same_output = *variant_plan.schema() == *plan.schema()
            && variant_plan.output_ordering() == plan.output_ordering();
        if same_output && !seen.contains(&signature) {
            seen.push(signature);
            priced.push(BuildVariant {
                collect_max_bytes: threshold,
                joins,
                planning_micros: Some(micros_of(micros)),
                topology: topology_of(variant_plan),
            });
            plans.push(variant);
        }
        pricing += priced_at.elapsed();
    }
    let left = remaining.map(|left| left.saturating_sub(started.elapsed()).as_secs_f64());
    let (chosen, reason) = choose(&initial, &priced, policy, free_slots, left, truncated);
    let (chosen, plan) = match chosen {
        Some(index) => (priced.remove(index), Some(plans.swap_remove(index))),
        None => (initial.clone(), None),
    };
    Some((
        BuildFinalization {
            tasks_per_stage: tasks,
            budget_bytes: budget,
            initial,
            chosen,
            alternatives: priced,
            reason,
            planning_micros: micros_of(planning),
            pricing_micros: micros_of(pricing),
            truncated,
            revalidated: None,
        },
        plan,
    ))
}

fn micros_of(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

/// The state that cannot spill each member may hold, as routing budgets
/// it: seven eighths of the smaller of the memory pool and the query's
/// memory limit, when either is bounded.
fn member_budget(capacity: &Capacity) -> Option<f64> {
    let pool = capacity.memory_pool_bytes.map(memory_budget);
    let query = capacity.query_memory_bytes.map(memory_budget);
    match (pool, query) {
        (Some(pool), Some(query)) => Some(pool.min(query)),
        (pool, query) => pool.or(query),
    }
    .map(|bytes| bytes as f64)
}

/// A hash join of the routed plan whose build a threshold decides.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Eligible {
    /// The estimated bytes of the input it would collect, as DataFusion
    /// rounds them.
    bytes: f64,
    /// The estimated bytes of its other input.
    probe_bytes: f64,
    /// What its table holds in each task when collected, at the end of
    /// the range the policy uses.
    table_bytes: f64,
}

/// The joins of `plan` a threshold decides, smallest first: hash joins
/// whose collected build side DataFusion Distributed would broadcast. A
/// join collects the smaller of its inputs (or its left one, when it
/// cannot swap them) when that is estimated below the threshold.
fn eligible(plan: &Arc<dyn ExecutionPlan>, policy: &RoutingPolicy) -> Vec<Eligible> {
    let estimates: HashMap<*const (), NodeEstimate> = estimate_plan(plan)
        .into_iter()
        .map(|(node, estimate)| (address(&node), estimate))
        .collect();
    let mut joins = Vec::new();
    let _ = plan.apply(|node| {
        let Some(join) = node.downcast_ref::<HashJoinExec>() else {
            return Ok(TreeNodeRecursion::Continue);
        };
        let (Some(left), Some(right)) = (
            estimates.get(&address(join.left())),
            estimates.get(&address(join.right())),
        ) else {
            return Ok(TreeNodeRecursion::Continue);
        };
        let swaps = join.join_type().supports_swap() && !join.null_aware;
        let (build, probe, join_type) = if swaps && right.bytes.round() < left.bytes.round() {
            (right, left, join.join_type().swap())
        } else {
            (left, right, *join.join_type())
        };
        if broadcast_safe(&join_type) && !join.null_aware {
            let spread = policy
                .uncertainty
                .pick(1.0, (-build.sigma).exp(), build.sigma.exp());
            joins.push(Eligible {
                bytes: build.bytes.round().max(0.0),
                probe_bytes: probe.bytes.max(0.0),
                // The batches and one hash table, as the pool reserves them.
                table_bytes: build.bytes.max(0.0) * spread
                    + hash_tables_bytes(build.rows.max(0.0) * spread, 1),
            });
        }
        Ok(TreeNodeRecursion::Continue)
    });
    joins.sort_by(|a, b| a.bytes.total_cmp(&b.bytes));
    joins
}

fn address(node: &Arc<dyn ExecutionPlan>) -> *const () {
    Arc::as_ptr(node) as *const ()
}

/// The hash joins of `plan`, outermost first, and how each holds its build
/// side.
pub(super) fn plan_joins(plan: &Arc<dyn ExecutionPlan>, broadcasts: bool) -> Vec<JoinInfo> {
    let estimates: HashMap<*const (), NodeEstimate> = estimate_plan(plan)
        .into_iter()
        .map(|(node, estimate)| (address(&node), estimate))
        .collect();
    let mut joins = Vec::new();
    let _ = plan.apply(|node| {
        if let (Some(build), Some(join)) = (
            hash_join_build(node, broadcasts),
            node.downcast_ref::<HashJoinExec>(),
        ) {
            joins.push(JoinInfo {
                build_bytes: estimates
                    .get(&address(join.left()))
                    .map_or(0.0, |estimate| estimate.bytes),
                build,
            });
        }
        Ok(TreeNodeRecursion::Continue)
    });
    joins
}

/// The threshold [`finalize`] would try first for `plan`, routed with the
/// threshold `routed`, with `tasks` tasks per stage, when it is priced to
/// hold `required` bytes per member that cannot spill: the one whose joins
/// are estimated to move the fewest bytes of those whose tables fit.
/// `None` when no threshold but the routed one would be tried.
pub(super) fn first_threshold(
    plan: &Arc<dyn ExecutionPlan>,
    routed: usize,
    tasks: usize,
    required: f64,
    capacity: &Capacity,
    policy: &RoutingPolicy,
) -> Option<usize> {
    let joins = eligible(plan, policy);
    if joins.is_empty() || routed == 0 {
        return None;
    }
    thresholds(
        &joins,
        routed,
        tasks,
        required,
        member_budget(capacity),
        policy.build_collect_max_bytes,
        1,
    )
    .into_iter()
    .next()
}

/// How a plan's joins build, whatever their order.
fn signature(joins: &[JoinInfo]) -> Vec<(u64, JoinBuild)> {
    let mut signature: Vec<(u64, JoinBuild)> = joins
        .iter()
        .map(|join| (join.build_bytes.round().max(0.0) as u64, join.build))
        .collect();
    signature.sort_unstable();
    signature
}

/// The thresholds to try besides `routed`, at most `count`, for `joins`
/// (smallest first) with `tasks` tasks per stage, from a routed plan
/// estimated to hold `required` bytes per member that cannot spill, of a
/// `budget` when that is bounded. A threshold collects a prefix of the
/// joins; collecting a join instead of partitioning it adds its table less
/// its share to each member (one task of the join's stage on each), and
/// moves its build side once for every task instead of both of its inputs
/// once. Prefixes that collect a join above `collect_max` that `routed`
/// does not collect are not tried.
fn thresholds(
    joins: &[Eligible],
    routed: usize,
    tasks: usize,
    required: f64,
    budget: Option<f64>,
    collect_max: u64,
    count: usize,
) -> Vec<usize> {
    let n = joins.len();
    let tasks = tasks.max(1) as f64;
    let collected = |k: usize| joins[..k].iter().map(|j| j.table_bytes).sum::<f64>();
    let initial = joins.iter().filter(|j| j.bytes < routed as f64).count();
    let added = |k: usize| (collected(k) - collected(initial)) * (1.0 - 1.0 / tasks);
    let fits = |k: usize| budget.is_none_or(|budget| required + added(k) <= budget);
    let moved = |k: usize| {
        let broadcast: f64 = joins[..k].iter().map(|j| j.bytes * tasks).sum();
        let shuffled: f64 = joins[k..].iter().map(|j| j.bytes + j.probe_bytes).sum();
        broadcast + shuffled
    };
    // A prefix is realizable when a threshold separates it from the rest.
    let threshold = |k: usize| -> Option<usize> {
        if k == 0 {
            return Some(0);
        }
        let last = joins[k - 1].bytes;
        if k == n {
            return Some((last * 2.0).max(last + 1.0) as usize);
        }
        let next = joins[k].bytes;
        (last < next).then(|| ((last * next).sqrt().ceil()).clamp(last + 1.0, next) as usize)
    };
    let allowed = |k: usize| k <= initial || joins[k - 1].bytes <= collect_max as f64;
    let options: Vec<usize> = (0..=n)
        .filter(|&k| threshold(k).is_some() && allowed(k))
        .collect();
    let mut picks: Vec<usize> = Vec::new();
    let fewest = options
        .iter()
        .copied()
        .filter(|&k| fits(k))
        .min_by(|&a, &b| {
            moved(a)
                .total_cmp(&moved(b))
                .then_with(|| a.abs_diff(initial).cmp(&b.abs_diff(initial)))
        });
    picks.extend(fewest);
    if fits(initial) {
        // The most joins collected that fit.
        picks.extend(options.iter().copied().filter(|&k| fits(k)).max());
    } else {
        // The fewest joins partitioned to fit, then none collected.
        picks.extend(
            options
                .iter()
                .copied()
                .filter(|&k| k < initial && fits(k))
                .max(),
        );
        picks.push(0);
    }
    let mut chosen = Vec::new();
    for k in picks {
        if k != initial && !chosen.contains(&k) {
            chosen.push(k);
        }
    }
    chosen.truncate(count);
    chosen.into_iter().filter_map(threshold).collect()
}

/// Which of `priced` to plan with instead of `initial` (`None`: the
/// routed plan), and why. Among the plans that can run, those that fit the
/// `free` slots come first, then those estimated to finish in the seconds
/// `left` before the deadline; of these, the fastest replaces the routed
/// plan when that is not among them, or when it is estimated at least
/// [`HYSTERESIS`] faster.
fn choose(
    initial: &BuildVariant,
    priced: &[BuildVariant],
    policy: &RoutingPolicy,
    free: usize,
    left: Option<f64>,
    truncated: bool,
) -> (Option<usize>, String) {
    let routed = |variant: &BuildVariant| {
        let topology = &variant.topology;
        policy.uncertainty.pick(
            topology.seconds,
            topology.low_seconds,
            topology.high_seconds,
        )
    };
    let all: Vec<(Option<usize>, &BuildVariant)> = std::iter::once((None, initial))
        .chain(priced.iter().enumerate().map(|(i, v)| (Some(i), v)))
        .collect();
    let mut eligible: Vec<(Option<usize>, &BuildVariant)> = all
        .iter()
        .copied()
        .filter(|(_, variant)| variant.topology.infeasible.is_none())
        .collect();
    if eligible
        .iter()
        .any(|(_, variant)| variant.topology.fits_free_slots)
    {
        eligible.retain(|(_, variant)| variant.topology.fits_free_slots);
    }
    if let Some(left) = left {
        if eligible.iter().any(|(_, variant)| routed(variant) <= left) {
            eligible.retain(|(_, variant)| routed(variant) <= left);
        }
    }
    let kept = eligible.iter().any(|(index, _)| index.is_none());
    let fastest = eligible
        .iter()
        .copied()
        .filter_map(|(index, variant)| index.map(|index| (index, variant)))
        .min_by(|(_, a), (_, b)| routed(a).total_cmp(&routed(b)));
    let stopped = if truncated {
        "; planning stopped at its time limit"
    } else {
        ""
    };
    let chosen = fastest
        .filter(|(_, variant)| !kept || routed(variant) <= (1.0 - HYSTERESIS) * routed(initial));
    let Some((index, chosen)) = chosen else {
        let why = if priced.is_empty() {
            format!("no other threshold tried changes how its joins build{stopped}")
        } else if let Some(why) = &initial.topology.infeasible {
            format!("the query {why}, and no other plan priced can run it")
        } else if let Some((_, fastest)) = fastest {
            format!(
                "the fastest other plan, {}, is estimated at {:.3} s, not a tenth below the \
                 {:.3} s as routed{stopped}",
                describe(fastest),
                routed(fastest),
                routed(initial)
            )
        } else {
            format!("no other plan priced runs within the members' slots or the deadline{stopped}")
        };
        return (None, format!("{} as routed: {why}", describe(initial)));
    };
    let why = if let Some(why) = &initial.topology.infeasible {
        format!("as routed, the query {why}")
    } else if !initial.topology.fits_free_slots && chosen.topology.fits_free_slots {
        format!(
            "its {} tasks fit the {free} free task slots, not the {} as routed",
            chosen.topology.task_slots, initial.topology.task_slots
        )
    } else if left.is_some_and(|left| routed(initial) > left && routed(chosen) <= left) {
        format!(
            "it is estimated at {:.3} s, within the {:.3} s left before the deadline, and at \
             {:.3} s as routed",
            routed(chosen),
            left.unwrap_or_default(),
            routed(initial)
        )
    } else {
        format!(
            "it is estimated at {:.3} s, and at {:.3} s as routed",
            routed(chosen),
            routed(initial)
        )
    };
    (
        Some(index),
        format!(
            "{} instead of {}: {why}{stopped}",
            describe(chosen),
            describe(initial)
        ),
    )
}

/// A plan's threshold and how its joins build, as text.
pub(super) fn describe(variant: &BuildVariant) -> String {
    let count = |build: JoinBuild| {
        variant
            .joins
            .iter()
            .filter(|join| join.build == build)
            .count()
    };
    let mut builds = Vec::new();
    for (build, name) in [
        (JoinBuild::Broadcast, "broadcast"),
        (JoinBuild::Partitioned, "partitioned"),
        (JoinBuild::OneTask, "in one task"),
    ] {
        let n = count(build);
        if n > 0 {
            builds.push(format!("{n} {name}"));
        }
    }
    let threshold = if variant.collect_max_bytes == 0 {
        "collecting no build side".to_string()
    } else {
        format!(
            "collecting build sides below {}",
            format_bytes(variant.collect_max_bytes as f64)
        )
    };
    format!("{threshold} (joins: {})", builds.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cost::Boundary;
    use crate::service::routing::StageInfo;

    const MIB: f64 = 1024.0 * 1024.0;

    fn join(bytes: f64, probe_bytes: f64) -> Eligible {
        Eligible {
            bytes,
            probe_bytes,
            table_bytes: bytes * 1.5,
        }
    }

    #[test]
    fn thresholds_separate_the_joins_they_collect() {
        // Joins of 1, 4 and 64 MiB probed by 1 GiB each; 1 MiB is
        // collected as routed (threshold 2 MiB), on 4 tasks per stage.
        let joins = [
            join(MIB, 1024.0 * MIB),
            join(4.0 * MIB, 1024.0 * MIB),
            join(64.0 * MIB, 1024.0 * MIB),
        ];
        let routed = (2.0 * MIB) as usize;
        let unbounded = thresholds(&joins, routed, 4, 0.0, None, 256 << 20, 2);
        // Collecting all three moves the fewest bytes and is also the most
        // that fit: one threshold, above the largest.
        assert_eq!(unbounded, vec![(128.0 * MIB) as usize]);
        // A budget that holds the 4 MiB table's extra but not the 64 MiB
        // one: collect up to 4 MiB, between 4 and 64 MiB.
        let budget = Some(10.0 * MIB);
        let fit = thresholds(&joins, routed, 4, 0.0, budget, 256 << 20, 2);
        assert_eq!(fit, vec![(16.0 * MIB) as usize]);
        assert!(joins[1].bytes < fit[0] as f64 && (fit[0] as f64) <= joins[2].bytes);
        // The collect limit keeps the 64 MiB join partitioned.
        let capped = thresholds(&joins, routed, 4, 0.0, None, 8 << 20, 2);
        assert_eq!(capped, vec![(16.0 * MIB) as usize]);
        // One candidate besides the routed threshold tries only the first.
        assert_eq!(
            thresholds(&joins, routed, 4, 0.0, None, 256 << 20, 1).len(),
            1
        );
    }

    #[test]
    fn thresholds_partition_joins_when_the_routed_plan_does_not_fit() {
        // All three collected as routed; the routed plan needs 300 MiB of
        // a 200 MiB budget. Partitioning the 64 MiB join on 4 tasks frees
        // 64 * 1.5 * 3/4 = 72 MiB, and partitioning all three 77.6 MiB:
        // nothing fits, and collecting none, which holds the least, is
        // tried.
        let joins = [
            join(MIB, 1024.0 * MIB),
            join(4.0 * MIB, 1024.0 * MIB),
            join(64.0 * MIB, 1024.0 * MIB),
        ];
        let routed = (256.0 * MIB) as usize;
        let tried = thresholds(
            &joins,
            routed,
            4,
            300.0 * MIB,
            Some(200.0 * MIB),
            256 << 20,
            2,
        );
        assert_eq!(tried, vec![0]);
        // With a 230 MiB budget, partitioning the 64 MiB join fits (228
        // MiB): that moves the fewest bytes of the plans that fit, and is
        // the fewest joins partitioned to fit; collecting none follows.
        let tried = thresholds(
            &joins,
            routed,
            4,
            300.0 * MIB,
            Some(230.0 * MIB),
            256 << 20,
            2,
        );
        assert_eq!(tried, vec![(16.0 * MIB) as usize, 0]);
    }

    #[test]
    fn thresholds_never_split_joins_of_one_size() {
        let joins = [join(MIB, 512.0 * MIB), join(MIB, 512.0 * MIB)];
        let tried = thresholds(&joins, 0, 2, 0.0, None, 256 << 20, 2);
        // Collecting one of two equal joins is not a threshold.
        assert_eq!(tried, vec![(2.0 * MIB) as usize]);
    }

    fn variant(threshold: usize, seconds: f64, fits: bool) -> BuildVariant {
        BuildVariant {
            collect_max_bytes: threshold,
            joins: vec![JoinInfo {
                build_bytes: 1.0,
                build: if threshold > 1 {
                    JoinBuild::Broadcast
                } else {
                    JoinBuild::Partitioned
                },
            }],
            planning_micros: None,
            topology: Topology {
                tasks_per_stage: 4,
                task_slots: 8,
                seconds,
                low_seconds: seconds / 2.0,
                high_seconds: seconds * 2.0,
                required_bytes: 0.0,
                spill_bytes: 0.0,
                fits_free_slots: fits,
                infeasible: None,
                stages: vec![StageInfo {
                    stage: 1,
                    tasks: 4,
                    boundary: Some(Boundary::Shuffle),
                }],
            },
        }
    }

    #[test]
    fn another_plan_replaces_the_routed_one_only_when_a_tenth_faster() {
        let policy = RoutingPolicy::default();
        let initial = variant(1, 10.0, true);
        let close = [variant(4, 9.5, true)];
        let (chosen, reason) = choose(&initial, &close, &policy, 8, None, false);
        assert_eq!(chosen, None);
        assert!(reason.contains("not a tenth below"), "{reason}");
        let faster = [variant(4, 9.5, true), variant(8, 8.0, true)];
        let (chosen, reason) = choose(&initial, &faster, &policy, 8, None, false);
        assert_eq!(chosen, Some(1));
        assert!(reason.contains("estimated at 8.000 s"), "{reason}");
        // A routed plan that cannot run is replaced by any that can.
        let mut infeasible = initial.clone();
        infeasible.topology.infeasible = Some("needs more memory".into());
        let (chosen, reason) = choose(&infeasible, &close, &policy, 8, None, false);
        assert_eq!(chosen, Some(0));
        assert!(reason.contains("needs more memory"), "{reason}");
        // So is one whose tasks do not fit the free slots.
        let crowded = variant(1, 10.0, false);
        let (chosen, _) = choose(&crowded, &close, &policy, 8, None, false);
        assert_eq!(chosen, Some(0));
        // And one estimated past the deadline.
        let (chosen, reason) = choose(&initial, &close, &policy, 8, Some(9.8), false);
        assert_eq!(chosen, Some(0));
        assert!(reason.contains("before the deadline"), "{reason}");
        // Nothing priced keeps the routed plan.
        let (chosen, reason) = choose(&initial, &[], &policy, 8, None, true);
        assert_eq!(chosen, None);
        assert!(reason.contains("time limit"), "{reason}");
    }

    #[test]
    fn a_chosen_plan_without_its_predicted_stages_falls_back_to_the_routed_one() {
        let initial = variant(1, 10.0, true);
        let chosen = variant(4, 5.0, true);
        let mut build = BuildFinalization {
            tasks_per_stage: 4,
            budget_bytes: None,
            initial: initial.clone(),
            chosen: chosen.clone(),
            alternatives: Vec::new(),
            reason: "chosen".into(),
            planning_micros: 0,
            pricing_micros: 0,
            truncated: false,
            revalidated: None,
        };
        let cap = build.cap().unwrap();
        assert_eq!(cap.tasks_per_stage, 4);
        assert_eq!(cap.stages, chosen.topology.stages);
        let mut held = build.clone();
        held.planned(true);
        assert_eq!(held.revalidated, Some(true));
        assert_eq!(held.chosen, chosen);
        build.planned(false);
        assert_eq!(build.revalidated, Some(false));
        assert_eq!(build.chosen, initial);
        assert_eq!(build.alternatives, vec![chosen]);
        assert!(build.reason.contains("planned as routed"));
        assert!(build.cap().is_none());
    }

    #[test]
    fn plans_describe_their_threshold_and_join_builds() {
        let mut plan = variant(4 << 20, 1.0, true);
        plan.joins.push(JoinInfo {
            build_bytes: 1.0,
            build: JoinBuild::OneTask,
        });
        assert_eq!(
            describe(&plan),
            "collecting build sides below 4.0 MiB (joins: 1 broadcast, 1 in one task)"
        );
        assert_eq!(
            describe(&variant(0, 1.0, true)),
            "collecting no build side (joins: 1 partitioned)"
        );
    }
}
