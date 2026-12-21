//! The order a streaming query joins its inputs in, chosen once its
//! topology is (see [`super::topology`]) and before how its hash joins
//! build (see [`super::build`]).
//!
//! DataFusion joins a tree of inner joins in the order the query names its
//! inputs, made connected ([`crate::engine::join_order`]), so a query that
//! names a large table before the small, selective ones it joins with
//! joins, and moves between tasks, rows that later joins drop. Once a
//! streaming query's tasks per stage are chosen, other orders of each tree
//! of three to eight inputs are tried, at most
//! [`RoutingPolicy::order_candidates`] in all with the routed one: left-deep
//! orders that join on a key presumed unique in one side at every step,
//! estimated to produce and move fewer bytes than the routed order, best
//! first. The inputs of each join are planned on their own for their
//! estimates, which reads no data.
//!
//! Each order is planned again from the query's optimized plan with its
//! joins rebuilt in that order ([`PreparedQuery::reordered`]), and priced
//! with the cost model with the chosen tasks per stage, as topologies are:
//! once with the routed join threshold, and, when the build step runs,
//! once with the threshold it would try first for that plan, so that an
//! order is credited with the build sides it makes small enough to collect.
//! The routed order is priced alike. A plan whose schema or output
//! ordering differs is not priced. Among the plans the query can run with,
//! those whose tasks fit the free task slots come first, then those
//! estimated to finish before the deadline. Another order replaces the
//! routed one only when its fastest plan is estimated at least
//! [`HYSTERESIS`] faster than the routed order's fastest plan: each join's
//! estimate carries a wide spread, and orders differ in more of them than
//! build thresholds do.
//!
//! The build step then chooses how the chosen order's hash joins build.
//! Planning stops after [`ORDERING`] or at the deadline. The plan
//! DataFusion Distributed makes from the chosen plan must have the stages,
//! and the boundaries between them, predicted for it; otherwise the query
//! is planned as routed. The mode and the routed estimates stay the routed
//! plan's, and a race runs the routed plan on one node.

use std::future::Future;
use std::time::{Duration, Instant};

use datafusion::physical_plan::ExecutionPlanProperties;
use url::Url;

use super::build::{first_threshold, plan_joins, BuildVariant};
use super::routing::{format_bytes, Backend, Capacity, RoutingDecision, RoutingPolicy};
use super::topology::{price, StageCap, Topology};
use crate::cost::PlanCost;
use crate::engine::join_order::{self, Pricing, MIN_LEAVES};
use crate::engine::{JoinPlanning, JoinRegion, PreparedQuery};
use crate::error::QueryError;

/// The longest one query lists and plans other join orders.
pub const ORDERING: Duration = Duration::from_millis(250);

/// The share of the routed order's estimate another order must save to
/// replace it.
pub const HYSTERESIS: f64 = 0.2;

/// A tree of a streaming query's inner joins.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct JoinRegionInfo {
    /// Its inputs, left to right.
    pub inputs: Vec<String>,
    /// Its joins as routed.
    pub routed: String,
    /// The left-deep orders that join on a key at every step; absent when
    /// none were listed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub orders: Option<usize>,
    /// Why its joins keep their order without other orders being listed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kept: Option<String>,
}

/// An order of a streaming query's inner joins, as priced.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct OrderVariant {
    /// The order of each tree of joins listed, as in
    /// [`JoinOrderFinalization::regions`].
    pub orders: Vec<String>,
    /// The bytes its joins are estimated to produce and to move between
    /// tasks, in the trees listed.
    pub proxy_bytes: f64,
    /// Its plans as priced: with the routed join threshold, then with the
    /// threshold the build step would try first, when that is another.
    pub plans: Vec<BuildVariant>,
}

impl OrderVariant {
    fn describe(&self) -> String {
        self.orders.join("; ")
    }
}

/// How a streaming query's inner joins are ordered.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct JoinOrderFinalization {
    /// The most tasks one stage runs, which every plan was priced with.
    pub tasks_per_stage: usize,
    /// Its trees of three or more inner joins.
    pub regions: Vec<JoinRegionInfo>,
    /// The routed order.
    pub initial: OrderVariant,
    /// The order the query runs.
    pub chosen: OrderVariant,
    /// The other orders priced.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<OrderVariant>,
    pub reason: String,
    /// Microseconds the inputs took to plan and the orders to list, the
    /// other orders to plan, and all of them to price.
    pub listing_micros: u64,
    pub planning_micros: u64,
    pub pricing_micros: u64,
    /// Whether planning stopped at its time limit or the deadline before
    /// every order listed was planned.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    /// Whether the distributed plan made from a chosen order other than
    /// the routed one had the stages predicted for it. When it did not, the
    /// query was planned as routed, which is then the chosen one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revalidated: Option<bool>,
}

impl JoinOrderFinalization {
    /// Whether the query runs another order than the routed one.
    pub fn reordered(&self) -> bool {
        self.chosen != self.initial
    }

    /// The chosen order's plan with the routed join threshold, which the
    /// build step starts from, when it is not the routed one.
    pub fn planned_with(&self) -> Option<&Topology> {
        self.reordered()
            .then(|| self.chosen.plans.first().map(|plan| &plan.topology))
            .flatten()
    }

    /// The stage task cap and the stages the chosen order's plan with the
    /// routed join threshold is planned with, when it is not the routed one.
    pub fn cap(&self) -> Option<StageCap> {
        self.planned_with().map(|topology| StageCap {
            tasks_per_stage: self.tasks_per_stage,
            stages: topology.stages.clone(),
        })
    }

    /// Record whether the chosen order's distributed plan had the stages
    /// predicted for it (`held`).
    pub fn planned(&mut self, held: bool) {
        if !self.reordered() {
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

/// Choose the order `prepared`, which `decision` routed to stream on
/// `members` (each ready member's URL and task slots, in all and free),
/// joins its inputs in, with the tasks per stage of the decision's
/// topology. `capacity` is what routing priced with; `remaining` is the
/// time left before the deadline; `list` lists the query's trees of inner
/// joins with the estimates of their inputs, and `replan` plans the query
/// again with its trees joined in other orders and other join thresholds.
/// Returns the choice, and the chosen order's plan with the routed join
/// threshold when it is not the routed one. `None` when there is nothing to
/// choose: another mode, a statement without an estimate, a single
/// candidate allowed, fewer than two ready members, thresholds that decide
/// nothing ([`PreparedQuery::joins_follow_planning`]), or no tree of three
/// or more inner joins.
#[allow(clippy::too_many_arguments)]
pub(super) async fn finalize<L, FL, R, F>(
    decision: &RoutingDecision,
    prepared: &PreparedQuery,
    capacity: &Capacity<'_>,
    members: &[(Url, usize, usize)],
    policy: &RoutingPolicy,
    remaining: Option<Duration>,
    list: L,
    replan: R,
) -> Option<(JoinOrderFinalization, Option<PreparedQuery>)>
where
    L: FnOnce() -> FL,
    FL: Future<Output = Result<Vec<JoinRegion>, QueryError>>,
    R: Fn(Vec<Option<Vec<usize>>>, JoinPlanning) -> F,
    F: Future<Output = Result<PreparedQuery, QueryError>>,
{
    // EXPLAIN shows the plan the statement it explains would run.
    let target = prepared.explained().unwrap_or(prepared);
    let estimated = decision
        .estimate
        .as_ref()
        .is_some_and(|estimate| estimate.single_node_seconds.is_some());
    let ready = members.len();
    if decision.mode != Backend::Streaming
        || !estimated
        || policy.order_candidates < 2
        || ready < 2
        || !target.joins_follow_planning()
    {
        return None;
    }
    let started = Instant::now();
    let limit = remaining.map_or(ORDERING, |left| left.min(ORDERING));
    let listed = match tokio::time::timeout(limit, list()).await {
        Ok(Ok(listed)) => listed,
        Ok(Err(error)) => {
            tracing::info!(
                error = %error.message,
                "listing a query's trees of inner joins failed"
            );
            return None;
        }
        Err(_) => {
            tracing::info!("listing a query's trees of inner joins reached its time limit");
            return None;
        }
    };
    let routed_joins = target.join_planning();
    let broadcasts = capacity.stages.broadcast_joins;
    let tasks = decision
        .topology
        .as_ref()
        .map_or(ready, |topology| topology.chosen.tasks_per_stage);
    // The largest build side a plan may collect: the routed threshold's,
    // or the largest the build step may choose when it runs.
    let collect_max_bytes = if !broadcasts || routed_joins.collect_max_bytes == 0 {
        0.0
    } else if policy.build_candidates < 2 {
        routed_joins.collect_max_bytes as f64
    } else {
        (routed_joins.collect_max_bytes as f64).max(policy.build_collect_max_bytes as f64)
    };
    let pricing = Pricing {
        tasks,
        collect_max_bytes,
    };
    let count = policy.order_candidates - 1;
    // The trees listed, and for each its routed proxy and the orders
    // estimated below it.
    let mut regions = Vec::new();
    let mut listed_orders: Vec<(usize, f64, Vec<join_order::Order>)> = Vec::new();
    for (index, JoinRegion { region, estimates }) in listed.iter().enumerate() {
        if region.leaves.len() < MIN_LEAVES {
            continue;
        }
        let mut info = JoinRegionInfo {
            inputs: region.names.clone(),
            routed: region.describe_routed(),
            orders: None,
            kept: None,
        };
        match join_order::orders(region, estimates, pricing, count) {
            Ok(orders) => {
                info.orders = Some(orders.found);
                listed_orders.push((index, orders.routed_bytes, orders.better));
            }
            Err(why) => info.kept = Some(why),
        }
        regions.push(info);
    }
    if regions.is_empty() {
        return None;
    }
    let shown: Vec<usize> = listed
        .iter()
        .enumerate()
        .filter(|(_, listed)| listed.region.leaves.len() >= MIN_LEAVES)
        .map(|(index, _)| index)
        .collect();
    let routed_text: Vec<String> = shown
        .iter()
        .map(|&index| listed[index].region.describe_routed())
        .collect();
    let routed_proxy: f64 = listed_orders.iter().map(|(_, routed, _)| routed).sum();
    // Candidate k joins each tree in its k-th order listed, or as routed.
    let mut candidates: Vec<Listed> = Vec::new();
    for k in 0..count {
        let mut orders: Vec<Option<Vec<usize>>> = vec![None; listed.len()];
        let mut text = routed_text.clone();
        let mut proxy = 0.0;
        let mut any = false;
        for (index, routed, better) in &listed_orders {
            match better.get(k) {
                Some(order) => {
                    orders[*index] = Some(order.leaves.clone());
                    if let Some(position) = shown.iter().position(|shown| shown == index) {
                        text[position] = listed[*index].region.describe(&order.leaves);
                    }
                    proxy += order.proxy_bytes;
                    any = true;
                }
                None => proxy += routed,
            }
        }
        if !any {
            break;
        }
        candidates.push(Listed {
            orders,
            text,
            proxy,
        });
    }
    let listing = started.elapsed();
    let listed_count = candidates.len();
    let task_slots = members
        .iter()
        .fold(0usize, |n, (_, total, _)| n.saturating_add(*total));
    let free_slots = members
        .iter()
        .fold(0usize, |n, (_, _, free)| n.saturating_add(*free));
    let topology_of = |plan: &std::sync::Arc<dyn datafusion::physical_plan::ExecutionPlan>| {
        price(
            &PlanCost::of(plan),
            tasks,
            capacity,
            policy,
            task_slots,
            free_slots,
        )
    };
    let plan = target.physical_plan();
    let routed_variant = BuildVariant {
        collect_max_bytes: routed_joins.collect_max_bytes,
        joins: plan_joins(plan, broadcasts),
        planning_micros: None,
        topology: match &decision.topology {
            // Step 1 priced the routed plan with these tasks per stage.
            Some(topology) => topology.chosen.clone(),
            None => topology_of(plan),
        },
    };
    let mut initial = OrderVariant {
        orders: routed_text,
        proxy_bytes: routed_proxy,
        plans: vec![routed_variant],
    };
    let mut pricing_time = Duration::ZERO;
    let mut planning = Duration::ZERO;
    let mut truncated = false;
    let mut priced: Vec<OrderVariant> = Vec::new();
    let mut plans: Vec<PreparedQuery> = Vec::new();
    // The routed order with the threshold the build step tries first, then
    // each other order with both.
    // As the build step will, when it runs.
    let first_of = |plan: &std::sync::Arc<dyn datafusion::physical_plan::ExecutionPlan>,
                    topology: &Topology| {
        if policy.build_candidates < 2 || !broadcasts || routed_joins.collect_max_bytes == 0 {
            return None;
        }
        first_threshold(
            plan,
            routed_joins.collect_max_bytes,
            tasks,
            topology.required_bytes,
            capacity,
            policy,
        )
        .filter(|&threshold| threshold != routed_joins.collect_max_bytes)
    };
    let with_threshold = |threshold: usize| JoinPlanning {
        collect_max_bytes: threshold,
        collect_max_rows: if threshold == 0 {
            0
        } else {
            routed_joins.collect_max_rows
        },
    };
    if !candidates.is_empty() {
        let priced_at = Instant::now();
        let first = first_of(plan, &initial.plans[0].topology);
        pricing_time += priced_at.elapsed();
        if let Some(threshold) = first {
            match plan_within(
                limit,
                started,
                replan(Vec::new(), with_threshold(threshold)),
                &mut planning,
            )
            .await
            {
                Planned::Plan(variant, micros) => {
                    let priced_at = Instant::now();
                    if let Some(priced) = same_output(&variant, plan).then(|| {
                        let variant_plan = variant.explained().unwrap_or(&variant).physical_plan();
                        BuildVariant {
                            collect_max_bytes: threshold,
                            joins: plan_joins(variant_plan, broadcasts),
                            planning_micros: Some(micros),
                            topology: topology_of(variant_plan),
                        }
                    }) {
                        initial.plans.push(priced);
                    }
                    pricing_time += priced_at.elapsed();
                }
                Planned::Failed => {}
                Planned::Stopped => truncated = true,
            }
        }
    }
    for Listed {
        orders,
        text,
        proxy,
    } in candidates
    {
        if truncated {
            break;
        }
        let planned = match plan_within(
            limit,
            started,
            replan(orders.clone(), routed_joins),
            &mut planning,
        )
        .await
        {
            Planned::Plan(variant, micros) => (variant, micros),
            Planned::Failed => continue,
            Planned::Stopped => {
                truncated = true;
                break;
            }
        };
        let (variant, micros) = planned;
        if !same_output(&variant, plan) {
            continue;
        }
        let priced_at = Instant::now();
        let variant_plan = variant.explained().unwrap_or(&variant).physical_plan();
        let at_routed = BuildVariant {
            collect_max_bytes: routed_joins.collect_max_bytes,
            joins: plan_joins(variant_plan, broadcasts),
            planning_micros: Some(micros),
            topology: topology_of(variant_plan),
        };
        let first = first_of(variant_plan, &at_routed.topology);
        pricing_time += priced_at.elapsed();
        let mut order = OrderVariant {
            orders: text,
            proxy_bytes: proxy,
            plans: vec![at_routed],
        };
        if let Some(threshold) = first {
            match plan_within(
                limit,
                started,
                replan(orders, with_threshold(threshold)),
                &mut planning,
            )
            .await
            {
                Planned::Plan(other, micros) => {
                    let priced_at = Instant::now();
                    if same_output(&other, plan) {
                        let other_plan = other.explained().unwrap_or(&other).physical_plan();
                        order.plans.push(BuildVariant {
                            collect_max_bytes: threshold,
                            joins: plan_joins(other_plan, broadcasts),
                            planning_micros: Some(micros),
                            topology: topology_of(other_plan),
                        });
                    }
                    pricing_time += priced_at.elapsed();
                }
                Planned::Failed => {}
                Planned::Stopped => truncated = true,
            }
        }
        priced.push(order);
        plans.push(*variant);
    }
    let left = remaining.map(|left| left.saturating_sub(started.elapsed()).as_secs_f64());
    let (chosen, reason) = choose(&initial, &priced, listed_count, policy, left, truncated);
    let (chosen, plan) = match chosen {
        Some(index) => (priced.remove(index), Some(plans.swap_remove(index))),
        None => (initial.clone(), None),
    };
    Some((
        JoinOrderFinalization {
            tasks_per_stage: tasks,
            regions,
            initial,
            chosen,
            alternatives: priced,
            reason,
            listing_micros: micros_of(listing),
            planning_micros: micros_of(planning),
            pricing_micros: micros_of(pricing_time),
            truncated,
            revalidated: None,
        },
        plan,
    ))
}

/// An order of the query's join trees listed to plan: one for each tree
/// (`None` keeps it as routed), as text for the trees shown, and the bytes
/// its joins are estimated to produce and move.
struct Listed {
    orders: Vec<Option<Vec<usize>>>,
    text: Vec<String>,
    proxy: f64,
}

/// A plan made within the time left, as [`plan_within`] reports it.
enum Planned {
    Plan(Box<PreparedQuery>, u64),
    Failed,
    Stopped,
}

/// `planning`, awaited until `limit` after `started`, its time added to
/// `spent`.
async fn plan_within<F>(
    limit: Duration,
    started: Instant,
    planning: F,
    spent: &mut Duration,
) -> Planned
where
    F: Future<Output = Result<PreparedQuery, QueryError>>,
{
    let Some(left) = limit
        .checked_sub(started.elapsed())
        .filter(|left| !left.is_zero())
    else {
        return Planned::Stopped;
    };
    let planned = Instant::now();
    let result = tokio::time::timeout(left, planning).await;
    let took = planned.elapsed();
    *spent += took;
    match result {
        Ok(Ok(variant)) => Planned::Plan(Box::new(variant), micros_of(took)),
        Ok(Err(error)) => {
            tracing::info!(
                error = %error.message,
                "planning a query's joins in another order failed"
            );
            Planned::Failed
        }
        Err(_) => Planned::Stopped,
    }
}

/// Whether `variant` produces what `plan` does, in the same order.
fn same_output(
    variant: &PreparedQuery,
    plan: &std::sync::Arc<dyn datafusion::physical_plan::ExecutionPlan>,
) -> bool {
    let variant_plan = variant.explained().unwrap_or(variant).physical_plan();
    *variant_plan.schema() == *plan.schema()
        && variant_plan.output_ordering() == plan.output_ordering()
}

fn micros_of(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

/// Which of `priced`, of the `listed` other orders, to join in instead of
/// `initial` (`None`: the routed order), and why. Among the plans that can
/// run, those that fit the members' free slots come first, then those
/// estimated to finish in the seconds `left` before the deadline; of these,
/// an order's fastest plan stands for it, and the fastest other order
/// replaces the routed one when no plan of the routed order is among them,
/// or when it is estimated at least [`HYSTERESIS`] faster than the routed
/// order's.
fn choose(
    initial: &OrderVariant,
    priced: &[OrderVariant],
    listed: usize,
    policy: &RoutingPolicy,
    left: Option<f64>,
    truncated: bool,
) -> (Option<usize>, String) {
    let seconds = |variant: &BuildVariant| {
        let topology = &variant.topology;
        policy.uncertainty.pick(
            topology.seconds,
            topology.low_seconds,
            topology.high_seconds,
        )
    };
    let all: Vec<(Option<usize>, &BuildVariant)> = initial
        .plans
        .iter()
        .map(|plan| (None, plan))
        .chain(
            priced
                .iter()
                .enumerate()
                .flat_map(|(index, order)| order.plans.iter().map(move |plan| (Some(index), plan))),
        )
        .collect();
    let mut eligible: Vec<(Option<usize>, &BuildVariant)> = all
        .iter()
        .copied()
        .filter(|(_, plan)| plan.topology.infeasible.is_none())
        .collect();
    if eligible
        .iter()
        .any(|(_, plan)| plan.topology.fits_free_slots)
    {
        eligible.retain(|(_, plan)| plan.topology.fits_free_slots);
    }
    if let Some(left) = left {
        if eligible.iter().any(|(_, plan)| seconds(plan) <= left) {
            eligible.retain(|(_, plan)| seconds(plan) <= left);
        }
    }
    let fastest_of = |order: Option<usize>| {
        eligible
            .iter()
            .filter(|(index, _)| *index == order)
            .map(|(_, plan)| seconds(plan))
            .min_by(f64::total_cmp)
    };
    let routed = fastest_of(None);
    let fastest = (0..priced.len())
        .filter_map(|index| fastest_of(Some(index)).map(|seconds| (index, seconds)))
        .min_by(|(_, a), (_, b)| a.total_cmp(b));
    let stopped = if truncated {
        "; planning stopped at its time limit"
    } else {
        ""
    };
    let routed_seconds = initial
        .plans
        .iter()
        .map(seconds)
        .min_by(f64::total_cmp)
        .unwrap_or(f64::INFINITY);
    let chosen = fastest
        .filter(|(_, faster)| routed.is_none_or(|routed| *faster <= (1.0 - HYSTERESIS) * routed));
    let Some((index, faster)) = chosen else {
        let why = if listed == 0 {
            format!(
                "no other order of its joins on keys is estimated to join and move fewer \
                 bytes{stopped}"
            )
        } else if priced.is_empty() && listed == 1 {
            format!("the other order listed did not plan with the same output{stopped}")
        } else if priced.is_empty() {
            format!(
                "none of the {listed} other orders listed planned with the same output{stopped}"
            )
        } else if let Some((index, faster)) = fastest {
            format!(
                "the fastest other order, {}, is estimated at {faster:.3} s, not a fifth below \
                 the {:.3} s as routed{stopped}",
                priced[index].describe(),
                routed.unwrap_or(routed_seconds)
            )
        } else {
            format!("no other order priced runs within the members' slots or the deadline{stopped}")
        };
        return (None, format!("{} as routed: {why}", initial.describe()));
    };
    let why = match routed {
        None => "no plan of the order as routed runs within the members' slots or the deadline"
            .to_string(),
        Some(routed) => format!("it is estimated at {faster:.3} s, and at {routed:.3} s as routed"),
    };
    (
        Some(index),
        format!(
            "{} instead of {}: {why}{stopped}",
            priced[index].describe(),
            initial.describe()
        ),
    )
}

/// An order's plans as priced, as text.
pub(super) fn describe_plans(order: &OrderVariant) -> String {
    order
        .plans
        .iter()
        .map(|plan| {
            let topology = &plan.topology;
            let mut line = format!(
                "{} {:.3} s, {} per member that cannot spill",
                super::build::describe(plan),
                topology.seconds,
                format_bytes(topology.required_bytes)
            );
            if let Some(why) = &topology.infeasible {
                line.push_str(&format!(" (infeasible: {why})"));
            } else if !topology.fits_free_slots {
                line.push_str(" (more than the free slots)");
            }
            line
        })
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cost::JoinBuild;
    use crate::service::build::JoinInfo;

    fn plan(seconds: f64, fits: bool, infeasible: Option<&str>) -> BuildVariant {
        BuildVariant {
            collect_max_bytes: 1024,
            joins: vec![JoinInfo {
                build_bytes: 10.0,
                build: JoinBuild::Broadcast,
            }],
            planning_micros: None,
            topology: Topology {
                tasks_per_stage: 2,
                task_slots: 2,
                seconds,
                low_seconds: seconds,
                high_seconds: seconds,
                required_bytes: 0.0,
                spill_bytes: 0.0,
                fits_free_slots: fits,
                infeasible: infeasible.map(str::to_string),
                stages: Vec::new(),
            },
        }
    }

    fn order(name: &str, plans: Vec<BuildVariant>) -> OrderVariant {
        OrderVariant {
            orders: vec![name.to_string()],
            proxy_bytes: 0.0,
            plans,
        }
    }

    #[test]
    fn another_order_must_save_a_fifth() {
        let policy = RoutingPolicy::default();
        let initial = order("a ⋈ b ⋈ c", vec![plan(10.0, true, None)]);
        let close = [order("c ⋈ b ⋈ a", vec![plan(8.5, true, None)])];
        let (chosen, reason) = choose(&initial, &close, 1, &policy, None, false);
        assert_eq!(chosen, None, "{reason}");
        assert!(reason.contains("not a fifth below"), "{reason}");
        let far = [
            order("b ⋈ a ⋈ c", vec![plan(9.0, true, None)]),
            order(
                "c ⋈ b ⋈ a",
                vec![plan(12.0, true, None), plan(7.5, true, None)],
            ),
        ];
        let (chosen, reason) = choose(&initial, &far, 2, &policy, None, false);
        assert_eq!(chosen, Some(1), "{reason}");
        assert!(
            reason.starts_with("c ⋈ b ⋈ a instead of a ⋈ b ⋈ c"),
            "{reason}"
        );
        // The routed order's faster plan stands for it.
        let initial = order(
            "a ⋈ b ⋈ c",
            vec![plan(10.0, true, None), plan(9.0, true, None)],
        );
        let (chosen, _) = choose(&initial, &far, 2, &policy, None, false);
        assert_eq!(chosen, None);
    }

    #[test]
    fn plans_that_fit_and_finish_in_time_come_first() {
        let policy = RoutingPolicy::default();
        let initial = order("a ⋈ b ⋈ c", vec![plan(10.0, false, None)]);
        let fits = [order("c ⋈ b ⋈ a", vec![plan(9.9, true, None)])];
        let (chosen, reason) = choose(&initial, &fits, 1, &policy, None, false);
        assert_eq!(chosen, Some(0), "{reason}");
        assert!(
            reason.contains("no plan of the order as routed"),
            "{reason}"
        );
        let infeasible = [order(
            "c ⋈ b ⋈ a",
            vec![plan(1.0, true, Some("is too big"))],
        )];
        let (chosen, _) = choose(&initial, &infeasible, 1, &policy, None, false);
        assert_eq!(chosen, None);
        let initial = order("a ⋈ b ⋈ c", vec![plan(10.0, true, None)]);
        let in_time = [order("c ⋈ b ⋈ a", vec![plan(9.5, true, None)])];
        let (chosen, _) = choose(&initial, &in_time, 1, &policy, Some(9.7), false);
        assert_eq!(chosen, Some(0));
        let (chosen, reason) = choose(&initial, &[], 0, &policy, None, true);
        assert_eq!(chosen, None);
        assert!(reason.ends_with("stopped at its time limit"), "{reason}");
        let (chosen, reason) = choose(&initial, &[], 2, &policy, None, false);
        assert_eq!(chosen, None);
        assert!(
            reason.contains("none of the 2 other orders listed"),
            "{reason}"
        );
    }

    #[test]
    fn a_chosen_order_that_does_not_plan_as_predicted_is_dropped() {
        let initial = order("a ⋈ b ⋈ c", vec![plan(10.0, true, None)]);
        let chosen = order("c ⋈ b ⋈ a", vec![plan(5.0, true, None)]);
        let mut finalization = JoinOrderFinalization {
            tasks_per_stage: 2,
            regions: Vec::new(),
            initial: initial.clone(),
            chosen: chosen.clone(),
            alternatives: Vec::new(),
            reason: "reordered".to_string(),
            listing_micros: 0,
            planning_micros: 0,
            pricing_micros: 0,
            truncated: false,
            revalidated: None,
        };
        assert!(finalization.reordered());
        assert_eq!(finalization.cap().map(|cap| cap.tasks_per_stage), Some(2));
        let mut held = finalization.clone();
        held.planned(true);
        assert_eq!(held.revalidated, Some(true));
        assert_eq!(held.chosen, chosen);
        finalization.planned(false);
        assert_eq!(finalization.revalidated, Some(false));
        assert_eq!(finalization.chosen, initial);
        assert_eq!(finalization.alternatives, [chosen]);
        assert!(finalization.cap().is_none());
    }
}
