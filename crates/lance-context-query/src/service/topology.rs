//! The topology a streaming query runs with: the most tasks each of its
//! stages runs, chosen once routing has selected streaming, for the task
//! slots and memory of the pool members that are ready.
//!
//! Routing prices streaming as DataFusion Distributed plans it by default:
//! each stage runs up to one task per ready member. When the members' free
//! task slots cannot hold that pipeline, it waits for the slots of busy
//! members (or fails when even all of their slots cannot hold it), and when
//! a member cannot hold its share of every stage, streaming cannot run the
//! query. Fewer tasks per stage take fewer slots and hold fewer exchange
//! buffers on each member, and a stage whose inputs ask for fewer tasks than
//! there are members gains nothing from more.
//!
//! So once streaming is selected, a bounded set of stage task caps is priced
//! with the same cost model: the routed one, the most tasks per stage whose
//! pipeline the free slots hold, the most whose pipeline all of the members'
//! slots hold, half the members and two, at most
//! [`RoutingPolicy::topology_candidates`] in all. Among the caps the query
//! can run with, those whose tasks fit the free slots come first, then those
//! estimated to finish before the deadline, and of these the query plans
//! with the one estimated fastest at the end of the range routing uses (the
//! routed one on a tie). On an idle pool with room for the routed topology,
//! that is the routed one, as more tasks per stage are never estimated
//! slower, unless the members share CPUs ([`crate::cost::cpus`]): then more
//! tasks can run on no more CPUs and exchange more, and fewer can win.
//! The routed plan, its estimates, the single-node estimate and the mode do
//! not change: only how many tasks run each stage, which leaves the plan's
//! operators, their ordering and partitioning, and its results as they are.
//! The plan DataFusion Distributed makes with the chosen cap must have the
//! stages predicted for it; otherwise the query is planned again as routed.
//!
//! The members' slots are a snapshot of their last probe answers (only their
//! reservation replies grant slots), so a busy pool can change between the
//! choice and the run, and slots freed since a member's last answer count as
//! busy until its next one.

use std::time::{Duration, Instant};

use url::Url;

use super::routing::{candidate, Backend, Capacity, RoutingDecision, RoutingPolicy, StageInfo};
use crate::cost::{Execution, PlanCost, StagePlan};
use crate::engine::PreparedQuery;

/// One stage task cap a streaming query could run with, as priced.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Topology {
    /// The most tasks one stage runs.
    pub tasks_per_stage: usize,
    /// Task slots the pipeline reserves: one for each task of every stage
    /// below the head, which runs on the owner.
    pub task_slots: usize,
    /// Expected seconds, and their plausible range.
    pub seconds: f64,
    pub low_seconds: f64,
    pub high_seconds: f64,
    /// Bytes per member that cannot spill, and bytes per member that spill,
    /// at the end of the range routing uses.
    pub required_bytes: f64,
    pub spill_bytes: f64,
    /// Whether the ready members' free task slots hold every task.
    pub fits_free_slots: bool,
    /// Why the query cannot run with it here; absent when it can.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub infeasible: Option<String>,
    /// The stages predicted for it, as the distributed plan numbers them.
    pub stages: Vec<StageInfo>,
}

/// How a streaming query's topology was chosen.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Finalization {
    /// Ready members when it was chosen, and their task slots, in all and
    /// free.
    pub members: usize,
    pub task_slots: usize,
    pub free_slots: usize,
    /// The topology routing priced: up to one task per ready member in
    /// each stage.
    pub initial: Topology,
    /// The topology the query plans with.
    pub chosen: Topology,
    /// The other topologies priced.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<Topology>,
    pub reason: String,
    /// Microseconds the topologies took to price.
    pub pricing_micros: u64,
    /// Whether the plan made with a chosen topology other than the initial
    /// one had the stages predicted for it. When it did not, the query was
    /// planned again with the initial one, which is then the chosen one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revalidated: Option<bool>,
}

/// A stage task cap a query plans with, and the stages predicted for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageCap {
    pub tasks_per_stage: usize,
    pub stages: Vec<StageInfo>,
}

impl Finalization {
    /// The cap the query plans with, when it is not the routed one.
    pub fn cap(&self) -> Option<StageCap> {
        (self.chosen.tasks_per_stage != self.initial.tasks_per_stage).then(|| StageCap {
            tasks_per_stage: self.chosen.tasks_per_stage,
            stages: self.chosen.stages.clone(),
        })
    }

    /// Record the cap the query's plan was made with (`None`: as routed).
    pub fn planned(&mut self, planned: Option<usize>) {
        let Some(cap) = self.cap() else {
            return;
        };
        let held = planned == Some(cap.tasks_per_stage);
        self.revalidated = Some(held);
        if !held {
            self.reason.push_str(&format!(
                "; the plan made with {} tasks per stage did not have the stages predicted for \
                 it, so the query was planned with up to {} as routed",
                cap.tasks_per_stage, self.initial.tasks_per_stage
            ));
            let chosen = std::mem::replace(&mut self.chosen, self.initial.clone());
            self.alternatives.insert(0, chosen);
        }
    }
}

/// Choose the topology `prepared`, which `decision` routed, streams with on
/// `members`: each ready member's URL and task slots, in all and free.
/// `capacity` is what routing priced with; `remaining` is the time left
/// before the deadline. `None` when there is nothing to choose: another
/// mode, a statement without an estimate, a configured stage task cap
/// (`SQL_STAGE_MAX_TASKS`), fewer than three ready members or a single
/// candidate allowed.
pub fn finalize(
    decision: &RoutingDecision,
    prepared: &PreparedQuery,
    capacity: &Capacity,
    members: &[(Url, usize, usize)],
    policy: &RoutingPolicy,
    remaining: Option<Duration>,
) -> Option<Finalization> {
    // EXPLAIN shows the topology the statement it explains would run with.
    let prepared = prepared.explained().unwrap_or(prepared);
    let estimated = decision
        .estimate
        .as_ref()
        .is_some_and(|estimate| estimate.single_node_seconds.is_some());
    let ready = members.len();
    // With two members, two tasks per stage is already the fewest that
    // still distribute.
    if decision.mode != Backend::Streaming
        || !estimated
        || policy.topology_candidates < 2
        || capacity.stages.max_tasks_per_stage != 0
        || ready < 3
    {
        return None;
    }
    let started = Instant::now();
    let task_slots = members
        .iter()
        .fold(0usize, |n, (_, total, _)| n.saturating_add(*total));
    let free_slots = members
        .iter()
        .fold(0usize, |n, (_, _, free)| n.saturating_add(*free));
    let plan = prepared.physical_plan();
    let caps = caps(
        ready,
        free_slots,
        task_slots,
        policy.topology_candidates,
        |tasks| slots(&StagePlan::of(plan, &capacity.stages, tasks)),
    );
    let cost = PlanCost::of(plan);
    let price = |tasks| price(&cost, tasks, capacity, policy, task_slots, free_slots);
    let initial = price(ready);
    let mut priced: Vec<Topology> = caps.into_iter().map(price).collect();
    let left = remaining.map(|left| left.as_secs_f64());
    let (chosen, reason) = choose(&initial, &priced, policy, free_slots, left);
    let chosen = match chosen {
        Some(index) => priced.remove(index),
        None => initial.clone(),
    };
    Some(Finalization {
        members: ready,
        task_slots,
        free_slots,
        initial,
        chosen,
        alternatives: priced,
        reason,
        pricing_micros: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
        revalidated: None,
    })
}

/// Task slots a pipeline of `stages` reserves.
fn slots(stages: &StagePlan) -> usize {
    stages
        .stages
        .iter()
        .take(stages.head())
        .map(|stage| stage.tasks)
        .sum()
}

/// The stage task caps to price besides the routed one (`ready`, one per
/// ready member), at most `candidates - 1`, from the most tasks: the most
/// whose pipeline, needing `slots(tasks)`, the `free` slots hold when the
/// routed one's does not; the most whose pipeline the members' `total`
/// slots hold when the routed one's does not, which is the fastest that
/// can run when none fits the free slots; half the members; and two. All
/// are at least two, which still distributes, and fewer than `ready`.
fn caps(
    ready: usize,
    free: usize,
    total: usize,
    candidates: usize,
    slots: impl Fn(usize) -> usize,
) -> Vec<usize> {
    let routed = slots(ready);
    let most = |room: usize| (2..ready).rev().find(|tasks| slots(*tasks) <= room);
    let fits = [
        (routed > free).then(|| most(free)).flatten(),
        (routed > total).then(|| most(total)).flatten(),
    ];
    let mut caps = Vec::new();
    for cap in fits.into_iter().flatten().chain([ready.div_ceil(2), 2]) {
        if (2..ready).contains(&cap) && !caps.contains(&cap) {
            caps.push(cap);
        }
    }
    caps.truncate(candidates.saturating_sub(1));
    caps
}

/// The topology of up to `tasks` tasks per stage, priced as routing prices
/// streaming on `tasks` members: each member holds up to one task of every
/// stage, as on the members with free slots when the others are busy.
pub(super) fn price(
    cost: &PlanCost,
    tasks: usize,
    capacity: &Capacity,
    policy: &RoutingPolicy,
    task_slots: usize,
    free_slots: usize,
) -> Topology {
    let pool = capacity.memory_pool_bytes.map(|bytes| bytes as f64);
    let query = capacity.query_memory_bytes.map(|bytes| bytes as f64);
    let mode = cost.mode_on(
        &policy.reference,
        Execution::Streaming { workers: tasks },
        &capacity.stages,
        pool,
        query,
        capacity.cpus,
    );
    let priced = candidate(Backend::Streaming, tasks, &mode, capacity, policy);
    let stages: Vec<StageInfo> = mode
        .stages
        .as_ref()
        .map(|held| {
            held.stages
                .iter()
                .map(|stage| StageInfo {
                    stage: stage.stage,
                    tasks: stage.tasks,
                    boundary: Some(stage.boundary),
                })
                .collect()
        })
        .unwrap_or_default();
    let slots: usize = stages.iter().map(|stage| stage.tasks).sum();
    let infeasible = priced.infeasible.or_else(|| {
        (slots > task_slots).then(|| {
            format!("needs {slots} task slots, more than the {task_slots} of the ready members")
        })
    });
    Topology {
        tasks_per_stage: tasks,
        task_slots: slots,
        seconds: mode.seconds,
        low_seconds: mode.low_seconds,
        high_seconds: mode.high_seconds,
        required_bytes: priced.required_bytes,
        spill_bytes: priced.spill_bytes,
        fits_free_slots: slots <= free_slots,
        infeasible,
        stages,
    }
}

/// Which of `priced` to plan with instead of `initial` (`None`: the
/// initial one), and why. Among the topologies that can run, those that fit
/// the `free` slots come first, then those estimated to finish in the
/// seconds `left` before the deadline; of these, the fastest, then the
/// initial one, then the most tasks per stage.
fn choose(
    initial: &Topology,
    priced: &[Topology],
    policy: &RoutingPolicy,
    free: usize,
    left: Option<f64>,
) -> (Option<usize>, String) {
    let routed = |topology: &Topology| {
        policy.uncertainty.pick(
            topology.seconds,
            topology.low_seconds,
            topology.high_seconds,
        )
    };
    // The initial topology is `None`, the others their index.
    let all: Vec<(Option<usize>, &Topology)> = std::iter::once((None, initial))
        .chain(priced.iter().enumerate().map(|(i, t)| (Some(i), t)))
        .collect();
    let mut eligible: Vec<(Option<usize>, &Topology)> = all
        .iter()
        .copied()
        .filter(|(_, topology)| topology.infeasible.is_none())
        .collect();
    if eligible
        .iter()
        .any(|(_, topology)| topology.fits_free_slots)
    {
        eligible.retain(|(_, topology)| topology.fits_free_slots);
    }
    if let Some(left) = left {
        if eligible
            .iter()
            .any(|(_, topology)| routed(topology) <= left)
        {
            eligible.retain(|(_, topology)| routed(topology) <= left);
        }
    }
    let chosen = eligible
        .iter()
        .copied()
        .min_by(|(a_index, a), (b_index, b)| {
            routed(a)
                .total_cmp(&routed(b))
                .then_with(|| b_index.is_none().cmp(&a_index.is_none()))
                .then_with(|| b.tasks_per_stage.cmp(&a.tasks_per_stage))
        });
    let ready = initial.tasks_per_stage;
    let Some((Some(index), chosen)) = chosen else {
        let why = if let Some(why) = &initial.infeasible {
            format!(
                "with up to {ready} tasks per stage (one per ready member) the query {why}, and \
                 no fewer tasks per stage priced can run it"
            )
        } else if !initial.fits_free_slots {
            format!(
                "up to {ready} tasks per stage (one per ready member), as routed: its {} tasks \
                 need more than the {free} free task slots, and no fewer tasks per stage priced \
                 fit them",
                initial.task_slots
            )
        } else {
            format!(
                "up to {ready} tasks per stage (one per ready member), as routed: its {} tasks \
                 fit the {free} free task slots",
                initial.task_slots
            )
        };
        return (None, why);
    };
    let tasks = chosen.tasks_per_stage;
    let why = if let Some(why) = &initial.infeasible {
        format!("with up to {ready} tasks per stage (one per ready member) the query {why}")
    } else if !initial.fits_free_slots && chosen.fits_free_slots {
        format!(
            "the {free} free task slots of the ready members hold its {} tasks, not the {} it \
             runs with up to {ready}",
            chosen.task_slots, initial.task_slots
        )
    } else if left.is_some_and(|left| routed(initial) > left && routed(chosen) <= left) {
        format!(
            "it is estimated at {:.3} s, within the {:.3} s left before the deadline, and at \
             {:.3} s with up to {ready}",
            routed(chosen),
            left.unwrap_or_default(),
            routed(initial)
        )
    } else {
        format!(
            "it is estimated at {:.3} s, and at {:.3} s with up to {ready}",
            routed(chosen),
            routed(initial)
        )
    };
    (
        Some(index),
        format!("up to {tasks} tasks per stage instead of {ready}: {why}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn topology(tasks: usize, slots: usize, seconds: f64, fits: bool) -> Topology {
        Topology {
            tasks_per_stage: tasks,
            task_slots: slots,
            seconds,
            low_seconds: seconds / 2.0,
            high_seconds: seconds * 2.0,
            required_bytes: 0.0,
            spill_bytes: 0.0,
            fits_free_slots: fits,
            infeasible: None,
            stages: Vec::new(),
        }
    }

    #[test]
    fn caps_are_bounded_distributed_and_fewer_than_the_members() {
        // Three stages of up to `tasks` tasks each.
        let three = |tasks: usize| 3 * tasks;
        // Idle: half and two.
        assert_eq!(caps(8, 64, 64, 4, three), vec![4, 2]);
        // Busy: 10 free slots hold three stages of three tasks.
        assert_eq!(caps(8, 10, 64, 4, three), vec![3, 4, 2]);
        assert_eq!(caps(8, 10, 64, 2, three), vec![3]);
        assert_eq!(caps(8, 10, 64, 1, three), Vec::<usize>::new());
        // Nothing fits the free slots: the halves.
        assert_eq!(caps(8, 5, 64, 4, three), vec![4, 2]);
        // The members' 20 slots cannot hold the routed pipeline: first the
        // most that fit the free slots, then the most that fit them all.
        assert_eq!(caps(8, 10, 20, 4, three), vec![3, 6, 4]);
        assert_eq!(caps(8, 5, 20, 3, three), vec![6, 4]);
        // Four members of 6 slots, all busy, and two stages: three tasks per
        // stage fit the slots when they free.
        assert_eq!(caps(4, 0, 6, 3, |tasks: usize| 2 * tasks), vec![3, 2]);
        // Never fewer than two, never the routed one again.
        assert_eq!(caps(3, 0, 64, 4, three), vec![2]);
        assert_eq!(caps(3, 0, 4, 4, three), vec![2]);
        assert_eq!(caps(4, 6, 64, 4, three), vec![2]);
        assert_eq!(caps(2, 0, 0, 4, three), Vec::<usize>::new());
        // Stages that ask for at most two tasks fit anywhere they fit with two.
        assert_eq!(
            caps(8, 6, 64, 4, |tasks: usize| 3 * tasks.min(2)),
            vec![4, 2]
        );
    }

    #[test]
    fn the_fastest_topology_that_fits_the_free_slots_wins() {
        let policy = RoutingPolicy::default();
        let initial = topology(4, 12, 10.0, true);
        // Fewer tasks per stage, slower: the routed one stays.
        let slower = [topology(2, 6, 18.0, true)];
        let (chosen, reason) = choose(&initial, &slower, &policy, 12, None);
        assert_eq!(chosen, None, "{reason}");
        assert_eq!(
            reason,
            "up to 4 tasks per stage (one per ready member), as routed: its 12 tasks fit the 12 \
             free task slots"
        );
        // As fast with fewer slots: the routed one, which has room.
        let as_fast = [topology(2, 6, 10.0, true)];
        assert_eq!(choose(&initial, &as_fast, &policy, 12, None).0, None);
        // Faster (which the model never estimates for fewer tasks per
        // stage, but a deadline may need): the faster one.
        let faster = [topology(3, 9, 9.0, true)];
        let (chosen, reason) = choose(&initial, &faster, &policy, 12, None);
        assert_eq!(chosen, Some(0), "{reason}");
        assert!(
            reason.ends_with("it is estimated at 9.000 s, and at 10.000 s with up to 4"),
            "{reason}"
        );
        // Busy: the routed pipeline needs more than the free slots, and a
        // slower one that fits them wins.
        let busy = topology(4, 12, 10.0, false);
        let (chosen, reason) = choose(&busy, &slower, &policy, 6, None);
        assert_eq!(chosen, Some(0), "{reason}");
        assert!(
            reason.contains("the 6 free task slots of the ready members hold its 6 tasks"),
            "{reason}"
        );
        // Nothing fits the free slots: the fastest that can run.
        let tight = [topology(2, 6, 18.0, false)];
        let (chosen, reason) = choose(&busy, &tight, &policy, 4, None);
        assert_eq!(chosen, None, "{reason}");
        assert!(
            reason.contains("no fewer tasks per stage priced fit"),
            "{reason}"
        );
    }

    #[test]
    fn infeasible_topologies_and_the_deadline_decide_first() {
        let policy = RoutingPolicy::default();
        let mut infeasible = topology(4, 12, 10.0, true);
        infeasible.infeasible =
            Some("needs 12 task slots, more than the 8 of the ready members".into());
        let fewer = [topology(2, 6, 18.0, true)];
        let (chosen, reason) = choose(&infeasible, &fewer, &policy, 8, None);
        assert_eq!(chosen, Some(0), "{reason}");
        assert!(
            reason.starts_with(
                "up to 2 tasks per stage instead of 4: with up to 4 tasks per stage (one per \
                 ready member) the query needs 12 task slots"
            ),
            "{reason}"
        );
        // Nothing can run: as routed, with the reason.
        let mut none = fewer.clone();
        none[0].infeasible = Some("is estimated to need 9 GiB per member".into());
        let (chosen, reason) = choose(&infeasible, &none, &policy, 8, None);
        assert_eq!(chosen, None);
        assert!(
            reason.contains("no fewer tasks per stage priced can run it"),
            "{reason}"
        );

        // The routed one misses the deadline at the policy's end of its
        // range; one that makes it wins, though it takes more slots.
        let high = RoutingPolicy {
            uncertainty: crate::service::routing::UncertaintyPolicy::High,
            ..RoutingPolicy::default()
        };
        let initial = topology(4, 12, 10.0, true);
        let quicker = [topology(3, 9, 6.0, true), topology(2, 6, 8.0, true)];
        // High ends: 20, 12 and 16 s; 13 s left.
        let (chosen, reason) = choose(&initial, &quicker, &high, 12, Some(13.0));
        assert_eq!(chosen, Some(0), "{reason}");
        assert!(reason.contains("within the 13.000 s left"), "{reason}");
        // With time for all three, the fastest.
        assert_eq!(choose(&initial, &quicker, &high, 12, Some(60.0)).0, Some(0));
    }

    #[test]
    fn a_failed_revalidation_plans_as_routed() {
        let policy = RoutingPolicy::default();
        let initial = topology(4, 12, 10.0, false);
        let mut finalization = Finalization {
            members: 4,
            task_slots: 16,
            free_slots: 6,
            initial: initial.clone(),
            chosen: topology(2, 6, 18.0, true),
            alternatives: Vec::new(),
            reason: choose(&initial, &[topology(2, 6, 18.0, true)], &policy, 6, None).1,
            pricing_micros: 1,
            revalidated: None,
        };
        let cap = finalization.cap().unwrap();
        assert_eq!(cap.tasks_per_stage, 2);
        let mut held = finalization.clone();
        held.planned(Some(2));
        assert_eq!(held.revalidated, Some(true));
        assert_eq!(held.chosen.tasks_per_stage, 2);
        finalization.planned(None);
        assert_eq!(finalization.revalidated, Some(false));
        assert_eq!(finalization.chosen, initial);
        assert_eq!(finalization.alternatives[0].tasks_per_stage, 2);
        assert!(finalization.cap().is_none());
        assert!(
            finalization
                .reason
                .ends_with("so the query was planned with up to 4 as routed"),
            "{}",
            finalization.reason
        );
    }
}
