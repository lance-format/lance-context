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
//! busy until its next one. A query that waits for node admission
//! ([`super::admission`]) is checked again once admitted (`rechoose`): the
//! topologies priced are chosen among again for the members' free slots then
//! and the time left, and when another one wins, the query is planned again
//! with it, once. The prices do not depend on the free slots, so they stay;
//! when the ready members or their slots in all changed, they no longer
//! hold, and the query keeps its plan. The plan made again must have the
//! stages predicted for it; otherwise the query runs the plan it was
//! submitted with. EXPLAIN, a raced query and one that runs other hash join
//! builds ([`super::build`]) keep their plan.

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
    /// The check once node admission admitted the query, when it waited.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub admitted: Option<AdmittedTopology>,
}

/// How a streaming query's topology was checked once node admission
/// admitted it, after waiting: the members' slots then, and the stage task
/// cap it runs with.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct AdmittedTopology {
    /// Milliseconds the query waited for node admission.
    pub waited_ms: u64,
    /// Ready members once it was admitted, and their task slots, in all and
    /// free.
    pub members: usize,
    pub task_slots: usize,
    pub free_slots: usize,
    /// The most tasks one stage runs.
    pub tasks_per_stage: usize,
    pub reason: String,
    /// When another topology won: whether the plan made with it had the
    /// stages predicted for it. When it did not, or planning failed, the
    /// query runs the plan it was submitted with.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replanned: Option<bool>,
    /// Microseconds the check took, planning included.
    pub micros: u64,
}

/// What [`rechoose`] decided: the members' slots it saw, and the topology
/// to plan the query again with, when not the one it was planned with.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Rechoice {
    pub members: usize,
    pub task_slots: usize,
    pub free_slots: usize,
    pub replan: Option<Topology>,
    pub reason: String,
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
        admitted: None,
    })
}

/// Choose again among the topologies `finalization` priced, for the ready
/// `members`' task slots (URL, in all, free) once the query was admitted
/// and the time `remaining` before its deadline, as [`finalize`] chose. The
/// query keeps the topology it was planned with when that one wins again,
/// and when the ready members or their slots in all are not those the
/// topologies were priced for. A topology whose plan did not have the
/// stages predicted for it is not chosen again.
pub(super) fn rechoose(
    finalization: &Finalization,
    members: &[(Url, usize, usize)],
    policy: &RoutingPolicy,
    remaining: Option<Duration>,
) -> Rechoice {
    let ready = members.len();
    let task_slots = members
        .iter()
        .fold(0usize, |n, (_, total, _)| n.saturating_add(*total));
    let free_slots = members
        .iter()
        .fold(0usize, |n, (_, _, free)| n.saturating_add(*free));
    let planned = finalization.chosen.tasks_per_stage;
    let keep = |reason: String| Rechoice {
        members: ready,
        task_slots,
        free_slots,
        replan: None,
        reason,
    };
    if ready != finalization.members || task_slots != finalization.task_slots {
        return keep(format!(
            "up to {planned} tasks per stage, as planned: its topologies were priced for {} \
             ready members with {} task slots, not {ready} with {task_slots}",
            finalization.members, finalization.task_slots
        ));
    }
    // A failed revalidation put the topology chosen first among the
    // alternatives.
    let failed = (finalization.revalidated == Some(false))
        .then(|| finalization.alternatives.first())
        .flatten()
        .map(|topology| topology.tasks_per_stage);
    let refit = |topology: &Topology| Topology {
        fits_free_slots: topology.task_slots <= free_slots,
        ..topology.clone()
    };
    let initial = refit(&finalization.initial);
    let others: Vec<Topology> = std::iter::once(&finalization.chosen)
        .chain(&finalization.alternatives)
        .filter(|topology| {
            topology.tasks_per_stage != initial.tasks_per_stage
                && Some(topology.tasks_per_stage) != failed
        })
        .map(refit)
        .collect();
    let left = remaining.map(|left| left.as_secs_f64());
    let (index, why) = choose(&initial, &others, policy, free_slots, left);
    let now = index.map_or(&initial, |index| &others[index]);
    let seen = format!("{free_slots} of the {task_slots} task slots free once admitted");
    if now.tasks_per_stage == planned {
        return keep(format!("as planned, with {seen}: {why}"));
    }
    Rechoice {
        members: ready,
        task_slots,
        free_slots,
        replan: Some(now.clone()),
        reason: format!("with {seen}: {why}; it was planned with up to {planned}"),
    }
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
            admitted: None,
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

    /// Four members of four slots each, and the topologies priced for them.
    fn finalization(
        initial: Topology,
        chosen: Topology,
        alternatives: Vec<Topology>,
        free_slots: usize,
    ) -> Finalization {
        Finalization {
            members: 4,
            task_slots: 16,
            free_slots,
            initial,
            chosen,
            alternatives,
            reason: String::new(),
            pricing_micros: 1,
            revalidated: None,
            admitted: None,
        }
    }

    fn members(free: &[usize]) -> Vec<(Url, usize, usize)> {
        free.iter()
            .enumerate()
            .map(|(i, free)| (Url::parse(&format!("http://m{i}:1")).unwrap(), 4, *free))
            .collect()
    }

    #[test]
    fn an_admitted_query_runs_with_the_topology_the_free_slots_then_choose() {
        let policy = RoutingPolicy::default();
        let two = topology(2, 6, 18.0, true);
        let three = topology(3, 9, 12.0, false);
        // Planned busy: the routed pipeline's 12 tasks did not fit the 6
        // free slots, two tasks per stage did.
        let mut busy = finalization(topology(4, 12, 10.0, false), two.clone(), vec![three], 6);
        busy.revalidated = Some(true);
        // Every slot free once admitted: as routed, planned again.
        let rechoice = rechoose(&busy, &members(&[4, 4, 4, 4]), &policy, None);
        assert_eq!(
            (rechoice.members, rechoice.task_slots, rechoice.free_slots),
            (4, 16, 16)
        );
        let replan = rechoice.replan.as_ref().expect("planned again");
        assert_eq!(replan.tasks_per_stage, 4);
        assert!(replan.fits_free_slots);
        assert_eq!(
            rechoice.reason,
            "with 16 of the 16 task slots free once admitted: up to 4 tasks per stage (one per \
             ready member), as routed: its 12 tasks fit the 16 free task slots; it was planned \
             with up to 2"
        );
        // Nine free: three tasks per stage, the fastest that fits them.
        let rechoice = rechoose(&busy, &members(&[3, 3, 3, 0]), &policy, None);
        assert_eq!(rechoice.replan.map(|t| t.tasks_per_stage), Some(3));
        // As busy as when it was planned: its plan stays.
        let rechoice = rechoose(&busy, &members(&[2, 2, 2, 0]), &policy, None);
        assert_eq!(rechoice.replan, None);
        assert!(
            rechoice.reason.starts_with(
                "as planned, with 6 of the 16 task slots free once admitted: up to 2 tasks per \
                 stage instead of 4"
            ),
            "{}",
            rechoice.reason
        );

        // Planned as routed on an idle pool; busy once admitted: the
        // fastest topology that fits the free slots instead of waiting.
        let routed = topology(4, 12, 10.0, true);
        let idle = finalization(
            routed.clone(),
            routed,
            vec![topology(3, 9, 12.0, true), two],
            16,
        );
        let rechoice = rechoose(&idle, &members(&[2, 2, 2, 0]), &policy, None);
        assert_eq!(rechoice.replan.map(|t| t.tasks_per_stage), Some(2));
        let rechoice = rechoose(&idle, &members(&[4, 4, 1, 0]), &policy, None);
        assert_eq!(rechoice.replan.map(|t| t.tasks_per_stage), Some(3));
        assert_eq!(
            rechoose(&idle, &members(&[4, 4, 4, 0]), &policy, None).replan,
            None
        );
        // The time left decides as when routing chose: the routed one's high
        // end misses it.
        let high = RoutingPolicy {
            uncertainty: crate::service::routing::UncertaintyPolicy::High,
            ..RoutingPolicy::default()
        };
        let quicker = finalization(
            topology(4, 12, 10.0, true),
            topology(4, 12, 10.0, true),
            vec![topology(3, 9, 6.0, true)],
            16,
        );
        let left = Some(Duration::from_secs(13));
        let rechoice = rechoose(&quicker, &members(&[4, 4, 4, 4]), &high, left);
        assert_eq!(rechoice.replan.map(|t| t.tasks_per_stage), Some(3));
    }

    #[test]
    fn other_members_and_unpredicted_plans_keep_the_plan() {
        let policy = RoutingPolicy::default();
        let two = topology(2, 6, 18.0, true);
        let busy = finalization(
            topology(4, 12, 10.0, false),
            two,
            vec![topology(3, 9, 12.0, false)],
            6,
        );
        // A fifth member, or a member with more slots: the prices were for
        // other members.
        let five = members(&[4, 4, 4, 4, 4]);
        let rechoice = rechoose(&busy, &five, &policy, None);
        assert_eq!(rechoice.replan, None);
        assert_eq!(
            rechoice.reason,
            "up to 2 tasks per stage, as planned: its topologies were priced for 4 ready members \
             with 16 task slots, not 5 with 20"
        );
        let mut larger = members(&[4, 4, 4, 4]);
        larger[0].1 = 8;
        assert_eq!(rechoose(&busy, &larger, &policy, None).replan, None);
        // Two tasks per stage did not plan the stages predicted for it: the
        // query was planned as routed, and two is not chosen again, though
        // only it fits the free slots.
        let mut unpredicted = busy.clone();
        unpredicted.planned(None);
        assert_eq!(unpredicted.chosen.tasks_per_stage, 4);
        let rechoice = rechoose(&unpredicted, &members(&[2, 2, 2, 0]), &policy, None);
        assert_eq!(rechoice.replan, None, "{}", rechoice.reason);
        // With nine free, three tasks per stage fit them.
        let rechoice = rechoose(&unpredicted, &members(&[3, 3, 3, 0]), &policy, None);
        assert_eq!(rechoice.replan.map(|t| t.tasks_per_stage), Some(3));
    }
}
