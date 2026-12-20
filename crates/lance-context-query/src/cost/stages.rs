//! The stages a distributed plan runs in, predicted from the routed plan.
//!
//! Routing costs a query before DataFusion Distributed (DFD) distributes it,
//! so the memory a distributed candidate holds depends on a stage graph that
//! does not exist yet. [`StagePlan::of`] predicts it from the routed
//! single-node plan by applying DFD's planner rules in the same order, with
//! the same Lance task sizing:
//!
//! 0. **EXPLAIN ANALYZE**: DFD distributes the plan an `AnalyzeExec` root
//!    analyzes on its own; the analysis runs in that plan's head.
//! 1. **Normalization** (DFD `normalize_collect_joins`). A `CollectLeft` hash
//!    join whose build side would be emitted (left, full, left semi, anti or
//!    mark), that is not null-aware and that does not have one partition on
//!    both sides, becomes a partitioned join: both inputs are hash
//!    partitioned on the join keys, and a coalesce without a fetch above the
//!    build side is dropped. With broadcasts on, a nested-loop join of such a
//!    type that is not FULL swaps its inputs the same way.
//! 2. **Root**: a root with several output partitions once its joins are
//!    normalized is coalesced.
//! 3. **Broadcasts** (DFD `insert_broadcast`), when enabled: the build side
//!    of a `CollectLeft` hash join or nested-loop join that emits only probe
//!    rows (inner, right, right semi, anti or mark), and of every cross
//!    join, is broadcast below a coalesce (the build side's own coalesce,
//!    with its fetch, when it has one).
//! 4. **Task counts** (DFD `inject_network_boundaries`), bottom-up: a Lance
//!    scan asks for [`desired_task_count`] tasks, any other leaf for at most
//!    one; a union runs as many tasks as its inputs together; a join that
//!    collects its build side in every task without a broadcast (and a FULL
//!    nested-loop join, and a null-aware one) runs in at most one task; any
//!    other node takes the largest count of its inputs unless one of them is
//!    limited to at most one. Every count is capped at the stage task limit
//!    (`max_tasks_per_stage`, or one per ready member when 0).
//! 5. **Boundaries**: a stage ends above every hash repartition (a shuffle)
//!    and broadcast, whose consumers then ask for as many tasks as the stage
//!    has, and above every node with inputs whose parent coalesces or merges
//!    partitions, whose consumer then runs in one task.
//! 6. **One-task edges** (DFD `prepare_network_boundaries`): a boundary
//!    between a one-task stage and a one-task consumer is removed, and the
//!    two stages run as one. Below a union, the consumer is the input's
//!    share of the union's tasks: DFD runs each input of a union in tasks
//!    of its own, splitting the stage's tasks among them in proportion to
//!    the counts they ask for; an input left without a task runs as one
//!    task inside a task of another input.
//!
//! The last stage is the head, which runs on the query's owner. A plan whose
//! every boundary was removed is not distributed.

use std::sync::Arc;

use datafusion::common::JoinType;
use datafusion::physical_plan::analyze::AnalyzeExec;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::joins::{
    CrossJoinExec, HashJoinExec, NestedLoopJoinExec, PartitionMode,
};
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties, Partitioning};

use crate::distributed::{desired_task_count, LanceDistributedConfig};
use crate::source::LanceScanExec;

/// How DFD would size a Lance scan: a copy of [`LanceDistributedConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct ScanSizing {
    pub bytes_per_task: usize,
    pub rows_per_task: usize,
    pub cpu_rows_per_task: usize,
    pub unknown_size_tasks: usize,
}

impl ScanSizing {
    pub fn of(config: &LanceDistributedConfig) -> Self {
        Self {
            bytes_per_task: config.bytes_per_task,
            rows_per_task: config.rows_per_task,
            cpu_rows_per_task: config.cpu_rows_per_task,
            unknown_size_tasks: config.unknown_size_tasks,
        }
    }

    pub fn config(&self) -> LanceDistributedConfig {
        LanceDistributedConfig {
            bytes_per_task: self.bytes_per_task,
            rows_per_task: self.rows_per_task,
            cpu_rows_per_task: self.cpu_rows_per_task,
            unknown_size_tasks: self.unknown_size_tasks,
        }
    }
}

impl Default for ScanSizing {
    fn default() -> Self {
        Self::of(&LanceDistributedConfig::default())
    }
}

/// The distribution settings that the shape and the memory of a
/// distributed plan depend on.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct StageShape {
    /// Tasks one stage may use; 0 means one per ready member.
    pub max_tasks_per_stage: usize,
    /// Whether the build sides of joins that collect them are broadcast.
    pub broadcast_joins: bool,
    /// How Lance scans are split into tasks.
    pub scan: ScanSizing,
    /// Bytes each streaming exchange connection buffers at most
    /// (`SQL_EXCHANGE_BUFFER_BYTES`); a query's connections buffer at most a
    /// sixteenth of its memory limit.
    pub connection_buffer_bytes: u64,
    /// Staged tasks one query runs at once; 0 means one per ready member.
    pub staged_slots: usize,
    /// Memory one staged task attempt reserves to upload its outputs.
    pub attempt_buffer_bytes: u64,
    /// Rows per batch, which staged readers decode one frame of at a time.
    pub batch_rows: usize,
    /// Bytes each Lance scan stream reads ahead, held in the node's native
    /// memory pool; `None` when unknown.
    pub stream_buffer_bytes: Option<u64>,
}

impl Default for StageShape {
    fn default() -> Self {
        Self {
            max_tasks_per_stage: 0,
            broadcast_joins: true,
            scan: ScanSizing::default(),
            connection_buffer_bytes: 64 * 1024 * 1024,
            staged_slots: 0,
            attempt_buffer_bytes: crate::scales::ShuffleConfig::default().attempt_buffer_bytes(),
            batch_rows: 8192,
            stream_buffer_bytes: None,
        }
    }
}

impl StageShape {
    /// The most tasks one stage runs with `members` ready members.
    pub fn task_limit(&self, members: usize) -> usize {
        match self.max_tasks_per_stage {
            0 => members.max(1),
            limit => limit,
        }
    }
}

/// How a stage's output reaches its consumer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Boundary {
    /// Hash partitioned among the consumer's tasks.
    Shuffle,
    /// Sent whole to every consumer task.
    Broadcast,
    /// Gathered into the consumer's single task.
    Coalesce,
}

impl Boundary {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Shuffle => "shuffle",
            Self::Broadcast => "broadcast",
            Self::Coalesce => "coalesce",
        }
    }
}

/// One stage of a predicted distributed plan.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Stage {
    /// Its position in [`StagePlan::stages`]: inputs come first.
    pub id: usize,
    /// How its output leaves it; `None` for the head stage.
    pub boundary: Option<Boundary>,
    /// Tasks it runs; the head runs one, on the owner.
    pub tasks: usize,
    /// The stages it reads.
    pub inputs: Vec<usize>,
}

/// Where one node of the routed plan runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct NodeStage {
    /// The stage the node runs in.
    pub stage: usize,
    /// The boundary between the node and its parent, when there is one.
    pub above: Option<Boundary>,
    /// A `CollectLeft` hash join that runs partitioned: its build side is
    /// divided among its tasks rather than held whole by each.
    pub partitioned_join: bool,
    /// A nested-loop join whose inputs are swapped: its right input is the
    /// one it holds.
    pub swapped: bool,
    /// The tasks the node runs in: its stage's, or below a union, its
    /// input's share of the union's tasks.
    pub tasks: usize,
    /// For an input of a union, the union's tasks it runs in alone; 0 when
    /// it runs as one task inside a task of another input.
    pub share: Option<usize>,
}

/// The predicted stages of a distributed plan, and where each node of the
/// routed plan runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagePlan {
    /// Inputs before the stages that read them; the head stage is last.
    pub stages: Vec<Stage>,
    /// One per node of the routed plan, in post-order (children in order,
    /// then the node), the order of the cost walk.
    pub(crate) nodes: Vec<NodeStage>,
}

impl StagePlan {
    /// The stages `plan` would run in with `members` ready members.
    pub fn of(plan: &Arc<dyn ExecutionPlan>, shape: &StageShape, members: usize) -> Self {
        let scan = shape.scan.config();
        Self::with_leaf_tasks(plan, shape, members, &|node| {
            node.downcast_ref::<LanceScanExec>()
                .map(|scan_exec| desired_task_count(scan_exec, &scan))
        })
    }

    /// Like [`StagePlan::of`], with `leaf_tasks` giving the tasks a leaf
    /// asks for (`None`: at most one).
    pub(crate) fn with_leaf_tasks(
        plan: &Arc<dyn ExecutionPlan>,
        shape: &StageShape,
        members: usize,
        leaf_tasks: &dyn Fn(&dyn ExecutionPlan) -> Option<usize>,
    ) -> Self {
        if let Some(analyze) = plan.downcast_ref::<AnalyzeExec>() {
            // DFD distributes the analyzed plan on its own; the analysis
            // runs in its head.
            let mut analyzed = Self::with_leaf_tasks(analyze.input(), shape, members, leaf_tasks);
            let head = analyzed.head();
            analyzed.nodes.push(NodeStage {
                stage: head,
                tasks: 1,
                ..Default::default()
            });
            return analyzed;
        }
        let mut builder = Builder {
            shape,
            leaf_tasks,
            nodes: Vec::new(),
            stripped: Vec::new(),
        };
        let mut root = builder.build(plan);
        if root.partitions > 1 {
            root = Vnode::added(Kind::Coalesce { fetch: false }, vec![root]);
        }
        let limit = shape.task_limit(members);
        annotate(&mut root, None, limit);
        // The head runs one task; removing one-task edges never changes a
        // count, so the order they are removed in does not matter.
        join_one_task_edges(&mut root, 1);
        let mut stages = Vec::new();
        let head = number(&mut root, &mut stages);
        stages.push(Stage {
            id: stages.len(),
            boundary: None,
            tasks: 1,
            inputs: head,
        });
        let head = stages.len() - 1;
        let mut nodes = builder.nodes;
        place(&root, head, &mut nodes);
        // A coalesce a join no longer needs ran where the join runs.
        for (coalesce, join) in builder.stripped {
            nodes[coalesce].stage = nodes[join].stage;
            nodes[coalesce].tasks = nodes[join].tasks;
        }
        Self { stages, nodes }
    }

    /// Whether the plan exchanges data between stages at all.
    pub fn distributed(&self) -> bool {
        self.stages.len() > 1
    }

    /// The head stage, which runs on the owner.
    pub fn head(&self) -> usize {
        self.stages.len() - 1
    }

    /// Where the routed plan's `index`th node (post-order) runs.
    pub(crate) fn node(&self, index: usize) -> Option<&NodeStage> {
        self.nodes.get(index)
    }

    /// Whether stage `ancestor` reads, directly or not, stage `stage`.
    pub fn reads(&self, ancestor: usize, stage: usize) -> bool {
        self.stages[ancestor]
            .inputs
            .iter()
            .any(|&input| input == stage || self.reads(input, stage))
    }
}

/// DFD's task-count annotation: a count a stage asks for, or a limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Count {
    Desired(usize),
    Maximum(usize),
}

impl Count {
    fn get(self) -> usize {
        match self {
            Self::Desired(count) | Self::Maximum(count) => count,
        }
    }

    fn limit(self, limit: usize) -> Self {
        match self {
            Self::Desired(count) => Self::Desired(count.min(limit)),
            Self::Maximum(count) => Self::Maximum(count.min(limit)),
        }
    }

    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Desired(a), Self::Desired(b)) => Self::Desired(a.max(b)),
            (Self::Desired(_), Self::Maximum(b)) => Self::Maximum(b),
            (Self::Maximum(a), Self::Desired(_)) => Self::Maximum(a),
            (Self::Maximum(a), Self::Maximum(b)) => Self::Maximum(a.min(b)),
        }
    }
}

/// What a node of the distributed plan does, as far as stages go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A leaf asking for this many tasks, or at most one when `None`.
    Leaf(Option<usize>),
    /// A hash repartition: a shuffle above it.
    Shuffle,
    /// A broadcast the distributed planner adds: a broadcast above it.
    Broadcast,
    /// Coalesces its input's partitions (with a fetch or not).
    Coalesce {
        fetch: bool,
    },
    /// Merges its input's sorted partitions.
    Merge,
    /// A union, whose inputs run in tasks of their own.
    Union,
    /// A join that can run in one task only.
    OneTask,
    Other,
}

/// A node of the distributed plan as the planner would make it.
#[derive(Debug)]
struct Vnode {
    /// The routed plan node it stands for (post-order), or `None` for one
    /// the distributed planner adds.
    origin: Option<usize>,
    kind: Kind,
    children: Vec<Vnode>,
    /// Its count as its parent sees it.
    count: Count,
    /// When a stage ends above it: how, and the stage's tasks.
    cut: Option<(Boundary, usize)>,
    /// Its stage, once numbered.
    stage: usize,
    /// Its output partitions once joins are normalized.
    partitions: usize,
    /// The tasks it runs in, once one-task edges are removed.
    tasks: usize,
    /// For an input of a union, its share of the union's tasks.
    share: Option<usize>,
}

impl Vnode {
    fn added(kind: Kind, children: Vec<Vnode>) -> Self {
        let partitions = match kind {
            Kind::Coalesce { .. } | Kind::Merge => 1,
            _ => children.first().map_or(1, |child| child.partitions),
        };
        Self {
            origin: None,
            kind,
            children,
            count: Count::Desired(1),
            cut: None,
            stage: 0,
            partitions,
            tasks: 0,
            share: None,
        }
    }
}

struct Builder<'a> {
    shape: &'a StageShape,
    leaf_tasks: &'a dyn Fn(&dyn ExecutionPlan) -> Option<usize>,
    nodes: Vec<NodeStage>,
    /// Coalesces dropped below joins, with the join.
    stripped: Vec<(usize, usize)>,
}

impl Builder<'_> {
    /// The distributed form of `node`, applying normalization and
    /// broadcasts; the routed nodes it drops keep their post-order index.
    fn build(&mut self, node: &Arc<dyn ExecutionPlan>) -> Vnode {
        let mut children: Vec<Vnode> = node
            .children()
            .into_iter()
            .map(|child| self.build(child))
            .collect();
        let index = self.nodes.len();
        self.nodes.push(NodeStage::default());
        let routed = node.output_partitioning().partition_count();
        // Output partitions follow the input whose partitions the node's
        // match (the last, the probe side of a join), now normalized.
        let mut partitions = node
            .children()
            .iter()
            .zip(&children)
            .rev()
            .find(|(input, _)| input.output_partitioning().partition_count() == routed)
            .map_or(routed, |(_, child)| child.partitions);
        let broadcasts = self.shape.broadcast_joins;
        let mut kind = if children.is_empty() {
            Kind::Leaf((self.leaf_tasks)(node.as_ref()))
        } else {
            Kind::Other
        };
        if children.is_empty() {
            partitions = routed;
        }
        if let Some(repartition) = node.downcast_ref::<RepartitionExec>() {
            partitions = routed;
            if let Partitioning::Hash(..) = repartition.partitioning() {
                kind = Kind::Shuffle;
            }
        } else if node.downcast_ref::<CoalescePartitionsExec>().is_some() {
            partitions = 1;
            kind = Kind::Coalesce {
                fetch: node.fetch().is_some(),
            };
        } else if node.downcast_ref::<SortPreservingMergeExec>().is_some() {
            partitions = 1;
            kind = Kind::Merge;
        } else if node.downcast_ref::<UnionExec>().is_some() {
            partitions = children.iter().map(|child| child.partitions).sum();
            kind = Kind::Union;
        } else if let Some(join) = node.downcast_ref::<HashJoinExec>() {
            let collects = join.mode == PartitionMode::CollectLeft;
            let safe = broadcast_safe(join.join_type());
            let single = one_partition_each(node);
            if collects && !safe && !join.null_aware && !single && children.len() == 2 {
                // Partitioned on the join keys, in as many partitions as
                // the session's target: more than one, as its probe side
                // had.
                self.nodes[index].partitioned_join = true;
                partitions = routed;
                let probe = children.pop().expect("two inputs");
                let build = self.strip_coalesce(children.pop().expect("two inputs"), index);
                children = vec![
                    Vnode::added(Kind::Shuffle, vec![build]),
                    Vnode::added(Kind::Shuffle, vec![probe]),
                ];
            } else if collects {
                if broadcasts && safe {
                    broadcast_build_side(&mut children);
                }
                if !broadcasts || join.null_aware || !safe {
                    kind = Kind::OneTask;
                }
            }
        } else if let Some(join) = node.downcast_ref::<NestedLoopJoinExec>() {
            let full = *join.join_type() == JoinType::Full;
            let mut safe = broadcast_safe(join.join_type());
            if broadcasts && !safe && !full && !one_partition_each(node) && children.len() == 2 {
                // Swapped so that the side it emits is the probe side.
                self.nodes[index].swapped = true;
                let right = children.pop().expect("two inputs");
                let left = self.strip_coalesce(children.pop().expect("two inputs"), index);
                // It emits as many partitions as its new probe side has.
                partitions = left.partitions;
                children = vec![right, left];
                safe = true;
            }
            if broadcasts && safe {
                broadcast_build_side(&mut children);
            }
            if !broadcasts || full || !safe {
                kind = Kind::OneTask;
            }
        } else if node.downcast_ref::<CrossJoinExec>().is_some() {
            if broadcasts {
                broadcast_build_side(&mut children);
            } else {
                kind = Kind::OneTask;
            }
        }
        Vnode {
            origin: Some(index),
            kind,
            children,
            count: Count::Desired(1),
            cut: None,
            stage: 0,
            partitions,
            tasks: 0,
            share: None,
        }
    }

    /// A coalesce without a fetch only collected the build side of the join
    /// at `join`; the rewritten join does not need it.
    fn strip_coalesce(&mut self, node: Vnode, join: usize) -> Vnode {
        match node.kind {
            Kind::Coalesce { fetch: false } if node.children.len() == 1 => {
                let mut node = node;
                if let Some(index) = node.origin {
                    self.stripped.push((index, join));
                }
                node.children.pop().expect("one input")
            }
            _ => node,
        }
    }
}

/// How a distributed plan holds a hash join's build side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JoinBuild {
    /// Whole in every task of the join's stage, broadcast to them.
    Broadcast,
    /// Divided by key among the join's tasks: a partitioned join, or a
    /// collected one DFD partitions because it emits build rows.
    Partitioned,
    /// Whole in the one task the join runs in.
    OneTask,
}

/// How a distributed plan holds the build side of `node`, a hash join, with
/// broadcasts on or off, as [`StagePlan`] predicts it (step 1 and 3 of the
/// module documentation); `None` for any other node.
pub fn hash_join_build(node: &Arc<dyn ExecutionPlan>, broadcasts: bool) -> Option<JoinBuild> {
    let join = node.downcast_ref::<HashJoinExec>()?;
    if join.mode != PartitionMode::CollectLeft {
        return Some(JoinBuild::Partitioned);
    }
    let safe = broadcast_safe(join.join_type());
    Some(if !safe && !join.null_aware && !one_partition_each(node) {
        JoinBuild::Partitioned
    } else if broadcasts && safe {
        JoinBuild::Broadcast
    } else {
        JoinBuild::OneTask
    })
}

/// Join types whose build side DFD can broadcast: they emit probe rows only.
pub(crate) fn broadcast_safe(join_type: &JoinType) -> bool {
    matches!(
        join_type,
        JoinType::Inner
            | JoinType::Right
            | JoinType::RightSemi
            | JoinType::RightAnti
            | JoinType::RightMark
    )
}

fn one_partition_each(join: &Arc<dyn ExecutionPlan>) -> bool {
    join.children()
        .iter()
        .all(|child| child.output_partitioning().partition_count() == 1)
}

/// Broadcast the first (build) input below a coalesce: its own, when it is
/// one, else an added one.
fn broadcast_build_side(children: &mut [Vnode]) {
    let Some(build) = children.first_mut() else {
        return;
    };
    let placeholder = Vnode::added(Kind::Other, Vec::new());
    let taken = std::mem::replace(build, placeholder);
    *build = match taken.kind {
        Kind::Coalesce { .. } if taken.children.len() == 1 => {
            let mut coalesce = taken;
            let input = coalesce.children.pop().expect("one input");
            coalesce.children = vec![Vnode::added(Kind::Broadcast, vec![input])];
            coalesce
        }
        _ => Vnode::added(
            Kind::Coalesce { fetch: false },
            vec![Vnode::added(Kind::Broadcast, vec![taken])],
        ),
    };
}

/// DFD's task counts and boundaries, bottom-up.
fn annotate(node: &mut Vnode, parent: Option<Kind>, limit: usize) {
    if node.children.is_empty() {
        node.count = match node.kind {
            Kind::Leaf(Some(tasks)) => Count::Desired(tasks).limit(limit),
            _ => Count::Maximum(1),
        };
        return;
    }
    let kind = node.kind;
    for child in &mut node.children {
        annotate(child, Some(kind), limit);
    }
    let count = match kind {
        Kind::Union => Count::Desired(node.children.iter().map(|c| c.count.get()).sum()),
        Kind::OneTask => Count::Maximum(1),
        _ => node
            .children
            .iter()
            .fold(Count::Desired(1), |count, child| count.merge(child.count)),
    }
    .limit(limit);
    let tasks = count.get();
    node.count = match kind {
        Kind::Shuffle => {
            node.cut = Some((Boundary::Shuffle, tasks));
            Count::Desired(tasks)
        }
        Kind::Broadcast => {
            node.cut = Some((Boundary::Broadcast, tasks));
            Count::Desired(tasks)
        }
        _ if matches!(parent, Some(Kind::Coalesce { .. } | Kind::Merge)) => {
            node.cut = Some((Boundary::Coalesce, tasks));
            Count::Maximum(1)
        }
        _ => count,
    };
}

/// Remove the boundaries between one-task stages and one-task consumers;
/// `consumer` is the tasks `node` runs in: those of its stage, or of its
/// share of a union's tasks.
fn join_one_task_edges(node: &mut Vnode, consumer: usize) {
    let mut tasks = consumer;
    if let Some((_, producer)) = node.cut {
        if consumer == 1 && producer == 1 {
            node.cut = None;
        } else {
            tasks = producer;
        }
    }
    node.tasks = tasks;
    if node.kind == Kind::Union {
        let shares = union_shares(&node.children, tasks);
        for (child, share) in node.children.iter_mut().zip(shares) {
            child.share = Some(share);
            // An input without a task of its own runs as one task.
            join_one_task_edges(child, share.max(1));
        }
    } else {
        for child in &mut node.children {
            join_one_task_edges(child, tasks);
        }
    }
}

/// The tasks each input of a union runs in alone when the union runs in
/// `tasks` tasks: DFD runs every input in tasks of its own (its children
/// isolator union), splitting the tasks in proportion to the counts the
/// inputs ask for. Shares are rounded down and capped at an input's
/// maximum, and the tasks left go one at a time to the largest remainders
/// (the first input on a tie) of inputs below their cap. An input left
/// without a task (a share of 0) runs as one task inside a task of another
/// input: the `i`th of them in the `i`th task, cycling over the tasks the
/// other inputs run in, in input order.
fn union_shares(inputs: &[Vnode], tasks: usize) -> Vec<usize> {
    let weights: Vec<f64> = inputs
        .iter()
        .map(|input| input.count.get() as f64)
        .collect();
    let caps: Vec<Option<usize>> = inputs
        .iter()
        .map(|input| match input.count {
            Count::Maximum(cap) => Some(cap),
            Count::Desired(_) => None,
        })
        .collect();
    let total: f64 = weights.iter().sum();
    let exact: Vec<f64> = if total > 0.0 {
        weights.iter().map(|w| tasks as f64 * w / total).collect()
    } else {
        vec![tasks as f64 / inputs.len().max(1) as f64; inputs.len()]
    };
    let mut shares: Vec<usize> = exact
        .iter()
        .zip(&caps)
        .map(|(share, cap)| {
            let share = share.floor() as usize;
            cap.map_or(share, |cap| share.min(cap))
        })
        .collect();
    let mut left = tasks.saturating_sub(shares.iter().sum());
    let mut order: Vec<usize> = (0..inputs.len()).collect();
    order.sort_by(|&a, &b| {
        let (ra, rb) = (exact[a] - exact[a].floor(), exact[b] - exact[b].floor());
        rb.partial_cmp(&ra)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    while left > 0 {
        let before = left;
        for &input in &order {
            if left == 0 {
                break;
            }
            if caps[input].is_some_and(|cap| shares[input] >= cap) {
                continue;
            }
            shares[input] += 1;
            left -= 1;
        }
        if left == before {
            // Every input is at its cap; the other tasks run nothing.
            break;
        }
    }
    shares
}

/// Number the stages below `node`'s stage, inputs first; returns the
/// stages `node`'s stage reads.
fn number(node: &mut Vnode, stages: &mut Vec<Stage>) -> Vec<usize> {
    let mut inputs = Vec::new();
    for child in &mut node.children {
        let below = number(child, stages);
        match child.cut {
            Some((boundary, tasks)) => {
                let id = stages.len();
                stages.push(Stage {
                    id,
                    boundary: Some(boundary),
                    tasks,
                    inputs: below,
                });
                child.stage = id;
                inputs.push(id);
            }
            None => inputs.extend(below),
        }
    }
    inputs
}

/// Record each routed node's stage and the boundary above it; `stage` is
/// the stage of `node`'s parent.
fn place(node: &Vnode, stage: usize, nodes: &mut [NodeStage]) {
    let own = if node.cut.is_some() {
        node.stage
    } else {
        stage
    };
    for child in &node.children {
        place(child, own, nodes);
    }
    if let Some(index) = node.origin {
        nodes[index].stage = own;
        nodes[index].above = node.cut.map(|(boundary, _)| boundary);
        nodes[index].tasks = node.tasks;
        nodes[index].share = node.share;
    } else if let Some((boundary, _)) = node.cut {
        // An added repartition or broadcast: the boundary is above the
        // routed node below it.
        for child in &node.children {
            if let Some(index) = child.origin {
                nodes[index].above = Some(boundary);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::common::NullEquality;
    use datafusion::physical_expr::expressions::Column;
    use datafusion::physical_expr::{LexOrdering, PhysicalSortExpr};
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::physical_plan::sorts::sort::SortExec;

    /// A leaf with `partitions` partitions whose one column is named after
    /// the tasks it asks for (`t4`: four), or `x` for at most one.
    fn leaf(name: &str, partitions: usize) -> Arc<dyn ExecutionPlan> {
        let schema = Schema::new(vec![Field::new(name, DataType::Int64, true)]);
        Arc::new(EmptyExec::new(Arc::new(schema)).with_partitions(partitions))
    }

    fn leaf_tasks(node: &dyn ExecutionPlan) -> Option<usize> {
        node.schema()
            .field(0)
            .name()
            .strip_prefix('t')?
            .parse()
            .ok()
    }

    fn column(plan: &Arc<dyn ExecutionPlan>) -> Arc<dyn datafusion::physical_expr::PhysicalExpr> {
        Arc::new(Column::new(plan.schema().field(0).name(), 0))
    }

    fn shuffle(input: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        let key = column(&input);
        Arc::new(RepartitionExec::try_new(input, Partitioning::Hash(vec![key], 8)).unwrap())
    }

    fn coalesce(input: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        Arc::new(CoalescePartitionsExec::new(input))
    }

    fn hash_join(
        build: Arc<dyn ExecutionPlan>,
        probe: Arc<dyn ExecutionPlan>,
        join_type: JoinType,
        mode: PartitionMode,
    ) -> Arc<dyn ExecutionPlan> {
        let on = vec![(column(&build), column(&probe))];
        Arc::new(
            HashJoinExec::try_new(
                build,
                probe,
                on,
                None,
                &join_type,
                None,
                mode,
                NullEquality::NullEqualsNothing,
                false,
            )
            .unwrap(),
        )
    }

    fn plan(plan: &Arc<dyn ExecutionPlan>, shape: &StageShape, members: usize) -> StagePlan {
        StagePlan::with_leaf_tasks(plan, shape, members, &leaf_tasks)
    }

    fn stage(id: usize, boundary: Option<Boundary>, tasks: usize, inputs: &[usize]) -> Stage {
        Stage {
            id,
            boundary,
            tasks,
            inputs: inputs.to_vec(),
        }
    }

    /// (stage, boundary above) of every routed node, in post-order.
    fn placed(stages: &StagePlan) -> Vec<(usize, Option<Boundary>)> {
        stages.nodes.iter().map(|n| (n.stage, n.above)).collect()
    }

    #[test]
    fn shuffles_end_stages_that_ask_for_their_scans_tasks() {
        // Two scans asking for 4 and 2 tasks, shuffled into a partitioned
        // join, on 3 members: the first is capped at 3.
        let join = hash_join(
            shuffle(leaf("t4", 8)),
            shuffle(leaf("t2", 8)),
            JoinType::Inner,
            PartitionMode::Partitioned,
        );
        let stages = plan(&coalesce(Arc::clone(&join)), &StageShape::default(), 3);
        assert!(stages.distributed());
        assert_eq!(
            stages.stages,
            vec![
                stage(0, Some(Boundary::Shuffle), 3, &[]),
                stage(1, Some(Boundary::Shuffle), 2, &[]),
                stage(2, Some(Boundary::Coalesce), 3, &[0, 1]),
                stage(3, None, 1, &[2]),
            ]
        );
        use Boundary::*;
        assert_eq!(
            placed(&stages),
            vec![
                (0, None),
                (0, Some(Shuffle)),
                (1, None),
                (1, Some(Shuffle)),
                (2, Some(Coalesce)),
                (3, None),
            ]
        );
        assert!(stages.reads(3, 0) && stages.reads(2, 1) && !stages.reads(0, 1));

        // A stage limit caps every stage; with a limit of one the stages
        // join the head and nothing is distributed.
        let limited = StageShape {
            max_tasks_per_stage: 2,
            ..Default::default()
        };
        let tasks: Vec<usize> = plan(&coalesce(Arc::clone(&join)), &limited, 3)
            .stages
            .iter()
            .map(|s| s.tasks)
            .collect();
        assert_eq!(tasks, vec![2, 2, 2, 1]);
        let one = StageShape {
            max_tasks_per_stage: 1,
            ..Default::default()
        };
        let single = plan(&coalesce(join), &one, 3);
        assert!(!single.distributed());
        assert!(single
            .nodes
            .iter()
            .all(|n| n.stage == 0 && n.above.is_none()));
    }

    #[test]
    fn collected_build_sides_are_broadcast_or_run_in_one_task() {
        // An inner CollectLeft join: its build side is broadcast and the
        // join runs as many tasks as its probe side asks for.
        let join = hash_join(
            coalesce(leaf("t1", 2)),
            leaf("t4", 8),
            JoinType::Inner,
            PartitionMode::CollectLeft,
        );
        let root = coalesce(Arc::clone(&join));
        let stages = plan(&root, &StageShape::default(), 4);
        assert_eq!(
            stages.stages,
            vec![
                stage(0, Some(Boundary::Broadcast), 1, &[]),
                stage(1, Some(Boundary::Coalesce), 4, &[0]),
                stage(2, None, 1, &[1]),
            ]
        );
        use Boundary::*;
        assert_eq!(
            placed(&stages),
            vec![
                (0, Some(Broadcast)),
                (1, None),
                (1, None),
                (1, Some(Coalesce)),
                (2, None),
            ]
        );

        // Without broadcasts the join runs in one task, with its inputs, on
        // the owner: nothing is distributed.
        let off = StageShape {
            broadcast_joins: false,
            ..Default::default()
        };
        assert!(!plan(&root, &off, 4).distributed());

        // A LEFT CollectLeft join would emit its build side: it runs
        // partitioned, both inputs shuffled, without its build coalesce.
        let left = hash_join(
            coalesce(leaf("t2", 4)),
            leaf("t3", 4),
            JoinType::Left,
            PartitionMode::CollectLeft,
        );
        let stages = plan(&coalesce(left), &StageShape::default(), 4);
        assert_eq!(
            stages.stages,
            vec![
                stage(0, Some(Boundary::Shuffle), 2, &[]),
                stage(1, Some(Boundary::Shuffle), 3, &[]),
                stage(2, Some(Boundary::Coalesce), 3, &[0, 1]),
                stage(3, None, 1, &[2]),
            ]
        );
        assert_eq!(
            placed(&stages),
            vec![
                (0, Some(Shuffle)),
                (2, None),
                (1, Some(Shuffle)),
                (2, Some(Coalesce)),
                (3, None),
            ]
        );
        assert!(stages.nodes[3].partitioned_join);
    }

    #[test]
    fn nested_loop_joins_swap_to_broadcast_the_side_they_do_not_emit() {
        let join: Arc<dyn ExecutionPlan> = Arc::new(
            NestedLoopJoinExec::try_new(
                coalesce(leaf("t2", 4)),
                leaf("t4", 8),
                None,
                &JoinType::Left,
                None,
            )
            .unwrap(),
        );
        let stages = plan(&coalesce(Arc::clone(&join)), &StageShape::default(), 4);
        assert_eq!(
            stages.stages,
            vec![
                stage(0, Some(Boundary::Broadcast), 4, &[]),
                stage(1, Some(Boundary::Coalesce), 4, &[0]),
                stage(2, None, 1, &[1]),
            ]
        );
        use Boundary::*;
        // The left scan is probed where the join runs; the right one is
        // broadcast.
        assert_eq!(
            placed(&stages),
            vec![
                (1, None),
                (1, None),
                (0, Some(Broadcast)),
                (1, Some(Coalesce)),
                (2, None),
            ]
        );
        assert!(stages.nodes[3].swapped);

        // A FULL join, or any without broadcasts, runs in one task.
        let full: Arc<dyn ExecutionPlan> = Arc::new(
            NestedLoopJoinExec::try_new(
                coalesce(leaf("t2", 4)),
                leaf("t4", 8),
                None,
                &JoinType::Full,
                None,
            )
            .unwrap(),
        );
        assert!(!plan(&coalesce(full), &StageShape::default(), 4).distributed());
        let off = StageShape {
            broadcast_joins: false,
            ..Default::default()
        };
        assert!(!plan(&coalesce(join), &off, 4).distributed());
    }

    #[test]
    fn unions_merges_and_the_root_end_stages() {
        // A union runs its inputs' tasks together; the root's partitions
        // are coalesced on the owner.
        let union: Arc<dyn ExecutionPlan> =
            UnionExec::try_new(vec![shuffle(leaf("t2", 4)), shuffle(leaf("t3", 4))]).unwrap();
        let stages = plan(&union, &StageShape::default(), 8);
        assert_eq!(
            stages.stages,
            vec![
                stage(0, Some(Boundary::Shuffle), 2, &[]),
                stage(1, Some(Boundary::Shuffle), 3, &[]),
                stage(2, Some(Boundary::Coalesce), 5, &[0, 1]),
                stage(3, None, 1, &[2]),
            ]
        );

        // A sorted merge gathers the sort's tasks on the owner.
        let input = leaf("t4", 8);
        let ordering =
            LexOrdering::new(vec![PhysicalSortExpr::new_default(column(&input))]).unwrap();
        let sort: Arc<dyn ExecutionPlan> =
            Arc::new(SortExec::new(ordering.clone(), input).with_preserve_partitioning(true));
        let merge: Arc<dyn ExecutionPlan> = Arc::new(SortPreservingMergeExec::new(ordering, sort));
        let stages = plan(&merge, &StageShape::default(), 4);
        assert_eq!(
            stages.stages,
            vec![
                stage(0, Some(Boundary::Coalesce), 4, &[]),
                stage(1, None, 1, &[0]),
            ]
        );

        // A leaf alone is not distributed, however many partitions it has.
        assert!(!plan(&leaf("t4", 8), &StageShape::default(), 4).distributed());
    }

    #[test]
    fn union_inputs_run_in_their_share_of_the_union_tasks() {
        use Boundary::*;
        // Inputs asking for 3 tasks and 1 split the union's 4 tasks so: the
        // shuffle between the one-task input and its one task is removed.
        let union: Arc<dyn ExecutionPlan> =
            UnionExec::try_new(vec![shuffle(leaf("t3", 4)), shuffle(leaf("x", 4))]).unwrap();
        assert_eq!(
            plan(&union, &StageShape::default(), 8).stages,
            vec![
                stage(0, Some(Shuffle), 3, &[]),
                stage(1, Some(Coalesce), 4, &[0]),
                stage(2, None, 1, &[1]),
            ]
        );

        // On two members the union runs 2 tasks for inputs asking for 2 and
        // 1: shares of 4/3 and 2/3 round down to 1 and 0, and the larger
        // remainder takes the task left, so each input runs in one task.
        // The two-task input keeps its shuffle.
        let union: Arc<dyn ExecutionPlan> =
            UnionExec::try_new(vec![shuffle(leaf("t2", 4)), shuffle(leaf("x", 4))]).unwrap();
        assert_eq!(
            plan(&union, &StageShape::default(), 2).stages,
            vec![
                stage(0, Some(Shuffle), 2, &[]),
                stage(1, Some(Coalesce), 2, &[0]),
                stage(2, None, 1, &[1]),
            ]
        );

        // An input left without a task runs as one task with another input.
        let union: Arc<dyn ExecutionPlan> = UnionExec::try_new(vec![
            shuffle(leaf("t2", 4)),
            shuffle(leaf("x", 4)),
            shuffle(leaf("x", 4)),
        ])
        .unwrap();
        let stages = plan(&union, &StageShape::default(), 2);
        assert_eq!(
            stages.stages,
            vec![
                stage(0, Some(Shuffle), 2, &[]),
                stage(1, Some(Coalesce), 2, &[0]),
                stage(2, None, 1, &[1]),
            ]
        );
        // Each input's share of the union's 2 tasks, and the tasks its
        // nodes run in: the first input's shuffle runs in a stage of 2
        // tasks read by its one task; the third input has no task of its
        // own and runs as one task.
        let shares: Vec<(Option<usize>, usize)> = stages
            .nodes
            .iter()
            .map(|node| (node.share, node.tasks))
            .collect();
        assert_eq!(
            shares,
            vec![
                (None, 2),
                (Some(1), 2),
                (None, 1),
                (Some(1), 1),
                (None, 1),
                (Some(0), 1),
                (None, 2),
            ]
        );

        // Shares follow DFD's split: proportional, capped, largest
        // remainders first; an input may get none.
        let input = |count| Vnode {
            count,
            ..Vnode::added(Kind::Other, Vec::new())
        };
        let shares = |counts: &[Count], tasks| {
            let inputs: Vec<Vnode> = counts.iter().map(|&count| input(count)).collect();
            union_shares(&inputs, tasks)
        };
        use Count::{Desired, Maximum};
        assert_eq!(
            shares(&[Desired(10), Desired(1), Desired(1)], 3),
            vec![3, 0, 0]
        );
        assert_eq!(shares(&[Maximum(1), Desired(1)], 3), vec![1, 2]);
        assert_eq!(shares(&[Maximum(1), Maximum(1)], 3), vec![1, 1]);
        assert_eq!(shares(&[Desired(1), Desired(1)], 3), vec![2, 1]);
        assert_eq!(shares(&[Desired(2), Desired(3)], 5), vec![2, 3]);
    }

    #[test]
    fn a_root_is_coalesced_by_its_partitions_once_joins_are_normalized() {
        use Boundary::*;
        // A LEFT nested-loop join of a one-partition input that is not a
        // coalesce (a limit, say) and asks for 4 tasks: swapped, it emits
        // that input's one partition, so DFD adds no root coalesce and the
        // join runs in the head, though the routed join has 8 partitions.
        let join: Arc<dyn ExecutionPlan> = Arc::new(
            NestedLoopJoinExec::try_new(leaf("t4", 1), leaf("t4", 8), None, &JoinType::Left, None)
                .unwrap(),
        );
        assert_eq!(join.output_partitioning().partition_count(), 8);
        let stages = plan(&join, &StageShape::default(), 4);
        assert_eq!(
            stages.stages,
            vec![stage(0, Some(Broadcast), 4, &[]), stage(1, None, 1, &[0])]
        );
        assert_eq!(
            placed(&stages),
            vec![(1, None), (0, Some(Broadcast)), (1, None)]
        );

        // Stripping a coalesce instead swaps in its input's partitions:
        // the join runs in a stage of its own below a root coalesce.
        let join: Arc<dyn ExecutionPlan> = Arc::new(
            NestedLoopJoinExec::try_new(
                coalesce(leaf("t4", 4)),
                leaf("t2", 8),
                None,
                &JoinType::Left,
                None,
            )
            .unwrap(),
        );
        let stages = plan(&join, &StageShape::default(), 4);
        assert_eq!(
            stages.stages,
            vec![
                stage(0, Some(Broadcast), 2, &[]),
                stage(1, Some(Coalesce), 4, &[0]),
                stage(2, None, 1, &[1]),
            ]
        );
    }

    #[test]
    fn an_analyzed_plan_runs_its_input_s_stages_and_the_analysis_in_the_head() {
        let input = shuffle(leaf("t4", 8));
        let analyze: Arc<dyn ExecutionPlan> = Arc::new(AnalyzeExec::new(
            false,
            false,
            vec![],
            None,
            Arc::clone(&input),
            input.schema(),
        ));
        let analyzed = plan(&analyze, &StageShape::default(), 4);
        let alone = plan(&input, &StageShape::default(), 4);
        assert!(analyzed.distributed());
        assert_eq!(analyzed.stages, alone.stages);
        assert_eq!(analyzed.nodes[..2], alone.nodes[..]);
        assert_eq!(analyzed.nodes.len(), 3);
        assert_eq!(analyzed.nodes[2].stage, analyzed.head());
        assert_eq!(analyzed.nodes[2].above, None);
    }
}
