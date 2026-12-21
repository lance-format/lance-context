//! Execution time and memory of a physical plan on a reference node.
//!
//! Routing compares a query's estimated execution time on one documented
//! reference node with thresholds, and checks that the mode it picks can
//! hold the query's state. [`PlanCost::mode`] walks a physical plan
//! bottom-up with the cardinality estimates of [`super::estimate`] and
//! charges every node for what it does:
//!
//! - **Scans**: their stored (encoded) bytes at the node's scan throughput,
//!   which covers reading, decoding and pushed-down filters.
//! - **Compute**: rows through each operator, in units of one hash-join
//!   probe row, at the node's operator throughput: filters and computed
//!   projections, hash builds, probes and join output, nested-loop pairs,
//!   grouped and ungrouped aggregation, sorts (`n log n`), top-k, windows,
//!   and hash repartitioning. [`OperatorWeights`] holds the units per row.
//!   An operator runs on as many cores as it has partitions, up to the
//!   node's cores.
//! - **Serial** work runs on one core: operators with one partition, a join
//!   collecting its build side into one hash table, and merging sorted
//!   partitions.
//! - **Spill**: state that can spill (aggregations, sorts) beyond the
//!   memory pool is written and read back once.
//! - **Output**: the result, encoded and sent to the client.
//!
//! The parts are added, not overlapped, so the estimate leans long for
//! plans whose scans and compute overlap; calibration fits the throughputs
//! and weights to measured executions. Memory is the peak of the state
//! live at once: a hash join holds its build side while its probe side
//! runs, and an aggregation or sort holds its state while its input runs.
//! Build sides cannot spill, and hold about twice their size while they
//! are concatenated, so they are *required* memory; aggregation and sort
//! state spills.
//!
//! One node's memory is also estimated as its memory pool reserves it
//! ([`ModeCost::reserved_memory`]), which decides whether one node fits:
//! - Runtime filters remove rows at the scans that the operators above
//!   would discard. The estimate counts the rows a hash join's filter is
//!   sure to remove at a scan below its probe side: those an equi-join with
//!   the join's build side would remove, when the filter is a list of keys
//!   Lance filters on or a lookup that pays for itself at the highest cost
//!   measured, on the rows' way up to the join, which discards them anyway.
//! - A hash join reserves the batches it collects, then its hash tables (a
//!   power of two of buckets each), but not the batch it concatenates them
//!   into.
//!
//! The time estimates and the memory one node reports (the single-node
//! reference) leave both out. Distributed modes hold hash join builds as
//! they are reserved too, in every task that builds them, but leave
//! runtime filters out: a task pushes filters only within itself.
//!
//! Distributed modes divide scans and parallel compute among the workers,
//! keep serial work and output on the owner, and add moving the bytes of
//! every hash repartition between workers (over the network for streaming;
//! for staged execution, written to and read back from intermediate
//! storage) and an overhead per stage. Streaming also moves a broadcast's
//! bytes to every task that reads it, and partitions a collected hash join
//! it cannot broadcast: both its inputs are shuffled by key, and its build
//! side is built in parallel. Members that share CPUs divide that
//! work among the reference nodes' worth of CPUs they have instead
//! ([`super::cpus`]). Every node's row estimate has a
//! log-normal spread; evaluating the plan with every estimate at the low or
//! the high end of its range bounds the plausible time and memory.
//!
//! The memory of a distributed mode follows the stages its plan would run in
//! ([`StagePlan`]) and where their tasks run ([`StageMemory`]). A stage's
//! state that is spread over partitions divides among its tasks; a build
//! side every task collects whole (a broadcast or one-task join) does not.
//! The query's owner runs the head stage and the stages of one task, and a
//! share of the others' tasks like every member. Streaming stages all run
//! at once, so a node holds the state of every stage it runs a task of,
//! with each exchange connection's buffer while it is read. A staged task
//! releases its state when it commits its output, so a node holds only the
//! tasks it runs at once (one per member unless the query has more slots),
//! with their upload and read buffers; the owner also holds the head stage
//! after the others and the manifests of their outputs. The inputs of a
//! union run in their own share of the union's tasks: one task of the union
//! holds the inputs it runs, and a node is counted as running a task of
//! each input it has a task of (more than it runs when it has fewer tasks
//! of the union than the union has inputs).
//!
//! A staged task also writes its output to intermediate storage
//! ([`StageOutput`]): every row of its share of the stage's output, in
//! frames of up to a batch of one partition's rows, each repeating the
//! schema, to as many partitions as the stages reading it ask for. With
//! the manifests that list every task's partitions, that is what the
//! query writes ([`Committed`]), which routing checks against the limits
//! of each task attempt's output and of all the query's writes.

use std::sync::Arc;

use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::buffer::BufferExec;
use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{
    CrossJoinExec, HashJoinExec, NestedLoopJoinExec, PartitionMode, SortMergeJoinExec,
    SymmetricHashJoinExec,
};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::union::UnionExec;
use datafusion::physical_plan::windows::{BoundedWindowAggExec, WindowAggExec};
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties, Partitioning};

use super::cpus::CpuSpread;
use super::estimate::{estimate_node, row_width, runtime_filter_kept, Basis, NodeEstimate};
use super::stages::{Boundary, NodeStage, StagePlan, StageShape};
use crate::scales::READ_CHUNK_BYTES;
use crate::source::{runtime_filter_stays_on, LanceScanExec, RUNTIME_FILTER_LISTED_KEYS};

/// Whether `node` starts reading its input when the plan executes, before
/// anything polls it: DataFusion's `CoalescePartitionsExec` and
/// `SortPreservingMergeExec` spawn a task per input partition when they
/// have several, and `BufferExec` starts filling its buffer. A hash join
/// executes both inputs when it executes, and probes once it built its
/// filter; a scan below such an operator in its probe side (as below the
/// `CoalescePartitionsExec` of a nested join that collects its build side)
/// may open before the filter is complete, and the filter then removes only
/// the rows it reads after.
fn starts_reading_when_executed(node: &Arc<dyn ExecutionPlan>) -> bool {
    let partitioned_input = || {
        node.children()
            .first()
            .is_some_and(|input| input.output_partitioning().partition_count() > 1)
    };
    node.downcast_ref::<BufferExec>().is_some()
        || ((node.downcast_ref::<CoalescePartitionsExec>().is_some()
            || node.downcast_ref::<SortPreservingMergeExec>().is_some())
            && partitioned_input())
}

/// Bytes a hash table spends per build row besides the row itself, in the
/// single-node reference.
const HASH_ENTRY_BYTES: f64 = 16.0;
/// Bytes a hash join reserves per bucket of a hash table: an entry and a
/// control byte (DataFusion's `estimate_memory_size`).
const HASH_BUCKET_BYTES: f64 = 17.0;
/// Bytes an aggregation spends per group besides the group's values.
const GROUP_OVERHEAD_BYTES: f64 = 32.0;
/// Bytes a staged task keeps per output partition while it writes them,
/// and its owner per committed partition: paths and bookkeeping.
const PARTITION_METADATA_BYTES: f64 = 1200.0;
/// Bytes a staged frame adds to the values of its rows, about: each frame
/// is an Arrow IPC stream of its own (`crate::scales::indexed`), so it
/// repeats the schema message, then a batch message and an end marker,
/// each padded; plus the frame's index entry. And per field: its part of
/// the schema, its node and buffer descriptors, and its buffers' length
/// prefixes and padding.
const FRAME_BYTES: f64 = 352.0;
const FRAME_FIELD_BYTES: f64 = 256.0;
/// Bytes of each task attempt's index header.
const INDEX_HEADER_BYTES: f64 = 16.0;
/// JSON bytes a stage's manifest spends per task and per output partition
/// of each task (two object paths, counts and a digest), about.
const MANIFEST_TASK_BYTES: f64 = 256.0;
const MANIFEST_PARTITION_BYTES: f64 = 640.0;

/// Units of work per row of each operator, relative to probing a hash join
/// with one row.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OperatorWeights {
    /// Per input row of a filter.
    pub filter: f64,
    /// Per input row of a projection that computes an expression.
    pub projection: f64,
    /// Per row inserted into a hash join's build side.
    pub hash_build: f64,
    /// Per row probing a hash join (the unit).
    pub hash_probe: f64,
    /// Per row a join produces.
    pub join_output: f64,
    /// Per pair of rows a nested-loop or cross join compares.
    pub nested_loop_pair: f64,
    /// Per input row of a grouped aggregation.
    pub aggregate: f64,
    /// Per input row of an aggregation without grouping.
    pub reduce: f64,
    /// Per row and doubling of the rows a sort sorts (`n log2 n`).
    pub sort: f64,
    /// Per input row of a sort that keeps its first rows only.
    pub top_k: f64,
    /// Per input row of a window operator.
    pub window: f64,
    /// Per row a repartition hashes.
    pub repartition: f64,
    /// Per row and doubling of the partitions merged in sorted order.
    pub merge: f64,
    /// Per input row of other operators.
    pub other: f64,
}

impl Default for OperatorWeights {
    fn default() -> Self {
        Self {
            filter: 0.1,
            projection: 0.05,
            hash_build: 1.5,
            hash_probe: 1.0,
            join_output: 0.3,
            nested_loop_pair: 0.01,
            aggregate: 1.0,
            reduce: 0.2,
            sort: 0.1,
            top_k: 0.2,
            window: 1.0,
            repartition: 0.2,
            merge: 0.2,
            other: 0.05,
        }
    }
}

impl OperatorWeights {
    fn values(&self) -> [(&'static str, f64); 14] {
        [
            ("filter", self.filter),
            ("projection", self.projection),
            ("hash_build", self.hash_build),
            ("hash_probe", self.hash_probe),
            ("join_output", self.join_output),
            ("nested_loop_pair", self.nested_loop_pair),
            ("aggregate", self.aggregate),
            ("reduce", self.reduce),
            ("sort", self.sort),
            ("top_k", self.top_k),
            ("window", self.window),
            ("repartition", self.repartition),
            ("merge", self.merge),
            ("other", self.other),
        ]
    }
}

/// The reference node estimates are expressed on: its throughputs and
/// overheads. Starting values to calibrate from measured executions.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ReferenceBudget {
    /// What the numbers describe.
    pub description: String,
    /// Cores of the node; an operator with fewer partitions leaves the
    /// others idle.
    pub cores: usize,
    /// Stored (encoded) Lance bytes per second the node reads and decodes.
    pub scan_bytes_per_second: f64,
    /// Units of operator work per second on all cores (rows probing a hash
    /// join, for example; see [`OperatorWeights`]).
    pub operator_rows_per_second: f64,
    /// Bytes per second the node spills, and reads back.
    pub spill_bytes_per_second: f64,
    /// Bytes per second each node sends to, and receives from, the others.
    pub network_bytes_per_second: f64,
    /// Bytes per second each node writes to, or reads from, the
    /// intermediate storage of staged execution.
    pub storage_bytes_per_second: f64,
    /// Result bytes per second encoded and sent to the client.
    pub output_bytes_per_second: f64,
    /// Seconds to start one stage of a streaming distributed plan.
    pub streaming_stage_seconds: f64,
    /// Seconds to schedule and commit one stage of a staged plan.
    pub scales_stage_seconds: f64,
    pub weights: OperatorWeights,
}

impl Default for ReferenceBudget {
    fn default() -> Self {
        Self {
            description: "one node with 16 vCPUs and 64 GiB of memory reading same-region \
                          object storage"
                .to_string(),
            cores: 16,
            scan_bytes_per_second: 1024.0 * 1024.0 * 1024.0,
            operator_rows_per_second: 100_000_000.0,
            spill_bytes_per_second: 512.0 * 1024.0 * 1024.0,
            network_bytes_per_second: 1024.0 * 1024.0 * 1024.0,
            storage_bytes_per_second: 512.0 * 1024.0 * 1024.0,
            output_bytes_per_second: 128.0 * 1024.0 * 1024.0,
            streaming_stage_seconds: 0.05,
            scales_stage_seconds: 0.5,
            weights: OperatorWeights::default(),
        }
    }
}

impl ReferenceBudget {
    /// Why the budget cannot be used, if it cannot.
    pub fn invalid(&self) -> Option<String> {
        if self.cores == 0 {
            return Some("reference cores must be positive".to_string());
        }
        let rates = [
            ("scan_bytes_per_second", self.scan_bytes_per_second),
            ("operator_rows_per_second", self.operator_rows_per_second),
            ("spill_bytes_per_second", self.spill_bytes_per_second),
            ("network_bytes_per_second", self.network_bytes_per_second),
            ("storage_bytes_per_second", self.storage_bytes_per_second),
            ("output_bytes_per_second", self.output_bytes_per_second),
        ];
        for (name, value) in rates {
            if !(value.is_finite() && value > 0.0) {
                return Some(format!("reference {name} must be positive, not {value}"));
            }
        }
        let overheads = [
            ("streaming_stage_seconds", self.streaming_stage_seconds),
            ("scales_stage_seconds", self.scales_stage_seconds),
        ];
        for (name, value) in overheads.into_iter().chain(self.weights.values()) {
            if !(value.is_finite() && value >= 0.0) {
                return Some(format!("reference {name} must be at least 0, not {value}"));
            }
        }
        None
    }
}

/// Where the estimated seconds of one execution go.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize)]
pub struct TimeBreakdown {
    /// Reading and decoding stored bytes.
    pub scan: f64,
    /// Operators running on several cores (and workers).
    pub compute: f64,
    /// Operators running on one core.
    pub serial: f64,
    /// Writing state beyond the memory pool to disk and reading it back.
    pub spill: f64,
    /// Moving repartitioned rows between workers: over the network, or
    /// through intermediate storage.
    pub exchange: f64,
    /// Starting (and for staged plans, committing) distributed stages.
    pub stages: f64,
    /// Encoding and sending the result.
    pub output: f64,
}

impl TimeBreakdown {
    pub fn total(&self) -> f64 {
        self.scan
            + self.compute
            + self.serial
            + self.spill
            + self.exchange
            + self.stages
            + self.output
    }
}

/// State one execution holds at its peak on one node, in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize)]
pub struct MemoryEstimate {
    /// State that cannot spill: hash join build sides (twice their size
    /// while they are concatenated), nested-loop and window buffers.
    pub required_bytes: f64,
    /// All state, spillable aggregation and sort state included.
    pub peak_bytes: f64,
    /// State beyond the memory pool, which spills (0 without a pool).
    pub spill_bytes: f64,
}

/// How a plan is executed, for its cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Execution {
    /// On one node.
    Single,
    /// On `workers` nodes exchanging rows over the network.
    Streaming { workers: usize },
    /// On `workers` nodes exchanging rows through intermediate storage.
    Staged { workers: usize },
}

impl Execution {
    fn workers(self) -> usize {
        match self {
            Self::Single => 1,
            Self::Streaming { workers } | Self::Staged { workers } => workers.max(1),
        }
    }
}

/// An execution's estimated time and memory: expected, and at both ends of
/// the plausible range.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ModeCost {
    pub seconds: f64,
    pub low_seconds: f64,
    pub high_seconds: f64,
    pub breakdown: TimeBreakdown,
    /// Per node.
    pub memory: MemoryEstimate,
    /// Per node, with every estimate at the low, or the high, end of its
    /// range.
    pub low_memory: MemoryEstimate,
    pub high_memory: MemoryEstimate,
    /// One node: what its memory pool reserves (expected, and at both ends
    /// of the range), counting the rows runtime filters are sure to remove
    /// and hash join builds as they are reserved, which decides whether it
    /// fits. `memory` and its range leave both out, so that the single-node
    /// reference stays comparable. `None` for distributed modes, whose
    /// `memory` holds builds as they are reserved, without runtime filters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reserved_memory: Option<MemoryEstimate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub low_reserved_memory: Option<MemoryEstimate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub high_reserved_memory: Option<MemoryEstimate>,
    /// Distributed modes: what the owner and the busiest other member hold,
    /// from the stages the plan would run in (expected, and at both ends of
    /// the range); `memory` is the larger of the two. `None` for one node.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stages: Option<StageMemory>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub low_stages: Option<StageMemory>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub high_stages: Option<StageMemory>,
}

/// What a distributed execution holds on its nodes, from the stages its
/// plan would run in.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct StageMemory {
    /// The query's owner: the head stage, the stages of one task, and its
    /// share of the others' tasks.
    pub owner: MemoryEstimate,
    /// The busiest other member.
    pub member: MemoryEstimate,
    /// Lance read-ahead on whichever of the two reads ahead the most, held
    /// in the node's native memory pool rather than its query memory.
    pub native_bytes: f64,
    /// Staged execution: the tasks one member runs at once; 0 for
    /// streaming, whose stages all run at once.
    pub tasks_at_once: usize,
    /// The stages below the head, and what one of their tasks holds.
    pub stages: Vec<StagePeak>,
    /// Staged execution with stages below the head: what it writes to
    /// intermediate storage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub committed: Option<Committed>,
}

/// One stage of a distributed execution and what one of its tasks holds.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct StagePeak {
    /// The stage's number as the distributed plan numbers it: from 1,
    /// inputs first (the head stage, which runs on the owner, is not
    /// listed).
    pub stage: usize,
    pub boundary: Boundary,
    pub tasks: usize,
    /// State one task holds that cannot spill.
    pub task_required_bytes: f64,
    /// All state one task holds.
    pub task_peak_bytes: f64,
    /// Staged execution: what the stage's tasks write.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<StageOutput>,
}

/// What the tasks of one stage of a staged execution write to intermediate
/// storage (`crate::scales::indexed`), before compression, which IPC never
/// lets grow a buffer by more than its length prefix.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize)]
pub struct StageOutput {
    /// Output partitions each task writes: a shuffle's for every task of
    /// the stage that reads it, a broadcast's once for all of them.
    pub partitions: usize,
    /// Rows all its tasks write.
    pub rows: f64,
    /// Data and index bytes all its tasks write: the rows, and per frame
    /// its IPC messages and its index entry.
    pub bytes: f64,
    /// What one task writes, with the stage's rows spread evenly over its
    /// tasks.
    pub task_bytes: f64,
}

/// What a staged execution writes to intermediate storage, against the
/// limits of one task attempt's output and of all its query's writes
/// (`crate::scales::ScalesConfig::max_query_output_bytes`).
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize)]
pub struct Committed {
    /// Every stage's data and index bytes, and their manifests: what one
    /// attempt of each task writes.
    pub bytes: f64,
    /// The most one task writes, and its stage.
    pub task_bytes: f64,
    pub task_stage: usize,
    /// The most output partitions one task writes, and its stage.
    pub partitions: usize,
    pub partitions_stage: usize,
}

/// A physical plan, to cost in any execution mode.
#[derive(Debug, Clone)]
pub struct PlanCost {
    plan: Arc<dyn ExecutionPlan>,
    /// The estimate of what the plan returns.
    pub output: NodeEstimate,
    /// The heuristics the estimates of the plan's nodes depend on.
    pub basis: Basis,
    /// Stored bytes the scans read.
    pub scan_bytes: f64,
    /// Bytes hash repartitions move (expected); a distributed plan
    /// exchanges them between workers.
    pub exchange_bytes: f64,
    /// Hash repartitions: the stage boundaries of a distributed plan.
    pub exchanges: usize,
}

impl PlanCost {
    /// Estimate `plan`. Scans whose size is unknown count as reading
    /// nothing, so callers check that every scan knows its size.
    pub fn of(plan: &Arc<dyn ExecutionPlan>) -> Self {
        let budget = ReferenceBudget::default();
        let mut walk = Walk::new(&budget, Execution::Single, 0.0);
        let output = walk.node(plan).estimate;
        Self {
            plan: Arc::clone(plan),
            output,
            basis: walk.basis,
            scan_bytes: walk.stored_scan_bytes,
            exchange_bytes: walk.exchange_bytes,
            exchanges: walk.exchanges,
        }
    }

    /// The cost of executing the plan in `execution` on reference nodes
    /// whose memory pool holds `pool_bytes` (unbounded when `None`), with
    /// the default distribution settings.
    pub fn mode(
        &self,
        budget: &ReferenceBudget,
        execution: Execution,
        pool_bytes: Option<f64>,
    ) -> ModeCost {
        self.mode_with(budget, execution, &StageShape::default(), pool_bytes, None)
    }

    /// The cost of executing the plan in `execution` with the distribution
    /// settings `shape`, on reference nodes whose memory pool holds
    /// `pool_bytes`, under a query memory limit of `query_bytes` on each
    /// node (both unbounded when `None`). One node's estimate does not
    /// depend on `shape`.
    pub fn mode_with(
        &self,
        budget: &ReferenceBudget,
        execution: Execution,
        shape: &StageShape,
        pool_bytes: Option<f64>,
        query_bytes: Option<f64>,
    ) -> ModeCost {
        self.mode_on(budget, execution, shape, pool_bytes, query_bytes, None)
    }

    /// [`PlanCost::mode_with`] on members that share CPUs as `cpus` spreads
    /// a stage's tasks over them (see [`super::cpus`]): a distributed
    /// execution's parallel work and exchanges divide among the reference
    /// nodes its tasks run on rather than among its tasks. `None` prices
    /// every task on a reference node of its own.
    pub fn mode_on(
        &self,
        budget: &ReferenceBudget,
        execution: Execution,
        shape: &StageShape,
        pool_bytes: Option<f64>,
        query_bytes: Option<f64>,
        cpus: Option<&CpuSpread>,
    ) -> ModeCost {
        // The query's limit binds it on every node, as the pool does.
        let pool = match (pool_bytes, query_bytes) {
            (Some(pool), Some(query)) => Some(pool.min(query)),
            (pool, None) => pool,
            (None, query) => query,
        };
        let distributed = match execution {
            Execution::Single => None,
            Execution::Streaming { workers } | Execution::Staged { workers } => {
                let members = workers.max(1);
                let stages = StagePlan::of(&self.plan, shape, members);
                Some(Distributed::new(stages, shape, execution, pool))
            }
        };
        self.mode_in(budget, execution, distributed.as_ref(), pool, cpus)
    }

    /// [`PlanCost::mode_on`] once the stages of a distributed execution
    /// are known, on nodes whose pools hold `pool` bytes.
    fn mode_in(
        &self,
        budget: &ReferenceBudget,
        execution: Execution,
        distributed: Option<&Distributed>,
        pool: Option<f64>,
        cpus: Option<&CpuSpread>,
    ) -> ModeCost {
        let evaluate = |z: f64| {
            let mut walk = Walk::new(budget, execution, z);
            walk.stages = distributed.map(|distributed| &distributed.stages);
            walk.cpus = distributed.and(cpus);
            let root = walk.node(&self.plan);
            let (mut time, memory) = walk.finish(&root, pool);
            let Some(distributed) = distributed else {
                let reserved = self.reserved_memory(budget, pool, z);
                return (time, memory, Some(reserved), None);
            };
            let (held, spill_seconds) = self.held(budget, distributed, pool, z);
            time.spill = spill_seconds;
            (time, held.larger(), None, Some(held))
        };
        let (breakdown, memory, reserved_memory, stages) = evaluate(0.0);
        let (low, low_memory, low_reserved_memory, low_stages) = evaluate(-1.0);
        let (high, high_memory, high_reserved_memory, high_stages) = evaluate(1.0);
        ModeCost {
            seconds: breakdown.total(),
            low_seconds: low.total(),
            high_seconds: high.total(),
            breakdown,
            memory,
            low_memory,
            high_memory,
            reserved_memory,
            low_reserved_memory,
            high_reserved_memory,
            stages,
            low_stages,
            high_stages,
        }
    }

    /// What one node's memory pool reserves running the plan with every
    /// estimate `z` spreads from its expected value, on a node whose pool
    /// holds `pool`: counting the rows runtime filters are sure to remove,
    /// and hash join builds as they are reserved.
    fn reserved_memory(
        &self,
        budget: &ReferenceBudget,
        pool: Option<f64>,
        z: f64,
    ) -> MemoryEstimate {
        let mut walk = Walk::new(budget, Execution::Single, z);
        walk.reserved_builds = true;
        walk.runtime_filters = true;
        let root = walk.node(&self.plan);
        walk.finish(&root, pool).1
    }

    /// What a distributed execution holds on its nodes with every estimate
    /// `z` spreads from its expected value, and the seconds it spends
    /// spilling what its pools (`pool`) do not hold.
    fn held(
        &self,
        budget: &ReferenceBudget,
        distributed: &Distributed,
        pool: Option<f64>,
        z: f64,
    ) -> (StageMemory, f64) {
        let walk = |whose: Whose| {
            let mut walk = Walk::new(budget, Execution::Single, z);
            // Tasks hold their builds as their pools reserve them. Runtime
            // filters stay out: they reach only scans in a join's own task.
            walk.reserved_builds = true;
            walk.held = Some(View {
                distributed,
                whose,
                task_peaks: vec![Peak::default(); distributed.stages.stages.len()],
                outputs: vec![None; distributed.stages.stages.len()],
            });
            let root = walk.node(&self.plan);
            // The head reads a routed root of several partitions across the
            // coalesce boundary DFD adds above it.
            let root = walk.cross(root, usize::MAX, 1);
            (root.peak, walk.held.expect("set above"))
        };
        let stages = &distributed.stages;
        if !stages.distributed() {
            // Distributed DataFusion runs a plan without stage boundaries as
            // it is, on the owner.
            let (peak, _) = walk(Whose::Task);
            let owner = memory(peak, pool);
            let spill = 2.0 * owner.spill_bytes / budget.spill_bytes_per_second;
            let held = StageMemory {
                owner,
                member: MemoryEstimate::default(),
                native_bytes: peak.native,
                tasks_at_once: 0,
                stages: Vec::new(),
                committed: None,
            };
            return (held, spill);
        }
        let (head, tasks) = walk(Whose::Task);
        let head_stage = stages.head();
        let peaks: Vec<StagePeak> = stages.stages[..head_stage]
            .iter()
            .map(|stage| StagePeak {
                stage: stage.id + 1,
                boundary: stage.boundary.unwrap_or(Boundary::Coalesce),
                tasks: stage.tasks,
                task_required_bytes: tasks.task_peaks[stage.id].required,
                task_peak_bytes: tasks.task_peaks[stage.id].required
                    + tasks.task_peaks[stage.id].spillable,
                output: tasks.outputs[stage.id],
            })
            .collect();
        if !distributed.staged {
            // Every stage runs at once: each node holds its share of all.
            let (owner, _) = walk(Whose::Owner);
            let (member, _) = walk(Whose::Member);
            let native_bytes = owner.native.max(member.native);
            let (owner, member) = (memory(owner, pool), memory(member, pool));
            let spill =
                2.0 * owner.spill_bytes.max(member.spill_bytes) / budget.spill_bytes_per_second;
            let held = StageMemory {
                owner,
                member,
                native_bytes,
                tasks_at_once: 0,
                stages: peaks,
                committed: None,
            };
            return (held, spill);
        }
        // Staged: a member runs `k` tasks at once (the coordinator places
        // each on the member running the fewest of the query's tasks), of
        // one stage or of stages that do not depend on each other; a
        // task's state is gone when it commits. The owner also runs the
        // head stage after the others, holding the manifests of their
        // outputs.
        let members = distributed.members;
        let slots = match distributed.shape.staged_slots {
            0 => members,
            slots => slots,
        };
        let k = slots.div_ceil(members).max(1);
        let task_peaks = &tasks.task_peaks[..head_stage];
        let mut member = Peak::default();
        for s in 0..head_stage {
            // Ranked by all they hold, and by what they cannot spill.
            member = member
                .max(at_once(stages, task_peaks, s, k, Peak::total))
                .max(at_once(stages, task_peaks, s, k, |peak: Peak| {
                    peak.required
                }));
        }
        let manifests: f64 = peaks
            .iter()
            .map(|stage| {
                stage.tasks as f64 * stage.output.map_or(0.0, |output| output.partitions as f64)
            })
            .sum::<f64>()
            * PARTITION_METADATA_BYTES;
        let head = head.plus(Peak::required(manifests));
        let owner = member.max(head);
        // Each task spills what its share of the pool does not hold, one
        // after another on its member.
        let share = pool.map(|pool| pool / k as f64);
        let spilled: f64 = stages.stages[..head_stage]
            .iter()
            .map(|stage| {
                stage.tasks.div_ceil(members) as f64
                    * memory(tasks.task_peaks[stage.id], share).spill_bytes
            })
            .sum::<f64>()
            + memory(head, pool).spill_bytes;
        let committed = Committed::of(&peaks);
        let held = StageMemory {
            owner: memory(owner, pool),
            member: memory(member, pool),
            native_bytes: owner.native.max(member.native),
            tasks_at_once: k,
            stages: peaks,
            committed: Some(committed),
        };
        (held, 2.0 * spilled / budget.spill_bytes_per_second)
    }
}

/// What a member holds running `k` staged tasks at once, one of them of
/// stage `s`, each task of stage `t` holding `peaks[t]`. The others are
/// chosen greedily, the largest by `key` first, from stages that neither
/// read nor are read by a stage already chosen: at most `k` tasks of a
/// stage, and no more than it has.
fn at_once(
    stages: &StagePlan,
    peaks: &[Peak],
    s: usize,
    k: usize,
    key: impl Fn(Peak) -> f64,
) -> Peak {
    let mut chosen = vec![s];
    let mut copies = vec![0; peaks.len()];
    copies[s] = 1;
    let mut held = peaks[s];
    let mut left = k.saturating_sub(1);
    let mut order: Vec<usize> = (0..peaks.len()).collect();
    order.sort_by(|&a, &b| key(peaks[b]).total_cmp(&key(peaks[a])));
    for t in order {
        if left == 0 {
            break;
        }
        let independent = chosen
            .iter()
            .all(|&c| c == t || (!stages.reads(c, t) && !stages.reads(t, c)));
        let take = stages.stages[t]
            .tasks
            .min(k)
            .saturating_sub(copies[t])
            .min(left);
        if !independent || take == 0 {
            continue;
        }
        for _ in 0..take {
            held = held.plus(peaks[t]);
        }
        copies[t] += take;
        left -= take;
        if !chosen.contains(&t) {
            chosen.push(t);
        }
    }
    held
}

impl Committed {
    /// What the staged stages `peaks` write: their outputs, and their
    /// manifests, which list every task's partitions.
    fn of(peaks: &[StagePeak]) -> Self {
        let mut committed = Committed::default();
        for stage in peaks {
            let Some(output) = stage.output else {
                continue;
            };
            committed.bytes += output.bytes
                + stage.tasks as f64
                    * (MANIFEST_TASK_BYTES + output.partitions as f64 * MANIFEST_PARTITION_BYTES);
            if output.task_bytes > committed.task_bytes {
                committed.task_bytes = output.task_bytes;
                committed.task_stage = stage.stage;
            }
            if output.partitions > committed.partitions {
                committed.partitions = output.partitions;
                committed.partitions_stage = stage.stage;
            }
        }
        committed
    }
}

impl StageMemory {
    /// The larger of the owner's and the member's, lane by lane.
    fn larger(&self) -> MemoryEstimate {
        MemoryEstimate {
            required_bytes: self.owner.required_bytes.max(self.member.required_bytes),
            peak_bytes: self.owner.peak_bytes.max(self.member.peak_bytes),
            spill_bytes: self.owner.spill_bytes.max(self.member.spill_bytes),
        }
    }
}

/// `peak` as an estimate on a node whose pool holds `pool` bytes: state
/// beyond the pool spills, except state that cannot.
fn memory(peak: Peak, pool: Option<f64>) -> MemoryEstimate {
    let spill_bytes = match pool {
        Some(pool) => (peak.required + peak.spillable - pool.max(peak.required)).max(0.0),
        None => 0.0,
    };
    MemoryEstimate {
        required_bytes: peak.required,
        peak_bytes: peak.required + peak.spillable,
        spill_bytes,
    }
}

/// What DataFusion reserves for the hash tables of a join that builds on
/// `rows` rows in `tables` tables of even shares: per table, a power of two
/// of buckets for eight sevenths of its rows (`estimate_memory_size`).
pub(crate) fn hash_tables_bytes(rows: f64, tables: usize) -> f64 {
    if rows < 1.0 {
        return 0.0;
    }
    let tables = tables.max(1) as f64;
    let per_table = (rows / tables).max(1.0);
    let buckets = (per_table * 8.0 / 7.0)
        .floor()
        .max(1.0)
        .log2()
        .ceil()
        .exp2();
    tables * buckets * HASH_BUCKET_BYTES
}

/// A distributed execution, for its memory.
struct Distributed<'a> {
    stages: StagePlan,
    shape: &'a StageShape,
    /// Ready members, the owner included.
    members: usize,
    staged: bool,
    /// Bytes each exchange connection buffers.
    connection_bytes: f64,
}

impl<'a> Distributed<'a> {
    /// `execution` (a distributed one) in `stages`, where the query may
    /// hold `limit_bytes` on each node: the smaller of its own limit and
    /// the node's pool, when either is bounded.
    fn new(
        stages: StagePlan,
        shape: &'a StageShape,
        execution: Execution,
        limit_bytes: Option<f64>,
    ) -> Self {
        // A connection buffers at most a sixteenth of what the query may
        // hold (`service::streaming::connection_buffer_budget`), and at
        // least a byte.
        let connection = match limit_bytes {
            Some(limit) => (shape.connection_buffer_bytes as f64).min(limit / 16.0),
            None => shape.connection_buffer_bytes as f64,
        };
        Self {
            stages,
            shape,
            members: execution.workers(),
            staged: matches!(execution, Execution::Staged { .. }),
            connection_bytes: connection.max(1.0),
        }
    }
}

/// Whose state a walk of a distributed execution adds up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Whose {
    /// The query's owner.
    Owner,
    /// The busiest other member.
    Member,
    /// One task of each stage, a stage at a time.
    Task,
}

/// A walk's view of a distributed execution.
struct View<'a> {
    distributed: &'a Distributed<'a>,
    whose: Whose,
    /// The largest peak one task of each stage reached (task view).
    task_peaks: Vec<Peak>,
    /// What each stage writes (staged task view).
    outputs: Vec<Option<StageOutput>>,
}

impl View<'_> {
    /// Tasks of `stage` that the node this view adds up runs at once, of
    /// the `tasks` a node of the stage runs in (below a union, its input's
    /// share of the stage's tasks). Tasks go round-robin over the members,
    /// a stage of one task and the head stage to the owner.
    fn tasks_on(&self, stage: usize, tasks: usize) -> f64 {
        let stages = &self.distributed.stages;
        let on_owner = stages.stages[stage].tasks <= 1 || stage == stages.head();
        match self.whose {
            Whose::Task => 1.0,
            Whose::Owner if on_owner => 1.0,
            Whose::Member if on_owner => 0.0,
            Whose::Owner | Whose::Member => tasks.max(1).div_ceil(self.distributed.members) as f64,
        }
    }
}

/// State live at once on one node, in bytes.
#[derive(Debug, Clone, Copy, Default)]
struct Peak {
    /// State that cannot spill.
    required: f64,
    /// State that can.
    spillable: f64,
    /// Lance read-ahead, in the native memory pool (distributed views only).
    native: f64,
}

impl Peak {
    fn plus(self, other: Peak) -> Peak {
        Peak {
            required: self.required + other.required,
            spillable: self.spillable + other.spillable,
            native: self.native + other.native,
        }
    }

    fn max(self, other: Peak) -> Peak {
        Peak {
            required: self.required.max(other.required),
            spillable: self.spillable.max(other.spillable),
            native: self.native.max(other.native),
        }
    }

    fn required(bytes: f64) -> Peak {
        Peak {
            required: bytes,
            ..Default::default()
        }
    }

    fn spillable(bytes: f64) -> Peak {
        Peak {
            spillable: bytes,
            ..Default::default()
        }
    }

    fn total(self) -> f64 {
        self.required + self.spillable
    }
}

struct Visited {
    estimate: NodeEstimate,
    peak: Peak,
    /// The node's position in post-order.
    index: usize,
    /// Its output partitions.
    partitions: usize,
    /// The fields of its output.
    fields: usize,
    /// In walks that count runtime filters: what `estimate` leaves out.
    filtered: Option<Filtered>,
}

/// What a walk that counts runtime filters knows of a node beyond its
/// estimate, which counts the rows they remove below it.
#[derive(Debug, Clone)]
struct Filtered {
    /// The node's estimate without runtime filters.
    plain: NodeEstimate,
    /// The filters that removed rows below the node, of joins above it.
    kept: Vec<Kept>,
}

/// A runtime filter that removed rows of a scan.
#[derive(Debug, Clone, Copy)]
struct Kept {
    /// The filter's expression id.
    id: u64,
    /// The share of the rows it keeps, and that share's spread.
    share: f64,
    sigma: f64,
}

/// The runtime filter of a hash join above the node a walk visits, which
/// reaches the join's probe side.
struct Reaching {
    /// The filter's expression id.
    id: u64,
    /// The estimate of the join's build side.
    build: NodeEstimate,
    /// Whether the join collects its build side into one table: its filter
    /// lists the keys of a small one; a partitioned join's routes each row
    /// to its partition's lookup.
    collected: bool,
}

/// One bottom-up pass over a plan, with every estimate taken `z` spreads
/// from its expected value.
struct Walk<'a> {
    budget: &'a ReferenceBudget,
    workers: f64,
    z: f64,
    staged: bool,
    distributed: bool,
    /// Units of operator work of nodes with several partitions, which divide
    /// among workers, and of nodes with one, which do not; both weighted by
    /// the cores a node leaves idle. Likewise the bytes of scans (without
    /// the weight). With a distributed execution's stages known, a node's
    /// parallel units are scaled so that they divide among its stage's
    /// tasks instead ([`Walk::unspread`]).
    parallel_units: f64,
    serial_units: f64,
    parallel_scan_bytes: f64,
    serial_scan_bytes: f64,
    stored_scan_bytes: f64,
    exchange_bytes: f64,
    exchanges: usize,
    /// Streaming: the bytes broadcast, once for every task that reads them,
    /// and the broadcasts.
    broadcast_bytes: f64,
    broadcasts: usize,
    basis: Basis,
    /// A distributed execution's view, in walks that add up its memory.
    held: Option<View<'a>>,
    /// A distributed execution's stages, in walks that add up its time: a
    /// node's work divides among the tasks of its stage, which may be fewer
    /// than the members.
    stages: Option<&'a StagePlan>,
    /// How the members' shared CPUs spread a stage's tasks, in walks that
    /// add up a distributed execution's time; `None`: a reference node per
    /// task.
    cpus: Option<&'a CpuSpread>,
    /// The post-order position of the next node, and of the node whose work
    /// is being charged.
    index: usize,
    current: usize,
    /// Whether hash joins hold their builds as the memory pool reserves
    /// them: the batches they collect, then those and their hash tables,
    /// without a concatenated copy (one node's reservation, and the walks
    /// of a distributed execution's memory).
    reserved_builds: bool,
    /// Whether node estimates count the rows runtime filters are sure to
    /// remove (one node's reservation).
    runtime_filters: bool,
    /// In a walk that counts runtime filters, the filters of the hash joins
    /// above the next node that reach it.
    reaching: Vec<Reaching>,
}

impl<'a> Walk<'a> {
    fn new(budget: &'a ReferenceBudget, execution: Execution, z: f64) -> Self {
        Self {
            budget,
            workers: execution.workers() as f64,
            z,
            staged: matches!(execution, Execution::Staged { .. }),
            distributed: !matches!(execution, Execution::Single),
            parallel_units: 0.0,
            serial_units: 0.0,
            parallel_scan_bytes: 0.0,
            serial_scan_bytes: 0.0,
            stored_scan_bytes: 0.0,
            exchange_bytes: 0.0,
            exchanges: 0,
            broadcast_bytes: 0.0,
            broadcasts: 0,
            basis: Basis::default(),
            held: None,
            stages: None,
            cpus: None,
            index: 0,
            current: 0,
            reserved_builds: false,
            runtime_filters: false,
            reaching: Vec::new(),
        }
    }

    /// Rows of `estimate` at this walk's end of its range.
    fn rows(&self, estimate: &NodeEstimate) -> f64 {
        estimate.rows * (self.z * estimate.sigma).exp()
    }

    fn bytes(&self, estimate: &NodeEstimate) -> f64 {
        estimate.bytes * (self.z * estimate.sigma).exp()
    }

    /// How much longer than on every core work on `partitions` takes.
    fn idle_factor(&self, partitions: usize) -> f64 {
        let cores = self.budget.cores.max(1);
        cores as f64 / partitions.clamp(1, cores) as f64
    }

    /// Charge `units` of work to a node with `partitions` partitions.
    fn charge(&mut self, units: f64, partitions: usize) {
        let weighted = units * self.idle_factor(partitions);
        if partitions > 1 {
            self.parallel_units += weighted * self.unspread();
        } else {
            self.serial_units += weighted;
        }
    }

    /// How many times its even share of the members' parallel work the
    /// current node's work takes: its stage runs fewer tasks than there are
    /// members (as few as one), and its work divides among those tasks, or
    /// among the reference nodes they run on when members share CPUs.
    fn unspread(&self) -> f64 {
        let tasks = self
            .stages
            .and_then(|stages| stages.node(self.current))
            .map(|node| node.tasks);
        match (tasks, self.cpus) {
            (Some(tasks), None) => self.workers / (tasks as f64).clamp(1.0, self.workers),
            (None, None) => 1.0,
            (tasks, Some(cpus)) => {
                let members = self.members();
                self.workers / cpus.nodes(tasks.unwrap_or(members).clamp(1, members))
            }
        }
    }

    /// The distributed execution's members (one for a single node).
    fn members(&self) -> usize {
        self.workers as usize
    }

    /// Where the node at `index` runs, in a walk that adds up a streaming
    /// execution's time.
    fn streaming_node(&self, index: usize) -> Option<&'a NodeStage> {
        if self.staged {
            return None;
        }
        self.stages.and_then(|stages| stages.node(index))
    }

    /// The reference nodes the members' tasks run on: one per member,
    /// unless they share CPUs.
    fn parallel_nodes(&self) -> f64 {
        match self.cpus {
            Some(cpus) => cpus.nodes(self.members()),
            None => self.workers,
        }
    }

    /// Charge `units` of work done on one thread.
    fn charge_serial(&mut self, units: f64) {
        self.serial_units += units * self.idle_factor(1);
    }

    /// State a node holds, per worker: spread over several partitions, it
    /// divides among the workers; replicated or in one partition, it does
    /// not.
    fn per_worker(&self, bytes: f64, divides: bool) -> f64 {
        if divides {
            bytes / self.workers
        } else {
            bytes
        }
    }

    /// State the node at `index` holds, as [`Walk::per_worker`]; in a view
    /// of a distributed execution, per task the node runs in (spread over
    /// partitions it divides among those tasks; replicated or in one
    /// partition, each task holds it whole), times those tasks the view's
    /// node runs.
    fn share(&self, bytes: f64, divides: bool, index: usize) -> f64 {
        let Some(view) = &self.held else {
            return self.per_worker(bytes, divides);
        };
        let Some(node) = view.distributed.stages.node(index) else {
            return bytes;
        };
        let tasks = node.tasks.max(1);
        let per_task = if divides { bytes / tasks as f64 } else { bytes };
        view.tasks_on(node.stage, tasks) * per_task
    }

    /// `child`, read by the node at `index` with `partitions` partitions,
    /// across a stage boundary when there is one. Streaming: every consumer
    /// task holds a connection to every producer task while it reads it, and
    /// a broadcast producer caches its output for its consumers. Task view:
    /// the producer's task ends here (and, staged, uploads its output); the
    /// consumer's task holds what it reads with.
    fn cross(&mut self, child: Visited, index: usize, partitions: usize) -> Visited {
        let Some(view) = &self.held else {
            return child;
        };
        let distributed = view.distributed;
        let stages = &distributed.stages;
        let Some((producer, boundary)) = stages
            .node(child.index)
            .and_then(|node| node.above.map(|boundary| (node.stage, boundary)))
        else {
            return child;
        };
        let (consumer, consumers) = stages
            .node(index)
            .map_or((stages.head(), 1), |node| (node.stage, node.tasks));
        let producer_tasks = stages.stages[producer].tasks.max(1);
        let producers = producer_tasks as f64;
        let output = self.bytes(&child.estimate);
        let cache = if boundary == Boundary::Broadcast {
            output / producers
        } else {
            0.0
        };
        let mut child = child;
        if view.whose != Whose::Task {
            let connections =
                view.tasks_on(consumer, consumers) * producers * distributed.connection_bytes;
            let cached = view.tasks_on(producer, producer_tasks) * cache;
            child.peak = child.peak.plus(Peak::required(connections + cached));
            return child;
        }
        let mut written = None;
        let (task, reading) = if distributed.staged {
            // DFD scales a shuffle's repartition by the tasks reading it, so
            // each task writes its partitions once for every one of them; a
            // broadcast's once for all (`scales::coordinator`).
            let outputs = match boundary {
                Boundary::Shuffle => child.partitions.saturating_mul(consumers.max(1)),
                Boundary::Broadcast | Boundary::Coalesce => child.partitions,
            }
            .max(1);
            let output = self.written(&child, outputs, producer_tasks);
            written = Some(output);
            let upload = distributed.shape.attempt_buffer_bytes as f64
                + outputs as f64 * PARTITION_METADATA_BYTES;
            // A reader fetches a frame in chunks and decodes it, one frame
            // per partition at a time (`scales::indexed::reader`).
            let width = if child.estimate.rows >= 1.0 {
                child.estimate.bytes / child.estimate.rows
            } else {
                0.0
            };
            let frame = distributed.shape.batch_rows as f64 * width;
            let working = 2.0 * frame.min(READ_CHUNK_BYTES as f64) + 2.0 * frame;
            (upload, partitions as f64 * working)
        } else {
            (cache, producers * distributed.connection_bytes)
        };
        let finished = child.peak.plus(Peak::required(task));
        let view = self.held.as_mut().expect("checked above");
        view.task_peaks[producer] = view.task_peaks[producer].max(finished);
        view.outputs[producer] = written;
        child.peak = Peak::required(reading);
        child
    }

    /// What the `tasks` tasks of a staged stage whose output is `child`
    /// write, each to `partitions` output partitions. A frame holds up to a
    /// batch of one partition's rows (DataFusion's repartition coalesces
    /// what it routes to each), and every task's partition that gets rows
    /// ends with a smaller one.
    fn written(&self, child: &Visited, partitions: usize, tasks: usize) -> StageOutput {
        let batch_rows = match self
            .held
            .as_ref()
            .map_or(0, |view| view.distributed.shape.batch_rows)
        {
            0 => StageShape::default().batch_rows,
            rows => rows,
        };
        let rows = self.rows(&child.estimate);
        let frames =
            (rows / batch_rows as f64).ceil() + (tasks as f64 * partitions as f64).min(rows);
        let frame = FRAME_BYTES + child.fields as f64 * FRAME_FIELD_BYTES;
        let bytes =
            self.bytes(&child.estimate) + frames * frame + tasks as f64 * INDEX_HEADER_BYTES;
        StageOutput {
            partitions,
            rows,
            bytes,
            task_bytes: bytes / tasks.max(1) as f64,
        }
    }

    fn node(&mut self, node: &Arc<dyn ExecutionPlan>) -> Visited {
        let children = self.children(node);
        let index = self.index;
        self.index += 1;
        self.current = index;
        let partitions = node.output_partitioning().partition_count();
        let children: Vec<Visited> = children
            .into_iter()
            .map(|child| self.cross(child, index, partitions))
            .collect();
        if let Some(node) = self.streaming_node(index) {
            // Every task that reads a broadcast receives all of it.
            for child in &children {
                let broadcast = self
                    .streaming_node(child.index)
                    .is_some_and(|child| child.above == Some(Boundary::Broadcast));
                if broadcast {
                    self.broadcasts += 1;
                    self.broadcast_bytes += self.bytes(&child.estimate) * node.tasks.max(1) as f64;
                }
            }
        }
        let (estimate, filtered) = self.estimate(node, &children);
        let mut visited = self.operator(node, &children, estimate, index, partitions);
        visited.filtered = filtered;
        visited
    }

    /// Visits the children of `node`. In a walk that counts runtime
    /// filters, a hash join's filter reaches its probe side, which the
    /// join reads after its build side, but not below an operator that
    /// starts reading its input when the plan executes
    /// ([`starts_reading_when_executed`]).
    fn children(&mut self, node: &Arc<dyn ExecutionPlan>) -> Vec<Visited> {
        let join = node
            .downcast_ref::<HashJoinExec>()
            .filter(|_| self.runtime_filters);
        let filter = join
            .and_then(|join| join.dynamic_filter_expr())
            .and_then(|filter| filter.expression_id());
        // The scans below such an operator may open before the joins above
        // built their filters, which then remove only the rows read after.
        let eager = self.runtime_filters && starts_reading_when_executed(node);
        let above = if eager {
            std::mem::take(&mut self.reaching)
        } else {
            Vec::new()
        };
        let mut visited: Vec<Visited> = Vec::new();
        for (i, child) in node.children().into_iter().enumerate() {
            let reaching = match (i, join, filter, visited.first()) {
                (1, Some(join), Some(id), Some(build)) => Some(Reaching {
                    id,
                    build: build.estimate.clone(),
                    collected: matches!(join.partition_mode(), PartitionMode::CollectLeft),
                }),
                _ => None,
            };
            let reaches = reaching.is_some();
            self.reaching.extend(reaching);
            visited.push(self.node(child));
            if reaches {
                self.reaching.pop();
            }
        }
        if eager {
            self.reaching = above;
        }
        visited
    }

    /// `node`'s estimate from its children's. In a walk that counts runtime
    /// filters, every node between a scan and the join whose
    /// filter removed rows of it returns the share of its rows the filter
    /// keeps, and the join what it would without the filter.
    fn estimate(
        &self,
        node: &Arc<dyn ExecutionPlan>,
        children: &[Visited],
    ) -> (NodeEstimate, Option<Filtered>) {
        if !self.runtime_filters {
            let estimates: Vec<NodeEstimate> =
                children.iter().map(|c| c.estimate.clone()).collect();
            return (estimate_node(node.as_ref(), &estimates), None);
        }
        let plains: Vec<NodeEstimate> = children
            .iter()
            .map(|child| {
                child
                    .filtered
                    .as_ref()
                    .map_or(&child.estimate, |filtered| &filtered.plain)
                    .clone()
            })
            .collect();
        let plain = estimate_node(node.as_ref(), &plains);
        let mut kept: Vec<Kept> = Vec::new();
        let below = children
            .iter()
            .filter_map(|child| child.filtered.as_ref())
            .flat_map(|filtered| &filtered.kept);
        for filter in below {
            // A filter that reached several scans (below a union) keeps the
            // least of any.
            match kept.iter_mut().find(|known| known.id == filter.id) {
                Some(known) if filter.share < known.share => *known = *filter,
                Some(_) => {}
                None => kept.push(*filter),
            }
        }
        if let Some(scan) = node.downcast_ref::<LanceScanExec>() {
            kept.extend(self.scan_kept(scan, &plain));
        }
        let built = node
            .downcast_ref::<HashJoinExec>()
            .and_then(|join| join.dynamic_filter_expr())
            .and_then(|filter| filter.expression_id());
        if let Some(id) = built {
            kept.retain(|filter| filter.id != id);
        }
        // A filter removes rows: at this walk's end of the range, the node
        // returns at most what it would without the filters.
        let estimate = kept
            .iter()
            .fold(plain.clone(), |estimate, filter| {
                estimate.keeping(filter.share, filter.sigma)
            })
            .at_most(&plain, self.z);
        (estimate, Some(Filtered { plain, kept }))
    }

    /// The runtime filters reaching `scan` that are sure to remove rows of
    /// it ([`runtime_filter_stays_on`]), its estimate without them `plain`.
    fn scan_kept(&self, scan: &LanceScanExec, plain: &NodeEstimate) -> Vec<Kept> {
        let taken: Vec<u64> = scan
            .runtime_filters()
            .iter()
            .filter_map(|filter| filter.expression_id())
            .collect();
        self.reaching
            .iter()
            .filter(|reaching| taken.contains(&reaching.id))
            .filter_map(|reaching| {
                let build = &reaching.build;
                let share = runtime_filter_kept(build, plain.base_rows);
                let carry = scan
                    .runtime_filter_carry()
                    .get(&reaching.id)
                    .copied()
                    .unwrap_or(0.0);
                let listed = reaching.collected && build.rows <= RUNTIME_FILTER_LISTED_KEYS;
                (share < 1.0 && runtime_filter_stays_on(share, carry, listed)).then_some(Kept {
                    id: reaching.id,
                    share,
                    sigma: build.sigma,
                })
            })
            .collect()
    }

    /// The node at post-order position `index`, with `partitions` output
    /// partitions, whose children returned `children`, estimated as
    /// `estimate`: the work it is charged and the state it holds.
    fn operator(
        &mut self,
        node: &Arc<dyn ExecutionPlan>,
        children: &[Visited],
        estimate: NodeEstimate,
        index: usize,
        partitions: usize,
    ) -> Visited {
        let estimates: Vec<NodeEstimate> = children.iter().map(|c| c.estimate.clone()).collect();
        self.basis = self.basis.union(estimate.basis);
        let divides = partitions > 1;
        let budget = self.budget;
        let weights = &budget.weights;
        let input_rows: f64 = estimates.iter().map(|c| self.rows(c)).sum();
        let input_bytes: f64 = estimates.iter().map(|c| self.bytes(c)).sum();
        let output_rows = self.rows(&estimate);
        let below = children
            .iter()
            .fold(Peak::default(), |peak, child| peak.plus(child.peak));
        let fields = node.schema().fields().len();
        let visited = |estimate, peak| Visited {
            estimate,
            peak,
            index,
            partitions,
            fields,
            filtered: None,
        };

        if let Some(scan) = node.downcast_ref::<LanceScanExec>() {
            let bytes = scan
                .work()
                .and_then(|work| work.bytes())
                .unwrap_or_default() as f64;
            let active = scan
                .spec()
                .partitions
                .iter()
                .filter(|p| !p.is_empty())
                .count();
            // Lance decodes even one fragment on several threads, so a scan
            // takes its bytes at the node's throughput however many
            // partitions it has; one with a single partition stays one task
            // in a distributed plan.
            self.stored_scan_bytes += bytes;
            if active > 1 {
                self.parallel_scan_bytes += bytes * self.unspread();
            } else {
                self.serial_scan_bytes += bytes;
            }
            // Every task of the scan reads ahead on each of its streams, in
            // the native pool (distributed views only).
            let stream = self
                .held
                .as_ref()
                .and_then(|view| view.distributed.shape.stream_buffer_bytes);
            let native = stream.map_or(0.0, |stream| {
                self.share(active as f64 * stream as f64, false, index)
            });
            return visited(
                estimate,
                Peak {
                    native,
                    ..Default::default()
                },
            );
        }
        if let Some(join) = node.downcast_ref::<HashJoinExec>() {
            let [build, probe] = children else {
                return self.other(node, estimate, below, input_rows, index, partitions);
            };
            let build_rows = self.rows(&build.estimate);
            let build_bytes = self.bytes(&build.estimate);
            let collected = matches!(join.partition_mode(), PartitionMode::CollectLeft);
            // Streaming partitions a collected join it cannot broadcast: it
            // shuffles both inputs by key and builds in every partition.
            let normalized = self
                .streaming_node(index)
                .is_some_and(|node| node.partitioned_join);
            if normalized {
                self.exchanges += 2;
                self.exchange_bytes += build_bytes + self.bytes(&probe.estimate);
            }
            if collected && !normalized {
                // One hash table, built on one thread (and on every worker).
                self.charge_serial(build_rows * weights.hash_build);
            } else {
                self.charge(build_rows * weights.hash_build, partitions);
            }
            self.charge(
                self.rows(&probe.estimate) * weights.hash_probe + output_rows * weights.join_output,
                partitions,
            );
            // A join that collects its build side may run partitioned when
            // distributed, its build side divided among its tasks.
            let partitioned = self
                .held
                .as_ref()
                .and_then(|view| view.distributed.stages.node(index))
                .is_some_and(|node| node.partitioned_join);
            let divides = (divides && !collected) || partitioned;
            let building = self.share(build_bytes, divides, index);
            let peak = if self.reserved_builds {
                // The pool holds the batches collected, then those and the
                // hash tables: one of every row where the build side is
                // collected whole, or one per partition of the join in each
                // task of its stage (each task runs every partition, on its
                // share of the rows), of even shares.
                let tasks = self
                    .held
                    .as_ref()
                    .and_then(|view| view.distributed.stages.node(index))
                    .map_or(1, |node| node.tasks.max(1));
                let tables = if divides {
                    partitions.max(1) * tasks
                } else {
                    1
                };
                let held = self.share(
                    build_bytes + hash_tables_bytes(build_rows, tables),
                    divides,
                    index,
                );
                build
                    .peak
                    .plus(Peak::required(building))
                    .max(probe.peak.plus(Peak::required(held)))
            } else {
                let held = self.share(build_bytes + build_rows * HASH_ENTRY_BYTES, divides, index);
                // Collecting the build side, concatenating it, then probing.
                build
                    .peak
                    .plus(Peak::required(building))
                    .max(Peak::required(held + building))
                    .max(probe.peak.plus(Peak::required(held)))
            };
            return visited(estimate, peak);
        }
        if node.downcast_ref::<NestedLoopJoinExec>().is_some()
            || node.downcast_ref::<CrossJoinExec>().is_some()
        {
            let [left, right] = children else {
                return self.other(node, estimate, below, input_rows, index, partitions);
            };
            let pairs = self.rows(&left.estimate) * self.rows(&right.estimate);
            self.charge(
                pairs * weights.nested_loop_pair + output_rows * weights.join_output,
                partitions,
            );
            // The left side is collected into one batch, on every worker
            // (the right side when a distributed plan swaps them).
            let swapped = self
                .held
                .as_ref()
                .and_then(|view| view.distributed.stages.node(index))
                .is_some_and(|node| node.swapped);
            let (build, probe) = if swapped {
                (right, left)
            } else {
                (left, right)
            };
            let held = self.share(self.bytes(&build.estimate), false, index);
            let peak = build
                .peak
                .plus(Peak::required(held))
                .max(Peak::required(2.0 * held))
                .max(probe.peak.plus(Peak::required(held)));
            return visited(estimate, peak);
        }
        if node.downcast_ref::<SortMergeJoinExec>().is_some()
            || node.downcast_ref::<SymmetricHashJoinExec>().is_some()
        {
            self.charge(
                input_rows * weights.hash_probe + output_rows * weights.join_output,
                partitions,
            );
            return visited(estimate, below);
        }
        if let Some(aggregate) = node.downcast_ref::<AggregateExec>() {
            let grouped = !aggregate.group_expr().is_empty();
            let weight = if grouped {
                weights.aggregate
            } else {
                weights.reduce
            };
            self.charge(input_rows * weight, partitions);
            // A partial aggregation emits early rather than grow; the others
            // hold every group until their input ends.
            let partial = matches!(aggregate.mode(), AggregateMode::Partial);
            let state = if grouped && !partial {
                output_rows * (row_width(&node.schema()) + GROUP_OVERHEAD_BYTES)
            } else {
                0.0
            };
            let peak = below.plus(Peak::spillable(self.share(state, divides, index)));
            return visited(estimate, peak);
        }
        if let Some(sort) = node.downcast_ref::<SortExec>() {
            let state = if sort.fetch().is_some() {
                self.charge(input_rows * weights.top_k, partitions);
                0.0
            } else {
                let per_partition = input_rows / partitions.max(1) as f64;
                let doublings = per_partition.max(2.0).log2();
                self.charge(input_rows * doublings * weights.sort, partitions);
                input_bytes
            };
            let peak = below.plus(Peak::spillable(self.share(state, divides, index)));
            return visited(estimate, peak);
        }
        if let Some(merge) = node.downcast_ref::<SortPreservingMergeExec>() {
            let merged = merge.input().output_partitioning().partition_count();
            let doublings = (merged.max(2) as f64).log2();
            self.charge_serial(input_rows * doublings * weights.merge);
            return visited(estimate, below);
        }
        if node.downcast_ref::<UnionExec>().is_some() {
            let peak = self.union_task_peak(children).unwrap_or(below);
            return self.other(node, estimate, peak, input_rows, index, partitions);
        }
        if node.downcast_ref::<BoundedWindowAggExec>().is_some() {
            self.charge(input_rows * weights.window, partitions);
            return visited(estimate, below);
        }
        if node.downcast_ref::<WindowAggExec>().is_some() {
            self.charge(input_rows * weights.window, partitions);
            // Holds each partition's rows until its input ends.
            let held = self.share(input_bytes, divides, index);
            return visited(estimate, below.plus(Peak::required(held)));
        }
        if let Some(repartition) = node.downcast_ref::<RepartitionExec>() {
            if let Partitioning::Hash(..) = repartition.partitioning() {
                self.charge(input_rows * weights.repartition, partitions);
                self.exchanges += 1;
                self.exchange_bytes += input_bytes;
            }
            return visited(estimate, below);
        }
        if node.downcast_ref::<FilterExec>().is_some() {
            self.charge(input_rows * weights.filter, partitions);
            return visited(estimate, below);
        }
        if let Some(projection) = node.downcast_ref::<ProjectionExec>() {
            let computes = projection
                .expr()
                .iter()
                .any(|projected| projected.expr.downcast_ref::<Column>().is_none());
            if computes {
                self.charge(input_rows * weights.projection, partitions);
            }
            return visited(estimate, below);
        }
        self.other(node, estimate, below, input_rows, index, partitions)
    }

    /// In a task view, the most one task of a distributed union holds. DFD
    /// runs each input in its share of the union's tasks, and an input
    /// without a share as one task inside a task of another input (see
    /// [`StagePlan`]), so a task holds the inputs it runs, not all of them.
    fn union_task_peak(&self, inputs: &[Visited]) -> Option<Peak> {
        let view = self
            .held
            .as_ref()
            .filter(|view| view.whose == Whose::Task)?;
        let stages = &view.distributed.stages;
        let mut tasks = Vec::new();
        let mut packed = Vec::new();
        for input in inputs {
            match stages.node(input.index)?.share? {
                0 => packed.push(input.peak),
                share => tasks.extend(std::iter::repeat_n(input.peak, share)),
            }
        }
        if tasks.is_empty() {
            return None;
        }
        let count = tasks.len();
        for (i, peak) in packed.into_iter().enumerate() {
            tasks[i % count] = tasks[i % count].plus(peak);
        }
        Some(tasks.into_iter().fold(Peak::default(), Peak::max))
    }

    fn other(
        &mut self,
        node: &Arc<dyn ExecutionPlan>,
        estimate: NodeEstimate,
        peak: Peak,
        input_rows: f64,
        index: usize,
        partitions: usize,
    ) -> Visited {
        // Forwarding operators cost nothing worth estimating.
        if !matches!(
            node.name(),
            "CoalescePartitionsExec"
                | "CoalesceBatchesExec"
                | "CooperativeExec"
                | "UnionExec"
                | "InterleaveExec"
                | "GlobalLimitExec"
                | "LocalLimitExec"
        ) {
            self.charge(input_rows * self.budget.weights.other, partitions);
        }
        Visited {
            estimate,
            peak,
            index,
            partitions,
            fields: node.schema().fields().len(),
            filtered: None,
        }
    }

    /// The time and memory of the walked plan, which returned `root`, on
    /// nodes whose memory pool holds `pool_bytes`.
    fn finish(&self, root: &Visited, pool_bytes: Option<f64>) -> (TimeBreakdown, MemoryEstimate) {
        let budget = self.budget;
        let workers = self.workers;
        let mut time = TimeBreakdown {
            scan: (self.parallel_scan_bytes / workers + self.serial_scan_bytes)
                / budget.scan_bytes_per_second,
            compute: self.parallel_units / workers / budget.operator_rows_per_second,
            serial: self.serial_units / budget.operator_rows_per_second,
            output: self.bytes(&root.estimate) / budget.output_bytes_per_second,
            ..Default::default()
        };
        let peak = root.peak;
        let spill_bytes = match pool_bytes {
            Some(pool) => (peak.required + peak.spillable - pool.max(peak.required)).max(0.0),
            None => 0.0,
        };
        time.spill = 2.0 * spill_bytes / budget.spill_bytes_per_second;
        if self.distributed {
            let stages = (self.exchanges + 1) as f64;
            // The members move their shares at once, on the reference nodes
            // their tasks run on.
            let nodes = self.parallel_nodes();
            if self.staged {
                // Every repartitioned byte is written once and read once.
                time.exchange = 2.0 * self.exchange_bytes / nodes / budget.storage_bytes_per_second;
                time.stages = stages * budget.scales_stage_seconds;
            } else {
                // Each worker sends (and receives) the share of its rows
                // that belongs to the others, and of every broadcast its
                // tasks read.
                let moved = self.exchange_bytes + self.broadcast_bytes;
                let sent = moved * (workers - 1.0) / (workers * nodes);
                time.exchange = sent / budget.network_bytes_per_second;
                time.stages = (stages + self.broadcasts as f64) * budget.streaming_stage_seconds;
            }
        }
        let memory = MemoryEstimate {
            required_bytes: peak.required,
            peak_bytes: peak.required + peak.spillable,
            spill_bytes,
        };
        (time, memory)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budgets_reject_unusable_values() {
        assert_eq!(ReferenceBudget::default().invalid(), None);
        let mut budget = ReferenceBudget {
            cores: 0,
            ..Default::default()
        };
        assert!(budget.invalid().unwrap().contains("cores"));
        budget.cores = 4;
        budget.network_bytes_per_second = 0.0;
        assert!(budget
            .invalid()
            .unwrap()
            .contains("network_bytes_per_second"));
        budget.network_bytes_per_second = 1.0;
        budget.weights.sort = f64::NAN;
        assert!(budget.invalid().unwrap().contains("sort"));
    }

    #[test]
    fn profiles_default_what_they_leave_out() {
        let budget: ReferenceBudget = serde_json::from_str(
            r#"{"description": "measured", "cores": 8, "weights": {"sort": 0.3}}"#,
        )
        .unwrap();
        assert_eq!(budget.cores, 8);
        assert_eq!(budget.weights.sort, 0.3);
        assert_eq!(budget.weights.filter, OperatorWeights::default().filter);
        assert_eq!(
            budget.scan_bytes_per_second,
            ReferenceBudget::default().scan_bytes_per_second
        );
        assert!(serde_json::from_str::<ReferenceBudget>(r#"{"core": 8}"#).is_err());
    }

    use std::fmt;

    use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion::common::stats::Precision;
    use datafusion::common::{JoinType, NullEquality, Statistics};
    use datafusion::execution::TaskContext;
    use datafusion::logical_expr::Operator;
    use datafusion::physical_expr::expressions::{binary, lit};
    use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;
    use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
    use datafusion::physical_plan::{
        DisplayAs, DisplayFormatType, PlanProperties, SendableRecordBatchStream,
    };

    /// A leaf of `rows` rows of one 8-byte column, which is never executed.
    #[derive(Debug)]
    struct Rows {
        schema: SchemaRef,
        rows: usize,
        properties: Arc<PlanProperties>,
    }

    /// `rows` rows in `partitions` partitions, of one column named
    /// `<name>_<tasks>`: a distributed plan scans them in `tasks` tasks.
    fn rows(name: &str, tasks: usize, rows: usize, partitions: usize) -> Arc<dyn ExecutionPlan> {
        let field = Field::new(format!("{name}_{tasks}"), DataType::Int64, false);
        let schema = Arc::new(Schema::new(vec![field]));
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            Partitioning::UnknownPartitioning(partitions),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Arc::new(Rows {
            schema,
            rows,
            properties,
        })
    }

    fn leaf_tasks(node: &dyn ExecutionPlan) -> Option<usize> {
        node.schema()
            .field(0)
            .name()
            .rsplit('_')
            .next()?
            .parse()
            .ok()
    }

    impl DisplayAs for Rows {
        fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "Rows: {}", self.rows)
        }
    }

    impl ExecutionPlan for Rows {
        fn name(&self) -> &str {
            "Rows"
        }

        fn properties(&self) -> &Arc<PlanProperties> {
            &self.properties
        }

        fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
            Vec::new()
        }

        fn with_new_children(
            self: Arc<Self>,
            _: Vec<Arc<dyn ExecutionPlan>>,
        ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
            Ok(self)
        }

        fn execute(
            &self,
            _: usize,
            _: Arc<TaskContext>,
        ) -> datafusion::common::Result<SendableRecordBatchStream> {
            unreachable!("only costed")
        }

        fn partition_statistics(
            &self,
            _: Option<usize>,
        ) -> datafusion::common::Result<Arc<Statistics>> {
            let mut statistics = Statistics::new_unknown(&self.schema);
            statistics.num_rows = Precision::Exact(self.rows);
            Ok(Arc::new(statistics))
        }
    }

    fn key(plan: &Arc<dyn ExecutionPlan>) -> Arc<dyn PhysicalExpr> {
        Arc::new(Column::new(plan.schema().field(0).name(), 0))
    }

    fn shuffle(input: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        let key = key(&input);
        Arc::new(RepartitionExec::try_new(input, Partitioning::Hash(vec![key], 8)).unwrap())
    }

    fn join(
        build: Arc<dyn ExecutionPlan>,
        probe: Arc<dyn ExecutionPlan>,
        join_type: JoinType,
        mode: PartitionMode,
    ) -> Arc<dyn ExecutionPlan> {
        let on = vec![(key(&build), key(&probe))];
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

    fn coalesce(input: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        Arc::new(CoalescePartitionsExec::new(input))
    }

    /// Two partitioned joins, every scan in `tasks` tasks. The first builds
    /// 8M rows (64 MB of batches; the single-node reference holds 192 MB
    /// with its table, and 64 MB more while it concatenates them) and keeps
    /// the probe rows of 4M that pass a guessed filter and match (a semi
    /// join); the second builds those. Streaming, the first join's table is
    /// live while the second builds; staged, the first join's stage has
    /// committed by then.
    fn joins(tasks: usize) -> Arc<dyn ExecutionPlan> {
        let probe = rows("b", tasks, 4_000_000, 4);
        let positive = binary(key(&probe), Operator::Gt, lit(0i64), &probe.schema()).unwrap();
        let probe: Arc<dyn ExecutionPlan> = Arc::new(FilterExec::try_new(positive, probe).unwrap());
        let first = join(
            shuffle(rows("a", tasks, 8_000_000, 4)),
            shuffle(probe),
            JoinType::RightSemi,
            PartitionMode::Partitioned,
        );
        let second = join(
            shuffle(first),
            shuffle(rows("c", tasks, 8_000_000, 4)),
            JoinType::Inner,
            PartitionMode::Partitioned,
        );
        coalesce(second)
    }

    /// Distribution settings whose buffers are a byte or nothing.
    fn unbuffered() -> StageShape {
        StageShape {
            connection_buffer_bytes: 1,
            attempt_buffer_bytes: 0,
            batch_rows: 0,
            ..Default::default()
        }
    }

    fn distributed(
        plan: &Arc<dyn ExecutionPlan>,
        execution: Execution,
        shape: &StageShape,
        pool: Option<f64>,
    ) -> ModeCost {
        distributed_on(plan, execution, shape, pool, None)
    }

    /// [`distributed`] on members whose CPUs `cpus` spreads tasks over.
    fn distributed_on(
        plan: &Arc<dyn ExecutionPlan>,
        execution: Execution,
        shape: &StageShape,
        pool: Option<f64>,
        cpus: Option<&CpuSpread>,
    ) -> ModeCost {
        let stages = StagePlan::with_leaf_tasks(plan, shape, execution.workers(), &leaf_tasks);
        let distributed = Distributed::new(stages, shape, execution, None);
        PlanCost::of(plan).mode_in(
            &ReferenceBudget::default(),
            execution,
            Some(&distributed),
            pool,
            cpus,
        )
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1024.0
    }

    #[test]
    fn hash_tables_reserve_a_power_of_two_of_buckets() {
        // 1,000 rows: 1,142 buckets round up to 2,048 of 17 bytes.
        assert_eq!(hash_tables_bytes(1_000.0, 1), 2_048.0 * 17.0);
        // Seven rows fill eight buckets.
        assert_eq!(hash_tables_bytes(7.0, 1), 8.0 * 17.0);
        // 15 million rows in 16 tables of 937,500: 1,071,428 buckets round
        // up to 2^21 in each (TPC-H Q5's customer build at scale factor
        // 100, of which DataFusion reserved 812 MB with its batches).
        assert_eq!(hash_tables_bytes(15e6, 16), 16.0 * 2_097_152.0 * 17.0);
        assert_eq!(hash_tables_bytes(0.0, 16), 0.0);
    }

    #[test]
    fn one_node_reserves_build_batches_and_tables_without_the_copy() {
        let budget = ReferenceBudget::default();
        let collected = join(
            rows("a", 1, 1_000_000, 1),
            rows("b", 1, 2_000_000, 1),
            JoinType::Inner,
            PartitionMode::CollectLeft,
        );
        let single = PlanCost::of(&collected).mode(&budget, Execution::Single, None);
        // The reference holds the build side twice while it is concatenated,
        // and 16 bytes a row for its table.
        let bytes = (single.memory.required_bytes - 16.0 * 1e6) / 2.0;
        assert!(bytes > 0.0, "{single:?}");
        // The pool reserves the batches and one table, not the copy.
        let reserved = single.reserved_memory.unwrap();
        assert!(
            close(reserved.required_bytes, bytes + hash_tables_bytes(1e6, 1)),
            "{reserved:?} {bytes}"
        );
        // A partitioned join reserves a table per partition.
        let partitioned = join(
            shuffle(rows("a", 1, 1_000_000, 1)),
            shuffle(rows("b", 1, 2_000_000, 1)),
            JoinType::Inner,
            PartitionMode::Partitioned,
        );
        let single = PlanCost::of(&partitioned).mode(&budget, Execution::Single, None);
        let reserved = single.reserved_memory.unwrap();
        assert!(
            close(reserved.required_bytes, bytes + hash_tables_bytes(1e6, 8)),
            "{reserved:?} {bytes}"
        );
        // Distributed modes have no such estimate.
        let streaming =
            PlanCost::of(&partitioned).mode(&budget, Execution::Streaming { workers: 2 }, None);
        assert_eq!(streaming.reserved_memory, None);
    }

    #[test]
    fn streaming_holds_every_stage_and_staged_one_task_at_a_time() {
        let plan = joins(2);
        let budget = ReferenceBudget::default();
        let single = PlanCost::of(&plan).mode(&budget, Execution::Single, None);
        let shape = unbuffered();
        let streaming = distributed(&plan, Execution::Streaming { workers: 2 }, &shape, None);
        let held = streaming.stages.clone().unwrap();
        // Every stage runs two tasks, one on each member, holding half of
        // its state: half of what one node's pool reserves (each task
        // builds its eight partitions' tables, of half the rows each).
        let half = single.reserved_memory.unwrap().required_bytes / 2.0;
        assert!(close(held.member.required_bytes, half), "{held:?} {half}");
        assert!(close(held.owner.required_bytes, half), "{held:?} {half}");
        assert_eq!(held.tasks_at_once, 0);
        assert_eq!(held.stages.len(), 5, "{held:?}");
        assert_eq!(
            streaming.memory.required_bytes,
            held.owner.required_bytes.max(held.member.required_bytes)
        );

        // Staged, a member runs one task at a time, and the first join's
        // table is gone before the second builds.
        let staged = distributed(&plan, Execution::Staged { workers: 2 }, &shape, None);
        let held = staged.stages.clone().unwrap();
        assert_eq!(held.tasks_at_once, 1);
        let largest = held
            .stages
            .iter()
            .map(|stage| stage.task_required_bytes)
            .fold(0.0, f64::max);
        assert_eq!(held.member.required_bytes, largest);
        assert!(
            held.member.required_bytes < streaming.memory.required_bytes - 1e6,
            "{held:?} {streaming:?}"
        );
        // The owner also runs the head stage, with the stages' manifests.
        assert!(held.owner.required_bytes >= held.member.required_bytes);

        // Two slots per member: two tasks at once, of one stage or of
        // stages that do not read each other.
        let two = StageShape {
            staged_slots: 4,
            ..shape
        };
        let wider = distributed(&plan, Execution::Staged { workers: 2 }, &two, None);
        let wider = wider.stages.unwrap();
        assert_eq!(wider.tasks_at_once, 2);
        assert!(
            close(wider.member.required_bytes, 2.0 * largest),
            "{wider:?}"
        );

        // Estimates at the ends of the range bracket the expected one. The
        // filter is guessed: the second join's build side is uncertain, so
        // the streaming peak, which holds both joins, is.
        let views: [fn(&StageMemory) -> MemoryEstimate; 2] = [|m| m.owner, |m| m.member];
        for cost in [&streaming, &staged] {
            let (low, expected, high) = (
                cost.low_stages.as_ref().unwrap(),
                cost.stages.as_ref().unwrap(),
                cost.high_stages.as_ref().unwrap(),
            );
            for view in views {
                assert!(view(low).peak_bytes <= view(expected).peak_bytes);
                assert!(view(expected).peak_bytes <= view(high).peak_bytes);
            }
        }
        assert!(streaming.low_memory.peak_bytes < streaming.high_memory.peak_bytes);

        // The single node's estimate does not depend on any of this.
        assert_eq!(
            PlanCost::of(&plan).mode(&budget, Execution::Single, None),
            single
        );
        assert!(single.stages.is_none());
    }

    #[test]
    fn staged_stages_report_what_they_write() {
        let plan = joins(2);
        let shape = StageShape::default();
        let staged = distributed(&plan, Execution::Staged { workers: 2 }, &shape, None);
        let held = staged.stages.clone().unwrap();
        let committed = held.committed.unwrap();
        let mut manifests = 0.0;
        let mut written = 0.0;
        for stage in &held.stages {
            let output = stage.output.unwrap();
            if stage.boundary == Boundary::Shuffle {
                // A task writes the repartition's 8 partitions for each of
                // the 2 tasks that read them.
                assert_eq!(output.partitions, 16, "{stage:?}");
            }
            // The rows' 8-byte values, and frames' headers: each holds a
            // batch of 8192 rows, but a task's last of each partition. The
            // inner join's rows, which the last stage gathers, hold a key
            // from each side; the other stages' rows one key.
            let fields = if stage.boundary == Boundary::Coalesce {
                2.0
            } else {
                1.0
            };
            let values = 8.0 * fields * output.rows;
            assert!(output.bytes >= values, "{stage:?}");
            let frames = (output.rows / 8192.0).ceil()
                + (stage.tasks as f64 * output.partitions as f64).min(output.rows);
            let frame = FRAME_BYTES + fields * FRAME_FIELD_BYTES;
            assert!(
                close(output.bytes, values + frames * frame + 32.0),
                "{stage:?}"
            );
            assert_eq!(output.task_bytes, output.bytes / stage.tasks as f64);
            written += output.bytes;
            manifests += stage.tasks as f64
                * (MANIFEST_TASK_BYTES + output.partitions as f64 * MANIFEST_PARTITION_BYTES);
        }
        assert!(close(committed.bytes, written + manifests), "{committed:?}");
        let largest = held
            .stages
            .iter()
            .max_by(|a, b| {
                let (a, b) = (a.output.unwrap(), b.output.unwrap());
                a.task_bytes.total_cmp(&b.task_bytes)
            })
            .unwrap();
        assert_eq!(committed.task_stage, largest.stage);
        assert_eq!(
            committed.task_bytes,
            largest.output.unwrap().task_bytes,
            "{committed:?}"
        );
        assert_eq!(committed.partitions, 16);
        // The ends of the range bracket it.
        let (low, high) = (
            staged.low_stages.unwrap().committed.unwrap(),
            staged.high_stages.unwrap().committed.unwrap(),
        );
        assert!(low.bytes <= committed.bytes && committed.bytes <= high.bytes);
        assert!(low.bytes < high.bytes, "the filter's rows are guessed");

        // A task's upload holds the metadata of every partition it writes.
        let unbuffered = distributed(
            &plan,
            Execution::Staged { workers: 2 },
            &StageShape {
                attempt_buffer_bytes: 0,
                ..shape
            },
            None,
        );
        let first = &unbuffered.stages.unwrap().stages[0];
        assert!(first.task_required_bytes >= 16.0 * PARTITION_METADATA_BYTES);

        // Streaming writes nothing.
        let streaming = distributed(&plan, Execution::Streaming { workers: 2 }, &shape, None);
        let streaming = streaming.stages.unwrap();
        assert!(streaming.committed.is_none());
        assert!(streaming.stages.iter().all(|stage| stage.output.is_none()));
    }

    /// The bytes a frame adds to its rows' values are about what the
    /// encoder writes for a frame of one row, and never less.
    #[test]
    fn frame_headers_cost_about_what_the_encoder_writes() {
        use arrow_ipc::writer::{IpcWriteOptions, StreamWriter};
        use arrow_ipc::CompressionType;
        use datafusion::arrow::array::{
            ArrayRef, Date32Array, Float64Array, Int64Array, StringArray,
        };
        use datafusion::arrow::record_batch::RecordBatch;

        let schema = Arc::new(Schema::new(vec![
            Field::new("l_orderkey", DataType::Int64, false),
            Field::new("l_shipmode", DataType::Utf8, true),
            Field::new("l_extendedprice", DataType::Float64, true),
            Field::new("l_shipdate", DataType::Date32, true),
        ]));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(StringArray::from(vec![Some("TRUCK")])),
            Arc::new(Float64Array::from(vec![Some(1.5)])),
            Arc::new(Date32Array::from(vec![Some(9000)])),
        ];
        let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
        for compression in [None, Some(CompressionType::LZ4_FRAME)] {
            let options = IpcWriteOptions::default()
                .try_with_compression(compression)
                .unwrap();
            let mut encoded = Vec::new();
            let mut writer =
                StreamWriter::try_new_with_options(&mut encoded, &schema, options).unwrap();
            writer.write(&batch).unwrap();
            writer.finish().unwrap();
            drop(writer);
            // With its 80-byte index entry (`scales::indexed`).
            let actual = encoded.len() as f64 + 80.0;
            let estimated = FRAME_BYTES + 4.0 * FRAME_FIELD_BYTES;
            assert!(
                actual <= estimated && estimated <= 2.0 * actual,
                "{compression:?}: {actual} written, {estimated} estimated"
            );
        }
    }

    #[test]
    fn members_hold_the_tasks_they_run() {
        let budget = ReferenceBudget::default();
        let shape = unbuffered();
        let single = PlanCost::of(&joins(2)).mode(&budget, Execution::Single, None);
        let reserved = single.reserved_memory.unwrap();
        let half = reserved.required_bytes / 2.0;
        // Two tasks per stage on four members: a member runs at most one,
        // so it holds half of each stage's state, not a quarter.
        let four = distributed(&joins(2), Execution::Streaming { workers: 4 }, &shape, None);
        let held = four.stages.unwrap();
        assert!(close(held.member.required_bytes, half), "{held:?} {half}");
        // Four tasks per stage on two members: two each, of a quarter.
        let wide = StageShape {
            max_tasks_per_stage: 4,
            ..shape
        };
        let four = distributed(&joins(4), Execution::Streaming { workers: 2 }, &wide, None);
        let held = four.stages.unwrap();
        assert!(close(held.member.required_bytes, half), "{held:?} {half}");
        assert!(held.stages.iter().all(|stage| stage.tasks == 4));
        // Scans of one task each: every boundary joins its one-task stages,
        // nothing is distributed, and the owner holds what one node's pool
        // reserves.
        let one = distributed(&joins(1), Execution::Streaming { workers: 2 }, &shape, None);
        let held = one.stages.unwrap();
        assert_eq!(held.owner, reserved);
        assert_eq!(held.member, MemoryEstimate::default());
        assert!(held.stages.is_empty());
        assert_eq!(one.memory, reserved);
    }

    #[test]
    fn builds_collected_whole_are_held_by_every_task() {
        // An inner join collecting 1M build rows, probed by a scan of two
        // tasks: the build side is broadcast and every task builds it all.
        let plan = coalesce(join(
            coalesce(rows("d", 1, 1_000_000, 2)),
            rows("f", 2, 8_000_000, 4),
            JoinType::Inner,
            PartitionMode::CollectLeft,
        ));
        let budget = ReferenceBudget::default();
        let single = PlanCost::of(&plan).mode(&budget, Execution::Single, None);
        let reserved = single.reserved_memory.unwrap();
        let shape = unbuffered();
        let streaming = distributed(&plan, Execution::Streaming { workers: 2 }, &shape, None);
        let held = streaming.stages.unwrap();
        assert_eq!(held.stages.len(), 2, "{held:?}");
        assert_eq!(held.stages[0].boundary, Boundary::Broadcast);
        assert!(
            close(held.member.required_bytes, reserved.required_bytes),
            "{held:?} {reserved:?}"
        );
        assert!(held.owner.required_bytes >= held.member.required_bytes);
        // Without broadcasts the join runs in one task with its inputs: on
        // the owner, as on one node.
        let off = StageShape {
            broadcast_joins: false,
            ..shape
        };
        let one = distributed(&plan, Execution::Streaming { workers: 2 }, &off, None);
        assert_eq!(one.memory, reserved);
        assert_eq!(one.stages.unwrap().member, MemoryEstimate::default());
    }

    #[test]
    fn tasks_hold_their_builds_as_their_pools_reserve_them() {
        let shape = unbuffered();
        let streaming = Execution::Streaming { workers: 2 };
        let member = |plan: &Arc<dyn ExecutionPlan>| {
            distributed(plan, streaming, &shape, None)
                .stages
                .unwrap()
                .member
                .required_bytes
        };
        // A partitioned join of 8M build rows (64 MB of batches) in two
        // tasks of eight partitions: each task builds eight tables of 500K
        // rows, 2^20 buckets of 17 bytes each, on half of the batches,
        // without concatenating them.
        let partitioned = coalesce(join(
            shuffle(rows("a", 2, 8_000_000, 4)),
            shuffle(rows("b", 2, 1000, 4)),
            JoinType::Inner,
            PartitionMode::Partitioned,
        ));
        let tables = hash_tables_bytes(8e6, 16);
        assert_eq!(tables, 16.0 * 1_048_576.0 * 17.0);
        let expected = (64e6 + tables) / 2.0;
        let held = member(&partitioned);
        assert!(close(held, expected), "{held} {expected}");
        // A broadcast of 1M build rows (8 MB) from one task: every task
        // builds one table of all of them.
        let collected = |build_tasks: usize, join_type: JoinType| {
            coalesce(join(
                coalesce(rows("d", build_tasks, 1_000_000, 2)),
                rows("f", 2, 8_000_000, 4),
                join_type,
                PartitionMode::CollectLeft,
            ))
        };
        let whole = member(&collected(1, JoinType::Inner));
        let expected = 8e6 + hash_tables_bytes(1e6, 1);
        assert!(close(whole, expected), "{whole} {expected}");
        // A collected join that streaming partitions (it emits unmatched
        // build rows) divides its tables among the tasks instead.
        let divided = member(&collected(2, JoinType::Left));
        assert!(divided < whole / 1.5, "{divided} {whole}");
        // The single-node reference's rule (16 bytes a row and a
        // concatenated copy) is not what a task holds.
        let budget = ReferenceBudget::default();
        let reference = PlanCost::of(&partitioned).mode(&budget, Execution::Single, None);
        assert!(
            !close(held, reference.memory.required_bytes / 2.0),
            "{held} {reference:?}"
        );
    }

    /// `a` within a millionth of `b`.
    fn nearly(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-6 * a.abs().max(b.abs())
    }

    #[test]
    fn streaming_sends_a_broadcast_to_every_task_that_reads_it() {
        // An inner join collecting 1M build rows, probed by a scan of
        // `tasks` tasks on four members: every probing task receives the
        // whole build side, which is the plan's only exchange.
        let plan = |tasks: usize| {
            coalesce(join(
                coalesce(rows("d", 1, 1_000_000, 2)),
                rows("f", tasks, 8_000_000, 4),
                JoinType::Inner,
                PartitionMode::CollectLeft,
            ))
        };
        let budget = ReferenceBudget::default();
        let shape = unbuffered();
        let single = PlanCost::of(&plan(4)).mode(&budget, Execution::Single, None);
        assert_eq!(single.breakdown.exchange, 0.0);
        let streaming = Execution::Streaming { workers: 4 };
        let two = distributed(&plan(2), streaming, &shape, None);
        let four = distributed(&plan(4), streaming, &shape, None);
        assert_eq!(
            four.stages.as_ref().unwrap().stages[0].boundary,
            Boundary::Broadcast
        );
        assert!(two.breakdown.exchange > 0.0, "{two:?}");
        assert!(
            nearly(four.breakdown.exchange, 2.0 * two.breakdown.exchange),
            "{four:?} {two:?}"
        );
        // The broadcast's stage, beside the head.
        assert!(nearly(
            four.breakdown.stages,
            2.0 * budget.streaming_stage_seconds
        ));
        // Staged executions price their exchanges as before.
        let staged = distributed(&plan(4), Execution::Staged { workers: 4 }, &shape, None);
        assert_eq!(staged.breakdown.exchange, 0.0);
    }

    #[test]
    fn streaming_partitions_a_collected_join_it_cannot_broadcast() {
        // A left join collecting its 1M build rows emits the build rows no
        // probe row matched, so DataFusion Distributed cannot broadcast
        // them: it shuffles both inputs by key, and every task builds its
        // partitions in parallel. An inner join broadcasts the same rows.
        let plan = |join_type: JoinType| {
            coalesce(join(
                coalesce(rows("d", 2, 1_000_000, 2)),
                rows("f", 2, 8_000_000, 4),
                join_type,
                PartitionMode::CollectLeft,
            ))
        };
        let shape = unbuffered();
        let streaming = Execution::Streaming { workers: 2 };
        let left = distributed(&plan(JoinType::Left), streaming, &shape, None);
        let inner = distributed(&plan(JoinType::Inner), streaming, &shape, None);
        let boundaries: Vec<Boundary> = left.stages.as_ref().unwrap().stages[..2]
            .iter()
            .map(|stage| stage.boundary)
            .collect();
        assert_eq!(boundaries, vec![Boundary::Shuffle, Boundary::Shuffle]);
        // Both inputs move: more than the build side sent to each task.
        assert!(
            left.breakdown.exchange > inner.breakdown.exchange,
            "{left:?} {inner:?}"
        );
        // Built in parallel rather than on one thread.
        assert!(
            left.breakdown.serial < inner.breakdown.serial,
            "{left:?} {inner:?}"
        );
        // A stage for each shuffle, beside the head.
        let budget = ReferenceBudget::default();
        assert!(nearly(
            left.breakdown.stages,
            3.0 * budget.streaming_stage_seconds
        ));
        // Staged executions price their exchanges as before.
        let staged = distributed(
            &plan(JoinType::Left),
            Execution::Staged { workers: 2 },
            &shape,
            None,
        );
        assert_eq!(staged.breakdown.exchange, 0.0);
    }

    #[test]
    fn the_head_reads_a_root_of_several_partitions() {
        // A partitioned join of two tasks per stage on two members whose
        // eight partitions are the routed root: DFD coalesces them into the
        // head, which reads both join tasks, as when the plan coalesces them.
        let joined = join(
            shuffle(rows("a", 2, 1, 4)),
            shuffle(rows("b", 2, 1000, 4)),
            JoinType::Inner,
            PartitionMode::Partitioned,
        );
        assert_eq!(joined.output_partitioning().partition_count(), 8);
        let mib = 1024.0 * 1024.0;
        let held = |plan: &Arc<dyn ExecutionPlan>, shape: &StageShape, execution| {
            distributed(plan, execution, shape, None).stages.unwrap()
        };
        let streaming = Execution::Streaming { workers: 2 };
        let buffered = StageShape {
            connection_buffer_bytes: 64 * 1024 * 1024,
            ..unbuffered()
        };
        let bare = held(&joined, &unbuffered(), streaming);
        let full = held(&joined, &buffered, streaming);
        assert!(
            close(
                full.owner.required_bytes - bare.owner.required_bytes,
                4.0 * 64.0 * mib
            ),
            "{full:?} {bare:?}"
        );
        assert_eq!(
            full,
            held(&coalesce(Arc::clone(&joined)), &buffered, streaming)
        );
        // Staged, the join's stage below the head holds its tasks' state.
        let staged = held(&joined, &unbuffered(), Execution::Staged { workers: 2 });
        let top = staged.stages.last().unwrap();
        assert_eq!((top.boundary, top.tasks), (Boundary::Coalesce, 2));
        assert!(top.task_required_bytes > 0.0, "{staged:?}");
        assert!(staged.member.required_bytes >= top.task_required_bytes);
    }

    #[test]
    fn a_member_runs_each_stage_s_task_beside_tasks_that_can_run_with_it() {
        use super::super::stages::Stage;

        let stage = |id: usize, tasks: usize, inputs: &[usize]| Stage {
            id,
            boundary: Some(Boundary::Shuffle),
            tasks,
            inputs: inputs.to_vec(),
        };
        let gib = 1024.0 * 1024.0 * 1024.0;
        // Stages 0 and 1 read nothing; stage 2 reads both.
        let plan = StagePlan {
            stages: vec![
                stage(0, 4, &[]),
                stage(1, 4, &[]),
                stage(2, 4, &[0, 1]),
                stage(3, 1, &[2]),
            ],
            nodes: Vec::new(),
        };
        let peaks = [
            Peak::required(gib),
            Peak::spillable(2.0 * gib),
            Peak::required(gib / 2.0),
        ];
        let lanes = |peak: Peak| (peak.required, peak.spillable);
        // One task at a time: each stage's own task, though another holds
        // more.
        assert_eq!(lanes(at_once(&plan, &peaks, 0, 1, Peak::total)), (gib, 0.0));
        // Two at once: stage 0's task beside stage 1's, which does not read
        // it; stage 2's only beside another of its own.
        assert_eq!(
            lanes(at_once(&plan, &peaks, 0, 2, Peak::total)),
            (gib, 2.0 * gib)
        );
        assert_eq!(lanes(at_once(&plan, &peaks, 2, 2, Peak::total)), (gib, 0.0));
        // Ranked by what cannot spill, stage 0's second task goes first.
        assert_eq!(
            lanes(at_once(&plan, &peaks, 0, 2, |peak: Peak| peak.required)),
            (2.0 * gib, 0.0)
        );

        // Stage 1 of one task reads stage 2; stage 0 reads neither. Three
        // at once with one of stage 0: stage 1's task, then not stage 2's,
        // which stage 1 reads, but another of stage 0's.
        let plan = StagePlan {
            stages: vec![
                stage(0, 4, &[]),
                stage(1, 1, &[2]),
                stage(2, 4, &[]),
                stage(3, 1, &[0, 1]),
            ],
            nodes: Vec::new(),
        };
        let peaks = [
            Peak::required(1.0),
            Peak::required(4.0 * gib),
            Peak::required(3.0 * gib),
        ];
        assert_eq!(
            lanes(at_once(&plan, &peaks, 0, 3, Peak::total)),
            (2.0 + 4.0 * gib, 0.0)
        );
    }

    #[test]
    fn union_inputs_hold_their_state_in_their_share_of_tasks() {
        // A join of scans of two tasks beside a join of scans of six on
        // eight members: the union runs 8 tasks, 2 for the first join and 6
        // for the second, so the first join's build side divides among 2.
        let first = join(
            shuffle(rows("a", 2, 8_000_000, 4)),
            shuffle(rows("b", 2, 1000, 4)),
            JoinType::Inner,
            PartitionMode::Partitioned,
        );
        let second = join(
            shuffle(rows("c", 6, 1000, 4)),
            shuffle(rows("d", 6, 1000, 4)),
            JoinType::Inner,
            PartitionMode::Partitioned,
        );
        let union = UnionExec::try_new(vec![Arc::clone(&first), second]).unwrap();
        let staged = Execution::Staged { workers: 8 };
        let held = distributed(&union, staged, &unbuffered(), None)
            .stages
            .unwrap();
        let top = held.stages.last().unwrap();
        assert_eq!(top.tasks, 8, "{held:?}");
        // One task of the union holds one task of the first join, as the
        // join's own two tasks do (each also keeps a little per output
        // partition, of which the union has twice the join's).
        let alone = distributed(&coalesce(first), staged, &unbuffered(), None)
            .stages
            .unwrap();
        let own = alone.stages.last().unwrap();
        assert_eq!(own.tasks, 2, "{alone:?}");
        let (union_task, join_task) = (top.task_required_bytes, own.task_required_bytes);
        assert!(
            (union_task - join_task).abs() < join_task / 1000.0,
            "{held:?} {alone:?}"
        );
        assert!(join_task > 64.0 * 1024.0 * 1024.0 / 2.0, "{alone:?}");
    }

    #[test]
    fn exchange_buffers_are_held_while_their_input_is_read() {
        // One partitioned join of two tasks per stage on two members, with
        // a build side of one row: buffers are nearly all it holds.
        let plan = coalesce(join(
            shuffle(rows("a", 2, 1, 4)),
            shuffle(rows("b", 2, 1000, 4)),
            JoinType::Inner,
            PartitionMode::Partitioned,
        ));
        let mib = 1024.0 * 1024.0;
        let streaming = |shape: &StageShape, query: Option<f64>| {
            let execution = Execution::Streaming { workers: 2 };
            let stages = StagePlan::with_leaf_tasks(&plan, shape, 2, &leaf_tasks);
            let distributed = Distributed::new(stages, shape, execution, query);
            let budget = ReferenceBudget::default();
            let cost =
                PlanCost::of(&plan).mode_in(&budget, execution, Some(&distributed), None, None);
            let held = cost.stages.unwrap();
            (held.owner.required_bytes, held.member.required_bytes)
        };
        let (owner, member) = streaming(&unbuffered(), None);
        // A member's join task reads two producers on each side, one side at
        // a time; the owner's also sends its output to the head stage, which
        // reads both join tasks at once.
        let buffered = StageShape {
            connection_buffer_bytes: 64 * 1024 * 1024,
            ..unbuffered()
        };
        let (full_owner, full_member) = streaming(&buffered, None);
        assert!(
            close(full_member - member, 2.0 * 64.0 * mib),
            "{full_member} {member}"
        );
        assert!(
            close(full_owner - owner, 4.0 * 64.0 * mib),
            "{full_owner} {owner}"
        );
        // A query limit of 160 MiB caps each connection at 10 MiB.
        let (limited_owner, limited_member) = streaming(&buffered, Some(160.0 * mib));
        assert!(
            close(limited_member - member, 2.0 * 10.0 * mib),
            "{limited_member}"
        );
        assert!(
            close(limited_owner - owner, 4.0 * 10.0 * mib),
            "{limited_owner}"
        );

        // Staged tasks reserve uploads for their outputs instead.
        let staged = |shape: &StageShape| {
            let cost = distributed(&plan, Execution::Staged { workers: 2 }, shape, None);
            cost.stages.unwrap()
        };
        let bare = staged(&unbuffered());
        let uploads = StageShape {
            attempt_buffer_bytes: 16 * 1024 * 1024,
            ..unbuffered()
        };
        let with = staged(&uploads);
        assert_eq!(with.stages.len(), 3);
        for (a, b) in with.stages.iter().zip(&bare.stages) {
            assert!(close(
                a.task_required_bytes - b.task_required_bytes,
                16.0 * mib
            ));
        }
        assert!(close(
            with.member.required_bytes - bare.member.required_bytes,
            16.0 * mib
        ));
    }

    #[test]
    fn distributed_work_divides_among_the_tasks_of_its_stages() {
        let shape = StageShape::default();
        let time = |plan: &Arc<dyn ExecutionPlan>, workers| {
            distributed(plan, Execution::Streaming { workers }, &shape, None).breakdown
        };
        // Inputs that ask for two tasks run in two tasks, and so do the
        // stages that read them, however many members are ready: two more
        // members take none of their work.
        let two = joins(2);
        let (on_two, on_four) = (time(&two, 2), time(&two, 4));
        assert!(on_two.compute > 0.0);
        assert_eq!(on_four.compute, on_two.compute, "{on_four:?} {on_two:?}");
        assert_eq!(on_four.serial, on_two.serial);
        // Inputs that ask for four divide among four members, and among two
        // when only two are ready.
        let four = joins(4);
        let (on_two, on_four) = (time(&four, 2), time(&four, 4));
        assert!(
            on_four.compute < 0.75 * on_two.compute,
            "{on_four:?} {on_two:?}"
        );
        // One task (a stage cap of one) takes all of the work of a stage.
        let one = StageShape {
            max_tasks_per_stage: 1,
            ..shape
        };
        let capped = distributed(&four, Execution::Streaming { workers: 4 }, &one, None);
        let single = PlanCost::of(&four).mode(&ReferenceBudget::default(), Execution::Single, None);
        assert_eq!(
            capped.breakdown.compute, single.breakdown.compute,
            "{capped:?}"
        );
    }

    #[test]
    fn members_that_share_cpus_divide_work_among_the_nodes_they_have() {
        use crate::resources::{CpuGroup, CpuShare};
        let member = |host: u64, pool: u64| {
            Some(CpuShare {
                millicpus: 15_000,
                host: CpuGroup {
                    id: host,
                    millicpus: 96_000,
                },
                pool: CpuGroup {
                    id: pool,
                    millicpus: 15_000,
                },
            })
        };
        // Four members of one container's 15-CPU quota, and two containers
        // of two members each (placed A A B B).
        let one = CpuSpread::of(&[member(1, 7); 4]).unwrap();
        let two = CpuSpread::of(&[member(1, 7), member(1, 7), member(2, 8), member(2, 8)]).unwrap();
        let plan = joins(4);
        let shape = StageShape::default();
        let budget = ReferenceBudget::default();
        let cost = PlanCost::of(&plan);
        let single = cost.mode(&budget, Execution::Single, None);
        for execution in [
            Execution::Streaming { workers: 4 },
            Execution::Staged { workers: 4 },
        ] {
            // Without a spread, every member is a reference node.
            assert_eq!(
                cost.mode_on(&budget, execution, &shape, None, None, None),
                cost.mode_with(&budget, execution, &shape, None, None)
            );
            let apart = distributed(&plan, execution, &shape, None);
            // On one node's CPUs, the members compute as one node, and
            // move their shares of the exchanges on it.
            let shared = distributed_on(&plan, execution, &shape, None, Some(&one));
            assert_eq!(
                shared.breakdown.compute, single.breakdown.compute,
                "{shared:?}"
            );
            assert!(apart.breakdown.compute < shared.breakdown.compute);
            assert!(apart.breakdown.exchange > 0.0);
            assert_eq!(shared.breakdown.exchange, 4.0 * apart.breakdown.exchange);
            assert_eq!(shared.breakdown.stages, apart.breakdown.stages);
            assert!(shared.seconds > single.seconds, "{shared:?} {single:?}");
            assert!(shared.seconds > apart.seconds);
            // On two nodes' CPUs, four tasks run on two.
            let halved = distributed_on(&plan, execution, &shape, None, Some(&two));
            assert!(apart.breakdown.compute < halved.breakdown.compute);
            assert!(halved.breakdown.compute < shared.breakdown.compute);
            assert_eq!(halved.breakdown.exchange, 2.0 * apart.breakdown.exchange);
            // What the members hold does not depend on their CPUs.
            assert_eq!(shared.memory, apart.memory);
            assert_eq!(shared.stages, apart.stages);
        }
    }
}
