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
//! Distributed modes divide scans and parallel compute among the workers,
//! keep serial work and output on the owner, and add moving the bytes of
//! every hash repartition between workers (over the network for streaming;
//! for staged execution, written to and read back from intermediate
//! storage) and an overhead per stage. Every node's row estimate has a
//! log-normal spread; evaluating the plan with every estimate at the low or
//! the high end of its range bounds the plausible time and memory.

use std::sync::Arc;

use datafusion::physical_expr::expressions::Column;
use datafusion::physical_plan::aggregates::{AggregateExec, AggregateMode};
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::{
    CrossJoinExec, HashJoinExec, NestedLoopJoinExec, PartitionMode, SortMergeJoinExec,
    SymmetricHashJoinExec,
};
use datafusion::physical_plan::projection::ProjectionExec;
use datafusion::physical_plan::repartition::RepartitionExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::sorts::sort_preserving_merge::SortPreservingMergeExec;
use datafusion::physical_plan::windows::{BoundedWindowAggExec, WindowAggExec};
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties, Partitioning};

use super::estimate::{estimate_node, row_width, Basis, NodeEstimate};
use crate::source::LanceScanExec;

/// Bytes a hash table spends per build row besides the row itself.
const HASH_ENTRY_BYTES: f64 = 16.0;
/// Bytes an aggregation spends per group besides the group's values.
const GROUP_OVERHEAD_BYTES: f64 = 32.0;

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
    /// whose memory pool holds `pool_bytes` (unbounded when `None`).
    pub fn mode(
        &self,
        budget: &ReferenceBudget,
        execution: Execution,
        pool_bytes: Option<f64>,
    ) -> ModeCost {
        let evaluate = |z: f64| {
            let mut walk = Walk::new(budget, execution, z);
            let root = walk.node(&self.plan);
            walk.finish(&root, pool_bytes)
        };
        let (breakdown, memory) = evaluate(0.0);
        let (low, low_memory) = evaluate(-1.0);
        let (high, high_memory) = evaluate(1.0);
        ModeCost {
            seconds: breakdown.total(),
            low_seconds: low.total(),
            high_seconds: high.total(),
            breakdown,
            memory,
            low_memory,
            high_memory,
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
}

impl Peak {
    fn plus(self, other: Peak) -> Peak {
        Peak {
            required: self.required + other.required,
            spillable: self.spillable + other.spillable,
        }
    }

    fn max(self, other: Peak) -> Peak {
        Peak {
            required: self.required.max(other.required),
            spillable: self.spillable.max(other.spillable),
        }
    }

    fn required(bytes: f64) -> Peak {
        Peak {
            required: bytes,
            spillable: 0.0,
        }
    }

    fn spillable(bytes: f64) -> Peak {
        Peak {
            required: 0.0,
            spillable: bytes,
        }
    }
}

struct Visited {
    estimate: NodeEstimate,
    peak: Peak,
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
    /// the weight).
    parallel_units: f64,
    serial_units: f64,
    parallel_scan_bytes: f64,
    serial_scan_bytes: f64,
    stored_scan_bytes: f64,
    exchange_bytes: f64,
    exchanges: usize,
    basis: Basis,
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
            basis: Basis::default(),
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
            self.parallel_units += weighted;
        } else {
            self.serial_units += weighted;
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

    fn node(&mut self, node: &Arc<dyn ExecutionPlan>) -> Visited {
        let children: Vec<Visited> = node
            .children()
            .into_iter()
            .map(|child| self.node(child))
            .collect();
        let estimates: Vec<NodeEstimate> = children.iter().map(|c| c.estimate.clone()).collect();
        let estimate = estimate_node(node.as_ref(), &estimates);
        self.basis = self.basis.union(estimate.basis);
        let partitions = node.output_partitioning().partition_count();
        let divides = partitions > 1;
        let budget = self.budget;
        let weights = &budget.weights;
        let input_rows: f64 = estimates.iter().map(|c| self.rows(c)).sum();
        let input_bytes: f64 = estimates.iter().map(|c| self.bytes(c)).sum();
        let output_rows = self.rows(&estimate);
        let below = children
            .iter()
            .fold(Peak::default(), |peak, child| peak.plus(child.peak));
        let visited = |estimate, peak| Visited { estimate, peak };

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
                self.parallel_scan_bytes += bytes;
            } else {
                self.serial_scan_bytes += bytes;
            }
            return visited(estimate, Peak::default());
        }
        if let Some(join) = node.downcast_ref::<HashJoinExec>() {
            let [build, probe] = &children[..] else {
                return self.other(node, estimate, below, input_rows, partitions);
            };
            let build_rows = self.rows(&build.estimate);
            let build_bytes = self.bytes(&build.estimate);
            let collected = matches!(join.partition_mode(), PartitionMode::CollectLeft);
            if collected {
                // One hash table, built on one thread (and on every worker).
                self.charge_serial(build_rows * weights.hash_build);
            } else {
                self.charge(build_rows * weights.hash_build, partitions);
            }
            self.charge(
                self.rows(&probe.estimate) * weights.hash_probe + output_rows * weights.join_output,
                partitions,
            );
            let divides = divides && !collected;
            let held = self.per_worker(build_bytes + build_rows * HASH_ENTRY_BYTES, divides);
            let building = self.per_worker(build_bytes, divides);
            // Collecting the build side, concatenating it, then probing.
            let peak = build
                .peak
                .plus(Peak::required(building))
                .max(Peak::required(held + building))
                .max(probe.peak.plus(Peak::required(held)));
            return visited(estimate, peak);
        }
        if node.downcast_ref::<NestedLoopJoinExec>().is_some()
            || node.downcast_ref::<CrossJoinExec>().is_some()
        {
            let [left, right] = &children[..] else {
                return self.other(node, estimate, below, input_rows, partitions);
            };
            let pairs = self.rows(&left.estimate) * self.rows(&right.estimate);
            self.charge(
                pairs * weights.nested_loop_pair + output_rows * weights.join_output,
                partitions,
            );
            // The left side is collected into one batch, on every worker.
            let held = self.bytes(&left.estimate);
            let peak = left
                .peak
                .plus(Peak::required(held))
                .max(Peak::required(2.0 * held))
                .max(right.peak.plus(Peak::required(held)));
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
            let peak = below.plus(Peak::spillable(self.per_worker(state, divides)));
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
            let peak = below.plus(Peak::spillable(self.per_worker(state, divides)));
            return visited(estimate, peak);
        }
        if let Some(merge) = node.downcast_ref::<SortPreservingMergeExec>() {
            let merged = merge.input().output_partitioning().partition_count();
            let doublings = (merged.max(2) as f64).log2();
            self.charge_serial(input_rows * doublings * weights.merge);
            return visited(estimate, below);
        }
        if node.downcast_ref::<BoundedWindowAggExec>().is_some() {
            self.charge(input_rows * weights.window, partitions);
            return visited(estimate, below);
        }
        if node.downcast_ref::<WindowAggExec>().is_some() {
            self.charge(input_rows * weights.window, partitions);
            // Holds each partition's rows until its input ends.
            let held = self.per_worker(input_bytes, divides);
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
        self.other(node, estimate, below, input_rows, partitions)
    }

    fn other(
        &mut self,
        node: &Arc<dyn ExecutionPlan>,
        estimate: NodeEstimate,
        peak: Peak,
        input_rows: f64,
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
        Visited { estimate, peak }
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
            if self.staged {
                // Every repartitioned byte is written once and read once.
                time.exchange =
                    2.0 * self.exchange_bytes / workers / budget.storage_bytes_per_second;
                time.stages = stages * budget.scales_stage_seconds;
            } else {
                // Each worker sends (and receives) the share of its rows
                // that belongs to the others.
                let sent = self.exchange_bytes * (workers - 1.0) / (workers * workers);
                time.exchange = sent / budget.network_bytes_per_second;
                time.stages = stages * budget.streaming_stage_seconds;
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
}
