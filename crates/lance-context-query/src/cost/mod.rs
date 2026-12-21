//! Cost estimation of physical plans.
//!
//! - [`estimate`]: what each plan node is estimated to produce (rows,
//!   bytes, and how uncertain that is), bottom-up from exact Lance scan
//!   sizes through documented heuristics for filters, joins and
//!   aggregations.
//! - [`provider`]: those estimates as the statistics DataFusion's optimizer
//!   chooses join build sides from.
//! - [`model`]: the time and memory a plan takes in each execution mode on
//!   a reference node, which routing chooses modes from.
//! - [`stages`]: the stages a distributed plan would run in, and where each
//!   node of the routed plan runs, which distributed memory depends on.
//! - [`cpus`]: how many reference nodes' worth of CPUs a distributed stage's
//!   tasks run on when pool members share CPUs.

pub mod cpus;
pub mod estimate;
pub mod model;
pub mod provider;
pub mod stages;

pub use cpus::CpuSpread;
pub use estimate::{estimate_node, estimate_plan, Basis, NodeEstimate};
pub use model::{
    Committed, Execution, MemoryEstimate, ModeCost, OperatorWeights, PlanCost, ReferenceBudget,
    StageMemory, StageOutput, StagePeak, TimeBreakdown,
};
pub use provider::{statistics_registry, LanceStatisticsProvider};
pub use stages::{hash_join_build, Boundary, JoinBuild, ScanSizing, Stage, StagePlan, StageShape};
