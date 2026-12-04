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

pub mod estimate;
pub mod model;
pub mod provider;

pub use estimate::{estimate_node, estimate_plan, Basis, NodeEstimate};
pub use model::{
    Execution, MemoryEstimate, ModeCost, OperatorWeights, PlanCost, ReferenceBudget, TimeBreakdown,
};
pub use provider::{statistics_registry, LanceStatisticsProvider};
