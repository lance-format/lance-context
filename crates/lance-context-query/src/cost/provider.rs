//! The statistics DataFusion's optimizer sees for Lance plans.
//!
//! DataFusion chooses hash join build sides and single-partition (collect
//! left) joins from the statistics of each join's inputs. Lance scans know
//! their rows, but joins and aggregations above them report none without
//! column statistics, so DataFusion keeps the order the query was written
//! in: at TPC-H SF100 it built hash tables over hundreds of millions of
//! lineitem rows and ran out of memory where the other side had a few
//! thousand. [`LanceStatisticsProvider`] gives the optimizer the estimates
//! of [`super::estimate`] for every node instead.

use std::sync::Arc;

use datafusion::common::stats::Precision;
use datafusion::common::{Result, Statistics};
use datafusion::physical_plan::operator_statistics::{
    ExtendedStatistics, StatisticsProvider, StatisticsRegistry, StatisticsResult,
};
use datafusion::physical_plan::ExecutionPlan;

use super::estimate::{estimate_node, NodeEstimate};

/// Statistics from [`estimate_node`] for every plan node, with the
/// estimate itself attached as an extension for the nodes above.
#[derive(Debug, Default)]
pub struct LanceStatisticsProvider;

impl StatisticsProvider for LanceStatisticsProvider {
    fn compute_statistics(
        &self,
        plan: &dyn ExecutionPlan,
        child_stats: &[ExtendedStatistics],
    ) -> Result<StatisticsResult> {
        let children: Vec<NodeEstimate> = child_stats
            .iter()
            .zip(plan.children())
            .map(|(stats, child)| {
                stats
                    .get_extension::<NodeEstimate>()
                    .cloned()
                    .unwrap_or_else(|| from_statistics(stats.base(), child.as_ref()))
            })
            .collect();
        let estimate = estimate_node(plan, &children);
        let mut statistics = Statistics::new_unknown(&plan.schema());
        let rows = estimate.rows.round().max(0.0) as usize;
        let bytes = estimate.bytes.round().max(0.0) as usize;
        if estimate.basis.is_exact() {
            statistics.num_rows = Precision::Exact(rows);
        } else {
            statistics.num_rows = Precision::Inexact(rows);
        }
        statistics.total_byte_size = Precision::Inexact(bytes);
        let mut extended = ExtendedStatistics::new(statistics);
        extended.set_extension(estimate);
        Ok(StatisticsResult::Computed(extended))
    }
}

/// An estimate from statistics another provider computed.
fn from_statistics(statistics: &Statistics, plan: &dyn ExecutionPlan) -> NodeEstimate {
    match statistics.num_rows.get_value() {
        Some(&rows) => {
            let mut estimate = NodeEstimate::exact(rows as f64, &plan.schema());
            if !statistics.num_rows.is_exact().unwrap_or(false) {
                estimate.sigma = super::estimate::UNKNOWN_SIGMA;
                estimate.basis.unknown_input = true;
            }
            estimate
        }
        None => NodeEstimate::unknown(&plan.schema()),
    }
}

/// The registry query sessions plan with.
pub fn statistics_registry() -> StatisticsRegistry {
    StatisticsRegistry::with_providers(vec![Arc::new(LanceStatisticsProvider)])
}
