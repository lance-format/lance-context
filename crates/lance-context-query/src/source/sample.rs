//! Filter selectivity measured on a sample of a scan's rows.
//!
//! Lance keeps no column statistics, so the cost model guesses how many rows
//! a filter keeps (1/10 for an equality, 1/4 for a range on both sides, ...).
//! For a large table a wrong guess can choose a hash join's build side badly:
//! at TPC-H scale factor 100, `l_returnflag = 'R'` keeps a quarter of
//! `lineitem` (guessed a tenth) while a three-month range keeps 4 % of
//! `orders` (guessed a quarter), and the join built on 148 M lineitem rows
//! instead of 5.7 M orders. Before planning a scan of a large table with a
//! filter, [`sample_filter`] reads the first rows of a few fragments spread
//! over the table (only the filter's columns) and counts the rows the filter
//! keeps.
//!
//! The sample is cheap (at most `fragments * rows_per_fragment` values of
//! the filter's columns, read concurrently) and bounded in time; a sample
//! that fails or takes too long leaves the guess in place. Its rows are not
//! random: tables clustered on the filter's columns sample per fragment, so
//! the estimate keeps a spread of a factor of two.

use std::sync::Arc;
use std::time::Duration;

use arrow_array::cast::AsArray;
use datafusion::catalog::Session;
use datafusion::common::DFSchema;
use datafusion::logical_expr::Expr;
use futures::{StreamExt, TryStreamExt};
use lance::dataset::Dataset;
use lance_table::format::Fragment;

/// How scans sample their filters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampleConfig {
    /// Rows read from the start of each sampled fragment; 0 disables
    /// sampling.
    pub rows_per_fragment: usize,
    /// Fragments sampled per scan, spread evenly over the table.
    pub fragments: usize,
    /// Tables with fewer live rows keep the guessed selectivity: their scans
    /// are cheap whatever their plan.
    pub min_table_rows: u64,
    /// A sample that takes longer is abandoned.
    pub timeout: Duration,
}

impl Default for SampleConfig {
    fn default() -> Self {
        Self {
            rows_per_fragment: 4096,
            fragments: 8,
            min_table_rows: 1_000_000,
            timeout: Duration::from_secs(2),
        }
    }
}

impl SampleConfig {
    pub fn enabled(&self) -> bool {
        self.rows_per_fragment > 0 && self.fragments > 0
    }
}

/// Rows a sample read, and the rows the filter kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilterSample {
    pub rows: u64,
    pub matched: u64,
}

impl FilterSample {
    /// The measured fraction of rows the filter keeps. A sample without a
    /// match counts half a match, so the estimate stays above zero.
    pub fn selectivity(&self) -> f64 {
        if self.rows == 0 {
            return 1.0;
        }
        let matched = if self.matched == 0 {
            0.5
        } else {
            self.matched as f64
        };
        matched / self.rows as f64
    }
}

/// The fragments a scan samples, as indexes into `rows` (each fragment's
/// live rows, when known): up to `count` fragments with rows, evenly spaced
/// from the first to the last.
pub(crate) fn pick_fragments(rows: &[Option<u64>], count: usize) -> Vec<usize> {
    let candidates: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter(|(_, rows)| rows.is_some_and(|rows| rows > 0))
        .map(|(index, _)| index)
        .collect();
    if candidates.is_empty() || count == 0 {
        return Vec::new();
    }
    if candidates.len() <= count {
        return candidates;
    }
    (0..count)
        .map(|i| {
            let index = if count == 1 {
                0
            } else {
                i * (candidates.len() - 1) / (count - 1)
            };
            candidates[index]
        })
        .collect()
}

/// Count the rows `filter` keeps among the first rows of `fragments`.
/// `None` when the filter reads no column, or the sample failed or timed
/// out.
pub(crate) async fn sample_filter(
    dataset: &Arc<Dataset>,
    fragments: Vec<Fragment>,
    filter: &Expr,
    config: &SampleConfig,
    state: &dyn Session,
) -> Option<FilterSample> {
    let mut columns: Vec<String> = filter
        .column_refs()
        .into_iter()
        .map(|column| column.name.clone())
        .collect();
    columns.sort();
    columns.dedup();
    if fragments.is_empty() || columns.is_empty() {
        return None;
    }
    let sample = futures::stream::iter(fragments)
        .map(|fragment| {
            let columns = &columns;
            async move {
                let mut scanner = dataset.scan();
                scanner.with_fragments(vec![fragment]);
                scanner.project(columns)?;
                scanner.limit(Some(config.rows_per_fragment as i64), None)?;
                let batch = scanner.try_into_batch().await?;
                // Bind the filter to the columns in the order they came.
                let schema = DFSchema::try_from(batch.schema().as_ref().clone())?;
                let predicate = state.create_physical_expr(filter.clone(), &schema)?;
                let rows = batch.num_rows();
                let kept = predicate.evaluate(&batch)?.into_array(rows)?;
                let matched = kept.as_boolean_opt().map_or(0, |mask| mask.true_count());
                Ok::<_, datafusion::error::DataFusionError>((rows as u64, matched as u64))
            }
        })
        .buffer_unordered(config.fragments.max(1))
        .try_fold(
            FilterSample {
                rows: 0,
                matched: 0,
            },
            |total, (rows, matched)| async move {
                Ok(FilterSample {
                    rows: total.rows + rows,
                    matched: total.matched + matched,
                })
            },
        );
    match tokio::time::timeout(config.timeout, sample).await {
        Ok(Ok(sample)) if sample.rows > 0 => Some(sample),
        Ok(Ok(_)) => None,
        Ok(Err(error)) => {
            tracing::debug!(%error, "cannot sample a scan's filter; its selectivity is guessed");
            None
        }
        Err(_) => {
            tracing::debug!("sampling a scan's filter timed out; its selectivity is guessed");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_spread_over_the_table() {
        let rows: Vec<Option<u64>> = (0..10)
            .map(|id| match id {
                3 => Some(0),
                5 => None,
                _ => Some(100),
            })
            .collect();
        // Eight fragments have rows; four spread from the first to the last.
        assert_eq!(pick_fragments(&rows, 4), vec![0, 2, 6, 9]);
        assert_eq!(pick_fragments(&rows, 1), vec![0]);
        assert_eq!(pick_fragments(&rows, 20), vec![0, 1, 2, 4, 6, 7, 8, 9]);
        assert!(pick_fragments(&rows, 0).is_empty());
        assert!(pick_fragments(&[Some(0), None], 4).is_empty());
    }

    #[test]
    fn selectivity_stays_above_zero() {
        let sample = |rows, matched| FilterSample { rows, matched }.selectivity();
        assert_eq!(sample(1000, 250), 0.25);
        assert_eq!(sample(1000, 0), 0.0005);
        assert_eq!(sample(0, 0), 1.0);
        assert_eq!(sample(10, 10), 1.0);
    }
}
