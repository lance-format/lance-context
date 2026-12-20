//! Run-to-run comparisons: each query's median end-to-end time in a base
//! run and a new run, with a change counted only when it is larger than the
//! two runs' own noise.
//!
//! A query's noise is the relative spread of its measured runs,
//! `(max - min) / median`. A change of the median counts when it exceeds
//! both a minimum (5% by default) and a multiple (2 by default) of the
//! larger of the two runs' spreads, so a query that varies by 10% from run
//! to run needs a change beyond 20%. Queries that fail (an error or a wrong
//! result) in one run and not the other are reported separately, and the
//! sums of medians cover only the queries that succeeded in both.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::run::{ModeSummary, QuerySummary, Spread};

/// When a change of a query's median counts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseRule {
    /// The smallest relative change that counts.
    pub min_change: f64,
    /// A change counts only beyond this multiple of the larger relative
    /// spread of the query's measured runs in the two runs.
    pub spread_factor: f64,
}

impl Default for NoiseRule {
    fn default() -> Self {
        Self {
            min_change: 0.05,
            spread_factor: 2.0,
        }
    }
}

impl NoiseRule {
    /// The relative change of the median beyond which a change counts.
    pub fn bound(&self, base: &Spread, new: &Spread) -> f64 {
        self.min_change
            .max(self.spread_factor * relative_spread(base).max(relative_spread(new)))
    }
}

/// `(max - min) / median`, or zero for a zero median.
fn relative_spread(spread: &Spread) -> f64 {
    if spread.median > 0.0 {
        (spread.max - spread.min) / spread.median
    } else {
        0.0
    }
}

/// How a query changed between the runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Faster beyond the noise bound.
    Faster,
    /// Slower beyond the noise bound: a regression.
    Slower,
    /// Within the noise bound.
    Unchanged,
    /// Failed in the new run but not in the base run: a regression.
    Broken,
    /// Failed in the base run but not in the new one.
    Fixed,
    /// Failed in both runs.
    Failing,
    /// Ran in only one of the runs.
    Missing,
}

impl Verdict {
    /// Whether the change is a regression.
    pub fn regressed(self) -> bool {
        matches!(self, Verdict::Slower | Verdict::Broken)
    }

    fn label(self) -> &'static str {
        match self {
            Verdict::Faster => "faster",
            Verdict::Slower => "SLOWER",
            Verdict::Unchanged => "~",
            Verdict::Broken => "BROKEN",
            Verdict::Fixed => "fixed",
            Verdict::Failing => "failing",
            Verdict::Missing => "missing",
        }
    }
}

/// One query in both runs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryComparison {
    pub query: u8,
    pub verdict: Verdict,
    /// End-to-end times (ms) over the base run's successful measured runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_ms: Option<Spread>,
    /// End-to-end times (ms) over the new run's successful measured runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_ms: Option<Spread>,
    /// `(new - base) / base` of the medians, when the query succeeded in
    /// both runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub change: Option<f64>,
    /// The relative change the verdict was measured against.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<f64>,
}

/// One label and mode in both runs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModeComparison {
    pub label: String,
    pub mode: String,
    pub queries: Vec<QueryComparison>,
    /// Queries that succeeded in every measured run of both runs.
    pub compared: usize,
    /// Sums of those queries' medians (ms).
    pub base_sum_of_medians_ms: f64,
    pub new_sum_of_medians_ms: f64,
}

impl ModeComparison {
    /// The queries that regressed.
    pub fn regressions(&self) -> impl Iterator<Item = &QueryComparison> {
        self.queries
            .iter()
            .filter(|query| query.verdict.regressed())
    }
}

/// Every label and mode the two runs have.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Comparison {
    pub rule: NoiseRule,
    pub modes: Vec<ModeComparison>,
    /// `label / mode` groups only the base run has.
    pub only_in_base: Vec<String>,
    /// `label / mode` groups only the new run has.
    pub only_in_new: Vec<String>,
}

impl Comparison {
    /// Whether any query regressed.
    pub fn regressed(&self) -> bool {
        self.modes
            .iter()
            .any(|mode| mode.regressions().next().is_some())
    }
}

/// Compare two runs' summaries (see [`crate::run::summarize`]), per label
/// and mode.
pub fn compare(base: &[ModeSummary], new: &[ModeSummary], rule: NoiseRule) -> Comparison {
    let key = |summary: &ModeSummary| (summary.label.clone(), summary.mode.clone());
    let base_groups: BTreeMap<_, _> = base.iter().map(|summary| (key(summary), summary)).collect();
    let new_groups: BTreeMap<_, _> = new.iter().map(|summary| (key(summary), summary)).collect();
    let name = |(label, mode): &(String, String)| format!("{label} / {mode}");
    let mut modes = Vec::new();
    for summary in base {
        if let Some(other) = new_groups.get(&key(summary)) {
            modes.push(compare_mode(summary, other, rule));
        }
    }
    Comparison {
        rule,
        modes,
        only_in_base: base_groups
            .keys()
            .filter(|key| !new_groups.contains_key(*key))
            .map(name)
            .collect(),
        only_in_new: new_groups
            .keys()
            .filter(|key| !base_groups.contains_key(*key))
            .map(name)
            .collect(),
    }
}

fn compare_mode(base: &ModeSummary, new: &ModeSummary, rule: NoiseRule) -> ModeComparison {
    let mut queries: BTreeMap<u8, (Option<&QuerySummary>, Option<&QuerySummary>)> = BTreeMap::new();
    for query in &base.queries {
        queries.entry(query.query).or_default().0 = Some(query);
    }
    for query in &new.queries {
        queries.entry(query.query).or_default().1 = Some(query);
    }
    let mut compared = 0;
    let mut base_sum = 0.0;
    let mut new_sum = 0.0;
    let queries = queries
        .into_iter()
        .map(|(query, (before, after))| {
            let compared_query = compare_query(query, before, after, rule);
            if let (Some(before), Some(after), Some(_)) = (
                &compared_query.base_ms,
                &compared_query.new_ms,
                compared_query.change,
            ) {
                compared += 1;
                base_sum += before.median;
                new_sum += after.median;
            }
            compared_query
        })
        .collect();
    ModeComparison {
        label: base.label.clone(),
        mode: base.mode.clone(),
        queries,
        compared,
        base_sum_of_medians_ms: base_sum,
        new_sum_of_medians_ms: new_sum,
    }
}

/// The query's end-to-end times when every measured run succeeded.
fn succeeded(query: &QuerySummary) -> Option<&Spread> {
    (query.failures == 0 && query.wrong == 0)
        .then_some(query.total_ms.as_ref())
        .flatten()
}

fn compare_query(
    query: u8,
    base: Option<&QuerySummary>,
    new: Option<&QuerySummary>,
    rule: NoiseRule,
) -> QueryComparison {
    let (Some(base), Some(new)) = (base, new) else {
        return QueryComparison {
            query,
            verdict: Verdict::Missing,
            base_ms: base.and_then(|base| base.total_ms.clone()),
            new_ms: new.and_then(|new| new.total_ms.clone()),
            change: None,
            bound: None,
        };
    };
    let (before, after) = match (succeeded(base), succeeded(new)) {
        (Some(before), Some(after)) => (before, after),
        (before, after) => {
            let verdict = match (before.is_some(), after.is_some()) {
                (true, false) => Verdict::Broken,
                (false, true) => Verdict::Fixed,
                _ => Verdict::Failing,
            };
            return QueryComparison {
                query,
                verdict,
                base_ms: before.cloned(),
                new_ms: after.cloned(),
                change: None,
                bound: None,
            };
        }
    };
    let change = if before.median > 0.0 {
        (after.median - before.median) / before.median
    } else {
        0.0
    };
    let bound = rule.bound(before, after);
    let verdict = if change.abs() <= bound {
        Verdict::Unchanged
    } else if change < 0.0 {
        Verdict::Faster
    } else {
        Verdict::Slower
    };
    QueryComparison {
        query,
        verdict,
        base_ms: Some(before.clone()),
        new_ms: Some(after.clone()),
        change: Some(change),
        bound: Some(bound),
    }
}

/// A plain-text report of a comparison.
pub fn render(comparison: &Comparison) -> String {
    let rule = comparison.rule;
    let mut text = format!(
        "a change counts beyond {:.0}% and {} times the larger relative spread \
         ((max - min) / median) of the two runs\n",
        rule.min_change * 100.0,
        rule.spread_factor
    );
    for mode in &comparison.modes {
        let total = if mode.base_sum_of_medians_ms > 0.0 {
            format!(
                "{:+.1}%",
                (mode.new_sum_of_medians_ms - mode.base_sum_of_medians_ms)
                    / mode.base_sum_of_medians_ms
                    * 100.0
            )
        } else {
            "-".to_string()
        };
        text.push_str(&format!(
            "{} / {}: sum of medians over the {} queries both runs completed {:.1} ms -> {:.1} \
             ms ({total})\n",
            mode.label,
            mode.mode,
            mode.compared,
            mode.base_sum_of_medians_ms,
            mode.new_sum_of_medians_ms,
        ));
        text.push_str(
            "  query  base median ms (min-max)      new median ms (min-max)        change   \
             bound  verdict\n",
        );
        for query in &mode.queries {
            let times = |spread: &Option<Spread>| {
                spread.as_ref().map_or("-".to_string(), |spread| {
                    format!("{:.1} ({:.1}-{:.1})", spread.median, spread.min, spread.max)
                })
            };
            let percent = |value: Option<f64>| {
                value.map_or("-".to_string(), |value| format!("{:+.1}%", value * 100.0))
            };
            text.push_str(&format!(
                "  {:>5}  {:<29}  {:<29}  {:>7}  {:>6}  {}\n",
                query.query,
                times(&query.base_ms),
                times(&query.new_ms),
                percent(query.change),
                query
                    .bound
                    .map_or("-".to_string(), |bound| format!("{:.1}%", bound * 100.0)),
                query.verdict.label(),
            ));
        }
        // One run gives no spread, so only the minimum change applies.
        let single = mode
            .queries
            .iter()
            .filter(|query| query.change.is_some())
            .filter(|query| {
                [&query.base_ms, &query.new_ms]
                    .into_iter()
                    .any(|spread| spread.as_ref().is_some_and(|spread| spread.count < 2))
            })
            .count();
        if single > 0 {
            text.push_str(&format!(
                "  queries with a single measured run in one of the runs: {single}; their noise \
                 is unknown, so only the {:.0}% minimum applies to them\n",
                rule.min_change * 100.0
            ));
        }
        let regressions: Vec<u8> = mode.regressions().map(|query| query.query).collect();
        if !regressions.is_empty() {
            text.push_str(&format!("  regressions: {regressions:?}\n"));
        }
    }
    for (side, groups) in [
        ("base", &comparison.only_in_base),
        ("new", &comparison.only_in_new),
    ] {
        if !groups.is_empty() {
            text.push_str(&format!("only in the {side} run: {}\n", groups.join(", ")));
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spread(values: &[f64]) -> Option<Spread> {
        Spread::of(values)
    }

    fn query(number: u8, times: &[f64], failures: usize, wrong: usize) -> QuerySummary {
        QuerySummary {
            query: number,
            runs: times.len() + failures,
            failures,
            wrong,
            errors: BTreeMap::new(),
            backends: BTreeMap::new(),
            total_ms: spread(times),
            submit_ms: None,
            first_rows_ms: None,
            planning_ms: None,
            queued_ms: None,
            execution_ms: None,
            first_batch_ms: None,
            shuffle_bytes: None,
            execution_tasks: None,
            remote_execution_tasks: None,
            exchange: BTreeMap::new(),
            rows: 1,
        }
    }

    fn mode(label: &str, queries: Vec<QuerySummary>) -> ModeSummary {
        ModeSummary {
            label: label.to_string(),
            mode: "single".to_string(),
            queries,
            failed_queries: Vec::new(),
            sum_of_medians_ms: None,
        }
    }

    #[test]
    fn changes_count_only_beyond_the_runs_noise() {
        let base = [mode(
            "run",
            vec![
                // Steady: 1% spread, so the 5% minimum applies.
                query(1, &[1000.0, 1005.0, 1010.0], 0, 0),
                query(2, &[1000.0, 1005.0, 1010.0], 0, 0),
                query(3, &[1000.0, 1005.0, 1010.0], 0, 0),
                // Noisy: 20% spread, so a change must exceed 40%.
                query(4, &[900.0, 1000.0, 1100.0], 0, 0),
            ],
        )];
        let new = [mode(
            "run",
            vec![
                query(1, &[1040.0, 1045.0, 1050.0], 0, 0),
                query(2, &[1200.0, 1205.0, 1210.0], 0, 0),
                query(3, &[800.0, 805.0, 810.0], 0, 0),
                query(4, &[1300.0, 1350.0, 1400.0], 0, 0),
            ],
        )];
        let comparison = compare(&base, &new, NoiseRule::default());
        let verdicts: Vec<Verdict> = comparison.modes[0]
            .queries
            .iter()
            .map(|query| query.verdict)
            .collect();
        assert_eq!(
            verdicts,
            [
                Verdict::Unchanged,
                Verdict::Slower,
                Verdict::Faster,
                Verdict::Unchanged
            ]
        );
        let noisy = &comparison.modes[0].queries[3];
        assert!((noisy.bound.unwrap() - 0.4).abs() < 1e-9, "{noisy:?}");
        assert!((noisy.change.unwrap() - 0.35).abs() < 1e-9, "{noisy:?}");
        assert!(comparison.regressed());
        assert_eq!(
            comparison.modes[0]
                .regressions()
                .map(|query| query.query)
                .collect::<Vec<_>>(),
            [2]
        );
        assert_eq!(comparison.modes[0].compared, 4);
        assert_eq!(comparison.modes[0].base_sum_of_medians_ms, 4015.0);
        assert_eq!(comparison.modes[0].new_sum_of_medians_ms, 4405.0);
    }

    #[test]
    fn failures_are_reported_apart_from_timings() {
        let base = [mode(
            "run",
            vec![
                query(1, &[100.0], 0, 0),
                query(2, &[], 1, 0),
                query(3, &[100.0], 0, 1),
                query(4, &[100.0], 0, 0),
            ],
        )];
        let new = [mode(
            "run",
            vec![
                query(1, &[100.0], 1, 0),
                query(2, &[100.0], 0, 0),
                query(3, &[], 1, 0),
                query(5, &[100.0], 0, 0),
            ],
        )];
        let comparison = compare(&base, &new, NoiseRule::default());
        let verdicts: Vec<(u8, Verdict)> = comparison.modes[0]
            .queries
            .iter()
            .map(|query| (query.query, query.verdict))
            .collect();
        assert_eq!(
            verdicts,
            [
                (1, Verdict::Broken),
                (2, Verdict::Fixed),
                (3, Verdict::Failing),
                (4, Verdict::Missing),
                (5, Verdict::Missing),
            ]
        );
        // Sums cover only queries both runs completed: none here.
        assert_eq!(comparison.modes[0].compared, 0);
        assert_eq!(comparison.modes[0].base_sum_of_medians_ms, 0.0);
        assert!(comparison.regressed());
    }

    #[test]
    fn groups_match_by_label_and_mode() {
        let base = [
            mode("run", vec![query(1, &[100.0], 0, 0)]),
            mode("cold", vec![query(1, &[300.0], 0, 0)]),
        ];
        let new = [
            mode("run", vec![query(1, &[101.0], 0, 0)]),
            mode("warm", vec![query(1, &[90.0], 0, 0)]),
        ];
        let comparison = compare(&base, &new, NoiseRule::default());
        assert_eq!(comparison.modes.len(), 1);
        assert_eq!(comparison.modes[0].label, "run");
        assert_eq!(comparison.only_in_base, ["cold / single"]);
        assert_eq!(comparison.only_in_new, ["warm / single"]);
        assert!(!comparison.regressed());
        let text = render(&comparison);
        assert!(
            text.contains("run / single: sum of medians over the 1 queries"),
            "{text}"
        );
        // One run each: the noise is unknown.
        assert!(
            text.contains("queries with a single measured run in one of the runs: 1;"),
            "{text}"
        );
        assert!(
            text.contains("only in the base run: cold / single"),
            "{text}"
        );
        // A stricter rule turns the same 1% change into a regression.
        let strict = NoiseRule {
            min_change: 0.005,
            spread_factor: 0.0,
        };
        assert!(compare(&base, &new, strict).regressed());
    }
}
