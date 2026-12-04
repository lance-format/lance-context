//! Calibration of the routing cost model from measured runs.
//!
//! With every query, the SQL engine reports where its estimate on the
//! reference node goes (`execution.estimate.breakdown`: seconds of scan,
//! compute, serial work, spill, exchange, stages and output) and how long
//! execution took (`stats.execution_ms`). [`fit`] finds one multiplier per
//! category so that the scaled breakdowns predict the measured times: it
//! minimizes the squared logarithms of predicted over measured time, plus a
//! pull of every multiplier's logarithm toward 0 so that categories few
//! queries exercise stay near the reference. Exchanges and stages stand for
//! different resources in streaming (network, starting stages) and staged
//! (intermediate storage, committing stages) execution, so they are fitted
//! per mode.
//!
//! [`profile`] turns the multipliers into a reference budget for
//! `SQL_COST_PROFILE`: each throughput divides by its category's
//! multiplier, each overhead multiplies by it, and the reference node's
//! cores (how much slower one core is than all of them) scale with the
//! serial multiplier over the compute one. The fit only sees whole-query
//! times, so it cannot tell operators apart: operator weights keep their
//! values.

use std::collections::{BTreeMap, BTreeSet};

use lance_context_query::cost::ReferenceBudget;
use serde::Serialize;
use serde_json::Value;

use crate::run::Sample;

/// What the fit adjusts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    Scan,
    Compute,
    Serial,
    Spill,
    Output,
    /// Exchanges of streaming execution.
    Network,
    /// Stage overheads of streaming execution.
    StreamingStages,
    /// Exchanges of staged execution.
    Storage,
    /// Stage overheads of staged execution.
    ScalesStages,
}

/// Number of categories.
pub const CATEGORIES: usize = 9;

impl Category {
    pub const ALL: [Category; CATEGORIES] = [
        Category::Scan,
        Category::Compute,
        Category::Serial,
        Category::Spill,
        Category::Output,
        Category::Network,
        Category::StreamingStages,
        Category::Storage,
        Category::ScalesStages,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Category::Scan => "scan",
            Category::Compute => "compute",
            Category::Serial => "serial",
            Category::Spill => "spill",
            Category::Output => "output",
            Category::Network => "network",
            Category::StreamingStages => "streaming_stages",
            Category::Storage => "storage",
            Category::ScalesStages => "scales_stages",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// One query of one run in one mode: its estimate per category, and its
/// median measured execution time.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Observation {
    pub label: String,
    /// The mode that ran the query.
    pub mode: String,
    pub query: u8,
    /// Estimated seconds per category, in [`Category::ALL`] order.
    pub estimated: [f64; CATEGORIES],
    /// Median measured execution seconds.
    pub measured: f64,
    /// Measured runs.
    pub samples: usize,
}

impl Observation {
    /// The estimate on the reference node the run used.
    pub fn estimate(&self) -> f64 {
        self.estimated.iter().sum()
    }
}

/// The observations in `samples`: measured (not warm-up) runs that
/// succeeded, returned right results when checked, and reported their
/// estimate's breakdown and execution time, grouped by run label, the mode
/// that ran, and query.
pub fn observations(samples: &[Sample]) -> Vec<Observation> {
    type Group = (Option<[f64; CATEGORIES]>, Vec<f64>);
    let mut groups: BTreeMap<(String, String, u8), Group> = BTreeMap::new();
    for sample in samples {
        if sample.warmup || !sample.ok() {
            continue;
        }
        let execution = &sample.run.execution;
        let Some(mode) = execution.get("mode").and_then(Value::as_str) else {
            continue;
        };
        let Some(estimated) = execution
            .pointer("/estimate/breakdown")
            .and_then(|breakdown| categorize(mode, breakdown))
        else {
            continue;
        };
        let Some(milliseconds) = sample.run.stats.get("execution_ms").and_then(Value::as_f64)
        else {
            continue;
        };
        let group = groups
            .entry((sample.label.clone(), mode.to_string(), sample.query))
            .or_insert((None, Vec::new()));
        group.0.get_or_insert(estimated);
        group.1.push(milliseconds / 1000.0);
    }
    groups
        .into_iter()
        .filter_map(|((label, mode, query), (estimated, mut measured))| {
            let estimated = estimated?;
            measured.sort_by(f64::total_cmp);
            let samples = measured.len();
            let median = if samples % 2 == 1 {
                measured[samples / 2]
            } else {
                (measured[samples / 2 - 1] + measured[samples / 2]) / 2.0
            };
            Some(Observation {
                label,
                mode,
                query,
                estimated,
                measured: median,
                samples,
            })
        })
        .collect()
}

/// A breakdown (`execution.estimate.breakdown`) by category; `None` when
/// it estimates nothing.
fn categorize(mode: &str, breakdown: &Value) -> Option<[f64; CATEGORIES]> {
    let get = |name: &str| {
        breakdown
            .get(name)
            .and_then(Value::as_f64)
            .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
            .unwrap_or(0.0)
    };
    let mut estimated = [0.0; CATEGORIES];
    estimated[Category::Scan.index()] = get("scan");
    estimated[Category::Compute.index()] = get("compute");
    estimated[Category::Serial.index()] = get("serial");
    estimated[Category::Spill.index()] = get("spill");
    estimated[Category::Output.index()] = get("output");
    let (exchange, stages) = match mode {
        "streaming" => (Category::Network, Category::StreamingStages),
        "scales" => (Category::Storage, Category::ScalesStages),
        _ => return (estimated.iter().sum::<f64>() > 0.0).then_some(estimated),
    };
    estimated[exchange.index()] = get("exchange");
    estimated[stages.index()] = get("stages");
    (estimated.iter().sum::<f64>() > 0.0).then_some(estimated)
}

/// Multipliers of every category's estimated seconds.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Fit {
    /// In [`Category::ALL`] order; 1 for categories no observation
    /// exercises.
    pub multipliers: [f64; CATEGORIES],
    /// Whether some observation exercises the category.
    pub fitted: [bool; CATEGORIES],
}

impl Fit {
    /// Every multiplier 1: the reference as it is.
    pub fn identity() -> Self {
        Self {
            multipliers: [1.0; CATEGORIES],
            fitted: [false; CATEGORIES],
        }
    }

    pub fn multiplier(&self, category: Category) -> f64 {
        self.multipliers[category.index()]
    }

    /// Predicted seconds of `observation`.
    pub fn predict(&self, observation: &Observation) -> f64 {
        observation
            .estimated
            .iter()
            .zip(self.multipliers)
            .map(|(seconds, multiplier)| seconds * multiplier)
            .sum()
    }
}

/// Logarithms of multipliers stay within this distance of 0 (a factor of
/// ten thousand either way).
const MAX_LOG_MULTIPLIER: f64 = 9.2;

/// Fit multipliers to `observations`. `ridge` weighs the pull of every
/// multiplier's logarithm toward 0 against the squared log errors of the
/// observations (0 fits the observations alone).
///
/// Levenberg-Marquardt on the residuals `ln(predicted) - ln(measured)`:
/// the predictions are sums of positive terms, so the problem is smooth,
/// and with the pull toward 0 every step's system is well-posed.
pub fn fit(observations: &[Observation], ridge: f64) -> Fit {
    let used: Vec<&Observation> = observations
        .iter()
        .filter(|observation| observation.measured > 0.0 && observation.estimate() > 0.0)
        .collect();
    let mut fitted = [false; CATEGORIES];
    for observation in &used {
        for (k, seconds) in observation.estimated.iter().enumerate() {
            fitted[k] |= *seconds > 0.0;
        }
    }
    let ridge = ridge.max(0.0);
    let loss = |theta: &[f64; CATEGORIES]| -> f64 {
        let multipliers = theta.map(f64::exp);
        let errors: f64 = used
            .iter()
            .map(|observation| {
                let predicted: f64 = observation
                    .estimated
                    .iter()
                    .zip(multipliers)
                    .map(|(seconds, multiplier)| seconds * multiplier)
                    .sum();
                (predicted.ln() - observation.measured.ln()).powi(2)
            })
            .sum();
        errors + ridge * theta.iter().map(|t| t * t).sum::<f64>()
    };
    let mut theta = [0.0; CATEGORIES];
    let mut current = loss(&theta);
    let mut damping = 1e-3;
    for _ in 0..200 {
        // Normal equations of the linearized residuals, ridge rows
        // included: (J'J + ridge I + damping diag) step = -(J'r + ridge theta).
        let multipliers = theta.map(f64::exp);
        let mut normal = [[0.0; CATEGORIES]; CATEGORIES];
        let mut gradient = [0.0; CATEGORIES];
        for observation in &used {
            let predicted: f64 = observation
                .estimated
                .iter()
                .zip(multipliers)
                .map(|(seconds, multiplier)| seconds * multiplier)
                .sum();
            let residual = predicted.ln() - observation.measured.ln();
            let jacobian: [f64; CATEGORIES] =
                std::array::from_fn(|k| observation.estimated[k] * multipliers[k] / predicted);
            for i in 0..CATEGORIES {
                gradient[i] += jacobian[i] * residual;
                for j in 0..CATEGORIES {
                    normal[i][j] += jacobian[i] * jacobian[j];
                }
            }
        }
        for k in 0..CATEGORIES {
            gradient[k] += ridge * theta[k];
            normal[k][k] += ridge;
        }
        let mut improved = false;
        while damping < 1e12 {
            let mut system = normal;
            let mut rhs = gradient.map(|g| -g);
            for k in 0..CATEGORIES {
                if fitted[k] {
                    system[k][k] += damping * normal[k][k].max(1e-12);
                } else {
                    // Categories nothing exercises stay at 1.
                    system[k] = [0.0; CATEGORIES];
                    system[k][k] = 1.0;
                    rhs[k] = 0.0;
                }
            }
            let Some(step) = solve(system, rhs) else {
                damping *= 10.0;
                continue;
            };
            let candidate: [f64; CATEGORIES] = std::array::from_fn(|k| {
                (theta[k] + step[k]).clamp(-MAX_LOG_MULTIPLIER, MAX_LOG_MULTIPLIER)
            });
            let next = loss(&candidate);
            if next < current {
                let gain = current - next;
                theta = candidate;
                current = next;
                damping = (damping / 10.0).max(1e-9);
                improved = gain > 1e-12 * current.max(1e-12);
                break;
            }
            damping *= 10.0;
        }
        if !improved {
            break;
        }
    }
    Fit {
        multipliers: theta.map(f64::exp),
        fitted,
    }
}

/// Solve `system x = rhs` by Gaussian elimination with partial pivoting.
fn solve(
    mut system: [[f64; CATEGORIES]; CATEGORIES],
    mut rhs: [f64; CATEGORIES],
) -> Option<[f64; CATEGORIES]> {
    for column in 0..CATEGORIES {
        let pivot = (column..CATEGORIES).max_by(|a, b| {
            system[*a][column]
                .abs()
                .total_cmp(&system[*b][column].abs())
        })?;
        if system[pivot][column].abs() < 1e-300 {
            return None;
        }
        system.swap(column, pivot);
        rhs.swap(column, pivot);
        for row in column + 1..CATEGORIES {
            let factor = system[row][column] / system[column][column];
            if factor != 0.0 {
                for k in column..CATEGORIES {
                    system[row][k] -= factor * system[column][k];
                }
                rhs[row] -= factor * rhs[column];
            }
        }
    }
    let mut solution = [0.0; CATEGORIES];
    for row in (0..CATEGORIES).rev() {
        let known: f64 = (row + 1..CATEGORIES)
            .map(|k| system[row][k] * solution[k])
            .sum();
        solution[row] = (rhs[row] - known) / system[row][row];
        if !solution[row].is_finite() {
            return None;
        }
    }
    Some(solution)
}

/// The reference budget whose estimates are `fit`'s predictions, from the
/// `base` budget the runs estimated with.
pub fn profile(base: &ReferenceBudget, fit: &Fit, description: String) -> ReferenceBudget {
    let m = |category| fit.multiplier(category);
    let mut budget = base.clone();
    budget.description = description;
    budget.scan_bytes_per_second /= m(Category::Scan);
    budget.operator_rows_per_second /= m(Category::Compute);
    // Serial work takes `cores` times as long as the same work on every
    // core.
    budget.cores = ((base.cores as f64) * m(Category::Serial) / m(Category::Compute))
        .round()
        .clamp(1.0, 4096.0) as usize;
    budget.spill_bytes_per_second /= m(Category::Spill);
    budget.output_bytes_per_second /= m(Category::Output);
    budget.network_bytes_per_second /= m(Category::Network);
    budget.streaming_stage_seconds *= m(Category::StreamingStages);
    budget.storage_bytes_per_second /= m(Category::Storage);
    budget.scales_stage_seconds *= m(Category::ScalesStages);
    budget
}

/// How well predictions match measurements.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Accuracy {
    /// Median of predicted over measured time.
    pub median_ratio: f64,
    /// Median factor between predicted and measured time, either way (1 is
    /// exact; 2 means half the queries are within a factor of two).
    pub median_factor: f64,
    /// Largest such factor.
    pub max_factor: f64,
    /// Fraction of queries predicted within a factor of two.
    pub within_2x: f64,
    /// Correlation of the logarithms of predicted and measured times.
    pub log_correlation: f64,
}

impl Accuracy {
    /// Accuracy of `predicted[i]` against `measured[i]`.
    pub fn of(predicted: &[f64], measured: &[f64]) -> Option<Self> {
        let pairs: Vec<(f64, f64)> = predicted
            .iter()
            .zip(measured)
            .filter(|(p, m)| **p > 0.0 && **m > 0.0)
            .map(|(p, m)| (*p, *m))
            .collect();
        if pairs.is_empty() {
            return None;
        }
        let mut ratios: Vec<f64> = pairs.iter().map(|(p, m)| p / m).collect();
        ratios.sort_by(f64::total_cmp);
        let mut factors: Vec<f64> = ratios.iter().map(|r| r.max(1.0 / r)).collect();
        factors.sort_by(f64::total_cmp);
        let median = |values: &[f64]| {
            let n = values.len();
            if n % 2 == 1 {
                values[n / 2]
            } else {
                (values[n / 2 - 1] + values[n / 2]) / 2.0
            }
        };
        let logs: Vec<(f64, f64)> = pairs.iter().map(|(p, m)| (p.ln(), m.ln())).collect();
        let n = logs.len() as f64;
        let (mean_p, mean_m) = (
            logs.iter().map(|(p, _)| p).sum::<f64>() / n,
            logs.iter().map(|(_, m)| m).sum::<f64>() / n,
        );
        let covariance: f64 = logs.iter().map(|(p, m)| (p - mean_p) * (m - mean_m)).sum();
        let spread_p: f64 = logs.iter().map(|(p, _)| (p - mean_p).powi(2)).sum();
        let spread_m: f64 = logs.iter().map(|(_, m)| (m - mean_m).powi(2)).sum();
        let log_correlation = if spread_p > 0.0 && spread_m > 0.0 {
            covariance / (spread_p * spread_m).sqrt()
        } else {
            0.0
        };
        Some(Self {
            median_ratio: median(&ratios),
            median_factor: median(&factors),
            max_factor: *factors.last().unwrap_or(&1.0),
            within_2x: factors.iter().filter(|f| **f <= 2.0).count() as f64 / n,
            log_correlation,
        })
    }
}

/// One observation's measured and predicted times.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Prediction {
    pub label: String,
    pub mode: String,
    pub query: u8,
    pub measured: f64,
    /// The estimate the run made, on the reference it used.
    pub estimated: f64,
    /// With every observation fitted.
    pub fitted: f64,
    /// Fitted without the query's observations.
    pub held_out: f64,
}

/// One category's fit.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CategoryFit {
    pub category: Category,
    pub multiplier: f64,
    /// Whether some observation exercises the category.
    pub fitted: bool,
    /// Share of the observations' estimated seconds in the category, before
    /// the fit.
    pub estimated_share: f64,
}

/// A calibration: the fit, how well it predicts, and the profile it gives.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Calibration {
    pub observations: usize,
    pub ridge: f64,
    pub categories: Vec<CategoryFit>,
    /// The runs' own estimates.
    pub before: Option<Accuracy>,
    /// The fit's predictions of the observations it was fitted on.
    pub after: Option<Accuracy>,
    /// Each query predicted by a fit of the other queries.
    pub held_out: Option<Accuracy>,
    pub predictions: Vec<Prediction>,
    pub profile: ReferenceBudget,
}

/// Calibrate `base` on `observations`.
pub fn calibrate(observations: &[Observation], ridge: f64, base: &ReferenceBudget) -> Calibration {
    let all = fit(observations, ridge);
    let queries: BTreeSet<u8> = observations.iter().map(|o| o.query).collect();
    let held_out: BTreeMap<u8, Fit> = queries
        .iter()
        .map(|query| {
            let others: Vec<Observation> = observations
                .iter()
                .filter(|o| o.query != *query)
                .cloned()
                .collect();
            (*query, fit(&others, ridge))
        })
        .collect();
    let predictions: Vec<Prediction> = observations
        .iter()
        .map(|observation| Prediction {
            label: observation.label.clone(),
            mode: observation.mode.clone(),
            query: observation.query,
            measured: observation.measured,
            estimated: observation.estimate(),
            fitted: all.predict(observation),
            held_out: held_out
                .get(&observation.query)
                .map_or(f64::NAN, |fit| fit.predict(observation)),
        })
        .collect();
    let measured: Vec<f64> = predictions.iter().map(|p| p.measured).collect();
    let column = |pick: fn(&Prediction) -> f64| predictions.iter().map(pick).collect::<Vec<_>>();
    let total: f64 = observations.iter().map(Observation::estimate).sum();
    let categories = Category::ALL
        .iter()
        .map(|category| CategoryFit {
            category: *category,
            multiplier: all.multiplier(*category),
            fitted: all.fitted[category.index()],
            estimated_share: if total > 0.0 {
                observations
                    .iter()
                    .map(|o| o.estimated[category.index()])
                    .sum::<f64>()
                    / total
            } else {
                0.0
            },
        })
        .collect();
    let labels: BTreeSet<&str> = observations.iter().map(|o| o.label.as_str()).collect();
    // The nodes that ran the queries, not the reference the fit started
    // from, are what the profile now describes.
    let description = format!(
        "the nodes that ran {} measured queries of {}, fitted from: {}",
        observations.len(),
        labels.into_iter().collect::<Vec<_>>().join(", "),
        base.description
    );
    Calibration {
        observations: observations.len(),
        ridge,
        categories,
        before: Accuracy::of(&column(|p| p.estimated), &measured),
        after: Accuracy::of(&column(|p| p.fitted), &measured),
        held_out: Accuracy::of(&column(|p| p.held_out), &measured),
        predictions,
        profile: profile(base, &all, description),
    }
}

/// `calibration` as text.
pub fn render(calibration: &Calibration) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{} observations, ridge {}",
        calibration.observations, calibration.ridge
    );
    let _ = writeln!(
        out,
        "{:<17} {:>10} {:>8}",
        "category", "multiplier", "share"
    );
    for category in &calibration.categories {
        if category.fitted {
            let _ = writeln!(
                out,
                "{:<17} {:>10.3} {:>7.1}%",
                category.category.name(),
                category.multiplier,
                category.estimated_share * 100.0
            );
        }
    }
    let _ = writeln!(
        out,
        "{:<10} {:>12} {:>13} {:>10} {:>9} {:>8}",
        "accuracy", "median p/m", "median factor", "max factor", "within 2x", "log corr"
    );
    for (name, accuracy) in [
        ("before", calibration.before),
        ("fitted", calibration.after),
        ("held out", calibration.held_out),
    ] {
        if let Some(a) = accuracy {
            let _ = writeln!(
                out,
                "{:<10} {:>12.3} {:>13.3} {:>10.2} {:>8.0}% {:>8.3}",
                name,
                a.median_ratio,
                a.median_factor,
                a.max_factor,
                a.within_2x * 100.0,
                a.log_correlation
            );
        }
    }
    let _ = writeln!(
        out,
        "{:<40} {:>4} {:>10} {:>10} {:>10} {:>10}",
        "run / mode", "q", "measured", "estimated", "fitted", "held out"
    );
    for p in &calibration.predictions {
        let _ = writeln!(
            out,
            "{:<40} {:>4} {:>10.3} {:>10.3} {:>10.3} {:>10.3}",
            format!("{} / {}", p.label, p.mode),
            p.query,
            p.measured,
            p.estimated,
            p.fitted,
            p.held_out
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation(query: u8, estimated: [f64; CATEGORIES], measured: f64) -> Observation {
        Observation {
            label: "run".to_string(),
            mode: "single".to_string(),
            query,
            estimated,
            measured,
            samples: 3,
        }
    }

    fn breakdown(scan: f64, compute: f64, serial: f64) -> [f64; CATEGORIES] {
        let mut estimated = [0.0; CATEGORIES];
        estimated[Category::Scan.index()] = scan;
        estimated[Category::Compute.index()] = compute;
        estimated[Category::Serial.index()] = serial;
        estimated
    }

    #[test]
    fn fits_recover_the_multipliers_that_made_the_times() {
        // Measured times made with scan 2x, compute 0.5x and serial 3x.
        let truth = |b: [f64; CATEGORIES]| 2.0 * b[0] + 0.5 * b[1] + 3.0 * b[2];
        let observations: Vec<Observation> = [
            breakdown(10.0, 1.0, 0.1),
            breakdown(1.0, 10.0, 0.5),
            breakdown(2.0, 2.0, 4.0),
            breakdown(5.0, 0.5, 1.0),
            breakdown(0.5, 6.0, 0.2),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, b)| observation(i as u8 + 1, b, truth(b)))
        .collect();
        let fitted = fit(&observations, 0.0);
        for (category, expected) in [
            (Category::Scan, 2.0),
            (Category::Compute, 0.5),
            (Category::Serial, 3.0),
        ] {
            let multiplier = fitted.multiplier(category);
            assert!(
                (multiplier - expected).abs() < 1e-3 * expected,
                "{category:?}: {multiplier}"
            );
        }
        // Nothing exercised spill or the distributed categories.
        assert_eq!(fitted.multiplier(Category::Spill), 1.0);
        assert!(!fitted.fitted[Category::Network.index()]);
        for o in &observations {
            assert!((fitted.predict(o) / o.measured - 1.0).abs() < 1e-3);
        }
        // The pull toward 1 shrinks multipliers, never past 1.
        let pulled = fit(&observations, 100.0);
        let scan = pulled.multiplier(Category::Scan);
        assert!(scan > 1.0 && scan < 2.0, "{scan}");
    }

    #[test]
    fn profiles_divide_throughputs_and_scale_cores() {
        let base = ReferenceBudget::default();
        let mut fitted = Fit::identity();
        fitted.multipliers[Category::Scan.index()] = 2.0;
        fitted.multipliers[Category::Compute.index()] = 0.5;
        fitted.multipliers[Category::Serial.index()] = 0.25;
        fitted.multipliers[Category::ScalesStages.index()] = 3.0;
        let budget = profile(&base, &fitted, "calibrated".to_string());
        assert_eq!(
            budget.scan_bytes_per_second,
            base.scan_bytes_per_second / 2.0
        );
        assert_eq!(
            budget.operator_rows_per_second,
            base.operator_rows_per_second * 2.0
        );
        // Serial work is half as long relative to compute: half the cores.
        assert_eq!(budget.cores, base.cores / 2);
        assert_eq!(budget.scales_stage_seconds, base.scales_stage_seconds * 3.0);
        assert_eq!(budget.spill_bytes_per_second, base.spill_bytes_per_second);
        assert_eq!(budget.weights, base.weights);
        assert_eq!(budget.invalid(), None);
    }

    #[test]
    fn accuracy_reads_factors_either_way() {
        let accuracy = Accuracy::of(&[2.0, 1.0, 0.25, 3.0], &[1.0, 1.0, 1.0, 3.0]).unwrap();
        assert_eq!(accuracy.max_factor, 4.0);
        assert_eq!(accuracy.within_2x, 0.75);
        assert_eq!(accuracy.median_factor, 1.5);
        assert!(Accuracy::of(&[], &[]).is_none());
    }

    #[test]
    fn observations_take_medians_of_measured_runs_by_the_mode_that_ran() {
        let sample = |mode: &str, iteration: usize, warmup: bool, ms: f64| {
            let line = serde_json::json!({
                "label": "sf1", "mode": "auto", "query": 3, "stream": 0,
                "iteration": iteration, "warmup": warmup,
                "started_at": "2026-12-04T00:00:00Z", "endpoint": "http://node",
                "http_status": 202, "submit_ms": 1.0, "total_ms": ms + 5.0,
                "row_count": 10, "result_bytes": 100, "verified": true,
                "execution": {"mode": mode, "estimate": {"breakdown": {
                    "scan": 1.0, "compute": 2.0, "serial": 0.0, "spill": 0.0,
                    "exchange": 0.5, "stages": 0.1, "output": 0.0}}},
                "stats": {"execution_ms": ms},
            });
            serde_json::from_value::<Sample>(line).unwrap()
        };
        let samples = vec![
            sample("streaming", 0, true, 9000.0),
            sample("streaming", 0, false, 3000.0),
            sample("streaming", 1, false, 1000.0),
            sample("streaming", 2, false, 2000.0),
            sample("single", 0, false, 4000.0),
        ];
        let observations = observations(&samples);
        assert_eq!(observations.len(), 2);
        let single = &observations[0];
        assert_eq!((single.mode.as_str(), single.samples), ("single", 1));
        // Single runs have no exchanges.
        assert_eq!(single.estimate(), 3.0);
        let streaming = &observations[1];
        assert_eq!(streaming.measured, 2.0);
        assert_eq!(streaming.samples, 3);
        assert_eq!(streaming.estimated[Category::Network.index()], 0.5);
        assert_eq!(streaming.estimated[Category::StreamingStages.index()], 0.1);
        assert_eq!(streaming.estimated[Category::Storage.index()], 0.0);
    }
}
