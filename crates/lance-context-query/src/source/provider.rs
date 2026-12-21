//! DataFusion table provider over one bound Lance dataset version.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, Mutex};

use arrow_schema::SchemaRef;
use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::common::stats::Precision;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, Result, ScalarValue, Statistics};
use datafusion::datasource::{TableProvider, TableType};
use datafusion::logical_expr::utils::conjunction;
use datafusion::logical_expr::{Expr, Operator, TableProviderFilterPushDown, Volatility};
use datafusion::physical_plan::ExecutionPlan;

use super::binding::{BoundDataset, DatasetOpener};
use super::exec::{LanceScanExec, ScanWork};
use super::sample::{pick_fragments, sample_filter, FilterSample, SampleConfig};
use super::spec::{LanceScanSpec, ScanOptions};
use super::split::{split_fragments, FragmentWork};
use crate::cost::estimate::logical_selectivity;

/// Scan planning settings for [`LanceSqlTableProvider`].
#[derive(Debug, Clone, Default)]
pub struct ScanConfig {
    /// Maximum local partitions per scan. Defaults to the session's target
    /// partitions; a scan never has more partitions than fragments (minimum 1).
    pub max_partitions: Option<usize>,
    pub options: ScanOptions,
    /// How scans of large tables measure their filters' selectivity.
    pub sample: SampleConfig,
}

/// A read-only SQL table bound to one committed Lance dataset version.
///
/// Every scan of the provider reads the same bound version, so aliases,
/// repeated references and self-joins in one query observe one snapshot.
pub struct LanceSqlTableProvider {
    table: String,
    bound: BoundDataset,
    opener: Arc<dyn DatasetOpener>,
    config: ScanConfig,
    /// Each filter's sample, by the filter (unqualified): a query planned
    /// again, with other join options, reads nothing, and its scans estimate
    /// what the first planning's did.
    samples: Mutex<HashMap<Expr, Option<FilterSample>>>,
}

impl fmt::Debug for LanceSqlTableProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LanceSqlTableProvider")
            .field("table", &self.table)
            .field("dataset", &self.bound.reference)
            .finish()
    }
}

impl LanceSqlTableProvider {
    pub fn new(
        table: impl Into<String>,
        bound: BoundDataset,
        opener: Arc<dyn DatasetOpener>,
        config: ScanConfig,
    ) -> Self {
        Self {
            table: table.into(),
            bound,
            opener,
            config,
            samples: Mutex::default(),
        }
    }

    pub fn table_name(&self) -> &str {
        &self.table
    }

    pub fn bound(&self) -> &BoundDataset {
        &self.bound
    }

    /// Lance field ids (including nested children) for the named top-level
    /// columns.
    fn field_ids(&self, columns: &HashSet<String>) -> HashSet<i32> {
        fn collect(field: &lance_core::datatypes::Field, out: &mut HashSet<i32>) {
            out.insert(field.id);
            for child in &field.children {
                collect(child, out);
            }
        }
        let mut ids = HashSet::new();
        for field in &self.bound.dataset.schema().fields {
            if columns.contains(&field.name) {
                collect(field, &mut ids);
            }
        }
        ids
    }
}

impl LanceSqlTableProvider {
    /// The rows `filter` keeps in a sample of the table, when the table is
    /// large enough for a wrong guess to matter and the guess is a guess.
    async fn sample(
        &self,
        filter: &Expr,
        fragments: &[FragmentWork],
        state: &dyn Session,
    ) -> Option<FilterSample> {
        let config = &self.config.sample;
        if !config.enabled() || !logical_selectivity(filter).1 {
            return None;
        }
        let table_rows: u64 = fragments.iter().filter_map(|fragment| fragment.rows).sum();
        if table_rows < config.min_table_rows {
            return None;
        }
        if let Some(sampled) = self.sampled(filter) {
            return sampled;
        }
        let rows: Vec<Option<u64>> = fragments.iter().map(|fragment| fragment.rows).collect();
        // `fragments` lists the manifest's fragments in order.
        let manifest = &self.bound.dataset.manifest().fragments;
        let picked = pick_fragments(&rows, config.fragments)
            .into_iter()
            .filter_map(|index| manifest.get(index).cloned())
            .collect();
        let sampled = sample_filter(&self.bound.dataset, picked, filter, config, state).await;
        // Two scans that sampled the same filter at once keep the first
        // answer, as every later scan does.
        *self
            .samples
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(filter.clone())
            .or_insert(sampled)
    }

    /// The sample an earlier scan took of `filter`, if one did.
    fn sampled(&self, filter: &Expr) -> Option<Option<FilterSample>> {
        self.samples
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(filter)
            .copied()
    }
}

/// Whether Lance evaluates `expr` exactly as DataFusion would, so the filter
/// can be removed from above the scan.
///
/// Lance evaluates pushed filters with DataFusion expressions (plus scalar
/// indexes that cover a subset of fragments, rechecking unindexed fragments),
/// so any deterministic, self-contained predicate over this table's columns
/// qualifies. Subqueries, outer references, unbound parameters, aggregates,
/// windows and volatile functions are left to DataFusion, and so are ranges
/// over floating-point values ([`float_range`]).
fn exact_pushdown(expr: &Expr, schema: &SchemaRef) -> bool {
    let mut pushable = true;
    let _ = expr.apply(|node| {
        let ok = match node {
            Expr::Column(column) => schema.field_with_name(&column.name).is_ok(),
            Expr::ScalarSubquery(_)
            | Expr::Exists(_)
            | Expr::InSubquery(_)
            | Expr::SetComparison(_)
            | Expr::OuterReferenceColumn(..)
            | Expr::Placeholder(_)
            | Expr::AggregateFunction(_)
            | Expr::WindowFunction(_)
            | Expr::GroupingSet(_)
            | Expr::Unnest(_) => false,
            #[allow(deprecated)]
            Expr::Wildcard { .. } => false,
            Expr::ScalarFunction(function) => {
                function.func.signature().volatility != Volatility::Volatile
            }
            node => !float_range(node, schema),
        };
        if ok {
            Ok(TreeNodeRecursion::Continue)
        } else {
            pushable = false;
            Ok(TreeNodeRecursion::Stop)
        }
    });
    pushable
}

/// Whether `expr` orders floating-point values: `<`, `<=`, `>` or `>=` with
/// a floating-point column, constant or cast on either side, or BETWEEN
/// over one.
///
/// DataFusion orders floats totally: -NaN before every other value, NaN
/// after, -0.0 before 0.0. Lance's ZoneMap index leaves NaN out of a zone's
/// bounds: a range it answers skips every zone holding only NaN, and with a
/// NaN lower bound of either sign keeps only zones holding a NaN. So it
/// loses rows the range keeps: `x > 1.0` loses the rows of zones holding
/// only NaN, and `x >= -NaN` those of every zone without a NaN too. Such
/// ranges therefore never reach Lance, here or in runtime filters
/// (`to_lance` in runtime_filter.rs). Equality and lists agree with
/// DataFusion and still do.
fn float_range(expr: &Expr, schema: &SchemaRef) -> bool {
    let floating = |expr: &Expr| match expr {
        Expr::Column(column) => schema
            .field_with_name(&column.name)
            .is_ok_and(|field| field.data_type().is_floating()),
        Expr::Literal(value, _) => value.data_type().is_floating(),
        Expr::Cast(cast) => cast.field.data_type().is_floating(),
        Expr::TryCast(cast) => cast.field.data_type().is_floating(),
        _ => false,
    };
    match expr {
        Expr::BinaryExpr(binary) => {
            matches!(
                binary.op,
                Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
            ) && (floating(&binary.left) || floating(&binary.right))
        }
        Expr::Between(between) => {
            floating(&between.expr) || floating(&between.low) || floating(&between.high)
        }
        _ => false,
    }
}

/// Strip table qualifiers: Lance resolves columns against its own schema.
fn unqualify(expr: Expr) -> Result<Expr> {
    expr.transform(|node| match node {
        Expr::Column(column) if column.relation.is_some() => Ok(Transformed::yes(Expr::Column(
            Column::new_unqualified(column.name),
        ))),
        other => Ok(Transformed::no(other)),
    })
    .map(|transformed| transformed.data)
}

#[async_trait]
impl TableProvider for LanceSqlTableProvider {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.bound.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let full = &self.bound.schema;
        let (schema, columns): (SchemaRef, Vec<String>) = match projection {
            Some(indices) => (
                Arc::new(full.project(indices)?),
                indices
                    .iter()
                    .map(|i| full.field(*i).name().clone())
                    .collect(),
            ),
            None => (
                Arc::clone(full),
                full.fields().iter().map(|f| f.name().clone()).collect(),
            ),
        };
        // A filter that is always true (subquery decorrelation leaves some)
        // filters nothing; without it, equal subqueries scan alike.
        let filter = conjunction(
            filters
                .iter()
                .filter(|filter| {
                    !matches!(filter, Expr::Literal(ScalarValue::Boolean(Some(true)), _))
                })
                .cloned()
                .map(unqualify)
                .collect::<Result<Vec<_>>>()?,
        );

        // Estimate the bytes Lance reads: projected columns plus filter inputs.
        let mut read_columns: HashSet<String> = columns.iter().cloned().collect();
        if let Some(filter) = &filter {
            for column in filter.column_refs() {
                read_columns.insert(column.name.clone());
            }
        }
        let field_ids = self.field_ids(&read_columns);
        let fragments: Vec<FragmentWork> = self
            .bound
            .dataset
            .manifest()
            .fragments
            .iter()
            .map(|fragment| FragmentWork::of(fragment, Some(&field_ids)))
            .collect();

        let target = self
            .config
            .max_partitions
            .unwrap_or_else(|| state.config().target_partitions())
            .max(1);
        let partitions = split_fragments(&fragments, target.min(fragments.len()).max(1));
        let filter_selectivity = filter.as_ref().map(|_| {
            let percent = state.config_options().optimizer.default_filter_selectivity;
            (f64::from(percent) / 100.0).clamp(0.0, 1.0)
        });
        let filter_sample = match &filter {
            Some(filter) => self.sample(filter, &fragments, state).await,
            None => None,
        };

        let spec = LanceScanSpec {
            table: self.table.clone(),
            dataset: self.bound.reference.clone(),
            columns,
            filter,
            limit,
            partitions,
            schema,
            options: self.config.options.clone(),
        };
        let work = ScanWork {
            fragments,
            filter_selectivity,
            filter_sample,
        };
        Ok(Arc::new(LanceScanExec::new(
            spec,
            Arc::clone(&self.opener),
            Some(work),
        )?))
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        Ok(filters
            .iter()
            .map(|filter| {
                if exact_pushdown(filter, &self.bound.schema) {
                    TableProviderFilterPushDown::Exact
                } else {
                    TableProviderFilterPushDown::Unsupported
                }
            })
            .collect())
    }

    fn statistics(&self) -> Option<Statistics> {
        let mut statistics = Statistics::new_unknown(&self.bound.schema);
        let rows = self
            .bound
            .dataset
            .manifest()
            .fragments
            .iter()
            .map(|f| f.num_rows())
            .try_fold(0usize, |acc, rows| rows.map(|r| acc.saturating_add(r)));
        if let Some(rows) = rows {
            statistics.num_rows = Precision::Exact(rows);
        }
        Some(statistics)
    }
}
