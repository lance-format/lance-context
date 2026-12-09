//! The query engine: per-query sessions over the catalog, read-only
//! validation, parameter binding, planning and execution.

mod cooperative;

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::SchemaRef;
use datafusion::catalog::{CatalogProviderList, MemoryCatalogProviderList};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::TableReference;
use datafusion::execution::context::SQLOptions;
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::execution::{SendableRecordBatchStream, SessionState, SessionStateBuilder};
use datafusion::logical_expr::LogicalPlan;
use datafusion::physical_plan::{execute_stream, ExecutionPlan};
use datafusion::prelude::{SessionConfig, SessionContext};

use crate::catalog::{
    LanceCatalog, ListingScope, QueryBindings, TableBinding, TableDirectory, TableKey,
};
use crate::codec::EmptyJoinProjections;
use crate::error::QueryError;
use crate::resources::{query_runtime_env, QueryMemoryPool};
use crate::source::{
    DatasetOpener, LanceScanExec, NullEqualJoinFilters, RuntimeFilterCarry, RuntimeFilterOptions,
    ScanConfig,
};
use crate::sql::{parse_read_only, QueryParams, StatementKind, ValidatedStatement};

use self::cooperative::CooperativeJoins;

const INFORMATION_SCHEMA: &str = "information_schema";

/// Node-level engine settings.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// SQL catalog name for the registries.
    pub catalog: String,
    /// Schema (store kind) for unqualified table names.
    pub default_schema: String,
    /// Session time zone, fixed for the whole query on every node.
    pub time_zone: String,
    /// Target partitions of local plans.
    pub target_partitions: usize,
    /// Target rows per batch.
    pub batch_size: usize,
    /// Maximum number of tables one query may bind.
    pub max_tables_per_query: usize,
    /// sqlparser dialect name.
    pub sql_dialect: String,
    /// Maximum parser recursion depth.
    pub sql_recursion_limit: usize,
    pub scan: ScanConfig,
    /// Give DataFusion's optimizer the estimates of [`crate::cost`] for
    /// every plan node, so it builds hash tables on the smaller side of a
    /// join; otherwise only Lance scans report statistics.
    pub cost_based_joins: bool,
    /// A hash join collects its build input into one hash table (which
    /// distributed plans broadcast to every task) when that input's
    /// estimated bytes are below `join_collect_max_bytes` or, without a byte
    /// estimate, its estimated rows are below `join_collect_max_rows`;
    /// otherwise it partitions both inputs by key. DataFusion's
    /// `hash_join_single_partition_threshold` and `..._rows`; 0 partitions
    /// every hash join that can be partitioned.
    pub join_collect_max_bytes: usize,
    pub join_collect_max_rows: usize,
    /// Bytes of the node's memory pool one query may hold; `None` lets a
    /// query use the whole pool.
    pub query_memory_limit: Option<usize>,
    /// Lance scans apply the filters hash joins and top-k sorts derive while
    /// the query runs (see `source::runtime_filter`).
    pub runtime_filters: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        let cpus = std::thread::available_parallelism().map_or(4, |n| n.get());
        Self {
            catalog: "lance".to_string(),
            default_schema: "generic".to_string(),
            time_zone: "+00:00".to_string(),
            target_partitions: cpus.clamp(1, 16),
            batch_size: 8192,
            max_tables_per_query: 256,
            sql_dialect: "generic".to_string(),
            sql_recursion_limit: 50,
            scan: ScanConfig::default(),
            cost_based_joins: true,
            join_collect_max_bytes: 1024 * 1024,
            join_collect_max_rows: 128 * 1024,
            query_memory_limit: None,
            runtime_filters: true,
        }
    }
}

/// An explicit dataset version for one table of a request.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VersionPin {
    /// Catalog; defaults to the request's default catalog.
    #[serde(default)]
    pub catalog: Option<String>,
    /// Schema (store kind); defaults to the request's default schema.
    #[serde(default)]
    pub schema: Option<String>,
    /// Table name, exactly as registered (no quoting or case folding).
    pub table: String,
    pub version: u64,
}

/// One query to prepare, independent of the transport that received it.
#[derive(Debug, Clone, Default)]
pub struct QueryRequest {
    pub sql: String,
    pub params: Option<QueryParams>,
    /// Overrides [`EngineConfig::catalog`] as the default catalog.
    pub default_catalog: Option<String>,
    /// Overrides [`EngineConfig::default_schema`].
    pub default_schema: Option<String>,
    /// Versions to bind instead of each table's latest version.
    pub versions: Vec<VersionPin>,
    /// Who the request acts for, as the transport that received it tells
    /// principals apart (the HTTP API: a digest of the request's
    /// `Authorization` header); `None` for anonymous requests. Staged
    /// queries share stage cache entries only within one scope.
    pub authorization_scope: Option<String>,
}

/// Planning-time estimate of the source data a plan reads.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct WorkEstimate {
    /// Lance scans in the plan.
    pub scans: usize,
    /// Fragments the scans read.
    pub fragments: usize,
    /// Rows the scans read before filtering, when every scan knows.
    pub rows: Option<u64>,
    /// Stored bytes of the columns the scans read, when every scan knows.
    pub bytes: Option<u64>,
}

/// A validated, bound and planned query, ready to execute.
pub struct PreparedQuery {
    session: SessionContext,
    kind: StatementKind,
    logical_plan: LogicalPlan,
    physical_plan: Arc<dyn ExecutionPlan>,
    bindings: Vec<TableBinding>,
    /// For `EXPLAIN`, the explained statement, planned as if it ran.
    explained: Option<Box<PreparedQuery>>,
    /// The query's view of the node's memory pool.
    memory: Arc<QueryMemoryPool>,
    /// See [`QueryRequest::authorization_scope`].
    authorization_scope: Option<String>,
}

impl PreparedQuery {
    /// The query's view of the node's memory pool: what it holds, and the
    /// most it held at once.
    pub fn memory(&self) -> &Arc<QueryMemoryPool> {
        &self.memory
    }

    pub fn kind(&self) -> StatementKind {
        self.kind
    }

    /// For `EXPLAIN` (without `ANALYZE`), the statement it explains, planned
    /// in the same session as if it ran, so that it can be routed and
    /// described without executing.
    pub fn explained(&self) -> Option<&PreparedQuery> {
        self.explained.as_deref()
    }

    /// The result schema.
    pub fn schema(&self) -> SchemaRef {
        self.physical_plan.schema()
    }

    /// The version every referenced table is bound to, ordered by name.
    pub fn bindings(&self) -> &[TableBinding] {
        &self.bindings
    }

    /// Who the query acts for (see [`QueryRequest::authorization_scope`]).
    pub fn authorization_scope(&self) -> Option<&str> {
        self.authorization_scope.as_deref()
    }

    pub fn logical_plan(&self) -> &LogicalPlan {
        &self.logical_plan
    }

    pub fn physical_plan(&self) -> &Arc<dyn ExecutionPlan> {
        &self.physical_plan
    }

    /// The query's session, with its catalog, configuration and runtime.
    pub fn session(&self) -> &SessionContext {
        &self.session
    }

    /// The source work the physical plan reads.
    pub fn estimate(&self) -> WorkEstimate {
        estimate(&self.physical_plan)
    }

    /// Execute locally, streaming batches in the plan's output order.
    pub fn execute(&self) -> Result<SendableRecordBatchStream, QueryError> {
        execute_stream(Arc::clone(&self.physical_plan), self.session.task_ctx())
            .map_err(QueryError::from)
    }
}

/// Sum the planning estimates of every Lance scan in `plan`.
pub fn estimate(plan: &Arc<dyn ExecutionPlan>) -> WorkEstimate {
    let mut total = WorkEstimate {
        rows: Some(0),
        bytes: Some(0),
        ..Default::default()
    };
    let _ = plan.apply(|node| {
        if let Some(scan) = node.downcast_ref::<LanceScanExec>() {
            total.scans += 1;
            total.fragments += scan.spec().fragment_count();
            let work = scan.work();
            total.rows = total
                .rows
                .zip(work.and_then(|w| w.rows()))
                .map(|(a, b)| a.saturating_add(b));
            total.bytes = total
                .bytes
                .zip(work.and_then(|w| w.bytes()))
                .map(|(a, b)| a.saturating_add(b));
        }
        Ok(TreeNodeRecursion::Continue)
    });
    total
}

/// Plans and runs read-only SQL over the table directory.
#[derive(Debug, Clone)]
pub struct QueryEngine {
    config: Arc<EngineConfig>,
    directory: Arc<dyn TableDirectory>,
    opener: Arc<dyn DatasetOpener>,
    runtime: Arc<RuntimeEnv>,
}

impl QueryEngine {
    /// `runtime` holds the node's shared memory pool and spill configuration.
    pub fn new(
        config: EngineConfig,
        directory: Arc<dyn TableDirectory>,
        opener: Arc<dyn DatasetOpener>,
        runtime: Arc<RuntimeEnv>,
    ) -> Self {
        Self {
            config: Arc::new(config),
            directory,
            opener,
            runtime,
        }
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn directory(&self) -> &Arc<dyn TableDirectory> {
        &self.directory
    }

    pub fn opener(&self) -> &Arc<dyn DatasetOpener> {
        &self.opener
    }

    pub fn runtime(&self) -> &Arc<RuntimeEnv> {
        &self.runtime
    }

    /// Validate, bind and plan one query.
    pub async fn prepare(&self, request: &QueryRequest) -> Result<PreparedQuery, QueryError> {
        let statement = parse_read_only(
            &request.sql,
            &self.config.sql_dialect,
            self.config.sql_recursion_limit,
        )?;
        let kinds = self.directory.kinds();
        let default_catalog = request
            .default_catalog
            .clone()
            .unwrap_or_else(|| self.config.catalog.clone());
        if default_catalog != self.config.catalog {
            return Err(QueryError::invalid_request(format!(
                "unknown catalog {default_catalog:?}; this engine serves catalog {:?}",
                self.config.catalog
            )));
        }
        let default_schema = request
            .default_schema
            .clone()
            .unwrap_or_else(|| self.config.default_schema.clone());
        if !kinds.contains(&default_schema) {
            return Err(QueryError::invalid_request(format!(
                "unknown schema {default_schema:?}; schemas are {kinds:?}"
            )));
        }
        let pins = self.pins(request, &default_catalog, &default_schema, &kinds)?;

        let bindings = Arc::new(QueryBindings::new(pins, self.config.max_tables_per_query));
        let catalog = Arc::new(LanceCatalog::new(
            self.config.catalog.clone(),
            Arc::clone(&self.directory),
            Arc::clone(&self.opener),
            Arc::clone(&bindings),
            self.config.scan.clone(),
        ));
        let memory = Arc::new(QueryMemoryPool::new(
            Arc::clone(&self.runtime.memory_pool),
            self.config.query_memory_limit,
        ));
        let runtime = query_runtime_env(&self.runtime, Arc::clone(&memory))?;
        let state = self.session_state(
            &default_catalog,
            &default_schema,
            Arc::clone(&catalog),
            runtime,
        );

        let scope = listing_scope(&state, &statement, &default_catalog, &default_schema)?;
        if let Some(scope) = &scope {
            catalog.load_listing(scope).await?;
        }
        let kind = statement.kind;
        let explained_kind = statement.explained;
        let plan = state.statement_to_plan(statement.statement).await?;
        SQLOptions::new()
            .with_allow_ddl(false)
            .with_allow_dml(false)
            .with_allow_statements(false)
            .verify_plan(&plan)
            .map_err(|error| QueryError::not_allowed(error.to_string()))?;
        let plan = match &request.params {
            Some(params) => plan.with_param_values(params.to_param_values()?)?,
            None => plan,
        };
        let mut unbound: Vec<String> = plan.get_parameter_names()?.into_iter().collect();
        if !unbound.is_empty() {
            unbound.sort();
            return Err(QueryError::invalid_request(format!(
                "missing values for parameters {}",
                unbound.join(", ")
            )));
        }
        let physical_plan = state.create_physical_plan(&plan).await?;
        let explained = match (&plan, explained_kind) {
            (LogicalPlan::Explain(explain), Some(explained_kind))
                if kind == StatementKind::Explain =>
            {
                let logical_plan = explain.plan.as_ref().clone();
                let physical_plan = state.create_physical_plan(&logical_plan).await?;
                Some((explained_kind, logical_plan, physical_plan))
            }
            _ => None,
        };
        // A pin that matches no table the query reads would otherwise be
        // ignored silently, and the query would read the latest version.
        // Discovery statements bind tables while they execute, so they are
        // exempt.
        if scope.is_none() {
            let unused = bindings.unused_pins().await;
            if !unused.is_empty() {
                let names: Vec<_> = unused.iter().map(ToString::to_string).collect();
                return Err(QueryError::invalid_request(format!(
                    "version pins match no table the query reads: {}",
                    names.join(", ")
                )));
            }
        }
        let bindings = bindings.bindings().await;
        let session = SessionContext::new_with_state(state);
        let explained = explained.map(|(kind, logical_plan, physical_plan)| {
            Box::new(PreparedQuery {
                session: session.clone(),
                kind,
                logical_plan,
                physical_plan,
                bindings: bindings.clone(),
                explained: None,
                memory: Arc::clone(&memory),
                authorization_scope: request.authorization_scope.clone(),
            })
        });
        Ok(PreparedQuery {
            session,
            kind,
            logical_plan: plan,
            physical_plan,
            bindings,
            explained,
            memory,
            authorization_scope: request.authorization_scope.clone(),
        })
    }

    fn pins(
        &self,
        request: &QueryRequest,
        default_catalog: &str,
        default_schema: &str,
        kinds: &[String],
    ) -> Result<HashMap<TableKey, u64>, QueryError> {
        let mut pins = HashMap::new();
        for pin in &request.versions {
            let key = TableKey::new(
                pin.catalog.as_deref().unwrap_or(default_catalog),
                pin.schema.as_deref().unwrap_or(default_schema),
                pin.table.as_str(),
            );
            if key.catalog != self.config.catalog || !kinds.contains(&key.schema) {
                return Err(QueryError::invalid_request(format!(
                    "version pin for unknown table {key}"
                )));
            }
            if let Some(previous) = pins.insert(key.clone(), pin.version) {
                if previous != pin.version {
                    return Err(QueryError::invalid_request(format!(
                        "conflicting version pins for {key}: {previous} and {}",
                        pin.version
                    )));
                }
            }
        }
        Ok(pins)
    }

    fn session_state(
        &self,
        default_catalog: &str,
        default_schema: &str,
        catalog: Arc<LanceCatalog>,
        runtime: Arc<RuntimeEnv>,
    ) -> SessionState {
        let mut config = SessionConfig::new()
            .with_information_schema(true)
            .with_create_default_catalog_and_schema(false)
            .with_default_catalog_and_schema(default_catalog, default_schema)
            .with_target_partitions(self.config.target_partitions)
            .with_batch_size(self.config.batch_size);
        config.options_mut().execution.time_zone = Some(self.config.time_zone.clone());
        // Plan uncorrelated scalar subqueries as joins, as DataFusion
        // Distributed requires, so the plan that is routed is also the plan a
        // distributed backend can run.
        config
            .options_mut()
            .optimizer
            .enable_physical_uncorrelated_scalar_subquery = false;
        if self.config.cost_based_joins {
            config.options_mut().optimizer.use_statistics_registry = true;
        }
        let optimizer = &mut config.options_mut().optimizer;
        optimizer.hash_join_single_partition_threshold = self.config.join_collect_max_bytes;
        optimizer.hash_join_single_partition_threshold_rows = self.config.join_collect_max_rows;
        // Joins and top-k sorts make runtime filters only for scans that take
        // them: Lance scans do in sessions that ask, which run
        // `NullEqualJoinFilters` to take those of joins that need NULL keys
        // back off, and `RuntimeFilterCarry` to tell the scans what the rows
        // their filters remove would cost before reaching the joins. Those of `min`/`max` aggregations stay off: in DataFusion
        // 54 a partition whose accumulator has no value yet (it saw no rows,
        // or only nulls) resets the shared `min` bound to null, and the
        // filter then leaves that aggregate out, dropping rows that change
        // its result.
        let optimizer = &mut config.options_mut().optimizer;
        optimizer.enable_dynamic_filter_pushdown = self.config.runtime_filters;
        optimizer.enable_join_dynamic_filter_pushdown = self.config.runtime_filters;
        optimizer.enable_topk_dynamic_filter_pushdown = self.config.runtime_filters;
        optimizer.enable_aggregate_dynamic_filter_pushdown = false;
        config
            .options_mut()
            .extensions
            .insert(RuntimeFilterOptions {
                enabled: self.config.runtime_filters,
            });
        let catalogs = MemoryCatalogProviderList::new();
        catalogs.register_catalog(self.config.catalog.clone(), catalog);
        let mut builder = SessionStateBuilder::new()
            .with_config(config)
            .with_runtime_env(runtime)
            .with_catalog_list(Arc::new(catalogs))
            .with_default_features()
            .with_physical_optimizer_rule(Arc::new(NullEqualJoinFilters))
            .with_physical_optimizer_rule(Arc::new(RuntimeFilterCarry))
            // Tasks decode the plan: keep joins that project no columns
            // encodable.
            .with_physical_optimizer_rule(Arc::new(EmptyJoinProjections))
            // Last, so that the rules before it see each join's own parent
            // and probe side. Workers run filter pushdown and the two runtime
            // filter rules again on task plans that hold the wrappers
            // (`within_task`): filters pass through a wrapper, and
            // `RuntimeFilterCarry` counts it as an operator of 1 ns a row.
            .with_physical_optimizer_rule(Arc::new(CooperativeJoins));
        if self.config.cost_based_joins {
            builder = builder.with_statistics_registry(crate::cost::statistics_registry());
        }
        crate::functions::replace_in(&mut builder);
        let mut state = builder.build();
        // Fix the query start time so `now()` and related functions fold to
        // one constant during planning, as `SessionContext::state` would.
        state.mark_start_execution();
        state
    }
}

/// Which table names a discovery statement must see, if it reads
/// `information_schema` at all. `SHOW COLUMNS` sees only its own table, so it
/// never binds every registered table.
fn listing_scope(
    state: &SessionState,
    statement: &ValidatedStatement,
    default_catalog: &str,
    default_schema: &str,
) -> Result<Option<ListingScope>, QueryError> {
    let mut discovery = false;
    let mut tables = Vec::new();
    for reference in state.resolve_table_references(&statement.statement)? {
        let resolved = TableReference::resolve(reference, default_catalog, default_schema);
        if resolved.schema.as_ref() == INFORMATION_SCHEMA {
            discovery = true;
        } else {
            tables.push(TableKey::new(
                resolved.catalog.as_ref(),
                resolved.schema.as_ref(),
                resolved.table.as_ref(),
            ));
        }
    }
    if !discovery {
        return Ok(None);
    }
    Ok(Some(if statement.kind == StatementKind::ShowColumns {
        ListingScope::Tables(tables)
    } else {
        ListingScope::All
    }))
}
