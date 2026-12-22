//! The query engine: per-query sessions over the catalog, read-only
//! validation, parameter binding, planning and execution.

mod cooperative;
pub mod join_order;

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
use crate::cost::{estimate_plan, NodeEstimate};
use crate::distributed::Compression;
use crate::error::{ErrorCode, QueryError};
use crate::resources::{query_runtime_env, QueryMemoryPool, SpillDirectories};
use crate::source::{
    DatasetOpener, LanceScanExec, NullEqualJoinFilters, RuntimeFilterCarry, RuntimeFilterOptions,
    ScanConfig,
};
use crate::sql::{parse_read_only, QueryParams, StatementKind, ValidatedStatement};

use self::cooperative::CooperativeJoins;

pub use datafusion::common::config::SpillCompression;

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
    /// How sorts, aggregations and sort-merge and nested-loop joins compress
    /// the files they spill, in this node's queries and in the tasks its
    /// worker runs (DataFusion's `datafusion.execution.spill_compression`;
    /// repartitions spill uncompressed whatever it says).
    pub spill_compression: SpillCompression,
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
            spill_compression: SpillCompression::Uncompressed,
        }
    }
}

/// The spill compression a name selects, by the exchange codecs' names
/// ([`Compression`]): `none`, `lz4` (LZ4 frames) or `zstd`.
pub fn spill_compression(name: &str) -> Result<SpillCompression, QueryError> {
    match name {
        "none" => Ok(SpillCompression::Uncompressed),
        "lz4" => Ok(SpillCompression::Lz4Frame),
        "zstd" => Ok(SpillCompression::Zstd),
        other => Err(QueryError::invalid_request(format!(
            "unknown spill compression {other:?}; use none, lz4 or zstd"
        ))),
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
    /// How the query's streaming exchanges compress their messages, instead
    /// of the node's setting: a diagnostic override, for comparing codecs on
    /// the same processes. It has no effect where nothing is exchanged.
    pub exchange_compression: Option<Compression>,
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

/// How a query's hash joins are planned: DataFusion's
/// `hash_join_single_partition_threshold` and `..._rows`. A join collects
/// its build input into one hash table (broadcast to every task of a
/// distributed plan) when the input is estimated below `collect_max_bytes`
/// or, without a byte estimate, below `collect_max_rows` rows; otherwise it
/// partitions both inputs by key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct JoinPlanning {
    pub collect_max_bytes: usize,
    pub collect_max_rows: usize,
}

/// A validated, bound and planned query, ready to execute.
pub struct PreparedQuery {
    session: SessionContext,
    kind: StatementKind,
    logical_plan: LogicalPlan,
    /// `logical_plan` as DataFusion's optimizer rewrote it. Planning again
    /// starts here, so it repeats no logical rewrite: the bound versions,
    /// parameters and constants folded from the query's clock stay as they
    /// were.
    optimized_plan: LogicalPlan,
    physical_plan: Arc<dyn ExecutionPlan>,
    bindings: Vec<TableBinding>,
    /// For `EXPLAIN`, the explained statement, planned as if it ran.
    explained: Option<Box<PreparedQuery>>,
    /// The query's view of the node's memory pool.
    memory: Arc<QueryMemoryPool>,
    /// See [`QueryRequest::authorization_scope`].
    authorization_scope: Option<String>,
    /// See [`QueryRequest::exchange_compression`].
    exchange_compression: Option<Compression>,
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

    /// The exchange compression the request asked for, if any (see
    /// [`QueryRequest::exchange_compression`]).
    pub fn exchange_compression(&self) -> Option<Compression> {
        self.exchange_compression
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

    /// How the query's hash joins were planned.
    pub fn join_planning(&self) -> JoinPlanning {
        let state = self.session.state_ref();
        let state = state.read();
        let optimizer = &state.config().options().optimizer;
        JoinPlanning {
            collect_max_bytes: optimizer.hash_join_single_partition_threshold,
            collect_max_rows: optimizer.hash_join_single_partition_threshold_rows,
        }
    }

    /// Whether the [`JoinPlanning`] thresholds decide how the query's hash
    /// joins build, against the byte estimates of [`crate::cost`]: the
    /// session plans joins on those estimates (`cost_based_joins`), prefers
    /// hash joins, may partition them and may swap their inputs to build on
    /// the smaller one, with more than one target partition. Otherwise
    /// every join is planned the same way whatever the thresholds are, or
    /// builds on an input other than the one the thresholds are compared
    /// with.
    pub fn joins_follow_planning(&self) -> bool {
        let state = self.session.state_ref();
        let state = state.read();
        let options = state.config().options();
        options.optimizer.use_statistics_registry
            && options.optimizer.prefer_hash_join
            && options.optimizer.repartition_joins
            && options.optimizer.join_reordering
            && options.execution.target_partitions > 1
    }

    /// The query planned again from its optimized plan, in its session: the
    /// copy reads the same bound table versions with the same parameters,
    /// settings, clock (`now()`), memory pool, bindings, authorization scope
    /// and exchange compression, but its physical plan shares no operator
    /// with this one, so both can run at once. An operator keeps the state
    /// of its execution (a repartition's channels, a hash join's collected
    /// build side), which two executions of one operator would share. The
    /// copy explains no statement. The future borrows nothing from this
    /// query, so it can run on another task.
    pub fn replanned(
        &self,
    ) -> impl std::future::Future<Output = Result<PreparedQuery, QueryError>> + Send + 'static {
        // The session's own state: `SessionContext::state` would start the
        // query's clock again.
        let state = self.session.state_ref().read().clone();
        let session = self.session.clone();
        let copy = self.parts();
        async move {
            let physical_plan = plan_physically(&state, &copy.optimized_plan).await?;
            Ok(copy.into_query(session, physical_plan, None))
        }
    }

    /// The query planned again from its optimized plan with its hash joins
    /// planned as `joins` asks, in a copy of its session that keeps `joins`:
    /// its distributed plan, and any copy [`PreparedQuery::replanned`] makes
    /// of it, plan with them too. Everything else is as
    /// [`PreparedQuery::replanned`] keeps it, and the statement an `EXPLAIN`
    /// explains is planned again alike, so the explanation describes the
    /// plan that would run. Physical planning reads no data: a scan's
    /// filter sample is taken once per query
    /// ([`crate::source::LanceSqlTableProvider`]).
    pub fn replanned_with(
        &self,
        joins: JoinPlanning,
    ) -> impl std::future::Future<Output = Result<PreparedQuery, QueryError>> + Send + 'static {
        self.planned_again(Vec::new(), joins)
    }

    /// The regions of inner joins in the plan the query runs (for
    /// `EXPLAIN`, the statement it explains), in the order
    /// [`PreparedQuery::reordered`] takes orders for them (see
    /// [`join_order`]). Each region that may be joined in another order
    /// comes with an estimate of each of its leaves, from the leaf's
    /// physical plan, made on its own in the query's session: planning reads
    /// no data. A region with a leaf that cannot be planned on its own is
    /// not eligible. An `EXPLAIN` whose explanation is not of the plan of
    /// the statement it explains has none.
    pub fn join_regions(
        &self,
    ) -> impl std::future::Future<Output = Result<Vec<JoinRegion>, QueryError>> + Send + 'static
    {
        let state = self.session.state_ref().read().clone();
        let plan = self
            .explained
            .as_deref()
            .unwrap_or(self)
            .optimized_plan
            .clone();
        let explains_it = match (&self.explained, &self.optimized_plan) {
            (None, _) => true,
            (Some(explained), LogicalPlan::Explain(explain)) => {
                *explain.plan == explained.optimized_plan
            }
            (Some(_), _) => false,
        };
        async move {
            if !explains_it {
                return Ok(Vec::new());
            }
            let mut found = Vec::new();
            for mut region in join_order::regions(&plan) {
                let mut estimates = Vec::new();
                if region.ineligible.is_none() {
                    for (index, leaf) in region.leaves.iter().enumerate() {
                        match plan_physically(&state, leaf).await {
                            Ok(physical) => estimates.extend(
                                estimate_plan(&physical)
                                    .into_iter()
                                    .next()
                                    .map(|(_, estimate)| estimate),
                            ),
                            Err(error) => {
                                region.ineligible = Some(format!(
                                    "its input {} could not be planned on its own: {}",
                                    region.names[index], error.message
                                ));
                                estimates.clear();
                                break;
                            }
                        }
                    }
                }
                found.push(JoinRegion { region, estimates });
            }
            Ok(found)
        }
    }

    /// The query planned again with the regions of its inner joins joined
    /// in `orders`, one for each region [`PreparedQuery::join_regions`]
    /// lists (`None` keeps a region as routed; see [`join_order::rewrite`]),
    /// and its hash joins planned as `joins` asks; otherwise as
    /// [`PreparedQuery::replanned_with`] plans it. The copy keeps the plan
    /// so joined as its optimized plan, which its own copies plan again
    /// from. For `EXPLAIN`, the explanation and the statement it explains
    /// are both joined in `orders`, so that it shows the plan that would
    /// run.
    pub fn reordered(
        &self,
        orders: Vec<Option<Vec<usize>>>,
        joins: JoinPlanning,
    ) -> impl std::future::Future<Output = Result<PreparedQuery, QueryError>> + Send + 'static {
        self.planned_again(orders, joins)
    }

    /// See [`PreparedQuery::reordered`].
    fn planned_again(
        &self,
        orders: Vec<Option<Vec<usize>>>,
        joins: JoinPlanning,
    ) -> impl std::future::Future<Output = Result<PreparedQuery, QueryError>> + Send + 'static {
        let mut state = self.session.state_ref().read().clone();
        let optimizer = &mut state.config_mut().options_mut().optimizer;
        optimizer.hash_join_single_partition_threshold = joins.collect_max_bytes;
        optimizer.hash_join_single_partition_threshold_rows = joins.collect_max_rows;
        self.planned_in(state, orders)
    }

    /// The query planned again from its optimized plan with `partitions`
    /// partitions (DataFusion's target partitions, at least two) in a copy
    /// of its session that keeps them, as [`PreparedQuery::replanned_with`]
    /// keeps join options; the copy keeps the query's join options and
    /// order too. DataFusion lets an input partitioned on some of the keys an
    /// operator needs satisfy it only from its subset repartition threshold
    /// (four partitions); below it, the input is partitioned again, which
    /// adds a shuffle to a distributed plan. The copy keeps the query's side
    /// of the threshold: a query planned at or above it lowers it to the
    /// copy's partitions, so the copy repartitions what the query
    /// repartitions and its distributed plan has the same stages.
    pub fn replanned_with_partitions(
        &self,
        partitions: usize,
    ) -> impl std::future::Future<Output = Result<PreparedQuery, QueryError>> + Send + 'static {
        let partitions = partitions.max(2);
        let mut state = self.session.state_ref().read().clone();
        let options = state.config_mut().options_mut();
        let threshold = options.optimizer.subset_repartition_threshold;
        if options.execution.target_partitions >= threshold {
            options.optimizer.subset_repartition_threshold = threshold.min(partitions);
        }
        options.execution.target_partitions = partitions;
        self.planned_in(state, Vec::new())
    }

    /// The partitions the query plans with (DataFusion's target partitions).
    pub fn target_partitions(&self) -> usize {
        self.session
            .state_ref()
            .read()
            .config()
            .options()
            .execution
            .target_partitions
    }

    /// The query, and the statement it explains, planned again in `state`,
    /// a copy of its session's state, with its regions of joins in
    /// `orders` (none to keep them).
    fn planned_in(
        &self,
        state: SessionState,
        orders: Vec<Option<Vec<usize>>>,
    ) -> impl std::future::Future<Output = Result<PreparedQuery, QueryError>> + Send + 'static {
        let mut copy = self.parts();
        let mut explained = self.explained.as_ref().map(|explained| explained.parts());
        async move {
            if orders.iter().any(Option::is_some) {
                match &mut explained {
                    Some(explained) => {
                        let LogicalPlan::Explain(explain) = &copy.optimized_plan else {
                            return Err(QueryError::new(
                                ErrorCode::Internal,
                                "an EXPLAIN that explains a statement has no explain plan",
                            ));
                        };
                        if *explain.plan != explained.optimized_plan {
                            return Err(QueryError::new(
                                ErrorCode::Internal,
                                "an EXPLAIN does not explain the plan of its statement",
                            ));
                        }
                        let rewritten =
                            join_order::rewrite(&explained.optimized_plan, &orders, &state)?;
                        let mut explain = explain.clone();
                        explain.plan = Arc::new(rewritten.clone());
                        copy.optimized_plan = LogicalPlan::Explain(explain);
                        explained.optimized_plan = rewritten;
                    }
                    None => {
                        copy.optimized_plan =
                            join_order::rewrite(&copy.optimized_plan, &orders, &state)?;
                    }
                }
            }
            let physical_plan = plan_physically(&state, &copy.optimized_plan).await?;
            let explained = match explained {
                Some(explained) => {
                    let physical_plan = plan_physically(&state, &explained.optimized_plan).await?;
                    Some((explained, physical_plan))
                }
                None => None,
            };
            let session = SessionContext::new_with_state(state);
            let explained = explained.map(|(explained, physical_plan)| {
                Box::new(explained.into_query(session.clone(), physical_plan, None))
            });
            Ok(copy.into_query(session, physical_plan, explained))
        }
    }

    /// What a copy of this query keeps, without its session, physical plan
    /// or explained statement.
    fn parts(&self) -> QueryParts {
        QueryParts {
            kind: self.kind,
            logical_plan: self.logical_plan.clone(),
            optimized_plan: self.optimized_plan.clone(),
            bindings: self.bindings.clone(),
            memory: Arc::clone(&self.memory),
            authorization_scope: self.authorization_scope.clone(),
            exchange_compression: self.exchange_compression,
        }
    }
}

/// A region of a query's inner joins, and the estimates of its leaves (see
/// [`PreparedQuery::join_regions`]): one for each leaf when the region is
/// eligible, none otherwise.
#[derive(Debug, Clone)]
pub struct JoinRegion {
    pub region: join_order::Region,
    pub estimates: Vec<NodeEstimate>,
}

/// See [`PreparedQuery::parts`].
struct QueryParts {
    kind: StatementKind,
    logical_plan: LogicalPlan,
    optimized_plan: LogicalPlan,
    bindings: Vec<TableBinding>,
    memory: Arc<QueryMemoryPool>,
    authorization_scope: Option<String>,
    exchange_compression: Option<Compression>,
}

impl QueryParts {
    fn into_query(
        self,
        session: SessionContext,
        physical_plan: Arc<dyn ExecutionPlan>,
        explained: Option<Box<PreparedQuery>>,
    ) -> PreparedQuery {
        PreparedQuery {
            session,
            kind: self.kind,
            logical_plan: self.logical_plan,
            optimized_plan: self.optimized_plan,
            physical_plan,
            bindings: self.bindings,
            explained,
            memory: self.memory,
            authorization_scope: self.authorization_scope,
            exchange_compression: self.exchange_compression,
        }
    }
}

/// The physical plan of `optimized`, a plan `state`'s optimizer already
/// rewrote: [`SessionState::create_physical_plan`] without the logical
/// optimization.
async fn plan_physically(
    state: &SessionState,
    optimized: &LogicalPlan,
) -> Result<Arc<dyn ExecutionPlan>, QueryError> {
    Ok(state
        .query_planner()
        .create_physical_plan(optimized, state)
        .await?)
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
    /// The spill directories `runtime` spills into, when the node has its
    /// own. Last, so that the last engine drops the runtime first.
    spill: Option<Arc<SpillDirectories>>,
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
            spill: None,
        }
    }

    /// Keep `spill`, the directories this engine's runtime spills into
    /// (see [`crate::resources::runtime_env_with_spill`]), while the engine
    /// lives.
    pub fn with_spill_directories(mut self, spill: Option<Arc<SpillDirectories>>) -> Self {
        self.spill = spill;
        self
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

    /// The node's own spill directories, when it has them.
    pub fn spill_directories(&self) -> Option<&Arc<SpillDirectories>> {
        self.spill.as_ref()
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
        let memory = Arc::new(QueryMemoryPool::for_runtime(
            &self.runtime,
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
        let optimized_plan = state.optimize(&plan)?;
        let physical_plan = plan_physically(&state, &optimized_plan).await?;
        let explained = match (&plan, explained_kind) {
            (LogicalPlan::Explain(explain), Some(explained_kind))
                if kind == StatementKind::Explain =>
            {
                let logical_plan = explain.plan.as_ref().clone();
                let optimized_plan = state.optimize(&logical_plan)?;
                let physical_plan = plan_physically(&state, &optimized_plan).await?;
                Some((explained_kind, logical_plan, optimized_plan, physical_plan))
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
        let explained = explained.map(|(kind, logical_plan, optimized_plan, physical_plan)| {
            Box::new(PreparedQuery {
                session: session.clone(),
                kind,
                logical_plan,
                optimized_plan,
                physical_plan,
                bindings: bindings.clone(),
                explained: None,
                memory: Arc::clone(&memory),
                authorization_scope: request.authorization_scope.clone(),
                exchange_compression: request.exchange_compression,
            })
        });
        Ok(PreparedQuery {
            session,
            kind,
            logical_plan: plan,
            optimized_plan,
            physical_plan,
            bindings,
            explained,
            memory,
            authorization_scope: request.authorization_scope.clone(),
            exchange_compression: request.exchange_compression,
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
        config.options_mut().execution.spill_compression = self.config.spill_compression;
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::time::Duration;

    use arrow_array::{Int64Array, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::arrow::util::display::array_value_to_string;
    use datafusion::physical_plan::joins::{HashJoinExec, PartitionMode};
    use datafusion::physical_plan::repartition::RepartitionExec;
    use datafusion::physical_plan::Partitioning;
    use futures::TryStreamExt as _;
    use lance::dataset::{Dataset, WriteMode, WriteParams};

    use super::*;
    use crate::catalog::StaticDirectory;
    use crate::source::{DatasetOpenerConfig, FilterSample, LanceDatasetOpener};

    /// `SQL_SPILL_COMPRESSION` takes the exchange codecs' names; by default
    /// spills are uncompressed, as in DataFusion.
    #[test]
    fn spill_compression_takes_the_exchange_codecs_names() {
        assert_eq!(
            EngineConfig::default().spill_compression,
            SpillCompression::Uncompressed
        );
        for (name, compression) in [
            ("none", SpillCompression::Uncompressed),
            ("lz4", SpillCompression::Lz4Frame),
            ("zstd", SpillCompression::Zstd),
        ] {
            assert_eq!(spill_compression(name).unwrap(), compression);
        }
        for name in ["LZ4", "lz4_frame", "uncompressed", "gzip", ""] {
            let error = spill_compression(name).unwrap_err();
            assert_eq!(error.code, ErrorCode::InvalidRequest, "{name}");
        }
    }

    fn engine(directory: StaticDirectory) -> QueryEngine {
        QueryEngine::new(
            EngineConfig {
                target_partitions: 4,
                ..Default::default()
            },
            Arc::new(directory),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Arc::new(RuntimeEnv::default()),
        )
    }

    /// Write ids `start..start + 400` (`k` is `id % 7`) to the dataset at
    /// `uri`, 100 rows per fragment.
    async fn write(uri: &str, start: i64, mode: WriteMode) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("k", DataType::Int64, false),
        ]));
        let ids: Vec<i64> = (start..start + 400).collect();
        let keys: Vec<i64> = ids.iter().map(|id| id % 7).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(keys)),
            ],
        )
        .unwrap();
        let params = WriteParams {
            mode,
            max_rows_per_file: 100,
            ..Default::default()
        };
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(params),
        )
        .await
        .unwrap();
    }

    /// Every operator of `plan`.
    fn operators(plan: &Arc<dyn ExecutionPlan>) -> Vec<Arc<dyn ExecutionPlan>> {
        let mut operators = Vec::new();
        plan.apply(|node| {
            operators.push(Arc::clone(node));
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
        operators
    }

    /// The dataset versions `plan`'s scans read.
    fn versions(plan: &Arc<dyn ExecutionPlan>) -> Vec<(String, u64)> {
        operators(plan)
            .iter()
            .filter_map(|node| node.downcast_ref::<LanceScanExec>())
            .map(|scan| {
                let dataset = &scan.spec().dataset;
                (dataset.uri.clone(), dataset.version)
            })
            .collect()
    }

    /// The query's rows, rendered and sorted.
    async fn rows(query: &PreparedQuery) -> Vec<String> {
        let batches: Vec<RecordBatch> = query.execute().unwrap().try_collect().await.unwrap();
        let mut rows = Vec::new();
        for batch in &batches {
            for row in 0..batch.num_rows() {
                let cells: Vec<String> = batch
                    .columns()
                    .iter()
                    .map(|column| array_value_to_string(column, row).unwrap())
                    .collect();
                rows.push(cells.join("|"));
            }
        }
        rows.sort();
        rows
    }

    /// A query planned again shares no operator with the original, so both
    /// can run at once, and it reads the same table versions with the same
    /// parameters.
    #[tokio::test]
    async fn a_replanned_query_shares_no_operator_and_reads_the_same_versions() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
        write(&uri, 0, WriteMode::Create).await;
        // A later version, which the query's pin keeps it from reading.
        write(&uri, 400, WriteMode::Append).await;
        let engine = engine(StaticDirectory::new().with_table("generic", "t", uri.as_str()));
        let prepared = engine
            .prepare(&QueryRequest {
                sql: "SELECT a.k, count(b.id) AS n FROM t a LEFT JOIN t b ON a.k = b.k \
                      AND b.id < $1 GROUP BY a.k"
                    .to_string(),
                params: Some(
                    QueryParams::from_json(serde_json::json!([{"type": "BIGINT", "value": 50}]))
                        .unwrap(),
                ),
                versions: vec![VersionPin {
                    catalog: None,
                    schema: None,
                    table: "t".to_string(),
                    version: 1,
                }],
                authorization_scope: Some("reader".to_string()),
                exchange_compression: Some(Compression::Zstd),
                ..Default::default()
            })
            .await
            .unwrap();
        let copy = prepared.replanned().await.unwrap();

        let original = operators(prepared.physical_plan());
        let replanned = operators(copy.physical_plan());
        // The plan has operators that keep the state of their execution.
        let names: BTreeSet<&str> = original.iter().map(|node| node.name()).collect();
        assert!(
            names.contains("HashJoinExec") && names.contains("RepartitionExec"),
            "{names:?}"
        );
        assert_eq!(replanned.len(), original.len());
        for node in &replanned {
            assert!(
                !original.iter().any(|other| Arc::ptr_eq(node, other)),
                "{} is in both plans",
                node.name()
            );
        }
        // The same versions, memory, authorization scope, exchange
        // compression and result.
        assert_eq!(copy.bindings(), prepared.bindings());
        assert_eq!(prepared.bindings()[0].version, 1);
        let read = versions(prepared.physical_plan());
        assert!(
            !read.is_empty() && read.iter().all(|(_, version)| *version == 1),
            "{read:?}"
        );
        assert_eq!(versions(copy.physical_plan()), read);
        assert!(Arc::ptr_eq(copy.memory(), prepared.memory()));
        assert_eq!(copy.authorization_scope(), Some("reader"));
        assert_eq!(copy.exchange_compression(), Some(Compression::Zstd));
        assert_eq!(copy.kind(), prepared.kind());
        assert_eq!(copy.schema(), prepared.schema());
        assert!(copy.explained().is_none());
        // Both run at once, with the bound parameter, over version 1 alone:
        // each key has 57 or 58 ids below 400, and 7 or 8 below 50.
        let (original, replanned) = tokio::join!(rows(&prepared), rows(&copy));
        assert_eq!(original, replanned);
        let expected: Vec<String> = {
            let mut rows: Vec<String> = (0..7)
                .map(|k| {
                    let left = (0..400).filter(|id| id % 7 == k).count();
                    let right = (0..50).filter(|id| id % 7 == k).count();
                    format!("{k}|{}", left * right)
                })
                .collect();
            rows.sort();
            rows
        };
        assert_eq!(original, expected);
    }

    /// A query planned again keeps the original's clock: `now()` is the time
    /// the query was prepared in both.
    #[tokio::test]
    async fn a_replanned_query_keeps_the_query_clock() {
        let engine = engine(StaticDirectory::new().with_kind("generic"));
        let prepared = engine
            .prepare(&QueryRequest {
                sql: "SELECT now() AS t".to_string(),
                ..Default::default()
            })
            .await
            .unwrap();
        // Long enough for a clock started again to read another time.
        tokio::time::sleep(Duration::from_millis(2)).await;
        let copy = prepared.replanned().await.unwrap();
        assert_eq!(rows(&copy).await, rows(&prepared).await);
    }

    /// The hash joins of `plan`, by how they are planned.
    fn join_modes(plan: &Arc<dyn ExecutionPlan>) -> Vec<PartitionMode> {
        operators(plan)
            .iter()
            .filter_map(|node| node.downcast_ref::<HashJoinExec>())
            .map(|join| *join.partition_mode())
            .collect()
    }

    /// The filter samples `plan`'s scans estimate with.
    fn samples(plan: &Arc<dyn ExecutionPlan>) -> Vec<Option<FilterSample>> {
        operators(plan)
            .iter()
            .filter_map(|node| node.downcast_ref::<LanceScanExec>())
            .map(|scan| scan.work().and_then(|work| work.filter_sample))
            .collect()
    }

    /// A query planned again with other join options plans its joins as
    /// they ask, in a session that keeps them, and changes nothing else: it
    /// reads nothing (its scans estimate with the samples the first planning
    /// took), and binds the same versions with the same memory pool,
    /// authorization scope and exchange compression. An `EXPLAIN` explains
    /// the plan with the new options.
    #[tokio::test]
    async fn a_query_planned_with_other_join_options_reads_nothing_and_keeps_its_bindings() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
        write(&uri, 0, WriteMode::Create).await;
        let mut config = EngineConfig {
            target_partitions: 4,
            ..Default::default()
        };
        // Sample the filter of a table this small.
        config.scan.sample.min_table_rows = 0;
        let engine = QueryEngine::new(
            config,
            Arc::new(StaticDirectory::new().with_table("generic", "t", uri.as_str())),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Arc::new(RuntimeEnv::default()),
        );
        let sql = "SELECT a.k, count(*) AS n FROM t a JOIN t b ON a.k = b.k \
                   WHERE b.id % 3 = 0 GROUP BY a.k";
        let request = |sql: String| QueryRequest {
            sql,
            authorization_scope: Some("reader".to_string()),
            exchange_compression: Some(Compression::Zstd),
            ..Default::default()
        };
        let prepared = engine.prepare(&request(sql.to_string())).await.unwrap();
        let explain = engine
            .prepare(&request(format!("EXPLAIN {sql}")))
            .await
            .unwrap();
        let configured = JoinPlanning {
            collect_max_bytes: 1024 * 1024,
            collect_max_rows: 128 * 1024,
        };
        assert_eq!(prepared.join_planning(), configured);
        // The filtered side is far below the configured limit: collected.
        assert_eq!(
            join_modes(prepared.physical_plan()),
            vec![PartitionMode::CollectLeft]
        );
        let sampled = samples(prepared.physical_plan());
        assert!(sampled.iter().any(Option::is_some), "{sampled:?}");
        let partitioned = JoinPlanning {
            collect_max_bytes: 0,
            collect_max_rows: 0,
        };
        // Both plans return the same rows.
        let copy = prepared.replanned_with(partitioned).await.unwrap();
        assert_eq!(rows(&copy).await, rows(&prepared).await);

        // With the table's data files gone, a sample would find nothing.
        for entry in std::fs::read_dir(format!("{uri}/data")).unwrap() {
            std::fs::remove_file(entry.unwrap().path()).unwrap();
        }
        let copy = prepared.replanned_with(partitioned).await.unwrap();
        assert_eq!(
            join_modes(copy.physical_plan()),
            vec![PartitionMode::Partitioned]
        );
        assert_eq!(samples(copy.physical_plan()), sampled);
        assert_eq!(copy.join_planning(), partitioned);
        assert_eq!(prepared.join_planning(), configured);
        assert_eq!(copy.bindings(), prepared.bindings());
        assert!(Arc::ptr_eq(copy.memory(), prepared.memory()));
        assert_eq!(copy.authorization_scope(), Some("reader"));
        assert_eq!(copy.exchange_compression(), Some(Compression::Zstd));
        assert_eq!(copy.kind(), prepared.kind());
        assert_eq!(copy.schema(), prepared.schema());
        // A copy of the copy, as a race makes, plans with its options.
        let again = copy.replanned().await.unwrap();
        assert_eq!(
            join_modes(again.physical_plan()),
            vec![PartitionMode::Partitioned]
        );
        // Planned with the configured options again, the query is as it was.
        let back = copy.replanned_with(configured).await.unwrap();
        assert_eq!(
            join_modes(back.physical_plan()),
            vec![PartitionMode::CollectLeft]
        );
        assert_eq!(samples(back.physical_plan()), sampled);

        // The explained statement is planned again with the options, and the
        // explanation shows its plan.
        let explained = explain.replanned_with(partitioned).await.unwrap();
        assert_eq!(
            join_modes(explained.explained().unwrap().physical_plan()),
            vec![PartitionMode::Partitioned]
        );
        let text = rows(&explained).await.join("\n");
        assert!(text.contains("mode=Partitioned"), "{text}");
        assert!(!text.contains("mode=CollectLeft"), "{text}");
    }

    /// A query planned again with fewer partitions returns the same rows,
    /// plans every repartition with them and repartitions what the query
    /// repartitions, on either side of DataFusion's subset repartition
    /// threshold; it keeps its join options, and a copy of it keeps the
    /// partitions.
    #[tokio::test]
    async fn a_query_planned_with_fewer_partitions_keeps_its_rows_and_repartitions() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
        write(&uri, 0, WriteMode::Create).await;
        let config = EngineConfig {
            target_partitions: 8,
            ..Default::default()
        };
        let engine = QueryEngine::new(
            config,
            Arc::new(StaticDirectory::new().with_table("generic", "t", uri.as_str())),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Arc::new(RuntimeEnv::default()),
        );
        // A join on k, then a grouping on (k, id % 2): k's partitioning
        // satisfies the grouping at eight partitions.
        let sql = "SELECT a.k, a.id % 2 AS odd, count(*) AS n FROM t a JOIN t b ON a.k = b.k \
                   GROUP BY a.k, a.id % 2";
        let prepared = engine
            .prepare(&QueryRequest {
                sql: sql.to_string(),
                ..Default::default()
            })
            .await
            .unwrap();
        let partitioned = JoinPlanning {
            collect_max_bytes: 0,
            collect_max_rows: 0,
        };
        let prepared = prepared.replanned_with(partitioned).await.unwrap();
        assert_eq!(prepared.target_partitions(), 8);
        let hashed = |plan: &Arc<dyn ExecutionPlan>| {
            operators(plan)
                .into_iter()
                .filter_map(|node| {
                    let repartition = node.downcast_ref::<RepartitionExec>()?;
                    match repartition.partitioning() {
                        Partitioning::Hash(_, partitions) => Some(*partitions),
                        _ => None,
                    }
                })
                .collect::<Vec<_>>()
        };
        let configured = hashed(prepared.physical_plan());
        assert!(
            !configured.is_empty() && configured.iter().all(|&n| n == 8),
            "{configured:?}"
        );
        // A physical plan runs once: its repartitions hand out each output
        // partition once.
        let original = rows(&prepared).await;
        for partitions in [4, 2] {
            let copy = prepared
                .replanned_with_partitions(partitions)
                .await
                .unwrap();
            assert_eq!(copy.target_partitions(), partitions);
            assert_eq!(copy.join_planning(), partitioned);
            assert_eq!(
                hashed(copy.physical_plan()),
                vec![partitions; configured.len()],
                "{partitions} partitions"
            );
            assert_eq!(rows(&copy).await, original);
            let again = copy.replanned().await.unwrap();
            assert_eq!(again.target_partitions(), partitions);
        }
        // One partition is not a parallel plan: two at least.
        let copy = prepared.replanned_with_partitions(1).await.unwrap();
        assert_eq!(copy.target_partitions(), 2);

        // Planned below the threshold, the query partitions the grouping
        // again, and so does its copy with fewer partitions.
        let below = QueryEngine::new(
            EngineConfig {
                target_partitions: 3,
                ..Default::default()
            },
            Arc::new(StaticDirectory::new().with_table("generic", "t", uri.as_str())),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Arc::new(RuntimeEnv::default()),
        );
        let prepared = below
            .prepare(&QueryRequest {
                sql: sql.to_string(),
                ..Default::default()
            })
            .await
            .unwrap()
            .replanned_with(partitioned)
            .await
            .unwrap();
        let three = hashed(prepared.physical_plan());
        assert!(
            three.len() > configured.len() && three.iter().all(|&n| n == 3),
            "{three:?} at three partitions, {configured:?} at eight"
        );
        let copy = prepared.replanned_with_partitions(2).await.unwrap();
        assert_eq!(hashed(copy.physical_plan()), vec![2; three.len()]);
    }

    /// A query planned again with its joins in another order returns the
    /// same rows and reads nothing (its scans estimate with the samples the
    /// first planning took); it keeps its bindings, memory pool,
    /// authorization scope and exchange compression, and its own copies keep
    /// the order. An `EXPLAIN` explains the plan in the new order.
    #[tokio::test]
    async fn a_query_joined_in_another_order_reads_nothing_and_keeps_its_rows() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("t.lance").to_str().unwrap().to_string();
        write(&uri, 0, WriteMode::Create).await;
        let mut config = EngineConfig {
            target_partitions: 4,
            ..Default::default()
        };
        // Sample the filter of a table this small.
        config.scan.sample.min_table_rows = 0;
        let engine = QueryEngine::new(
            config,
            Arc::new(StaticDirectory::new().with_table("generic", "t", uri.as_str())),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Arc::new(RuntimeEnv::default()),
        );
        // Three scans of t, the last filtered, and a condition on the first
        // and the last.
        let sql = "SELECT a.id, b.k, c.k AS ck FROM t a JOIN t b ON a.id = b.id \
                   JOIN t c ON b.id = c.id WHERE c.id % 3 = 0 AND a.k <> c.id";
        let request = |sql: String| QueryRequest {
            sql,
            authorization_scope: Some("reader".to_string()),
            exchange_compression: Some(Compression::Zstd),
            ..Default::default()
        };
        let prepared = engine.prepare(&request(sql.to_string())).await.unwrap();
        let explain = engine
            .prepare(&request(format!("EXPLAIN {sql}")))
            .await
            .unwrap();
        let regions = prepared.join_regions().await.unwrap();
        assert_eq!(regions.len(), 1, "{regions:?}");
        let region = &regions[0].region;
        assert!(region.ineligible.is_none(), "{:?}", region.ineligible);
        assert_eq!(region.names, ["a", "b", "c"]);
        assert_eq!(region.describe_routed(), "a ⋈ b ⋈ c");
        assert_eq!(regions[0].estimates.len(), 3);
        let sampled = samples(prepared.physical_plan());
        assert!(sampled.iter().any(Option::is_some), "{sampled:?}");
        // c first, joined to a on the key the equalities imply, then b.
        let order = vec![Some(vec![2, 0, 1])];
        let joins = prepared.join_planning();
        let copy = prepared.reordered(order.clone(), joins).await.unwrap();
        let original = rows(&prepared).await;
        // Ids that are multiples of 3, but for 0, 3 and 6, whose k is the id.
        assert_eq!(original.len(), 131);
        assert_eq!(rows(&copy).await, original);

        // With the table's data files gone, a sample would find nothing.
        for entry in std::fs::read_dir(format!("{uri}/data")).unwrap() {
            std::fs::remove_file(entry.unwrap().path()).unwrap();
        }
        let copy = prepared.reordered(order.clone(), joins).await.unwrap();
        let sorted = |mut samples: Vec<Option<FilterSample>>| {
            samples.sort_by_key(|sample| format!("{sample:?}"));
            samples
        };
        assert_eq!(
            sorted(samples(copy.physical_plan())),
            sorted(sampled.clone())
        );
        assert_eq!(copy.join_planning(), joins);
        assert_eq!(copy.bindings(), prepared.bindings());
        assert!(Arc::ptr_eq(copy.memory(), prepared.memory()));
        assert_eq!(copy.authorization_scope(), Some("reader"));
        assert_eq!(copy.exchange_compression(), Some(Compression::Zstd));
        assert_eq!(copy.kind(), prepared.kind());
        assert_eq!(copy.schema(), prepared.schema());
        // The copy, and a copy of it, as a race makes, join in the order.
        let joined = |query: &PreparedQuery| {
            let regions = query.join_regions();
            async move { regions.await.unwrap()[0].region.describe_routed() }
        };
        assert_eq!(joined(&copy).await, "c ⋈ a ⋈ b");
        let again = copy.replanned().await.unwrap();
        assert_eq!(joined(&again).await, "c ⋈ a ⋈ b");
        assert_eq!(joined(&prepared).await, "a ⋈ b ⋈ c");
        // Keeping every region as routed plans the query as it was.
        let kept = prepared.reordered(vec![None], joins).await.unwrap();
        assert_eq!(joined(&kept).await, "a ⋈ b ⋈ c");
        // An order that is not one of the region's leaves fails.
        assert!(prepared
            .reordered(vec![Some(vec![0, 1])], joins)
            .await
            .is_err());

        // The explanation and the statement it explains join in the order.
        assert_eq!(joined(&explain).await, "a ⋈ b ⋈ c");
        let explained = explain.reordered(order, joins).await.unwrap();
        assert_eq!(joined(&explained).await, "c ⋈ a ⋈ b");
        assert_eq!(joined(explained.explained().unwrap()).await, "c ⋈ a ⋈ b");
        let text = rows(&explained).await.join("\n");
        assert!(text.contains("Inner Join: c.id = a.id"), "{text}");
    }
}
