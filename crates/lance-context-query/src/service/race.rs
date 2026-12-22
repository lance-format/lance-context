//! Controlled racing between two execution modes of one `auto` query.
//!
//! When `auto`'s estimate of a query is uncertain, the mode it chose may be
//! the slower one. With racing on (`SQL_RACE`), such a query starts in the
//! chosen mode, the primary, and if that has not finished after a delay, in
//! the other of `single` and `streaming` too, the alternative, provided the
//! node can plan and admit it at once. Whether a query races does not
//! depend on the size of its result: the race buffer bounds what a large
//! result holds.
//!
//! Both attempts read the same table versions with the same parameters,
//! session settings (the query's clock included) and deadline, and share
//! the query's memory limit, but each runs a physical plan of its own: the
//! alternative's is planned again from the query's logical plan
//! ([`PreparedQuery::replanned`]). DataFusion operators keep the state of
//! their execution (a repartition's channels, a hash join's collected build
//! side), which two executions of one operator would share.
//!
//! The alternative is planned while the primary runs: the primary never
//! waits for it, and an alternative that cannot be planned never fails the
//! query, though its planning runs on the query runtime, next to the
//! primary's work. Its planning starts once the primary runs, on a task of
//! its own, with one of the node's planning slots, taken only if one is free
//! at once, and must end within the delay, or a second when the delay is
//! shorter; the event of the alternative's start says how long it took. An
//! alternative that cannot be planned (no slot is free, planning fails,
//! panics or takes longer), whose streaming plan is not distributed (both
//! modes would run the query on this node alone) or whose result schema is
//! not the query's does not start: the primary runs alone, and the race's
//! events say why. Such a query still reports its race, which its primary
//! won, without an `alternative_started_ms`: that field, not the race, tells
//! the queries whose alternative started. A query whose primary is a
//! streaming plan that is not distributed does not race at all
//! ([`runs_alone`]), nor does one whose two attempts are estimated to need
//! more memory than the query may hold ([`memory_conflict`]): it reports no
//! race, and its routing reason says why.
//!
//! No row is published while both attempts may still win: each attempt
//! holds its batches in a buffer charged to the query's memory pool. The
//! first attempt to finish wins: its buffer is published, and the other
//! attempt, the loser, is cancelled and dropped at that moment: its stream
//! (which stops its scans, tasks and exchanges), its buffer, its plan with
//! the operators' state and memory, and last its admission slot. An
//! alternative still being planned or admitted, or not yet started, is
//! dropped the same way, which stops its planning. The race also ends when
//! an attempt's buffer reaches `SQL_RACE_BUFFER_BYTES` or the memory pool
//! refuses more of its rows (the query's limit, or the node's): that attempt
//! wins at that moment, and the rest of its rows are published as they
//! come. So the result is one attempt's rows, never a mix of both. Before
//! the race is decided, an attempt that fails leaves the other to run alone,
//! which wins; after it, the winner's failure fails the query. A primary
//! that fails before the alternative starts fails the query, as without
//! racing.
//!
//! The limits of this design:
//! - The alternative is planned while the primary runs alone, whether or
//!   not it starts later. Its planning stops once its plan is ready or its
//!   bound passes, or when the race ends, however it ends: the primary
//!   finishing, filling its buffer, refused memory or failing, cancellation
//!   or the deadline. So a racing query plans twice (a scan's sampled filter
//!   selectivity included), the second time on the query runtime next to
//!   its primary's work, and a query in `single` first holds its rows until
//!   its streaming plan turns out to be distributed or not.
//! - Both attempts share the query's memory limit: together they can pass
//!   it where either alone would not, and the attempt that then fails
//!   leaves the query to the other alone. [`memory_conflict`] keeps from
//!   racing only the queries whose estimates already say so, at the end of
//!   their range that routing uses (`SQL_ROUTING_UNCERTAINTY`, the expected
//!   estimate by default): a query whose high estimates together pass the
//!   limit still races, and one whose primary alone is estimated to pass it
//!   does not, though its alternative alone might have fit.
//! - While both attempts run, the query holds two admission slots: the
//!   node's running queries and its admission gauges count it twice. The
//!   alternative takes its slot, and its memory budget, when the delay
//!   passes, even if its plan is not ready yet: with `SQL_RACE_DELAY_MS`
//!   under 1000 it can hold them, with nothing running in them, until its
//!   plan is ready, at most a second after the primary started.
//! - Both attempts are polled by the query's one task, so the work an
//!   attempt does inline there (all of a `single` plan's operators that do
//!   not run on tasks of their own, a `streaming` plan's coordinating stage)
//!   delays the other's. The primary's batches are taken before the
//!   alternative is admitted, so a primary batch that is ready when the
//!   delay passes is held, and can decide the race, first.
//! - An alternative whose call for a worker's reservation is in flight when
//!   the race is decided abandons the call; a reservation the worker grants
//!   in the meantime holds its slots until its lease expires (15 s by
//!   default).
//! - The query's `execution` (mode, distribution and admission) and its
//!   history's mode and initial plan describe the primary even when the
//!   alternative won; its `stats`, the history's final profile and the
//!   telemetry describe the winner, which `race.winner` names, except two
//!   statistics of the whole query: `peak_memory_bytes`, the most its
//!   attempts and their race buffers held at once, and `planning_ms`, its
//!   planning before the primary started, which the alternative's planning
//!   is not part of.

use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::ExecutionPlan;
use futures::future::{BoxFuture, OptionFuture};
use futures::{FutureExt as _, StreamExt as _};
use tokio::sync::Semaphore;

use super::admission::{Admission, Demand, Grant};
use super::handle::QueryHandle;
use super::pipeline::ActivePipeline;
use super::routing::{
    format_bytes, Backend, Candidate, ExecutionBackend, ExecutionMode, PlannedExecution,
    RoutingDecision, RoutingPolicy,
};
use super::runtime::AbortOnDrop;
use super::{deliver, shutting_down, ResultSink};
use crate::engine::PreparedQuery;
use crate::error::QueryError;
use crate::history::Recorder;
use crate::sql::StatementKind;
use crate::telemetry;

/// Which `auto` queries race. In either mode that races, a query whose
/// streaming plan is not distributed does not ([`runs_alone`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RaceMode {
    /// None.
    #[default]
    Off,
    /// Queries whose plausible estimated range spans the single threshold.
    Uncertain,
    /// Every query that could run in both `single` and `streaming`.
    Always,
}

impl std::str::FromStr for RaceMode {
    type Err = QueryError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "off" => Ok(Self::Off),
            "uncertain" => Ok(Self::Uncertain),
            "always" => Ok(Self::Always),
            other => Err(QueryError::invalid_request(format!(
                "unknown race mode {other:?}; use off, uncertain or always"
            ))),
        }
    }
}

/// When and how `auto` queries race.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RaceConfig {
    pub mode: RaceMode,
    /// How long the primary runs alone before the alternative starts.
    pub delay: Duration,
    /// Bytes of result batches each attempt may hold before one is
    /// published.
    pub buffer_bytes: usize,
}

impl Default for RaceConfig {
    fn default() -> Self {
        Self {
            mode: RaceMode::Off,
            delay: Duration::from_secs(1),
            buffer_bytes: 64 * 1024 * 1024,
        }
    }
}

impl RaceConfig {
    pub fn validate(&self) -> Result<(), QueryError> {
        if self.buffer_bytes == 0 {
            return Err(QueryError::invalid_request(
                "the race buffer must hold at least one byte",
            ));
        }
        Ok(())
    }
}

/// The mode a query races its primary against, or `None` when it does not
/// race: racing is off, the query is not an `auto` query, or one of the two
/// modes cannot run it here; with [`RaceMode::Uncertain`], also when its
/// plausible range does not span the single threshold. A query that may race
/// still does not when its streaming plan is not distributed
/// ([`runs_alone`]) or its attempts would not fit in its memory together
/// ([`memory_conflict`]).
pub(crate) fn alternative(
    config: &RaceConfig,
    kind: StatementKind,
    explained: bool,
    routing: &RoutingDecision,
    policy: &RoutingPolicy,
) -> Option<Backend> {
    if config.mode == RaceMode::Off
        || routing.requested != ExecutionMode::Auto
        || kind != StatementKind::Query
        || explained
    {
        return None;
    }
    let alternative = match routing.mode {
        Backend::Single => Backend::Streaming,
        Backend::Streaming => Backend::Single,
        Backend::Scales => return None,
    };
    let feasible = |mode: Backend| {
        routing
            .candidates
            .iter()
            .any(|candidate| candidate.mode == mode && candidate.infeasible.is_none())
    };
    if !feasible(routing.mode) || !feasible(alternative) {
        return None;
    }
    if config.mode == RaceMode::Uncertain {
        let estimate = routing.estimate.as_ref()?;
        let (low, high) = (estimate.low_seconds?, estimate.high_seconds?);
        let threshold = policy.single_max_estimated_seconds;
        if !(low < threshold && threshold <= high) {
            return None;
        }
    }
    Some(alternative)
}

/// Whether `planned` is a streaming plan that runs on this node alone:
/// DataFusion Distributed placed none of its stages on tasks, so it is the
/// query's local plan, and racing it against `single` would run the same
/// work twice.
pub(crate) fn runs_alone(planned: &PlannedExecution) -> bool {
    planned
        .distribution()
        .is_some_and(|distribution| !distribution.distributed)
}

/// Why a query whose streaming plan runs on this node alone does not race,
/// or its alternative does not start.
const NOT_DISTRIBUTED: &str =
    "its streaming plan is not distributed, so both modes would run it on this node alone";

/// What the routing reason adds when a query does not race `mode` because
/// its streaming plan runs on this node alone.
pub(crate) fn runs_alone_reason(mode: Backend) -> String {
    format!("; it does not race {mode}: {NOT_DISTRIBUTED}")
}

/// What the routing reason adds when a query does not race `mode` because
/// its memory could not hold both attempts: the state that cannot spill,
/// which the estimates of the primary's mode and of `mode` expect on this
/// node (as admission holds it), needs more together than `limit`, the
/// query's own limit (`SQL_QUERY_MEMORY_LIMIT_BYTES`), which both attempts
/// share. `None` when the query has no limit of its own, an estimate is
/// missing, or both fit.
pub(crate) fn memory_conflict(
    routing: &RoutingDecision,
    mode: Backend,
    limit: Option<usize>,
) -> Option<String> {
    let limit = limit?;
    let required = |mode: Backend| {
        routing
            .candidates
            .iter()
            .find(|candidate| candidate.mode == mode)
            .map(Candidate::admitted_bytes)
            .filter(|bytes| bytes.is_finite())
    };
    let both = required(routing.mode)? + required(mode)?;
    (both > limit as f64).then(|| {
        format!(
            "; it does not race {mode}: its two attempts are estimated to need {} that cannot \
             spill, more than its {} memory limit, which they share",
            format_bytes(both),
            format_bytes(limit as f64)
        )
    })
}

/// Where a race is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RaceState {
    /// The primary runs alone: the delay has not passed, or the alternative
    /// is still being planned or admitted.
    Waiting,
    /// Both attempts run.
    Racing,
    /// One attempt's rows are published; the other attempt is gone.
    Decided,
    /// The query ended before an attempt won.
    Ended,
}

/// A racing query's attempts, in its status. Every query submitted to race
/// reports one, whether or not its alternative starts.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct RaceInfo {
    /// The mode `auto` chose, which starts first. The query's `execution`
    /// describes this attempt, whichever wins.
    pub primary: Backend,
    /// The mode that starts when the primary has not finished after the
    /// delay.
    pub alternative: Backend,
    pub delay_ms: u64,
    pub state: RaceState,
    /// When the alternative started, in milliseconds after the primary.
    /// `None` until it starts, and for good when it does not: count the
    /// queries whose alternative started by this field, not by their race.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alternative_started_ms: Option<u64>,
    /// The attempt whose rows the query returns. The query's `stats` and
    /// history profile describe this attempt, except `stats.peak_memory_bytes`
    /// (the most the query held at once, both attempts and their race
    /// buffers included) and `stats.planning_ms` (the query's planning before
    /// the primary started).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub winner: Option<Backend>,
    /// What happened, in order: the alternative starting, with how long
    /// planning it took, or why it did not start; an attempt that failed;
    /// how the race was decided.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<String>,
}

impl RaceInfo {
    pub(crate) fn new(primary: Backend, alternative: Backend, config: &RaceConfig) -> Self {
        Self {
            primary,
            alternative,
            delay_ms: config.delay.as_millis() as u64,
            state: RaceState::Waiting,
            alternative_started_ms: None,
            winner: None,
            events: Vec::new(),
        }
    }

    /// The alternative started: both attempts run, unless the query ended
    /// meanwhile.
    pub(crate) fn start_racing(&mut self, started_ms: u64, event: String) {
        if self.state == RaceState::Waiting {
            self.state = RaceState::Racing;
        }
        self.alternative_started_ms = Some(started_ms);
        self.events.push(event);
    }

    /// `winner`'s rows are published, unless the query ended meanwhile: then
    /// no attempt won.
    pub(crate) fn decide(&mut self, winner: Backend, event: String) {
        if self.state == RaceState::Ended {
            return;
        }
        self.state = RaceState::Decided;
        self.winner = Some(winner);
        self.events.push(event);
    }

    /// The query ended: a race that no attempt has won ends with it.
    pub(crate) fn end(&mut self) {
        if self.state != RaceState::Decided {
            self.state = RaceState::Ended;
        }
    }
}

/// An attempt's plan: the execution planned in its mode, and the prepared
/// query whose physical plan that execution runs (`single`) or distributes
/// (`streaming`), sharing its operators. Dropping both drops the attempt's
/// operators and the state they keep, such as a hash join's collected build
/// side and the memory it holds.
pub(super) struct Plan {
    pub backend: Backend,
    pub planned: PlannedExecution,
    pub prepared: PreparedQuery,
}

impl Plan {
    /// The plans the attempt holds: the one it executes, and its prepared
    /// query's physical plan, which that one runs or distributes.
    fn plans(&self) -> [&Arc<dyn ExecutionPlan>; 2] {
        [self.planned.plan(), self.prepared.physical_plan()]
    }
}

/// The primary, before it is admitted.
pub(super) struct Contender {
    pub plan: Plan,
    pub demand: Demand,
}

/// Called with the plans each attempt of a racing query holds (see
/// [`Plan::plans`]), the primary's first, when its alternative is about to
/// start (a test hook: see [`super::QueryService::observe_races`]).
pub(crate) type Observer =
    Arc<dyn Fn(&[&Arc<dyn ExecutionPlan>], &[&Arc<dyn ExecutionPlan>]) + Send + Sync>;

/// The alternative before it is planned: the backend that plans and runs
/// it, what it asks of the node's admission, and the copy of the query it
/// runs, still to be planned.
pub(super) struct Alternative {
    pub backend: Arc<dyn ExecutionBackend>,
    pub demand: Demand,
    /// Plans the copy when polled ([`PreparedQuery::replanned`]).
    pub replan: BoxFuture<'static, Result<PreparedQuery, QueryError>>,
    /// The query's id, which the backend plans the copy for.
    pub query_id: String,
    /// The node's planning slots: the copy is planned with one, taken only
    /// if one is free at once.
    pub planning: Arc<Semaphore>,
    /// The query runtime, where the alternative is planned on a task of its
    /// own.
    pub runtime: tokio::runtime::Handle,
    /// The query's history, which the alternative reports to if it wins.
    pub history: Option<Arc<Recorder>>,
    pub observer: Option<Observer>,
}

/// A contender admitted to run. Its fields drop in order: its worker
/// reservations, its plan, and last its admission slot.
struct Admitted {
    pipeline: Option<ActivePipeline>,
    plan: Plan,
    grant: Grant,
}

impl Admitted {
    /// Start executing; the primary's operators are sampled while it runs,
    /// when the query asked for samples. When the plan cannot start, its
    /// reservations are gone and the rest comes back with the error.
    fn start(
        mut self,
        handle: &QueryHandle,
        primary: bool,
    ) -> Result<Attempt, (QueryError, Box<Self>)> {
        let stream = match self.plan.planned.execute_admitted(self.pipeline.take()) {
            Ok(stream) => stream,
            Err(error) => return Err((error, Box::new(self))),
        };
        // The samples are of one plan: the primary's, which end if the
        // alternative wins.
        let series = primary.then(|| {
            self.plan.planned.sample_series(
                &handle.meta.memory,
                format!(
                    "race primary ({}); its samples end if the alternative wins",
                    self.plan.backend
                ),
            )
        });
        let pool: Arc<dyn MemoryPool> = handle.meta.memory.clone();
        let reservation =
            MemoryConsumer::new(format!("race buffer ({})", self.plan.backend)).register(&pool);
        Ok(Attempt {
            stream,
            buffered: Vec::new(),
            reservation,
            _series: series.flatten(),
            plan: self.plan,
            _grant: self.grant,
        })
    }
}

/// An attempt that runs. Its fields drop in order: its stream first, which
/// stops its scans, tasks and exchanges and returns its worker reservations,
/// then its buffer, its samples (taking the last from its plan), its plan,
/// and last its admission slot.
struct Attempt {
    stream: SendableRecordBatchStream,
    buffered: Vec<RecordBatch>,
    reservation: MemoryReservation,
    _series: Option<crate::history::SeriesGuard>,
    plan: Plan,
    _grant: Grant,
}

/// What holding a batch left of an attempt's room for more.
enum Held {
    /// The buffer can take more.
    Room,
    /// The buffer reached the race buffer bound.
    Full,
    /// The memory pool refused the batch, for this reason: the query's
    /// limit, or the node's.
    NoMemory(String),
}

impl Attempt {
    /// Hold a batch until the race is decided. The batch is held even when
    /// it fills the buffer or the memory pool refuses it: the attempt then
    /// wins, and the batch is published with the others.
    fn hold(&mut self, batch: RecordBatch, limit: usize) -> Held {
        let size = batch.get_array_memory_size();
        let held = if self.reservation.size().saturating_add(size) > limit {
            Held::Full
        } else if let Err(error) = self.reservation.try_grow(size) {
            // The pool's error names the limit that refused: the query's
            // (`SQL_QUERY_MEMORY_LIMIT_BYTES`) or the node's pool, whose
            // largest consumers it lists on lines of their own.
            let message = error.message();
            Held::NoMemory(message.split_whitespace().collect::<Vec<_>>().join(" "))
        } else {
            Held::Room
        };
        self.buffered.push(batch);
        held
    }
}

/// Why the race was decided for an attempt.
enum Decision {
    /// It finished first.
    Finished,
    /// Its buffer reached the race buffer bound first.
    Full,
    /// The memory pool refused more of its buffered rows, for this reason.
    NoMemory(String),
    /// The other attempt did not start, or failed.
    Alone(String),
}

/// Run `primary`, plan `alternative` while it runs and start it after the
/// configured delay, and publish the rows of exactly one of them to `sink`.
/// The loser is dropped when the race is decided (see [`Attempt`]). Returns
/// how execution ended and the plan that reports it, for its counters and
/// history: the winner's, or the primary's when no attempt won.
pub(super) async fn run(
    handle: &QueryHandle,
    primary: Contender,
    alternative: Alternative,
    config: &RaceConfig,
    sink: &mut ResultSink,
    queue: Arc<Admission>,
) -> (Result<(), QueryError>, Plan) {
    let (result, reported) = race(handle, primary, alternative, config, sink, &queue).await;
    if result.is_err() {
        handle.update_race(RaceInfo::end);
    }
    (result, reported)
}

/// Wait for a contender's admission slot and worker reservations.
async fn admit(
    contender: &Contender,
    queue: &Arc<Admission>,
) -> Result<(Grant, Option<ActivePipeline>), QueryError> {
    let grant = queue
        .admit(contender.demand)
        .await
        .map_err(|_| shutting_down())?;
    let pipeline = contender.plan.planned.admit().await?;
    Ok((grant, pipeline))
}

/// Plan the alternative, from now on: on a task of its own, with one of the
/// node's planning slots if one is free at once, the copy of the query, then
/// its execution in its mode. The future gives the alternative's plan and
/// how long planning it took, or why it has none: no slot was free, planning
/// failed, panicked or did not end within `bound`, or the plan cannot race
/// the query's, whose results have `schema`. Dropping the future stops the
/// planning.
fn plan(
    alternative: Alternative,
    schema: SchemaRef,
    bound: Duration,
) -> impl Future<Output = Result<(Plan, Duration), String>> + Send + 'static {
    let Alternative {
        backend,
        replan,
        query_id,
        planning,
        runtime,
        history,
        ..
    } = alternative;
    let mode = backend.backend();
    let begun = tokio::time::Instant::now();
    let until = begun + bound;
    let task = planning.try_acquire_owned().ok().map(|slot| {
        AbortOnDrop::new(runtime.spawn(async move {
            // The slot is held while the copy is planned, as one is while
            // the query itself is.
            let copy = replan.await;
            drop(slot);
            let copy = copy
                .map_err(|error| format!("planning the query again failed: {}", error.message))?;
            let planned = backend.plan(&copy, &query_id).await.map_err(|error| {
                format!("{mode} could not plan the query's copy: {}", error.message)
            })?;
            Ok::<_, String>((copy, planned, begun.elapsed()))
        }))
    });
    async move {
        let task = task.ok_or_else(|| "no planning slot was free".to_string())?;
        let (prepared, mut planned, took) = tokio::time::timeout_at(until, task)
            .await
            .map_err(|_| format!("it was not planned within {} ms", bound.as_millis()))?
            .map_err(|error| format!("planning it failed: {error}"))??;
        if runs_alone(&planned) {
            return Err(NOT_DISTRIBUTED.to_string());
        }
        // Both come from one logical plan; the query's results are described
        // by its own schema, whichever attempt wins.
        if prepared.schema() != schema {
            return Err("the query planned again has another result schema".to_string());
        }
        if let Some(history) = history {
            planned.attach_history(history);
        }
        let plan = Plan {
            backend: mode,
            planned,
            prepared,
        };
        Ok((plan, took))
    }
}

/// Plan the alternative from now on, and once the delay has passed admit
/// it, only if the node can admit it at once, waiting a bounded time for its
/// plan and its worker reservations. An alternative that cannot be planned
/// does not wait for the delay. Gives the admitted alternative and how long
/// planning it took. When this fails, or the future is dropped, the
/// alternative's planning stops, and its plan is dropped before its slot.
fn start(
    alternative: Alternative,
    schema: SchemaRef,
    delay: Duration,
    queue: Arc<Admission>,
) -> BoxFuture<'static, Result<(Admitted, Duration), String>> {
    // Its planning and its reservations each take at most the delay, and at
    // least a second.
    let wait = delay.max(Duration::from_secs(1));
    let demand = alternative.demand;
    let planning = plan(alternative, schema, wait);
    async move {
        let delay = tokio::time::sleep(delay);
        tokio::pin!(planning, delay);
        let mut planned = None;
        tokio::select! {
            biased;
            outcome = &mut planning => planned = Some(outcome?),
            () = &mut delay => {}
        }
        if planned.is_some() {
            delay.await;
        }
        let grant = queue
            .try_admit(demand)
            .ok_or_else(|| "the node could not admit it at once".to_string())?;
        let (plan, took) = match planned {
            Some(planned) => planned,
            None => planning.await?,
        };
        let mut admitted = Admitted {
            pipeline: None,
            plan,
            grant,
        };
        admitted.pipeline = tokio::time::timeout(wait, admitted.plan.planned.admit())
            .await
            .map_err(|_| {
                format!(
                    "its worker reservations took longer than {} ms",
                    wait.as_millis()
                )
            })?
            .map_err(|error| format!("its worker reservations failed: {}", error.message))?;
        Ok((admitted, took))
    }
    .boxed()
}

async fn race(
    handle: &QueryHandle,
    primary: Contender,
    alternative: Alternative,
    config: &RaceConfig,
    sink: &mut ResultSink,
    queue: &Arc<Admission>,
) -> (Result<(), QueryError>, Plan) {
    let deadline = tokio::time::Instant::from_std(handle.deadline);
    let admitted = tokio::select! {
        biased;
        _ = handle.cancel.cancelled() => Err(handle.terminal_error()),
        _ = tokio::time::sleep_until(deadline) => Err(handle.deadline_error()),
        admitted = admit(&primary, queue) => admitted,
    };
    let (grant, pipeline) = match admitted {
        Ok(admitted) => admitted,
        Err(error) => return (Err(error), primary.plan),
    };
    if !handle.start_running() {
        return (Err(handle.terminal_error()), primary.plan);
    }
    let _running = telemetry::Running::start();
    let first = Admitted {
        pipeline,
        plan: primary.plan,
        grant,
    };
    let first = match first.start(handle, true) {
        Ok(first) => first,
        Err((error, first)) => return (Err(error), first.plan),
    };
    let (mut winner, decision) =
        match decide(handle, first, alternative, config, queue, deadline).await {
            Ok(decided) => decided,
            Err((error, primary)) => return (Err(error), *primary),
        };
    let backend = winner.plan.backend;
    let limit = config.buffer_bytes;
    let held = winner.reservation.size();
    let finished = matches!(decision, Decision::Finished);
    let event = match decision {
        Decision::Finished => format!("{backend} finished first"),
        Decision::Full => format!(
            "{backend} filled the {limit}-byte race buffer first, so its rows are published"
        ),
        Decision::NoMemory(why) => format!(
            "{backend} was refused memory for more than {held} bytes of buffered rows, so \
             its rows are published: {why}"
        ),
        Decision::Alone(reason) => format!("{reason}; {backend} runs alone"),
    };
    handle.update_race(|race| race.decide(backend, event));
    let result = publish(handle, &mut winner, finished, sink, deadline).await;
    (result, winner.plan)
}

/// Plan the alternative while the primary runs, start it after the delay,
/// and run both attempts until one wins. The loser is gone when this
/// returns: an attempt that ran, an alternative still being planned or
/// admitted, or one that never started. When the query ends first, the
/// primary's plan comes back with the error.
async fn decide(
    handle: &QueryHandle,
    mut first: Attempt,
    alternative: Alternative,
    config: &RaceConfig,
    queue: &Arc<Admission>,
    deadline: tokio::time::Instant,
) -> Result<(Attempt, Decision), (QueryError, Box<Plan>)> {
    let started = Instant::now();
    let observer = alternative.observer.clone();
    // The alternative while it is planned and admitted, and once it runs.
    let mut starting = Some(start(
        alternative,
        Arc::clone(&handle.meta.schema),
        config.delay,
        Arc::clone(queue),
    ));
    let mut second: Option<Attempt> = None;
    let limit = config.buffer_bytes;
    let decided = loop {
        let racing = second.is_some();
        tokio::select! {
            biased;
            _ = handle.cancel.cancelled() => {
                return Err((handle.terminal_error(), Box::new(first.plan)));
            }
            _ = tokio::time::sleep_until(deadline) => {
                return Err((handle.deadline_error(), Box::new(first.plan)));
            }
            // The primary's batches come before the alternative's start, so
            // a batch that decides the race when the delay passes decides it
            // before the alternative is admitted.
            next = first.stream.next() => match next {
                None => break (first, Decision::Finished),
                Some(Ok(batch)) => {
                    if batch.num_rows() > 0 {
                        match first.hold(batch, limit) {
                            Held::Room => {}
                            Held::Full => break (first, Decision::Full),
                            Held::NoMemory(why) => break (first, Decision::NoMemory(why)),
                        }
                    }
                }
                Some(Err(error)) => {
                    let error = QueryError::from(error);
                    let failed = first.plan.backend;
                    match second.take() {
                        // The other attempt runs on alone.
                        Some(other) => {
                            drop(first);
                            break (other, Decision::Alone(format!("{failed} failed: {}", error.message)));
                        }
                        None => return Err((error, Box::new(first.plan))),
                    }
                }
            },
            Some(admitted) = OptionFuture::from(starting.as_mut()) => {
                starting = None;
                // An alternative that cannot start is dropped here.
                let attempt = admitted.and_then(|(admitted, took)| {
                    if let Some(observe) = &observer {
                        observe(&first.plan.plans(), &admitted.plan.plans());
                    }
                    let attempt = admitted
                        .start(handle, false)
                        .map_err(|(error, _)| error.message)?;
                    Ok((attempt, took))
                });
                match attempt {
                    Ok((attempt, took)) => {
                        let backend = attempt.plan.backend;
                        second = Some(attempt);
                        handle.update_race(|race| {
                            race.start_racing(
                                started.elapsed().as_millis() as u64,
                                format!("{backend} started; it was planned in {} ms", took.as_millis()),
                            );
                        });
                    }
                    Err(why) => {
                        let reason = format!("the alternative did not start: {why}");
                        break (first, Decision::Alone(reason));
                    }
                }
            }
            Some(next) = OptionFuture::from(second.as_mut().map(|second| second.stream.next())), if racing => {
                let other = second.as_mut().expect("racing");
                match next {
                    None => {
                        let other = second.take().expect("racing");
                        drop(first);
                        break (other, Decision::Finished);
                    }
                    Some(Ok(batch)) => {
                        if batch.num_rows() > 0 {
                            let decision = match other.hold(batch, limit) {
                                Held::Room => None,
                                Held::Full => Some(Decision::Full),
                                Held::NoMemory(why) => Some(Decision::NoMemory(why)),
                            };
                            if let Some(decision) = decision {
                                let other = second.take().expect("racing");
                                drop(first);
                                break (other, decision);
                            }
                        }
                    }
                    Some(Err(error)) => {
                        let failed = other.plan.backend;
                        second = None;
                        let reason = format!(
                            "{failed} failed: {}",
                            QueryError::from(error).message
                        );
                        break (first, Decision::Alone(reason));
                    }
                }
            }
        }
    };
    // The loser is gone before the winner's rows are published: the
    // primary was dropped above; an alternative that ran, was being planned
    // or admitted, or had not started is dropped here.
    drop(second);
    drop(starting);
    Ok(decided)
}

/// Publish the winner's buffered rows, then, unless it finished, the rest
/// of its rows as they come.
async fn publish(
    handle: &QueryHandle,
    winner: &mut Attempt,
    finished: bool,
    sink: &mut ResultSink,
    deadline: tokio::time::Instant,
) -> Result<(), QueryError> {
    for batch in std::mem::take(&mut winner.buffered) {
        let size = batch.get_array_memory_size();
        deliver(handle, sink, batch, deadline).await?;
        winner
            .reservation
            .shrink(size.min(winner.reservation.size()));
    }
    winner.reservation.free();
    if finished {
        return Ok(());
    }
    loop {
        let next = tokio::select! {
            biased;
            _ = handle.cancel.cancelled() => return Err(handle.terminal_error()),
            _ = tokio::time::sleep_until(deadline) => return Err(handle.deadline_error()),
            next = winner.stream.next() => next,
        };
        match next {
            None => return Ok(()),
            Some(Err(error)) => return Err(QueryError::from(error)),
            Some(Ok(batch)) if batch.num_rows() == 0 => {}
            Some(Ok(batch)) => deliver(handle, sink, batch, deadline).await?,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Mutex, Weak};
    use std::time::SystemTime;

    use arrow_array::Int64Array;
    use arrow_schema::{DataType, Field, Schema, SchemaRef};
    use datafusion::execution::memory_pool::UnboundedMemoryPool;
    use datafusion::execution::runtime_env::RuntimeEnv;
    use datafusion::execution::TaskContext;
    use datafusion::physical_expr::LexOrdering;
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
    use datafusion::physical_plan::ExecutionPlan;
    use tokio::sync::{mpsc, Semaphore};

    use super::*;
    use crate::catalog::StaticDirectory;
    use crate::cost::MemoryEstimate;
    use crate::engine::{EngineConfig, QueryEngine, QueryRequest, WorkEstimate};
    use crate::error::ErrorCode;
    use crate::resources::QueryMemoryPool;
    use crate::service::admission::{AdmissionConfig, QueryClass};
    use crate::service::handle::{QueryMeta, QueryState, ResultFormat, ResultReader};
    use crate::service::id::QueryId;
    use crate::service::routing::{Candidate, DistributionInfo, RoutingEstimate};
    use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};

    fn candidate(mode: Backend, infeasible: Option<&str>) -> Candidate {
        Candidate {
            mode,
            workers: 2,
            seconds: 10.0,
            low_seconds: 5.0,
            high_seconds: 20.0,
            required_bytes: 0.0,
            spill_bytes: 0.0,
            reserved_memory: None,
            memory: None,
            budget_bytes: None,
            output_limits: None,
            infeasible: infeasible.map(str::to_string),
        }
    }

    fn routing(mode: Backend, low: f64, high: f64, streaming: Option<&str>) -> RoutingDecision {
        RoutingDecision {
            requested: ExecutionMode::Auto,
            mode,
            reason: String::new(),
            estimate: Some(RoutingEstimate {
                single_node_seconds: Some((low + high) / 2.0),
                low_seconds: Some(low),
                high_seconds: Some(high),
                breakdown: None,
                memory: None,
                output_rows: None,
                exchange_bytes: None,
                exchanges: 0,
                scan_bytes: None,
                scan_rows: None,
                heavy_operators: 0,
                basis: String::new(),
            }),
            candidates: vec![
                candidate(Backend::Single, None),
                candidate(Backend::Streaming, streaming),
            ],
            warnings: Vec::new(),
            distribution: None,
            admission: None,
            topology: None,
            join_order: None,
            build: None,
            partitions: None,
            cpus: None,
        }
    }

    fn config(mode: RaceMode) -> RaceConfig {
        RaceConfig {
            mode,
            ..RaceConfig::default()
        }
    }

    #[test]
    fn the_race_mode_decides_which_auto_queries_race() {
        let policy = RoutingPolicy {
            single_max_estimated_seconds: 10.0,
            ..RoutingPolicy::default()
        };
        let uncertain = config(RaceMode::Uncertain);
        let alternative = |config: &RaceConfig, routing: &RoutingDecision| {
            alternative(config, StatementKind::Query, false, routing, &policy)
        };
        // The range 5-20 s spans the 10 s threshold.
        let spanning = routing(Backend::Single, 5.0, 20.0, None);
        assert_eq!(alternative(&uncertain, &spanning), Some(Backend::Streaming));
        let streaming = routing(Backend::Streaming, 5.0, 20.0, None);
        assert_eq!(alternative(&uncertain, &streaming), Some(Backend::Single));
        // A range below or above the threshold is certain enough.
        let below = routing(Backend::Single, 1.0, 9.0, None);
        assert_eq!(alternative(&uncertain, &below), None);
        let above = routing(Backend::Streaming, 10.5, 30.0, None);
        assert_eq!(alternative(&uncertain, &above), None);
        // `always` races those too; `off` races nothing.
        assert_eq!(
            alternative(&config(RaceMode::Always), &below),
            Some(Backend::Streaming)
        );
        assert_eq!(alternative(&config(RaceMode::Off), &spanning), None);
        // A mode that cannot run the query here is not raced.
        let one_member = routing(
            Backend::Single,
            5.0,
            20.0,
            Some("needs at least 2 pool members ready to run tasks, and 1 are"),
        );
        assert_eq!(alternative(&uncertain, &one_member), None);
        // Requested modes, EXPLAIN, metadata statements and scales never race.
        let mut requested = spanning.clone();
        requested.requested = ExecutionMode::Single;
        assert_eq!(alternative(&uncertain, &requested), None);
        assert_eq!(
            super::alternative(&uncertain, StatementKind::Query, true, &spanning, &policy),
            None
        );
        assert_eq!(
            super::alternative(
                &uncertain,
                StatementKind::ExplainAnalyze,
                false,
                &spanning,
                &policy
            ),
            None
        );
        let scales = routing(Backend::Scales, 5.0, 20.0, None);
        assert_eq!(alternative(&uncertain, &scales), None);
    }

    /// A query does not race when its own memory limit, which both attempts
    /// share, cannot hold the state the two modes' estimates say cannot
    /// spill.
    #[test]
    fn attempts_that_would_not_fit_in_the_query_memory_together_do_not_race() {
        let mut routing = routing(Backend::Streaming, 5.0, 20.0, None);
        routing.candidates[0].required_bytes = 600.0;
        routing.candidates[1].required_bytes = 300.0;
        // Without a limit of its own, the node's admission weighs each
        // attempt.
        assert_eq!(memory_conflict(&routing, Backend::Single, None), None);
        assert_eq!(memory_conflict(&routing, Backend::Single, Some(900)), None);
        assert_eq!(
            memory_conflict(&routing, Backend::Single, Some(899)).as_deref(),
            Some(
                "; it does not race single: its two attempts are estimated to need 900 B that \
                 cannot spill, more than its 899 B memory limit, which they share"
            )
        );
        // An estimate that is missing or not finite says nothing.
        routing.candidates[1].required_bytes = f64::NAN;
        assert_eq!(memory_conflict(&routing, Backend::Single, Some(1)), None);
        routing.candidates.pop();
        assert_eq!(memory_conflict(&routing, Backend::Streaming, Some(1)), None);
    }

    /// One node's attempt counts what its memory pool reserves, as its
    /// admission does, not the single-node reference.
    #[test]
    fn a_single_attempt_counts_what_its_pool_reserves() {
        let mut routing = routing(Backend::Streaming, 5.0, 20.0, None);
        routing.candidates[0].required_bytes = 900.0;
        routing.candidates[0].reserved_memory = Some(MemoryEstimate {
            required_bytes: 200.0,
            peak_bytes: 200.0,
            spill_bytes: 0.0,
        });
        routing.candidates[1].required_bytes = 300.0;
        assert_eq!(memory_conflict(&routing, Backend::Single, Some(500)), None);
        assert_eq!(
            memory_conflict(&routing, Backend::Single, Some(499)).as_deref(),
            Some(
                "; it does not race single: its two attempts are estimated to need 500 B that \
                 cannot spill, more than its 499 B memory limit, which they share"
            )
        );
        let queue = Admission::new(AdmissionConfig {
            slots: 2,
            interactive_slots: 0,
            interactive_max_estimated_seconds: 10.0,
            memory_bytes: Some(1000),
        });
        routing.mode = Backend::Single;
        let demand = super::super::admission_demand(&routing, &queue, &RoutingPolicy::default());
        assert_eq!(demand.memory_bytes, 200);
        routing.mode = Backend::Streaming;
        let demand = super::super::admission_demand(&routing, &queue, &RoutingPolicy::default());
        assert_eq!(demand.memory_bytes, 300);
    }

    #[test]
    fn race_modes_parse() {
        assert_eq!("off".parse::<RaceMode>().unwrap(), RaceMode::Off);
        assert_eq!(
            "uncertain".parse::<RaceMode>().unwrap(),
            RaceMode::Uncertain
        );
        assert_eq!("always".parse::<RaceMode>().unwrap(), RaceMode::Always);
        let error = "sometimes".parse::<RaceMode>().unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidRequest);
        assert!(RaceConfig {
            buffer_bytes: 0,
            ..RaceConfig::default()
        }
        .validate()
        .is_err());
    }

    /// A race's state only moves forward: from waiting to racing, then to
    /// decided or ended. Once its query has ended, its alternative starting
    /// or an attempt winning does not make it racing or decided again, and
    /// a decided race stays decided when its query ends.
    #[test]
    fn a_race_moves_only_forward() {
        let config = config(RaceMode::Always);
        let mut race = RaceInfo::new(Backend::Single, Backend::Streaming, &config);
        race.end();
        race.start_racing(5, "streaming started".to_string());
        assert_eq!(race.state, RaceState::Ended);
        assert_eq!(race.alternative_started_ms, Some(5));
        race.decide(Backend::Streaming, "streaming finished first".to_string());
        assert_eq!((race.state, race.winner), (RaceState::Ended, None));
        assert_eq!(race.events, ["streaming started"]);

        let mut race = RaceInfo::new(Backend::Single, Backend::Streaming, &config);
        race.start_racing(5, "streaming started".to_string());
        assert_eq!(race.state, RaceState::Racing);
        race.decide(Backend::Single, "single finished first".to_string());
        race.end();
        assert_eq!(
            (race.state, race.winner),
            (RaceState::Decided, Some(Backend::Single))
        );
        assert_eq!(race.events, ["streaming started", "single finished first"]);
    }

    /// One partition whose stream yields `batches` one-row batches, each once
    /// `gate` gives it a permit, and then ends.
    #[derive(Debug)]
    struct Gated {
        schema: SchemaRef,
        gate: Arc<Semaphore>,
        batches: usize,
    }

    impl PartitionStream for Gated {
        fn schema(&self) -> &SchemaRef {
            &self.schema
        }

        fn execute(&self, _: Arc<TaskContext>) -> SendableRecordBatchStream {
            let gate = Arc::clone(&self.gate);
            let batch = RecordBatch::try_new(
                Arc::clone(&self.schema),
                vec![Arc::new(Int64Array::from(vec![1_i64]))],
            )
            .unwrap();
            let batches = futures::stream::iter(0..self.batches).then(move |_| {
                let gate = Arc::clone(&gate);
                let batch = batch.clone();
                async move {
                    gate.acquire().await.expect("the gate is open").forget();
                    Ok(batch)
                }
            });
            Box::pin(RecordBatchStreamAdapter::new(
                Arc::clone(&self.schema),
                batches,
            ))
        }
    }

    /// A plan of one [`Gated`] partition.
    fn gated(gate: &Arc<Semaphore>, batches: usize) -> Arc<dyn ExecutionPlan> {
        let schema: SchemaRef =
            Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
        let partition = Gated {
            schema: Arc::clone(&schema),
            gate: Arc::clone(gate),
            batches,
        };
        Arc::new(
            StreamingTableExec::try_new(
                schema,
                vec![Arc::new(partition)],
                None,
                Vec::<LexOrdering>::new(),
                false,
                None,
            )
            .unwrap(),
        )
    }

    fn engine() -> QueryEngine {
        QueryEngine::new(
            EngineConfig::default(),
            Arc::new(StaticDirectory::new().with_kind("generic")),
            Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
            Arc::new(RuntimeEnv::default()),
        )
    }

    async fn prepare(engine: &QueryEngine) -> PreparedQuery {
        engine
            .prepare(&QueryRequest {
                sql: "SELECT 1".to_string(),
                ..Default::default()
            })
            .await
            .unwrap()
    }

    /// A contender in `backend` that runs `plan`, and weak references to the
    /// plans it holds: the one it runs and its prepared query's.
    async fn contender(
        engine: &QueryEngine,
        backend: Backend,
        plan: Arc<dyn ExecutionPlan>,
    ) -> (Contender, [Weak<dyn ExecutionPlan>; 2]) {
        let prepared = prepare(engine).await;
        let planned = PlannedExecution::new(plan, prepared.session().task_ctx(), None);
        let plans = [
            Arc::downgrade(planned.plan()),
            Arc::downgrade(prepared.physical_plan()),
        ];
        let contender = Contender {
            plan: Plan {
                backend,
                planned,
                prepared,
            },
            demand: Demand {
                class: QueryClass::Interactive,
                memory_bytes: 0,
            },
        };
        (contender, plans)
    }

    /// What a test's [`Planner`] gives when it plans an alternative.
    #[derive(Debug)]
    enum Planned {
        /// An execution of this plan, distributed as described.
        Plan(Arc<dyn ExecutionPlan>, Option<DistributionInfo>),
        /// An error.
        Fail,
        /// A panic.
        Panic,
    }

    /// The backend of a test's alternative: once `gate` gives it a permit,
    /// it plans what the test chose, and keeps weak references to the plan
    /// it gave and to the physical plan of the copy it planned.
    #[derive(Debug)]
    struct Planner {
        mode: Backend,
        gate: Arc<Semaphore>,
        /// How many times it was asked to plan.
        calls: AtomicUsize,
        /// How many of its plannings were dropped, finished or not.
        dropped: Arc<AtomicUsize>,
        planned: Mutex<Option<Planned>>,
        plans: Mutex<Vec<Weak<dyn ExecutionPlan>>>,
    }

    /// Counts its drop in a [`Planner`]'s `dropped`.
    struct Dropped(Arc<AtomicUsize>);

    impl Drop for Dropped {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl Planner {
        fn new(mode: Backend, gate: &Arc<Semaphore>, planned: Planned) -> Arc<Self> {
            Arc::new(Self {
                mode,
                gate: Arc::clone(gate),
                calls: AtomicUsize::new(0),
                dropped: Arc::new(AtomicUsize::new(0)),
                planned: Mutex::new(Some(planned)),
                plans: Mutex::new(Vec::new()),
            })
        }

        /// The plans it gave: the execution's, then the copy's.
        fn plans(&self) -> Vec<Weak<dyn ExecutionPlan>> {
            self.plans.lock().unwrap().clone()
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }

        /// Check that it was asked to plan once, and wait until that
        /// planning is dropped: when it finished, or, for one that did not,
        /// when the race no longer needed it. A race drops it exactly once,
        /// however the race ends.
        async fn dropped_once(&self) {
            assert_eq!(self.calls(), 1);
            tokio::time::timeout(Duration::from_secs(30), async {
                while self.dropped.load(Ordering::SeqCst) == 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("the planning was dropped");
            assert_eq!(self.dropped.load(Ordering::SeqCst), 1);
        }
    }

    #[async_trait::async_trait]
    impl ExecutionBackend for Planner {
        fn backend(&self) -> Backend {
            self.mode
        }

        async fn plan(
            &self,
            prepared: &PreparedQuery,
            _query_id: &str,
        ) -> Result<PlannedExecution, QueryError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let _dropped = Dropped(Arc::clone(&self.dropped));
            self.gate
                .acquire()
                .await
                .expect("the gate is open")
                .forget();
            let planned = self.planned.lock().unwrap().take().expect("planned once");
            match planned {
                Planned::Plan(plan, distribution) => {
                    let planned =
                        PlannedExecution::new(plan, prepared.session().task_ctx(), distribution);
                    self.plans.lock().unwrap().extend([
                        Arc::downgrade(planned.plan()),
                        Arc::downgrade(prepared.physical_plan()),
                    ]);
                    Ok(planned)
                }
                Planned::Fail => Err(QueryError::new(ErrorCode::Internal, "injected")),
                Planned::Panic => panic!("injected"),
            }
        }
    }

    /// A gate that lets one planning through.
    fn open() -> Arc<Semaphore> {
        Arc::new(Semaphore::new(1))
    }

    /// A node's planning slots, `free` of them free.
    fn slots(free: usize) -> Arc<Semaphore> {
        Arc::new(Semaphore::new(free))
    }

    /// An alternative that `planner` plans from a copy of `SELECT 1`, the
    /// query of every test race, with one of `slots`.
    async fn alternative_by(
        engine: &QueryEngine,
        planner: &Arc<Planner>,
        slots: &Arc<Semaphore>,
    ) -> Alternative {
        let query = prepare(engine).await;
        alternative_of(query.replanned().boxed(), planner, slots)
    }

    /// An alternative that `planner` plans from the copy `replan` gives.
    fn alternative_of(
        replan: BoxFuture<'static, Result<PreparedQuery, QueryError>>,
        planner: &Arc<Planner>,
        slots: &Arc<Semaphore>,
    ) -> Alternative {
        let backend: Arc<Planner> = Arc::clone(planner);
        Alternative {
            backend,
            demand: Demand {
                class: QueryClass::Interactive,
                memory_bytes: 0,
            },
            replan,
            query_id: "race".to_string(),
            planning: Arc::clone(slots),
            runtime: tokio::runtime::Handle::current(),
            history: None,
            observer: None,
        }
    }

    fn alive(plans: &[Weak<dyn ExecutionPlan>]) -> bool {
        plans.iter().all(|plan| plan.upgrade().is_some())
    }

    fn gone(plans: &[Weak<dyn ExecutionPlan>]) -> bool {
        plans.iter().all(|plan| plan.upgrade().is_none())
    }

    /// A racing query: its handle, the sink its rows are published to and
    /// the receiving end, and the node's admission queue.
    struct Race {
        handle: QueryHandle,
        sink: ResultSink,
        published: mpsc::Receiver<RecordBatch>,
        queue: Arc<Admission>,
        config: RaceConfig,
    }

    async fn race_of(
        engine: &QueryEngine,
        primary: Backend,
        alternative: Backend,
        delay: Duration,
        buffer_bytes: usize,
    ) -> Race {
        race_within(engine, primary, alternative, delay, buffer_bytes, None).await
    }

    /// [`race_of`] for a query whose memory holds at most `memory_limit`
    /// bytes.
    async fn race_within(
        engine: &QueryEngine,
        primary: Backend,
        alternative: Backend,
        delay: Duration,
        buffer_bytes: usize,
        memory_limit: Option<usize>,
    ) -> Race {
        let prepared = prepare(engine).await;
        let (sink, published) = mpsc::channel(16);
        // The rows are read from `published`, not through the handle.
        let (_, unread) = mpsc::channel(1);
        let open = Arc::new(tokio::sync::Semaphore::new(1))
            .try_acquire_owned()
            .unwrap();
        let memory = match memory_limit {
            None => Arc::clone(prepared.memory()),
            Some(limit) => Arc::new(QueryMemoryPool::new(
                Arc::new(UnboundedMemoryPool::default()),
                Some(limit),
            )),
        };
        let handle = QueryHandle::new(
            QueryMeta {
                id: QueryId::new("race", &crate::service::new_instance_id()),
                kind: StatementKind::Query,
                schema: prepared.schema(),
                bindings: Vec::new(),
                routing: routing(primary, 1.0, 2.0, None),
                estimate: WorkEstimate::default(),
                format: ResultFormat::Json,
                submitted_at: SystemTime::now(),
                timeout: Duration::from_secs(60),
                planning: Duration::ZERO,
                memory,
            },
            Instant::now(),
            ResultReader::new(unread),
            None,
            open,
        );
        let config = RaceConfig {
            mode: RaceMode::Always,
            delay,
            buffer_bytes,
        };
        handle.begin_race(RaceInfo::new(primary, alternative, &config));
        Race {
            handle,
            sink: ResultSink::Channel(sink),
            published,
            queue: Admission::new(AdmissionConfig {
                slots: 2,
                interactive_slots: 0,
                interactive_max_estimated_seconds: 10.0,
                memory_bytes: None,
            }),
            config,
        }
    }

    /// The loser is dropped, with its plan and its prepared query's, when the
    /// race is decided, whatever state it was in; the winner's plan comes back
    /// to report the query.
    #[tokio::test]
    async fn the_loser_is_dropped_when_the_race_is_decided() {
        let engine = engine();

        // The alternative finishes while the primary still runs: the primary
        // loses.
        let mut race = race_of(
            &engine,
            Backend::Streaming,
            Backend::Single,
            Duration::ZERO,
            1 << 20,
        )
        .await;
        let never = Arc::new(Semaphore::new(0));
        let once = Arc::new(Semaphore::new(1));
        let (primary, primary_plans) =
            contender(&engine, Backend::Streaming, gated(&never, 1)).await;
        let planner = Planner::new(
            Backend::Single,
            &open(),
            Planned::Plan(gated(&once, 1), None),
        );
        let alternative = alternative_by(&engine, &planner, &slots(1)).await;
        let (result, reported) = run(
            &race.handle,
            primary,
            alternative,
            &race.config,
            &mut race.sink,
            Arc::clone(&race.queue),
        )
        .await;
        result.unwrap();
        assert_eq!(reported.backend, Backend::Single);
        assert!(gone(&primary_plans));
        let alternative_plans = planner.plans();
        assert_eq!(alternative_plans.len(), 2);
        assert!(alive(&alternative_plans));
        drop(reported);
        assert!(gone(&alternative_plans));
        let info = race.handle.info().race.unwrap();
        assert_eq!(info.state, RaceState::Decided);
        assert_eq!(info.winner, Some(Backend::Single));
        assert!(info.alternative_started_ms.is_some(), "{info:?}");
        assert_eq!(race.published.recv().await.unwrap().num_rows(), 1);
        assert!(race.published.try_recv().is_err());
        assert_eq!(race.queue.running(), ([0, 0], 0));
        planner.dropped_once().await;

        // The primary's first batch fills a one-byte buffer while the
        // alternative runs: the alternative is gone, with its slot, before
        // the primary's rows are all published. Planning the alternative
        // takes 50 ms or more, which its start says.
        let mut race = race_of(
            &engine,
            Backend::Single,
            Backend::Streaming,
            Duration::ZERO,
            1,
        )
        .await;
        let gate = Arc::new(Semaphore::new(0));
        let never = Arc::new(Semaphore::new(0));
        let (primary, primary_plans) = contender(&engine, Backend::Single, gated(&gate, 2)).await;
        let planning = Arc::new(Semaphore::new(0));
        let planner = Planner::new(
            Backend::Streaming,
            &planning,
            Planned::Plan(gated(&never, 1), None),
        );
        let alternative = alternative_by(&engine, &planner, &slots(1)).await;
        let running = run(
            &race.handle,
            primary,
            alternative,
            &race.config,
            &mut race.sink,
            Arc::clone(&race.queue),
        );
        let published = &mut race.published;
        let (handle, queue) = (&race.handle, &race.queue);
        let watch = async {
            while planner.calls() == 0 {
                tokio::task::yield_now().await;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
            planning.add_permits(1);
            while handle.info().race.unwrap().state != RaceState::Racing {
                tokio::task::yield_now().await;
            }
            let alternative_plans = planner.plans();
            assert_eq!(alternative_plans.len(), 2);
            assert_eq!(queue.running(), ([2, 0], 0));
            gate.add_permits(1);
            assert_eq!(published.recv().await.unwrap().num_rows(), 1);
            // Decided, and the primary still runs.
            assert!(gone(&alternative_plans));
            assert!(alive(&primary_plans));
            assert_eq!(queue.running(), ([1, 0], 0));
            gate.add_permits(1);
            assert_eq!(published.recv().await.unwrap().num_rows(), 1);
        };
        let ((result, reported), ()) = tokio::join!(running, watch);
        result.unwrap();
        assert_eq!(reported.backend, Backend::Single);
        assert!(alive(&primary_plans));
        drop(reported);
        assert!(gone(&primary_plans));
        let info = race.handle.info().race.unwrap();
        assert_eq!(info.winner, Some(Backend::Single));
        let [start, decided] = info.events.as_slice() else {
            panic!("{info:?}");
        };
        let planned = start
            .strip_prefix("streaming started; it was planned in ")
            .and_then(|rest| rest.strip_suffix(" ms"))
            .and_then(|ms| ms.parse::<u64>().ok())
            .unwrap_or_else(|| panic!("{info:?}"));
        // Its planning began once the primary ran, and ended before it
        // started.
        let started = info.alternative_started_ms.unwrap();
        assert!((50..=started).contains(&planned), "{info:?}");
        assert_eq!(
            decided,
            "single filled the 1-byte race buffer first, so its rows are published"
        );
        assert_eq!(race.queue.running(), ([0, 0], 0));
        planner.dropped_once().await;

        // The primary finishes before the delay: the alternative, planned
        // and waiting for the delay, never started and is gone too.
        let mut race = race_of(
            &engine,
            Backend::Single,
            Backend::Streaming,
            Duration::from_secs(3600),
            1 << 20,
        )
        .await;
        let gate = Arc::new(Semaphore::new(0));
        let never = Arc::new(Semaphore::new(0));
        let (primary, primary_plans) = contender(&engine, Backend::Single, gated(&gate, 1)).await;
        let planner = Planner::new(
            Backend::Streaming,
            &open(),
            Planned::Plan(gated(&never, 1), None),
        );
        let alternative = alternative_by(&engine, &planner, &slots(1)).await;
        let running = run(
            &race.handle,
            primary,
            alternative,
            &race.config,
            &mut race.sink,
            Arc::clone(&race.queue),
        );
        let watch = async {
            while planner.plans().is_empty() {
                tokio::task::yield_now().await;
            }
            gate.add_permits(1);
        };
        let ((result, reported), ()) = tokio::join!(running, watch);
        result.unwrap();
        assert_eq!(reported.backend, Backend::Single);
        assert!(alive(&primary_plans));
        let alternative_plans = planner.plans();
        assert_eq!(alternative_plans.len(), 2);
        assert!(gone(&alternative_plans));
        let info = race.handle.info().race.unwrap();
        assert_eq!(info.winner, Some(Backend::Single));
        assert_eq!(info.alternative_started_ms, None);
        assert_eq!(race.queue.running(), ([0, 0], 0));
        planner.dropped_once().await;
    }

    /// A query that ends while both attempts run has no winner: the primary's
    /// plan reports it, and the alternative is gone.
    #[tokio::test]
    async fn without_a_winner_the_primary_reports() {
        let engine = engine();
        let mut race = race_of(
            &engine,
            Backend::Streaming,
            Backend::Single,
            Duration::ZERO,
            1 << 20,
        )
        .await;
        let never = Arc::new(Semaphore::new(0));
        let (primary, primary_plans) =
            contender(&engine, Backend::Streaming, gated(&never, 1)).await;
        let planner = Planner::new(
            Backend::Single,
            &open(),
            Planned::Plan(gated(&never, 1), None),
        );
        let alternative = alternative_by(&engine, &planner, &slots(1)).await;
        let running = run(
            &race.handle,
            primary,
            alternative,
            &race.config,
            &mut race.sink,
            Arc::clone(&race.queue),
        );
        let handle = &race.handle;
        let cancel = async {
            while handle.info().race.unwrap().state != RaceState::Racing {
                tokio::task::yield_now().await;
            }
            handle.cancel(QueryError::new(
                ErrorCode::Cancelled,
                "cancelled by the test",
            ));
        };
        let ((result, reported), ()) = tokio::join!(running, cancel);
        assert_eq!(result.unwrap_err().code, ErrorCode::Cancelled);
        assert_eq!(reported.backend, Backend::Streaming);
        assert!(alive(&primary_plans));
        let alternative_plans = planner.plans();
        assert_eq!(alternative_plans.len(), 2);
        assert!(gone(&alternative_plans));
        let info = race.handle.info().race.unwrap();
        assert_eq!(info.state, RaceState::Ended);
        assert_eq!(info.winner, None);
        assert!(race.published.try_recv().is_err());
        assert_eq!(race.queue.running(), ([0, 0], 0));
        planner.dropped_once().await;
    }

    /// A query that ends just as its alternative starts reports its race
    /// ended from that moment, before the race sees the end: the status that
    /// the service retires a settled query with cannot show it racing. The
    /// alternative's start does not make it racing again, and neither
    /// attempt wins.
    #[tokio::test]
    async fn a_race_ends_with_its_query() {
        let engine = engine();
        let Race {
            handle,
            mut sink,
            mut published,
            queue,
            config,
        } = race_of(
            &engine,
            Backend::Streaming,
            Backend::Single,
            Duration::ZERO,
            1 << 20,
        )
        .await;
        let handle = Arc::new(handle);
        let never = Arc::new(Semaphore::new(0));
        let (primary, _) = contender(&engine, Backend::Streaming, gated(&never, 1)).await;
        let planner = Planner::new(
            Backend::Single,
            &open(),
            Planned::Plan(gated(&never, 1), None),
        );
        let mut alternative = alternative_by(&engine, &planner, &slots(1)).await;
        // Cancel the query when its alternative is about to start, on the
        // race's own task, so the race sees the cancellation only after the
        // alternative started.
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (cancelling, states) = (Arc::clone(&handle), Arc::clone(&seen));
        alternative.observer = Some(Arc::new(move |_, _| {
            let before = cancelling.info().race.unwrap().state;
            cancelling.cancel(QueryError::new(
                ErrorCode::Cancelled,
                "cancelled by the test",
            ));
            let after = cancelling.info().race.unwrap().state;
            states.lock().unwrap().extend([before, after]);
        }));
        let (result, reported) = run(
            &handle,
            primary,
            alternative,
            &config,
            &mut sink,
            Arc::clone(&queue),
        )
        .await;
        assert_eq!(result.unwrap_err().code, ErrorCode::Cancelled);
        assert_eq!(reported.backend, Backend::Streaming);
        assert_eq!(
            *seen.lock().unwrap(),
            [RaceState::Waiting, RaceState::Ended]
        );
        let info = handle.info();
        assert_eq!(info.state, QueryState::Cancelled);
        let race = info.race.unwrap();
        assert_eq!(race.state, RaceState::Ended);
        assert_eq!(race.winner, None);
        // The alternative did start before the race saw the cancellation.
        assert!(race.alternative_started_ms.is_some(), "{race:?}");
        assert!(published.try_recv().is_err());
        assert_eq!(queue.running(), ([0, 0], 0));
        planner.dropped_once().await;
    }

    /// An attempt whose next batch the memory pool refuses decides the race,
    /// and its event says that, and which limit refused it, not that the
    /// buffer was full.
    #[tokio::test]
    async fn the_query_memory_decides_a_race_it_cannot_buffer() {
        let engine = engine();
        // No one-row batch fits in one byte.
        let mut race = race_within(
            &engine,
            Backend::Streaming,
            Backend::Single,
            Duration::ZERO,
            1 << 20,
            Some(1),
        )
        .await;
        let gate = Arc::new(Semaphore::new(0));
        let never = Arc::new(Semaphore::new(0));
        let (primary, primary_plans) =
            contender(&engine, Backend::Streaming, gated(&gate, 2)).await;
        let planner = Planner::new(
            Backend::Single,
            &open(),
            Planned::Plan(gated(&never, 1), None),
        );
        let alternative = alternative_by(&engine, &planner, &slots(1)).await;
        let running = run(
            &race.handle,
            primary,
            alternative,
            &race.config,
            &mut race.sink,
            Arc::clone(&race.queue),
        );
        let handle = &race.handle;
        let open = async {
            while handle.info().race.unwrap().state != RaceState::Racing {
                tokio::task::yield_now().await;
            }
            gate.add_permits(2);
        };
        let ((result, reported), ()) = tokio::join!(running, open);
        result.unwrap();
        assert_eq!(reported.backend, Backend::Streaming);
        let alternative_plans = planner.plans();
        assert_eq!(alternative_plans.len(), 2);
        assert!(gone(&alternative_plans));
        drop(reported);
        assert!(gone(&primary_plans));
        let info = race.handle.info().race.unwrap();
        assert_eq!(info.winner, Some(Backend::Streaming));
        // The batch `Gated` gives.
        let size = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)])),
            vec![Arc::new(Int64Array::from(vec![1_i64]))],
        )
        .unwrap()
        .get_array_memory_size();
        assert_eq!(
            info.events.last().unwrap(),
            &format!(
                "streaming was refused memory for more than 0 bytes of buffered rows, so its \
                 rows are published: cannot reserve {size} more bytes for race buffer \
                 (streaming): the query holds 0 bytes and its memory limit is 1 \
                 (SQL_QUERY_MEMORY_LIMIT_BYTES)"
            )
        );
        // Both rows are published, the one the memory refused included.
        assert_eq!(race.published.recv().await.unwrap().num_rows(), 1);
        assert_eq!(race.published.recv().await.unwrap().num_rows(), 1);
        assert!(race.published.try_recv().is_err());
        assert_eq!(race.handle.meta.memory.reserved(), 0);
        assert_eq!(race.queue.running(), ([0, 0], 0));
        planner.dropped_once().await;
    }

    /// The primary is admitted and runs while its alternative is still being
    /// planned: here it finishes and publishes its rows while the planning
    /// waits in its backend, and the planning stops.
    #[tokio::test]
    async fn the_primary_runs_while_its_alternative_is_planned() {
        let engine = engine();
        let mut race = race_of(
            &engine,
            Backend::Single,
            Backend::Streaming,
            Duration::from_secs(3600),
            1 << 20,
        )
        .await;
        let gate = Arc::new(Semaphore::new(0));
        let (primary, primary_plans) = contender(&engine, Backend::Single, gated(&gate, 1)).await;
        // Planning the alternative never ends.
        let closed = Arc::new(Semaphore::new(0));
        let never = Arc::new(Semaphore::new(0));
        let planner = Planner::new(
            Backend::Streaming,
            &closed,
            Planned::Plan(gated(&never, 1), None),
        );
        let slots = slots(1);
        let alternative = alternative_by(&engine, &planner, &slots).await;
        let running = run(
            &race.handle,
            primary,
            alternative,
            &race.config,
            &mut race.sink,
            Arc::clone(&race.queue),
        );
        let (handle, published) = (&race.handle, &mut race.published);
        let watch = async {
            // The primary runs, and the alternative's copy is planned and
            // waits in its backend.
            while handle.state() != QueryState::Running || planner.calls() == 0 {
                tokio::task::yield_now().await;
            }
            gate.add_permits(1);
            assert_eq!(published.recv().await.unwrap().num_rows(), 1);
        };
        let ((result, reported), ()) = tokio::time::timeout(Duration::from_secs(30), async {
            tokio::join!(running, watch)
        })
        .await
        .expect("the primary ran while its alternative was planned");
        result.unwrap();
        assert_eq!(reported.backend, Backend::Single);
        drop(reported);
        assert!(gone(&primary_plans));
        let info = race.handle.info().race.unwrap();
        assert_eq!(info.state, RaceState::Decided);
        assert_eq!(info.winner, Some(Backend::Single));
        assert_eq!(info.alternative_started_ms, None);
        assert_eq!(info.events, ["single finished first"]);
        assert_eq!(planner.calls(), 1);
        assert!(planner.plans().is_empty());
        assert_eq!(race.queue.running(), ([0, 0], 0));
        // The planning stopped, and its slot came back.
        planner.dropped_once().await;
        tokio::time::timeout(Duration::from_secs(30), async {
            while slots.available_permits() != 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the planning slot came back");
    }

    /// Run a race whose alternative does not start, in `single` first, and
    /// return its report: the primary runs alone, publishes its two rows and
    /// succeeds, and the race is decided before its first row (with a long
    /// delay, without waiting for it). The alternative leaves no admission
    /// or planning slot behind.
    async fn alone(engine: &QueryEngine, delay: Duration, alternative: Alternative) -> RaceInfo {
        let mut race = race_of(engine, Backend::Single, Backend::Streaming, delay, 1 << 20).await;
        let gate = Arc::new(Semaphore::new(0));
        let (primary, primary_plans) = contender(engine, Backend::Single, gated(&gate, 2)).await;
        let slots = Arc::clone(&alternative.planning);
        let free = slots.available_permits();
        let running = run(
            &race.handle,
            primary,
            alternative,
            &race.config,
            &mut race.sink,
            Arc::clone(&race.queue),
        );
        let (handle, published) = (&race.handle, &mut race.published);
        let watch = async {
            while handle.info().race.unwrap().state != RaceState::Decided {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            assert!(published.try_recv().is_err());
            gate.add_permits(2);
            for _ in 0..2 {
                assert_eq!(published.recv().await.unwrap().num_rows(), 1);
            }
        };
        let ((result, reported), ()) = tokio::time::timeout(Duration::from_secs(30), async {
            tokio::join!(running, watch)
        })
        .await
        .expect("the race was decided without the alternative");
        result.unwrap();
        assert_eq!(reported.backend, Backend::Single);
        drop(reported);
        assert!(gone(&primary_plans));
        assert!(race.published.try_recv().is_err());
        let info = race.handle.info().race.unwrap();
        assert_eq!(info.state, RaceState::Decided);
        assert_eq!(info.winner, Some(Backend::Single));
        assert_eq!(info.alternative_started_ms, None);
        assert_eq!(race.queue.running(), ([0, 0], 0));
        tokio::time::timeout(Duration::from_secs(30), async {
            while slots.available_permits() != free {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the planning slot came back");
        info
    }

    /// An alternative that cannot be planned, or whose plan cannot race the
    /// primary's, does not start; the query runs in its primary alone and
    /// succeeds, and the race says why.
    #[tokio::test]
    async fn an_alternative_that_cannot_be_planned_leaves_the_primary_alone() {
        let engine = engine();
        let hour = Duration::from_secs(3600);
        let never = Arc::new(Semaphore::new(0));
        let runs = || Planned::Plan(gated(&never, 1), None);
        let alone_because = |why: &str| {
            [format!(
                "the alternative did not start: {why}; single runs alone"
            )]
        };

        // No planning slot is free: the alternative does not wait for one.
        let planner = Planner::new(Backend::Streaming, &open(), runs());
        let alternative = alternative_by(&engine, &planner, &slots(0)).await;
        let info = alone(&engine, hour, alternative).await;
        assert_eq!(info.events, alone_because("no planning slot was free"));
        assert!(planner.plans().is_empty());
        assert_eq!(planner.calls(), 0);

        // Planning the query again fails.
        let planner = Planner::new(Backend::Streaming, &open(), runs());
        let failed = async { Err(QueryError::new(ErrorCode::Internal, "injected")) }.boxed();
        let info = alone(&engine, hour, alternative_of(failed, &planner, &slots(1))).await;
        assert_eq!(
            info.events,
            alone_because("planning the query again failed: injected")
        );
        assert!(planner.plans().is_empty());
        assert_eq!(planner.calls(), 0);

        // Its mode cannot plan the copy.
        let planner = Planner::new(Backend::Streaming, &open(), Planned::Fail);
        let alternative = alternative_by(&engine, &planner, &slots(1)).await;
        let info = alone(&engine, hour, alternative).await;
        assert_eq!(
            info.events,
            alone_because("streaming could not plan the query's copy: injected")
        );
        planner.dropped_once().await;

        // Planning panics.
        let planner = Planner::new(Backend::Streaming, &open(), Planned::Panic);
        let alternative = alternative_by(&engine, &planner, &slots(1)).await;
        let info = alone(&engine, hour, alternative).await;
        let [event] = info.events.as_slice() else {
            panic!("{info:?}");
        };
        assert!(
            event.starts_with("the alternative did not start: planning it failed: task ")
                && event.ends_with(" panicked with message \"injected\"; single runs alone"),
            "{info:?}"
        );
        planner.dropped_once().await;

        // Planning takes longer than the delay, or a second when the delay is
        // shorter: it is stopped then.
        let planner = Planner::new(Backend::Streaming, &Arc::new(Semaphore::new(0)), runs());
        let alternative = alternative_by(&engine, &planner, &slots(1)).await;
        let info = alone(&engine, Duration::ZERO, alternative).await;
        assert_eq!(
            info.events,
            alone_because("it was not planned within 1000 ms")
        );
        planner.dropped_once().await;

        // Its streaming plan is not distributed: it is dropped at once.
        let local = DistributionInfo {
            distributed: false,
            stages: Vec::new(),
            ready_workers: 2,
            exchange_compression: None,
            max_tasks_per_stage: None,
        };
        let planner = Planner::new(
            Backend::Streaming,
            &open(),
            Planned::Plan(gated(&never, 1), Some(local)),
        );
        let alternative = alternative_by(&engine, &planner, &slots(1)).await;
        let info = alone(&engine, hour, alternative).await;
        assert_eq!(info.events, alone_because(NOT_DISTRIBUTED));
        let plans = planner.plans();
        assert_eq!(plans.len(), 2);
        assert!(gone(&plans));
        planner.dropped_once().await;

        // The copy's result schema is not the query's.
        let other = engine
            .prepare(&QueryRequest {
                sql: "SELECT 'one'".to_string(),
                ..Default::default()
            })
            .await
            .unwrap();
        let planner = Planner::new(Backend::Streaming, &open(), runs());
        let alternative = alternative_of(other.replanned().boxed(), &planner, &slots(1));
        let info = alone(&engine, hour, alternative).await;
        assert_eq!(
            info.events,
            alone_because("the query planned again has another result schema")
        );
        let plans = planner.plans();
        assert_eq!(plans.len(), 2);
        assert!(gone(&plans));
        planner.dropped_once().await;
    }
}
