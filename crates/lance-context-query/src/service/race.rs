//! Controlled racing between two execution modes of one `auto` query.
//!
//! When `auto`'s estimate of a query is uncertain, the mode it chose may be
//! the slower one. With racing on (`SQL_RACE`), such a query starts in the
//! chosen mode, the primary, and if that has not finished after a delay, in
//! the other of `single` and `streaming` too, the alternative, provided the
//! node can admit it at once. Whether a query races does not depend on the
//! size of its result: the race buffer bounds what a large result holds.
//!
//! Both attempts read the same table versions with the same parameters,
//! session settings (the query's clock included) and deadline, and share
//! the query's memory limit, but each runs a physical plan of its own: the
//! alternative's is planned again from the query's logical plan when the
//! query is submitted ([`PreparedQuery::replanned`]). DataFusion operators
//! keep the state of their execution (a repartition's channels, a hash
//! join's collected build side), which two executions of one operator would
//! share. A query whose streaming plan is not distributed does not race:
//! both modes would run it on this node alone.
//!
//! No row is published while both attempts may still win: each attempt
//! holds its batches in a buffer charged to the query's memory pool. The
//! first attempt to finish wins: its buffer is published, and the other
//! attempt, the loser, is cancelled and dropped at that moment: its stream
//! (which stops its scans, tasks and exchanges), its buffer, its plan with
//! the operators' state and memory, and last its admission slot. An
//! alternative still being admitted, or not yet started, is dropped the
//! same way. The race also ends when an attempt's buffer reaches
//! `SQL_RACE_BUFFER_BYTES` or the query's memory cannot hold more of its
//! rows: that attempt wins at that moment, and the rest of its rows are
//! published as they come. So the result is one attempt's rows, never a mix
//! of both. Before the race is decided, an attempt that fails leaves the
//! other to run alone, which wins; after it, the winner's failure fails the
//! query. A primary that fails before the alternative starts fails the
//! query, as without racing.
//!
//! The limits of this design:
//! - The alternative is planned when the query is submitted, whether or not
//!   it starts later: every racing query plans twice (a scan's sampled
//!   filter selectivity included), and so does a query in `single` first
//!   whose streaming plan then turns out not to be distributed.
//! - While both attempts run, the query holds two admission slots: the
//!   node's running queries and its admission gauges count it twice.
//! - Both attempts are polled by the query's one task, so the work an
//!   attempt does inline there (all of a `single` plan's operators that do
//!   not run on tasks of their own, a `streaming` plan's coordinating stage)
//!   delays the other's.
//! - An alternative whose call for a worker's reservation is in flight when
//!   the race is decided abandons the call; a reservation the worker grants
//!   in the meantime holds its slots until its lease expires (15 s by
//!   default).
//! - The query's `execution` (mode, distribution and admission) and its
//!   history's mode and initial plan describe the primary even when the
//!   alternative won; its `stats`, the history's final profile and the
//!   telemetry describe the winner, which `race.winner` names.

use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow_array::RecordBatch;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use datafusion::execution::SendableRecordBatchStream;
use futures::future::{BoxFuture, OptionFuture};
use futures::{FutureExt as _, StreamExt as _};

use super::admission::{Admission, Demand, Grant};
use super::handle::QueryHandle;
use super::pipeline::ActivePipeline;
use super::routing::{Backend, ExecutionMode, PlannedExecution, RoutingDecision, RoutingPolicy};
use super::{deliver, shutting_down, ResultSink};
use crate::engine::PreparedQuery;
use crate::error::QueryError;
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
/// ([`runs_alone`]).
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

/// What the routing reason adds when a query does not race `mode` because
/// its streaming plan runs on this node alone.
pub(crate) fn runs_alone_reason(mode: Backend) -> String {
    format!(
        "; it does not race {mode}: its streaming plan is not distributed, so both modes would \
         run it on this node alone"
    )
}

/// Where a race is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RaceState {
    /// The primary runs alone until the delay passes.
    Waiting,
    /// Both attempts run.
    Racing,
    /// One attempt's rows are published; the other attempt is gone.
    Decided,
    /// The query ended before an attempt won.
    Ended,
}

/// A racing query's attempts, in its status.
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alternative_started_ms: Option<u64>,
    /// The attempt whose rows the query returns. The query's `stats` and
    /// history profile describe this attempt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub winner: Option<Backend>,
    /// What happened, in order: an alternative that did not start, an
    /// attempt that failed, how the race was decided.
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

/// One way to run the query, before it is admitted.
pub(super) struct Contender {
    pub plan: Plan,
    pub demand: Demand,
}

/// A contender admitted to run. Its fields drop in order: its worker
/// reservations, its plan, and last its admission slot.
struct Admitted {
    pipeline: Option<ActivePipeline>,
    plan: Plan,
    grant: Grant,
}

impl Admitted {
    /// Start executing. When the plan cannot start, its reservations are
    /// gone and the rest comes back with the error.
    fn start(mut self, handle: &QueryHandle) -> Result<Attempt, (QueryError, Box<Self>)> {
        let stream = match self.plan.planned.execute_admitted(self.pipeline.take()) {
            Ok(stream) => stream,
            Err(error) => return Err((error, Box::new(self))),
        };
        let pool: Arc<dyn MemoryPool> = handle.meta.memory.clone();
        let reservation =
            MemoryConsumer::new(format!("race buffer ({})", self.plan.backend)).register(&pool);
        Ok(Attempt {
            stream,
            buffered: Vec::new(),
            reservation,
            plan: self.plan,
            _grant: self.grant,
        })
    }
}

/// An attempt that runs. Its fields drop in order: its stream first, which
/// stops its scans, tasks and exchanges and returns its worker reservations,
/// then its buffer, its plan, and last its admission slot.
struct Attempt {
    stream: SendableRecordBatchStream,
    buffered: Vec<RecordBatch>,
    reservation: MemoryReservation,
    plan: Plan,
    _grant: Grant,
}

/// What holding a batch left of an attempt's room for more.
enum Held {
    /// The buffer can take more.
    Room,
    /// The buffer reached the race buffer bound.
    Full,
    /// The query's memory could not hold the batch.
    NoMemory,
}

impl Attempt {
    /// Hold a batch until the race is decided. The batch is held even when
    /// it fills the buffer or the query's memory refuses it: the attempt
    /// then wins, and the batch is published with the others.
    fn hold(&mut self, batch: RecordBatch, limit: usize) -> Held {
        let size = batch.get_array_memory_size();
        let held = if self.reservation.size().saturating_add(size) > limit {
            Held::Full
        } else if self.reservation.try_grow(size).is_err() {
            Held::NoMemory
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
    /// The query's memory could not hold more of its buffered rows.
    NoMemory,
    /// The other attempt did not start, or failed.
    Alone(String),
}

/// Run `primary`, start `alternative` after the configured delay, and
/// publish the rows of exactly one of them to `sink`. The loser is dropped
/// when the race is decided (see [`Attempt`]). Returns how execution ended
/// and the plan that reports it, for its counters and history: the
/// winner's, or the primary's when no attempt won.
pub(super) async fn run(
    handle: &QueryHandle,
    primary: Contender,
    alternative: Contender,
    config: &RaceConfig,
    sink: &mut ResultSink,
    queue: Arc<Admission>,
) -> (Result<(), QueryError>, Plan) {
    let (result, reported) = race(handle, primary, alternative, config, sink, &queue).await;
    if result.is_err() {
        handle.update_race(|race| {
            if race.state != RaceState::Decided {
                race.state = RaceState::Ended;
            }
        });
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

/// Admit the alternative only if the node can take it at once, and wait a
/// bounded time for its worker reservations. When this fails, or the future
/// is dropped, the contender's plan is dropped before its slot.
async fn admit_now(
    contender: Contender,
    queue: Arc<Admission>,
    wait: Duration,
) -> Result<Admitted, String> {
    let grant = queue
        .try_admit(contender.demand)
        .ok_or_else(|| "the node could not admit it at once".to_string())?;
    let mut admitted = Admitted {
        pipeline: None,
        plan: contender.plan,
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
    Ok(admitted)
}

async fn race(
    handle: &QueryHandle,
    primary: Contender,
    alternative: Contender,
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
    let first = match first.start(handle) {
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
    handle.update_race(|race| {
        race.state = RaceState::Decided;
        race.winner = Some(backend);
        race.events.push(match decision {
            Decision::Finished => format!("{backend} finished first"),
            Decision::Full => format!(
                "{backend} filled the {limit}-byte race buffer first, so its rows are published"
            ),
            Decision::NoMemory => format!(
                "the query's memory could hold no more than {held} bytes of {backend}'s \
                 buffered rows, so its rows are published"
            ),
            Decision::Alone(reason) => format!("{reason}; {backend} runs alone"),
        });
    });
    let result = publish(handle, &mut winner, finished, sink, deadline).await;
    (result, winner.plan)
}

/// Start the alternative after the delay, and run both attempts until one
/// wins. The loser is gone when this returns: an attempt that ran, an
/// alternative still being admitted, or one that never started. When the
/// query ends first, the primary's plan comes back with the error.
async fn decide(
    handle: &QueryHandle,
    mut first: Attempt,
    alternative: Contender,
    config: &RaceConfig,
    queue: &Arc<Admission>,
    deadline: tokio::time::Instant,
) -> Result<(Attempt, Decision), (QueryError, Box<Plan>)> {
    let started = Instant::now();
    let delay = tokio::time::sleep(config.delay);
    tokio::pin!(delay);
    // The alternative before its delay, while it is being admitted, and
    // once it runs.
    let mut pending = Some(alternative);
    let mut starting: Option<BoxFuture<'static, Result<Admitted, String>>> = None;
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
            () = &mut delay, if pending.is_some() => {
                let contender = pending.take().expect("checked above");
                let wait = config.delay.max(Duration::from_secs(1));
                starting = Some(admit_now(contender, Arc::clone(queue), wait).boxed());
            }
            Some(admitted) = OptionFuture::from(starting.as_mut()) => {
                starting = None;
                // An alternative that cannot start is dropped here.
                let attempt = admitted.and_then(|admitted| {
                    admitted.start(handle).map_err(|(error, _)| error.message)
                });
                match attempt {
                    Ok(attempt) => {
                        let backend = attempt.plan.backend;
                        second = Some(attempt);
                        handle.update_race(|race| {
                            race.state = RaceState::Racing;
                            race.alternative_started_ms = Some(started.elapsed().as_millis() as u64);
                            race.events.push(format!("{backend} started"));
                        });
                    }
                    Err(why) => {
                        let reason = format!("the alternative did not start: {why}");
                        break (first, Decision::Alone(reason));
                    }
                }
            }
            next = first.stream.next() => match next {
                None => break (first, Decision::Finished),
                Some(Ok(batch)) => {
                    if batch.num_rows() > 0 {
                        match first.hold(batch, limit) {
                            Held::Room => {}
                            Held::Full => break (first, Decision::Full),
                            Held::NoMemory => break (first, Decision::NoMemory),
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
                                Held::NoMemory => Some(Decision::NoMemory),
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
    // primary was dropped above, an alternative that ran, was being
    // admitted or had not started is dropped here.
    drop(second);
    drop(starting);
    drop(pending);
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
    use std::sync::Weak;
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
    use crate::engine::{EngineConfig, QueryEngine, QueryRequest, WorkEstimate};
    use crate::error::ErrorCode;
    use crate::resources::QueryMemoryPool;
    use crate::service::admission::{AdmissionConfig, QueryClass};
    use crate::service::handle::{QueryMeta, ResultFormat, ResultReader};
    use crate::service::id::QueryId;
    use crate::service::routing::{Candidate, RoutingEstimate};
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
        let (alternative, alternative_plans) =
            contender(&engine, Backend::Single, gated(&once, 1)).await;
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

        // The primary's first batch fills a one-byte buffer while the
        // alternative runs: the alternative is gone, with its slot, before
        // the primary's rows are all published.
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
        let (alternative, alternative_plans) =
            contender(&engine, Backend::Streaming, gated(&never, 1)).await;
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
            while handle.info().race.unwrap().state != RaceState::Racing {
                tokio::task::yield_now().await;
            }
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
        let decided = "single filled the 1-byte race buffer first, so its rows are published";
        assert!(info.events.iter().any(|event| event == decided), "{info:?}");
        assert_eq!(race.queue.running(), ([0, 0], 0));

        // The primary finishes before the delay: the alternative, which never
        // started, is gone too.
        let mut race = race_of(
            &engine,
            Backend::Single,
            Backend::Streaming,
            Duration::from_secs(3600),
            1 << 20,
        )
        .await;
        let once = Arc::new(Semaphore::new(1));
        let never = Arc::new(Semaphore::new(0));
        let (primary, primary_plans) = contender(&engine, Backend::Single, gated(&once, 1)).await;
        let (alternative, alternative_plans) =
            contender(&engine, Backend::Streaming, gated(&never, 1)).await;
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
        assert!(alive(&primary_plans));
        assert!(gone(&alternative_plans));
        let info = race.handle.info().race.unwrap();
        assert_eq!(info.winner, Some(Backend::Single));
        assert_eq!(info.alternative_started_ms, None);
        assert_eq!(race.queue.running(), ([0, 0], 0));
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
        let (alternative, alternative_plans) =
            contender(&engine, Backend::Single, gated(&never, 1)).await;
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
        assert!(gone(&alternative_plans));
        let info = race.handle.info().race.unwrap();
        assert_eq!(info.state, RaceState::Ended);
        assert_eq!(info.winner, None);
        assert!(race.published.try_recv().is_err());
        assert_eq!(race.queue.running(), ([0, 0], 0));
    }

    /// An attempt whose next batch the query's memory cannot hold decides
    /// the race, and its event says that, not that the buffer was full.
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
        let (alternative, alternative_plans) =
            contender(&engine, Backend::Single, gated(&never, 1)).await;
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
        assert!(gone(&alternative_plans));
        drop(reported);
        assert!(gone(&primary_plans));
        let info = race.handle.info().race.unwrap();
        assert_eq!(info.winner, Some(Backend::Streaming));
        assert_eq!(
            info.events.last().unwrap(),
            "the query's memory could hold no more than 0 bytes of streaming's buffered rows, \
             so its rows are published"
        );
        // Both rows are published, the one the memory refused included.
        assert_eq!(race.published.recv().await.unwrap().num_rows(), 1);
        assert_eq!(race.published.recv().await.unwrap().num_rows(), 1);
        assert!(race.published.try_recv().is_err());
        assert_eq!(race.handle.meta.memory.reserved(), 0);
        assert_eq!(race.queue.running(), ([0, 0], 0));
    }
}
