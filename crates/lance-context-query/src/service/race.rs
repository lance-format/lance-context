//! Controlled racing between two execution modes of one `auto` query.
//!
//! When `auto`'s estimate of a query is uncertain, the mode it chose may be
//! the slower one. With racing on (`SQL_RACE`), such a query starts in the
//! chosen mode, the primary, and if that has not finished after a delay, in
//! the other of `single` and `streaming` too, the alternative, provided the
//! node can admit it at once. Both attempts run the one prepared query: the
//! same table versions, parameters, session and deadline.
//!
//! No row is published while both attempts may still win: each attempt
//! holds its batches in a buffer charged to the query's memory pool. The
//! first attempt to finish wins: its buffer is published and the other
//! attempt is cancelled, which drops its stream (stopping its scans, tasks
//! and exchanges) and returns its admission slot, memory and worker
//! reservations. An attempt whose buffer fills up (`SQL_RACE_BUFFER_BYTES`)
//! wins at that moment, and the rest of its rows are published as they
//! come. So the result is one attempt's rows, never a mix of both. An
//! attempt that fails leaves the other to run alone, and the query fails
//! when the attempt left fails; a primary that fails before the alternative
//! starts fails the query, as without racing.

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
use crate::error::QueryError;
use crate::sql::StatementKind;
use crate::telemetry;

/// Which `auto` queries race.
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
/// plausible range does not span the single threshold.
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
    /// The mode `auto` chose, which starts first.
    pub primary: Backend,
    /// The mode that starts when the primary has not finished after the
    /// delay.
    pub alternative: Backend,
    pub delay_ms: u64,
    pub state: RaceState,
    /// When the alternative started, in milliseconds after the primary.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alternative_started_ms: Option<u64>,
    /// The attempt whose rows the query returns.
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

/// One way to run the query.
pub(super) struct Contender<'a> {
    pub backend: Backend,
    pub planned: &'a PlannedExecution,
    pub demand: Demand,
}

/// A contender admitted to run.
struct Admitted<'a> {
    backend: Backend,
    planned: &'a PlannedExecution,
    grant: Grant,
    pipeline: Option<ActivePipeline>,
}

impl Admitted<'_> {
    fn start(self, handle: &QueryHandle) -> Result<Attempt, QueryError> {
        let stream = self.planned.execute_admitted(self.pipeline)?;
        let pool: Arc<dyn MemoryPool> = handle.meta.memory.clone();
        let reservation =
            MemoryConsumer::new(format!("race buffer ({})", self.backend)).register(&pool);
        Ok(Attempt {
            stream,
            buffered: Vec::new(),
            reservation,
            backend: self.backend,
            _grant: self.grant,
        })
    }
}

/// An attempt that runs. Its stream is dropped first, which stops its
/// work, then its buffer, then its admission slot and memory.
struct Attempt {
    stream: SendableRecordBatchStream,
    buffered: Vec<RecordBatch>,
    reservation: MemoryReservation,
    backend: Backend,
    _grant: Grant,
}

impl Attempt {
    /// Hold a batch until the race is decided. False once the buffer is
    /// full (the batch is held all the same, to be published).
    fn hold(&mut self, batch: RecordBatch, limit: usize) -> bool {
        let size = batch.get_array_memory_size();
        let fits =
            self.reservation.size() + size <= limit && self.reservation.try_grow(size).is_ok();
        self.buffered.push(batch);
        fits
    }
}

/// Why the race was decided for an attempt.
enum Decision {
    Finished,
    Full,
    Alone(String),
}

/// Run `primary`, start `alternative` after the configured delay, and
/// publish the rows of exactly one of them to `sink`. Returns how execution
/// ended and the backend whose plan ran the published rows (the primary's
/// when no attempt won).
pub(super) async fn run(
    handle: &QueryHandle,
    primary: Contender<'_>,
    alternative: Contender<'_>,
    config: &RaceConfig,
    sink: &mut ResultSink,
    queue: Arc<Admission>,
) -> (Result<(), QueryError>, Backend) {
    let mut reported = primary.backend;
    let result = race(
        handle,
        primary,
        alternative,
        config,
        sink,
        &queue,
        &mut reported,
    )
    .await;
    if result.is_err() {
        handle.update_race(|race| {
            if race.state != RaceState::Decided {
                race.state = RaceState::Ended;
            }
        });
    }
    (result, reported)
}

async fn admit<'a>(
    contender: Contender<'a>,
    queue: &Arc<Admission>,
) -> Result<Admitted<'a>, QueryError> {
    let grant = queue
        .admit(contender.demand)
        .await
        .map_err(|_| shutting_down())?;
    let pipeline = contender.planned.admit().await?;
    Ok(Admitted {
        backend: contender.backend,
        planned: contender.planned,
        grant,
        pipeline,
    })
}

/// Admit the alternative only if the node can take it at once, and wait a
/// bounded time for its worker reservations.
async fn admit_now<'a>(
    contender: Contender<'a>,
    queue: Arc<Admission>,
    wait: Duration,
) -> Result<Admitted<'a>, String> {
    let grant = queue
        .try_admit(contender.demand)
        .ok_or_else(|| "the node could not admit it at once".to_string())?;
    let pipeline = tokio::time::timeout(wait, contender.planned.admit())
        .await
        .map_err(|_| {
            format!(
                "its worker reservations took longer than {} ms",
                wait.as_millis()
            )
        })?
        .map_err(|error| format!("its worker reservations failed: {}", error.message))?;
    Ok(Admitted {
        backend: contender.backend,
        planned: contender.planned,
        grant,
        pipeline,
    })
}

async fn race(
    handle: &QueryHandle,
    primary: Contender<'_>,
    alternative: Contender<'_>,
    config: &RaceConfig,
    sink: &mut ResultSink,
    queue: &Arc<Admission>,
    reported: &mut Backend,
) -> Result<(), QueryError> {
    let deadline = tokio::time::Instant::from_std(handle.deadline);
    let admitted = tokio::select! {
        biased;
        _ = handle.cancel.cancelled() => return Err(handle.terminal_error()),
        _ = tokio::time::sleep_until(deadline) => return Err(handle.deadline_error()),
        admitted = admit(primary, queue) => admitted?,
    };
    if !handle.start_running() {
        return Err(handle.terminal_error());
    }
    let _running = telemetry::Running::start();
    let mut first = admitted.start(handle)?;
    let started = Instant::now();
    let delay = tokio::time::sleep(config.delay);
    tokio::pin!(delay);
    // The alternative before its delay, while it is being admitted, and
    // once it runs.
    let mut pending = Some(alternative);
    let mut starting: Option<BoxFuture<'_, Result<Admitted<'_>, String>>> = None;
    let mut second: Option<Attempt> = None;
    let limit = config.buffer_bytes;
    let (mut winner, decision) = loop {
        let racing = second.is_some();
        tokio::select! {
            biased;
            _ = handle.cancel.cancelled() => return Err(handle.terminal_error()),
            _ = tokio::time::sleep_until(deadline) => return Err(handle.deadline_error()),
            () = &mut delay, if pending.is_some() => {
                let contender = pending.take().expect("checked above");
                let wait = config.delay.max(Duration::from_secs(1));
                starting = Some(admit_now(contender, Arc::clone(queue), wait).boxed());
            }
            Some(admitted) = OptionFuture::from(starting.as_mut()) => {
                starting = None;
                let attempt = admitted.and_then(|admitted| {
                    admitted.start(handle).map_err(|error| error.message)
                });
                match attempt {
                    Ok(attempt) => {
                        let backend = attempt.backend;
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
                    if batch.num_rows() > 0 && !first.hold(batch, limit) {
                        break (first, Decision::Full);
                    }
                }
                Some(Err(error)) => {
                    let error = QueryError::from(error);
                    let failed = first.backend;
                    match second.take() {
                        // The other attempt runs on alone.
                        Some(other) => {
                            drop(first);
                            break (other, Decision::Alone(format!("{failed} failed: {}", error.message)));
                        }
                        None => return Err(error),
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
                        if batch.num_rows() > 0 && !other.hold(batch, limit) {
                            let other = second.take().expect("racing");
                            drop(first);
                            break (other, Decision::Full);
                        }
                    }
                    Some(Err(error)) => {
                        let failed = other.backend;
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
    // The loser and an alternative still being admitted are gone before
    // the winner's rows are published.
    drop(second);
    drop(starting);
    let backend = winner.backend;
    *reported = backend;
    let finished = matches!(decision, Decision::Finished);
    handle.update_race(|race| {
        race.state = RaceState::Decided;
        race.winner = Some(backend);
        race.events.push(match decision {
            Decision::Finished => format!("{backend} finished first"),
            Decision::Full => format!(
                "{backend} filled the {limit}-byte race buffer first, so its rows are published"
            ),
            Decision::Alone(reason) => format!("{reason}; {backend} runs alone"),
        });
    });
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
    use super::*;
    use crate::error::ErrorCode;
    use crate::service::routing::{Candidate, RoutingEstimate};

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
}
