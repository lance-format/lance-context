//! Bounded durable query diagnostics, independent of live handles and results.
//!
//! An opt-in node directory survives owner-process restarts. A dedicated
//! blocking writer atomically replaces versioned snapshots. Query admission
//! reserves record space and a queue slot for the final snapshot; progress
//! writes may coalesce, but an acknowledged terminal write is durable.

mod profile;
mod series;
mod storage;
mod stream_tasks;
mod tasks;
#[cfg(test)]
mod tests;
mod types;

pub(crate) use series::Probe;
pub use series::{
    Edge, EdgeRole, ExchangeSample, Footer, Gap, GapReason, LanceReads, NodeSample, OpSample,
    Sample, SentSample, SeriesBlock, SeriesConfig, SeriesExport, SeriesNode, SeriesPlan,
    SeriesStatus, Unobserved, UnobservedReason, MIN_SAMPLE_BYTES, SERIES_VERSION,
};
pub use stream_tasks::{StreamTaskMissing, StreamTaskSeries};
pub(crate) use tasks::TaskSampler;
pub use tasks::{
    TaskMissing, TaskSampling, TaskSeries, TaskStatus, MAX_REPORTED_SAMPLE_BYTES,
    MAX_TASK_SAMPLE_BYTES, MIN_TASK_SAMPLE_BYTES,
};
pub use types::{
    EventKind, HistoryConfig, HistoryEvent, HistoryPage, HistoryRecord, HistorySummary, Outcome,
    PlanGraph, PlanNode, StageNode, TaskProfile, FORMAT_VERSION,
};

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use datafusion::physical_plan::ExecutionPlan;
use tokio::sync::{mpsc, oneshot, OwnedSemaphorePermit, Semaphore};

use crate::error::{ErrorCode, QueryError};
use crate::service::QueryInfo;
use types::now_ms;

pub(crate) const IO_TIMEOUT: Duration = Duration::from_secs(5);

type Reply<T> = oneshot::Sender<Result<T, QueryError>>;

enum Command {
    Begin {
        recorder: Arc<Recorder>,
        reply: Reply<Arc<Recorder>>,
    },
    Write {
        record: Box<HistoryRecord>,
        release: bool,
        reply: Option<Reply<()>>,
    },
    Progress {
        pending: Arc<Mutex<PendingProgress>>,
        slot: OwnedSemaphorePermit,
    },
    Read {
        id: String,
        reply: Reply<HistoryRecord>,
    },
    List {
        limit: usize,
        cursor: Option<String>,
        reply: Reply<HistoryPage>,
    },
    Barrier {
        reply: Reply<()>,
    },
    #[cfg(test)]
    Pause {
        ready: oneshot::Sender<()>,
        resume: std::sync::mpsc::Receiver<()>,
    },
}

impl Command {
    fn kind(&self) -> &'static str {
        match self {
            Self::Begin { .. } => "begin",
            Self::Write { release: true, .. } => "finalize",
            Self::Write { .. } => "write",
            Self::Progress { .. } => "progress",
            Self::Read { .. } => "read",
            Self::List { .. } => "list",
            Self::Barrier { .. } => "barrier",
            #[cfg(test)]
            Self::Pause { .. } => "pause",
        }
    }
}

// Operation names and timings contain no query text, identifiers or paths.
// Never hold this lock while doing I/O or waiting for the recorder lock.
struct WriterStatus {
    operation: &'static str,
    started: Instant,
    completed: u64,
    previous_operation: &'static str,
    previous_duration: Duration,
}

/// A node's history writer and reader. Clones share one bounded queue.
#[derive(Clone)]
pub struct History {
    config: Arc<HistoryConfig>,
    tx: mpsc::Sender<Command>,
    progress_slots: Arc<Semaphore>,
    failure: Arc<Mutex<Option<QueryError>>>,
    writer_status: Arc<Mutex<WriterStatus>>,
}

impl std::fmt::Debug for History {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("History")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl History {
    /// Open once at service startup; errors and a competing writer fail
    /// startup. The directory's I/O then stays on the dedicated writer.
    pub fn open(
        config: HistoryConfig,
        node: &str,
        max_open_queries: usize,
    ) -> Result<Self, QueryError> {
        let mut disk = storage::Disk::open(config.clone(), node)?;
        let capacity = max_open_queries
            .checked_add(config.pending_writes)
            .filter(|value| *value > 0 && *value <= 1_000_000)
            .ok_or_else(|| QueryError::invalid_request("history queue capacity is invalid"))?;
        let (tx, mut rx) = mpsc::channel::<Command>(capacity);
        let progress_slots = Arc::new(Semaphore::new(config.pending_writes));
        let failure = Arc::new(Mutex::new(None));
        let writer_failure = Arc::clone(&failure);
        let writer_status = Arc::new(Mutex::new(WriterStatus {
            operation: "idle",
            started: Instant::now(),
            completed: 0,
            previous_operation: "none",
            previous_duration: Duration::ZERO,
        }));
        let status = Arc::clone(&writer_status);
        std::thread::Builder::new()
            .name("sql-history".into())
            .spawn(move || {
                let note = |error: &QueryError| {
                    if error.code == ErrorCode::HistoryUnavailable {
                        *writer_failure.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(error.clone());
                        tracing::error!(code = error.code.as_str(), error = %error.message,
                        "SQL history write failed");
                    }
                };
                while let Some(command) = rx.blocking_recv() {
                    {
                        let mut status = status.lock().unwrap_or_else(|e| e.into_inner());
                        status.operation = command.kind();
                        status.started = Instant::now();
                    }
                    match command {
                        Command::Begin { recorder, reply } => {
                            let result = disk.begin(recorder.lock().clone());
                            if let Err(error) = &result {
                                note(error);
                            }
                            let result = result.map(|record| {
                                *recorder.lock() = record;
                                recorder
                            });
                            // The reply itself owns the reservation. Dropping an
                            // unconsumed successful reply also queues its release;
                            // checking only Sender::send's return value is racy.
                            let _ = reply.send(result);
                        }
                        Command::Write {
                            record,
                            release,
                            reply,
                        } => {
                            let result = disk.write(*record, release);
                            if let Err(error) = &result {
                                note(error);
                            }
                            if let Some(reply) = reply {
                                let _ = reply.send(result);
                            }
                        }
                        Command::Progress { pending, slot } => {
                            let record = {
                                let mut pending = pending.lock().unwrap_or_else(|e| e.into_inner());
                                pending.queued = false;
                                pending.record.take()
                            };
                            // Take the newest queued snapshot, then release the
                            // slot lock before any blocking filesystem work.
                            if let Some(record) = record {
                                let result = disk.write(record, false);
                                if let Err(error) = result {
                                    note(&error);
                                }
                            }
                            drop(slot);
                        }
                        Command::Read { id, reply } => {
                            let _ = reply.send(disk.read(&id));
                        }
                        Command::List {
                            limit,
                            cursor,
                            reply,
                        } => {
                            let _ = reply.send(disk.list(limit, cursor));
                        }
                        Command::Barrier { reply } => {
                            let error = writer_failure
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .clone();
                            let _ = reply.send(error.map_or(Ok(()), Err));
                        }
                        #[cfg(test)]
                        Command::Pause { ready, resume } => {
                            let _ = ready.send(());
                            let _ = resume.recv();
                        }
                    }
                    let mut status = status.lock().unwrap_or_else(|e| e.into_inner());
                    status.previous_operation = status.operation;
                    status.previous_duration = status.started.elapsed();
                    status.operation = "idle";
                    status.started = Instant::now();
                    status.completed = status.completed.saturating_add(1);
                }
            })
            .map_err(unavailable)?;
        Ok(Self {
            config: Arc::new(config),
            tx,
            progress_slots,
            failure,
            writer_status,
        })
    }

    /// A sticky diagnostic error prevents new queries from promising history
    /// after a recording failure. Existing queries can still be cancelled.
    pub fn check_health(&self) -> Result<(), QueryError> {
        if self.tx.is_closed() {
            return Err(unavailable("history writer stopped"));
        }
        self.failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .map_or(Ok(()), Err)
    }

    async fn request<T>(
        &self,
        command: Command,
        rx: oneshot::Receiver<Result<T, QueryError>>,
    ) -> Result<T, QueryError> {
        let operation = command.kind();
        let completed_before = self
            .writer_status
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .completed;
        let mut enqueued = false;
        let result = tokio::time::timeout(IO_TIMEOUT, async {
            self.tx
                .send(command)
                .await
                .map_err(|_| unavailable("history writer stopped"))?;
            enqueued = true;
            rx.await.map_err(|_| {
                unavailable("history writer stopped before acknowledging the operation")
            })?
        })
        .await
        .unwrap_or_else(|_| {
            let status = self.writer_status.lock().unwrap_or_else(|e| e.into_inner());
            Err(unavailable(format!(
                "history I/O wait exceeded its five-second bound \
                 (request={operation}, waiting={}, completed={}, writer={}, \
                 writer_ms={}, previous={}, previous_ms={})",
                if enqueued { "acknowledgement" } else { "queue" },
                status.completed.saturating_sub(completed_before),
                status.operation,
                status.started.elapsed().as_millis(),
                status.previous_operation,
                status.previous_duration.as_millis(),
            )))
        });
        if let Err(error) = &result {
            if error.code == ErrorCode::HistoryUnavailable {
                *self.failure.lock().unwrap_or_else(|e| e.into_inner()) = Some(error.clone());
            }
        }
        result
    }

    pub async fn list(
        &self,
        limit: usize,
        cursor: Option<String>,
    ) -> Result<HistoryPage, QueryError> {
        let (reply, rx) = oneshot::channel();
        self.request(
            Command::List {
                limit,
                cursor,
                reply,
            },
            rx,
        )
        .await
    }

    pub async fn read(&self, id: &str) -> Result<HistoryRecord, QueryError> {
        crate::service::QueryId::parse(id)?;
        let (reply, rx) = oneshot::channel();
        self.request(
            Command::Read {
                id: id.into(),
                reply,
            },
            rx,
        )
        .await
    }

    /// Wait for all writes already enqueued, including final drop snapshots.
    pub async fn flush(&self) -> Result<(), QueryError> {
        let (reply, rx) = oneshot::channel();
        self.request(Command::Barrier { reply }, rx).await
    }

    #[cfg(test)]
    pub(crate) async fn pause_for_test(&self) -> std::sync::mpsc::Sender<()> {
        let (ready, waiting) = oneshot::channel();
        let (resume, paused) = std::sync::mpsc::channel();
        assert!(self
            .tx
            .send(Command::Pause {
                ready,
                resume: paused
            })
            .await
            .is_ok());
        waiting.await.unwrap();
        resume
    }

    /// The operator samples this node keeps for queries that ask for them.
    pub fn samples(&self) -> Option<SeriesConfig> {
        self.config.samples
    }

    /// Record a new query. With `samples`, when the query was submitted, its
    /// operators are sampled while it executes (see [`SeriesGuard`]).
    pub(crate) async fn begin(
        &self,
        info: &QueryInfo,
        plan: &Arc<dyn ExecutionPlan>,
        samples: Option<Instant>,
    ) -> Result<Arc<Recorder>, QueryError> {
        self.check_health()?;
        let series_config = match samples {
            Some(submitted) => Some((self.config.samples.ok_or_else(samples_off)?, submitted)),
            None => None,
        };
        let final_slot = self.tx.clone().try_reserve_owned().map_err(|_| {
            QueryError::new(
                ErrorCode::Overloaded,
                "SQL history queue is full; retry later",
            )
        })?;
        let mut routing = serde_json::to_value(&info.execution).map_err(unavailable)?;
        remove_descriptions(&mut routing);
        let mut record = HistoryRecord {
            format_version: FORMAT_VERSION,
            summary: HistorySummary::new(info),
            redacted: !self.config.capture_plan_details,
            routing,
            bindings: serde_json::to_value(&info.bindings).map_err(unavailable)?,
            stats: serde_json::to_value(&info.stats).map_err(unavailable)?,
            initial_plan: profile::graph(plan, &self.config),
            final_plan: None,
            tasks: Vec::new(),
            events: vec![HistoryEvent {
                sequence: 1,
                observed_unix_ms: now_ms(),
                kind: EventKind::Submitted,
                stage: None,
                task: None,
                attempt: None,
                error_code: None,
            }],
            dropped_events: 0,
            dropped_progress_writes: 0,
            truncated: false,
            series: None,
        };
        for stage in &record.initial_plan.stages {
            if record.events.len() >= self.config.max_events {
                record.truncated = true;
                break;
            }
            record.events.push(HistoryEvent {
                sequence: record.events.len() as u64 + 1,
                observed_unix_ms: now_ms(),
                kind: EventKind::StagePlanned,
                stage: stage.stage,
                task: None,
                attempt: None,
                error_code: None,
            });
        }
        record.truncated |= record.initial_plan.truncated;
        record.bounded(self.config.max_record_bytes)?;
        let last_event = Arc::new(AtomicU64::new(
            record.events.last().map_or(0, |event| event.sequence),
        ));
        let series = series_config.map(|(config, submitted)| {
            Arc::new(series::Series::new(
                config,
                self.config.max_plan_nodes,
                submitted,
                Arc::clone(&last_event),
            ))
        });
        let recorder = Arc::new(Recorder {
            history: self.clone(),
            record: Mutex::new(record),
            pending_progress: Arc::new(Mutex::new(PendingProgress::default())),
            final_slot: Mutex::new(Some(final_slot)),
            admitted: AtomicBool::new(false),
            sealed: AtomicBool::new(false),
            series,
            last_event,
        });
        let (reply, rx) = oneshot::channel();
        let recorder = self.request(Command::Begin { recorder, reply }, rx).await?;
        recorder.admitted.store(true, Ordering::Release);
        Ok(recorder)
    }
}

/// One waiting progress snapshot per query, shared with its queue marker.
/// No recorder reference is retained, so queued progress cannot defer Drop.
#[derive(Default)]
struct PendingProgress {
    record: Option<HistoryRecord>,
    queued: bool,
    sealed: bool,
}

/// Owned by one live query. The reserved queue slot makes its last snapshot
/// independent of progress traffic and synchronous cancellation/drop paths.
pub(crate) struct Recorder {
    history: History,
    record: Mutex<HistoryRecord>,
    pending_progress: Arc<Mutex<PendingProgress>>,
    final_slot: Mutex<Option<mpsc::OwnedPermit<Command>>>,
    admitted: AtomicBool,
    sealed: AtomicBool,
    /// The query's operator samples, when it asked for them.
    series: Option<Arc<series::Series>>,
    /// The sequence of the record's last event, which samples refer to.
    last_event: Arc<AtomicU64>,
}

impl std::fmt::Debug for Recorder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HistoryRecorder").finish_non_exhaustive()
    }
}

impl Recorder {
    pub(crate) fn task_limit(&self) -> usize {
        self.history.config.max_task_profiles
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, HistoryRecord> {
        self.record
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }

    fn snapshot(&self) -> Result<HistoryRecord, QueryError> {
        let mut record = self.lock();
        record.bounded(self.history.config.max_record_bytes)?;
        Ok(record.clone())
    }

    fn progress(&self) {
        if self.sealed.load(Ordering::Acquire) {
            return;
        }
        let mut pending = self
            .pending_progress
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if pending.sealed {
            return;
        }
        if pending.queued {
            // Replace an obsolete waiting snapshot without taking another
            // global slot. Drop its backing before constructing the replacement.
            // The marker remains queued even if the new snapshot cannot fit.
            self.note_dropped_progress();
            pending.record = None;
            if let Ok(record) = self.snapshot() {
                pending.record = Some(record);
            }
            return;
        }
        // Unused final-write capacity belongs to future queries. It must not
        // let a burst of progress snapshots exceed the configured buffer.
        let queued = (|| {
            let slot = Arc::clone(&self.history.progress_slots)
                .try_acquire_owned()
                .ok()?;
            let record = self.snapshot().ok()?;
            pending.record = Some(record);
            self.history
                .tx
                .try_send(Command::Progress {
                    pending: Arc::clone(&self.pending_progress),
                    slot,
                })
                .ok()
        })();
        if queued.is_some() {
            pending.queued = true;
        } else {
            pending.record = None;
            self.note_dropped_progress();
        }
    }

    fn note_dropped_progress(&self) {
        let mut record = self.lock();
        record.dropped_progress_writes = record.dropped_progress_writes.saturating_add(1);
        record.summary.revision = record.summary.revision.saturating_add(1);
    }

    pub(crate) fn update(&self, info: impl FnOnce() -> QueryInfo, kind: EventKind) {
        if self.sealed.load(Ordering::Acquire) {
            return;
        }
        {
            // Read the live state while holding the recorder lock, so a
            // delayed running observation cannot overwrite cancellation.
            let mut record = self.lock();
            let info = info();
            record.update(&info);
            self.push_event(
                &mut record,
                kind,
                None,
                None,
                None,
                info.error.as_ref().map(|error| error.code),
            );
        }
        self.progress();
    }

    /// Record the query's routing decision again, which changed after the
    /// query began: a streaming query's topology checked once node
    /// admission admitted it. The next write keeps it.
    pub(crate) fn reroute(&self, info: &QueryInfo) {
        if self.sealed.load(Ordering::Acquire) {
            return;
        }
        let Ok(mut routing) = serde_json::to_value(&info.execution) else {
            return;
        };
        remove_descriptions(&mut routing);
        self.lock().routing = routing;
    }

    fn push_event(
        &self,
        record: &mut HistoryRecord,
        kind: EventKind,
        stage: Option<usize>,
        task: Option<usize>,
        attempt: Option<String>,
        error_code: Option<ErrorCode>,
    ) {
        let sequence = record
            .events
            .last()
            .map_or(1, |event| event.sequence.saturating_add(1));
        if record.events.len() >= self.history.config.max_events {
            record.events.remove(0);
            record.dropped_events = record.dropped_events.saturating_add(1);
            record.truncated = true;
        }
        record.events.push(HistoryEvent {
            sequence,
            observed_unix_ms: now_ms(),
            kind,
            stage,
            task,
            attempt: attempt.map(|text| text.chars().take(128).collect()),
            error_code,
        });
        self.last_event.store(sequence, Ordering::Release);
        record.summary.revision = record.summary.revision.saturating_add(1);
        record.summary.updated_unix_ms = now_ms();
    }

    pub(crate) fn event(
        &self,
        kind: EventKind,
        stage: Option<usize>,
        task: Option<usize>,
        attempt: Option<String>,
        error_code: Option<ErrorCode>,
    ) {
        if self.sealed.load(Ordering::Acquire) {
            return;
        }
        {
            let mut record = self.lock();
            self.push_event(&mut record, kind, stage, task, attempt, error_code);
        }
        self.progress();
    }

    pub(crate) fn profile(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        mut tasks: Vec<TaskProfile>,
        truncated: bool,
    ) {
        if self.sealed.load(Ordering::Acquire) {
            return;
        }
        let mut graph = profile::graph(plan, &self.history.config);
        let mut record = self.lock();
        for original in &record.initial_plan.stages {
            if let Some(current) = graph
                .stages
                .iter_mut()
                .find(|stage| stage.stage == original.stage)
            {
                if current.stage.is_some()
                    && current.inputs.is_empty()
                    && !original.inputs.is_empty()
                {
                    current.inputs.clone_from(&original.inputs);
                    graph.retained_lineage = true;
                }
            } else if graph.stages.len() < self.history.config.max_plan_nodes {
                graph.stages.push(original.clone());
                graph.retained_lineage = true;
            } else {
                graph.truncated = true;
            }
        }
        graph.stages.sort_by_key(|stage| stage.stage);
        record.truncated |= graph.truncated;
        record.truncated |= truncated;
        if tasks.len() > self.history.config.max_task_profiles {
            tasks.truncate(self.history.config.max_task_profiles);
            record.truncated = true;
        }
        if record.final_plan.is_none() || !tasks.is_empty() {
            record.final_plan = Some(graph);
        }
        if !tasks.is_empty() {
            record.tasks = tasks;
        }
        record.summary.revision += 1;
    }

    pub(crate) fn task_profile(&self, profile: TaskProfile, truncated: bool) {
        if self.sealed.load(Ordering::Acquire) {
            return;
        }
        let mut record = self.lock();
        record.truncated |= truncated;
        if record.tasks.len() < self.history.config.max_task_profiles {
            record.tasks.push(profile);
        } else {
            record.truncated = true;
        }
        record.summary.revision += 1;
    }

    /// The query's operator samples so far, when it asked for them, until
    /// it settles: then they are its record's, which may have shed some.
    pub(crate) fn series(&self) -> Option<SeriesBlock> {
        if self.sealed.load(Ordering::Acquire) {
            return None;
        }
        self.series.as_ref().map(|series| series.block())
    }

    /// What the query's staged task attempts and streaming tasks sample,
    /// when it asked for samples and has not settled.
    pub(crate) fn task_sampling(&self) -> Option<TaskSampling> {
        if self.sealed.load(Ordering::Acquire) {
            return None;
        }
        self.series.as_ref().map(|series| series.task_sampling())
    }

    /// Milliseconds since the query was submitted, its samples' clock, when
    /// it asked for samples.
    pub(crate) fn since_submit_ms(&self) -> Option<u64> {
        self.series.as_ref().map(|series| series.since_submit_ms())
    }

    /// Keep a staged task attempt the query dispatched, with its samples
    /// (see [`tasks`]), until the query settles.
    pub(crate) fn task_series(&self, task: TaskSeries) {
        if self.sealed.load(Ordering::Acquire) {
            return;
        }
        if let Some(series) = &self.series {
            series.add_task(task);
        }
    }

    /// Whether the query asked for samples and has not settled: whether
    /// [`Recorder::stream_task_series`] would keep anything.
    pub(crate) fn takes_task_series(&self) -> bool {
        self.series.is_some() && !self.sealed.load(Ordering::Acquire)
    }

    /// Keep a streaming task the query registered, with the samples its
    /// member took (see [`stream_tasks`]), until the query settles.
    pub(crate) fn stream_task_series(&self, task: StreamTaskSeries) {
        if self.sealed.load(Ordering::Acquire) {
            return;
        }
        if let Some(series) = &self.series {
            series.add_stream_task(task);
        }
    }

    pub(crate) async fn flush(&self) -> Result<(), QueryError> {
        if self.sealed.load(Ordering::Acquire) {
            return self.history.flush().await;
        }
        let record = self.snapshot()?;
        let (reply, rx) = oneshot::channel();
        self.history
            .request(
                Command::Write {
                    record: Box::new(record),
                    release: false,
                    reply: Some(reply),
                },
                rx,
            )
            .await
    }

    /// Settled outcomes are immutable. Queue their final snapshot immediately,
    /// so synchronous cancellation remains durable even if maintenance drops
    /// the live handle while its producer is still winding down.
    pub(crate) fn seal(&self) {
        if self.sealed.swap(true, Ordering::AcqRel) {
            return;
        }
        {
            let mut pending = self
                .pending_progress
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            pending.sealed = true;
            // The reserved final snapshot supersedes queued progress. An I/O
            // operation already in flight still completes in queue order.
            pending.record = None;
        }
        if let Some(series) = &self.series {
            // The samples join the final write only, so progress snapshots
            // never carry them. Closed here, a query that settled before
            // its execution ended (cancelled, for example) keeps the samples
            // taken until then. A new revision, so the final write is never
            // taken for one already written.
            let block = series.close();
            let mut record = self.lock();
            record.series = Some(block);
            record.summary.revision = record.summary.revision.saturating_add(1);
            record.summary.updated_unix_ms = now_ms();
        }
        let slot = self
            .final_slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(slot) = slot {
            match self.snapshot() {
                Ok(record) if record.summary.sequence > 0 => {
                    slot.send(Command::Write {
                        record: Box::new(record),
                        release: true,
                        reply: None,
                    });
                }
                Ok(_) => {}
                Err(error) => {
                    *self
                        .history
                        .failure
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = Some(error);
                }
            }
        }
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        if !self.sealed.load(Ordering::Acquire) {
            let mut record = self.lock();
            if !self.admitted.load(Ordering::Acquire) {
                record.summary.outcome = Outcome::Cancelled;
                record.summary.error_code = Some(ErrorCode::Cancelled);
                record.summary.delivery = "discarded".into();
                record.summary.revision = record.summary.revision.saturating_add(1);
            }
            drop(record);
            self.seal();
        }
    }
}

/// Samples a query's operators while it executes (see [`series`]). Dropped
/// when execution ends, it takes the last sample; the samples join the
/// query's history record when the query settles ([`Recorder::seal`]).
pub(crate) struct SeriesGuard {
    _sampler: series::Sampler,
}

impl SeriesGuard {
    /// Sample `plan`, which executes for `reason`, for `recorder`'s query,
    /// if it asked for samples.
    pub(crate) fn start(
        recorder: &Arc<Recorder>,
        plan: &Arc<dyn ExecutionPlan>,
        probe: Probe,
        reason: String,
    ) -> Option<Self> {
        let series = Arc::clone(recorder.series.as_ref()?);
        Some(Self {
            _sampler: series::Sampler::start(series, plan, probe, reason),
        })
    }
}

pub(crate) fn samples_off() -> QueryError {
    QueryError::invalid_request(
        "this node keeps no operator samples; its operator can enable them with \
         SQL_HISTORY_SAMPLE_INTERVAL_MS",
    )
}

fn remove_descriptions(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(fields) => {
            // Reference-budget descriptions are arbitrary user configuration.
            fields.remove("description");
            for value in fields.values_mut() {
                remove_descriptions(value);
            }
        }
        serde_json::Value::Array(items) => {
            for value in items {
                remove_descriptions(value);
            }
        }
        _ => {}
    }
}

pub(super) fn unavailable(error: impl std::fmt::Display) -> QueryError {
    QueryError::new(
        ErrorCode::HistoryUnavailable,
        format!("SQL history unavailable: {error}"),
    )
}
