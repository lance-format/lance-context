//! Unified task scheduler.
//!
//! Each master polls one durable queue with **bounded concurrency**. The queue
//! lives in etcd, which uses atomic lease-backed claims so multiple stateless
//! masters can drain the same queue. It executes three kinds of task
//! ([`TaskKind`]):
//!
//! - **Compact** — rewrites an experiment's base-table fragments. Two `Rewrite`s
//!   on the *same* dataset conflict in Lance's conflict matrix, so compaction of
//!   one experiment is serialized against itself (and against `IndexId`) via a
//!   per-name task-store lock. Distinct experiments compact concurrently.
//!   `Rewrite` vs the data-plane's `Append` is non-conflicting, so this runs
//!   safely alongside live ingest.
//! - **MergeWal** — folds flushed MemWAL generations back into the base table.
//!   The master cannot do this itself without fencing the live shard writer, so
//!   it fans out to every configured worker endpoint and each worker merges its
//!   own shard (`POST /api/v1/internal/merge-wal/{name}`).
//! - **IndexId** — builds the configured scalar index on `id` locally. Opted-in
//!   targets prepare immutable files without table write ownership, then acquire
//!   the shared writer fence to validate and publish the index metadata.
//!
//! Each task runs in its own `tokio::spawn`, so one task's failure never affects
//! another. A global [`Semaphore`] bounds how many run at once.

use crate::admission_telemetry::{Context as AdmissionContext, Origin};
#[cfg(test)]
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use lance_context_api::{TaskKind, TaskRecord};
use lance_context_core::{CompactionConfig, ListSource, RolloutStore};
use tokio::sync::Semaphore;
use tokio::task::JoinHandle;

use crate::state::MasterState;
use crate::stats_store::StatRow;
use crate::task_store::{TaskClaim, TaskKinds};

/// Maximum tasks a single auto-sweep may enqueue.
///
/// Previously unbounded: a sweep read the whole stats table and enqueued one
/// task per row over the threshold, so at tens of thousands of experiments a
/// single tick could flood the queue. Capping keeps each tick's work bounded;
/// anything still over the threshold is picked up by the next tick.
pub(crate) const MAX_SWEEP_ENQUEUE: usize = 256;

/// How many candidate rows a merge sweep reads per new task it may enqueue.
/// Candidates already in flight are deduped and do not count against the cap.
const SWEEP_CANDIDATE_MULTIPLIER: usize = 8;

/// How long a finished compaction waits for the `stats-writer` lock to refresh
/// its stats row before giving up and leaving it to the next scan round.
const STATS_REFRESH_LOCK_WAIT: Duration = Duration::from_secs(10);

/// Task-target prefix marking a generic store. Store names match
/// `[A-Za-z0-9_][A-Za-z0-9._-]*`, so a `:` can never appear in a bare name
/// and the prefix is unambiguous. Carrying the kind in the target string --
/// rather than adding a field to `TaskRecord` -- keeps the etcd task schema,
/// dedupe keys and per-target locks exactly as they are: a generic store's
/// MergeWal is locked and de-duped under `generic:<name>`, so it can never
/// collide with a rollout experiment of the same name.
const GENERIC_TARGET_PREFIX: &str = "generic:";

/// Which store kind a task target names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StoreKind {
    Rollout,
    Generic,
}

/// Split a task target into its store kind and bare name.
pub(crate) fn parse_target(target: &str) -> (StoreKind, &str) {
    match target.strip_prefix(GENERIC_TARGET_PREFIX) {
        Some(name) => (StoreKind::Generic, name),
        None => (StoreKind::Rollout, target),
    }
}

/// Build the task target for a generic store.
pub(crate) fn generic_target(name: &str) -> String {
    format!("{GENERIC_TARGET_PREFIX}{name}")
}

fn kind_label(kind: TaskKind) -> &'static str {
    match kind {
        TaskKind::Compact => "compact",
        TaskKind::MergeWal => "merge_wal",
        TaskKind::IndexId => "index_id",
        TaskKind::Repair => "repair",
    }
}

/// Enqueue a task and return its record. For [`TaskKind::Compact`],
/// [`TaskKind::IndexId`], and depless [`TaskKind::MergeWal`] this de-dupes
/// against an existing non-terminal task for the same target: if one is already
/// `Queued` or `Running`, its record is returned unchanged and nothing new is
/// enqueued. A `MergeWal` that is part of a dependency chain (non-empty
/// `depends_on`) is not de-duped.
pub async fn enqueue(
    state: &Arc<MasterState>,
    kind: TaskKind,
    target: &str,
) -> lance::Result<TaskRecord> {
    enqueue_with_deps(state, kind, target, Vec::new()).await
}

/// Like [`enqueue`] but the task waits for `depends_on` (task ids) to reach
/// `Done` before it runs. De-dup is skipped when dependencies are present: a
/// dependent task is part of an ordered chain and must not collapse into an
/// unrelated in-flight task for the same target.
pub async fn enqueue_with_deps(
    state: &Arc<MasterState>,
    kind: TaskKind,
    target: &str,
    depends_on: Vec<String>,
) -> lance::Result<TaskRecord> {
    let record = state.task_store.enqueue(kind, target, depends_on).await?;
    Ok(record)
}

/// Time spent getting a task to the point where its work can start.
#[derive(Debug, Clone, Copy, Default)]
struct TaskClaimTiming {
    /// The etcd claim transaction (queued→running, lease, target lock).
    claim: std::time::Duration,
    /// Waiting for a concurrency permit once the task was already claimed.
    permit_wait: std::time::Duration,
}

/// Execute one claimed task and atomically publish its terminal state.
///
/// `timing` carries how long the dispatch loop spent claiming this task and
/// waiting for a concurrency permit, so every phase of the task's life lands on
/// one metric rather than only the work window.
async fn run_task(state: &Arc<MasterState>, mut claim: TaskClaim, timing: TaskClaimTiming) {
    let task = claim.task.clone();
    let kind = kind_label(task.kind);

    metrics::histogram!("master_task_phase_duration_seconds", "kind" => kind, "phase" => "claim")
        .record(timing.claim.as_secs_f64());
    // Time from enqueue to claim. Sustained growth with idle pools means
    // admission is blocking (ownership, fairness), growth with full pools
    // means capacity; either way it is the single backlog signal.
    if let Some(started_at) = task.started_at {
        let waited = (started_at - task.enqueued_at).max(0) as f64 / 1000.0;
        metrics::histogram!("master_task_schedule_to_bind_seconds", "kind" => kind).record(waited);
    }
    metrics::histogram!(
        "master_task_phase_duration_seconds",
        "kind" => kind,
        "phase" => "permit_wait",
    )
    .record(timing.permit_wait.as_secs_f64());

    let started = std::time::Instant::now();
    let rebuild_request = match state.task_store.begin_index_rebuild(&claim).await {
        Ok(request) => request,
        Err(error) => {
            // Do not terminally fail the only task carrying rebuild intent if
            // its durable request could not be recorded. Dropping the claim
            // leaves it recoverable through the normal lease/orphan protocol.
            tracing::error!(task = %task.id, target = %task.target, %error,
                "could not capture index rebuild request; leaving task recoverable");
            return;
        }
    };
    let mut refresh_compaction_stats = false;
    let mut snapshot_version = None;
    let mut outcome = if claim.preparing_maintenance() && task.kind == TaskKind::IndexId {
        run_prepared_index(state, &mut claim, rebuild_request.is_some()).await
    } else if claim.preparing_maintenance() {
        run_prepared_compaction(state, &mut claim)
            .await
            .map(|(detail, changed)| {
                refresh_compaction_stats = changed;
                detail
            })
    } else {
        match crate::maintenance_execution::reconcile_previous(state, &claim).await {
            Err(error) => Err(error),
            Ok(())
                if state.config.merge_rollout.draining(&task.target)
                    && task.kind != TaskKind::MergeWal =>
            {
                Err("target draining legacy writers for merge protocol transition".into())
            }
            Ok(()) => match task.kind {
                TaskKind::MergeWal => crate::merge_execution::run_merge_wal(state, &claim).await,
                _ => {
                    crate::maintenance_execution::run(state, &claim, async {
                        match task.kind {
                            TaskKind::Compact => {
                                state
                                    .compaction_metrics
                                    .observe(
                                        crate::maintenance_metrics::Phase::Inline,
                                        run_compaction(state, &task),
                                    )
                                    .await
                            }
                            TaskKind::IndexId => {
                                if let Some(tag) = &task.snapshot_tag {
                                    let version = state
                                        .index_metrics
                                        .observe(
                                            crate::maintenance_metrics::Phase::Snapshot,
                                            crate::index_snapshot::prepare(
                                                state,
                                                &task.target,
                                                tag,
                                            ),
                                        )
                                        .await
                                        .map_err(|error| error.to_string())?;
                                    snapshot_version = Some(version);
                                    Ok(format!("retained indexed version {version} as {tag}"))
                                } else {
                                    state
                                        .index_metrics
                                        .observe(
                                            crate::maintenance_metrics::Phase::Inline,
                                            run_index_id(
                                                state,
                                                &task.target,
                                                rebuild_request.is_some(),
                                            ),
                                        )
                                        .await
                                }
                            }
                            TaskKind::Repair => run_repair(state, &claim).await,
                            TaskKind::MergeWal => unreachable!(),
                        }
                    })
                    .await
                }
            },
        }
    };
    if outcome.is_ok() {
        if let Some(revision) = rebuild_request {
            if let Err(error) = state
                .task_store
                .complete_index_rebuild(&claim, revision)
                .await
            {
                outcome = Err(error.to_string());
            }
        }
    }
    let work_elapsed = started.elapsed();
    let result = if outcome.is_ok() { "success" } else { "failed" };

    metrics::histogram!("master_task_phase_duration_seconds", "kind" => kind, "phase" => "work")
        .record(work_elapsed.as_secs_f64());
    // Same scope as the `work` phase above, kept for back-compat with existing
    // dashboards. Success/failure is carried by `master_tasks_total{result}`, a
    // counter — putting `result` on the histogram would double its series count
    // (every bucket, twice) to describe the latency of a rare event.
    metrics::histogram!("master_task_duration_seconds", "kind" => kind)
        .record(work_elapsed.as_secs_f64());
    metrics::counter!("master_tasks_total", "kind" => kind, "result" => result).increment(1);

    if let Err(error) = &outcome {
        tracing::warn!(task = %task.id, target = %task.target, error, "task failed");
        if !matches!(task.kind, TaskKind::Repair | TaskKind::MergeWal)
            && is_missing_fragment_error(error)
        {
            // The manifest names a file storage does not have. No retry and
            // no cooldown changes that; a repair does, so enqueue one now
            // and re-run this task behind it.
            schedule_repair(state, &task).await;
        }
    }
    if outcome.is_ok() {
        claim.task.snapshot_version = snapshot_version;
    }
    let commit_start = std::time::Instant::now();
    let finished = finish_task(state, claim, outcome).await;
    metrics::histogram!("master_task_phase_duration_seconds", "kind" => kind, "phase" => "commit")
        .record(commit_start.elapsed().as_secs_f64());
    if let Err(error) = finished {
        tracing::error!(task = %task.id, error = %error, "failed to persist task completion");
    } else if refresh_compaction_stats {
        // finish releases table ownership durably. Stats bookkeeping must not
        // hold up the next writer, but stays inside the caller's task/compact
        // permits so slow refreshes cannot create unbounded background work.
        let result = state
            .compaction_metrics
            .observe(crate::maintenance_metrics::Phase::StatsRefresh, async {
                let uri = maintenance_uri(state, &task.target).await?;
                update_stats_after_compaction(state, &task.target, &uri).await;
                Ok::<_, String>(())
            })
            .await;
        if let Err(error) = result {
            tracing::warn!(target = %task.target, %error, "post-compaction URI resolution failed");
        }
    }
}

/// Publish completion before admitting any continuation for the same target.
async fn finish_task(
    state: &Arc<MasterState>,
    claim: TaskClaim,
    outcome: Result<String, String>,
) -> lance::Result<()> {
    let target = claim.task.target.clone();
    let continue_resident = claim.task.kind == TaskKind::MergeWal
        && outcome.is_ok()
        && crate::local_merge::selected(&state.config, &target);
    state.task_store.finish(claim, outcome).await?;
    if continue_resident {
        // The previous task and its write authority are durably released first.
        // Retain ordinary queue fairness, dedupe and permits for the successor.
        // Any failure here leaves durable demand for the periodic recovery scan;
        // it must not turn a completed storage operation into a failed task.
        let coordinator = state.task_store.merge_coordinator();
        let result = async {
            if let Some(request) = coordinator.get_merge_request(&target).await? {
                enqueue_merge_request(state, &coordinator, &request).await?;
            }
            Ok::<_, String>(())
        }
        .await;
        if let Err(error) = result {
            tracing::warn!(%target, %error, "resident merge continuation enqueue deferred to recovery");
        }
    }
    Ok(())
}

/// Whether a task error is the deterministic "manifest names a data file
/// that is not there" failure. Every scan of the base table then fails the
/// same way, from the master's compaction and from every worker's merge
/// alike, until the fragment is dropped.
fn is_missing_fragment_error(error: &str) -> bool {
    error.contains("Not found")
        && (error.contains("/data/") || error.contains("/_deletions/"))
        && (error.contains(".lance") || error.contains(".arrow") || error.contains(".bin"))
}

/// Enqueue a `Repair` for the failed task's target, then the original task
/// again depending on it. Both are best-effort: the failure is already
/// recorded, and the next sweep enqueues the original kind anyway.
async fn schedule_repair(state: &Arc<MasterState>, failed: &TaskRecord) {
    let repair = match enqueue(state, TaskKind::Repair, &failed.target).await {
        Ok(repair) => repair,
        Err(error) => {
            tracing::warn!(target = %failed.target, %error, "failed to enqueue repair");
            return;
        }
    };
    tracing::warn!(
        target = %failed.target,
        after = ?failed.kind,
        repair = %repair.id,
        "base table names missing files; repair enqueued"
    );
    if let Err(error) = enqueue_with_deps(state, failed.kind, &failed.target, vec![repair.id]).await
    {
        tracing::warn!(target = %failed.target, %error, "failed to re-enqueue after repair");
    }
}

/// Drop base-table fragments whose files are missing (see
/// `StorageBase::repair_missing_fragments`) and record what was dropped.
async fn run_repair(state: &Arc<MasterState>, claim: &TaskClaim) -> Result<String, String> {
    let task = &claim.task;
    let (kind, name) = parse_target(&task.target);
    if kind != StoreKind::Rollout || state.registered_target(&task.target).is_some() {
        return Err(format!(
            "repair is not implemented for target '{}'",
            task.target
        ));
    }
    let uri = state.rollout_uri(name);
    let mut store = RolloutStore::open_existing_with_options(&uri, state.rollout_store_options())
        .await
        .map_err(|e| e.to_string())?;
    // The explicit target setting controls semantics even if its catch-up
    // marker disappears. Never fall back from validation to fragment deletion.
    if state
        .config
        .maintenance
        .repair_validate_only_targets
        .iter()
        .any(|t| t == &task.target)
    {
        if !state.config.merge_rollout.owned(&task.target)
            || state.config.merge_rollout.draining(&task.target)
        {
            return Err("repair validation requires an owned, non-draining rollout target".into());
        }
        let report = store
            .validate_fragment_references()
            .await
            .map_err(|e| e.to_string())?;
        return Ok(format!(
            "validated {} current file references at version {}; no data changed",
            report.references_checked, report.read_version
        ));
    }
    let report = store
        .repair_missing_fragments()
        .await
        .map_err(|e| e.to_string())?;
    let Some(committed_version) = report.committed_version else {
        return Ok("nothing missing; no repair needed".to_string());
    };
    // A committed repair changed the data that caused these failures. Permit
    // the dependent retry immediately; a new task or a no-op repair must never
    // clear a budget. Other error classes (schema, timeout, ownership) survive.
    let coordinator = state.task_store.merge_coordinator();
    for endpoint in ["master:compact", "master:index_id"] {
        if coordinator
            .failure(&task.target, endpoint)
            .await?
            .is_some_and(|failure| is_missing_fragment_error(&failure.last_error))
        {
            coordinator
                .clear_failure(&state.task_store.merge_claim(claim), &task.target, endpoint)
                .await?;
        }
    }
    let rows: usize = report
        .dropped
        .iter()
        .map(|d| d.physical_rows.unwrap_or(0))
        .sum();
    // The task whose failure scheduled this repair is the one re-enqueued
    // behind it (see `schedule_repair`); a manual repair has none.
    let triggered_by = state
        .task_store
        .list()
        .await
        .ok()
        .and_then(|tasks| {
            tasks
                .into_iter()
                .find(|t| t.depends_on.contains(&task.id))
                .map(|t| t.kind)
        })
        .unwrap_or(TaskKind::Repair);
    let record = lance_context_api::RepairRecord {
        target: task.target.clone(),
        repaired_at_ms: chrono::Utc::now().timestamp_millis(),
        read_version: report.read_version,
        committed_version,
        triggered_by,
        dropped: report
            .dropped
            .iter()
            .map(|d| lance_context_api::RepairedFragment {
                id: d.id,
                physical_rows: d.physical_rows,
                missing_files: d.missing_files.clone(),
            })
            .collect(),
    };
    if let Err(error) = state.task_store.record_repair(&record).await {
        tracing::warn!(target = %task.target, %error, "failed to record repair");
    }
    metrics::counter!("master_repairs_total").increment(1);
    metrics::counter!("master_repair_fragments_dropped_total")
        .increment(report.dropped.len() as u64);
    Ok(format!(
        "dropped {} fragments ({} rows) whose files were missing; version {} -> {}",
        report.dropped.len(),
        rows,
        report.read_version,
        committed_version
    ))
}

/// Preparation must never publish a manifest, even if a future Lance version
/// adds a hidden metadata write. Handles opened here capture this rejection.
#[derive(Debug)]
struct PreparationOnly;
impl lance_context_core::merge_write_scope::CommitAuthorizer for PreparationOnly {
    fn authorize<'a>(
        &'a self,
        _: &'a str,
        _: u64,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = lance::Result<()>> + Send + 'a>> {
        Box::pin(async { Err(lance::Error::io("maintenance preparation cannot commit")) })
    }
}

async fn watch_maintenance_preparation(
    state: &Arc<MasterState>,
    claim: &TaskClaim,
    scope: &lance_context_core::merge_write_scope::MergeWriteScope,
) -> String {
    let observer = match state.task_store.preparation_observer(claim) {
        Ok(observer) => Arc::new(tokio::sync::Mutex::new(observer)),
        Err(error) => return error.to_string(),
    };
    watch_preparation_ownership(
        scope,
        Duration::from_secs(state.config.maintenance.maintenance_idle_timeout_secs),
        || {
            let observer = observer.clone();
            async move { observer.lock().await.observe().await }
        },
    )
    .await
}

/// A read failure is uncertainty, not proof of lease loss. Preparation cannot
/// commit a manifest (PreparationOnly); allow one retry at the existing probe
/// cadence while every eventual promotion still validates the exact token.
pub(crate) async fn watch_preparation_ownership<F, Fut>(
    scope: &lance_context_core::merge_write_scope::MergeWriteScope,
    idle_budget: Duration,
    mut probe: F,
) -> String
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = lance::Result<bool>>,
{
    let mut sequence = scope.completed_steps();
    if sequence > 0 {
        crate::merge_capacity::observed_work();
    }
    let mut changed = std::time::Instant::now();
    let mut read_failed = false;
    let mut samples = tokio::time::interval(Duration::from_secs(2));
    samples.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::time::sleep(Duration::from_secs(2)).await;
        let observation = probe();
        tokio::pin!(observation);
        let ownership = loop {
            // A quiet Watch or slow snapshot must not block local progress
            // observation, and a busy stream must not starve the idle check.
            tokio::select! {
                biased;
                _ = samples.tick() => {
                    let current = scope.completed_steps();
                    if current > sequence {
                        crate::merge_capacity::observed_work();
                        changed = std::time::Instant::now();
                        sequence = current;
                    }
                    if changed.elapsed() >= idle_budget {
                        return "maintenance preparation made no progress".into();
                    }
                }
                result = &mut observation => break result,
            }
        };
        let current = scope.completed_steps();
        if current > sequence {
            crate::merge_capacity::observed_work();
            changed = std::time::Instant::now();
            sequence = current;
        }
        // Neither an ownership response nor a retry resets actual-work idle.
        // Check after the RPC too: its elapsed time is part of the idle budget.
        if changed.elapsed() >= idle_budget {
            return "maintenance preparation made no progress".into();
        }
        match ownership {
            Ok(true) => {
                if read_failed {
                    metrics::counter!("master_preparation_ownership_read_recovered_total")
                        .increment(1);
                }
                read_failed = false;
            }
            Ok(false) => return "maintenance preparation claim lost".into(),
            Err(error) => {
                metrics::counter!("master_preparation_ownership_read_errors_total").increment(1);
                if read_failed {
                    return format!("maintenance preparation ownership read failed twice: {error}");
                }
                read_failed = true;
                tracing::warn!(%error,
                    "maintenance preparation ownership read failed; retrying once without resetting progress");
            }
        }
    }
}

/// How long a prepared compaction/index waited for its write turn, and
/// whether it got one. `expired` means the preparation is discarded and
/// rebuilt: the fairness failure #324 addressed. Both are per kind.
fn record_commit_turn(kind: TaskKind, waited: Duration, result: &'static str) {
    let kind = kind_label(kind);
    metrics::histogram!("master_commit_turn_wait_seconds", "kind" => kind, "result" => result)
        .record(waited.as_secs_f64());
    metrics::counter!("master_commit_turn_requests_total", "kind" => kind, "result" => result)
        .increment(1);
}

/// Retain prepared files while the admitted writer completes real work. An
/// unchanged heartbeat, a new reservation, or a regressed counter cannot keep
/// preparation capacity forever. The first observation only establishes a
/// baseline; it does not prove that old work happened during this wait.
#[derive(Default)]
struct CommitWaitProgress {
    seen: Option<(String, u64)>,
    last_advance: Duration,
}

impl CommitWaitProgress {
    #[cfg(test)]
    fn observe(
        &mut self,
        snapshot: &lance_context_merge::progress::ProgressSnapshot,
        waited: Duration,
    ) {
        self.observe_execution(&snapshot.execution, snapshot.progress.as_ref(), waited);
    }

    fn observe_execution(
        &mut self,
        execution: &lance_context_merge::Execution,
        progress: Option<&lance_context_merge::progress::ExecutionProgress>,
        waited: Duration,
    ) {
        if execution.phase != lance_context_merge::Phase::Running {
            return;
        }
        let Some(progress) = progress else {
            return;
        };
        let id = &execution.id;
        match &mut self.seen {
            Some((previous_id, previous_sequence)) if previous_id == id => {
                if progress.sequence > *previous_sequence {
                    *previous_sequence = progress.sequence;
                    self.last_advance = waited;
                }
            }
            Some(previous) => {
                // A subsequent shard with positive completed work is progress;
                // mere execution-ID churn or queued heartbeats are not.
                *previous = (id.clone(), progress.sequence);
                if progress.sequence > 0 {
                    self.last_advance = waited;
                }
            }
            None => self.seen = Some((id.clone(), progress.sequence)),
        }
    }

    fn idle_for(&self, waited: Duration) -> Duration {
        waited.saturating_sub(self.last_advance)
    }
}

async fn wait_for_maintenance_commit(
    state: &Arc<MasterState>,
    claim: &mut TaskClaim,
) -> Result<(), String> {
    let waiting = std::time::Instant::now();
    let mut progress = CommitWaitProgress::default();
    let wait_budget = match claim.task.kind {
        TaskKind::IndexId => state.config.maintenance.index_commit_wait_secs,
        _ => state.config.maintenance.compaction_commit_wait_secs,
    };
    if !state
        .task_store
        .request_maintenance_commit(claim)
        .await
        .map_err(|e| e.to_string())?
    {
        return Err("maintenance preparation claim lost before requesting commit".into());
    }
    let budget = Duration::from_secs(wait_budget);
    let mut changes = None;
    let mut attempt = true;
    loop {
        if changes.is_none() {
            let opened = tokio::time::timeout(
                Duration::from_secs(2),
                state.task_store.watch_maintenance_commit(claim),
            )
            .await;
            match opened {
                Ok(Ok(watch)) => {
                    changes = Some(watch);
                    attempt = true;
                }
                error => {
                    // Read/watch failures never authorize a write or reset the
                    // useful-progress budget. Reconnect from a fresh revision.
                    metrics::counter!("master_maintenance_commit_watch_reconnects_total")
                        .increment(1);
                    let error = match error {
                        Ok(Err(error)) => error.to_string(),
                        Err(error) => error.to_string(),
                        Ok(Ok(_)) => unreachable!("successful watch handled above"),
                    };
                    tracing::warn!(%error, "maintenance commit watch could not open");
                    let remaining = budget.saturating_sub(progress.idle_for(waiting.elapsed()));
                    if remaining.is_zero() {
                        record_commit_turn(claim.task.kind, waiting.elapsed(), "expired");
                        return Err(
                            "maintenance commit ownership wait budget exhausted; reprepare".into(),
                        );
                    }
                    tokio::time::sleep(remaining.min(Duration::from_secs(1))).await;
                    continue;
                }
            }
        }
        let watch = changes.as_mut().expect("maintenance watch opened");
        if !watch.preparation_owned() {
            return Err("maintenance preparation claim lost before commit".into());
        }
        if let Some(execution) = watch.execution() {
            progress.observe_execution(execution, watch.progress(), waiting.elapsed());
        }
        if attempt {
            // Notifications only wake this existing atomic protocol. Never
            // cancel an in-flight promotion, including at the idle deadline.
            if state
                .task_store
                .promote_maintenance(claim)
                .await
                .map_err(|e| e.to_string())?
            {
                record_commit_turn(claim.task.kind, waiting.elapsed(), "served");
                return Ok(());
            }
            attempt = false;
        }
        let remaining = budget.saturating_sub(progress.idle_for(waiting.elapsed()));
        if remaining.is_zero() {
            record_commit_turn(claim.task.kind, waiting.elapsed(), "expired");
            return Err("maintenance commit ownership wait budget exhausted; reprepare".into());
        }
        // Unchanged state issues no RPC. Progress events update the idle budget
        // locally; only ownership changes retry the fenced promotion.
        match tokio::time::timeout(remaining, watch.changed()).await {
            Ok(Ok(crate::task_store::MaintenanceChange::Ownership)) => attempt = true,
            Ok(Ok(crate::task_store::MaintenanceChange::Progress)) => {}
            Ok(Ok(crate::task_store::MaintenanceChange::Resnapshot)) => changes = None,
            Ok(Err(error)) => {
                metrics::counter!("master_maintenance_commit_watch_reconnects_total").increment(1);
                tracing::warn!(%error, "maintenance commit watch ended; retaining progress budget");
                changes = None;
                let remaining = budget.saturating_sub(progress.idle_for(waiting.elapsed()));
                tokio::time::sleep(remaining.min(Duration::from_secs(1))).await;
            }
            Err(_) => {}
        }
    }
}

async fn run_prepared_compaction(
    state: &Arc<MasterState>,
    claim: &mut TaskClaim,
) -> Result<(String, bool), String> {
    use crate::maintenance_metrics::Phase;
    crate::merge_capacity::phase("preparing_compaction");
    let target = claim.task.target.clone();
    let uri = maintenance_uri(state, &target).await?;
    let scope = lance_context_core::merge_write_scope::MergeWriteScope::with_preparation_authorizer(
        Arc::new(PreparationOnly),
    );
    let began = std::time::Instant::now();
    tracing::info!(task = %claim.task.id, target = %claim.task.target, "compaction file preparation started without table ownership");
    let prepared = state
        .compaction_metrics
        .observe(Phase::Prepare, async {
            let work = scope.run(async {
                let store = crate::registered_store::open(state, &uri)
                    .await
                    .map_err(|e| e.to_string())?;
                store
                    .prepare_compaction(state.compaction_config())
                    .await
                    .map_err(|e| e.to_string())
            });
            tokio::select! {
                result = work => result,
                error = watch_maintenance_preparation(state, claim, &scope) => Err(error),
            }
        })
        .await?;
    if prepared.is_empty() {
        // Suppress only the observed snapshot; any concurrent append changes
        // the version and makes this hint inapplicable.
        let options = compact_options_key(&state.compaction_config());
        let _ = tokio::time::timeout(
            Duration::from_secs(3),
            state
                .task_store
                .record_compact_noop(&target, &uri, prepared.read_version(), &options),
        )
        .await;
        record_compaction_result(&claim.task, &Default::default());
        return Ok(("compaction snapshot needs no rewrite".into(), false));
    }
    crate::merge_capacity::phase("waiting_maintenance_commit");
    tracing::info!(task = %claim.task.id, target = %claim.task.target, seconds = began.elapsed().as_secs_f64(), "compaction files ready; waiting for commit ownership");
    state
        .compaction_metrics
        .observe(Phase::CommitWait, wait_for_maintenance_commit(state, claim))
        .await?;
    // No preparation handle is reused: only this scope may authorize metadata
    // commits, including Lance's fragment-ID reservation and index remap.
    let outcome = state
        .compaction_metrics
        .observe(Phase::Commit, async {
            crate::maintenance_execution::reconcile_previous(state, claim).await?;
            crate::maintenance_execution::run(state, claim, async {
                let mut store = crate::registered_store::open(state, &uri)
                    .await
                    .map_err(|e| e.to_string())?;
                let metrics = store
                    .commit_prepared_compaction(prepared)
                    .await
                    .map_err(|e| e.to_string())?;
                finish_compaction(state, &claim.task, metrics).await
            })
            .await
        })
        .await;
    outcome.map(|detail| (detail, true))
}

/// Compact a rollout or registered table through the same maintenance path.
/// The task-store claim owns the per-target write lock for the full execution.
///
/// A compaction that rewrote fragments enqueues an [`TaskKind::IndexId`] that
/// depends on this task. The dependency keeps the two from contending for the
/// per-target lock and lets the index wait its turn behind the queue. Skipped
/// when nothing was rewritten and when `index_after_compaction` is off.
async fn run_compaction(state: &Arc<MasterState>, task: &TaskRecord) -> Result<String, String> {
    let (kind, name) = parse_target(&task.target);
    if kind != StoreKind::Rollout {
        // Base-table compaction of generic stores is not scheduled by the
        // master yet; only WAL merges are. Refuse rather than open the store
        // through the rollout code path with the wrong URI and schema.
        return Err(format!("compaction is not scheduled for {kind:?} stores"));
    }
    let metrics = compact_inner(state, name).await?;
    finish_compaction(state, task, metrics).await
}

async fn finish_compaction(
    state: &Arc<MasterState>,
    task: &TaskRecord,
    metrics: lance::dataset::optimize::CompactionMetrics,
) -> Result<String, String> {
    record_compaction_result(task, &metrics);
    if state.config.index_after_compaction && metrics.fragments_added > 0 {
        // Best-effort: the compaction itself is done; the next compaction of
        // this target re-enqueues the index anyway.
        if let Err(error) = enqueue_with_deps(
            state,
            TaskKind::IndexId,
            &task.target,
            vec![task.id.clone()],
        )
        .await
        {
            tracing::warn!(target = %task.target, %error, "failed to enqueue post-compaction id index");
        }
    }
    Ok(format!(
        "removed {} / added {} fragments",
        metrics.fragments_removed, metrics.fragments_added
    ))
}

/// Count acknowledged rewrites, not merely successfully executed Compact tasks.
fn record_compaction_result(
    task: &TaskRecord,
    result: &lance::dataset::optimize::CompactionMetrics,
) {
    let outcome = if result.fragments_removed == 0 && result.fragments_added == 0 {
        "noop"
    } else {
        "rewritten"
    };
    metrics::counter!("master_compaction_completed_total", "outcome" => outcome).increment(1);
    metrics::counter!("master_compaction_fragments_total", "action" => "removed")
        .increment(result.fragments_removed as u64);
    metrics::counter!("master_compaction_fragments_total", "action" => "added")
        .increment(result.fragments_added as u64);
    tracing::info!(task = %task.id, target = %task.target, outcome,
        fragments_removed = result.fragments_removed, fragments_added = result.fragments_added,
        files_removed = result.files_removed, files_added = result.files_added,
        "compaction result");
}

/// Build the configured scalar index on one experiment's `id` column. Shares the
/// per-name base-table write gate with [`run_compaction`] so an `IndexId` and a
/// `Compact` for the same experiment never commit concurrently (`CreateIndex`
/// vs `Rewrite` can conflict). Distinct experiments index concurrently.
async fn run_index_id(
    state: &Arc<MasterState>,
    target: &str,
    rebuild: bool,
) -> Result<String, String> {
    if state.registered_target(target).is_some() {
        let uri = state
            .target_uri(target)
            .await
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("unknown maintenance target '{target}'"))?;
        let mut store = crate::registered_store::open(state, &uri)
            .await
            .map_err(|e| e.to_string())?;
        if rebuild {
            crate::registered_store::rebuild_indexes(&mut store, state.config.key_index_type).await
        } else {
            crate::registered_store::maintain_indexes(&mut store, state.config.key_index_type).await
        }
        .map_err(|e| e.to_string())?;
        return Ok(format!(
            "built {} index on {}",
            state.config.key_index_type.as_str(),
            store.key_column()
        ));
    }
    let (kind, name) = parse_target(target);
    if kind != StoreKind::Rollout {
        return Err(format!("id indexing is not scheduled for {kind:?} stores"));
    }
    index_id_inner(state, name, rebuild).await
}

async fn index_id_inner(
    state: &Arc<MasterState>,
    name: &str,
    rebuild: bool,
) -> Result<String, String> {
    let uri = maintenance_uri(state, name).await?;
    let mut store = crate::registered_store::open(state, &uri)
        .await
        .map_err(|e| e.to_string())?;
    if rebuild {
        crate::registered_store::rebuild_indexes(&mut store, state.config.key_index_type).await
    } else {
        crate::registered_store::maintain_indexes(&mut store, state.config.key_index_type).await
    }
    .map_err(|e| e.to_string())?;
    Ok(format!(
        "built {} index on {}",
        state.config.key_index_type.as_str(),
        store.key_column()
    ))
}

async fn run_prepared_index(
    state: &Arc<MasterState>,
    claim: &mut TaskClaim,
    rebuild: bool,
) -> Result<String, String> {
    use crate::maintenance_metrics::Phase;
    crate::merge_capacity::phase("preparing_index");
    let uri = maintenance_uri(state, &claim.task.target).await?;
    let scope = lance_context_core::merge_write_scope::MergeWriteScope::with_preparation_authorizer(
        Arc::new(PreparationOnly),
    );
    let began = std::time::Instant::now();
    tracing::info!(task = %claim.task.id, target = %claim.task.target, rebuild,
        "index file preparation started without table ownership");
    let prepared = state
        .index_metrics
        .observe(Phase::Prepare, async {
            let work = scope.run(async {
                let store = crate::registered_store::open(state, &uri)
                    .await
                    .map_err(|e| e.to_string())?;
                if rebuild {
                    crate::registered_store::prepare_index_rebuilds(
                        &store,
                        state.config.key_index_type,
                    )
                    .await
                } else {
                    crate::registered_store::prepare_indexes(&store, state.config.key_index_type)
                        .await
                }
                .map_err(|e| e.to_string())
            });
            tokio::select! {
                result = work => result,
                error = watch_maintenance_preparation(state, claim, &scope) => Err(error),
            }
        })
        .await?;
    tracing::info!(task = %claim.task.id, target = %claim.task.target,
        seconds = began.elapsed().as_secs_f64(), "index files ready; waiting for commit ownership");
    crate::merge_capacity::phase("waiting_maintenance_commit");
    state
        .index_metrics
        .observe(Phase::CommitWait, wait_for_maintenance_commit(state, claim))
        .await?;
    state
        .index_metrics
        .observe(Phase::Commit, async {
            crate::maintenance_execution::reconcile_previous(state, claim).await?;
            crate::maintenance_execution::run(state, claim, async {
                let mut store = crate::registered_store::open(state, &uri)
                    .await
                    .map_err(|e| e.to_string())?;
                crate::registered_store::commit_prepared_indexes(&mut store, prepared)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(format!(
                    "maintained {} key index on {} and existing BTree indexes (prepared outside write lock)",
                    state.config.key_index_type.as_str(),
                    store.key_column(),
                ))
            })
            .await
        })
        .await
}

/// Resolve registration independently of the table's schema or maintenance API.
pub(crate) async fn maintenance_uri(state: &MasterState, target: &str) -> Result<String, String> {
    match state.target_uri(target).await.map_err(|e| e.to_string())? {
        Some(uri) => Ok(uri),
        // Retain the historical URI convention for explicit legacy rollout
        // tasks whose store has not yet been discovered into the registry.
        None if state.registered_target(target).is_none() => Ok(state.rollout_uri(target)),
        None => Err(format!("unknown maintenance target '{target}'")),
    }
}

async fn compact_inner(
    state: &Arc<MasterState>,
    name: &str,
) -> Result<lance::dataset::optimize::CompactionMetrics, String> {
    let config = state.compaction_config();
    let uri = maintenance_uri(state, name).await?;
    // Compaction depends only on the persisted table schema and primary key.
    // Rollout is one registered table schema, not a separate storage capability.
    let mut store = crate::registered_store::open(state, &uri)
        .await
        .map_err(|e| e.to_string())?;
    let options = compact_options_key(&config);
    let before = store.version();
    let metrics = store
        .compact(Some(config))
        .await
        .map_err(|e| e.to_string())?;
    if metrics.fragments_removed == 0 && metrics.fragments_added == 0 && before == store.version() {
        // Optimization only: an etcd failure must not turn a completed compact
        // into a failed task or retain its write lock indefinitely.
        if !matches!(
            tokio::time::timeout(
                Duration::from_secs(3),
                state
                    .task_store
                    .record_compact_noop(name, store.uri(), before, &options)
            )
            .await,
            Ok(Ok(()))
        ) {
            tracing::warn!(
                store = name,
                "could not persist compact no-op; future sweep may retry"
            );
        }
    }
    update_stats_after_compaction(state, name, store.uri()).await;
    Ok(metrics)
}

// Include every effective rewrite option. Scheduling intervals/quiet hours do
// not affect the plan. JSON keeps the encoding stable across master restarts.
pub(crate) fn compact_options_key(config: &CompactionConfig) -> String {
    serde_json::json!({
        "target_rows": config.target_rows_per_fragment,
        "row_group": config.max_rows_per_group,
        "deletions": config.materialize_deletions,
        "deletion_threshold": config.materialize_deletions_threshold,
        "threads": config.num_threads,
        "max_bytes": config.max_bytes_per_file,
        "batch_size": config.batch_size,
        "max_sources": config.max_source_fragments,
        "binary_copy": config.try_binary_copy,
    })
    .to_string()
}

/// Refresh maintenance statistics without applying a business schema to the table.
/// Preserve the existing row-count contract: application-managed tables count
/// base rows; rollout statistics also count rows in published WAL generations.
async fn observe_maintenance(state: &MasterState, name: &str, uri: &str) -> lance::Result<StatRow> {
    if state.registered_target(name).is_some() {
        return crate::registered_store::observe(state, name, uri, None)
            .await
            .map(|(row, _, _)| row);
    }
    let store = crate::registered_store::open(state, uri).await?;
    let store = &store;
    store
        .read_consistent(ListSource::All, |dataset, snapshots| async move {
            let base_rows = dataset.count_rows(None).await? as u64;
            let pending_rows = store.pending_wal_rows(&snapshots).await?;
            Ok(StatRow {
                name: name.to_owned(),
                uri: uri.to_owned(),
                row_count: (base_rows + pending_rows) as i64,
                fragment_count: dataset.count_fragments() as i64,
                last_updated: dataset.manifest.timestamp().timestamp_millis(),
                pending_wal_generations: snapshots
                    .iter()
                    .map(|snapshot| snapshot.sstables.len() as i64)
                    .sum(),
                last_compaction: StatRow::NO_COMPACTION,
                total_compactions: 0,
                scanned_at: Utc::now().timestamp_millis(),
                version: dataset.manifest.version as i64,
            })
        })
        .await
}

/// Refresh the stats row for `name` after a successful compaction: re-observe
/// fragment/row counts and bump `last_compaction`/`total_compactions`.
///
/// Best-effort. The compaction itself is already committed, and the next scan
/// round refreshes the row anyway, so this never waits long for the
/// `stats-writer` lock: a holder mid-maintenance would otherwise pin this
/// task's concurrency slot on every master for as long as it runs.
async fn update_stats_after_compaction(state: &Arc<MasterState>, name: &str, uri: &str) {
    let guard = match tokio::time::timeout(
        STATS_REFRESH_LOCK_WAIT,
        // This refresh is optional: leave a busy writer to the next scan.
        // Do not retain compact capacity or churn leases retrying the lock
        // after the compaction has durably completed.
        state.task_store.try_coordination_lock("stats-writer"),
    )
    .await
    {
        Ok(Ok(Some(guard))) => guard,
        Ok(Ok(None)) => {
            tracing::info!(
                store = %name,
                "stats writer busy; leaving the post-compaction refresh to the next scan"
            );
            return;
        }
        Ok(Err(e)) => {
            tracing::warn!(store = %name, error = %e, "stats writer lock failed");
            return;
        }
        Err(_) => {
            tracing::info!(
                store = %name,
                "stats writer busy; leaving the post-compaction refresh to the next scan"
            );
            return;
        }
    };
    let mut row = match observe_maintenance(state, name, uri).await {
        Ok(row) => row,
        Err(e) => {
            tracing::warn!(store = %name, error = %e, "post-compaction observe failed");
            let _ = state.task_store.release_coordination_lock(guard).await;
            return;
        }
    };
    let mut stats = state.stats.lock().await;
    let prev_total = match stats.get(name).await {
        Ok(Some(row)) => row.total_compactions,
        _ => 0,
    };
    row.last_compaction = Utc::now().timestamp_millis();
    row.total_compactions = prev_total + 1;
    if let Err(e) = stats.upsert(&row).await {
        tracing::warn!(store = %name, error = %e, "post-compaction stats upsert failed");
    }
    drop(stats);
    if let Err(e) = state.task_store.release_coordination_lock(guard).await {
        tracing::warn!(store = %name, error = %e, "stats writer unlock failed");
    }
}

/// Enqueue a `Compact` task for every experiment whose fragment count is at or
/// above the configured threshold, honoring quiet hours. Reads candidates from
/// the stats table.
pub async fn sweep_candidates(state: &Arc<MasterState>) -> lance::Result<usize> {
    sweep_candidates_with_publisher(state, None).await
}

pub(crate) async fn sweep_candidates_with_publisher(
    state: &Arc<MasterState>,
    publisher: Option<&crate::task_store::TaskStore>,
) -> lance::Result<usize> {
    let Some(guard) = state
        .task_store
        .try_coordination_lock("compaction-sweep")
        .await?
    else {
        return Ok(0);
    };
    let result = sweep_candidates_inner(state, publisher).await;
    let release = state.task_store.release_coordination_lock(guard).await;
    match (result, release) {
        (Ok(count), Ok(())) => Ok(count),
        (Err(error), _) => Err(error),
        (Ok(_), Err(error)) => Err(error),
    }
}

async fn sweep_candidates_inner(
    state: &Arc<MasterState>,
    publisher: Option<&crate::task_store::TaskStore>,
) -> lance::Result<usize> {
    let config = state.compaction_config();
    // Quiet-hours gate applies to the whole sweep.
    if in_quiet_hours(&config) {
        return Ok(0);
    }
    // The stats implementation already materializes all above-threshold metadata
    // to rank candidates. Keep the tail so suppressed/active leaders cannot
    // starve useful work below the enqueue cap; never load table payloads here.
    let rows = state
        .stats
        .lock()
        .await
        .list_above_fragment_count(config.min_fragments, usize::MAX)
        .await?;
    let options = compact_options_key(&config);
    let mut queued = 0;
    // Batch only advisory suppression metadata. Active-task reads and enqueue
    // CAS stay per candidate, preserving task accounting and publisher fencing.
    let rows: Vec<_> = rows
        .into_iter()
        .filter(|row| parse_target(&row.name).0 == StoreKind::Rollout)
        .collect();
    'pages: for page in rows.chunks(crate::task_store::COMPACT_PREFLIGHT_BATCH) {
        if queued >= MAX_SWEEP_ENQUEUE {
            break;
        }
        let targets: Vec<_> = page.iter().map(|row| row.name.as_str()).collect();
        let preflight = state.task_store.compact_preflight(&targets).await?;
        for (row, hint) in page.iter().zip(preflight) {
            if queued >= MAX_SWEEP_ENQUEUE {
                break 'pages;
            }
            if hint.cooling_down()? {
                continue;
            }
            if hint.unchanged(&row.uri, row.version, &options)? {
                metrics::counter!("master_compact_noop_suppressed_total").increment(1);
                continue;
            }
            let before = state
                .task_store
                .get_active_id(TaskKind::Compact, &row.name)
                .await?;
            let task = enqueue_sweep_candidate(state, publisher, TaskKind::Compact, row).await?;
            if before.as_deref() != Some(task.id.as_str()) {
                queued += 1;
            }
        }
    }
    Ok(queued)
}

fn in_quiet_hours(config: &CompactionConfig) -> bool {
    if config.quiet_hours.is_empty() {
        return false;
    }
    use chrono::Timelike;
    let hour = Utc::now().hour() as u8;
    config
        .quiet_hours
        .iter()
        .any(|(start, end)| hour >= *start && hour < *end)
}

/// Enqueue a `MergeWal` task for every experiment whose pending MemWAL
/// generation count is at or above the configured threshold, reading candidates
/// from the stats table. Coordinated across master replicas by a dedicated
/// task-store lock so only one replica sweeps at a time. Depless `MergeWal`
/// enqueues de-dupe, so a still-running fan-out is not re-queued.
pub async fn sweep_merge_wal_candidates(state: &Arc<MasterState>) -> lance::Result<usize> {
    sweep_merge_wal_with_publisher(state, None).await
}

pub(crate) async fn sweep_merge_wal_with_publisher(
    state: &Arc<MasterState>,
    publisher: Option<&crate::task_store::TaskStore>,
) -> lance::Result<usize> {
    let Some(guard) = state
        .task_store
        .try_coordination_lock("merge-wal-sweep")
        .await?
    else {
        return Ok(0);
    };
    let result = sweep_merge_wal_inner(state, publisher).await;
    let release = state.task_store.release_coordination_lock(guard).await;
    match (result, release) {
        (Ok(count), Ok(())) => Ok(count),
        (Err(error), _) => Err(error),
        (Ok(_), Err(error)) => Err(error),
    }
}

async fn sweep_merge_wal_inner(
    state: &Arc<MasterState>,
    publisher: Option<&crate::task_store::TaskStore>,
) -> lance::Result<usize> {
    let threshold = state.config.merge_wal_min_generations;
    // The cap bounds *new* tasks per tick, not candidates considered. The
    // first MAX_SWEEP_ENQUEUE rows by pending count are mostly stores that
    // already have a task queued or running (enqueue dedupes them), so a
    // sweep that stopped there spent its whole budget on no-ops while every
    // store ranked below the cap starved: with 286 stores over the read cap,
    // a 500-generation store sat unreadable with no task for hours. Read
    // more rows than the cap and keep going until the cap is spent on tasks
    // that did not exist before.
    let rows = state
        .stats
        .lock()
        .await
        .list_above_pending_wal(threshold, MAX_SWEEP_ENQUEUE * SWEEP_CANDIDATE_MULTIPLIER)
        .await?;
    let mut queued = 0;
    let mut deduped = 0;
    let mut refresh = crate::wal_sweep_refresh::Refresh::new();
    for row in rows {
        if !state.config.admits_automatic_wal(&row.name) {
            continue;
        }
        if queued >= MAX_SWEEP_ENQUEUE {
            break;
        }
        if state
            .task_store
            .is_cooling_down(TaskKind::MergeWal, &row.name)
            .await?
        {
            continue;
        }
        let before = state
            .task_store
            .get_active_id(TaskKind::MergeWal, &row.name)
            .await?;
        if before.is_none() {
            // Persisted counts can outlive a completed merge. Recheck actual
            // shard manifests before recreating work from those counts. Any
            // remaining generation (even below the trigger) keeps a partial
            // pass moving. Recovery and fresh writer/frontier paths bypass this.
            let uri = row.uri.clone();
            if refresh.confirmed_empty(&row.name, &uri).await {
                continue;
            }
        }
        let task = enqueue_sweep_candidate(state, publisher, TaskKind::MergeWal, &row).await?;
        if before.as_deref() == Some(task.id.as_str()) {
            deduped += 1;
        } else {
            queued += 1;
        }
    }
    metrics::gauge!("master_merge_sweep_deduped").set(deduped as f64);
    Ok(queued)
}

pub(crate) async fn enqueue_sweep_candidate(
    state: &Arc<MasterState>,
    publisher: Option<&crate::task_store::TaskStore>,
    kind: TaskKind,
    row: &crate::stats_store::StatRow,
) -> lance::Result<TaskRecord> {
    let context = AdmissionContext::stats(Origin::PeriodicStats, row);
    match publisher {
        Some(publisher) => {
            publisher
                .enqueue_discovered_with_context(kind, &row.name, context)
                .await
        }
        None => {
            state
                .task_store
                .enqueue_with_context(kind, &row.name, vec![], context)
                .await
        }
    }
}

// A draining target still needs metadata recovery while ownership is unresolved.
// Once released, its old failure ledger must not enqueue fresh merge tasks.
#[cfg(test)]
async fn should_probe_failure(
    state: &Arc<MasterState>,
    failure: &lance_context_merge::failure::ShardFailure,
) -> bool {
    if !state.config.merge_rollout.draining(&failure.target)
        && (state.config.merge_rollout.owned(&failure.target)
            || state.config.merge_rollout.fence_legacy)
    {
        return true;
    }
    if state.config.merge_rollout.draining(&failure.target) {
        match state
            .task_store
            .merge_coordinator()
            .get(&failure.target)
            .await
        {
            Ok(execution) => return execution.is_some(),
            Err(error) => {
                tracing::warn!(target = %failure.target, %error, "cannot inspect draining merge ownership")
            }
        }
    }
    false
}

#[cfg(test)]
async fn enqueue_failure_recovery(
    state: &Arc<MasterState>,
    kind: TaskKind,
    observed: &lance_context_merge::failure::FailureObservation,
) -> lance::Result<()> {
    if state
        .task_store
        .enqueue_failure_recovery(kind, observed)
        .await?
        .is_none()
    {
        metrics::counter!("master_failure_recovery_enqueue_superseded_total", "kind" => kind_label(kind)).increment(1);
    }
    Ok(())
}

pub(crate) async fn enqueue_merge_request(
    state: &Arc<MasterState>,
    coordinator: &lance_context_merge::Coordinator,
    request: &lance_context_merge::rollout::MergeRequest,
) -> Result<(), String> {
    // A fresh writer hint may arrive before the fleet scan has observed this
    // table. If ordinary automatic WAL merges are configured, admit it through
    // that same queue without enrolling the table in owned/native execution.
    let ordinary_automatic = state.config.merge_wal_interval_secs > 0
        && !state.config.merge_rollout.draining(&request.target)
        && (state.config.has_workers_for(&request.target)
            || crate::local_merge::selected(&state.config, &request.target));
    if !ordinary_automatic
        && !state.config.merge_rollout.owned(&request.target)
        && !state.config.merge_rollout.fence_legacy
        && coordinator
            .get(&request.target)
            .await?
            .is_none_or(|e| e.maintenance.is_some())
    {
        return Ok(());
    }
    let task = state
        .task_store
        .enqueue_merge_request(request)
        .await
        .map_err(|e| e.to_string())?;
    let outcome = match task {
        Some(task) => {
            if task.state == lance_context_api::TaskState::Queued {
                "queued"
            } else {
                "running"
            }
        }
        None => "superseded",
    };
    metrics::counter!("master_worker_demand_admission_total", "outcome" => outcome).increment(1);
    Ok(())
}

#[cfg(test)]
async fn enqueue_execution_recovery(
    state: &Arc<MasterState>,
    coordinator: &lance_context_merge::Coordinator,
    observed: &lance_context_merge::ExecutionObservation,
) -> Result<(), String> {
    let execution = &observed.execution;
    if execution.maintenance.is_some() {
        return crate::maintenance_execution::enqueue_recovery(state, coordinator, observed).await;
    }
    // Durable worker executions survive flags, endpoint list changes and loss
    // of their coalesced request. Task claims still serialize reconciliation.
    crate::merge_execution::ensure_recovery_due(coordinator, execution).await?;
    enqueue_observed_execution(state, TaskKind::MergeWal, observed)
        .await
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
async fn enqueue_execution_recovery_page(
    state: &Arc<MasterState>,
    coordinator: &lance_context_merge::Coordinator,
    executions: &[lance_context_merge::ExecutionObservation],
) -> Result<(), String> {
    let candidates: Vec<_> = executions
        .iter()
        .filter_map(|observed| {
            let execution = &observed.execution;
            let kind = if execution.maintenance.is_some() {
                crate::maintenance_execution::retry_kind(&execution.endpoint)?
            } else {
                TaskKind::MergeWal
            };
            Some((observed, (kind, execution.target.clone())))
        })
        .collect();
    let targets: Vec<_> = candidates
        .iter()
        .map(|(_, target)| target.clone())
        .collect();
    let needed = state
        .task_store
        .recovery_enqueue_needed(&targets)
        .await
        .map_err(|error| error.to_string())?;
    for ((observed, _), needed) in candidates.into_iter().zip(needed) {
        if needed {
            // Retain all failure budgets, version checks and final enqueue CAS.
            if let Err(error) = enqueue_execution_recovery(state, coordinator, observed).await {
                tracing::warn!(target = %observed.execution.target, %error,
                    "local execution recovery enqueue failed");
            }
        } else {
            metrics::counter!("master_execution_recovery_already_active_total").increment(1);
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) async fn enqueue_observed_execution(
    state: &Arc<MasterState>,
    kind: TaskKind,
    observed: &lance_context_merge::ExecutionObservation,
) -> lance::Result<()> {
    let admitted = state
        .task_store
        .enqueue_execution_recovery(kind, observed)
        .await?;
    if admitted.is_none() {
        metrics::counter!("master_execution_recovery_enqueue_superseded_total", "kind" => kind_label(kind)).increment(1);
    }
    Ok(())
}

/// Stop this page at the first failed enqueue/acknowledgement instead of
/// sending its remaining mutations into the same overloaded backend. Retain
/// the unattempted entries for the next scheduled tick. The failed entry is
/// still durable (unless its acknowledgement actually committed), and the
/// normal paged scan revisits it without starving later targets on the page.
#[cfg(test)]
async fn enqueue_request_page<A, F, Fut>(
    pending: &mut VecDeque<lance_context_merge::rollout::MergeRequest>,
    mut accepting: A,
    mut enqueue: F,
) -> Result<(), (String, String)>
where
    A: FnMut() -> bool,
    F: FnMut(lance_context_merge::rollout::MergeRequest) -> Fut,
    Fut: std::future::Future<Output = Result<(), String>>,
{
    while accepting() {
        let Some(request) = pending.pop_front() else {
            break;
        };
        let target = request.target.clone();
        enqueue(request).await.map_err(|error| (target, error))?;
    }
    Ok(())
}

#[cfg(test)]
async fn enqueue_buffered_merge_request(
    state: &Arc<MasterState>,
    coordinator: &lance_context_merge::Coordinator,
    request: lance_context_merge::rollout::MergeRequest,
    resumed_page: bool,
) -> Result<(), String> {
    // Another replica may have served/acknowledged this hint during the pause.
    // Do not create empty follow-up tasks from stale buffered requests; keep
    // newer flush revisions. Freshly fetched pages need no extra lookup.
    let request = if resumed_page {
        let Some(current) = coordinator.get_merge_request(&request.target).await? else {
            return Ok(());
        };
        current
    } else {
        request
    };
    enqueue_merge_request(state, coordinator, &request).await
}

/// Spawn the scheduler pollers plus the optional periodic auto-sweep.
///
/// Returns the handle of the *general* poller only. When a separate WAL-merge
/// budget is configured there is also a second poller (and the auto-sweep task)
/// whose handles are dropped: like the sweep, they are meant to live as long as
/// the process. Aborting the returned handle therefore stops general dispatch,
/// not every scheduler task -- adequate for tests, which drop the whole
/// `MasterState` immediately after.
/// If no general-pool kinds are enabled, the returned handle is already done;
/// the independent WAL and resident pools still run when enabled.
pub fn spawn_scheduler(state: &Arc<MasterState>) -> JoinHandle<()> {
    crate::maintenance_metrics::spawn(state);
    crate::wal_tail::spawn(state);
    crate::planner::spawn(state);
    crate::executors::spawn(state);
    crate::demand_controller::spawn(state);
    crate::demand_controller::spawn_scoped(state);
    crate::periodic_sweep::spawn(state);

    let concurrency = state.config.task_concurrency.max(1);
    let sem = Arc::new(Semaphore::new(concurrency));
    // WAL merge draws from its own budget so a backlog of slow HTTP fan-outs
    // cannot occupy every general slot and starve compaction. `0` opts back
    // into the shared pool.
    let claim_merges = state.config.maintenance.claim_wal_merges;
    let merge_sem = (claim_merges && state.config.merge_wal_concurrency > 0)
        .then(|| Arc::new(Semaphore::new(state.config.merge_wal_concurrency)));

    // One poller per pool, each claiming only the kinds its pool runs.
    //
    // A single poller drawing from one unfiltered `claim_next` could not keep
    // the pools independent, because claiming is destructive: it deletes the
    // queue key, grants a lease, and takes the per-experiment target lock. The
    // claimed task's kind then decided which pool it drew from, so a claim made
    // on behalf of an idle pool could return a task belonging to a saturated
    // one and park it on `acquire_owned()` -- holding its target lock while
    // idle. With `MergeWal` numerically dominant (the 600s sweep enqueues one
    // per over-threshold experiment), nearly every claim returned a MergeWal,
    // and the loop's own `while` guard stayed true only because the *general*
    // pool had permits. The result was a dispatcher that spun claiming MergeWal
    // tasks it could not run while a lone `Compact` sat queued behind them --
    // starvation that adding replicas or raising `task_concurrency` could not
    // fix, since every added slot was filled the same way.
    //
    // Splitting the pollers makes each one claim only what it can run, so a
    // free compaction slot reaches past any number of queued MergeWal tasks.
    // Each pool scans keys in order within a finite sweep. Blocked candidates
    // are revisited next sweep; new arrivals cannot extend a sweep forever.
    let general_kinds = match (
        state.config.maintenance.claim_maintenance_tasks,
        claim_merges && merge_sem.is_none(),
    ) {
        (true, true) => Some(TaskKinds::ANY),
        (true, false) => Some(TaskKinds::GENERAL),
        // Preserve WAL dispatch when it uses the shared concurrency budget.
        (false, true) => Some(TaskKinds::MERGE_WAL),
        (false, false) => None,
    };
    let general = match general_kinds {
        Some(kinds) => spawn_pool_poller(state.clone(), sem, kinds, true),
        // Do not advertise general capacity or take a claim and reject it
        // afterward. Maintenance stays queued for an enabled peer.
        None => tokio::spawn(async {}),
    };
    if let Some(merge) = merge_sem {
        spawn_pool_poller(state.clone(), merge, TaskKinds::MERGE_WAL, false);
    }
    if claim_merges
        && crate::local_merge::enabled(&state.config)
        && state.config.append.rollout_append_local_task_concurrency > 0
    {
        // Reserve before claiming. A saturated legacy RPC pool cannot consume
        // this capacity; buffers still use the process-wide local Arrow budget.
        spawn_filtered_pool_poller(
            state.clone(),
            Arc::new(Semaphore::new(
                state.config.append.rollout_append_local_task_concurrency,
            )),
            TaskKinds::MERGE_WAL,
            false,
            true,
        );
    }
    general
}

/// Spawn one dispatch loop bound to a single execution pool.
///
/// `kinds` restricts what this loop will claim; `report_depth` designates the
/// one loop that publishes the shared queue-depth gauge, so running several
/// pollers does not multiply that metric.
fn spawn_pool_poller(
    state: Arc<MasterState>,
    pool: Arc<Semaphore>,
    kinds: TaskKinds,
    report_depth: bool,
) -> tokio::task::JoinHandle<()> {
    spawn_filtered_pool_poller(state, pool, kinds, report_depth, false)
}

fn spawn_filtered_pool_poller(
    state: Arc<MasterState>,
    pool: Arc<Semaphore>,
    kinds: TaskKinds,
    _report_depth: bool,
    resident_only: bool,
) -> tokio::task::JoinHandle<()> {
    let pool_label: &'static str = if resident_only {
        "resident_merge"
    } else if kinds == TaskKinds::COMPACT {
        "compact"
    } else if kinds == TaskKinds::MERGE_WAL {
        "merge"
    } else {
        "general"
    };
    // Dispatch owns the waiting/claiming gauges at the actual phase
    // boundaries; reserving capacity is not an in-flight ownership request.
    for phase in ["waiting_for_offer", "claiming"] {
        metrics::gauge!("master_task_pool_in_use", "pool" => pool_label, "state" => phase).set(0.0);
    }
    let running =
        metrics::gauge!("master_task_pool_in_use", "pool" => pool_label, "state" => "running");
    running.set(0.0);
    tokio::spawn(async move {
        let executor = state.admission.status().executor_id;
        let resuming = Arc::new(crate::merge_capacity::Resuming::default());
        let mut receiver = crate::demand_controller::dispatch::Receiver::new(resuming.clone());
        loop {
            if !state.admission.is_accepting() {
                if let Err(error) = receiver.close(&state.task_store).await {
                    tracing::warn!(%error, "dispatch session cleanup failed during drain");
                }
                return;
            }
            while pool.available_permits() > 0 {
                // Reserve both budgets before taking durable table ownership.
                let compact_permit = if kinds.contains(TaskKind::Compact) {
                    state.compaction_permits.clone().try_acquire_owned().ok()
                } else {
                    None
                };
                if kinds == TaskKinds::COMPACT && compact_permit.is_none() {
                    break;
                }
                let Ok(permit) = pool.clone().try_acquire_owned() else {
                    break;
                };
                let Some(operation) = state.admission.try_admit_named(pool_label) else {
                    break;
                };
                // Shared pools advertise one combined policy so an idle
                // compact ticket cannot monopolize capacity needed by other kinds.
                let offered_kinds = if compact_permit.is_some() {
                    kinds
                } else {
                    kinds.without_compact()
                };
                let refresh_compaction =
                    kinds.contains(TaskKind::Compact) && compact_permit.is_none();
                let ticket = crate::demand_controller::dispatch::Ticket::new(
                    &state.config,
                    &executor,
                    pool_label,
                    offered_kinds,
                    resident_only,
                );
                let claim = receiver
                    .claim(&state, &ticket, &operation, refresh_compaction)
                    .await;
                match claim {
                    Ok(Some((claim, claim_elapsed))) => {
                        let compact_permit = if claim.task.kind == TaskKind::Compact {
                            compact_permit
                        } else {
                            drop(compact_permit);
                            None
                        };
                        operation.task(&claim.task.id, &claim.task.target);
                        // Local capacity was reserved before the claim. No
                        // claimed table waits on a compaction semaphore.
                        let timing = TaskClaimTiming {
                            claim: claim_elapsed,
                            permit_wait: Duration::ZERO,
                        };
                        let st = state.clone();
                        let operation = Arc::new(operation);
                        let capacity = crate::merge_capacity::Capacity::new(
                            permit,
                            pool.clone(),
                            state.legacy_response_waiters.clone(),
                            Duration::from_secs(state.config.legacy_merge_foreground_secs),
                            running.clone(),
                            operation.clone(),
                            resuming.clone(),
                        );
                        tokio::spawn(async move {
                            crate::merge_capacity::scope(capacity, run_task(&st, claim, timing))
                                .await;
                            drop(compact_permit);
                            drop(operation);
                        });
                    }
                    Ok(None) => break,
                    Err(error) => {
                        tracing::warn!(error = %error, "controller assignment failed; retrying without a queue scan");
                        tokio::time::sleep(Duration::from_secs(5)).await;
                        break;
                    }
                }
            }
            // Wake promptly when productive work releases local capacity.
            // The timer only checks in-memory admission/handles empty claims;
            // there is no recurring etcd scan or broad queue subscription.
            if pool.available_permits() == 0 {
                tokio::select! {
                    permit = pool.clone().acquire_owned() => { drop(permit); },
                    _ = tokio::time::sleep(Duration::from_secs(1)) => {},
                }
            } else {
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MasterConfig;
    use lance_context_api::TaskState;
    use lance_context_core::generate_id;
    use tempfile::TempDir;

    fn config(dir: &TempDir) -> MasterConfig {
        MasterConfig {
            legacy_retirement_request: None,
            local_merge: Default::default(),
            append: Default::default(),
            managed_store_kind: None,
            catchup: Default::default(),
            wal_tail: Default::default(),
            planner: Default::default(),
            maintenance: Default::default(),
            merge_rollout: lance_context_merge::rollout::MergeRollout {
                fence_legacy: false,
                owned_targets: ["exp", "generic:gs", "broken"]
                    .into_iter()
                    .map(str::to_string)
                    .chain((0..20).map(|i| format!("exp-{i}")))
                    .collect(),
                drain_targets: vec![],
            },
            data_dir: dir.path().to_string_lossy().to_string(),
            host: "127.0.0.1".to_string(),
            port: 0,
            stats_scan_interval_secs: 0,
            backlog_metrics_max_age_secs: 900,
            scan_concurrency: 4,
            rollout_cache_bytes: 2 * 1024 * 1024 * 1024,
            stats_maintenance_every_n_scans: 0,
            stats_history_ttl_secs: 3_600,
            stats_cold_retire_secs: 0,
            compaction_interval_secs: 0,
            // Low threshold so a handful of appends crosses it.
            min_fragments: 2,
            target_rows_per_fragment: 1_048_576,
            compaction_concurrency: 1,
            compaction_threads: 1,
            compaction_batch_size: 8,
            compaction_max_source_fragments: 32,
            index_after_compaction: false,
            index_interval_secs: 0,
            key_index_type: Default::default(),
            index_before_merge: false,
            compaction_max_bytes_per_file: 1024 * 1024 * 1024,
            merge_wal_interval_secs: 0,
            merge_wal_min_generations: 2,
            merge_wal_admission_targets: vec![],
            worker_endpoints: vec![],
            table_flush_timeout_secs: 20,
            worker_discovery: Default::default(),
            task_concurrency: 4,
            merge_wal_concurrency: 4,
            legacy_merge_wait_concurrency: 32,
            legacy_merge_foreground_secs: 30,
            task_cooldown_after_failures: 3,
            task_cooldown_base_secs: 600,
            task_cooldown_max_secs: 21_600,
            etcd: lance_context_core::etcd::EtcdConfig {
                etcd_endpoints: std::env::var("ETCD_TEST_ENDPOINTS")
                    .map(|value| value.split(',').map(str::to_string).collect())
                    .unwrap_or_default(),
                etcd_prefix: format!("/lance-context/test/{}", generate_id()),
                ..Default::default()
            },
            registry: lance_context_core::etcd::RegistryConfig::default(),
            etcd_lease_ttl_secs: 5,
            task_history_limit: 1_000,
            task_history_ttl_secs: 86_400,
            ui_dir: None,
        }
    }

    #[test]
    fn commit_wait_counts_completed_work_not_heartbeats_or_reservation_churn() {
        use lance_context_merge::progress::{ExecutionProgress, ProgressSnapshot};
        use lance_context_merge::{Execution, Phase};
        let mut execution = Execution::new("exp", "worker", "instance", 600);
        execution.phase = Phase::Running;
        let mut snapshot = ProgressSnapshot {
            execution,
            progress: Some(ExecutionProgress { sequence: 7 }),
            work_report: None,
            revision: 1,
        };
        let mut wait = CommitWaitProgress::default();
        wait.observe(&snapshot, Duration::from_secs(10));
        assert_eq!(wait.idle_for(Duration::from_secs(10)).as_secs(), 10);
        snapshot.revision += 1;
        snapshot.work_report = Some(serde_json::json!({"observed_at_ms":999999}));
        wait.observe(&snapshot, Duration::from_secs(11));
        assert_eq!(wait.idle_for(Duration::from_secs(11)).as_secs(), 11);
        snapshot.progress.as_mut().unwrap().sequence = 8;
        wait.observe(&snapshot, Duration::from_secs(12));
        assert_eq!(wait.idle_for(Duration::from_secs(13)).as_secs(), 1);
        // A regression must not lower the baseline and make its replay progress.
        snapshot.progress.as_mut().unwrap().sequence = 2;
        wait.observe(&snapshot, Duration::from_secs(14));
        snapshot.progress.as_mut().unwrap().sequence = 8;
        wait.observe(&snapshot, Duration::from_secs(15));
        assert_eq!(wait.idle_for(Duration::from_secs(15)).as_secs(), 3);
        snapshot.execution.id = "next-shard".into();
        snapshot.progress.as_mut().unwrap().sequence = 0;
        wait.observe(&snapshot, Duration::from_secs(16));
        assert_eq!(wait.idle_for(Duration::from_secs(16)).as_secs(), 4);
        snapshot.execution.phase = Phase::Uncertain;
        snapshot.progress.as_mut().unwrap().sequence = 1;
        wait.observe(&snapshot, Duration::from_secs(17));
        assert_eq!(wait.idle_for(Duration::from_secs(17)).as_secs(), 5);
        snapshot.execution.phase = Phase::Running;
        wait.observe(&snapshot, Duration::from_secs(18));
        assert_eq!(wait.idle_for(Duration::from_secs(19)).as_secs(), 1);
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn commit_wait_keeps_index_and_compact_turn_while_merge_progresses() {
        for kind in [TaskKind::IndexId, TaskKind::Compact] {
            exercise_commit_wait(kind, 16).await;
        }
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn commit_wait_yields_on_unchanged_heartbeats_without_cancelling_merge() {
        exercise_commit_wait(TaskKind::IndexId, 0).await;
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn commit_wait_yields_when_real_progress_stops() {
        exercise_commit_wait(TaskKind::IndexId, 2).await;
    }

    async fn held_commit_turn() -> (
        TempDir,
        Arc<MasterState>,
        TaskClaim,
        TaskClaim,
        lance_context_merge::Execution,
    ) {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.maintenance.index_prepare_targets = vec!["exp".into()];
        cfg.maintenance.index_commit_wait_secs = 10;
        let state = MasterState::new(cfg).await.unwrap();
        enqueue(&state, TaskKind::IndexId, "exp").await.unwrap();
        let prep = state
            .task_store
            .claim_next_of_kinds(TaskKinds::GENERAL)
            .await
            .unwrap()
            .unwrap();
        assert!(prep.preparing_maintenance());
        enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        let merge = state
            .task_store
            .claim_next_of_kinds(TaskKinds::MERGE_WAL)
            .await
            .unwrap()
            .unwrap();
        let coordinator = state.task_store.merge_coordinator();
        let execution = lance_context_merge::Execution::new("exp", "worker", "instance", 600);
        assert!(coordinator
            .reserve(&state.task_store.merge_claim(&merge), &execution)
            .await
            .unwrap());
        let running = coordinator.start(&execution).await.unwrap().unwrap();
        assert!(coordinator.publish_progress(&running, 0).await.unwrap());
        (dir, state, prep, merge, running)
    }

    async fn maintenance_rpc_count(endpoint: &str, methods: &[&str]) -> u64 {
        reqwest::get(format!("{endpoint}/metrics"))
            .await
            .unwrap()
            .text()
            .await
            .unwrap()
            .lines()
            .filter(|line| {
                line.starts_with("grpc_server_started_total{")
                    && methods
                        .iter()
                        .any(|method| line.contains(&format!("grpc_method=\"{method}\"")))
            })
            .map(|line| {
                line.split_whitespace()
                    .last()
                    .unwrap()
                    .parse::<f64>()
                    .unwrap() as u64
            })
            .sum()
    }

    #[tokio::test]
    #[ignore = "requires exclusive etcd for RPC counts"]
    async fn quiet_maintenance_commit_wait_does_not_poll_etcd() {
        assert_eq!(std::env::var("ETCD_TEST_EXCLUSIVE").as_deref(), Ok("1"));
        let (_dir, state, mut prep, merge, running) = held_commit_turn().await;
        let endpoint = std::env::var("ETCD_TEST_ENDPOINTS").unwrap();
        let watching = maintenance_rpc_count(&endpoint, &["Watch"]).await;
        let waiting_state = state.clone();
        let waiter = tokio::spawn(async move {
            let result = wait_for_maintenance_commit(&waiting_state, &mut prep).await;
            (prep, result)
        });
        tokio::time::timeout(Duration::from_secs(5), async {
            while maintenance_rpc_count(&endpoint, &["Watch"]).await == watching {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let before = maintenance_rpc_count(&endpoint, &["Range", "Txn"]).await;
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert!(!waiter.is_finished());
        let quiet = maintenance_rpc_count(&endpoint, &["Range", "Txn"]).await - before;
        // The first fenced promotion may race the first Watch observation.
        assert!(quiet <= 1, "quiet wait issued {quiet} Range/Txn RPCs");
        let coordinator = state.task_store.merge_coordinator();
        let before = maintenance_rpc_count(&endpoint, &["Range", "Txn"]).await;
        for sequence in 1..=4 {
            assert!(coordinator
                .publish_progress(&running, sequence)
                .await
                .unwrap());
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let progressing = maintenance_rpc_count(&endpoint, &["Range", "Txn"]).await - before;
        assert_eq!(
            progressing, 4,
            "only the four progress publications should access etcd"
        );
        assert!(coordinator.finish(&running, Ok(4)).await.unwrap());
        assert!(coordinator
            .release(
                &state.task_store.merge_claim(&merge),
                &running.finished(Ok(4))
            )
            .await
            .unwrap());
        state
            .task_store
            .finish(merge, Ok("writer done".into()))
            .await
            .unwrap();
        let (prep, result) = tokio::time::timeout(Duration::from_secs(3), waiter)
            .await
            .unwrap()
            .unwrap();
        result.unwrap();
        assert!(!prep.preparing_maintenance());
        state
            .task_store
            .finish(prep, Ok("commit granted".into()))
            .await
            .unwrap();
    }

    #[tokio::test]
    #[ignore = "requires etcd"]
    async fn maintenance_watch_observes_release_before_wait_and_rejects_lost_claim() {
        let (_dir, state, mut prep, merge, running) = held_commit_turn().await;
        let snapshot = state
            .task_store
            .capture_maintenance_commit(&prep)
            .await
            .unwrap();
        assert!(state
            .task_store
            .request_maintenance_commit(&prep)
            .await
            .unwrap());
        let coordinator = state.task_store.merge_coordinator();
        assert!(coordinator.finish(&running, Ok(1)).await.unwrap());
        assert!(coordinator
            .release(
                &state.task_store.merge_claim(&merge),
                &running.finished(Ok(1))
            )
            .await
            .unwrap());
        state
            .task_store
            .finish(merge, Ok("writer done".into()))
            .await
            .unwrap();
        // Release occurred after capture, before any Watch was registered.
        let mut watch = snapshot
            .subscribe(state.task_store.etcd_client())
            .await
            .unwrap();
        assert!(watch.preparation_owned());
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if matches!(
                    watch.changed().await.unwrap(),
                    crate::task_store::MaintenanceChange::Resnapshot
                ) {
                    break;
                }
            }
        })
        .await
        .unwrap();
        let mut watch = state
            .task_store
            .watch_maintenance_commit(&prep)
            .await
            .unwrap();
        assert!(watch.execution().is_none());
        let mut client = state.task_store.etcd_client().clone();
        let key = format!(
            "{}/claims/{}",
            state.config.etcd.prefix().trim_end_matches('/'),
            prep.task.id
        );
        let lease = client.get(key, None).await.unwrap().kvs()[0].lease();
        client.lease_revoke(lease).await.unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            while watch.preparation_owned() {
                watch.changed().await.unwrap();
            }
        })
        .await
        .unwrap();
        assert!(!state
            .task_store
            .promote_maintenance(&mut prep)
            .await
            .unwrap());
    }

    #[tokio::test]
    #[ignore = "requires etcd"]
    async fn maintenance_watch_same_execution_value_change_retries_promotion() {
        let (_dir, state, prep, merge, running) = held_commit_turn().await;
        let mut watch = state
            .task_store
            .watch_maintenance_commit(&prep)
            .await
            .unwrap();
        let coordinator = state.task_store.merge_coordinator();
        assert!(coordinator.finish(&running, Ok(1)).await.unwrap());
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if matches!(
                    watch.changed().await.unwrap(),
                    crate::task_store::MaintenanceChange::Ownership
                ) {
                    break;
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(watch.execution().unwrap().id, running.id);
        assert_eq!(
            watch.execution().unwrap().phase,
            lance_context_merge::Phase::Finished
        );
        assert!(coordinator
            .release(
                &state.task_store.merge_claim(&merge),
                &running.finished(Ok(1))
            )
            .await
            .unwrap());
        state
            .task_store
            .finish(merge, Ok("writer done".into()))
            .await
            .unwrap();
        state
            .task_store
            .finish(prep, Err("test preparation discarded".into()))
            .await
            .unwrap();
    }

    #[tokio::test]
    #[ignore = "requires exclusive etcd and compaction opt-in"]
    async fn maintenance_watch_registration_compaction_requires_fresh_snapshot() {
        assert_eq!(std::env::var("ETCD_TEST_EXCLUSIVE").as_deref(), Ok("1"));
        assert_eq!(
            std::env::var("ETCD_TEST_ALLOW_COMPACTION").as_deref(),
            Ok("1")
        );
        let (_dir, state, mut prep, merge, running) = held_commit_turn().await;
        let snapshot = state
            .task_store
            .capture_maintenance_commit(&prep)
            .await
            .unwrap();
        let coordinator = state.task_store.merge_coordinator();
        assert!(coordinator.publish_progress(&running, 1).await.unwrap());
        assert!(coordinator.publish_progress(&running, 2).await.unwrap());
        let mut client = state.task_store.etcd_client().clone();
        let revision = client
            .get(
                lance_context_merge::execution_key(state.config.etcd.prefix(), "exp"),
                None,
            )
            .await
            .unwrap()
            .header()
            .unwrap()
            .revision();
        client.compact(revision, None).await.unwrap();
        let mut obsolete = snapshot.subscribe(&client).await.unwrap();
        let error = tokio::time::timeout(Duration::from_secs(3), obsolete.changed())
            .await
            .unwrap()
            .err()
            .expect("compacted start revision must be rejected");
        assert!(error.to_string().contains("canceled"));
        drop(obsolete);
        let mut fresh = state
            .task_store
            .watch_maintenance_commit(&prep)
            .await
            .unwrap();
        assert!(fresh.preparation_owned());
        assert_eq!(fresh.progress().unwrap().sequence, 2);
        assert!(!state
            .task_store
            .promote_maintenance(&mut prep)
            .await
            .unwrap());
        assert!(coordinator.finish(&running, Ok(2)).await.unwrap());
        assert!(coordinator
            .release(
                &state.task_store.merge_claim(&merge),
                &running.finished(Ok(2))
            )
            .await
            .unwrap());
        state
            .task_store
            .finish(merge, Ok("writer done".into()))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if matches!(
                    fresh.changed().await.unwrap(),
                    crate::task_store::MaintenanceChange::Resnapshot
                ) {
                    break;
                }
            }
        })
        .await
        .unwrap();
        assert!(state
            .task_store
            .promote_maintenance(&mut prep)
            .await
            .unwrap());
        state
            .task_store
            .finish(prep, Ok("commit granted".into()))
            .await
            .unwrap();
    }

    async fn exercise_commit_wait(kind: TaskKind, advancing_steps: u64) {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.maintenance.compaction_prepare_targets = vec!["exp".into()];
        cfg.maintenance.index_prepare_targets = vec!["exp".into()];
        cfg.maintenance.compaction_commit_wait_secs = 2;
        cfg.maintenance.index_commit_wait_secs = 2;
        let state = MasterState::new(cfg).await.unwrap();
        enqueue(&state, kind, "exp").await.unwrap();
        let mut prep = state
            .task_store
            .claim_next_of_kinds(TaskKinds::GENERAL)
            .await
            .unwrap()
            .unwrap();
        assert!(prep.preparing_maintenance());
        enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        let merge = state
            .task_store
            .claim_next_of_kinds(TaskKinds::MERGE_WAL)
            .await
            .unwrap()
            .unwrap();
        let coordinator = state.task_store.merge_coordinator();
        let proof = state.task_store.merge_claim(&merge);
        let execution = lance_context_merge::Execution::new("exp", "worker", "instance", 600);
        assert!(coordinator.reserve(&proof, &execution).await.unwrap());
        let running = coordinator.start(&execution).await.unwrap().unwrap();
        assert!(coordinator.publish_progress(&running, 0).await.unwrap());
        // A busy unrelated table shares this coordinator, but must not reset
        // this table's idle budget. This stays active even when exp stalls.
        enqueue(&state, TaskKind::MergeWal, "other").await.unwrap();
        let other_claim = state
            .task_store
            .claim_next_of_kinds(TaskKinds::MERGE_WAL)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(other_claim.task.target, "other");
        let other_proof = state.task_store.merge_claim(&other_claim);
        let other = lance_context_merge::Execution::new("other", "worker", "instance", 600);
        assert!(coordinator.reserve(&other_proof, &other).await.unwrap());
        let other = coordinator.start(&other).await.unwrap().unwrap();
        let publisher = coordinator.clone();
        let progress_execution = running.clone();
        let finish_state = state.clone();
        let held = tokio::spawn(async move {
            for step in 1..=16 {
                tokio::time::sleep(Duration::from_millis(250)).await;
                let sequence = step.min(advancing_steps);
                assert!(publisher
                    .publish_work_progress(
                        &progress_execution,
                        sequence,
                        serde_json::json!({"observed_at_ms":step,"sequence":sequence})
                    )
                    .await
                    .unwrap());
                assert!(publisher.publish_progress(&other, step).await.unwrap());
            }
            assert!(publisher.finish(&other, Ok(1)).await.unwrap());
            assert!(publisher
                .release(&other_proof, &other.finished(Ok(1)))
                .await
                .unwrap());
            finish_state
                .task_store
                .finish(other_claim, Ok("unrelated writer completed".into()))
                .await
                .unwrap();
            // End only this original executor, through the usual protocol.
            assert!(publisher.finish(&progress_execution, Ok(1)).await.unwrap());
            assert!(publisher
                .release(&proof, &progress_execution.finished(Ok(1)))
                .await
                .unwrap());
            finish_state
                .task_store
                .finish(merge, Ok("writer completed".into()))
                .await
                .unwrap();
        });
        let start = std::time::Instant::now();
        let outcome = tokio::time::timeout(
            Duration::from_secs(10),
            wait_for_maintenance_commit(&state, &mut prep),
        )
        .await
        .unwrap();
        if advancing_steps == 16 {
            outcome.unwrap();
            assert!(start.elapsed() >= Duration::from_secs(4));
            // Publication owns the write turn after the predecessor released it.
            enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
            assert!(state
                .task_store
                .claim_next_of_kinds(TaskKinds::MERGE_WAL)
                .await
                .unwrap()
                .is_none());
            state
                .task_store
                .finish(prep, Ok("prepared output committed".into()))
                .await
                .unwrap();
            let next = state
                .task_store
                .claim_next_of_kinds(TaskKinds::MERGE_WAL)
                .await
                .unwrap()
                .unwrap();
            state
                .task_store
                .finish(next, Ok("following writer continued".into()))
                .await
                .unwrap();
        } else {
            let error = outcome.unwrap_err();
            assert!(error.contains("wait budget exhausted"), "{error}");
            assert!(start.elapsed() < Duration::from_secs(4));
            if advancing_steps > 0 {
                assert!(start.elapsed() >= Duration::from_millis(2500));
            }
            assert_eq!(coordinator.get("exp").await.unwrap(), Some(running));
            state.task_store.finish(prep, Err(error)).await.unwrap();
        }
        held.await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn prepared_compact_yields_capacity_without_cancelling_busy_writer() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.maintenance.compaction_prepare_targets = vec!["exp".into()];
        cfg.maintenance.compaction_commit_wait_secs = 0;
        let state = MasterState::new(cfg).await.unwrap();
        enqueue(&state, TaskKind::Compact, "exp").await.unwrap();
        let mut prep = state
            .task_store
            .claim_next_of_kinds(TaskKinds::COMPACT)
            .await
            .unwrap()
            .unwrap();
        enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        let merge = state
            .task_store
            .claim_next_of_kinds(TaskKinds::MERGE_WAL)
            .await
            .unwrap()
            .unwrap();
        let merge_id = merge.task.id.clone();
        let error = wait_for_maintenance_commit(&state, &mut prep)
            .await
            .unwrap_err();
        assert!(error.contains("wait budget exhausted"));
        state.task_store.finish(prep, Err(error)).await.unwrap();
        assert_eq!(
            state
                .task_store
                .get(&merge_id)
                .await
                .unwrap()
                .unwrap()
                .state,
            TaskState::Running
        );
        // The other writer still owns its exact claim and can finish normally.
        state
            .task_store
            .finish(merge, Ok("writer kept progressing".into()))
            .await
            .unwrap();
        assert_eq!(
            state
                .task_store
                .get(&merge_id)
                .await
                .unwrap()
                .unwrap()
                .state,
            TaskState::Done
        );
        enqueue(&state, TaskKind::Compact, "exp").await.unwrap();
        let mut next = state
            .task_store
            .claim_next_of_kinds(TaskKinds::COMPACT)
            .await
            .unwrap()
            .unwrap();
        wait_for_maintenance_commit(&state, &mut next)
            .await
            .unwrap();
        state
            .task_store
            .finish(next, Ok("retry acquired free writer".into()))
            .await
            .unwrap();
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn compact_capacity_is_reserved_before_claim_without_blocking_other_kinds() {
        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        RolloutStore::open(&state.rollout_uri("exp")).await.unwrap();
        let occupied = state
            .compaction_permits
            .clone()
            .acquire_owned()
            .await
            .unwrap();
        let compact = enqueue(&state, TaskKind::Compact, "exp").await.unwrap();
        enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        enqueue(&state, TaskKind::IndexId, "other").await.unwrap();
        let pool = Arc::new(Semaphore::new(2));
        let controller = crate::demand_controller::spawn(&state);
        let poller = spawn_pool_poller(state.clone(), pool.clone(), TaskKinds::COMPACT, false);
        tokio::time::sleep(Duration::from_millis(650)).await;
        assert_eq!(
            state
                .task_store
                .get(&compact.id)
                .await
                .unwrap()
                .unwrap()
                .state,
            TaskState::Queued
        );
        assert_eq!(pool.available_permits(), 2);
        let merge = state
            .task_store
            .claim_next_of_kinds(TaskKinds::MERGE_WAL)
            .await
            .unwrap()
            .unwrap();
        let index = state
            .task_store
            .claim_next_of_kinds(TaskKinds::GENERAL.without_compact())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(index.task.kind, TaskKind::IndexId);
        state
            .task_store
            .finish(merge, Ok("merge is not pinned by idle compact".into()))
            .await
            .unwrap();
        state
            .task_store
            .finish(index, Ok("index remains dispatchable".into()))
            .await
            .unwrap();
        drop(occupied);
        tokio::time::timeout(Duration::from_secs(15), async {
            loop {
                let task = state.task_store.get(&compact.id).await.unwrap().unwrap();
                if task.state == TaskState::Done {
                    break;
                }
                assert_ne!(task.state, TaskState::Failed, "{:?}", task.error);
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .unwrap();
        poller.abort();
        controller.abort();
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn prepared_compact_runs_through_owned_commit_and_releases_both_claims() {
        prepared_compact_commit_and_release(true).await;
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn prepared_compact_runs_through_legacy_commit_and_releases_both_claims() {
        prepared_compact_commit_and_release(false).await;
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn busy_stats_refresh_does_not_retry_coordination_leases() {
        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        let store = RolloutStore::open(&state.rollout_uri("exp")).await.unwrap();
        let guard = state
            .task_store
            .coordination_lock("stats-writer")
            .await
            .unwrap();
        async fn grants() -> f64 {
            let endpoint = std::env::var("ETCD_TEST_ENDPOINTS").unwrap();
            let body = reqwest::get(format!("{endpoint}/metrics"))
                .await
                .unwrap()
                .text()
                .await
                .unwrap();
            let samples: Vec<f64> = body
                .lines()
                .filter(|line| {
                    line.starts_with("grpc_server_started_total{")
                        && line.contains("grpc_method=\"LeaseGrant\"")
                })
                .map(|line| line.split_whitespace().last().unwrap().parse().unwrap())
                .collect();
            assert!(!samples.is_empty());
            samples.iter().sum()
        }
        // Global RPC counters are meaningful only when a local runner gives
        // this test exclusive use of etcd. Parallel CI still checks latency.
        let before = if std::env::var("ETCD_TEST_EXCLUSIVE").as_deref() == Ok("1") {
            Some(grants().await)
        } else {
            None
        };
        let start = std::time::Instant::now();
        update_stats_after_compaction(&state, "exp", store.uri()).await;
        let elapsed = start.elapsed();
        let count = if let Some(before) = before {
            Some(grants().await - before)
        } else {
            None
        };
        eprintln!(
            "busy post-compact stats refresh: elapsed={elapsed:?}, LeaseGrant RPCs={count:?}"
        );
        state
            .task_store
            .release_coordination_lock(guard)
            .await
            .unwrap();
        assert!(
            elapsed < Duration::from_secs(2),
            "optional refresh waited {elapsed:?}"
        );
        if let Some(count) = count {
            assert_eq!(count, 1.0);
        }
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn prepared_compact_does_not_hold_slot_for_busy_stats_writer() {
        for owned in [true, false] {
            let dir = TempDir::new().unwrap();
            let mut cfg = config(&dir);
            cfg.maintenance.compaction_prepare_targets = vec!["exp".into()];
            cfg.etcd_lease_ttl_secs = 30;
            if !owned {
                cfg.merge_rollout.owned_targets.clear();
            }
            let state = MasterState::new(cfg).await.unwrap();
            let mut store = RolloutStore::open(&state.rollout_uri("exp")).await.unwrap();
            for id in ["a", "b", "c", "d"] {
                store.add(&[rollout_record(id)]).await.unwrap();
                store.cleanup_own_shard().await.unwrap();
            }
            let stats_guard = state
                .task_store
                .coordination_lock("stats-writer")
                .await
                .unwrap();
            let compact = enqueue(&state, TaskKind::Compact, "exp").await.unwrap();
            let claim = state
                .task_store
                .claim_next_of_kinds(TaskKinds::COMPACT)
                .await
                .unwrap()
                .unwrap();
            let permit = state
                .compaction_permits
                .clone()
                .acquire_owned()
                .await
                .unwrap();
            let runner_state = state.clone();
            let runner = tokio::spawn(async move {
                let _permit = permit;
                run_task(&runner_state, claim, TaskClaimTiming::default()).await;
            });
            // Both durable completion and the capacity permit must be released
            // while the competing stats writer continues its long scan.
            let finished = await_terminal(&state, &compact.id).await;
            assert_eq!(finished.state, TaskState::Done, "{:?}", finished.error);
            tokio::time::timeout(Duration::from_secs(2), runner)
                .await
                .expect("optional stats refresh must not retain a compaction slot")
                .unwrap();
            assert_eq!(state.compaction_permits.available_permits(), 1);
            enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
            let merge = state
                .task_store
                .claim_next_of_kinds(TaskKinds::MERGE_WAL)
                .await
                .unwrap()
                .expect("stats contention must not retain table ownership");
            state
                .task_store
                .finish(merge, Ok("next writer admitted during stats wait".into()))
                .await
                .unwrap();
            state
                .task_store
                .release_coordination_lock(stats_guard)
                .await
                .unwrap();
            // A later uncontended refresh still updates the row normally.
            update_stats_after_compaction(&state, "exp", store.uri()).await;
            let stats = state.stats.lock().await.get("exp").await.unwrap().unwrap();
            assert_eq!(stats.total_compactions, 1);
            assert_eq!(stats.row_count, 4);
        }
    }

    async fn prepared_compact_commit_and_release(owned: bool) {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.maintenance.compaction_prepare_targets = vec!["exp".into()];
        if !owned {
            cfg.merge_rollout.owned_targets.clear();
        }
        let state = MasterState::new(cfg).await.unwrap();
        let uri = state.rollout_uri("exp");
        let mut store = RolloutStore::open(&uri).await.unwrap();
        for id in ["a", "b", "c", "d"] {
            store.add(&[rollout_record(id)]).await.unwrap();
            store.cleanup_own_shard().await.unwrap();
        }
        let task = enqueue(&state, TaskKind::Compact, "exp").await.unwrap();
        let claim = state
            .task_store
            .claim_next_of_kinds(TaskKinds::COMPACT)
            .await
            .unwrap()
            .unwrap();
        assert!(claim.preparing_maintenance());
        run_task(
            &state,
            claim,
            TaskClaimTiming {
                claim: Duration::ZERO,
                permit_wait: Duration::ZERO,
            },
        )
        .await;
        let finished = state.task_store.get(&task.id).await.unwrap().unwrap();
        assert_eq!(finished.state, TaskState::Done, "{:?}", finished.error);
        assert!(state
            .task_store
            .merge_coordinator()
            .get("exp")
            .await
            .unwrap()
            .is_none());
        enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        let merge = state
            .task_store
            .claim_next_of_kinds(TaskKinds::MERGE_WAL)
            .await
            .unwrap()
            .unwrap();
        state
            .task_store
            .finish(merge, Ok("resumed".into()))
            .await
            .unwrap();
        let reader = RolloutStore::open_existing_with_options(&uri, Default::default())
            .await
            .unwrap();
        for id in ["a", "b", "c", "d"] {
            assert!(reader.get_by_id(id).await.unwrap().is_some());
        }
    }

    /// The stats scan publishes a scan-sourced demand event for every shard
    /// it observes, including shards whose writer never ran the server
    /// flush path, and a later scan cannot lower a watermark a writer or
    /// executor set at the same epoch.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn scan_publishes_every_shard_and_never_lowers_a_watermark() {
        use lance_context_core::RolloutStoreOptions;
        use lance_context_merge::demand::{DemandEvent, EventSource, TableDemand};
        let dir = TempDir::new().unwrap();
        let cfg = config(&dir);
        let state = MasterState::new(cfg).await.unwrap();
        let uri = state.rollout_uri("exp");
        for shard in ["a", "b"] {
            let writer = RolloutStore::open_with_options(
                &uri,
                RolloutStoreOptions {
                    shard_id: Some(shard.into()),
                    merge_after_generations: Some(0),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
            for i in 0..3 {
                writer
                    .add(&[rollout_record(&format!("{shard}-{i}"))])
                    .await
                    .unwrap();
                writer.flush().await.unwrap();
            }
        }
        state.registry.upsert("exp", &uri).await.unwrap();
        crate::scanner::scan_once(&state).await.unwrap();

        let prefix = state
            .config
            .etcd
            .etcd_prefix
            .trim_end_matches('/')
            .to_string();
        let encoded: String = "exp".bytes().map(|b| format!("{b:02x}")).collect();
        let events_prefix = format!("{prefix}/demand-events/{encoded}/");
        let client = state.task_store.etcd_client().clone();
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let events = loop {
            let kvs = client
                .clone()
                .get(
                    events_prefix.as_str(),
                    Some(etcd_client::GetOptions::new().with_prefix()),
                )
                .await
                .unwrap();
            if kvs.kvs().len() >= 2 {
                break kvs;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "scan demand never landed"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        };
        assert_eq!(events.kvs().len(), 2, "one scan event per shard");
        let mut table = TableDemand::default();
        for kv in events.kvs() {
            let event: DemandEvent = serde_json::from_slice(kv.value()).unwrap();
            assert_eq!(event.source, EventSource::Scan);
            assert!(event.sealed_through >= 3, "{event:?}");
            table.fold(&event, kv.mod_revision(), 0).unwrap();
        }
        assert_eq!(table.pending_generations(), 6);

        // An executor reports merged=2 on shard "a" at the same epoch. A
        // second scan (which knows nothing about merged) must not lower it.
        let coordinator = state.task_store.merge_coordinator();
        let (key, mut a): (String, DemandEvent) = events
            .kvs()
            .iter()
            .map(|kv| {
                (
                    String::from_utf8_lossy(kv.key()).to_string(),
                    serde_json::from_slice::<DemandEvent>(kv.value()).unwrap(),
                )
            })
            .next()
            .unwrap();
        a.merged_through = Some(2);
        a.source = EventSource::Executor;
        assert!(coordinator.publish_demand_event("exp", &a).await.unwrap());
        let before = client.clone().get(key.as_str(), None).await.unwrap().kvs()[0].mod_revision();
        crate::scanner::scan_once(&state).await.unwrap();
        tokio::time::sleep(Duration::from_millis(500)).await;
        let after = client.clone().get(key.as_str(), None).await.unwrap();
        let stored: DemandEvent = serde_json::from_slice(after.kvs()[0].value()).unwrap();
        assert_eq!(
            stored.merged_through,
            Some(2),
            "scan lowered merged: {stored:?}"
        );
        assert_eq!(stored.sealed_through, a.sealed_through);
        assert_eq!(
            after.kvs()[0].mod_revision(),
            before,
            "an unchanged scan must not rewrite the record"
        );
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn maintenance_uses_registry_uri_and_persisted_schema() {
        use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
        use arrow_schema::{DataType, Field, Schema};
        use lance::dataset::{Dataset, WriteParams};
        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        let uri = format!("{}/registered-location.lance", dir.path().display());
        let schema = Arc::new(Schema::new(vec![Field::new(
            "sequence",
            DataType::Int32,
            false,
        )
        .with_metadata(
            [("lance-schema:unenforced-primary-key".into(), "true".into())].into(),
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3, 4]))],
        )
        .unwrap();
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
            &uri,
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        state.registry.upsert("table", &uri).await.unwrap();
        let metrics = compact_inner(&state, "table").await.unwrap();
        assert!(metrics.fragments_removed > 0);
        let detail = index_id_inner(&state, "table", false).await.unwrap();
        assert_eq!(detail, "built btree index on sequence");
        let dataset = Dataset::open(&uri).await.unwrap();
        assert_eq!(Schema::from(dataset.schema()), *schema);
        assert_eq!(
            dataset
                .count_rows(Some("sequence = 3".into()))
                .await
                .unwrap(),
            1
        );
        assert!(!std::path::Path::new(&state.rollout_uri("table")).exists());
        let stats = state
            .stats
            .lock()
            .await
            .get("table")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stats.uri, uri);
        assert_eq!(stats.row_count, 4);
        assert_eq!(stats.total_compactions, 1);
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn rollout_maintenance_preserves_pending_wal_and_legacy_uri() {
        use lance_context_core::KeyIndexType;
        for key_index in [KeyIndexType::Btree, KeyIndexType::Zonemap] {
            let dir = TempDir::new().unwrap();
            let mut cfg = config(&dir);
            cfg.key_index_type = key_index;
            let state = MasterState::new(cfg).await.unwrap();
            let uri = state.rollout_uri("exp");
            let mut writer = RolloutStore::open_with_options(&uri, state.rollout_store_options())
                .await
                .unwrap();
            writer.add(&[rollout_record("base")]).await.unwrap();
            writer.cleanup_own_shard().await.unwrap();
            writer.add(&[rollout_record("pending")]).await.unwrap();
            writer.flush().await.unwrap();
            assert_eq!(writer.pending_wal_generations().await.unwrap(), 1);
            // Explicit legacy tasks still work before discovery registers the URI.
            assert!(state.registry.get("exp").await.unwrap().is_none());
            let metrics = compact_inner(&state, "exp").await.unwrap();
            assert_eq!(metrics.fragments_added, 0);
            assert_eq!(
                index_id_inner(&state, "exp", false).await.unwrap(),
                format!("built {} index on id", key_index.as_str())
            );
            let reader =
                RolloutStore::open_existing_with_options(&uri, state.rollout_store_options())
                    .await
                    .unwrap();
            for id in ["base", "pending"] {
                assert!(reader.get_by_id(id).await.unwrap().is_some());
            }
            let observed = reader.observe().await.unwrap();
            let stats = state.stats.lock().await.get("exp").await.unwrap().unwrap();
            assert_eq!(stats.row_count, 2);
            assert_eq!(stats.pending_wal_generations, 1);
            assert_eq!(stats.fragment_count, 1);
            assert_eq!(stats.row_count, observed.row_count);
            assert_eq!(
                stats.pending_wal_generations,
                observed.pending_wal_generations
            );
        }
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn compact_noop_survives_restart_and_changes_invalidate_it() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.min_fragments = 1;
        let state = MasterState::new(cfg.clone()).await.unwrap();
        let uri = state.rollout_uri("exp");
        let mut store = RolloutStore::open(&uri).await.unwrap();
        store.add(&[rollout_record("a")]).await.unwrap();
        store.cleanup_own_shard().await.unwrap();
        state.registry.upsert("exp", &uri).await.unwrap();
        crate::scanner::scan_once(&state).await.unwrap();
        let metrics = compact_inner(&state, "exp").await.unwrap();
        assert_eq!(metrics.fragments_removed, 0);
        assert_eq!(sweep_candidates(&state).await.unwrap(), 0);
        drop(state);
        let restarted = MasterState::new(cfg.clone()).await.unwrap();
        assert_eq!(sweep_candidates(&restarted).await.unwrap(), 0);
        // Explicit operator requests are still admitted.
        let manual = enqueue(&restarted, TaskKind::Compact, "exp").await.unwrap();
        assert_eq!(manual.state, TaskState::Queued);
        // A version change (including index/deletion commits) invalidates it.
        let key = compact_options_key(&restarted.compaction_config());
        assert!(!restarted
            .task_store
            .compact_is_unchanged("exp", &uri, store.version() as i64 + 1, &key)
            .await
            .unwrap());
        cfg.target_rows_per_fragment += 1;
        let changed = MasterState::new(cfg).await.unwrap();
        assert!(!changed
            .task_store
            .compact_is_unchanged(
                "exp",
                &uri,
                store.version() as i64,
                &compact_options_key(&changed.compaction_config())
            )
            .await
            .unwrap());
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn compact_sweep_reaches_useful_tail_after_suppressed_leaders() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.managed_store_kind = Some("events".into());
        let state = MasterState::new(cfg).await.unwrap();
        let options = compact_options_key(&state.compaction_config());
        let mut rows = Vec::new();
        for i in 0..=MAX_SWEEP_ENQUEUE {
            let (name, uri) = if i % 2 == 0 {
                (
                    format!("events:noop-{i}"),
                    format!("{}/noop-{i}.events.lance", dir.path().display()),
                )
            } else {
                let name = format!("noop-{i}");
                let uri = state.rollout_uri(&name);
                (name, uri)
            };
            state
                .task_store
                .record_compact_noop(&name, &uri, 1, &options)
                .await
                .unwrap();
            rows.push(StatRow {
                name,
                uri,
                version: 1,
                fragment_count: 100,
                row_count: 0,
                last_updated: 0,
                pending_wal_generations: 0,
                last_compaction: 0,
                total_compactions: 1,
                scanned_at: 0,
            });
        }
        let mut useful = rows[0].clone();
        useful.name = "useful".into();
        useful.uri = state.rollout_uri("useful");
        useful.fragment_count = 20;
        rows.push(useful);
        state
            .stats
            .lock()
            .await
            .replace_snapshot(&rows)
            .await
            .unwrap();
        assert_eq!(sweep_candidates(&state).await.unwrap(), 1);
        assert!(state
            .task_store
            .get_active_id(TaskKind::Compact, "useful")
            .await
            .unwrap()
            .is_some());
        assert_eq!(
            sweep_candidates(&state).await.unwrap(),
            0,
            "deduped tasks do not spend the budget"
        );
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn resident_completion_enqueues_durable_demand_without_periodic_scan() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.local_merge.master_local_merge_targets = vec!["exp".into()];
        cfg.catchup.shards = vec!["writer".into()];
        let state = MasterState::new(cfg).await.unwrap();
        let coordinator = state.task_store.merge_coordinator();
        let first = enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        let claim = state.task_store.claim_next().await.unwrap().unwrap();
        coordinator.request_merge("exp").await.unwrap();
        finish_task(
            &state,
            claim,
            Ok("local WAL merge reclaimed 2 generations".into()),
        )
        .await
        .unwrap();
        // No scheduler, scan, or explicit enqueue call runs after completion.
        let next = state
            .task_store
            .get_active_id(TaskKind::MergeWal, "exp")
            .await
            .unwrap()
            .expect("successful native pass must enqueue its durable continuation");
        assert_ne!(first.id, next);
        let successor = state.task_store.claim_next().await.unwrap().unwrap();
        assert_eq!(successor.task.id, next);
        assert!(coordinator.request_page(None).await.unwrap().0.is_empty());
        // An empty pass with no new demand must not create a zero-work chain.
        finish_task(
            &state,
            successor,
            Ok("local WAL merge reclaimed 0 generations".into()),
        )
        .await
        .unwrap();
        assert!(state
            .task_store
            .get_active_id(TaskKind::MergeWal, "exp")
            .await
            .unwrap()
            .is_none());
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn resident_completion_does_not_fast_retry_failures_or_legacy_work() {
        for resident in [false, true] {
            let dir = TempDir::new().unwrap();
            let mut cfg = config(&dir);
            if resident {
                cfg.local_merge.master_local_merge_targets = vec!["exp".into()];
                cfg.catchup.shards = vec!["writer".into()];
            }
            let state = MasterState::new(cfg).await.unwrap();
            let coordinator = state.task_store.merge_coordinator();
            enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
            let claim = state.task_store.claim_next().await.unwrap().unwrap();
            coordinator.request_merge("exp").await.unwrap();
            let outcome = if resident {
                Err("injected merge failure".into())
            } else {
                Ok("legacy RPC succeeded".into())
            };
            finish_task(&state, claim, outcome).await.unwrap();
            assert!(state
                .task_store
                .get_active_id(TaskKind::MergeWal, "exp")
                .await
                .unwrap()
                .is_none());
            assert!(coordinator
                .get_merge_request("exp")
                .await
                .unwrap()
                .is_some());
        }
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn resident_completion_with_lost_claim_preserves_successor_and_demand() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.local_merge.master_local_merge_targets = vec!["exp".into()];
        cfg.catchup.shards = vec!["writer".into()];
        let state = MasterState::new(cfg).await.unwrap();
        let coordinator = state.task_store.merge_coordinator();
        let task = enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        let old = state.task_store.claim_next().await.unwrap().unwrap();
        coordinator.request_merge("exp").await.unwrap();
        let demand = coordinator.get_merge_request("exp").await.unwrap().unwrap();
        // Revoke this test's real etcd lease, then elect a replacement for the
        // same canonical task before letting the stale executor report success.
        let mut client = state.task_store.etcd_client().clone();
        let key = format!("{}/claims/{}", state.config.etcd.prefix(), task.id);
        let response = client.get(key, None).await.unwrap();
        let lease = response.kvs().first().unwrap().lease();
        assert_ne!(lease, 0);
        client.lease_revoke(lease).await.unwrap();
        // Normal admission recovers orphaned tasks before claiming.
        let successor = state.task_store.claim_next().await.unwrap().unwrap();
        assert_eq!(successor.task.id, task.id);
        let error = finish_task(&state, old, Ok("stale success".into()))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("lost its etcd claim"), "{error}");
        assert_eq!(
            state
                .task_store
                .get_active_id(TaskKind::MergeWal, "exp")
                .await
                .unwrap(),
            Some(task.id)
        );
        assert_eq!(
            coordinator
                .get_merge_request("exp")
                .await
                .unwrap()
                .unwrap()
                .revision,
            demand.revision
        );
        state
            .task_store
            .finish(successor, Ok("replacement completed".into()))
            .await
            .unwrap();
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn resident_target_lookup_preserves_newer_demand_after_enqueue() {
        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        let coordinator = state.task_store.merge_coordinator();
        coordinator.request_merge("exp-0").await.unwrap();
        assert!(coordinator
            .get_merge_request("exp")
            .await
            .unwrap()
            .is_none());
        coordinator.request_merge("exp").await.unwrap();
        let before = coordinator.get_merge_request("exp").await.unwrap().unwrap();
        coordinator.request_merge("exp").await.unwrap();
        let after = coordinator.get_merge_request("exp").await.unwrap().unwrap();
        assert!(after.revision > before.revision);
        enqueue_merge_request(&state, &coordinator, &before)
            .await
            .unwrap();
        assert_eq!(
            coordinator
                .get_merge_request("exp")
                .await
                .unwrap()
                .unwrap()
                .revision,
            after.revision
        );
        assert!(coordinator
            .get_merge_request("exp-0")
            .await
            .unwrap()
            .is_some());
        let first = state
            .task_store
            .get_active_id(TaskKind::MergeWal, "exp")
            .await
            .unwrap();
        assert!(first.is_none(), "a stale request must not enqueue work");
        enqueue_merge_request(&state, &coordinator, &after)
            .await
            .unwrap();
        let admitted = state
            .task_store
            .get_active_id(TaskKind::MergeWal, "exp")
            .await
            .unwrap();
        assert!(admitted.is_some(), "the current request must enqueue work");
        assert!(coordinator
            .get_merge_request("exp")
            .await
            .unwrap()
            .is_none());
        enqueue_merge_request(&state, &coordinator, &after)
            .await
            .unwrap();
        assert_eq!(
            state
                .task_store
                .get_active_id(TaskKind::MergeWal, "exp")
                .await
                .unwrap(),
            admitted,
            "a second scanner must not enqueue the acknowledged request"
        );
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn demand_during_running_merge_retains_a_followup_without_stats_sweep() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.merge_rollout.owned_targets = vec!["hot".into()];
        let state = MasterState::new(cfg).await.unwrap();
        let coordinator = state.task_store.merge_coordinator();
        let first = enqueue(&state, TaskKind::MergeWal, "hot").await.unwrap();
        let claim = state.task_store.claim_next().await.unwrap().unwrap();
        assert_eq!(claim.task.id, first.id);
        coordinator.request_merge("hot").await.unwrap();
        let request = coordinator.request_page(None).await.unwrap().0.remove(0);
        enqueue_merge_request(&state, &coordinator, &request)
            .await
            .unwrap();
        assert_eq!(coordinator.request_page(None).await.unwrap().0.len(), 1);
        state
            .task_store
            .finish(claim, Ok("old pass complete".into()))
            .await
            .unwrap();
        enqueue_merge_request(&state, &coordinator, &request)
            .await
            .unwrap();
        let next = state
            .task_store
            .get_active_id(TaskKind::MergeWal, "hot")
            .await
            .unwrap()
            .unwrap();
        assert_ne!(first.id, next);
        assert!(coordinator.request_page(None).await.unwrap().0.is_empty());
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn stale_execution_inventory_does_not_enqueue_finished_work() {
        use lance_context_merge::Execution;
        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        let coordinator = state.task_store.merge_coordinator();
        let mut execution = Execution::new("exp", "http://127.0.0.1:1", "worker", 60);
        execution.background = true;
        assert!(coordinator.reserve_background(&execution).await.unwrap());
        let running = coordinator.start(&execution).await.unwrap().unwrap();
        assert!(coordinator.finish(&running, Ok(0)).await.unwrap());
        let request = coordinator.get_merge_request("exp").await.unwrap().unwrap();
        assert!(coordinator.acknowledge_request(&request).await.unwrap());
        // One scanner retains its page while the worker releases the finished
        // execution. A delayed recovery observation is not fresh WAL demand.
        let observed = coordinator
            .execution_observation_page(None)
            .await
            .unwrap()
            .0
            .remove(0);
        assert!(coordinator
            .release_background(&observed.execution)
            .await
            .unwrap());
        enqueue_execution_recovery(&state, &coordinator, &observed)
            .await
            .unwrap();
        assert!(
            state
                .task_store
                .get_active_id(TaskKind::MergeWal, "exp")
                .await
                .unwrap()
                .is_none(),
            "released execution inventory must not create a fresh zero-work fanout"
        );
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn stale_failure_inventory_does_not_recreate_recovered_work() {
        use lance_context_merge::failure::{FailureClass, ShardFailure};
        let dir = TempDir::new().unwrap();
        let cfg = config(&dir);
        let mut client = etcd_client::Client::connect(&cfg.etcd.etcd_endpoints, None)
            .await
            .unwrap();
        let hex = |s: &str| {
            s.as_bytes()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        let key = format!(
            "{}/merge-failures/{}/{}",
            cfg.etcd.etcd_prefix,
            hex("exp"),
            hex("worker")
        );
        let state = MasterState::new(cfg).await.unwrap();
        let coordinator = state.task_store.merge_coordinator();
        let failure = ShardFailure {
            target: "exp".into(),
            endpoint: "worker".into(),
            consecutive_attempts: 1,
            class: FailureClass::Retryable,
            last_error: "temporary transport failure".into(),
            last_failure_ms: 1,
            next_retry_ms: 0,
            needs_attention: false,
        };
        client
            .put(key.clone(), serde_json::to_vec(&failure).unwrap(), None)
            .await
            .unwrap();
        let observed = coordinator
            .failure_observation_page(None, 256)
            .await
            .unwrap()
            .0
            .remove(0);
        assert!(observed.failure.next_retry_ms <= lance_context_merge::failure::now_ms());
        assert!(should_probe_failure(&state, &observed.failure).await);
        // Successful recovery removes the durable failure after this scanner's
        // page was read. The old page is not fresh demand.
        client.delete(key, None).await.unwrap();
        enqueue_failure_recovery(&state, TaskKind::MergeWal, &observed)
            .await
            .unwrap();
        assert!(
            state
                .task_store
                .get_active_id(TaskKind::MergeWal, "exp")
                .await
                .unwrap()
                .is_none(),
            "cleared failure inventory must not recreate zero-work tasks"
        );
    }

    #[tokio::test]
    #[ignore = "requires exclusive loopback ETCD_TEST_ENDPOINTS and ETCD_TEST_EXCLUSIVE=1"]
    async fn active_execution_inventory_bounds_duplicate_reads() {
        assert_eq!(std::env::var("ETCD_TEST_EXCLUSIVE").as_deref(), Ok("1"));
        let endpoint = std::env::var("ETCD_TEST_ENDPOINTS").unwrap();
        assert!(!endpoint.contains(',') && endpoint.starts_with("http://127.0.0.1:"));
        async fn reads(endpoint: &str) -> u64 {
            reqwest::get(format!("{endpoint}/metrics"))
                .await
                .unwrap()
                .text()
                .await
                .unwrap()
                .lines()
                .filter(|line| {
                    line.starts_with("grpc_server_handled_total{")
                        && line.contains("grpc_code=\"OK\"")
                        && (line.contains("grpc_method=\"Range\"")
                            || line.contains("grpc_method=\"Txn\""))
                })
                .map(|line| {
                    line.split_whitespace()
                        .last()
                        .unwrap()
                        .parse::<f64>()
                        .unwrap() as u64
                })
                .sum()
        }
        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        let coordinator = state.task_store.merge_coordinator();
        for i in 0..64 {
            let target = format!("inventory-{i:03}");
            let mut execution = lance_context_merge::Execution::new(&target, "worker", "old", 60);
            execution.background = true;
            assert!(coordinator.reserve_background(&execution).await.unwrap());
            enqueue(&state, TaskKind::MergeWal, &target).await.unwrap();
        }
        let rows = coordinator
            .execution_observation_page(None)
            .await
            .unwrap()
            .0;
        assert_eq!(rows.len(), 64);
        let before = reads(&endpoint).await;
        enqueue_execution_recovery_page(&state, &coordinator, &rows)
            .await
            .unwrap();
        let calls = reads(&endpoint).await - before;
        eprintln!("active_inventory_rows=64 read_rpc={calls}");
        assert!(
            calls <= 16,
            "already-active recovery page repeats {calls} reads"
        );
        assert_eq!(state.task_store.list().await.unwrap().len(), 64);
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn background_inventory_recovers_after_flags_and_requests_disappear() {
        use lance_context_merge::Execution;
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.merge_rollout.owned_targets.clear();
        cfg.merge_rollout.fence_legacy = false;
        let state = MasterState::new(cfg).await.unwrap();
        let c = state.task_store.merge_coordinator();
        let mut e = Execution::new("new-hot-table", "http://127.0.0.1:1", "old-worker", 60);
        e.background = true;
        assert!(c.reserve_background(&e).await.unwrap());
        let e = c.start(&e).await.unwrap().unwrap();
        assert!(c.finish(&e, Ok(19)).await.unwrap());
        let request = c.request_page(None).await.unwrap().0.remove(0);
        assert!(c.acknowledge_request(&request).await.unwrap());
        let inventory = c.execution_observation_page(None).await.unwrap().0;
        enqueue_execution_recovery(&state, &c, &inventory[0])
            .await
            .unwrap();
        let claim = state
            .task_store
            .claim_next_of_kinds(TaskKinds::MERGE_WAL)
            .await
            .unwrap()
            .unwrap();
        let result = crate::merge_execution::run_merge_wal(&state, &claim)
            .await
            .unwrap();
        assert!(result.contains("reconciled"));
        assert!(c.get("new-hot-table").await.unwrap().is_none());
        state.task_store.finish(claim, Ok(result)).await.unwrap();
        // Ambiguous storage needs a real barrier after initiation is disabled.
        let uri = state.rollout_uri("new-hot-table");
        RolloutStore::open(&uri)
            .await
            .unwrap()
            .close()
            .await
            .unwrap();
        let version = lance::Dataset::open(&uri).await.unwrap().version().version;
        let mut orphan = Execution::new("new-hot-table", "http://127.0.0.1:1", "lost-worker", 60);
        orphan.background = true;
        assert!(c.reserve_background(&orphan).await.unwrap());
        let running = c.start(&orphan).await.unwrap().unwrap();
        c.authorize_commit(&running, &uri, "base", version + 1)
            .await
            .unwrap();
        assert!(c
            .report_uncertain(&running, "lost response".into())
            .await
            .unwrap());
        let old = c
            .execution_observation_page(None)
            .await
            .unwrap()
            .0
            .remove(0);
        enqueue_execution_recovery(&state, &c, &old).await.unwrap();
        let claim = state
            .task_store
            .claim_next_of_kinds(TaskKinds::MERGE_WAL)
            .await
            .unwrap()
            .unwrap();
        let result = crate::merge_execution::run_merge_wal(&state, &claim)
            .await
            .unwrap();
        assert!(c.get("new-hot-table").await.unwrap().is_none());
        assert!(lance::Dataset::open(&uri).await.unwrap().version().version > version + 1);
        assert!(c
            .authorize_commit(&running, &uri, "base", version + 3)
            .await
            .is_err());
        state.task_store.finish(claim, Ok(result)).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn fenced_new_table_demand_enqueues_without_static_ownership() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.merge_rollout.owned_targets.clear();
        cfg.merge_rollout.fence_legacy = true;
        let state = MasterState::new(cfg).await.unwrap();
        let c = state.task_store.merge_coordinator();
        c.request_merge("new-hot-table").await.unwrap();
        let request = c.request_page(None).await.unwrap().0.remove(0);
        enqueue_merge_request(&state, &c, &request).await.unwrap();
        assert!(state
            .task_store
            .get_active_id(TaskKind::MergeWal, "new-hot-table")
            .await
            .unwrap()
            .is_some());
        assert!(c.request_page(None).await.unwrap().0.is_empty());
        assert!(
            !crate::local_merge::selected(&state.config, "new-hot-table"),
            "worker recording does not certify native ownership"
        );
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn worker_demand_drain_joins_admitted_enqueue_and_leaves_rest_for_successor() {
        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        let coordinator = state.task_store.merge_coordinator();
        for target in ["exp-0", "exp-1"] {
            coordinator.request_merge(target).await.unwrap();
        }
        let mut pending: VecDeque<_> = coordinator.request_page(None).await.unwrap().0.into();
        let operation = state
            .admission
            .try_admit_named("worker_merge_demand")
            .unwrap();
        enqueue_request_page(
            &mut pending,
            || state.admission.status().accepting,
            |request| {
                let state = &state;
                let coordinator = &coordinator;
                async move {
                    // Drain races with an already admitted enqueue. It must
                    // finish, while the next request remains untouched.
                    let status = state.admission.begin_drain();
                    assert_eq!(status.active_operations, 1);
                    enqueue_buffered_merge_request(state, coordinator, request, false).await
                }
            },
        )
        .await
        .unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].target, "exp-1");
        assert!(coordinator
            .get_merge_request("exp-0")
            .await
            .unwrap()
            .is_none());
        assert!(coordinator
            .get_merge_request("exp-1")
            .await
            .unwrap()
            .is_some());
        drop(operation);
        assert_eq!(state.admission.status().active_operations, 0);
        assert!(state
            .admission
            .try_admit_named("worker_merge_demand")
            .is_none());

        // Losing the old process and its in-memory page loses no demand.
        drop(pending);
        let successor = MasterState::new(state.config.clone()).await.unwrap();
        let coordinator = successor.task_store.merge_coordinator();
        let mut pending: VecDeque<_> = coordinator.request_page(None).await.unwrap().0.into();
        enqueue_request_page(
            &mut pending,
            || successor.admission.status().accepting,
            |request| enqueue_buffered_merge_request(&successor, &coordinator, request, false),
        )
        .await
        .unwrap();
        assert!(coordinator.request_page(None).await.unwrap().0.is_empty());
        assert!(successor
            .task_store
            .get_active_id(TaskKind::MergeWal, "exp-1")
            .await
            .unwrap()
            .is_some());
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn worker_demand_failure_bounds_page_and_preserves_replay_after_uncertain_enqueue() {
        for accepted_before_error in [false, true] {
            let dir = TempDir::new().unwrap();
            let state = MasterState::new(config(&dir)).await.unwrap();
            let coordinator = state.task_store.merge_coordinator();
            for target in ["exp-0", "exp-1", "exp-2"] {
                coordinator.request_merge(target).await.unwrap();
            }
            let mut pending: VecDeque<_> = coordinator.request_page(None).await.unwrap().0.into();
            let attempted = std::sync::atomic::AtomicUsize::new(0);
            let result = enqueue_request_page(
                &mut pending,
                || true,
                |request| {
                    let state = &state;
                    let coordinator = &coordinator;
                    let attempted = &attempted;
                    async move {
                        attempted.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if request.target == "exp-1" {
                            if accepted_before_error {
                                state
                                    .task_store
                                    .enqueue(TaskKind::MergeWal, "exp-1", vec![])
                                    .await
                                    .map_err(|e| e.to_string())?;
                            }
                            return Err("injected etcd overload / lost enqueue response".into());
                        }
                        enqueue_buffered_merge_request(state, coordinator, request, false).await
                    }
                },
            )
            .await;
            assert_eq!(result.unwrap_err().0, "exp-1");
            assert_eq!(attempted.load(std::sync::atomic::Ordering::Relaxed), 2);
            assert_eq!(
                pending
                    .iter()
                    .map(|r| r.target.as_str())
                    .collect::<Vec<_>>(),
                ["exp-2"]
            );
            assert!(coordinator
                .get_merge_request("exp-1")
                .await
                .unwrap()
                .is_some());
            let uncertain_id = state
                .task_store
                .get_active_id(TaskKind::MergeWal, "exp-1")
                .await
                .unwrap();
            assert_eq!(uncertain_id.is_some(), accepted_before_error);

            // A peer serves the buffered request while this scanner pauses.
            // The resumed page must not enqueue a second, empty merge.
            let peer_request = coordinator
                .get_merge_request("exp-2")
                .await
                .unwrap()
                .unwrap();
            enqueue_merge_request(&state, &coordinator, &peer_request)
                .await
                .unwrap();
            let claimed = state
                .task_store
                .claim_resident_merge(&["exp-2".into()])
                .await
                .unwrap()
                .unwrap();
            state
                .task_store
                .finish(claimed, Ok("peer completed".into()))
                .await
                .unwrap();
            enqueue_request_page(
                &mut pending,
                || true,
                |request| enqueue_buffered_merge_request(&state, &coordinator, request, true),
            )
            .await
            .unwrap();
            assert!(pending.is_empty());
            assert!(state
                .task_store
                .get_active_id(TaskKind::MergeWal, "exp-2")
                .await
                .unwrap()
                .is_none());

            // A later scan rediscovers the failed durable hint, including any
            // flush that arrived after the uncertain enqueue response.
            coordinator.request_merge("exp-1").await.unwrap();
            let mut retry: VecDeque<_> = coordinator.request_page(None).await.unwrap().0.into();
            assert_eq!(retry.len(), 1);
            enqueue_request_page(
                &mut retry,
                || true,
                |request| enqueue_buffered_merge_request(&state, &coordinator, request, false),
            )
            .await
            .unwrap();
            let id = state
                .task_store
                .get_active_id(TaskKind::MergeWal, "exp-1")
                .await
                .unwrap()
                .unwrap();
            if let Some(accepted) = uncertain_id {
                assert_eq!(id, accepted, "retry must dedupe the accepted enqueue");
            }
            assert!(coordinator
                .get_merge_request("exp-1")
                .await
                .unwrap()
                .is_none());
        }
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn ordinary_writer_demand_enqueues_before_stats_without_changing_ownership() {
        for (automatic, workers, draining, expected) in [
            (true, true, false, true),
            (false, true, false, false),
            (true, false, false, false),
            (true, true, true, false),
        ] {
            let dir = TempDir::new().unwrap();
            let mut cfg = config(&dir);
            cfg.merge_rollout.owned_targets.clear();
            cfg.merge_wal_interval_secs = if automatic { 600 } else { 0 };
            if workers {
                cfg.worker_endpoints = vec!["http://127.0.0.1:1".into()];
            }
            if draining {
                cfg.merge_rollout.drain_targets.push("new-hot-table".into());
            }
            let state = MasterState::new(cfg).await.unwrap();
            assert!(state.stats_cache.read().await.is_empty());
            let c = state.task_store.merge_coordinator();
            c.request_merge("new-hot-table").await.unwrap();
            let request = c.get_merge_request("new-hot-table").await.unwrap().unwrap();
            enqueue_merge_request(&state, &c, &request).await.unwrap();
            let active = state
                .task_store
                .get_active_id(TaskKind::MergeWal, "new-hot-table")
                .await
                .unwrap();
            assert_eq!(active.is_some(), expected);
            assert!(c.get("new-hot-table").await.unwrap().is_none());
            assert!(!crate::local_merge::selected(
                &state.config,
                "new-hot-table"
            ));
            if !expected {
                assert!(c
                    .get_merge_request("new-hot-table")
                    .await
                    .unwrap()
                    .is_some());
                continue;
            }
            let first = active.unwrap();
            // Repeated hints dedupe to the queued task. A hint received while
            // it runs survives acknowledgement until a follow-up is queued.
            c.request_merge("new-hot-table").await.unwrap();
            let request = c.get_merge_request("new-hot-table").await.unwrap().unwrap();
            enqueue_merge_request(&state, &c, &request).await.unwrap();
            assert_eq!(
                state
                    .task_store
                    .get_active_id(TaskKind::MergeWal, "new-hot-table")
                    .await
                    .unwrap()
                    .unwrap(),
                first
            );
            let claim = state.task_store.claim_next().await.unwrap().unwrap();
            c.request_merge("new-hot-table").await.unwrap();
            let request = c.get_merge_request("new-hot-table").await.unwrap().unwrap();
            enqueue_merge_request(&state, &c, &request).await.unwrap();
            assert!(c
                .get_merge_request("new-hot-table")
                .await
                .unwrap()
                .is_some());
            state
                .task_store
                .finish(claim, Ok("bounded pass complete".into()))
                .await
                .unwrap();
            enqueue_merge_request(&state, &c, &request).await.unwrap();
            assert_ne!(
                state
                    .task_store
                    .get_active_id(TaskKind::MergeWal, "new-hot-table")
                    .await
                    .unwrap()
                    .unwrap(),
                first
            );
            assert!(c
                .get_merge_request("new-hot-table")
                .await
                .unwrap()
                .is_none());
        }
    }

    /// Wait until the task reaches a terminal state, returning its final record.
    async fn await_terminal(state: &Arc<MasterState>, id: &str) -> TaskRecord {
        for _ in 0..100 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            if let Some(t) = state.task_store.get(id).await.unwrap() {
                if matches!(t.state, TaskState::Done | TaskState::Failed) {
                    return t;
                }
            }
        }
        panic!("task {id} did not reach a terminal state");
    }

    /// Manual enqueue -> dispatcher compacts -> task reaches Done and the stats
    /// table records a compaction.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn draining_resolves_existing_owned_merge_and_blocks_new_target_mutations() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.merge_rollout.owned_targets.retain(|t| t != "exp");
        cfg.merge_rollout.drain_targets.push("exp".into());
        // A resident-only master must reconcile the recorded old execution
        // even though it has no configured worker endpoints for fresh work.
        cfg.worker_endpoints.clear();
        let state = MasterState::new(cfg).await.unwrap();
        enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        let claim = state
            .task_store
            .claim_next_of_kinds(crate::task_store::TaskKinds::MERGE_WAL)
            .await
            .unwrap()
            .unwrap();
        let coordinator = state.task_store.merge_coordinator();
        let proof = state.task_store.merge_claim(&claim);
        let failure = coordinator
            .record_failure(&proof, "exp", "http://127.0.0.1:1", "storage timeout")
            .await
            .unwrap();
        assert!(!should_probe_failure(&state, &failure).await);
        let execution =
            lance_context_merge::Execution::new("exp", "http://127.0.0.1:1", "boot", 30);
        assert!(coordinator.reserve(&proof, &execution).await.unwrap());
        assert!(should_probe_failure(&state, &failure).await);
        let running = coordinator.start(&execution).await.unwrap().unwrap();
        assert!(coordinator.finish(&running, Ok(0)).await.unwrap());
        let outcome = crate::merge_execution::run_merge_wal(&state, &claim).await;
        assert!(outcome.as_ref().unwrap_err().contains("draining"));
        assert!(coordinator.get("exp").await.unwrap().is_none());
        assert!(!should_probe_failure(&state, &failure).await);
        state.task_store.finish(claim, outcome).await.unwrap();

        let compact = enqueue(&state, TaskKind::Compact, "exp").await.unwrap();
        let claim = state
            .task_store
            .claim_next_of_kinds(crate::task_store::TaskKinds::GENERAL)
            .await
            .unwrap()
            .unwrap();
        run_task(
            &state,
            claim,
            TaskClaimTiming {
                claim: Duration::ZERO,
                permit_wait: Duration::ZERO,
            },
        )
        .await;
        let result = state.task_store.get(&compact.id).await.unwrap().unwrap();
        assert!(result.error.as_deref().unwrap().contains("draining"));
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn manual_compaction_runs_and_updates_stats() {
        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        let worker = spawn_scheduler(&state);

        // Build a store with several fragments via repeated base-table appends.
        let name = "exp";
        let uri = state.rollout_uri(name);
        {
            let mut store = RolloutStore::open(&uri).await.unwrap();
            for i in 0..4 {
                let rec = rollout_record(&format!("r{i}"));
                store.add(&[rec]).await.unwrap();
                store.cleanup_own_shard().await.unwrap();
            }
        }
        state.registry.upsert(name, &uri).await.unwrap();
        // Seed a stats row so post-compaction upsert has a prior counter.
        crate::scanner::scan_once(&state).await.unwrap();

        let rec = enqueue(&state, TaskKind::Compact, name).await.unwrap();
        let status = await_terminal(&state, &rec.id).await;
        assert_eq!(status.state, TaskState::Done, "got {status:?}");
        assert_eq!(
            state
                .task_store
                .list()
                .await
                .unwrap()
                .into_iter()
                .find(|task| task.id == rec.id)
                .unwrap()
                .state,
            TaskState::Done
        );

        let row = state.stats.lock().await.get(name).await.unwrap().unwrap();
        assert_eq!(row.total_compactions, 1);
        assert!(row.last_compaction >= 0);

        worker.abort();
    }

    /// A compaction that rewrote fragments enqueues an `IndexId` that depends
    /// on it, and that index runs to Done after the compaction.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn compaction_that_rewrites_fragments_enqueues_id_index() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.index_after_compaction = true;
        let state = MasterState::new(cfg).await.unwrap();
        let worker = spawn_scheduler(&state);

        let name = "exp";
        let uri = state.rollout_uri(name);
        {
            let mut store = RolloutStore::open(&uri).await.unwrap();
            for i in 0..4 {
                let rec = rollout_record(&format!("r{i}"));
                store.add(&[rec]).await.unwrap();
                store.cleanup_own_shard().await.unwrap();
            }
        }
        state.registry.upsert(name, &uri).await.unwrap();
        crate::scanner::scan_once(&state).await.unwrap();

        let compact = enqueue(&state, TaskKind::Compact, name).await.unwrap();
        assert_eq!(
            await_terminal(&state, &compact.id).await.state,
            TaskState::Done
        );

        let index = state
            .task_store
            .list()
            .await
            .unwrap()
            .into_iter()
            .find(|task| task.kind == TaskKind::IndexId && task.target == name)
            .expect("compaction enqueued an IndexId task");
        assert_eq!(index.depends_on, vec![compact.id.clone()]);
        let status = await_terminal(&state, &index.id).await;
        assert_eq!(status.state, TaskState::Done, "got {status:?}");
        assert_eq!(status.detail.as_deref(), Some("built btree index on id"));

        // Compact until nothing is left to rewrite. The first merge built the
        // id BTree over the first fragment, and Lance compacts indexed and
        // unindexed fragments in separate groups, so reaching one fragment
        // can take more than one pass. Only passes that rewrote fragments
        // enqueue an IndexId; the final no-op pass must not.
        let mut rewriting_compactions = 1;
        loop {
            let again = enqueue(&state, TaskKind::Compact, name).await.unwrap();
            let status = await_terminal(&state, &again.id).await;
            assert_eq!(status.state, TaskState::Done, "got {status:?}");
            if status.detail.as_deref() == Some("removed 0 / added 0 fragments") {
                break;
            }
            rewriting_compactions += 1;
            assert!(rewriting_compactions <= 4, "compaction never converged");
        }
        let all_tasks = state.task_store.list().await.unwrap();
        let indexes = all_tasks
            .iter()
            .filter(|task| task.kind == TaskKind::IndexId)
            .count();
        assert_eq!(
            indexes, rewriting_compactions,
            "unexpected index tasks: {all_tasks:#?}"
        );

        worker.abort();
    }

    #[test]
    fn missing_fragment_error_is_recognised() {
        assert!(is_missing_fragment_error(
            "Wrapped error: Not found: rocketkeep/x.rollout.lance/data/0101abcd.lance, /rustc/..."
        ));
        assert!(is_missing_fragment_error(
            "LanceError(IO): Not found: rocketkeep/x.rollout.lance/_deletions/3-12-7.arrow"
        ));
        // A missing manifest or WAL generation is a different failure.
        assert!(!is_missing_fragment_error(
            "Not found: rocketkeep/x.rollout.lance/_versions/12.manifest"
        ));
        assert!(!is_missing_fragment_error(
            "Not found: rocketkeep/x.rollout.lance/_mem_wal/shard/gen_5/_versions"
        ));
        assert!(!is_missing_fragment_error("HTTP 500 Internal Server Error"));
    }

    /// A merge-wal on a store with no id BTree builds one before fanning out,
    /// so the workers' `merge_insert` probes instead of scanning; a second
    /// merge finds it present and builds nothing.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn owned_merge_delegates_index_safety_to_worker() {
        use axum::{routing::post, Json, Router};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.worker_endpoints = vec![format!("http://{addr}")];
        cfg.index_before_merge = true;
        let base = cfg.data_dir.clone();
        let app = Router::new().route(
            "/api/v1/internal/merge-wal/{name}",
            post(
                move |axum::extract::Path(name): axum::extract::Path<String>| {
                    let base = base.clone();
                    async move {
                        let uri =
                            lance_context_core::join_uri(&base, &format!("{name}.rollout.lance"));
                        let mut store = RolloutStore::open(&uri).await.unwrap();
                        if !store.has_id_btree_index().await.unwrap() {
                            store.create_id_btree_index().await.unwrap();
                        }
                        Json(serde_json::json!({"reclaimed":0}))
                    }
                },
            ),
        );
        let app = owned_stub(app, &cfg).await;
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let state = MasterState::new(cfg).await.unwrap();
        let worker = spawn_scheduler(&state);

        let name = "exp";
        let uri = state.rollout_uri(name);
        {
            let mut store = RolloutStore::open(&uri).await.unwrap();
            store.add(&[rollout_record("r0")]).await.unwrap();
            store.cleanup_own_shard().await.unwrap();
            assert!(!store.has_id_btree_index().await.unwrap());
        }
        state.registry.upsert(name, &uri).await.unwrap();

        let rec = enqueue(&state, TaskKind::MergeWal, name).await.unwrap();
        assert_eq!(await_terminal(&state, &rec.id).await.state, TaskState::Done);
        let store = RolloutStore::open_existing_with_options(&uri, Default::default())
            .await
            .unwrap();
        assert!(
            store.has_id_btree_index().await.unwrap(),
            "merge built the index"
        );
        let version_after_first = store.version();

        // Present now: the next merge does not rebuild it.
        let rec = enqueue(&state, TaskKind::MergeWal, name).await.unwrap();
        assert_eq!(await_terminal(&state, &rec.id).await.state, TaskState::Done);
        let store = RolloutStore::open_existing_with_options(&uri, Default::default())
            .await
            .unwrap();
        assert_eq!(store.version(), version_after_first);

        worker.abort();
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn repair_validation_completes_original_dependency_without_deleting_data() {
        for marker_present in [true, false] {
            let dir = TempDir::new().unwrap();
            let mut cfg = config(&dir);
            cfg.maintenance.repair_validate_only_targets = vec!["exp".into()];
            cfg.maintenance.maintenance_catchup_targets = vec!["exp".into()];
            let mut client = cfg.etcd.connect().await.unwrap();
            let active = crate::catchup::store::active_key(&cfg.etcd.etcd_prefix, "exp");
            if marker_present {
                client.put(active.clone(), "native", None).await.unwrap();
            }
            let state = MasterState::new(cfg).await.unwrap();
            let uri = state.rollout_uri("exp");
            let mut writer = RolloutStore::open(&uri).await.unwrap();
            writer
                .add(&[rollout_record("a"), rollout_record("b")])
                .await
                .unwrap();
            writer.cleanup_own_shard().await.unwrap();
            let version = writer.version();
            let files = writer.base_data_files();
            let repair = enqueue(&state, TaskKind::Repair, "exp").await.unwrap();
            let dependency =
                enqueue_with_deps(&state, TaskKind::IndexId, "exp", vec![repair.id.clone()])
                    .await
                    .unwrap();
            let claim = state.task_store.claim_next().await.unwrap().unwrap();
            assert_eq!(claim.task.id, repair.id);
            run_task(&state, claim, TaskClaimTiming::default()).await;
            let done = state.task_store.get(&repair.id).await.unwrap().unwrap();
            assert_eq!(done.state, TaskState::Done, "{done:?}");
            assert!(done
                .detail
                .as_deref()
                .unwrap_or_default()
                .contains("validated"));
            let next = state.task_store.claim_next().await.unwrap().unwrap();
            assert_eq!(next.task.id, dependency.id);
            state
                .task_store
                .finish(next, Ok("dependency admitted".into()))
                .await
                .unwrap();
            let current = RolloutStore::open_existing_with_options(&uri, Default::default())
                .await
                .unwrap();
            assert_eq!(current.version(), version);
            assert_eq!(current.base_data_files(), files);
            assert_eq!(current.list(None, None).await.unwrap().len(), 2);
            assert!(
                state.task_store.list_repairs().await.unwrap().is_empty(),
                "no fragment deletion report"
            );
            let marker = client.get(active, None).await.unwrap();
            assert_eq!(marker.kvs().len(), usize::from(marker_present));
            if marker_present {
                assert_eq!(marker.kvs()[0].value(), b"native");
            }
        }
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn repair_validation_recovers_lost_lease_with_storage_fence() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.maintenance.repair_validate_only_targets = vec!["exp".into()];
        let mut client = cfg.etcd.connect().await.unwrap();
        let active = crate::catchup::store::active_key(&cfg.etcd.etcd_prefix, "exp");
        client.put(active.clone(), "native", None).await.unwrap();
        let state = MasterState::new(cfg).await.unwrap();
        let uri = state.rollout_uri("exp");
        let mut writer = RolloutStore::open(&uri).await.unwrap();
        writer.add(&[rollout_record("a")]).await.unwrap();
        writer.cleanup_own_shard().await.unwrap();
        let files = writer.base_data_files();
        let repair = enqueue(&state, TaskKind::Repair, "exp").await.unwrap();
        let old_claim = state.task_store.claim_next().await.unwrap().unwrap();
        let coordinator = state.task_store.merge_coordinator();
        let mut old =
            lance_context_merge::Execution::new("exp", "master:repair", "old-master", 600);
        old.maintenance = Some(lance_context_merge::MaintenanceKind::Repair);
        assert!(coordinator
            .reserve(&state.task_store.merge_claim(&old_claim), &old)
            .await
            .unwrap());
        let old = coordinator.start(&old).await.unwrap().unwrap();
        coordinator
            .authorize_commit(&old, &uri, "base", writer.version() + 1)
            .await
            .unwrap();
        assert!(coordinator
            .publish_work_progress(&old, 1, serde_json::json!({"references_validated":1}))
            .await
            .unwrap());
        assert!(
            state.task_store.claim_next().await.unwrap().is_none(),
            "live executor retains its claim"
        );
        assert_eq!(coordinator.get("exp").await.unwrap(), Some(old.clone()));
        state
            .task_store
            .abandon_claim_for_test(old_claim)
            .await
            .unwrap();
        assert_eq!(
            coordinator.get("exp").await.unwrap(),
            Some(old.clone()),
            "losing lease must not drop persistent write ownership"
        );
        let next = state.task_store.claim_next().await.unwrap().unwrap();
        assert_eq!(next.task.id, repair.id);
        run_task(&state, next, TaskClaimTiming::default()).await;
        let done = state.task_store.get(&repair.id).await.unwrap().unwrap();
        assert_eq!(done.state, TaskState::Done, "{done:?}");
        assert!(coordinator
            .authorize_commit(&old, &uri, "base", writer.version() + 2)
            .await
            .is_err());
        assert!(coordinator.get("exp").await.unwrap().is_none());
        let reader = RolloutStore::open_existing_with_options(&uri, Default::default())
            .await
            .unwrap();
        assert_eq!(reader.base_data_files(), files);
        assert_eq!(reader.list(None, None).await.unwrap().len(), 1);
        assert_eq!(
            client.get(active, None).await.unwrap().kvs()[0].value(),
            b"native"
        );
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn repair_validation_missing_file_fails_and_blocks_dependency_even_without_marker() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.maintenance.repair_validate_only_targets = vec!["exp".into()];
        let state = MasterState::new(cfg).await.unwrap();
        let uri = state.rollout_uri("exp");
        let mut writer = RolloutStore::open(&uri).await.unwrap();
        writer.add(&[rollout_record("a")]).await.unwrap();
        writer.cleanup_own_shard().await.unwrap();
        let version = writer.version();
        let files = writer.base_data_files();
        std::fs::remove_file(dir.path().join("exp.rollout.lance/data").join(&files[0])).unwrap();
        let repair = enqueue(&state, TaskKind::Repair, "exp").await.unwrap();
        let dependency =
            enqueue_with_deps(&state, TaskKind::IndexId, "exp", vec![repair.id.clone()])
                .await
                .unwrap();
        let claim = state.task_store.claim_next().await.unwrap().unwrap();
        run_task(&state, claim, TaskClaimTiming::default()).await;
        let failed = state.task_store.get(&repair.id).await.unwrap().unwrap();
        assert_eq!(failed.state, TaskState::Failed, "{failed:?}");
        assert!(failed
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("missing data reference"));
        assert!(state.task_store.claim_next().await.unwrap().is_none());
        let dependent = state.task_store.get(&dependency.id).await.unwrap().unwrap();
        assert_ne!(dependent.state, TaskState::Done);
        let current = RolloutStore::open_existing_with_options(&uri, Default::default())
            .await
            .unwrap();
        assert_eq!(current.version(), version);
        assert_eq!(current.base_data_files(), files);
        assert!(state.task_store.list_repairs().await.unwrap().is_empty());
    }

    /// A base table whose manifest names a missing data file fails every
    /// compaction with `Not found`. That failure enqueues a `Repair` and the
    /// compaction again behind it; the repair drops the dead fragment and is
    /// recorded, and the re-run compaction succeeds.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn missing_fragment_failure_triggers_repair_and_rerun() {
        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        // Repairing a missing fragment must not erase an unrelated failure.
        enqueue(&state, TaskKind::IndexId, "exp").await.unwrap();
        let index_claim = state.task_store.claim_next().await.unwrap().unwrap();
        let coordinator = state.task_store.merge_coordinator();
        let unrelated = coordinator
            .record_failure(
                &state.task_store.merge_claim(&index_claim),
                "exp",
                "master:index_id",
                "invalid index schema",
            )
            .await
            .unwrap();
        state
            .task_store
            .finish(index_claim, Err("invalid index schema".into()))
            .await
            .unwrap();
        let worker = spawn_scheduler(&state);

        let name = "exp";
        let uri = state.rollout_uri(name);
        let victim_path = {
            let mut store = RolloutStore::open(&uri).await.unwrap();
            for i in 0..4 {
                store
                    .add(&[rollout_record(&format!("r{i}"))])
                    .await
                    .unwrap();
                store.cleanup_own_shard().await.unwrap();
            }
            store.base_data_files()[1].clone()
        };
        std::fs::remove_file(
            dir.path()
                .join(format!("{name}.rollout.lance/data/{victim_path}")),
        )
        .unwrap();
        state.registry.upsert(name, &uri).await.unwrap();
        crate::scanner::scan_once(&state).await.unwrap();

        let compact = enqueue(&state, TaskKind::Compact, name).await.unwrap();
        let failed = await_terminal(&state, &compact.id).await;
        assert_eq!(failed.state, TaskState::Failed, "got {failed:?}");
        assert!(
            failed.error.as_deref().unwrap_or("").contains("Not found"),
            "{failed:?}"
        );

        // The failure enqueued a repair and a dependent compaction.
        let tasks = state.task_store.list().await.unwrap();
        let repair = tasks
            .iter()
            .find(|t| t.kind == TaskKind::Repair && t.target == name)
            .expect("repair enqueued")
            .clone();
        let rerun = tasks
            .iter()
            .find(|t| t.kind == TaskKind::Compact && t.target == name && t.id != compact.id)
            .expect("compaction re-enqueued")
            .clone();
        assert_eq!(rerun.depends_on, vec![repair.id.clone()]);

        let repair = await_terminal(&state, &repair.id).await;
        assert_eq!(repair.state, TaskState::Done, "got {repair:?}");
        assert!(repair
            .detail
            .as_deref()
            .unwrap()
            .starts_with("dropped 1 fragments (1 rows)"));
        let rerun = await_terminal(&state, &rerun.id).await;
        assert_eq!(rerun.state, TaskState::Done, "got {rerun:?}");

        let retained = coordinator
            .failure(name, "master:index_id")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(retained.next_retry_ms, unrelated.next_retry_ms);
        assert_eq!(
            retained.consecutive_attempts,
            unrelated.consecutive_attempts
        );
        assert!(coordinator
            .failure(name, "master:compact")
            .await
            .unwrap()
            .is_none());

        let repairs = state.task_store.list_repairs().await.unwrap();
        assert_eq!(repairs.len(), 1);
        assert_eq!(repairs[0].target, name);
        assert_eq!(repairs[0].triggered_by, TaskKind::Compact);
        assert_eq!(repairs[0].dropped.len(), 1);
        assert_eq!(repairs[0].dropped[0].missing_files, vec![victim_path]);

        // Three rows remain readable.
        let store = RolloutStore::open_existing_with_options(&uri, Default::default())
            .await
            .unwrap();
        assert_eq!(store.list(None, None).await.unwrap().len(), 3);

        worker.abort();
    }

    /// Manual enqueue of an `IndexId` task -> dispatcher builds the ZoneMap
    /// index -> task reaches Done with the expected detail summary.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn index_id_task_builds_index_and_reaches_done() {
        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        let worker = spawn_scheduler(&state);

        let name = "exp";
        let uri = state.rollout_uri(name);
        {
            let mut store = RolloutStore::open(&uri).await.unwrap();
            for i in 0..3 {
                let rec = rollout_record(&format!("r{i}"));
                store.add(&[rec]).await.unwrap();
                store.cleanup_own_shard().await.unwrap();
            }
        }
        state.registry.upsert(name, &uri).await.unwrap();

        let rec = enqueue(&state, TaskKind::IndexId, name).await.unwrap();
        let status = await_terminal(&state, &rec.id).await;
        assert_eq!(status.state, TaskState::Done, "got {status:?}");
        assert_eq!(status.detail.as_deref(), Some("built btree index on id"));

        worker.abort();
    }

    /// The preparation watchdog is progress-based, not wall-clock based.
    /// A build that completes a step every second must outlive an idle
    /// timeout shorter than its total duration; one that goes silent must be
    /// cancelled close to the idle timeout; and a real index build under the
    /// same short timeout must finish, proving data IO is observed as
    /// progress. Guards the #327 + #330 + #328 interaction: a cancelled
    /// slow-but-alive build would be classified retryable and rebuilt every
    /// few seconds forever.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn slow_but_alive_preparation_outlives_idle_timeout() {
        use lance_context_core::merge_write_scope::{checkpoint, MergeWriteScope};
        const IDLE: u64 = 3;
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.maintenance.index_prepare_targets = vec!["exp".into()];
        cfg.maintenance.maintenance_idle_timeout_secs = IDLE;
        cfg.merge_rollout.owned_targets = vec!["exp".into()];
        let state = MasterState::new(cfg).await.unwrap();
        let uri = state.rollout_uri("exp");
        let mut writer = RolloutStore::open(&uri).await.unwrap();
        writer.add(&[rollout_record("seed")]).await.unwrap();
        writer.cleanup_own_shard().await.unwrap();

        let claim_preparation = |state: Arc<MasterState>| async move {
            let task = enqueue(&state, TaskKind::IndexId, "exp").await.unwrap();
            let claim = state
                .task_store
                .claim_next_of_kinds(TaskKinds::GENERAL.without_compact())
                .await
                .unwrap()
                .unwrap();
            assert!(claim.preparing_maintenance());
            (task, claim)
        };

        // (a) Slow but alive: 8 s of work, one completed step per second.
        let (task, claim) = claim_preparation(state.clone()).await;
        let scope = MergeWriteScope::with_preparation_authorizer(Arc::new(PreparationOnly));
        let began = std::time::Instant::now();
        let work = scope.run(async {
            for _ in 0..8 {
                tokio::time::sleep(Duration::from_secs(1)).await;
                checkpoint();
            }
            "finished"
        });
        let outcome = tokio::select! {
            done = work => Ok(done),
            error = watch_maintenance_preparation(&state, &claim, &scope) => Err(error),
        };
        assert_eq!(outcome, Ok("finished"), "alive preparation was cancelled");
        assert!(began.elapsed() >= Duration::from_secs(8));
        state
            .task_store
            .finish(claim, Ok("a".into()))
            .await
            .unwrap();
        assert_eq!(
            state.task_store.get(&task.id).await.unwrap().unwrap().state,
            TaskState::Done
        );

        // (b) Silent: no steps at all. Cancelled near IDLE, not before.
        let (task, claim) = claim_preparation(state.clone()).await;
        let scope = MergeWriteScope::with_preparation_authorizer(Arc::new(PreparationOnly));
        let began = std::time::Instant::now();
        let work = scope.run(async {
            tokio::time::sleep(Duration::from_secs(30)).await;
            "finished"
        });
        let outcome = tokio::select! {
            done = work => Ok(done),
            error = watch_maintenance_preparation(&state, &claim, &scope) => Err(error),
        };
        assert_eq!(
            outcome,
            Err("maintenance preparation made no progress".to_string())
        );
        let elapsed = began.elapsed();
        assert!(
            elapsed >= Duration::from_secs(IDLE) && elapsed < Duration::from_secs(IDLE + 4),
            "stall detected after {elapsed:?}"
        );
        state
            .task_store
            .finish(claim, Err("stalled".into()))
            .await
            .unwrap();
        assert_eq!(
            state.task_store.get(&task.id).await.unwrap().unwrap().state,
            TaskState::Failed
        );

        // (c) A real index build under the same short idle timeout completes:
        // data/_indices IO is counted as progress by the preparation store.
        let (task, claim) = claim_preparation(state.clone()).await;
        run_task(&state, claim, TaskClaimTiming::default()).await;
        let status = state.task_store.get(&task.id).await.unwrap().unwrap();
        assert_eq!(status.state, TaskState::Done, "{status:?}");
        assert!(status
            .detail
            .as_deref()
            .is_some_and(|d| d.contains("prepared outside write lock")));
    }

    /// Review rounds 5 and 7: sustained concurrent progress isolation.
    /// Four real index preparations run at once for several idle timeouts:
    /// two throttled-but-alive at different rates, one frozen from the
    /// start, one frozen partway through. Each watchdog must judge only its
    /// own scope's completed IO. The alive pair must finish regardless of
    /// the frozen pair's silence; the frozen pair must be cancelled within
    /// the idle window regardless of the alive pair's progress; and the
    /// partway freeze must be detected from its own last progress, not the
    /// test start. Runs long enough (> 4 idle windows) that a shared or
    /// leaked progress counter would show up as a wrong verdict.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS; ~20 s"]
    async fn concurrent_preparations_are_judged_only_by_their_own_progress() {
        use lance_context_core::merge_write_scope::MergeWriteScope;
        use lance_context_core::preparation_io::test_support::{Throttle, ThrottleWrapper};
        use std::sync::atomic::Ordering;
        const IDLE: u64 = 3;
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.data_dir = format!("file-object-store://{}", dir.path().display());
        cfg.maintenance.index_prepare_targets = vec!["*".into()];
        cfg.maintenance.maintenance_idle_timeout_secs = IDLE;
        cfg.merge_rollout.owned_targets = ["slow-a", "slow-b", "frozen-start", "frozen-mid"]
            .map(String::from)
            .to_vec();
        cfg.task_concurrency = 4;
        let state = MasterState::new(cfg).await.unwrap();
        for target in ["slow-a", "slow-b", "frozen-start", "frozen-mid"] {
            let mut writer = RolloutStore::open(&state.rollout_uri(target))
                .await
                .unwrap();
            let records: Vec<_> = (0..64)
                .map(|i| rollout_record(&format!("{target}-{i}")))
                .collect();
            writer.add(&records).await.unwrap();
            writer.cleanup_own_shard().await.unwrap();
        }
        let mut claims = std::collections::HashMap::new();
        for _ in 0..4 {
            let claim = state
                .task_store
                .claim_next_of_kinds(TaskKinds::GENERAL.without_compact())
                .await
                .unwrap();
            let claim = match claim {
                Some(c) => c,
                None => {
                    // Enqueue lazily so claims come out one per table.
                    for target in ["slow-a", "slow-b", "frozen-start", "frozen-mid"] {
                        if !claims.contains_key(target) {
                            enqueue(&state, TaskKind::IndexId, target).await.unwrap();
                        }
                    }
                    state
                        .task_store
                        .claim_next_of_kinds(TaskKinds::GENERAL.without_compact())
                        .await
                        .unwrap()
                        .unwrap()
                }
            };
            assert!(claim.preparing_maintenance());
            claims.insert(claim.task.target.clone(), claim);
        }
        assert_eq!(claims.len(), 4);

        let run =
            |target: &'static str, claim: crate::task_store::TaskClaim, throttle: Throttle| {
                let state = state.clone();
                let scope = MergeWriteScope::with_preparation_authorizer_and_io_shim(
                    Arc::new(PreparationOnly),
                    Arc::new(ThrottleWrapper(throttle.clone())),
                );
                let uri = state.rollout_uri(target);
                async move {
                    let began = std::time::Instant::now();
                    let work = scope.run(async {
                        let store = RolloutStore::open_existing_with_options(
                            &uri,
                            state.rollout_store_options(),
                        )
                        .await
                        .map_err(|e| e.to_string())?;
                        store
                            .prepare_id_key_index()
                            .await
                            .map(|_| "prepared")
                            .map_err(|e| e.to_string())
                    });
                    let outcome = tokio::select! {
                        done = work => done,
                        error = watch_maintenance_preparation(&state, &claim, &scope) => Err(error),
                    };
                    (
                        outcome,
                        began.elapsed(),
                        throttle.ops.load(Ordering::Relaxed),
                        claim,
                    )
                }
            };
        let slow_a = Throttle::new(Duration::from_millis(1200)); // 2.5x per op below IDLE
        let slow_b = Throttle::new(Duration::from_millis(2500)); // just under IDLE per op
        let frozen_start = Throttle::new(Duration::ZERO);
        frozen_start.frozen.store(true, Ordering::Relaxed);
        // Slow enough that the build is still mid-flight when frozen: at
        // 1.2 s/op a 64-row build runs well past 2 x IDLE.
        let frozen_mid = Throttle::new(Duration::from_millis(1200));
        let freezer = {
            let f = frozen_mid.clone();
            tokio::spawn(async move {
                // Let it make real progress for ~1.5 idle windows, then stop.
                tokio::time::sleep(Duration::from_millis(IDLE * 1500)).await;
                f.frozen.store(true, Ordering::Relaxed);
                std::time::Instant::now()
            })
        };
        let started = std::time::Instant::now();
        let c_a = claims.remove("slow-a").unwrap();
        let c_b = claims.remove("slow-b").unwrap();
        let c_fs = claims.remove("frozen-start").unwrap();
        let c_fm = claims.remove("frozen-mid").unwrap();
        // A frozen build that is never cancelled would hang here; bound the
        // whole scenario so a regression fails fast instead.
        let (a, b, fs, fm) = tokio::time::timeout(Duration::from_secs(60), async {
            tokio::join!(
                run("slow-a", c_a, slow_a.clone()),
                run("slow-b", c_b, slow_b.clone()),
                run("frozen-start", c_fs, frozen_start.clone()),
                run("frozen-mid", c_fm, frozen_mid.clone()),
            )
        })
        .await
        .expect("a frozen preparation was never cancelled: watchdogs are not isolated");
        let froze_at = freezer.await.unwrap();
        let idle = Duration::from_secs(IDLE);

        // Alive pair: finished, each past the idle window, with real IO.
        for (name, (outcome, elapsed, ops, _)) in [("slow-a", &a), ("slow-b", &b)] {
            assert_eq!(
                *outcome,
                Ok("prepared"),
                "{name} was cancelled: {outcome:?}"
            );
            assert!(
                *elapsed > idle,
                "{name} finished in {elapsed:?}, inside one idle window; vacuous"
            );
            assert!(*ops >= 3, "{name} saw {ops} ops; shim not intercepting");
        }
        assert!(
            b.1 > a.1,
            "the slower build must take longer (a={:?}, b={:?}); else rates are not real",
            a.1,
            b.1
        );
        // Frozen from the start: cancelled in [IDLE, IDLE+4) from test start.
        assert_eq!(
            fs.0,
            Err("maintenance preparation made no progress".to_string())
        );
        assert!(
            fs.1 >= idle && fs.1 < idle + Duration::from_secs(4),
            "frozen-start at {:?}",
            fs.1
        );
        // Frozen midway: cancelled in [IDLE, IDLE+4) from *its own* freeze,
        // not from the start and not from a neighbour's progress.
        assert_eq!(
            fm.0,
            Err("maintenance preparation made no progress".to_string())
        );
        let since_freeze = (started + fm.1).saturating_duration_since(froze_at);
        assert!(
            since_freeze >= idle - Duration::from_millis(500)
                && since_freeze < idle + Duration::from_secs(4),
            "frozen-mid cancelled {since_freeze:?} after its freeze (total {:?})",
            fm.1
        );
        assert!(
            fm.2 >= 2,
            "frozen-mid should have made progress before freezing: {} ops",
            fm.2
        );
        // And the alive builds outlived both cancellations.
        assert!(
            a.1 > fs.1 && b.1 > fs.1,
            "alive builds ended before the frozen one was cancelled"
        );
        for (claim, ok) in [(a.3, true), (b.3, true), (fs.3, false), (fm.3, false)] {
            let result = if ok {
                Ok("prepared".to_string())
            } else {
                Err("stalled".to_string())
            };
            state.task_store.finish(claim, result).await.unwrap();
        }
    }

    /// Review finding 6 on #340: prove the watchdog on a *real* index build
    /// with real storage behaviour, not hand-placed checkpoints.
    ///
    /// (a) Throttled IO: every data/index operation sleeps longer than the
    ///     idle timeout would allow between manual checkpoints, yet because
    ///     each completed operation is progress, the build runs past the idle
    ///     timeout and finishes.
    /// (b) Frozen IO: the same build with storage parked part-way is cancelled
    ///     by the watchdog with the stall error, within [IDLE, IDLE + 4).
    /// (c) Isolation: a second, healthy preparation on another table running
    ///     concurrently with (b) is not cancelled and does not keep (b) alive.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn real_index_build_survives_slow_io_and_is_cancelled_when_frozen() {
        use lance_context_core::merge_write_scope::MergeWriteScope;
        use lance_context_core::preparation_io::test_support::{Throttle, ThrottleWrapper};
        const IDLE: u64 = 3;
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        // Plain local paths take Lance's direct file IO and bypass object-store
        // wrappers; progress there comes from the io_tracker. The
        // `file-object-store` scheme drives the same directory through the
        // ObjectStore API, so the shim and the progress wrapper see every
        // data/index operation exactly as they would on a cloud store, which
        // is the path this test is about.
        cfg.data_dir = format!("file-object-store://{}", dir.path().display());
        cfg.maintenance.index_prepare_targets = vec!["*".into()];
        cfg.maintenance.maintenance_idle_timeout_secs = IDLE;
        cfg.merge_rollout.owned_targets = vec!["slow".into(), "frozen".into(), "healthy".into()];
        let state = MasterState::new(cfg).await.unwrap();
        // Enough rows to force several data-file operations during the build.
        for target in ["slow", "frozen", "healthy"] {
            let mut writer = RolloutStore::open(&state.rollout_uri(target))
                .await
                .unwrap();
            let records: Vec<_> = (0..64)
                .map(|i| rollout_record(&format!("{target}-{i}")))
                .collect();
            writer.add(&records).await.unwrap();
            writer.cleanup_own_shard().await.unwrap();
        }
        let claim_for = |state: Arc<MasterState>, target: &'static str| async move {
            enqueue(&state, TaskKind::IndexId, target).await.unwrap();
            let claim = state
                .task_store
                .claim_next_of_kinds(TaskKinds::GENERAL.without_compact())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(claim.task.target, target);
            assert!(claim.preparing_maintenance());
            claim
        };
        let prepare =
            |state: Arc<MasterState>, scope: Arc<MergeWriteScope>, target: &'static str| {
                let uri = state.rollout_uri(target);
                async move {
                    scope
                        .run(async {
                            let store = RolloutStore::open_existing_with_options(
                                &uri,
                                state.rollout_store_options(),
                            )
                            .await
                            .map_err(|e| e.to_string())?;
                            store
                                .prepare_id_key_index()
                                .await
                                .map(|_| "prepared")
                                .map_err(|e| e.to_string())
                        })
                        .await
                }
            };

        // (a) Throttled: 1.2 s per data-file op, idle timeout 3 s. The build
        // must take longer than IDLE in total and still complete.
        let claim = claim_for(state.clone(), "slow").await;
        let throttle = Throttle::new(Duration::from_millis(1200));
        let scope = MergeWriteScope::with_preparation_authorizer_and_io_shim(
            Arc::new(PreparationOnly),
            Arc::new(ThrottleWrapper(throttle.clone())),
        );
        let began = std::time::Instant::now();
        let outcome = tokio::select! {
            done = prepare(state.clone(), scope.clone(), "slow") => done,
            error = watch_maintenance_preparation(&state, &claim, &scope) => Err(error),
        };
        let elapsed = began.elapsed();
        let ops = throttle.ops.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            ops >= 3,
            "shim did not intercept data IO (ops={ops}); test is vacuous"
        );
        assert_eq!(
            outcome,
            Ok("prepared"),
            "slow-but-alive real build was cancelled"
        );
        assert!(
            elapsed > Duration::from_secs(IDLE),
            "build finished in {elapsed:?}; did not outlive the idle timeout, test is vacuous"
        );
        state
            .task_store
            .finish(claim, Ok("a".into()))
            .await
            .unwrap();

        // (b) + (c): freeze "frozen" after its first data op; run "healthy"
        // concurrently with no throttle. Only "frozen" is cancelled.
        let frozen_claim = claim_for(state.clone(), "frozen").await;
        let healthy_claim = claim_for(state.clone(), "healthy").await;
        let throttle = Throttle::new(Duration::ZERO);
        throttle
            .frozen
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let frozen_scope = MergeWriteScope::with_preparation_authorizer_and_io_shim(
            Arc::new(PreparationOnly),
            Arc::new(ThrottleWrapper(throttle.clone())),
        );
        let healthy_scope = MergeWriteScope::with_preparation_authorizer(Arc::new(PreparationOnly));
        let began = std::time::Instant::now();
        let frozen_run = async {
            tokio::select! {
                done = prepare(state.clone(), frozen_scope.clone(), "frozen") => done,
                error = watch_maintenance_preparation(&state, &frozen_claim, &frozen_scope) => Err(error),
            }
        };
        let healthy_run = async {
            // Give the healthy build a slow start so it overlaps the frozen
            // one's stall window rather than finishing instantly.
            tokio::time::sleep(Duration::from_millis(500)).await;
            tokio::select! {
                done = prepare(state.clone(), healthy_scope.clone(), "healthy") => done,
                error = watch_maintenance_preparation(&state, &healthy_claim, &healthy_scope) => Err(error),
            }
        };
        let (frozen_outcome, healthy_outcome) = tokio::join!(frozen_run, healthy_run);
        let elapsed = began.elapsed();
        assert_eq!(
            frozen_outcome,
            Err("maintenance preparation made no progress".to_string())
        );
        assert!(
            elapsed >= Duration::from_secs(IDLE) && elapsed < Duration::from_secs(IDLE + 4),
            "frozen build cancelled after {elapsed:?}"
        );
        assert_eq!(
            healthy_outcome,
            Ok("prepared"),
            "healthy build was collateral damage"
        );
        assert!(
            throttle.ops.load(std::sync::atomic::Ordering::Relaxed) >= 1,
            "frozen shim never saw IO; test is vacuous"
        );
        throttle
            .frozen
            .store(false, std::sync::atomic::Ordering::Relaxed);
        state
            .task_store
            .finish(frozen_claim, Err("stalled".into()))
            .await
            .unwrap();
        state
            .task_store
            .finish(healthy_claim, Ok("h".into()))
            .await
            .unwrap();
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn prepared_index_task_runs_with_fenced_publication() {
        for kind in [
            lance_context_core::KeyIndexType::Btree,
            lance_context_core::KeyIndexType::Zonemap,
        ] {
            let dir = TempDir::new().unwrap();
            let mut cfg = config(&dir);
            cfg.maintenance.index_prepare_targets = vec!["exp".into()];
            cfg.merge_rollout.owned_targets = vec!["exp".into()];
            cfg.key_index_type = kind;
            let state = MasterState::new(cfg).await.unwrap();
            let uri = state.rollout_uri("exp");
            let mut writer = RolloutStore::open(&uri).await.unwrap();
            writer.add(&[rollout_record("seed")]).await.unwrap();
            writer.cleanup_own_shard().await.unwrap();
            let task = enqueue(&state, TaskKind::IndexId, "exp").await.unwrap();
            let claim = state
                .task_store
                .claim_next_of_kinds(TaskKinds::GENERAL.without_compact())
                .await
                .unwrap()
                .unwrap();
            assert!(claim.preparing_maintenance());
            run_task(&state, claim, TaskClaimTiming::default()).await;
            let status = state.task_store.get(&task.id).await.unwrap().unwrap();
            assert_eq!(status.state, TaskState::Done, "{status:?}");
            assert_eq!(
                status.detail,
                Some(format!(
                    "maintained {} key index on id and existing BTree indexes (prepared outside write lock)",
                    kind.as_str()
                ))
            );
            assert!(state
                .task_store
                .merge_coordinator()
                .get("exp")
                .await
                .unwrap()
                .is_none());
        }
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn resident_merge_waiting_for_memory_keeps_general_tasks_running() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.append.rollout_append_local = true;
        cfg.append.rollout_append_targets = vec!["exp".into()];
        cfg.catchup.shards = vec!["historical".into()];
        cfg.merge_wal_concurrency = 1;
        cfg.task_concurrency = 1;
        let state = MasterState::new(cfg).await.unwrap();
        let hot = RolloutStore::open_with_options(
            &state.rollout_uri("exp"),
            lance_context_core::RolloutStoreOptions {
                shard_id: Some("historical".into()),
                merge_after_generations: Some(0),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        hot.add(&[rollout_record("hot-row")]).await.unwrap();
        hot.flush().await.unwrap();
        let mut cold = RolloutStore::open(&state.rollout_uri("other"))
            .await
            .unwrap();
        cold.add(&[rollout_record("cold-row")]).await.unwrap();
        cold.cleanup_own_shard().await.unwrap();
        let budget = state.local_append.as_ref().unwrap().budget.clone();
        let held = budget.reserve(budget.limit()).await;
        let merge = enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        let controller = crate::demand_controller::spawn(&state);
        let merge_poller = spawn_pool_poller(
            state.clone(),
            Arc::new(Semaphore::new(1)),
            TaskKinds::MERGE_WAL,
            false,
        );
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if state
                    .task_store
                    .get(&merge.id)
                    .await
                    .unwrap()
                    .unwrap()
                    .state
                    == TaskState::Running
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();
        let index = enqueue(&state, TaskKind::IndexId, "other").await.unwrap();
        let general = spawn_pool_poller(
            state.clone(),
            Arc::new(Semaphore::new(1)),
            TaskKinds::GENERAL.without_compact(),
            false,
        );
        let indexed = await_terminal(&state, &index.id).await;
        assert_eq!(indexed.state, TaskState::Done, "{indexed:?}");
        assert_eq!(
            state
                .task_store
                .get(&merge.id)
                .await
                .unwrap()
                .unwrap()
                .state,
            TaskState::Running
        );
        drop(held);
        let merged = await_terminal(&state, &merge.id).await;
        assert_eq!(merged.state, TaskState::Done, "{merged:?}");
        assert_eq!(budget.reserved(), 0);
        assert_eq!(
            lance::Dataset::open(&state.rollout_uri("exp"))
                .await
                .unwrap()
                .count_rows(None)
                .await
                .unwrap(),
            1
        );
        merge_poller.abort();
        general.abort();
        controller.abort();
    }

    /// Enqueuing the same experiment twice while queued de-dupes to one task.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn enqueue_dedupes_queued_compactions() {
        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        // Do NOT spawn the dispatcher, so the first task stays Queued.
        let a = enqueue(&state, TaskKind::Compact, "x").await.unwrap();
        let b = enqueue(&state, TaskKind::Compact, "x").await.unwrap();
        assert_eq!(a.id, b.id, "second enqueue returns the same task");
        assert_eq!(state.task_store.list().await.unwrap().len(), 1);
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn wal_claim_targets_apply_to_shared_merge_and_resident_pools() {
        for (merge_concurrency, resident) in [(0, false), (2, false), (2, true)] {
            let dir = TempDir::new().unwrap();
            let mut cfg = config(&dir);
            cfg.maintenance.wal_claim_targets = vec!["hot".into()];
            cfg.merge_wal_concurrency = merge_concurrency;
            if resident {
                cfg.local_merge.master_local_merge_targets = vec!["excluded".into()];
                cfg.merge_rollout.owned_targets = vec!["excluded".into()];
                cfg.catchup.shards = vec!["writer".into()];
                cfg.catchup.slice_secs = 2;
                cfg.catchup.merge_max_bytes = 1024 * 1024;
            }
            let mut peer_cfg = cfg.clone();
            peer_cfg.maintenance.wal_claim_targets.clear();
            let state = MasterState::new(cfg).await.unwrap();
            let mut store = RolloutStore::open(&state.rollout_uri("outside"))
                .await
                .unwrap();
            store.add(&[rollout_record("row")]).await.unwrap();
            store.cleanup_own_shard().await.unwrap();
            let excluded = enqueue(&state, TaskKind::MergeWal, "excluded")
                .await
                .unwrap();
            let hot = enqueue(&state, TaskKind::MergeWal, "hot").await.unwrap();
            let compact = enqueue(&state, TaskKind::Compact, "outside").await.unwrap();
            let scheduler = spawn_scheduler(&state);
            let selected = await_terminal(&state, &hot.id).await;
            assert_eq!(selected.state, TaskState::Failed);
            assert!(selected.error.unwrap().contains("worker endpoints"));
            assert_eq!(
                await_terminal(&state, &compact.id).await.state,
                TaskState::Done
            );
            tokio::time::sleep(Duration::from_millis(1100)).await;
            state.admission.begin_drain();
            tokio::time::timeout(Duration::from_secs(10), state.admission.wait_drained())
                .await
                .unwrap();
            scheduler.abort();
            let queued = state.task_store.get(&excluded.id).await.unwrap().unwrap();
            assert_eq!(queued.state, TaskState::Queued);
            assert!(queued.started_at.is_none());
            let peer = crate::task_store::TaskStore::open(&peer_cfg).await.unwrap();
            let claim = peer
                .claim_next_of_kinds(TaskKinds::MERGE_WAL)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(claim.task.id, excluded.id);
            peer.finish(claim, Ok("peer accepted".into()))
                .await
                .unwrap();
        }
    }

    /// WAL-only masters never take maintenance ownership, including with the
    /// shared-pool fallback and a separate resident merge lane.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn disabled_maintenance_claims_preserve_wal_and_peer_admission() {
        for (merge_concurrency, resident, claim_merges) in [
            (0, false, true),
            (2, false, true),
            (1, true, true),
            (2, true, true),
            (2, true, false),
        ] {
            let dir = TempDir::new().unwrap();
            let mut cfg = config(&dir);
            cfg.maintenance.claim_maintenance_tasks = false;
            cfg.maintenance.claim_wal_merges = claim_merges;
            cfg.merge_wal_concurrency = merge_concurrency;
            if resident {
                cfg.local_merge.master_local_merge_targets = vec!["exp".into()];
                cfg.merge_rollout.owned_targets = vec!["exp".into()];
                cfg.catchup.shards = vec!["writer".into()];
                cfg.catchup.slice_secs = 2;
                cfg.catchup.merge_max_bytes = 1024 * 1024;
            }
            let state = MasterState::new(cfg).await.unwrap();
            if resident {
                let writer = RolloutStore::open_with_options(
                    &state.rollout_uri("exp"),
                    lance_context_core::RolloutStoreOptions {
                        shard_id: Some("writer".into()),
                        merge_after_generations: Some(0),
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
                writer.add(&[rollout_record("row")]).await.unwrap();
                writer.flush().await.unwrap();
            }
            let mut maintenance = Vec::new();
            for kind in [TaskKind::Compact, TaskKind::IndexId, TaskKind::Repair] {
                maintenance.push(enqueue(&state, kind, "other").await.unwrap());
            }
            let merge = enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
            let scheduler = spawn_scheduler(&state);
            if claim_merges {
                let terminal = await_terminal(&state, &merge.id).await;
                if resident {
                    assert_eq!(terminal.state, TaskState::Done, "{terminal:?}");
                    assert!(terminal.detail.unwrap().contains("reclaimed 1 generations"));
                    assert_eq!(
                        lance::Dataset::open(&state.rollout_uri("exp"))
                            .await
                            .unwrap()
                            .count_rows(None)
                            .await
                            .unwrap(),
                        1
                    );
                } else {
                    assert_eq!(terminal.state, TaskState::Failed);
                    assert!(terminal.error.unwrap().contains("worker endpoints"));
                }
            }
            tokio::time::sleep(Duration::from_millis(1100)).await;
            state.admission.begin_drain();
            tokio::time::timeout(Duration::from_secs(10), state.admission.wait_drained())
                .await
                .unwrap();
            scheduler.abort();
            let _ = scheduler.await;
            for task in &maintenance {
                let queued = state.task_store.get(&task.id).await.unwrap().unwrap();
                assert_eq!(queued.state, TaskState::Queued, "{queued:?}");
                assert!(queued.started_at.is_none());
            }
            if !claim_merges {
                let queued = state.task_store.get(&merge.id).await.unwrap().unwrap();
                assert_eq!(queued.state, TaskState::Queued);
                assert!(queued.started_at.is_none());
            }
            // The switch is local dispatch policy. Every maintenance task is
            // still claimable by an enabled peer, without a reset or reenqueue.
            for _ in &maintenance {
                let claim = state
                    .task_store
                    .claim_next_of_kinds(TaskKinds::GENERAL)
                    .await
                    .unwrap()
                    .unwrap();
                assert!(maintenance.iter().any(|task| task.id == claim.task.id));
                state
                    .task_store
                    .finish(claim, Ok("peer accepted".into()))
                    .await
                    .unwrap();
            }
        }
    }

    /// Maintenance-only masters leave merge tasks available to their peers.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn disabled_merge_claims_preserve_maintenance_and_other_executor_admission() {
        // Cover the general-pool fallback, dedicated RPC pool and resident
        // pool. A zero concurrency budget alone used to claim MergeWal too.
        for (merge_concurrency, resident) in [(0, false), (2, false), (2, true)] {
            let dir = TempDir::new().unwrap();
            let mut cfg = config(&dir);
            cfg.maintenance.claim_wal_merges = false;
            cfg.merge_wal_concurrency = merge_concurrency;
            if resident {
                cfg.local_merge.master_local_merge_targets = vec!["exp".into()];
                cfg.catchup.shards = vec!["writer".into()];
                cfg.catchup.slice_secs = 2;
                cfg.catchup.merge_max_bytes = 1024 * 1024;
            }
            let state = MasterState::new(cfg).await.unwrap();
            for name in ["exp", "other"] {
                let mut store = RolloutStore::open(&state.rollout_uri(name)).await.unwrap();
                store.add(&[rollout_record("row")]).await.unwrap();
                store.cleanup_own_shard().await.unwrap();
            }
            let merge = enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
            let compact = enqueue(&state, TaskKind::Compact, "exp").await.unwrap();
            let index = enqueue(&state, TaskKind::IndexId, "other").await.unwrap();
            let scheduler = spawn_scheduler(&state);
            for task in [&compact, &index] {
                let terminal = await_terminal(&state, &task.id).await;
                assert_eq!(terminal.state, TaskState::Done, "{terminal:?}");
            }
            // Observe more than one poll interval, then close admission and
            // join admitted work before checking the durable claim state.
            tokio::time::sleep(Duration::from_millis(1100)).await;
            state.admission.begin_drain();
            tokio::time::timeout(Duration::from_secs(10), state.admission.wait_drained())
                .await
                .unwrap();
            scheduler.abort();
            let queued = state.task_store.get(&merge.id).await.unwrap().unwrap();
            assert_eq!(queued.state, TaskState::Queued, "{queued:?}");
            assert!(
                queued.started_at.is_none(),
                "disabled executor claimed merge"
            );
            // The task and its target remain available to an enabled peer;
            // the setting is local dispatch policy, not a global queue pause.
            let peer = state
                .task_store
                .claim_next_of_kinds(TaskKinds::MERGE_WAL)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(peer.task.id, merge.id);
            state
                .task_store
                .finish(peer, Ok("peer accepted".into()))
                .await
                .unwrap();
        }
    }

    /// A MergeWal task with no configured endpoints fails fast with a clear msg.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn merge_wal_without_endpoints_fails() {
        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        let worker = spawn_scheduler(&state);
        let rec = enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        let status = await_terminal(&state, &rec.id).await;
        assert_eq!(status.state, TaskState::Failed);
        assert!(status.error.unwrap().contains("worker endpoints"));
        worker.abort();
    }

    fn legacy_stub(app: axum::Router) -> axum::Router {
        app.route("/api/v1/internal/merge-executor", axum::routing::get(|| async {
            axum::Json(serde_json::json!({"protocol":2,"instance":"legacy","timeout_secs":600,
                "queue_timeout_secs":600,"idle_timeout_secs":600,"progress_protocol":1,"owned_targets":[]}))
        }))
    }

    /// Wrap test workers in the production ownership wire protocol, preserving
    /// their individual route assertions and injected delays/errors.
    async fn owned_stub(app: axum::Router, cfg: &MasterConfig) -> axum::Router {
        use axum::{
            routing::{get, post},
            Json,
        };
        use lance_context_merge::{Coordinator, Execution};
        use tower::ServiceExt;
        let client = etcd_client::Client::connect(cfg.etcd.etcd_endpoints.clone(), None)
            .await
            .unwrap();
        let coordinator = Coordinator::new(client, cfg.etcd.etcd_prefix.clone());
        let owned_targets = cfg.merge_rollout.owned_targets.clone();
        axum::Router::new()
            .route(
                "/api/v1/internal/merge-executor",
                get(move || {
                    let owned_targets = owned_targets.clone();
                    async move { Json(serde_json::json!({"protocol":2,"instance":"stub","timeout_secs":600,"queue_timeout_secs":600,"idle_timeout_secs":600,"progress_protocol":1,"owned_targets":owned_targets})) }
                }),
            )
            .route(
                "/api/v1/internal/merge-executor/start",
                post(move |Json(execution): Json<Execution>| {
                    let coordinator = coordinator.clone();
                    let app = app.clone();
                    async move {
                        let running = coordinator.start(&execution).await.unwrap().unwrap();
                        tokio::spawn(async move {
                            let path = match execution.target.strip_prefix("generic:") {
                                Some(name) => format!("/api/v1/generic/{name}/merge-wal"),
                                None => format!("/api/v1/internal/merge-wal/{}", execution.target),
                            };
                            let response = app
                                .oneshot(
                                    axum::http::Request::post(path)
                                        .body(axum::body::Body::empty())
                                        .unwrap(),
                                )
                                .await
                                .unwrap();
                            let status = response.status();
                            let body = axum::body::to_bytes(response.into_body(), 65536)
                                .await
                                .unwrap();
                            let outcome = if status.is_success() {
                                Ok(serde_json::from_slice::<serde_json::Value>(&body).unwrap()
                                    ["reclaimed"]
                                    .as_u64()
                                    .unwrap() as usize)
                            } else if status == axum::http::StatusCode::NOT_FOUND {
                                Ok(0)
                            } else {
                                Err(format!("HTTP {status}: {}", String::from_utf8_lossy(&body)))
                            };
                            assert!(coordinator.finish(&running, outcome).await.unwrap());
                        });
                        axum::http::StatusCode::ACCEPTED
                    }
                }),
            )
    }

    #[tokio::test]
    #[ignore = "requires isolated local ETCD_TEST_ENDPOINTS"]
    async fn legacy_response_wait_preserves_dependencies_and_frees_the_only_slot() {
        use axum::{extract::Path, routing::post, Json, Router};
        let endpoint = std::env::var("ETCD_TEST_ENDPOINTS").unwrap();
        assert!(
            endpoint.starts_with("http://127.0.0.1:") || endpoint.starts_with("http://localhost:")
        );
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let app = Router::new().route(
            "/api/v1/internal/merge-wal/{name}",
            post({
                let started = started.clone();
                let release = release.clone();
                move |Path(name): Path<String>| {
                    let started = started.clone();
                    let release = release.clone();
                    async move {
                        if name == "slow" {
                            started.notify_one();
                            release.notified().await;
                        }
                        Json(serde_json::json!({"reclaimed": 3}))
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.merge_rollout.owned_targets.clear();
        cfg.merge_wal_concurrency = 1;
        cfg.legacy_merge_foreground_secs = 1;
        cfg.legacy_merge_wait_concurrency = 2;
        cfg.worker_endpoints = vec![format!("http://{}", listener.local_addr().unwrap())];
        let app = legacy_stub(app);
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let state = MasterState::new(cfg).await.unwrap();
        let slow = enqueue(&state, TaskKind::MergeWal, "slow").await.unwrap();
        let pool = Arc::new(Semaphore::new(1));
        let controller = crate::demand_controller::spawn(&state);
        let poller = spawn_pool_poller(state.clone(), pool.clone(), TaskKinds::MERGE_WAL, false);
        tokio::time::timeout(Duration::from_secs(5), started.notified())
            .await
            .unwrap();
        let dependent = enqueue_with_deps(
            &state,
            TaskKind::MergeWal,
            "dependent",
            vec![slow.id.clone()],
        )
        .await
        .unwrap();
        let fast = enqueue(&state, TaskKind::MergeWal, "fast").await.unwrap();
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if state.task_store.get(&fast.id).await.unwrap().unwrap().state == TaskState::Done {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .expect("another table must complete before the slow response is released");
        let coordinator = state.task_store.merge_coordinator();
        assert_eq!(
            coordinator.get("slow").await.unwrap().unwrap().phase,
            lance_context_merge::Phase::Running
        );
        assert_eq!(
            state.task_store.get(&slow.id).await.unwrap().unwrap().state,
            TaskState::Running
        );
        assert_eq!(
            state
                .task_store
                .get(&dependent.id)
                .await
                .unwrap()
                .unwrap()
                .state,
            TaskState::Queued
        );
        assert!(state.admission.status().active_operations > 0);
        // Make the idle reservation deterministic: the only free slot is
        // advertised while the next queued task still depends on this response.
        tokio::time::timeout(Duration::from_secs(5), async {
            while !state
                .admission
                .status()
                .operations
                .values()
                .any(|op| op.phase == "waiting_for_offer")
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(pool.available_permits(), 0);
        release.notify_one();
        tokio::time::timeout(Duration::from_secs(10), async {
            while state
                .task_store
                .get(&dependent.id)
                .await
                .unwrap()
                .unwrap()
                .state
                != TaskState::Done
            {
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .expect("dependent work must wait for, and then follow, the original merge task");
        assert_eq!(
            state.task_store.get(&slow.id).await.unwrap().unwrap().state,
            TaskState::Done
        );
        assert!(coordinator.get("slow").await.unwrap().is_none());
        state.admission.begin_drain();
        tokio::time::timeout(Duration::from_secs(5), state.admission.wait_drained())
            .await
            .unwrap();
        assert_eq!(pool.available_permits(), 1);
        poller.abort();
        let _ = poller.await;
        controller.abort();
        server.abort();
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn executor_drain_does_not_start_another_worker_in_same_fanout() {
        fanout_drain_continues_on_successor(true).await;
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn executor_drain_stops_durable_legacy_fanout_and_continues_on_successor() {
        fanout_drain_continues_on_successor(false).await;
    }

    async fn fanout_drain_continues_on_successor(owned: bool) {
        use axum::{routing::post, Json, Router};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(Semaphore::new(0));
        let second_calls = Arc::new(AtomicUsize::new(0));
        let first = Router::new().route(
            "/api/v1/internal/merge-wal/{name}",
            post({
                let started = started.clone();
                let release = release.clone();
                move || {
                    let started = started.clone();
                    let release = release.clone();
                    async move {
                        started.notify_one();
                        release.acquire().await.unwrap().forget();
                        Json(serde_json::json!({"reclaimed": 3}))
                    }
                }
            }),
        );
        let second = Router::new().route(
            "/api/v1/internal/merge-wal/{name}",
            post({
                let calls = second_calls.clone();
                move || {
                    calls.fetch_add(1, Ordering::SeqCst);
                    async { Json(serde_json::json!({"reclaimed": 5})) }
                }
            }),
        );
        let first_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let second_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.merge_wal_concurrency = 1;
        if !owned {
            cfg.merge_rollout.owned_targets.clear();
            cfg.merge_wal_interval_secs = 3600;
        }
        cfg.worker_endpoints = vec![
            format!("http://{}", first_listener.local_addr().unwrap()),
            format!("http://{}", second_listener.local_addr().unwrap()),
        ];
        let first = owned_stub(first.clone(), &cfg).await.merge(first);
        let second = owned_stub(second.clone(), &cfg).await.merge(second);
        let first_server = tokio::spawn(async move {
            axum::serve(first_listener, first).await.unwrap();
        });
        let second_server = tokio::spawn(async move {
            axum::serve(second_listener, second).await.unwrap();
        });
        let state = MasterState::new(cfg.clone()).await.unwrap();
        let scheduler = spawn_scheduler(&state);
        let current = enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        tokio::time::timeout(Duration::from_secs(10), started.notified())
            .await
            .unwrap();
        state.admission.begin_drain();
        release.add_permits(1);
        tokio::time::timeout(Duration::from_secs(10), state.admission.wait_drained())
            .await
            .unwrap();
        let task = state.task_store.get(&current.id).await.unwrap().unwrap();
        let demand = state
            .task_store
            .merge_coordinator()
            .get_merge_request("exp")
            .await
            .unwrap();
        let before_successor = second_calls.load(Ordering::SeqCst);
        // Enqueue from the persisted hint using the same canonical admission
        // used by the periodic recovery scan; no new manual merge task.
        let other = MasterState::new(cfg).await.unwrap();
        let coordinator = other.task_store.merge_coordinator();
        let continuation = if let Some(ref demand) = demand {
            enqueue_merge_request(&other, &coordinator, demand)
                .await
                .unwrap();
            other
                .task_store
                .get_active_id(TaskKind::MergeWal, "exp")
                .await
                .unwrap()
        } else {
            None
        };
        release.add_permits(1);
        let successor = spawn_scheduler(&other);
        let terminal = match continuation.as_ref() {
            Some(id) => Some(await_terminal(&other, id).await),
            None => None,
        };
        other.admission.begin_drain();
        tokio::time::timeout(Duration::from_secs(10), other.admission.wait_drained())
            .await
            .unwrap();
        for handle in [scheduler, successor, first_server, second_server] {
            handle.abort();
            let _ = handle.await;
        }
        assert_eq!(
            before_successor, 0,
            "draining must finish the admitted worker without starting the next worker"
        );
        assert_eq!(task.state, TaskState::Done);
        let detail = task.detail.unwrap();
        assert!(detail.contains("merged 3 generations across 1/2 workers"));
        assert!(detail.contains("durable continuation requested"));
        assert_eq!(terminal.unwrap().state, TaskState::Done);
        assert_eq!(second_calls.load(Ordering::SeqCst), 1);
        assert!(coordinator
            .get_merge_request("exp")
            .await
            .unwrap()
            .is_none());
        assert!(coordinator.get("exp").await.unwrap().is_none());
        assert!(
            demand.is_some(),
            "unvisited workers need durable continuation demand"
        );
    }

    #[tokio::test]
    #[ignore = "requires isolated local ETCD_TEST_ENDPOINTS"]
    async fn executor_drain_finishes_current_merge_and_leaves_queue_for_other_master() {
        use axum::{routing::post, Json, Router};
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(Semaphore::new(0));
        let app = Router::new().route(
            "/api/v1/internal/merge-wal/{name}",
            post({
                let started = started.clone();
                let release = release.clone();
                move || {
                    let started = started.clone();
                    let release = release.clone();
                    async move {
                        started.notify_one();
                        release.acquire().await.unwrap().forget();
                        Json(serde_json::json!({"reclaimed": 3}))
                    }
                }
            }),
        );
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.merge_wal_concurrency = 1;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        cfg.worker_endpoints = vec![format!("http://{}", listener.local_addr().unwrap())];
        let app = owned_stub(app, &cfg).await;
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let state = MasterState::new(cfg.clone()).await.unwrap();
        let worker = spawn_scheduler(&state);
        let current = enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        tokio::time::timeout(Duration::from_secs(10), started.notified())
            .await
            .unwrap();
        use tower::ServiceExt;
        let api = crate::routes::api_router().with_state(state.clone());
        let request = |id: &str| {
            axum::http::Request::builder()
                .method("POST")
                .uri("/executor/drain")
                .header("content-type", "application/json")
                .body(axum::body::Body::from(
                    serde_json::json!({"executor_id":id}).to_string(),
                ))
                .unwrap()
        };
        let wrong = api
            .clone()
            .oneshot(request("previous-process"))
            .await
            .unwrap();
        assert_eq!(wrong.status(), axum::http::StatusCode::CONFLICT);
        assert!(state.admission.status().accepting);
        let id = state.admission.status().executor_id;
        let response = api.oneshot(request(&id)).await.unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let draining = state.admission.status();
        assert!(!draining.accepting);
        assert!(draining.active_operations > 0);
        assert_eq!(draining.active_operations, draining.operations.len());
        let admitted = draining
            .operations
            .values()
            .find(|operation| operation.task_id.as_deref() == Some(current.id.as_str()))
            .expect("running merge must identify its durable task");
        assert_eq!(admitted.target.as_deref(), Some("exp"));
        assert_eq!(admitted.kind, "merge");
        assert_eq!(admitted.phase, "running");
        assert!(admitted.progress.is_none(), "no fabricated merge progress");
        let next = enqueue(&state, TaskKind::MergeWal, "exp-1").await.unwrap();
        release.add_permits(2);
        tokio::time::timeout(Duration::from_secs(10), state.admission.wait_drained())
            .await
            .unwrap();
        assert_eq!(
            state
                .task_store
                .get(&current.id)
                .await
                .unwrap()
                .unwrap()
                .state,
            TaskState::Done
        );
        assert_eq!(
            state.task_store.get(&next.id).await.unwrap().unwrap().state,
            TaskState::Queued
        );
        assert!(state.admission.try_admit().is_none());
        assert!(crate::scanner::scan_once(&state).await.is_err());

        let other = MasterState::new(cfg).await.unwrap();
        let other_worker = spawn_scheduler(&other);
        assert_eq!(
            await_terminal(&other, &next.id).await.state,
            TaskState::Done
        );
        assert!(state.admission.status().drained());
        worker.abort();
        other_worker.abort();
        server.abort();
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn reserved_resident_merge_finishes_while_legacy_pool_is_saturated() {
        use axum::{routing::post, Json, Router};
        use lance_context_core::{RolloutStore, RolloutStoreOptions};
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(Semaphore::new(0));
        let app = Router::new().route(
            "/api/v1/internal/merge-wal/{name}",
            post({
                let started = started.clone();
                let release = release.clone();
                move || {
                    let started = started.clone();
                    let release = release.clone();
                    async move {
                        started.notify_one();
                        release.acquire().await.unwrap().forget();
                        Json(serde_json::json!({"reclaimed": 1}))
                    }
                }
            }),
        );
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.merge_wal_concurrency = 1;
        cfg.append.rollout_append_local = true;
        cfg.append.rollout_append_targets = vec!["exp".into()];
        cfg.catchup.shards = vec!["writer".into()];
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        cfg.worker_endpoints = vec![format!("http://{}", listener.local_addr().unwrap())];
        let app = legacy_stub(app);
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let state = MasterState::new(cfg).await.unwrap();
        let writer = RolloutStore::open_with_options(
            &state.rollout_uri("exp"),
            RolloutStoreOptions {
                shard_id: Some("writer".into()),
                merge_after_generations: Some(0),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let dto = serde_json::from_value(serde_json::json!({
            "id":"one", "rollout_id":"r", "content":"test"
        }))
        .unwrap();
        writer
            .add(&[lance_context_core::rollout_record_from_add_request(&dto)])
            .await
            .unwrap();
        writer.flush().await.unwrap();
        let legacy = enqueue(&state, TaskKind::MergeWal, "legacy-blocked")
            .await
            .unwrap();
        let scheduler = spawn_scheduler(&state);
        tokio::time::timeout(Duration::from_secs(10), started.notified())
            .await
            .unwrap();
        let queued = enqueue(&state, TaskKind::MergeWal, "legacy-queued")
            .await
            .unwrap();
        let resident = enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        let result = await_terminal(&state, &resident.id).await;
        assert_eq!(result.state, TaskState::Done, "{:?}", result.error);
        assert_eq!(writer.pending_wal_generations().await.unwrap(), 0);
        let reader = lance::Dataset::open(&state.rollout_uri("exp"))
            .await
            .unwrap();
        assert_eq!(reader.count_rows(None).await.unwrap(), 1);
        assert_eq!(
            state
                .task_store
                .get(&legacy.id)
                .await
                .unwrap()
                .unwrap()
                .state,
            TaskState::Running
        );
        assert_eq!(
            state
                .task_store
                .get(&queued.id)
                .await
                .unwrap()
                .unwrap()
                .state,
            TaskState::Queued
        );
        // The reserved poller obeys the same joined admission drain.
        state.admission.begin_drain();
        release.add_permits(1);
        tokio::time::timeout(Duration::from_secs(10), state.admission.wait_drained())
            .await
            .unwrap();
        assert_eq!(
            state
                .task_store
                .get(&queued.id)
                .await
                .unwrap()
                .unwrap()
                .state,
            TaskState::Queued
        );
        scheduler.abort();
        server.abort();
    }

    /// MergeWal fans out to every configured worker endpoint and sums the
    /// reclaimed counts. Uses a tiny in-process stub server per "worker".
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn merge_wal_broadcasts_and_sums_reclaimed() {
        use axum::{routing::post, Json, Router};

        // A stub worker that always reports `reclaimed` for any merge call.
        async fn spawn_stub(reclaimed: usize, cfg: &MasterConfig) -> String {
            let app = Router::new().route(
                "/api/v1/internal/merge-wal/{name}",
                post(move || async move { Json(serde_json::json!({ "reclaimed": reclaimed })) }),
            );
            let app = owned_stub(app, cfg).await;
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            format!("http://{addr}")
        }

        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.worker_endpoints = vec![spawn_stub(3, &cfg).await, spawn_stub(2, &cfg).await];
        let state = MasterState::new(cfg).await.unwrap();
        let worker = spawn_scheduler(&state);

        let rec = enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        let status = await_terminal(&state, &rec.id).await;
        assert_eq!(status.state, TaskState::Done, "got {status:?}");
        let detail = status.detail.unwrap();
        assert!(detail.contains("merged 5 generations"), "detail: {detail}");
        assert!(detail.contains("2/2 workers"), "detail: {detail}");
        worker.abort();
    }

    /// A generic-store MergeWal task fans out to the generic route on each
    /// worker, not the rollout one. Targets carry the kind as a prefix so the
    /// etcd task schema is unchanged.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn merge_wal_routes_generic_targets_to_the_generic_endpoint() {
        use axum::{extract::Path, routing::post, Json, Router};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let rollout_hits = Arc::new(AtomicUsize::new(0));
        let generic_hits = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route("/api/v1/internal/merge-wal/{name}", {
                let hits = rollout_hits.clone();
                post(move |Path(_name): Path<String>| async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    Json(serde_json::json!({ "reclaimed": 1 }))
                })
            })
            .route("/api/v1/generic/{name}/merge-wal", {
                let hits = generic_hits.clone();
                post(move |Path(name): Path<String>| async move {
                    assert_eq!(
                        name, "gs",
                        "the bare name reaches the worker, not the prefix"
                    );
                    hits.fetch_add(1, Ordering::SeqCst);
                    Json(serde_json::json!({ "reclaimed": 4 }))
                })
            });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.worker_endpoints = vec![format!("http://{addr}")];
        let app = owned_stub(app, &cfg).await;
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let state = MasterState::new(cfg).await.unwrap();
        let worker = spawn_scheduler(&state);

        let rec = enqueue(&state, TaskKind::MergeWal, &generic_target("gs"))
            .await
            .unwrap();
        let status = await_terminal(&state, &rec.id).await;
        assert_eq!(status.state, TaskState::Done, "got {status:?}");
        assert!(status.detail.unwrap().contains("merged 4 generations"));
        assert_eq!(generic_hits.load(Ordering::SeqCst), 1);
        assert_eq!(rollout_hits.load(Ordering::SeqCst), 0);
        worker.abort();
    }

    /// A worker that reclaims nothing plus a worker that errors is a failed
    /// task, not "merged 0 across 1/2 workers": that shape is exactly a store
    /// whose base table is broken (the shard owner 500s, the others have no
    /// data), and the failure cooldown can only act on it if it is reported
    /// as a failure.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn merge_wal_with_an_erroring_worker_and_no_progress_fails() {
        use axum::{http::StatusCode, routing::post, Json, Router};

        async fn spawn(ok: bool, cfg: &MasterConfig) -> String {
            let app = Router::new().route(
                "/api/v1/internal/merge-wal/{name}",
                post(move || async move {
                    if ok {
                        (StatusCode::OK, Json(serde_json::json!({ "reclaimed": 0 })))
                    } else {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(serde_json::json!({ "error": "Not found: data/frag.lance" })),
                        )
                    }
                }),
            );
            let app = owned_stub(app, cfg).await;
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            format!("http://{addr}")
        }

        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.worker_endpoints = vec![spawn(true, &cfg).await, spawn(false, &cfg).await];
        let state = MasterState::new(cfg).await.unwrap();
        let worker = spawn_scheduler(&state);

        let rec = enqueue(&state, TaskKind::MergeWal, "broken").await.unwrap();
        let status = await_terminal(&state, &rec.id).await;
        assert_eq!(status.state, TaskState::Failed, "got {status:?}");
        assert!(status.error.unwrap().contains("merged 0 generations"));
        assert!(
            state
                .task_store
                .list()
                .await
                .unwrap()
                .iter()
                .all(|task| task.kind != TaskKind::Repair),
            "a merge failure must not schedule destructive fragment removal"
        );
        assert!(
            !state
                .task_store
                .is_cooling_down(TaskKind::MergeWal, "broken")
                .await
                .unwrap(),
            "one broken shard must not suppress healthy shard scheduling"
        );
        let (failures, _) = state
            .task_store
            .merge_coordinator()
            .failure_page(None, 256)
            .await
            .unwrap();
        assert_eq!(failures.len(), 1);
        assert!(failures[0].needs_attention);
        worker.abort();
    }

    /// Workers are called one at a time. Every worker's merge commits to the
    /// same base table and Lance's commit-conflict retry gives up after 30s, so
    /// concurrent fan-out is N writers racing one commit point -- the failure
    /// the master exists to prevent.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn merge_wal_calls_workers_serially() {
        use axum::{routing::post, Json, Router};
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Each stub records the max number of in-flight calls it observed
        // across the fleet through a shared counter.
        let inflight = Arc::new(AtomicUsize::new(0));
        let max_inflight = Arc::new(AtomicUsize::new(0));
        async fn spawn_stub(
            inflight: Arc<AtomicUsize>,
            max_inflight: Arc<AtomicUsize>,
            cfg: &MasterConfig,
        ) -> String {
            let app = Router::new().route(
                "/api/v1/internal/merge-wal/{name}",
                post(move || {
                    let inflight = inflight.clone();
                    let max_inflight = max_inflight.clone();
                    async move {
                        let now = inflight.fetch_add(1, Ordering::SeqCst) + 1;
                        max_inflight.fetch_max(now, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(150)).await;
                        inflight.fetch_sub(1, Ordering::SeqCst);
                        Json(serde_json::json!({ "reclaimed": 1 }))
                    }
                }),
            );
            let app = owned_stub(app, cfg).await;
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            format!("http://{addr}")
        }

        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.worker_endpoints = vec![
            spawn_stub(inflight.clone(), max_inflight.clone(), &cfg).await,
            spawn_stub(inflight.clone(), max_inflight.clone(), &cfg).await,
            spawn_stub(inflight.clone(), max_inflight.clone(), &cfg).await,
        ];
        let state = MasterState::new(cfg).await.unwrap();
        let worker = spawn_scheduler(&state);

        let rec = enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        let status = await_terminal(&state, &rec.id).await;
        assert_eq!(status.state, TaskState::Done, "got {status:?}");
        assert!(status.detail.unwrap().contains("3/3 workers"));
        assert_eq!(
            max_inflight.load(Ordering::SeqCst),
            1,
            "fan-out must never have more than one worker merging at a time"
        );
        worker.abort();
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn index_sweep_is_independent_deduplicated_and_respects_cooldown() {
        use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
        use arrow_schema::{DataType, Field, Schema};
        use lance::{
            dataset::{WriteMode, WriteParams},
            Dataset,
        };

        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.managed_store_kind = Some("events".into());
        cfg.min_fragments = 8;
        cfg.task_cooldown_after_failures = 1;
        let state = MasterState::new(cfg).await.unwrap();
        assert!(crate::periodic_sweep::spawn(&state).is_empty());
        let uri = format!("{}/events.lance", dir.path().display());
        let schema = Arc::new(Schema::new(vec![Field::new(
            "event_id",
            DataType::Int32,
            false,
        )
        .with_metadata(
            [("lance-schema:unenforced-primary-key".into(), "true".into())].into(),
        )]));
        let rows = |value| {
            RecordBatchIterator::new(
                vec![Ok(RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(Int32Array::from(vec![value]))],
                )
                .unwrap())],
                schema.clone(),
            )
        };
        Dataset::write(rows(1), &uri, None).await.unwrap();
        state
            .managed_registry
            .as_ref()
            .unwrap()
            .upsert("table", &uri)
            .await
            .unwrap();
        let (mut row, _, _) = crate::registered_store::observe(&state, "events:table", &uri, None)
            .await
            .unwrap();
        // Resolve the registry at inspection time, not an old URI in _stats.
        row.uri = "missing-old-location".into();
        state.stats.lock().await.upsert(&row).await.unwrap();
        let mut skipped = row.clone();
        skipped.name = "generic:excluded".into();
        state.stats.lock().await.upsert(&skipped).await.unwrap();
        skipped.name = "events:missing".into();
        state.stats.lock().await.upsert(&skipped).await.unwrap();
        assert_eq!(sweep_candidates(&state).await.unwrap(), 0);
        assert_eq!(crate::index_sweep::sweep(&state, None).await.unwrap(), 1);
        assert_eq!(crate::index_sweep::sweep(&state, None).await.unwrap(), 0);
        let claim = state.task_store.claim_next().await.unwrap().unwrap();
        assert_eq!(claim.task.kind, TaskKind::IndexId);
        assert_eq!(claim.task.target, "events:table");
        let id = claim.task.id.clone();
        run_task(&state, claim, TaskClaimTiming::default()).await;
        assert_eq!(
            state.task_store.get(&id).await.unwrap().unwrap().state,
            TaskState::Done
        );
        assert_eq!(crate::index_sweep::sweep(&state, None).await.unwrap(), 0);
        let dataset = Dataset::open(&uri).await.unwrap();
        assert_eq!(dataset.get_fragments().len(), 1);
        assert!(dataset.tags().list().await.unwrap().is_empty());
        let version = dataset.version().version;
        // A task already queued when another builder finishes must also no-op.
        run_index_id(&state, "events:table", false).await.unwrap();
        assert_eq!(
            Dataset::open(&uri).await.unwrap().version().version,
            version
        );

        Dataset::write(
            rows(2),
            &uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        // No stats refresh: coverage must still detect the new fragment.
        assert_eq!(crate::index_sweep::sweep(&state, None).await.unwrap(), 1);
        let claim = state.task_store.claim_next().await.unwrap().unwrap();
        state
            .task_store
            .finish(claim, Err("temporary index failure".into()))
            .await
            .unwrap();
        assert!(state
            .task_store
            .is_cooling_down(TaskKind::IndexId, "events:table")
            .await
            .unwrap());
        assert_eq!(crate::index_sweep::sweep(&state, None).await.unwrap(), 0);
        assert!(state
            .task_store
            .list()
            .await
            .unwrap()
            .iter()
            .all(|task| task.kind == TaskKind::IndexId));
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn periodic_index_prepared_execution_updates_uncovered_secondary() {
        use lance::index::{DatasetIndexExt, DatasetIndexInternalExt};
        use lance_index::{scalar::ScalarIndexParams, IndexType};

        let dir = TempDir::new().unwrap();
        let uri = format!("{}/exp.rollout.lance", dir.path().display());
        let mut store = RolloutStore::open(&uri).await.unwrap();
        store.add(&[rollout_record("old")]).await.unwrap();
        store.cleanup_own_shard().await.unwrap();
        let mut dataset = lance::Dataset::open(&uri).await.unwrap();
        dataset
            .create_index_builder(
                &["rollout_id"],
                IndexType::BTree,
                &ScalarIndexParams::default(),
            )
            .name("rollout_id_idx".into())
            .await
            .unwrap();
        store.add(&[rollout_record("new")]).await.unwrap();
        store.cleanup_own_shard().await.unwrap();
        store.create_id_key_index().await.unwrap();

        let dataset = lance::Dataset::open(&uri).await.unwrap();
        assert!(dataset
            .unindexed_fragments("id_idx")
            .await
            .unwrap()
            .is_empty());
        assert!(!dataset
            .unindexed_fragments("rollout_id_idx")
            .await
            .unwrap()
            .is_empty());
        let primary_before = dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .filter(|index| index.name == "id_idx")
            .cloned()
            .collect::<Vec<_>>();
        let mut cfg = config(&dir);
        cfg.index_interval_secs = 60;
        cfg.maintenance.index_prepare_targets = vec!["*".into()];
        cfg.merge_rollout.owned_targets = vec!["exp".into()];
        let state = MasterState::new(cfg).await.unwrap();
        let (row, _, _) = crate::registered_store::observe(&state, "exp", &uri, None)
            .await
            .unwrap();
        state.stats.lock().await.upsert(&row).await.unwrap();
        assert_eq!(crate::index_sweep::sweep(&state, None).await.unwrap(), 1);
        let claim = state.task_store.claim_next().await.unwrap().unwrap();
        assert!(claim.preparing_maintenance());
        let task_id = claim.task.id.clone();
        run_task(&state, claim, TaskClaimTiming::default()).await;
        let done = state.task_store.get(&task_id).await.unwrap().unwrap();
        assert_eq!(done.state, TaskState::Done, "{done:?}");
        let current = lance::Dataset::open(&uri).await.unwrap();
        assert!(current
            .unindexed_fragments("rollout_id_idx")
            .await
            .unwrap()
            .is_empty());
        assert_eq!(
            primary_before,
            current
                .load_indices()
                .await
                .unwrap()
                .iter()
                .filter(|index| index.name == "id_idx")
                .cloned()
                .collect::<Vec<_>>(),
            "a fully covered primary must not be rebuilt for secondary work"
        );
        let version = current.version().version;
        assert_eq!(crate::index_sweep::sweep(&state, None).await.unwrap(), 0);
        let task = enqueue(&state, TaskKind::IndexId, "exp").await.unwrap();
        let claim = state.task_store.claim_next().await.unwrap().unwrap();
        run_task(&state, claim, TaskClaimTiming::default()).await;
        assert_eq!(
            state.task_store.get(&task.id).await.unwrap().unwrap().state,
            TaskState::Done
        );
        assert_eq!(
            lance::Dataset::open(&uri).await.unwrap().version().version,
            version
        );
        store.close().await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn periodic_index_sweep_runs_without_merge_or_compaction() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.index_interval_secs = 60;
        let first = MasterState::new(cfg.clone()).await.unwrap();
        let mut store = RolloutStore::open(&first.rollout_uri("small"))
            .await
            .unwrap();
        store.add(&[rollout_record("a")]).await.unwrap();
        store.cleanup_own_shard().await.unwrap();
        let (row, _, _) =
            crate::registered_store::observe(&first, "small", &first.rollout_uri("small"), None)
                .await
                .unwrap();
        first.stats.lock().await.upsert(&row).await.unwrap();
        let second = MasterState::new(cfg).await.unwrap();
        let first_handles = crate::periodic_sweep::spawn(&first);
        let second_handles = crate::periodic_sweep::spawn(&second);
        assert_eq!(first_handles.len(), 1);
        assert_eq!(second_handles.len(), 1);
        let claim = periodic_wait_claim(&first).await;
        assert_eq!(claim.task.kind, TaskKind::IndexId);
        assert_eq!(claim.task.target, "small");
        let id = claim.task.id.clone();
        run_task(&first, claim, TaskClaimTiming::default()).await;
        assert_eq!(
            first.task_store.get(&id).await.unwrap().unwrap().state,
            TaskState::Done
        );
        first.admission.begin_drain();
        second.admission.begin_drain();
        for handle in first_handles.into_iter().chain(second_handles) {
            tokio::time::timeout(Duration::from_secs(10), handle)
                .await
                .unwrap()
                .unwrap();
        }
        assert_eq!(first.task_store.list().await.unwrap().len(), 1);
        store.close().await.unwrap();
    }

    /// The compaction sweep must not enqueue generic rows: the master does not
    /// compact generic stores, and `run_compaction` would otherwise open the
    /// wrong URI through the rollout code path.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn compaction_sweep_skips_generic_rows() {
        use crate::stats_store::StatRow;

        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        let seed = |name: String, uri: String| StatRow {
            version: StatRow::UNKNOWN_VERSION,
            name,
            uri,
            row_count: 0,
            fragment_count: 50,
            last_updated: 0,
            pending_wal_generations: 0,
            last_compaction: StatRow::NO_COMPACTION,
            total_compactions: 0,
            scanned_at: 0,
        };
        {
            let mut stats = state.stats.lock().await;
            stats
                .upsert(&seed("r".to_string(), state.rollout_uri("r")))
                .await
                .unwrap();
            stats
                .upsert(&seed(generic_target("g"), state.generic_uri("g")))
                .await
                .unwrap();
        }
        let queued = sweep_candidates(&state).await.unwrap();
        assert_eq!(queued, 1, "only the rollout row is compacted");
        let tasks = state.task_store.list().await.unwrap();
        assert!(tasks.iter().all(|t| t.target == "r"), "{tasks:?}");
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn registered_index_snapshot_is_optional_and_persists_its_exact_version() {
        check_registered_index_snapshot(false).await;
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn registered_index_snapshot_keeps_ownership_with_prepared_execution() {
        check_registered_index_snapshot(true).await;
    }

    async fn check_registered_index_snapshot(prepared: bool) {
        use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
        use arrow_schema::{DataType, Field, Schema};
        use axum::{extract::State, Json};
        use lance::Dataset;
        use lance_context_api::EnqueueTaskRequest;

        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.managed_store_kind = Some("events".into());
        cfg.key_index_type = lance_context_core::KeyIndexType::Btree;
        if prepared {
            cfg.maintenance.index_prepare_targets = vec!["*".into()];
            cfg.index_interval_secs = 60;
        }
        let state = MasterState::new(cfg).await.unwrap();
        let uri = format!("{}/snapshot.lance", dir.path().display());
        let schema = Arc::new(Schema::new(vec![Field::new("key", DataType::Int32, false)
            .with_metadata(
                [("lance-schema:unenforced-primary-key".into(), "true".into())].into(),
            )]));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1, 2]))])
                .unwrap();
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &uri,
            None,
        )
        .await
        .unwrap();
        state
            .managed_registry
            .as_ref()
            .unwrap()
            .upsert("table", &uri)
            .await
            .unwrap();
        let enqueue_request = |body| {
            crate::routes::enqueue_task(
                State(state.clone()),
                Json(serde_json::from_value::<EnqueueTaskRequest>(body).unwrap()),
            )
        };
        // An unchanged request still indexes normally, with no retention tag/result.
        let (_, Json(normal)) = enqueue_request(serde_json::json!({
            "kind":"index_id", "target":"events:table"
        }))
        .await
        .unwrap();
        let claim = state.task_store.claim_next().await.unwrap().unwrap();
        assert_eq!(claim.task.id, normal.id);
        assert_eq!(claim.preparing_maintenance(), prepared);
        run_task(&state, claim, TaskClaimTiming::default()).await;
        let normal = state.task_store.get(&normal.id).await.unwrap().unwrap();
        assert_eq!(normal.state, TaskState::Done, "{normal:?}");
        assert!(normal.snapshot_tag.is_none());
        assert!(normal.snapshot_version.is_none());
        assert!(Dataset::open(&uri)
            .await
            .unwrap()
            .tags()
            .list()
            .await
            .unwrap()
            .is_empty());

        let body = serde_json::json!({
            "kind":"index_id", "target":"events:table", "snapshot_tag":"resume-one"
        });
        let (_, Json(first)) = enqueue_request(body.clone()).await.unwrap();
        let (_, Json(duplicate)) = enqueue_request(body).await.unwrap();
        assert_eq!(first.id, duplicate.id);
        let (_, Json(second)) = enqueue_request(serde_json::json!({
            "kind":"index_id", "target":"events:table", "snapshot_tag":"resume-two"
        }))
        .await
        .unwrap();
        assert_ne!(first.id, second.id);
        let (_, Json(ordinary)) = enqueue_request(serde_json::json!({
            "kind":"index_id", "target":"events:table"
        }))
        .await
        .unwrap();
        assert_ne!(first.id, ordinary.id);
        assert_ne!(second.id, ordinary.id);
        for _ in 0..3 {
            let claim = state.task_store.claim_next().await.unwrap().unwrap();
            if claim.task.snapshot_tag.is_some() {
                assert!(
                    !claim.preparing_maintenance(),
                    "snapshots must hold table ownership from the start"
                );
            }
            if !prepared {
                assert!(state.task_store.claim_next().await.unwrap().is_none());
            }
            run_task(&state, claim, TaskClaimTiming::default()).await;
        }
        for task in [first, second] {
            let done = state.task_store.get(&task.id).await.unwrap().unwrap();
            assert_eq!(done.state, TaskState::Done, "{done:?}");
            let dataset = Dataset::open(&uri).await.unwrap();
            let retained = dataset
                .tags()
                .get_version(done.snapshot_tag.as_ref().unwrap())
                .await
                .unwrap();
            assert_eq!(done.snapshot_version, Some(retained));
            assert_eq!(
                dataset
                    .checkout_version(retained)
                    .await
                    .unwrap()
                    .count_rows(None)
                    .await
                    .unwrap(),
                2
            );
        }
        for body in [
            serde_json::json!({"kind":"compact", "target":"events:table", "snapshot_tag":"bad"}),
            serde_json::json!({"kind":"index_id", "target":"events:table", "snapshot_tag":"bad", "depends_on":[normal.id]}),
        ] {
            assert!(matches!(
                enqueue_request(body).await,
                Err(crate::error::MasterError::InvalidRequest(_))
            ));
        }
    }

    /// Discover a non-rollout table by its registry URI, build its declared key
    /// index, and preserve indexed queries while compacting newly appended rows.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn registered_store_maintenance_preserves_custom_key_queries() {
        check_registered_compaction_rebuild(false, false).await;
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn prepared_index_rebuild_after_registered_compaction() {
        check_registered_compaction_rebuild(true, false).await;
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn prepared_index_rebuild_survives_preparation_failure() {
        check_registered_compaction_rebuild(true, true).await;
    }

    async fn check_registered_compaction_rebuild(prepared: bool, fail_preparation: bool) {
        use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
        use arrow_schema::{DataType, Field, Schema};
        use lance::dataset::{Dataset, WriteMode, WriteParams};
        use lance::index::DatasetIndexExt;

        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.managed_store_kind = Some("events".into());
        cfg.index_after_compaction = true;
        cfg.key_index_type = lance_context_core::KeyIndexType::Btree;
        if prepared {
            cfg.maintenance.compaction_prepare_targets = vec!["*".into()];
            cfg.maintenance.index_prepare_targets = vec!["*".into()];
            cfg.append.rollout_append_targets = vec!["*".into()];
            cfg.append.rollout_append_local = true;
            cfg.catchup.shards = vec!["writer".into()];
            cfg.maintenance.fence_legacy_maintenance = true;
        }
        let mut state = MasterState::new(cfg).await.unwrap();
        let uri = format!("{}/application-chosen-location.lance", dir.path().display());
        let schema = Arc::new(Schema::new(vec![Field::new(
            "sequence",
            DataType::Int32,
            false,
        )
        .with_metadata(
            [("lance-schema:unenforced-primary-key".into(), "true".into())].into(),
        )]));
        let batch = |range| {
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from_iter_values(range))],
            )
            .unwrap()
        };
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch(0..4))], schema.clone()),
            &uri,
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        state
            .managed_registry
            .as_ref()
            .unwrap()
            .upsert("table", &uri)
            .await
            .unwrap();
        crate::scanner::scan_once(&state).await.unwrap();
        let row = state
            .stats
            .lock()
            .await
            .get("events:table")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(row.uri, uri);
        assert_eq!(row.row_count, 4);
        assert_eq!(row.fragment_count, 4);
        assert!(state
            .stats
            .lock()
            .await
            .get("table")
            .await
            .unwrap()
            .is_none());

        let index = enqueue(&state, TaskKind::IndexId, "events:table")
            .await
            .unwrap();
        let claim = state.task_store.claim_next().await.unwrap().unwrap();
        assert_eq!(claim.task.id, index.id);
        run_task(&state, claim, TaskClaimTiming::default()).await;
        let indexed = state.task_store.get(&index.id).await.unwrap().unwrap();
        assert_eq!(indexed.state, TaskState::Done, "{indexed:?}");
        let before = Dataset::open(&uri).await.unwrap();
        let indexes = before.load_indices().await.unwrap();
        let indexes: Vec<_> = indexes
            .iter()
            .filter(|index| {
                index
                    .index_details
                    .as_ref()
                    .is_some_and(|details| details.type_url.ends_with("BTreeIndexDetails"))
            })
            .collect();
        assert_eq!(indexes.len(), 1);
        assert_eq!(indexes[0].fields, vec![0]);

        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch(4..8))], schema),
            &uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        // Make logical coverage complete before compaction. A coverage-only
        // follow-up would now skip rebuilding the old row-address index.
        run_index_id(&state, "events:table", false).await.unwrap();
        let before_compact = Dataset::open(&uri).await.unwrap();
        let before_indexes = before_compact.load_indices().await.unwrap();
        let before_index = before_indexes
            .iter()
            .find(|index| index.name == indexes[0].name)
            .unwrap();
        let compact = enqueue(&state, TaskKind::Compact, "events:table")
            .await
            .unwrap();
        let claim = state.task_store.claim_next().await.unwrap().unwrap();
        assert_eq!(claim.task.id, compact.id);
        assert_eq!(claim.preparing_maintenance(), prepared);
        run_task(&state, claim, TaskClaimTiming::default()).await;
        let compacted = state.task_store.get(&compact.id).await.unwrap().unwrap();
        assert_eq!(compacted.state, TaskState::Done, "{compacted:?}");
        let after = Dataset::open(&uri).await.unwrap();
        assert!(after.get_fragments().len() < 8);
        assert_eq!(after.count_rows(None).await.unwrap(), 8);
        let stats = state
            .stats
            .lock()
            .await
            .get("events:table")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(stats.uri, uri);
        assert_eq!(stats.row_count, 8);
        assert_eq!(stats.fragment_count, after.get_fragments().len() as i64);
        assert_eq!(stats.version, after.version().version as i64);
        assert_eq!(stats.total_compactions, 1);
        for sequence in 0..8 {
            assert_eq!(
                after
                    .count_rows(Some(format!("sequence = {sequence}")))
                    .await
                    .unwrap(),
                1
            );
        }
        // Compaction commits independently; index maintenance is a queued task.
        let mut followup = state
            .task_store
            .list()
            .await
            .unwrap()
            .into_iter()
            .find(|task| task.kind == TaskKind::IndexId && task.id != index.id)
            .expect("registered compaction must enqueue an independent index task");
        assert_eq!(followup.state, TaskState::Queued);
        assert_eq!(followup.depends_on, vec![compact.id.clone()]);
        let compacted_indexes = after.load_indices().await.unwrap();
        let unchanged = compacted_indexes
            .iter()
            .find(|candidate| candidate.name == indexes[0].name)
            .unwrap();
        assert_eq!(
            unchanged.uuid, before_index.uuid,
            "compaction must not rebuild the index inline"
        );
        let mut claim = state.task_store.claim_next().await.unwrap().unwrap();
        assert_eq!(claim.task.id, followup.id);
        if fail_preparation {
            // Make the preparation's fresh open fail before a fenced execution
            // exists, then restore storage and let ordinary discovery recover.
            let unavailable = dir.path().join("temporarily-unavailable.lance");
            std::fs::rename(&uri, &unavailable).unwrap();
            run_task(&state, claim, TaskClaimTiming::default()).await;
            std::fs::rename(&unavailable, &uri).unwrap();
            let failed = state.task_store.get(&followup.id).await.unwrap().unwrap();
            assert_eq!(failed.state, TaskState::Failed, "{failed:?}");
            state = MasterState::new(state.config.clone()).await.unwrap();
            assert_eq!(
                crate::index_sweep::sweep(&state, None).await.unwrap(),
                1,
                "logically covered indexes must not hide an unfinished rebuild"
            );
            claim = state.task_store.claim_next().await.unwrap().unwrap();
            assert!(claim.task.depends_on.is_empty());
            followup = claim.task.clone();
        }
        run_task(&state, claim, TaskClaimTiming::default()).await;
        let indexed = state.task_store.get(&followup.id).await.unwrap().unwrap();
        assert_eq!(indexed.state, TaskState::Done, "{indexed:?}");
        let after = Dataset::open(&uri).await.unwrap();
        let indexes = after.load_indices().await.unwrap();
        let indexes: Vec<_> = indexes
            .iter()
            .filter(|index| {
                index
                    .index_details
                    .as_ref()
                    .is_some_and(|details| details.type_url.ends_with("BTreeIndexDetails"))
            })
            .collect();
        assert_eq!(indexes.len(), 1);
        assert_ne!(
            indexes[0].uuid, before_index.uuid,
            "compaction follow-up must rebuild even a covered index"
        );
        let covered = indexes[0].fragment_bitmap.as_ref().unwrap();
        assert!(after
            .get_fragments()
            .iter()
            .all(|fragment| covered.contains(fragment.id() as u32)));
        let version = after.version_id();
        let periodic = enqueue(&state, TaskKind::IndexId, "events:table")
            .await
            .unwrap();
        let claim = state.task_store.claim_next().await.unwrap().unwrap();
        assert_eq!(claim.task.id, periodic.id);
        run_task(&state, claim, TaskClaimTiming::default()).await;
        assert_eq!(
            state
                .task_store
                .get(&periodic.id)
                .await
                .unwrap()
                .unwrap()
                .state,
            TaskState::Done
        );
        assert_eq!(
            Dataset::open(&uri).await.unwrap().version_id(),
            version,
            "a covered periodic index task must not rebuild"
        );
    }

    /// A `Compact` runs even while every `MergeWal` slot is occupied by slow
    /// fan-outs and the queue is dominated by MergeWal tasks.
    ///
    /// This is the end-to-end form of the starvation bug: the merge pool is
    /// saturated by stub workers that never return, and 20 MergeWal tasks are
    /// enqueued *ahead* of the Compact. Before the split-poller fix the single
    /// dispatch loop kept claiming MergeWal tasks (parking them on the merge
    /// semaphore while they held their locks) and the trailing Compact was
    /// never reached, so this test would hang to its timeout.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn compact_runs_while_merge_wal_pool_is_saturated() {
        use axum::{routing::post, Router};

        // A worker that accepts the merge call and then never responds, so the
        // MergeWal task occupies its slot for the duration of the test.
        let hang = Router::new().route(
            "/api/v1/internal/merge-wal/{name}",
            post(|| async {
                std::future::pending::<()>().await;
                String::new()
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.worker_endpoints = vec![format!("http://{addr}")];
        cfg.merge_wal_concurrency = 2;
        cfg.task_concurrency = 2;
        let hang = owned_stub(hang, &cfg).await;
        tokio::spawn(async move { axum::serve(listener, hang).await.unwrap() });
        let state = MasterState::new(cfg).await.unwrap();

        // Build a compactable store before the dispatcher starts.
        let name = "starved";
        let uri = state.rollout_uri(name);
        {
            let mut store = RolloutStore::open(&uri).await.unwrap();
            for i in 0..4 {
                let rec = rollout_record(&format!("r{i}"));
                store.add(&[rec]).await.unwrap();
                store.cleanup_own_shard().await.unwrap();
            }
        }
        state.registry.upsert(name, &uri).await.unwrap();
        crate::scanner::scan_once(&state).await.unwrap();

        // Saturate and over-fill the merge queue *before* the Compact.
        for i in 0..20 {
            enqueue(&state, TaskKind::MergeWal, &format!("exp-{i}"))
                .await
                .unwrap();
        }
        let compact = enqueue(&state, TaskKind::Compact, name).await.unwrap();

        let worker = spawn_scheduler(&state);

        let status = await_terminal(&state, &compact.id).await;
        assert_eq!(
            status.state,
            TaskState::Done,
            "Compact must drain while MergeWal saturates its own pool: {status:?}"
        );

        // Sanity: the merge backlog really is still stuck, i.e. the Compact did
        // not simply win because the MergeWal tasks all completed.
        let stuck = state
            .task_store
            .list()
            .await
            .unwrap()
            .into_iter()
            .filter(|t| {
                t.kind == TaskKind::MergeWal
                    && matches!(t.state, TaskState::Queued | TaskState::Running)
            })
            .count();
        assert!(
            stuck > 0,
            "test must leave MergeWal work outstanding, else it proves nothing"
        );

        worker.abort();
    }

    /// A dependent task runs only after its dependency reaches `Done`: an
    /// `index_id` depending on a `compact` must start after compaction finishes,
    /// so the two never contend for the shared per-experiment base-table gate.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn dependent_task_runs_after_dependency_done() {
        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        let worker = spawn_scheduler(&state);

        let name = "exp";
        let uri = state.rollout_uri(name);
        {
            let mut store = RolloutStore::open(&uri).await.unwrap();
            for i in 0..4 {
                let rec = rollout_record(&format!("r{i}"));
                store.add(&[rec]).await.unwrap();
                store.cleanup_own_shard().await.unwrap();
            }
        }
        state.registry.upsert(name, &uri).await.unwrap();
        crate::scanner::scan_once(&state).await.unwrap();

        let compact = enqueue(&state, TaskKind::Compact, name).await.unwrap();
        let index = enqueue_with_deps(&state, TaskKind::IndexId, name, vec![compact.id.clone()])
            .await
            .unwrap();

        let compact_final = await_terminal(&state, &compact.id).await;
        assert_eq!(
            compact_final.state,
            TaskState::Done,
            "got {compact_final:?}"
        );
        let index_final = await_terminal(&state, &index.id).await;
        assert_eq!(index_final.state, TaskState::Done, "got {index_final:?}");
        // The dependent could not have started before the dependency finished.
        assert!(
            index_final.started_at.unwrap() >= compact_final.finished_at.unwrap(),
            "index started {:?} before compact finished {:?}",
            index_final.started_at,
            compact_final.finished_at
        );

        worker.abort();
    }

    /// A dependent whose dependency `Failed` is skipped (marked `Failed`) rather
    /// than run.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn dependent_skipped_when_dependency_fails() {
        let dir = TempDir::new().unwrap();
        let state = MasterState::new(config(&dir)).await.unwrap();
        let worker = spawn_scheduler(&state);

        // MergeWal with no worker endpoints fails; its dependent must be skipped.
        let merge = enqueue(&state, TaskKind::MergeWal, "exp").await.unwrap();
        let dependent = enqueue_with_deps(&state, TaskKind::Compact, "exp", vec![merge.id.clone()])
            .await
            .unwrap();

        let merge_final = await_terminal(&state, &merge.id).await;
        assert_eq!(merge_final.state, TaskState::Failed);
        let dep_final = await_terminal(&state, &dependent.id).await;
        assert_eq!(dep_final.state, TaskState::Failed, "got {dep_final:?}");
        assert!(dep_final.error.unwrap().contains("dependency"));

        worker.abort();
    }

    /// Non-merge maintenance retains target-wide cooldown. Merge failures now
    /// use the independent per-shard circuit tested in merge_execution.
    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn repeated_compaction_failures_cool_the_target_down_and_sweeps_skip_it() {
        use crate::stats_store::StatRow;

        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.min_fragments = 1;
        cfg.task_cooldown_after_failures = 2;
        cfg.task_cooldown_base_secs = 3600;
        // Missing base dataset: every compaction fails immediately.
        cfg.worker_endpoints = vec![];
        let state = MasterState::new(cfg).await.unwrap();
        let worker = spawn_scheduler(&state);

        {
            let mut stats = state.stats.lock().await;
            stats
                .upsert(&StatRow {
                    version: StatRow::UNKNOWN_VERSION,
                    name: "broken".to_string(),
                    uri: state.rollout_uri("broken"),
                    row_count: 0,
                    fragment_count: 50,
                    last_updated: 0,
                    pending_wal_generations: 50,
                    last_compaction: StatRow::NO_COMPACTION,
                    total_compactions: 0,
                    scanned_at: 0,
                })
                .await
                .unwrap();
        }

        // Two sweeps, two failures: the target crosses the threshold.
        for round in 0..2 {
            assert!(
                !state
                    .task_store
                    .is_cooling_down(TaskKind::Compact, "broken")
                    .await
                    .unwrap(),
                "round {round}: must not cool down below the failure threshold"
            );
            assert_eq!(sweep_candidates(&state).await.unwrap(), 1);
            let id = state
                .task_store
                .list()
                .await
                .unwrap()
                .into_iter()
                .filter(|t| t.kind == TaskKind::Compact && t.target == "broken")
                .max_by_key(|t| t.enqueued_at)
                .unwrap()
                .id;
            assert_eq!(await_terminal(&state, &id).await.state, TaskState::Failed);
        }
        // `finish` commits the task's terminal state first and then records the
        // failure; `await_terminal` returns on the former, so give the latter a
        // moment.
        let mut cooling = false;
        for _ in 0..40 {
            if state
                .task_store
                .is_cooling_down(TaskKind::Compact, "broken")
                .await
                .unwrap()
            {
                cooling = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(cooling, "target must be cooling down after 2 failures");
        let cooldowns = state.task_store.list_cooldowns().await.unwrap();
        assert_eq!(cooldowns.len(), 1);
        assert_eq!(cooldowns[0].target, "broken");
        assert_eq!(cooldowns[0].failures, 2);
        assert!(cooldowns[0].until_ms.is_some());

        // The sweep now skips it.
        assert_eq!(
            sweep_candidates(&state).await.unwrap(),
            0,
            "a cooled-down target must not be re-enqueued by the sweep"
        );

        // A manual enqueue is not gated.
        let manual = enqueue(&state, TaskKind::Compact, "broken").await.unwrap();
        assert_eq!(manual.target, "broken");
        assert_eq!(
            await_terminal(&state, &manual.id).await.state,
            TaskState::Failed
        );

        // The count keeps climbing across windows: that third failure (the
        // manual one) is recorded as failure 3, not a fresh 1, so the window
        // doubles. This is what stops every master re-probing the target the
        // instant a window closes.
        let mut cd = None;
        for _ in 0..40 {
            let cs = state.task_store.list_cooldowns().await.unwrap();
            if let Some(c) = cs.iter().find(|c| c.target == "broken" && c.failures >= 3) {
                cd = Some(c.clone());
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let cd = cd.expect("cooldown record must carry the cumulative count");
        assert_eq!(cd.failures, 3);
        let window_ms = cd.until_ms.unwrap() - chrono::Utc::now().timestamp_millis();
        assert!(
            window_ms > 3600 * 1000 * 3 / 2,
            "third failure must get a doubled (2h) window, got {}s",
            window_ms / 1000
        );

        worker.abort();
    }

    async fn periodic_test_state(dir: &TempDir) -> Arc<MasterState> {
        let mut cfg = config(dir);
        cfg.merge_wal_interval_secs = 3600;
        cfg.worker_endpoints = vec!["http://unused-worker.invalid".into()];
        let state = MasterState::new(cfg).await.unwrap();
        state
            .stats
            .lock()
            .await
            .upsert(&crate::stats_store::StatRow {
                version: 17,
                name: "exp".into(),
                uri: state.rollout_uri("exp"),
                row_count: 0,
                fragment_count: 0,
                last_updated: 0,
                pending_wal_generations: 8,
                last_compaction: crate::stats_store::StatRow::NO_COMPACTION,
                total_compactions: 0,
                scanned_at: 1,
            })
            .await
            .unwrap();
        state
    }

    async fn periodic_wait_claim(state: &Arc<MasterState>) -> TaskClaim {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if let Some(claim) = state.task_store.claim_next().await.unwrap() {
                    break claim;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap()
    }

    #[tokio::test]
    #[ignore = "requires exclusive ETCD_TEST_ENDPOINTS and ETCD_TEST_EXCLUSIVE=1"]
    async fn periodic_same_policy_followers_stay_quiet_and_take_over_on_drain() {
        // The etcd RPC counters cover the server, including other test clients.
        // CI runs this check alone, after all parallel users have finished.
        assert_eq!(std::env::var("ETCD_TEST_EXCLUSIVE").as_deref(), Ok("1"));
        let dir = TempDir::new().unwrap();
        let first = periodic_test_state(&dir).await;
        let second = MasterState::new(first.config.clone()).await.unwrap();
        let first_handles = crate::periodic_sweep::spawn(&first);
        assert_eq!(first_handles.len(), 1);
        let claim = periodic_wait_claim(&first).await;
        first
            .task_store
            .finish(
                claim,
                Ok("merged 0 generations across 20/20 workers".into()),
            )
            .await
            .unwrap();

        // Start the follower after completion: ordinary task dedupe alone would
        // allow it to run the unchanged candidate again (the diagnostic below).
        let second_handles = crate::periodic_sweep::spawn(&second);
        tokio::time::sleep(Duration::from_millis(300)).await;
        let endpoint = std::env::var("ETCD_TEST_ENDPOINTS").unwrap();
        let before = maintenance_rpc_count(&endpoint, &["Range", "Txn", "LeaseGrant"]).await;
        tokio::time::sleep(Duration::from_millis(1200)).await;
        let after = maintenance_rpc_count(&endpoint, &["Range", "Txn", "LeaseGrant"]).await;
        assert_eq!(after, before, "idle leader/follower must not poll etcd");
        assert!(second
            .task_store
            .get_active_id(TaskKind::MergeWal, "exp")
            .await
            .unwrap()
            .is_none());

        // Fresh demand is independent of the one-hour periodic cadence.
        let coordinator = second.task_store.merge_coordinator();
        coordinator.request_merge("fresh").await.unwrap();
        let request = coordinator
            .get_merge_request("fresh")
            .await
            .unwrap()
            .unwrap();
        assert!(second
            .task_store
            .enqueue_merge_request(&request)
            .await
            .unwrap()
            .is_some());
        let claim = periodic_wait_claim(&second).await;
        assert_eq!(claim.task.target, "fresh");
        second
            .task_store
            .finish(claim, Ok("done".into()))
            .await
            .unwrap();

        first.admission.begin_drain();
        for handle in first_handles {
            tokio::time::timeout(Duration::from_secs(5), handle)
                .await
                .unwrap()
                .unwrap();
        }
        let claim = periodic_wait_claim(&second).await;
        assert_eq!(
            claim.task.target, "exp",
            "successor must resume periodic discovery"
        );
        second
            .task_store
            .finish(claim, Ok("done".into()))
            .await
            .unwrap();
        second.admission.begin_drain();
        for handle in second_handles {
            tokio::time::timeout(Duration::from_secs(5), handle)
                .await
                .unwrap()
                .unwrap();
        }
    }

    #[tokio::test]
    #[ignore = "requires isolated ETCD_TEST_ENDPOINTS"]
    async fn periodic_lost_owner_cannot_publish_another_task() {
        let dir = TempDir::new().unwrap();
        let state = periodic_test_state(&dir).await;
        let owner = state
            .task_store
            .try_coordination_lock("periodic-test-owner")
            .await
            .unwrap()
            .unwrap();
        let publisher = state.task_store.discovery_publisher(&owner);
        publisher
            .enqueue_discovered(TaskKind::MergeWal, "before")
            .await
            .unwrap();
        state
            .task_store
            .release_coordination_lock(owner)
            .await
            .unwrap();
        assert!(publisher
            .enqueue_discovered(TaskKind::MergeWal, "after")
            .await
            .is_err());
        assert!(state
            .task_store
            .get_active_id(TaskKind::MergeWal, "after")
            .await
            .unwrap()
            .is_none());
        assert!(state
            .task_store
            .enqueue_discovered(TaskKind::MergeWal, "unfenced")
            .await
            .is_err());
    }

    #[tokio::test]
    #[ignore = "requires isolated ETCD_TEST_ENDPOINTS"]
    async fn periodic_slow_stats_read_does_not_block_writer_demand() {
        let dir = TempDir::new().unwrap();
        let state = periodic_test_state(&dir).await;
        let stats = state.stats.lock().await;
        let handles = crate::periodic_sweep::spawn(&state);
        let controller = crate::demand_controller::spawn(&state);
        state
            .task_store
            .merge_coordinator()
            .request_merge("fresh")
            .await
            .unwrap();
        let claim = periodic_wait_claim(&state).await;
        assert_eq!(claim.task.target, "fresh");
        state
            .task_store
            .finish(claim, Ok("done".into()))
            .await
            .unwrap();
        state.admission.begin_drain();
        drop(stats);
        for handle in handles {
            tokio::time::timeout(Duration::from_secs(5), handle)
                .await
                .unwrap()
                .unwrap();
        }
        // This fixture verifies dispatch isolation, not the existing demand
        // controller's five-second reconnect delay during shutdown.
        controller.abort();
        let _ = controller.await;
    }

    #[tokio::test]
    #[ignore = "requires isolated ETCD_TEST_ENDPOINTS"]
    async fn scoped_wal_admission_preserves_distinct_periodic_policy_owners() {
        let dir = TempDir::new().unwrap();
        let original = periodic_test_state(&dir).await;
        let mut other = original
            .stats
            .lock()
            .await
            .get("exp")
            .await
            .unwrap()
            .unwrap();
        other.name = "other".into();
        other.uri = original.rollout_uri("other");
        original.stats.lock().await.upsert(&other).await.unwrap();
        let mut config = original.config.clone();
        config.merge_rollout.fence_legacy = true;
        config.merge_wal_admission_targets = vec!["exp".into()];
        let first = MasterState::new(config.clone()).await.unwrap();
        let first_handles = crate::periodic_sweep::spawn(&first);
        let claim = periodic_wait_claim(&first).await;
        assert_eq!(claim.task.target, "exp");
        assert!(first
            .task_store
            .get_active_id(TaskKind::MergeWal, "other")
            .await
            .unwrap()
            .is_none());
        first
            .task_store
            .finish(claim, Ok("done".into()))
            .await
            .unwrap();
        config.merge_wal_admission_targets = vec!["other".into()];
        let second = MasterState::new(config).await.unwrap();
        let second_handles = crate::periodic_sweep::spawn(&second);
        let claim = periodic_wait_claim(&second).await;
        assert_eq!(claim.task.target, "other");
        second
            .task_store
            .finish(claim, Ok("done".into()))
            .await
            .unwrap();
        first.admission.begin_drain();
        second.admission.begin_drain();
        for handle in first_handles.into_iter().chain(second_handles) {
            tokio::time::timeout(Duration::from_secs(5), handle)
                .await
                .unwrap()
                .unwrap();
        }
    }

    #[tokio::test]
    #[ignore = "requires isolated ETCD_TEST_ENDPOINTS"]
    async fn periodic_distinct_policy_and_disabled_replicas_preserve_work() {
        let dir = TempDir::new().unwrap();
        let first = periodic_test_state(&dir).await;
        let mut cold = first.stats.lock().await.get("exp").await.unwrap().unwrap();
        cold.name = "cold".into();
        cold.uri = first.rollout_uri("cold");
        cold.pending_wal_generations = 1;
        first.stats.lock().await.upsert(&cold).await.unwrap();
        let first_handles = crate::periodic_sweep::spawn(&first);
        let claim = periodic_wait_claim(&first).await;
        assert_eq!(claim.task.target, "exp");
        first
            .task_store
            .finish(claim, Ok("done".into()))
            .await
            .unwrap();

        let mut config = first.config.clone();
        config.merge_wal_min_generations = 1;
        let second = MasterState::new(config.clone()).await.unwrap();
        let second_handles = crate::periodic_sweep::spawn(&second);
        let mut targets = std::collections::BTreeSet::new();
        for _ in 0..2 {
            let claim = periodic_wait_claim(&second).await;
            targets.insert(claim.task.target.clone());
            second
                .task_store
                .finish(claim, Ok("done".into()))
                .await
                .unwrap();
        }
        assert_eq!(targets, ["cold".to_string(), "exp".to_string()].into());

        config.merge_wal_interval_secs = 0;
        let disabled = MasterState::new(config).await.unwrap();
        assert!(crate::periodic_sweep::spawn(&disabled).is_empty());
        first.admission.begin_drain();
        second.admission.begin_drain();
        for handle in first_handles.into_iter().chain(second_handles) {
            tokio::time::timeout(Duration::from_secs(5), handle)
                .await
                .unwrap()
                .unwrap();
        }
    }

    /// Diagnostic reproduction: the coordination lock deduplicates overlapping
    /// sweeps, but completed tasks do not consume an unchanged stats observation.
    #[tokio::test]
    #[ignore = "requires isolated ETCD_TEST_ENDPOINTS; diagnostic reproduction"]
    async fn reproduce_staggered_sweeps_requeue_completed_stats_snapshot() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.merge_wal_min_generations = 3;
        let first = MasterState::new(cfg.clone()).await.unwrap();
        first
            .stats
            .lock()
            .await
            .upsert(&crate::stats_store::StatRow {
                version: 17,
                name: "exp".into(),
                uri: first.rollout_uri("exp"),
                row_count: 0,
                fragment_count: 0,
                last_updated: 0,
                pending_wal_generations: 8,
                last_compaction: crate::stats_store::StatRow::NO_COMPACTION,
                total_compactions: 0,
                scanned_at: 1,
            })
            .await
            .unwrap();
        let second = MasterState::new(cfg).await.unwrap();
        let endpoint = std::env::var("ETCD_TEST_ENDPOINTS").unwrap();
        let before = maintenance_rpc_count(&endpoint, &["Range", "Txn"]).await;
        let mut task_ids = std::collections::BTreeSet::new();
        for state in [&first, &second, &first, &second] {
            assert_eq!(sweep_merge_wal_candidates(state).await.unwrap(), 1);
            let claim = state.task_store.claim_next().await.unwrap().unwrap();
            assert_eq!(claim.task.target, "exp");
            assert!(task_ids.insert(claim.task.id.clone()));
            // Isolate scheduling from storage: publish the same terminal zero
            // outcome observed in production, without pretending to merge data.
            finish_task(
                state,
                claim,
                Ok("merged 0 generations across 20/20 workers".into()),
            )
            .await
            .unwrap();
            assert!(state
                .task_store
                .merge_coordinator()
                .get_merge_request("exp")
                .await
                .unwrap()
                .is_none());
        }
        let after = maintenance_rpc_count(&endpoint, &["Range", "Txn"]).await;
        assert_eq!(task_ids.len(), 4);
        let row = second.stats.lock().await.get("exp").await.unwrap().unwrap();
        assert_eq!(
            (row.version, row.scanned_at, row.pending_wal_generations),
            (17, 1, 8)
        );
        eprintln!("REPRO unchanged_stats=1 independent_masters=2 zero_outcomes=4 fresh_writer_requests=0 range_txn={}", after - before);
    }

    /// WAL sweeps enqueue over-threshold targets and dedupe a second sweep.
    #[tokio::test]
    #[ignore = "requires isolated ETCD_TEST_ENDPOINTS"]
    async fn stale_stats_refresh_preserves_partial_work_new_writes_and_recovery() {
        use lance_context_api::schema_spec::{ColumnSpec, ColumnType, SchemaSpec};
        use lance_context_core::{GenericStore, GenericStoreOptions};
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.merge_wal_min_generations = 3;
        let first = MasterState::new(cfg.clone()).await.unwrap();
        let uri = first.generic_uri("gs");
        let mut writer = GenericStore::open(
            &uri,
            SchemaSpec::new(vec![(
                "id".into(),
                ColumnSpec::required(ColumnType::String { large: false }),
            )]),
            GenericStoreOptions {
                shard_id: Some("historical-writer".into()),
                seal_on_add: true,
                merge_after_generations: Some(0),
                merge_max_generations: Some(1),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        for id in ["one", "two"] {
            writer
                .add(&[serde_json::json!({"id":id}).as_object().unwrap().clone()])
                .await
                .unwrap();
        }
        let stats = crate::stats_store::StatRow {
            version: 17,
            name: "generic:gs".into(),
            uri: uri.clone(),
            row_count: 0,
            fragment_count: 0,
            last_updated: 0,
            pending_wal_generations: 8,
            last_compaction: -1,
            total_compactions: 0,
            scanned_at: 1,
        };
        first.stats.lock().await.upsert(&stats).await.unwrap();
        let second = MasterState::new(cfg).await.unwrap();
        let mut ids = std::collections::BTreeSet::new();
        for state in [&first, &second] {
            assert_eq!(sweep_merge_wal_candidates(state).await.unwrap(), 1);
            let claim = state.task_store.claim_next().await.unwrap().unwrap();
            assert_eq!(claim.task.target, "generic:gs");
            assert!(ids.insert(claim.task.id.clone()));
            assert_eq!(writer.cleanup_wal().await.unwrap(), 1);
            finish_task(state, claim, Ok("merged 1 generation".into()))
                .await
                .unwrap();
        }
        // The original four-zero diagnostic keeps this exact stale observation.
        // Actual drain now prevents all four repeat tasks across two masters.
        for state in [&first, &second, &first, &second] {
            assert_eq!(sweep_merge_wal_candidates(state).await.unwrap(), 0);
        }
        let observed = second
            .stats
            .lock()
            .await
            .get("generic:gs")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            (
                observed.version,
                observed.scanned_at,
                observed.pending_wal_generations
            ),
            (17, 1, 8)
        );
        writer
            .add(&[serde_json::json!({"id":"new-seal"})
                .as_object()
                .unwrap()
                .clone()])
            .await
            .unwrap();
        assert_eq!(sweep_merge_wal_candidates(&second).await.unwrap(), 1);
        let claim = second.task_store.claim_next().await.unwrap().unwrap();
        assert_eq!(writer.cleanup_wal().await.unwrap(), 1);
        finish_task(&second, claim, Ok("merged 1 generation".into()))
            .await
            .unwrap();
        assert_eq!(writer.list(None, None).await.unwrap().len(), 3);
        assert_eq!(sweep_merge_wal_candidates(&first).await.unwrap(), 0);

        // Empty WAL must never disable recovery of an unresolved executor.
        let execution = lance_context_merge::Execution::new("generic:gs", "worker", "old", 60);
        first
            .task_store
            .etcd_client()
            .clone()
            .put(
                lance_context_merge::execution_key(&first.config.etcd.etcd_prefix, "generic:gs"),
                serde_json::to_vec(&execution).unwrap(),
                None,
            )
            .await
            .unwrap();
        let c = first.task_store.merge_coordinator();
        let old = c
            .execution_observation_page(None)
            .await
            .unwrap()
            .0
            .remove(0);
        assert_eq!(sweep_merge_wal_candidates(&first).await.unwrap(), 0);
        assert!(first
            .task_store
            .enqueue_execution_recovery(TaskKind::MergeWal, &old)
            .await
            .unwrap()
            .is_some());
        c.request_merge("generic:gs").await.unwrap();
        let request = c.get_merge_request("generic:gs").await.unwrap().unwrap();
        assert!(first
            .task_store
            .enqueue_merge_request(&request)
            .await
            .unwrap()
            .is_some());
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn sweep_merge_wal_enqueues_over_threshold_and_dedupes() {
        use crate::stats_store::StatRow;

        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.merge_wal_min_generations = 3;
        let state = MasterState::new(cfg).await.unwrap();

        let seed = |name: &str, pending: i64| StatRow {
            version: StatRow::UNKNOWN_VERSION,
            name: name.to_string(),
            uri: state.rollout_uri(name),
            row_count: 0,
            fragment_count: 0,
            last_updated: 0,
            pending_wal_generations: pending,
            last_compaction: StatRow::NO_COMPACTION,
            total_compactions: 0,
            scanned_at: 0,
        };
        {
            let mut stats = state.stats.lock().await;
            stats.upsert(&seed("hot", 5)).await.unwrap(); // >= threshold
            stats.upsert(&seed("cold", 1)).await.unwrap(); // < threshold
                                                           // A generic store over threshold is swept too, as a generic task.
            let mut g = seed(&generic_target("ghot"), 7);
            g.uri = state.generic_uri("ghot");
            stats.upsert(&g).await.unwrap();
        }

        let queued = sweep_merge_wal_candidates(&state).await.unwrap();
        assert_eq!(
            queued, 2,
            "both over-threshold stores are swept, rollout and generic"
        );

        let tasks = state.task_store.list().await.unwrap();
        let merge_tasks: Vec<_> = tasks
            .iter()
            .filter(|t| t.kind == TaskKind::MergeWal)
            .collect();
        assert_eq!(merge_tasks.len(), 2);
        let mut targets: Vec<&str> = merge_tasks.iter().map(|t| t.target.as_str()).collect();
        targets.sort();
        assert_eq!(targets, vec!["generic:ghot", "hot"]);

        // Second sweep must de-dupe against the still-queued MergeWal.
        sweep_merge_wal_candidates(&state).await.unwrap();
        let merge_after = state
            .task_store
            .list()
            .await
            .unwrap()
            .into_iter()
            .filter(|t| t.kind == TaskKind::MergeWal)
            .count();
        assert_eq!(merge_after, 2, "duplicate MergeWal is de-duped");
        // And a second sweep reports 0 new tasks, not 2 no-ops.
        assert_eq!(sweep_merge_wal_candidates(&state).await.unwrap(), 0);
    }

    /// The per-tick cap bounds new tasks, not candidates: stores that already
    /// have a task in flight must not eat the budget and starve the rest.
    #[tokio::test]
    #[ignore = "needs etcd (ETCD_TEST_ENDPOINTS)"]
    async fn sweep_budget_is_spent_on_new_tasks_not_deduped_ones() {
        use crate::stats_store::StatRow;
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.merge_wal_min_generations = 1;
        let state = MasterState::new(cfg).await.unwrap();
        let seed = |name: &str, pending: i64| StatRow {
            version: StatRow::UNKNOWN_VERSION,
            name: name.to_string(),
            uri: state.rollout_uri(name),
            row_count: 0,
            fragment_count: 0,
            last_updated: 0,
            pending_wal_generations: pending,
            last_compaction: StatRow::NO_COMPACTION,
            total_compactions: 0,
            scanned_at: 0,
        };
        {
            let mut stats = state.stats.lock().await;
            // MAX_SWEEP_ENQUEUE stores with the biggest backlog...
            for i in 0..MAX_SWEEP_ENQUEUE {
                stats
                    .upsert(&seed(&format!("big-{i:03}"), 10_000))
                    .await
                    .unwrap();
            }
            // ...and one smaller store ranked below all of them.
            stats.upsert(&seed("small", 500)).await.unwrap();
        }
        // First sweep fills the cap with the big stores.
        assert_eq!(
            sweep_merge_wal_candidates(&state).await.unwrap(),
            MAX_SWEEP_ENQUEUE
        );
        // Second sweep: every big store dedupes; the budget must reach "small".
        assert_eq!(sweep_merge_wal_candidates(&state).await.unwrap(), 1);
        assert!(state
            .task_store
            .list()
            .await
            .unwrap()
            .iter()
            .any(|t| t.kind == TaskKind::MergeWal && t.target == "small"));
    }

    /// Minimal rollout record builder for tests (the core struct has no    /// `Default`).
    pub fn rollout_record(id: &str) -> lance_context_core::RolloutRecord {
        use chrono::TimeZone;
        lance_context_core::RolloutRecord {
            id: id.to_string(),
            rollout_id: "rollout-1".to_string(),
            problem_id: "problem-1".to_string(),
            dataset: None,
            sequence_order: 0,
            role: lance_context_core::ROLE_ASSISTANT.to_string(),
            created_at: Utc.timestamp_micros(1_700_000_000_000_000).unwrap(),
            content: Some("x".to_string()),
            content_type: "text/plain".to_string(),
            model_input_string: None,
            model_output_string: None,
            rationale: None,
            problem_text: None,
            user_metadata: None,
            input_tokens: None,
            output_tokens: None,
            num_input_tokens: None,
            num_output_tokens: None,
            output_logprobs: None,
            input_logprobs: None,
            ref_logprobs: None,
            loss_mask: None,
            advantage: None,
            reward: None,
            raw_reward: None,
            grader_id: None,
            score: None,
            include_in_training: None,
            exclude_reason: None,
            policy_version: None,
            relationships: vec![],
            binary_payload: None,
            payload_size: None,
            payload_checksum: None,
            artifact_type: None,
            metadata: None,
        }
    }
    #[tokio::test]
    #[ignore = "requires isolated ETCD_TEST_ENDPOINTS"]
    async fn controller_shared_capacity_keeps_index_moving_while_compaction_budget_is_full() {
        let dir = TempDir::new().unwrap();
        let mut cfg = config(&dir);
        cfg.task_concurrency = 1;
        cfg.merge_wal_concurrency = 0;
        let state = MasterState::new(cfg).await.unwrap();
        for name in ["exp", "other"] {
            let mut writer = RolloutStore::open(&state.rollout_uri(name)).await.unwrap();
            for n in 0..3 {
                writer
                    .add(&[rollout_record(&format!("row-{n}"))])
                    .await
                    .unwrap();
                writer.cleanup_own_shard().await.unwrap();
            }
        }
        let occupied = state
            .compaction_permits
            .clone()
            .acquire_owned()
            .await
            .unwrap();
        let compact = enqueue(&state, TaskKind::Compact, "exp").await.unwrap();
        let index = enqueue(&state, TaskKind::IndexId, "other").await.unwrap();
        let scheduler = spawn_scheduler(&state);
        let indexed = await_terminal(&state, &index.id).await;
        assert_eq!(indexed.state, TaskState::Done, "{indexed:?}");
        let waiting = state.task_store.get(&compact.id).await.unwrap().unwrap();
        assert_eq!(waiting.state, TaskState::Queued);
        assert_eq!(
            waiting.started_at, None,
            "no task may own storage while waiting for the compaction permit"
        );
        drop(occupied);
        let compacted = await_terminal(&state, &compact.id).await;
        assert_eq!(compacted.state, TaskState::Done, "{compacted:?}");
        for name in ["exp", "other"] {
            assert_eq!(
                lance::Dataset::open(&state.rollout_uri(name))
                    .await
                    .unwrap()
                    .count_rows(None)
                    .await
                    .unwrap(),
                3
            );
        }
        state.admission.begin_drain();
        tokio::time::timeout(Duration::from_secs(10), state.admission.wait_drained())
            .await
            .unwrap();
        scheduler.abort();
        let _ = scheduler.await;
    }
}

#[cfg(test)]
mod preparation_ownership_tests {
    use super::*;
    use lance_context_core::merge_write_scope::{checkpoint, MergeWriteScope};

    #[tokio::test]
    async fn quiet_ownership_watch_does_not_hide_idle_preparation() {
        let scope = MergeWriteScope::new();
        let result = tokio::time::timeout(
            Duration::from_secs(7),
            watch_preparation_ownership(&scope, Duration::from_secs(3), || {
                std::future::pending::<lance::Result<bool>>()
            }),
        )
        .await
        .unwrap();
        assert!(result.contains("made no progress"), "{result}");
    }

    #[tokio::test]
    async fn quiet_ownership_watch_keeps_observing_real_local_progress() {
        let scope = MergeWriteScope::new();
        let watch = watch_preparation_ownership(&scope, Duration::from_secs(3), || async {
            tokio::time::sleep(Duration::from_secs(5)).await;
            Ok(false)
        });
        let work = async {
            loop {
                scope.run(async { checkpoint() }).await;
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        };
        let result = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::select! {
                result = watch => result,
                () = work => unreachable!(),
            }
        })
        .await
        .unwrap();
        assert!(result.contains("claim lost"), "{result}");
        assert!(scope.completed_steps() > 10);
    }

    #[tokio::test]
    async fn preparation_read_retry_is_bounded_and_lease_loss_is_terminal() {
        for (responses, expected, expected_calls) in [
            (vec![Ok(false)], "claim lost", 1),
            (
                vec![Err("first timeout"), Err("second timeout")],
                "ownership read failed twice",
                2,
            ),
        ] {
            let scope = MergeWriteScope::new();
            let mut replies: VecDeque<_> = responses.into();
            let mut calls = 0;
            let result = tokio::time::timeout(
                Duration::from_secs(8),
                watch_preparation_ownership(&scope, Duration::from_secs(20), || {
                    calls += 1;
                    std::future::ready(replies.pop_front().unwrap().map_err(lance::Error::io))
                }),
            )
            .await
            .unwrap();
            assert!(result.contains(expected), "{result}");
            assert_eq!(calls, expected_calls);
        }
    }

    #[tokio::test]
    async fn productive_preparation_survives_read_errors_but_not_replaced_owner() {
        let scope = MergeWriteScope::new();
        let mut replies = VecDeque::from([
            Err("etcd timeout"),
            Ok(true),
            Err("later etcd timeout"),
            Ok(false),
        ]);
        let mut calls = 0;
        let work = async {
            loop {
                scope.run(async { checkpoint() }).await;
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        };
        let watch = watch_preparation_ownership(&scope, Duration::from_secs(3), || {
            calls += 1;
            std::future::ready(replies.pop_front().unwrap().map_err(lance::Error::io))
        });
        let result = tokio::time::timeout(Duration::from_secs(12), async {
            tokio::select! {
                result = watch => result,
                () = work => unreachable!(),
            }
        })
        .await
        .unwrap();
        assert!(result.contains("claim lost"), "{result}");
        assert_eq!(calls, 4);
        assert!(scope.completed_steps() > 4);
    }

    #[tokio::test]
    async fn preparation_read_retry_does_not_keep_idle_work_alive() {
        let scope = MergeWriteScope::new();
        let mut calls = 0;
        let result = tokio::time::timeout(
            Duration::from_secs(8),
            watch_preparation_ownership(&scope, Duration::from_secs(3), || {
                calls += 1;
                std::future::ready(if calls == 1 {
                    Err(lance::Error::io("etcd timeout"))
                } else {
                    Ok(true)
                })
            }),
        )
        .await
        .unwrap();
        assert!(result.contains("made no progress"), "{result}");
        assert_eq!(calls, 2);
    }
}
