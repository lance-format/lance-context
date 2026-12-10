//! Prometheus metrics of the SQL engine.
//!
//! Emitted through the `metrics` facade when the `metrics` feature is on
//! (the default). Without it every function here does nothing and the crate
//! takes no `metrics` dependency. The embedding application's recorder
//! exports the series, and `lance-context-metrics` describes them.
//!
//! Labels are bounded: backends, query states, error codes and fixed
//! outcomes. Per-query detail (stages, per-stage rows and bytes) is in each
//! query's statistics, never in labels.

use std::time::Duration;

use crate::error::ErrorCode;
use crate::service::handle::ExecutionCounters;
use crate::service::{Backend, QueryState};

/// Queries that finished executing on this node, their owner. Labels:
/// `mode` (`single` | `streaming` | `scales`), `state` (`succeeded` |
/// `failed` | `cancelled` | `expired`).
pub const QUERIES: &str = "sql_queries_total";
/// Submission-to-completion time of the queries that succeeded. Label:
/// `mode`. Failures are counted by [`QUERIES`], not timed.
pub const QUERY_DURATION: &str = "sql_query_duration_seconds";
/// Submissions that created no query (invalid SQL, overload, ...). Label:
/// `code`, the error code.
pub const REJECTED: &str = "sql_rejected_total";
/// Queries executing on this node now.
pub const RUNNING_QUERIES: &str = "sql_running_queries";
/// Queries waiting to run on this node, their owner. Label `class`:
/// `interactive` | `heavy`.
pub const QUEUED_QUERIES: &str = "sql_queued_queries";
/// Estimated state that cannot spill the running queries hold in this
/// node's admission budget.
pub const ADMITTED_MEMORY: &str = "sql_admitted_memory_bytes";
/// Current reservation capacity in this process's SQL node pools. Label
/// `pool`: `operator` | `native`. These are not allocated bytes or RSS.
pub const MEMORY_RESERVED: &str = "sql_memory_reserved_bytes";
/// Total configured capacity of live SQL node pools, including those kept
/// alive by retained reservations. Label `pool`: `operator` | `native`.
pub const MEMORY_LIMIT: &str = "sql_memory_limit_bytes";
/// Refused node-pool reservation requests. Label `pool`: `operator` |
/// `native`. Spilling or optional-cache bypass may still let a query succeed.
/// Query-only limit refusals are not counted here.
pub const MEMORY_REFUSALS: &str = "sql_memory_reservation_refusals_total";
/// Distributed tasks of the queries this node owns. Label `placement`:
/// `owner` (run by this node) | `remote` (run by another member).
pub const EXECUTION_TASKS: &str = "sql_execution_tasks_total";
/// Bytes the stages of the queries this node owns read from each other over
/// the network, or in staged execution wrote to the intermediate storage.
pub const SHUFFLE_BYTES: &str = "sql_shuffle_bytes_total";
/// Staged task attempts of the queries this node owns that failed and ran
/// again.
pub const TASK_RETRIES: &str = "sql_task_retries_total";
/// Staged tasks of the queries this node owns that ran again because
/// committed intermediate outputs were lost.
pub const TASK_RECOMPUTES: &str = "sql_task_recomputes_total";
/// Distributed tasks this node's worker was asked to run, for any member's
/// queries. Label `outcome`: `admitted` | `rejected` (at the task limit).
pub const WORKER_TASKS: &str = "sql_worker_tasks_total";
/// Distributed tasks this node's worker runs now.
pub const WORKER_RUNNING_TASKS: &str = "sql_worker_running_tasks";
/// Worker calls refused because they lacked the pool secret.
pub const WORKER_REFUSED_CALLS: &str = "sql_worker_refused_calls_total";
/// Pool members, this node included, ready to run tasks at the last probe.
pub const POOL_READY_MEMBERS: &str = "sql_pool_ready_members";
/// Capacity requests (pipeline reservations and staged task requests)
/// waiting for this node's worker to free task slots.
pub const WORKER_QUEUED_REQUESTS: &str = "sql_worker_queued_requests";
/// Task slots the waiting worker capacity requests ask for in all.
pub const WORKER_QUEUED_TASK_SLOTS: &str = "sql_worker_queued_task_slots";
/// How long each worker capacity request that got its task slots waited for
/// them, zero when they were free at once.
pub const WORKER_QUEUE_WAIT: &str = "sql_worker_queue_wait_seconds";
/// Worker capacity requests that left the queue without task slots. Label
/// `reason`: `expired` (it reached its wait limit) | `cancelled` (its caller
/// left) | `closed` (the worker began draining).
pub const WORKER_UNSERVED_REQUESTS: &str = "sql_worker_unserved_requests_total";

/// A query finished executing.
#[cfg_attr(not(feature = "metrics"), allow(unused_variables))]
pub(crate) fn query_finished(
    mode: Backend,
    state: QueryState,
    elapsed: Duration,
    counters: &ExecutionCounters,
) {
    #[cfg(feature = "metrics")]
    {
        let mode = backend_label(mode);
        metrics::counter!(QUERIES, "mode" => mode, "state" => state_label(state)).increment(1);
        if state == QueryState::Succeeded {
            metrics::histogram!(QUERY_DURATION, "mode" => mode).record(elapsed.as_secs_f64());
        }
        let remote = counters.remote_execution_tasks;
        let owner = counters.execution_tasks.saturating_sub(remote);
        if owner > 0 {
            metrics::counter!(EXECUTION_TASKS, "placement" => "owner").increment(owner);
        }
        if remote > 0 {
            metrics::counter!(EXECUTION_TASKS, "placement" => "remote").increment(remote);
        }
        if let Some(bytes) = counters.shuffle_bytes.filter(|bytes| *bytes > 0) {
            metrics::counter!(SHUFFLE_BYTES).increment(bytes);
        }
        if counters.task_retries > 0 {
            metrics::counter!(TASK_RETRIES).increment(counters.task_retries);
        }
        if counters.recomputed_tasks > 0 {
            metrics::counter!(TASK_RECOMPUTES).increment(counters.recomputed_tasks);
        }
    }
}

/// The admission queue changed: queries waiting per class (interactive,
/// heavy) and the memory the running ones hold.
#[cfg_attr(not(feature = "metrics"), allow(unused_variables))]
pub(crate) fn admission(waiting: [usize; 2], memory: u64) {
    #[cfg(feature = "metrics")]
    {
        metrics::gauge!(QUEUED_QUERIES, "class" => "interactive").set(waiting[0] as f64);
        metrics::gauge!(QUEUED_QUERIES, "class" => "heavy").set(waiting[1] as f64);
        metrics::gauge!(ADMITTED_MEMORY).set(memory as f64);
    }
}

/// A submission failed before it created a query.
#[cfg_attr(not(feature = "metrics"), allow(unused_variables))]
pub(crate) fn rejected(code: ErrorCode) {
    #[cfg(feature = "metrics")]
    metrics::counter!(REJECTED, "code" => code.as_str()).increment(1);
}

/// Counts a query as running while it lives.
pub(crate) struct Running(());

impl Running {
    pub(crate) fn start() -> Self {
        #[cfg(feature = "metrics")]
        metrics::gauge!(RUNNING_QUERIES).increment(1.0);
        Self(())
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        #[cfg(feature = "metrics")]
        metrics::gauge!(RUNNING_QUERIES).decrement(1.0);
    }
}

/// The worker was asked to run a task.
#[cfg_attr(not(feature = "metrics"), allow(unused_variables))]
pub(crate) fn worker_task(admitted: bool) {
    #[cfg(feature = "metrics")]
    {
        let outcome = if admitted { "admitted" } else { "rejected" };
        metrics::counter!(WORKER_TASKS, "outcome" => outcome).increment(1);
    }
}

/// Counts a worker task as running while it lives.
pub(crate) struct WorkerTask(());

impl WorkerTask {
    pub(crate) fn start() -> Self {
        #[cfg(feature = "metrics")]
        metrics::gauge!(WORKER_RUNNING_TASKS).increment(1.0);
        Self(())
    }
}

impl Drop for WorkerTask {
    fn drop(&mut self) {
        #[cfg(feature = "metrics")]
        metrics::gauge!(WORKER_RUNNING_TASKS).decrement(1.0);
    }
}

/// The worker refused a call that lacked the pool secret.
pub(crate) fn worker_call_refused() {
    #[cfg(feature = "metrics")]
    metrics::counter!(WORKER_REFUSED_CALLS).increment(1);
}

/// The pool's members were probed.
#[cfg_attr(not(feature = "metrics"), allow(unused_variables))]
pub(crate) fn pool_probed(ready_members: usize) {
    #[cfg(feature = "metrics")]
    metrics::gauge!(POOL_READY_MEMBERS).set(ready_members as f64);
}

/// How a capacity request left the worker's queue.
#[derive(Clone, Copy, Debug)]
pub(crate) enum QueueExit {
    Granted,
    Expired,
    Cancelled,
    Closed,
}

#[cfg(feature = "metrics")]
impl QueueExit {
    /// The `reason` label of a request that left without task slots.
    fn unserved_reason(self) -> Option<&'static str> {
        match self {
            Self::Granted => None,
            Self::Expired => Some("expired"),
            Self::Cancelled => Some("cancelled"),
            Self::Closed => Some("closed"),
        }
    }
}

/// A worker capacity queue started. Its gauges read zero, rather than being
/// absent, until requests wait.
pub(crate) fn worker_queue_started() {
    #[cfg(feature = "metrics")]
    {
        metrics::gauge!(WORKER_QUEUED_REQUESTS).increment(0.0);
        metrics::gauge!(WORKER_QUEUED_TASK_SLOTS).increment(0.0);
    }
}

/// A capacity request got free task slots without waiting.
pub(crate) fn worker_request_granted_at_once() {
    #[cfg(feature = "metrics")]
    metrics::histogram!(WORKER_QUEUE_WAIT).record(0.0);
}

/// A capacity request for `slots` task slots joined the worker's queue. The
/// gauges change by deltas, so several workers in one process add up.
#[cfg_attr(not(feature = "metrics"), allow(unused_variables))]
pub(crate) fn worker_request_queued(slots: u32) {
    #[cfg(feature = "metrics")]
    {
        metrics::gauge!(WORKER_QUEUED_REQUESTS).increment(1.0);
        metrics::gauge!(WORKER_QUEUED_TASK_SLOTS).increment(f64::from(slots));
    }
}

/// A queued capacity request for `slots` task slots left the worker's queue
/// after waiting `waited`. Only granted requests' waits are timed; the others
/// are counted by reason, so the wait histogram carries no labels.
#[cfg_attr(not(feature = "metrics"), allow(unused_variables))]
pub(crate) fn worker_request_left_queue(slots: u32, waited: Duration, exit: QueueExit) {
    #[cfg(feature = "metrics")]
    {
        metrics::gauge!(WORKER_QUEUED_REQUESTS).decrement(1.0);
        metrics::gauge!(WORKER_QUEUED_TASK_SLOTS).decrement(f64::from(slots));
        match exit.unserved_reason() {
            None => metrics::histogram!(WORKER_QUEUE_WAIT).record(waited.as_secs_f64()),
            Some(reason) => {
                metrics::counter!(WORKER_UNSERVED_REQUESTS, "reason" => reason).increment(1)
            }
        }
    }
}

#[cfg(feature = "metrics")]
fn backend_label(mode: Backend) -> &'static str {
    match mode {
        Backend::Single => "single",
        Backend::Streaming => "streaming",
        Backend::Scales => "scales",
    }
}

#[cfg(feature = "metrics")]
fn state_label(state: QueryState) -> &'static str {
    match state {
        QueryState::Queued => "queued",
        QueryState::Running => "running",
        QueryState::Succeeded => "succeeded",
        QueryState::Failed => "failed",
        QueryState::Cancelled => "cancelled",
        QueryState::Expired => "expired",
    }
}

#[cfg(all(test, feature = "metrics"))]
mod tests {
    use metrics_util::debugging::{DebugValue, DebuggingRecorder, Snapshotter};
    use metrics_util::MetricKind;

    use super::*;

    /// Every series in the snapshot as `(kind, name, sorted labels, value)`.
    fn series(snapshotter: &Snapshotter) -> Vec<(MetricKind, String, Vec<String>, DebugValue)> {
        snapshotter
            .snapshot()
            .into_vec()
            .into_iter()
            .map(|(key, _, _, value)| {
                let mut labels: Vec<String> = key
                    .key()
                    .labels()
                    .map(|label| format!("{}={}", label.key(), label.value()))
                    .collect();
                labels.sort();
                (key.kind(), key.key().name().to_string(), labels, value)
            })
            .collect()
    }

    fn value<'a>(
        series: &'a [(MetricKind, String, Vec<String>, DebugValue)],
        name: &str,
        labels: &[&str],
    ) -> Option<&'a DebugValue> {
        series
            .iter()
            .find(|(_, found, found_labels, _)| found == name && found_labels == labels)
            .map(|(_, _, _, value)| value)
    }

    #[test]
    fn queries_tasks_and_workers_are_counted_with_bounded_labels() {
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        metrics::with_local_recorder(&recorder, || {
            // A snapshot drains histogram samples, so the gauges are checked
            // while running before anything is timed.
            let task = WorkerTask::start();
            let running = Running::start();
            let series = series(&snapshotter);
            for gauge in [WORKER_RUNNING_TASKS, RUNNING_QUERIES] {
                assert_eq!(
                    value(&series, gauge, &[]),
                    Some(&DebugValue::Gauge(1.0.into()))
                );
            }
            drop(task);
            let distributed = ExecutionCounters {
                execution_tasks: 6,
                remote_execution_tasks: 3,
                task_retries: 2,
                placement_waits: 0,
                recomputed_tasks: 3,
                shuffle_bytes: Some(17_931),
                charged_output_bytes: None,
                stages: Vec::new(),
                adaptive: Vec::new(),
                adaptive_joins: Vec::new(),
                reused_stages: Vec::new(),
                cached_stages: Vec::new(),
                range_stages: Vec::new(),
                kept_range_windows: Vec::new(),
            };
            query_finished(
                Backend::Streaming,
                QueryState::Succeeded,
                Duration::from_millis(250),
                &distributed,
            );
            drop(running);
            query_finished(
                Backend::Single,
                QueryState::Failed,
                Duration::from_secs(1),
                &ExecutionCounters::local(),
            );
            rejected(ErrorCode::InvalidSql);
            worker_task(true);
            worker_task(false);
            worker_call_refused();
            pool_probed(2);
        });
        let series = series(&snapshotter);
        let counter = |name: &str, labels: &[&str]| value(&series, name, labels);
        assert_eq!(
            counter(QUERIES, &["mode=streaming", "state=succeeded"]),
            Some(&DebugValue::Counter(1))
        );
        assert_eq!(
            counter(QUERIES, &["mode=single", "state=failed"]),
            Some(&DebugValue::Counter(1))
        );
        // Only successes are timed.
        let Some(DebugValue::Histogram(samples)) = counter(QUERY_DURATION, &["mode=streaming"])
        else {
            panic!("the streaming query's duration is recorded: {series:?}");
        };
        assert_eq!(samples.len(), 1);
        assert_eq!(counter(QUERY_DURATION, &["mode=single"]), None);
        assert_eq!(
            counter(EXECUTION_TASKS, &["placement=owner"]),
            Some(&DebugValue::Counter(3))
        );
        assert_eq!(
            counter(EXECUTION_TASKS, &["placement=remote"]),
            Some(&DebugValue::Counter(3))
        );
        assert_eq!(
            counter(SHUFFLE_BYTES, &[]),
            Some(&DebugValue::Counter(17_931))
        );
        assert_eq!(counter(TASK_RETRIES, &[]), Some(&DebugValue::Counter(2)));
        assert_eq!(counter(TASK_RECOMPUTES, &[]), Some(&DebugValue::Counter(3)));
        assert_eq!(
            counter(REJECTED, &["code=invalid_sql"]),
            Some(&DebugValue::Counter(1))
        );
        assert_eq!(
            counter(WORKER_TASKS, &["outcome=admitted"]),
            Some(&DebugValue::Counter(1))
        );
        assert_eq!(
            counter(WORKER_TASKS, &["outcome=rejected"]),
            Some(&DebugValue::Counter(1))
        );
        assert_eq!(
            counter(WORKER_REFUSED_CALLS, &[]),
            Some(&DebugValue::Counter(1))
        );
        // The guards leave nothing running.
        assert_eq!(
            counter(RUNNING_QUERIES, &[]),
            Some(&DebugValue::Gauge(0.0.into()))
        );
        assert_eq!(
            counter(WORKER_RUNNING_TASKS, &[]),
            Some(&DebugValue::Gauge(0.0.into()))
        );
        assert_eq!(
            counter(POOL_READY_MEMBERS, &[]),
            Some(&DebugValue::Gauge(2.0.into()))
        );
    }
}
