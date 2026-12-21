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
/// [`MEMORY_RESERVED`] by the kind of consumer holding it. Labels `pool`:
/// `operator` | `native`; `consumer`: the name a consumer registers under,
/// up to its partition (`HashJoinInput`, `WorkerFlightDecode`, `Lance
/// Read`, one of a fixed set), `Scales` for the staged coordinator's other
/// buffers, or `other`.
pub const MEMORY_CONSUMER_RESERVED: &str = "sql_memory_consumer_reserved_bytes";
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
/// Bytes the streaming exchanges of the queries this node owns received over
/// the network. Labels: `compression` (the query's codec: `lz4` | `zstd` |
/// `none`), `size` (`wire`, as received | `uncompressed`, each compressed
/// buffer at its decoded length).
pub const EXCHANGE_BYTES: &str = "sql_exchange_bytes_total";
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

/// Requests of staged execution to its intermediate storage, failed ones
/// included. Labels: `phase` (`task` | `head` | `coordinator` | `cleanup` |
/// `retention`), `op` (`put` | `multipart_create` | `multipart_part` |
/// `multipart_complete` | `multipart_abort` | `get` | `ranged_get` | `head` |
/// `list` | `delete` | `delete_prefix` | `copy` | `rename`) and `object`
/// (`data` | `index` | `manifest` | `other`). A task attempt's requests are
/// counted on the node that ran it, when the attempt ends.
pub const SCALES_IO_REQUESTS: &str = "sql_scales_io_requests_total";
/// The requests of [`SCALES_IO_REQUESTS`] that failed. Labels: `phase`, `op`.
pub const SCALES_IO_FAILED_REQUESTS: &str = "sql_scales_io_failed_requests_total";
/// Bytes the successful GETs of intermediate storage returned. Labels:
/// `phase`, `object`.
pub const SCALES_IO_GET_BYTES: &str = "sql_scales_io_get_bytes_total";
/// Bytes of the PUTs and multipart parts to intermediate storage. Labels:
/// `phase`, `object`.
pub const SCALES_IO_PUT_BYTES: &str = "sql_scales_io_put_bytes_total";
/// GETs (`op="get"`) and PUTs or multipart parts (`op="put"`) by size: each
/// counts once, under the upper bound of its bucket (`size`: `256B` | `1KiB`
/// | `4KiB` | `16KiB` | `64KiB` | `256KiB` | `1MiB` | `4MiB` | `16MiB` |
/// `64MiB` | `larger`). Label: `phase`.
pub const SCALES_IO_REQUEST_SIZES: &str = "sql_scales_io_request_sizes_total";
/// Objects the listings of intermediate storage returned. Label: `phase`.
pub const SCALES_IO_LISTED_OBJECTS: &str = "sql_scales_io_listed_objects_total";
/// What the readers of intermediate outputs did. Labels: `phase`, `event`:
/// `open` (opened an object), `empty_open` (opened one for a partition
/// without rows), `index_read` (one pass over an object's index), `frame`
/// (delivered a frame), `restart` (started a read over after a failure).
pub const SCALES_IO_READER_EVENTS: &str = "sql_scales_io_reader_events_total";
/// Frame bytes the readers of intermediate outputs delivered. Labels:
/// `phase`, `delivery`: `first`, or `again` when a read that started over
/// delivered them a second time.
pub const SCALES_IO_DELIVERED_BYTES: &str = "sql_scales_io_delivered_bytes_total";
/// The intermediate storage requests of staged task attempts, by how the
/// attempt ended. Label `outcome`: `succeeded` | `failed` | `cancelled`.
pub const SCALES_ATTEMPT_IO_REQUESTS: &str = "sql_scales_attempt_io_requests_total";
/// Bytes this process's Lance reads asked for, before nearby ranges were
/// merged and large ones split (`kind="requested"`), read (`read`), and read
/// for requests whose callers had stopped waiting (`discarded`: read-ahead a
/// scan no longer wanted). Set from the process's running totals when a
/// query or a worker task ends and at each pool probe, like the two below.
pub const LANCE_READ_BYTES: &str = "sql_lance_read_bytes_total";
/// This process's physical Lance reads by size, each counted once under the
/// upper bound of its bucket. Label `size`: `64KiB` | `1MiB` | `8MiB` |
/// `larger`.
pub const LANCE_READS: &str = "sql_lance_reads_total";
/// Microseconds this process's Lance reads spent, summed over reads. Label
/// `phase`: `queue` (waiting to be issued: for an I/O slot, the stream's
/// read-ahead budget or reads of higher priority) | `reserve` (waiting for
/// the native budget) | `read` (on storage, retries included).
pub const LANCE_READ_TIME: &str = "sql_lance_read_time_microseconds_total";
/// Lookups in this node's caches of what Lance reads: the opened dataset
/// versions it keeps for reuse (`cache="dataset"`), and Lance's metadata
/// cache (`metadata`: manifests, deletion files, file metadata) and index
/// cache (`index`). Label `outcome`: `hit` | `miss` (loaded instead). Set
/// from the caches' running totals every quarter second, like the two below.
pub const LANCE_CACHE_LOOKUPS: &str = "sql_lance_cache_lookups_total";
/// Entries these caches hold. Label: `cache`.
pub const LANCE_CACHE_ENTRIES: &str = "sql_lance_cache_entries";
/// Bytes the entries of Lance's metadata and index caches take. Label:
/// `cache`.
pub const LANCE_CACHE_BYTES: &str = "sql_lance_cache_bytes";
/// Spill directories of stopped processes that this node's sweeps removed.
pub const SPILL_SWEPT_DIRECTORIES: &str = "sql_spill_swept_directories_total";
/// Bytes of the files in the spill directories this node's sweeps removed.
pub const SPILL_SWEPT_BYTES: &str = "sql_spill_swept_bytes_total";
/// Spill roots or directories this node's sweeps could not list, lock or
/// remove (each tried again at the next sweep).
pub const SPILL_SWEEP_ERRORS: &str = "sql_spill_sweep_errors_total";

/// A sweep of the spill roots ended.
#[cfg_attr(not(feature = "metrics"), allow(unused_variables))]
pub(crate) fn spill_swept(sweep: &crate::resources::SpillSweep) {
    #[cfg(feature = "metrics")]
    {
        metrics::counter!(SPILL_SWEPT_DIRECTORIES).increment(sweep.removed_directories);
        metrics::counter!(SPILL_SWEPT_BYTES).increment(sweep.removed_bytes);
        metrics::counter!(SPILL_SWEEP_ERRORS).increment(sweep.errors);
    }
}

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
        if let Some((exchange, compression)) = counters.exchange.as_ref().and_then(|exchange| {
            let compression = exchange.compression?;
            (exchange.wire_bytes > 0).then_some((exchange, compression.as_str()))
        }) {
            for (size, bytes) in [
                ("wire", exchange.wire_bytes),
                ("uncompressed", exchange.uncompressed_bytes),
            ] {
                metrics::counter!(EXCHANGE_BYTES, "compression" => compression, "size" => size)
                    .increment(bytes);
            }
        }
        if counters.task_retries > 0 {
            metrics::counter!(TASK_RETRIES).increment(counters.task_retries);
        }
        if counters.recomputed_tasks > 0 {
            metrics::counter!(TASK_RECOMPUTES).increment(counters.recomputed_tasks);
        }
    }
    lance_reads();
}

/// Publish the running totals of this process's Lance reads.
pub(crate) fn lance_reads() {
    #[cfg(feature = "metrics")]
    {
        use lance_io::scheduler::{bytes_read_counter, read_detail_counters};
        let detail = read_detail_counters();
        for (kind, bytes) in [
            ("requested", detail.requested_bytes),
            ("read", bytes_read_counter()),
            ("discarded", detail.discarded_bytes),
        ] {
            metrics::counter!(LANCE_READ_BYTES, "kind" => kind).absolute(bytes);
        }
        for (size, reads) in ["64KiB", "1MiB", "8MiB", "larger"]
            .into_iter()
            .zip(detail.reads_by_size)
        {
            metrics::counter!(LANCE_READS, "size" => size).absolute(reads);
        }
        for (phase, nanos) in [
            ("queue", detail.queue_nanos),
            ("reserve", detail.reserve_nanos),
            ("read", detail.read_nanos),
        ] {
            metrics::counter!(LANCE_READ_TIME, "phase" => phase).absolute(nanos / 1_000);
        }
    }
}

/// Publish what this node's caches of Lance reads hold, and their lookups
/// so far.
#[cfg(feature = "metrics")]
pub(crate) fn lance_caches(caches: &crate::source::OpenerCaches) {
    for (cache, figures) in [
        ("dataset", &caches.datasets),
        ("metadata", &caches.metadata),
        ("index", &caches.index),
    ] {
        metrics::counter!(LANCE_CACHE_LOOKUPS, "cache" => cache, "outcome" => "hit")
            .absolute(figures.hits);
        metrics::counter!(LANCE_CACHE_LOOKUPS, "cache" => cache, "outcome" => "miss")
            .absolute(figures.misses);
        metrics::gauge!(LANCE_CACHE_ENTRIES, "cache" => cache).set(figures.entries as f64);
        if let Some(bytes) = figures.bytes {
            metrics::gauge!(LANCE_CACHE_BYTES, "cache" => cache).set(bytes as f64);
        }
    }
}

/// A scope of intermediate storage requests ended: a task attempt, the head
/// stage or the coordination of a staged query, a cleanup or a retention pass.
#[cfg_attr(not(feature = "metrics"), allow(unused_variables))]
pub(crate) fn scales_io(
    phase: crate::scales::io::Phase,
    outcome: crate::scales::io::Outcome,
    io: &crate::scales::io::IoSummary,
) {
    #[cfg(feature = "metrics")]
    {
        use crate::scales::io::{Phase, KINDS, OPS, SIZE_LABELS};
        let label = phase.label();
        for (op, kinds) in OPS.iter().zip(&io.requests) {
            for (kind, &count) in KINDS.iter().zip(kinds) {
                if count > 0 {
                    metrics::counter!(SCALES_IO_REQUESTS, "phase" => label, "op" => op.label(),
                        "object" => kind.label())
                    .increment(count);
                }
            }
        }
        for (op, &count) in OPS.iter().zip(&io.failed) {
            if count > 0 {
                metrics::counter!(SCALES_IO_FAILED_REQUESTS, "phase" => label, "op" => op.label())
                    .increment(count);
            }
        }
        for (name, bytes) in [
            (SCALES_IO_GET_BYTES, &io.requested_bytes),
            (SCALES_IO_PUT_BYTES, &io.written_bytes),
        ] {
            for (kind, &bytes) in KINDS.iter().zip(bytes) {
                if bytes > 0 {
                    metrics::counter!(name, "phase" => label, "object" => kind.label())
                        .increment(bytes);
                }
            }
        }
        for (op, sizes) in [("get", &io.get_sizes), ("put", &io.put_sizes)] {
            for (size, &count) in SIZE_LABELS.iter().zip(sizes) {
                if count > 0 {
                    metrics::counter!(SCALES_IO_REQUEST_SIZES, "phase" => label, "op" => op,
                        "size" => *size)
                    .increment(count);
                }
            }
        }
        if io.listed_objects > 0 {
            metrics::counter!(SCALES_IO_LISTED_OBJECTS, "phase" => label)
                .increment(io.listed_objects);
        }
        for (event, count) in [
            ("open", io.readers),
            ("empty_open", io.empty_readers),
            ("index_read", io.index_reads),
            ("frame", io.frames),
            ("restart", io.read_restarts),
        ] {
            if count > 0 {
                metrics::counter!(SCALES_IO_READER_EVENTS, "phase" => label, "event" => event)
                    .increment(count);
            }
        }
        for (delivery, bytes) in [("first", io.used_bytes), ("again", io.reread_bytes)] {
            if bytes > 0 {
                metrics::counter!(SCALES_IO_DELIVERED_BYTES, "phase" => label,
                    "delivery" => delivery)
                .increment(bytes);
            }
        }
        let requests = io.total_requests();
        if phase == Phase::Task && requests > 0 {
            metrics::counter!(SCALES_ATTEMPT_IO_REQUESTS, "outcome" => outcome.label())
                .increment(requests);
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
        lance_reads();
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
    lance_reads();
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
    use crate::distributed::Compression;
    use crate::service::handle::ExchangeStats;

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
    fn intermediate_storage_scopes_are_counted_when_they_end() {
        use crate::scales::io::{IoCounters, IoSummary, ObjectKind, Op, Outcome, Phase};
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        metrics::with_local_recorder(&recorder, || {
            let task = IoCounters::new(Phase::Task);
            task.request(Op::Head, ObjectKind::Data);
            task.request(Op::RangedGet, ObjectKind::Index);
            task.failed(Op::RangedGet);
            task.reader_opened(true);
            task.index_read();
            task.frame(100, false);
            task.frame(40, true);
            task.read_restarted();
            task.finished(false);
            // A scope reaches the metrics once, when it ends.
            assert!(series(&snapshotter).is_empty());
            drop(task);
            let mut cleanup = IoSummary::default();
            cleanup.requests[Op::DeletePrefix as usize][ObjectKind::Other as usize] = 2;
            cleanup.requested_bytes[ObjectKind::Manifest as usize] = 7;
            cleanup.written_bytes[ObjectKind::Index as usize] = 9;
            cleanup.get_sizes[0] = 1;
            cleanup.put_sizes[10] = 3;
            cleanup.listed_objects = 5;
            // Cleanup scopes have no attempt outcome.
            scales_io(Phase::Cleanup, Outcome::Cancelled, &cleanup);
        });
        let series = series(&snapshotter);
        let counter = |name: &str, labels: &[&str]| value(&series, name, labels);
        let one = Some(&DebugValue::Counter(1));
        assert_eq!(
            counter(
                SCALES_IO_REQUESTS,
                &["object=data", "op=head", "phase=task"]
            ),
            one
        );
        assert_eq!(
            counter(
                SCALES_IO_REQUESTS,
                &["object=index", "op=ranged_get", "phase=task"]
            ),
            one
        );
        assert_eq!(
            counter(SCALES_IO_FAILED_REQUESTS, &["op=ranged_get", "phase=task"]),
            one
        );
        for event in ["open", "empty_open", "index_read", "restart"] {
            assert_eq!(
                counter(
                    SCALES_IO_READER_EVENTS,
                    &[&format!("event={event}"), "phase=task"]
                ),
                one,
                "{event}"
            );
        }
        assert_eq!(
            counter(SCALES_IO_READER_EVENTS, &["event=frame", "phase=task"]),
            Some(&DebugValue::Counter(2))
        );
        assert_eq!(
            counter(SCALES_IO_DELIVERED_BYTES, &["delivery=first", "phase=task"]),
            Some(&DebugValue::Counter(100))
        );
        assert_eq!(
            counter(SCALES_IO_DELIVERED_BYTES, &["delivery=again", "phase=task"]),
            Some(&DebugValue::Counter(40))
        );
        assert_eq!(
            counter(SCALES_ATTEMPT_IO_REQUESTS, &["outcome=failed"]),
            Some(&DebugValue::Counter(2))
        );
        assert_eq!(
            counter(
                SCALES_IO_REQUESTS,
                &["object=other", "op=delete_prefix", "phase=cleanup"]
            ),
            Some(&DebugValue::Counter(2))
        );
        assert_eq!(
            counter(SCALES_IO_GET_BYTES, &["object=manifest", "phase=cleanup"]),
            Some(&DebugValue::Counter(7))
        );
        assert_eq!(
            counter(SCALES_IO_PUT_BYTES, &["object=index", "phase=cleanup"]),
            Some(&DebugValue::Counter(9))
        );
        assert_eq!(
            counter(
                SCALES_IO_REQUEST_SIZES,
                &["op=get", "phase=cleanup", "size=256B"]
            ),
            one
        );
        assert_eq!(
            counter(
                SCALES_IO_REQUEST_SIZES,
                &["op=put", "phase=cleanup", "size=larger"]
            ),
            Some(&DebugValue::Counter(3))
        );
        assert_eq!(
            counter(SCALES_IO_LISTED_OBJECTS, &["phase=cleanup"]),
            Some(&DebugValue::Counter(5))
        );
        // Zero counts make no series; only task attempts have an outcome.
        let names: Vec<_> = series
            .iter()
            .map(|(_, name, labels, _)| (name, labels))
            .collect();
        assert_eq!(names.len(), 17, "{names:?}");
    }

    #[test]
    fn lance_reads_publish_the_process_totals() {
        let before = lance_io::scheduler::read_detail_counters();
        let read_before = lance_io::scheduler::bytes_read_counter();
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        metrics::with_local_recorder(&recorder, lance_reads);
        let series = series(&snapshotter);
        let counter = |name: &str, label: String| match value(&series, name, &[label.as_str()]) {
            Some(DebugValue::Counter(value)) => *value,
            other => panic!("{name} {label}: {other:?}"),
        };
        // Other tests read at the same time: the totals only grow.
        assert!(counter(LANCE_READ_BYTES, "kind=requested".into()) >= before.requested_bytes);
        assert!(counter(LANCE_READ_BYTES, "kind=read".into()) >= read_before);
        assert!(counter(LANCE_READ_BYTES, "kind=discarded".into()) >= before.discarded_bytes);
        for (size, reads) in ["64KiB", "1MiB", "8MiB", "larger"]
            .into_iter()
            .zip(before.reads_by_size)
        {
            assert!(counter(LANCE_READS, format!("size={size}")) >= reads);
        }
        for (phase, nanos) in [
            ("queue", before.queue_nanos),
            ("reserve", before.reserve_nanos),
            ("read", before.read_nanos),
        ] {
            assert!(counter(LANCE_READ_TIME, format!("phase={phase}")) >= nanos / 1_000);
        }
        assert_eq!(series.len(), 10, "{series:?}");
    }

    #[test]
    fn lance_caches_publish_their_lookups_entries_and_bytes() {
        let figures = |n: u64, bytes| crate::source::CacheFigures {
            hits: n,
            misses: n + 1,
            entries: n + 2,
            bytes,
        };
        let caches = crate::source::OpenerCaches {
            datasets: figures(1, None),
            metadata: figures(10, Some(4096)),
            index: figures(100, Some(0)),
        };
        let recorder = DebuggingRecorder::new();
        let snapshotter = recorder.snapshotter();
        metrics::with_local_recorder(&recorder, || lance_caches(&caches));
        let series = series(&snapshotter);
        for (cache, n) in [("dataset", 1), ("metadata", 10), ("index", 100)] {
            let cache = format!("cache={cache}");
            for (outcome, count) in [("hit", n), ("miss", n + 1)] {
                let outcome = format!("outcome={outcome}");
                assert_eq!(
                    value(
                        &series,
                        LANCE_CACHE_LOOKUPS,
                        &[cache.as_str(), outcome.as_str()]
                    ),
                    Some(&DebugValue::Counter(count)),
                    "{cache} {outcome}"
                );
            }
            assert_eq!(
                value(&series, LANCE_CACHE_ENTRIES, &[cache.as_str()]),
                Some(&DebugValue::Gauge(((n + 2) as f64).into()))
            );
        }
        // Opened dataset versions are not weighed.
        assert_eq!(value(&series, LANCE_CACHE_BYTES, &["cache=dataset"]), None);
        assert_eq!(
            value(&series, LANCE_CACHE_BYTES, &["cache=metadata"]),
            Some(&DebugValue::Gauge(4096.0.into()))
        );
        assert_eq!(
            value(&series, LANCE_CACHE_BYTES, &["cache=index"]),
            Some(&DebugValue::Gauge(0.0.into()))
        );
        assert_eq!(series.len(), 11, "{series:?}");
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
                exchange: Some(ExchangeStats {
                    compression: Some(Compression::Zstd),
                    wire_bytes: 17_931,
                    uncompressed_bytes: 52_000,
                    ..Default::default()
                }),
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
        for (size, bytes) in [("wire", 17_931), ("uncompressed", 52_000)] {
            assert_eq!(
                counter(
                    EXCHANGE_BYTES,
                    &["compression=zstd", &format!("size={size}")]
                ),
                Some(&DebugValue::Counter(bytes))
            );
        }
        // The local query exchanged nothing, so it adds no series.
        assert_eq!(
            series
                .iter()
                .filter(|(_, name, _, _)| name == EXCHANGE_BYTES)
                .count(),
            2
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
