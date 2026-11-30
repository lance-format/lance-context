# Index task observability

Indexing can stop making useful progress while the Master process stays healthy.
Check queue observations, running phases, task outcomes and discovery decisions
together. These signals do not change scheduling, ownership, cancellation or
index publication.

| Metric | Meaning |
| --- | --- |
| `master_index_queue_depth` | Index tasks still in the controller's shared queue, including dependency chains and tasks blocked on admission. |
| `master_index_queue_oldest_age_seconds` | Age since enqueue of the oldest queued index task. Unlike schedule-to-bind timing, this includes tasks that have not started. |
| `master_index_queue_snapshot_available` | `1` for a readable observation; `0` on followers, known watch disconnection, or unreadable queue records. |
| `master_index_queue_observed_timestamp_seconds` | Unix time when the controller sampled its local informer. This is not a new linearizable etcd read. |
| `master_index_in_flight{phase}` | Number of currently executing local index phases. |
| `master_index_oldest_inflight_seconds{phase}` | Age of the oldest executing phase; zero when idle. A long-running phase can still be making progress. |
| `master_index_metrics_timestamp_seconds` | Unix time of the local execution sample. |
| `master_index_phase_duration_seconds{phase}` | Elapsed time of completed or abandoned phases, including failures. Preserves the existing request-scale buckets through 60 seconds for rolling-upgrade compatibility. Longer samples still contribute to `+Inf`, `_sum`, and `_count`. |
| `master_index_phase_outcomes_total{phase,outcome}` | `success`, `error` or `cancelled` local phase outcomes. Cancellation does not establish whether a remote commit succeeded. |
| `master_index_sweep_skips_total{reason}` | Skip events: `cooldown`, `active_task`, `empty_base` or `covered`. This is not a current table inventory or a coverage percentage. |

The prepared path records `prepare`, `commit_wait` and `commit`. Commit timing
includes reconciliation of a previous maintenance execution. Ordinary indexing
under ownership records `inline`; retained-snapshot preparation records
`snapshot`. These paths remain separate so ordinary maintenance cannot be mistaken
for a successful retained snapshot.

Previously, a preparation or commit-wait error returned before its duration was
recorded. Their duration histograms now include errors and local cancellation.
Outcomes stay on a counter instead of multiplying histogram buckets by outcome.
Task IDs, dataset names and error messages stay in logs, not metric labels.

Execution observations are sampled every five seconds. The controller samples
the index queue on its existing one-second recovery tick. Queue membership and
the oldest enqueue time are updated incrementally from the existing informer;
there are no additional etcd or storage requests or per-event queue scans.

For dashboards and alerts:

- Sum local in-flight counts across Masters; use the maximum for oldest age.
- For shared queue gauges, select an available, recently sampled controller
  observation before taking the maximum across Masters. Never sum them.
- Treat unavailable/stale observations as unknown, not an empty queue. Monitor
  exporter/controller availability separately from backlog alerts.
- Keep `master_tasks_total{kind="index_id",result="failed"}` and
  `master_task_cooldowns_total{kind="index-id"}` alerts. The existing cooldown
  counter reports entries/re-entries, not the number of targets currently cooling.
- Use schedule-to-bind quantiles only for tasks that started. Per-process
  quantiles are not fleet quantiles, and cannot detect a task still waiting.
- Alert thresholds should reflect table size and the workload's resume budget.
  A slow index build alone does not authorize aborting a fenced execution.
