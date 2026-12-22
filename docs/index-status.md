# Per-table index diagnostics

`GET /api/v1/experiments/{target}/index-status` reports the observed base-table
index coverage and the table's maintenance state. It supports rollout targets
(`experiment-name`), generic targets (`generic:table-name`), and the configured
registered store kind (`app:table-name`). Targets resolve through their registry;
this endpoint does not accept a storage URI or create missing tables.

```sh
curl --fail-with-body \
  "http://localhost:8080/api/v1/experiments/app:table-name/index-status"
```

This is an operator diagnostic. It does not enqueue tasks, clear failures,
acquire writer ownership, scan table rows, read WAL, or load index payloads.
It shares the existing metadata-lookup limit: one concurrent request per master,
no waiting queue, and a ten-second request deadline. Responses use
`Cache-Control: no-store`.

## Coverage

`snapshot` describes one immutable base manifest. It contains `base_version`,
`observed_at_ms`, `fragment_count`, `rows_from_manifest`, schema `columns`,
declared `primary_key_columns`, and an `indices` array. The array includes
secondary indexes, not just the built-in `id` key.

Each index reports:

| Fields | Meaning |
| --- | --- |
| `name`, `kind`, `columns`, `field_ids`, `deltas` | Index definition and number of manifest deltas. Unrecognized index types use `unknown`. |
| `covered_fragments`, `uncovered_fragments`, `fragment_coverage_fraction` | Union of the index's deltas, intersected with this manifest's live fragments. |
| `covered_rows`, `uncovered_rows`, `row_coverage_fraction` | Live row counts from fragment metadata, subtracting known deletions. |
| `coverage_known`, `row_coverage_known`, `unknown_reasons` | Whether fragment and row coverage can be determined from metadata. |
| `min_index_dataset_version`, `max_index_dataset_version` | Versions referenced by the index deltas, not publication times or time-based lag. |

Row and fragment coverage differ when fragment sizes differ. For example, an
index covering one of two fragments can cover only one of nine live rows:
fragment coverage is `0.5`, row coverage is `0.111...`.

Missing row counts produce `null` row coverage. Missing fragment bitmaps,
fragment IDs outside the bitmap's range, or a fragment-reuse mapping that needs
translation produce unknown fragment coverage. The endpoint does not open
mapping/index files to infer the answer. Fractions for empty denominators are
`null`. An empty `indices` array means no user indexes are recorded in the
observed manifest; it is not a claim of full coverage.

Coverage applies only to that base version. Pending WAL and subsequent appends
are outside this snapshot. Neither a large gap between index and base versions
nor the existence of an index proves that queries are fully covered.

`snapshot.fragment_reuse_history` distinguishes an absent system-index entry,
an empty history left by cleanup, retained history, and unknown history. Its
`state` is `absent`, `empty`, `retained`, or `unknown`; `metadata_present` reports
the entry's presence independently. `retained_steps` counts inline legacy
compaction versions plus tagged transitions. External, missing, malformed,
unsupported or oversized details return `null` with an `unknown_reason`;
external details and row-address maps are never loaded. Inline decoding is
limited to 256 KiB.

An absent or known-empty history does not obscure otherwise known coverage.
`fragment_reuse_translation_required` stays conservatively true for retained or
unknown history. This does not prove that every index needs translation, that a
query scans compacted data, or that remapping caused its latency. Logical full
coverage and removal of read-side remapping are separate conditions.

## Maintenance

`maintenance` reads exact per-target keys and bounded queue pages in one
read-only etcd transaction. It includes `snapshot_revision` and `observed_at_ms`.
This etcd observation and `snapshot` are **not an atomic cross-system snapshot**.

| Field | Meaning |
| --- | --- |
| `coordinator_retry` | Effective index-publication failure classification, attempts, last error, last failure time, next retry time, remaining delay and attention flag. `null` means no record was observed. |
| `sweep_cooldown` | Separate scheduler failure record and whether this master's cooldown policy is enabled and currently active. It does not describe already queued tasks' eligibility. |
| `table_execution` | Current durable execution record, including kind and phase. It may describe merge, compaction, repair or indexing; it is not itself proof that an executor is making progress. |
| `target_lock_present` | Whether the shared target lock exists. |
| `preparation` | Presence of the shared compaction/index preparation slot and whether its commit marker matches. The slot alone does not identify which kind is preparing. |
| `queued_index_tasks`, `running_index_tasks` | Bounded samples of this target's index tasks, including dependent and retained-snapshot tasks. |

The coordinator retry budget and sweep cooldown are independent. A prepared
index can be waiting for publication retry while discovery is also cooling down.
The diagnostic uses the coordinator's current read-time classification rules;
it never rewrites the stored failure or resets attempts.

Each queue sample scans at most **256 records across all targets** and returns
at most **32 matching task summaries**. Dependent index tasks are included even
when they have no standalone dedupe pointer. Inspect these fields before drawing
conclusions about backlog:

- `matching_count_lower_bound` is the number found in the scanned page.
- `exact_count` is `null` unless the entire active prefix was read and valid.
- `scan_truncated`, `invalid_records` and `complete` describe scan completeness.
- `preview_truncated` only limits the displayed task summaries; a complete scan
  can still give an exact count larger than the preview.

In particular, a lower bound of zero with `complete: false` does **not** mean an
empty queue. The endpoint does not scan task history or bypass these bounds.
Use a returned task ID with `GET /api/v1/tasks/{id}/admission` for its current
admission predicates; that is a separate observation.

## Failures

Invalid targets return 400, unregistered targets 404, and a busy metadata lookup
429. Registry failures or request deadlines return 503. If only one of the base
or maintenance reads fails, the response is also 503, but retains the successful
component. The failed component is `null`, and `errors` identifies its name and
`lookup_failed` or `deadline_exceeded`; detailed errors are logged on the master.
Neither missing data nor a partial queue scan is substituted with healthy zeros.

The existing `/key-index-coverage` endpoint remains a rollout-only `id` view.
This new endpoint does not add table names as fleet-metric labels or change
maintenance scheduling, retries, or production configuration.
