# SQL result spool

Status: implemented; disabled by default (`SQL_RESULT_SPOOL_DIR` unset). The
user-facing summary is in the SQL guide's
[Replayable results](../guide/sql.md#replayable-results) section.

## What it is for

A query's results are normally delivered once. The owner holds a few batches
in a channel and execution pauses while nobody reads. That bounds the memory
an unread query holds. But a client that breaks off a large read must run the
query again, and a result cannot be read in pages or twice.

A query submitted with `"replayable": true` instead writes its complete
result to the owner node's disk. Requests read it from any row, as often as
they like, until it expires. Each spool:

- is bounded in bytes per node and per query, and in count per node;
- describes a committed result in a synced manifest;
- expires after a time to live;
- is read through `QueryService`, as every other result is.

## Files

Each process keeps its spools under
`<SQL_RESULT_SPOOL_DIR>/<node id>/<process instance>/`, one directory per
query, named by the query's token:

| File | Content |
| --- | --- |
| `results.arrows` | The data: one frame per batch, appended in order. A frame is a self-contained Arrow IPC stream (schema message, one record batch, end of stream). |
| `manifest.json` | Written only when the result is committed (see [Commit](#commit)). |

The manifest of a committed result has these fields:

- `version` (1);
- `query_id`;
- `schema` (as the API reports it);
- `rows` and `bytes`;
- the data file's name;
- `frames`, each with its `offset`, `bytes`, `rows`, `first_row` and `sha256`;
- `written_at`, when the manifest was written, and `ttl_ms`, the node's time
  to live. The expiry the node reports counts from the later publication
  (step 4 of [Commit](#commit)), so `written_at` plus `ttl_ms` is at most
  the commit's duration earlier.

Frames are self-contained so that a reader can seek to any frame and decode
it alone. No dictionary or schema state carries over from earlier frames, and
each frame is checked against its own checksum. The cost is the schema
message repeated in every frame, a few hundred bytes per batch.

## Writing

The query's final stream feeds the spool instead of the result channel. This
is the same stream in every mode: single, streaming and staged queries all
spool as the owner receives their batches. Each batch is handled in order:

1. It is encoded as a frame.
2. The frame is charged to the query's limit (`SQL_RESULT_SPOOL_QUERY_BYTES`)
   and to the node's budget (`SQL_RESULT_SPOOL_BYTES`, a shared atomic
   counter). A frame that does not fit fails the query with
   `resources_exhausted`.
3. It is appended to the data file on the blocking pool.
4. It is added to the spool's in-memory frame index, and readers are woken.

Readers apply no backpressure: the spool is the buffer, so an unread result
holds disk, not execution memory. Cancellation and the deadline stop a
replayable query as they stop any other. A write error fails the query, and
any failure of the query fails the spool. Readers get that error after the
frames written before it.

The count bound (`SQL_RESULT_SPOOL_MAX_RESULTS`) is checked when the query is
submitted, before its directory is created. Past it, the submission gets
`503 overloaded`.

## Commit

When execution succeeds, the result is committed in this order:

1. The data file is synced.
2. The manifest is written to `manifest.json.tmp`, synced, renamed to
   `manifest.json`, and the directory is synced.
3. The query's success is recorded: state `succeeded`, results `spooled`.
   When durable history is configured, this syncs the history record. It is
   also the point where the query releases its open-query slot.
4. The spool is published as committed in memory. Its time to live counts
   from here, so a slow sync or history write does not shorten it. From then
   on, a reader that reaches the last frame gets the end of the result.

A failure in steps 1–2 fails the query with the I/O error. A failure in
step 3 (the history did not sync) fails the query, and the spool is dropped
without being published. A result that reads as committed is therefore
complete, durable on the node's disk, and belongs to a query whose success
was recorded. Before step 4, readers can follow the frames being written but
never see an end. A deletion that arrives between steps 3 and 4 discards the
result: it is published as discarded, with the deletion as its reason.

Crash safety is limited to what the node itself needs. The manifest is
renamed into place before the query's success is recorded (step 3), and the
directory entry of a process's spool directory is not synced. Neither matters
today, because nothing is recovered after a crash: the next process of the
node removes the directory. A recovery would have to treat a manifest
without a recorded success as uncommitted.

## Reading

Every request opens its own reader at a row offset; readers share no cursor.
A reader:

- walks the frame index, skipping whole frames to reach the offset and
  slicing the first frame it returns;
- reads each frame with a positioned read on the blocking pool, checks its
  SHA-256, decodes it, and checks its row count. A mismatch is an `internal`
  error naming the damaged byte offset;
- at the end of a spool still being written, waits on a watch channel that
  every append, commit, failure and discard bumps.

A discard also cancels the spool's stop token. An NDJSON read uses it as its
cancellation, so a read that waits on a slow client, not on the spool, also
stops and reports the reason in its final record. A failure does not: reads
of a failed result return the frames written before it, then the error.

JSON reads are bounded by `SQL_JSON_MAX_ROWS` and `SQL_JSON_MAX_BYTES`. A
page (`limit`) stops at its row count and reports `next_offset` when another
row follows. A page that ends with a frame decides that from the frame index
without reading on: at the end of a committed result there is no next page,
and in a result still being written the next page starts there. A page of a
running query therefore never waits for rows it will not return. NDJSON reads
encode records within the query's memory pool, as for one-shot results.

A read holds the query's handle and the spool, but no open-query slot. An
offset past the end of a committed result is refused. At a spool that is
still being written, the same check happens once the result is committed.

## Lifetime

A replayable query stays in the node's live registry while its spool is
being written or is readable, so its status and results remain addressable.
Once the result is discarded, the query retires to the finished registry like
any other. The finished record still shows `results: "discarded"` and
`replay.error`, so later requests get the reason.

A committed result is discarded in three ways:

- **Expiry.** The service's maintenance pass discards a result once
  `expires_at` has passed. Readers also check the expiry when they open and
  before each batch, so no read outlives it by more than one batch. Reads
  get `query_expired`.
- **Deletion.** `DELETE /api/v1/queries/{id}` on a committed result discards
  it with `query_expired` ("deleted by request"). Before the result is
  committed, the same request cancels the query.
- **Shutdown.** A stopping node discards every spool with `shutting_down`.

A discarded spool leaves the node's index at once, so it no longer counts
against `SQL_RESULT_SPOOL_MAX_RESULTS`. Its files and bytes are released when
the last holder lets go: the retired query handle and any reads still under
way. Until then, its bytes stay in `result_spool.bytes`.

When a process starts, it removes the directories that earlier processes of
its node left under `<SQL_RESULT_SPOOL_DIR>/<node id>/`. Directories of other
node ids are left alone, since another process may own them; an operator who
retires a node id removes its directory. The queries of earlier processes are
gone: requests for them get `owner_lost`, while the durable history keeps
their recorded success, since a `spooled` delivery counts as finished there.
Committed results are not recovered across restarts. Recovery would need the
query's record to survive the restart as well; the manifest already holds
everything needed to serve a committed result again. See
[SQL query owner recovery](sql-owner-recovery.md) for what owner recovery
would take.

## Access

A replayable result is read as any other result: by requests that address the
query id, whose token is random. Pool members forward result requests,
including their `offset` and `limit`, to the owner. Replay does not change who
can read a result, only how many times.

## Bounds summary

| Bound | Setting | On excess |
| --- | --- | --- |
| Node bytes, written or committed | `SQL_RESULT_SPOOL_BYTES` | The query whose batch does not fit fails with `resources_exhausted`. |
| Bytes of one result | `SQL_RESULT_SPOOL_QUERY_BYTES` (default a quarter of the node bytes) | Same. |
| Results held | `SQL_RESULT_SPOOL_MAX_RESULTS` | The submission gets `503 overloaded`. |
| Readable time | `SQL_RESULT_SPOOL_TTL_SECONDS` (at most 30 days) | The result is discarded; reads get `410 query_expired`. |

Disk use is the charged frame bytes plus the manifest and filesystem
overhead. Nothing is truncated: a result either commits complete or its query
fails.

## Tests

The spool's unit tests (`crates/lance-context-query/src/service/spool/tests.rs`)
cover:

- reading a committed result again from every row;
- readers following a result while it is written;
- a failed result failing its readers and releasing its bytes;
- the per-query, per-node and count bounds;
- expiry and deletion ending reads under way, with files kept until the last
  reader stops;
- expiry counted from publication, and checked when a read opens;
- deletion stopping reads through the stop token, also between commit and
  publication, and refusing further writes;
- pages deciding whether rows follow without reading them;
- damage detection (checksum and truncation);
- removal of earlier processes' directories;
- settings validation.

The HTTP tests (`crates/lance-context-query/tests/http.rs`) cover:

- JSON and NDJSON reads from offsets, and JSON pages;
- offsets at and past the end;
- the slot released at commit;
- pool status;
- deletion, expiry and shutdown, before and after the query retires;
- readers following a running query until it is cancelled;
- the per-query limit failing a query;
- refusing offsets and pages for results that are not replayable.
