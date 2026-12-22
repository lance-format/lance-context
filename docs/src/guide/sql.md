# SQL queries

Lance Context can serve read-only SQL over its registered stores through a
REST API. It is off by default: a server started without `SQL_ENABLED=true`
mounts no SQL routes and starts no query runtime.

Queries are planned and executed by [DataFusion](https://datafusion.apache.org)
over committed Lance dataset versions; inputs stream from version-bound Lance
scans rather than being loaded into memory first.

## Enabling SQL

```bash
SQL_ENABLED=true lance-context-server --data-dir s3://bucket/lance-context
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `SQL_ENABLED` | `false` | Serve `/api/v1/sql` and `/api/v1/queries/...`. |
| `SQL_NODE_ID` | `INSTANCE_ID` or `HOSTNAME` | This node's name in query ids. |
| `SQL_CATALOG` | `lance` | SQL catalog name of the store registries. |
| `SQL_DEFAULT_SCHEMA` | `generic` | Store kind that unqualified table names refer to. |
| `SQL_TIME_ZONE` | `+00:00` | Session time zone of every query. |
| `SQL_THREADS` | one per CPU | Threads of the dedicated query runtime. Query work never runs on the threads that serve the other routes. |
| `SQL_TARGET_PARTITIONS` | `SQL_THREADS` | Parallelism of query plans. |
| `SQL_BATCH_SIZE` | `8192` | Target rows per batch. |
| `SQL_MEMORY_LIMIT_BYTES` | 25% of the effective memory limit | Memory pool shared by all queries. Operators that can spill, once their query holds more than an eighth of it, do so before they take its last eighth, which stays for those that cannot (see **Memory** below); others fail with `resources_exhausted` at the limit. |
| `SQL_QUERY_MEMORY_LIMIT_BYTES` | `0` (the whole pool) | Memory one query may hold in this node's DataFusion pool, shared by its coordinator and all worker tasks on the node; within it, too, operators that can spill leave the last eighth to those that cannot, and the query fails with `resources_exhausted` at the limit. |
| `SQL_NATIVE_MEMORY_LIMIT_BYTES` | 12.5% of the effective memory limit | Separate admission for Lance read, decode and index allocations across this node's SQL queries and worker tasks; `0` selects the default. Required allocations fail with `resources_exhausted` when they do not fit. |
| `SQL_SCAN_IO_BUFFER_BYTES` | a share of the native budget, 8-512 MiB | Bytes each Lance scan stream reads ahead of decoding. `0` uses `LANCE_DEFAULT_IO_BUFFER_SIZE` when set, otherwise gives each stream an equal share of half of `SQL_NATIVE_MEMORY_LIMIT_BYTES` for four concurrent scans of `SQL_TARGET_PARTITIONS` streams (see below). |
| `SQL_SPILL_DIR` / `SQL_SPILL_LIMIT_BYTES` | OS temp dir / 10 GiB | Spill location and budget across all queries; `0` disables spilling. Each server spills into a locked directory of its own there and removes the directories stopped servers left (see **Spill directories** under [Enabling SQL](#enabling-sql)). |
| `SQL_SPILL_COMPRESSION` | `none` | Compression of spill files: `none`, `lz4` or `zstd`, the names `SQL_EXCHANGE_COMPRESSION` takes. Sorts, aggregations and sort-merge and nested-loop joins then usually write and read fewer bytes (a buffer that would not shrink is stored as it is), for the CPU time to compress and decompress them, and `SQL_SPILL_LIMIT_BYTES` counts their compressed bytes; repartitions still spill uncompressed. Each node applies its own setting, to its queries and to the tasks its worker runs for any query; unlike `SQL_EXCHANGE_COMPRESSION`, a query's owner does not choose it for the query's other nodes. |
| `SQL_INDEX_CACHE_BYTES` / `SQL_METADATA_CACHE_BYTES` | 512 MiB / 256 MiB | Lance caches shared by all queries. |
| `SQL_MAX_RUNNING_QUERIES` | CPUs, at most 8 | Queries executing at once. |
| `SQL_MAX_QUEUED_QUERIES` | `64` | Admitted queries waiting for a slot; more are rejected with `503 overloaded`. |
| `SQL_INTERACTIVE_SLOTS` | a quarter of the running slots, 1 or 2 | Running slots heavy queries leave to interactive ones (see [Admission](#admission)). |
| `SQL_INTERACTIVE_MAX_ESTIMATED_SECONDS` | `10` | Queries estimated to run within this many seconds, in the mode they run in, are interactive; the rest, and queries without an estimate, are heavy. |
| `SQL_MEMORY_ADMISSION` | `true` | Hold a query until seven eighths of the memory pool can take the state its estimate says cannot spill (see [Admission](#admission)); `false` admits by slots alone. |
| `SQL_MAX_OPEN_QUERIES` | `256` | Queries holding state (queued, running, or with unread results); more are rejected. |
| `SQL_DEFAULT_TIMEOUT_MS` / `SQL_MAX_TIMEOUT_MS` | 5 min / 6 h | Deadline of requests without `timeout_ms`, and the largest allowed. |
| `SQL_RESULT_IDLE_TIMEOUT_MS` | 5 min | A query whose results nobody reads or polls for this long expires. |
| `SQL_DRAIN_TIMEOUT_MS` | 20 s | On SIGTERM or Ctrl+C, how long open queries, and the tasks this node runs for other members' queries, may finish before they are cancelled (see [Draining](#draining)). |
| `SQL_JSON_MAX_ROWS` / `SQL_JSON_MAX_BYTES` | 100 000 / 64 MiB | Bounds of JSON results, and of one page of a replayable result. |
| `SQL_RESULT_SPOOL_DIR` | unset | Opt in to replayable results, kept in this local directory (see [Replayable results](#replayable-results)). |
| `SQL_RESULT_SPOOL_BYTES` / `SQL_RESULT_SPOOL_QUERY_BYTES` | 10 GiB / `0` (a quarter of it) | Bytes this node's replayable results, and one of them, may hold on disk. |
| `SQL_RESULT_SPOOL_TTL_SECONDS` / `SQL_RESULT_SPOOL_MAX_RESULTS` | 3600 / 1 024 | How long a committed replayable result stays readable (at most 30 days), and how many results a node keeps at once. |
| `SQL_HISTORY_DIR` | unset | Opt in to persistent, node-local query diagnostics (see [Durable history](#durable-history)). |
| `SQL_HISTORY_RETENTION_SECONDS` / `SQL_HISTORY_MAX_RECORDS` | 86400 / 10 000 | Age and count limits for retained history. |
| `SQL_HISTORY_MAX_BYTES` / `SQL_HISTORY_RECORD_BYTES` | 512 MiB / 256 KiB | Retained/reserved payload bytes and maximum bytes per record. |
| `SQL_HISTORY_PLAN_DETAILS` | `false` | Include bounded physical operator text, which can contain expressions, SQL literals and dataset URIs. |
| `SQL_HISTORY_SAMPLE_INTERVAL_MS` / `SQL_HISTORY_SAMPLE_BYTES` | `0` (off) / half of `SQL_HISTORY_RECORD_BYTES`, up to 128 KiB | Sample the operators of queries submitted with `"history_samples": true` this often (100–60 000 ms) into their history records, within this budget: from 4 KiB to half of `SQL_HISTORY_RECORD_BYTES`, which must be at least 8 KiB. A staged query's task attempts and a streaming query's tasks sample where they run, within as much again (see [Operator samples](#operator-samples)). Needs `SQL_HISTORY_DIR`; the budget needs the interval. |
| `SQL_MAX_TABLES_PER_QUERY` | `256` | Tables one query may bind. |
| `SQL_RUNTIME_FILTERS` | `true` | Lance scans apply the filters hash joins and top-k sorts derive while a query runs (see [Runtime filters](#runtime-filters)); `false` turns them off. |
| `SQL_COST_BASED_JOINS` | `true` | Choose hash join build sides from estimates of what every plan node produces (see [Join planning](#join-planning)); `false` leaves DataFusion with the statistics of the Lance scans alone. |
| `SQL_JOIN_COLLECT_MAX_BYTES` | `1048576` | A hash join whose build input is estimated below this many bytes collects it into one hash table, broadcast to every task of a distributed plan; larger joins partition both inputs by key (see [Join planning](#join-planning)). `0` partitions every hash join that can be. |
| `SQL_JOIN_COLLECT_MAX_ROWS` | `131072` | The same limit in estimated rows, for build inputs without a byte estimate. |
| `SQL_FILTER_SAMPLE_ROWS` | `4096` | Rows a filtered scan of a large table reads from each sampled fragment to measure its filter (see [Join planning](#join-planning)); `0` keeps the guesses. |
| `SQL_FILTER_SAMPLE_FRAGMENTS` | `8` | Fragments one scan samples, spread over the table; `0` keeps the guesses. |
| `SQL_FILTER_SAMPLE_MIN_TABLE_ROWS` | `1000000` | Tables with fewer live rows keep the guesses. |
| `SQL_FILTER_SAMPLE_TIMEOUT_MS` | `2000` | A sample that takes longer is abandoned, and the scan keeps its guess. |

Every setting is also a `--sql-...` flag.

**Memory.** The pool bounds what DataFusion accounts for, not everything a
query allocates: a hash join copies its build side into one batch after
collecting it, so for a moment it holds about twice what it reserved, and Lance
scans, caches and the allocator need room besides. That is why the default
pool is a quarter of the memory limit. A hash join's build side cannot spill:
a query whose build sides together exceed the pool fails with
`resources_exhausted`, while aggregations and sorts spill to `SQL_SPILL_DIR`.
Nested-loop joins (the plan for a join without an equality condition, such as
`ON a.x < b.y`) and cross joins hold their build side the same way. DataFusion
54 can instead run a nested-loop join whose build side does not fit in chunks,
reading its other side again for each chunk, but over several partitions that
returns wrong rows for LEFT, LEFT SEMI, LEFT ANTI and LEFT MARK joins and takes
memory beyond the query's limit, so the engine fails such a query with
`resources_exhausted` instead.

Operators that can spill (sorts, aggregations, repartitions), once they hold
memory, spill before they take the last eighth of the pool, or of a query's
`SQL_QUERY_MEMORY_LIMIT_BYTES`. That eighth stays for reservations that cannot
spill: a sort's merge before it spills, hash join build sides, and the buffers
of a distributed query's exchanges, of which each worker connection holds at
most a sixteenth of the query's memory (`SQL_EXCHANGE_BUFFER_BYTES`). Without
it, a sort could hold the whole limit just when an exchange buffer of the same
query needs more, and the query would fail although the sort could have
spilled. An operator that holds nothing still takes whatever fits, so it can
always make progress. The pool's eighth binds only queries that hold more than
an eighth of the pool, so the queries holding the most spill first. A query
holding less would free little, and its aggregations could not spill at all
while other queries hold the pool past seven eighths: an aggregation spills by
releasing its state and then reserving memory to sort it, and the eighth would
refuse that reservation too. Reservations that cannot spill and need more than
is left of the eighth while spilling operators hold the rest still fail the
query. With spilling disabled (`SQL_SPILL_LIMIT_BYTES` set to `0`), spilling
operators fail instead of spilling, so they may use the whole limit.

A sort can still fail with `resources_exhausted` instead of spilling. Before
each spill, a sorting partition merges the runs it buffered, and that merge
cannot spill: it holds a batch of every run along with that batch's sort keys.
The runs give their memory back to the pool as the merge starts, and the merge
reserves it again, along with 10 MiB the partition set aside for it. When the
sort has several key columns, long strings among them, and little else in its
rows, the keys take more memory in DataFusion's row format than the rows
themselves, so the merge needs more than the runs held: with keys a fifth
larger than the rows, a partition that buffered roughly 100 MiB before
spilling fails even alone. Other spilling operators on the node, such as the
query's other sorting partitions, can also take what a merge needs beyond the
eighth they leave, or the 10 MiB a partition sets aside again after spilling.
The pool's equal shares among spilling operators limit how much one partition
takes. `SQL_QUERY_MEMORY_LIMIT_BYTES` defaults to `0`, the whole pool; set
below the pool, it has no shares of its own, so within it one sorting
partition can take all but the last eighth, which can be less than another's
merge needs.

On Linux, the effective limit is the smaller of physical memory and the
process's cgroup memory limits. The engine resolves the process's cgroup
from `/proc/self/cgroup` and its mounts, and includes enforced limits of
visible parent cgroups. It supports v2 and the v1 memory controller. Other
processes in those groups share the same ceiling. Default SQL budgets retain
their fractions even in small containers; there is no minimum that overrides
a known limit. If the limit cannot be determined, the operator pool defaults
to 2 GiB.

SQL's shared Lance session also admits instrumented native read, decode and
index allocations against `SQL_NATIVE_MEMORY_LIMIT_BYTES`. Pending reads
reserve capacity before I/O, and reservations follow backing buffers through
clones, slices and cache retention. Required allocations fail immediately at
the limit; optional cache admission can be refused without failing a query.
Cancellation or failure releases reservations when the last buffer owner is
dropped. Cached backing remains charged while retained. The default is one
eighth of effective memory, or 1 GiB if effective memory is unknown.

Every read a scan issues is admitted first, so the read-ahead of the streams
scanning at once must fit this budget. A stream reads ahead of decoding until
its I/O buffer, `SQL_SCAN_IO_BUFFER_BYTES`, is full, which happens whenever its
consumer falls behind, such as a repartition whose other output partitions are
not read yet or an exchange whose readers are busy. Lance's own buffer for local
files is 32 MiB per I/O thread (512 MiB at 16 threads), so sixteen stalled
streams alone could hold 8 GiB. By default each stream gets an equal share of
half the native budget, assuming four scans of `SQL_TARGET_PARTITIONS` streams
each run at once, between 8 MiB and 512 MiB: 48 MiB for a 6 GiB budget and 16
partitions. Lance's `LANCE_DEFAULT_IO_BUFFER_SIZE`, when set, replaces that
default; `SQL_SCAN_IO_BUFFER_BYTES` replaces both. A larger buffer can help
remote storage hide latency when the budget allows it.

Each Lance scan reports what its reads asked for and where their time went,
under `EXPLAIN ANALYZE` and in durable history: `lance_requested_bytes`, the
bytes its decoders asked for, beside `lance_bytes_read`, the bytes read once
nearby ranges are merged (within 4 KiB on local disks, 64 KiB on object
stores) and large ones split; `lance_reads_le_64k`, `lance_reads_le_1m`,
`lance_reads_le_8m` and `lance_reads_gt_8m`, its reads by size; and, summed
over its reads, `lance_io_queue_time` (waiting to be issued: for one of the
store's I/O slots, for room in the stream's I/O buffer, or behind reads of
higher priority), `lance_io_reserve_time` (waiting for the native budget) and
`lance_io_read_time` (on storage, retries included). A scan that stops early,
under a `LIMIT` or when its query ends, still completes the reads it has
issued and drops them; each node counts those bytes as
`sql_lance_read_bytes_total{kind="discarded"}` (see [Metrics](#metrics)).

This budget is independent of the DataFusion pool and the per-query limit:
DataFusion operators can also account for batches retaining native buffers.
Neither budget is an RSS cap. Uninstrumented Lance allocations, cache metadata,
network buffers, allocator overhead and other server work still need headroom.
Size both pools and the cache limits for the node's complete workload.

**Allocator.** The server binary uses jemalloc as its global allocator for
every route it serves (the default `jemalloc` feature of `lance-context-server`;
not on MSVC targets). glibc's malloc keeps much of the memory that finished
queries freed resident in its per-thread arenas. In a TPC-H SF100 profile on one
16-CPU node with a 24 GiB pool and a 6 GiB native budget, four concurrent query
streams peaked at 40 GiB of RSS with glibc and 29 GiB with jemalloc, and left
22 GiB resident with glibc and 2.7 GiB with jemalloc. Query times were the same
or lower, though one run per allocator cannot tell differences that small from
noise.

- Build with `--no-default-features` to use the system allocator, for example
  where `make` and a C compiler, which jemalloc's build needs, are missing.
- jemalloc reads its options from `_RJEM_MALLOC_CONF`. glibc's malloc settings
  (`MALLOC_ARENA_MAX`, `GLIBC_TUNABLES`) and allocators or profilers loaded with
  `LD_PRELOAD` no longer apply to the server's Rust allocations.
- jemalloc's page size is fixed when it is built. A server built where pages are
  4 KiB stops at startup on a kernel with larger pages, such as aarch64 kernels
  with 64 KiB pages. Build it on such a host, or set
  `JEMALLOC_SYS_WITH_LG_PAGE=16` when building.

**Local spill.** All local queries and worker tasks share one
`SQL_SPILL_LIMIT_BYTES` budget per process. Reported file growth remains charged
even when it exceeds that budget and the query fails. Dropping the last handle
deletes the temporary file and returns its charge; other queries' live files
remain charged. Cancellation and abandoned result streams release their files
when the executing tasks and readers stop. A quota failure does not consume
the budget of later queries after its files are released.

The quota is checked when DataFusion reports file growth after writing, so it
is not a filesystem hard quota: an in-progress write can temporarily exceed
the limit. Leave disk headroom for concurrent writes and other server work.
Setting the limit to zero disables local spilling. This budget does not govern
the committed shared-storage outputs of `scales`.

**Spill directories.** Each server spills into a directory of its own,
`lance-sql-spill-<pid>-<16 hex digits>` in `SQL_SPILL_DIR` (or in the OS
temporary directory when it is unset), created when the server starts with
mode 0700. The server holds a lock on that directory (`flock`) while it may
spill into it; when it stops, it removes the directory if nothing can spill
there any more, and otherwise keeps the lock until the process ends. A server
killed while spilling cannot remove its files, but the kernel releases its
lock however the process ends, so a directory of this name that nobody holds
belongs to a stopped server: every server sweeps its spill directory when it
starts, and then every 5 minutes, removing such directories while it holds
their locks. Removal runs in the background and
never delays startup; a directory it cannot remove is counted in
`sql_spill_sweep_errors_total`, logged, and tried again at the next sweep.
Several servers may share one `SQL_SPILL_DIR`: each keeps its own directory
and its own `SQL_SPILL_LIMIT_BYTES`, and none removes a directory another
holds. A sweep touches nothing else: no other names, no symbolic links, no
directories of other users, and not the `datafusion-*` directories that
servers from before this layout left directly in `SQL_SPILL_DIR` (remove
those by hand once no older server uses the directory). Locks need a local
file system: on one that cannot lock directories (such as NFS), a server
warns and spills directly into `SQL_SPILL_DIR` without crash cleanup. When
spilling is disabled, nothing is created or swept.

### Join planning

DataFusion builds each hash join's table from one input and streams the other
through it, choosing the smaller input as the build side, and collects a small
build side into one partition instead of repartitioning both sides, when it
knows how large the inputs are. Lance scans know their rows exactly (fragment
metadata, less deleted rows), but joins and aggregations above them report
nothing without column statistics, which Lance does not keep. With
`SQL_COST_BASED_JOINS` (the default), every plan node reports an estimate
instead, from these documented heuristics:

- a filter keeps a fraction of its input per condition: `=` 1/10, a range
  1/3 (bounds on both sides of one column 1/4), `LIKE` 1/4, `IN` with n values
  n/10 (at most 1/2), `IS NULL` 1/20, anything else 1/2, combined as
  probabilities for `AND`, `OR` and `NOT`;
- an equi-join is taken to join a foreign key to a key: the input whose
  largest table has fewer rows holds the key, and the join keeps the rows of
  the other input whose key survived the key side's filters; semi and anti
  joins keep that fraction of their input or its complement, outer joins at
  least their preserved inputs, and other joins a tenth of the Cartesian
  product;
- an aggregation produces one row without `GROUP BY`, and otherwise the
  product of each key's guessed distinct values (2 for a boolean, 2,500 for a
  date, 1,000 for a string, every row for numbers), at most its input.

A guessed filter can be far off: at scale factor 100, `l_returnflag = 'R'`
keeps a quarter of `lineitem` (guessed a tenth) and a three-month date range
4 % of `orders` (guessed a quarter), enough to build TPC-H Q10's join on 148
million rows instead of 5.7 million. So before planning a filtered scan of a
table with at least `SQL_FILTER_SAMPLE_MIN_TABLE_ROWS` live rows, the node
reads the first `SQL_FILTER_SAMPLE_ROWS` rows of `SQL_FILTER_SAMPLE_FRAGMENTS`
fragments spread over the table (only the filter's columns, concurrently) and
counts the rows the filter keeps; the scan is estimated at that fraction, and
`EXPLAIN` shows the count as `filter_sample=<kept>/<read>`. The sampled rows
are not random, so a sampled estimate's plausible range still spans a factor
of two either way (a guess's spans four). A sample that fails or takes longer
than `SQL_FILTER_SAMPLE_TIMEOUT_MS` leaves the guess in place.

Each estimate records how uncertain it is. The estimates only decide how a
query is planned, never its result. At TPC-H scale factor 100, they let Q7,
Q18 and Q21 run within the default memory pool on one node, where DataFusion
alone built hash tables over hundreds of millions of lineitem rows and failed
with `resources_exhausted`.

A hash join whose build input is estimated below `SQL_JOIN_COLLECT_MAX_BYTES`
(1 MiB, DataFusion's default) or, without a byte estimate, below
`SQL_JOIN_COLLECT_MAX_ROWS` rows (131,072) collects that input into one hash
table, which the node's partitions share and distributed plans broadcast to
every task. Any other hash join partitions both inputs by key, and each
partition (each task, in distributed plans) builds its table from its share.
`0` partitions every hash join that can be partitioned. A streaming query can
plan its joins with another threshold, chosen for its tasks per stage and the
members' memory (see [Routing](#routing)). Staged execution can choose the
build side of partitioned joins again from the committed sizes of their
inputs (see [Adaptive join selection](#adaptive-join-selection)).

### Runtime filters

Once a hash join has built its table, it knows which keys its other input
can match: their bounds, and the keys themselves (a list when there are at
most 150, otherwise a lookup in the table). With `SQL_RUNTIME_FILTERS` (the
default) the join hands that filter to the Lance scans below its other
input, which apply it before the rows go further: comparisons with constants
and lists of keys join the scan's own Lance filter, so Lance decodes the
scan's other columns only for the rows that pass. Bounds over floating-point
keys are the exception: Lance's ZoneMap index orders NaN unlike DataFusion,
which puts -NaN before and NaN after every other value, so it could skip
rows they keep. They are evaluated on the scan's batches instead, and for
the same reason a query's own ranges over floating-point columns (`<`, `<=`,
`>`, `>=`, `BETWEEN`) run above the scan rather than in Lance. Equality and
lists of floating-point keys still run in Lance. The rest (lookups in the
join's table) is evaluated on each batch the scan returns, one filter at a
time on the rows the ones before it kept, and only while it pays. A scan
judges a filter on each 65,536 rows it evaluates: if the rows it removed
would not have cost more on their way to the join, and in it, than the CPU
time evaluating it took, the scan suspends it for its next 65,536 rows,
twice as many each further time in a row (up to 64 times as many), then
tries it again. What a filter costs varies along a scan, and its first
batches can cost several times its later ones while every partition starts
at once. The planner estimates what a row costs
between the scan and the join from the operators in between: routing it to
a partition (2.5 nanoseconds and 0.5 a byte), another join's lookup (25) or
table (60), an aggregation (30). The join's own lookup counts as half of
what the filter costs a row, which also routes the row and checks its
partition's bounds. So a filter whose rows only pass a repartition on their
way to the join pays only for wide rows of which it removes nearly all,
while one that keeps rows out of another join's table, or out of an
aggregation, pays for far less. A partitioned join's filter is evaluated by
partition, each row against its own partition's table only. A join whose
table is empty lets its scans return nothing. A top-k sort (`ORDER BY ... LIMIT`)
hands down the bound a row must beat to enter its top rows, which it
tightens as rows arrive: scans evaluate it as it stands on each batch.
Runtime filters only remove rows the operator that built them would
discard, so results do not change. DataFusion's filters from `min`/`max`
aggregations stay off: in DataFusion 54 they can drop rows that change the
result (a partition that has aggregated no value yet resets the `min`
bound they keep rows against). Nor do joins whose result depends on rows
with NULL keys filter their scans, since a join's filter rejects every such
row: joins that match NULL to NULL (`EXCEPT`, `INTERSECT`,
`IS NOT DISTINCT FROM`) and the anti joins of `NOT IN`, which return nothing
when the list holds a NULL. `EXPLAIN` shows a scan's filters as
`runtime_filters=[...]` and, in the same order, what a row costs on its way
to each filter's join as `runtime_filter_carry_ns=[...]` (their current
value under `EXPLAIN ANALYZE`, with `runtime_filtered_rows`, the rows
removed after Lance returned them, `runtime_filter_time`, the CPU time
spent removing them, `runtime_filters_suspended`, the times scan partitions
suspended a filter, and `runtime_filter_skipped_rows`, the scan's rows while
one was, summed over the filters).

Distributed (`streaming` and `scales`) queries use them within each task. A
task's plan travels to the worker that runs it without filters; when the
member that planned the query has `SQL_RUNTIME_FILTERS` on (the setting
travels with its tasks), the worker lets the task's joins and top-k sorts
hand filters of their own to the scans of the same task. A filter thus only
removes rows of the task attempt that built it, read at the versions its
query bound, and a retried or recomputed task builds its filters again. A
filter does not cross a network boundary or a stage's committed outputs: a
join whose build input is broadcast to its tasks filters the scans of its
other input in each task, but a join whose inputs are both shuffled filters
no scan.
`EXPLAIN ANALYZE` of a `streaming` query shows the workers' joins with their
`input_rows` and `probe_hit_rate`, the rows that reached them.

## Query pools

Several servers that read the same storage (the same `--data-dir`, so the same
stores and registries) can form a query pool. Members run the same build.
By default, every member lists the same members, itself included:

```bash
SQL_ENABLED=true \
SQL_NODE_ID=node-a \
SQL_POOL='node-a=http://10.0.0.1:3000,http://10.0.0.1:7070;node-b=http://10.0.0.2:3000,http://10.0.0.2:7070' \
SQL_POOL_SECRET=... \
lance-context-server --data-dir s3://bucket/lance-context
```

Each member keeps serving the API on its HTTP port and also serves a worker
endpoint (gRPC) that runs distributed tasks for every member's queries.
Queries are submitted to any member; that member owns the query, plans it,
coordinates its tasks across the ready members, and holds its results.

Receive queues charge encoded Arrow Flight messages to the receiving query's
DataFusion memory pool. A message that exceeds the remaining query or node
budget fails explicitly with `resources_exhausted`; dropping a partition
releases its queued bytes even when that partition was never polled. A live
partition that is not being read holds its shared connection at the
`SQL_EXCHANGE_BUFFER_BYTES` threshold. When a reader that takes partitions in
a data-dependent order, such as a sort-preserving merge, waits for a sibling
whose next message is behind those queued bytes, and no message queued within
the threshold has been consumed for 50 ms, the connection reads past the
threshold until the waiting partition receives data. Those messages are still
charged to the query's memory pool, so a reader that never catches up fails with
`resources_exhausted` instead of waiting forever.

Sending also admits encoded Flight messages against the producing query's
DataFusion memory pool. Queued and yielded byte buffers keep their charge
through clones and slices. The sender waits for earlier messages to release
space; a message that still cannot fit fails with `resources_exhausted`.
Disconnecting stops producers waiting for retained buffers. This admission
starts after encoding and does not cover the encoder's working allocations or
unused buffer capacity.

Decoding also reserves working memory before expanding IPC buffers or combining
dictionary updates. Decoded backing stays charged while any returned Arrow
buffer, clone or slice retains it, including dictionary and nested/null buffers.
Exhausting that allowance fails explicitly with `resources_exhausted`. Dropping
the stream releases its dictionaries and queued messages; returned results keep
their own charge until their last buffer owner is released. These result charges
are separate from the connection's backpressure threshold.

Pool clients cap each outgoing task/control message at 64 MiB and each incoming
gRPC message at 32 MiB. Embedders can set positive `PoolConfig.max_request_bytes`
and `max_response_bytes` limits. Worker endpoints enforce their own limits as
well. Oversized messages fail the query; a client-side encoding refusal can
surface as a transport error under the pinned Tonic version. These limits
bound message sizes and queued encoded bytes. Decode reservations cover Arrow
backing and a conservative working allowance, but do not fully account for codec
workspace, schema/transport metadata, HTTP/2 allocations or total RSS. Keep the
memory headroom described above.

Each pool member uses one additional control thread for its worker transport,
heartbeats, registration and pipeline lease renewal. Task planning and SQL
operators still run on the bounded `SQL_THREADS` query runtime. A long operator
poll therefore does not delay a worker heartbeat or renewal. Each peer also has
separate, reused control and data connections so occupied HTTP/2 data streams
cannot block heartbeats or leases; both connection caches follow the configured
membership bound. Cancelling an RPC aborts its task setup, while capacity remains
held until that work actually stops. The control thread starts only for a
configured query pool.

Workers target 16 MiB Flight chunks by default (`WorkerConfig.max_message_bytes`)
and enforce a separate transport cap of twice that value. Splittable batches
retain every row and their order across chunks, including compressed output.
The chunk target is approximate: a single large value or dictionary may not be
splittable and can still fail the transport cap explicitly.
The encoder supplies one zero-copy slice at a time to Arrow, allowing
backpressure between encoded chunks. It retains the input batch until its slices
are consumed; dictionary compaction and IPC/compression workspace remain outside
the encoded-message admission described above.

**What exchanges cost.** A streaming query reports the cost of its exchanges in
`stats.exchange`, and each of its stages reports the cost of exchanging its
output. Producing tasks report what they sent:
- `sent_bytes`: the encoded messages they queued for the network.
- `encode_ms`: encoding their partitions, which covers dictionary and view
  compaction, chunking, Arrow IPC encoding and compression.
- `send_wait_ms`: waiting for sender memory and for room in their streams'
  queues.

Consumers report what they received:
- `messages`.
- `wire_bytes`: the messages' encoded size, the same as `shuffle_bytes`.
- `uncompressed_bytes`: the same messages with each compressed buffer counted at
  its decoded length.
- `decode_ms`: decoding, decompression included.
- `receive_start_ms`: from requesting a task's partitions to their first message.
- `receive_wait_ms`: waiting for each later message, whether starved by the
  network or by the producer.
- `receive_paused_ms`: pauses for a full connection buffer.

How to read these numbers:
- **Times are sums.** They add up over connections and partition streams, so
  they are not wall time. They are summed in nanoseconds and rounded down to
  whole milliseconds once.
- **Bytes not received.** A consumer that stops early (a `LIMIT`, a
  cancellation) leaves `sent_bytes` above `wire_bytes`.
- **Incompressible data.** A buffer that compression would not shrink is sent
  uncompressed. Its 8-byte length prefix is not counted, so for incompressible
  data `uncompressed_bytes` can be slightly below `wire_bytes`.
- **Local reads.** Partitions a consumer reads on its own worker never cross
  the network and count nowhere here.
- **LZ4 decode time is overstated.** Readers check every LZ4 buffer by
  decompressing it once before Arrow decodes it, so LZ4's `decode_ms` includes
  that extra pass and Zstandard's does not.
- **Older members.** A stage whose tasks or readers ran on a member without
  these measurements reports no `exchange`, and then neither does the query.

The query totals also name the `compression` its exchanges used. Each node
counts the bytes its own queries received, by codec, in
`sql_exchange_bytes_total`.

Worker protocol revision 12 includes the send/receive/decode-budget backports,
incremental chunk encoding, staged attempt measurements and staged query output
budget calls. Earlier revisions are refused
before task dispatch. Standalone SQL and disabled SQL do not start a worker
listener.
The workspace pins a narrow [DFD 3.0.0 compatibility backport](https://github.com/jja725/datafusion-distributed/blob/b450cf24b5b4db8791ad41cf529b57f1a71e0dfb/BACKPORT.md)
without changing the resolved DataFusion 54 / Arrow 58 versions or features.
It also includes [upstream task-cache cleanup](https://github.com/datafusion-contrib/datafusion-distributed/pull/780):
closing a coordinator channel releases the worker cache's plan and session
references immediately. Existing partition streams retain their own references.

| Setting | Default | Meaning |
| --- | --- | --- |
| `SQL_POOL` | unset | `;`-separated members, each `<node_id>=<http_url>,<worker_url>`. Unset: queries run on the receiving node only. |
| `SQL_POOL_REGISTRY` | unset | Opt into leased worker discovery in the existing etcd service. This names the pool; `SQL_POOL` then contains only this node's advertised addresses. |
| `SQL_POOL_MAX_MEMBERS` | `256` | Maximum members in a registered pool, from 1 to 4096. Use the same bound on every member. |
| `SQL_REGISTRATION_LEASE_SECONDS` | `30` | Worker registration lease, from 10 to 300 seconds. A lost published lease requires a process restart. |
| `SQL_WORKER_LISTEN` | `0.0.0.0:<port of this node's worker URL>` | Address of this node's worker endpoint. |
| `SQL_POOL_SECRET` | unset | Secret every worker call between members carries (16 or more printable ASCII characters); calls without it are refused. |
| `SQL_WORKER_MAX_TASKS` | `256` | Distributed tasks this node runs at once for all members' queries. |
| `SQL_WORKER_MAX_QUEUED` | `64` | Waiting pipeline reservations and unreserved tasks per worker, at most 65536. Zero refuses occupied capacity immediately. |
| `SQL_WORKER_QUEUE_WAIT_MS` | `30000` | Maximum worker capacity wait, from 1 to 300000 milliseconds. Queue overflow, impossible demand and wait expiry fail explicitly with `resources_exhausted`. |
| `SQL_WORKER_CPUS` | `auto` | The CPUs this node reports to the pool in its heartbeats, with the host and CPU pool it shares them through (see [Routing](#routing)): `auto` resolves them from the kernel (the binding cgroup CPU quota, the CPUs the node may run on, at most `SQL_THREADS`, and the boot id), `off` reports none. Members that report nothing are priced as reference nodes of their own. |
| `SQL_STAGE_MAX_TASKS` | `0` | Tasks one stage of a query may use; `0` means one per ready member. |
| `SQL_SCAN_BYTES_PER_TASK` | 256 MiB | Estimated stored bytes per distributed scan task; a scan never uses more tasks than it has fragments. |
| `SQL_SCAN_CPU_ROWS_PER_TASK` | `0` | Optional pre-filter live rows per scan task as a CPU-work target, including when projected byte sizes are known. The larger byte/row estimate requests tasks, subject to fragment and stage limits. When both statistics are known, assignment balances each fragment's larger normalized byte/row weight. Zero preserves byte-first sizing. This is a work proxy, not measured CPU time or a memory guarantee; whole fragments remain indivisible. |
| `SQL_EXCHANGE_COMPRESSION` | `lz4` | Compression of exchanged data: `lz4`, `zstd` (Zstandard level 3, which Arrow IPC fixes) or `none`. The query's owner applies its own setting to all of the query's exchanges, unless the request's `exchange_compression` overrides it; readers decode any of them. Staged outputs use `SQL_SCALES_COMPRESSION`. |
| `SQL_EXCHANGE_BUFFER_BYTES` | 64 MiB | Bytes the reader of a stage's tasks buffers per worker connection before it stops pulling from that worker; a soft limit, since one larger message is still admitted and a partition waiting behind messages that nobody consumes reads past it (see **Query pools**). A query's connections buffer at most a sixteenth of the memory the query may hold on the node (its `SQL_QUERY_MEMORY_LIMIT_BYTES`, or the pool), half the eighth that spilling operators leave (see **Memory**), and at least one byte. |
| `SQL_BROADCAST_JOINS` | `true` | Send the build input of a collected hash join (see `SQL_JOIN_COLLECT_MAX_BYTES`) to every task of the stage that probes it; with `false`, that stage runs as one task that reads the whole build input. |
| `SQL_PARTIAL_REDUCE` | `false` | Aggregate again above each hash repartition that feeds a network shuffle, so a grouping that reduces its input shuffles fewer rows, at the cost of a pass when it does not. |
| `SQL_SHUFFLE_BATCH_SIZE` | `0` | Rows per batch that the worker stages of a streaming query produce, and so per shuffled message; `0` uses `SQL_BATCH_SIZE`. |
| `SQL_SINGLE_MAX_ESTIMATED_SECONDS` | `600` | `auto` runs a query on its owner alone when its estimated time on one reference node is below this. |
| `SQL_STREAMING_MAX_ESTIMATED_SECONDS` | `3600` | At or above this, a query is a staged-execution (`scales`) candidate; below it (and at or above the single threshold), a streaming candidate. |
| `SQL_AUTO_SCALES` | `false` | Whether `auto` runs `scales` candidates in `scales` mode (three-way routing). Otherwise they stream, and the routing reason says so. |
| `SQL_ROUTING_UNCERTAINTY` | `expected` | Which end of an estimate's plausible range `auto` compares with the thresholds, the memory pool and the deadline: `expected`, `low` or `high`. |
| `SQL_ROUTING_TOPOLOGY_CANDIDATES` | `3` | Stage task caps a streaming query's topology is chosen among, one task per ready member included (see [Routing](#routing)); `1` plans every streaming query with up to one task per ready member in each stage. |
| `SQL_ROUTING_BUILD_CANDIDATES` | `3` | Plans of a streaming query's hash joins its build strategy is chosen among, for its topology and the members' memory, the routed one included (see [Routing](#routing)); `1` plans every streaming query's joins as routed. |
| `SQL_ROUTING_BUILD_COLLECT_MAX_BYTES` | `268435456` | The largest build side, in estimated bytes, another plan of a streaming query's hash joins may collect into one hash table in every task that reads it (see [Routing](#routing)). |
| `SQL_ROUTING_ORDER_CANDIDATES` | `1` | Orders a streaming query's trees of three to eight inner joins are chosen among, for its topology, the routed one included (see [Routing](#routing)); `1` joins every streaming query's inputs in the order DataFusion plans them. |
| `SQL_ROUTING_SHARED_CPUS` | `true` | Whether distributed candidates are priced on the CPUs the ready members report they share (one container's CPU quota, one host), and `auto` runs a query on one node when a distributed mode is estimated slower there (see [Routing](#routing)); `false` prices every member as a reference node of its own. |
| `SQL_ROUTING_GRANTED_PARTITIONS` | `false` | Whether a streaming query's tasks on members that share CPUs plan with the partitions the CPUs granted to each allow (a stage's CPUs over its tasks, rounded down to a power of two, at least two), when that is fewer than `SQL_TARGET_PARTITIONS` (see [Routing](#routing)). |
| `SQL_RACE` | `off` | Which `auto` queries also run in the other of `single` and `streaming` when their first mode has not finished after `SQL_RACE_DELAY_MS`: `off`, `uncertain` (queries whose plausible estimated range spans the single threshold) or `always`. See [Racing](#racing). |
| `SQL_RACE_DELAY_MS` | `1000` | How long a racing query's first mode runs alone. |
| `SQL_RACE_BUFFER_BYTES` | 64 MiB | Result bytes each attempt of a racing query may hold before one attempt's rows are published. |
| `SQL_COST_PROFILE` | unset | A JSON file describing the reference node: `cores`, throughputs (`scan_bytes_per_second`, `operator_rows_per_second`, `spill_bytes_per_second`, `network_bytes_per_second`, `storage_bytes_per_second`, `output_bytes_per_second`), stage overheads (`streaming_stage_seconds`, `scales_stage_seconds`) and operator `weights`. Fields it leaves out keep their defaults. `lance-context-tpch calibrate` fits one to measured runs (see [Calibrating routing](sql-tpch.md#calibrating-routing)). |
| `SQL_REFERENCE_SCAN_BYTES_PER_SECOND` / `SQL_REFERENCE_ROWS_PER_SECOND` | 1 GiB/s / 100 M rows/s | Throughputs of the reference node: stored bytes scanned, and rows probing a hash join (the unit of operator work). They override `SQL_COST_PROFILE`. |
| `SQL_SCALES_STORAGE` | unset | Intermediate storage of staged (`scales`) execution: an object store URI (`s3://bucket/prefix`, ...) or a directory every member reads and writes, the same on every member and used by no other pool, opened with the member's storage credentials from its environment. Unset: `scales` is unavailable on this node. |
| `SQL_SCALES_COMPRESSION` | `lz4` | Compression of intermediate outputs: `lz4`, `zstd` or `none`. |
| `SQL_SCALES_TASK_OUTPUT_LIMIT_BYTES` | `68719476736` (64 GiB) | Maximum data plus index bytes one staged task attempt writes; 16 bytes to 5 TiB. Each worker enforces its own limit. This is a per-attempt limit, not a query-wide shared-storage quota. |
| `SQL_SCALES_QUERY_OUTPUT_LIMIT_BYTES` | `68719476736` (64 GiB) | Positive byte budget for all data, index and manifest writes of one staged query across workers, stages and attempts. Charges precede writes and are not refunded during the query, including on failure, cancellation or cleanup. |
| `SQL_SCALES_MAX_FETCHES` | `8` | Concurrent intermediate object reads per node and configured store, shared across staged queries; 1 to 1024. Waiting readers remain cancellable. |
| `SQL_SCALES_GROUP_BYTES` | `33554432` (32 MiB) | Encoded frames one staged task attempt may hold, charged to its query's memory pool, so it writes each output partition's frames together and readers fetch them in fewer requests (see [Intermediate outputs](#intermediate-outputs)); at most 1 GiB. `0` writes each frame as it is encoded. |
| `SQL_SCALES_TASK_ATTEMPTS` | `3` | Attempts a staged task gets before its query fails (`1`: no retries). |
| `SQL_SCALES_MAX_RUNNING_TASKS` | `0` | Tasks of one staged query running at once; `0` means one per ready member when the query starts, or one per member if none is ready then (as briefly after a membership change). |
| `SQL_SCALES_COALESCE_TARGET_BYTES` | `0` | Adaptive coalescing (see [Adaptive coalescing](#adaptive-coalescing)): a staged stage that reads shuffled outputs runs as fewer tasks than planned, each covering consecutive planned tasks that together read at most this many committed (encoded) bytes. `0` keeps the planned tasks. |
| `SQL_SCALES_ADAPTIVE_JOINS` | `false` | Adaptive join selection (see [Adaptive join selection](#adaptive-join-selection)): each partitioned hash join of a staged query builds its table from whichever input committed fewer bytes. |
| `SQL_SCALES_SKIP_EMPTY_STAGES` | `false` | Empty-stage elimination (see [Empty stages](#empty-stages)): a staged stage whose committed inputs prove it produces no rows runs no tasks. |
| `SQL_SCALES_SKEW_THRESHOLD_BYTES` | `0` | Skew splits (see [Skew splits](#skew-splits)): a planned task of a staged join stage that reads more than this many committed (encoded) bytes from a splittable join input, and more than `SQL_SCALES_SKEW_FACTOR` times that input's median task, runs as several tasks, each reading a range of the input's producers. `0` never splits. |
| `SQL_SCALES_SKEW_FACTOR` | `5` | How many times its input's median task a skewed task reads, at least (see `SQL_SCALES_SKEW_THRESHOLD_BYTES`); 1 or more. |
| `SQL_SCALES_REUSE_EXCHANGES` | `false` | Exchange reuse (see [Exchange reuse](#exchange-reuse)): a stage of a staged query that computes the same rows as another of its stages runs once, for the consumers of both. |
| `SQL_SCALES_RANGE_WINDOW_TASKS` | `0` | Range windows (see [Range windows](#range-windows)): a window without `PARTITION BY` that a staged query computes in its last stage runs as this many tasks, each over one range of its sort key, when its functions and frames allow; at most 4096. The new stages write the window's rows twice more, charged to `SQL_SCALES_QUERY_OUTPUT_LIMIT_BYTES`; keep it modest. `0` or `1` computes such windows on the owner. |
| `SQL_SCALES_STAGE_CACHE_BYTES` | `0` | Stage cache (see [Stage cache](#stage-cache)): committed bytes of stage outputs this node keeps for later staged queries it owns that run an equal stage; `0` disables it. Enabling it also reuses exchanges within queries. |
| `SQL_SCALES_STAGE_CACHE_ENTRY_BYTES` | `0` | The most committed bytes of one cached stage; `0` means a quarter of `SQL_SCALES_STAGE_CACHE_BYTES`. Larger stages run without the cache. |
| `SQL_SCALES_STAGE_CACHE_TTL_SECONDS` | `3600` | Cached stages are not read once this old. Plus twice `SQL_MAX_TIMEOUT_MS`, it must be less than `SQL_SCALES_RETENTION_SECONDS`. |
| `SQL_SCALES_RETENTION_SECONDS` | `86400` | Minimum time since a member first observes abandoned outputs before automatic cleanup. Each output carries its owner’s setting; the cleaner waits at least both that duration and its own setting. Must exceed `SQL_MAX_TIMEOUT_MS`. |
| `SQL_SCALES_FAULTS` | unset | Fault drills and tests only, in servers built with the `sql-fault-injection` cargo feature (never in production builds): faults staged execution injects on this node, `seed=<n>[,attempts=<n>][,delay_ms=<n>],<point>=<rate>,...` with the points `slow` (the attempt waits `delay_ms`), `before_task`, `while_writing`, `after_write`, `before_read`, `lose` (a committed data object is deleted), `lose_index` (a committed shuffle index is deleted), `duplicate` (a second attempt races the first) and `adapt` (an adaptive stage decision, or the split points of a [range window](#range-windows), fails after it is made, so the stage runs as planned). Choices follow the seed, so members with the same setting make the same ones; only a task's first `attempts` (default 1) attempts fail. |

A task can read anything the member's storage settings can open, so the worker
endpoint must only be reachable from the pool's network (for example, a
Kubernetes NetworkPolicy that admits only pool members to the worker port).
Set `SQL_POOL_SECRET` as well; without it the endpoint accepts tasks from every
client that can reach it, and the server logs a warning at startup.

Members probe each other's worker endpoints every five seconds, with a
two-second probe timeout. A successful heartbeat expires after the sum of
those intervals (seven seconds by default), using a monotonic clock. Expiry
also applies when the local probe loop stops progressing. A member that
does not answer, answers with an incompatible protocol, or refuses this
node's secret is not ready, and new queries place no tasks on it until it
answers again. A staged task that finds no member ready waits for one, at
most the heartbeat lifetime and with worker registration also a registry
refresh and its request limit (7 or 14 seconds by default), never past the
query's deadline, before it fails with `resources_exhausted`. A
member that answers it is draining (see [Draining](#draining)) gets no new
reservations or unreserved tasks, and finishes accepted pipelines. `GET /api/v1/sql/pool` reports this
node's state (`ready`, `unavailable`, `draining` or `stopped`), each member's state
(`unknown`, `synchronizing`, `ready`, `incompatible`, `draining` or `unreachable`) and this
node's worker activity (running, admitted and rejected tasks, refused
calls, unused `reserved_tasks`, outstanding `reservations`, `queued_requests`,
`queued_task_slots` and cumulative `queue_wait_millis`, including current
waiters). Successful member probes also report `instance_id`, `task_slots`
and `available_slots`, and the member's `cpus` when it reports them
(`SQL_WORKER_CPUS`): for example `"cpus": {"cpus": 15.0, "host": {"id":
"<16 hex digits>", "cpus": 96.0}, "pool": {"id": "<16 hex digits>", "cpus":
15.0}}`, where members with the same `pool` id share its CPUs. Free slots are
a heartbeat snapshot, not a reservation; `available_slots` is omitted after
expiry. A member whose process restarted
between two probes stays `ready` with its previous `instance_id` until this
node probes it again, and the new process refuses work pinned to the previous
one: to see that every node probed the new process, compare the `instance_id`
each node reports for that member with the one the member reports in its own
`this_node` entry.

Before a streaming query registers any task, it reserves real worker slots
for all stages of its live execution graph. Every worker must grant its
share; a refusal releases the partial reservation set and fails the query
explicitly without starting partial work. A worker that reserved nothing
because it is draining, stopping, restarted or unreachable, which this node's
last probe may not show yet, is the exception, and so is a reservation that
failed in this node's connection to the worker, as one sent on the
connection to a process that has just stopped can: the owner releases the
partial set, probes that member again, and places the whole graph again on
the ready members, leaving out each worker that refused or whose
reservation failed and each worker that did not answer the release of its
share. A worker that granted slots before its connection failed, or that
did not answer their release, may hold them until its lease expires. A
restarted member takes part with its new process once that probe finds it
ready. The query fails with the first refusal only when the remaining
members cannot take the graph. Each worker uses one bounded FIFO
for complete pipeline reservations and individual staged tasks whose inputs
are already committed. A large head request accumulates free slots; later
small requests cannot take them first. Waiting occurs before task registration.
Placement uses capacity
snapshots as hints; the worker's response is the authority. A graph larger
than the pool's total slots cannot run in streaming mode. `scales` can run
stages in bounded waves instead; an explicit mode never changes silently.

Reservations are bound to a logical query and the selected worker process.
The owner acquires workers in a total order by their pinned process identities,
independent of placement preferences or configured member names. This prevents
cycles while several owners hold partial reservations and wait for capacity.
It renews each acquired lease while waiting for later workers and throughout
execution. Unused slots expire after 15 seconds
without renewal, using a monotonic clock and an independent worker reaper;
this bounds abandoned admission state after owner loss. Registered tasks
keep their own slots until their coordinator streams end. Cancellation,
completion and acquisition failure release unused reservations. A failed
renewal fails a live streaming query explicitly while a task placed on that
worker has not registered there yet, since the worker would refuse it. Once
the owner has seen every task of a worker's share registered, the lease
holds no slot the query still needs. The worker's answer that the lease
expired or was released, for example after the owner stalled for longer than
the lease, is then logged as a warning and does not fail the query: it
counts as contact with the worker, like a successful renewal, and renewals
continue, so that a worker lost later is still detected. Any other failed
renewal, such as a timeout or a lost connection, is logged and renewals
continue at the usual interval; the query fails, with an error that names
the worker, only when a renewal that started a whole lease after the last
one the worker answered fails as well. A lost path between the owner and a
worker therefore fails the query within the lease plus one renewal timeout,
which is the pool's connect timeout but at least 2 seconds (2 seconds by
default), or plus two renewal timeouts when a third of the lease is shorter
than one. With the defaults, that is at most 17 seconds, before HTTP/2
keep-alive closes the connection of the task registrations (after 20 to 30
seconds). An owner stall shorter than the lease is tolerated, but a stall
that delays a renewal's start past a lease after the last answer, which a
stall longer than two thirds of the lease can, leaves the decision to that
renewal alone: unless the worker answers it, the query fails. Like the task
registrations, renewals and releases keep reaching a worker that drops out
of this node's view of the pool membership while the query runs. A lost
registration stream alone fails the query only once its output has ended,
and the worker frees that task's slot at once, although the task may still
stream to other workers. A worker that loses the tasks themselves fails the
query through the streams that read them. Draining rejects queued and new
work while existing leases may still renew and register their tasks.
Cancellation and disconnection remove pending queue positions; pending
reservation retries share one allocation and the number of duplicate RPC
observers is also bounded. The worker wait limit applies independently of
the query deadline, which covers all admission and execution and is never
extended. The existing bounded owner queue still applies. Initial owner and
streaming pipeline admission are included in `queued_ms`, before the query
enters `running`; staged task waits occur within stage execution. Dynamic
stage sizing remains separate work.

Each worker startup gets a new process identity. Task registration and
execution pin the identity selected by the coordinator, including when a
connection reconnects to the same address. A replacement process rejects
old tasks before allocating slots or waiting for their plans. Required live
streaming exchanges fail explicitly; eligible `scales` tasks retain their
bounded retry contract. New queries can use the replacement after discovery.
Configured worker URLs must not contain fragments; the engine adds its own
process marker to internal task URLs. The REST API and configured network
addresses are unchanged.

Worker protocol revision 5 adds bounded capacity waiting to lifecycle,
reservations and indexed task reports, and checks the wire
version on every task call, not just during discovery. It includes the query
crate, plan codec and pinned execution dependency versions. Older workers
cannot participate in the same distributed query pool; update all members
to a compatible version. Embedders that change codecs or function semantics
must also assign a distinct worker protocol version. Standalone `single`
execution needs no worker listener or heartbeat.

### Leased worker registration

To let workers join and leave without editing their peers' configurations,
set `SQL_POOL_REGISTRY` to the same pool name on every member. Each process
configures only its own addresses:

```bash
SQL_ENABLED=true \
SQL_NODE_ID=node-a \
SQL_POOL='node-a=http://10.0.0.1:3000,http://10.0.0.1:7070' \
SQL_POOL_REGISTRY=analytics \
SQL_POOL_SECRET=... \
ETCD_ENDPOINTS=http://etcd:2379 \
lance-context-server --data-dir s3://bucket/lance-context
```

This uses the existing `ETCD_*` connection, authentication and TLS settings.
Records live under `<ETCD_PREFIX>/sql/pools/<pool>/nodes/<node>` and contain
the node's HTTP/worker addresses, process UUID and worker protocol. The
existing store registry still defines the tables; registration stores no
query plans, results or catalog entries. Disabled SQL and static pools
perform no worker-registry I/O.

Registration atomically refuses duplicate node IDs or endpoint addresses and
enforces the configured member bound across concurrent joins. Give each live
process a unique `SQL_NODE_ID`. Reusing one after an abrupt exit requires its
old lease to expire first. A process that loses a published lease stays
unavailable until restart; it cannot reclaim the name from a replacement.

Each node refreshes every two seconds with a five-second request limit. Its
local membership expires no later than seven seconds after a refresh began,
and never later than its confirmed lease. A stopped or hung refresh loop
cannot leave admission ready indefinitely. A refresh error immediately stops
new admission; successful refresh of the same valid lease can restore it.
An existing lease is renewed before reading membership, so a stalled member
read does not itself prevent renewal. Renewal alone never restores readiness.
Until registration is ready, `POST /api/v1/sql` returns `503 pool_unavailable`
and SQL readiness returns `503` with `"state": "unavailable"`.

Workers must also answer heartbeats with their registered UUID, compatible
protocol and the same member-list fingerprint. A worker still learning a
changed membership reports `synchronizing` and receives no new placements:
it would refuse to connect to a member it has not observed. A node that
applies a changed membership discards every member's readiness, probes the
members at once and, while one is still `synchronizing`, again after 200 ms,
doubling the delay up to the probe interval. Staged tasks placed meanwhile
wait for a ready member (see [Query pools](#query-pools)).
The fingerprint covers records, so unrelated etcd/catalog revisions do not
invalidate readiness. Pool diagnostics include `registration.ready`,
`revision`, `membership_id`, `max_members` and any error, plus each probed
worker's `membership_id`.

Registration loss cancels queued worker admissions. Existing reservations
may renew and register their remaining tasks; accepted tasks and results
remain available. Task transports retain the addresses authorized when the
task started. The shared connection cache is bounded by the member limit,
and eviction does not close active transports. Normal drain retains its
registration while accepted work finishes. After draining, the service
allows up to five seconds to release its own lease; unavailable etcd or an
abrupt exit leaves lease expiry to remove it. Membership discovery does not
recover a lost query owner or change either execution mode's failure contract.

### Routing

`auto` estimates how long a query would take on one reference
node, described by the defaults below or by `SQL_COST_PROFILE`: 16 cores,
1 GiB/s of stored bytes scanned and decoded, 100 M hash-join probe rows per
second, 512 MiB/s of spill, 1 GiB/s of network per node, 512 MiB/s of
intermediate storage per node, 128 MiB/s of results encoded for the client,
and 0.05 s (streaming) or 0.5 s (staged) per distributed stage. The estimate
walks the final physical plan with the row estimates of
[join planning](#join-planning) and adds:

- **scan**: stored bytes of the scanned columns;
- **compute**: rows through every operator, weighted per operator (filters
  0.1, computed projections 0.05, hash builds 1.5, probes 1, join output 0.3,
  grouped aggregation 1, aggregation without grouping 0.2, sorts 0.1 per row
  and doubling, top-k 0.2, windows 1, hash repartitioning 0.2), on as many
  cores as the operator has partitions;
- **serial** work on one core: single-partition operators, a hash table
  collected into one partition, merging sorted partitions;
- **spill**: aggregation and sort state beyond the node's memory pool, written
  and read back once;
- **output**: the result's bytes.

The parts are added, not overlapped, so the estimate leans long when scans and
compute overlap. Queueing is not included. Every row estimate has a plausible
range, and the estimate is reported with its range: every row estimate at the
low, or the high, end of its own range. The query's memory is estimated too:
hash join build sides (twice their size while they are concatenated) and
window buffers cannot spill; aggregation and sort state can.

One node's memory is also estimated as its memory pool reserves it: the
`single` candidate's `reserved_memory`. Whether `single` fits, and what a
`single` query holds in admission's budget, rest on that estimate, which
differs in two ways:

- It counts the rows runtime filters are sure to remove. At a scan below a
  hash join's probe side, the join's filter keeps the rows an equi-join with
  the join's build side would keep. It counts when it is a list of keys that
  Lance filters on, or a lookup that pays for itself even at the highest cost
  measured. The operators between the scan and the join then see only those
  rows, and a hash join whose build side holds that scan builds on fewer rows.
- A hash join holds its build side as the pool reserves it: the batches it
  collects, then those and its hash tables (one per partition, or one when it
  collects its build side; each a power of two of buckets for eight sevenths
  of its rows), but not the copy the batches are concatenated into.

The reported estimate and its time leave both out, so the single-node
reference stays comparable. Distributed candidates hold their
hash join builds as the pool reserves them too, in every task that builds
them: a build side collected whole has one table of all its rows in each
task that collects it, and a partitioned join one table per partition in
each task of its stage (every task runs all of the join's partitions, on its
share of the rows). They leave runtime filters out: a join's filter reaches
only the scans in its own task.

Below `SQL_SINGLE_MAX_ESTIMATED_SECONDS` the query is a `single` candidate,
below `SQL_STREAMING_MAX_ESTIMATED_SECONDS` a `streaming` candidate, and
otherwise a `scales` candidate, which runs in `scales` mode only with
`SQL_AUTO_SCALES` on. `SQL_ROUTING_UNCERTAINTY` picks the end of the range
compared with the thresholds; when the range spans a threshold the reason
says so. Each mode the node can run is then weighed for the query, with the
work of distributed modes divided among the tasks of the stage it runs in (at
most one per ready member, and as few as one: a stage whose inputs ask for
fewer tasks than there are members gains nothing from more) and their state
held as the plan's stages would hold it (see below; other members are
assumed to have this node's memory pool, spill space and settings),
exchanges over the network (streaming) or through intermediate storage
(staged), and the per-stage overheads. Streaming also sends a broadcast's
bytes to every task that reads them, with the overhead of a stage, and
partitions a collected hash join that emits unmatched build rows (left,
full, left semi, anti and mark joins), which then shuffles both of its inputs
and builds in parallel:

- A mode is infeasible when it needs more state that cannot spill per member
  (for `single`, as its memory pool reserves it)
  than seven eighths of the smaller of the memory pool and the query's memory
  limit (`SQL_QUERY_MEMORY_LIMIT_BYTES`, which bounds the query on every
  member it runs on; seven eighths of the pool is the budget admission gives
  such state, see [Admission](#admission)), more spill than the spill space
  left (or any spill with spilling disabled), or, for distributed modes, fewer
  than two ready members. `scales` is also infeasible when it is estimated to
  write more to intermediate storage than the query may
  (`SQL_SCALES_QUERY_OUTPUT_LIMIT_BYTES`), more in one task than a task attempt
  may (`SQL_SCALES_TASK_OUTPUT_LIMIT_BYTES`), or more output partitions per
  task than the 4096 a task may write (see below). An infeasible candidate
  gives way to the next feasible mode
  (`single` to `streaming`, then `scales`; `streaming` to `scales`, then
  `single`; `scales` to `streaming`, then `single`), and `scales` only with
  `SQL_AUTO_SCALES` on.
- When the selected mode is estimated to take longer than the time left before
  the deadline and another feasible mode is not, the query runs in the fastest
  such mode. The deadline itself never changes.

A distributed candidate's state comes from the stages its plan would run in.
Routing predicts the stages DataFusion Distributed plans for the routed plan,
by the same rules and with the same settings (`SQL_STAGE_MAX_TASKS`,
`SQL_BROADCAST_JOINS`) and scan task sizes, so they carry the numbers and task
counts the decision's `distribution` reports once the query is planned (for
`EXPLAIN ANALYZE`, those of the analyzed statement, whose head stage also
runs the analysis). Each stage's tasks are spread over the ready members, and
the owner also runs the head stage. A build side that every task collects
whole (a broadcast, or a join that runs in one task) is held by each task
that probes it; other state divides among a stage's tasks. The inputs of a
union run in tasks of their own, splitting the union's tasks in proportion to
the tasks each asks for (an input left without one runs inside a task of
another input), so their state divides among their own share, and a task of
the union holds only the inputs it runs.

- **Streaming** runs every stage at once: a member holds the state of all the
  tasks it runs together, each exchange connection its tasks read buffers up
  to `SQL_EXCHANGE_BUFFER_BYTES` (at most a sixteenth of what the query may
  hold on the node), and each task producing a broadcast keeps its output for
  the tasks that read it.
- **Staged** execution starts a stage once the stages it reads have committed
  their outputs and released their state, and runs at most
  `SQL_SCALES_MAX_RUNNING_TASKS` tasks of the query at once (one per ready
  member when `0`), each on the member running the fewest of them: a member
  holds the busiest set of tasks that can run together (tasks of one stage,
  or of stages that do not read each other), each with its upload buffer (two
  parts of the intermediate storage's part size), the frames it groups
  (`SQL_SCALES_GROUP_BYTES`) and its readers' decode buffers, and the owner
  also the head stage and the manifests of the outputs it reads.

A staged candidate is also weighed by what it writes. Each task of a stage
below the head writes the stage's output partitions: a shuffle's once for
every task of the stage that reads it (DataFusion Distributed multiplies the
producer's partitions by its consumer's tasks), a broadcast's once for all of
them. Routing estimates each stage's rows and their bytes from the plan's
estimates, spread evenly over its tasks, and adds what the format adds: a
frame holds up to a batch of one partition's rows and repeats the schema (each
frame is an Arrow IPC stream of its own, with an index entry), and each task
partition that gets rows ends with a smaller frame. The manifests of the
stages, which list every task's partitions, count too. The estimate is of
uncompressed data (Arrow IPC never lets a compressed buffer grow by more than
its length prefix), so a compressed query usually writes less; rows that skew
toward one task, exchange reuse and the stage cache are not modelled. Routing
compares the estimate, at the end of the range `SQL_ROUTING_UNCERTAINTY`
picks, with this node's limits (members enforce their own task limit and are
assumed to have the same). Charges are never refunded, so a failed attempt's
writes stay charged beside its retry's: when `SQL_SCALES_TASK_ATTEMPTS` allows
retries and the query limit holds the estimate but not one more attempt of its
largest task, the decision warns. The decision reports the estimate
(`candidates[].memory.committed`, and per stage `stages[].output`) and the
limits (`candidates[].output_limits`), and `EXPLAIN` prints a `scales storage`
line.

The state a candidate needs per member is the larger of the owner's and the
busiest other member's. The decision reports both, what one task of each
stage holds (`candidates[].memory`) and the budget they were compared with
(`candidates[].budget_bytes`), and `EXPLAIN` prints them. The single-node
estimate, which the thresholds use, is unchanged. When a member's Lance scans
are estimated to read ahead more than its native memory pool
(`SQL_NATIVE_MEMORY_LIMIT_BYTES`; each scan stream reads up to
`SQL_SCAN_IO_BUFFER_BYTES` ahead), the decision warns.

**Shared CPUs.** The model prices a distributed stage's work as divided among
its tasks, each on a reference node of its own. Members that share CPUs do not
have that many: four server processes in one container with a 15-CPU quota
run four tasks on 15 CPUs. Each member reports the CPUs it can use and the
host and CPU pool it shares them through (`SQL_WORKER_CPUS`): a host is a
running kernel, identified by its boot id; a CPU pool is the cgroup whose CPU
quota binds the process (the smallest quota from its own cgroup up, or its own
cgroup when none has one), with the smallest of that quota, the CPUs its
cgroup may run on and the host's. When some ready members share a pool or a
host, a stage's tasks are priced on the members' worth of CPUs they get: the
tasks on each pool count up to its CPUs over the members' mean, the pools of a
host up to the host's, averaged over where the round-robin placement of a
stage's tasks starts. Their compute, scans and exchanges divide among those
instead of among the tasks, so more tasks can be estimated slower, and a
distributed mode slower than one node: `auto` then runs the query on one node,
and says so in its reason, and a requested distributed mode runs with a
warning. The single-node estimate, which the thresholds use, is unchanged. The
decision's `cpus` reports the members, how many reported, the hosts and pools
among them, the mean CPUs and the members' worth of CPUs a stage of one task,
two, and so on runs on, and `EXPLAIN` prints it. Members that share no CPUs, or
report none, are priced as before; `SQL_ROUTING_SHARED_CPUS=false` prices
every member as a reference node of its own. The reports do not model how busy
those CPUs are with other work.

The query runs on its owner alone without a pool, when fewer than two members
are ready, and for metadata statements. A query whose scans do not all know
their stored size and rows is not estimated: `auto` uses the fallback mode,
`single`. An explicitly requested mode is never replaced; when the estimates
expect it to run out of memory or spill space, to write more than its output
limits, or to pass its deadline, the decision carries warnings instead. `streaming` always distributes on a node
with a pool and at least two ready members. With fewer, an explicitly
requested `streaming` or `scales` keeps its mode and runs as one task on its
owner, and the decision (and `EXPLAIN`) warns that the mode needs at least two
ready members. The response's `execution` reports the decision: its reason,
the estimate with its range, breakdown and memory, every candidate with its
estimate and feasibility, warnings and, for distributed modes, the stages and
their task counts.

**Streaming topology.** Routing prices streaming as DataFusion Distributed
plans it by default, with up to one task per ready member in each stage. When
a query is to stream (selected by `auto` or requested) on at least three ready
members, its topology is then chosen for the members' task slots and memory:
fewer tasks per stage take fewer task slots, and each member holds fewer
exchange buffers. Up to `SQL_ROUTING_TOPOLOGY_CANDIDATES` stage task caps are
priced with the same model, the routed one included: the most tasks per stage
whose pipeline the members' free slots hold (when the routed pipeline needs
more), the most whose pipeline all of their slots hold (when the routed
pipeline needs more), half the members, and two. Each member's slots, in all
and free, are a snapshot from its last probe, so slots freed since then count
as busy until its next answer; only a member's reply to the pipeline's
reservation grants slots. The query plans with a cap that can run (its state
and spill fit as above, and its tasks fit the members' slots), preferring one
whose tasks fit the free slots, then one estimated to finish before the
deadline; among these, the fastest at the end of the range
`SQL_ROUTING_UNCERTAINTY` picks, the routed one on a tie. On members that
share no CPUs, more tasks per stage are never estimated slower, so a query
whose routed topology fits keeps it, and one on busy or small members runs
with fewer tasks per stage instead of waiting for slots or failing; on
members that share CPUs, fewer tasks can be estimated faster on as many CPUs,
as they move fewer rows between members. The routed plan, its estimates, the
single-node estimate and the mode never change: only how many tasks run each
stage, which leaves the plan's operators, ordering, partitioning and results
as they are. When the plan DataFusion Distributed makes with the chosen cap
does not have the stages predicted for it, the query is planned again as
routed. The decision's `topology` reports the members' slots, the routed
(`initial`) and `chosen` topologies (stages, slots, estimates and
feasibility), the other caps priced, the reason, the microseconds pricing
took and whether the plan had the predicted stages (`revalidated`);
`distribution.max_tasks_per_stage` is the cap the query planned with, and
`EXPLAIN` prints the choice. A query that waits for node admission (see
[Admission](#admission)) is checked again once admitted, as the members'
slots can change while it waits: the caps priced are chosen among again, as
above, for the slots free then and the time left, and when another one wins,
the query is planned again with it, once, under a planning permit. The
prices stay; when the ready members or their slots in all changed, the query
keeps its plan, as it does when the plan made again does not have the stages
predicted for it. A query admitted at once, `EXPLAIN`, a raced query and one
that runs other hash join builds keep their plan. The decision's
`topology.admitted` then reports how long the query waited (`waited_ms`),
the members' slots once it was admitted, the cap it runs with
(`tasks_per_stage`), the reason, whether it was planned again and that plan
had the predicted stages (`replanned`), and the microseconds the check took;
`distribution` reports the plan it runs. With `SQL_STAGE_MAX_TASKS` set,
fewer than three ready members, or `SQL_ROUTING_TOPOLOGY_CANDIDATES=1`, every
streaming query plans as routed. Staged (`scales`) queries always plan as
routed.

**Join order.** DataFusion joins a tree of inner joins in the order the
query names its inputs, made connected (it joins next the first input that
shares a key with what is already joined), and then only swaps each join's
two inputs to build on the smaller one. A query that names a large table
before the small, selective ones it joins with therefore joins, and moves
between tasks, rows that later joins drop. With
`SQL_ROUTING_ORDER_CANDIDATES` above `1`, once a query's topology is chosen
(on two or more ready members), up to that many orders are priced for its
trees of three to eight inner joins on keys whose nulls never match (seen
through projections that only select columns), the routed one included.
Each input of such a tree is planned on its own for its estimate, which reads
no data. The orders listed are left-deep, and join at every step on a key
presumed unique in one side, through the equalities the query writes between
the two sides or, when there are none, those the equalities imply between
columns of the same type (`a = b` and `b = c` imply `a = c`), so that no step
can multiply rows. A key is presumed as the estimates presume it: of two
inputs joined on columns, the one whose largest table has fewer rows holds
it, and a column counts only when its input is that side of every equality
it appears in; the group-by columns of an aggregation are a key of it. Their
joins' output and moved bytes are estimated (a build side estimated at most
the larger of `SQL_JOIN_COLLECT_MAX_BYTES` and
`SQL_ROUTING_BUILD_COLLECT_MAX_BYTES`, or the former alone with
`SQL_ROUTING_BUILD_CANDIDATES=1`, is sent to every task, otherwise both
inputs move once), and the orders estimated below the routed one, best
first, are planned again from the query's optimized logical plan with the
tree rebuilt in that order: its inputs stay as they were, so do the bound
table versions, parameters, constants, scan filters and session, and each
other join condition is applied at the lowest join that reads every input it
reads. A tree is kept as routed when it joins fewer than three or more than
eight inputs, a key is not a column of one input, two inputs have a column of
the same name, a join condition could fail or differ on rows another order
joins (only comparisons, boolean logic, null tests, `LIKE` without an escape
character, `IN` lists and `BETWEEN` of columns and literals qualify), or a
join as routed joins on no presumed key. Each order is priced like a
topology, with the chosen tasks per stage, once with the routed join
threshold and, unless `SQL_ROUTING_BUILD_CANDIDATES=1`, once with the
threshold the build step would try first for it, so that an order is
credited with the build sides it makes small enough to collect; the routed
order is priced alike. Among the plans that can run,
those whose tasks fit the free slots come first, then those estimated to
finish before the deadline, and an order's fastest plan stands for it;
another order replaces the routed one only when it is estimated at least a
fifth faster. Listing and planning stop after 250 ms or at the deadline. The
build step below then chooses how the chosen order's hash joins build. When
the plan DataFusion Distributed makes does not have the stages predicted for
it, the query plans as routed. The mode, the routed estimates and the
single-node estimate stay the routed plan's; a race runs the routed plan on
one node, and admission holds the chosen plan's estimate. The decision's
`join_order` reports the tasks per stage, each tree (its inputs, its joins as
routed, how many orders were listed or why it was kept), the routed
(`initial`) and `chosen` orders (each tree's order, the estimated bytes and
the plans priced), the others priced, the reason, the microseconds listing,
planning and pricing took, whether planning stopped early (`truncated`) and
whether the plan had the predicted stages (`revalidated`); `EXPLAIN` prints
the choice, and its logical plan shows the order. Orders are not tried for
`single` and `scales` queries, joins planned without the estimates
(`SQL_COST_BASED_JOINS=false`), or with fewer than two ready members.

**Hash join builds.** A streaming query's hash joins are planned with the
fixed `SQL_JOIN_COLLECT_MAX_BYTES` before routing (see
[Join planning](#join-planning)), which knows neither how many tasks a
broadcast reaches nor the members' memory: a broadcast moves its build side
once for every task of the join's stage and holds it whole in each, where
partitioning moves both inputs once and divides the table among the tasks.
Once a query's topology is chosen (on two or more ready members), up to
`SQL_ROUTING_BUILD_CANDIDATES` thresholds are priced, the routed one
included. The joins a threshold decides are those whose collected build side
DataFusion Distributed would broadcast (inner, right, right semi, anti and
mark joins once the smaller input is on the build side); ordered by the
estimated bytes of that side, a threshold between two of them collects the
smaller ones. Besides the routed threshold, these are tried: the one whose
joins are estimated to move the fewest bytes among those whose tables fit the
memory budget of each member, and the one that collects the most joins that
fit; or, when the routed plan does not fit, the one that partitions the
fewest joins to fit, and then collecting none. No join estimated above
`SQL_ROUTING_BUILD_COLLECT_MAX_BYTES` is collected that the routed threshold
does not collect. Each threshold's plan is made again from the query's
optimized logical plan, keeping its bound table versions, parameters,
constants and session, and reading no data (a scan's filter sample is taken
once per query); it is priced like a topology, with the chosen tasks per
stage, and a plan whose joins build as another's do, or whose schema or
output ordering differ, is not priced. The query plans with a plan that can
run, preferring one whose tasks fit the free slots, then one estimated to
finish before the deadline; another plan replaces the routed one only when it
is estimated at least a tenth faster, so close estimates do not flip the
choice from one run to the next. Planning again stops after 250 ms or at the
deadline. When the plan DataFusion Distributed makes from the chosen plan
does not have the stages, and the boundaries between them, predicted for it,
the query plans as routed. The mode, the routed estimates and the
single-node estimate stay the routed plan's; a race (see [Racing](#racing))
runs the routed plan on one node, and admission holds the chosen plan's
estimate. The decision's `build` reports the tasks per stage the plans were
priced with, the members' memory budget, the routed (`initial`) and `chosen`
plans (their threshold, how each join builds, and their estimates as a
topology's), the others priced, the reason, the microseconds planning and
pricing took, whether planning stopped early (`truncated`) and whether the
plan had the predicted stages (`revalidated`); `EXPLAIN` prints the choice.
With broadcasts off (`SQL_BROADCAST_JOINS=false`), joins planned without the
estimates (`SQL_COST_BASED_JOINS=false`), `SQL_JOIN_COLLECT_MAX_BYTES=0`, or
`SQL_ROUTING_BUILD_CANDIDATES=1`, every streaming query's joins plan as
routed.

**Partitions per task.** DataFusion plans a query with `SQL_TARGET_PARTITIONS`
partitions, for the CPUs of one node, and a streaming query runs a task of
each of its stages on each member at once, each with that many partitions, so
members that share CPUs run several times more partitions than they have
CPUs. With `SQL_ROUTING_GRANTED_PARTITIONS=true`, once a streaming query's
topology, join order and hash join builds are chosen, its tasks on members
that share CPUs plan with the partitions the CPUs granted to each allow: the
members' worth of CPUs a stage's tasks run on (see the shared CPUs above;
with `SQL_ROUTING_SHARED_CPUS=false` the step does not run), over the most
tasks one of its predicted stages runs (one per ready member, or as the
topology or `SQL_STAGE_MAX_TASKS` caps them), rounded down to a power of two
and at least two. Two members of one 15-CPU pool grant each of a stage's two
tasks 7.5 CPUs: four partitions. When that is fewer partitions than the query
planned with, the query is planned again with them from its optimized plan,
keeping its join order and builds, and that plan replaces the one chosen
before unless its schema or output ordering differ, it would run in other
stages, or the plan DataFusion Distributed makes from it does not have the
stages predicted for it. The cost model prices fewer partitions as idle cores
and does not price partitions contending for shared CPUs, so the choice
follows the CPUs granted: the estimates, the mode, the topology and what
admission holds stay those of the plan chosen before. The decision's
`partitions` reports the tasks per stage, the CPUs they run on and those
granted to each, the partitions the query planned with (`initial`) and runs
with (`chosen`), the reason, the microseconds planning again and checking the
stages took, and whether the plan had the predicted stages (`revalidated`);
`EXPLAIN` prints it. Members that share no CPUs, or report none, queries
planned with two partitions or fewer, and plans without stages (which run as
one task on their owner) keep their partitions. Off by default.

Several server processes that share one CPU quota each run their own query
runtime (`SQL_THREADS`, one thread per CPU by default) and Lance's CPU pool
(`LANCE_CPU_THREADS`, by default one thread per CPU less
`LANCE_IO_CORE_RESERVATION`, two), and their threads together are several
times the quota. Setting both to each process's share of the quota (for two
processes on 15 CPUs, 8 each) lets the same CPUs do the work with less
contention; `SQL_TARGET_PARTITIONS` follows `SQL_THREADS` unless it is set.

Window aggregates with `FILTER`, such as
`count(*) FILTER (WHERE v > 5) OVER (PARTITION BY k)`, never run in
distributed tasks: tasks run encoded plans, and DataFusion 54's plan encoding
drops the `FILTER` clause of a window aggregate. `auto` runs a query with such
a window on its owner alone, and `streaming` and `scales` refuse with
`unsupported_mode` a query whose window aggregate with `FILTER` would run in a
task. A window that runs above every stage, on the owner, keeps its `FILTER`,
so such a query runs in either mode: a window over all rows of an aggregated
subquery, for example.

**Staged execution.** `scales` plans a query exactly as `streaming` does (the
same stages, tasks and scan assignments) but runs the stages one after
another instead of all at once: every task of a stage writes its output to the
intermediate storage, the owner commits the stage once all its tasks
succeeded, and the stages above read the committed outputs. The owner runs
at most `SQL_SCALES_MAX_RUNNING_TASKS` tasks of a query at once, each a
distributed task on a ready member. A task that fails for a reason another
attempt may avoid (the intermediate storage failed, the member had no task
slot or memory, the member stopped or could not be reached) runs again, on
another member when there is one, up to `SQL_SCALES_TASK_ATTEMPTS` attempts;
other failures, such as an invalid computation, fail the query at once, and
retries never extend its deadline. Outputs of attempts that were not
committed are never read, and a read of a committed output that fails for a
passing reason (a storage timeout, say) is tried again where it stopped.

Each task execution writes one `data.arrow` and one `partitions.index` under
its attempt prefix and a fresh write UUID, including when every partition is
empty. The index selects independent Arrow IPC batch frames from the data
object; a task may have at most 4096 output partitions. A duplicate execution
cannot overwrite previously reported files. Both objects must finish before
the task can report success and the owner can publish its stage manifest.
Exchange byte statistics include the shared index once per task.

The owner also enforces `SQL_SCALES_QUERY_OUTPUT_LIMIT_BYTES` across the entire
query. Each object write or multipart part charges its bytes before storage I/O;
stage manifests use the same budget. Failed, duplicate and recomputed attempts
consume that budget too. A lost response or cancelled write can leave stored
bytes, so its charge stays until the query ends even if cleanup succeeds.
Quota exhaustion fails explicitly with `resources_exhausted`; a refused charge
also rejects smaller later writes, retries and competing attempts. Stopping staging
revokes further charges; a late writer can finish only writes already charged.
Before returning the head's first batch or empty result, the owner checks for a
late refusal and revokes charges under the same lock.
This bounds one query's attempted output payloads. Bucket-wide capacity across
queries, provider metadata, and the lifetime of orphaned objects remain separate
storage controls.

`charged_output_bytes` reports these conservative charges, including manifests
and failed writes; `shuffle_bytes` continues to report committed task outputs.
EXPLAIN shows `query_output_limit_bytes`, and EXPLAIN ANALYZE includes the charged
total. Pool members use worker protocol revision 12 so an older worker cannot
silently omit the budget calls.

One encoder drains all output partitions, keeping their individual order.
The data and index uploads each hold one admitted part buffer and at most one
part in flight. Part sizes are at least 5 MiB and grow with the configured
output ceiling to stay within the 10,000-part store limit. There is no local
shuffle staging file; other operators retain their normal spill policy.
Partition metadata, upload buffers, codec working allowances and read buffers
share the task's memory pool. A batch that cannot fit fails explicitly.
Decoded Arrow buffers retain their admission through clones and slices.
These are component budgets, not a hard cap on process RSS or every provider's
HTTP/TLS allocation.

Before a stage manifest is published, the owner counts its JSON encoding and
admits the encoded buffer to the query's operator memory pool. Encoding uses a
fixed-size buffer, and storage payload clones retain its charge until their last
owner drops it. Insufficient capacity fails explicitly before publication,
including when committing a recovered generation. Retained metadata has its own
admission described below; provider working buffers remain separate.

When a generation was already committed, the owner also admits its fixed read
buffer and one response chunk before fetching the manifest body. Reads use
bounded ranges pinned to the observed object ETag/version. Changed, short,
oversized or failed responses return an error. Cancellation releases the buffer
and fetch slot; encoded bytes retain their memory charge through parsing.
The owner admits parser scratch and decoded strings/vectors to that same query
pool. The selected generation keeps its decoded metadata charged while the
coordinator, prepared plans or active readers retain it. Clones share that charge,
and the last owner releases it. Constructed generations retain their own
admission as described below. Stage maps and provider allocations have separate
lifetimes. The low-level storage read API is unchanged.

Recovery admits its object-presence lookup buffer before allocation or listing.
The buffer borrows paths from the selected committed manifest, removes duplicate
physical keys in place, and ignores abandoned objects without growing. Its full
allocated capacity remains charged until recovery finishes comparing it with the
manifest. Listing errors and cancellation release the charge. The admission is
based on the manifest's logical object entries; retained manifest metadata and
provider listing buffers remain separate from this lookup-buffer accounting.

The owner's pending, attempted, failed and recomputed task sets use fixed bit
buffers sized by each stage's task count. Each buffer is admitted to the query's
operator memory pool before allocation, including independent copies retained
across recovery. Unions do not allocate; out-of-range task IDs fail explicitly.
Dropping a set or cancelling the query releases its charge. Stage maps and
decoded output metadata remain separate allocations.

Attempt counters use fixed buffers sized from the planned stages and task counts.
The owner admits both the stage lookup and counters to the query's operator
memory pool before execution and retains their charge through retries and
recovery until the coordinator is dropped. Invalid stage/task IDs fail explicitly.
Exhausting a task's attempt counter returns `resources_exhausted` before it can
wrap or reuse an earlier attempt's identity.

Each stage prepares at most the resolved `SQL_SCALES_MAX_RUNNING_TASKS`
logical task futures at a time. Completing a task opens a place for the next;
waiting task IDs stay in the bit set. Outcomes are consumed as they finish
instead of accumulating in a second complete-stage result vector. The shared
attempt slots still enforce the query's execution limit across all stages,
including retries and duplicate attempts. Cancellation drops the active
window. This bounds task-future count per stage; retained output metadata and
the number of stages have their own memory lifetimes.

Recovery waves admit retained error-message capacity and their collection buffer
to the query's memory pool. The collection grows only when a task reports lost
inputs, and admits both the old and new buffers during expansion. It keeps at
most one report per pending logical task and preserves complete messages needed
to identify damaged objects. A budget refusal fails the query explicitly with
`resources_exhausted`; finishing or cancelling the wave releases its charges.
Per-attempt error construction and final response formatting remain separate
from this retained collection's accounting.

The repair's producer-to-task collection also admits its container to the query
pool, in addition to the task bit sets' own reservations. It grows only for a
new damaged input stage, accounts for old/new buffer overlap and preserves
ascending producer order and complete task membership. Its consuming iterator
retains the container charge across recomputation waits; cancellation releases
both the remaining entries and their task sets. A budget refusal fails the
query explicitly.

The retained stage index and each dependency vector also enter the query memory
pool before their buffers are allocated. Growth admits the old and new buffers
together; partially collected graphs release their charges on failure. Stage
lookup/replacement, dependency order, repeated references and reproducibility
decisions are unchanged. Head dependencies keep their own reservation until
their final use, including when they outlive the stage index. Refusal fails before
storage registration or task execution. This accounts for the retained graph
containers, not the underlying physical plan objects or planner traversal scratch.

Waiting staged tasks share their stage plan. Each attempt obtains a running slot
before specializing and encoding that plan, so queued tasks do not retain their
own encoded plans. The fixed encoding buffer is admitted to the query's operator
memory pool, and its charge follows any byte-buffer clones. Retries and duplicate
attempts use the same slot admission; cancellation and preparation failures
release the slot. Temporary codec structures and provider working buffers remain
separate from this encoded-buffer accounting.

Before dispatching an attempt, the coordinator also admits a fixed buffer for
the batch handles in its output report. Reports contain one row per planned
output partition; excess rows fail as they arrive, and incomplete reports fail
at the end. Empty frames do not occupy buffer slots and remain cancellable.
The collection keeps this reservation through report parsing. Arrow payloads
retain their producer/transport ownership.

Workers keep their written partition descriptors charged until report conversion
finishes. Before constructing the nine-column Arrow report, the worker counts
index JSON without allocating strings and admits its payloads, offsets, numeric
and validity buffers plus a fixed metadata allowance. Indexes are encoded
directly into the admitted final buffer. Row/offset overflow and insufficient
memory fail explicitly; the wire schema and NULL/measurement encodings are
unchanged. Report backing buffers share one charge through clones and slices,
released only after the final backing owner drops. The low-level public writer
still returns caller-owned descriptors; provider allocations and total RSS have
separate contracts.

Each stage also admits its fixed completed-task slots before execution. Parsing
reports admits the copied paths, partition descriptors, index metadata and JSON
scratch to the query memory pool before allocation. Successful tasks transfer
that charge into the new stage manifest without reserving the same bytes twice.
Discarded, cancelled and losing attempts release their own copied metadata.
The committed generation retains its charge through the coordinator, plans and
readers until the last owner drops it. Recomputation admits independent copies
of unchanged tasks while reusing the new tasks' existing charges; refusal leaves
the previous generation intact. Public low-level report helpers keep their
caller-owned allocation contract.

The coordinator also admits a fixed manifest-index entry for every planned
stage before execution. Sparse stage identifiers retain their identity, and
publishing or replacing a generation reuses its existing slot. Looking up a
stage or preparing readers shares only the selected manifests and does not copy
the entire index. Replacing a generation or dropping the index does not release
metadata still retained by an active reader. Stage-plan graphs and repair maps
remain separate from this index allocation.

Each materialized reader validates its producer-to-consumer mapping before
reading, then keeps a position range over the shared immutable stage manifest.
It selects one object's metadata as that read starts, including across retries,
instead of copying every selected path and index into a separate vector for
each consumer partition. Cancelling a reader releases its manifest references;
other readers retain their own references. The stored manifest and the active
storage reader's working allocations remain separate memory requirements.

Workers admit manifest strings, vectors and parser scratch to the task's memory
pool while decoding staged read plans. Insufficient capacity fails explicitly.
The decoded metadata remains charged until its last plan, queued selection or
active reader drops; multiple readers share that charge. Stored generation
rereads use the same decoder and retain the charge through the coordinator and
its readers. Constructed manifests and recomputation copies have the same
ownership lifetime through their separate admission above. Worker report Arrow
arrays, stage maps and provider working buffers remain separate requirements.

Initial stages advance in dependency-ready waves, with at most the resolved
running-task capacity active at once. A shared producer runs once before its
consumers; duplicate input references keep their original meaning. Node states,
reverse dependency edges and the ready queue enter the query memory budget
before allocation. Invalid or cyclic required dependencies fail before stage
execution, and cancellation releases the scheduling buffers. Task retry and
selective-repair behavior is unchanged. This bounds initial stage futures;
physical plans, recovery recursion, provider allocations and total RSS still
have their own resource contracts.

Each recovery future also admits its boxed frame and ownership wrapper to the
query memory pool before allocation or polling. Suspended parent repairs keep
their charges while nested repairs request their own capacity. Refusal fails
explicitly before the new repair polls storage or runs tasks; cancellation and
completion drop captured state before releasing the frame reservation. The
charge includes inline await state. Physical plans, separately owned buffers,
executor stacks and provider allocations retain their own resource contracts.

Readers validate the complete index before returning a batch, then rescan it
in bounded chunks to fetch only the selected partition. They pin object
ETags/versions and validate ranges, sequences, digests, schemas and row counts.
A missing or damaged index has the same recovery contract as missing data.
This favors bounded memory over retaining an index proportional to output size;
index rescanning and per-batch IPC headers add storage and CPU overhead.
Failed or cancelled multipart uploads attempt abort for up to 30 seconds.
An abrupt process loss, an unavailable provider or an ambiguous completion can
still leave unfinished multipart state: configure the intermediate bucket's
incomplete-upload lifecycle policy as well as the completed-object retention
below. The application cannot enumerate unfinished provider uploads through
the shared object-store interface.

When a committed output is lost or damaged (`intermediate_missing`: it was
deleted, or no longer decodes), the owner recomputes it from its lineage: it
finds the producer tasks whose committed outputs are gone, runs them again
(and the tasks below them whose outputs are gone too), commits the
producer stage's next generation, and runs the failed consumer tasks again.
Consumer tasks that already read a recomputed task's old output keep their
results only when the producer stage is reproducible, that is, running its
tasks again writes the same rows to the same partitions: no volatile
functions (`random()`, ...), limits, windows or order-dependent aggregates
in it or below it (floating-point sums count as order-dependent). Otherwise
they run again too, so no consumer combines two runs of one task. The owner's
last stage verifies what it reads before it starts and can start again only
before it returned rows; an output lost after that fails the query with
`intermediate_missing`. Recomputations count against
`SQL_SCALES_TASK_ATTEMPTS` like retries, and never extend the deadline.

#### Adaptive coalescing

With `SQL_SCALES_COALESCE_TARGET_BYTES` set, the owner decides, just before a
stage first runs and from the committed outputs of the stages it reads,
whether it runs as fewer tasks than planned. A stage qualifies when it reads
only shuffled outputs (and broadcasts), at least one shuffle, and nothing in
it depends on which or how many tasks run: stages that scan tables (their
scans are split by task), stages that read an input coalesced by task, and
stages with task-isolated unions keep their planned tasks. For a qualifying
stage, the owner sums the committed encoded bytes each planned task would read
from its shuffles and groups consecutive planned tasks until the next one
would take the group over the target (a planned task that alone reads more
runs on its own; empty inputs collapse into one task). Each task then reads,
for each of its partitions, that partition of every planned task in its
group, from every shuffle it reads, so rows with equal keys still meet in one
task partition and joins and aggregates keep their meaning. The decision is
made once: retries and recomputation of the stage after lost outputs run the
same groups, so its manifests and lineage stay consistent. Consumers that
read a coalesced stage through a coalescing exchange (the owner's last stage,
typically) keep the planned partition layout and read the missing tasks'
partitions as empty.

Every decision is reported: the query's `stats.adaptive` lists, for each
stage planned as several tasks, the decision (`coalesced`,
`inputs_at_target`, `splits_sources`, `task_dependent` or
`no_shuffle_input`, with skew splits enabled `split_skewed` or
`not_skewed`, and `decision_failed` for a stage whose decision
[failed](#failed-decisions)), its planned and executed tasks and, for a stage that
qualified, the committed bytes its shuffle reads select in total and for its
largest task. A coalesced stage's `stats.stages` entry carries
`planned_tasks` next to the `tasks` it ran as, and the `ScalesExec` line of
`EXPLAIN ANALYZE` shows both. Staged readers carry their groups (and the
producer ranges of [skew splits](#skew-splits)) in plan format 4 (`codec/4`
in the worker version, whether or not adaptive execution is enabled), so
members of earlier versions and this one refuse each other's tasks instead
of reading the wrong partitions.

#### Empty stages

With `SQL_SCALES_SKIP_EMPTY_STAGES=true`, a stage whose committed inputs prove
that it produces no rows runs no tasks: the owner commits it as a stage of
no tasks, which every consumer reads as empty. The proof is conservative. It
starts from the rows each input stage committed and follows only operators
that never produce a row from no rows: projections, filters, sorts, limits,
repartitions, windows, grouped aggregates, unions whose every input is empty,
and joins whose needed inputs are empty (an inner or semi join with either
input empty, an outer or anti join with its preserved input empty, a full
join with both empty). Global aggregates, which return a row for no input
(`count(*)` is 0), the grouping sets of `CUBE`, `ROLLUP` and `GROUPING SETS`,
scans and every other operator count as producing rows, so such stages run.
An eliminated stage is reported in `stats.adaptive` with the decision
`empty_inputs` and `tasks` 0, and its `stats.stages` entry shows `tasks` 0
next to its `planned_tasks`. Its inputs' outputs stay committed for lineage;
nothing reads them, so losing them later recomputes nothing.

#### Skew splits

With `SQL_SCALES_SKEW_THRESHOLD_BYTES` set, the same decision point splits
skewed tasks of a stage that joins shuffled inputs with a partitioned hash
join. A planned task is skewed on an input of the join when it reads more
than the threshold in committed encoded bytes from it and more than
`SQL_SCALES_SKEW_FACTOR` (5) times the input's median planned task (the
lower median). It then runs as several tasks, its parts: each part reads a
consecutive range of that input's producer tasks, about the largest of the
median, the threshold and the coalescing target in bytes, and the planned
task's whole share of every other input; a task that reads no more than
that stays whole. Every row of the split input meets the rows it
could match in exactly one part, so the parts together return what the
planned task would; the price is that every part reads the other input
again. A task skewed on two inputs splits the one it reads more from, and
one whose skewed input came from a single producer task cannot divide it.

Only an input whose rows the join returns or matches one at a time splits:
the left input of inner, left outer, left semi, left anti and left mark
joins, and the right input of inner, right outer, right semi, right anti and
right mark joins. Full outer joins, the null-aware anti joins of `NOT IN`,
collect-left joins and an input the stage reads twice never split. The split
input must reach the join from its shuffle through projections, filters,
batch coalescing and repartitions alone, and between the join and its output
the stage may only do the same or aggregate partially (a later stage
finishes the aggregate). Since a split stage runs as more tasks than
planned, only a stage its consumer reads through a shuffle splits; one read
through a coalescing exchange (the owner's last stage) keeps its tasks.

Coalescing never groups a split task with others, so one stage can group
some planned tasks and split others. Its decision is `coalesced` when it
grouped tasks, `split_skewed` when it only split them, and `not_skewed` when
coalescing is off and no task was skewed. Its `stats.adaptive` entry lists
each split in `splits`: the planned task, the input stage (`input_stage`)
whose producers its parts divide, the number of `parts`, and the committed
bytes the planned task reads from that input (`input_bytes`) next to the
input's median (`median_bytes`) and the most one part reads from it
(`max_part_bytes`); `EXPLAIN ANALYZE` shows them as
`split task <task>=[stage <input>, parts=<n>, ...]` within the stage's
decision. Like coalescing groups, the split is decided once and kept for
retries and recomputation of the stage.

#### Failed decisions

A stage's decision applies whole or not at all. When making it fails because
what it needs could not be read or charged to the query's memory
(`intermediate_unavailable` or `resources_exhausted`), the stage runs as
planned: its planned tasks, no splits and its planned joins. Its
`stats.adaptive` entry (any stage's, like `empty_inputs`) and `EXPLAIN
ANALYZE` report `decision_failed`, none of its joins is listed in
`stats.adaptive_joins`, and the server logs the cause as a warning. The
planned run is kept for retries and recomputation of the stage, like any
decision. Other errors fail the query. Fault drills inject such failures with
the `adapt` point of `SQL_SCALES_FAULTS`.

#### Adaptive join selection

With `SQL_SCALES_ADAPTIVE_JOINS=true`, the same decision point also selects
which input of each partitioned hash join builds its in-memory table. The
distributed planner chose the build (left) input from estimates; before the
join's stage first runs, the owner compares the encoded bytes its two inputs
committed and, when the planned build input committed more, swaps the join's
inputs, so the smaller one is held in memory. A swap mirrors the join type
(a left outer join becomes a right outer join of the swapped inputs, a left
semi join a right semi join) and keeps the keys, the join filter, NULL
equality and the output columns, which a projection restores to the planned
order. Both inputs stay partitioned as they were, so each task partition
still joins matching hash buckets, and the swapped plan is kept for retries
and recomputation of the stage like coalescing groups are.

Only inputs whose committed size is the size of what the join reads qualify:
an input that reads one shuffled stage through projections or batch
coalescing. A join whose other input scans a table, reads a broadcast, or
filters, aggregates or joins rows first keeps its plan (`unknown_sizes`), as
does a join that cannot be mirrored (`unswappable`): the null-aware anti
joins of `NOT IN` and joins whose output order the plan relies on.
Collect-left joins, which build from a broadcast, are not candidates.

Every partitioned hash join of a staged query is reported in
`stats.adaptive_joins`: its stage, its position among the stage's
partitioned hash joins (inputs before the joins that read them), its planned
join type, the decision (`swapped`, `build_smaller`, `unknown_sizes` or
`unswappable`) and the committed bytes of its planned build and probe inputs
when known. The `ScalesExec` line of `EXPLAIN ANALYZE` lists them as
`adaptive join stage <stage>#<join>=[...]`. The swap changes only which
input a task holds in memory; the plan format and worker protocol are those
of adaptive coalescing.

#### Exchange reuse

The distributed planner plans a stage for every exchange, so a subquery or
common table expression that a query reads twice (the `revenue` view of TPC-H
Q15, or the same join in a query and its `HAVING` subquery) runs as two
stages that compute the same rows. With `SQL_SCALES_REUSE_EXCHANGES=true`, a
staged query runs such stages once: when it is planned, its stages are
compared bottom-up, and a stage whose exchange, planned tasks and plan equal
those of a stage compared before it is replaced by that stage. Its consumers
read that stage's committed outputs, and it runs no tasks; so does every
stage below it that only it read. Two plans are equal when they encode to the
same task plan, which names each table with the version the query bound, the
projections, filters and expressions, the stages below (after they were
compared the same way) and the partitioning of the stage's output. A
partial match counts too: when only a lower stage of two subqueries is
equal, both read one run of it.

Only reproducible stages are reused (see the recovery contract above): a
stage with volatile functions, limits, windows or order-dependent aggregates
in it or below it may write other rows each time it runs, so both copies run.
When the outputs of a reused stage are lost, the first consumer to find out
recomputes them; a task of another consumer that read the lost generation
runs again on the next one, and tasks that already finished keep what they
read, because the recomputed tasks write the same rows.

Every replaced stage is reported: the query's `stats.reused_stages` lists
each planned stage that ran no tasks with the stage it `reuses`, and the
`ScalesExec` line of `EXPLAIN` and `EXPLAIN ANALYZE` shows it as
`reused stage <stage>=[stage <reused>]`. `EXPLAIN`'s distributed plan
draws the reused stage under each of its consumers, and the `routing` row
lists only the stages that run. Streaming (`streaming`) queries do not
reuse exchanges: their stages hand rows to their consumers as they go,
without committing them.

#### Stage cache

With `SQL_SCALES_STAGE_CACHE_BYTES` above 0, a node keeps the committed
outputs of reproducible stages of the staged queries it owns, and a later
query it owns that runs an equal stage commits that stage from the cache
instead of running its tasks. Stages are keyed as exchange reuse compares
them (so enabling the cache reuses exchanges too): by their task plan, which
names every table with the version the query bound, and by the keys of the
stages below. Each key also holds the query's scope: its session options,
the functions it can call, the staged execution settings and whom it acts
for. The HTTP API takes the last from a digest of the request's
`Authorization` header (requests without one share an anonymous scope), so
requests with other credentials, as an authenticating proxy forwards them,
never read each other's stages. A query that reads a newer table version
runs new stages; nothing has to be invalidated when tables change.

Only stages exchange reuse may reuse are cached, and only when they run as
planned: a stage adaptive execution changed (coalesced, split, with swapped
joins or skipped as empty) runs without the cache, while the stages it reads
can still come from it. Before a stage first runs, its owner looks it up:

- a published entry younger than `SQL_SCALES_STAGE_CACHE_TTL_SECONDS` is
  read: the stage commits from it and runs no task;
- an entry another query is building is waited for, then read (or, when
  that query failed before the stage committed, built anew);
- otherwise the query builds the entry: the stage's tasks write into the
  entry's own directory, charged to the query's output budget, and the entry
  is published when the stage commits, if it fits. Publishing evicts the
  least recently used entries no query reads; a stage larger than
  `SQL_SCALES_STAGE_CACHE_ENTRY_BYTES`, or one that still does not fit, is
  not cached, and its outputs go with the query. At most 1,024 entries are
  built or published at once; past that, stages run without the cache.

Every query that reads or builds an entry holds it until its results are
read, and an entry in use is never removed: eviction, expiry and clearing
only stop later queries from reading it. A query that finds objects of an
entry lost stops the entry from being read again and recomputes the lost
tasks into its own outputs, from the table versions it bound (the versions
the entry was built from), as it repairs any committed stage; when those
versions are gone the query fails. Entry directories are named like query
directories and carry the owner's retention: the owner's cleaner keeps them
while they are cached. A stopping node removes them itself when it can;
after a restart (the cache starts empty) every member's cleaner removes what
is left after the retention.

The query's `stats.cached_stages` lists how the cache served each stage it
may keep: `hit`, `built`, `not_cached` (it did not fit), `adapted` or
`uncached` (the cache was full of builds), and whether the query `waited`
for another query's build. The `ScalesExec` line of `EXPLAIN ANALYZE` shows
them as `cached stage <stage>=[<outcome>]`. `GET /api/v1/sql/cache` reports
the node's cache: its bounds, entries, bytes, entries removed once no query
reads them, and its hits, builds, waits, evictions, expiries and
invalidations (`GET /api/v1/sql/pool` includes the same as `stage_cache`).
`DELETE /api/v1/sql/cache` stops every published entry from being read and
returns how many were `cleared`. See the
[design](../design/sql-stage-cache.md) for the key, lease and lifetime
rules.

#### Range windows

DataFusion computes a window without `PARTITION BY` over all its rows in one
partition, so a staged query computes it in its last stage, on the owner,
over the merged output of the sorted stage below. With
`SQL_SCALES_RANGE_WINDOW_TASKS` at 2 or more, such a window runs as that many
tasks instead, each over one range of its sort key. A new stage routes the
sorted stage's rows (which it no longer sorts) to the ranges by the `ORDER
BY` prefix that all the window's functions share; another runs one task per
range, which sorts its range and computes the window over it; the owner
reads the ranges in order and adds what the earlier ranges contribute: their
rows to `row_number` and `rank`, their last value to `dense_rank`, `count`
and `sum`, and the lesser or greater of the two for `min` and `max`. Rows
with equal keys always share a range, so the results are the one-task
window's, peers included: exactly so for `rank`, `dense_rank` and `RANGE` or
`GROUPS` frames. Rows tied on every `ORDER BY` key may be numbered in
another order by `row_number` and `ROWS` frames, an order SQL leaves open in
one task too.

The split points between the ranges are chosen once, before the routing
stage first runs, from a sample of the rows the sorted stage committed (at
most 64 frames, about 128 keys per range), and kept for retries and
recomputation. Committed outputs that cannot be read (lost ones, before they
are recomputed) are left out of the sample, which only makes the ranges less
even. Repeated keys give fewer split points, and some ranges stay empty. The
owner holds the first batch of every range that has rows before it returns
the first row, so that a range that cannot start fails while the query can
still start its last stage again. Under a memory limit it reads those
batches two ranges at a time, in order (with none, it starts every range at
once, and `SQL_SCALES_MAX_FETCHES` bounds how many read at a time), and the
window stage returns its rows in batches of the
session's batch size however many rows tie. Only as many ranges receive rows
as the owner can start in half the query's memory limit, at least one, and
the others stay empty too: the owner holds each first batch twice (as read,
and until it returns it), and reading a batch reserves up to about eleven
times its size, plus the codec's workspace (64 KiB, or 16 MiB with `zstd`
compression). A batch's size is estimated from the window stage's columns:
the sampled rows' size, each window column's by its type (a `min` or `max`
of strings or bytes as long as the longest value of its argument sampled),
and each column's fixed cost in a batch. Even one range can be too much: the
owner reads the window stage's batches, which carry the window's columns,
where the planned window reads the sorted stage's; but it reads one at a
time, where the planned window merges every partition of the sorted stage at
once and pays each first read's fixed cost (the codec's workspace) for each.
So before the query runs, under a memory limit, the owner estimates both
with every column as narrow as its type allows (a boolean or a validity
bitmap as a bit a row, validity only for columns that may be NULL, strings
and bytes as their offsets): starting one range whose first batch is full,
and starting to merge a full first batch of every partition of the sorted
stage. When one range does not fit in half the limit and the planned window
needs less, the window runs as planned; otherwise it runs over ranges, and
the decision gives one range every row when that is all the owner can start.
That check cannot see how wide strings and bytes are, so wide ones can still
leave one range more than the owner can start; the decision counts routed
strings and bytes at their average width sampled (a range of wider rows
takes more than its charge) and dictionaries not at all. When none of the
sample can be read, or it cannot be charged to the query's memory, every row
goes to the first range: the result is the same, computed by one task, the
decision is reported as failed and the server logs a warning. Adaptive
coalescing can run the window stage as fewer tasks, each over consecutive
ranges. Neither new stage is reproducible, so neither is reused or cached.

Range windows help when the sort key has many distinct values. All the rows
of a key share a range, so a key with few distinct values, or a value
repeated in many rows, leaves few ranges with rows, and their few tasks
sort what the sorted stage's tasks sorted before; after a failed decision,
one task sorts every row. The routing and window stages also write the
window's rows twice more than the planned query, all charged to
`SQL_SCALES_QUERY_OUTPUT_LIMIT_BYTES`, and each window task writes all the
rows of its range (all of a repeated key's) against
`SQL_SCALES_TASK_OUTPUT_LIMIT_BYTES`. The window stage runs a task per
configured range even when fewer ranges receive rows, unless adaptive
coalescing merges them, and the owner opens every range: keep the setting
modest, such as one to a few ranges per pool member.

A window qualifies when its functions are `row_number`, `rank`,
`dense_rank`, and `count`, `sum` of integers or decimals, `min` and `max`
over a frame from `UNBOUNDED PRECEDING` to `CURRENT ROW` (in `ROWS`, `RANGE`
or `GROUPS`) without `DISTINCT`, `IGNORE NULLS` or `FILTER`; it has no
`PARTITION BY` and sort keys the Arrow row format can compare (not
dictionaries); its input is exactly the merge of a sorted stage of two or
more tasks; and nothing between it and the query's result stops reading
early (`LIMIT`, top-k sorts). Other windows run as planned. `EXPLAIN` shows
the new stages with `RangeRouteExec`, `CompactBatchesExec` and
`RangeConcatExec` (split points are chosen when the query runs), and
`stats.range_stages` and the `ScalesExec` line of `EXPLAIN ANALYZE` (`range
stage <stage>=[ranges=<n>, split_points=<n>, sampled_rows=<n>[, failed]]`)
report each decision. A window kept as planned for the owner's memory has no
such stage: `stats.kept_range_windows` lists it, with both estimates, and
the `ScalesExec` line of `EXPLAIN` shows it as `kept window over stage
<stage>=[one_range_exceeds_memory, ranges=<n>, one_range_bytes=<n>,
planned_head_bytes=<n>, memory_share_bytes=<n>]`. Streaming queries compute
such windows on one task, as planned.

#### Intermediate outputs

Recovery consumes stage listings incrementally and retains presence and size
information only for physical objects named by the selected committed
manifest. Shared data/index files are tracked once, and abandoned attempts do
not grow that inventory. Listing errors still fail explicitly, including an
error after all expected files were seen. This bounds additional recovery
tracking by committed metadata; manifests and provider listing buffers retain
their own allocation behavior.

When the query ends, however it ends, its intermediate outputs are removed
(and once more a few seconds later, for attempts that were still running).
For outputs left after owner loss or late writes, each query directory carries
the owner's `SQL_SCALES_RETENTION_SECONDS`. A member waits at least the larger
of that duration and its own retention, measured with a monotonic clock from
when it first receives an object listing entry for that directory. Different
node settings and object-store clock skew cannot shorten this wait. Retention
must exceed the owner's whole query deadline, including queueing, retries and
result delivery; low-level `ScalesExec` callers must enforce the same lifetime
bound and never reuse query IDs. Locally live queries are always kept. A matching
node name with a different process UUID does not prove that the older owner died.
Restarting a cleaner discards its observations and starts a full new wait.

The cleaner tracks at most 1,024 query directories, reads at most 1,024 object
entries and removes at most 32 query prefixes per tick, with a 30-second async
sweep timeout. A listing stream resumes across ticks, including on unordered
stores. Once tracking is full, other prefixes wait for space; cleanup is eventual
after writes quiesce, rather than a bucket-wide capacity bound. Failed or cancelled
removals retain their observations for retry. Late writes recreating a cleaned
prefix carry the same lifetime declaration and can be discovered again. Empty
multipart uploads still need the bucket lifecycle policy described above.

On remote stores, normal query and attempt cleanup and the expiry cleaner all
consume listings incrementally. They keep at most the store's configured I/O
parallelism in pending deletes and discard completed object keys immediately.
An object that another cleanup already removed does not stop the remaining
deletes. Listing failures, including `NotFound`, and other provider errors are
reported so incomplete sweeps can be retried. Cancelling a cleanup drops its
pending requests. Local stores and the `file-object-store` facade also remove
empty directories; an already absent local directory counts as removed. Provider listing pages and internal buffers retain their
own allocation behavior; this is a bound on query-layer cleanup requests and
retained keys, not a complete provider or process memory bound.

**Request geometry.** Each task attempt writes one data object and one index
object. Below the upload part size (at least 5 MiB) each is one conditional
PUT; above it, one multipart upload of `ceil(bytes / part size)` parts. A task
encodes its output as frames of about one input batch each, and holds up to
`SQL_SCALES_GROUP_BYTES` of them to write each output partition's frames
together, in runs of at most one read chunk (8 MiB by default): a partition's
run is written when the next frame would overfill it, and when the held
frames reach the budget the partition holding the most is written. A frame of
at least a read chunk, or larger than the budget, is written alone, after the
frames of its partition the task holds. When the query's memory pool refuses
to admit a frame, the task writes it the same way, so grouping never fails a
task for lack of memory: a tight pool only shortens the runs. Holding frames
does not change what the task publishes: the index lists every frame, in the
data object's order, and each partition's frames keep their order.

A reader of one output partition of a producer task makes, before its first
row:

- two passes over the producer's whole index. The first fetches the index in
  ranged GETs of at most the read chunk (8 MiB by default) and checks it; the
  second finds the partition's frames as it delivers them, over the same
  bytes when the index came in one GET, else by fetching it again. An index
  holds 16 bytes plus 80 per frame of every partition of the producer task,
  so one GET holds the index of up to about 100,000 frames;
- one ranged GET per run of its own frames, for exactly their bytes: frames
  next to each other in the data object are fetched together while they fit
  in one read chunk, and a frame larger than a read chunk is fetched in one
  GET per read chunk. A reader holds a run until it delivers the run's last
  frame; when its query's memory pool cannot admit a run, it fetches the
  run's frames one by one. A partition without frames reads no data.

The first request a reader makes of each object checks the object's size
against the committed size and pins the version it returned. Every later
request is conditional on that version, so a reader never combines two
versions of an object, and needs no HEAD request.

A consumer partition reads every producer task, so a shuffle stage of `P`
producer tasks read by `N` consumer partitions opens `P·N` readers, with
`P·N` index GETs when every index fits in one GET (at least `2·P·N`
otherwise), empty partitions included. It fetches `N` times the index bytes
(`2·N` times a larger index) and the data bytes once: its read amplification,
fetched bytes over delivered bytes, is `1 + N·(index bytes) / (data bytes)`.
With grouping, its data GETs number about the data bytes over the read chunk
plus one per run cut short by the budget or the end of the task, rather than
one per frame.
A read that starts over after a
failure opens a new reader and delivers its frames again from the first. The
owner's head stage reads like a consumer. The owner also commits each
manifest (a staging PUT and a rename on local storage, one conditional PUT on
object stores), lists stage prefixes when it repairs lost outputs, and reads
indexes to sample split points. Removing a query's outputs is one directory
removal per pass on local storage, and a listing plus one DELETE per object on
object stores.

Each node counts these requests in its [metrics](#metrics), by the scope that
made them: `task` (a task attempt, on the node that ran it), `head` and
`coordinator` (on the query's owner), `cleanup` and `retention`. A scope's
counts appear when it ends. The counts include requests that failed and the
requests of attempts that lost a race or were cancelled; they exclude retries
inside the object store client and the pages of one listing (the
`lance-io-metrics` feature counts those per store).

**Upgrading the query pool:** worker protocol revision 12 carries the owner
retention in materialization plans. Output directories use
`=v1=<seconds>=<nanoseconds>=<query-id>`; public IDs, Arrow/index objects, manifests
and Lance dataset formats are unchanged. New automatic cleaners preserve legacy
or unrecognized directories. An older cleaner can still delete new directories
according to its shorter local retention, even when task protocol checks reject
it. Drain and stop every old query-pool process before reusing its private
intermediate prefix, or configure a new private prefix for the upgraded pool.
Retire legacy data only after every old query and writer has ended. The explicit
low-level `ScalesStorage::sweep` API retains its caller-controlled timestamp
contract; it is not the service's automatic cleaner.

Stages run to completion before the next starts, so a staged query is slower
than a streaming one, in exchange for
surviving the loss of a member, a failed task or lost intermediate outputs.
`auto` selects `scales` only with `SQL_AUTO_SCALES` on.

**EXPLAIN.** `EXPLAIN` reads no data and runs on the node that receives it,
but it is routed as the statement it explains would be (with the request's
`execution` mode), and its `execution` and `estimate` are that statement's.
Its output ends with a `routing` row (mode, reason, the estimate with its
range, breakdown, state and basis, the candidates, for each distributed
candidate the state its owner, its busiest other member and one task of each
stage would hold, warnings and, for distributed modes, the stages and their
tasks) and, when the statement would be
distributed, a `distributed_plan` row showing each stage, its tasks and the
fragments each task scans (for `scales`, under a `ScalesExec` line with the
intermediate storage). `EXPLAIN ANALYZE` runs the statement in the chosen
mode; when it streams, its plan includes the metrics of every stage, when it
is staged, its `ScalesExec` line reports the attempts, retries,
recomputations, every stage's tasks (and planned tasks when adaptive
execution changed them), rows and bytes written and every adaptive decision, followed by the owner's stage reading
the committed outputs with its metrics; its output ends with the `routing`
row.

**Failures.** A streaming query whose member fails or becomes unreachable
fails with an explicit error; it is not retried or re-run elsewhere (a staged
query retries the failed task as described above). Status,
results and cancel requests sent to a member that does not own the query are
forwarded once to the owner, which answers (the response carries
`x-lance-query-owner`); when the owner cannot be reached they fail with
`owner_unreachable`, and when it restarted, with `owner_lost`.

### Racing

An uncertain estimate can put a query in the slower mode. With `SQL_RACE`
on, an `auto` query that could run in both `single` and `streaming` (and,
with `uncertain`, whose plausible range spans `SQL_SINGLE_MAX_ESTIMATED_SECONDS`)
starts in the mode `auto` chose, the primary. If the primary has not
finished after `SQL_RACE_DELAY_MS`, the other mode, the alternative, starts
too, but only if the node can plan and admit it at once. The alternative is
planned while the primary runs: the primary never waits for it, and an
alternative that cannot be planned never fails the query, though planning it
shares the query runtime (`SQL_THREADS`) with the primary's work. It takes a
planning slot only if one is free, and its plan must be ready within the
delay or a second, whichever is longer. It never waits for a running slot
or memory, never runs ahead of a query waiting in its admission class, and
waits for its workers' reservations no longer than the delay or a second.
Otherwise the primary runs alone. Requested modes, `EXPLAIN`,
`EXPLAIN ANALYZE`, metadata statements and `scales` never race. Nor does a
query whose streaming plan is not distributed (no stage of it runs as
tasks): it would run on the owner alone in both modes. A query in
`streaming` first is known not to be distributed when it is submitted, and
does not race; a query in `single` first learns it only once its
alternative is planned, which then does not start, so it reports a race its
primary won alone, without `alternative_started_ms`. Nor does a query whose
two modes' estimates of the state that cannot spill (per member) need more
together than its own memory limit (`SQL_QUERY_MEMORY_LIMIT_BYTES`), which
both attempts share. Whether a query races does not depend on the size of
its result; the race buffer bounds what an attempt holds.

Both attempts read the same table versions with the same parameters,
session settings (the query's clock included) and deadline, and share the
query's memory limit, but each runs a plan of its own: the alternative's
is planned again from the query, since operators keep the state of an
execution. An alternative that cannot be planned (no planning slot is free,
or planning fails or takes too long), whose streaming plan is not
distributed, or whose result schema is not the query's does not start.
Neither attempt publishes a row while the other may still win: each holds
its batches in a buffer charged to the query's memory, up to
`SQL_RACE_BUFFER_BYTES`. The first attempt to finish wins; its rows are
published, and the other attempt is cancelled and dropped at that moment,
which stops its scans, tasks and exchanges (or its planning) and returns
its memory, worker reservations and slot. An attempt whose buffer reaches
`SQL_RACE_BUFFER_BYTES`, or whose rows the memory pool refuses (the query's
limit or the node's), wins at that moment and publishes the rest of its rows
as they come, so a large result never waits for the race, and a reader never
sees rows from two attempts. Until the race is decided, an attempt that
fails leaves the other to run alone, which then wins; once it is decided,
the winner's failure fails the query. A primary that fails before the
alternative starts fails the query, as without racing. Cancellation and the
deadline stop both attempts. Racing delays the first rows of a query until
the race is decided.

The query's status reports the race in `race`, and so does the final record
of its [NDJSON results](#results). Every query submitted to race reports
one, whether or not its alternative starts: count the queries whose
alternative started by `alternative_started_ms`, not by `race`.

| Field | Meaning |
| --- | --- |
| `primary`, `alternative` | The modes, in the order they start. The query's `execution` (mode, distribution, admission) describes the primary, whichever attempt wins. |
| `delay_ms` | The delay before the alternative starts. |
| `state` | `waiting` (the primary runs alone while the alternative is planned, or until the delay passes), `racing`, `decided` (one attempt's rows are published), or `ended` (the query ended before an attempt won). |
| `alternative_started_ms` | When the alternative started, after the primary. Absent until it starts, and for good when it does not. |
| `winner` | The attempt whose rows the query returns. `stats`, the history's final profile and the query metrics describe that attempt, except two statistics of the whole query: `stats.peak_memory_bytes`, the most both attempts and their race buffers held at once, and `stats.planning_ms`, the planning before the primary started, which does not include the alternative's. |
| `events` | What happened, in order: the alternative starting, with how long planning it took (`streaming started; it was planned in 35 ms`), or why it did not (it could not be planned or admitted at once, or its streaming plan is not distributed), an attempt that failed, and how the race was decided (an attempt finished first, filled the race buffer first, or was refused memory for its buffered rows, with the error that names the limit). |

The routing reason says when a query may race, and why an eligible query
does not. Racing is off by default: it spends a second attempt's CPU,
memory and workers for a shorter tail. Its other costs and limits:

- A racing query plans its alternative while its primary runs, on the same
  query runtime, whether or not the alternative starts later. The planning
  stops once the plan is ready or its time is up, or when the race ends,
  however it ends: the primary finishing, filling its buffer, refused memory
  or failing, cancellation or the deadline. So the query is planned twice (a
  scan's sampled filter selectivity included), the second time next to its
  primary's work, and a query in `single` first holds its rows until its
  streaming plan turns out to be distributed or not.
- Both attempts share the query's memory limit: together they can pass it
  where either alone would not, and the attempt that then fails leaves the
  query to the other. Only the queries whose estimates already say so are
  kept from racing; estimates can fall short. The check uses the end of the
  estimated range that routing uses (`SQL_ROUTING_UNCERTAINTY`, the expected
  estimate by default): a query whose high estimates together pass the limit
  still races, and one whose primary alone is estimated to pass it does not,
  though its alternative alone might have fit.
- While both attempts run, the query holds two admission slots: the node's
  running queries and its admission gauges count it twice. The alternative
  takes its slot and its memory budget when the delay passes, even if its
  plan is not ready yet: with `SQL_RACE_DELAY_MS` under 1000 it can hold
  them, with nothing running in them, until its plan is ready, at most a
  second after the primary started.
- Both attempts are polled by the query's one task, so the work an attempt
  does there (the operators of a `single` plan that do not run on tasks of
  their own, the coordinating stage of a `streaming` plan) delays the
  other's. The primary's batches are taken before the alternative is
  admitted, so a primary batch that is ready when the delay passes is held,
  and can decide the race, first.
- An alternative still waiting for a worker's answer to its reservation
  when the race is decided abandons the call; slots that worker grants
  anyway stay reserved until their lease expires (15 seconds).
- The query's `execution` and its history's mode and initial plan describe
  the primary even when the alternative won; `stats` (but for
  `peak_memory_bytes` and `planning_ms`), the history's final profile and
  the query metrics describe the winner, which `race.winner` names.

## Tables

Each store registry is a SQL schema, and each registered store is a table:

```text
lance.<kind>.<store name>      kind: rollout | generic | datagen
```

Unqualified names use the default schema, so `SELECT * FROM events` reads
`lance.generic.events`. Identifiers follow DataFusion rules: unquoted names are
lower-cased, so quote names with upper-case letters or punctuation, as in
`lance.rollout."Exp-1"`.

The registries stay authoritative: every query resolves its tables through
them, and column types, fragments and versions come from each store's Lance
dataset. A query reads exactly one committed dataset version per table,
chosen when it is planned (or pinned by the request), even when it references
a table several times. Rows that are still in a store's write-ahead log
(appended but not yet merged into its dataset) are not visible to SQL.

## Statements

One read-only statement per request:

- `SELECT`, `WITH`, `VALUES` and set operations, with joins, aggregates,
  windows, subqueries, `ORDER BY`, `LIMIT` and `OFFSET`;
- `SHOW TABLES`, `SHOW COLUMNS FROM t`, `DESCRIBE t` and
  `information_schema` views;
- `EXPLAIN` and `EXPLAIN ANALYZE`.

Writes, DDL, transactions and session statements are rejected with
`statement_not_allowed`. Clauses that DataFusion would parse but ignore, such
as `TABLESAMPLE`, `FOR UPDATE` or `GROUP BY ... WITH ROLLUP`, are rejected with
`unsupported_sql` rather than silently changing the result.

Functions are DataFusion's, except that `array_agg` and `string_agg` with
`ORDER BY` always sort their own rows. DataFusion runs one of two aggregates
whose orders are the reverse of each other in reverse, to share one sort, and
its version 54 returns such an `array_agg` or `string_agg` out of order.

## API

| Endpoint | Behavior |
| --- | --- |
| `POST /api/v1/sql` | Parse, bind, plan and submit. Returns `202 Accepted` with the query's id, schema, bound versions, execution mode and URLs. Planning errors are returned directly and create no query. |
| `GET /api/v1/queries/{id}` | Status, error and statistics. |
| `GET /api/v1/queries/{id}/results` | The results, once: JSON by default, NDJSON with `?format=ndjson`. A [replayable result](#replayable-results) is read as often as asked, from any row. |
| `DELETE /api/v1/queries/{id}` | Cancel: stop execution and discard undelivered results. Deletes a committed replayable result. |
| `GET /api/v1/sql/ready` | Readiness: `200` while the node takes queries, `503` when registration is unavailable, once it drains or after it stops (see [Draining](#draining)). |
| `GET /api/v1/sql/pool` | This node's state and the state of every query pool member (see [Query pools](#query-pools)). |
| `GET /api/v1/sql/cache` | This node's stage cache: bounds, entries, bytes and counters (see [Stage cache](#stage-cache)); `400` with `unsupported_mode` when the node has none. |
| `DELETE /api/v1/sql/cache` | Stop every entry of this node's stage cache from being read; each goes once no query reads it. Returns `{"cleared": <entries>}`. |

### Submitting

```bash
curl -s http://localhost:3000/api/v1/sql -H 'content-type: application/json' -d '{
  "sql": "SELECT category, COUNT(*) AS n FROM lance.generic.events WHERE value >= $1 GROUP BY category",
  "parameters": [{"type": "Float64", "value": 10.0}],
  "format": "json",
  "execution": "auto",
  "timeout_ms": 30000
}'
```

| Field | Meaning |
| --- | --- |
| `sql` | The statement. |
| `parameters` | Typed values for `$1, $2, ...` (an array) or `$name` (an object), each `{"type": ..., "value": ...}`. Types are SQL names (`BIGINT`, `DOUBLE`, `VARCHAR`, `DATE`, `TIMESTAMP`, `DECIMAL(p, s)`, `BOOLEAN`, `BYTEA`) or the Arrow type names results report. Values convert exactly or fail: 64-bit integers may be strings, decimals and temporal values are strings, binary values are base64, `null` is a typed NULL. |
| `format` | `json` (default) or `ndjson`: the results format when the results request does not choose. |
| `replayable` | `true` keeps the complete result on the node's disk, readable again from any row until it expires (see [Replayable results](#replayable-results)). Needs `SQL_RESULT_SPOOL_DIR`; default `false`. |
| `execution` | `auto` (default), `single`, `streaming` or `scales`. `single` runs on the receiving node; `streaming` runs across the ready members of the node's [query pool](#query-pools); `scales` runs across them in stages committed to intermediate storage, retrying failed tasks ([staged execution](#query-pools)); `auto` chooses one of them ([routing](#query-pools)). A mode the node cannot run (`streaming` without a pool, `scales` without intermediate storage, either for metadata statements or for a query whose window aggregate with `FILTER` would run in a distributed task, see [Routing](#routing)) fails with `unsupported_mode`; it is never replaced by another mode. |
| `timeout_ms` | End-to-end deadline from submission, across planning, queueing, execution and result delivery. |
| `default_catalog`, `default_schema` | Override the defaults for unqualified names. |
| `exchange_compression` | `lz4`, `zstd` or `none`: how this query's streaming exchanges compress their messages, instead of the owner's `SQL_EXCHANGE_COMPRESSION`. A diagnostic override for comparing codecs on the same processes; it has no effect on `single` or `scales` execution. |
| `history_samples` | `true` samples the operators the owner runs, and those of its staged task attempts and streaming tasks where they run, into the query's history record while it executes (see [Operator samples](#operator-samples)). Needs `SQL_HISTORY_SAMPLE_INTERVAL_MS`; default `false`. |
| `versions` | Pin dataset versions: `[{"schema": "generic", "table": "events", "version": 12}]` (`schema` and `catalog` default to the request's defaults). A pin that matches no table the query reads is an error. |

The response describes the query:

```json
{
  "query_id": "node-a.e3a45f833702.6c3ceb7ada0d4a76b94ca62c74d3d618",
  "state": "queued",
  "results": "pending",
  "statement": "query",
  "execution": {"requested": "auto", "mode": "single",
                "reason": "auto: no query pool is configured, so the query runs locally",
                "estimate": {"single_node_seconds": 0.0012, "low_seconds": 0.0009,
                             "high_seconds": 0.0019,
                             "breakdown": {"scan": 5.5e-6, "compute": 0.0011, "serial": 0.0001,
                                           "spill": 0.0, "exchange": 0.0, "stages": 0.0,
                                           "output": 2.1e-6},
                             "memory": {"required_bytes": 0.0, "peak_bytes": 3584.0,
                                        "spill_bytes": 0.0},
                             "output_rows": 40.0, "exchange_bytes": 9000.0, "exchanges": 1,
                             "scan_bytes": 5938, "scan_rows": 500, "heavy_operators": 2,
                             "basis": "..."},
                "candidates": [{"mode": "single", "workers": 1, "seconds": 0.0012,
                                "low_seconds": 0.0009, "high_seconds": 0.0019,
                                "required_bytes": 0.0, "spill_bytes": 0.0}]},
  "schema": {"fields": [{"name": "category", "type": "Utf8", "nullable": true, "encoding": "string"},
                        {"name": "n", "type": "Int64", "nullable": false, "encoding": "int-string"}]},
  "bindings": [{"catalog": "lance", "schema": "generic", "table": "events", "version": 3, "pinned": false}],
  "estimate": {"scans": 1, "fragments": 1, "rows": 500, "bytes": 5938},
  "status_url": "/api/v1/queries/node-a.e3a45f833702.6c3ceb7ada0d4a76b94ca62c74d3d618",
  "results_url": "/api/v1/queries/node-a.e3a45f833702.6c3ceb7ada0d4a76b94ca62c74d3d618/results"
}
```

A query distributed across a pool (streaming or staged) also reports its
plan's stages, for example `"distribution": {"distributed": true,
"ready_workers": 2, "stages": [{"stage": 1, "tasks": 2}, {"stage": 2,
"tasks": 2}], "exchange_compression": "lz4"}`. `exchange_compression`, the
codec its streaming exchanges use, is absent for staged execution and for a
plan that exchanges nothing; `EXPLAIN` shows it on its `distribution:` line
(for example `lz4 exchanges`). Each distributed candidate reports the stages
it predicted and what they hold (see [Routing](#routing)), with the budget
each member grants when one is bounded, for example `"memory": {"owner":
{"required_bytes": 67118080.0, "peak_bytes": 67125248.0, "spill_bytes": 0.0},
"member": {...}, "native_bytes": 0.0, "tasks_at_once": 0, "stages":
[{"stage": 1, "boundary": "shuffle", "tasks": 2, "task_required_bytes":
4096.0, "task_peak_bytes": 11264.0}, ...]}, "budget_bytes": 234881024.0`
(`tasks_at_once` is the tasks a member runs at once in staged execution, `0`
in streaming, whose stages all run at once). A staged candidate's stages also
report what their tasks write, for example `"output": {"partitions": 4,
"rows": 1500.0, "bytes": 37224.0, "task_bytes": 18612.0}`, and its memory
what the query writes in all, `"committed": {"bytes": 79352.0, "task_bytes":
18612.0, "task_stage": 1, "partitions": 4, "partitions_stage": 1}`, beside
the limits it was compared with, `"output_limits": {"task_bytes":
68719476736, "query_bytes": 68719476736, "task_attempts": 3}`. A streaming
query on three or more ready members also reports how its topology was chosen (see
[Routing](#routing)), for example `"topology": {"members": 4, "task_slots":
6, "free_slots": 6, "initial": {"tasks_per_stage": 4, "task_slots": 8,
"seconds": 2.41, ..., "fits_free_slots": false, "infeasible": "needs 8 task
slots, more than the 6 of the ready members", "stages": [{"stage": 1,
"tasks": 4, "boundary": "shuffle"}, {"stage": 2, "tasks": 4, "boundary":
"shuffle"}]}, "chosen": {"tasks_per_stage": 3, "task_slots": 6, ...},
"alternatives": [...], "reason": "up to 3 tasks per stage instead of 4: ...",
"pricing_micros": 412, "revalidated": true}`; its `distribution` then reports
the cap it was planned with (`"max_tasks_per_stage": 3`), and each of its
stages how its output reaches the stage that reads it (`"boundary"`:
`shuffle`, `broadcast` or `coalesce`). A streaming query with hash joins on
two or more ready members also reports how they build (see
[Routing](#routing)), for example `"build": {"tasks_per_stage": 2,
"budget_bytes": 939524096.0, "initial": {"collect_max_bytes": 1048576,
"joins": [{"build_bytes": 52428800.0, "build": "partitioned"}],
"tasks_per_stage": 2, "seconds": 6.2, ...}, "chosen": {"collect_max_bytes":
104857600, "joins": [{"build_bytes": 52428800.0, "build": "broadcast"}],
"planning_micros": 2140, ...}, "reason": "collecting build sides below 100.0
MiB (joins: 1 broadcast) instead of collecting build sides below 1.0 MiB
(joins: 1 partitioned): ...", "planning_micros": 2140, "pricing_micros": 388,
"revalidated": true}`. When the ready members share CPUs, the decision
reports how (see [Routing](#routing)), for example `"cpus": {"members": 4,
"reported": 4, "hosts": 1, "pools": 1, "member_cpus": 15.0, "nodes": [1.0,
1.0, 1.0, 1.0]}`, where `nodes[t - 1]` is the members' worth of CPUs a stage
of `t` tasks runs on.

`state` is `queued`, `running`, `succeeded`, `failed`, `cancelled` or
`expired`; `results` is `pending`, `reading`, `streaming`, `delivered`,
`spooled` (a committed replayable result) or `discarded`. A replayable query
also reports `replay` (see [Replayable results](#replayable-results)), and a
racing query `race` (see [Racing](#racing)). `stats` reports planning,
queueing, time to first batch and execution time in milliseconds, the rows
produced and delivered, and where the query ran:

| Field | Meaning |
| --- | --- |
| `execution_tasks` | Distributed tasks the query ran, on any pool member (for a staged query, every attempt). `0` for a query that ran on its owner alone. |
| `remote_execution_tasks` | Those tasks that ran on members other than the owner. |
| `task_retries` | Staged task attempts that failed and ran again; `0` for other modes. |
| `placement_waits` | Staged task placements that found no pool member ready, as briefly after the membership changed, and waited for one; `0` for other modes. |
| `recomputed_tasks` | Staged tasks that ran again because committed intermediate outputs were lost: the tasks that wrote them, and consumer tasks whose inputs changed; `0` for other modes. |
| `shuffle_bytes` | Bytes the query's stages read from each other over the network (a task's output read in process by the owner is not counted), or for a staged query, wrote to the intermediate storage. `0` for a query that ran on its owner alone; absent while a streaming query runs, and when some task's metrics never arrived. |
| `exchange` | For a streaming query, what its exchanges cost: `compression`, `messages`, `wire_bytes`, `uncompressed_bytes`, `sent_bytes`, `encode_ms`, `send_wait_ms`, `decode_ms`, `receive_start_ms`, `receive_wait_ms` and `receive_paused_ms` (see [What exchanges cost](#query-pools)). All zeros for a query that ran on its owner alone. Absent for staged queries, while a streaming query runs, and when some task's metrics never arrived or did not include these measurements. |
| `charged_output_bytes` | For staged queries, cumulative data, index and manifest bytes charged before writes across all workers and attempts. Includes failed/cancelled writes and remains charged after cleanup. This is the write budget's usage, not currently retained storage. |
| `stages` | For a completed distributed query (for a staged query that did not complete, the stages it committed), per stage: `stage`, `tasks` (and `planned_tasks` when adaptive staged execution ran it as other tasks: fewer when it coalesced them, more when it split skewed ones), the rows its tasks produced (`output_rows`, and `min_task_rows`/`max_task_rows` over its tasks, which show skew), its `shuffle_bytes`, for a streaming query the cost of exchanging its output (`exchange`, the same numbers as the query's without `compression`), and the time its tasks took. `task_compute_ms` is DataFusion's operator time (`elapsed_compute`) of its tasks in whole milliseconds, with `min_task_compute_ms`/`max_task_compute_ms` for the tasks with the least and the most; operator times can overlap, so this is neither CPU nor wall time, and it is absent when no task reported it. For a staged query, `min_task_ms`/`max_task_ms` are the wall times of the shortest and the longest task, from the start of the attempt the stage committed to the owner receiving its output (absent for a stage read from the stage cache). For a streaming query, `workers` is how many workers the stage's tasks ran on and `max_worker_tasks` the most tasks of the stage one worker ran, and `builds` gives the hash join tables the stage's tasks built (absent for a stage without hash joins): `builds` tables (one per task for a collected build side, which every task builds whole; one per partition for a partitioned one), of them `collected`, their build-side `rows`, the `bytes` they held and the time building them took (`ms`), from DataFusion's `build_input_rows`, `build_mem_used` and `build_time`. `repeated` counts the collected tables another task of the stage had already built on the same worker (for each join and worker, the tasks there that built it, less one), and `repeated_bytes`/`repeated_ms` the bytes and build time of all those builds but the largest per join and worker: what building each table once per worker would have saved at least. With one task per member and stage (the default), nothing repeats; more tasks of a stage than ready members (`SQL_STAGE_MAX_TASKS`), or tasks placed on members without free slots, put several on one member. These three are absent for staged queries and when some task's worker is unknown. |
| `adaptive` | For a staged query with adaptive coalescing or empty-stage elimination enabled, per stage planned as several tasks and per stage run as no tasks: `stage`, `decision`, `planned_tasks`, `tasks` and, for stages that qualified, `input_bytes` and `max_task_input_bytes` (see [Adaptive coalescing](#adaptive-coalescing)). Absent otherwise. |
| `adaptive_joins` | For a staged query with adaptive join selection enabled, per partitioned hash join: `stage`, `join`, `join_type`, `decision` and, when known, `build_bytes` and `probe_bytes` (see [Adaptive join selection](#adaptive-join-selection)). Absent otherwise. |
| `reused_stages` | For a staged query with exchange reuse enabled, each planned stage that ran no tasks because it computes the same rows as another stage: `stage` and the stage it `reuses`. Absent when none. |
| `cached_stages` | For a staged query on a node with a stage cache, each stage the cache may keep: `stage`, how the cache served it (`outcome`: `hit`, `built`, `not_cached`, `adapted` or `uncached`) and whether the query `waited` for another query's build (see [Stage cache](#stage-cache)). Absent otherwise. |
| `range_stages` | For a staged query with range windows enabled, each stage that routes the rows of a window to ranges: `stage`, `ranges`, the `split_points` chosen, `sampled_rows` and whether choosing them `failed` (see [Range windows](#range-windows)). Absent otherwise. |
| `kept_range_windows` | For a staged query with range windows enabled, each window that could run over ranges but ran as planned, because under its memory limit the owner could not start one range in half the limit and the planned window needs less to start: the sorted `stage` it reads, the `ranges` it would have run over, and the estimates `one_range_bytes` and `planned_head_bytes`, with `memory_share_bytes`, half the limit (see [Range windows](#range-windows)). Absent when none. |

A streaming stage of one task runs on the owner. A larger stage places its
tasks round-robin over the ready members, starting one member further for each
stage. Each staged task is placed on the ready member, the owner included,
running the fewest of the query's tasks (round-robin among equals), and a
retried task avoids the members it failed on.

### Results

Results are delivered once, unless the query is
[replayable](#replayable-results). A second results request gets `409
results_consumed`; the query is never re-executed. Rows are arrays in schema
order.

**JSON** (default) returns the complete result in one document:

```json
{"query_id": "...", "state": "succeeded", "schema": {...}, "stats": {...},
 "row_count": 2, "rows": [["c0", "96"], ["c1", "96"]]}
```

A result over `SQL_JSON_MAX_ROWS` or `SQL_JSON_MAX_BYTES` fails with `422
result_too_large` instead of being truncated. Nothing is lost: the same
results can then be read as NDJSON.

The byte bound applies to the encoded `rows` array, including its brackets,
commas and escaped values; query metadata is separate. Encoding checks the
bound before growing the row buffer. Both JSON and NDJSON row buffers also
reserve capacity from the query and node memory pools before allocation.
An insufficient memory allowance returns `resources_exhausted`; a failed
bounded JSON read leaves the same results available for another read.

**NDJSON** (`?format=ndjson`, `application/x-ndjson`) streams one JSON object
per line:

```text
{"type":"schema","query_id":"...","schema":{"fields":[...]}}
{"type":"rows","rows":[["e0000","9007199254740993",true], ...]}
{"type":"complete","query_id":"...","row_count":500,"stats":{...}}
```

The last line is `complete` on success or
`{"type":"error","error":{"code":...,"message":...},"row_count":...}` on
failure. Only a `complete` record means the result is complete: an HTTP 200
response that ends without one (for example because the connection broke) is
not a successful result. Rows arrive in the order of the query's final plan, so
`ORDER BY` order is preserved.

The final record of a query submitted to race also carries `race`, the
object its status reports (see [Racing](#racing)), whether or not its
alternative started, so a reader knows which attempt's rows it read without
asking for the status:

```text
{"type":"complete","query_id":"...","row_count":500,"stats":{...},"race":{"primary":"streaming","alternative":"single","delay_ms":1000,"state":"decided","alternative_started_ms":1000,"winner":"single","events":["single started; it was planned in 35 ms","single finished first"]}}
```

An `error` record carries the race as it was when the record was written,
which may not show yet that the query's end stopped the attempts. The final
records of other queries have no `race`.

NDJSON encodes records incrementally, with a soft byte target as well as a
row target. A single row may exceed that target if it fits the memory budget.
The server retains the memory charge until the last body-buffer reference is
released. If a slow reader still owns earlier buffers, encoding waits for
their release, honoring cancellation and the original deadline. A row that
cannot fit reports an error terminal. These reservations cover encoded row
buffers; schema/status envelopes, encoder metadata, HTTP transport allocations
and total process RSS need separate accounting.

### Replayable results

A query submitted with `"replayable": true` writes its result to this node's
result spool (`SQL_RESULT_SPOOL_DIR`) instead of holding it for one reader.
Any number of requests can then read it, from any row, until it expires,
which suits clients that page through a large result, resume a read that
broke, or read the same result twice:

| Request | Returns |
| --- | --- |
| `GET .../results?offset=N` | The JSON document of rows `N` onwards (all of them when `offset` is absent), within the JSON bounds, with `"offset": N`. |
| `GET .../results?offset=N&limit=L` | One page of at most `L` rows (`1 ≤ L ≤ SQL_JSON_MAX_ROWS`), with `"offset"` and, while rows remain, `"next_offset"`, where the next page starts. |
| `GET .../results?format=ndjson&offset=N` | An NDJSON stream from row `N`; its `schema` record has `"offset": N`, and `row_count` in the final record counts the rows of this read. |
| `DELETE /api/v1/queries/{id}` | Before the query ends, cancels it; once its result is committed, deletes the result. The query keeps its success. |

Readers do not wait for the query to finish: a read started while the query
runs follows the result as it is written, and ends with the query's outcome.
A result is complete only when its read ends with `complete` (NDJSON) or a
JSON document without `next_offset`. An offset past the end of a committed
result is `400 invalid_request`; an offset at its end reads no rows. `offset`
and `limit` on a query that is not replayable are `400 invalid_request`, as
is `limit` with NDJSON. Rows come in the order of the query's final plan, so a
query that needs a stable order across reads and pages must say `ORDER BY`.

The query's status reports the spool as `replay`:

```json
"results": "spooled",
"replay": {"state": "committed", "rows": 1000000, "bytes": 48318102,
           "expires_at": "2026-12-09T09:00:00.000Z"}
```

`state` is `writing` (the query runs; reads follow it), `committed` (complete
and readable until `expires_at`), `failed` (the query did not succeed; neither
does any read, and `error` says why), or `discarded` (it expired, was deleted,
or its node is stopping, with the reason in `error`). A result is committed
only after its data and a manifest that describes it are synced to disk and
the query's success is recorded, so a result that reads as committed is
complete.

Bounds: each batch is charged to `SQL_RESULT_SPOOL_BYTES` and the query's
`SQL_RESULT_SPOOL_QUERY_BYTES` before it is written, and a batch that does not
fit fails the query with `resources_exhausted`; nothing is truncated. A node
keeps at most `SQL_RESULT_SPOOL_MAX_RESULTS` results, written or committed;
past that, replayable submissions get `503 overloaded`. A committed result
holds no open-query slot (`SQL_MAX_OPEN_QUERIES`) and is not subject to
`SQL_RESULT_IDLE_TIMEOUT_MS`. It stays readable for
`SQL_RESULT_SPOOL_TTL_SECONDS` from when its status first reads `committed`;
a read under way when it expires or is deleted ends with `410 query_expired`
(in NDJSON, an `error` record, also when the read was waiting on a slow
client), and its files go once the last read stopped. Later requests get
`410 query_expired`, or `503 shutting_down` once the node stopped. `GET
/api/v1/sql/pool` reports the node's spool as `result_spool`: its bounds, the
results it holds and their bytes.

The spool is local to the node that owns the query, like the query itself:
pool members forward result requests to the owner, and when the owner process
restarts its replayable results go with it (`owner_lost`; a new process
removes what earlier processes of its node left in the directory). See the
[design](../design/sql-result-spool.md) for the files, the commit and the
lifetime rules.

### Value encodings

Values are encoded so that clients recover them exactly, including clients
whose numbers are doubles. Each schema field reports its `encoding`:

| `encoding` | Arrow types | JSON value |
| --- | --- | --- |
| `null` | `Null` | `null` |
| `boolean` | `Boolean` | `true` / `false` |
| `number` | 8–32-bit integers, floats | number; `"NaN"`, `"Infinity"`, `"-Infinity"` as strings |
| `int-string` | `Int64`, `UInt64`, `Duration` | decimal integer string (durations count the type's unit) |
| `decimal-string` | decimals | exact decimal string, e.g. `"12.30"` |
| `string` | strings | string |
| `base64` | binary | standard base64 |
| `date` | `Date32`, `Date64` | `"2024-02-29"` |
| `time` | `Time32`, `Time64` | `"12:34:56.789"` |
| `timestamp` | `Timestamp` | RFC 3339; with the zone's offset (`Z` for UTC) when the type has a time zone, without an offset when it has none |
| `interval` | intervals | `{"months":..,"days":..,"nanoseconds":".."}` (the type's components) |
| `array` | lists | array |
| `object` | structs | object |
| `map` | maps | array of `[key, value]` pairs |
| `display` | other types | Arrow's display text |

SQL `NULL` is always `null`. Nested fields list their element or member fields
under `children`.

### Errors

Errors are `{"error": {"code": "...", "message": "..."}}`:

| Code | HTTP | Meaning |
| --- | --- | --- |
| `invalid_request` | 400 | Malformed body, parameters, options or version pins. |
| `invalid_sql` | 400 | Syntax error, unknown table/column/function, type error. |
| `unsupported_sql` | 400 | Valid SQL this engine does not support. |
| `statement_not_allowed` | 400 | Not exactly one read-only statement. |
| `too_many_tables` | 400 | The query binds more than `SQL_MAX_TABLES_PER_QUERY` tables. |
| `unsupported_mode` | 400 | The requested execution mode is not available. |
| `query_not_found` | 404 | Unknown query id, or its record has expired. |
| `results_consumed`, `results_busy` | 409 | The results were already read, or another request is reading them. |
| `cancelled` | 409 | The query was cancelled. |
| `source_unavailable` | 409 | A bound dataset version or file cannot be read. The query never falls back to another version. |
| `query_expired` | 410 | The results were not fetched in time, or a replayable result expired or was deleted. |
| `owner_lost` | 410 | The process that owned the query restarted; its state is gone. |
| `result_too_large` | 422 | The result exceeds the JSON bounds; read it as NDJSON. |
| `owner_unreachable` | 502 | The query's owner node cannot be reached. |
| `catalog_unavailable` | 503 | A store registry cannot be read. |
| `pool_unavailable` | 503 | Opt-in worker registration is unavailable or expired; existing accepted tasks/results may finish. |
| `resources_exhausted` | 503 | The query exceeded the memory or spill budget, or a pool member had no task slot left, or no pool member was ready. |
| `overloaded`, `shutting_down` | 503 | Admission limits reached, or the node is stopping; retry later (`Retry-After`). |
| `intermediate_missing`, `intermediate_unavailable` | 503 | Staged (`scales`) execution lost an intermediate output it could not produce again, or its intermediate storage failed after the task retries ran out. |
| `history_unavailable` | 503 | Configured diagnostic history could not be recorded/read, or its I/O acknowledgement exceeded five seconds. |
| `deadline_exceeded` | 504 | The query's deadline passed. |
| `execution_failed`, `internal` | 500 | Execution failed. |

## Query lifecycle

A query id names the node and process that own the query
(`<node>.<instance>.<token>`). Status, results and cancellation must reach
that process; pool members forward them to it. A request for a query owned by
a process that has since restarted fails with `owner_lost` rather than
re-running anything. No other process takes over a lost owner's queries;
[SQL query owner recovery](../design/sql-owner-recovery.md) records what that
would take and when it would pay.

A query ends when its results have been delivered, or when it fails, is
cancelled, passes its deadline, or its results go unread for
`SQL_RESULT_IDLE_TIMEOUT_MS`. Execution pauses while its result buffer is full,
so an unread query holds no more than a few batches. Cancelling, a client that
disconnects from an NDJSON stream, and node shutdown all stop the query's scans
and release its resources. Finished queries keep their final status for an
hour (up to 10 000 queries) so clients can still read it. A replayable query's
committed result outlives the query until it expires or is deleted (see
[Replayable results](#replayable-results)).

### Durable history

Set `SQL_HISTORY_DIR` to retain diagnostics across owner-process restarts in
all three modes. Each node uses `node-<SQL_NODE_ID>` below this directory and
holds an exclusive writer lock. Use a persistent local disk or mounted volume
that supports file locking, atomic rename, and file/directory sync. The
directory belongs to the configured node; keep its node id stable across
restarts. On Unix, new directories and files are private to the process user.
History is off by default, and disabled SQL never opens a history writer.

| Request | Result |
| --- | --- |
| `GET /api/v1/sql/history?limit=50&cursor=...` | This node's summaries, newest first, and `next_cursor` (null at the end). `limit` is 1–100. |
| `GET /api/v1/queries/{id}/history` | A versioned query record, including routing, bindings, counters, plans, task profiles and events. |
| `GET /api/v1/queries/{id}/stages` | Initial/final stage dependencies, task profiles and available stage counters. |
| `GET /api/v1/queries/{id}/series?deltas=true&rates=true` | A sampled query's operator samples as JSON lines (see [Operator samples](#operator-samples)). |

The detail, stage and series routes forward through the existing node pool. The list
is node-scoped: send all pages to the same node. A cursor fixes the newest
sequence visible to that traversal, so concurrent new queries do not insert
themselves into later pages. It survives a process restart on the same store;
retention can still remove older records. A cursor from a different store is
invalid. These responses use `Cache-Control: no-store`. Disabled or expired
history returns `query_not_found`; unavailable owner nodes still return
`owner_unreachable`.

Records retain query identity, bound catalog/schema/table versions, chosen
mode and reasons, planning/queue/execution timing, bounded initial/final
physical plan graphs, numeric operator metrics, and lifecycle/stage/task
events. Staged task profiles preserve attempt ids and successfully written output
row/byte counts; stage commitment, retries and recomputation are explicit
events/counters. With history enabled, successful staged attempts also report
their worker operators' `elapsed_compute` sum as `compute_nanos` and
`spilled_bytes` sum as `spill_bytes`. The numbers travel with the attempt's
output report and are counted once across its output partitions. They do not
change which attempt is committed or consumed.
Streaming task profiles use metrics reported by DFD. They record what each
task sent over Arrow Flight as `exchange_bytes`, with `encode_nanos` and
`send_wait_nanos`, the `worker` the task ran on (its address, as its
registration named it), and for a stage with hash joins the tables the task
built as the stage's `builds` count them: `builds`, `build_bytes` and
`build_nanos`. The plan's network boundaries carry their readers'
`bytes_uncompressed`, `msg_count`, `decode_time`, `receive_start_time`,
`receive_wait_time` and `receive_paused_time`. The final staged graph
also retains original stage dependencies when the final coordinator plan has
replaced them with committed-input reads (`retained_lineage`). Final operator
nodes describe the captured execution tree; retained dependencies do not
imply that remote operator metrics were received.

Unknown measurements remain null/absent, and reported zeroes stay zero. Operator
elapsed time is not process CPU or task wall duration; operators may overlap.
Failed staged attempts have failure events but no successful measurement report.
The optional worker snapshot reserves 2 MiB from its task pool and visits at most
1,024 plan nodes and 16,384 metric entries. Capacity refusal, a collection bound
or numeric overflow leaves the measurements unknown and marks history truncated;
it does not fail successful SQL. DataFusion still takes its own per-operator
metric-handle snapshots, so these limits do not establish a process RSS bound.
No extra worker RPC, deadline extension or wait for metrics is introduced.

Process CPU, streaming per-task exchange bytes and exact REST wire bytes are not
inferred from other counters. `stats.bytes` is produced Arrow memory, not wire
traffic; staged exchange bytes are stored intermediate bytes. Cancellation
seals the available observations immediately, so metrics arriving later are
not included. Existing stage summaries include task row-count imbalance.
Staged input operator profiles also include `committed_input_rows`: rows
declared by the selected committed generation for that task and local partition.
Like the existing `objects_read` and `bytes_read` counters, it describes the
selection when a read starts; failure or early cancellation may consume less.
The selected encoded data bytes exclude shared indexes and do not estimate
decoded Arrow or join-state memory. The task-specific committed-input API uses
the execution mapping for shuffle, broadcast and unequal coalesces, including
empty padding. Generic DataFusion statistics remain unknown without a bound
task identity, and known counts do not bypass required-file reads or recovery.
AQE decisions can be added as versioned events when AQE is implemented;
history alone does not implement adaptive execution.

Default redaction omits SQL text, parameter/result values, arbitrary error
messages, dataset URIs, expression/output-column display names, metric labels,
and the configured reference-budget description. Error codes remain. With
`SQL_HISTORY_PLAN_DETAILS=true`, operator `details` may include literals,
column names and dataset locations, and `redacted` is false. Plan display text
is capped at 64 KiB per plan and at a quarter of the record limit. It does not
store request parameter arrays or result rows. Keep this option off when that
expression text should not be retained.

The default per-record bounds are 256 events, 512 plan nodes, and 512 task
profiles. Limits are configurable through `HistoryConfig` when embedding.
The writer has 16 extra progress slots; each admitted query reserves its own
final-write slot and its maximum record size before submission is
acknowledged. Each query keeps only its newest waiting progress snapshot;
replacing that snapshot does not take another progress slot. A snapshot
already being written still finishes in order. Finalization discards waiting
progress because the reserved final snapshot supersedes it.
`dropped_progress_writes` counts replaced or refused progress writes;
`dropped_events` and plan/record `truncated` flags describe omitted detail.
When a record reaches its byte bound, detail is shed while preserving the
terminal outcome. Active queries cannot be evicted to admit another query;
exhausted history capacity returns `overloaded`.

Snapshots are written to a temporary file, synced, renamed, and directory
synced by a dedicated blocking writer. The payload budget includes one
maximum-sized temporary snapshot; lock/catalog overhead is less than 4 KiB.
Inactive records are pruned on admission, reads, and finalization by age,
count and bytes. Only this store's validated record/temporary names are
managed. Corrupt records and unsupported format versions fail explicitly;
they are not silently treated as missing queries.

With history enabled, submitting a query also waits for its first durable
record (a synced catalog update and a synced record), and successful JSON or
NDJSON completion waits for a durable snapshot; each wait is within the query
deadline and a five-second I/O wait bound. The first record's wait is part of
the submit request: the query's `queued_ms` starts after it.
Recording failure prevents a successful result completion; an NDJSON stream
ends with `error`, even if rows have already been sent. A storage failure also
makes readiness return 503 with `history: "unavailable"` and refuses new SQL
admissions until a successful restart. Cancellation still stops work
immediately; its REST response acknowledges history or returns the recording
error. Embedded synchronous `cancel`/`shutdown` users can await
`flush_query_history`/`History::flush` for that acknowledgement.

Keep `SQL_HISTORY_DIR` on a disk of its own, apart from `SQL_SPILL_DIR`, the
node's intermediate storage and `SQL_RESULT_SPOOL_DIR`. Spills, staged outputs
and spooled results can write gigabytes within seconds, and on a shared disk a
history snapshot can wait behind them past the five-second bound; the node then
refuses new SQL until it restarts.

After a crash, unfinished execution is recorded as `owner_lost`. An already
recorded execution success stays successful; if delivery was incomplete, its
results become `discarded` and `owner_lost` is true. A replayable result
committed to the spool (`spooled`) counts as delivered, although the spool
itself does not survive the restart. History does not rerun
queries, retain/replay result rows, or recover an owner. Old live
status/results/cancel handles continue to return `owner_lost`. Availability
depends on the node's retained directory; this is not replicated history or
shared shuffle storage.

#### Operator samples

A node with `SQL_HISTORY_SAMPLE_INTERVAL_MS` set samples the queries that ask
for it with `"history_samples": true`. A node without samples refuses such a
request with `invalid_request`, and other queries are not sampled. While a
sampled query executes, a task on the query runtime reads, once per
interval, the cumulative counters of the operators the owner executes:
output rows, bytes and batches, compute time and spilled bytes. Each sample
also reads the owner process's CPU time and resident memory (Linux), what the
node's memory pool and the query's part of it hold, what the process's Lance
native pools hold (`native_reserved_bytes`: pending reads and retained
buffers, `SQL_NATIVE_MEMORY_LIMIT_BYTES`), the node's spill bytes,
and the process's Lance reads so far (`lance`: bytes requested, read from
storage and discarded as unwanted read-ahead, reads by size up to 64 KiB,
1 MiB, 8 MiB and larger, and the time reads waited for an I/O slot, then for
native memory, then for storage, summed over reads). These node figures are
shared by every query on the node, except the query's reservation, and stay
cumulative with `?deltas=true`. The samples stay in memory, within
`SQL_HISTORY_SAMPLE_BYTES` and 4 096 samples. They join the query's history
record in its final write, when the query settles, with no history write of
their own. A query that settles before its execution stops, a cancelled one
for example, keeps the samples taken until then.

The owner observes only what it executes from the plan it holds. A streaming
query's stages run inside DataFusion Distributed's coordinator, which works
from its own copy of the plan, and on pool members. A staged query's stages
run as staged tasks. Those subtrees are listed as `unobserved`, with the
reason (`streaming_stages`, `staged_tasks`, `remote_tasks`, or
`operator_limit` past 256 sampled operators), and their counters do not move
in the owner's samples: their tasks sample them where they run (below).
A raced query samples its primary attempt; if the alternative wins, the
samples end when the primary stops, and the plan's `reason` says so.

Each staged task attempt samples its own plan where it runs, the same way,
timed from when it starts there: one interval in, then each interval, and
once more when it ends, so an attempt shorter than the interval has one
sample. Its node figures are those of the member that ran it. An attempt's
samples take at most an eighth of `SQL_HISTORY_SAMPLE_BYTES` (2 to 32 KiB),
and its member returns them with the attempt's output. The owner keeps each
attempt, by stage, task and attempt, with when it dispatched the attempt and
when the report or the failure came, within a budget of their own as large as
its own samples': an attempt that does not fit is kept with fewer samples, or
with none, and one that does not fit even so, or past 512 attempts, is only
counted. An attempt without samples says why (`missing`): it failed
(`attempt_failed`), its report carried none (`unreported`) or none that could
be read (`malformed`), it did not fit the budget (`owner_budget`), or the
record's bound removed them (`shed`). Owner and members must run the same
version: the samples travel with the attempt's output (worker protocol
`worker/14`).

Each streaming task samples its own plan where it runs, the same way and
within the same bounds. The owner's registration of the task asks its member
for samples, and the member samples the plan it decoded for the task below
the repartition or broadcast that heads it (DataFusion Distributed's producer
head, which the member runs as a copy of its own and the task's `head`
names), timed from when it decoded the plan: one interval in, then each
interval, and once more when the task ends, which is when the owner's stream
for it ends with the query's execution. Its samples also count what the task
sent to the tasks reading its partitions (`sent`). A member samples at most as many
streaming tasks at once as it has task slots (`SQL_WORKER_MAX_TASKS`), and
keeps the samples of at most 256 ended tasks, 16 MiB in all, each for a
minute, until their owner reads them. Once the query's execution ends, its
owner reads each member's samples of its tasks, waiting at most 2 seconds
(less when the query's deadline is closer), and keeps each task it registered,
by stage and task, with when it registered the task and when it read the
samples, within the attempts' budget and limit. A task still running when its
member gives its samples is sampled once more then, and is not `ended`. A
streaming task without samples says why (`missing`): its member did not
answer in time, or its answer could not be read (`not_collected`), does not
sample streaming tasks (`unsupported`: it runs an older version, which
ignores the request), or could not be reached (`member_lost`: it left the
pool, or another process took its place); it had none (`unreported`: the task's plan never came, every
task slot of the member was being sampled, or the samples did not fit its
bound) or none that could be read (`malformed`); or, as for an attempt,
`owner_budget` or `shed`. A cancelled query does not read them, and a raced
query reads those of the attempt whose statistics it reports. The worker
protocol is unchanged: the request travels in a header of the task's
registration, and the owner reads the samples in a call of their own.

Sampling never fails a query. Past the byte budget, every other sample is
dropped and one sample in `stride` is kept, plus the last. Each kept sample
still lists every counter that changed since the previous kept sample. A
tick more than two intervals late leaves a `late` gap. A sample that cannot
be read leaves a `failed` gap and makes the status `truncated`. When sampling
takes more than 2% of the interval, the interval doubles, up to a minute.
When a record reaches `SQL_HISTORY_RECORD_BYTES`, the samples are shed before
any other detail: the tasks' first, staged and streaming (halved, then
removed, then the tasks themselves), then the owner's: halved, then removed
(status `shed`).

`GET /api/v1/queries/{id}/series` exports the samples as `application/x-ndjson`
with `Cache-Control: no-store`. Until the query settles, its owner serves the
samples so far; then they come from its record, which may have shed some. A
query without samples returns `query_not_found`. The lines are, in order:

| Line | Fields |
| --- | --- |
| `header` | `version` (6; 5 before streaming tasks' samples gave what they sent, 4 before node figures had native reservations, 3 before they had Lance reads, 2 before streaming tasks were sampled), `query_id`, `clock` (`owner_monotonic_ms_since_submit`), `task_clock` (`member_monotonic_ms_since_task_start`), `status` (`sampled`, `truncated` or `shed`), `requested_interval_ms`, `interval_ms`, `stride`, and the names of the `ops`, `exchanges` and `sent` columns. |
| `plan` | `revision`, `reason`, `at_ms`, `nodes` (`id`, `operator`, `children`, `observed`) and `edges` (`[parent, input, child, role]`, where `role` is `input`, or `build` or `probe` for a join's inputs). Operator ids are those of the record's `initial_plan`. |
| `sample` | `revision`, `at_ms` since submission, `wall_ms`, `event_seq` (the last history event then), `cost_us`, `node` (`cpu_ns`, `rss_bytes`, `pool_reserved_bytes`, `query_reserved_bytes`, `native_reserved_bytes`, `spill_bytes` and `lance`: `requested_bytes`, `read_bytes`, `discarded_bytes`, `reads_by_size`, `queue_ns`, `reserve_ns`, `read_ns`), and `ops`: `[id, rows, bytes, batches, compute_ns, spilled_bytes]` for each operator whose counters changed since the previous sample, null where the operator does not count it. `exchanges` (from version 5, only when one changed): `[id, bytes, uncompressed_bytes, decode_ns, first_wait_ns, wait_ns, paused_ns]` for each operator reading other tasks' output over the network (a streaming task's network shuffle, coalesce or broadcast) whose counters changed: the bytes it received as sent and without body compression, the time it took to decode them (decompression included), the time until each input sent a first message, the time it then waited for later ones, and the time it stopped reading because its connection's budget was full, summed over its partitions and inputs. Partitions read on the same member count nothing. With `?deltas=true`, `deltas` gives each change (`exchange_deltas` for `exchanges`, in samples that list them) and `across_gap` marks a change that spans a gap. With `?rates=true`, `elapsed_ms` gives the time since the sample before (null for the first), `rates` each operator's change over it per second, as `[id, rows, bytes, batches, busy, spilled_bytes]` where `busy` is its compute time per elapsed time (its partitions computing on average), for the operators `deltas` would list, `exchange_rates` those of `exchanges` (bytes and uncompressed bytes per second, and decode, first wait, wait and pause time per elapsed time), in samples that list them, and `node_rates` the node's: `cpu` (the process's CPU time per elapsed time) and `lance` (`requested_bytes`, `read_bytes`, `discarded_bytes` and `reads` per second, and `queue`, `reserve` and `read`: the reads waiting for an I/O slot, for native memory and for storage on average), null unless both samples have Lance reads; with `across_gap` too. Samples are timed in whole milliseconds, so rates need at least 10 ms between the two samples: the first sample, and one taken sooner after the one before (often the last, taken when execution ends), have empty `rates` and `exchange_rates` and null `node_rates`. Memory and spill figures are levels: the samples give them. Rates are rounded to the thousandth. An owner running an earlier version refuses `rates` as an unknown parameter. |
| `gap` | `from_ms`, `to_ms` and `reason` (`late` or `failed`). |
| `task` | A staged task attempt, in the order the owner learned how it ended: `stage`, `task`, `attempt`, `remote` (whether a member other than the owner ran it), `status` (`succeeded` or `failed`), `dispatched_ms` and `settled_ms` on the owner's clock, and `missing` when it has no samples. With samples: `series_status`, `requested_interval_ms`, `interval_ms`, `stride`, `kept`, `unobserved` and the attempt's own `footer`. After the attempts, each streaming task, with `"kind": "streaming"`, `attempt` 0, `tasks` (its stage's), `ended`, `head` (the operator its member ran above the plan it sampled) and no `status`: `dispatched_ms` is when the owner registered it, `settled_ms` when the owner read its samples. |
| `task_plan`, `task_sample`, `task_gap` | The attempt's plan, samples and gaps, after its `task` line, as `plan`, `sample` and `gap` lines with the attempt's `stage`, `task` and `attempt` (and a streaming task's `kind`). They are timed on the `task_clock`, their operator ids number the attempt's own plan in the same order, and a task sample has no `event_seq`. A streaming task's samples also give `sent` (from version 6): `[bytes, encode_ns, wait_ns]`, what the task has sent over the network (DataFusion Distributed's Arrow Flight) to the tasks reading its partitions, over every request for them: the encoded bytes it handed to the network, the time it spent encoding them (without the time its plan took to produce their batches), and the time encoded messages waited for memory before they were queued and for room in the queue. With `?deltas=true`, `sent_deltas` gives their change since the sample before, and with `?rates=true`, `sent_rates` gives bytes per second and the encoding and waiting time per elapsed time; both are null for the first sample, and `sent_rates` also when the sample before is less than 10 ms earlier. |
| `footer` | `taken`, `failed`, `decimations`, `backoffs`, `sampling_ns`, `max_sample_ns`, `kept`, `unobserved`, `tasks` (the attempts and streaming tasks listed), `streaming_tasks` (the streaming tasks listed), `tasks_dropped` (those only counted), and the query's `outcome`. |

Samples name operators only. They keep no SQL text, literals, column names or
dataset locations, whatever `SQL_HISTORY_PLAN_DETAILS` says.

### Draining

On SIGTERM (or Ctrl+C) a node drains before it stops:

- It takes no new queries. `POST /api/v1/sql` answers `503 shutting_down`,
  and `GET /api/v1/sql/ready` answers `503` with `"state": "draining"`, so a
  load balancer that probes it stops sending requests. While the node takes
  queries, that endpoint answers `200` with `"state": "ready"`.
- The queries it has keep running, and HTTP keeps serving: clients read
  their status and results directly or through other members.
- Its worker endpoint answers the other members' probes that it is draining.
  It rejects new reservations and unreserved tasks. Existing reservations
  may renew and register their remaining tasks, so a partially started
  streaming pipeline can finish.
- Once no query is open, no task runs, no unused reservation remains and the intermediate outputs of the
  staged queries that ended are removed (a few seconds after the last one
  ended), or after `SQL_DRAIN_TIMEOUT_MS`, it stops: queries still open are
  cancelled with `shutting_down`. What their intermediate outputs leave
  behind are reclaimed after the owner-aware retention interval. Tasks still
  running for other members' queries end with the process, and those queries
  fail with an explicit error, or, in `scales` mode, retry the task on
  another member.

A query whose results nobody reads stays open until the drain's deadline, so
an idle node stops at once and a busy one within `SQL_DRAIN_TIMEOUT_MS`. Give
the process manager a longer grace period than the drain, for example a
Kubernetes `terminationGracePeriodSeconds` above it (the default 30 s fits
the default 20 s drain). Configured worker registration adds at most five
seconds for lease release. Configured history adds at most five seconds waiting
for cancellation/final snapshots after the query drain. Merges stop at the signal as before, and storage
requests HTTP accepts meanwhile complete.

### Admission

A query that a node accepts (within `SQL_MAX_QUEUED_QUERIES`) is `queued`
until it may run on its owner, and `queued_ms` in its `stats` says for how
long. Two classes share the `SQL_MAX_RUNNING_QUERIES` slots: queries the
routing estimate expects to run within `SQL_INTERACTIVE_MAX_ESTIMATED_SECONDS`
in the mode they run in are **interactive**; the others, and queries without
an estimate, are **heavy**. Each class runs in arrival order, but heavy queries
leave `SQL_INTERACTIVE_SLOTS` slots to interactive ones, so a burst of heavy
queries cannot keep short ones waiting, and while a heavy query waits for a
slot, interactive queries leave it the last one.

With `SQL_MEMORY_ADMISSION` (the default), a query also waits until seven
eighths of the memory pool can hold the state its estimate says cannot spill
(hash join build sides, window buffers; for a `single` query, as its memory
pool reserves it, see [Routing](#routing)), next to what the running queries'
estimates hold; queries that hold no such state, such as scans, filters and
aggregations, which spill, never wait for memory. The last eighth of the pool
stays for the operators that spill, which need memory to spill too (an
aggregation sorts its state before writing it out), and for estimates that
fall short. (While queries run, the pool also keeps an eighth the other way:
operators that spill, in queries holding more than an eighth, leave it to
reservations that cannot; see **Memory**.)
The first heavy query waiting for memory holds its place:
interactive queries are admitted next to it only within what it leaves. A
query estimated to need more than those seven eighths runs when nothing else
does. Estimates can be wrong, so the pool itself still enforces its limit, and
`SQL_QUERY_MEMORY_LIMIT_BYTES` caps what one query holds on each node. A
worker uses its own configured limit for remote queries too. All concurrent
stages and attempts of a query share that node's cap, including coordinator
work when the node also owns the query. A failed task releases its reservations
when its operators and buffers are dropped; eligible `scales` work may retry
on another member. This is a per-node limit, not a cluster-wide allowance.

A query's metadata reports how it was admitted, `execution.admission`: its
`class` and the `memory_bytes` it holds in the budget while it runs; `EXPLAIN`
shows the same in its routing row. Its `stats.peak_memory_bytes` is the most
memory its operators held at once in the owner's pool (for a distributed
query, its part on the owner). A query leaves the queue when it is
cancelled or its deadline passes.

## Metrics

The server's `/metrics` endpoint exports the SQL engine's series. Labels are
bounded (mode, state, error code, placement, outcome, pool, the phase,
operation, object kind and size bucket of intermediate storage requests, and
the kind, size bucket and phase of Lance reads);
per-query detail such as stages and their rows is in each query's `stats`, not
in labels.

| Series | Type | Meaning |
| --- | --- | --- |
| `sql_queries_total{mode, state}` | counter | Queries that finished executing on this node, their owner. `mode` is `single`, `streaming` or `scales`; `state` is `succeeded`, `failed`, `cancelled` or `expired`. |
| `sql_query_duration_seconds{mode}` | histogram | Submission-to-completion time of queries that succeeded (10 ms to 1 h buckets). |
| `sql_rejected_total{code}` | counter | Submissions that created no query, by error code (`invalid_sql`, `overloaded`, ...). |
| `sql_running_queries` | gauge | Queries executing on this node now. |
| `sql_queued_queries{class}` | gauge | Queries waiting to run on this node, their owner: `interactive` or `heavy`. |
| `sql_admitted_memory_bytes` | gauge | Estimated state that cannot spill the running queries hold in this node's admission budget. |
| `sql_memory_reserved_bytes{pool}` | gauge | Current reservation capacity across this process's SQL node pools. `operator` includes DataFusion and instrumented result/Flight buffers; `native` includes admitted Lance read/decode/index/cache capacity. |
| `sql_memory_consumer_reserved_bytes{pool,consumer}` | gauge | `sql_memory_reserved_bytes` by the kind of consumer holding it: the name it registers under, up to its partition. DataFusion: `HashJoinInput`, `RepartitionExec`, `ExternalSorter`, `ExternalSorterMerge`, `SortPreservingMergeExec`, `GroupedHashAggregateStream`, `AggregateStream`, `TopK`, `NestedLoopJoinLoad`, `NestedLoopJoinGlobalRightBitmaps`, `CrossJoinExec`, `SMJStream`, `SymmetricHashJoinStream`, `PiecewiseMergeJoinInput`, `BufferExec`, `RecursiveQuery`, `RecursiveQueryHashTable`. Streaming exchanges: `NetworkBoundary`, `WorkerFlightDecode`, `WorkerConnection`, `BroadcastExec`, `PartitionSampler`. The engine: `SqlResultEncoding`, `race buffer`, `RangeRouteExec`, `RangeConcatExec`, `ScalesShuffleDecode`, `ScalesShuffleRun`, `ScalesShuffleIndex`. Lance: `Lance Read`, `Lance Decode`, `Lance Index`. `Scales` covers the staged coordinator's other buffers and `other` any other consumer. |
| `sql_memory_limit_bytes{pool}` | gauge | Total configured capacity of live SQL node pools, including pools kept alive by retained buffers. |
| `sql_memory_reservation_refusals_total{pool}` | counter | Refused node-pool reservation requests. A refusal may trigger successful spilling or optional-cache bypass. Query-only limit refusals are excluded. |
| `sql_execution_tasks_total{placement}` | counter | Distributed tasks of the queries this node owns: `owner` (run here) or `remote`. |
| `sql_shuffle_bytes_total` | counter | Bytes the stages of the queries this node owns read from each other over the network, or in staged (`scales`) execution wrote to the intermediate storage. |
| `sql_exchange_bytes_total` | counter | Bytes the streaming exchanges of the queries this node owns received over the network. Labels: `compression` (the query's codec: `lz4`, `zstd` or `none`) and `size` (`wire` as received, or `uncompressed` with each compressed buffer at its decoded length). |
| `sql_task_retries_total` | counter | Staged task attempts of the queries this node owns that failed and ran again. |
| `sql_task_recomputes_total` | counter | Staged tasks of the queries this node owns that ran again because committed intermediate outputs were lost. |
| `sql_worker_tasks_total{outcome}` | counter | Tasks this node's worker was asked to run for any member's queries: `admitted` or `rejected` by worker admission. |
| `sql_worker_running_tasks` | gauge | Tasks this node's worker runs now. |
| `sql_worker_refused_calls_total` | counter | Worker calls refused for lacking the pool secret. |
| `sql_pool_ready_members` | gauge | Pool members, this node included, ready to run tasks at the last probe. |
| `sql_worker_queued_requests` | gauge | Capacity requests (pipeline reservations and staged task requests) waiting for this node's worker to free task slots. |
| `sql_worker_queued_task_slots` | gauge | Task slots the waiting capacity requests ask for in all. |
| `sql_worker_queue_wait_seconds` | histogram | How long each capacity request that got task slots waited for them, zero when they were free at once (1 ms to 300 s buckets). |
| `sql_worker_unserved_requests_total{reason}` | counter | Capacity requests that left the queue without task slots: `expired` (they reached their wait limit), `cancelled` (their caller left) or `closed` (the worker began draining). |
| `sql_scales_io_requests_total{phase, op, object}` | counter | Requests of staged execution to its intermediate storage, failed ones included. `phase`: `task`, `head`, `coordinator`, `cleanup` or `retention`. `op`: `put`, `multipart_create`, `multipart_part`, `multipart_complete`, `multipart_abort`, `get`, `ranged_get`, `head`, `list`, `delete`, `delete_prefix` (a local directory removal), `copy` or `rename`. `object`: `data`, `index`, `manifest` or `other`. |
| `sql_scales_io_failed_requests_total{phase, op}` | counter | The requests of `sql_scales_io_requests_total` that failed. |
| `sql_scales_io_get_bytes_total{phase, object}` | counter | Bytes the successful GETs returned. |
| `sql_scales_io_put_bytes_total{phase, object}` | counter | Bytes of the PUTs and multipart parts. |
| `sql_scales_io_request_sizes_total{phase, op, size}` | counter | GETs (`op="get"`) and PUTs or parts (`op="put"`), each counted once under the upper bound of its size bucket: `256B`, `1KiB`, `4KiB`, `16KiB`, `64KiB`, `256KiB`, `1MiB`, `4MiB`, `16MiB`, `64MiB` or `larger`. |
| `sql_scales_io_listed_objects_total{phase}` | counter | Objects the listings returned. |
| `sql_scales_io_reader_events_total{phase, event}` | counter | What the readers of intermediate outputs did: `open` (opened an object), `empty_open` (for a partition without rows), `index_read` (one pass over an index that fetched it; a second pass over an index held from the first is not counted), `frame` (delivered a frame), `restart` (started a read over). |
| `sql_scales_io_delivered_bytes_total{phase, delivery}` | counter | Frame bytes the readers delivered: `first`, or `again` after a read started over. GET bytes of `data` objects over `first` bytes is the data read amplification. |
| `sql_scales_attempt_io_requests_total{outcome}` | counter | The intermediate storage requests of task attempts by how the attempt ended: `succeeded`, `failed` or `cancelled`. |
| `sql_lance_read_bytes_total{kind}` | counter | Bytes this process's Lance reads asked for (`requested`, before nearby ranges are merged and large ones split), read (`read`), and read for requests whose callers had stopped waiting (`discarded`: read-ahead a scan no longer wanted). These three series are set from the process's running totals when a query or a worker task ends and at each pool probe. |
| `sql_lance_reads_total{size}` | counter | This process's physical Lance reads, each counted once under the upper bound of its size bucket: `64KiB`, `1MiB`, `8MiB` or `larger`. |
| `sql_lance_read_time_microseconds_total{phase}` | counter | Microseconds this process's Lance reads spent, summed over reads: `queue` (waiting to be issued), `reserve` (waiting for the native budget) and `read` (on storage, retries included). |
| `sql_lance_cache_lookups_total{cache, outcome}` | counter | Lookups in this node's caches of what Lance reads: the opened dataset versions it keeps for reuse (`dataset`), and Lance's `metadata` cache (manifests, deletion files, file metadata) and `index` cache, which every dataset the node opens shares. `outcome`: `hit`, or `miss` (loaded instead). Published every quarter second. |
| `sql_lance_cache_entries{cache}` | gauge | Entries these caches hold. |
| `sql_lance_cache_bytes{cache}` | gauge | Bytes the entries of the `metadata` and `index` caches take (`SQL_METADATA_CACHE_BYTES` and `SQL_INDEX_CACHE_BYTES` bound them). |
| `sql_spill_swept_directories_total` | counter | Spill directories of stopped servers that this server's sweeps removed (see **Spill directories** under [Enabling SQL](#enabling-sql)). |
| `sql_spill_swept_bytes_total` | counter | Bytes of the files in the spill directories this server's sweeps removed. |
| `sql_spill_sweep_errors_total` | counter | Spill directories or roots a sweep could not list, lock or remove; each is tried again at the next sweep. |

Process memory (`process_resident_memory_bytes`) and CPU are exported as
well, for watching a node's footprint while it runs queries.

Memory reservation gauges are separate from admission estimates and process
RSS. They include pending capacity and retained backing, not every allocation.
The `operator` and `native` values can overlap when an operator accounts for a
native-backed Arrow array; adding them does not give distinct allocated bytes.
Per-query wrappers do not count a node reservation twice. When a process embeds
several SQL runtimes, each pool contributes to the same fixed label, and its
capacity remains visible until its last runtime and reservation are dropped.
Embedding applications install their metrics recorder before constructing the
SQL runtime or dataset opener, so the pools retain that recorder's handles.
