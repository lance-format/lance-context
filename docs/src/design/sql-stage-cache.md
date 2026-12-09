# SQL stage cache

Status: implemented for staged (`scales`) queries; disabled by default
(`SQL_SCALES_STAGE_CACHE_BYTES=0`). The user-facing summary is in the SQL guide's
[Stage cache](../guide/sql.md#stage-cache) section.

## What is cached

The committed outputs of stages of staged queries, for later queries that run an
equal stage. A node caches the stages of the queries it owns. There is no
cross-node cache. The pool's workers write and read cached objects exactly as
they write and read any committed stage output: a cache entry is a committed
stage manifest whose objects live in the entry's own directory of the
intermediate storage.

A stage is cached only when all of these hold:

- it is reproducible, as exchange reuse decides: a determinate plan whose
  inputs are reproducible too. A stage with volatile functions, limits, windows
  or order-dependent aggregates in it or below it may write other rows each
  time it runs, so it is never cached;
- it runs as planned. A stage that adaptive execution changed runs without the
  cache: coalesced or split tasks, swapped joins, or skipped as empty. Its
  tasks depend on what its inputs held in that query, which the key does not
  name. The stages it reads can still be cached;
- it fits: at most `SQL_SCALES_STAGE_CACHE_ENTRY_BYTES` of committed objects,
  within the cache's bytes once unread entries are evicted.

The head stage, which the owner runs over the committed outputs and streams to
the client, is never cached.

## Keys

A key is a pair of SHA-256 digests.

**Stage digest.** This is the content address that exchange reuse computes. It
digests:

- the stage's exchange kind and planned tasks;
- its plan, encoded with the codecs that encode its tasks. The encoding names
  each table's URI and bound version, the projected columns, pushed filters,
  every expression with its bound parameter values, the fragments each task
  scans, and the partitioning of the stage's output;
- for each stage it reads, that stage's digest in place of the boundary.

So equal stages have equal digests in any query, whatever their stage numbers.
A query that binds a newer table version computes other digests. Nothing has
to be invalidated when a table changes: old entries are no longer read, and
they expire or are evicted.

**Scope digest.** This digests everything else that decides a stage's rows or
the layout of its outputs:

- every option of the query's session, which includes the time zone and the
  runtime filter settings;
- the name and signature, with volatility, of every scalar, aggregate and
  window function the session can call;
- the staged execution settings that shape outputs: the intermediate storage
  URI, object compression, shuffle settings and adaptive rules;
- the request's authorization scope.

The SQL service does not authenticate callers itself. The HTTP API sets a
request's authorization scope to a digest of its `Authorization` headers (no
header: the anonymous scope). Callers with different credentials, as an
authenticating proxy forwards them, therefore never share entries, and the
credentials are not kept. A transport that embeds the engine sets
`QueryRequest::authorization_scope` to its own principal label.

Each scope digest is computed from the session the engine built for the
query, before the distributed planner adds per-query options (the query's ID),
so equal requests share one scope.

## Lookup, builds and waits

Stages run bottom-up. Each stage is first adapted. If adaptive execution left
it as planned, its owner looks it up before it first runs:

- **Hit.** A published entry younger than the TTL exists. The query leases it
  and commits the stage from the entry's manifest, without running a task.
- **Wait.** Another query is building the entry. The query waits until that
  build is published or abandoned, then looks up again; it is bounded by its
  own deadline and cancellation. A query waits without holding task slots. A
  build waits for nothing: its inputs have committed in its own query, and a
  query never looks up two stages with one key (exchange reuse merged them).
  So waits cannot form a cycle.
- **Build.** No entry exists. The query creates the entry with a new
  directory, named by a fresh query ID of this process, and the stage's
  attempts write into it. The entry's name is registered as an alias of the
  query's output budget, so workers charge those writes to the building query
  (and refuse them once it ends). When the stage commits, the entry is
  published if it fits. Otherwise it is not cached: it leaves the index, and
  its directory goes once the building query ends.
- **Uncached.** 1,024 entries are being built or are published and none can
  be evicted. The stage runs without the cache.

Single flight: a key has at most one build in the index at a time. An abandoned
build (its query failed or was cancelled before the stage committed) leaves
the index when its query drops it. Its waiters wake, and the first to look up
again builds it.

## Leases, eviction and expiry

Every query that reads or builds an entry leases it until the query's head
stops reading the committed outputs. A leased entry's directory is never
removed. Eviction, expiry, invalidation and clearing take an entry out of the
index at once, so no later query reads it. Its directory is removed when its
last lease ends. Entries out of the index that queries still read count
toward the cache's bytes until then.

- **Quotas.** `SQL_SCALES_STAGE_CACHE_BYTES` bounds the committed bytes of all
  entries, published or still read after leaving the index.
  `SQL_SCALES_STAGE_CACHE_ENTRY_BYTES` (a quarter of the cache by default)
  bounds one entry, and at most 1,024 entries exist. An object shared by
  several partitions of an entry (one data file, one index) counts once.
- **Eviction.** Publishing an entry evicts the least recently used published
  entries that no query leases until the new entry fits. A leased entry is
  never evicted. If the entry still does not fit, it is not cached.
- **Expiry.** An entry older than `SQL_SCALES_STAGE_CACHE_TTL_SECONDS` is not
  read: a lookup or a periodic tick (every quarter of the TTL, between 1 and
  60 seconds) takes it out of the index.

## Lifetime of entry directories

An entry directory is named like a query's, `=v1=<retention>=<query-id>`, with
the owner's `SQL_SCALES_RETENTION_SECONDS`. The owner's retention sweep treats
the directories of entries in its cache (built, published, or still read) as
live, as it treats running queries.

Other members cannot know that an entry is live. They remove a directory once
the retention passed since they first saw it. An entry is created by a query
that runs at most `SQL_MAX_TIMEOUT_MS`, is read for at most the TTL, and is
then still read by queries that started before it expired, for at most
`SQL_MAX_TIMEOUT_MS` more. So the server requires the TTL plus twice the
longest query deadline to be less than the retention. With the defaults (6 h
deadlines, 24 h retention) the TTL can be up to almost 12 h.

A node that stops removes the directories of its entries as its cache goes:
no query reads them then, since a query holds the cache while it reads or
builds an entry. This is best effort. When the owner restarts, its in-memory
cache is empty, and the directories its old process did not remove are
orphans: every member's sweep, the owner's included, removes them after the
retention, like the outputs of a stopped owner's queries.

## Loss, rebuild and invalidation

A query that reads an entry verifies and repairs it like any committed stage.
Suppose it finds an object of the stage lost, or damaged as a task failure
reports. It then:

1. invalidates the entry, so later queries do not read it;
2. recomputes the lost tasks with its own stage plan, which binds the same
   table versions the entry was built from (they are part of the key). The
   new attempts write into the query's own directory, and the next manifest
   generation is committed there;
3. fails explicitly, as any staged query does, if those versions cannot be
   read any more.

Lost objects are never deleted from an entry's directory by a query that read
it. Only the attempts a query wrote itself are removed when replaced. The
builder of an entry invalidates it the same way when it finds one of the
entry's objects lost.

`DELETE /api/v1/sql/cache` invalidates every published entry of the node; each
goes once no query reads it.

## Observability

- `stats.cached_stages` of a query lists each stage the cache may keep,
  with `stage`, `outcome` (`hit`, `built`, `not_cached`, `adapted`,
  `uncached`) and `waited`.
- The `ScalesExec` line of `EXPLAIN ANALYZE` shows
  `cached stage <stage>=[<outcome>]`, with `, waited` when the query waited.
- `GET /api/v1/sql/cache`, and `stage_cache` in `GET /api/v1/sql/pool`, report
  the node's cache:
  - its bounds: `max_bytes`, `max_entry_bytes` and `ttl_seconds`;
  - its entries: `entries`, `building` and `bytes`, and the entries out of the
    index that queries still read (`retired`, `retired_bytes`);
  - its counters: `hits`, `builds`, `waits`, `published`, `rejected`,
    `evicted`, `expired` and `invalidated`.

## Tests

- Unit tests of the cache index:
  - publication and expiry;
  - single flight, waits and abandoned builds;
  - eviction, which spares entries in use;
  - invalidation and clearing;
  - the entry limit;
  - shared-object accounting and configuration checks.
- Unit tests of stage keys: equal stages in different queries have equal
  digests.
- A unit test of output budget aliases.
- Pool tests (`stage_cache::*` in `tests/pool.rs`):
  - hits per owner, with every stage committed from the cache and no task;
  - entry directories that outlive their builders and go when cleared;
  - misses for other table versions and other authorization scopes;
  - concurrent queries that build each stage once;
  - lost objects that are recomputed and invalidate their entries;
  - expiry, oversized stages and adapted stages.
