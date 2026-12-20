# TPC-H benchmark

The `lance-context-tpch` crate (a workspace tool, not published) generates
TPC-H data as Lance tables, runs the 22 TPC-H queries through the SQL REST
API, checks their results and records every run. Build it with the server:

```bash
cargo build --release -p lance-context-server -p lance-context-tpch
```

## Generating a fixture

```bash
lance-context-tpch generate --data-dir /data --scale-factor 1 --manifest sf1.json
```

writes the eight tables under `<data-dir>/tpch/sf<scale factor>/` (or
`--location`) and registers them in the data directory's `generic` store
registry, where a server started on `--data-dir /data` with SQL enabled
resolves `lineitem`, `orders`, ... unqualified. A server already running on
the directory sees them at once. Registering replaces entries of the same
names: one TPC-H fixture per data directory is visible at a time.

- **Rows** come from [`tpchgen`](https://crates.io/crates/tpchgen) 4.0.0
  (pinned), a Rust port of TPC-H `dbgen` whose output is identical to
  `dbgen`'s. Generation is deterministic: the same version and scale factor
  always produce the same rows.
- **Types** follow the specification: identifiers `Int64`, integers
  `Int32`, decimals `Decimal128(15, 2)`, dates `Date32`, text `Utf8`, no
  NULLs.
- **Layout**: each table is generated in parts of `--rows-per-fragment` rows
  (default 1,048,576), in parallel (`--concurrency`); every part is one
  fragment, in part order, so `orders` and `lineitem` stay ordered by order
  key. All parts are committed together: version 1 creates the empty table
  and version 2 holds every row. `--data-storage-version` picks the Lance
  file format; compression is Lance's default and no index is built.
- **Object storage**: `--data-dir` and `--location` may be URIs;
  `--storage-option key=value` passes credentials and endpoints.

The manifest records the generator and its version, the scale factor, the
layout (rows per fragment, file format version, order, compression,
indexes), and for each table its URI, committed version, rows, fragments,
stored bytes per column and generation time. Runs pin every query to the
manifest's versions.

## Running the queries

Start one or more servers on the data directory (`SQL_ENABLED=true`, and
`SQL_POOL` for a query pool; see [SQL queries](sql.md)), then:

```bash
lance-context-tpch run --manifest sf1.json \
    --endpoint http://node-0:3000 --endpoint http://node-1:3000 \
    --modes single,auto,streaming --verify official \
    --warmups 1 --iterations 5 --out samples.jsonl --summary summary.json
```

Modes run one after another. Each query runs `--warmups` times unmeasured,
then `--iterations` times; `--streams N` runs N query streams at once (each
starting at a different query) instead of one query at a time. Queries go to
the endpoints in turn, so each node owns some of them. A run fails when any
measured run fails or returns wrong results; failures (errors, deadlines,
wrong results) are recorded like every other run and never dropped.
`--exchange-compression lz4|zstd|none` asks every query's streaming exchanges
for that codec instead of the nodes' `SQL_EXCHANGE_COMPRESSION` (see
[Comparing exchange codecs](#comparing-exchange-codecs)).

`samples.jsonl` has one line per run, warm-ups included:

| Field | Meaning |
| --- | --- |
| `label`, `mode`, `query`, `stream`, `iteration`, `warmup`, `started_at` | Which run this is. |
| `sql` | Exact submitted SQL, including Q11's scale-dependent fraction and the read-only Q15 CTE. |
| `schema` | Complete schema from the result stream: field names, types, nullability and JSON encodings. Omitted if no schema arrived. |
| `endpoint`, `query_id`, `owner`, `execution` | Where it ran: the receiving node, the owner, and the routing decision (backend, reason, estimate, distribution). |
| `bindings`, `estimate` | The table versions it read and the planner's estimate. |
| `submit_ms` | The submission round trip: parsing, binding, planning and admission. |
| `first_rows_ms` | From submission to the first rows received. |
| `total_ms` | From submission to the final NDJSON record: the REST end-to-end time. |
| `row_count`, `result_bytes` | Rows returned and NDJSON bytes received. |
| `stats` | The server's statistics: planning, queueing, first-batch and execution times, rows, batches and bytes produced, distributed tasks (remote ones too), shuffle bytes and per-stage rows (task skew). |
| `race` | For a query submitted to race (`SQL_RACE`), its race from the final record: the primary and alternative modes, when the alternative started (`alternative_started_ms`, absent when it did not start, as for a query in `single` first whose streaming plan is not distributed), the `winner`, whose rows were returned and whose run `stats` describe (but for `peak_memory_bytes` and `planning_ms`, which describe the whole query), and what happened, how long the alternative's planning took included (see [Racing](sql.md#racing)). Count the queries that raced by `alternative_started_ms`, not by `race`. Omitted when the query was not submitted to race, and in older samples. |
| `exchange_compression` | The codec the run asked for with `--exchange-compression`; omitted when it left the choice to the nodes. The codec a streaming query used is in `execution.distribution.exchange_compression`. |
| `error`, `verified`, `mismatch` | The failure, or the verification result. |

Older samples without `sql` or `schema` remain readable; these missing fields
represent unavailable evidence. The samples retain query text so that statements,
parameters and result types can be compared across modes and revisions.

The summary has, per mode and query, the runs, failures, wrong results,
error codes and backends, and the median, quartiles and range of the
end-to-end, submission, first-rows, planning, queueing, execution and
first-batch times, shuffle bytes, and distributed and remote tasks, and
in `exchange` the same for each number of a streaming query's
`stats.exchange` (wire and uncompressed bytes, encode and decode times,
waits); per mode, the failed queries and the sum of the 22 median end-to-end times,
which is only defined when every query succeeded. The printed table shows
the median tasks as `tasks/remote`: a streaming run whose queries show
`0/0` was planned as one task per stage and ran on its owner alone, as
small scale factors are.
`lance-context-tpch summarize samples.jsonl ...` recomputes it from samples
files.

## Correctness

`--verify` checks every run, warm-ups included, against:

- `official`: the official TPC-H answers at scale factor 1, from the TPC-H
  tools (bundled with `tpchgen`), with the two corrections below;
- `answers:<dir>`: answer files `q<N>.out` or `q<N>.csv` (`q1.out`,
  `q01.csv`, ...), `|`-separated with a header line, at the fixture's
  scale factor: for instance
  [DuckDB's published answers](https://github.com/duckdb/duckdb/tree/main/extension/tpch/dbgen/answers)
  for scale factors 0.01, 0.1, 1, 10 and 100, or another engine's results;
- `mode:<mode>`: the first run of the first mode.

Columns are compared by position. Row counts must be equal; rows must come
in the expected order, except that rows equal in all the `ORDER BY` columns
may come in any order among themselves. Text, dates and integers must be
equal. Two decimals must agree within one unit of the last digit of the less
precise one (0.01 against the official answers, which print two decimals),
or exactly when it is an integer, in exact decimal arithmetic;
floating-point results may also differ by one part in 10⁹. These rules are
stricter than TPC-H's own (±1% for averages and ratios, ±100 for sums).

The official answers bundled with `tpchgen` 4.0.0 agree with DuckDB's
published answers in every value but two, which `official` corrects:

- **Q11**: the bundled copy cuts `ps_partkey` to the first four characters of
  the key right-aligned to six (`1297` for 129760); the TPC-H tools' answer
  file has the full keys. Results' keys are cut the same way before they
  are compared, so `answers:` with full keys is the stronger check.
- **Q17**: the official answer, 348406.02, is 0.034 below the exact value:
  the qualifying extended prices sum to 2438842.38, and 2438842.38 / 7 =
  348406.0542857…, DuckDB's answer too. TPC-H's tolerances accept both;
  these rules expect 348406.05.

## Queries

`lance-context-tpch query N` prints a query. Each is the specification's
template with the validation parameters (the parameters of the official
answers) and these equivalent adaptations:

- row-count directives as `LIMIT`: Q2 100, Q3 10, Q10 20, Q18 100, Q21 100
  rows;
- Q1's `interval '90' day (3)` written `interval '90' day` (DataFusion does
  not parse the precision qualifier, which does not change the value);
- Q15's view as a common table expression (TPC-H's approved variant; the
  engine runs no DDL);
- no trailing semicolons.

Q11's `FRACTION` is 0.0001 / SF (clause 2.4.11.3), the only parameter that
depends on the scale factor. It is written with ten decimals as `qgen`
writes it: 0.0001000000 at scale factor 1 (the validation value),
0.0000100000 at 10. Runs take the scale factor from the manifest;
`lance-context-tpch query 11 --scale-factor 10` prints the query at 10.

## Measuring

- **Cold and warm.** Warm-up runs fill the nodes' caches. A cold run is the
  first run after the servers start; the tool does not drop the operating
  system's page cache, so on local disks a cold run still reads cached files
  unless the cache is dropped between runs.
- **Local processes are not nodes.** A pool of processes on one host shares
  its CPUs, memory, disk and network: it tests distribution, not multi-node
  performance. Record each node's resources with every result.
  `scripts/benchmarks/tpch/local_pool.py` starts such a pool, runs a command
  against it and writes `nodes.json`: each process's CPU seconds and peak
  resident memory, and the CPUs and memory the host allows (the cgroup CPU
  quota and memory limit, which a container may set far below the
  machine's).
- **Resources per query.** While the command runs, `local_pool.py` samples
  every node twice a second (`--resource-interval`) into `resources.jsonl`:
  its CPU seconds, resident memory and the bytes it read from and wrote to
  storage, with the cgroup's CPU seconds and memory. `query_resources.py RUN`
  reads them with the run's samples and gives every query run each node's
  CPU seconds and the cores they kept busy, the bytes read from storage
  (page-cache hits are not counted, so it tells a warm run from one that
  read its data from disk), the bytes written (spill files), the largest
  resident memory, and the CPU that other processes in the cgroup used
  meanwhile; it lists the runs that took 1.5 times their query's median or
  more with those numbers, which tells a stalled run (few busy cores), a
  cold one (bytes read) and a contended one (other processes' CPU) apart.
- **Concurrency.** `--streams 1` measures queries in isolation;
  `--streams N` measures them under load.

## Comparing runs

```bash
lance-context-tpch compare before.jsonl after.jsonl --out comparison.json --fail-on-regression
```

summarizes two samples files and compares every label and mode they both
have (runs are labelled with `--label`, `run` by default), query by query:
the median end-to-end time of each run's successful measured runs, the
relative change and a verdict. A change counts only when it is larger than
`--min-change` (5%) and `--spread-factor` (2) times the larger relative
spread, `(max - min) / median`, of the query's measured runs in the two
runs: a query whose runs vary by 10% needs a change beyond 20%. A query
measured once in either run has no spread, so only the minimum applies; the
report counts such queries.

| Verdict | Meaning |
| --- | --- |
| `faster`, `SLOWER` | The median changed beyond the noise bound. |
| `~` | The change is within the noise bound. |
| `BROKEN` | The query failed or returned wrong results in the new run only. |
| `fixed`, `failing` | It failed in the base run only, or in both. |
| `missing` | Only one of the runs ran it. |

The sums of medians cover the queries that succeeded in both runs, and the
report says how many those are. `--fail-on-regression` exits with an error
when a query is `SLOWER` or `BROKEN`. The JSON output has the same
comparison with every query's spreads.

### Regression workflow

Compare runs only when they used the same host, node count, settings,
fixture and options; only the engine revision should differ.

1. **While developing:** scale factor 1 on one node, before and after the
   change: `--modes single,auto,streaming --verify official --warmups 1
   --iterations 5`, then `compare`.
2. **Changes to scans, joins, aggregation, spill, exchanges or scheduling:**
   scale factor 10 on a local pool of two processes (`local_pool.py`), in
   `single`, `streaming` and `scales` with `--verify answers:<dir>` and DuckDB's
   SF10 answers, then `compare`.
3. **Acceptance:** scale factor 100, all 22 queries in every mode on one,
   two and four nodes, verified against the SF100 answers: a cold run
   (`--label cold --iterations 1`, on fresh servers with the fixture's files
   out of the page cache), at least three warm runs (`--label warm
   --iterations 3`), and a run of four concurrent streams (`--label streams4
   --streams 4`). Then `compare` against the last accepted run of the same
   setup. `compare` matches runs by label and mode, so give runs that should
   be compared the same label, and runs that should not (cold and warm)
   different ones.

### Comparing exchange codecs

Run each codec against the same server processes, one `run` per codec with
its own `--out` and `--summary`, the same `--label`, modes and `--verify
answers:<dir>`, and `--exchange-compression` set to `none`, `lz4` or `zstd`.
Alternate the order between repetitions (`none, lz4, zstd`, then `zstd, lz4,
none`) so that drift on the host does not favour one codec, then `compare`
the samples files pairwise. Each sample's `stats.exchange` has what the
exchanges cost:
- bytes received on the wire, and the same with compressed buffers at their
  decoded length;
- time spent encoding (compression included) and decoding (decompression
  included);
- time waiting to send, and waiting to receive the first and every later
  message.

The summaries give a spread of each per query. The times are sums over
connections and streams, not wall time, and LZ4's decode time includes a
validation pass that Zstandard's does not (see the SQL guide's query pools
section).

Investigate every `SLOWER` and `BROKEN` query, even when the sum of medians
improved. A wide spread hides changes: when the bound is far above 5%,
rerun with more iterations, check the host for other load
(`query_resources.py` reports it per query run), and compare again before
deciding.

## Calibrating routing

`auto` compares each query's estimated time on a reference node with its
thresholds (see [Running SQL](sql.md#query-pools)). Every query's metadata
reports where that estimate goes, `execution.estimate.breakdown` (seconds
of scan, compute, serial work, spill, exchange, stages and output), next to
the measured `stats.execution_ms`, so runs measure how far the reference
is from the nodes that ran them:

```text
lance-context-tpch calibrate runs/sf100/samples.jsonl \
    --profile profile.json --report calibration.json
```

`calibrate` takes the median measured execution time of every query in every
run and mode (successful, verified, measured runs only) and fits one
multiplier per part of the estimate, so that the scaled parts add up to the
measured times: it minimizes the squared logarithms of predicted over
measured time, with a pull of each multiplier toward 1 (`--ridge`, 0.1 by
default) that keeps parts few queries exercise near the reference.
Exchanges and stage overheads are fitted separately for streaming (network,
starting stages) and staged execution (intermediate storage, committing
stages), from runs in those modes. It prints the multipliers, how well the
runs' own estimates, the fitted ones, and fits that leave each query out
predict the measured times (the median and largest factor between predicted
and measured time, and the share within a factor of two), and every
query's times.

The profile is the reference node with each throughput divided by its
part's multiplier, each stage overhead multiplied by its own, and the cores
scaled by the serial multiplier over the compute one (how much slower one
core is than all of them); operator weights keep their values, since whole
query times cannot tell operators apart. `SQL_COST_PROFILE=profile.json`
makes nodes estimate with it. Pass the profile the runs used as `--base` when
they did not use the default. Calibrate on the hardware and storage the
nodes use, with the queries they run: a profile fitted to local disks
overestimates object storage throughput.

A multiplier also absorbs the estimates' own errors in its part. Far below
1 for a part that measured runs rarely do, such as spill, it says that the
estimates expect more of that work than runs do (here, operator state above
what the queries held), not that the hardware does it that fast; the
held-out accuracy is the measure of how well the profile predicts queries
it was not fitted to.
