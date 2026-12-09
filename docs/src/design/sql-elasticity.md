# SQL pool elasticity

Status: design and decision. The SQL engine's issue (#1123) asks for elastic
placement and maintenance: pressure-guided capacity, storage- and
cache-aware placement, and graceful scale-in honoring streaming dependencies
and staged durability. A drain gives graceful scale-in. The engine adds no
members, places no task by locality and moves no running task, and should
not until the conditions below hold. No measurement covers scaling: this
project's pools are processes on one host, which test distribution, not
multi-node performance ([Measuring](../guide/sql-tpch.md#measuring)).

## Today

### Membership

A static pool (`SQL_POOL` lists every member) is fixed when the process
starts (`NodePool::new`). With leased registration (`SQL_POOL_REGISTRY`), a
process configures only itself and joins through etcd (`EtcdWorkerRegistry`,
`crates/lance-context-server/src/sql_registry.rs`): one record under a
lease of `SQL_REGISTRATION_LEASE_SECONDS` (30 s), renewed with a complete
membership read every 2 s (`NodePool::register_forever`) and revoked when the
process stops. A failed refresh makes the node `unavailable`.

Every member probes every member's worker, itself included, every 5 s with a
2 s timeout (`NodePool::probe`). Tasks go only to `ready` members: a
heartbeat younger than 7 s from the same protocol and registered process
and, with registration, from a worker that has seen the current membership.
Other states are `unknown`, `synchronizing`, `incompatible`, `draining` and
`unreachable` (`MemberState`, `crates/lance-context-query/src/pool.rs`).

### Placement

- **Streaming.** When a query starts, after owner admission,
  `PipelineAdmission::acquire` (`src/service/pipeline.rs`) places each stage
  round-robin over the ready members, one member further per stage,
  preferring free slots in their last heartbeat (a one-task stage prefers
  the owner), and reserves every share before any task registers. Tasks
  stay pinned to their worker process.
- **Staged.** `Coordinator::place` (`src/scales/coordinator.rs`) places each
  attempt when it starts, round-robin over the members ready then, avoiding
  those the task failed on while others are ready.
- **Sizing.** Planning caps stage tasks (`SQL_STAGE_MAX_TASKS`; `0`: one per
  ready member, via `PoolResolver::get_urls`); a staged query fixes its
  concurrency when it starts (`SQL_SCALES_MAX_RUNNING_TASKS`; `0`: one per
  ready member, `ScalesExec::execute`). `auto` divides estimated work among
  ready members, and with fewer than two runs on the owner alone (`route`).

### Drain

On SIGTERM the server's `main` calls `QueryService::drain`
(`SQL_DRAIN_TIMEOUT_MS`, 20 s). The node refuses new queries
(`503 shutting_down`; the ready endpoint answers `503`) and serves open
results. Its worker tells probes it is draining, so owners place nothing new
on it after their next probe, and refuses new reservations and unreserved
tasks while accepted pipelines renew and register their remaining tasks
(`WorkerReservations::drain`). It stops once no query is open, no task runs
or is reserved and ended staged queries' intermediate outputs are removed
(`pending_removals`), or at the deadline, cancelling the rest with
`shutting_down` (`QueryService::shutdown`), and releases any lease.

### A member that leaves mid-query

| The member | `single` | `streaming` | `scales` |
|---|---|---|---|
| owns the query, drains | runs until done or the drain deadline, then `shutting_down` | same | same; outputs removed before it stops, or swept later |
| owns the query, dies | `owner_unreachable` (502), `owner_lost` (410) once restarted; nothing re-runs | same | same; outputs swept after `SQL_SCALES_RETENTION_SECONDS` |
| runs another owner's tasks, drains | — | accepted pipelines go on; tasks still running when it stops end, and the query fails | new attempts are refused and retried elsewhere; running ones finish or are retried |
| runs another owner's tasks, dies | — | the query fails (`execution_failed` or `internal`) | the attempt is retried elsewhere, within `SQL_SCALES_TASK_ATTEMPTS` |

### Load signals

| Signal | Where | Shows |
|---|---|---|
| `sql_queued_queries{class}`, `sql_running_queries`, `sql_rejected_total{code="overloaded"}` | `/metrics` | the owner's admission queue, running queries, submissions refused at its open or queued query limits |
| `stats.queued_ms` | each query | wait for owner admission and streaming pipeline slots |
| `sql_admitted_memory_bytes`; `sql_memory_reserved_bytes`, `sql_memory_limit_bytes`, `sql_memory_reservation_refusals_total` (by `pool`) | `/metrics` | admission's memory budget; the node's memory pools |
| `sql_worker_running_tasks`, `sql_worker_tasks_total{outcome}`, `sql_task_retries_total` | `/metrics` | tasks the worker runs for any member and refuses; staged retries |
| `sql_worker_queued_requests`, `sql_worker_queued_task_slots`, `sql_worker_queue_wait_seconds`, `sql_worker_unserved_requests_total{reason}` | `/metrics` | the worker's capacity queue: waiting requests and the slots they ask for, the wait of each granted request, requests that left unserved |
| `worker.queued_requests`, `queued_task_slots`, `queue_wait_millis`, `reserved_tasks` | `GET /api/v1/sql/pool` | the same queue, and the reserved task slots not yet in use |
| `members[].state`, `task_slots`, `available_slots`; `sql_pool_ready_members` | pool endpoint; `/metrics` | membership, free slots at the last heartbeat |

## Gaps

- **A membership change empties every ready set.** On a new membership
  fingerprint (a join, a restart, a released or expired lease),
  `NodePool::apply_registration` clears every probe: a member places nothing
  until its next probe, then nothing on members whose workers have not seen
  the change (`synchronizing`), for a probe interval or two. Meanwhile
  `auto` runs new queries on their owner alone; explicit `streaming` and
  `scales` queries, and running staged queries that start an attempt, fail
  with `resources_exhausted`, because `Coordinator::run_task` returns
  `Coordinator::place`'s error rather than retrying. The reset is deliberate
  (a worker must know a member before a graph names it:
  `registered_process_protocol_and_membership_must_match_the_actual_worker`);
  failing running queries is not. Static pools have no reset.
- **Owners learn of a drain at their next probe.** Meanwhile a streaming
  query reserving slots on the draining member fails (`execution_failed`:
  `worker capacity reservation failed: the worker is draining`) and is not
  placed again; staged attempts are retried elsewhere.
- **New members do not speed up running queries:** streaming placement, and
  staged task counts and concurrency, are fixed once a query starts.
- **Drains are short; owners are not replaced.** Queries may run for
  `SQL_MAX_TIMEOUT_MS` (6 h); those a member owns at its drain deadline are
  cancelled ([owner recovery](sql-owner-recovery.md) is not implemented).
  Open queries, unread finished ones included, are not exported.
- **Static pools cannot grow** past the members they list.

## Decisions

### Pressure-guided capacity: not now

Considered: the engine adding or removing members from queue and resource
pressure, or publishing a recommended member count. The engine starts no
processes; what does (a Kubernetes autoscaler, an instance group) has its own
policy and reads metrics. Each owner sees only its own queue and worker, so
a pool-wide count needs the aggregation an autoscaler already does, and a
recommended count needs a measured model of what one member adds, which
does not exist.

**Decision:** leave capacity to an external autoscaler on the signals above.
Before relying on one, close the first two gaps (a staged attempt waits for
a ready member within its deadline; a refused streaming pipeline is placed
again). The worker queue is on `/metrics` since #1289. Revisit when pools
span hosts, measured runs show how queue time and throughput change with
members, and autoscalers on these metrics are seen to misjudge capacity.

### Storage- and cache-aware placement: not now

Considered: running scan tasks where their data is local, and staged tasks
where cached stage outputs are. All members read tables from the same
`--data-dir` through Lance (a shared directory or an object store) and
staged outputs from the same `SQL_SCALES_STORAGE`: a task reads the same
bytes from the same store wherever it runs, and scan assignment
(`split_for_tasks_with_work_targets`) balances work without locations. The
stage cache is per owner, but its entries live in that shared storage for
any worker to read, so task placement does not change hits; owner choice
does, and a member owns the queries it receives. Placement could exploit
per-process Lance index and metadata caches, a host's page cache or
nearness to the store. Processes on one host share the page cache, disk and
network, so data locality cannot be measured here; per-process cache effects
could be, and have not been. Affinity also concentrates load.

**Decision:** keep round-robin. Revisit when members run on separate hosts
with node-local state (local disks or caches, zone-local stores) and
measurements there show cold per-node caches or remote reads costing a
material share of scan time that affinity would save without lengthening
worker queues. If stage cache `hits` stay low against `builds` because equal
queries reach different owners, route those queries to one owner first.

### Rebalancing running work: not now

Considered: moving running tasks onto joining members or off loaded ones.
Streaming tasks are pinned to a process and reserved as one pipeline; a live
exchange cannot resume elsewhere, and broken required streams fail
explicitly. Staged work already moves between attempts: each is placed on
the members ready when it starts and writes its own paths, and committed
outputs are read by any member. Moving a running attempt discards its work.

**Decision:** new placements use new members; nothing running moves.
Revisit when staged tasks run for minutes and scale-out leaves measured
capacity idle on a multi-host pool; first resolve automatic staged
concurrency per stage instead of per query. Re-running a slow attempt
elsewhere is speculative execution, a separate decision (the `duplicate`
fault drill already commits the first of two attempts, `first_success`).

## Operating a changing pool today

- Use leased registration for a pool that changes size: a static pool runs
  at most the members `SQL_POOL` lists, changed only by restarting them all.
- Scale out on owner queues (`sql_queued_queries`, `overloaded` rejections,
  `queued_ms`) and worker queues (`queued_requests`, `queue_wait_millis`,
  rejected tasks, memory refusals). Admission is per owner, so send new
  submissions to a new member once it is ready.
- Scale in a member with no running or queued queries and no running or
  reserved tasks: SIGTERM, with `SQL_DRAIN_TIMEOUT_MS` covering what it
  should finish, and a grace period above that plus 10 s (lease, history).
- Until the readiness reset is fixed, change membership while no staged
  query runs, or resubmit those that fail with `resources_exhausted`.

## Tests

- Drain: `a_draining_member_finishes_its_queries_and_gets_no_new_tasks`,
  `a_drain_waits_for_the_removal_of_ended_staged_queries` (query crate
  `tests/pool.rs`), `a_drain_ends_once_no_query_is_open` (`tests/http.rs`),
  `drain_preserves_accepted_pipelines_and_refuses_new_reservations`
  (`src/worker_reservations/mod.rs`), and across two server processes
  `sigterm_drains_a_member_before_it_stops` (server `tests/sql_pool.rs`).
- Membership:
  `registered_nodes_join_drain_and_restart_without_reconfiguring_their_peers`
  (`tests/pool_registration/mod.rs`), `src/pool_registration_tests.rs`, and
  `registered_processes_join_fence_restart_and_drain` (server
  `tests/sql_pool_registration/mod.rs`; ignored unless run against etcd).
- Member loss: `a_lost_worker_fails_queries_that_need_it`,
  `a_lost_worker_costs_a_staged_query_retries_not_its_result`,
  `owner_loss_is_explicit` (`tests/pool.rs`).

Not covered: a query running across a membership change (these tests start
queries once membership has settled), a running staged query gaining a
member, and any measurement of scaling on several hosts.
