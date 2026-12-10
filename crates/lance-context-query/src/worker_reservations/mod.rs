//! Worker-issued reservations for a streaming query's complete live pipeline.
//!
//! An unused reservation owns real task permits. Registration transfers one
//! permit to the task's coordinator stream, so releasing or expiring a lease
//! never frees capacity still used by a running task. A bounded, monotonic
//! lease reclaims unused permits when the owner disappears. A renewal of a
//! lease that expired or was released is refused as `Unavailable` marked
//! with [`RESERVATION_ENDED_HEADER`], so that the owner can tell this answer
//! apart from a renewal that did not reach the worker.

mod admission;
mod transport;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use crate::pool_registration::{unavailable, RegistrationGate};
use futures::future::{BoxFuture, Shared};
use futures::FutureExt;
use tokio::sync::Semaphore;
use tonic::Status;
use uuid::Uuid;

pub(crate) use admission::CapacityPermit;
use admission::TaskQueue;
pub(crate) use transport::{reservation_call, ProstCodec, ReservationServer};

pub(crate) const RESERVATION_HEADER: &str = "x-lance-query-reservation";
/// Marks the worker's own answer that the reservation a call names no longer
/// exists: its lease expired or was released. A call that did not reach the
/// worker, or did not end in time, never carries it, and neither does the
/// answer of a worker built before it (which the owner then treats as such a
/// call).
pub(crate) const RESERVATION_ENDED_HEADER: &str = "x-lance-query-reservation-ended";
pub(crate) const QUERY_ID_HEADER: &str = "x-datafusion-distributed-config-lance_query.query_id";
pub(crate) const MAX_QUEUE_WAIT: Duration = Duration::from_secs(300);

#[derive(Clone, PartialEq, prost::Message)]
pub(crate) struct ReservationRequest {
    #[prost(enumeration = "Operation", tag = "1")]
    pub operation: i32,
    #[prost(string, tag = "2")]
    pub request_id: String,
    #[prost(string, tag = "3")]
    pub query_id: String,
    #[prost(uint32, tag = "4")]
    pub slots: u32,
    #[prost(string, tag = "5")]
    pub token: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, prost::Enumeration)]
#[repr(i32)]
pub(crate) enum Operation {
    Reserve = 0,
    Renew = 1,
    Release = 2,
}

#[derive(Clone, PartialEq, prost::Message)]
pub(crate) struct ReservationReply {
    #[prost(string, tag = "1")]
    pub token: String,
    #[prost(uint64, tag = "2")]
    pub lease_millis: u64,
}

struct Reservation {
    request_id: Uuid,
    query_id: String,
    slots: u32,
    unused: CapacityPermit,
    expires_at: Instant,
}

type PendingFuture = Shared<BoxFuture<'static, Result<ReservationReply, Status>>>;

struct Pending {
    generation: Uuid,
    query_id: String,
    slots: u32,
    future: Weak<PendingFuture>,
}

#[derive(Default)]
struct State {
    entries: HashMap<Uuid, Reservation>,
    pending: HashMap<Uuid, Pending>,
}

/// Removes an abandoned pending request, without removing a later request
/// that reused its ID after cancellation. The map holds only a weak future.
struct PendingRequest {
    worker: Weak<WorkerReservations>,
    request_id: Uuid,
    generation: Uuid,
}

impl Drop for PendingRequest {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.upgrade() {
            let mut state = worker.state();
            if state
                .pending
                .get(&self.request_id)
                .is_some_and(|pending| pending.generation == self.generation)
            {
                state.pending.remove(&self.request_id);
            }
        }
    }
}

/// Worker-issued leases and the shared bounded FIFO for all worker capacity.
pub(crate) struct WorkerReservations {
    queue: Arc<TaskQueue>,
    // Duplicate RPC observers have their own bound; sharing a pending request
    // must not allow an unbounded number of open calls with the same ID.
    callers: Arc<Semaphore>,
    max_tasks: usize,
    max_entries: usize,
    lease: Duration,
    draining: Arc<AtomicBool>,
    registration: Option<RegistrationGate>,
    state: Mutex<State>,
}

impl WorkerReservations {
    pub fn new(
        tasks: Arc<Semaphore>,
        max_tasks: usize,
        lease: Duration,
        draining: Arc<AtomicBool>,
        max_queued: usize,
        max_wait: Duration,
    ) -> Self {
        Self {
            queue: TaskQueue::new(tasks, max_tasks, max_queued, max_wait),
            callers: Arc::new(Semaphore::new(max_queued.max(1))),
            max_tasks,
            max_entries: max_tasks.saturating_add(max_queued),
            lease,
            draining,
            registration: None,
            state: Mutex::new(State::default()),
        }
    }

    pub(crate) fn with_registration(mut self, registration: Option<RegistrationGate>) -> Self {
        self.registration = registration;
        self
    }

    async fn admitted_while_registered(
        &self,
        waiting: impl std::future::Future<Output = Result<CapacityPermit, Status>>,
    ) -> Result<CapacityPermit, Status> {
        match &self.registration {
            None => waiting.await,
            Some(gate) => {
                gate.check()?;
                let permit = tokio::select! {
                    biased;
                    _ = gate.unavailable() => return Err(unavailable()),
                    result = waiting => result?,
                };
                gate.check()?;
                Ok(permit)
            }
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn expire_at(entries: &mut HashMap<Uuid, Reservation>, now: Instant) {
        entries.retain(|_, entry| entry.expires_at > now);
    }

    pub fn expire(&self) {
        Self::expire_at(&mut self.state().entries, Instant::now());
        self.queue.expire();
    }

    pub fn reap_interval(&self) -> Duration {
        (self.lease / 3).clamp(Duration::from_millis(10), Duration::from_secs(1))
    }

    /// Already-issued leases may renew and register their remaining tasks.
    /// Queued and future work is refused when drain begins.
    pub fn drain(&self) {
        let _state = self.state();
        self.draining.store(true, Ordering::SeqCst);
        self.queue.close();
    }

    pub fn snapshot(&self) -> (usize, usize) {
        let mut state = self.state();
        Self::expire_at(&mut state.entries, Instant::now());
        (
            state.entries.len(),
            state
                .entries
                .values()
                .map(|entry| entry.unused.num_permits())
                .sum(),
        )
    }

    pub fn queue_snapshot(&self) -> (usize, usize, u64) {
        self.queue.snapshot()
    }

    pub async fn admit_task(&self) -> Result<CapacityPermit, Status> {
        self.admitted_while_registered(self.queue.acquire(1)?.wait())
            .await
    }

    pub async fn request(
        self: &Arc<Self>,
        request: ReservationRequest,
    ) -> Result<ReservationReply, Status> {
        let operation = Operation::try_from(request.operation)
            .map_err(|_| Status::invalid_argument("unknown reservation operation"))?;
        if operation == Operation::Reserve {
            return self.reserve(request).await;
        }
        let mut state = self.state();
        let now = Instant::now();
        Self::expire_at(&mut state.entries, now);
        match operation {
            Operation::Reserve => unreachable!("reserve is handled before taking the control lock"),
            Operation::Renew => {
                let token = parse_id(&request.token)?;
                let entry = state.entries.get_mut(&token).ok_or_else(expired)?;
                if entry.query_id != request.query_id {
                    return Err(Status::failed_precondition(
                        "reservation belongs to another query",
                    ));
                }
                entry.expires_at = now + self.lease;
                Ok(reply(token, self.lease))
            }
            Operation::Release => {
                let token = parse_id(&request.token)?;
                if let Some(entry) = state.entries.get(&token) {
                    if entry.query_id != request.query_id {
                        return Err(Status::failed_precondition(
                            "reservation belongs to another query",
                        ));
                    }
                    state.entries.remove(&token);
                }
                Ok(ReservationReply::default())
            }
        }
    }

    async fn reserve(
        self: &Arc<Self>,
        request: ReservationRequest,
    ) -> Result<ReservationReply, Status> {
        let request_id = parse_id(&request.request_id)?;
        if request.query_id.is_empty() || request.query_id.len() > 512 || request.slots == 0 {
            return Err(Status::invalid_argument(
                "invalid pipeline reservation request",
            ));
        }
        let (future, _caller) = {
            let mut state = self.state();
            let now = Instant::now();
            Self::expire_at(&mut state.entries, now);
            if let Some((token, entry)) = state
                .entries
                .iter()
                .find(|(_, entry)| entry.request_id == request_id)
            {
                if entry.query_id != request.query_id || entry.slots != request.slots {
                    return Err(Status::failed_precondition(
                        "a reservation request id cannot change its query or slots",
                    ));
                }
                return Ok(reply(
                    *token,
                    entry.expires_at.saturating_duration_since(now),
                ));
            }
            if self.draining.load(Ordering::SeqCst) {
                return Err(Status::unavailable("the worker is draining"));
            }
            if let Some(gate) = &self.registration {
                gate.check()?;
            }
            let caller = Arc::clone(&self.callers)
                .try_acquire_owned()
                .map_err(|_| no_capacity())?;
            let pending = state
                .pending
                .get(&request_id)
                .map(|pending| {
                    if pending.query_id != request.query_id || pending.slots != request.slots {
                        return Err(Status::failed_precondition(
                            "a reservation request id cannot change its query or slots",
                        ));
                    }
                    Ok(pending.future.upgrade())
                })
                .transpose()?
                .flatten();
            let future = if let Some(pending) = pending {
                pending
            } else {
                if state.entries.len() + state.pending.len() >= self.max_entries
                    || request.slots as usize > self.max_tasks
                {
                    return Err(no_capacity());
                }
                let waiting = self.queue.acquire(request.slots)?;
                let generation = Uuid::new_v4();
                let leave = PendingRequest {
                    worker: Arc::downgrade(self),
                    request_id,
                    generation,
                };
                let worker = Arc::clone(self);
                let query_id = request.query_id.clone();
                let slots = request.slots;
                let future = Arc::new(
                    async move {
                        let _leave = leave;
                        let unused = worker.admitted_while_registered(waiting.wait()).await?;
                        let mut state = worker.state();
                        if worker.draining.load(Ordering::SeqCst) {
                            return Err(Status::unavailable("the worker is draining"));
                        }
                        let token = Uuid::new_v4();
                        state.entries.insert(
                            token,
                            Reservation {
                                request_id,
                                query_id,
                                slots,
                                unused,
                                expires_at: Instant::now() + worker.lease,
                            },
                        );
                        Ok(reply(token, worker.lease))
                    }
                    .boxed()
                    .shared(),
                );
                state.pending.insert(
                    request_id,
                    Pending {
                        generation,
                        query_id: request.query_id,
                        slots: request.slots,
                        future: Arc::downgrade(&future),
                    },
                );
                future
            };
            (future, caller)
        };
        future.as_ref().clone().await
    }

    pub fn claim(&self, token: &str, query_id: Option<&str>) -> Result<CapacityPermit, Status> {
        let token = parse_id(token)?;
        let mut state = self.state();
        Self::expire_at(&mut state.entries, Instant::now());
        let entry = state.entries.get_mut(&token).ok_or_else(expired)?;
        if query_id != Some(entry.query_id.as_str()) {
            return Err(Status::failed_precondition(
                "reservation belongs to another query",
            ));
        }
        entry.unused.split(1).ok_or_else(|| {
            Status::resource_exhausted("the pipeline has already claimed all its reserved slots")
        })
    }
}

fn parse_id(value: &str) -> Result<Uuid, Status> {
    Uuid::parse_str(value)
        .ok()
        .filter(|id| !id.is_nil())
        .ok_or_else(|| Status::invalid_argument("invalid reservation identity"))
}

fn reply(token: Uuid, lease: Duration) -> ReservationReply {
    ReservationReply {
        token: token.to_string(),
        lease_millis: u64::try_from(lease.as_millis()).unwrap_or(u64::MAX),
    }
}

fn no_capacity() -> Status {
    Status::resource_exhausted("the worker cannot reserve the requested pipeline task slots")
}

fn expired() -> Status {
    let mut status = Status::unavailable("the pipeline reservation expired or was released");
    status.metadata_mut().insert(
        RESERVATION_ENDED_HEADER,
        tonic::metadata::MetadataValue::from_static("1"),
    );
    status
}

/// Whether a reservation call's error is the worker's answer that the
/// reservation expired or was released (see [`RESERVATION_ENDED_HEADER`]).
pub(crate) fn reservation_ended(status: &Status) -> bool {
    status.code() == tonic::Code::Unavailable
        && status.metadata().contains_key(RESERVATION_ENDED_HEADER)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn worker(slots: usize) -> Arc<WorkerReservations> {
        queuing_worker(slots, 0)
    }

    fn queuing_worker(slots: usize, queued: usize) -> Arc<WorkerReservations> {
        Arc::new(WorkerReservations::new(
            Arc::new(Semaphore::new(slots)),
            slots,
            Duration::from_secs(15),
            Arc::new(AtomicBool::new(false)),
            queued,
            Duration::from_secs(1),
        ))
    }

    fn reserve(slots: u32) -> ReservationRequest {
        ReservationRequest {
            operation: Operation::Reserve as i32,
            request_id: Uuid::new_v4().to_string(),
            query_id: "query-a".to_string(),
            slots,
            ..Default::default()
        }
    }

    fn control(operation: Operation, token: &str) -> ReservationRequest {
        ReservationRequest {
            operation: operation as i32,
            query_id: "query-a".to_string(),
            token: token.to_string(),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn registration_expiry_reclaims_waiters_but_keeps_existing_pipeline_leases() {
        let gate = RegistrationGate::new();
        let worker = Arc::new(
            WorkerReservations::new(
                Arc::new(Semaphore::new(2)),
                2,
                Duration::from_secs(15),
                Arc::new(AtomicBool::new(false)),
                4,
                Duration::from_secs(5),
            )
            .with_registration(Some(gate.clone())),
        );
        assert_eq!(
            worker.request(reserve(2)).await.unwrap_err().code(),
            tonic::Code::Unavailable
        );
        gate.refresh(Instant::now() + Duration::from_secs(10), "test-membership");
        let granted = worker.request(reserve(2)).await.unwrap();
        let queued_worker = Arc::clone(&worker);
        let reservation = tokio::spawn(async move { queued_worker.request(reserve(2)).await });
        let queued_worker = Arc::clone(&worker);
        let task = tokio::spawn(async move { queued_worker.admit_task().await });
        tokio::time::timeout(Duration::from_secs(2), async {
            while worker.queue_snapshot().0 != 2 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        // No driver runs to enforce this monotonic deadline.
        gate.refresh(
            Instant::now() + Duration::from_millis(50),
            "test-membership",
        );
        let rejected = tokio::time::timeout(Duration::from_secs(2), reservation)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert_eq!(rejected.code(), tonic::Code::Unavailable);
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), task)
                .await
                .unwrap()
                .unwrap()
                .err()
                .unwrap()
                .code(),
            tonic::Code::Unavailable
        );
        assert_eq!(worker.queue_snapshot().0, 0);
        assert_eq!(worker.snapshot(), (1, 2));
        worker
            .request(control(Operation::Renew, &granted.token))
            .await
            .unwrap();
        let running = worker.claim(&granted.token, Some("query-a")).unwrap();
        worker
            .request(control(Operation::Release, &granted.token))
            .await
            .unwrap();
        assert_eq!(worker.queue.available(), 1);
        drop(running);
        assert_eq!(worker.queue.available(), 2);
        gate.refresh(Instant::now() + Duration::from_secs(1), "test-membership");
        assert!(worker.admit_task().await.is_ok());
    }

    #[tokio::test]
    async fn reservations_use_real_capacity_and_duplicate_requests_are_idempotent() {
        let worker = worker(3);
        let request = reserve(2);
        let first = worker.request(request.clone()).await.unwrap();
        let repeated = worker.request(request.clone()).await.unwrap();
        assert_eq!(first.token, repeated.token);
        assert_eq!(worker.queue.available(), 1);
        assert_eq!(
            worker.request(reserve(2)).await.unwrap_err().code(),
            tonic::Code::ResourceExhausted
        );
        let mut changed = request;
        changed.slots = 1;
        assert_eq!(
            worker.request(changed).await.unwrap_err().code(),
            tonic::Code::FailedPrecondition
        );
        assert_eq!(worker.snapshot(), (1, 2));
    }

    #[tokio::test]
    async fn claims_are_query_bound_and_release_does_not_free_running_tasks() {
        let worker = worker(2);
        let token = worker.request(reserve(2)).await.unwrap().token;
        assert!(worker.claim(&token, Some("another-query")).is_err());
        let task = worker.claim(&token, Some("query-a")).unwrap();
        assert_eq!(worker.snapshot(), (1, 1));
        worker
            .request(control(Operation::Release, &token))
            .await
            .unwrap();
        worker
            .request(control(Operation::Release, &token))
            .await
            .unwrap();
        assert_eq!(worker.queue.available(), 1);
        assert!(worker.claim(&token, Some("query-a")).is_err());
        assert!(reservation_ended(
            &worker
                .request(control(Operation::Renew, &token))
                .await
                .unwrap_err()
        ));
        drop(task);
        assert_eq!(worker.queue.available(), 2);
    }

    #[tokio::test]
    async fn expiry_reclaims_only_unused_slots_and_stale_tokens_cannot_return() {
        let worker = worker(2);
        let token = worker.request(reserve(2)).await.unwrap().token;
        let task = worker.claim(&token, Some("query-a")).unwrap();
        WorkerReservations::expire_at(&mut worker.state().entries, Instant::now() + worker.lease);
        assert_eq!(worker.queue.available(), 1);
        assert!(reservation_ended(
            &worker
                .request(control(Operation::Renew, &token))
                .await
                .unwrap_err()
        ));
        let replacement = worker.request(reserve(1)).await.unwrap();
        assert_ne!(token, replacement.token);
        worker
            .request(control(Operation::Release, &token))
            .await
            .unwrap();
        assert_eq!(worker.queue.available(), 0);
        drop(task);
        assert_eq!(worker.queue.available(), 1);
    }

    #[tokio::test]
    async fn drain_preserves_accepted_pipelines_and_refuses_new_reservations() {
        let worker = worker(2);
        let token = worker.request(reserve(1)).await.unwrap().token;
        worker.drain();
        assert_eq!(
            worker.request(reserve(1)).await.unwrap_err().code(),
            tonic::Code::Unavailable
        );
        worker
            .request(control(Operation::Renew, &token))
            .await
            .unwrap();
        let task = worker.claim(&token, Some("query-a")).unwrap();
        assert!(worker.claim(&token, Some("query-a")).is_err());
        worker
            .request(control(Operation::Release, &token))
            .await
            .unwrap();
        drop(task);
        assert_eq!(worker.queue.available(), 2);
    }

    #[tokio::test]
    async fn duplicate_waiters_share_one_allocation_and_survive_one_cancelled_call() {
        let worker = queuing_worker(2, 4);
        let occupied = worker.request(reserve(2)).await.unwrap();
        let request = reserve(2);
        let mut first = Box::pin(worker.request(request.clone()));
        let mut duplicate = Box::pin(worker.request(request.clone()));
        assert!(futures::poll!(&mut first).is_pending());
        assert!(futures::poll!(&mut duplicate).is_pending());
        assert_eq!(worker.queue_snapshot().0, 1);
        assert_eq!(worker.state().pending.len(), 1);
        let mut changed = request.clone();
        changed.slots = 1;
        assert_eq!(
            worker.request(changed).await.unwrap_err().code(),
            tonic::Code::FailedPrecondition
        );
        drop(first);
        assert_eq!(worker.queue_snapshot().0, 1);
        worker
            .request(control(Operation::Release, &occupied.token))
            .await
            .unwrap();
        let reply = duplicate.await.unwrap();
        assert_eq!(worker.request(request).await.unwrap().token, reply.token);
        assert_eq!(worker.snapshot(), (1, 2));
        assert_eq!(worker.queue.available(), 0);
        assert!(worker.state().pending.is_empty());
        worker
            .request(control(Operation::Release, &reply.token))
            .await
            .unwrap();
        assert_eq!(worker.queue.available(), 2);
    }

    #[tokio::test]
    async fn abandoning_all_duplicate_calls_removes_the_queue_position_and_request_identity() {
        let worker = queuing_worker(1, 4);
        let occupied = worker.request(reserve(1)).await.unwrap();
        let request = reserve(1);
        let mut first = Box::pin(worker.request(request.clone()));
        let mut duplicate = Box::pin(worker.request(request.clone()));
        assert!(futures::poll!(&mut first).is_pending());
        assert!(futures::poll!(&mut duplicate).is_pending());
        drop(first);
        drop(duplicate);
        assert_eq!(worker.queue_snapshot().0, 0);
        assert!(worker.state().pending.is_empty());
        let mut retry = Box::pin(worker.request(request));
        assert!(futures::poll!(&mut retry).is_pending());
        worker
            .request(control(Operation::Release, &occupied.token))
            .await
            .unwrap();
        let reply = retry.await.unwrap();
        assert_eq!(worker.snapshot(), (1, 1));
        worker
            .request(control(Operation::Release, &reply.token))
            .await
            .unwrap();
        assert_eq!(worker.queue.available(), 1);
    }

    #[tokio::test]
    async fn duplicate_observers_are_bounded_without_blocking_lease_control() {
        let worker = queuing_worker(1, 2);
        let occupied = worker.request(reserve(1)).await.unwrap();
        let request = reserve(1);
        let mut first = Box::pin(worker.request(request.clone()));
        let mut second = Box::pin(worker.request(request.clone()));
        assert!(futures::poll!(&mut first).is_pending());
        assert!(futures::poll!(&mut second).is_pending());
        assert_eq!(
            worker.request(request).await.unwrap_err().code(),
            tonic::Code::ResourceExhausted
        );
        assert_eq!(worker.queue_snapshot().0, 1);
        worker
            .request(control(Operation::Renew, &occupied.token))
            .await
            .unwrap();
        worker.drain();
        assert_eq!(first.await.unwrap_err().code(), tonic::Code::Unavailable);
        assert_eq!(second.await.unwrap_err().code(), tonic::Code::Unavailable);
        assert_eq!(worker.queue_snapshot().0, 0);
        assert_eq!(worker.snapshot(), (1, 1));
        worker
            .request(control(Operation::Release, &occupied.token))
            .await
            .unwrap();
        assert_eq!(worker.queue.available(), 1);
    }

    #[tokio::test]
    async fn staged_tasks_share_fifo_and_cannot_take_a_waiting_pipeline_s_capacity() {
        let worker = queuing_worker(3, 4);
        let occupied = worker.request(reserve(2)).await.unwrap();
        let mut pipeline = Box::pin(worker.request(reserve(3)));
        assert!(futures::poll!(&mut pipeline).is_pending());
        let mut staged = Box::pin(worker.admit_task());
        assert!(futures::poll!(&mut staged).is_pending());
        assert_eq!(worker.queue.available(), 1);
        assert_eq!(worker.queue_snapshot().0, 2);
        assert_eq!(worker.queue_snapshot().1, 4);
        worker
            .request(control(Operation::Release, &occupied.token))
            .await
            .unwrap();
        let admitted = pipeline.await.unwrap();
        assert!(futures::poll!(&mut staged).is_pending());
        let running = worker.claim(&admitted.token, Some("query-a")).unwrap();
        worker
            .request(control(Operation::Release, &admitted.token))
            .await
            .unwrap();
        let staged = staged.await.unwrap();
        assert_eq!(worker.queue.available(), 1);
        drop((running, staged));
        assert_eq!(worker.queue.available(), 3);
    }
}
