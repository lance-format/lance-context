//! Worker-issued reservations for a streaming query's complete live pipeline.
//!
//! An unused reservation owns real task permits. Registration transfers one
//! permit to the task's coordinator stream, so releasing or expiring a lease
//! never frees capacity still used by a running task. A bounded, monotonic
//! lease reclaims unused permits when the owner disappears.

mod transport;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tonic::Status;
use uuid::Uuid;

pub(crate) use transport::{reservation_call, ReservationServer};

pub(crate) const RESERVATION_HEADER: &str = "x-lance-query-reservation";
// DFD 3.0's config-extension propagation format; the worker session builder
// reads this same value as LanceSessionOptions::query_id.
pub(crate) const QUERY_ID_HEADER: &str = "x-datafusion-distributed-config-lance_query.query_id";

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
    unused: OwnedSemaphorePermit,
    expires_at: Instant,
}

/// A node's bounded reservation table. The semaphore is shared with every
/// admitted worker task, including tasks without a pipeline reservation.
pub(crate) struct WorkerReservations {
    tasks: Arc<Semaphore>,
    max_tasks: usize,
    lease: Duration,
    draining: Arc<AtomicBool>,
    entries: Mutex<HashMap<Uuid, Reservation>>,
}

impl WorkerReservations {
    pub fn new(
        tasks: Arc<Semaphore>,
        max_tasks: usize,
        lease: Duration,
        draining: Arc<AtomicBool>,
    ) -> Self {
        Self {
            tasks,
            max_tasks,
            lease,
            draining,
            entries: Mutex::new(HashMap::new()),
        }
    }

    fn entries(&self) -> MutexGuard<'_, HashMap<Uuid, Reservation>> {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn expire_at(entries: &mut HashMap<Uuid, Reservation>, now: Instant) {
        entries.retain(|_, entry| entry.expires_at > now);
    }

    pub fn expire(&self) {
        Self::expire_at(&mut self.entries(), Instant::now());
    }

    pub fn reap_interval(&self) -> Duration {
        (self.lease / 3).clamp(Duration::from_millis(10), Duration::from_secs(1))
    }

    /// Linearizes draining with new reservations. Already-issued leases may
    /// renew and register their remaining tasks, preserving pipeline progress.
    pub fn drain(&self) {
        let _entries = self.entries();
        self.draining.store(true, Ordering::SeqCst);
    }

    pub fn snapshot(&self) -> (usize, usize) {
        let mut entries = self.entries();
        Self::expire_at(&mut entries, Instant::now());
        (
            entries.len(),
            entries
                .values()
                .map(|entry| entry.unused.num_permits())
                .sum(),
        )
    }

    pub fn request(&self, request: ReservationRequest) -> Result<ReservationReply, Status> {
        let operation = Operation::try_from(request.operation)
            .map_err(|_| Status::invalid_argument("unknown reservation operation"))?;
        let mut entries = self.entries();
        let now = Instant::now();
        Self::expire_at(&mut entries, now);
        match operation {
            Operation::Reserve => {
                let request_id = parse_id(&request.request_id)?;
                if request.query_id.is_empty() || request.query_id.len() > 512 || request.slots == 0
                {
                    return Err(Status::invalid_argument(
                        "invalid pipeline reservation request",
                    ));
                }
                // Retrying a lost reply must not acquire the slots twice.
                if let Some((token, entry)) = entries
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
                // Completed/fully-claimed leases also count toward this bound
                // until released or expired; rapid requests cannot grow state.
                if entries.len() >= self.max_tasks || request.slots as usize > self.max_tasks {
                    return Err(no_capacity());
                }
                let unused = Arc::clone(&self.tasks)
                    .try_acquire_many_owned(request.slots)
                    .map_err(|_| no_capacity())?;
                let token = Uuid::new_v4();
                entries.insert(
                    token,
                    Reservation {
                        request_id,
                        query_id: request.query_id,
                        slots: request.slots,
                        unused,
                        expires_at: now + self.lease,
                    },
                );
                Ok(reply(token, self.lease))
            }
            Operation::Renew => {
                let token = parse_id(&request.token)?;
                let entry = entries.get_mut(&token).ok_or_else(expired)?;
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
                if let Some(entry) = entries.get(&token) {
                    if entry.query_id != request.query_id {
                        return Err(Status::failed_precondition(
                            "reservation belongs to another query",
                        ));
                    }
                    entries.remove(&token);
                }
                // Release is idempotent; a late release never revives a lease.
                Ok(ReservationReply::default())
            }
        }
    }

    pub fn claim(
        &self,
        token: &str,
        query_id: Option<&str>,
    ) -> Result<OwnedSemaphorePermit, Status> {
        let token = parse_id(token)?;
        let mut entries = self.entries();
        Self::expire_at(&mut entries, Instant::now());
        let entry = entries.get_mut(&token).ok_or_else(expired)?;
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
    Status::unavailable("the pipeline reservation expired or was released")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn worker(slots: usize) -> WorkerReservations {
        WorkerReservations::new(
            Arc::new(Semaphore::new(slots)),
            slots,
            Duration::from_secs(15),
            Arc::new(AtomicBool::new(false)),
        )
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

    #[test]
    fn reservations_use_real_capacity_and_duplicate_requests_are_idempotent() {
        let worker = worker(3);
        let request = reserve(2);
        let first = worker.request(request.clone()).unwrap();
        let repeated = worker.request(request.clone()).unwrap();
        assert_eq!(first.token, repeated.token);
        assert_eq!(worker.tasks.available_permits(), 1);
        assert_eq!(
            worker.request(reserve(2)).unwrap_err().code(),
            tonic::Code::ResourceExhausted
        );
        let mut changed = request;
        changed.slots = 1;
        assert_eq!(
            worker.request(changed).unwrap_err().code(),
            tonic::Code::FailedPrecondition
        );
        assert_eq!(worker.snapshot(), (1, 2));
    }

    #[test]
    fn claims_are_query_bound_and_release_does_not_free_running_tasks() {
        let worker = worker(2);
        let token = worker.request(reserve(2)).unwrap().token;
        assert!(worker.claim(&token, Some("another-query")).is_err());
        let task = worker.claim(&token, Some("query-a")).unwrap();
        assert_eq!(worker.snapshot(), (1, 1));
        worker.request(control(Operation::Release, &token)).unwrap();
        worker.request(control(Operation::Release, &token)).unwrap();
        assert_eq!(worker.tasks.available_permits(), 1);
        assert!(worker.claim(&token, Some("query-a")).is_err());
        assert!(worker.request(control(Operation::Renew, &token)).is_err());
        drop(task);
        assert_eq!(worker.tasks.available_permits(), 2);
    }

    #[test]
    fn expiry_reclaims_only_unused_slots_and_stale_tokens_cannot_return() {
        let worker = worker(2);
        let token = worker.request(reserve(2)).unwrap().token;
        let task = worker.claim(&token, Some("query-a")).unwrap();
        WorkerReservations::expire_at(&mut worker.entries(), Instant::now() + worker.lease);
        assert_eq!(worker.tasks.available_permits(), 1);
        assert!(worker.request(control(Operation::Renew, &token)).is_err());
        let replacement = worker.request(reserve(1)).unwrap();
        assert_ne!(token, replacement.token);
        worker.request(control(Operation::Release, &token)).unwrap();
        assert_eq!(worker.tasks.available_permits(), 0);
        drop(task);
        assert_eq!(worker.tasks.available_permits(), 1);
    }

    #[test]
    fn drain_preserves_accepted_pipelines_and_refuses_new_reservations() {
        let worker = worker(2);
        let token = worker.request(reserve(1)).unwrap().token;
        worker.drain();
        assert_eq!(
            worker.request(reserve(1)).unwrap_err().code(),
            tonic::Code::Unavailable
        );
        worker.request(control(Operation::Renew, &token)).unwrap();
        let task = worker.claim(&token, Some("query-a")).unwrap();
        assert!(worker.claim(&token, Some("query-a")).is_err());
        worker.request(control(Operation::Release, &token)).unwrap();
        drop(task);
        assert_eq!(worker.tasks.available_permits(), 2);
    }
}
