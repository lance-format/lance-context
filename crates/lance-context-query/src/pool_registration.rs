//! Optional leased discovery for homogeneous query workers.
//!
//! The registry owns node-name uniqueness and leases, not the table catalog.
//! A complete, bounded snapshot names concrete worker processes. Heartbeats
//! still establish compatibility and capacity before placement. Expired
//! discovery stops new admission; established tasks and reservations may finish.

use std::fmt::Debug;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tokio::sync::watch;
use uuid::Uuid;

use crate::error::{ErrorCode, QueryError};
use crate::pool::PoolMember;

/// One leased incarnation of a logical node. Addresses and identity must
/// remain unchanged for the life of its lease.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerRegistration {
    pub member: PoolMember,
    pub instance_id: Uuid,
    pub version: String,
}

/// A complete registry read. Revisions must be positive and monotonic; the
/// same revision must contain identical records. `valid_until` is a local
/// monotonic deadline no later than the confirmed local registration lease.
/// Measure it from before the lease RPC, never from its delayed response.
#[derive(Debug, Clone)]
pub struct MembershipSnapshot {
    pub revision: u64,
    pub members: Vec<WorkerRegistration>,
    pub valid_until: Instant,
}

/// Adapter for an existing deployment's membership service. Implementations
/// must atomically refuse an occupied logical node name, use expiring leases,
/// return bounded complete reads, and never reacquire a lost lease in the same
/// process. A failed refresh must not extend a prior lease or snapshot.
#[async_trait]
pub trait WorkerRegistry: Debug + Send + Sync {
    /// Register on first use; thereafter confirm the same lease and read the
    /// current membership. The returned snapshot must contain `local` exactly.
    async fn refresh(&self, local: &WorkerRegistration) -> Result<MembershipSnapshot, QueryError>;

    /// Best-effort release of this process's lease only. Dropping the adapter
    /// or losing connectivity must also let that lease expire at the registry.
    async fn unregister(&self, local: &WorkerRegistration) -> Result<(), QueryError>;
}

/// Discovery is opt-in. The initial pool contains only this node's addresses;
/// the registry supplies the rest. Static pools need no registration service.
#[derive(Debug, Clone)]
pub struct RegistrationConfig {
    pub registry: Arc<dyn WorkerRegistry>,
    pub max_members: usize,
    pub refresh_interval: Duration,
    pub request_timeout: Duration,
}

impl RegistrationConfig {
    pub fn new(registry: Arc<dyn WorkerRegistry>) -> Self {
        Self {
            registry,
            max_members: 256,
            refresh_interval: Duration::from_secs(2),
            request_timeout: Duration::from_secs(5),
        }
    }

    pub(crate) fn validate(&self) -> Result<(), QueryError> {
        if !(1..=4096).contains(&self.max_members)
            || self.refresh_interval.is_zero()
            || self.request_timeout.is_zero()
            || self.refresh_interval > Duration::from_secs(30)
            || self.request_timeout > Duration::from_secs(30)
        {
            return Err(QueryError::invalid_request(
                "worker registration needs 1..=4096 members and positive refresh/timeout bounds of at most 30 seconds",
            ));
        }
        Ok(())
    }
}

/// Shared by admission and discovery, so a stopped refresh loop cannot leave
/// a worker accepting new work. Reading the deadline itself enforces expiry.
#[derive(Debug, Clone)]
pub(crate) struct RegistrationGate(watch::Sender<Option<LeaseState>>);

#[derive(Debug, Clone)]
struct LeaseState {
    until: Instant,
    membership: Arc<str>,
}

impl RegistrationGate {
    pub fn new() -> Self {
        Self(watch::channel(None).0)
    }

    pub fn refresh(&self, deadline: Instant, membership: &str) {
        self.0.send_replace(Some(LeaseState {
            until: deadline,
            membership: membership.into(),
        }));
    }

    pub fn membership(&self) -> Option<Arc<str>> {
        self.0
            .borrow()
            .as_ref()
            .filter(|state| state.until > Instant::now())
            .map(|state| Arc::clone(&state.membership))
    }

    pub fn close(&self) {
        self.0.send_replace(None);
    }

    pub fn ready(&self) -> bool {
        self.0
            .borrow()
            .as_ref()
            .is_some_and(|state| state.until > Instant::now())
    }

    pub fn check(&self) -> Result<(), tonic::Status> {
        if self.ready() {
            Ok(())
        } else {
            Err(unavailable())
        }
    }

    /// Pending admissions wake when discovery expires, even if its loop is
    /// hung. A successful renewal moves the deadline without waking callers
    /// as failures.
    pub async fn unavailable(&self) {
        let mut state = self.0.subscribe();
        loop {
            let deadline = state.borrow_and_update().as_ref().map(|state| state.until);
            let Some(deadline) = deadline.filter(|until| *until > Instant::now()) else {
                return;
            };
            tokio::select! {
                _ = tokio::time::sleep_until(deadline.into()) => {},
                result = state.changed() => if result.is_err() { return; },
            }
        }
    }

    pub async fn wait_ready(&self, timeout: Duration) -> Result<(), QueryError> {
        let mut state = self.0.subscribe();
        tokio::time::timeout(timeout, async {
            loop {
                if state
                    .borrow_and_update()
                    .as_ref()
                    .is_some_and(|state| state.until > Instant::now())
                {
                    return Ok(());
                }
                state
                    .changed()
                    .await
                    .map_err(|_| registry_error("worker registration stopped"))?;
            }
        })
        .await
        .map_err(|_| {
            registry_error("worker registration did not become ready before startup timeout")
        })?
    }
}

pub(crate) fn unavailable() -> tonic::Status {
    tonic::Status::unavailable("query worker registration is unavailable or expired")
}

pub(crate) fn registry_error(message: impl Into<String>) -> QueryError {
    QueryError::new(ErrorCode::PoolUnavailable, message)
}

/// Registration diagnostics, independent of worker heartbeat/capacity state.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegistrationStatus {
    pub ready: bool,
    pub revision: Option<u64>,
    pub membership_id: Option<String>,
    pub max_members: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}
