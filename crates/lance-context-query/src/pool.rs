//! The pool of homogeneous query nodes.
//!
//! Membership is either a configured list or an opt-in leased registry.
//! Each node advertises its own addresses. Each member serves the public SQL API over HTTP, which
//! other members forward requests to when the member owns the query, and an
//! internal worker endpoint (gRPC) that executes distributed tasks for any
//! member's queries.
//!
//! A background probe asks every member's worker for its protocol, process
//! identity and capacity. Distributed plans pin that process only while its
//! compatible heartbeat is fresh, so reconnecting to a restarted worker
//! cannot register or execute an old task. A member that stops answering is left out of new plans
//! until it answers again, and so is a member that answers it is draining
//! while it finishes the tasks it has. Broken required streaming exchanges
//! fail explicitly; staged execution may retry eligible tasks. A changed
//! leased membership is probed at once, and again soon while a member has
//! not observed it.
//!
//! Worker connections are only made to member addresses. A plan received from
//! another node cannot make this node connect anywhere else. With a pool
//! secret, every worker call carries it and workers refuse calls without it.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant, SystemTime};

use arrow_array::RecordBatch;
use async_trait::async_trait;
use datafusion::common::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion_distributed::grpc::{BoxCloneSyncChannel, WorkerServiceClient};
use datafusion_distributed::{
    ChannelResolver, CoordinatorToWorkerMsg, ExecuteTaskRequest, GetWorkerInfoRequest,
    GetWorkerInfoResponse, WorkerChannel, WorkerResolver, WorkerToCoordinatorMsg,
};
use futures::future::join_all;
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use sha2::{Digest, Sha256};
use tokio::sync::{watch, Notify};
use tokio_util::sync::CancellationToken;
use tonic::codegen::{http, BoxFuture, Context, Poll, Service};
use tonic::transport::{Channel, Endpoint};
use url::Url;
use uuid::Uuid;

use crate::error::{ErrorCode, QueryError};
use crate::pool_registration::{
    registry_error, MembershipSnapshot, RegistrationConfig, RegistrationGate, RegistrationStatus,
    WorkerRegistration,
};
use crate::resources::CpuShare;
use crate::service::{validate_node_id, QueryRuntime};
use crate::telemetry;
use crate::worker_protocol::{
    instance_header, pin_worker_url, split_worker_url, WorkerHeartbeat, INSTANCE_HEADER,
    MEMBERSHIP_HEADER, PROTOCOL_HEADER,
};
use crate::worker_reservations::{
    reservation_call, Operation, ReservationReply, ReservationRequest, MAX_QUEUE_WAIT,
    RESERVATION_HEADER,
};

/// Nodes only exchange tasks with this protocol. Bump the wire revision for
/// incompatible transport behavior, and keep the codec/dependency revisions
/// aligned with the pinned implementation. Custom function semantics require
/// a distinct version too.
pub const PROTOCOL_VERSION: &str = concat!(
    "lance-context-query/",
    env!("CARGO_PKG_VERSION"),
    " worker/14 codec/4 datafusion-distributed/3.0.0",
    " datafusion/54.1.0 arrow/58.3.0 lance/14.0.3"
);

/// After a membership change, the probe loop probes again this soon while a
/// member's worker has not observed the change (it is `Synchronizing`),
/// doubling the delay each round until it reaches the probe interval.
/// Members observe a change at their next registry refresh.
const SETTLING_PROBE_DELAY: Duration = Duration::from_millis(200);

/// `at + delay`, or when that cannot be represented (a huge configured probe
/// interval), about 30 years after `at`, as tokio's own timers do.
fn later(at: tokio::time::Instant, delay: Duration) -> tokio::time::Instant {
    at.checked_add(delay)
        .unwrap_or_else(|| at + Duration::from_secs(30 * 365 * 24 * 60 * 60))
}

/// One node of the pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolMember {
    /// The node id, as in the query ids the node issues.
    pub node_id: String,
    /// Base URL of the node's public HTTP API.
    pub http_url: Url,
    /// URL of the node's internal worker endpoint.
    pub worker_url: Url,
}

impl PoolMember {
    /// Parse `<node_id>=<http_url>,<worker_url>`.
    pub fn parse(spec: &str) -> Result<Self, QueryError> {
        let invalid = |reason: &str| {
            QueryError::invalid_request(format!(
                "invalid pool member {spec:?}: {reason}; expected <node_id>=<http_url>,<worker_url>"
            ))
        };
        let (node_id, urls) = spec
            .trim()
            .split_once('=')
            .ok_or_else(|| invalid("no '='"))?;
        let (http_url, worker_url) = urls.split_once(',').ok_or_else(|| invalid("no ','"))?;
        let node_id = node_id.trim().to_string();
        validate_node_id(&node_id).map_err(|error| invalid(&error.message))?;
        let http_url = Url::parse(http_url.trim())
            .map_err(|error| invalid(&format!("bad http_url: {error}")))?;
        if !matches!(http_url.scheme(), "http" | "https") || http_url.host().is_none() {
            return Err(invalid("http_url must be an http(s) URL with a host"));
        }
        let worker_url = Url::parse(worker_url.trim())
            .map_err(|error| invalid(&format!("bad worker_url: {error}")))?;
        // Worker connections are plaintext gRPC inside the cluster network.
        if worker_url.scheme() != "http" || worker_url.host().is_none() {
            return Err(invalid("worker_url must be an http URL with a host"));
        }
        if worker_url.fragment().is_some() {
            return Err(invalid("configured worker_url must not contain a fragment"));
        }
        Ok(Self {
            node_id,
            http_url,
            worker_url,
        })
    }
}

/// A secret shared by the members of a pool. Every worker call carries it,
/// and workers refuse calls that do not.
#[derive(Clone)]
pub struct PoolSecret(Arc<str>);

impl PoolSecret {
    /// At least 16 printable ASCII characters, without spaces.
    pub fn new(secret: impl Into<String>) -> Result<Self, QueryError> {
        let secret = secret.into();
        if secret.len() < 16 || !secret.bytes().all(|byte| byte.is_ascii_graphic()) {
            return Err(QueryError::invalid_request(
                "the query pool secret must be at least 16 printable ASCII characters \
                 without spaces",
            ));
        }
        Ok(Self(secret.into()))
    }

    /// The `authorization` header value worker calls carry.
    pub(crate) fn authorization(&self) -> http::HeaderValue {
        let mut value = http::HeaderValue::try_from(format!("Bearer {}", self.0))
            .expect("a validated secret is a valid header value");
        value.set_sensitive(true);
        value
    }
}

impl std::fmt::Debug for PoolSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PoolSecret(<redacted>)")
    }
}

/// Pool membership and connection settings.
#[derive(Debug, Clone)]
pub struct PoolConfig {
    pub members: Vec<PoolMember>,
    /// Optional leased discovery. Initially configure only this node.
    pub registration: Option<RegistrationConfig>,
    /// Required on every worker call between members when set.
    pub secret: Option<PoolSecret>,
    /// Bound on establishing a worker connection.
    pub connect_timeout: Duration,
    /// Largest encoded task/control message sent to a worker (64 MiB by default).
    pub max_request_bytes: usize,
    /// Largest received gRPC message, checked before protobuf decoding (32 MiB
    /// by default). This is separate from Arrow decompression and queue budgets.
    pub max_response_bytes: usize,
    /// HTTP/2 pings on worker connections; a peer that does not answer within
    /// the timeout fails the streams on that connection.
    pub keepalive_interval: Duration,
    pub keepalive_timeout: Duration,
    /// How often members are probed, and how long one probe may take.
    pub probe_interval: Duration,
    pub probe_timeout: Duration,
}

impl PoolConfig {
    pub fn new(members: Vec<PoolMember>) -> Self {
        let worker = crate::worker::WorkerConfig::default();
        Self {
            members,
            registration: None,
            secret: None,
            connect_timeout: Duration::from_secs(2),
            max_request_bytes: worker.max_request_bytes,
            max_response_bytes: worker.max_message_bytes.saturating_mul(2),
            keepalive_interval: Duration::from_secs(10),
            keepalive_timeout: Duration::from_secs(20),
            probe_interval: Duration::from_secs(5),
            probe_timeout: Duration::from_secs(2),
        }
    }
}

/// Whether tasks may be placed on a member.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MemberState {
    /// Not probed yet.
    #[default]
    Unknown,
    /// Compatible process, but it has not observed this membership snapshot.
    Synchronizing,
    /// Has a fresh compatible heartbeat; tasks may be placed on it.
    Ready,
    /// Answered with another version; no tasks are placed on it.
    Incompatible,
    /// Answered that it is draining: it finishes the tasks it runs, and no
    /// new tasks are placed on it.
    Draining,
    /// Did not answer the last probe.
    Unreachable,
}

/// A member as reported by diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct MemberStatus {
    pub node_id: String,
    pub http_url: String,
    pub worker_url: String,
    /// Whether this is the reporting node.
    pub this_node: bool,
    pub state: MemberState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// RFC 3339 time of the last probe.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checked_at: Option<String>,
    /// Process selected by the last successful heartbeat.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_id: Option<String>,
    /// Member-list fingerprint observed on the worker, for leased discovery.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub membership_id: Option<String>,
    /// Total task slots reported by that process.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_slots: Option<usize>,
    /// Free slots at the last heartbeat, not a reservation. Omitted when stale.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub available_slots: Option<usize>,
    /// The CPUs that process reported it can use, and the host and CPU pool
    /// it shares them through. Omitted when it reported none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpus: Option<CpuShare>,
}

/// A member tasks may be placed on, as its last heartbeat described it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ReadyMember {
    /// Its worker URL, pinned to the process that answered.
    pub url: Url,
    pub task_slots: usize,
    /// Free slots at that heartbeat, not a reservation.
    pub available_slots: usize,
    /// The CPUs it reported, if it did.
    pub cpus: Option<CpuShare>,
}

#[derive(Debug, Clone, Default)]
struct Probe {
    revision: u64,
    state: MemberState,
    version: Option<String>,
    error: Option<String>,
    checked_at: Option<SystemTime>,
    observed_at: Option<Instant>,
    heartbeat: Option<WorkerHeartbeat>,
    membership_id: Option<String>,
}

impl Probe {
    fn state_at(&self, now: Instant, max_age: Duration) -> MemberState {
        if self.state == MemberState::Ready
            && !self
                .observed_at
                .is_some_and(|at| now.saturating_duration_since(at) < max_age)
        {
            MemberState::Unreachable
        } else {
            self.state
        }
    }
}

#[derive(Debug)]
struct Membership {
    members: BTreeMap<String, PoolMember>,
    registrations: BTreeMap<String, WorkerRegistration>,
    fingerprint: Option<String>,
    revision: Option<u64>,
}

/// The pool as seen by one node.
#[derive(Debug)]
pub struct NodePool {
    self_id: String,
    version: String,
    config: PoolConfig,
    self_member: PoolMember,
    members: RwLock<Membership>,
    registry_error: Mutex<Option<String>>,
    probes: RwLock<BTreeMap<String, Probe>>,
    next_probe: AtomicU64,
    /// Wakes the probe loop when the membership changed.
    membership_changed: Arc<Notify>,
    /// Sent after every probe round and registry snapshot, when members may
    /// have become ready. Tasks waiting for a ready member subscribe.
    readiness: watch::Sender<()>,
    channels: PoolChannels,
}

impl NodePool {
    /// `self_id` must be one of the members. Node ids, HTTP URLs and worker
    /// URLs must be unique.
    pub fn new(
        self_id: &str,
        version: impl Into<String>,
        config: PoolConfig,
    ) -> Result<Arc<Self>, QueryError> {
        if config.probe_interval.is_zero() || config.probe_timeout.is_zero() {
            return Err(QueryError::invalid_request(
                "worker probe intervals must be positive",
            ));
        }
        if config.max_request_bytes == 0 || config.max_response_bytes == 0 {
            return Err(QueryError::invalid_request(
                "worker request and response message limits must be positive",
            ));
        }
        if let Some(registration) = &config.registration {
            registration.validate()?;
            if config.members.len() != 1 || config.members[0].node_id != self_id {
                return Err(QueryError::invalid_request(
                    "a registered pool initially configures only this node's addresses",
                ));
            }
        }
        let version = version.into();
        let mut members = BTreeMap::new();
        let mut http_urls = std::collections::HashSet::new();
        let mut worker_urls = std::collections::HashSet::new();
        for member in &config.members {
            if member.worker_url.fragment().is_some() {
                return Err(QueryError::invalid_request(
                    "configured worker URLs must not contain a fragment",
                ));
            }
            if !http_urls.insert(member.http_url.clone()) {
                return Err(QueryError::invalid_request(format!(
                    "pool members share the HTTP URL {}",
                    member.http_url
                )));
            }
            if !worker_urls.insert(member.worker_url.clone()) {
                return Err(QueryError::invalid_request(format!(
                    "pool members share the worker URL {}",
                    member.worker_url
                )));
            }
            if members
                .insert(member.node_id.clone(), member.clone())
                .is_some()
            {
                return Err(QueryError::invalid_request(format!(
                    "pool member {:?} is listed twice",
                    member.node_id
                )));
            }
        }
        if !members.contains_key(self_id) {
            return Err(QueryError::invalid_request(format!(
                "this node ({self_id:?}) is not a pool member; members are {:?}",
                members.keys().collect::<Vec<_>>()
            )));
        }
        let self_member = members[self_id].clone();
        let channels = PoolChannels::new(&config, worker_names(&members), &version)?;
        Ok(Arc::new(Self {
            self_id: self_id.to_string(),
            version,
            config,
            self_member,
            members: RwLock::new(Membership {
                members,
                registrations: BTreeMap::new(),
                fingerprint: None,
                revision: None,
            }),
            registry_error: Mutex::new(None),
            probes: RwLock::new(BTreeMap::new()),
            next_probe: AtomicU64::new(1),
            membership_changed: Arc::new(Notify::new()),
            readiness: watch::channel(()).0,
            channels,
        }))
    }

    pub fn self_id(&self) -> &str {
        &self.self_id
    }

    /// The version this node reports and requires of other members.
    pub fn version(&self) -> &str {
        &self.version
    }

    pub fn config(&self) -> &PoolConfig {
        &self.config
    }

    pub fn self_member(&self) -> &PoolMember {
        &self.self_member
    }

    pub fn member(&self, node_id: &str) -> Option<PoolMember> {
        self.membership().members.get(node_id).cloned()
    }

    /// An owned snapshot; membership may change after this call.
    pub fn members(&self) -> impl Iterator<Item = PoolMember> {
        self.membership()
            .members
            .values()
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
    }

    pub fn size(&self) -> usize {
        self.membership().members.len()
    }

    fn membership(&self) -> std::sync::RwLockReadGuard<'_, Membership> {
        self.members.read().unwrap_or_else(|p| p.into_inner())
    }

    pub fn registration_ready(&self) -> bool {
        self.channels.registration().is_none_or(|gate| gate.ready())
    }

    pub fn registration_status(&self) -> Option<RegistrationStatus> {
        let config = self.config.registration.as_ref()?;
        let membership = self.membership();
        Some(RegistrationStatus {
            ready: self.registration_ready(),
            revision: membership.revision,
            membership_id: membership.fingerprint.clone(),
            max_members: config.max_members,
            error: self
                .registry_error
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone(),
        })
    }

    /// Servers may wait before exposing HTTP readiness. Static pools return
    /// immediately and do not contact a registry.
    pub async fn wait_registered(&self, timeout: Duration) -> Result<(), QueryError> {
        if let Some(gate) = self.channels.registration() {
            if let Err(mut error) = gate.wait_ready(timeout).await {
                if let Some(reason) = self
                    .registry_error
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .as_ref()
                {
                    error.message = format!("{}: {reason}", error.message);
                }
                return Err(error);
            }
        }
        Ok(())
    }

    fn probes(&self) -> std::sync::RwLockReadGuard<'_, BTreeMap<String, Probe>> {
        self.probes
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn heartbeat_lifetime(&self) -> Duration {
        self.config
            .probe_interval
            .saturating_add(self.config.probe_timeout)
    }

    /// Worker URLs tasks may be placed on, ordered by node id. Every URL pins
    /// the compatible process whose heartbeat is still fresh, even if the
    /// probe loop stops making progress.
    pub fn ready_workers(&self) -> Vec<Url> {
        self.ready_members()
            .into_iter()
            .map(|member| member.url)
            .collect()
    }

    /// Each ready member's worker URL and task slots, in all and free, in
    /// [`Self::ready_members`]' order.
    pub(crate) fn ready_worker_capacity(&self) -> Vec<(Url, usize, usize)> {
        self.ready_members()
            .into_iter()
            .map(|member| (member.url, member.task_slots, member.available_slots))
            .collect()
    }

    /// The members tasks may be placed on, ordered by node id, as
    /// [`Self::ready_workers`]. Capacity snapshots are placement hints. Only
    /// the worker's reservation response grants capacity; another
    /// coordinator may race this observation.
    pub(crate) fn ready_members(&self) -> Vec<ReadyMember> {
        if !self.registration_ready() {
            return Vec::new();
        }
        let membership = self.membership();
        let probes = self.probes();
        let now = Instant::now();
        let max_age = self.heartbeat_lifetime();
        membership
            .members
            .values()
            .filter_map(|member| {
                let probe = probes.get(&member.node_id)?;
                if probe.state_at(now, max_age) != MemberState::Ready {
                    return None;
                }
                let heartbeat = probe.heartbeat?;
                Some(ReadyMember {
                    url: pin_worker_url(member.worker_url.clone(), heartbeat.instance_id),
                    task_slots: heartbeat.task_slots,
                    available_slots: heartbeat.available_slots,
                    cpus: heartbeat.cpus,
                })
            })
            .collect()
    }

    /// [`Self::ready_workers`], waiting at most `timeout` for a member to
    /// become ready when none is: each probe round and registry snapshot
    /// looks again. Empty when none became ready in time.
    pub async fn wait_ready_workers(&self, timeout: Duration) -> Vec<Url> {
        let deadline = later(tokio::time::Instant::now(), timeout);
        // Subscribed before the first look, so a round that completes in
        // between is not missed.
        let mut readiness = self.readiness.subscribe();
        loop {
            let ready = self.ready_workers();
            if !ready.is_empty() {
                return ready;
            }
            match tokio::time::timeout_at(deadline, readiness.changed()).await {
                Ok(Ok(())) => {}
                Ok(Err(_)) | Err(_) => return self.ready_workers(),
            }
        }
    }

    /// How long a staged task waits for a ready member when none is: the
    /// heartbeat lifetime, by which this node has probed every member again
    /// (immediately after a membership change), and with leased discovery
    /// also a registry refresh and its request timeout, by which every live
    /// member has observed a change and can be probed ready.
    pub(crate) fn placement_wait(&self) -> Duration {
        let refresh = self
            .config
            .registration
            .as_ref()
            .map_or(Duration::ZERO, |config| {
                config
                    .refresh_interval
                    .saturating_add(config.request_timeout)
            });
        self.heartbeat_lifetime().saturating_add(refresh)
    }

    /// Whether a member's worker answered the last probe without having
    /// observed the current membership.
    fn synchronizing(&self) -> bool {
        self.probes()
            .values()
            .any(|probe| probe.state == MemberState::Synchronizing)
    }

    /// Every member's last probe.
    pub fn status(&self) -> Vec<MemberStatus> {
        let membership = self.membership();
        let probes = self.probes();
        let now = Instant::now();
        let max_age = self.heartbeat_lifetime();
        let registered = self.registration_ready();
        membership
            .members
            .values()
            .map(|member| {
                let probe = probes.get(&member.node_id).cloned().unwrap_or_default();
                let state = if !registered && probe.state == MemberState::Ready {
                    MemberState::Unreachable
                } else {
                    probe.state_at(now, max_age)
                };
                MemberStatus {
                    node_id: member.node_id.clone(),
                    http_url: member.http_url.to_string(),
                    worker_url: member.worker_url.to_string(),
                    this_node: member.node_id == self.self_id,
                    state,
                    version: probe.version,
                    error: if state != probe.state {
                        Some(
                            if registered {
                                "last worker heartbeat expired"
                            } else {
                                "worker registration snapshot expired"
                            }
                            .to_string(),
                        )
                    } else {
                        probe.error
                    },
                    checked_at: probe
                        .checked_at
                        .map(|at| chrono::DateTime::<chrono::Utc>::from(at).to_rfc3339()),
                    instance_id: probe
                        .heartbeat
                        .map(|heartbeat| heartbeat.instance_id.to_string()),
                    membership_id: probe.membership_id,
                    task_slots: probe.heartbeat.map(|heartbeat| heartbeat.task_slots),
                    available_slots: probe.heartbeat.and_then(|heartbeat| {
                        (state == MemberState::Ready).then_some(heartbeat.available_slots)
                    }),
                    cpus: probe.heartbeat.and_then(|heartbeat| heartbeat.cpus),
                }
            })
            .collect()
    }

    /// Probe every member once, concurrently. A slower earlier probe cannot
    /// replace a result from a later round.
    pub async fn probe(&self) {
        self.probe_members(|_| true).await;
    }

    /// Probe at once the member whose worker `url` addresses (pinned to a
    /// process or not), as after it refused work this node's last probe let
    /// a placement give it: it may be draining, or a new process may have
    /// replaced the one that probe saw, which a placement can then pin.
    pub(crate) async fn probe_worker(&self, url: &Url) {
        if let Ok((address, _)) = split_worker_url(url) {
            self.probe_members(|member| member.worker_url == address)
                .await;
        }
    }

    async fn probe_members(&self, selected: impl Fn(&PoolMember) -> bool) {
        let revision = self.next_probe.fetch_add(1, Ordering::Relaxed);
        let members: Vec<_> = {
            let membership = self.membership();
            membership
                .members
                .values()
                .filter(|member| selected(member))
                .map(|member| {
                    (
                        member.clone(),
                        membership.registrations.get(&member.node_id).cloned(),
                        membership.fingerprint.clone(),
                    )
                })
                .collect()
        };
        let results = join_all(members.into_iter().map(
            |(member, expected, fingerprint)| async move {
                let outcome = tokio::time::timeout(
                    self.config.probe_timeout,
                    self.channels.worker_info(&member.worker_url),
                )
                .await;
                let mut probe = Probe {
                    revision,
                    checked_at: Some(SystemTime::now()),
                    observed_at: Some(Instant::now()),
                    ..Default::default()
                };
                match outcome {
                    Ok(Ok((version, headers))) => {
                        probe.membership_id = headers
                            .get(MEMBERSHIP_HEADER)
                            .and_then(|value| value.to_str().ok())
                            .map(str::to_string);
                        if version != self.version {
                            probe.state = MemberState::Incompatible;
                            probe.error = Some(format!(
                                "reports version {version:?}, this node runs {:?}",
                                self.version
                            ));
                        } else {
                            match WorkerHeartbeat::from_headers(&headers) {
                                Ok(heartbeat) => {
                                    if expected.as_ref().is_some_and(|registration| {
                                        registration.instance_id != heartbeat.instance_id
                                            || registration.version != version
                                    }) {
                                        probe.state = MemberState::Incompatible;
                                        probe.error = Some(
                                        "worker process or protocol differs from its registration"
                                            .to_string(),
                                    );
                                    } else if fingerprint.is_some()
                                        && probe.membership_id != fingerprint
                                    {
                                        probe.state = MemberState::Synchronizing;
                                        probe.error = Some(
                                            "worker has not observed the current membership".into(),
                                        );
                                        probe.heartbeat = Some(heartbeat);
                                    } else {
                                        probe.state = MemberState::Ready;
                                        probe.heartbeat = Some(heartbeat);
                                    }
                                }
                                Err(error) => {
                                    probe.state = MemberState::Incompatible;
                                    probe.error = Some(error.message);
                                }
                            }
                        }
                        probe.version = Some(version);
                    }
                    Ok(Err(error)) if is_unauthenticated(&error) => {
                        probe.state = MemberState::Incompatible;
                        probe.error = Some("refuses this node's query pool secret".to_string());
                    }
                    Ok(Err(error)) if is_draining(&error) => {
                        probe.state = MemberState::Draining;
                    }
                    Ok(Err(error)) => {
                        probe.state = MemberState::Unreachable;
                        probe.error = Some(error.to_string());
                    }
                    Err(_) => {
                        probe.state = MemberState::Unreachable;
                        probe.error = Some(format!(
                            "no answer within {} ms",
                            self.config.probe_timeout.as_millis()
                        ));
                    }
                }
                (member, expected, fingerprint, probe)
            },
        ))
        .await;
        let membership = self.membership();
        let mut probes = self
            .probes
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (member, expected, fingerprint, probe) in results {
            let node_id = member.node_id.clone();
            // An in-flight old probe cannot restore a removed/replaced process.
            if membership.members.get(&node_id) != Some(&member)
                || membership.registrations.get(&node_id) != expected.as_ref()
                || membership.fingerprint != fingerprint
            {
                continue;
            }
            if probes
                .get(&node_id)
                .is_some_and(|previous| previous.revision > revision)
            {
                continue;
            }
            let previous = probes.get(&node_id).map(|probe| probe.state);
            if previous != Some(probe.state) {
                match probe.state {
                    MemberState::Ready => {
                        tracing::info!(node = %node_id, "query pool member is ready")
                    }
                    state => tracing::warn!(
                        node = %node_id,
                        ?state,
                        error = probe.error.as_deref().unwrap_or(""),
                        "query pool member is not ready"
                    ),
                }
            }
            probes.insert(node_id, probe);
        }
        drop(probes);
        drop(membership);
        self.readiness.send_replace(());
        telemetry::pool_probed(self.ready_workers().len());
    }

    /// Probe every `probe_interval` until the returned task is dropped. A
    /// membership change starts a round at once; while a member's worker has
    /// not observed it yet, rounds follow after [`SETTLING_PROBE_DELAY`],
    /// doubling up to the interval.
    pub fn probe_forever(
        self: &Arc<Self>,
    ) -> impl std::future::Future<Output = ()> + Send + 'static {
        let pool = Arc::downgrade(self);
        let interval = self.config.probe_interval;
        let changed = Arc::clone(&self.membership_changed);
        async move {
            let mut next = tokio::time::Instant::now();
            // The next delay while the members settle after a change.
            let mut settling = None;
            loop {
                tokio::select! {
                    biased;
                    _ = changed.notified() => settling = Some(SETTLING_PROBE_DELAY),
                    _ = tokio::time::sleep_until(next) => {},
                }
                let Some(pool) = pool.upgrade() else {
                    return;
                };
                // The delay runs from a round's start, not its end, so a
                // slow round does not let the heartbeats expire.
                let started = tokio::time::Instant::now();
                pool.probe().await;
                let delay = match settling {
                    Some(delay) if delay < interval && pool.synchronizing() => {
                        settling = Some(delay.saturating_mul(2));
                        delay
                    }
                    _ => {
                        settling = None;
                        interval
                    }
                };
                next = later(started, delay);
            }
        }
    }

    /// Apply a complete registry snapshot atomically. Existing transports
    /// are owned by their active task streams.
    ///
    /// A snapshot with other records than the current ones (a member joined
    /// or left, or registered another process or protocol) discards the
    /// probes of every member, not only of the changed records: a member is
    /// ready again only once a probe shows that its worker observed the new
    /// membership's fingerprint, and until then it is `Synchronizing`. This
    /// fences placement. A worker that has not observed a joining member
    /// still refuses to connect to it (its outbound allowlist is the old
    /// membership's), so it must not receive a task graph that names that
    /// member; and a replaced endpoint never inherits its predecessor's
    /// readiness. The probe loop is woken to confirm the members at once. A
    /// snapshot with the same records keeps every probe.
    fn apply_registration(
        &self,
        local: &WorkerRegistration,
        snapshot: MembershipSnapshot,
        started: Instant,
    ) -> Result<(), QueryError> {
        let config = self
            .config
            .registration
            .as_ref()
            .ok_or_else(|| registry_error("this pool uses static membership"))?;
        if snapshot.revision == 0
            || snapshot.members.is_empty()
            || snapshot.members.len() > config.max_members
        {
            return Err(registry_error(
                "worker registry returned an empty, oversized or unversioned snapshot",
            ));
        }
        let deadline = snapshot
            .valid_until
            .min(started + config.refresh_interval + config.request_timeout);
        if deadline <= Instant::now() {
            return Err(registry_error(
                "worker registry returned an expired snapshot",
            ));
        }
        let mut members = BTreeMap::new();
        let mut registrations = BTreeMap::new();
        let mut http_urls = HashSet::new();
        let mut worker_urls = HashSet::new();
        let mut instances = HashSet::new();
        for registration in snapshot.members {
            let member = &registration.member;
            if member.http_url.as_str().len() > 2048
                || member.worker_url.as_str().len() > 2048
                || registration.version.len() > 1024
                || registration.version.is_empty()
                || !registration
                    .version
                    .bytes()
                    .all(|byte| byte.is_ascii_graphic() || byte == b' ')
                || registration.instance_id.is_nil()
            {
                return Err(registry_error("worker registry returned an invalid record"));
            }
            let parsed = PoolMember::parse(&format!(
                "{}={},{}",
                member.node_id, member.http_url, member.worker_url
            ))?;
            if parsed != *member
                || member.http_url.fragment().is_some()
                || !member.http_url.username().is_empty()
                || member.http_url.password().is_some()
                || !member.worker_url.username().is_empty()
                || member.worker_url.password().is_some()
            {
                return Err(registry_error(
                    "worker registry returned invalid endpoint addresses",
                ));
            }
            if !http_urls.insert(member.http_url.clone())
                || !worker_urls.insert(member.worker_url.clone())
                || !instances.insert(registration.instance_id)
                || members
                    .insert(member.node_id.clone(), member.clone())
                    .is_some()
            {
                return Err(registry_error(
                    "worker registry has duplicate node IDs, endpoints or processes",
                ));
            }
            registrations.insert(member.node_id.clone(), registration);
        }
        if registrations.get(&self.self_id) != Some(local) {
            return Err(registry_error(
                "this process no longer owns its worker registration",
            ));
        }
        let mut current = self.members.write().unwrap_or_else(|p| p.into_inner());
        if current.revision.is_some_and(|revision| {
            snapshot.revision < revision
                || (snapshot.revision == revision && registrations != current.registrations)
        }) {
            return Err(registry_error(
                "worker registry snapshot revision moved backwards or changed content",
            ));
        }
        let fingerprint = membership_fingerprint(&registrations);
        let mut probes = self.probes.write().unwrap_or_else(|p| p.into_inner());
        let changed = current.fingerprint.as_ref() != Some(&fingerprint);
        if changed {
            probes.clear();
        }
        self.channels.replace_allowed(worker_names(&members));
        *current = Membership {
            members,
            registrations,
            fingerprint: Some(fingerprint.clone()),
            revision: Some(snapshot.revision),
        };
        self.channels
            .registration()
            .expect("registered pool has a gate")
            .refresh(deadline, &fingerprint);
        *self
            .registry_error
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = None;
        drop(probes);
        drop(current);
        if changed {
            self.membership_changed.notify_one();
        }
        // Registration may be ready again with the probes it kept.
        self.readiness.send_replace(());
        Ok(())
    }

    pub(crate) fn register_forever(
        self: &Arc<Self>,
        instance_id: Uuid,
        stop: CancellationToken,
    ) -> impl std::future::Future<Output = ()> + Send + 'static {
        let weak = Arc::downgrade(self);
        let config = self.config.registration.clone();
        let local = WorkerRegistration {
            member: self.self_member.clone(),
            instance_id,
            version: self.version.clone(),
        };
        async move {
            let Some(config) = config else {
                return;
            };
            loop {
                let started = Instant::now();
                let result = tokio::select! {
                    biased;
                    _ = stop.cancelled() => break,
                    result = tokio::time::timeout(config.request_timeout, config.registry.refresh(&local)) =>
                        result.unwrap_or_else(|_| Err(registry_error("worker registry refresh timed out"))),
                };
                let Some(pool) = weak.upgrade() else {
                    break;
                };
                if let Err(error) =
                    result.and_then(|snapshot| pool.apply_registration(&local, snapshot, started))
                {
                    pool.channels
                        .registration()
                        .expect("registered pool has a gate")
                        .close();
                    let mut last = pool
                        .registry_error
                        .lock()
                        .unwrap_or_else(|p| p.into_inner());
                    if last.as_deref() != Some(&error.message) {
                        tracing::warn!(error = %error.message, "query worker registration is not ready");
                    }
                    *last = Some(error.message.chars().take(2048).collect());
                }
                drop(pool);
                tokio::select! {
                    _ = stop.cancelled() => break,
                    _ = tokio::time::sleep(config.refresh_interval) => {},
                }
            }
            if let Some(pool) = weak.upgrade() {
                pool.channels
                    .registration()
                    .expect("registered pool has a gate")
                    .close();
            }
            // Only our lease is released. If shutdown interrupts this RPC,
            // the registry's TTL still bounds the abandoned registration.
            let _ =
                tokio::time::timeout(config.request_timeout, config.registry.unregister(&local))
                    .await;
        }
    }

    /// The pool's worker connections.
    pub fn channels(&self) -> PoolChannels {
        self.channels.clone()
    }

    /// The worker resolver distributed plans use.
    pub fn resolver(self: &Arc<Self>) -> PoolResolver {
        PoolResolver(Arc::clone(self))
    }
}

/// Hash the actual membership, not etcd's global read revision: unrelated
/// catalog writes must not invalidate worker compatibility. Length delimiters
/// and node-id ordering make the representation unambiguous and stable.
fn membership_fingerprint(records: &BTreeMap<String, WorkerRegistration>) -> String {
    let mut digest = Sha256::new();
    for record in records.values() {
        for field in [
            record.member.node_id.as_bytes(),
            record.member.http_url.as_str().as_bytes(),
            record.member.worker_url.as_str().as_bytes(),
            record.instance_id.as_bytes(),
            record.version.as_bytes(),
        ] {
            digest.update((field.len() as u64).to_le_bytes());
            digest.update(field);
        }
    }
    format!("{:x}", digest.finalize())
}

/// Whether a worker refused a call for want of the pool secret.
fn is_unauthenticated(error: &DataFusionError) -> bool {
    match error.find_root() {
        DataFusionError::External(error) => error
            .downcast_ref::<tonic::Status>()
            .is_some_and(|status| status.code() == tonic::Code::Unauthenticated),
        _ => false,
    }
}

fn is_draining(error: &DataFusionError) -> bool {
    match error.find_root() {
        DataFusionError::External(error) => error
            .downcast_ref::<tonic::Status>()
            .is_some_and(crate::worker::is_draining),
        _ => false,
    }
}

/// Resolves the ready members' worker URLs for DataFusion Distributed.
#[derive(Debug, Clone)]
pub struct PoolResolver(Arc<NodePool>);

impl WorkerResolver for PoolResolver {
    fn get_urls(&self) -> Result<Vec<Url>, DataFusionError> {
        let urls = self.0.ready_workers();
        if urls.is_empty() {
            return Err(QueryError::new(
                ErrorCode::ResourcesExhausted,
                "no query pool member is ready to execute tasks",
            )
            .into_datafusion());
        }
        Ok(urls)
    }
}

/// Lazily connected, reused gRPC channels to the members' workers.
#[derive(Clone)]
pub struct PoolChannels {
    inner: Arc<ChannelsInner>,
    reservations: Option<ReservationTokens>,
    retained: Option<Arc<WorkerNames>>,
}

/// The members' worker addresses, and the node ids failures name them by.
type WorkerNames = HashMap<Url, String>;

/// The [`WorkerNames`] of `members`.
fn worker_names(members: &BTreeMap<String, PoolMember>) -> WorkerNames {
    members
        .values()
        .map(|member| (member.worker_url.clone(), member.node_id.clone()))
        .collect()
}

pub(crate) type ReservationTokens = Arc<Mutex<HashMap<Url, http::HeaderValue>>>;

/// Why a worker capacity reservation call failed.
#[derive(Debug)]
pub(crate) enum ReservationFailure {
    /// The worker, or the transport to it, answered with `status`. `worker`
    /// names the worker, as the pool's failures do.
    Refused {
        status: tonic::Status,
        worker: String,
    },
    /// The call could not be made, or did not end in time.
    Failed(QueryError),
}

impl ReservationFailure {
    /// Whether other workers may take the worker's share: the worker answered
    /// `Unavailable` (it is draining, stopping, or has lost its registration
    /// or process), or the call failed in this node's transport, whatever the
    /// status code. tonic keeps the transport error as the source of such a
    /// status. The transport fails a call when it cannot connect
    /// (`Unavailable`), and when the cached connection to a process that
    /// stopped or was replaced at the same address closes with the call
    /// queued on it (`Cancelled`) or already written to it. The worker then
    /// reserved nothing, or granted slots that no one renews, which its lease
    /// frees. Any other answer from the worker, a `Cancelled` one included,
    /// fails the query; the query's own cancellation drops the call instead
    /// of failing it.
    pub(crate) fn unavailable(&self) -> bool {
        matches!(
            self,
            Self::Refused { status, .. }
                if status.code() == tonic::Code::Unavailable
                    || std::error::Error::source(status).is_some()
        )
    }
}

impl From<QueryError> for ReservationFailure {
    fn from(error: QueryError) -> Self {
        Self::Failed(error)
    }
}

impl From<ReservationFailure> for QueryError {
    fn from(failure: ReservationFailure) -> Self {
        match failure {
            ReservationFailure::Failed(error) => error,
            ReservationFailure::Refused { status, worker } => QueryError::new(
                if status.code() == tonic::Code::ResourceExhausted {
                    ErrorCode::ResourcesExhausted
                } else {
                    ErrorCode::ExecutionFailed
                },
                format!(
                    "worker capacity reservation failed on query worker {worker}: {}",
                    status.message()
                ),
            ),
        }
    }
}

struct ChannelsInner {
    control_runtime: RwLock<Weak<QueryRuntime>>,
    allowed: RwLock<Arc<WorkerNames>>,
    registration: Option<RegistrationGate>,
    authorization: Option<http::HeaderValue>,
    protocol: http::HeaderValue,
    connect_timeout: Duration,
    max_request_bytes: usize,
    max_response_bytes: usize,
    keepalive_interval: Duration,
    keepalive_timeout: Duration,
    /// Channels by worker process: by pinned URL (address and instance),
    /// or by address for calls that pin none (see [`PoolChannels::cached_channel`]).
    channels: Mutex<lru::LruCache<Url, Channel>>,
    control_channels: Mutex<lru::LruCache<Url, Channel>>,
}

impl std::fmt::Debug for PoolChannels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolChannels")
            .field(
                "members",
                &self
                    .inner
                    .allowed
                    .read()
                    .unwrap_or_else(|p| p.into_inner())
                    .len(),
            )
            .finish()
    }
}

impl PoolChannels {
    fn new(config: &PoolConfig, allowed: WorkerNames, version: &str) -> Result<Self, QueryError> {
        let protocol = http::HeaderValue::try_from(version)
            .map_err(|_| QueryError::invalid_request("invalid worker protocol version"))?;
        // Each member's unpinned channel and those of its latest processes.
        let capacity = NonZeroUsize::new(
            config
                .registration
                .as_ref()
                .map_or(allowed.len(), |config| config.max_members)
                .saturating_mul(3),
        )
        .unwrap_or(NonZeroUsize::MIN);
        Ok(Self {
            inner: Arc::new(ChannelsInner {
                control_runtime: RwLock::new(Weak::new()),
                channels: Mutex::new(lru::LruCache::new(capacity)),
                control_channels: Mutex::new(lru::LruCache::new(capacity)),
                allowed: RwLock::new(Arc::new(allowed)),
                registration: config
                    .registration
                    .as_ref()
                    .map(|_| RegistrationGate::new()),
                authorization: config.secret.as_ref().map(PoolSecret::authorization),
                protocol,
                connect_timeout: config.connect_timeout,
                max_request_bytes: config.max_request_bytes,
                max_response_bytes: config.max_response_bytes,
                keepalive_interval: config.keepalive_interval,
                keepalive_timeout: config.keepalive_timeout,
            }),
            reservations: None,
            retained: None,
        })
    }

    pub(crate) fn registration(&self) -> Option<RegistrationGate> {
        self.inner.registration.clone()
    }

    /// Bind this pool's transport and lease maintenance to the node's control
    /// runtime before starting its worker. SQL operator polls may be long.
    pub(crate) fn set_control_runtime(
        &self,
        runtime: &Arc<QueryRuntime>,
    ) -> Result<(), QueryError> {
        let mut current = self
            .inner
            .control_runtime
            .write()
            .unwrap_or_else(|p| p.into_inner());
        if current.upgrade().is_some() {
            return Err(QueryError::invalid_request(
                "the query pool already belongs to a running service",
            ));
        }
        *current = Arc::downgrade(runtime);
        // A pool may have been probed before service startup, or reused after
        // its previous service stopped. New calls need this runtime's driver.
        for cache in [&self.inner.channels, &self.inner.control_channels] {
            cache.lock().unwrap_or_else(|p| p.into_inner()).clear();
        }
        Ok(())
    }

    fn control_runtime(&self) -> Option<tokio::runtime::Handle> {
        self.inner
            .control_runtime
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .upgrade()
            .map(|runtime| runtime.handle().clone())
    }

    pub(crate) fn spawn_control<F>(&self, future: F) -> tokio::task::JoinHandle<F::Output>
    where
        F: std::future::Future + Send + 'static,
        F::Output: Send + 'static,
    {
        match self.control_runtime() {
            Some(runtime) => runtime.spawn(future),
            None => tokio::spawn(future),
        }
    }

    /// A task retains the addresses authorized at registration. Eviction or
    /// membership churn does not close its existing transports. New retry
    /// placements may additionally use the current membership.
    pub(crate) fn snapshot(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            reservations: self.reservations.clone(),
            retained: Some(Arc::clone(
                &self.inner.allowed.read().unwrap_or_else(|p| p.into_inner()),
            )),
        }
    }

    fn replace_allowed(&self, allowed: WorkerNames) {
        let mut current = self
            .inner
            .allowed
            .write()
            .unwrap_or_else(|p| p.into_inner());
        for cache in [&self.inner.channels, &self.inner.control_channels] {
            let mut channels = cache.lock().unwrap_or_else(|p| p.into_inner());
            let removed: Vec<_> = channels
                .iter()
                .filter(|(url, _)| !allowed.contains_key(*url))
                .map(|(url, _)| url.clone())
                .collect();
            for url in removed {
                channels.pop(&url);
            }
        }
        *current = Arc::new(allowed);
    }

    /// Replace the members' worker addresses with `allowed`, as a new
    /// membership without the other members does. Each keeps its node id.
    #[cfg(test)]
    pub(crate) fn set_allowed(&self, allowed: HashSet<Url>) {
        let names = self
            .inner
            .allowed
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .filter(|(url, _)| allowed.contains(*url))
            .map(|(url, node)| (url.clone(), node.clone()))
            .collect();
        self.replace_allowed(names);
    }

    /// The `authorization` value calls carry, when the pool has a secret.
    pub(crate) fn authorization(&self) -> Option<&http::HeaderValue> {
        self.inner.authorization.as_ref()
    }

    pub(crate) fn with_reservations(&self, tokens: ReservationTokens) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            reservations: Some(tokens),
            retained: self.retained.clone(),
        }
    }

    pub(crate) async fn reservation(
        &self,
        url: &Url,
        request: ReservationRequest,
    ) -> Result<ReservationReply, QueryError> {
        self.try_reservation(url, request)
            .await
            .map_err(QueryError::from)
    }

    /// [`Self::reservation`], keeping the worker's refusal apart from a call
    /// that could not be made or did not end in time.
    pub(crate) async fn try_reservation(
        &self,
        url: &Url,
        request: ReservationRequest,
    ) -> Result<ReservationReply, ReservationFailure> {
        let channel = self.control_channel(url).map_err(QueryError::from)?;
        let transport = self
            .transport(url, None, channel)
            .map_err(QueryError::from)?;
        let control_timeout = self.inner.connect_timeout.max(Duration::from_secs(2));
        // Worker-owned queue time is bounded independently. Renew/release
        // must stay short while the long reserve call waits for capacity.
        let timeout = if request.operation == Operation::Reserve as i32 {
            MAX_QUEUE_WAIT.saturating_add(control_timeout)
        } else {
            control_timeout
        };
        let result = tokio::time::timeout(timeout, reservation_call(transport, request))
            .await
            .map_err(|_| {
                QueryError::new(
                    ErrorCode::ExecutionFailed,
                    format!(
                        "worker capacity reservation timed out on query worker {}",
                        self.worker_name(url)
                    ),
                )
            })?;
        result.map_err(|status| ReservationFailure::Refused {
            status,
            worker: self.worker_name(url),
        })
    }

    pub(crate) async fn storage_debit(
        &self,
        url: &Url,
        request: crate::scales::quota::StorageDebit,
    ) -> Result<(), QueryError> {
        let channel = self.control_channel(url).map_err(QueryError::from)?;
        let transport = self
            .transport(url, None, channel)
            .map_err(QueryError::from)?;
        // A timeout may already have consumed bytes. Never retry this charge or
        // refund it merely because its response was lost.
        tokio::time::timeout(
            self.inner.connect_timeout.max(Duration::from_secs(2)),
            crate::scales::quota::debit_call(transport, request),
        )
        .await
        .map_err(|_| {
            QueryError::new(
                ErrorCode::IntermediateUnavailable,
                "scales output budget charge timed out",
            )
        })?
        .map_err(crate::scales::quota::debit_error)
    }

    /// The samples the worker at `url` kept of the streaming tasks of
    /// `query`, which it forgets once read (see [`crate::worker_series`]).
    /// The caller bounds how long it waits.
    pub(crate) async fn task_series(
        &self,
        url: &Url,
        query: String,
    ) -> Result<crate::worker_series::TaskSeriesReply, tonic::Status> {
        let unavailable = |error: DataFusionError| tonic::Status::unavailable(error.to_string());
        let channel = self.control_channel(url).map_err(unavailable)?;
        let transport = self.transport(url, None, channel).map_err(unavailable)?;
        crate::worker_series::read_call(transport, query).await
    }

    fn transport(
        &self,
        url: &Url,
        reservation: Option<http::HeaderValue>,
        channel: Channel,
    ) -> Result<WorkerTransport, DataFusionError> {
        let (_, instance) = split_worker_url(url).map_err(QueryError::into_datafusion)?;
        let instance = instance.ok_or_else(|| {
            QueryError::invalid_request("task worker URL does not pin a process instance")
                .into_datafusion()
        })?;
        Ok(WorkerTransport {
            inner: channel,
            authorization: self.inner.authorization.clone(),
            protocol: self.inner.protocol.clone(),
            instance: Some(instance_header(instance)),
            reservation,
            response_headers: None,
        })
    }

    fn channel(&self, url: &Url) -> Result<Channel, DataFusionError> {
        self.cached_channel(url, &self.inner.channels)
    }

    fn control_channel(&self, url: &Url) -> Result<Channel, DataFusionError> {
        // A live Arrow stream can occupy every HTTP/2 stream or exhaust its
        // connection window. Lease renewal must not wait behind that data.
        self.cached_channel(url, &self.inner.control_channels)
    }

    /// The channel to the worker process `url` names. A channel never spans
    /// two processes of a worker: a URL that pins a process instance has a
    /// channel of its own, connected to the worker's address. A lazy channel
    /// keeps a failed (re)connect for its next call, so a call cancelled
    /// while it reconnected (a query torn down while its worker was down)
    /// leaves that failure to whichever call comes next. Shared by address,
    /// that was the worker's next process's first task registration, which
    /// DataFusion Distributed does not report: the task's readers waited out
    /// their plan timeout.
    fn cached_channel(
        &self,
        url: &Url,
        cache: &Mutex<lru::LruCache<Url, Channel>>,
    ) -> Result<Channel, DataFusionError> {
        let control_runtime = self.control_runtime();
        let (address, instance) = split_worker_url(url).map_err(QueryError::into_datafusion)?;
        let key = if instance.is_some() {
            url.clone()
        } else {
            address.clone()
        };
        let url = &address;
        if !self
            .retained
            .as_ref()
            .is_some_and(|allowed| allowed.contains_key(url))
            && !self
                .inner
                .allowed
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .contains_key(url)
        {
            return Err(QueryError::new(
                ErrorCode::Internal,
                format!("refusing to connect to {url}: not a query pool worker"),
            )
            .into_datafusion());
        }
        let mut channels = cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(channel) = channels.get(&key) {
            return Ok(channel.clone());
        }
        let endpoint = Endpoint::from_shared(url.to_string())
            .map_err(|error| {
                QueryError::new(
                    ErrorCode::Internal,
                    format!("invalid worker URL {url}: {error}"),
                )
                .into_datafusion()
            })?
            .connect_timeout(self.inner.connect_timeout)
            .http2_keep_alive_interval(self.inner.keepalive_interval)
            .keep_alive_timeout(self.inner.keepalive_timeout)
            .keep_alive_while_idle(true)
            .tcp_nodelay(true);
        // Connects on first use and reconnects after failures.
        // Channel construction spawns tonic's connection driver. Keep that
        // driver off the query threads even when a task opens a new channel.
        let _entered = control_runtime.as_ref().map(tokio::runtime::Handle::enter);
        let channel = endpoint.connect_lazy();
        channels.put(key, channel.clone());
        Ok(channel)
    }

    /// Discovery uses the configured address without an incarnation. Capture
    /// response metadata here because DFD's WorkerChannel trait returns only
    /// the version body and discards tonic response metadata.
    async fn worker_info(&self, url: &Url) -> Result<(String, http::HeaderMap), DataFusionError> {
        let response_headers = Arc::new(Mutex::new(None));
        let mut client = self.worker_client(WorkerTransport {
            inner: self.control_channel(url)?,
            authorization: self.inner.authorization.clone(),
            protocol: self.inner.protocol.clone(),
            instance: None,
            reservation: None,
            response_headers: Some(Arc::clone(&response_headers)),
        });
        let version = client
            .get_worker_info(GetWorkerInfoRequest {})
            .await?
            .version;
        let headers = response_headers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
            .unwrap_or_default();
        Ok((version, headers))
    }

    fn worker_client(&self, transport: WorkerTransport) -> Box<dyn WorkerChannel> {
        Box::new(
            WorkerServiceClient::new(BoxCloneSyncChannel::new(transport))
                .max_encoding_message_size(self.inner.max_request_bytes)
                .max_decoding_message_size(self.inner.max_response_bytes),
        )
    }
}

#[async_trait]
impl ChannelResolver for PoolChannels {
    async fn get_worker_client_for_url(
        &self,
        url: &Url,
    ) -> Result<Box<dyn WorkerChannel>, DataFusionError> {
        let reservation = self
            .reservations
            .as_ref()
            .map(|tokens| {
                tokens
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .get(url)
                    .cloned()
                    .ok_or_else(|| {
                        QueryError::new(
                            ErrorCode::ResourcesExhausted,
                            format!(
                                "no live pipeline reservation for the selected query worker {}",
                                self.worker_name(url)
                            ),
                        )
                        .into_datafusion()
                    })
            })
            .transpose()?;
        let inner = self.worker_client(self.transport(url, reservation, self.channel(url)?)?);
        Ok(Box::new(NamedWorkerChannel {
            failure: Arc::from(format!("{WORKER_CALL}{} failed", self.worker_name(url))),
            inner,
        }))
    }
}

impl PoolChannels {
    /// How failures name the worker at `url`: by its network address and the
    /// node id the current membership gives it, or else the membership the
    /// query started with (a member that left since); a worker outside both
    /// is named by its address alone. A member that took over a departed
    /// member's address is named as itself.
    pub(crate) fn worker_name(&self, url: &Url) -> String {
        let address = split_worker_url(url).map_or_else(|_| url.clone(), |(address, _)| address);
        let host = &address[url::Position::BeforeHost..url::Position::AfterPort];
        let node = self
            .inner
            .allowed
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&address)
            .cloned()
            .or_else(|| {
                self.retained
                    .as_ref()
                    .and_then(|retained| retained.get(&address).cloned())
            });
        match node {
            Some(node) => format!("{node} at {host}"),
            None => format!("at {host}"),
        }
    }
}

/// The start of the context [`NamedWorkerChannel`] gives a failure: the
/// worker's name ([`PoolChannels::worker_name`]) and "failed" follow.
const WORKER_CALL: &str = "the call to query worker ";

/// Whether `error`, or an error it wraps, is a failed call to the worker at
/// `worker` that the worker's channel named ([`name_worker`]). A failed
/// call that a task made to another worker, which DataFusion Distributed
/// returns with its context, names that worker instead.
pub(crate) fn names_worker(error: &DataFusionError, worker: &Url) -> bool {
    let address = split_worker_url(worker).map_or_else(|_| worker.clone(), |(address, _)| address);
    // The end of a context that names the worker at `worker`, by node id
    // and address or by address alone ([`PoolChannels::worker_name`]).
    let at = format!(
        "at {} failed",
        &address[url::Position::BeforeHost..url::Position::AfterPort]
    );
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(error) = current {
        let name = match error.downcast_ref::<DataFusionError>() {
            Some(DataFusionError::Context(context, _)) => context.strip_prefix(WORKER_CALL),
            _ => None,
        };
        // The outermost name is that of the failed call nearest to this
        // process.
        if let Some(name) = name {
            return name
                .strip_suffix(at.as_str())
                .is_some_and(|node| node.is_empty() || node.ends_with(' '));
        }
        current = error.source();
    }
    false
}

/// A worker's channel whose failed calls name the worker. A failure that
/// is still a gRPC status came from the transport (a refused or reset
/// connection, an HTTP/2 error) or from the worker's admission of the call,
/// not from a task: DataFusion Distributed decodes a task's own errors.
/// Such a failure gets the worker's name as its context, on every call and
/// every stream the call returns. The error itself, and so its
/// classification, is unchanged.
struct NamedWorkerChannel {
    /// The context, naming the worker.
    failure: Arc<str>,
    inner: Box<dyn WorkerChannel>,
}

impl NamedWorkerChannel {
    fn naming(&self) -> impl Fn(DataFusionError) -> DataFusionError + Clone + Send + 'static {
        let failure = Arc::clone(&self.failure);
        move |error| name_worker(&failure, error)
    }
}

/// `error` in the context `failure` when it is a gRPC status.
fn name_worker(failure: &str, error: DataFusionError) -> DataFusionError {
    let status = crate::error::find_error::<tonic::Status>(&error).is_some()
        || crate::error::find_error::<Box<tonic::Status>>(&error).is_some();
    if status {
        DataFusionError::Context(failure.to_string(), Box::new(error))
    } else {
        error
    }
}

#[async_trait]
impl WorkerChannel for NamedWorkerChannel {
    async fn coordinator_channel(
        &mut self,
        headers: http::HeaderMap,
        c2w_stream: BoxStream<'static, CoordinatorToWorkerMsg>,
    ) -> Result<BoxStream<'static, Result<WorkerToCoordinatorMsg, DataFusionError>>, DataFusionError>
    {
        let naming = self.naming();
        let stream = self
            .inner
            .coordinator_channel(headers, c2w_stream)
            .await
            .map_err(naming.clone())?;
        Ok(stream.map_err(naming).boxed())
    }

    async fn execute_task(
        &mut self,
        headers: http::HeaderMap,
        request: ExecuteTaskRequest,
        metrics: ExecutionPlanMetricsSet,
        task_ctx: &Arc<TaskContext>,
    ) -> Result<Vec<BoxStream<'static, Result<RecordBatch, DataFusionError>>>, DataFusionError>
    {
        let naming = self.naming();
        let streams = self
            .inner
            .execute_task(headers, request, metrics, task_ctx)
            .await
            .map_err(naming.clone())?;
        Ok(streams
            .into_iter()
            .map(|stream| stream.map_err(naming.clone()).boxed())
            .collect())
    }

    async fn get_worker_info(
        &mut self,
        request: GetWorkerInfoRequest,
    ) -> Result<GetWorkerInfoResponse, DataFusionError> {
        let naming = self.naming();
        self.inner.get_worker_info(request).await.map_err(naming)
    }
}

type ProbeResponse = Arc<Mutex<Option<http::HeaderMap>>>;

/// Adds the pool secret, wire version and the process selected by the plan.
/// Reconnecting a cached transport never changes that process identity.
#[derive(Clone)]
pub(crate) struct WorkerTransport {
    inner: Channel,
    authorization: Option<http::HeaderValue>,
    protocol: http::HeaderValue,
    instance: Option<http::HeaderValue>,
    reservation: Option<http::HeaderValue>,
    response_headers: Option<ProbeResponse>,
}

impl Service<http::Request<tonic::body::Body>> for WorkerTransport {
    type Response = http::Response<tonic::body::Body>;
    type Error = tonic::transport::Error;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut request: http::Request<tonic::body::Body>) -> Self::Future {
        if let Some(authorization) = &self.authorization {
            request
                .headers_mut()
                .insert(http::header::AUTHORIZATION, authorization.clone());
        }
        request
            .headers_mut()
            .insert(PROTOCOL_HEADER, self.protocol.clone());
        request.headers_mut().remove(INSTANCE_HEADER);
        if let Some(instance) = &self.instance {
            request
                .headers_mut()
                .insert(INSTANCE_HEADER, instance.clone());
        }
        request.headers_mut().remove(RESERVATION_HEADER);
        if let Some(reservation) = &self.reservation {
            request
                .headers_mut()
                .insert(RESERVATION_HEADER, reservation.clone());
        }
        let response = self.inner.call(request);
        let response_headers = self.response_headers.clone();
        Box::pin(async move {
            let response = response.await?;
            if let Some(headers) = response_headers {
                *headers
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                    Some(response.headers().clone());
            }
            Ok(response)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn member(spec: &str) -> PoolMember {
        PoolMember::parse(spec).unwrap()
    }

    #[test]
    fn members_parse_and_validate() {
        let a = member("node-a=http://10.0.0.1:8080, http://10.0.0.1:7070");
        assert_eq!(a.node_id, "node-a");
        assert_eq!(a.http_url.as_str(), "http://10.0.0.1:8080/");
        assert_eq!(a.worker_url.as_str(), "http://10.0.0.1:7070/");
        for bad in [
            "node-a",
            "node-a=http://h:1",
            "=http://h:1,http://h:2",
            "bad id=http://h:1,http://h:2",
            "a=ftp://h:1,http://h:2",
            "a=http://h:1,https://h:2",
            "a=http://h:1,not a url",
            "a=http://h:1,http://h:2/#supplied-instance",
        ] {
            assert!(PoolMember::parse(bad).is_err(), "{bad} parsed");
        }

        let b = member("node-b=http://10.0.0.2:8080,http://10.0.0.2:7070");
        let config = |members: Vec<PoolMember>| PoolConfig::new(members);
        assert!(NodePool::new("node-a", "v", config(vec![a.clone(), b.clone()])).is_ok());
        assert!(NodePool::new("node-c", "v", config(vec![a.clone(), b.clone()])).is_err());
        assert!(NodePool::new("node-a", "v", config(vec![a.clone(), a.clone()])).is_err());
        let mut shared_worker = b.clone();
        shared_worker.worker_url = a.worker_url.clone();
        assert!(NodePool::new("node-a", "v", config(vec![a.clone(), shared_worker])).is_err());
        let mut no_interval = config(vec![a]);
        no_interval.probe_interval = Duration::ZERO;
        assert!(NodePool::new("node-a", "v", no_interval).is_err());
    }

    #[test]
    fn secrets_are_validated_and_never_printed() {
        for bad in [
            "short",
            "has a space in it, too long",
            "tab\tseparated-secret-value",
        ] {
            assert!(PoolSecret::new(bad).is_err(), "{bad} accepted");
        }
        let secret = PoolSecret::new("0123456789abcdef").unwrap();
        assert_eq!(format!("{secret:?}"), "PoolSecret(<redacted>)");
        let mut config = PoolConfig::new(vec![member("a=http://h:1,http://h:2")]);
        config.secret = Some(secret.clone());
        assert!(!format!("{config:?}").contains("0123456789abcdef"));
        let authorization = secret.authorization();
        assert!(authorization.is_sensitive());
        assert_eq!(authorization, "Bearer 0123456789abcdef");
    }

    #[test]
    fn transport_failures_and_unavailable_answers_let_other_workers_take_a_share() {
        // tonic builds a status from the transport's error and keeps that
        // error as its source. A call queued on a connection that closed
        // fails as hyper's cancellation (`Cancelled`) the same way.
        let raised = |error: Box<dyn std::error::Error + Send + Sync>, code| {
            let status = tonic::Status::from_error(error);
            assert_eq!(status.code(), code);
            assert!(std::error::Error::source(&status).is_some());
            status
        };
        let refusal = |status| ReservationFailure::Refused {
            status,
            worker: "b at 127.0.0.1:1".to_string(),
        };
        let refused = std::io::Error::from(std::io::ErrorKind::ConnectionRefused);
        for status in [
            tonic::Status::unavailable("the worker is draining"),
            raised(
                Box::new(tonic::ConnectError(Box::new(refused))),
                tonic::Code::Unavailable,
            ),
            raised(Box::new(tonic::TimeoutExpired(())), tonic::Code::Cancelled),
            raised(
                Box::new(std::io::Error::from(std::io::ErrorKind::BrokenPipe)),
                tonic::Code::Unknown,
            ),
        ] {
            let failure = refusal(status);
            assert!(failure.unavailable(), "{failure:?}");
        }
        // The worker's answers, and failures outside the transport.
        for failure in [
            refusal(tonic::Status::cancelled("cancelled")),
            refusal(tonic::Status::resource_exhausted(
                "the worker capacity queue is full",
            )),
            refusal(tonic::Status::internal("invalid reservation")),
            ReservationFailure::Failed(QueryError::new(
                ErrorCode::Cancelled,
                "the query was cancelled",
            )),
            ReservationFailure::Failed(QueryError::new(
                ErrorCode::ExecutionFailed,
                "worker capacity reservation timed out",
            )),
        ] {
            assert!(!failure.unavailable(), "{failure:?}");
        }
    }

    #[tokio::test]
    async fn unreachable_members_are_not_ready_and_others_are_refused() {
        // Nothing listens on these ports.
        let a = member("a=http://127.0.0.1:9,http://127.0.0.1:1");
        let mut config = PoolConfig::new(vec![a]);
        config.probe_timeout = Duration::from_millis(500);
        config.connect_timeout = Duration::from_millis(200);
        let pool = NodePool::new("a", "v", config).unwrap();
        assert!(pool.ready_workers().is_empty());
        assert_eq!(pool.status()[0].state, MemberState::Unknown);
        pool.probe().await;
        let status = pool.status();
        assert_eq!(status[0].state, MemberState::Unreachable);
        assert!(status[0].this_node);
        assert!(pool.resolver().get_urls().is_err());
        let error = pool
            .channels()
            .get_worker_client_for_url(&Url::parse("http://example.com:1").unwrap())
            .await
            .err()
            .unwrap();
        assert!(
            error.to_string().contains("not a query pool worker"),
            "{error}"
        );
        let foreign = pin_worker_url(
            Url::parse("http://example.com:1").unwrap(),
            uuid::Uuid::new_v4(),
        );
        assert!(pool.channels().channel(&foreign).is_err());
        let mut malformed = pool.self_member().worker_url.clone();
        malformed.set_fragment(Some("unrecognized-fragment"));
        assert!(pool.channels().channel(&malformed).is_err());
    }

    /// A worker call that fails in the transport names the worker by node
    /// id and address. The error keeps its status, and with it its code and
    /// the classifications built on the status (a lost connection, which
    /// staged execution retries; a draining worker; a refused pool secret).
    /// A task's own errors are not renamed.
    #[tokio::test]
    async fn transport_failures_name_the_worker_and_keep_their_classification() {
        // Nothing listens on b's worker port.
        let a = member("a=http://127.0.0.1:9,http://127.0.0.1:7");
        let b = member("b=http://127.0.0.1:8,http://127.0.0.1:1");
        let mut config = PoolConfig::new(vec![a, b.clone()]);
        config.connect_timeout = Duration::from_millis(200);
        let pool = NodePool::new("a", "v", config).unwrap();
        let url = pin_worker_url(b.worker_url.clone(), uuid::Uuid::new_v4());
        let mut client = pool
            .channels()
            .get_worker_client_for_url(&url)
            .await
            .unwrap();
        let error = client
            .get_worker_info(GetWorkerInfoRequest {})
            .await
            .err()
            .unwrap();
        let failure = "the call to query worker b at 127.0.0.1:1 failed";
        assert!(error.to_string().starts_with(failure), "{error}");
        let status = crate::error::find_error::<tonic::Status>(&error).unwrap();
        assert_eq!(status.code(), tonic::Code::Unavailable, "{error}");
        assert_eq!(
            QueryError::from_datafusion(&error).code,
            ErrorCode::ExecutionFailed
        );
        // Staged execution, which names the worker of a failed attempt
        // itself, sees that the failure names it already, also as
        // DataFusion Distributed returns a failed call, and names no other
        // worker.
        assert!(names_worker(&error, &url), "{error}");
        assert!(names_worker(&error, &b.worker_url), "{error}");
        for other in ["http://127.0.0.1:7/", "http://127.0.0.1:11/"] {
            assert!(
                !names_worker(&error, &Url::parse(other).unwrap()),
                "{other}"
            );
        }
        assert!(names_worker(
            &DataFusionError::Shared(Arc::new(error)),
            &b.worker_url
        ));

        let mut draining = tonic::Status::unavailable("draining");
        draining.metadata_mut().insert(
            crate::worker::DRAINING_HEADER,
            tonic::metadata::MetadataValue::from_static("1"),
        );
        let statuses = [
            tonic::Status::unknown("transport error"),
            tonic::Status::unavailable("tcp connect error"),
            tonic::Status::cancelled("h2 protocol error: stream reset"),
            tonic::Status::unauthenticated("wrong pool secret"),
            draining,
        ];
        for status in statuses {
            // As DataFusion Distributed and Arrow Flight return them.
            for error in [
                DataFusionError::External(Box::new(status.clone())),
                DataFusionError::External(Box::new(Box::new(status.clone()))),
            ] {
                let message = error.to_string();
                let code = QueryError::from_datafusion(&error).code;
                let classified = (is_unauthenticated(&error), is_draining(&error));
                let named = name_worker(failure, error);
                assert_eq!(
                    named.to_string(),
                    format!("{failure}\ncaused by\n{message}")
                );
                assert!(names_worker(&named, &b.worker_url), "{named}");
                assert_eq!(QueryError::from_datafusion(&named).code, code, "{named}");
                assert_eq!(
                    (is_unauthenticated(&named), is_draining(&named)),
                    classified,
                    "{named}"
                );
                let found = crate::error::find_error::<tonic::Status>(&named).or_else(|| {
                    crate::error::find_error::<Box<tonic::Status>>(&named).map(AsRef::as_ref)
                });
                assert_eq!(found.map(tonic::Status::code), Some(status.code()));
            }
        }
        assert!(is_unauthenticated(&name_worker(
            failure,
            DataFusionError::External(Box::new(tonic::Status::unauthenticated("secret")))
        )));

        // Errors of the task itself, decoded by DataFusion Distributed, and
        // one a task reports as text from a worker it called.
        for error in [
            DataFusionError::Execution("division by zero".to_string()),
            crate::error::wire_error(QueryError::new(
                ErrorCode::IntermediateMissing,
                "object p3 is gone",
            )),
            DataFusionError::Execution(format!("{failure}\ncaused by\nstream reset")),
        ] {
            let message = error.to_string();
            let named = name_worker(failure, error);
            assert!(!names_worker(&named, &b.worker_url), "{named}");
            assert_eq!(named.to_string(), message);
        }
    }

    /// The pool's own calls that reserve a worker's capacity for a
    /// streaming query, and a call to a worker the query holds no
    /// reservation on, name the worker by node id and address when they
    /// fail. Their codes are unchanged.
    #[tokio::test]
    async fn reservation_failures_name_the_worker() {
        // Nothing listens on b's worker port; c's takes connections but
        // never answers.
        let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = silent.local_addr().unwrap().port();
        let a = member("a=http://127.0.0.1:9,http://127.0.0.1:7");
        let b = member("b=http://127.0.0.1:8,http://127.0.0.1:1");
        let c = member(&format!("c=http://127.0.0.1:6,http://127.0.0.1:{port}"));
        let mut config = PoolConfig::new(vec![a, b.clone(), c.clone()]);
        config.connect_timeout = Duration::from_millis(200);
        let pool = NodePool::new("a", "v", config).unwrap();
        let channels = pool.channels();
        let pinned =
            |member: &PoolMember| pin_worker_url(member.worker_url.clone(), uuid::Uuid::new_v4());
        let request = |operation: Operation| ReservationRequest {
            operation: operation as i32,
            request_id: uuid::Uuid::new_v4().to_string(),
            query_id: "a.q1".to_string(),
            slots: 1,
            token: uuid::Uuid::new_v4().to_string(),
        };
        for operation in [Operation::Reserve, Operation::Renew, Operation::Release] {
            let error = channels
                .reservation(&pinned(&b), request(operation))
                .await
                .unwrap_err();
            assert_eq!(error.code, ErrorCode::ExecutionFailed, "{error:?}");
            assert!(
                error.message.starts_with(
                    "worker capacity reservation failed on query worker b at 127.0.0.1:1: "
                ),
                "{error:?}"
            );
        }
        // A renewal waits 2 s for its answer.
        let error = channels
            .reservation(&pinned(&c), request(Operation::Renew))
            .await
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ExecutionFailed, "{error:?}");
        assert_eq!(
            error.message,
            format!("worker capacity reservation timed out on query worker c at 127.0.0.1:{port}")
        );
        drop(silent);
        // DataFusion Distributed asks for a worker the pipeline reserved
        // nothing on.
        let error = channels
            .with_reservations(ReservationTokens::default())
            .get_worker_client_for_url(&pinned(&b))
            .await
            .err()
            .unwrap();
        let classified = QueryError::from_datafusion(&error);
        assert_eq!(classified.code, ErrorCode::ResourcesExhausted, "{error}");
        assert_eq!(
            classified.message,
            "no live pipeline reservation for the selected query worker b at 127.0.0.1:1"
        );
    }

    /// Failures name a worker after the node the current membership gives
    /// its address, else after the node that had it when the query started,
    /// else by the address alone.
    #[test]
    fn workers_are_named_after_the_current_membership_first() {
        let a = member("a=http://127.0.0.1:9,http://127.0.0.1:7");
        let b = member("b=http://127.0.0.1:8,http://127.0.0.1:1");
        let pool = NodePool::new("a", "v", PoolConfig::new(vec![a.clone(), b.clone()])).unwrap();
        let pinned =
            |member: &PoolMember| pin_worker_url(member.worker_url.clone(), uuid::Uuid::new_v4());
        // The channels of a query that starts now.
        let started = pool.channels().snapshot();
        assert_eq!(started.worker_name(&pinned(&b)), "b at 127.0.0.1:1");
        // a and b leave; c joins at b's worker address.
        pool.channels()
            .replace_allowed(WorkerNames::from([(b.worker_url.clone(), "c".to_string())]));
        assert_eq!(started.worker_name(&pinned(&b)), "c at 127.0.0.1:1");
        assert_eq!(started.worker_name(&pinned(&a)), "a at 127.0.0.1:7");
        let outside = Url::parse("http://127.0.0.1:5/").unwrap();
        assert_eq!(started.worker_name(&outside), "at 127.0.0.1:5");
    }

    #[tokio::test]
    async fn each_worker_process_has_channels_of_its_own() {
        let a = member("a=http://127.0.0.1:9,http://127.0.0.1:7");
        let b = member("b=http://127.0.0.1:8,http://127.0.0.1:1");
        let pool = NodePool::new("a", "v", PoolConfig::new(vec![a.clone(), b])).unwrap();
        let channels = pool.channels();
        let first = pin_worker_url(a.worker_url.clone(), uuid::Uuid::new_v4());
        let restarted = pin_worker_url(a.worker_url.clone(), uuid::Uuid::new_v4());
        for cache in [&channels.inner.channels, &channels.inner.control_channels] {
            for url in [&first, &first, &restarted, &a.worker_url, &a.worker_url] {
                channels.cached_channel(url, cache).unwrap();
            }
            // A process's calls share its channel, its next process has one
            // of its own, and calls that pin no process share the address's.
            let cache = cache.lock().unwrap();
            let mut keys: Vec<&Url> = cache.iter().map(|(key, _)| key).collect();
            keys.sort();
            let mut expected = vec![&first, &restarted, &a.worker_url];
            expected.sort();
            assert_eq!(keys, expected);
            // Each member's unpinned channel and its latest two processes'.
            assert_eq!(cache.cap().get(), 6);
        }
        // A worker outside the pool is refused, pinned or not.
        let outside = Url::parse("http://127.0.0.1:5/").unwrap();
        assert!(channels
            .channel(&pin_worker_url(outside.clone(), uuid::Uuid::new_v4()))
            .is_err());
        assert!(channels.channel(&outside).is_err());
    }

    #[tokio::test]
    async fn a_huge_probe_interval_or_wait_does_not_overflow_the_clock() {
        // Nothing listens on these ports.
        let mut config = PoolConfig::new(vec![member("a=http://127.0.0.1:9,http://127.0.0.1:1")]);
        config.probe_interval = Duration::MAX;
        config.probe_timeout = Duration::from_millis(500);
        config.connect_timeout = Duration::from_millis(200);
        let pool = NodePool::new("a", "v", config).unwrap();
        let mut probing = tokio::spawn(pool.probe_forever());
        // The first round runs at once, and the next one is decades away.
        tokio::time::timeout(Duration::from_secs(5), async {
            while pool.status()[0].state == MemberState::Unknown {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(200), &mut probing)
                .await
                .is_err(),
            "the probe loop ended"
        );
        // A wait for a ready member lasts as long as asked.
        for wait in [Duration::MAX, pool.placement_wait()] {
            assert!(tokio::time::timeout(
                Duration::from_millis(100),
                pool.wait_ready_workers(wait)
            )
            .await
            .is_err());
        }
        probing.abort();
    }
}

#[cfg(test)]
#[path = "pool_registration_tests.rs"]
mod registration_tests;
