//! The pool of homogeneous query nodes.
//!
//! Membership is static: every node is configured with the same member list,
//! itself included. Each member serves the public SQL API over HTTP, which
//! other members forward requests to when the member owns the query, and an
//! internal worker endpoint (gRPC) that executes distributed tasks for any
//! member's queries.
//!
//! A background probe asks every member's worker for its build version.
//! Distributed plans place tasks only on members whose last answer was this
//! node's exact version, so every task reaches a compatible worker at a
//! concrete address; a member that stops answering is left out of new plans
//! until it answers again, and so is a member that answers it is draining
//! while it finishes the tasks it has. A query already running on a member
//! that fails is not retried: it fails with an explicit error.
//!
//! Worker connections are only made to member addresses. A plan received from
//! another node cannot make this node connect anywhere else. With a pool
//! secret, every worker call carries it and workers refuse calls without it.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime};

use async_trait::async_trait;
use datafusion::common::DataFusionError;
use datafusion_distributed::grpc::{create_worker_client, BoxCloneSyncChannel};
use datafusion_distributed::{
    ChannelResolver, GetWorkerInfoRequest, WorkerChannel, WorkerResolver,
};
use futures::future::join_all;
use tonic::codegen::{http, Context, Poll, Service};
use tonic::transport::{Channel, Endpoint};
use url::Url;

use crate::error::{ErrorCode, QueryError};
use crate::service::validate_node_id;
use crate::telemetry;

/// The version string every node of a pool must report. Nodes only exchange
/// tasks with nodes of the same version.
pub const PROTOCOL_VERSION: &str = concat!(
    "lance-context-query/",
    env!("CARGO_PKG_VERSION"),
    " datafusion-distributed/3.0.0"
);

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
    /// Required on every worker call between members when set.
    pub secret: Option<PoolSecret>,
    /// Bound on establishing a worker connection.
    pub connect_timeout: Duration,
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
        Self {
            members,
            secret: None,
            connect_timeout: Duration::from_secs(2),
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
    /// Answered with this node's version; tasks may be placed on it.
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
}

#[derive(Debug, Clone, Default)]
struct Probe {
    state: MemberState,
    version: Option<String>,
    error: Option<String>,
    checked_at: Option<SystemTime>,
}

/// The pool as seen by one node.
#[derive(Debug)]
pub struct NodePool {
    self_id: String,
    version: String,
    config: PoolConfig,
    members: BTreeMap<String, PoolMember>,
    probes: RwLock<BTreeMap<String, Probe>>,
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
        let mut members = BTreeMap::new();
        let mut http_urls = std::collections::HashSet::new();
        let mut worker_urls = std::collections::HashSet::new();
        for member in &config.members {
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
        let channels = PoolChannels::new(&config, worker_urls);
        Ok(Arc::new(Self {
            self_id: self_id.to_string(),
            version: version.into(),
            config,
            members,
            probes: RwLock::new(BTreeMap::new()),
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
        &self.members[&self.self_id]
    }

    pub fn member(&self, node_id: &str) -> Option<&PoolMember> {
        self.members.get(node_id)
    }

    pub fn members(&self) -> impl Iterator<Item = &PoolMember> {
        self.members.values()
    }

    pub fn size(&self) -> usize {
        self.members.len()
    }

    fn probes(&self) -> std::sync::RwLockReadGuard<'_, BTreeMap<String, Probe>> {
        self.probes
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Worker URLs tasks may be placed on, ordered by node id: the members
    /// whose last probe answered with this node's version.
    pub fn ready_workers(&self) -> Vec<Url> {
        let probes = self.probes();
        self.members
            .values()
            .filter(|member| {
                probes
                    .get(&member.node_id)
                    .is_some_and(|probe| probe.state == MemberState::Ready)
            })
            .map(|member| member.worker_url.clone())
            .collect()
    }

    /// Every member's last probe.
    pub fn status(&self) -> Vec<MemberStatus> {
        let probes = self.probes();
        self.members
            .values()
            .map(|member| {
                let probe = probes.get(&member.node_id).cloned().unwrap_or_default();
                MemberStatus {
                    node_id: member.node_id.clone(),
                    http_url: member.http_url.to_string(),
                    worker_url: member.worker_url.to_string(),
                    this_node: member.node_id == self.self_id,
                    state: probe.state,
                    version: probe.version,
                    error: probe.error,
                    checked_at: probe
                        .checked_at
                        .map(|at| chrono::DateTime::<chrono::Utc>::from(at).to_rfc3339()),
                }
            })
            .collect()
    }

    /// Probe every member once, concurrently.
    pub async fn probe(&self) {
        let results = join_all(self.members.values().map(|member| async move {
            let outcome = tokio::time::timeout(
                self.config.probe_timeout,
                self.worker_version(&member.worker_url),
            )
            .await;
            let probe = match outcome {
                Ok(Ok(version)) if version == self.version => Probe {
                    state: MemberState::Ready,
                    version: Some(version),
                    error: None,
                    checked_at: Some(SystemTime::now()),
                },
                Ok(Ok(version)) => Probe {
                    state: MemberState::Incompatible,
                    error: Some(format!(
                        "reports version {version:?}, this node runs {:?}",
                        self.version
                    )),
                    version: Some(version),
                    checked_at: Some(SystemTime::now()),
                },
                Ok(Err(error)) if is_unauthenticated(&error) => Probe {
                    state: MemberState::Incompatible,
                    version: None,
                    error: Some("refuses this node's query pool secret".to_string()),
                    checked_at: Some(SystemTime::now()),
                },
                Ok(Err(error)) if is_draining(&error) => Probe {
                    state: MemberState::Draining,
                    version: None,
                    error: None,
                    checked_at: Some(SystemTime::now()),
                },
                Ok(Err(error)) => Probe {
                    state: MemberState::Unreachable,
                    version: None,
                    error: Some(error.to_string()),
                    checked_at: Some(SystemTime::now()),
                },
                Err(_) => Probe {
                    state: MemberState::Unreachable,
                    version: None,
                    error: Some(format!(
                        "no answer within {} ms",
                        self.config.probe_timeout.as_millis()
                    )),
                    checked_at: Some(SystemTime::now()),
                },
            };
            (member.node_id.clone(), probe)
        }))
        .await;
        let mut probes = self
            .probes
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (node_id, probe) in results {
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
        let ready = probes
            .values()
            .filter(|probe| probe.state == MemberState::Ready)
            .count();
        drop(probes);
        telemetry::pool_probed(ready);
    }

    async fn worker_version(&self, url: &Url) -> Result<String, DataFusionError> {
        let mut client = self.channels.get_worker_client_for_url(url).await?;
        Ok(client
            .get_worker_info(GetWorkerInfoRequest {})
            .await?
            .version)
    }

    /// Probe every `probe_interval` until the returned task is dropped.
    pub fn probe_forever(
        self: &Arc<Self>,
    ) -> impl std::future::Future<Output = ()> + Send + 'static {
        let pool = Arc::downgrade(self);
        let interval = self.config.probe_interval;
        async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                ticker.tick().await;
                let Some(pool) = pool.upgrade() else {
                    return;
                };
                pool.probe().await;
            }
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
}

struct ChannelsInner {
    allowed: std::collections::HashSet<Url>,
    authorization: Option<http::HeaderValue>,
    connect_timeout: Duration,
    keepalive_interval: Duration,
    keepalive_timeout: Duration,
    channels: Mutex<HashMap<Url, Channel>>,
}

impl std::fmt::Debug for PoolChannels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolChannels")
            .field("members", &self.inner.allowed.len())
            .finish()
    }
}

impl PoolChannels {
    fn new(config: &PoolConfig, allowed: std::collections::HashSet<Url>) -> Self {
        Self {
            inner: Arc::new(ChannelsInner {
                allowed,
                authorization: config.secret.as_ref().map(PoolSecret::authorization),
                connect_timeout: config.connect_timeout,
                keepalive_interval: config.keepalive_interval,
                keepalive_timeout: config.keepalive_timeout,
                channels: Mutex::new(HashMap::new()),
            }),
        }
    }

    /// The `authorization` value calls carry, when the pool has a secret.
    pub(crate) fn authorization(&self) -> Option<&http::HeaderValue> {
        self.inner.authorization.as_ref()
    }

    fn channel(&self, url: &Url) -> Result<Channel, DataFusionError> {
        if !self.inner.allowed.contains(url) {
            return Err(QueryError::new(
                ErrorCode::Internal,
                format!("refusing to connect to {url}: not a query pool worker"),
            )
            .into_datafusion());
        }
        let mut channels = self
            .inner
            .channels
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(channel) = channels.get(url) {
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
        let channel = endpoint.connect_lazy();
        channels.insert(url.clone(), channel.clone());
        Ok(channel)
    }
}

#[async_trait]
impl ChannelResolver for PoolChannels {
    async fn get_worker_client_for_url(
        &self,
        url: &Url,
    ) -> Result<Box<dyn WorkerChannel>, DataFusionError> {
        let channel = self.channel(url)?;
        Ok(create_worker_client(match &self.inner.authorization {
            Some(authorization) => BoxCloneSyncChannel::new(Authorized {
                inner: channel,
                authorization: authorization.clone(),
            }),
            None => BoxCloneSyncChannel::new(channel),
        }))
    }
}

/// A worker channel whose calls carry the pool secret.
#[derive(Clone)]
struct Authorized {
    inner: Channel,
    authorization: http::HeaderValue,
}

impl Service<http::Request<tonic::body::Body>> for Authorized {
    type Response = http::Response<tonic::body::Body>;
    type Error = tonic::transport::Error;
    type Future = <Channel as Service<http::Request<tonic::body::Body>>>::Future;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut request: http::Request<tonic::body::Body>) -> Self::Future {
        request
            .headers_mut()
            .insert(http::header::AUTHORIZATION, self.authorization.clone());
        self.inner.call(request)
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
    }
}
