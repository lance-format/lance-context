//! SQL worker discovery under its own etcd namespace. StoreRegistry remains
//! authoritative for tables. No query task or result is persisted here.

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use etcd_client::{Client, Compare, CompareOp, GetOptions, GetResponse, PutOptions, Txn, TxnOp};
use lance_context_core::etcd::EtcdConfig;
use lance_context_query::error::{ErrorCode, QueryError};
use lance_context_query::pool::PoolMember;
use lance_context_query::pool_registration::{
    MembershipSnapshot, WorkerRegistration, WorkerRegistry,
};
use lance_context_query::service::validate_node_id;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use uuid::Uuid;

use crate::sql::SqlArgs;

/// Open the existing etcd service only when SQL registration is explicitly
/// configured. Disabled SQL and static pools perform no discovery I/O.
pub async fn connect_registry(
    args: &SqlArgs,
    etcd: &EtcdConfig,
) -> Result<Option<Arc<dyn WorkerRegistry>>, String> {
    if !args.sql_enabled {
        return Ok(None);
    }
    let Some(name) = &args.sql_pool_registry else {
        return Ok(None);
    };
    validate_node_id(name).map_err(|error| format!("SQL_POOL_REGISTRY: {}", error.message))?;
    if args
        .sql_pool
        .as_deref()
        .is_none_or(|value| value.trim().is_empty())
    {
        return Err("SQL_POOL_REGISTRY needs SQL_POOL with this node's addresses".into());
    }
    if !(1..=4096).contains(&args.sql_pool_max_members) {
        return Err("SQL_POOL_MAX_MEMBERS must be between 1 and 4096".into());
    }
    if !(10..=300).contains(&args.sql_registration_lease_seconds) {
        return Err("SQL_REGISTRATION_LEASE_SECONDS must be between 10 and 300".into());
    }
    let client = etcd
        .connect()
        .await
        .map_err(|error| format!("SQL_POOL_REGISTRY: {error}"))?;
    Ok(Some(Arc::new(EtcdWorkerRegistry::new(
        client,
        format!("{}/sql/pools/{name}/nodes/", etcd.prefix()),
        args.sql_pool_max_members,
        args.sql_registration_lease_seconds as i64,
    ))))
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    format_version: u32,
    node_id: String,
    http_url: String,
    worker_url: String,
    instance_id: String,
    protocol: String,
}

impl From<&WorkerRegistration> for Record {
    fn from(value: &WorkerRegistration) -> Self {
        Self {
            format_version: 1,
            node_id: value.member.node_id.clone(),
            http_url: value.member.http_url.to_string(),
            worker_url: value.member.worker_url.to_string(),
            instance_id: value.instance_id.to_string(),
            protocol: value.version.clone(),
        }
    }
}

impl Record {
    fn decode(bytes: &[u8]) -> Result<WorkerRegistration, QueryError> {
        if bytes.len() > 8192 {
            return Err(error("worker registration exceeds the record size limit"));
        }
        let record: Self =
            serde_json::from_slice(bytes).map_err(|_| error("invalid worker registration JSON"))?;
        if record.format_version != 1 || record.protocol.is_empty() || record.protocol.len() > 1024
        {
            return Err(error("unsupported worker registration format or protocol"));
        }
        let instance_id = Uuid::parse_str(&record.instance_id)
            .ok()
            .filter(|value| !value.is_nil())
            .ok_or_else(|| error("invalid registered worker instance"))?;
        let member = PoolMember::parse(&format!(
            "{}={},{}",
            record.node_id, record.http_url, record.worker_url
        ))?;
        if member.node_id != record.node_id {
            return Err(error("invalid registered node ID"));
        }
        Ok(WorkerRegistration {
            member,
            instance_id,
            version: record.protocol,
        })
    }
}

#[derive(Default)]
struct Registration {
    lease: Option<i64>,
    value: Option<Vec<u8>>,
    published: bool,
    terminal: Option<String>,
}

struct EtcdWorkerRegistry {
    client: Client,
    prefix: String,
    max_members: usize,
    lease_seconds: i64,
    registration: Mutex<Registration>,
    #[cfg(test)]
    stall_reads: std::sync::atomic::AtomicBool,
}

impl fmt::Debug for EtcdWorkerRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EtcdWorkerRegistry")
            .field("prefix", &self.prefix)
            .field("max_members", &self.max_members)
            .field("lease_seconds", &self.lease_seconds)
            .finish_non_exhaustive()
    }
}

fn error(message: impl Into<String>) -> QueryError {
    QueryError::new(ErrorCode::PoolUnavailable, message)
}

fn rpc_error(error: etcd_client::Error) -> QueryError {
    // The client error does not include credentials; the configured etcd
    // username/password and TLS key never enter registration records.
    self::error(format!("SQL worker registry RPC failed: {error}"))
}

impl EtcdWorkerRegistry {
    fn new(client: Client, prefix: String, max_members: usize, lease_seconds: i64) -> Self {
        Self {
            client,
            prefix,
            max_members,
            lease_seconds,
            registration: Mutex::default(),
            #[cfg(test)]
            stall_reads: std::sync::atomic::AtomicBool::new(false),
        }
    }

    async fn read(&self, client: &mut Client) -> Result<GetResponse, QueryError> {
        #[cfg(test)]
        if self.stall_reads.load(std::sync::atomic::Ordering::SeqCst) {
            std::future::pending::<()>().await;
        }
        let response = client
            .get(
                self.prefix.clone(),
                Some(
                    GetOptions::new()
                        .with_prefix()
                        .with_limit((self.max_members + 1) as i64),
                ),
            )
            .await
            .map_err(rpc_error)?;
        if response.more() || response.kvs().len() > self.max_members {
            return Err(error("SQL worker registry exceeds SQL_POOL_MAX_MEMBERS"));
        }
        Ok(response)
    }

    fn records(&self, response: &GetResponse) -> Result<Vec<WorkerRegistration>, QueryError> {
        response
            .kvs()
            .iter()
            .map(|kv| {
                let record = Record::decode(kv.value())?;
                if kv.lease() == 0
                    || kv.key() != format!("{}{}", self.prefix, record.member.node_id).as_bytes()
                {
                    return Err(error(
                        "worker registration has no lease or names another node",
                    ));
                }
                Ok(record)
            })
            .collect()
    }

    fn lost(state: &mut Registration, message: &str) -> QueryError {
        state.terminal = Some(message.into());
        error(message)
    }

    async fn renew(
        &self,
        client: &mut Client,
        state: &mut Registration,
    ) -> Result<i64, QueryError> {
        let Some(lease) = state.lease else {
            let response = client
                .lease_grant(self.lease_seconds, None)
                .await
                .map_err(rpc_error)?;
            if response.id() == 0 || response.ttl() <= 0 {
                return Err(error("SQL worker registry did not grant a lease"));
            }
            // Save before any cancellable publish RPC. An ambiguous response
            // retries this same lease/value, never replaces a competing node.
            state.lease = Some(response.id());
            return Ok(response.ttl());
        };
        let (mut keeper, mut stream) = match client.lease_keep_alive(lease).await {
            Ok(value) => value,
            Err(etcd_client::Error::LeaseKeepAliveError(reason)) if reason == "lease not found" => {
                return Err(Self::lost(
                    state,
                    "SQL worker registration lease was lost; restart this node",
                ));
            }
            Err(error) => return Err(rpc_error(error)),
        };
        // etcd-client consumes the stream's initial response when opening it.
        keeper.keep_alive().await.map_err(rpc_error)?;
        let reply = stream
            .message()
            .await
            .map_err(rpc_error)?
            .ok_or_else(|| error("SQL worker lease renewal stream ended"))?;
        if reply.id() != lease || reply.ttl() <= 0 {
            return Err(Self::lost(
                state,
                "SQL worker registration lease was lost; restart this node",
            ));
        }
        Ok(reply.ttl())
    }
}

#[async_trait]
impl WorkerRegistry for EtcdWorkerRegistry {
    async fn refresh(&self, local: &WorkerRegistration) -> Result<MembershipSnapshot, QueryError> {
        let started = Instant::now();
        let mut state = self.registration.lock().await;
        if let Some(reason) = &state.terminal {
            return Err(error(reason.clone()));
        }
        let value = serde_json::to_vec(&Record::from(local))
            .map_err(|_| error("cannot encode worker registration"))?;
        Record::decode(&value)?;
        if state
            .value
            .as_ref()
            .is_some_and(|previous| previous != &value)
        {
            return Err(Self::lost(
                &mut state,
                "a worker registration cannot change process or endpoints",
            ));
        }
        state.value = Some(value.clone());
        let key = format!("{}{}", self.prefix, local.member.node_id);
        let mut client = self.client.clone();
        // A slow linearizable membership read must not starve the keep-alive
        // of a lease we already own. A failed read still closes admission;
        // successful renewal alone never authorizes a membership snapshot.
        let renewed_ttl = if state.lease.is_some() {
            Some(self.renew(&mut client, &mut state).await?)
        } else {
            None
        };
        let mut read = self.read(&mut client).await?;
        let records = self.records(&read)?;
        let own = read.kvs().iter().find(|kv| kv.key() == key.as_bytes());
        if let Some(own) = own {
            if state.lease != Some(own.lease()) || own.value() != value {
                return Err(Self::lost(&mut state, "SQL_NODE_ID is registered by another process; choose a unique node ID or wait for its lease to expire"));
            }
            state.published = true;
        } else if state.published {
            return Err(Self::lost(
                &mut state,
                "SQL worker registration disappeared; restart this node",
            ));
        } else if records.len() >= self.max_members {
            return Err(error("SQL worker registry is full"));
        }
        if records.iter().any(|entry| {
            entry.member.node_id != local.member.node_id
                && (entry.member.http_url == local.member.http_url
                    || entry.member.worker_url == local.member.worker_url
                    || entry.instance_id == local.instance_id)
        }) {
            return Err(Self::lost(
                &mut state,
                "another SQL node registered the same endpoint or process",
            ));
        }
        let ttl = match renewed_ttl {
            Some(ttl) => ttl,
            None => self.renew(&mut client, &mut state).await?,
        };
        let lease = state.lease.expect("renew grants or confirms a lease");
        if !state.published {
            let revision = read
                .header()
                .ok_or_else(|| error("worker registry read has no revision"))?
                .revision();
            let result = client
                .txn(
                    Txn::new()
                        .when(vec![
                            Compare::version(key.clone(), CompareOp::Equal, 0),
                            // Every current key must predate the bounded read. A concurrent
                            // join or endpoint change invalidates the capacity/uniqueness
                            // check; lease expiry only frees capacity and is harmless.
                            Compare::mod_revision(
                                self.prefix.clone(),
                                CompareOp::Less,
                                revision
                                    .checked_add(1)
                                    .ok_or_else(|| error("worker registry revision overflow"))?,
                            )
                            .with_prefix(),
                        ])
                        .and_then(vec![TxnOp::put(
                            key.clone(),
                            value.clone(),
                            Some(PutOptions::new().with_lease(lease)),
                        )]),
                )
                .await
                .map_err(rpc_error)?;
            if !result.succeeded() {
                return Err(error(
                    "SQL membership changed during registration; retrying the same lease",
                ));
            }
            state.published = true;
        }
        // Use a final linearizable read after lease renewal/publication to
        // confirm the exact owned value and produce one complete snapshot.
        read = self.read(&mut client).await?;
        if !read
            .kvs()
            .iter()
            .any(|kv| kv.key() == key.as_bytes() && kv.lease() == lease && kv.value() == value)
        {
            return Err(Self::lost(
                &mut state,
                "SQL worker registration changed during refresh; restart this node",
            ));
        }
        let revision = read
            .header()
            .ok_or_else(|| error("worker registry read has no revision"))?
            .revision();
        Ok(MembershipSnapshot {
            revision: u64::try_from(revision)
                .map_err(|_| error("invalid worker registry revision"))?,
            members: self.records(&read)?,
            valid_until: started + Duration::from_secs(ttl as u64),
        })
    }

    async fn unregister(&self, local: &WorkerRegistration) -> Result<(), QueryError> {
        let mut state = self.registration.lock().await;
        let value = serde_json::to_vec(&Record::from(local))
            .map_err(|_| error("cannot encode worker registration"))?;
        if state
            .value
            .as_ref()
            .is_some_and(|previous| previous != &value)
        {
            return Err(error("cannot release another worker's registration"));
        }
        state.terminal = Some("SQL worker registration was released".into());
        if let Some(lease) = state.lease {
            self.client
                .clone()
                .lease_revoke(lease)
                .await
                .map_err(rpc_error)?;
            state.lease = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local(name: &str, port: u16) -> WorkerRegistration {
        WorkerRegistration {
            member: PoolMember::parse(&format!(
                "{name}=http://127.0.0.1:{port},http://127.0.0.1:{}",
                port + 1
            ))
            .unwrap(),
            instance_id: Uuid::new_v4(),
            version: lance_context_query::pool::PROTOCOL_VERSION.into(),
        }
    }

    async fn fixture(max_members: usize, ttl: i64) -> EtcdWorkerRegistry {
        let endpoints =
            std::env::var("ETCD_TEST_ENDPOINTS").unwrap_or_else(|_| "http://127.0.0.1:2379".into());
        let client = Client::connect(endpoints.split(',').collect::<Vec<_>>(), None)
            .await
            .unwrap();
        EtcdWorkerRegistry::new(
            client,
            format!("/sql-registration-test/{}/nodes/", Uuid::new_v4()),
            max_members,
            ttl,
        )
    }

    fn another(registry: &EtcdWorkerRegistry) -> EtcdWorkerRegistry {
        EtcdWorkerRegistry::new(
            registry.client.clone(),
            registry.prefix.clone(),
            registry.max_members,
            registry.lease_seconds,
        )
    }

    #[tokio::test]
    async fn disabled_sql_and_static_pools_do_not_connect_to_etcd() {
        use clap::Parser;
        let settings =
            crate::config::ServerConfig::parse_from(["server", "--sql-pool-registry", "unused"]);
        assert!(connect_registry(&settings.sql, &EtcdConfig::default())
            .await
            .unwrap()
            .is_none());
        let settings = crate::config::ServerConfig::parse_from(["server", "--sql-enabled"]);
        assert!(connect_registry(&settings.sql, &EtcdConfig::default())
            .await
            .unwrap()
            .is_none());
        let settings = crate::config::ServerConfig::parse_from([
            "server",
            "--sql-enabled",
            "--sql-pool-registry",
            "pool",
        ]);
        assert!(connect_registry(&settings.sql, &EtcdConfig::default())
            .await
            .unwrap_err()
            .contains("needs SQL_POOL"));
    }

    #[tokio::test]
    #[ignore = "requires isolated ETCD_TEST_ENDPOINTS"]
    async fn leased_membership_refuses_duplicates_and_fences_old_incarnations() {
        let registry = fixture(3, 10).await;
        let a = local("a", 1000);
        let b = local("b", 2000);
        let second = another(&registry);
        assert_eq!(registry.refresh(&a).await.unwrap().members, vec![a.clone()]);
        let members = second.refresh(&b).await.unwrap().members;
        assert_eq!(members, vec![a.clone(), b.clone()]);
        assert_eq!(registry.refresh(&a).await.unwrap().members, members);
        let endpoint_alias = another(&registry);
        let mut alias = local("c", 4000);
        alias.member.worker_url = b.member.worker_url.clone();
        assert!(endpoint_alias
            .refresh(&alias)
            .await
            .unwrap_err()
            .message
            .contains("same endpoint"));
        assert_eq!(registry.refresh(&a).await.unwrap().members, members);
        let old_lease = registry.registration.lock().await.lease.unwrap();
        let duplicate = another(&registry);
        let replacement = local("a", 3000);
        assert!(duplicate
            .refresh(&replacement)
            .await
            .unwrap_err()
            .message
            .contains("another process"));
        let key = format!("{}a", registry.prefix);
        assert_eq!(
            registry
                .client
                .clone()
                .get(key.as_str(), None)
                .await
                .unwrap()
                .kvs()[0]
                .lease(),
            old_lease
        );
        registry
            .client
            .clone()
            .lease_revoke(old_lease)
            .await
            .unwrap();
        assert!(registry
            .refresh(&a)
            .await
            .unwrap_err()
            .message
            .contains("lease was lost"));
        let fresh = another(&registry);
        fresh.refresh(&replacement).await.unwrap();
        let new_lease = fresh.registration.lock().await.lease.unwrap();
        assert_ne!(old_lease, new_lease);
        assert!(
            registry.refresh(&a).await.is_err(),
            "a lost incarnation must not register itself again"
        );
        let _ = registry.unregister(&a).await;
        assert_eq!(
            fresh
                .client
                .clone()
                .get(key.as_str(), None)
                .await
                .unwrap()
                .kvs()[0]
                .lease(),
            new_lease
        );
        fresh.unregister(&replacement).await.unwrap();
        second.unregister(&b).await.unwrap();
        assert!(fresh
            .read(&mut fresh.client.clone())
            .await
            .unwrap()
            .kvs()
            .is_empty());
    }

    #[tokio::test]
    #[ignore = "requires isolated ETCD_TEST_ENDPOINTS"]
    async fn simultaneous_joins_cannot_exceed_the_registered_member_bound() {
        let first = fixture(1, 10).await;
        let second = another(&first);
        let a = local("a", 1000);
        let b = local("b", 2000);
        let (one, two) = futures::join!(first.refresh(&a), second.refresh(&b));
        assert_eq!(
            usize::from(one.is_ok()) + usize::from(two.is_ok()),
            1,
            "{one:?}, {two:?}"
        );
        assert_eq!(
            first
                .read(&mut first.client.clone())
                .await
                .unwrap()
                .kvs()
                .len(),
            1
        );
        if one.is_ok() {
            first.unregister(&a).await.unwrap();
            second.refresh(&b).await.unwrap();
            second.unregister(&b).await.unwrap();
        } else {
            second.unregister(&b).await.unwrap();
            first.refresh(&a).await.unwrap();
            first.unregister(&a).await.unwrap();
        }
        assert!(first
            .read(&mut first.client.clone())
            .await
            .unwrap()
            .kvs()
            .is_empty());
    }

    #[tokio::test]
    #[ignore = "requires isolated ETCD_TEST_ENDPOINTS"]
    async fn expired_registration_requires_a_new_process_identity() {
        let first = fixture(2, 1).await;
        let a = local("a", 1000);
        first.refresh(&a).await.unwrap();
        let key = format!("{}a", first.prefix);
        let mut client = first.client.clone();
        tokio::time::timeout(Duration::from_secs(10), async {
            while !client
                .get(key.as_str(), None)
                .await
                .unwrap()
                .kvs()
                .is_empty()
            {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .unwrap();
        assert!(first
            .refresh(&a)
            .await
            .unwrap_err()
            .message
            .contains("lease was lost"));
        let fresh = another(&first);
        let replacement = local("a", 1000);
        let snapshot = fresh.refresh(&replacement).await.unwrap();
        assert_eq!(snapshot.members, vec![replacement.clone()]);
        assert_ne!(snapshot.members[0].instance_id, a.instance_id);
        assert!(first.refresh(&a).await.is_err());
        fresh.unregister(&replacement).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires isolated ETCD_TEST_ENDPOINTS"]
    async fn membership_read_timeouts_do_not_starve_lease_renewal() {
        use std::sync::atomic::Ordering;

        let registry = fixture(2, 1).await;
        let a = local("a", 1000);
        registry.refresh(&a).await.unwrap();
        let lease = registry.registration.lock().await.lease.unwrap();
        // Model a stalled membership read while the lease endpoint remains
        // responsive. Cancellation must not skip renewing our existing lease.
        registry.stall_reads.store(true, Ordering::SeqCst);
        let until = Instant::now() + Duration::from_secs(3);
        while Instant::now() < until {
            assert!(
                tokio::time::timeout(Duration::from_millis(150), registry.refresh(&a))
                    .await
                    .is_err()
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        registry.stall_reads.store(false, Ordering::SeqCst);
        let response = registry
            .client
            .clone()
            .get(format!("{}a", registry.prefix), None)
            .await
            .unwrap();
        assert!(
            response.kvs().first().is_some_and(|kv| kv.lease() == lease),
            "membership read timeouts must not starve a responsive lease endpoint"
        );
        assert_eq!(registry.refresh(&a).await.unwrap().members, vec![a.clone()]);
        assert_eq!(registry.registration.lock().await.lease, Some(lease));
        registry.unregister(&a).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires isolated ETCD_TEST_ENDPOINTS"]
    async fn malformed_unleased_and_oversized_registry_reads_fail_closed() {
        let registry = fixture(2, 10).await;
        let a = local("a", 1000);
        let mut client = registry.client.clone();
        let key = format!("{}intruder", registry.prefix);
        for value in [
            b"not json".to_vec(),
            vec![b' '; 8193],
            serde_json::to_vec(&Record::from(&local("intruder", 2000))).unwrap(),
        ] {
            client.put(key.as_str(), value, None).await.unwrap();
            assert!(registry.refresh(&a).await.is_err());
            assert!(!registry.registration.lock().await.published);
        }
        client
            .put(format!("{}b", registry.prefix), "{}", None)
            .await
            .unwrap();
        client
            .put(format!("{}c", registry.prefix), "{}", None)
            .await
            .unwrap();
        assert!(registry
            .refresh(&a)
            .await
            .unwrap_err()
            .message
            .contains("MAX_MEMBERS"));
        client
            .delete(
                registry.prefix.clone(),
                Some(etcd_client::DeleteOptions::new().with_prefix()),
            )
            .await
            .unwrap();
        assert_eq!(registry.refresh(&a).await.unwrap().members, vec![a.clone()]);
        registry.unregister(&a).await.unwrap();
    }
}
