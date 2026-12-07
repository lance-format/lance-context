//! Automatic cleanup uses a declared owner lifetime and local monotonic time.
//! Object timestamps, clock agreement and a reused node name cannot establish
//! that a foreign query ended. Unknown/legacy directories are left untouched.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::ObjectMeta;
use tokio::time::Instant;

use super::storage::ScalesStorage;
use crate::error::{ErrorCode, QueryError};
use crate::service::QueryId;

const MAX_TRACKED_QUERIES: usize = 1024;
const MAX_LISTED_OBJECTS: usize = 1024;
const MAX_REMOVED_QUERIES: usize = 32;

/// `=` is forbidden in ordinary QueryIds. The declaration survives late writes
/// recreating a cleaned prefix, unlike a sidecar removed with that prefix.
pub(super) fn directory(query: &str, retention: Duration) -> String {
    format!(
        "=v1={}={:09}={query}",
        retention.as_secs(),
        retention.subsec_nanos()
    )
}

fn declaration(name: &str) -> Option<(&str, Duration)> {
    // Bound parsing/allocation even for unrelated objects in a private prefix.
    if name.len() > 160 {
        return None;
    }
    let rest = name.strip_prefix("=v1=")?;
    let (seconds, rest) = rest.split_once('=')?;
    let (nanos, query) = rest.split_once('=')?;
    let seconds = seconds.parse::<u64>().ok()?;
    let nanos = nanos.parse::<u32>().ok()?;
    if nanos >= 1_000_000_000 || QueryId::parse(query).is_err() {
        return None;
    }
    let retention = Duration::new(seconds, nanos);
    (!retention.is_zero() && directory(query, retention) == name).then_some((query, retention))
}

struct Observed {
    query: String,
    since: Instant,
    retention: Duration,
}

/// One service's bounded observations. Losing this state on restart only
/// postpones deletion. Discovery resumes the same listing stream across ticks;
/// lexical offsets would miss objects on unordered stores.
pub(crate) struct RetentionSweep {
    storage: ScalesStorage,
    retention: Duration,
    observed: HashMap<String, Observed>,
    listing: Option<BoxStream<'static, lance::Result<ObjectMeta>>>,
}

impl RetentionSweep {
    pub(crate) fn new(storage: ScalesStorage, retention: Duration) -> Self {
        Self {
            storage,
            retention,
            observed: HashMap::new(),
            listing: None,
        }
    }

    /// Discover a bounded chunk and remove a bounded number of expired queries.
    /// Cancellation or deletion failure retains observations for another tick.
    /// When full, tracking waits for slots; cleanup is eventual after writes
    /// quiesce, rather than a bucket-capacity or immediate-reclamation guarantee.
    pub(crate) async fn sweep(&mut self, live: &HashSet<String>) -> Result<usize, QueryError> {
        if self.listing.is_none() {
            self.listing = Some(self.storage.store.list(Some(self.storage.root.clone())));
        }
        for _ in 0..MAX_LISTED_OBJECTS {
            let entry = self.listing.as_mut().expect("listing started").next().await;
            let meta = match entry {
                Some(Ok(meta)) => meta,
                Some(Err(error)) => {
                    self.listing = None;
                    return Err(QueryError::new(
                        ErrorCode::IntermediateUnavailable,
                        format!("cannot discover intermediate outputs: {error}"),
                    ));
                }
                None => {
                    self.listing = None;
                    break;
                }
            };
            // Start the clock only after receiving this entry. A slow listing
            // must not backdate the lifetime of an object it has not returned.
            let received = Instant::now();
            let Some(part) = meta
                .location
                .prefix_match(&self.storage.root)
                .and_then(|mut parts| parts.next())
            else {
                continue;
            };
            let name = part.as_ref();
            let Some((query, owner_retention)) = declaration(name) else {
                continue;
            };
            if live.contains(query) {
                self.observed.remove(name);
            } else if self.observed.len() < MAX_TRACKED_QUERIES {
                self.observed.entry(name.to_string()).or_insert(Observed {
                    query: query.to_string(),
                    since: received,
                    retention: owner_retention.max(self.retention),
                });
            }
        }
        let now = Instant::now();
        let expired: Vec<String> = self
            .observed
            .iter()
            .filter(|(_, observed)| {
                !live.contains(&observed.query)
                    && now.duration_since(observed.since) >= observed.retention
            })
            .take(MAX_REMOVED_QUERIES)
            .map(|(name, _)| name.clone())
            .collect();
        let mut removed = 0;
        for name in expired {
            Self::remove(&self.storage, self.storage.root.clone().join(name.as_str())).await?;
            self.observed.remove(&name);
            removed += 1;
        }
        Ok(removed)
    }

    async fn remove(storage: &ScalesStorage, prefix: Path) -> Result<(), QueryError> {
        // Local stores also need empty directories removed. Their directory
        // operation does not collect the deleted object names in a Vec.
        if storage.store.is_local() {
            return match storage.store.remove_dir_all(prefix.clone()).await {
                Ok(()) | Err(lance::Error::NotFound { .. }) => Ok(()),
                Err(error) => Err(QueryError::new(
                    ErrorCode::IntermediateUnavailable,
                    format!("cannot remove expired intermediate prefix {prefix}: {error}"),
                )),
            };
        }
        // Do not collect every listed object or delete receipt. Each prefix
        // can contain arbitrarily many outputs from abandoned attempts.
        storage
            .store
            .list(Some(prefix.clone()))
            .map_err(|error| {
                QueryError::new(
                    ErrorCode::IntermediateUnavailable,
                    format!("cannot list expired intermediate outputs: {error}"),
                )
            })
            .try_for_each(|meta| async move { storage.remove_object(meta.location.as_ref()).await })
            .await?;
        if storage.store.scheme() == "file-object-store" {
            // This local object-store facade needs its now-empty directory
            // entries removed too. Preserve its provider-specific behavior.
            storage
                .store
                .remove_dir_all(prefix)
                .await
                .map_err(|error| {
                    QueryError::new(
                        ErrorCode::IntermediateUnavailable,
                        format!("cannot remove expired intermediate directories: {error}"),
                    )
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::SystemTime;

    use lance::io::ObjectStoreRegistry;
    use object_store::{ObjectStoreExt, PutPayload};

    use super::*;
    use crate::scales::{AttemptId, ScalesRuntime, StageManifest};
    use crate::service::new_instance_id;

    fn query(node: &str) -> String {
        QueryId::new(node, &new_instance_id()).to_string()
    }

    async fn storage() -> ScalesStorage {
        ScalesStorage::open(
            Arc::new(ObjectStoreRegistry::default()),
            &format!("memory://retention-{}/outputs", uuid::Uuid::new_v4()),
            None,
        )
        .await
        .unwrap()
    }

    async fn put(storage: &ScalesStorage, name: &str) -> ObjectMeta {
        let path = storage
            .root
            .clone()
            .join(name)
            .join("s1")
            .join("t0")
            .join("a0")
            .join("data.arrow");
        storage
            .store
            .inner
            .put(&path, PutPayload::from_static(b"output"))
            .await
            .unwrap();
        storage.store.inner.head(&path).await.unwrap()
    }

    async fn objects(storage: &ScalesStorage) -> Vec<ObjectMeta> {
        storage
            .store
            .list(Some(storage.root.clone()))
            .try_collect()
            .await
            .unwrap()
    }

    #[test]
    fn directory_declarations_are_canonical_and_distinct_from_public_ids() {
        let query = query(&"n".repeat(63));
        for retention in [
            Duration::from_nanos(1),
            Duration::new(u64::MAX, 999_999_999),
        ] {
            let name = directory(&query, retention);
            assert!(name.len() <= 160);
            assert!(QueryId::parse(&name).is_err());
            assert_eq!(declaration(&name), Some((query.as_str(), retention)));
        }
        for name in [
            query.clone(),
            directory(&query, Duration::ZERO),
            format!("=v2=60=000000000={query}"),
            format!("=v1=060=000000000={query}"),
            format!("=v1=60=1000000000={query}"),
            format!("=v1=60=0={query}"),
            format!("=v1=-1=000000000={query}"),
            "=v1=60=000000000=not-a-query".to_string(),
            "x".repeat(200),
        ] {
            assert!(declaration(&name).is_none(), "{name}");
        }
    }

    #[tokio::test]
    async fn query_views_share_the_store_and_fetch_limit_and_clean_their_own_paths() {
        let runtime = ScalesRuntime::new(Arc::new(ObjectStoreRegistry::default()), None);
        let uri = format!("memory://views-{}/outputs", uuid::Uuid::new_v4());
        let base = runtime.storage(&uri).await.unwrap();
        let first = runtime
            .query_storage(&uri, Duration::from_secs(30))
            .await
            .unwrap();
        let second = runtime
            .query_storage(&uri, Duration::from_secs(60))
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&base.store, &first.store));
        assert!(Arc::ptr_eq(&first.store, &second.store));
        assert!(Arc::ptr_eq(&base.fetches, &first.fetches));
        assert!(Arc::ptr_eq(&first.fetches, &second.fetches));
        assert!(runtime.query_storage(&uri, Duration::ZERO).await.is_err());
        let query = query("owner");
        let first_directory = directory(&query, Duration::from_secs(30));
        assert_eq!(
            first.query_prefix(&query).filename(),
            Some(first_directory.as_str())
        );
        assert_ne!(base.query_prefix(&query), first.query_prefix(&query));
        assert_ne!(first.query_prefix(&query), second.query_prefix(&query));
        let attempt = AttemptId {
            query: query.clone(),
            stage: 1,
            task: 0,
            attempt: 0,
        };
        put(&base, &directory(&query, Duration::from_secs(30))).await;
        put(&base, &directory(&query, Duration::from_secs(60))).await;
        let manifest = StageManifest {
            query: query.clone(),
            stage: 1,
            generation: 0,
            tasks: vec![],
        };
        assert!(first.commit_manifest(&manifest).await.unwrap());
        assert_eq!(
            first.read_manifest(&query, 1, 0).await.unwrap(),
            Some(manifest)
        );
        assert!(second.read_manifest(&query, 1, 0).await.unwrap().is_none());
        first.remove_attempt(&attempt).await.unwrap();
        assert_eq!(first.stage_objects(&query, 1).await.unwrap().len(), 1);
        assert_eq!(second.stage_objects(&query, 1).await.unwrap().len(), 1);
        first.remove_query(&query).await.unwrap();
        assert!(first.stage_objects(&query, 1).await.unwrap().is_empty());
        assert_eq!(objects(&base).await.len(), 1);
        second.remove_query(&query).await.unwrap();
        assert!(objects(&base).await.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn expiry_waits_for_both_owner_and_local_retention_without_object_clocks() {
        let storage = storage().await;
        let short = directory(&query("short"), Duration::from_secs(10));
        let long = directory(&query("long"), Duration::from_secs(90));
        let mut past = put(&storage, &short).await;
        let mut future = put(&storage, &long).await;
        past.last_modified = SystemTime::UNIX_EPOCH.into();
        future.last_modified = (SystemTime::now() + Duration::from_secs(1_000_000)).into();
        let mut sweep = RetentionSweep::new(storage.clone(), Duration::from_secs(30));
        sweep.listing = Some(futures::stream::iter([Ok(future), Ok(past)]).boxed());
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        tokio::time::advance(Duration::from_secs(29)).await;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 1);
        let left = objects(&storage).await;
        assert_eq!(left.len(), 1);
        assert!(left[0].location.as_ref().contains(&long));
        tokio::time::advance(Duration::from_secs(59)).await;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 1);
        assert!(objects(&storage).await.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn live_queries_and_legacy_or_unknown_directories_are_preserved() {
        let storage = storage().await;
        let query = query("shared-node");
        let name = directory(&query, Duration::from_secs(10));
        put(&storage, &name).await;
        let unknown = [
            query.clone(),
            format!("=v2=10=000000000={query}"),
            "unrelated".to_string(),
        ];
        for name in &unknown {
            put(&storage, name).await;
        }
        let live = HashSet::from([query]);
        let mut sweep = RetentionSweep::new(storage.clone(), Duration::from_secs(1));
        assert_eq!(sweep.sweep(&live).await.unwrap(), 0);
        tokio::time::advance(Duration::from_secs(100)).await;
        assert_eq!(sweep.sweep(&live).await.unwrap(), 0);
        assert_eq!(objects(&storage).await.len(), 4);
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        tokio::time::advance(Duration::from_secs(10)).await;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 1);
        assert_eq!(objects(&storage).await.len(), unknown.len());
    }

    #[tokio::test(start_paused = true)]
    async fn restart_and_late_prefix_recreation_each_wait_a_full_observation_interval() {
        let storage = storage().await;
        let retention = Duration::from_secs(10);
        let name = directory(&query("owner"), retention);
        put(&storage, &name).await;
        let mut sweep = RetentionSweep::new(storage.clone(), retention);
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        tokio::time::advance(Duration::from_secs(9)).await;
        let mut sweep = RetentionSweep::new(storage.clone(), retention);
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        tokio::time::advance(Duration::from_secs(9)).await;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 1);
        put(&storage, &name).await;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        tokio::time::advance(Duration::from_secs(9)).await;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 1);
        assert!(objects(&storage).await.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_slow_listing_does_not_backdate_an_objects_first_observation() {
        let storage = storage().await;
        let meta = put(
            &storage,
            &directory(&query("slow"), Duration::from_secs(60)),
        )
        .await;
        let mut sweep = RetentionSweep::new(storage.clone(), Duration::from_secs(10));
        sweep.listing = Some(
            futures::stream::once(async move {
                tokio::time::sleep(Duration::from_secs(100)).await;
                Ok(meta)
            })
            .boxed(),
        );
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        tokio::time::advance(Duration::from_secs(59)).await;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn cancelled_discovery_preserves_prior_observations() {
        let storage = storage().await;
        let name = directory(&query("cancel"), Duration::from_secs(10));
        let meta = put(&storage, &name).await;
        let mut sweep = RetentionSweep::new(storage.clone(), Duration::from_secs(1));
        sweep.listing = Some(
            futures::stream::iter([Ok(meta)])
                .chain(futures::stream::pending())
                .boxed(),
        );
        assert!(
            tokio::time::timeout(Duration::from_secs(1), sweep.sweep(&HashSet::new()))
                .await
                .is_err()
        );
        let since = sweep.observed[&name].since;
        sweep.listing = None;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        assert_eq!(sweep.observed[&name].since, since);
        tokio::time::advance(Duration::from_secs(9)).await;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 1);
    }

    #[tokio::test]
    async fn discovery_resumes_an_unsorted_stream_after_each_bounded_chunk() {
        let storage = storage().await;
        let retention = Duration::from_secs(3600);
        let z = put(&storage, &directory(&query("z"), retention)).await;
        let a = put(&storage, &directory(&query("a"), retention)).await;
        let m = put(&storage, &directory(&query("m"), retention)).await;
        let entries = (0..MAX_LISTED_OBJECTS)
            .map(move |i| {
                let mut meta = z.clone();
                meta.location = Path::from(format!("{}-{i}", meta.location));
                Ok(meta)
            })
            .chain([Ok(a), Ok(m)]);
        let polls = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&polls);
        let mut sweep = RetentionSweep::new(storage, retention);
        sweep.listing = Some(
            futures::stream::iter(entries)
                .inspect(move |_| {
                    count.fetch_add(1, Ordering::SeqCst);
                })
                .boxed(),
        );
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        assert_eq!(polls.load(Ordering::SeqCst), MAX_LISTED_OBJECTS);
        assert_eq!(sweep.observed.len(), 1);
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        assert_eq!(polls.load(Ordering::SeqCst), MAX_LISTED_OBJECTS + 2);
        assert_eq!(sweep.observed.len(), 3);
        assert!(sweep.listing.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn tracking_and_removals_are_bounded_and_eventually_cover_overflow() {
        let storage = storage().await;
        let retention = Duration::from_secs(1);
        for _ in 0..MAX_TRACKED_QUERIES + 40 {
            put(&storage, &directory(&query("owner"), retention)).await;
        }
        let mut sweep = RetentionSweep::new(storage.clone(), retention);
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        assert_eq!(sweep.observed.len(), MAX_TRACKED_QUERIES);
        for _ in 0..100 {
            tokio::time::advance(retention).await;
            let removed = sweep.sweep(&HashSet::new()).await.unwrap();
            assert!(removed <= MAX_REMOVED_QUERIES);
            assert!(sweep.observed.len() <= MAX_TRACKED_QUERIES);
            if objects(&storage).await.is_empty() {
                return;
            }
        }
        panic!("bounded discovery did not eventually reclaim the remaining prefixes");
    }
}
