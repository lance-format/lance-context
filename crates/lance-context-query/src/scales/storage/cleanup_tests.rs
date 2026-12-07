use std::fmt::{Display, Formatter};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use async_trait::async_trait;
use futures::stream::{self, BoxStream};
use object_store::memory::InMemory;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore as Provider, ObjectStoreExt, PutMultipartOptions, PutOptions, PutResult,
};
use tokio::sync::Semaphore;

use super::*;

const OBJECTS: usize = 20_000;
const IO_PARALLELISM: usize = 4;

#[derive(Debug)]
struct Observations {
    objects: usize,
    listed: AtomicUsize,
    completed: AtomicUsize,
    in_flight: AtomicUsize,
    maximum_in_flight: AtomicUsize,
    permits: Semaphore,
    missing: Option<usize>,
    fail_delete: AtomicBool,
    fail_list: AtomicBool,
    missing_listing_at: AtomicUsize,
}

struct DeleteGuard(Arc<Observations>);

impl Drop for DeleteGuard {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A lazy provider with observable, cancellable deletes. No object-key list is
/// preallocated by the fixture; the provider yields each key when polled.
#[derive(Debug)]
struct CleanupStore {
    inner: InMemory,
    observations: Arc<Observations>,
}

impl Display for CleanupStore {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("CleanupStore")
    }
}

fn failure(message: &'static str) -> object_store::Error {
    object_store::Error::Generic {
        store: "CleanupStore",
        source: message.into(),
    }
}

#[async_trait]
impl Provider for CleanupStore {
    async fn put_opts(
        &self,
        location: &Path,
        bytes: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, bytes, options).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, options).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        let observations = Arc::clone(&self.observations);
        stream::try_unfold(
            (locations, observations),
            |(mut locations, observations)| async move {
                let Some(location) = locations.try_next().await? else {
                    return Ok(None);
                };
                let in_flight = observations.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                observations
                    .maximum_in_flight
                    .fetch_max(in_flight, Ordering::SeqCst);
                let guard = DeleteGuard(Arc::clone(&observations));
                observations.permits.acquire().await.unwrap().forget();
                tokio::task::yield_now().await;
                let index: usize = location
                    .filename()
                    .unwrap()
                    .strip_prefix("object-")
                    .unwrap()
                    .parse()
                    .unwrap();
                if observations.missing == Some(index) {
                    return Err(object_store::Error::NotFound {
                        path: location.to_string(),
                        source: "another cleanup already removed this object".into(),
                    });
                }
                if index == 7 && observations.fail_delete.swap(false, Ordering::SeqCst) {
                    return Err(failure("injected delete failure"));
                }
                observations.completed.fetch_add(1, Ordering::SeqCst);
                drop(guard);
                Ok(Some((location, (locations, observations))))
            },
        )
        .boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let prefix = prefix.cloned().unwrap_or_default();
        let observations = Arc::clone(&self.observations);
        stream::iter(0..observations.objects)
            .map(move |index| {
                observations.listed.fetch_add(1, Ordering::SeqCst);
                if observations.missing_listing_at.load(Ordering::SeqCst) == index {
                    return Err(object_store::Error::NotFound {
                        path: prefix.to_string(),
                        source: "injected missing listing".into(),
                    });
                }
                if observations.fail_list.load(Ordering::SeqCst) {
                    return Err(failure("injected listing failure"));
                }
                Ok(ObjectMeta {
                    location: prefix.clone().join(format!("object-{index:08}")),
                    last_modified: SystemTime::UNIX_EPOCH.into(),
                    size: 1,
                    e_tag: None,
                    version: None,
                })
            })
            .boxed()
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

async fn observed_storage(
    objects: usize,
    permits: usize,
    missing: Option<usize>,
) -> (ScalesStorage, Arc<Observations>) {
    let observations = Arc::new(Observations {
        objects,
        listed: AtomicUsize::new(0),
        completed: AtomicUsize::new(0),
        in_flight: AtomicUsize::new(0),
        maximum_in_flight: AtomicUsize::new(0),
        permits: Semaphore::new(permits),
        missing,
        fail_delete: AtomicBool::new(false),
        fail_list: AtomicBool::new(false),
        missing_listing_at: AtomicUsize::new(usize::MAX),
    });
    let mut storage = ScalesStorage::open(
        Arc::new(ObjectStoreRegistry::default()),
        "memory://cleanup/outputs",
        None,
    )
    .await
    .unwrap();
    storage.store = Arc::new(ObjectStore::new(
        Arc::new(CleanupStore {
            inner: InMemory::new(),
            observations: Arc::clone(&observations),
        }),
        url::Url::parse("memory://cleanup").unwrap(),
        None,
        None,
        false,
        true,
        IO_PARALLELISM,
        0,
        None,
    ));
    (storage, observations)
}

#[tokio::test]
async fn missing_objects_do_not_abandon_remaining_deletions() {
    let (storage, observations) = observed_storage(31, 31, Some(7)).await;
    storage.remove_query("gone").await.unwrap();
    assert_eq!(observations.listed.load(Ordering::SeqCst), 31);
    assert_eq!(observations.completed.load(Ordering::SeqCst), 30);
    assert_eq!(observations.in_flight.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn large_prefix_cleanup_completes_with_bounded_concurrent_deletes() {
    let (storage, observations) = observed_storage(OBJECTS, OBJECTS, None).await;
    storage.remove_query("large").await.unwrap();
    assert_eq!(observations.listed.load(Ordering::SeqCst), OBJECTS);
    assert_eq!(observations.completed.load(Ordering::SeqCst), OBJECTS);
    assert_eq!(observations.in_flight.load(Ordering::SeqCst), 0);
    let peak = observations.maximum_in_flight.load(Ordering::SeqCst);
    assert!(peak > 1, "cleanup serialized all provider round trips");
    assert!(peak <= storage.store.io_parallelism());
}

#[tokio::test]
async fn slow_deletes_bound_listing_and_cancellation_drops_pending_requests() {
    let (storage, observations) = observed_storage(OBJECTS, 0, None).await;
    {
        let removal = storage.remove_query("cancelled");
        tokio::pin!(removal);
        assert!(futures::poll!(&mut removal).is_pending());
        assert_eq!(
            observations.in_flight.load(Ordering::SeqCst),
            storage.store.io_parallelism()
        );
        assert!(observations.listed.load(Ordering::SeqCst) <= storage.store.io_parallelism());
        assert_eq!(observations.completed.load(Ordering::SeqCst), 0);
    }
    assert_eq!(observations.in_flight.load(Ordering::SeqCst), 0);
    let listed = observations.listed.load(Ordering::SeqCst);
    tokio::task::yield_now().await;
    assert_eq!(observations.listed.load(Ordering::SeqCst), listed);
    observations.permits.add_permits(OBJECTS);
    storage.remove_query("cancelled").await.unwrap();
    assert_eq!(observations.completed.load(Ordering::SeqCst), OBJECTS);
}

#[tokio::test]
async fn provider_failure_is_visible_and_releases_requests_before_retry() {
    let (storage, observations) = observed_storage(31, 62, None).await;
    observations.fail_delete.store(true, Ordering::SeqCst);
    let error = storage.remove_query("failed").await.unwrap_err();
    assert_eq!(error.code, ErrorCode::IntermediateUnavailable);
    assert!(error.message.contains("injected delete failure"));
    assert_eq!(observations.in_flight.load(Ordering::SeqCst), 0);
    assert!(observations.completed.load(Ordering::SeqCst) < 31);
    storage.remove_query("failed").await.unwrap();
    assert_eq!(observations.in_flight.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn listing_failure_is_visible_without_starting_deletes() {
    let (storage, observations) = observed_storage(31, 31, None).await;
    observations.fail_list.store(true, Ordering::SeqCst);
    let error = storage.remove_query("failed").await.unwrap_err();
    assert_eq!(error.code, ErrorCode::IntermediateUnavailable);
    assert!(error.message.contains("injected listing failure"));
    assert_eq!(observations.maximum_in_flight.load(Ordering::SeqCst), 0);
    assert_eq!(observations.completed.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn listing_not_found_is_reported_and_cancels_pending_deletes() {
    for missing_at in [0, 7] {
        let (storage, observations) = observed_storage(31, 31, None).await;
        observations
            .missing_listing_at
            .store(missing_at, Ordering::SeqCst);
        let error = storage.remove_query("failed-listing").await.unwrap_err();
        assert_eq!(error.code, ErrorCode::IntermediateUnavailable);
        assert!(error
            .message
            .contains("cannot remove intermediate objects under"));
        assert!(observations.listed.load(Ordering::SeqCst) > missing_at);
        assert!(observations.completed.load(Ordering::SeqCst) < 31);
        assert_eq!(observations.in_flight.load(Ordering::SeqCst), 0);
    }
}

#[tokio::test]
async fn local_cleanup_removes_directories_and_preserves_sibling_attempts_and_queries() {
    for scheme in ["file", "file-object-store"] {
        let temporary = tempfile::tempdir().unwrap();
        let storage = ScalesStorage::open(
            Arc::new(ObjectStoreRegistry::default()),
            &format!("{scheme}://{}/outputs", temporary.path().display()),
            None,
        )
        .await
        .unwrap()
        .with_retention(Duration::from_secs(60))
        .unwrap();
        let attempt = AttemptId {
            query: "query".to_string(),
            stage: 1,
            task: 0,
            attempt: 0,
        };
        let sibling = AttemptId {
            attempt: 1,
            ..attempt.clone()
        };
        let independent = storage.query_prefix("independent").join("keep");
        for path in [
            storage.partition_path(&attempt, 0),
            storage.partition_path(&sibling, 0),
            independent.clone(),
        ] {
            storage
                .store
                .inner
                .put(&path, PutPayload::from_static(b"x"))
                .await
                .unwrap();
        }
        storage.remove_attempt(&attempt).await.unwrap();
        assert!(!std::path::Path::new(&lance_io::local::to_local_path(
            &storage.attempt_prefix(&attempt)
        ))
        .exists());
        assert!(storage
            .store
            .exists(&storage.partition_path(&sibling, 0))
            .await
            .unwrap());
        storage.remove_query(&attempt.query).await.unwrap();
        assert!(!std::path::Path::new(&lance_io::local::to_local_path(
            &storage.query_prefix(&attempt.query)
        ))
        .exists());
        assert!(storage.store.exists(&independent).await.unwrap());
        storage.remove_query(&attempt.query).await.unwrap();
        storage.remove_attempt(&attempt).await.unwrap();
    }
}

#[tokio::test(start_paused = true)]
async fn expired_local_queries_also_remove_their_empty_directories() {
    use std::collections::HashSet;

    use crate::scales::RetentionSweep;
    use crate::service::{new_instance_id, QueryId};

    for scheme in ["file", "file-object-store"] {
        let temporary = tempfile::tempdir().unwrap();
        let storage = ScalesStorage::open(
            Arc::new(ObjectStoreRegistry::default()),
            &format!("{scheme}://{}/outputs", temporary.path().display()),
            None,
        )
        .await
        .unwrap()
        .with_retention(Duration::from_secs(1))
        .unwrap();
        let query = QueryId::new("expiry", &new_instance_id()).to_string();
        let prefix = storage.query_prefix(&query);
        storage
            .store
            .inner
            .put(&prefix.clone().join("data"), PutPayload::from_static(b"x"))
            .await
            .unwrap();
        let mut sweep = RetentionSweep::new(storage, Duration::from_secs(1));
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 0);
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(sweep.sweep(&HashSet::new()).await.unwrap(), 1);
        assert!(!std::path::Path::new(&lance_io::local::to_local_path(&prefix)).exists());
    }
}
