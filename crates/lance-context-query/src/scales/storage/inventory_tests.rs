use std::fmt::{Display, Formatter};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use async_trait::async_trait;
use datafusion::execution::memory_pool::GreedyMemoryPool;
use futures::stream::BoxStream;
use object_store::memory::InMemory;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore as Provider, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

use super::*;

// The fixture has 64 logical partitions sharing two physical objects. The
// fixed allocation is admitted before it can deduplicate these references.
const INVENTORY_BYTES: usize = 128 * std::mem::size_of::<(&str, Option<u64>)>();

fn pool(limit: usize) -> Arc<dyn MemoryPool> {
    Arc::new(GreedyMemoryPool::new(limit))
}

#[derive(Debug, Default)]
struct Observations {
    listed: AtomicUsize,
    active: AtomicUsize,
    prefix: Mutex<Option<Path>>,
}

struct ListingGuard(Arc<Observations>);

impl Drop for ListingGuard {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Clone, Copy, Debug)]
enum Tail {
    End,
    Fail,
    Wait,
}

#[derive(Debug)]
struct InventoryStore {
    inner: InMemory,
    available: Arc<Vec<(String, u64)>>,
    abandoned: usize,
    tail: Tail,
    observations: Arc<Observations>,
}

impl Display for InventoryStore {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("InventoryStore")
    }
}

#[async_trait]
impl Provider for InventoryStore {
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
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let prefix = prefix.cloned().expect("stage prefix");
        *self.observations.prefix.lock().unwrap() = Some(prefix.clone());
        self.observations.active.fetch_add(1, Ordering::SeqCst);
        let guard = ListingGuard(Arc::clone(&self.observations));
        let available = Arc::clone(&self.available);
        let total = available.len() + self.abandoned;
        let tail = self.tail;
        // Generate abandoned keys only as the stream is polled. The fixture
        // itself retains just the small set of explicitly available objects.
        futures::stream::unfold((0, guard), move |(index, guard)| {
            let available = Arc::clone(&available);
            let prefix = prefix.clone();
            async move {
                if index == total {
                    match tail {
                        Tail::End => return None,
                        Tail::Fail => {
                            return Some((
                                Err(object_store::Error::Generic {
                                    store: "InventoryStore",
                                    source: "inventory listing failed".into(),
                                }),
                                (index + 1, guard),
                            ));
                        }
                        Tail::Wait => futures::future::pending::<()>().await,
                    }
                }
                if index > total {
                    return None;
                }
                let (location, size) = match available.get(index) {
                    Some((name, size)) => (prefix.join(name.as_str()), *size),
                    None => (prefix.join(format!("abandoned-{index:08}.arrow")), 1),
                };
                guard.0.listed.fetch_add(1, Ordering::SeqCst);
                Some((
                    Ok(ObjectMeta {
                        location,
                        last_modified: SystemTime::UNIX_EPOCH.into(),
                        size,
                        e_tag: None,
                        version: None,
                    }),
                    (index + 1, guard),
                ))
            }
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

async fn fixture(
    available: &[(&str, u64)],
    abandoned: usize,
    tail: Tail,
) -> (ScalesStorage, StageManifest, Arc<Observations>) {
    let observations = Arc::new(Observations::default());
    let mut storage = ScalesStorage::open(
        Arc::new(ObjectStoreRegistry::default()),
        "memory://inventory/outputs",
        None,
    )
    .await
    .unwrap()
    .with_retention(Duration::from_secs(123))
    .unwrap();
    storage.store = Arc::new(ObjectStore::new(
        Arc::new(InventoryStore {
            inner: InMemory::new(),
            available: Arc::new(
                available
                    .iter()
                    .map(|(name, bytes)| (name.to_string(), *bytes))
                    .collect(),
            ),
            abandoned,
            tail,
            observations: Arc::clone(&observations),
        }),
        url::Url::parse("memory://inventory").unwrap(),
        None,
        None,
        false,
        // Available files precede generated abandoned keys: this is unordered.
        false,
        4,
        0,
        None,
    ));
    let prefix = storage.stage_prefix("owner.instance.query", 3);
    let manifest = StageManifest {
        query: "owner.instance.query".into(),
        stage: 3,
        generation: 2,
        tasks: vec![CommittedTask {
            task: 0,
            attempt: 2,
            worker: "worker".into(),
            partitions: (0..64)
                .map(|partition| PartitionObject {
                    path: prefix.clone().join("data.arrow").to_string(),
                    bytes: 100,
                    rows: 5,
                    batches: 1,
                    index: Some(PartitionIndex {
                        path: prefix.clone().join("data.index").to_string(),
                        bytes: 512,
                        data_bytes: 6400,
                        sha256: [0; 32],
                        partition,
                        partitions: 64,
                    }),
                })
                .collect(),
        }],
    };
    (storage, manifest, observations)
}

#[tokio::test]
async fn inventory_discards_abandoned_objects_and_deduplicates_shared_files() {
    let (storage, manifest, observations) = fixture(
        &[("data.arrow", 6400), ("data.index", 512)],
        20_000,
        Tail::End,
    )
    .await;
    let pool = pool(INVENTORY_BYTES);
    let present = storage
        .committed_stage_objects(&manifest.query, manifest.stage, &manifest, &pool)
        .await
        .unwrap();
    assert_eq!(present.len(), 2);
    for (path, bytes) in manifest.objects().flat_map(PartitionObject::stored_objects) {
        assert_eq!(present.get(path), Some(&bytes));
    }
    assert_eq!(observations.listed.load(Ordering::SeqCst), 20_002);
    assert_eq!(observations.active.load(Ordering::SeqCst), 0);
    assert_eq!(
        observations.prefix.lock().unwrap().as_ref(),
        Some(&storage.stage_prefix(&manifest.query, manifest.stage))
    );
    assert_eq!(pool.reserved(), INVENTORY_BYTES);
    drop(present);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn missing_and_wrong_sized_committed_data_and_indexes_remain_visible() {
    for (data, index) in [
        (None, Some(512)),
        (Some(6400), None),
        (Some(6399), Some(512)),
        (Some(6400), Some(511)),
        (None, None),
    ] {
        let available: Vec<_> = data
            .map(|bytes| ("data.arrow", bytes))
            .into_iter()
            .chain(index.map(|bytes| ("data.index", bytes)))
            .collect();
        let (storage, manifest, observations) = fixture(&available, 7, Tail::End).await;
        let pool = pool(INVENTORY_BYTES);
        let present = storage
            .committed_stage_objects(&manifest.query, manifest.stage, &manifest, &pool)
            .await
            .unwrap();
        let object = &manifest.tasks[0].partitions[0];
        assert_eq!(present.get(object.path.as_str()).copied(), data);
        assert_eq!(
            present
                .get(object.index.as_ref().unwrap().path.as_str())
                .copied(),
            index
        );
        assert_eq!(present.len(), available.len());
        assert_eq!(observations.active.load(Ordering::SeqCst), 0);
        drop(present);
        assert_eq!(pool.reserved(), 0);
    }
}

#[tokio::test]
async fn a_late_listing_error_is_not_a_successful_inventory() {
    for empty in [false, true] {
        let (storage, mut manifest, observations) =
            fixture(&[("data.arrow", 6400), ("data.index", 512)], 7, Tail::Fail).await;
        if empty {
            manifest.tasks.clear();
        }
        let pool = pool(INVENTORY_BYTES);
        let error = storage
            .committed_stage_objects(&manifest.query, manifest.stage, &manifest, &pool)
            .await
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::IntermediateUnavailable);
        assert!(error.message.contains("inventory listing failed"));
        assert_eq!(observations.listed.load(Ordering::SeqCst), 9);
        assert_eq!(observations.active.load(Ordering::SeqCst), 0);
        assert_eq!(pool.reserved(), 0);
    }
}

#[tokio::test]
async fn cancelling_inventory_drops_the_listing_without_background_work() {
    let (storage, manifest, observations) =
        fixture(&[("data.arrow", 6400), ("data.index", 512)], 0, Tail::Wait).await;
    let pool = pool(INVENTORY_BYTES);
    {
        let inventory =
            storage.committed_stage_objects(&manifest.query, manifest.stage, &manifest, &pool);
        tokio::pin!(inventory);
        assert!(futures::poll!(&mut inventory).is_pending());
        assert_eq!(observations.listed.load(Ordering::SeqCst), 2);
        assert_eq!(observations.active.load(Ordering::SeqCst), 1);
        assert_eq!(pool.reserved(), INVENTORY_BYTES);
    }
    assert_eq!(observations.active.load(Ordering::SeqCst), 0);
    assert_eq!(pool.reserved(), 0);
    tokio::task::yield_now().await;
    assert_eq!(observations.listed.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn inventory_refuses_before_listing_and_empty_manifests_need_no_buffer() {
    for limit in [0, INVENTORY_BYTES - 1] {
        let (storage, manifest, observations) =
            fixture(&[("data.arrow", 6400)], 7, Tail::End).await;
        let pool = pool(limit);
        let error = storage
            .committed_stage_objects(&manifest.query, manifest.stage, &manifest, &pool)
            .await
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::ResourcesExhausted);
        assert!(observations.prefix.lock().unwrap().is_none());
        assert_eq!(observations.listed.load(Ordering::SeqCst), 0);
        assert_eq!(observations.active.load(Ordering::SeqCst), 0);
        assert_eq!(pool.reserved(), 0);
    }
    let (storage, mut manifest, observations) = fixture(&[], 7, Tail::End).await;
    manifest.tasks.clear();
    let pool = pool(0);
    let present = storage
        .committed_stage_objects(&manifest.query, manifest.stage, &manifest, &pool)
        .await
        .unwrap();
    assert_eq!(present.len(), 0);
    assert_eq!(observations.listed.load(Ordering::SeqCst), 7);
    assert_eq!(observations.active.load(Ordering::SeqCst), 0);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn returned_inventories_share_the_query_budget_until_the_caller_drops_them() {
    let (storage, manifest, _) =
        fixture(&[("data.arrow", 6400), ("data.index", 512)], 0, Tail::End).await;
    let (next_storage, next_manifest, next_observations) =
        fixture(&[("data.arrow", 6400), ("data.index", 512)], 0, Tail::End).await;
    let pool = pool(INVENTORY_BYTES);
    let retained = storage
        .committed_stage_objects(&manifest.query, manifest.stage, &manifest, &pool)
        .await
        .unwrap();
    assert_eq!(retained.len(), 2);
    let error = next_storage
        .committed_stage_objects(
            &next_manifest.query,
            next_manifest.stage,
            &next_manifest,
            &pool,
        )
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert!(next_observations.prefix.lock().unwrap().is_none());
    assert_eq!(pool.reserved(), INVENTORY_BYTES);
    drop(retained);
    assert_eq!(pool.reserved(), 0);
    let retried = next_storage
        .committed_stage_objects(
            &next_manifest.query,
            next_manifest.stage,
            &next_manifest,
            &pool,
        )
        .await
        .unwrap();
    assert_eq!(retried.len(), 2);
    assert_eq!(next_observations.active.load(Ordering::SeqCst), 0);
    drop(retried);
    assert_eq!(pool.reserved(), 0);
}
