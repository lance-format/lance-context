use std::fmt::{Display, Formatter};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use async_trait::async_trait;
use datafusion::execution::memory_pool::GreedyMemoryPool;
use futures::stream::{self, BoxStream};
use futures::StreamExt;
use lance::io::{ObjectStore, ObjectStoreRegistry};
use object_store::memory::InMemory;
use object_store::{
    CopyOptions, GetResult, GetResultPayload, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore as Provider, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use tokio::sync::Notify;

use super::*;
use crate::scales::{CommittedTask, PartitionObject, StageManifest};

#[derive(Clone, Copy, Debug)]
enum Response {
    Good,
    Short,
    Long,
    WrongRange,
    ChangedIdentity,
    WrongSize,
    Unpinned,
    MissingBody,
    ErrorAtEnd,
    Wait,
    SizeOverflow,
}

#[derive(Debug, Default)]
struct Observations {
    body_requests: AtomicUsize,
    active: AtomicUsize,
    ranges: Mutex<Vec<Range<u64>>>,
    reserved: Mutex<Vec<usize>>,
    started: Notify,
}

struct BodyGuard(Arc<Observations>);

impl Drop for BodyGuard {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct ManifestStore {
    inner: InMemory,
    response: Response,
    observations: Arc<Observations>,
    pool: Arc<dyn MemoryPool>,
}

impl Display for ManifestStore {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("ManifestStore")
    }
}

fn failure() -> object_store::Error {
    object_store::Error::Generic {
        store: "ManifestStore",
        source: "manifest body failed after its final bytes".into(),
    }
}

#[async_trait]
impl Provider for ManifestStore {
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
        if options.head {
            let mut result = self.inner.get_opts(location, options).await?;
            match self.response {
                Response::Unpinned => {
                    result.meta.e_tag = None;
                    result.meta.version = None;
                }
                Response::SizeOverflow => result.meta.size = u64::MAX,
                _ => {}
            }
            return Ok(result);
        }
        assert!(options.if_match.is_some() || options.version.is_some());
        let Some(GetRange::Bounded(range)) = &options.range else {
            panic!("manifest bodies must use bounded ranges");
        };
        self.observations
            .body_requests
            .fetch_add(1, Ordering::SeqCst);
        self.observations.ranges.lock().unwrap().push(range.clone());
        self.observations
            .reserved
            .lock()
            .unwrap()
            .push(self.pool.reserved());
        if matches!(self.response, Response::MissingBody) {
            return Err(object_store::Error::NotFound {
                path: location.to_string(),
                source: "manifest disappeared after its metadata was read".into(),
            });
        }
        let mut result = self.inner.get_opts(location, options).await?;
        match self.response {
            Response::Good => return Ok(result),
            Response::WrongRange => {
                result.range.end += 1;
                return Ok(result);
            }
            Response::ChangedIdentity => {
                result.meta.e_tag = Some("different committed object".into());
                return Ok(result);
            }
            Response::WrongSize => {
                result.meta.size += 1;
                return Ok(result);
            }
            Response::Wait => {
                self.observations.active.fetch_add(1, Ordering::SeqCst);
                let guard = BodyGuard(Arc::clone(&self.observations));
                result.payload = GetResultPayload::Stream(
                    stream::unfold(guard, |guard| async move {
                        guard.0.started.notify_one();
                        let result = std::future::pending::<
                            Option<(object_store::Result<Bytes>, BodyGuard)>,
                        >()
                        .await;
                        drop(guard);
                        result
                    })
                    .boxed(),
                );
                return Ok(result);
            }
            _ => {}
        }
        let meta = result.meta.clone();
        let range = result.range.clone();
        let attributes = result.attributes.clone();
        let extensions = result.extensions.clone();
        let bytes = result.bytes().await?;
        let chunks = match self.response {
            Response::Short => vec![Ok(bytes.slice(..bytes.len() - 1))],
            Response::Long => {
                let mut extra = bytes.to_vec();
                extra.push(b'x');
                vec![Ok(Bytes::from(extra))]
            }
            Response::ErrorAtEnd => vec![Ok(bytes), Err(failure())],
            _ => unreachable!(),
        };
        Ok(GetResult {
            payload: GetResultPayload::Stream(stream::iter(chunks).boxed()),
            meta,
            range,
            attributes,
            extensions,
        })
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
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

fn manifest() -> StageManifest {
    StageManifest {
        query: "owner.instance.query".into(),
        stage: 3,
        generation: 2,
        tasks: vec![CommittedTask {
            task: 0,
            attempt: 4,
            worker: "http://worker.example:8000".into(),
            partitions: vec![PartitionObject {
                path: "outputs/unicode-雪/quoted-\"-name.arrow".into(),
                bytes: 173,
                rows: 11,
                batches: 1,
                index: None,
            }],
        }],
    }
}

async fn fixture(
    bytes: &[u8],
    response: Response,
    pool: &Arc<dyn MemoryPool>,
) -> (ScalesStorage, Path, Arc<Observations>) {
    let mut storage = ScalesStorage::open(
        Arc::new(ObjectStoreRegistry::default()),
        "memory://manifest/outputs",
        None,
    )
    .await
    .unwrap()
    .with_chunk_sizes(16, 17);
    storage.fetches = Arc::new(tokio::sync::Semaphore::new(1));
    let original = manifest();
    let path = storage.manifest_path(&original.query, original.stage, original.generation);
    let inner = InMemory::new();
    inner
        .put(&path, PutPayload::from(Bytes::copy_from_slice(bytes)))
        .await
        .unwrap();
    let observations = Arc::new(Observations::default());
    storage.store = Arc::new(ObjectStore::new(
        Arc::new(ManifestStore {
            inner,
            response,
            observations: Arc::clone(&observations),
            pool: Arc::clone(pool),
        }),
        url::Url::parse("memory://manifest").unwrap(),
        None,
        None,
        false,
        false,
        4,
        0,
        None,
    ));
    (storage, path, observations)
}

#[tokio::test]
async fn reads_pin_checked_ranges_and_keep_the_buffer_charged_through_clones() {
    let expected = serde_json::to_vec(&manifest()).unwrap();
    let required = expected.len() + 17;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(required));
    let (storage, path, observations) = fixture(&expected, Response::Good, &pool).await;
    let bytes = storage
        .read_manifest_bytes(&path, &pool)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(bytes.as_ref(), expected);
    let ranges = observations.ranges.lock().unwrap();
    assert_eq!(ranges.len(), expected.len().div_ceil(17));
    assert_eq!(ranges.first().unwrap().start, 0);
    assert_eq!(ranges.last().unwrap().end, expected.len() as u64);
    assert!(ranges.iter().all(|range| range.end - range.start <= 17));
    assert!(ranges.windows(2).all(|pair| pair[0].end == pair[1].start));
    assert!(observations
        .reserved
        .lock()
        .unwrap()
        .iter()
        .all(|reserved| *reserved == required));
    assert_eq!(storage.fetches.available_permits(), 1);
    assert_eq!(pool.reserved(), expected.len());
    let retained = bytes.clone();
    drop(bytes);
    assert_eq!(pool.reserved(), expected.len());
    assert_eq!(
        serde_json::from_slice::<StageManifest>(&retained).unwrap(),
        manifest()
    );
    drop(retained);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn refusal_precedes_body_fetch_and_absence_and_overflow_do_not_allocate() {
    let expected = serde_json::to_vec(&manifest()).unwrap();
    for limit in [0, expected.len() + 16] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
        let (storage, path, observations) = fixture(&expected, Response::Good, &pool).await;
        let error = storage.read_manifest_bytes(&path, &pool).await.unwrap_err();
        assert_eq!(error.code, ErrorCode::ResourcesExhausted);
        assert_eq!(observations.body_requests.load(Ordering::SeqCst), 0);
        assert!(storage
            .read_manifest_bytes(&storage.manifest_path("absent", 0, 0), &pool)
            .await
            .unwrap()
            .is_none());
        assert_eq!(pool.reserved(), 0);
        assert_eq!(storage.fetches.available_permits(), 1);
    }
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(usize::MAX));
    let (storage, path, observations) = fixture(&expected, Response::SizeOverflow, &pool).await;
    assert_eq!(
        storage
            .read_manifest_bytes(&path, &pool)
            .await
            .unwrap_err()
            .code,
        ErrorCode::ResourcesExhausted
    );
    assert_eq!(observations.body_requests.load(Ordering::SeqCst), 0);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn malformed_or_failed_range_responses_never_return_a_manifest_prefix() {
    let expected = serde_json::to_vec(&manifest()).unwrap();
    for response in [
        Response::Short,
        Response::Long,
        Response::WrongRange,
        Response::ChangedIdentity,
        Response::WrongSize,
        Response::Unpinned,
        Response::MissingBody,
        Response::ErrorAtEnd,
    ] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(expected.len() + 17));
        let (storage, path, observations) = fixture(&expected, response, &pool).await;
        let error = storage.read_manifest_bytes(&path, &pool).await.unwrap_err();
        assert_eq!(
            error.code,
            ErrorCode::IntermediateUnavailable,
            "{response:?}"
        );
        assert_eq!(pool.reserved(), 0, "{response:?}");
        assert_eq!(storage.fetches.available_permits(), 1, "{response:?}");
        if matches!(response, Response::Unpinned) {
            assert_eq!(observations.body_requests.load(Ordering::SeqCst), 0);
        }
    }
}

#[tokio::test]
async fn cancelling_a_manifest_body_releases_memory_and_the_fetch_permit() {
    let expected = serde_json::to_vec(&manifest()).unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(expected.len() + 17));
    let (storage, path, observations) = fixture(&expected, Response::Wait, &pool).await;
    let task_storage = storage.clone();
    let task_pool = Arc::clone(&pool);
    let read =
        tokio::spawn(async move { task_storage.read_manifest_bytes(&path, &task_pool).await });
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        observations.started.notified(),
    )
    .await
    .unwrap();
    assert_eq!(observations.active.load(Ordering::SeqCst), 1);
    assert_eq!(storage.fetches.available_permits(), 0);
    assert_eq!(pool.reserved(), expected.len() + 17);
    read.abort();
    assert!(read.await.unwrap_err().is_cancelled());
    assert_eq!(observations.active.load(Ordering::SeqCst), 0);
    assert_eq!(storage.fetches.available_permits(), 1);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn stored_manifest_decode_refuses_a_budget_that_only_fits_encoded_bytes() {
    let original = manifest();
    let expected = serde_json::to_vec(&original).unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(expected.len() + 17));
    let (storage, _, observations) = fixture(&expected, Response::Good, &pool).await;
    let error = storage
        .read_manifest_with_memory(&original.query, original.stage, original.generation, &pool)
        .await
        .expect_err("stored manifest metadata must enter the query memory budget");
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert!(observations.body_requests.load(Ordering::SeqCst) > 0);
    assert_eq!(pool.reserved(), 0);
    assert_eq!(storage.fetches.available_permits(), 1);
}

#[tokio::test]
async fn stored_manifest_metadata_stays_charged_until_the_last_owner_drops() {
    let original = manifest();
    let expected = serde_json::to_vec(&original).unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024));
    let (storage, _, _) = fixture(&expected, Response::Good, &pool).await;
    let selected = storage
        .read_manifest_with_memory(&original.query, original.stage, original.generation, &pool)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(selected.tasks, original.tasks);
    let charged = pool.reserved();
    assert!(
        charged >= selected.tasks[0].partitions[0].path.len(),
        "stored manifest paths must retain their memory charge"
    );
    let other = selected.clone();
    assert_eq!(pool.reserved(), charged);
    drop(selected);
    assert_eq!(pool.reserved(), charged);
    assert_eq!(storage.fetches.available_permits(), 1);
    drop(other);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn admitted_rereads_keep_the_first_commit_and_each_selected_generation() {
    let directory = tempfile::tempdir().unwrap();
    let storage = ScalesStorage::open(
        Arc::new(ObjectStoreRegistry::default()),
        directory.path().to_str().unwrap(),
        None,
    )
    .await
    .unwrap()
    .with_chunk_sizes(16, 17);
    let original = manifest();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024));
    assert!(storage.commit_manifest(&original).await.unwrap());
    let mut competing = original.clone();
    competing.tasks[0].attempt += 1;
    assert!(!storage.commit_manifest(&competing).await.unwrap());
    let mut next = competing;
    next.generation += 1;
    assert!(storage.commit_manifest(&next).await.unwrap());
    for selected in [original, next] {
        let retained = storage
            .read_manifest_with_memory(&selected.query, selected.stage, selected.generation, &pool)
            .await
            .unwrap();
        assert_eq!(retained.as_deref(), Some(&selected));
        assert!(pool.reserved() > 0);
        drop(retained);
        assert_eq!(pool.reserved(), 0);
    }
}

#[tokio::test]
async fn complete_but_invalid_json_fails_and_releases_the_encoding() {
    for bytes in [b"".as_slice(), b"{", b"{} trailing bytes", b"\xff"] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
        let (storage, _, _) = fixture(bytes, Response::Good, &pool).await;
        let original = manifest();
        let error = storage
            .read_manifest_with_memory(&original.query, original.stage, original.generation, &pool)
            .await
            .unwrap_err();
        assert_eq!(error.code, ErrorCode::Internal);
        assert_eq!(pool.reserved(), 0);
        assert_eq!(storage.fetches.available_permits(), 1);
    }
}
