//! Real index publication followed by a failed cleanup manifest write.

use super::*;
use async_trait::async_trait;
use futures::stream::BoxStream;
use lance::index::DatasetIndexExt;
use lance::session::Session;
use lance_context_api::TaskState;
use lance_context_core::{CompactionConfig, KeyIndexType, RolloutStore};
use lance_io::object_store::{
    providers::local::FileStoreProvider, ObjectStore as LanceObjectStore, ObjectStoreParams,
    ObjectStoreProvider, ObjectStoreRegistry,
};
use object_store::{path::Path, signer::Url, *};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug)]
struct Fault {
    commits: AtomicUsize,
    after_publication: bool,
}

impl Fault {
    fn is_cleanup(&self, path: &Path) -> bool {
        path.as_ref().contains("/_versions/")
            && !path.as_ref().contains("/_mem_wal/")
            && path
                .filename()
                .and_then(|name| name.strip_suffix(".manifest"))
                .is_some_and(|name| name.parse::<u64>().is_ok())
            // Fixture construction uses the unwrapped provider. The first
            // publication here is the index; the second is history cleanup.
            && self.commits.fetch_add(1, Ordering::SeqCst) == 1
    }

    fn error() -> Error {
        Error::Generic {
            store: "index-cleanup-test",
            source: std::io::Error::other("injected cleanup manifest failure").into(),
        }
    }
}

#[derive(Debug)]
struct Provider(Arc<Fault>);

#[async_trait]
impl ObjectStoreProvider for Provider {
    async fn new_store(
        &self,
        url: Url,
        params: &ObjectStoreParams,
    ) -> lance::Result<LanceObjectStore> {
        let mut store = FileStoreProvider.new_store(url, params).await?;
        store.inner = Arc::new(FaultStore {
            inner: store.inner,
            fault: self.0.clone(),
        });
        Ok(store)
    }

    fn extract_path(&self, url: &Url) -> lance::Result<Path> {
        FileStoreProvider.extract_path(url)
    }
}

#[derive(Debug)]
struct FaultStore {
    inner: Arc<dyn ObjectStore>,
    fault: Arc<Fault>,
}

impl std::fmt::Display for FaultStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CleanupFault({})", self.inner)
    }
}

#[async_trait]
impl ObjectStore for FaultStore {
    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> Result<PutResult> {
        let fail = self.fault.is_cleanup(path);
        if fail && !self.fault.after_publication {
            return Err(Fault::error());
        }
        let result = self.inner.put_opts(path, payload, opts).await?;
        if fail {
            return Err(Fault::error());
        }
        Ok(result)
    }

    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> Result<()> {
        let fail = self.fault.is_cleanup(to);
        if fail && !self.fault.after_publication {
            return Err(Fault::error());
        }
        self.inner.copy_opts(from, to, opts).await?;
        if fail {
            return Err(Fault::error());
        }
        Ok(())
    }

    async fn rename_opts(&self, from: &Path, to: &Path, opts: RenameOptions) -> Result<()> {
        let fail = self.fault.is_cleanup(to);
        if fail && !self.fault.after_publication {
            return Err(Fault::error());
        }
        self.inner.rename_opts(from, to, opts).await?;
        if fail {
            return Err(Fault::error());
        }
        Ok(())
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        opts: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(path, opts).await
    }
    async fn get_opts(&self, path: &Path, opts: GetOptions) -> Result<GetResult> {
        self.inner.get_opts(path, opts).await
    }
    fn delete_stream(
        &self,
        paths: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.inner.delete_stream(paths)
    }
    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }
}

#[tokio::test]
#[ignore = "requires ETCD_TEST_ENDPOINTS"]
async fn cleanup_failure_does_not_fail_committed_index_or_retained_reads() {
    for prepared in [false, true] {
        for after_publication in [false, true] {
            check_failure(prepared, after_publication).await;
        }
    }
}

async fn check_failure(prepared: bool, after_publication: bool) {
    let dir = tempfile::TempDir::new().unwrap();
    let mut config = super::tests::config(&dir);
    if prepared {
        config.maintenance.index_prepare_targets = vec!["exp".into()];
    }
    let mut state = MasterState::new(config).await.unwrap();
    let uri = state.rollout_uri("exp");
    let mut writer = RolloutStore::open(&uri).await.unwrap();
    for i in 0..3 {
        writer
            .add(&[super::tests::rollout_record(&format!("r{i}"))])
            .await
            .unwrap();
        writer.cleanup_own_shard().await.unwrap();
    }
    let mut store = crate::registered_store::open(&state, &uri).await.unwrap();
    crate::registered_store::maintain_indexes(&mut store, KeyIndexType::Btree)
        .await
        .unwrap();
    store
        .compact(Some(CompactionConfig {
            target_rows_per_fragment: 1024,
            ..Default::default()
        }))
        .await
        .unwrap();
    let retained = store.dataset().clone();
    assert!(!retained
        .frag_reuse_index()
        .await
        .unwrap()
        .unwrap()
        .details
        .versions
        .is_empty());
    writer
        .add(&[super::tests::rollout_record("r3")])
        .await
        .unwrap();
    writer.cleanup_own_shard().await.unwrap();
    drop(writer);

    // A native incremental merge retains its source version and still needs
    // this history. A missing key forces a fresh build, making the history
    // reclaimable so the following cleanup fault really is exercised.
    let mut current = lance::Dataset::open(&uri).await.unwrap();
    current.drop_index("id_idx").await.unwrap();

    let fault = Arc::new(Fault {
        commits: AtomicUsize::new(0),
        after_publication,
    });
    let registry = ObjectStoreRegistry::default();
    registry.insert("file", Arc::new(Provider(fault.clone())));
    Arc::get_mut(&mut state).unwrap().rollout_session =
        Some(Arc::new(Session::new(0, 0, Arc::new(registry))));
    state.registry.upsert("exp", &uri).await.unwrap();

    for attempt in 0..2 {
        let task = enqueue(&state, TaskKind::IndexId, "exp").await.unwrap();
        let claim = state
            .task_store
            .claim_next_of_kinds(TaskKinds::GENERAL)
            .await
            .unwrap()
            .unwrap();
        tokio::time::timeout(
            Duration::from_secs(60),
            run_task(&state, claim, TaskClaimTiming::default()),
        )
        .await
        .unwrap();
        let finished = state.task_store.get(&task.id).await.unwrap().unwrap();
        assert_eq!(finished.state, TaskState::Done, "{finished:?}");
        assert!(
            fault.commits.load(Ordering::SeqCst) >= 2,
            "cleanup fault must be exercised"
        );
        assert!(state
            .task_store
            .merge_coordinator()
            .get("exp")
            .await
            .unwrap()
            .is_none());

        let current = lance::dataset::Dataset::open(&uri).await.unwrap();
        for (dataset, rows) in [(&current, 4), (&retained, 3)] {
            let mut scan = dataset.scan();
            scan.filter("id != ''").unwrap().fast_search();
            assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), rows);
        }
        if attempt == 1 {
            assert!(
                current
                    .frag_reuse_index()
                    .await
                    .unwrap()
                    .unwrap()
                    .details
                    .versions
                    .is_empty(),
                "later maintenance must reclaim history left by the failed cleanup"
            );
        }
    }
}
