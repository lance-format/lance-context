//! Assert the emitted diagnostic contract through the pinned Lance appender.
//! Paused Tokio time advances storage latency without wall-clock sleeps.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow_array::{ArrayRef, Int32Array, RecordBatch};
use futures::stream::BoxStream;
use lance::dataset::mem_wal::WalAppender;
use lance_io::object_store::ObjectStore;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore as Storage, PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
};
use serde_json::Value;
use tracing::{field, span, Event, Metadata, Subscriber};
use uuid::Uuid;

#[derive(Default)]
struct Fields(BTreeMap<String, Value>);

impl field::Visit for Fields {
    fn record_f64(&mut self, field: &field::Field, value: f64) {
        self.0.insert(field.name().into(), value.into());
    }
    fn record_u64(&mut self, field: &field::Field, value: u64) {
        self.0.insert(field.name().into(), value.into());
    }
    fn record_str(&mut self, field: &field::Field, value: &str) {
        self.0.insert(field.name().into(), value.into());
    }
    fn record_debug(&mut self, field: &field::Field, value: &dyn fmt::Debug) {
        self.0
            .insert(field.name().into(), format!("{value:?}").into());
    }
}

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<BTreeMap<String, Value>>>>);

impl Capture {
    fn take(&self) -> Vec<BTreeMap<String, Value>> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

impl Subscriber for Capture {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.is_event()
    }
    fn event(&self, event: &Event<'_>) {
        let mut fields = Fields::default();
        event.record(&mut fields);
        if fields.0.get("message").and_then(Value::as_str) == Some("slow WAL append completed") {
            self.0.lock().unwrap().push(fields.0);
        }
    }
    fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
        unreachable!("capture enables only events")
    }
    fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
    fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
    fn enter(&self, _: &span::Id) {}
    fn exit(&self, _: &span::Id) {}
}

#[derive(Debug)]
struct ControlledStore {
    inner: Arc<dyn Storage>,
    wal_delay: Duration,
    fail_wal: bool,
}

impl fmt::Display for ControlledStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("controlled WAL diagnostics store")
    }
}

#[async_trait::async_trait]
impl Storage for ControlledStore {
    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        if path.as_ref().contains("/wal/") {
            tokio::time::sleep(self.wal_delay).await;
            if self.fail_wal {
                return Err(object_store::Error::Generic {
                    store: "wal-diagnostics-test",
                    source: "injected WAL persistence failure".into(),
                });
            }
        }
        self.inner.put_opts(path, payload, options).await
    }
    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(path, options).await
    }
    async fn get_opts(&self, path: &Path, options: GetOptions) -> object_store::Result<GetResult> {
        self.inner.get_opts(path, options).await
    }
    fn delete_stream(
        &self,
        paths: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(paths)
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
    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> object_store::Result<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

async fn controlled_store(wal_delay: Duration, fail_wal: bool) -> Arc<ObjectStore> {
    let (store, _) = ObjectStore::from_uri("memory:///").await.unwrap();
    let mut store = (*store).clone();
    store.inner = Arc::new(ControlledStore {
        inner: store.inner.clone(),
        wal_delay,
        fail_wal,
    });
    Arc::new(store)
}

fn batch() -> Vec<RecordBatch> {
    vec![
        RecordBatch::try_from_iter([("id", Arc::new(Int32Array::from(vec![1])) as ArrayRef)])
            .unwrap(),
    ]
}

#[tokio::test(start_paused = true)]
async fn successful_appends_emit_phase_diagnostics_only_when_slow() {
    let capture = Capture::default();
    let _scope = tracing::subscriber::set_default(capture.clone());
    for delay in [
        Duration::ZERO,
        Duration::from_secs(9),
        Duration::from_secs(10),
        Duration::from_secs(12),
    ] {
        let store = controlled_store(delay, false).await;
        let shard = Uuid::new_v4();
        let appender = WalAppender::open(store, Path::from("private/table-a"), shard, 0)
            .await
            .unwrap();
        let result = appender.append(batch()).await.unwrap();
        let events = capture.take();
        if delay < Duration::from_secs(10) {
            assert!(
                events.is_empty(),
                "short append emitted a slow event: {events:?}"
            );
            continue;
        }
        assert_eq!(events.len(), 1, "one completed append must emit one event");
        let fields = &events[0];
        assert_eq!(fields["shard"], shard.to_string());
        assert_eq!(fields["entry_position"], result.entry_position);
        assert_eq!(fields["wal_bytes"], result.wal_bytes);
        assert_eq!(fields["persistence_seconds"], delay.as_secs_f64());
        assert_eq!(fields["elapsed_seconds"], delay.as_secs_f64());
        for phase in [
            "serialization_seconds",
            "position_lock_seconds",
            "position_discovery_seconds",
        ] {
            assert_eq!(fields[phase], 0.0, "unexpected delay in {phase}");
        }
        assert!(!format!("{fields:?}").contains("private/table-a"));
    }
}

#[tokio::test(start_paused = true)]
async fn failed_slow_appends_do_not_emit_a_completed_event() {
    let capture = Capture::default();
    let _scope = tracing::subscriber::set_default(capture.clone());
    let delay = Duration::from_secs(12);
    let store = controlled_store(delay, true).await;
    let appender = WalAppender::open(
        store,
        Path::from("private/failing-table"),
        Uuid::new_v4(),
        0,
    )
    .await
    .unwrap();
    let started = tokio::time::Instant::now();
    let error = appender.append(batch()).await.unwrap_err();
    assert!(
        error.to_string().contains("WAL persistence failed"),
        "{error}"
    );
    assert!(started.elapsed() >= delay);
    assert!(
        capture.take().is_empty(),
        "failed append was logged as completed"
    );
}

#[tokio::test(start_paused = true)]
async fn same_shard_datasets_have_stable_distinct_fingerprints() {
    let capture = Capture::default();
    let _scope = tracing::subscriber::set_default(capture.clone());
    let store = controlled_store(Duration::from_secs(10), false).await;
    let shard = Uuid::new_v4();
    let mut fingerprints = Vec::new();
    for path in ["private/table-a", "private/table-b", "private/table-a"] {
        let appender = WalAppender::open(store.clone(), Path::from(path), shard, 0)
            .await
            .unwrap();
        appender.append(batch()).await.unwrap();
        let events = capture.take();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["shard"], shard.to_string());
        let fingerprint = events[0]["dataset_fingerprint"].as_str().unwrap();
        assert_eq!(fingerprint.len(), 64);
        assert!(fingerprint.bytes().all(|c| c.is_ascii_hexdigit()));
        fingerprints.push(fingerprint.to_owned());
    }
    assert_ne!(
        fingerprints[0], fingerprints[1],
        "different datasets were conflated"
    );
    assert_eq!(
        fingerprints[0], fingerprints[2],
        "reopening changed dataset identity"
    );
}
