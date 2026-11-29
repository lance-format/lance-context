use super::*;
use arrow_schema::{DataType, Field, Schema};
use lance_context_wal::replication::runtime::client::payload_memory::Reservation;

struct TestPool;

impl Pool for TestPool {
    fn try_reserve(&self, bytes: usize) -> Result<Option<Box<dyn Reservation>>> {
        Ok(Some(Box::new(Charge(bytes))))
    }
}

struct Charge(usize);

impl Reservation for Charge {
    fn bytes(&self) -> usize {
        self.0
    }

    fn set_backed_bytes(&mut self, bytes: usize) {
        assert_eq!(self.0, bytes);
    }
}

fn producer(spec: TurnIngestionSpec, cache: Arc<AppliedKeyCache>) -> Result<StreamingProducer> {
    let metrics = Arc::new(Metrics::default());
    let pool = Arc::new(TestPool);
    let buffer = Buffer::new(pool.clone(), 1 << 20, PathBuf::new(), 0, metrics.clone())?;
    buffer.register(0);
    let pending_writer = cache.attach_pending_writer(pool, 16)?;
    // Holding the buffer without a lane makes cancellation before any commit
    // deterministic. These send assertions concern buffered rows only.
    Ok(StreamingProducer {
        shared: Arc::new(Shared {
            key_columns: spec.primary_key().to_vec(),
            spec,
            limits: Limits::default(),
            layout: Arc::new(Layout {
                cluster: uuid::Uuid::new_v4(),
                nodes: BTreeMap::new(),
                groups: BTreeMap::new(),
                buckets: vec![1],
            }),
            tenant: "tenant".into(),
            table: "turns".into(),
            max_rows: 16,
            max_bytes: 1 << 20,
            buffer,
            metrics,
            transient: Arc::new(|_| false),
            stop: AtomicBool::new(false),
            key_cache: Some(cache),
            epoch: std::sync::atomic::AtomicU64::new(0),
        }),
        lanes: Vec::new(),
        tasks: Vec::new(),
        sender: tokio::sync::Mutex::new(()),
        applied_parallelism: 1,
        _pending_writer: Some(pending_writer),
    })
}

#[tokio::test]
async fn replacement_producer_reoffers_turn_abandoned_before_commit() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("session", DataType::Utf8, false),
        Field::new("id", DataType::Utf8, false),
    ]));
    let spec = TurnIngestionSpec::new(
        schema.clone(),
        vec!["session".into(), "id".into()],
        "session",
    )?;
    let cache = Arc::new(AppliedKeyCache::open(key_cache::Config {
        scopes: vec![key_cache::Scope {
            table: uuid::Uuid::new_v4(),
            incarnation: uuid::Uuid::new_v4(),
            relation: "turns".into(),
            bucket: 0,
            spec_fingerprint: spec.fingerprint()?,
        }],
        ram_keys: 16,
        disk_dir: None,
        block_cache_bytes: 0,
        bloom_bits_per_key: 10.0,
    })?);
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec!["session"])),
            Arc::new(StringArray::from(vec!["turn"])),
        ],
    )?;
    let first = producer(spec.clone(), cache.clone())?;
    first.send(batch.clone()).await?;
    first.send(batch.clone()).await?;
    assert_eq!(
        first.metrics().turns_buffered,
        1,
        "same producer should drop the duplicate"
    );
    assert_eq!(cache.pending_snapshot().pending_entries, 1);
    let Err(error) = producer(spec.clone(), cache.clone()) else {
        anyhow::bail!("two live producers must not share pending keys");
    };
    assert!(error
        .to_string()
        .contains("already has a streaming producer"));
    assert_eq!(cache.pending_snapshot().pending_entries, 1);
    drop(first);
    assert_eq!(cache.pending_snapshot().pending_entries, 0);

    let replacement = producer(spec.clone(), cache.clone())?;
    replacement.send(batch.clone()).await?;
    assert_eq!(
        replacement.metrics().turns_buffered,
        1,
        "abandoned rows must be reoffered"
    );
    replacement.close().await?;
    assert_eq!(cache.pending_snapshot().pending_entries, 0);
    let after_close = producer(spec, cache)?;
    after_close.send(batch).await?;
    assert_eq!(after_close.metrics().turns_buffered, 1);
    Ok(())
}
