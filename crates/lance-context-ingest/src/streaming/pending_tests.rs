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

#[tokio::test]
async fn record_packing_preserves_split_receipts_and_prefix_fences() -> Result<()> {
    use futures::FutureExt;

    let buffer = Buffer::new(
        Arc::new(TestPool), 1 << 20, PathBuf::new(), 0, Arc::new(Metrics::default()),
    )?;
    buffer.register(0);
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::UInt32, false)]));
    let a = RecordBatch::try_new(schema.clone(), vec![Arc::new(UInt32Array::from_iter_values(0..120))])?;
    let b = RecordBatch::try_new(schema, vec![Arc::new(UInt32Array::from_iter_values(120..240))])?;
    let original = b.column(0).as_any().downcast_ref::<UInt32Array>().unwrap().values().as_ptr();
    let stamp = buffer.commit_stamp()?.unwrap();
    let mut dependencies = CommitDependencies::default();
    dependencies.include(&stamp);
    buffer.push_tracked(0, a, None).await?;
    buffer.push_tracked(0, b, Some(stamp.clone())).await?;
    let first = buffer.pull(0, 191, 1 << 20).await?.unwrap();
    assert_eq!(first.rows, 191);
    assert_eq!(first.min_seq, 1);
    assert_eq!(first.batches[1].column(0).as_any().downcast_ref::<UInt32Array>().unwrap().values().as_ptr(), original);
    // A draining checkpoint must not wait for the remaining 49 rows to fill.
    let drain = buffer.drained_through(2);
    tokio::pin!(drain);
    assert!(drain.as_mut().now_or_never().is_none());
    let second = buffer.pull(0, 191, 1 << 20).await?.unwrap();
    assert_eq!(second.rows, 49);
    assert_eq!(second.min_seq, 2);
    let start = std::time::Instant::now();
    // A different lane may commit the tail before the head.
    second.stamps[0].committed(start);
    buffer.done(second.min_seq);
    assert!(dependencies.ready_at(start).is_none());
    assert!(drain.as_mut().now_or_never().is_none());
    let finished = std::time::Instant::now();
    first.stamps[0].committed(finished);
    buffer.done(first.min_seq);
    drain.await?;
    assert_eq!(dependencies.ready_at(start), Some(finished));
    Ok(())
}

#[tokio::test]
async fn failed_split_never_completes_the_original_receipt() -> Result<()> {
    use futures::FutureExt;

    let buffer = Buffer::new(
        Arc::new(TestPool), 1 << 20, PathBuf::new(), 0, Arc::new(Metrics::default()),
    )?;
    buffer.register(0);
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::UInt32, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(UInt32Array::from_iter_values(0..120))])?;
    let stamp = buffer.commit_stamp()?.unwrap();
    buffer.push_tracked(0, batch.clone(), None).await?;
    buffer.push_tracked(0, batch, Some(stamp.clone())).await?;
    let first = buffer.pull(0, 191, 1 << 20).await?.unwrap();
    assert!(buffer.drained_through(2).now_or_never().is_none());
    let at = std::time::Instant::now();
    first.stamps[0].committed(at);
    buffer.done(first.min_seq);
    // The tail stays buffered with the original sequence until a lane can
    // retry it; a terminal failure must surface, never invent a commit time.
    assert!(stamp.time.get().is_none());
    assert!(buffer.drained_through(2).now_or_never().is_none());
    buffer.fail(anyhow::anyhow!("tail commit failed"));
    assert!(buffer.drained_through(2).await.is_err());
    assert!(stamp.time.get().is_none());
    Ok(())
}

#[tokio::test]
async fn record_packing_counts_the_tail_backing_against_the_byte_cap() -> Result<()> {
    let buffer = Buffer::new(
        Arc::new(TestPool), 1 << 20, PathBuf::new(), 0, Arc::new(Metrics::default()),
    )?;
    buffer.register(0);
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::UInt32, false)]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(UInt32Array::from_iter_values(0..120))])?;
    let bytes = batch.get_array_memory_size();
    buffer.push_tracked(0, batch.clone(), None).await?;
    buffer.push_tracked(0, batch, None).await?;
    let first = buffer.pull(0, 191, 2 * bytes).await?.unwrap();
    assert_eq!(first.rows, 191);
    buffer.done(first.min_seq);
    let next = RecordBatch::try_new(schema, vec![Arc::new(UInt32Array::from_iter_values(0..190))])?;
    assert!(next.get_array_memory_size() > bytes);
    buffer.push_tracked(0, next, None).await?;
    // The 49-row tail still retains all 120 rows of backing storage. Adding
    // the next entry would exceed the byte budget, despite fitting by rows
    // after another slice. Keep it out; the lane slot charges bytes, not rows.
    let tail = buffer.pull(0, 191, 2 * bytes).await?.unwrap();
    assert_eq!(tail.rows, 49);
    assert_eq!(tail.batches[0].get_array_memory_size(), bytes);
    buffer.done(tail.min_seq);
    assert_eq!(buffer.pull(0, 191, 2 * bytes).await?.unwrap().rows, 190);
    Ok(())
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
