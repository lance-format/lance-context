use super::*;
use arrow_array::LargeBinaryArray;
use arrow_schema::{DataType, Field, Schema};
use lance_context_wal::replication::runtime::client::payload_memory::Reservation;

struct Memory;

impl Pool for Memory {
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
async fn pending_keys_filter_before_body_gather_and_fall_back_when_full() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("session", DataType::Utf8, false),
        Field::new("id", DataType::Utf8, false),
        Field::new("body", DataType::LargeBinary, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["s", "s", "other", "s"])),
            Arc::new(StringArray::from(vec!["a", "a", "a", "b"])),
            Arc::new(LargeBinaryArray::from_iter_values([b"a", b"x", b"c", b"b"])),
        ],
    )?;
    let producer = test_producer(schema, 16, 1 << 20, 1)?;
    // Track one exact key. The untracked keys must still reach the owner.
    *producer.sender.lock().await = PendingKeys::reserve(&Memory, 200)?;
    producer.send(batch.clone()).await?;
    let input = producer.shared.buffer.pull(0, 16, 1 << 20).await?.unwrap();
    assert_eq!(input.rows, 3);
    let expected =
        arrow_select::take::take_record_batch(&batch, &UInt32Array::from(vec![0, 2, 3]))?;
    assert_eq!(input.batches, [expected]);
    producer.shared.buffer.done();

    producer.send(batch.clone()).await?;
    let input = producer.shared.buffer.pull(0, 16, 1 << 20).await?.unwrap();
    assert_eq!(input.rows, 2);
    assert_eq!(input.batches, [batch.slice(2, 2)]);
    producer.shared.buffer.done();
    Ok(())
}

#[tokio::test]
async fn single_shard_admission_reuses_body_buffers_and_charges_their_backing() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("session", DataType::Utf8, false),
        Field::new("id", DataType::Utf8, false),
        Field::new("body", DataType::LargeBinary, false),
    ]));
    let payload = vec![7; 128 << 10];
    let parent = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["s1", "s2"])),
            Arc::new(StringArray::from(vec!["a", "b"])),
            Arc::new(LargeBinaryArray::from_iter_values([&payload, &payload])),
        ],
    )?;
    let batch = parent.slice(1, 1);
    let body = batch.column(2).clone();
    let bytes = batch.get_array_memory_size();
    let max_bytes = 1 << 20;
    assert!(bytes >= payload.len() * 2);
    let producer = test_producer(schema, 8, max_bytes, 1)?;
    producer.send(batch).await?;
    assert_eq!(producer.metrics().buffer_ram_bytes as usize, bytes);
    let pulled = producer.shared.buffer.pull(0, 8, max_bytes).await?.unwrap();
    assert_eq!(pulled.rows, 1);
    assert!(Arc::ptr_eq(&body, pulled.batches[0].column(2)));
    producer.shared.buffer.done();
    Ok(())
}

#[tokio::test]
async fn routing_reuses_consecutive_sessions_and_rejects_an_unconfigured_bucket() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("session", DataType::Utf8, false),
        Field::new("id", DataType::Utf8, false),
    ]));
    let producer = test_producer(schema.clone(), 32, 1 << 20, 2)?;
    let layout = &producer.shared.layout;
    let mut sessions = [String::new(), String::new()];
    for id in 0..1024 {
        let session = format!("session-{id}");
        let bucket = layout.session_bucket("tenant", "turns", &session)? as usize;
        if sessions[bucket].is_empty() {
            sessions[bucket] = session;
        }
        if sessions.iter().all(|session| !session.is_empty()) {
            break;
        }
    }
    assert!(sessions.iter().all(|session| !session.is_empty()));
    let order = [0, 0, 1, 1, 0, 1, 0, 0];
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from_iter_values(
                order.map(|bucket| sessions[bucket].as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..order.len()).map(|row| row.to_string()),
            )),
        ],
    )?;
    let groups = producer.route(&batch)?;
    assert_eq!(groups[&0].values().as_ref(), &[0, 1, 4, 6, 7]);
    assert_eq!(groups[&1].values().as_ref(), &[2, 3, 5]);

    let mut sparse = test_producer(schema, 32, 1 << 20, 2)?;
    let shared = Arc::get_mut(&mut sparse.shared).context("test producer has background tasks")?;
    shared.buffer = Buffer::new(
        Arc::new(Memory),
        1 << 20,
        PathBuf::new(),
        0,
        shared.metrics.clone(),
    )?;
    shared.buffer.register(0);
    let error = tokio::time::timeout(Duration::from_secs(2), sparse.send(batch))
        .await?
        .expect_err("missing bucket must fail routing");
    assert!(error.to_string().contains("unconfigured shard 1"));
    assert_eq!(sparse.metrics().turns_buffered, 0);
    Ok(())
}

fn test_producer(
    schema: arrow_schema::SchemaRef,
    max_rows: usize,
    max_bytes: usize,
    buckets: usize,
) -> Result<StreamingProducer> {
    let layout = Layout {
        cluster: uuid::Uuid::new_v4(),
        nodes: (1..=3)
            .map(|id| (id, format!("wal-{id}.example.invalid:7000")))
            .collect(),
        groups: BTreeMap::from([(1, vec![1, 2, 3])]),
        buckets: vec![1; buckets],
    };
    layout.validate()?;
    let metrics = Arc::new(Metrics::default());
    let buffer = Buffer::new(
        Arc::new(Memory),
        max_bytes,
        PathBuf::new(),
        0,
        metrics.clone(),
    )?;
    for bucket in 0..buckets as u32 {
        buffer.register(bucket);
    }
    Ok(StreamingProducer {
        shared: Arc::new(Shared {
            spec: TurnIngestionSpec::new(schema, vec!["session".into(), "id".into()], "session")?,
            limits: Limits::default(),
            layout: Arc::new(layout),
            tenant: "tenant".into(),
            table: "turns".into(),
            max_rows,
            max_bytes,
            buffer,
            metrics,
            transient: Arc::new(|_| false),
            stop: AtomicBool::new(false),
        }),
        lanes: Vec::new(),
        tasks: Vec::new(),
        sender: tokio::sync::Mutex::new(None),
        applied_parallelism: 1,
    })
}

#[tokio::test]
async fn oversized_streaming_batch_admits_compact_slices_in_an_empty_buffer() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("session", DataType::Utf8, false),
        Field::new("id", DataType::Utf8, false),
        Field::new("body", DataType::LargeBinary, false),
    ]));
    let payloads = (0..12).map(|row| vec![row; 128 << 10]);
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["s"; 12])),
            Arc::new(StringArray::from_iter_values(
                (0..12).map(|row| row.to_string()),
            )),
            Arc::new(LargeBinaryArray::from_iter_values(payloads)),
        ],
    )?;
    let max_bytes = 1 << 20;
    assert!(batch.get_array_memory_size() > max_bytes);
    for buckets in [1, 8] {
        let producer = test_producer(schema.clone(), 4, max_bytes, buckets)?;
        let bucket = producer
            .shared
            .layout
            .session_bucket("tenant", "turns", "s")?;
        let consume = async {
            for first in (0..12).step_by(4) {
                let frame = producer
                    .shared
                    .buffer
                    .pull(bucket, 4, max_bytes)
                    .await?
                    .unwrap();
                assert_eq!(frame.rows, 4);
                assert_eq!(frame.batches, [batch.slice(first, 4)]);
                assert!(frame.batches[0].get_array_memory_size() < max_bytes);
                producer.shared.buffer.done();
            }
            Ok::<(), anyhow::Error>(())
        };
        tokio::time::timeout(Duration::from_secs(2), async {
            tokio::try_join!(producer.send(batch.clone()), consume)
        })
        .await
        .context("compact slices must make bounded queue progress")??;
        assert_eq!(producer.metrics().buffer_ram_bytes, 0);
        let error = tokio::time::timeout(
            Duration::from_secs(2),
            producer.shared.buffer.push(bucket, batch.clone()),
        )
        .await?
        .expect_err("an entry that cannot fit an empty queue must fail");
        assert!(error.to_string().contains("above both queue capacities"));
    }
    Ok(())
}

#[tokio::test]
async fn mixed_routing_splits_rows_and_skewed_bytes_in_bucket_order() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("session", DataType::Utf8, false),
        Field::new("id", DataType::Utf8, false),
        Field::new("body", DataType::LargeBinary, false),
    ]));
    let max_bytes = 1 << 20;
    let producer = test_producer(schema.clone(), 3, max_bytes, 2)?;
    let layout = &producer.shared.layout;
    let sessions = (0..2)
        .map(|bucket| {
            (0..1024)
                .map(|i| format!("session-{i}"))
                .find(|s| layout.session_bucket("tenant", "turns", s).unwrap() == bucket)
                .context("missing routed session")
        })
        .collect::<Result<Vec<_>>>()?;
    let kib = [256, 256, 256, 640, 512, 128, 256];
    let row_count = 2 * kib.len();
    let bodies = (0..row_count).map(|row| vec![row as u8; kib[row / 2] << 10]);
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from_iter_values(
                (0..row_count).map(|row| sessions[row % 2].as_str()),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..row_count).map(|row| row.to_string()),
            )),
            Arc::new(LargeBinaryArray::from_iter_values(bodies)),
        ],
    )?;
    let consume = async {
        for bucket in 0..2 {
            let mut rows = (bucket as usize..row_count).step_by(2);
            let mut remaining = kib.len();
            while remaining != 0 {
                let frame = producer
                    .shared
                    .buffer
                    .pull(bucket, 3, max_bytes)
                    .await?
                    .context("streaming buffer closed")?;
                assert!((1..=3).contains(&frame.rows));
                for part in frame.batches {
                    assert!(part.get_array_memory_size() <= max_bytes);
                    for row in 0..part.num_rows() {
                        assert_eq!(part.slice(row, 1), batch.slice(rows.next().unwrap(), 1));
                    }
                }
                remaining -= frame.rows;
                producer.shared.buffer.done();
            }
            assert!(rows.next().is_none());
        }
        Ok::<(), anyhow::Error>(())
    };
    tokio::time::timeout(Duration::from_secs(5), async {
        tokio::try_join!(producer.send(batch.clone()), consume)
    })
    .await??;
    assert_eq!(producer.metrics().oversize_turns, 2);
    assert_eq!(producer.metrics().buffer_ram_bytes, 0);
    Ok(())
}
