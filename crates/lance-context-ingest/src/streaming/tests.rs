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
    let layout = Layout {
        cluster: uuid::Uuid::new_v4(),
        nodes: (1..=3)
            .map(|id| (id, format!("wal-{id}.example.invalid:7000")))
            .collect(),
        groups: BTreeMap::from([(1, vec![1, 2, 3])]),
        buckets: vec![1],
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
    buffer.register(0);
    // Inspect admission before any lane pulls or serializes the queued batch.
    let producer = StreamingProducer {
        shared: Arc::new(Shared {
            spec: TurnIngestionSpec::new(schema, vec!["session".into(), "id".into()], "session")?,
            limits: Limits::default(),
            layout: Arc::new(layout),
            tenant: "tenant".into(),
            table: "turns".into(),
            max_rows: 8,
            max_bytes,
            buffer,
            metrics,
            transient: Arc::new(|_| false),
            stop: AtomicBool::new(false),
        }),
        lanes: Vec::new(),
        tasks: Vec::new(),
        sender: tokio::sync::Mutex::new(()),
        applied_parallelism: 1,
    };
    producer.send(batch).await?;
    assert_eq!(producer.metrics().buffer_ram_bytes as usize, bytes);
    let pulled = producer.shared.buffer.pull(0, 8, max_bytes).await?.unwrap();
    assert_eq!(pulled.rows, 1);
    assert!(Arc::ptr_eq(&body, pulled.batches[0].column(2)));
    producer.shared.buffer.done();
    Ok(())
}
