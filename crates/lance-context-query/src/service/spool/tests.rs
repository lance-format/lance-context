use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};

use super::*;

const NODE: &str = "n0";
const INSTANCE: &str = "a1b2c3";

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]))
}

/// Rows `start..start + rows` of column `v`.
fn batch(start: i64, rows: i64) -> RecordBatch {
    RecordBatch::try_new(
        schema(),
        vec![Arc::new(Int64Array::from_iter_values(start..start + rows))],
    )
    .unwrap()
}

fn values(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|batch| {
            let column = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            column.values().to_vec()
        })
        .collect()
}

fn open(dir: &Path, config: impl FnOnce(&mut ResultSpoolConfig)) -> Arc<ResultSpools> {
    let mut spool = ResultSpoolConfig::new(dir, 1 << 30);
    config(&mut spool);
    ResultSpools::open(spool, NODE, INSTANCE).unwrap()
}

fn query_id() -> QueryId {
    QueryId::new(NODE, INSTANCE)
}

async fn read_all(reader: &mut SpoolReader) -> Result<Vec<RecordBatch>, QueryError> {
    let mut batches = Vec::new();
    while let Some(batch) = reader.next().await? {
        batches.push(batch);
    }
    Ok(batches)
}

/// Spool `sizes` batches of consecutive rows, commit and publish them.
async fn committed(spools: &Arc<ResultSpools>, sizes: &[i64]) -> Arc<Spool> {
    let mut writer = spools.create(&query_id(), schema()).unwrap();
    let spool = Arc::clone(writer.spool());
    let mut start = 0;
    for rows in sizes {
        writer.append(&batch(start, *rows)).await.unwrap();
        start += rows;
    }
    writer.commit().await.unwrap().publish();
    spool
}

#[tokio::test]
async fn a_committed_result_is_read_again_from_any_row() {
    let dir = tempfile::tempdir().unwrap();
    let spools = open(dir.path(), |_| {});
    let spool = committed(&spools, &[10, 20, 5]).await;
    let info = spool.info();
    assert_eq!((info.state, info.rows), ("committed", 35));
    assert!(info.expires_at.is_some());
    assert!(info.bytes > 0);
    assert_eq!(spools.status().bytes, info.bytes);

    for _ in 0..2 {
        let batches = read_all(&mut spool.reader(0).unwrap()).await.unwrap();
        assert_eq!(values(&batches), (0..35).collect::<Vec<_>>());
    }
    // Whole frames before the offset are skipped and the frame holding it is
    // sliced.
    let batches = read_all(&mut spool.reader(15).unwrap()).await.unwrap();
    assert_eq!(values(&batches), (15..35).collect::<Vec<_>>());
    assert_eq!(batches[0].num_rows(), 15);
    let batches = read_all(&mut spool.reader(30).unwrap()).await.unwrap();
    assert_eq!(values(&batches), (30..35).collect::<Vec<_>>());
    assert!(read_all(&mut spool.reader(35).unwrap())
        .await
        .unwrap()
        .is_empty());
    let past = spool.reader(36).unwrap_err();
    assert_eq!(past.code, ErrorCode::InvalidRequest, "{past}");

    // The manifest describes the committed result.
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(spool.dir.join(MANIFEST_FILE)).unwrap()).unwrap();
    assert_eq!(manifest["rows"], 35);
    let id = format!("{NODE}.{INSTANCE}.{}", spool.token);
    assert_eq!(manifest["query_id"], id.as_str());
    assert_eq!(manifest["bytes"], info.bytes);
    let frames = manifest["frames"].as_array().unwrap();
    assert_eq!(frames.len(), 3);
    assert_eq!(frames[1]["first_row"], 10);
    assert_eq!(frames[1]["rows"], 20);
    assert_eq!(frames[2]["sha256"].as_str().unwrap().len(), 64);
    assert!(manifest["written_at"].is_string(), "{manifest}");
    assert_eq!(manifest["ttl_ms"], 3_600_000);
    let data = std::fs::metadata(spool.dir.join(DATA_FILE)).unwrap().len();
    assert_eq!(data, info.bytes);
    assert!(!spool.dir.join(format!("{MANIFEST_FILE}.tmp")).exists());
}

#[tokio::test]
async fn readers_follow_a_result_while_it_is_written() {
    let dir = tempfile::tempdir().unwrap();
    let spools = open(dir.path(), |_| {});
    let mut writer = spools.create(&query_id(), schema()).unwrap();
    let spool = Arc::clone(writer.spool());
    assert_eq!(spool.info().state, "writing");
    let mut early = spool.reader(0).unwrap();
    // An offset past what is written so far waits for it.
    let mut later = spool.reader(12).unwrap();
    let reading = tokio::spawn(async move {
        let early = read_all(&mut early).await.unwrap();
        let later = read_all(&mut later).await.unwrap();
        (values(&early), values(&later))
    });
    for start in [0, 10] {
        tokio::time::sleep(Duration::from_millis(20)).await;
        writer.append(&batch(start, 10)).await.unwrap();
    }
    assert!(!reading.is_finished());
    let committed = writer.commit().await.unwrap();
    // Written and synced, but readers see the end only once it is published.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!reading.is_finished());
    assert_eq!(spool.info().state, "writing");
    committed.publish();
    let (early, later) = reading.await.unwrap();
    assert_eq!(early, (0..20).collect::<Vec<_>>());
    assert_eq!(later, (12..20).collect::<Vec<_>>());
}

#[tokio::test]
async fn a_result_that_fails_fails_its_readers_and_goes() {
    let dir = tempfile::tempdir().unwrap();
    let spools = open(dir.path(), |_| {});
    let mut writer = spools.create(&query_id(), schema()).unwrap();
    let spool = Arc::clone(writer.spool());
    let spool_dir = spool.dir.clone();
    writer.append(&batch(0, 10)).await.unwrap();
    let mut reader = spool.reader(0).unwrap();
    assert_eq!(reader.next().await.unwrap().unwrap().num_rows(), 10);
    writer.abort(QueryError::new(ErrorCode::Cancelled, "stopped"));
    let error = reader.next().await.unwrap_err();
    assert_eq!(error.code, ErrorCode::Cancelled);
    assert_eq!(spool.reader(0).unwrap_err().code, ErrorCode::Cancelled);
    let info = spool.info();
    assert_eq!(info.state, "failed");
    assert_eq!(
        info.error.map(|error| error.code),
        Some(ErrorCode::Cancelled)
    );
    // The index no longer holds it; its files and bytes go with the last
    // holder.
    assert_eq!(spools.status().results, 0);
    assert!(spool_dir.exists());
    drop((reader, spool));
    assert!(!spool_dir.exists());
    assert_eq!(spools.status().bytes, 0);

    // A writer dropped before it commits fails its spool too.
    let writer = spools.create(&query_id(), schema()).unwrap();
    let spool = Arc::clone(writer.spool());
    drop(writer);
    assert_eq!(spool.reader(0).unwrap_err().code, ErrorCode::Cancelled);
    // So does a committed result whose success was not recorded.
    let mut writer = spools.create(&query_id(), schema()).unwrap();
    let spool = Arc::clone(writer.spool());
    writer.append(&batch(0, 1)).await.unwrap();
    drop(writer.commit().await.unwrap());
    assert_eq!(spool.info().state, "failed");
    let mut writer = spools.create(&query_id(), schema()).unwrap();
    let spool = Arc::clone(writer.spool());
    writer.append(&batch(0, 1)).await.unwrap();
    let failed = QueryError::new(ErrorCode::HistoryUnavailable, "history");
    writer.commit().await.unwrap().abort(failed);
    let error = spool.reader(0).unwrap_err();
    assert_eq!(error.code, ErrorCode::HistoryUnavailable);
}

#[tokio::test]
async fn results_are_bounded_per_query_per_node_and_in_number() {
    let dir = tempfile::tempdir().unwrap();
    let frame = encode_frame(&batch(0, 100)).unwrap().len() as u64;
    // Room for two frames per query and three per node.
    let spools = open(dir.path(), |config| {
        config.max_bytes = 3 * frame;
        config.max_query_bytes = 2 * frame;
        config.max_results = 2;
    });
    let mut first = spools.create(&query_id(), schema()).unwrap();
    first.append(&batch(0, 100)).await.unwrap();
    first.append(&batch(100, 100)).await.unwrap();
    let error = first.append(&batch(200, 100)).await.unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert!(
        error.message.contains("SQL_RESULT_SPOOL_QUERY_BYTES"),
        "{error}"
    );
    // What a refused frame would have taken is not charged.
    assert_eq!(first.spool().info().bytes, 2 * frame);

    let mut second = spools.create(&query_id(), schema()).unwrap();
    second.append(&batch(0, 100)).await.unwrap();
    let error = second.append(&batch(100, 100)).await.unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert!(error.message.contains("SQL_RESULT_SPOOL_BYTES"), "{error}");
    assert_eq!(spools.status().bytes, 3 * frame);

    let error = spools.create(&query_id(), schema()).unwrap_err();
    assert_eq!(error.code, ErrorCode::Overloaded);
    assert!(
        error.message.contains("SQL_RESULT_SPOOL_MAX_RESULTS"),
        "{error}"
    );
    // A result that ends gives back its place and bytes.
    first.abort(QueryError::new(ErrorCode::Cancelled, "stopped"));
    assert_eq!(spools.status().bytes, frame);
    spools.create(&query_id(), schema()).unwrap();
}

#[tokio::test]
async fn expiry_and_deletion_end_reads() {
    let dir = tempfile::tempdir().unwrap();
    let spools = open(dir.path(), |config| config.ttl = Duration::from_millis(300));
    let spool = committed(&spools, &[10, 10]).await;
    let now = Instant::now();
    assert!(!spool.expired(now));
    assert!(spool.expired(now + Duration::from_millis(300)));
    let mut reader = spool.reader(0).unwrap();
    assert!(reader.next().await.unwrap().is_some());
    tokio::time::sleep(Duration::from_millis(350)).await;
    // A read under way ends at the expiry, before the node discards it.
    let error = reader.next().await.unwrap_err();
    assert_eq!(error.code, ErrorCode::QueryExpired, "{error}");
    spool.discard(spool.expired_error());
    let info = spool.info();
    assert_eq!(info.state, "discarded");
    assert_eq!(
        info.error.map(|error| error.code),
        Some(ErrorCode::QueryExpired)
    );
    assert_eq!(spool.reader(0).unwrap_err().code, ErrorCode::QueryExpired);
    assert_eq!(spools.status().results, 0);

    // Deletion ends the reads under way, and a reader holds the files until
    // it stops.
    let spools = open(dir.path(), |_| {});
    let spool = committed(&spools, &[10, 10]).await;
    let spool_dir = spool.dir.clone();
    let mut reader = spool.reader(0).unwrap();
    assert!(reader.next().await.unwrap().is_some());
    spool.discard(QueryError::new(ErrorCode::QueryExpired, "deleted"));
    drop(spool);
    assert!(spool_dir.exists());
    let error = reader.next().await.unwrap_err();
    assert_eq!(error.message, "deleted");
    drop(reader);
    assert!(!spool_dir.exists());
    assert_eq!(spools.status().bytes, 0);

    // Stopping the node ends every result.
    let spool = committed(&spools, &[1]).await;
    spools.clear();
    assert_eq!(spool.reader(0).unwrap_err().code, ErrorCode::ShuttingDown);
    let error = spool.info().error.unwrap();
    assert_eq!(error.code, ErrorCode::ShuttingDown);
}

#[tokio::test]
async fn expiry_counts_from_publication_and_is_checked_when_a_read_opens() {
    let dir = tempfile::tempdir().unwrap();
    let ttl = Duration::from_millis(500);
    let spools = open(dir.path(), |config| config.ttl = ttl);
    let mut writer = spools.create(&query_id(), schema()).unwrap();
    let spool = Arc::clone(writer.spool());
    writer.append(&batch(0, 10)).await.unwrap();
    let committed = writer.commit().await.unwrap();
    // A commit that outlasts the time to live, such as a slow sync or history
    // write, does not shorten it.
    tokio::time::sleep(ttl + Duration::from_millis(50)).await;
    let published = Instant::now();
    committed.publish();
    assert!(!spool.expired(published));
    assert!(spool.expired(Instant::now() + ttl));
    assert_eq!(
        read_all(&mut spool.reader(0).unwrap()).await.unwrap().len(),
        1
    );
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(spool.dir.join(MANIFEST_FILE)).unwrap()).unwrap();
    assert_eq!(manifest["ttl_ms"], 500);

    // Past its expiry, before the node's maintenance discards it, a new read
    // is refused as a read under way is stopped.
    tokio::time::sleep(ttl + Duration::from_millis(50)).await;
    let error = spool.reader(0).unwrap_err();
    assert_eq!(error.code, ErrorCode::QueryExpired, "{error}");
    let error = spool.continues_at(0).unwrap_err();
    assert_eq!(error.code, ErrorCode::QueryExpired, "{error}");
}

#[tokio::test]
async fn discarding_a_result_stops_its_reads() {
    let dir = tempfile::tempdir().unwrap();
    let spools = open(dir.path(), |_| {});
    // The stop token reaches reads that wait on something other than the
    // spool, such as a slow client, and the spool reports why they stopped.
    let spool = committed(&spools, &[1]).await;
    let stopped = spool.stopped();
    assert!(!stopped.is_cancelled());
    assert!(spool.error().is_none());
    spool.discard(QueryError::new(ErrorCode::QueryExpired, "deleted"));
    assert!(stopped.is_cancelled());
    assert_eq!(spool.error().unwrap().message, "deleted");
    // A failure leaves reads to finish the frames written before it.
    let writer = spools.create(&query_id(), schema()).unwrap();
    let spool = Arc::clone(writer.spool());
    writer.abort(QueryError::new(ErrorCode::ExecutionFailed, "boom"));
    assert!(!spool.stopped().is_cancelled());
    assert_eq!(spool.error().unwrap().message, "boom");

    // A deletion between the commit and its publication discards the result.
    let mut writer = spools.create(&query_id(), schema()).unwrap();
    let spool = Arc::clone(writer.spool());
    writer.append(&batch(0, 10)).await.unwrap();
    let committed = writer.commit().await.unwrap();
    spool.discard(QueryError::new(ErrorCode::QueryExpired, "deleted"));
    committed.publish();
    let info = spool.info();
    assert_eq!(info.state, "discarded");
    assert_eq!(info.error.unwrap().message, "deleted");
    assert_eq!(spool.reader(0).unwrap_err().message, "deleted");
    assert_eq!(spools.status().results, 0);

    // A result discarded while it is written refuses further rows, and
    // reports the failure of its query once that ends.
    let mut writer = spools.create(&query_id(), schema()).unwrap();
    writer.append(&batch(0, 1)).await.unwrap();
    let spool = Arc::clone(writer.spool());
    spool.discard(QueryError::new(ErrorCode::ShuttingDown, "stopping"));
    let error = writer.append(&batch(1, 1)).await.unwrap_err();
    assert_eq!(error.code, ErrorCode::ShuttingDown);
    assert_eq!(spool.info().rows, 1);
    writer.abort(error);
    let info = spool.info();
    assert_eq!(info.state, "failed");
    assert_eq!(
        info.error.map(|error| error.code),
        Some(ErrorCode::ShuttingDown)
    );
}

#[tokio::test]
async fn pages_know_whether_rows_follow_without_reading_them() {
    let dir = tempfile::tempdir().unwrap();
    let spools = open(dir.path(), |_| {});
    let mut writer = spools.create(&query_id(), schema()).unwrap();
    let spool = Arc::clone(writer.spool());
    writer.append(&batch(0, 10)).await.unwrap();
    // While the result is written, more rows may follow anywhere.
    assert_eq!(spool.continues_at(10).unwrap(), Some(10));
    writer.commit().await.unwrap().publish();
    assert_eq!(spool.continues_at(5).unwrap(), Some(5));
    assert_eq!(spool.continues_at(10).unwrap(), None);
}

#[tokio::test]
async fn damaged_results_are_detected() {
    let dir = tempfile::tempdir().unwrap();
    let spools = open(dir.path(), |_| {});
    let spool = committed(&spools, &[10, 10]).await;
    let path = spool.dir.join(DATA_FILE);
    let mut data = std::fs::read(&path).unwrap();
    let last = data.len() - 40;
    data[last] ^= 0xff;
    std::fs::write(&path, data).unwrap();
    let mut reader = spool.reader(0).unwrap();
    assert!(reader.next().await.unwrap().is_some());
    let error = reader.next().await.unwrap_err();
    assert_eq!(error.code, ErrorCode::Internal);
    assert!(error.message.contains("damaged"), "{error}");

    let spool = committed(&spools, &[10]).await;
    std::fs::write(spool.dir.join(DATA_FILE), b"").unwrap();
    let error = read_all(&mut spool.reader(0).unwrap()).await.unwrap_err();
    assert_eq!(error.code, ErrorCode::Internal, "{error}");
}

#[test]
fn a_process_removes_the_results_earlier_processes_of_its_node_left() {
    let dir = tempfile::tempdir().unwrap();
    let earlier = dir.path().join(NODE).join("earlier").join("token");
    std::fs::create_dir_all(&earlier).unwrap();
    std::fs::write(earlier.join(DATA_FILE), b"rows").unwrap();
    let other_node = dir.path().join("n1").join("other");
    std::fs::create_dir_all(&other_node).unwrap();
    let spools = open(dir.path(), |_| {});
    assert!(!dir.path().join(NODE).join("earlier").exists());
    assert!(other_node.exists());
    assert_eq!(spools.root(), dir.path().join(NODE).join(INSTANCE));
    assert!(spools.root().is_dir());

    for (node, instance) in [("..", INSTANCE), (NODE, ""), (NODE, ".")] {
        let config = ResultSpoolConfig::new(dir.path(), 1 << 20);
        let error = ResultSpools::open(config, node, instance).unwrap_err();
        assert_eq!(error.code, ErrorCode::InvalidRequest);
    }
}

#[test]
fn settings_are_checked() {
    let config = ResultSpoolConfig::new("/tmp/spool", 1 << 20);
    assert_eq!(config.max_query_bytes, 1 << 18);
    assert_eq!(config.ttl, Duration::from_secs(3600));
    assert_eq!(config.max_results, 1024);
    config.validate().unwrap();
    let mut longest = config.clone();
    longest.ttl = MAX_RESULT_SPOOL_TTL;
    longest.validate().unwrap();
    let invalid: [fn(&mut ResultSpoolConfig); 7] = [
        |config| config.max_bytes = 0,
        |config| config.max_query_bytes = 0,
        |config| config.max_query_bytes = config.max_bytes + 1,
        |config| config.ttl = Duration::ZERO,
        |config| config.ttl = MAX_RESULT_SPOOL_TTL + Duration::from_secs(1),
        |config| config.max_results = 0,
        |config| config.dir = PathBuf::new(),
    ];
    for change in invalid {
        let mut config = config.clone();
        change(&mut config);
        assert_eq!(
            config.validate().unwrap_err().code,
            ErrorCode::InvalidRequest,
            "{config:?}"
        );
    }
}
