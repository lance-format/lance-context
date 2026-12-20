use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU64};

use datafusion::prelude::SessionContext;
use serde_json::json;
use tempfile::TempDir;

use super::storage::Disk;
use super::*;
use crate::service::{new_instance_id, Backend, QueryId};

mod progress;

const NODE: &str = "history-node";

fn config(directory: &TempDir) -> HistoryConfig {
    let mut config = HistoryConfig::new(directory.path());
    config.max_record_bytes = 4096;
    config.max_records = 8;
    config.max_bytes = 64 * 1024;
    config
}

fn record() -> HistoryRecord {
    HistoryRecord {
        format_version: FORMAT_VERSION,
        summary: HistorySummary {
            query_id: QueryId::new(NODE, &new_instance_id()).to_string(),
            sequence: 0,
            revision: 1,
            submitted_at: "2026-12-06T00:00:00Z".into(),
            updated_unix_ms: now_ms(),
            outcome: Outcome::Running,
            delivery: "pending".into(),
            owner_lost: false,
            mode: Backend::Single,
            rows: 0,
            execution_ms: None,
            error_code: None,
        },
        redacted: true,
        routing: json!({"mode": "single"}),
        bindings: json!([]),
        stats: json!({}),
        initial_plan: PlanGraph::default(),
        final_plan: None,
        tasks: Vec::new(),
        events: Vec::new(),
        dropped_events: 0,
        dropped_progress_writes: 0,
        truncated: false,
        series: None,
    }
}

fn complete(record: &mut HistoryRecord) {
    record.summary.outcome = Outcome::Succeeded;
    record.summary.delivery = "delivered".into();
    record.summary.revision += 1;
}

#[test]
fn retention_protects_active_records_and_releases_count_and_byte_reservations() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = config(&dir);
    config.max_records = 2;
    // Two active records plus exactly one atomic-write temporary snapshot.
    config.max_bytes = 3 * config.max_record_bytes as u64;
    let mut disk = Disk::open(config, NODE).unwrap();
    let mut first = disk.begin(record()).unwrap();
    let second = disk.begin(record()).unwrap();
    assert_eq!(
        disk.begin(record()).unwrap_err().code,
        ErrorCode::Overloaded
    );
    complete(&mut first);
    disk.write(first.clone(), true).unwrap();
    let third = disk.begin(record()).unwrap();
    assert_eq!(
        disk.read(&first.summary.query_id).unwrap_err().code,
        ErrorCode::QueryNotFound
    );
    assert_eq!(
        disk.read(&second.summary.query_id).unwrap().summary.outcome,
        Outcome::Running
    );
    assert_eq!(
        disk.read(&third.summary.query_id).unwrap().summary.sequence,
        3
    );
}

#[test]
fn byte_budget_refuses_an_active_record_even_below_count_limit() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = config(&dir);
    config.max_bytes = 2 * config.max_record_bytes as u64;
    let mut disk = Disk::open(config, NODE).unwrap();
    let mut first = disk.begin(record()).unwrap();
    assert_eq!(
        disk.begin(record()).unwrap_err().code,
        ErrorCode::Overloaded
    );
    complete(&mut first);
    disk.write(first.clone(), true).unwrap();
    disk.begin(record()).unwrap();
    assert_eq!(
        disk.read(&first.summary.query_id).unwrap_err().code,
        ErrorCode::QueryNotFound
    );
}

#[test]
fn ttl_never_expires_an_active_query() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = config(&dir);
    config.retention = Duration::from_secs(1);
    let mut disk = Disk::open(config, NODE).unwrap();
    let mut old = record();
    old.summary.updated_unix_ms = 0;
    let mut old = disk.begin(old).unwrap();
    assert_eq!(disk.list(10, None).unwrap().records.len(), 1);
    complete(&mut old);
    disk.write(old.clone(), true).unwrap();
    assert!(disk.list(10, None).unwrap().records.is_empty());
    assert_eq!(
        disk.read(&old.summary.query_id).unwrap_err().code,
        ErrorCode::QueryNotFound
    );
}

#[test]
fn paging_excludes_new_queries_and_survives_restart() {
    let dir = tempfile::tempdir().unwrap();
    let config = config(&dir);
    let mut disk = Disk::open(config.clone(), NODE).unwrap();
    let mut ids = BTreeSet::new();
    for _ in 0..5 {
        let mut row = disk.begin(record()).unwrap();
        ids.insert(row.summary.query_id.clone());
        complete(&mut row);
        disk.write(row, true).unwrap();
    }
    let page = disk.list(2, None).unwrap();
    let mut seen: Vec<_> = page.records.into_iter().map(|r| r.query_id).collect();
    let cursor = page.next_cursor.unwrap();
    let mut added = disk.begin(record()).unwrap();
    complete(&mut added);
    disk.write(added, true).unwrap();
    drop(disk);
    let mut disk = Disk::open(config, NODE).unwrap();
    let mut cursor = Some(cursor);
    while let Some(next) = cursor {
        let page = disk.list(2, Some(next)).unwrap();
        seen.extend(page.records.into_iter().map(|r| r.query_id));
        cursor = page.next_cursor;
    }
    assert_eq!(seen.len(), 5);
    assert_eq!(seen.into_iter().collect::<BTreeSet<_>>(), ids);
    assert_eq!(
        disk.list(0, None).unwrap_err().code,
        ErrorCode::InvalidRequest
    );
    assert_eq!(
        disk.list(101, None).unwrap_err().code,
        ErrorCode::InvalidRequest
    );
    assert_eq!(
        disk.list(2, Some("invalid".into())).unwrap_err().code,
        ErrorCode::InvalidRequest
    );
}

#[test]
fn cursor_from_another_store_is_rejected() {
    let first = tempfile::tempdir().unwrap();
    let second = tempfile::tempdir().unwrap();
    let mut a = Disk::open(config(&first), NODE).unwrap();
    let mut b = Disk::open(config(&second), NODE).unwrap();
    for disk in [&mut a, &mut b] {
        for _ in 0..2 {
            disk.begin(record()).unwrap();
        }
    }
    let cursor = a.list(1, None).unwrap().next_cursor;
    assert_eq!(
        b.list(1, cursor).unwrap_err().code,
        ErrorCode::InvalidRequest
    );
}

#[test]
fn restart_marks_unfinished_owners_without_rewriting_success() {
    let dir = tempfile::tempdir().unwrap();
    let config = config(&dir);
    let mut disk = Disk::open(config.clone(), NODE).unwrap();
    let running = disk.begin(record()).unwrap();
    let mut executed = record();
    executed.summary.outcome = Outcome::Succeeded;
    let executed = disk.begin(executed).unwrap();
    let mut delivered = record();
    complete(&mut delivered);
    let delivered = disk.begin(delivered).unwrap();
    let mut spooled = record();
    complete(&mut spooled);
    spooled.summary.delivery = "spooled".into();
    let spooled = disk.begin(spooled).unwrap();
    drop(disk); // Simulate process loss without releasing the reservations.
    let mut disk = Disk::open(config, NODE).unwrap();
    let lost = disk.read(&running.summary.query_id).unwrap();
    assert_eq!(lost.summary.outcome, Outcome::OwnerLost);
    assert_eq!(lost.summary.delivery, "discarded");
    assert_eq!(lost.summary.error_code, Some(ErrorCode::OwnerLost));
    assert!(lost.summary.owner_lost);
    let executed = disk.read(&executed.summary.query_id).unwrap();
    assert_eq!(executed.summary.outcome, Outcome::Succeeded);
    assert_eq!(executed.summary.delivery, "discarded");
    assert!(executed.summary.owner_lost);
    let delivered = disk.read(&delivered.summary.query_id).unwrap();
    assert_eq!(delivered.summary.outcome, Outcome::Succeeded);
    assert_eq!(delivered.summary.delivery, "delivered");
    assert!(!delivered.summary.owner_lost);
    // A result committed to the replayable spool finished its delivery.
    let spooled = disk.read(&spooled.summary.query_id).unwrap();
    assert_eq!(spooled.summary.outcome, Outcome::Succeeded);
    assert_eq!(spooled.summary.delivery, "spooled");
    assert!(!spooled.summary.owner_lost);
}

#[test]
fn stale_writes_cannot_regress_or_reactivate_released_history() {
    let dir = tempfile::tempdir().unwrap();
    let mut disk = Disk::open(config(&dir), NODE).unwrap();
    let mut old = disk.begin(record()).unwrap();
    let mut final_record = old.clone();
    complete(&mut final_record);
    final_record.summary.revision = 10;
    disk.write(final_record, false).unwrap();
    disk.write(old.clone(), true).unwrap();
    old.summary.revision = 11;
    disk.write(old.clone(), false).unwrap();
    assert_eq!(
        disk.read(&old.summary.query_id).unwrap().summary.outcome,
        Outcome::Succeeded
    );
}

#[test]
fn exclusive_lock_and_interrupted_snapshots_preserve_the_last_commit() {
    let dir = tempfile::tempdir().unwrap();
    let config = config(&dir);
    let mut disk = Disk::open(config.clone(), NODE).unwrap();
    assert_eq!(
        Disk::open(config.clone(), NODE).err().unwrap().code,
        ErrorCode::HistoryUnavailable
    );
    let mut saved = record();
    complete(&mut saved);
    let saved = disk.begin(saved).unwrap();
    drop(disk);
    let node = dir.path().join(format!("node-{NODE}"));
    let partial = node.join(format!("{}.tmp", saved.summary.query_id));
    std::fs::write(&partial, b"{\"partial\":").unwrap();
    std::fs::write(node.join("catalog.tmp"), b"partial").unwrap();
    std::fs::write(node.join("unrelated.txt"), b"leave me").unwrap();
    let mut disk = Disk::open(config, NODE).unwrap();
    assert_eq!(
        disk.read(&saved.summary.query_id).unwrap().summary,
        saved.summary
    );
    assert!(!partial.exists());
    assert!(!node.join("catalog.tmp").exists());
    assert_eq!(
        std::fs::read(node.join("unrelated.txt")).unwrap(),
        b"leave me"
    );
}

#[test]
fn corruption_and_unknown_versions_fail_explicitly() {
    for corruption in ["json", "version", "catalog", "oversized"] {
        let dir = tempfile::tempdir().unwrap();
        let config = config(&dir);
        let mut disk = Disk::open(config.clone(), NODE).unwrap();
        let mut row = record();
        complete(&mut row);
        let mut row = disk.begin(row).unwrap();
        drop(disk);
        let node = dir.path().join(format!("node-{NODE}"));
        let file = node.join(format!("{}.json", row.summary.query_id));
        match corruption {
            "json" => std::fs::write(file, b"{partial").unwrap(),
            "version" => {
                row.format_version += 1;
                std::fs::write(file, serde_json::to_vec(&row).unwrap()).unwrap();
            }
            "catalog" => std::fs::write(node.join("catalog.json"), b"{}").unwrap(),
            "oversized" => std::fs::write(file, vec![b' '; config.max_record_bytes + 1]).unwrap(),
            _ => unreachable!(),
        }
        assert_eq!(
            Disk::open(config, NODE).err().unwrap().code,
            ErrorCode::HistoryUnavailable,
            "{corruption}"
        );
    }
}

#[test]
fn diagnostic_truncation_keeps_the_terminal_outcome() {
    let mut row = record();
    complete(&mut row);
    row.routing = json!({"large": "r".repeat(8000)});
    row.bindings = json!(["b".repeat(8000)]);
    row.events = (0..256)
        .map(|sequence| HistoryEvent {
            sequence,
            observed_unix_ms: now_ms(),
            kind: EventKind::TaskFinished,
            stage: Some(0),
            task: Some(0),
            attempt: Some("a".repeat(128)),
            error_code: None,
        })
        .collect();
    assert!(row.bounded(4096).unwrap().len() <= 4096);
    assert!(row.truncated);
    assert!(row.dropped_events > 0);
    assert_eq!(row.summary.outcome, Outcome::Succeeded);
    assert_eq!(row.summary.delivery, "delivered");
}

async fn pending_admission(
    history: &History,
) -> (String, oneshot::Receiver<Result<Arc<Recorder>, QueryError>>) {
    let row = record();
    let id = row.summary.query_id.clone();
    let recorder = Arc::new(Recorder {
        history: history.clone(),
        record: Mutex::new(row),
        pending_progress: Arc::new(Mutex::new(PendingProgress::default())),
        final_slot: Mutex::new(Some(history.tx.clone().try_reserve_owned().unwrap())),
        admitted: AtomicBool::new(false),
        sealed: AtomicBool::new(false),
        series: None,
        last_event: Arc::new(AtomicU64::new(0)),
    });
    let (reply, rx) = oneshot::channel();
    assert!(history
        .tx
        .send(Command::Begin { recorder, reply })
        .await
        .is_ok());
    (id, rx)
}

#[tokio::test]
async fn unconsumed_successful_admission_reply_releases_capacity() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = config(&dir);
    config.max_records = 1;
    let history = History::open(config, NODE, 1).unwrap();
    let (id, rx) = pending_admission(&history).await;
    history.flush().await.unwrap(); // Begin sent successfully while rx was alive.
    drop(rx); // Cancellation after send, before the submitter consumed the reply.
    history.flush().await.unwrap();
    assert_eq!(
        history.read(&id).await.unwrap().summary.outcome,
        Outcome::Cancelled
    );
    let (_, next) = pending_admission(&history).await;
    assert!(next.await.unwrap().is_ok());
    history.flush().await.unwrap();
    history.check_health().unwrap();
}

#[tokio::test]
async fn saturated_progress_queue_keeps_the_final_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = config(&dir);
    config.pending_writes = 1;
    config.max_records = 1;
    config.max_events = 4;
    // Spare capacity for future queries must not increase the configured
    // progress buffer or delay this query's terminal write behind a burst.
    let history = History::open(config, NODE, 128).unwrap();
    let (id, rx) = pending_admission(&history).await;
    let recorder = rx.await.unwrap().unwrap();
    recorder.admitted.store(true, Ordering::Release);
    let (ready, waiting) = oneshot::channel();
    let (resume, paused) = std::sync::mpsc::channel();
    assert!(history
        .tx
        .send(Command::Pause {
            ready,
            resume: paused
        })
        .await
        .is_ok());
    waiting.await.unwrap();
    for task in 0..20 {
        recorder.event(EventKind::TaskFinished, Some(0), Some(task), None, None);
    }
    complete(&mut recorder.lock());
    recorder.event(EventKind::DeliveryFinished, None, None, None, None);
    drop(recorder); // Its separately reserved slot cannot be consumed by progress.
    resume.send(()).unwrap();
    history.flush().await.unwrap();
    let row = history.read(&id).await.unwrap();
    assert_eq!(row.summary.outcome, Outcome::Succeeded);
    assert_eq!(row.summary.delivery, "delivered");
    assert!(row.dropped_progress_writes > 0);
    assert!(row.dropped_events > 0);
    assert!(row.events.len() <= 4);
    let (_, next) = pending_admission(&history).await;
    assert!(next.await.unwrap().is_ok());
    history.flush().await.unwrap();
}

#[tokio::test]
async fn blocked_writer_timeout_is_bounded_sticky_and_diagnostic() {
    let dir = tempfile::tempdir().unwrap();
    let history = History::open(config(&dir), NODE, 1).unwrap();
    let resume = history.pause_for_test().await;
    let error = tokio::time::timeout(IO_TIMEOUT * 2, history.flush())
        .await
        .expect("a blocked writer must not hang the caller")
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::HistoryUnavailable);
    assert!(error.message.contains("request=barrier"));
    assert!(error.message.contains("waiting=acknowledgement"));
    assert!(error.message.contains("writer=pause"));
    assert!(!error.message.contains(dir.path().to_str().unwrap()));
    assert_eq!(history.check_health().unwrap_err().code, error.code);
    resume.send(()).unwrap();
    // Completing the old operation cannot restore a failed durability promise.
    assert_eq!(history.flush().await.unwrap_err().code, error.code);
    assert_eq!(history.check_health().unwrap_err().code, error.code);
}

#[tokio::test]
async fn writer_failure_is_visible_and_prevents_future_admission() {
    let dir = tempfile::tempdir().unwrap();
    let history = History::open(config(&dir), NODE, 1).unwrap();
    let (id, rx) = pending_admission(&history).await;
    let recorder = rx.await.unwrap().unwrap();
    let blocked = dir.path().join(format!("node-{NODE}/{id}.tmp"));
    std::fs::create_dir(&blocked).unwrap();
    assert_eq!(
        recorder.flush().await.unwrap_err().code,
        ErrorCode::HistoryUnavailable
    );
    assert_eq!(
        history.check_health().unwrap_err().code,
        ErrorCode::HistoryUnavailable
    );
    assert!(
        blocked.is_dir(),
        "failed create must not remove a file it did not create"
    );
    std::fs::remove_dir(blocked).unwrap();
    drop(recorder);
    assert_eq!(
        history.flush().await.unwrap_err().code,
        ErrorCode::HistoryUnavailable
    );
}

#[test]
fn missing_catalog_does_not_invent_a_new_sequence_space() {
    let dir = tempfile::tempdir().unwrap();
    let config = config(&dir);
    let mut disk = Disk::open(config.clone(), NODE).unwrap();
    disk.begin(record()).unwrap();
    drop(disk);
    let catalog = dir.path().join(format!("node-{NODE}/catalog.json"));
    std::fs::remove_file(&catalog).unwrap();
    assert_eq!(
        Disk::open(config, NODE).err().unwrap().code,
        ErrorCode::HistoryUnavailable
    );
    assert!(
        !catalog.exists(),
        "lost catalog requires recovery, not a new identity"
    );
}

#[cfg(unix)]
#[test]
fn new_history_files_are_private_to_the_process_user() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let mut disk = Disk::open(config(&dir), NODE).unwrap();
    let row = disk.begin(record()).unwrap();
    let node = dir.path().join(format!("node-{NODE}"));
    assert_eq!(
        std::fs::metadata(&node).unwrap().permissions().mode() & 0o077,
        0
    );
    for name in [
        "writer.lock".into(),
        "catalog.json".into(),
        format!("{}.json", row.summary.query_id),
    ] {
        assert_eq!(
            std::fs::metadata(node.join(name))
                .unwrap()
                .permissions()
                .mode()
                & 0o077,
            0
        );
    }
}

#[tokio::test]
async fn plan_structure_is_redacted_and_display_text_is_bounded_opt_in() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = config(&dir);
    let plan = SessionContext::new()
        .sql("SELECT 'history-secret-你好' AS private_column")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let graph = profile::graph(&plan, &config);
    let text = serde_json::to_string(&graph).unwrap();
    assert!(!graph.nodes.is_empty());
    assert!(!text.contains("history-secret"));
    assert!(!text.contains("private_column"));
    config.capture_plan_details = true;
    let graph = profile::graph(&plan, &config);
    assert!(serde_json::to_string(&graph)
        .unwrap()
        .contains("history-secret"));
    config.max_plan_detail_bytes = 17;
    let graph = profile::graph(&plan, &config);
    assert!(graph.truncated);
    assert!(
        graph
            .nodes
            .iter()
            .filter_map(|node| node.details.as_ref())
            .map(String::len)
            .sum::<usize>()
            <= 17
    );
    config.max_plan_nodes = 1;
    assert!(profile::graph(&plan, &config).truncated);
}
