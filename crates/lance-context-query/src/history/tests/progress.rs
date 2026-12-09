use super::*;

fn progress_config(directory: &TempDir, pending_writes: usize) -> HistoryConfig {
    let mut config = config(directory);
    config.pending_writes = pending_writes;
    config.max_events = 64;
    config.max_record_bytes = 16 * 1024;
    config.max_bytes = 128 * 1024;
    config
}

#[tokio::test]
async fn a_progress_burst_persists_the_latest_snapshot_in_one_waiting_slot() {
    let dir = tempfile::tempdir().unwrap();
    let history = History::open(progress_config(&dir, 4), NODE, 8).unwrap();
    let (id, rx) = pending_admission(&history).await;
    let recorder = rx.await.unwrap().unwrap();
    recorder.admitted.store(true, Ordering::Release);
    let resume = history.pause_for_test().await;
    for task in 0..20 {
        recorder.event(EventKind::TaskFinished, Some(0), Some(task), None, None);
    }
    let free_slots_while_paused = history.progress_slots.available_permits();
    resume.send(()).unwrap();
    history.flush().await.unwrap();
    let progress = history.read(&id).await.unwrap();

    complete(&mut recorder.lock());
    recorder.seal();
    history.flush().await.unwrap();
    let final_record = history.read(&id).await.unwrap();
    assert_eq!(final_record.summary.outcome, Outcome::Succeeded);
    assert_eq!(final_record.summary.delivery, "delivered");
    assert_eq!(
        progress.events.last().and_then(|event| event.task),
        Some(19),
        "flush persisted an obsolete progress snapshot"
    );
    assert_eq!(progress.events.len(), 20);
    assert_eq!(free_slots_while_paused, 3);
    assert_eq!(history.progress_slots.available_permits(), 4);
    assert_eq!(progress.dropped_progress_writes, 19);
}

#[tokio::test]
async fn progress_burst_of_one_query_leaves_another_query_a_waiting_slot() {
    let dir = tempfile::tempdir().unwrap();
    let history = History::open(progress_config(&dir, 2), NODE, 8).unwrap();
    let (first_id, first_rx) = pending_admission(&history).await;
    let first = first_rx.await.unwrap().unwrap();
    let (second_id, second_rx) = pending_admission(&history).await;
    let second = second_rx.await.unwrap().unwrap();
    first.admitted.store(true, Ordering::Release);
    second.admitted.store(true, Ordering::Release);
    let resume = history.pause_for_test().await;
    for task in 0..20 {
        first.event(EventKind::TaskFinished, Some(0), Some(task), None, None);
    }
    second.event(EventKind::TaskFinished, Some(0), Some(99), None, None);
    resume.send(()).unwrap();
    history.flush().await.unwrap();
    let first_progress = history.read(&first_id).await.unwrap();
    let second_progress = history.read(&second_id).await.unwrap();

    for recorder in [&first, &second] {
        complete(&mut recorder.lock());
        recorder.seal();
    }
    history.flush().await.unwrap();
    for id in [&first_id, &second_id] {
        let final_record = history.read(id).await.unwrap();
        assert_eq!(final_record.summary.outcome, Outcome::Succeeded);
        assert_eq!(final_record.summary.delivery, "delivered");
    }
    assert_eq!(
        second_progress.events.last().and_then(|event| event.task),
        Some(99),
        "one query's progress burst starved another query's queued update"
    );
    assert_eq!(
        first_progress.events.last().and_then(|event| event.task),
        Some(19)
    );
    assert_eq!(history.progress_slots.available_permits(), 2);
    history.check_health().unwrap();
}
