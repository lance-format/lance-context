//! Bounded, read-only view of index maintenance. Never claims or recovers work.
use super::*;
use lance_context_merge::{failure::ShardFailure, Execution, MaintenanceKind};
use serde::{de::DeserializeOwned, Serialize};

const SCAN_LIMIT: usize = 256;
const PREVIEW_LIMIT: usize = 32;

#[derive(Debug, Serialize)]
pub(crate) struct IndexMaintenanceStatus {
    observed_at_ms: i64,
    snapshot_revision: Option<i64>,
    coordinator_retry: Option<CoordinatorRetry>,
    sweep_cooldown: SweepCooldown,
    /// May be a merge, compaction, repair or index publication for this table.
    table_execution: Option<Execution>,
    target_lock_present: bool,
    /// Shared by compaction and indexing: presence alone does not identify kind.
    preparation: Preparation,
    queued_index_tasks: TaskSample,
    running_index_tasks: TaskSample,
}

#[derive(Debug, Serialize)]
struct CoordinatorRetry {
    #[serde(flatten)]
    failure: ShardFailure,
    remaining_ms: u64,
}

#[derive(Debug, Serialize)]
struct SweepCooldown {
    enabled: bool,
    record: Option<TaskCooldown>,
    active: bool,
    remaining_ms: u64,
}

#[derive(Debug, Serialize)]
struct Preparation {
    present: bool,
    commit_marker_present: bool,
    ready_to_commit: bool,
}

#[derive(Debug, Serialize)]
struct TaskSample {
    scan_limit: usize,
    scanned_records: usize,
    invalid_records: usize,
    scan_truncated: bool,
    complete: bool,
    matching_count_lower_bound: usize,
    exact_count: Option<usize>,
    preview_truncated: bool,
    tasks: Vec<TaskSummary>,
}

#[derive(Debug, Serialize)]
struct TaskSummary {
    id: String,
    enqueued_at_ms: i64,
    started_at_ms: Option<i64>,
    dependency_count: usize,
    retained_snapshot: bool,
}

impl TaskStore {
    pub(crate) async fn index_status(&self, target: &str) -> lance::Result<IndexMaintenanceStatus> {
        let inner = &self.inner;
        let endpoint = MaintenanceKind::IndexId.endpoint();
        let keys = [
            lance_context_merge::failure::failure_key(&inner.prefix, target, endpoint),
            inner.cooldown_key(TaskKind::IndexId, target),
            lance_context_merge::execution_key(&inner.prefix, target),
            inner.target_lock_key(target),
            format!(
                "{}/compact-preparations/{}",
                inner.prefix,
                encode_segment(target)
            ),
            inner.compaction_commit_key(target),
        ];
        let mut operations: Vec<_> = keys
            .iter()
            .map(|key| TxnOp::get(key.as_str(), None))
            .collect();
        // The per-kind dedupe key omits dependent tasks. Inspect bounded pages
        // of the active queue and running set instead, at the same revision.
        for prefix in [inner.queue_prefix(), inner.running_prefix()] {
            operations.push(TxnOp::get(
                prefix,
                Some(
                    GetOptions::new()
                        .with_prefix()
                        .with_limit(SCAN_LIMIT as i64),
                ),
            ));
        }
        let response = inner
            .client
            .clone()
            .txn(Txn::new().and_then(operations))
            .await
            .map_err(etcd_error("read index diagnostic snapshot"))?;
        let observed_at_ms = now_ms();
        let snapshot_revision = response.header().map(|h| h.revision());
        let pages = response
            .op_responses()
            .into_iter()
            .map(|op| match op {
                TxnOpResponse::Get(page) => Ok(page),
                _ => Err(lance::Error::io("invalid index diagnostic response")),
            })
            .collect::<lance::Result<Vec<_>>>()?;
        if pages.len() != keys.len() + 2 {
            return Err(lance::Error::io("incomplete index diagnostic snapshot"));
        }
        let failure = decode::<ShardFailure>(&pages[0])?.map(ShardFailure::corrected);
        let cooldown = decode::<TaskCooldown>(&pages[1])?;
        let execution = decode::<Execution>(&pages[2])?;
        if failure
            .as_ref()
            .is_some_and(|f| f.target != target || f.endpoint != endpoint)
            || cooldown
                .as_ref()
                .is_some_and(|c| c.target != target || c.kind != TaskKind::IndexId)
            || execution.as_ref().is_some_and(|e| e.target != target)
        {
            return Err(lance::Error::io("mismatched index diagnostic metadata"));
        }
        let enabled = self.cooldown.after_failures > 0;
        let remaining_ms = if enabled {
            cooldown
                .as_ref()
                .and_then(|c| c.until_ms)
                .map_or(0, |until| {
                    until.saturating_sub(observed_at_ms).max(0) as u64
                })
        } else {
            0
        };
        let preparation = pages[4].kvs().first().map(|kv| kv.value());
        let commit = pages[5].kvs().first().map(|kv| kv.value());
        Ok(IndexMaintenanceStatus {
            observed_at_ms,
            snapshot_revision,
            coordinator_retry: failure.map(|failure| CoordinatorRetry {
                remaining_ms: failure
                    .next_retry_ms
                    .saturating_sub(observed_at_ms.max(0) as u64),
                failure,
            }),
            sweep_cooldown: SweepCooldown {
                enabled,
                record: cooldown,
                active: remaining_ms > 0,
                remaining_ms,
            },
            table_execution: execution,
            target_lock_present: !pages[3].kvs().is_empty(),
            preparation: Preparation {
                present: preparation.is_some(),
                commit_marker_present: commit.is_some(),
                ready_to_commit: preparation.is_some() && preparation == commit,
            },
            queued_index_tasks: task_sample(
                &pages[6],
                target,
                TaskState::Queued,
                &inner.queue_prefix(),
            ),
            running_index_tasks: task_sample(
                &pages[7],
                target,
                TaskState::Running,
                &inner.running_prefix(),
            ),
        })
    }
}

fn decode<T: DeserializeOwned>(page: &etcd_client::GetResponse) -> lance::Result<Option<T>> {
    page.kvs()
        .first()
        .map(|kv| serde_json::from_slice(kv.value()))
        .transpose()
        .map_err(|_| lance::Error::io("invalid index diagnostic metadata"))
}

fn task_sample(
    page: &etcd_client::GetResponse,
    target: &str,
    state: TaskState,
    prefix: &str,
) -> TaskSample {
    let mut sample = TaskSample {
        scan_limit: SCAN_LIMIT,
        scanned_records: page.kvs().len(),
        invalid_records: 0,
        scan_truncated: page.more(),
        complete: !page.more(),
        matching_count_lower_bound: 0,
        exact_count: None,
        preview_truncated: false,
        tasks: Vec::new(),
    };
    for kv in page.kvs() {
        let task = match serde_json::from_slice::<TaskRecord>(kv.value()) {
            Ok(task)
                if task.state == state
                    && kv
                        .key()
                        .strip_prefix(prefix.as_bytes())
                        .is_some_and(|id| id == task.id.as_bytes() && !id.contains(&b'/')) =>
            {
                task
            }
            _ => {
                sample.invalid_records += 1;
                continue;
            }
        };
        if task.kind != TaskKind::IndexId || task.target != target {
            continue;
        }
        sample.matching_count_lower_bound += 1;
        if sample.tasks.len() < PREVIEW_LIMIT {
            sample.tasks.push(TaskSummary {
                id: task.id,
                enqueued_at_ms: task.enqueued_at,
                started_at_ms: task.started_at,
                dependency_count: task.depends_on.len(),
                retained_snapshot: task.snapshot_tag.is_some(),
            });
        }
    }
    sample.complete &= sample.invalid_records == 0;
    sample.exact_count = sample.complete.then_some(sample.matching_count_lower_bound);
    sample.preview_truncated = sample.matching_count_lower_bound > sample.tasks.len();
    sample
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use lance_context_merge::failure::FailureClass;

    async fn fixture() -> TaskStore {
        let mut config = MasterConfig::parse_from(["test"]);
        config.etcd.etcd_endpoints = std::env::var("ETCD_TEST_ENDPOINTS")
            .unwrap()
            .split(',')
            .map(str::to_owned)
            .collect();
        config.etcd.etcd_prefix = format!("/index-status-tasks/{}", generate_id());
        TaskStore::open(&config).await.unwrap()
    }

    async fn contents(store: &TaskStore) -> Vec<(Vec<u8>, Vec<u8>, i64, i64)> {
        store
            .inner
            .client
            .clone()
            .get(
                format!("{}/", store.inner.prefix),
                Some(GetOptions::new().with_prefix()),
            )
            .await
            .unwrap()
            .kvs()
            .iter()
            .map(|kv| {
                (
                    kv.key().to_vec(),
                    kv.value().to_vec(),
                    kv.mod_revision(),
                    kv.lease(),
                )
            })
            .collect()
    }

    async fn read_only(store: &TaskStore, target: &str) -> IndexMaintenanceStatus {
        let before = contents(store).await;
        let report = store.index_status(target).await.unwrap();
        assert_eq!(
            contents(store).await,
            before,
            "diagnosis must not update claims, retries or tasks"
        );
        report
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn index_status_reports_dependent_tasks_and_both_backoff_layers() {
        let store = fixture().await;
        let target = "datagen:events";
        let task = store
            .enqueue(TaskKind::IndexId, target, vec!["dependency".into()])
            .await
            .unwrap();
        assert!(
            store
                .get_active_id(TaskKind::IndexId, target)
                .await
                .unwrap()
                .is_none(),
            "dependent tasks have no standalone dedupe pointer"
        );
        let inner = &store.inner;
        let now = now_ms();
        let failure = ShardFailure {
            target: target.into(),
            endpoint: MaintenanceKind::IndexId.endpoint().into(),
            consecutive_attempts: 16,
            class: FailureClass::Retryable,
            last_error: "index source fragment changed; reprepare [LC_STALE_PREPARATION]".into(),
            last_failure_ms: now as u64,
            next_retry_ms: now as u64 + 3_600_000,
            needs_attention: true,
        };
        let cooldown = TaskCooldown {
            target: target.into(),
            kind: TaskKind::IndexId,
            failures: 100,
            until_ms: Some(now + 21_600_000),
            last_error: "retry budget".into(),
        };
        let mut execution =
            Execution::new(target, MaintenanceKind::Compact.endpoint(), "master-1", 600);
        execution.maintenance = Some(MaintenanceKind::Compact);
        let token = "preparation-token";
        let mut running = task.clone();
        running.id = generate_id();
        running.state = TaskState::Running;
        running.started_at = Some(now);
        let pairs = [
            (
                lance_context_merge::failure::failure_key(&inner.prefix, target, &failure.endpoint),
                serde_json::to_string(&failure).unwrap(),
            ),
            (
                inner.cooldown_key(TaskKind::IndexId, target),
                serde_json::to_string(&cooldown).unwrap(),
            ),
            (
                lance_context_merge::execution_key(&inner.prefix, target),
                serde_json::to_string(&execution).unwrap(),
            ),
            (
                format!(
                    "{}/compact-preparations/{}",
                    inner.prefix,
                    encode_segment(target)
                ),
                token.into(),
            ),
            (inner.compaction_commit_key(target), token.into()),
            (inner.target_lock_key(target), "lock-owner".into()),
            (
                inner.running_key(&running.id),
                serde_json::to_string(&running).unwrap(),
            ),
        ];
        inner
            .client
            .clone()
            .txn(
                Txn::new().and_then(
                    pairs
                        .into_iter()
                        .map(|(key, value)| TxnOp::put(key, value, None))
                        .collect::<Vec<_>>(),
                ),
            )
            .await
            .unwrap();

        let report = read_only(&store, target).await;
        assert!(report.snapshot_revision.is_some());
        let retry = report.coordinator_retry.unwrap();
        assert_eq!(retry.failure.consecutive_attempts, 16);
        assert!(retry.remaining_ms > 0 && retry.remaining_ms <= 3_600_000);
        assert!(report.sweep_cooldown.active);
        assert!(report.sweep_cooldown.remaining_ms > retry.remaining_ms);
        assert_eq!(
            report.table_execution.unwrap().maintenance,
            Some(MaintenanceKind::Compact)
        );
        assert!(report.target_lock_present);
        assert!(report.preparation.present && report.preparation.ready_to_commit);
        assert_eq!(report.queued_index_tasks.exact_count, Some(1));
        assert_eq!(report.queued_index_tasks.tasks[0].id, task.id);
        assert_eq!(report.queued_index_tasks.tasks[0].dependency_count, 1);
        assert_eq!(report.running_index_tasks.exact_count, Some(1));
        assert_eq!(report.running_index_tasks.tasks[0].id, running.id);

        // Match coordinator read semantics without persisting the correction.
        let mut failure = failure;
        failure.class = FailureClass::DataOrConfiguration;
        failure.consecutive_attempts = 1;
        let key =
            lance_context_merge::failure::failure_key(&inner.prefix, target, &failure.endpoint);
        inner
            .client
            .clone()
            .put(key, serde_json::to_vec(&failure).unwrap(), None)
            .await
            .unwrap();
        let corrected = read_only(&store, target)
            .await
            .coordinator_retry
            .unwrap()
            .failure;
        assert_eq!(corrected.class, FailureClass::Retryable);
        assert_eq!(corrected.next_retry_ms, failure.last_failure_ms + 2_000);

        let empty = read_only(&store, "datagen:other").await;
        assert!(empty.coordinator_retry.is_none());
        assert!(!empty.sweep_cooldown.active);
        assert_eq!(empty.queued_index_tasks.exact_count, Some(0));
        assert!(!empty.preparation.present);
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn index_status_rejects_mismatched_task_ids() {
        let store = fixture().await;
        let target = "datagen:events";
        let queued = store
            .enqueue(TaskKind::IndexId, target, Vec::new())
            .await
            .unwrap();
        let running = TaskRecord {
            id: generate_id(),
            state: TaskState::Running,
            ..queued.clone()
        };
        store
            .inner
            .client
            .clone()
            .put(
                store.inner.running_key(&running.id),
                serde_json::to_vec(&running).unwrap(),
                None,
            )
            .await
            .unwrap();
        for (prefix, task) in [
            (store.inner.queue_prefix(), &queued),
            (store.inner.running_prefix(), &running),
        ] {
            store
                .inner
                .client
                .clone()
                .put(
                    format!("{prefix}different-id"),
                    serde_json::to_vec(task).unwrap(),
                    None,
                )
                .await
                .unwrap();
        }
        let report = read_only(&store, target).await;
        for (sample, valid_id) in [
            (report.queued_index_tasks, queued.id),
            (report.running_index_tasks, running.id),
        ] {
            assert_eq!(sample.invalid_records, 1);
            assert!(!sample.complete);
            assert_eq!(sample.exact_count, None);
            assert_eq!(sample.matching_count_lower_bound, 1);
            assert_eq!(sample.tasks.len(), 1);
            assert_eq!(sample.tasks[0].id, valid_id);
        }
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn index_status_incomplete_queue_never_reports_exact_zero() {
        let store = fixture().await;
        let target = "datagen:hidden";
        let seed = TaskRecord {
            id: String::new(),
            kind: TaskKind::IndexId,
            target: "other".into(),
            state: TaskState::Queued,
            error: None,
            detail: None,
            enqueued_at: now_ms(),
            started_at: None,
            finished_at: None,
            depends_on: Vec::new(),
            snapshot_tag: None,
            snapshot_version: None,
        };
        let mut writes = Vec::new();
        for i in 0..=SCAN_LIMIT {
            let mut task = seed.clone();
            task.id = format!("{i:04}");
            if i == SCAN_LIMIT {
                task.target = target.into();
            }
            writes.push(TxnOp::put(
                store.inner.queue_key(&task.id),
                serde_json::to_vec(&task).unwrap(),
                None,
            ));
            if writes.len() == 64 || i == SCAN_LIMIT {
                store
                    .inner
                    .client
                    .clone()
                    .txn(Txn::new().and_then(std::mem::take(&mut writes)))
                    .await
                    .unwrap();
            }
        }
        let report = read_only(&store, target).await;
        assert!(report.queued_index_tasks.scan_truncated);
        assert!(!report.queued_index_tasks.complete);
        assert_eq!(report.queued_index_tasks.scanned_records, SCAN_LIMIT);
        assert_eq!(report.queued_index_tasks.matching_count_lower_bound, 0);
        assert_eq!(report.queued_index_tasks.exact_count, None);

        store
            .inner
            .client
            .clone()
            .delete(
                store.inner.queue_prefix(),
                Some(etcd_client::DeleteOptions::new().with_prefix()),
            )
            .await
            .unwrap();
        for i in 0..=PREVIEW_LIMIT {
            let mut task = seed.clone();
            task.id = format!("{i:04}");
            task.target = target.into();
            writes.push(TxnOp::put(
                store.inner.queue_key(&task.id),
                serde_json::to_vec(&task).unwrap(),
                None,
            ));
        }
        store
            .inner
            .client
            .clone()
            .txn(Txn::new().and_then(writes))
            .await
            .unwrap();
        let report = read_only(&store, target).await;
        assert!(report.queued_index_tasks.complete);
        assert_eq!(
            report.queued_index_tasks.exact_count,
            Some(PREVIEW_LIMIT + 1)
        );
        assert!(report.queued_index_tasks.preview_truncated);
        assert_eq!(report.queued_index_tasks.tasks.len(), PREVIEW_LIMIT);
        store
            .inner
            .client
            .clone()
            .put(store.inner.queue_key("bad"), "not-json", None)
            .await
            .unwrap();
        let report = read_only(&store, target).await;
        assert!(!report.queued_index_tasks.complete);
        assert_eq!(report.queued_index_tasks.exact_count, None);
        assert_eq!(report.queued_index_tasks.invalid_records, 1);
        assert_eq!(
            report.queued_index_tasks.matching_count_lower_bound,
            PREVIEW_LIMIT + 1
        );
    }
}
