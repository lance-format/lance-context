use datafusion::arrow::datatypes::Schema;
use datafusion::execution::memory_pool::GreedyMemoryPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::prelude::{SessionConfig, SessionContext};
use lance::io::ObjectStoreRegistry;

use super::*;

#[derive(Debug)]
struct Local(Url);

impl TaskPlacement for Local {
    fn owner(&self) -> &Url {
        &self.0
    }

    fn ready_workers(&self) -> Vec<Url> {
        vec![self.0.clone()]
    }
}

async fn fixture(
    window: usize,
    tasks: usize,
) -> (
    tempfile::TempDir,
    Coordinator,
    Arc<TaskContext>,
    ScalesStorage,
) {
    let directory = tempfile::tempdir().unwrap();
    let runtime = Arc::new(ScalesRuntime::new(
        Arc::new(ObjectStoreRegistry::default()),
        None,
    ));
    let mut config = ScalesConfig::new(directory.path().to_str().unwrap());
    config.max_running_tasks = window;
    let storage = runtime
        .query_storage(&config.storage_uri, config.retention)
        .await
        .unwrap();
    let output_budget = runtime
        .output_budgets()
        .register("queued-tasks", config.max_query_output_bytes)
        .unwrap();
    let coordinator = Coordinator {
        query: "queued-tasks".into(),
        config,
        runtime,
        placement: Arc::new(Local(Url::parse("http://127.0.0.1:1234").unwrap())),
        progress: Arc::default(),
        stages: [1, 2]
            .into_iter()
            .map(|num| {
                (
                    num,
                    StagePlan {
                        num,
                        tasks,
                        plan: Arc::new(EmptyExec::new(Arc::new(Schema::empty()))),
                        kind: ExchangeKind::Coalesce,
                        inputs: Vec::new(),
                        reproducible: true,
                    },
                )
            })
            .collect(),
        slots: Semaphore::new(window),
        next_worker: AtomicUsize::new(0),
        manifests: Mutex::default(),
        next_attempts: Mutex::default(),
        repairing: tokio::sync::Mutex::new(()),
        output_budget,
    };
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(1024 * 1024)))
        .build_arc()
        .unwrap();
    let context = SessionContext::new_with_config_rt(SessionConfig::new(), runtime).task_ctx();
    (directory, coordinator, context, storage)
}

#[tokio::test]
async fn a_full_slot_window_does_not_prepare_the_entire_task_backlog() {
    for window in [1, 2] {
        for tasks in [8, 4097] {
            let (_directory, coordinator, context, storage) = fixture(window, tasks).await;
            // Hold actual attempt admission. No RPC, plan encoding or task
            // execution can begin; the coordinator is allowed only a bounded
            // number of logical task futures waiting at that boundary.
            let held = coordinator.slots.acquire_many(window as u32).await.unwrap();
            let tasks = TaskSet::all(tasks, context.memory_pool()).unwrap();
            let mut running = Box::pin(coordinator.run_tasks(
                coordinator.stage(1).unwrap(),
                tasks,
                false,
                &context,
                &storage,
            ));
            for _ in 0..4 {
                assert!(futures::poll!(&mut running).is_pending());
                assert_eq!(
                    coordinator.next_attempts.lock().unwrap().len(),
                    window,
                    "waiting tasks must not allocate an attempt for the entire backlog"
                );
            }
            assert_eq!(coordinator.progress.snapshot().attempts, 0);
            assert!(context.memory_pool().reserved() > 0);
            drop(running);
            assert_eq!(context.memory_pool().reserved(), 0);
            assert_eq!(coordinator.slots.available_permits(), 0);
            drop(held);
            assert_eq!(coordinator.slots.available_permits(), window);
        }
    }
}

#[tokio::test]
async fn cancelling_one_stage_queue_preserves_another_stage_queue() {
    let (_directory, coordinator, context, storage) = fixture(2, 4097).await;
    let held = coordinator.slots.acquire_many(2).await.unwrap();
    let mut first = Box::pin(coordinator.run_tasks(
        coordinator.stage(1).unwrap(),
        TaskSet::all(4097, context.memory_pool()).unwrap(),
        false,
        &context,
        &storage,
    ));
    assert!(futures::poll!(&mut first).is_pending());
    let one_queue = context.memory_pool().reserved();
    let mut second = Box::pin(coordinator.run_tasks(
        coordinator.stage(2).unwrap(),
        TaskSet::all(4097, context.memory_pool()).unwrap(),
        false,
        &context,
        &storage,
    ));
    assert!(futures::poll!(&mut second).is_pending());
    assert_eq!(context.memory_pool().reserved(), 2 * one_queue);
    assert_eq!(coordinator.next_attempts.lock().unwrap().len(), 4);
    drop(first);
    assert_eq!(context.memory_pool().reserved(), one_queue);
    assert!(futures::poll!(&mut second).is_pending());
    assert_eq!(coordinator.progress.snapshot().attempts, 0);
    drop(second);
    assert_eq!(context.memory_pool().reserved(), 0);
    drop(held);
    assert_eq!(coordinator.slots.available_permits(), 2);
}

#[tokio::test]
async fn closed_attempt_admission_fails_and_releases_task_queue_reservations() {
    let (_directory, coordinator, context, storage) = fixture(1, 4097).await;
    coordinator.slots.close();
    let error = coordinator
        .run_tasks(
            coordinator.stage(1).unwrap(),
            TaskSet::all(4097, context.memory_pool()).unwrap(),
            false,
            &context,
            &storage,
        )
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Internal);
    assert!(error.message.contains("the task slots were closed"));
    assert_eq!(coordinator.progress.snapshot().attempts, 0);
    assert_eq!(context.memory_pool().reserved(), 0);
}
