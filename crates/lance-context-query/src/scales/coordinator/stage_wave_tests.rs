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
    graph: &[(usize, Vec<usize>)],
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
        .register("stage-waves", config.max_query_output_bytes)
        .unwrap();
    let task_runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024)))
        .build_arc()
        .unwrap();
    let context = SessionContext::new_with_config_rt(SessionConfig::new(), task_runtime).task_ctx();
    let next_attempts = AttemptCounters::new(
        graph.iter().map(|(num, _)| (*num, 1)),
        context.memory_pool(),
    )
    .unwrap();
    let mut stages = StagePlans::new(context.memory_pool()).unwrap();
    for (num, dependencies) in graph {
        let mut inputs = stages.inputs();
        for dependency in dependencies {
            stages.record_input(&mut inputs, *dependency).unwrap();
        }
        stages
            .insert(StagePlan::new(
                *num,
                1,
                Arc::new(EmptyExec::new(Arc::new(Schema::empty()))),
                ExchangeKind::Coalesce,
                inputs,
                true,
            ))
            .unwrap();
    }
    let manifests = ManifestIndex::new(stages.keys().copied(), context.memory_pool()).unwrap();
    let coordinator = Coordinator {
        query: "stage-waves".into(),
        config,
        runtime,
        placement: Arc::new(Local(Url::parse("http://127.0.0.1:1234").unwrap())),
        progress: Arc::default(),
        stages,
        slots: Semaphore::new(window),
        next_worker: AtomicUsize::new(0),
        manifests: Mutex::new(manifests),
        next_attempts: Mutex::new(next_attempts),
        repairing: tokio::sync::Mutex::new(()),
        output_budget,
        caching: None,
        running: Default::default(),
    };
    (directory, coordinator, context, storage)
}

#[tokio::test]
async fn control_empty_head_starts_no_stage_work() {
    let graph = [(1, vec![])];
    let (_directory, coordinator, context, storage) = fixture(1, &graph).await;
    let retained = context.memory_pool().reserved();
    let held = coordinator.slots.acquire().await.unwrap();
    coordinator
        .run_stages(&[], &context, &storage)
        .await
        .unwrap();
    assert_eq!(coordinator.next_attempts.lock().unwrap().issued_tasks(), 0);
    assert_eq!(context.memory_pool().reserved(), retained);
    drop(held);
    drop(coordinator);
    assert_eq!(context.memory_pool().reserved(), 0);
}

#[tokio::test]
async fn control_closed_admission_fails_and_releases_stage_work() {
    let graph = [(1, vec![])];
    let (_directory, coordinator, context, storage) = fixture(1, &graph).await;
    let retained = context.memory_pool().reserved();
    coordinator.slots.close();
    let error = coordinator
        .run_stages(&[1], &context, &storage)
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Internal);
    assert!(error.message.contains("the task slots were closed"));
    assert_eq!(coordinator.progress.snapshot().attempts, 0);
    assert_eq!(context.memory_pool().reserved(), retained);
    drop(coordinator);
    assert_eq!(context.memory_pool().reserved(), 0);
}

#[tokio::test]
async fn budget_ready_stage_backlog_waits_before_preparing_tasks() {
    let graph: Vec<_> = (1..=64).map(|num| (num, vec![])).collect();
    let inputs: Vec<_> = graph.iter().map(|(num, _)| *num).collect();
    for window in [1, 2] {
        let (_directory, coordinator, context, storage) = fixture(window, &graph).await;
        let retained = context.memory_pool().reserved();
        let held = coordinator.slots.acquire_many(window as u32).await.unwrap();
        let mut running = Box::pin(coordinator.run_stages(&inputs, &context, &storage));
        for _ in 0..4 {
            assert!(futures::poll!(&mut running).is_pending());
            assert_eq!(
                coordinator.next_attempts.lock().unwrap().issued_tasks(),
                window,
                "ready stages must wait before preparing every stage's task queue"
            );
        }
        assert_eq!(coordinator.progress.snapshot().attempts, 0);
        assert!(context.memory_pool().reserved() > retained);
        drop(running);
        assert_eq!(context.memory_pool().reserved(), retained);
        assert_eq!(coordinator.slots.available_permits(), 0);
        drop(held);
        assert_eq!(coordinator.slots.available_permits(), window);
        drop(coordinator);
        assert_eq!(context.memory_pool().reserved(), 0);
    }
}

#[tokio::test]
async fn budget_shared_dependency_starts_one_initial_logical_task() {
    let graph = [(1, vec![]), (2, vec![1]), (3, vec![1])];
    let (_directory, coordinator, context, storage) = fixture(2, &graph).await;
    let retained = context.memory_pool().reserved();
    let held = coordinator.slots.acquire_many(2).await.unwrap();
    let inputs = [2, 3];
    let mut running = Box::pin(coordinator.run_stages(&inputs, &context, &storage));
    for _ in 0..4 {
        assert!(futures::poll!(&mut running).is_pending());
    }
    // Reading the next identity advances the test fixture's counter. No task
    // can execute while its permits are held, and the future is dropped next.
    assert_eq!(
        coordinator
            .next_attempts
            .lock()
            .unwrap()
            .next(1, 0)
            .unwrap(),
        1,
        "a shared dependency must have one initial attempt before any retry"
    );
    assert_eq!(coordinator.progress.snapshot().attempts, 0);
    drop(running);
    assert_eq!(context.memory_pool().reserved(), retained);
    drop(held);
    drop(coordinator);
    assert_eq!(context.memory_pool().reserved(), 0);
}
