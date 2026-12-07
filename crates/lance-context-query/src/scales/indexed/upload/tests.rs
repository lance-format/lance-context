use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use async_trait::async_trait;
use datafusion::execution::memory_pool::GreedyMemoryPool;
use object_store::memory::InMemory;
use object_store::{PutResult, UploadPart};
use tokio::sync::Semaphore;

use super::*;
use crate::error::{ErrorCode, QueryError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Failure {
    None,
    Part,
    Complete,
    Abort,
}

#[derive(Debug)]
struct Observations {
    started: Semaphore,
    part_gate: Semaphore,
    abort_started: Semaphore,
    abort_gate: Semaphore,
    calls: AtomicUsize,
    in_flight: AtomicUsize,
    maximum: AtomicUsize,
    completed: AtomicUsize,
    aborted: AtomicUsize,
    bytes: Mutex<Vec<u8>>,
}

impl Observations {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            started: Semaphore::new(0),
            part_gate: Semaphore::new(0),
            abort_started: Semaphore::new(0),
            abort_gate: Semaphore::new(0),
            calls: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            maximum: AtomicUsize::new(0),
            completed: AtomicUsize::new(0),
            aborted: AtomicUsize::new(0),
            bytes: Mutex::new(Vec::new()),
        })
    }
}

struct ActivePart(Arc<Observations>);

impl Drop for ActivePart {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct ControlledUpload {
    state: Arc<Observations>,
    failure: Failure,
}

fn rejected(operation: &str) -> object_store::Error {
    object_store::Error::Generic {
        store: "ControlledShuffleUpload",
        source: format!("injected {operation} failure").into(),
    }
}

#[async_trait]
impl MultipartUpload for ControlledUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        self.state.calls.fetch_add(1, Ordering::SeqCst);
        let state = Arc::clone(&self.state);
        let failure = self.failure;
        Box::pin(async move {
            let active = state.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            state.maximum.fetch_max(active, Ordering::SeqCst);
            let _active = ActivePart(Arc::clone(&state));
            state.started.add_permits(1);
            state.part_gate.acquire().await.unwrap().forget();
            if failure == Failure::Part {
                return Err(rejected("part"));
            }
            state.bytes.lock().unwrap().extend(data.iter().flatten());
            Ok(())
        })
    }

    async fn complete(&mut self) -> object_store::Result<PutResult> {
        if self.failure == Failure::Complete {
            return Err(rejected("complete"));
        }
        self.state.completed.fetch_add(1, Ordering::SeqCst);
        Ok(PutResult {
            e_tag: None,
            version: None,
            extensions: Default::default(),
        })
    }

    async fn abort(&mut self) -> object_store::Result<()> {
        self.state.abort_started.add_permits(1);
        self.state.abort_gate.acquire().await.unwrap().forget();
        self.state.aborted.fetch_add(1, Ordering::SeqCst);
        if self.failure == Failure::Abort {
            return Err(rejected("abort"));
        }
        Ok(())
    }
}

fn controlled(failure: Failure) -> (Upload, Arc<Observations>, Arc<dyn MemoryPool>) {
    let memory: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
    let mut upload = Upload::new(
        Arc::new(InMemory::new()),
        Path::from("task/data"),
        4,
        &memory,
    )
    .unwrap();
    let state = Observations::new();
    upload.upload = Some(Box::new(ControlledUpload {
        state: Arc::clone(&state),
        failure,
    }));
    (upload, state, memory)
}

async fn signaled(semaphore: &Semaphore) {
    tokio::time::timeout(Duration::from_secs(2), semaphore.acquire())
        .await
        .unwrap()
        .unwrap()
        .forget();
}

async fn released(memory: &Arc<dyn MemoryPool>) {
    tokio::time::timeout(Duration::from_secs(2), async {
        while memory.reserved() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn slow_upload_holds_one_part_and_preserves_every_byte() {
    let (mut upload, state, memory) = controlled(Failure::None);
    let admitted = memory.reserved();
    let task = tokio::spawn(async move {
        upload.write(b"0123456789").await?;
        upload.finish().await
    });
    for parts in 1..=3 {
        signaled(&state.started).await;
        assert_eq!(state.calls.load(Ordering::SeqCst), parts);
        assert_eq!(state.in_flight.load(Ordering::SeqCst), 1);
        assert_eq!(memory.reserved(), admitted);
        state.part_gate.add_permits(1);
    }
    assert_eq!(task.await.unwrap().unwrap(), 10);
    assert_eq!(*state.bytes.lock().unwrap(), b"0123456789");
    assert_eq!(state.maximum.load(Ordering::SeqCst), 1);
    assert_eq!(state.completed.load(Ordering::SeqCst), 1);
    assert_eq!(state.aborted.load(Ordering::SeqCst), 0);
    assert_eq!(memory.reserved(), 0);
}

#[tokio::test]
async fn failed_part_or_completion_aborts_before_releasing_its_charge() {
    for failure in [Failure::Part, Failure::Complete] {
        let (mut upload, state, memory) = controlled(failure);
        state.part_gate.add_permits(3);
        let task = tokio::spawn(async move {
            upload.write(b"0123456789").await?;
            upload.finish().await
        });
        let error = task.await.unwrap().unwrap_err();
        assert_eq!(
            QueryError::from_datafusion(&error).code,
            ErrorCode::IntermediateUnavailable
        );
        signaled(&state.abort_started).await;
        assert!(memory.reserved() > 0);
        assert_eq!(state.completed.load(Ordering::SeqCst), 0);
        state.abort_gate.add_permits(1);
        released(&memory).await;
        assert_eq!(state.aborted.load(Ordering::SeqCst), 1);
        assert_eq!(state.in_flight.load(Ordering::SeqCst), 0);
    }
}

#[tokio::test]
async fn cancelling_an_in_flight_part_reclaims_it_and_attempts_abort() {
    for failure in [Failure::None, Failure::Abort] {
        let (mut upload, state, memory) = controlled(failure);
        let task = tokio::spawn(async move { upload.write(b"01234567").await });
        signaled(&state.started).await;
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        signaled(&state.abort_started).await;
        assert_eq!(state.in_flight.load(Ordering::SeqCst), 0);
        assert!(memory.reserved() > 0);
        state.abort_gate.add_permits(1);
        released(&memory).await;
        assert_eq!(state.aborted.load(Ordering::SeqCst), 1);
        assert_eq!(state.completed.load(Ordering::SeqCst), 0);
    }
}

#[tokio::test(start_paused = true)]
async fn a_stalled_abort_cannot_retain_a_query_budget_forever() {
    let (upload, state, memory) = controlled(Failure::None);
    drop(upload);
    signaled(&state.abort_started).await;
    assert!(memory.reserved() > 0);
    tokio::time::advance(ABORT_TIMEOUT).await;
    released(&memory).await;
    assert_eq!(state.aborted.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn small_conditional_uploads_do_not_overwrite_existing_objects() {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let memory: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
    let path = Path::from("task/data");
    let mut first = Upload::new(Arc::clone(&store), path.clone(), 32, &memory).unwrap();
    first.write(b"original").await.unwrap();
    assert_eq!(first.finish().await.unwrap(), 8);
    let mut duplicate = Upload::new(Arc::clone(&store), path.clone(), 32, &memory).unwrap();
    duplicate.write(b"replacement").await.unwrap();
    assert!(duplicate.finish().await.is_err());
    assert_eq!(
        store
            .get(&path)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap()
            .as_ref(),
        b"original"
    );
    assert_eq!(memory.reserved(), 0);
}

#[tokio::test]
async fn cancelled_parts_remain_charged_and_a_retry_cannot_spend_them_again() {
    use crate::scales::quota::StorageBudgets;

    let budgets = Arc::new(StorageBudgets::default());
    let registration = budgets.register("query", 4).unwrap();
    let charge = OutputCharge::Local {
        registry: budgets,
        reference: registration.reference(url::Url::parse("http://127.0.0.1:1234").unwrap()),
    };
    let (upload, state, memory) = controlled(Failure::None);
    let mut upload = upload.with_budget(Some(charge.clone()));
    let task = tokio::spawn(async move { upload.write(b"0123").await });
    signaled(&state.started).await;
    assert_eq!(registration.budget().charged(), 4);
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    signaled(&state.abort_started).await;
    // Neither cancellation nor a completed abort creates a new allowance.
    state.abort_gate.add_permits(1);
    released(&memory).await;
    assert_eq!(registration.budget().charged(), 4);

    let (retry, retry_state, retry_memory) = controlled(Failure::None);
    let mut retry = retry.with_budget(Some(charge));
    let error = retry.write(b"4567").await.unwrap_err();
    assert_eq!(
        QueryError::from_datafusion(&error).code,
        ErrorCode::ResourcesExhausted
    );
    assert_eq!(retry_state.calls.load(Ordering::SeqCst), 0);
    drop(retry);
    signaled(&retry_state.abort_started).await;
    retry_state.abort_gate.add_permits(1);
    released(&retry_memory).await;
}
