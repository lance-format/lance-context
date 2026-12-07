//! RPC dispatch preserves compute isolation and cancellation-owned capacity.

use super::*;

use crate::catalog::StaticDirectory;
use crate::engine::EngineConfig;
use crate::service::QueryRuntime;
use crate::source::{DatasetOpenerConfig, LanceDatasetOpener};
use datafusion::execution::runtime_env::RuntimeEnv;
use std::convert::Infallible;
use std::sync::{Condvar, Mutex};

fn worker(runtime: &QueryRuntime) -> NodeWorker {
    let engine = QueryEngine::new(
        EngineConfig::default(),
        Arc::new(StaticDirectory::new()),
        Arc::new(LanceDatasetOpener::new(DatasetOpenerConfig::default())),
        Arc::new(RuntimeEnv::default()),
    );
    NodeWorker::new(
        &engine,
        None,
        WorkerConfig {
            max_tasks: 1,
            ..Default::default()
        },
    )
    .unwrap()
    .with_query_runtime(runtime.handle().clone())
}

fn request(worker: &NodeWorker, method: &str) -> http::Request<tonic::body::Body> {
    http::Request::builder()
        .uri(format!("/worker/{method}"))
        .header(PROTOCOL_HEADER, worker.protocol.clone())
        .header(INSTANCE_HEADER, instance_header(worker.instance_id()))
        .body(tonic::body::Body::empty())
        .unwrap()
}

fn thread_name() -> String {
    std::thread::current().name().unwrap().to_string()
}

#[derive(Clone, Default)]
struct RecordingService(Arc<Mutex<Vec<(String, String)>>>);

impl Service<http::Request<tonic::body::Body>> for RecordingService {
    type Response = http::Response<tonic::body::Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _: http::Request<tonic::body::Body>) -> Self::Future {
        let called_on = thread_name();
        let observed = Arc::clone(&self.0);
        Box::pin(async move {
            observed.lock().unwrap().push((called_on, thread_name()));
            Ok(http::Response::new(tonic::body::Body::empty()))
        })
    }
}

#[tokio::test]
async fn task_rpc_setup_stays_on_query_threads_while_heartbeats_use_control_threads() {
    let query = QueryRuntime::dedicated("rpc-query", 1).unwrap();
    let control = QueryRuntime::dedicated("rpc-control", 1).unwrap();
    let worker = worker(&query);
    for (method, expected) in [
        ("GetWorkerInfo", "rpc-control"),
        ("CoordinatorChannel", "rpc-query"),
        ("ExecuteTask", "rpc-query"),
    ] {
        let observed = RecordingService::default();
        let mut service = worker.guard(observed.clone());
        let request = request(&worker, method);
        let response = control
            .spawn_scoped(async move { service.call(request).await })
            .await
            .unwrap()
            .unwrap();
        drop(response);
        assert_eq!(
            *observed.0.lock().unwrap(),
            vec![(expected.to_string(), expected.to_string())],
            "{method} ran on the wrong runtime"
        );
        assert_eq!(worker.running_tasks(), 0);
    }
}

#[derive(Clone)]
struct BusyService {
    gate: Arc<(Mutex<bool>, Condvar)>,
    started: Arc<Mutex<Option<tokio::sync::oneshot::Sender<()>>>>,
}

impl Service<http::Request<tonic::body::Body>> for BusyService {
    type Response = http::Response<tonic::body::Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _: http::Request<tonic::body::Body>) -> Self::Future {
        let this = self.clone();
        Box::pin(async move {
            let _ = this.started.lock().unwrap().take().unwrap().send(());
            let (lock, wake) = &*this.gate;
            drop(
                wake.wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(5), |done| {
                    !*done
                })
                .unwrap(),
            );
            std::future::pending().await
        })
    }
}

#[tokio::test]
async fn cancelled_rpc_retains_capacity_until_its_query_poll_stops() {
    let query = QueryRuntime::dedicated("cancel-query", 1).unwrap();
    let control = QueryRuntime::dedicated("cancel-control", 1).unwrap();
    let worker = worker(&query);
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let (started, waiting) = tokio::sync::oneshot::channel();
    let mut service = worker.guard(BusyService {
        gate: Arc::clone(&gate),
        started: Arc::new(Mutex::new(Some(started))),
    });
    let request = request(&worker, "CoordinatorChannel");
    let call = control.spawn(async move { service.call(request).await });
    waiting.await.unwrap();
    call.abort();
    assert!(call.await.unwrap_err().is_cancelled());
    let held_during_poll = worker.running_tasks();
    *gate.0.lock().unwrap() = true;
    gate.1.notify_one();
    tokio::time::timeout(Duration::from_secs(2), async {
        while worker.running_tasks() != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        held_during_poll, 1,
        "capacity was reused before query work stopped"
    );
    assert_eq!(worker.tasks.available_permits(), 1);
}
