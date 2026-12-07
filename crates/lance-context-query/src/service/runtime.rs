//! The Tokio runtime that plans and executes queries.
//!
//! Query execution is CPU-heavy: DataFusion operators and Lance decoding poll
//! for long stretches. Running them on the runtime that serves the node's
//! other HTTP routes, ingestion and WAL maintenance would delay that work, so a
//! node runs queries on a dedicated runtime with a bounded number of threads.
//! Tests and embedders may instead run queries on an existing runtime.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use tokio::runtime::Handle;
use tokio::task::{JoinError, JoinHandle};

/// Where queries run.
#[derive(Debug)]
pub struct QueryRuntime {
    handle: Handle,
    threads: usize,
    owner: Option<Owner>,
}

/// Owns a dedicated runtime on its own thread, so the runtime is never dropped
/// from async context.
#[derive(Debug)]
struct Owner {
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
}

impl Drop for Owner {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
    }
}

impl QueryRuntime {
    /// A dedicated multi-threaded runtime with `threads` worker threads.
    pub fn dedicated(name: &str, threads: usize) -> std::io::Result<Self> {
        let threads = threads.max(1);
        let thread_name = name.to_string();
        let (handle_tx, handle_rx) = std::sync::mpsc::channel();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        std::thread::Builder::new()
            .name(format!("{name}-owner"))
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(threads)
                    .thread_name(thread_name)
                    .enable_all()
                    .build();
                match runtime {
                    Ok(runtime) => {
                        let _ = handle_tx.send(Ok(runtime.handle().clone()));
                        runtime.block_on(async {
                            let _ = shutdown_rx.await;
                        });
                        // Cancelled queries stop at their next await point;
                        // anything still running after this is abandoned.
                        runtime.shutdown_timeout(Duration::from_secs(5));
                    }
                    Err(error) => {
                        let _ = handle_tx.send(Err(error));
                    }
                }
            })?;
        let handle = handle_rx
            .recv()
            .map_err(|_| std::io::Error::other("query runtime thread exited"))??;
        Ok(Self {
            handle,
            threads,
            owner: Some(Owner {
                shutdown: Some(shutdown_tx),
            }),
        })
    }

    /// Run queries on the current runtime. Must be called within one.
    pub fn current() -> Self {
        Self {
            handle: Handle::current(),
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
            owner: None,
        }
    }

    pub fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Worker threads available to queries.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Whether this runtime is dedicated to queries.
    pub fn is_dedicated(&self) -> bool {
        self.owner.is_some()
    }

    /// Spawn a detached task.
    pub fn spawn<F>(&self, future: F) -> JoinHandle<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        self.handle.spawn(future)
    }

    /// Spawn a task that is aborted when the returned handle is dropped, for
    /// work done on behalf of a caller that may go away.
    pub fn spawn_scoped<F>(&self, future: F) -> AbortOnDrop<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        AbortOnDrop::new(self.handle.spawn(future))
    }
}

/// A [`JoinHandle`] that aborts its task when dropped.
#[derive(Debug)]
pub struct AbortOnDrop<T>(JoinHandle<T>);

impl<T> AbortOnDrop<T> {
    pub(crate) fn new(task: JoinHandle<T>) -> Self {
        Self(task)
    }
}

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl<T> Future for AbortOnDrop<T> {
    type Output = Result<T, JoinError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.0).poll(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dedicated_runtime_runs_tasks_on_its_own_threads() {
        let runtime = QueryRuntime::dedicated("query-test", 2).unwrap();
        assert!(runtime.is_dedicated());
        let name = runtime
            .spawn(async { std::thread::current().name().map(str::to_string) })
            .await
            .unwrap();
        assert_eq!(name.as_deref(), Some("query-test"));

        // Dropping the scoped handle aborts the task.
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let scoped = runtime.spawn_scoped(async move {
            let _tx = tx;
            std::future::pending::<()>().await;
        });
        drop(scoped);
        assert!(rx.await.is_err(), "the aborted task dropped its sender");
        // Dropping the runtime from async context must not panic.
        drop(runtime);
    }
}
