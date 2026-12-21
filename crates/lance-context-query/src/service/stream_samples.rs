//! The owner's side of a sampled streaming query's task samples (see
//! [`crate::worker_series`]): each task registration names the task and
//! what to sample, and once execution ends the owner reads each member's
//! samples of the query's tasks into the query's history record.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use datafusion_distributed::SetPlanRequest;
use tonic::codegen::http;
use url::Url;

use crate::history::{Recorder, StreamTaskMissing, StreamTaskSeries, TaskSampling};
use crate::pool::PoolChannels;
use crate::worker_series::{MemberTask, TaskKey, TaskSamples};

/// A sampled query's streaming tasks, as its owner registers them.
pub(crate) struct StreamSamples {
    query: String,
    sampling: TaskSampling,
    history: Arc<Recorder>,
    registered: Mutex<Vec<Registered>>,
}

/// A task registration that asked its member for samples.
#[derive(Debug, Clone)]
struct Registered {
    url: Url,
    samples: TaskSamples,
    dispatched_ms: u64,
}

impl StreamSamples {
    /// Sample the streaming tasks of `query`, which keeps its samples in
    /// `history`, as `sampling` asks.
    pub(crate) fn new(query: &str, sampling: TaskSampling, history: Arc<Recorder>) -> Self {
        Self {
            query: query.to_string(),
            sampling,
            history,
            registered: Mutex::new(Vec::new()),
        }
    }

    /// The header that asks the member at `url` to sample the task
    /// `request` registers, which is recorded; `None` when it cannot be
    /// sent.
    pub(crate) fn register(
        &self,
        url: &Url,
        request: &SetPlanRequest,
    ) -> Option<http::HeaderValue> {
        let samples = TaskSamples {
            key: TaskKey {
                query: self.query.clone(),
                execution: request.task_key.query_id,
                stage: request.task_key.stage_id,
                task: request.task_key.task_number,
            },
            tasks: request.task_count,
            sampling: self.sampling,
        };
        let header = samples.header()?;
        let dispatched_ms = self.history.since_submit_ms().unwrap_or_default();
        self.registered
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .push(Registered {
                url: url.clone(),
                samples,
                dispatched_ms,
            });
        Some(header)
    }

    /// Read the samples of every task registered from its member, waiting
    /// at most `wait` for them, and keep them in the query's history record
    /// with the tasks of `owner` as local ones. Nothing is read once the
    /// record no longer takes them (the query was cancelled).
    pub(crate) async fn collect(&self, channels: &PoolChannels, owner: &Url, wait: Duration) {
        let registered = std::mem::take(
            &mut *self
                .registered
                .lock()
                .unwrap_or_else(|error| error.into_inner()),
        );
        if registered.is_empty() || !self.history.takes_task_series() {
            return;
        }
        let mut members: BTreeMap<Url, Vec<Registered>> = BTreeMap::new();
        for task in registered {
            members.entry(task.url.clone()).or_default().push(task);
        }
        let reads = members.keys().map(|url| {
            let query = self.query.clone();
            async move {
                match tokio::time::timeout(wait, channels.task_series(url, query)).await {
                    Ok(Ok(reply)) => Ok(reply.tasks),
                    Ok(Err(status)) => Err(read_failed(status.code())),
                    Err(_) => Err(StreamTaskMissing::NotCollected),
                }
            }
        });
        let replies = futures::future::join_all(reads).await;
        let settled_ms = self.history.since_submit_ms().unwrap_or_default();
        for ((url, tasks), reply) in members.into_iter().zip(replies) {
            // A member that answered lists the tasks it kept; one it did not
            // list is unreported.
            let (mut kept, missing): (HashMap<(String, u64, u64), MemberTask>, _) = match reply {
                Ok(read) => (
                    read.into_iter()
                        .map(|task| ((task.execution.clone(), task.stage, task.task), task))
                        .collect(),
                    StreamTaskMissing::Unreported,
                ),
                Err(missing) => (HashMap::new(), missing),
            };
            for task in tasks {
                let key = &task.samples.key;
                let entry = StreamTaskSeries::new(
                    key.stage,
                    key.task,
                    task.samples.tasks,
                    url != *owner,
                    task.dispatched_ms,
                    settled_ms,
                    missing,
                );
                let read =
                    kept.remove(&(key.execution.to_string(), key.stage as u64, key.task as u64));
                let entry = match read {
                    Some(read) => entry.read(read.ended, read.head, read.series.as_deref()),
                    None => entry,
                };
                self.history.stream_task_series(entry);
            }
        }
    }
}

/// Why a member's samples were not read, from the status its read failed
/// with. A member that cannot be reached, or whose process changed, fails
/// `Unavailable`; one that runs an older version does not know the call.
/// Any other failure only says its answer could not be read.
fn read_failed(code: tonic::Code) -> StreamTaskMissing {
    match code {
        tonic::Code::Unavailable => StreamTaskMissing::MemberLost,
        tonic::Code::Unimplemented => StreamTaskMissing::Unsupported,
        _ => StreamTaskMissing::NotCollected,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_read_says_only_what_its_status_shows() {
        assert_eq!(
            read_failed(tonic::Code::Unavailable),
            StreamTaskMissing::MemberLost
        );
        assert_eq!(
            read_failed(tonic::Code::Unimplemented),
            StreamTaskMissing::Unsupported
        );
        for code in [
            tonic::Code::Internal,
            tonic::Code::OutOfRange,
            tonic::Code::ResourceExhausted,
            tonic::Code::Unauthenticated,
            tonic::Code::Unknown,
        ] {
            assert_eq!(read_failed(code), StreamTaskMissing::NotCollected);
        }
    }
}
