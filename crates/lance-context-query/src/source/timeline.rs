//! When the partitions of one scan instance start and end.
//!
//! A scan's partitions read fixed lists of fragments ([`super::split`]): one
//! that ends early leaves its task's other partitions to finish alone. Each
//! partition stream of a [`super::LanceScanExec`] instance (one task's, or a
//! local plan's) records how long its consumer waited on it
//! (`scan_wait_time`: from a poll that returned pending until one returned a
//! batch) and how long it went unpolled after a batch
//! (`scan_downstream_time`: its consumer busy with the batch). Once every
//! partition has ended, the instance records its `scan_window_time` (first
//! poll to last end), `scan_tail_time` (first end to last end),
//! `scan_idle_time` (the partitions' time in the window after each ended;
//! an empty partition idles the whole window) and `scan_start_skew_time`
//! (first to last first poll), counting only partitions that read
//! something. An instance one of whose partitions failed, was dropped before
//! it ended or was executed twice counts it in `scan_partitions_unfinished`
//! and records no summary: its tail is unknown, not zero.

use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::Result;
use datafusion::execution::{RecordBatchStream, SendableRecordBatchStream};
use datafusion::physical_plan::metrics::{
    Count, ExecutionPlanMetricsSet, MetricBuilder, MetricValue, Time,
};
use futures::{Stream, StreamExt};

/// One partition's span within its scan instance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Span {
    /// When it was first polled; none for an empty partition.
    pub first_poll: Option<Instant>,
    pub ended: Option<Instant>,
}

/// An instance's summary, once every partition ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Summary {
    pub window: Duration,
    pub tail: Duration,
    pub idle: Duration,
    pub start_skew: Duration,
}

/// The summary of `spans`, every partition's: none until every partition
/// ended, or when none read anything.
pub(super) fn summarize(spans: &[Span]) -> Option<Summary> {
    if spans.iter().any(|span| span.ended.is_none()) {
        return None;
    }
    let read: Vec<(Instant, Instant)> = spans
        .iter()
        .filter_map(|span| Some((span.first_poll?, span.ended?)))
        .collect();
    let start = read.iter().map(|(first, _)| *first).min()?;
    let last_start = read.iter().map(|(first, _)| *first).max()?;
    let end = read.iter().map(|(_, ended)| *ended).max()?;
    let first_end = read.iter().map(|(_, ended)| *ended).min()?;
    let idle = spans
        .iter()
        .map(|span| match (span.first_poll, span.ended) {
            (Some(_), Some(ended)) => end.saturating_duration_since(ended.max(start)),
            // Empty: idle for the whole window.
            _ => end.saturating_duration_since(start),
        })
        .sum();
    Some(Summary {
        window: end.saturating_duration_since(start),
        tail: end.saturating_duration_since(first_end),
        idle,
        start_skew: last_start.saturating_duration_since(start),
    })
}

#[derive(Debug, Default)]
struct State {
    spans: Vec<Span>,
    executed: Vec<bool>,
    /// A partition failed, was dropped before it ended or was executed
    /// again: the instance has no summary.
    unfinished: bool,
    settled: bool,
}

/// The partitions of one scan instance (see the module doc).
#[derive(Debug)]
pub(super) struct ScanTimeline {
    state: Mutex<State>,
    metrics: ExecutionPlanMetricsSet,
    unfinished: Count,
}

impl ScanTimeline {
    pub(super) fn new(partitions: usize, metrics: &ExecutionPlanMetricsSet) -> Self {
        Self {
            state: Mutex::new(State {
                spans: vec![Span::default(); partitions],
                executed: vec![false; partitions],
                ..State::default()
            }),
            metrics: metrics.clone(),
            unfinished: MetricBuilder::new(metrics).global_counter("scan_partitions_unfinished"),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Partition `partition` is executed: `stream` reads it, timed; with
    /// none it is empty and ends now. `on_end` runs once when it ends,
    /// fails or is dropped. A partition executed again is not timed, and
    /// its `on_end` does not run.
    pub(super) fn execute(
        self: &Arc<Self>,
        partition: usize,
        stream: Option<SendableRecordBatchStream>,
        on_end: Option<Box<dyn FnOnce() + Send>>,
        schema: SchemaRef,
    ) -> SendableRecordBatchStream {
        {
            let mut state = self.lock();
            match state.executed.get_mut(partition) {
                Some(executed) if !*executed => *executed = true,
                _ => {
                    // Executed again (or out of range): the spans cannot
                    // tell which run they time.
                    drop(state);
                    self.unfinished(partition);
                    let stream = stream.unwrap_or_else(|| {
                        Box::pin(
                            datafusion::physical_plan::stream::EmptyRecordBatchStream::new(schema),
                        )
                    });
                    return stream;
                }
            }
        }
        let Some(inner) = stream else {
            self.end(partition, Instant::now());
            if let Some(on_end) = on_end {
                on_end();
            }
            return Box::pin(
                datafusion::physical_plan::stream::EmptyRecordBatchStream::new(schema),
            );
        };
        Box::pin(TimedStream {
            inner,
            timeline: Arc::clone(self),
            partition,
            wait: MetricBuilder::new(&self.metrics).subset_time("scan_wait_time", partition),
            downstream: MetricBuilder::new(&self.metrics)
                .subset_time("scan_downstream_time", partition),
            polled: false,
            pending_since: None,
            ready_at: None,
            ended: false,
            on_end,
        })
    }

    fn polled(&self, partition: usize, at: Instant) {
        if let Some(span) = self.lock().spans.get_mut(partition) {
            span.first_poll.get_or_insert(at);
        }
    }

    fn end(&self, partition: usize, at: Instant) {
        let mut state = self.lock();
        if let Some(span) = state.spans.get_mut(partition) {
            span.ended = Some(at);
        }
        if state.unfinished || state.settled {
            return;
        }
        if let Some(summary) = summarize(&state.spans) {
            state.settled = true;
            drop(state);
            for (name, duration) in [
                ("scan_window_time", summary.window),
                ("scan_tail_time", summary.tail),
                ("scan_idle_time", summary.idle),
                ("scan_start_skew_time", summary.start_skew),
            ] {
                let time = Time::new();
                time.add_duration(duration);
                MetricBuilder::new(&self.metrics).build(MetricValue::Time {
                    name: name.into(),
                    time,
                });
            }
        }
    }

    fn unfinished(&self, _partition: usize) {
        self.lock().unfinished = true;
        self.unfinished.add(1);
    }
}

/// A partition's stream, timed for its [`ScanTimeline`].
struct TimedStream {
    inner: SendableRecordBatchStream,
    timeline: Arc<ScanTimeline>,
    partition: usize,
    wait: Time,
    downstream: Time,
    polled: bool,
    pending_since: Option<Instant>,
    ready_at: Option<Instant>,
    ended: bool,
    on_end: Option<Box<dyn FnOnce() + Send>>,
}

impl TimedStream {
    fn finish(&mut self, at: Option<Instant>) {
        self.ended = true;
        match at {
            Some(at) => self.timeline.end(self.partition, at),
            None => self.timeline.unfinished(self.partition),
        }
        if let Some(on_end) = self.on_end.take() {
            on_end();
        }
    }
}

impl Stream for TimedStream {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        if this.ended {
            return this.inner.poll_next_unpin(cx);
        }
        let now = Instant::now();
        if !this.polled {
            this.polled = true;
            this.timeline.polled(this.partition, now);
        }
        if let Some(ready) = this.ready_at.take() {
            this.downstream
                .add_duration(now.saturating_duration_since(ready));
        }
        let poll = this.inner.poll_next_unpin(cx);
        if let Poll::Ready(item) = &poll {
            let after = Instant::now();
            if let Some(since) = this.pending_since.take() {
                this.wait
                    .add_duration(after.saturating_duration_since(since));
            }
            match item {
                Some(Ok(_)) => this.ready_at = Some(after),
                Some(Err(_)) => this.finish(None),
                None => this.finish(Some(after)),
            }
        } else {
            this.pending_since.get_or_insert(now);
        }
        poll
    }
}

impl RecordBatchStream for TimedStream {
    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }
}

impl Drop for TimedStream {
    fn drop(&mut self) {
        if !self.ended {
            self.finish(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::Int32Array;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;

    use super::*;

    fn at(start: Instant, ms: u64) -> Option<Instant> {
        Some(start + Duration::from_millis(ms))
    }

    #[test]
    fn summaries_measure_the_tail_and_idle_of_uneven_partitions() {
        let start = Instant::now();
        let ms = Duration::from_millis;
        let spans = [
            Span {
                first_poll: at(start, 0),
                ended: at(start, 100),
            },
            Span {
                first_poll: at(start, 10),
                ended: at(start, 400),
            },
            // Empty: ended at execute, before the window.
            Span {
                first_poll: None,
                ended: at(start, 0),
            },
        ];
        assert_eq!(
            summarize(&spans),
            Some(Summary {
                window: ms(400),
                tail: ms(300),
                idle: ms(300) + ms(0) + ms(400),
                start_skew: ms(10),
            })
        );
        // Not every partition ended, or none read: no summary.
        let mut running = spans;
        running[1].ended = None;
        assert_eq!(summarize(&running), None);
        let empty = [Span {
            first_poll: None,
            ended: at(start, 0),
        }];
        assert_eq!(summarize(&empty), None);
    }

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, false)]))
    }

    fn batches(count: usize) -> SendableRecordBatchStream {
        let batch =
            RecordBatch::try_new(schema(), vec![Arc::new(Int32Array::from(vec![1, 2]))]).unwrap();
        Box::pin(RecordBatchStreamAdapter::new(
            schema(),
            futures::stream::iter((0..count).map(move |_| Ok(batch.clone()))),
        ))
    }

    fn time(metrics: &ExecutionPlanMetricsSet, name: &str) -> Option<usize> {
        metrics
            .clone_inner()
            .sum_by_name(name)
            .map(|value| value.as_usize())
    }

    #[tokio::test]
    async fn an_instance_summarizes_once_every_partition_ended() {
        let metrics = ExecutionPlanMetricsSet::new();
        let timeline = Arc::new(ScanTimeline::new(3, &metrics));
        let ended = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let on_end = || {
            let ended = Arc::clone(&ended);
            Some(Box::new(move || {
                ended.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }) as Box<dyn FnOnce() + Send>)
        };
        let empty = timeline.execute(2, None, on_end(), schema());
        let mut first = timeline.execute(0, Some(batches(2)), on_end(), schema());
        let mut second = timeline.execute(1, Some(batches(1)), on_end(), schema());
        assert_eq!(ended.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(
            first.next().await.map(|batch| batch.unwrap().num_rows()),
            Some(2)
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
        while first.next().await.is_some() {}
        assert_eq!(time(&metrics, "scan_window_time"), None, "one still runs");
        tokio::time::sleep(Duration::from_millis(20)).await;
        while second.next().await.is_some() {}
        assert_eq!(ended.load(std::sync::atomic::Ordering::SeqCst), 3);
        let window = time(&metrics, "scan_window_time").unwrap();
        let tail = time(&metrics, "scan_tail_time").unwrap();
        let idle = time(&metrics, "scan_idle_time").unwrap();
        assert!(tail >= 20_000_000 && window >= tail, "{window} {tail}");
        // The empty partition idles the whole window, the first its tail.
        assert!(idle >= window + tail, "{idle} {window} {tail}");
        assert!(time(&metrics, "scan_downstream_time").unwrap() >= 20_000_000);
        assert_eq!(time(&metrics, "scan_partitions_unfinished"), Some(0));
        drop(empty);
    }

    #[tokio::test]
    async fn a_dropped_or_repeated_partition_leaves_no_summary() {
        let metrics = ExecutionPlanMetricsSet::new();
        let timeline = Arc::new(ScanTimeline::new(2, &metrics));
        let mut first = timeline.execute(0, Some(batches(1)), None, schema());
        let second = timeline.execute(1, Some(batches(1)), None, schema());
        // Executed again: its spans could not tell the runs apart.
        let again = timeline.execute(0, Some(batches(1)), None, schema());
        drop(second);
        while first.next().await.is_some() {}
        drop(again);
        assert_eq!(time(&metrics, "scan_partitions_unfinished"), Some(2));
        assert_eq!(time(&metrics, "scan_window_time"), None);
    }
}
