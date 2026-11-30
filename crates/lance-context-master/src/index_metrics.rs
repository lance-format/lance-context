//! Index observations only: no timers here cancel work or change ownership.
//! Phase labels are fixed; task IDs and table names remain in task logs.
use std::{
    collections::BTreeMap,
    future::Future,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use tokio::time::Instant;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Phase {
    Prepare,
    CommitWait,
    Commit,
    Inline,
    Snapshot,
}

impl Phase {
    const ALL: [Self; 5] = [
        Self::Prepare,
        Self::CommitWait,
        Self::Commit,
        Self::Inline,
        Self::Snapshot,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Prepare => "prepare",
            Self::CommitWait => "commit_wait",
            Self::Commit => "commit",
            Self::Inline => "inline",
            Self::Snapshot => "snapshot",
        }
    }
}

#[derive(Default)]
pub(crate) struct IndexMetrics {
    next: AtomicU64,
    // At most one entry per executing index task, bounded by scheduler slots.
    active: Mutex<BTreeMap<u64, (Phase, Instant)>>,
}

impl IndexMetrics {
    fn begin(&self, phase: Phase) -> Observation<'_> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let began = Instant::now();
        self.active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, (phase, began));
        Observation {
            metrics: self,
            id,
            phase,
            began,
            outcome: "cancelled",
        }
    }

    pub(crate) async fn observe<T, E>(
        &self,
        phase: Phase,
        work: impl Future<Output = Result<T, E>>,
    ) -> Result<T, E> {
        let mut observation = self.begin(phase);
        let result = work.await;
        observation.outcome = if result.is_ok() { "success" } else { "error" };
        result
    }

    fn snapshot(&self, now: Instant) -> BTreeMap<Phase, (usize, f64)> {
        let active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let mut phases: BTreeMap<_, _> =
            Phase::ALL.into_iter().map(|p| (p, (0, 0.0_f64))).collect();
        for (phase, began) in active.values() {
            let (count, oldest) = phases.get_mut(phase).unwrap();
            *count += 1;
            *oldest = oldest.max(now.saturating_duration_since(*began).as_secs_f64());
        }
        phases
    }

    fn publish(&self) {
        for (phase, (count, oldest)) in self.snapshot(Instant::now()) {
            metrics::gauge!("master_index_in_flight", "phase" => phase.label()).set(count as f64);
            metrics::gauge!("master_index_oldest_inflight_seconds", "phase" => phase.label())
                .set(oldest);
        }
        metrics::gauge!("master_index_metrics_timestamp_seconds")
            .set(chrono::Utc::now().timestamp_millis() as f64 / 1000.0);
    }
}

struct Observation<'a> {
    metrics: &'a IndexMetrics,
    id: u64,
    phase: Phase,
    began: Instant,
    outcome: &'static str,
}

impl Drop for Observation<'_> {
    fn drop(&mut self) {
        self.metrics
            .active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.id);
        // All completed/abandoned phases contribute, including errors returned
        // by the preparation watchdog. Keep outcomes on the cheap counter,
        // rather than multiplying every histogram bucket by result.
        metrics::histogram!("master_index_phase_duration_seconds", "phase" => self.phase.label())
            .record(self.began.elapsed().as_secs_f64());
        metrics::counter!("master_index_phase_outcomes_total", "phase" => self.phase.label(),
            "outcome" => self.outcome)
        .increment(1);
    }
}

pub(crate) fn spawn(state: &Arc<crate::state::MasterState>) {
    let weak = Arc::downgrade(state);
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_secs(5));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            ticker.tick().await;
            let Some(state) = weak.upgrade() else { return };
            state.index_metrics.publish();
            if state.admission.status().drained() {
                return;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use metrics::{
        Counter, CounterFn, Gauge, Histogram, HistogramFn, Key, KeyName, Metadata, Recorder,
        SharedString, Unit,
    };
    use std::collections::HashMap;

    #[derive(Default)]
    struct Samples(Mutex<Vec<f64>>);
    impl CounterFn for Samples {
        fn increment(&self, n: u64) {
            self.0.lock().unwrap().push(n as f64);
        }
        fn absolute(&self, n: u64) {
            self.0.lock().unwrap().push(n as f64);
        }
    }
    impl HistogramFn for Samples {
        fn record(&self, value: f64) {
            self.0.lock().unwrap().push(value);
        }
    }

    #[derive(Default)]
    struct Capture(Mutex<HashMap<Key, Arc<Samples>>>);
    impl Recorder for Capture {
        fn describe_counter(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn describe_gauge(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn describe_histogram(&self, _: KeyName, _: Option<Unit>, _: SharedString) {}
        fn register_counter(&self, key: &Key, _: &Metadata<'_>) -> Counter {
            Counter::from_arc(
                self.0
                    .lock()
                    .unwrap()
                    .entry(key.clone())
                    .or_default()
                    .clone(),
            )
        }
        fn register_gauge(&self, _: &Key, _: &Metadata<'_>) -> Gauge {
            Gauge::noop()
        }
        fn register_histogram(&self, key: &Key, _: &Metadata<'_>) -> Histogram {
            Histogram::from_arc(
                self.0
                    .lock()
                    .unwrap()
                    .entry(key.clone())
                    .or_default()
                    .clone(),
            )
        }
    }

    #[tokio::test(start_paused = true)]
    async fn failures_and_cancellations_are_timed_once_without_outcome_histogram_labels() {
        let capture = Capture::default();
        let metrics = IndexMetrics::default();
        metrics::with_local_recorder(&capture, || {
            let waker = futures::task::noop_waker();
            let mut context = std::task::Context::from_waker(&waker);
            let mut ok = Box::pin(metrics.observe(Phase::Prepare, async { Ok::<_, ()>(()) }));
            assert!(ok.as_mut().poll(&mut context).is_ready());
            let mut failed = Box::pin(metrics.observe(Phase::Prepare, async {
                Err::<(), _>("sort pool exhausted")
            }));
            assert!(failed.as_mut().poll(&mut context).is_ready());
            let mut cancelled =
                Box::pin(metrics.observe(Phase::Prepare, std::future::pending::<Result<(), ()>>()));
            assert!(cancelled.as_mut().poll(&mut context).is_pending());
            drop(cancelled);
        });
        let samples = capture.0.lock().unwrap();
        let histogram = samples
            .iter()
            .find(|(k, _)| k.name() == "master_index_phase_duration_seconds")
            .unwrap();
        assert_eq!(histogram.1 .0.lock().unwrap().len(), 3);
        assert_eq!(
            histogram
                .0
                .labels()
                .map(|l| (l.key(), l.value()))
                .collect::<Vec<_>>(),
            vec![("phase", "prepare")]
        );
        for outcome in ["success", "error", "cancelled"] {
            let count = samples
                .iter()
                .find(|(k, _)| {
                    k.name() == "master_index_phase_outcomes_total"
                        && k.labels()
                            .any(|l| l.key() == "outcome" && l.value() == outcome)
                })
                .unwrap();
            assert_eq!(*count.1 .0.lock().unwrap(), vec![1.0]);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn concurrent_phases_keep_the_oldest_age_and_clear_on_drop() {
        let metrics = IndexMetrics::default();
        let first = metrics.begin(Phase::Prepare);
        tokio::time::advance(Duration::from_secs(10)).await;
        let second = metrics.begin(Phase::Prepare);
        let commit = metrics.begin(Phase::Commit);
        tokio::time::advance(Duration::from_secs(3)).await;
        assert_eq!(metrics.snapshot(Instant::now())[&Phase::Prepare], (2, 13.0));
        assert_eq!(metrics.snapshot(Instant::now())[&Phase::Commit], (1, 3.0));
        drop(first);
        assert_eq!(metrics.snapshot(Instant::now())[&Phase::Prepare], (1, 3.0));
        drop((second, commit));
        assert!(metrics
            .snapshot(Instant::now())
            .values()
            .all(|v| *v == (0, 0.0)));
    }

    #[tokio::test]
    async fn success_error_and_cancelled_futures_release_the_observation() {
        let metrics = IndexMetrics::default();
        assert_eq!(
            metrics
                .observe(Phase::Prepare, async { Ok::<_, &str>(7) })
                .await,
            Ok(7)
        );
        assert_eq!(
            metrics
                .observe(Phase::Prepare, async {
                    Err::<(), _>("sort pool exhausted")
                })
                .await,
            Err("sort pool exhausted")
        );
        let mut pending =
            Box::pin(metrics.observe(Phase::CommitWait, std::future::pending::<Result<(), ()>>()));
        assert!(futures::poll!(&mut pending).is_pending());
        assert_eq!(metrics.snapshot(Instant::now())[&Phase::CommitWait].0, 1);
        drop(pending);
        assert!(metrics.snapshot(Instant::now()).values().all(|v| v.0 == 0));
    }
}
