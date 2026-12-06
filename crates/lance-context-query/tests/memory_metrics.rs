//! Reservation metrics must follow real pool and backing lifetimes.
#![cfg(feature = "metrics")]

use std::sync::{mpsc, Arc};
use std::time::Duration;

use arrow_buffer::Buffer;
use bytes::Bytes;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool};
use lance_context_query::resources::{
    runtime_env, LanceNativeMemoryPool, QueryMemoryPool, ResourceConfig,
};
use lance_core::memory::{retain_buffer, retain_bytes, NativeMemoryKind, NativeMemoryPool};
use metrics_util::debugging::{DebugValue, DebuggingRecorder, Snapshotter};

fn assert_metric(snapshotter: &Snapshotter, name: &str, pool: &str, expected: DebugValue) {
    let found = snapshotter
        .snapshot()
        .into_vec()
        .into_iter()
        .find(|(key, _, _, _)| {
            key.key().name() == name
                && key.key().labels().count() == 1
                && key
                    .key()
                    .labels()
                    .any(|label| label.key() == "pool" && label.value() == pool)
        })
        .map(|(_, _, _, value)| value);
    assert_eq!(found, Some(expected), "{name}{{pool={pool}}}");
}

fn gauge(snapshotter: &Snapshotter, name: &str, pool: &str, value: f64) {
    assert_metric(snapshotter, name, pool, DebugValue::Gauge(value.into()));
}

fn operator_runtime(limit: usize) -> Arc<datafusion::execution::runtime_env::RuntimeEnv> {
    runtime_env(&ResourceConfig {
        memory_limit: limit,
        spill_limit: 0,
        ..Default::default()
    })
    .unwrap()
}

#[test]
fn node_metrics_count_query_reservations_once_and_preserve_runtime_lifetimes() {
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    metrics::with_local_recorder(&recorder, || {
        let first = operator_runtime(1000);
        let second = operator_runtime(400);
        let owner: Arc<dyn MemoryPool> = Arc::new(QueryMemoryPool::new(
            Arc::clone(&first.memory_pool),
            Some(700),
        ));
        let worker: Arc<dyn MemoryPool> =
            Arc::new(QueryMemoryPool::new(Arc::clone(&first.memory_pool), None));
        let a = MemoryConsumer::new("owner").register(&owner);
        let b = MemoryConsumer::new("worker").register(&worker);
        let c = MemoryConsumer::new("another runtime").register(&second.memory_pool);
        a.try_grow(600).unwrap();
        assert!(a.try_grow(200).is_err()); // Query cap, before the node pool.
        assert_metric(
            &snapshotter,
            "sql_memory_reservation_refusals_total",
            "operator",
            DebugValue::Counter(0),
        );
        assert!(b.try_grow(500).is_err()); // Node cap.
        gauge(&snapshotter, "sql_memory_reserved_bytes", "operator", 600.0);
        assert_metric(
            &snapshotter,
            "sql_memory_reservation_refusals_total",
            "operator",
            DebugValue::Counter(1),
        );
        a.shrink(300);
        b.try_grow(500).unwrap();
        c.try_grow(350).unwrap();
        a.grow(100);
        gauge(
            &snapshotter,
            "sql_memory_reserved_bytes",
            "operator",
            1250.0,
        );
        a.shrink(100);
        gauge(
            &snapshotter,
            "sql_memory_reserved_bytes",
            "operator",
            1150.0,
        );
        gauge(&snapshotter, "sql_memory_limit_bytes", "operator", 1400.0);
        drop((first, owner, worker));
        // Reservations keep both query views and the underlying node alive.
        gauge(&snapshotter, "sql_memory_limit_bytes", "operator", 1400.0);
        drop(a);
        gauge(&snapshotter, "sql_memory_reserved_bytes", "operator", 850.0);
        drop(b);
        gauge(&snapshotter, "sql_memory_reserved_bytes", "operator", 350.0);
        gauge(&snapshotter, "sql_memory_limit_bytes", "operator", 400.0);
        drop(c);
        gauge(&snapshotter, "sql_memory_reserved_bytes", "operator", 0.0);
        drop(second);
        gauge(&snapshotter, "sql_memory_limit_bytes", "operator", 0.0);
    });
}

#[test]
fn native_metrics_follow_arrow_and_bytes_backing_after_the_opener_drops() {
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    metrics::with_local_recorder(&recorder, || {
        let pool = LanceNativeMemoryPool::new(100);
        let arrow = retain_buffer(
            Buffer::from_vec(vec![1_u64, 2, 3, 4]),
            Some(pool.try_reserve(NativeMemoryKind::Decode, 32).unwrap()),
        );
        let bytes = retain_bytes(
            Bytes::from(vec![1_u8; 68]),
            Some(pool.try_reserve(NativeMemoryKind::Read, 68).unwrap()),
        );
        let arrow_slice = arrow.slice_with_length(8, 8);
        let bytes_slice = bytes.slice(2..3);
        assert!(pool.try_reserve_cache(NativeMemoryKind::Index, 1).is_err());
        assert_metric(
            &snapshotter,
            "sql_memory_reservation_refusals_total",
            "native",
            DebugValue::Counter(1),
        );
        drop((arrow, bytes, pool));
        gauge(&snapshotter, "sql_memory_reserved_bytes", "native", 100.0);
        gauge(&snapshotter, "sql_memory_limit_bytes", "native", 100.0);
        assert_eq!(arrow_slice.typed_data::<u64>(), &[2]);
        drop(arrow_slice);
        gauge(&snapshotter, "sql_memory_reserved_bytes", "native", 68.0);
        drop(bytes_slice);
        gauge(&snapshotter, "sql_memory_reserved_bytes", "native", 0.0);
        gauge(&snapshotter, "sql_memory_limit_bytes", "native", 0.0);
    });
}

#[test]
fn concurrent_reservations_use_the_pool_recorder_and_release_every_byte() {
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    metrics::with_local_recorder(&recorder, || {
        let runtime = operator_runtime(1024);
        std::thread::scope(|scope| {
            let (ready_tx, ready_rx) = mpsc::channel();
            let mut releases = Vec::new();
            for _ in 0..8 {
                let ready = ready_tx.clone();
                let (release_tx, release_rx) = mpsc::channel::<()>();
                releases.push(release_tx);
                let pool = Arc::clone(&runtime.memory_pool);
                scope.spawn(move || {
                    // This thread has no local recorder. The pool must keep
                    // its original handles for growth and release here.
                    let reservation = MemoryConsumer::new("concurrent").register(&pool);
                    reservation.try_grow(64).unwrap();
                    ready.send(()).unwrap();
                    // Dropping the senders also releases these threads if a
                    // main-thread assertion fails, avoiding a hung test.
                    let _ = release_rx.recv();
                    for _ in 0..256 {
                        reservation.try_grow(32).unwrap();
                        reservation.shrink(32);
                    }
                });
            }
            drop(ready_tx);
            for _ in 0..8 {
                ready_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            gauge(&snapshotter, "sql_memory_reserved_bytes", "operator", 512.0);
            drop(releases);
        });
        gauge(&snapshotter, "sql_memory_reserved_bytes", "operator", 0.0);
        drop(runtime);
        gauge(&snapshotter, "sql_memory_limit_bytes", "operator", 0.0);
    });
}
