use super::*;
use crate::{
    http::journal::AppendResponseError,
    streaming::{Config, FenceReceipt, FenceStage, Lane, ShardLanes, StreamingProducer},
};
use axum::{
    extract::Request,
    http::StatusCode,
    middleware::{self, Next},
    response::IntoResponse,
    Json,
};
use lance_context_core::MergeReservation;
use lance_context_wal::replication::runtime::client::payload_memory::{Pool, Reservation};
use std::collections::BTreeMap;
use tokio::sync::Notify;

struct Memory(Arc<MergeMemoryBudget>);

struct Charge(MergeReservation);

impl Pool for Memory {
    fn try_reserve(&self, bytes: usize) -> Result<Option<Box<dyn Reservation>>> {
        Ok(self
            .0
            .try_reserve(bytes)
            .map(|charge| Box::new(Charge(charge)) as _))
    }
}

impl Reservation for Charge {
    fn bytes(&self) -> usize {
        self.0.bytes()
    }

    fn set_backed_bytes(&mut self, bytes: usize) {
        assert!(bytes <= self.bytes());
    }
}

#[derive(Default)]
struct Gate {
    entered: Notify,
    resume: Notify,
}

impl Gate {
    async fn pause(&self) {
        self.entered.notify_one();
        self.resume.notified().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn terminal_applied_error_unblocks_fence_with_another_lane_pending() -> Result<()> {
    tokio::time::timeout(DEADLINE, exercise_lanes(2, false)).await?
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pending_applied_retry_yields_the_only_request_permit() -> Result<()> {
    tokio::time::timeout(DEADLINE, exercise_lanes(1, false)).await?
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn producer_open_checks_queue_headroom_before_starting_lanes() -> Result<()> {
    tokio::time::timeout(DEADLINE, exercise_lanes(2, true)).await?
}

async fn exercise_lanes(applied_parallelism: usize, check_headroom: bool) -> Result<()> {
    let root = tempfile::tempdir()?;
    let mut definition = (*layout()).clone();
    definition.buckets = vec![10, 20];
    let layout = Arc::new(definition);
    let input = (0..2)
        .map(|bucket| {
            let session = (0..1000)
                .map(|i| format!("session-{i}"))
                .find(|s| Shard::for_session(&layout, &binding(), s).unwrap().bucket == bucket)
                .context("no session for shard")?;
            body(&session, "fence-receipt", 7)
        })
        .collect::<Result<Vec<_>>>()?;
    let spec = TurnIngestionSpec::new(
        input[0].schema(),
        vec!["session_id".into(), "id".into()],
        "session_id",
    )?;
    let c = network::Cluster::open_signed(root.path(), layout.clone()).await?;
    let pending_entered = Arc::new(Notify::new());
    let commit_gate = Arc::new(Gate::default());
    let applied_gate = Arc::new(Gate::default());
    let mut owners = Vec::new();
    let mut lanes = BTreeMap::new();
    for bucket in 0..2 {
        let mut table = binding();
        table.table = Uuid::new_v4();
        table.incarnation = Uuid::new_v4();
        table.destination.dataset = format!("fence-body-{bucket}.lance");
        let shard = Shard { bucket };
        let storage = fault_store::storage(
            &root.path().join(&table.destination.dataset),
            Arc::default(),
        )
        .await?;
        crate::bootstrap::provision_body_shard(
            c.client.clone(),
            layout.clone(),
            table.clone(),
            storage.clone(),
            Identity {
                owner: Uuid::new_v4(),
                acquisition: Uuid::new_v4(),
                manifest: Uuid::new_v4(),
            },
            &fixture::limits(),
            shard,
            &spec,
        )
        .await?;
        let physical = Physical {
            binding: table,
            shard,
            storage,
        };
        let (_, runtime) = physical
            .owner(&c, &layout, &spec, MergeMemoryBudget::new(32 << 20))
            .await?;
        let pending_entered = pending_entered.clone();
        let commit_gate = commit_gate.clone();
        let applied_gate = applied_gate.clone();
        let router = Owner::new(&runtime, keys()?, Default::default())?
            .router()
            .layer(middleware::from_fn(move |request: Request, next: Next| {
                let pending_entered = pending_entered.clone();
                let commit_gate = commit_gate.clone();
                let applied_gate = applied_gate.clone();
                async move {
                    if bucket == 0
                        && request
                            .headers()
                            .contains_key(crate::http::annotations::ACK_MODE)
                    {
                        commit_gate.pause().await;
                    }
                    if !request.uri().path().ends_with("/applied") {
                        return next.run(request).await;
                    }
                    let (status, error, outcome) = if bucket == 0 {
                        pending_entered.notify_one();
                        (
                            StatusCode::SERVICE_UNAVAILABLE,
                            "applied_pending",
                            "unknown",
                        )
                    } else {
                        pending_entered.notified().await;
                        applied_gate.pause().await;
                        (StatusCode::CONFLICT, "prior_request_rejected", "rejected")
                    };
                    (
                        status,
                        Json(serde_json::json!({"error": error, "operation_outcome": outcome})),
                    )
                        .into_response()
                }
            }));
        let server = Server::start(router).await?;
        let client = physical
            .client(
                &root.path().join(format!("fence-producer-{bucket}")),
                server.base.clone(),
                &layout,
                &spec,
                1,
            )
            .await?;
        lanes.insert(
            bucket,
            ShardLanes {
                binding: physical.binding,
                lanes: vec![Lane {
                    client: Arc::new(client),
                    key: 0,
                }],
            },
        );
        owners.push((runtime, server));
    }
    if check_headroom {
        let configured_record = lanes.values().next().unwrap().binding.max_record_bytes as usize;
        let slot_bytes = 2 * configured_record;
        for (pool_bytes, spill_bytes, expected_error) in [
            (2 * slot_bytes, 0, Some("queue record memory unavailable")),
            (slot_bytes, 0, Some("lane slot memory unavailable")),
            (
                2 * slot_bytes,
                configured_record as u64 - 1,
                Some("queue record memory unavailable"),
            ),
            (2 * slot_bytes + configured_record, 0, None),
            (2 * slot_bytes, 2 * configured_record as u64, None),
        ] {
            let budget = MergeMemoryBudget::new(pool_bytes);
            let shards = lanes
                .iter()
                .map(|(&bucket, shard)| {
                    let lane = &shard.lanes[0];
                    (
                        bucket,
                        ShardLanes {
                            binding: shard.binding.clone(),
                            lanes: vec![Lane {
                                client: lane.client.clone(),
                                key: lane.key,
                            }],
                        },
                    )
                })
                .collect();
            let opened = StreamingProducer::open(Config {
                spec: spec.clone(),
                limits: fixture::limits(),
                layout: layout.clone(),
                shards,
                memory: Arc::new(Memory(budget.clone())),
                buffer_ram_bytes: configured_record,
                spill_dir: root.path().join("headroom-spill"),
                spill_bytes,
                applied_parallelism,
                transient: Arc::new(|_| false),
            });
            match opened {
                Ok(producer) => {
                    producer.close().await?;
                    assert!(expected_error.is_none(), "opened without queue headroom");
                }
                Err(error) => {
                    assert_eq!(Some(error.to_string().as_str()), expected_error);
                }
            }
            assert_eq!(budget.reserved(), 0, "producer leaked startup reservations");
        }
        for (runtime, server) in owners {
            server.shutdown().await?;
            drop(runtime);
        }
        return c.shutdown().await;
    }
    let clients: Vec<_> = lanes
        .iter()
        .map(|(&bucket, shard)| (bucket, shard.lanes[0].client.clone()))
        .collect();
    let producer = StreamingProducer::open(Config {
        spec,
        limits: fixture::limits(),
        layout,
        shards: lanes,
        memory: Arc::new(Memory(MergeMemoryBudget::new(64 << 20))),
        buffer_ram_bytes: 8 << 20,
        spill_dir: root.path().join("stream-spill"),
        spill_bytes: 0,
        applied_parallelism,
        transient: Arc::new(|err| {
            err.downcast_ref::<AppendResponseError>()
                .is_some_and(|err| err.code == "applied_pending")
        }),
    })?;
    for batch in input {
        producer.send(batch).await?;
    }
    let metrics = producer.metrics_handle();
    let observe = async {
        tokio::time::timeout(Duration::from_secs(5), commit_gate.entered.notified())
            .await
            .with_context(|| format!("commit gate not reached: {:?}", metrics.snapshot()))?;
        let drain = metrics
            .fence_observation()
            .context("missing commit drain")?;
        assert_eq!(drain.stage, FenceStage::CommitDrain);
        assert!(drain.awaiting.is_empty());
        assert!(drain.commit_drain_seconds.is_none());
        commit_gate.resume.notify_one();

        tokio::time::timeout(Duration::from_secs(5), applied_gate.entered.notified())
            .await
            .with_context(|| {
                format!(
                    "Applied gate not reached: {:?}",
                    metrics.fence_observation()
                )
            })?;
        let applied = metrics
            .fence_observation()
            .context("missing Applied wait")?;
        assert_eq!(applied.stage, FenceStage::Applied);
        assert!(applied.commit_drain_seconds.is_some());
        let mut expected = Vec::new();
        for (bucket, client) in clients {
            let committed = client.last_committed(0).await?.context("missing receipt")?;
            expected.push(FenceReceipt {
                bucket,
                lane: 0,
                index: committed.index,
                stream: committed.meta.stream,
                producer: committed.meta.producer,
                sequence: committed.meta.sequence,
            });
        }
        assert_eq!(applied.awaiting, expected);
        if applied_parallelism == 1 {
            // The first lane's backoff has elapsed, but the second lane still
            // holds the only permit while its response is paused.
            assert!(
                tokio::time::timeout(Duration::from_millis(250), pending_entered.notified())
                    .await
                    .is_err()
            );
        }
        applied_gate.resume.notify_one();
        Ok::<(), anyhow::Error>(())
    };
    let error = {
        let fence = producer.fence();
        tokio::pin!(fence);
        tokio::select! {
            result = &mut fence => bail!("fence resolved before the gates opened: {}", match result {
                Ok(_) => "unexpected success".into(),
                Err(error) => format!("{error:#}"),
            }),
            result = observe => result?,
        }
        tokio::time::timeout(Duration::from_secs(2), &mut fence)
            .await
            .context("terminal error was hidden by a pending lane")?
            .expect_err("terminal receipt error must fail the fence")
    };
    assert!(metrics.fence_observation().is_none());
    assert_eq!(
        error
            .downcast_ref::<AppendResponseError>()
            .map(|e| e.code.as_str()),
        Some("prior_request_rejected")
    );
    assert!(
        producer.fence().await.is_err(),
        "a later fence must see the failure"
    );
    producer.close().await?;
    for (runtime, server) in owners {
        server.shutdown().await?;
        drop(runtime);
    }
    c.shutdown().await
}
