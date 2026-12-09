use super::*;
use bytes::Bytes;
use http_body_util::Full;
use hyper::{body::Incoming, service::service_fn, Request, Response, StatusCode};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    convert::Infallible,
    sync::atomic::{AtomicBool, Ordering},
};

/// Set once the blocking open finished and every component started. Until
/// then `/status` reports only open progress and readiness stays false.
pub(super) struct Started {
    pub handle: runtime::Handle,
    pub peers: Arc<peer::Statistics>,
    pub snapshots: Arc<snapshot::Statistics>,
}
pub(super) struct State {
    pub node: u64,
    pub groups: Vec<u64>,
    pub draining: AtomicBool,
    pub maintenance: maintenance::Shared,
    pub started: std::sync::OnceLock<Started>,
}
impl State {
    pub fn handle(&self) -> &runtime::Handle {
        &self.started.get().expect("WAL service started").handle
    }
}
#[derive(Serialize)]
struct Opening {
    /// Checkpoint pack bytes verified so far / to verify (all groups).
    read_bytes: u64,
    total_bytes: u64,
}
#[derive(Serialize)]
struct OpeningView {
    node: u64,
    ready: bool,
    opening: Opening,
}
fn opening() -> Opening {
    use crate::replication::checkpoint::{REOPEN_READ_BYTES, REOPEN_TOTAL_BYTES};
    Opening {
        read_bytes: REOPEN_READ_BYTES.load(Ordering::Relaxed),
        total_bytes: REOPEN_TOTAL_BYTES.load(Ordering::Relaxed),
    }
}
/// Local retention sizes for one group (observation only).
#[derive(Serialize)]
struct GroupRetention {
    /// Accepted payload not yet retired by source closure (replicated state).
    accepted_payload_bytes: u64,
    /// Unretired accepted records and the `max_records` cap they count against.
    accepted_records: u64,
    max_records: u64,
    /// Configured `max_retained_payload_bytes`; None = unlimited.
    retained_payload_limit: Option<u64>,
    installed_pack_bytes: u64,
    installed_state_bytes: u64,
}
#[derive(Serialize)]
struct Group {
    status: crate::replication::Status,
    elections: crate::replication::ElectionObservation,
    checkpoint_index: u64,
    first_retained_index: u64,
    observed_age_ms: u64,
    polling: bool,
    stopped: bool,
    fetch: runtime::FetchObservation,
    peer_step: BTreeMap<u64, BTreeMap<&'static str, runtime::PeerStepObservation>>,
    durable_poll: runtime::PollObservation,
    persistence: Option<runtime::PersistenceObservation>,
    append: runtime::AppendObservation,
    retention: GroupRetention,
    /// WAL payload retirement (accepted/unretired, closure outcomes, lag).
    retirement: crate::replication::retire_metrics::GroupView,
    /// Per source table closure/pin/unretired view.
    sources: BTreeMap<uuid::Uuid, crate::replication::retire_metrics::SourceView>,
}
#[derive(Serialize)]
struct View {
    node: u64,
    ready: bool,
    groups: BTreeMap<u64, Group>,
    admission: runtime::Admission,
    appends: BTreeMap<&'static str, u64>,
    last_append_disk_refusal: Option<crate::admission::DiskBudgetExhausted>,
    last_append_proposal_failure: Option<crate::replication::ProposalFailure>,
    append_execution: runtime::client::timing::Observation,
    append_receive: BTreeMap<&'static str, runtime::client::timing::Observation>,
    data_transport: runtime::client::DataTransportObservation,
    disk: Option<crate::admission::Snapshot>,
    /// Bucketed pack+state file bytes minus those of installed images.
    orphan_image_bytes: Option<u64>,
    opening: Opening,
    maintenance: maintenance::Progress,
    native_io_process: native_io::Observation,
    snapshots_sent: u64,
    snapshots_installed: u64,
    snapshots_failed: u64,
    outbound_snapshots: Vec<snapshot::TransferObservation>,
    inbound_snapshots: Vec<snapshot::ReceiveObservation>,
    peer_drops: (u64, u64),
    peer_rejections: runtime::PeerRejections,
    peer_sent_frames: u64,
    peer_received_frames: u64,
    peer_dropped_outbound: u64,
    peer_enqueue_not_ready: u64,
    peer_enqueue_byte_capacity: u64,
    peer_enqueue_queue_full: u64,
    peer_enqueue_queue_closed: u64,
    peer_failed_exchanges: u64,
    peer_rejected_connections: u64,
    peer_rejected_packets: u64,
    peer_destinations: BTreeMap<u64, peer::DestinationObservation>,
}
impl State {
    fn view(&self) -> Result<View> {
        let started = self.started.get().context("WAL service still opening")?;
        let mut ready = !self.draining.load(Ordering::Acquire);
        let mut groups = BTreeMap::new();
        let mut installed = 0u64;
        for &group in &self.groups {
            let o = started.handle.observation(group)?;
            installed = installed
                .saturating_add(o.retention.installed_pack_bytes)
                .saturating_add(o.retention.installed_state_bytes);
            let age = o.observed_at.elapsed();
            ready &= !o.stopped && o.failure.is_none() && age <= Duration::from_secs(15);
            groups.insert(
                group,
                Group {
                    status: o.status,
                    elections: o.elections,
                    checkpoint_index: o.checkpoint_index,
                    first_retained_index: o.first_retained_index,
                    observed_age_ms: age.as_millis().min(u64::MAX as u128) as u64,
                    polling: o.polling,
                    stopped: o.stopped,
                    fetch: o.fetch,
                    peer_step: o.peer_step,
                    durable_poll: o.durable_poll,
                    persistence: o.persistence,
                    append: o.append,
                    retention: GroupRetention {
                        accepted_payload_bytes: o.retention.accepted_payload_bytes,
                        accepted_records: o.retention.accepted_records,
                        max_records: o.retention.max_records,
                        retained_payload_limit: o.retention.retained_payload_limit,
                        installed_pack_bytes: o.retention.installed_pack_bytes,
                        installed_state_bytes: o.retention.installed_state_bytes,
                    },
                    retirement: o.retirement.retirement,
                    sources: o.retirement.sources,
                },
            );
        }
        let disk = started.handle.disk_budget();
        let orphan_image_bytes = disk.as_ref().map(|d| {
            d.files
                .pack_bytes
                .saturating_add(d.files.state_bytes)
                .saturating_sub(installed)
        });
        let handle = &started.handle;
        Ok(View {
            node: self.node,
            ready,
            groups,
            admission: handle.admission(),
            appends: handle.append_observation(),
            last_append_disk_refusal: handle.last_append_disk_refusal(),
            last_append_proposal_failure: handle.last_append_proposal_failure(),
            append_execution: handle.append_execution_timing(),
            append_receive: handle.append_receive_timings(),
            data_transport: handle.data_transport_observation(),
            disk,
            orphan_image_bytes,
            opening: opening(),
            maintenance: self
                .maintenance
                .lock()
                .map_err(|_| anyhow::anyhow!("maintenance observation unavailable"))?
                .clone(),
            native_io_process: native_io::observe(),
            snapshots_sent: started.snapshots.sent.load(Ordering::Relaxed),
            snapshots_installed: started.snapshots.installed.load(Ordering::Relaxed),
            snapshots_failed: started.snapshots.failed.load(Ordering::Relaxed),
            outbound_snapshots: started.snapshots.outbound_observations(),
            inbound_snapshots: started.snapshots.inbound_observations(),
            peer_drops: handle.peer_drops(),
            peer_rejections: handle.peer_rejections(),
            peer_sent_frames: started.peers.sent_frames.load(Ordering::Relaxed),
            peer_received_frames: started.peers.received_frames.load(Ordering::Relaxed),
            peer_dropped_outbound: started.peers.dropped_outbound.load(Ordering::Relaxed),
            peer_enqueue_not_ready: started.peers.enqueue_not_ready.load(Ordering::Relaxed),
            peer_enqueue_byte_capacity: started.peers.enqueue_byte_capacity.load(Ordering::Relaxed),
            peer_enqueue_queue_full: started.peers.enqueue_queue_full.load(Ordering::Relaxed),
            peer_enqueue_queue_closed: started.peers.enqueue_queue_closed.load(Ordering::Relaxed),
            peer_failed_exchanges: started.peers.failed_exchanges.load(Ordering::Relaxed),
            peer_rejected_connections: started.peers.rejected_connections.load(Ordering::Relaxed),
            peer_rejected_packets: started.peers.rejected_packets.load(Ordering::Relaxed),
            peer_destinations: started.peers.destination_observations(),
        })
    }
}
async fn respond(
    state: Arc<State>,
    request: Request<Incoming>,
) -> Result<Response<Full<Bytes>>, Infallible> {
    let (code, body) = if request.method() != hyper::Method::GET {
        (StatusCode::METHOD_NOT_ALLOWED, Bytes::new())
    } else {
        match request.uri().path() {
            "/health/live" => (StatusCode::OK, Bytes::from_static(b"{\"live\":true}\n")),
            "/status" if state.started.get().is_none() => (
                StatusCode::SERVICE_UNAVAILABLE,
                Bytes::from(
                    serde_json::to_vec(&OpeningView {
                        node: state.node,
                        ready: false,
                        opening: opening(),
                    })
                    .unwrap_or_default(),
                ),
            ),
            "/metrics" if state.started.get().is_some() => match state.view() {
                Ok(view) => (StatusCode::OK, Bytes::from(prometheus_text(&view))),
                Err(_) => (StatusCode::SERVICE_UNAVAILABLE, Bytes::new()),
            },
            "/health/ready" | "/status" => match state.view() {
                Ok(view) => (
                    if view.ready {
                        StatusCode::OK
                    } else {
                        StatusCode::SERVICE_UNAVAILABLE
                    },
                    Bytes::from(serde_json::to_vec(&view).unwrap_or_default()),
                ),
                Err(_) => (StatusCode::SERVICE_UNAVAILABLE, Bytes::new()),
            },
            _ => (StatusCode::NOT_FOUND, Bytes::new()),
        }
    };
    let content_type = if request.uri().path() == "/metrics" {
        "text/plain; version=0.0.4"
    } else {
        "application/json"
    };
    Ok(Response::builder()
        .status(code)
        .header("content-type", content_type)
        .body(Full::new(body))
        .expect("fixed HTTP response"))
}
/// Prometheus text exposition of WAL metrics, per group and per source
/// table. Derived from the same observation as `/status` (refreshed at most
/// once per second by each group worker); nothing here touches apply state.
fn prometheus_text(view: &View) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let mut family = |name: &str, kind: &str, help: &str, rows: Vec<(String, f64)>| {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
        for (labels, value) in rows {
            let _ = writeln!(out, "{name}{{{labels}}} {value}");
        }
    };
    let node = view.node;
    let g = |group: &u64| format!("node=\"{node}\",group=\"{group}\"");
    let t = |group: &u64, table: &uuid::Uuid| {
        format!("node=\"{node}\",group=\"{group}\",table=\"{table}\"")
    };
    let groups = &view.groups;
    let per_group = |f: &dyn Fn(&Group) -> f64| -> Vec<(String, f64)> {
        groups.iter().map(|(id, x)| (g(id), f(x))).collect()
    };
    let per_table = |f: &dyn Fn(&crate::replication::retire_metrics::SourceView) -> Option<f64>| {
        groups
            .iter()
            .flat_map(|(id, x)| {
                x.sources
                    .iter()
                    .filter_map(move |(table, s)| f(s).map(|v| (t(id, table), v)))
            })
            .collect::<Vec<_>>()
    };
    family(
        "lance_wal_raft_term",
        "gauge",
        "Raft term observed on this node.",
        per_group(&|x| x.status.term as f64),
    );
    family(
        "lance_wal_raft_leader",
        "gauge",
        "Leader node ID observed on this node (0 when unknown).",
        per_group(&|x| x.status.leader as f64),
    );
    family(
        "lance_wal_election_timeouts_total",
        "counter",
        "Local Raft election timer expirations on non-leaders since process start.",
        per_group(&|x| x.elections.timeouts as f64),
    );
    family(
        "lance_wal_leadership_acquisitions_total",
        "counter",
        "Local transitions into the Raft Leader role since process start.",
        per_group(&|x| x.elections.leadership_acquisitions as f64),
    );
    family(
        "lance_wal_retained_records",
        "gauge",
        "Unretired accepted data records held by the group (counts against max_records).",
        per_group(&|x| x.retirement.accepted_records as f64),
    );
    family(
        "lance_wal_max_records",
        "gauge",
        "Configured max_records cap per group.",
        per_group(&|x| x.retirement.max_records as f64),
    );
    family(
        "lance_wal_retained_bytes",
        "gauge",
        "Unretired accepted payload bytes held by the group.",
        per_group(&|x| x.retirement.accepted_bytes as f64),
    );
    family(
        "lance_wal_oldest_retained_age_seconds",
        "gauge",
        "Local apply age of the group's oldest unretired record (lower bound if it predates the process).",
        per_group(&|x| x.retirement.oldest_unretired_age_ms.unwrap_or(0) as f64 / 1e3),
    );
    family(
        "lance_wal_producer_receipts",
        "gauge",
        "Producer receipts held by the group (released by source closure).",
        per_group(&|x| x.retirement.producer_receipts as f64),
    );
    family(
        "lance_wal_max_producers",
        "gauge",
        "Configured max_producers cap per group; new producers commit Capacity at the cap.",
        per_group(&|x| x.retirement.max_producers as f64),
    );
    family(
        "lance_wal_append_committed_capacity_total",
        "counter",
        "Appends committed as Capacity by the replicated state (record cap or producer table full).",
        per_group(&|x| x.append.committed_capacity.completed as f64),
    );
    family(
        "lance_wal_refused_at_record_cap_total",
        "counter",
        "Data appends refused before proposal because retained records reached max_records.",
        per_group(&|x| x.retirement.counters.refused_at_record_cap as f64),
    );
    family(
        "lance_wal_table_retained_records",
        "gauge",
        "Unretired accepted data records per source table.",
        per_table(&|s| Some(s.unretired_records as f64)),
    );
    family(
        "lance_wal_table_retained_bytes",
        "gauge",
        "Unretired accepted payload bytes per source table.",
        per_table(&|s| Some(s.unretired_bytes as f64)),
    );
    family(
        "lance_wal_table_oldest_retained_index",
        "gauge",
        "Oldest unretired accepted log index per source table.",
        per_table(&|s| s.oldest_unretired_index.map(|i| i as f64)),
    );
    family(
        "lance_wal_table_oldest_retained_age_seconds",
        "gauge",
        "Local apply age of the oldest unretired record per source table.",
        per_table(&|s| s.oldest_unretired_age_ms.map(|a| a as f64 / 1e3)),
    );
    family(
        "lance_wal_table_retire_lag_index",
        "gauge",
        "Committed index minus the table's last closure `through` (0 when nothing is retained).",
        per_table(&|s| Some(s.retire_lag_index as f64)),
    );
    family(
        "lance_wal_table_pinned",
        "gauge",
        "1 when the table holds a source pin awaiting closure.",
        per_table(&|s| Some(if s.pinned { 1.0 } else { 0.0 })),
    );
    family(
        "lance_wal_table_last_closure_index",
        "gauge",
        "Log index of the table's last applied source closure.",
        per_table(&|s| s.last_closure.as_ref().map(|c| c.index as f64)),
    );
    family(
        "lance_wal_table_retired_records_total",
        "counter",
        "Records retired by source closure since process start, per table.",
        per_table(&|s| Some(s.retired.retired_records as f64)),
    );
    family(
        "lance_wal_table_refused_at_record_cap_total",
        "counter",
        "Data appends of this table refused before proposal at max_records.",
        per_table(&|s| Some(s.retired.refused_at_record_cap as f64)),
    );
    family(
        "lance_wal_appends_total",
        "counter",
        "Append outcomes on this node by kind.",
        view.appends
            .iter()
            .map(|(k, v)| (format!("node=\"{node}\",outcome=\"{k}\""), *v as f64))
            .collect(),
    );
    out
}
/// Bound even slow header readers independently of the WAL's data/control pools.
pub(super) async fn serve(
    listener: TcpListener,
    state: Arc<State>,
    mut stop: watch::Receiver<bool>,
) -> Result<()> {
    let slots = Arc::new(tokio::sync::Semaphore::new(16));
    let mut tasks = tokio::task::JoinSet::new();
    loop {
        tokio::select! {
            _ = stop.changed() => break,
            _ = tasks.join_next(), if !tasks.is_empty() => {},
            incoming = listener.accept() => {
                let (tcp,_)=incoming?;
                let Ok(permit)=slots.clone().try_acquire_owned() else { drop(tcp); continue; };
                let state=state.clone();
                tasks.spawn(async move {
                    let _permit=permit;
                    let service=service_fn(move |request| respond(state.clone(),request));
                    let mut http=hyper::server::conn::http1::Builder::new();
                    http.keep_alive(false).max_buf_size(8192);
                    let _=tokio::time::timeout(Duration::from_secs(2),http.serve_connection(hyper_util::rt::TokioIo::new(tcp),service)).await;
                });
            }
        }
    }
    tasks.abort_all();
    while tasks.join_next().await.is_some() {}
    Ok(())
}
