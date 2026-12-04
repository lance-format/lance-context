//! Capacity-aware append gate shared by every lane of one producer.
//!
//! A WAL capacity refusal (`wal_capacity` = retained records at
//! `max_records`, `request_capacity` = retained payload / pending budget,
//! `wal_disk_capacity`) is group-wide: retrying it per lane only multiplies
//! refused appends. The first refusal closes the gate for every lane; lanes
//! wait at the gate before each attempt instead of hot-retrying. The wait
//! grows while refusals continue (up to [`MAX_WAIT`]) and resets on the first
//! accepted append. When the gate reopens, a single lane probes; the others
//! keep waiting until the probe is answered.
//!
//! While lanes wait, each keeps its one in-flight record, so the shared turn
//! buffer fills, spills to the PVC and only then backpressures the reader.
//! The staged intent is never dropped or re-sequenced.
use std::{
    sync::Mutex,
    time::{Duration, Instant},
};

const MIN_WAIT: Duration = Duration::from_millis(500);
pub(super) const MAX_WAIT: Duration = Duration::from_secs(30);

#[derive(Default)]
struct Inner {
    /// Gate closed until this instant; `None` = open.
    until: Option<Instant>,
    /// Current wait step (doubles per consecutive refusal).
    step: Duration,
    /// A lane holds the post-wait probe.
    probing: bool,
}

#[derive(Default)]
pub(super) struct Gate(Mutex<Inner>);

pub(super) enum Pass {
    Open,
    /// This lane is the probe; report its result.
    Probe,
}

impl Gate {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Wait until the gate admits this lane. Returns the time waited.
    pub(super) async fn admit(&self, lane: usize) -> (Pass, Duration) {
        let started = Instant::now();
        loop {
            let sleep = {
                let mut g = self.lock();
                match g.until {
                    None => return (Pass::Open, started.elapsed()),
                    Some(until) => {
                        let now = Instant::now();
                        if now >= until && !g.probing {
                            g.probing = true;
                            return (Pass::Probe, started.elapsed());
                        }
                        // Spread wakeups so lanes do not stampede at reopen.
                        let jitter = Duration::from_millis(17 * (lane as u64 % 16));
                        until.saturating_duration_since(now).max(Duration::from_millis(50))
                            + jitter
                    }
                }
            };
            tokio::time::sleep(sleep).await;
        }
    }

    /// The WAL refused an append for capacity: close (or extend) the gate.
    /// Returns the new wait.
    pub(super) fn refused(&self) -> Duration {
        let mut g = self.lock();
        g.step = if g.step.is_zero() {
            MIN_WAIT
        } else {
            (g.step * 2).min(MAX_WAIT)
        };
        let until = Instant::now() + g.step;
        g.until = Some(g.until.map_or(until, |u| u.max(until)));
        g.probing = false;
        g.step
    }

    /// An append was accepted (or failed for a non-capacity reason): reopen.
    pub(super) fn passed(&self) {
        let mut g = self.lock();
        if g.until.is_some() || g.probing {
            *g = Inner::default();
        }
    }

    /// Whether the gate is currently closed (metrics/logging).
    pub(super) fn closed(&self) -> bool {
        self.lock().until.is_some()
    }
}
