use super::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Mutex,
    time::Instant,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    pub interval_ms: u64,
    pub checkpoint_entries: u64,
    pub checkpoint_interval_ms: u64,
    /// Encoded bytes plus framing retained before each group's checkpoint for
    /// follower catch-up. Zero preserves immediate prefix compaction. This is
    /// part of the existing node disk budget, not additional disk capacity.
    pub checkpoint_trailing_bytes: u64,
    pub log_interval_ms: u64,
    pub scan_entries: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            interval_ms: 1000,
            checkpoint_entries: 8192,
            checkpoint_interval_ms: 60_000,
            checkpoint_trailing_bytes: 0,
            log_interval_ms: 30_000,
            scan_entries: 512,
        }
    }
}
impl Options {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            (10..=60_000).contains(&self.interval_ms)
                && self.checkpoint_entries > 0
                && self.checkpoint_trailing_bytes <= 2 << 30
                && (self.interval_ms..=3_600_000).contains(&self.checkpoint_interval_ms)
                && (self.interval_ms..=3_600_000).contains(&self.log_interval_ms)
                && (1..=4096).contains(&self.scan_entries),
            "invalid maintenance scheduling"
        );
        Ok(())
    }
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct Progress {
    pub checkpoints: u64,
    pub checkpoint_micros: u64,
    /// Completed local builds, including candidates whose installation fails.
    /// These exclude partial failed builds and received snapshot files.
    pub checkpoint_builds: u64,
    pub checkpoint_metadata_bytes: u64,
    pub checkpoint_payload_bytes: u64,
    pub collected_files: u64,
    pub collected_bytes: u64,
    pub log_passes: u64,
    pub log_micros: u64,
    pub attempts_failed: u64,
    pub last_error: Option<String>,
}
pub(super) type Shared = Arc<Mutex<Progress>>;
fn error(progress: &Shared, error: anyhow::Error) {
    let mut progress = progress.lock().unwrap();
    progress.attempts_failed = progress.attempts_failed.saturating_add(1);
    progress.last_error = Some(error.to_string().chars().take(2048).collect());
}
fn micros(start: Instant) -> u64 {
    start.elapsed().as_micros().min(u64::MAX as u128) as u64
}

/// One scheduler per physical node, with at most one blocking job outstanding.
/// Cancellation stops between file operations; every submitted job is joined.
pub(crate) async fn run(
    handle: runtime::Handle,
    groups: Vec<u64>,
    options: Options,
    progress: Shared,
    mut stop: tokio::sync::watch::Receiver<bool>,
) -> Result<()> {
    let mut checkpoints: BTreeMap<_, _> = groups.iter().map(|&g| (g, Instant::now())).collect();
    let mut tick = tokio::time::interval(Duration::from_millis(options.interval_ms));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut background = Background {
        handle: &handle,
        groups: &groups,
        options: &options,
        progress: &progress,
        stop: &mut stop,
        tick,
        last_log: Instant::now(),
        last_log_attempt: Instant::now(),
        suggested: BTreeSet::new(),
        rewrite_blocked: false,
    };
    loop {
        tokio::select! { _ = background.stop.changed() => return Ok(()), _ = background.tick.tick() => {} }
        if *background.stop.borrow() {
            return Ok(());
        }
        if !background.collect_images().await? {
            return Ok(());
        }
        let mut reclaimed_for_checkpoint = false;
        for &group in &groups {
            // A previous checkpoint can make native segments reclaimable.
            // Do not defer an already due pass behind every remaining group's
            // image capture/build/install; those files still occupy producer
            // admission. Under data pressure, first capture the groups whose
            // applied prefixes that pass would otherwise have to copy. The
            // node-wide pass still runs after this sweep, and independently
            // while waiting for image admission.
            if background.last_log.elapsed() >= Duration::from_millis(options.log_interval_ms)
                && !handle.data_checkpoint_pressure()
            {
                background.maintain().await;
                if *background.stop.borrow() {
                    return Ok(());
                }
            }
            let observed = handle.observation(group)?;
            ensure!(
                !observed.stopped && observed.failure.is_none(),
                "replica worker failed during maintenance"
            );
            let new = observed
                .status
                .applied
                .saturating_sub(observed.checkpoint_index);
            // Native entry-count hints include the intentionally retained log
            // tail. Another checkpoint keeps that tail, so the hint can remain
            // set after every successful install and repeatedly rebuild images
            // for just a few new records. Use the configured cadence when a
            // byte-retained tail is enabled; ordinary prefix compaction can
            // still act on native hints immediately.
            let suggested =
                options.checkpoint_trailing_bytes == 0 && background.suggested.contains(&group);
            // Producer admission can exhaust its smaller data window while a
            // native rewrite still fits its independent scratch allowance.
            // Successful rewrites cannot discard an uncheckpointed prefix;
            // waiting for a rewrite failure would leave new writes blocked
            // until the ordinary checkpoint age. Leave room for a maximum-size
            // proposal and the native two-file pressure threshold: neither
            // waits for accounted bytes to reach the ceiling. Recheck retained
            // bytes after preceding maintenance.
            // Pending reservations alone cannot be reclaimed by checkpointing
            // and must not trigger image churn.
            let data_pressure = handle.data_checkpoint_pressure();
            // A refused native rewrite may still include an applied prefix
            // that a fresh image can replace. Do not retain that prefix until
            // the ordinary age/entry threshold while reclamation lacks room.
            // This uses the same bounded builder and disk admission; it never
            // enlarges headroom or rebuilds an already checkpointed cut.
            if new == 0
                || (!suggested
                    && !background.rewrite_blocked
                    && !data_pressure
                    && new < options.checkpoint_entries
                    && checkpoints[&group].elapsed()
                        < Duration::from_millis(options.checkpoint_interval_ms))
            {
                continue;
            }
            let start = Instant::now();
            let Some(mut built) = background.build_checkpoint(group).await else {
                return Ok(());
            };
            if let Some(refusal) = built
                .as_ref()
                .err()
                .and_then(|error| error.downcast_ref::<crate::admission::DiskBudgetExhausted>())
            {
                // A failed build released its image permit and wrote no files.
                // Reclaim closed segments before retrying an image that cannot
                // fit even without outstanding reservations. Keep this to one
                // pass per sweep so pinned or uncheckpointed bytes still
                // produce normal backpressure.
                if !reclaimed_for_checkpoint
                    && refusal.requested_bytes <= refusal.limit_bytes
                    && refusal
                        .accounted_bytes
                        .saturating_add(refusal.requested_bytes)
                        > refusal.limit_bytes
                {
                    reclaimed_for_checkpoint = true;
                    background.maintain_log().await;
                    if *background.stop.borrow() {
                        return Ok(());
                    }
                    if handle.disk_budget().is_some_and(|disk| {
                        disk.accounted_disk_bytes
                            .saturating_add(disk.reserved_proposal_bytes)
                            .saturating_add(disk.reserved_file_bytes)
                            .saturating_add(refusal.requested_bytes)
                            <= disk.file_limit
                    }) {
                        let Some(retried) = background.build_checkpoint(group).await else {
                            return Ok(());
                        };
                        built = retried;
                    }
                }
            }
            let result: Result<bool> = async {
                let Some(built) = built? else {
                    return Ok(false);
                };
                {
                    let image = built.image();
                    let mut p = progress.lock().unwrap();
                    p.checkpoint_builds = p.checkpoint_builds.saturating_add(1);
                    p.checkpoint_metadata_bytes = p.checkpoint_metadata_bytes.saturating_add(
                        image.bytes(crate::replication::checkpoint::Part::Metadata),
                    );
                    p.checkpoint_payload_bytes = p
                        .checkpoint_payload_bytes
                        .saturating_add(image.bytes(crate::replication::checkpoint::Part::Payload));
                }
                handle
                    .install_checkpoint_retaining(built, options.checkpoint_trailing_bytes)?
                    .await?;
                Ok(true)
            }
            .await;
            match result {
                Ok(built) => {
                    // A received snapshot may already have covered this cut.
                    // A failed attempt leaves this cut overdue. Retry on the
                    // next scheduler tick instead of extending log retention.
                    checkpoints.insert(group, Instant::now());
                    background.suggested.remove(&group);
                    if built {
                        {
                            let mut p = progress.lock().unwrap();
                            p.checkpoints = p.checkpoints.saturating_add(1);
                            p.checkpoint_micros = p.checkpoint_micros.saturating_add(micros(start));
                        }
                        // Installation retires the previous image. Reclaim it
                        // before another group builds files or a log rewrite
                        // reserves headroom, rather than holding obsolete bytes
                        // against producer admission until the next tick.
                        // Existing reader/transfer and installed-image guards
                        // still decide which files can actually be removed.
                        if !background.collect_images().await? {
                            return Ok(());
                        }
                    }
                }
                Err(e) => error(&progress, e),
            }
            if *background.stop.borrow() {
                return Ok(());
            }
        }
        background.maintain().await;
    }
}

// Image admission can wait for a slow receiver. While queued, continue the
// independent engine purge and disk accounting on the same blocking-job lane.
// Once admitted, the image operation runs to completion before another local
// blocking job starts. Keep the admission future pinned across scheduler ticks
// so periodic work cannot cancel and lose our place in the fair semaphore queue.
struct Background<'a> {
    handle: &'a runtime::Handle,
    groups: &'a [u64],
    options: &'a Options,
    progress: &'a Shared,
    stop: &'a mut tokio::sync::watch::Receiver<bool>,
    tick: tokio::time::Interval,
    last_log: Instant,
    last_log_attempt: Instant,
    suggested: BTreeSet<u64>,
    rewrite_blocked: bool,
}
impl Background<'_> {
    async fn collect_images(&mut self) -> Result<bool> {
        let handle = self.handle;
        let Some(prepared) = self.admit(handle.prepare_image_collection_wait()).await else {
            return Ok(false);
        };
        match prepared {
            Ok(pending) => match pending.await {
                // Preserve the cursor across bounded batches so later orphan
                // files cannot be starved by repeatedly starting a fresh scan.
                Ok(mut collection) => loop {
                    let count = self.options.scan_entries;
                    let (returned, result) = tokio::task::spawn_blocking(move || {
                        let result = collection.run_batch(count);
                        (collection, result)
                    })
                    .await?;
                    collection = returned;
                    match result {
                        Ok(batch) => {
                            let mut p = self.progress.lock().unwrap();
                            p.collected_files =
                                p.collected_files.saturating_add(batch.removed_files);
                            p.collected_bytes =
                                p.collected_bytes.saturating_add(batch.removed_bytes);
                            if batch.finished || *self.stop.borrow() {
                                break;
                            }
                        }
                        Err(e) => {
                            error(self.progress, e);
                            break;
                        }
                    }
                    tokio::task::yield_now().await;
                },
                Err(e) => error(self.progress, e),
            },
            Err(e) => error(self.progress, e),
        }
        Ok(!*self.stop.borrow())
    }

    async fn admit<T>(
        &mut self,
        admission: impl std::future::Future<Output = Result<T>>,
    ) -> Option<Result<T>> {
        tokio::pin!(admission);
        loop {
            if *self.stop.borrow() {
                return None;
            }
            tokio::select! {
                // A slow preceding image can leave this tick overdue. Admit
                // ready image work before starting a potentially long native
                // rewrite; maintenance remains eligible while admission waits.
                biased;
                _ = self.stop.changed() => return None,
                result = &mut admission => return Some(result),
                _ = self.tick.tick() => self.maintain().await,
            }
        }
    }

    async fn build_checkpoint(
        &mut self,
        group: u64,
    ) -> Option<Result<Option<crate::replication::PreparedCheckpoint>>> {
        let handle = self.handle;
        let prepared = self
            .admit(handle.prepare_checkpoint_wait(group, uuid::Uuid::new_v4()))
            .await?;
        Some(
            async {
                let Some(capture) = prepared?.await? else {
                    return Ok(None);
                };
                Ok(Some(
                    tokio::task::spawn_blocking(move || capture.run()).await??,
                ))
            }
            .await,
        )
    }

    async fn maintain(&mut self) {
        if *self.stop.borrow() {
            return;
        }
        let scheduled =
            self.last_log.elapsed() >= Duration::from_millis(self.options.log_interval_ms);
        // Installing an image makes the old prefix eligible for physical
        // removal, but the segment still counts towards producer admission.
        // On retained-byte exhaustion, give the existing purge one attempt
        // per scheduler interval. Ignore in-flight reservations here.
        let exhausted = !scheduled
            && self.last_log_attempt.elapsed() >= Duration::from_millis(self.options.interval_ms)
            && self
                .handle
                .disk_budget()
                .is_some_and(|disk| disk.accounted_disk_bytes >= disk.data_limit);
        if scheduled || exhausted {
            self.maintain_log().await;
        }
        if *self.stop.borrow() {
            return;
        }
        let result: Result<()> = async {
            let task = self.handle.prepare_disk_measurement()?.await?;
            tokio::task::spawn_blocking(move || task.run()).await??;
            Ok(())
        }
        .await;
        if let Err(e) = result {
            error(self.progress, e);
        }
    }

    async fn maintain_log(&mut self) {
        let start = Instant::now();
        self.last_log_attempt = start;
        let result: Result<Vec<u64>> = async {
            let task = self.handle.prepare_log_maintenance()?.await?;
            tokio::task::spawn_blocking(move || task.run()).await?
        }
        .await;
        match result {
            Ok(next) => {
                self.rewrite_blocked = false;
                self.last_log = Instant::now();
                self.suggested
                    .extend(next.into_iter().filter(|group| self.groups.contains(group)));
                let mut p = self.progress.lock().unwrap();
                p.log_passes = p.log_passes.saturating_add(1);
                p.log_micros = p.log_micros.saturating_add(micros(start));
            }
            Err(e) => {
                if e.is::<crate::admission::DiskBudgetExhausted>() {
                    self.rewrite_blocked = true;
                }
                error(self.progress, e);
            }
        }
    }
}
