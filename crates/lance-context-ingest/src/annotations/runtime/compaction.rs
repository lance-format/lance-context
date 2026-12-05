//! Bounded physical maintenance through the existing empty-source WAL plan.
use super::*;

impl Publisher {
    async fn prefer_annotation_index(&mut self, version: u64) -> Result<bool> {
        Ok(!materializer::Publisher::compaction_first(version)
            && self.catalog.has_annotation_index_work(version).await?)
    }

    pub(super) async fn compact_next(&mut self, view: &p::Table) -> Result<bool> {
        let phases = self.service.shared.phases.clone();
        if !phases
            .measure(
                Phase::AnnotationMaintenanceSelect,
                self.select_compaction(view),
            )
            .await?
        {
            return Ok(false);
        }
        let prepared = phases
            .measure(
                Phase::AnnotationMaintenancePrepare,
                self.prepare_compaction(),
            )
            .await;
        if let Err(error) = prepared {
            if !preparation_backpressure(error.as_ref()) {
                return Err(error);
            }
            // The failed preparation has released its native stream and
            // workspace. Keep this durable plan and the other owners alive;
            // the next turn re-reads authority and any recorded preparation.
            // Never retry selection/commit here or drop a completed sibling.
            // Runtime shutdown cancels this wait through the existing driver.
            eprintln!("maintenance preparation backpressure; retaining owner and plan");
            tokio::time::sleep(Duration::from_millis(100)).await;
            return Ok(true);
        }
        phases
            .measure(
                Phase::AnnotationMaintenancePublish,
                self.finish_compaction(),
            )
            .await
    }

    async fn select_compaction(&mut self, view: &p::Table) -> Result<bool> {
        if let Some(job) = &self.compaction_preparation {
            ensure!(
                view.progress.pending.is_none() && self.index_preparation.is_none(),
                "background compaction overlaps another maintenance plan"
            );
            if !job.is_finished() {
                return Ok(false);
            }
            let current = materializer::compaction::read_compaction_base(
                &self.catalog,
                view.progress.minimum_read_version,
            )
            .await?;
            let version = current.version_id();
            let finished = self
                .compaction_preparation
                .take()
                .unwrap()
                .finish(current)
                .await;
            let finished = match finished {
                Ok(finished) => finished,
                Err(error) => {
                    // Background compaction is optional maintenance. Its
                    // outputs are unselected (collectable) files; a failed
                    // rewrite must never stop the owner's publisher, or the
                    // predecessor's tail never retires and takeover blocks.
                    // The error chain can carry storage URIs; log only a
                    // fixed message and a redacted classification.
                    eprintln!(
                        "background compaction failed; continuing publication (kind={})",
                        materializer::compaction::failure_kind(&error)
                    );
                    self.compaction_retry_serial = true;
                    return Ok(false);
                }
            };
            let Some(ready) = finished else {
                // A field update changed a source fragment. Do not publish the
                // stale rewrite. The next eligible rewrite uses the existing
                // serial path so continuous updates cannot starve compaction.
                self.compaction_retry_serial = true;
                return Ok(false);
            };
            self.catalog
                .record_plan(p::Plan {
                    transaction: Uuid::new_v4(),
                    read_version: version,
                    sources: BTreeMap::new(),
                    next_group: self.service.group()?,
                })
                .await?;
            let selected = self.catalog.state().await?;
            let pending = selected
                .progress
                .pending
                .as_ref()
                .context("background compaction plan missing")?;
            let descriptors = ready.descriptors(&self.catalog, pending).await?;
            self.catalog
                .record_preparation(p::PrepareRequest {
                    authority: self.catalog.authority().clone(),
                    transaction: pending.plan.transaction,
                    plan_index: pending.index,
                    descriptors,
                })
                .await?;
            return Ok(true);
        }
        if let Some(job) = &self.index_preparation {
            ensure!(
                view.progress.pending.is_none(),
                "index job overlaps a retained plan"
            );
            if !job.is_finished() {
                // Native index I/O owns no catalog plan. Continue draining data,
                // but defer other index work and compaction until it finishes.
                return Ok(false);
            }
            // Preparation has not claimed a publication plan. Give a full
            // source window the same single deferral as new maintenance below,
            // retaining this job for rebasing after the data publication. Keep
            // the debt until maintenance finishes so sustained writes cannot
            // keep delaying this completed index.
            if self.service.source_observation().records != 0
                && self.service.apply_backpressure().is_some()
                && !self.maintenance_deferred_for_pressure
            {
                self.maintenance_deferred_for_pressure = true;
                return Ok(false);
            }
            let current = materializer::compaction::read_compaction_base(
                &self.catalog,
                view.progress.minimum_read_version,
            )
            .await?;
            let finished = self
                .index_preparation
                .take()
                .unwrap()
                .finish(&current)
                .await;
            let finished = match finished {
                Err(error) if preparation_backpressure(error.as_ref()) => {
                    // This native job has no publication plan or selected
                    // descriptors. Its failed workspace has unwound; keep
                    // data publication and sibling owners running. Uncovered
                    // fragments remain eligible for a later index attempt.
                    self.maintenance_deferred_for_pressure = false;
                    eprintln!("background index preparation backpressure; continuing publication");
                    return Ok(false);
                }
                result => result?,
            };
            let Some(descriptors) = finished else {
                // Every status fragment changed while the job was preparing.
                // Its unselected files may be collected; leave the latest
                // uncovered fragments eligible for the next maintenance turn.
                self.maintenance_deferred_for_pressure = false;
                return Ok(false);
            };
            let plan = p::Plan {
                transaction: Uuid::new_v4(),
                read_version: current.version_id(),
                sources: BTreeMap::new(),
                next_group: self.service.group()?,
            };
            self.catalog.record_plan(plan).await?;
            let selected = self.catalog.state().await?;
            let pending = selected
                .progress
                .pending
                .as_ref()
                .context("index plan missing")?;
            self.catalog
                .record_preparation(p::PrepareRequest {
                    authority: self.catalog.authority().clone(),
                    transaction: pending.plan.transaction,
                    plan_index: pending.index,
                    descriptors,
                })
                .await?;
            return Ok(true);
        }
        if let Some(pending) = &view.progress.pending {
            if !pending.plan.is_maintenance() {
                return Ok(false);
            }
        } else {
            let source = self.service.source_observation();
            // The first annotation publication installs the durable cut/result
            // checkpoint. Spend at most the existing batch-wait window starting
            // further rewrites between publications. This reduces the fragment
            // fanout of subsequent narrow updates without an unbounded burst.
            // A retained plan always resolves above; idle maintenance may drain.
            // After one maintenance turn, a ready or pressured source batch
            // takes the next turn. The first maintenance after a data publication
            // remains eligible, subject to one pressure deferral below.
            if (self.options.compaction.is_none()
                && self.options.turn_id_index.is_none()
                && self.options.status_index.is_none())
                || view
                    .progress
                    .checkpoint
                    .get(&self.service.group()?)
                    .copied()
                    .unwrap_or(0)
                    == 0
                || (source.records != 0
                    && !view
                        .progress
                        .advanced
                        .as_ref()
                        .is_some_and(|a| !a.sources.is_empty())
                    && (source.bytes >= self.options.min_source_bytes as u64
                        || source.records >= self.options.max_records
                        || self.service.apply_backpressure().is_some()
                        || self.compaction_started.is_none_or(|started| {
                            started.elapsed()
                                >= self.options.max_batch_wait.min(Duration::from_secs(1))
                        })))
            {
                return Ok(false);
            }
            // Both datasets and their index coverage are fixed by this selected
            // narrow version. Recheck after publication, not on every idle poll.
            // A retained plan above always resolves, regardless of this hint.
            if self.compaction_checked_version == Some(view.progress.minimum_read_version) {
                return Ok(false);
            }
            let body_preferred = !self
                .prefer_annotation_index(view.progress.minimum_read_version)
                .await?
                && self
                    .body_compaction_candidate(view.progress.minimum_read_version)
                    .await?
                    .is_some();
            // A small status-only build should not force another publication
            // ahead of a ready data batch. Bound the unindexed tail, preserve
            // ID indexing and both tables' compaction, and catch up when idle.
            // This is a scheduling deferral, not a cached no-work decision.
            // Retained plans bypass it and resolve their original preparation.
            if self.options.status_index.is_some()
                && !body_preferred
                && source.records != 0
                && (source.bytes >= self.options.min_source_bytes as u64
                    || source.records >= self.options.max_records
                    || self.service.apply_backpressure().is_some())
                && !self
                    .catalog
                    .has_ready_annotation_maintenance_work(view.progress.minimum_read_version)
                    .await?
            {
                return Ok(false);
            }
            let plan = if body_preferred {
                Some(p::Plan {
                    transaction: Uuid::new_v4(),
                    read_version: view.progress.minimum_read_version,
                    sources: BTreeMap::new(),
                    next_group: self.service.group()?,
                })
            } else {
                self.catalog.maintenance_plan(view).await?
            };
            let Some(plan) = plan else {
                // Remember only a completed no-candidate check, never a budget
                // skip, a failed read, or a plan that still needs to finish.
                self.compaction_checked_version = Some(view.progress.minimum_read_version);
                self.maintenance_deferred_for_pressure = false;
                return Ok(false);
            };
            // Release a full source/staging window before starting new work.
            // Keep this debt across data publications: sustained pressure may
            // defer only one eligible maintenance turn. Retained plans bypass
            // this choice and must finish through their original protocol.
            if source.records != 0
                && self.service.apply_backpressure().is_some()
                && !self.maintenance_deferred_for_pressure
            {
                self.maintenance_deferred_for_pressure = true;
                return Ok(false);
            }
            // One slow rewrite can exceed the window. Its durable plan must
            // finish, but after that pending annotations get the next turn.
            self.compaction_started
                .get_or_insert_with(tokio::time::Instant::now);
            if !body_preferred {
                if let Some(job) =
                    materializer::annotation_index::start(&self.catalog, plan.read_version).await?
                {
                    self.index_preparation = Some(job);
                    return Ok(false);
                }
                if !self.compaction_retry_serial {
                    if let Some(job) =
                        materializer::annotation_compaction::start(&self.catalog, plan.read_version)
                            .await?
                    {
                        self.compaction_preparation = Some(job);
                        return Ok(false);
                    }
                }
            }
            self.catalog.retire_history(view).await?;
            self.catalog.record_plan(plan).await?;
        }
        Ok(true)
    }

    async fn prepare_compaction(&mut self) -> Result<()> {
        // A maintenance plan already exists, so the ordinary publisher only
        // prepares that exact plan. It cannot select an ingestion append here.
        let current = self.catalog.state().await?;
        let pending = current
            .progress
            .pending
            .as_ref()
            .context("maintenance plan missing")?;
        if current.progress.prepared.is_none()
            && (self
                .prefer_annotation_index(pending.plan.read_version)
                .await?
                || !self.prepare_body_compaction(pending).await?)
        {
            self.catalog
                .prepare_next()
                .await?
                .context("annotation compaction preparation missing")?;
        }
        Ok(())
    }

    async fn finish_compaction(&mut self) -> Result<bool> {
        let ready = self.catalog.state().await?;
        let selected = self.resolve_prepared(&ready).await?;
        let transaction = selected
            .read_transaction()
            .await?
            .context("selected compaction has no transaction")?;
        {
            let _ordered = self.service.shared.ordered.lock().await;
            if matches!(
                transaction.operation,
                lance_table::transaction::Operation::Rewrite { .. }
            ) {
                self.service
                    .shared
                    .staging
                    .install_compacted(&transaction, selected)
                    .await?;
                self.compaction_retry_serial = false;
            } else if matches!(
                transaction.operation,
                lance_table::transaction::Operation::CreateIndex { .. }
            ) {
                self.service
                    .shared
                    .staging
                    .install_indexed(&transaction, selected)
                    .await?;
            } else {
                self.service
                    .shared
                    .staging
                    .install_body_compacted(&transaction, selected)
                    .await?;
            }
        }
        // An empty-source maintenance completion changes neither the source
        // checkpoint nor the in-memory result snapshot or active source window.
        self.catalog.finish_pending().await?;
        if self.options.compaction_recovery_only {
            // The retained transaction is durable; subsequent data/index plans
            // must never start another small-file rewrite.
            self.options.compaction = None;
            self.catalog.disable_compaction();
        }
        self.maintenance_deferred_for_pressure = false;
        Ok(true)
    }
}

fn preparation_backpressure(mut cause: &(dyn std::error::Error + 'static)) -> bool {
    loop {
        if let Some(error) = cause.downcast_ref::<lance::Error>() {
            if error.is_backpressure() {
                return true;
            }
            // Transparent External skips its wrapped value in source().
            if let Some(source) = error.external_source() {
                cause = source.as_ref();
                continue;
            }
        }
        let Some(source) = cause.source() else {
            return false;
        };
        cause = source;
    }
}
