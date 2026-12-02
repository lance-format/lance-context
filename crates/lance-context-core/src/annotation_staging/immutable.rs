//! First-create state for an immutable full-body table. Reuses the bounded
//! active/frozen generations, publication identity, and protected base registry.
use super::*;

/// A protected base for one batched historical existence query. The caller
/// queries only key columns and supplies each answer to ordered application.
/// Holding this handle consumes one existing reader permit and pins local GC.
pub struct ImmutableBase {
    base: Arc<views::Base>,
    covered: Option<(Arc<()>, u64)>,
    cached_keys: usize,
    _reader: OwnedSemaphorePermit,
}

impl ImmutableBase {
    pub fn dataset(&self) -> &Arc<Dataset> {
        &self.base.dataset
    }

    /// Positive committed membership reused while capturing this lookup.
    pub fn cached_keys(&self) -> usize {
        self.cached_keys
    }
}

/// One original input row and its existence in the exact captured base. These
/// are trusted query results, not client-supplied deduplication decisions.
pub struct ImmutableRegistration<'a> {
    pub key: &'a str,
    pub exists_in_base: bool,
}

/// The service must hold its ordered frame gate until it retains the indicated
/// Arrow frame. A materialized result directly names the full body dataset.
pub struct ImmutableBodyRead {
    source: body::CapturedBody,
    _reader: OwnedSemaphorePermit,
}

impl ImmutableBodyRead {
    pub fn source(&self) -> TurnBodySource<'_> {
        match &self.source {
            body::CapturedBody::Staged(source) => TurnBodySource::Unmaterialized(*source),
            body::CapturedBody::Base(base) => TurnBodySource::Materialized(base),
        }
    }
}

impl AnnotationStaging {
    /// Full-body first-create mode. No annotation columns or auxiliary dataset
    /// are created. The caller binds and validates the business-key schema.
    pub fn new_immutable_body(
        base: Arc<Dataset>,
        scope: Scope,
        materialized: u64,
        limits: Limits,
    ) -> Result<Self> {
        Self::new_inner(base, scope, materialized, limits, true)
    }

    pub async fn capture_immutable_base(&self) -> Result<ImmutableBase> {
        self.require_immutable()?;
        let reader = reserve(&self.readers, 1)?;
        Ok(ImmutableBase {
            base: self.state.read().await.base.clone(),
            covered: None,
            cached_keys: 0,
            _reader: reader,
        })
    }

    /// Capture without waiting for reader capacity. `None` means existing
    /// readers hold every permit; callers must retain their unapplied request.
    pub async fn try_capture_immutable_base(&self) -> Result<Option<ImmutableBase>> {
        self.try_capture_immutable_lookup(None).await
    }

    /// Mark keys present in active/frozen or the committed membership cache,
    /// while capturing the same protected base. The caller owns and budgets
    /// this bounded key map.
    /// False still requires a historical lookup; it does not mean absent.
    /// Results for exactly these keys may survive verified publications up to
    /// the captured applied cut. The caller must preserve each marked hit when
    /// supplying registrations; this does not certify any additional key.
    pub async fn try_capture_immutable_base_with_staged(
        &self,
        keys: &mut BTreeMap<String, bool>,
    ) -> Result<Option<ImmutableBase>> {
        self.try_capture_immutable_lookup(Some(keys)).await
    }

    async fn try_capture_immutable_lookup(
        &self,
        keys: Option<&mut BTreeMap<String, bool>>,
    ) -> Result<Option<ImmutableBase>> {
        self.require_immutable()?;
        let reader = match self.readers.clone().try_acquire_owned() {
            Ok(reader) => reader,
            Err(tokio::sync::TryAcquireError::NoPermits) => return Ok(None),
            Err(tokio::sync::TryAcquireError::Closed) => {
                return Err(invalid("annotation staging reader admission closed"));
            }
        };
        let state = self.state.read().await;
        let covered = keys
            .as_ref()
            .map(|_| (state.immutable_publications.clone(), state.applied));
        let base = state.base.clone();
        let lineage = state.immutable_publications.clone();
        let materialized = state.materialized;
        let mut cached_keys = 0;
        if let Some(keys) = keys {
            for (key, present) in keys.iter_mut() {
                *present = state.active.contains_key(key)
                    || state
                        .frozen
                        .as_ref()
                        .is_some_and(|f| f.values.contains_key(key));
            }
            drop(state);
            // Resident-only probes own no state lock. A concurrent install is
            // handled by the original captured-base/lineage validation at apply.
            for (key, present) in keys.iter_mut().filter(|(_, present)| !**present) {
                *present = self
                    .published_values
                    .contains_immutable(key, &lineage, materialized)
                    .await;
                cached_keys += usize::from(*present);
            }
        }
        Ok(Some(ImmutableBase {
            base,
            covered,
            cached_keys,
            _reader: reader,
        }))
    }

    /// Apply one already quorum-committed request. Active/frozen keys are
    /// rechecked under the mutation gate, so concurrent lanes and replay keep
    /// the first source row. A staged-covered lookup also includes every key
    /// published through its captured applied cut. It survives only verified
    /// publications on this instance's lineage up to that cut, including
    /// verified row-preserving rewrite/index installs that keep the same cut.
    /// Its original physical base stays pinned. `None` requires
    /// a fresh lookup for the SAME request, without advancing its WAL position.
    /// Backpressure also leaves the entire request unapplied.
    pub async fn register_immutable_committed(
        &self,
        after: u64,
        through: u64,
        rows: &[ImmutableRegistration<'_>],
        lookup: &ImmutableBase,
    ) -> Result<Option<ApplyOutcome>> {
        Ok(self
            .register_immutable_committed_with_count(after, through, rows, lookup)
            .await?
            .map(|(outcome, _)| outcome))
    }

    /// The same atomic registration with its actual first-create count.
    /// The count is zero for rejected/backpressured attempts; only Applied
    /// makes it meaningful for duplicate-batch observation. This is not a
    /// separate application or a second asynchronously sampled observation.
    pub async fn register_immutable_committed_with_count(
        &self,
        after: u64,
        through: u64,
        rows: &[ImmutableRegistration<'_>],
        lookup: &ImmutableBase,
    ) -> Result<Option<(ApplyOutcome, usize)>> {
        Ok(self
            .register_immutable_committed_with_rows(after, through, rows, lookup)
            .await?
            .map(|(outcome, inserted)| (outcome, inserted.len())))
    }

    /// Apply the next request using the exact key map from this captured
    /// lookup. When the request immediately follows the covered cut, its first
    /// creates extend the membership proof through this request. The remaining
    /// answers survive verified publication of that prefix on the same lineage.
    pub async fn register_immutable_window<'a>(
        &self,
        after: u64,
        through: u64,
        record_keys: impl IntoIterator<Item = &'a str>,
        window_keys: &mut BTreeMap<String, bool>,
        lookup: &mut ImmutableBase,
    ) -> Result<Option<(ApplyOutcome, Vec<u32>)>> {
        let rows = record_keys
            .into_iter()
            .map(|key| {
                let exists_in_base = window_keys
                    .get(key)
                    .copied()
                    .ok_or_else(|| invalid("unqueried immutable body key"))?;
                Ok(ImmutableRegistration {
                    key,
                    exists_in_base,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let outcome = self
            .register_immutable_committed_with_rows(after, through, &rows, lookup)
            .await?;
        let (Some((decision, inserted)), Some((_, covered))) = (&outcome, &mut lookup.covered)
        else {
            return Ok(outcome);
        };
        if *covered == after && !matches!(decision, ApplyOutcome::Backpressure) {
            for row in inserted {
                *window_keys
                    .get_mut(rows[*row as usize].key)
                    .expect("registration key already validated") = true;
            }
            *covered = through;
        }
        Ok(outcome)
    }

    /// The same atomic registration, also returning the ordinals of the
    /// source rows that became first creates (ascending). Empty unless
    /// Applied. A streaming owner records exactly these rows as its write
    /// batch; their bodies stay in the WAL until publication refetches them.
    pub async fn register_immutable_committed_with_rows(
        &self,
        after: u64,
        through: u64,
        rows: &[ImmutableRegistration<'_>],
        lookup: &ImmutableBase,
    ) -> Result<Option<(ApplyOutcome, Vec<u32>)>> {
        self.require_immutable()?;
        let _mutation = self.mutation.lock().await;
        let mut state = self.state.write().await;
        check_order(&state, after, through)?;
        let covered_publication = lookup.covered.as_ref().is_some_and(|(lineage, through)| {
            Arc::ptr_eq(lineage, &state.immutable_publications) && state.materialized <= *through
        });
        let changed_base = !Arc::ptr_eq(&state.base, &lookup.base);
        let repaired;
        let rows = if changed_base && !covered_publication {
            // Owner-published generations since the lookup's captured cut are
            // retained in memory: recheck only those keys (second dedup path)
            // instead of discarding a ~minutes-long history scan.
            let captured = lookup
                .covered
                .as_ref()
                .filter(|(lineage, _)| Arc::ptr_eq(lineage, &state.immutable_publications))
                .map(|(_, cut)| *cut);
            let recent = &state.recent_published;
            let contiguous = recent
                .iter()
                .zip(recent.iter().skip(1))
                .all(|(a, b)| a.through == b.base_cut);
            let covers = captured.is_some_and(|cut| {
                recent.front().is_some_and(|g| g.base_cut <= cut)
                    && recent.back().is_some_and(|g| g.through == state.materialized)
                    && contiguous
            });
            if !covers {
                state.immutable_lookup_invalidated =
                    state.immutable_lookup_invalidated.saturating_add(1);
                return Ok(None);
            }
            repaired = rows
                .iter()
                .map(|row| ImmutableRegistration {
                    key: row.key,
                    exists_in_base: row.exists_in_base
                        || recent.iter().any(|g| g.keys.contains(row.key)),
                })
                .collect::<Vec<_>>();
            state.immutable_lookup_repaired = state.immutable_lookup_repaired.saturating_add(1);
            &repaired[..]
        } else {
            rows
        };
        let pending = self.immutable_pending(&state, through, rows)?;
        if matches!(&pending, PendingBatch::Values(_)) {
            let lineage = state.immutable_publications.clone();
            let materialized = state.materialized;
            drop(state);
            let warming = self.published_values.begin_apply_warming();
            for row in rows.iter().filter(|row| row.exists_in_base) {
                let state = self.state.read().await;
                // Covered staged hits are only durable after their generation
                // was published. Never cache an active/frozen-only key.
                let staged = state.active.contains_key(row.key)
                    || state
                        .frozen
                        .as_ref()
                        .is_some_and(|f| f.values.contains_key(row.key));
                drop(state);
                if !staged {
                    self.published_values
                        .remember_immutable(row.key, &lineage, materialized)
                        .await;
                }
            }
            warming.complete();
            // The mutation gate still excludes publication/apply. Cancellation
            // during optional warming leaves this request wholly unapplied.
            state = self.state.write().await;
        }
        let outcome = match pending {
            PendingBatch::Values(values) => {
                let mut survivors = values
                    .values()
                    .filter_map(|stored| stored.pending_turn.as_ref().map(|p| p.row))
                    .collect::<Vec<_>>();
                survivors.sort_unstable();
                let inserted = values.len() as u64;
                let observed = &mut state.immutable_apply;
                observed.batches = observed.batches.saturating_add(1);
                observed.rows = observed.rows.saturating_add(rows.len() as u64);
                observed.inserted_rows = observed.inserted_rows.saturating_add(inserted);
                observed.duplicate_rows = observed
                    .duplicate_rows
                    .saturating_add(rows.len() as u64 - inserted);
                state.active.extend(values);
                state.applied = through;
                (ApplyOutcome::Applied, survivors)
            }
            PendingBatch::Rejected(rejection) => {
                state.applied = through;
                (ApplyOutcome::Rejected(rejection), Vec::new())
            }
            PendingBatch::Backpressure => (ApplyOutcome::Backpressure, Vec::new()),
        };
        if changed_base && !matches!(outcome.0, ApplyOutcome::Backpressure) {
            state.immutable_lookup_reused = state.immutable_lookup_reused.saturating_add(1);
        }
        Ok(Some(outcome))
    }

    fn immutable_pending(
        &self,
        state: &State,
        through: u64,
        rows: &[ImmutableRegistration<'_>],
    ) -> Result<PendingBatch> {
        if rows.is_empty() || rows.len() > 65_536 {
            return Ok(reject(0, RejectionReason::BatchTooLarge));
        }
        for (row, value) in rows.iter().enumerate() {
            if value.key.is_empty() || value.key.len() > self.limits.value_bytes {
                return Ok(reject(row, RejectionReason::InvalidTurn));
            }
        }
        let mut pending = Values::new();
        // A valid record is never rejected for the retained-key budget. When
        // it does not fit, Backpressure lets publication drain staging. Once
        // nothing is staged, retrying cannot help, so the record is admitted
        // whole over budget (bounded by the 65_536-row record limit).
        let oversize = staging_empty(state);
        for (row, value) in rows.iter().enumerate() {
            if value.exists_in_base
                || pending.contains_key(value.key)
                || state.active.contains_key(value.key)
                || state
                    .frozen
                    .as_ref()
                    .is_some_and(|f| f.values.contains_key(value.key))
            {
                continue;
            }
            let source = PendingTurn {
                rollout_id: String::new(),
                through,
                row: row as u32,
            };
            // Only key/origin bookkeeping is owned here; the service's frame
            // window holds the body arrays and their existing apply reservation.
            let annotation = TurnAnnotation::default();
            let bytes =
                registration::retained_charge(charge(value.key, &annotation)?, Some(&source))?;
            let Some((allocation, entry)) = self.acquire_or_oversize(bytes, true, oversize)? else {
                return Ok(PendingBatch::Backpressure);
            };
            pending.insert(
                value.key.to_owned(),
                Arc::new(Stored {
                    value: annotation,
                    pending_turn: Some(source),
                    _bytes: allocation,
                    _entry: entry.expect("new key acquires an entry"),
                }),
            );
        }
        Ok(PendingBatch::Values(pending))
    }

    pub async fn capture_immutable_body(&self, key: &str) -> Result<ImmutableBodyRead> {
        self.require_immutable()?;
        if key.is_empty() || key.len() > self.limits.value_bytes {
            return Err(invalid("invalid body key"));
        }
        let reader = reserve(&self.readers, 1)?;
        let state = self.state.read().await;
        let staged = state
            .active
            .get(key)
            .or_else(|| state.frozen.as_ref().and_then(|f| f.values.get(key)));
        // A staged entry whose WAL record is already covered by the installed
        // base (frozen but not yet retired) reads from Lance: its body is
        // durable there, and its WAL payload may be retired or unadmittable.
        let source = match staged.and_then(|value| value.pending_turn.as_ref()) {
            Some(pending) if pending.source().record_index > state.materialized => {
                body::CapturedBody::Staged(pending.source())
            }
            _ => body::CapturedBody::Base(state.base.clone()),
        };
        Ok(ImmutableBodyRead {
            source,
            _reader: reader,
        })
    }

    /// Switch the captured read to the installed base once it covers the WAL
    /// record. Keep the staged view if the installation has not reached it.
    /// The read keeps its existing reader permit in either case.
    pub async fn recapture_immutable_installed(
        &self,
        read: &mut ImmutableBodyRead,
        through: u64,
    ) -> Result<bool> {
        self.require_immutable()?;
        if !Arc::ptr_eq(&self.readers, read._reader.semaphore()) {
            return Err(invalid("body read belongs to another staging instance"));
        }
        let state = self.state.read().await;
        if state.materialized < through {
            return Ok(false);
        }
        read.source = body::CapturedBody::Base(state.base.clone());
        Ok(true)
    }

    fn require_immutable(&self) -> Result<()> {
        if !self.immutable_body {
            return Err(invalid("not an immutable body staging instance"));
        }
        Ok(())
    }
}
