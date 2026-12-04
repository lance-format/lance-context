//! Catalog-authorized closure of an exact source pin. Closure persists a
//! monotonic fence before releasing the pin and retiring its exact payload range.
use super::*;

const DOMAIN: &str = "lance-context/catalog-source-closure/v1";
pub(in crate::replication) const MAX_CLOSED_BYTES: usize = 2048;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Closure {
    pub table: Uuid,
    pub transaction: Uuid,
    pub plan_index: u64,
    pub group: u64,
    pub after: u64,
    pub through: u64,
    pub selection_digest: [u8; 32],
    pub incarnation: Uuid,
    pub manifest_identity: Uuid,
    pub version: u64,
    pub manifest_index: u64,
    pub published_index: u64,
}

impl Closure {
    pub(in crate::replication) fn matches_publication(
        &self,
        selection: &Selection,
        published: &publication::Published,
    ) -> Result<bool> {
        Ok(self.table == selection.table
            && self.transaction == selection.transaction
            && self.plan_index == selection.plan_index
            && self.group == selection.group
            && self.after == selection.range.after
            && self.through == selection.range.through
            && self.selection_digest == selection_digest(selection)?
            && self.incarnation == published.incarnation
            && self.manifest_identity == published.manifest.identity
            && self.version == published.manifest.version
            && self.manifest_index == published.manifest.index
            && self.published_index == published.index)
    }
}

fn selection_digest(selection: &Selection) -> Result<[u8; 32]> {
    Ok(Sha256::digest(
        codec(MAX_BYTES).serialize(&("lance-context/source-selection/v1", selection))?,
    )
    .into())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClosurePermit {
    policy: [u8; 32],
    cut: query::Cut,
    closure: Closure,
    signature: ([u8; 32], [u8; 32]),
}
impl ClosurePermit {
    pub fn closure(&self) -> &Closure {
        &self.closure
    }
    pub fn catalog_cut(&self) -> &query::Cut {
        &self.cut
    }
    fn signed_bytes(&self) -> Result<Vec<u8>> {
        Ok(codec(MAX_CLOSED_BYTES).serialize(&(DOMAIN, self.policy, &self.cut, &self.closure))?)
    }
    pub(in crate::replication) fn issue(
        signer: &CatalogSigner,
        cut: query::Cut,
        layout: &Layout,
        limits: &Limits,
        table: &publication::Table,
        group: u64,
    ) -> Result<Self> {
        ensure!(
            limits.catalog_key == Some(signer.public_key()),
            "catalog signing policy mismatch"
        );
        let published = table
            .progress
            .published
            .as_ref()
            .context("publication unresolved")?;
        published.validate(table, cut.applied)?;
        let pending = table
            .progress
            .pending
            .as_ref()
            .context("source selection missing")?;
        let range = pending
            .plan
            .sources
            .get(&group)
            .context("source not selected")?;
        let selection = Selection {
            table: table.authority.table,
            transaction: pending.plan.transaction,
            plan_index: pending.index,
            read_version: pending.plan.read_version,
            group,
            ingest: table.ingest.clone(),
            range: range.clone(),
        };
        let mut permit = Self {
            policy: Sha256::digest(limits.identity()?).into(),
            cut,
            closure: Closure {
                table: selection.table,
                transaction: selection.transaction,
                plan_index: selection.plan_index,
                group,
                after: range.after,
                through: range.through,
                selection_digest: selection_digest(&selection)?,
                incarnation: published.incarnation,
                manifest_identity: published.manifest.identity,
                version: published.manifest.version,
                manifest_index: published.manifest.index,
                published_index: published.index,
            },
            signature: ([0; 32], [0; 32]),
        };
        let signature = signer.0.sign(&permit.signed_bytes()?);
        permit.signature = (
            signature.as_ref()[..32].try_into()?,
            signature.as_ref()[32..].try_into()?,
        );
        permit.verify(layout, limits, group)?;
        Ok(permit)
    }
    pub(super) fn verify(&self, layout: &Layout, limits: &Limits, group: u64) -> Result<()> {
        let key = limits
            .catalog_key
            .context("closure needs catalog verification key")?;
        ensure!(
            self.policy == <[u8; 32]>::from(Sha256::digest(limits.identity()?)),
            "foreign closure policy"
        );
        let mut signature = [0; 64];
        signature[..32].copy_from_slice(&self.signature.0);
        signature[32..].copy_from_slice(&self.signature.1);
        UnparsedPublicKey::new(&ED25519, key)
            .verify(&self.signed_bytes()?, &signature)
            .map_err(|_| anyhow::anyhow!("invalid catalog closure attestation"))?;
        let c = &self.closure;
        ensure!(
            self.cut.cluster == layout.cluster
                && self.cut.layout == layout.fingerprint()?
                && self.cut.group == publication::control_group(layout)
                && self.cut.term > 0
                && self.cut.quorum_index > 0
                && self.cut.quorum_index <= self.cut.applied
                && self.cut.applied < u64::MAX
                && c.plan_index > 0
                && c.plan_index < c.manifest_index
                && c.manifest_index < c.published_index
                && c.published_index <= self.cut.applied
                && !c.table.is_nil()
                && !c.transaction.is_nil()
                && !c.incarnation.is_nil()
                && !c.manifest_identity.is_nil()
                && c.selection_digest != [0; 32]
                && c.group == group
                && layout.groups.contains_key(&group)
                && c.after < c.through
                && c.through < u64::MAX
                && c.version > 1
                && c.version < (1u64 << 63)
                && (group != self.cut.group || c.through < c.plan_index),
            "invalid source closure scope or cut"
        );
        Ok(())
    }
    pub(in crate::replication) fn batch(self, layout: &Layout, limits: &Limits) -> Result<Batch> {
        self.verify(layout, limits, self.closure.group)?;
        let c = &self.closure;
        let mut batch = Batch::new(
            c.table,
            0,
            c.transaction,
            c.plan_index,
            Bytes::from(codec(MAX_BYTES).serialize(&Command::Close(self))?),
        );
        batch.meta.kind = RecordKind::Source;
        Ok(batch)
    }
    /// Same catalog-signed permit, submitted as a forced closure. See [`recover`].
    pub(in crate::replication) fn recover_batch(
        self,
        layout: &Layout,
        limits: &Limits,
    ) -> Result<Batch> {
        self.verify(layout, limits, self.closure.group)?;
        let c = &self.closure;
        let mut batch = Batch::new(
            c.table,
            0,
            c.transaction,
            c.plan_index,
            Bytes::from(codec(MAX_BYTES).serialize(&Command::Recover(self))?),
        );
        batch.meta.kind = RecordKind::Source;
        Ok(batch)
    }
}

/// Bounded by registered tables, not active pin slots. The signed statement is
/// compact and never retains the selected source metadata or payload buffers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Closed {
    pub index: u64,
    pub pin_index: u64,
    pub permit: ClosurePermit,
}

pub(super) fn apply(
    state: &mut State,
    permit: ClosurePermit,
    index: u64,
    limits: &Limits,
) -> Result<Reply> {
    let c = &permit.closure;
    if let Some(old) = state.closed.get(&c.table) {
        if old.permit.closure == *c {
            return Ok(Reply::Closed { index: old.index });
        }
        if c.plan_index <= old.permit.closure.plan_index {
            return Ok(Reply::Rejected(Rejection::Closed));
        }
        if c.after != old.permit.closure.through
            || c.version <= old.permit.closure.version
            || c.incarnation != old.permit.closure.incarnation
        {
            return Ok(Reply::Rejected(Rejection::Prefix));
        }
    } else if c.after != 0 {
        return Ok(Reply::Rejected(Rejection::Prefix));
    }
    let Some(pin) = state.pins.get(&c.table) else {
        return Ok(Reply::Rejected(Rejection::Pending));
    };
    let selection = pin.permit.selection();
    if c.selection_digest != selection_digest(selection)?
        || c.table != selection.table
        || c.transaction != selection.transaction
        || c.plan_index != selection.plan_index
        || c.group != selection.group
        || c.after != selection.range.after
        || c.through != selection.range.through
        || c.version != selection.read_version + 1
    {
        return Ok(Reply::Rejected(Rejection::Prefix));
    }
    if !state.closed.contains_key(&c.table) && state.closed.len() as u64 >= limits.max_tables {
        return Ok(Reply::Rejected(Rejection::Capacity));
    }
    for (i, meta) in &selection.range.records {
        ensure!(
            state.accepted.get(i) == Some(meta),
            "pinned source payload metadata missing"
        );
    }
    let table = c.table;
    let c_group = c.group;
    let pin_index = pin.index;
    state.closed.insert(
        table,
        Arc::new(Closed {
            index,
            pin_index,
            permit,
        }),
    );
    let pin = state.pins.remove(&table).expect("verified source pin");
    let retire: Vec<_> = pin.permit.selection().range.records.clone();
    retire_records(state, c_group, table, retire);
    // Latest producer receipts survive even if their payload has been retired.
    Ok(Reply::Closed { index })
}

pub(super) fn retire_records(state: &mut State, group: u64, table: Uuid, records: Vec<(u64, BatchMeta)>) {
    // Metrics only; does not affect replicated state.
    super::super::retire_metrics::retired(group, table, &records);
    for (i, meta) in &records {
        state.retired.insert(
            (meta.stream, meta.bucket, meta.producer),
            state::Retired {
                sequence: meta.sequence,
                index: *i,
            },
        );
        if let Some(meta) = state.accepted.remove(i) {
            state.accepted_payload_bytes =
                state.accepted_payload_bytes.saturating_sub(meta.body_bytes);
        }
    }
    // Drop receipts of superseded (reopened) slot generations whose exact
    // tail just retired; current generations keep theirs for reuse checks.
    let stale: Vec<_> = state
        .producers
        .iter()
        .filter(|(key, (meta, index))| {
            state.producer_superseded(meta)
                && state
                    .retired
                    .get(key)
                    .is_some_and(|r| r.sequence == meta.sequence && r.index == *index)
        })
        .map(|(key, _)| *key)
        .collect();
    for key in stale {
        state.producers.remove(&key);
        state.retired.remove(&key);
    }
}

/// Last-resort closure for a catalog-confirmed publication whose exact
/// closure keeps failing the prefix checks in [`apply`]. The permit is the
/// same catalog-signed statement (verified on decode and here): the catalog
/// has durably published `after..through` at `version`. It is accepted
/// without prefix continuity, version monotonicity, incarnation equality or
/// an exact matching pin, so the owner can advance with the unchanged
/// `AdvancePublication` and stop stalling.
///
/// Effects: any pin for the table is dropped; every accepted record of this
/// table with index <= `through` is retired. Records in the gap between the
/// previous WAL closure and `after` (if the catalog is ahead of the WAL) are
/// dropped without publication; if the catalog is behind, the overlap was
/// already published once and is re-applied (history dedup drops it). Every
/// call logs a WARN line with the counts so the ranges can be repaired.
///
/// Determinism: only reads replicated state; the log line is a side effect.
/// Still rejected: stale plans (`Closed`), and the impossible
/// `pin_index` slot (`Prefix`, retried with a later index).
pub(super) fn recover(
    state: &mut State,
    permit: ClosurePermit,
    index: u64,
    limits: &Limits,
) -> Result<Reply> {
    let c = permit.closure.clone();
    let old = state.closed.get(&c.table).map(|o| o.permit.closure.clone());
    if let Some(old) = &old {
        if old == &c {
            return Ok(Reply::Closed {
                index: state.closed[&c.table].index,
            });
        }
        if c.plan_index <= old.plan_index {
            return Ok(Reply::Rejected(Rejection::Closed));
        }
        // Only a forward gap of the same incarnation is recoverable; overlap,
        // equality, older versions or a foreign incarnation stay rejected.
        if c.incarnation != old.incarnation || c.version <= old.version || c.after <= old.through {
            return Ok(Reply::Rejected(Rejection::Prefix));
        }
    } else if c.after == 0 {
        // No gap: the ordinary Close path applies.
        return Ok(Reply::Rejected(Rejection::Prefix));
    }
    if old.is_none() && state.closed.len() as u64 >= limits.max_tables {
        return Ok(Reply::Rejected(Rejection::Capacity));
    }
    // The pending source pin must be exactly this plan's selection: it is
    // the only proof of which metadata in after..through may be retired.
    let Some(pin) = state.pins.get(&c.table).cloned() else {
        return recover_pinless(state, permit, old, index);
    };
    let selection = pin.permit.selection();
    if c.selection_digest != selection_digest(selection)?
        || c.transaction != selection.transaction
        || c.plan_index != selection.plan_index
        || c.group != selection.group
        || c.after != selection.range.after
        || c.through != selection.range.through
        || c.version != selection.read_version + 1
        || !(pin.index > c.through && pin.index < index)
    {
        return Ok(Reply::Rejected(Rejection::Prefix));
    }
    let pin_index = pin.index;
    // Gap (old.through, after]: the catalog selected `after` as this group's
    // checkpoint, which it sets only from a prior AdvancePublication carrying a
    // verified quorum ClosedProof through `after`. So that range was durably
    // published and closed once; the WAL lost the closure, not the data's
    // publication. Retire it, plus exactly the pinned records.
    let floor = old.as_ref().map_or(0, |o| o.through);
    let mut records: Vec<_> = state
        .accepted
        .range(floor + 1..=c.after)
        .filter(|(_, meta)| meta.stream == c.table)
        .map(|(i, meta)| (*i, meta.clone()))
        .collect();
    for (i, meta) in &selection.range.records {
        ensure!(
            state.accepted.get(i) == Some(meta),
            "pinned source payload metadata missing"
        );
    }
    records.extend(selection.range.records.iter().cloned());
    let in_range = records.iter().filter(|(i, _)| *i > c.after).count();
    let dropped_gap = records.len() - in_range;
    let selected = selection.range.records.len();
    let reapplied = old.as_ref().map_or(0, |o| {
        o.through.saturating_sub(c.after).min(c.through - c.after)
    });
    eprintln!(
        "{}",
        serde_json::json!({
            "operation": "source_closure_recovered",
            "level": "WARN",
            "table": c.table.to_string(),
            "group": c.group,
            "index": index,
            "expected": {
                "plan_index": c.plan_index, "transaction": c.transaction.to_string(),
                "after": c.after, "through": c.through, "version": c.version,
                "incarnation": c.incarnation.to_string(),
                "published_index": c.published_index,
            },
            "previous": old.as_ref().map(|o| serde_json::json!({
                "plan_index": o.plan_index, "transaction": o.transaction.to_string(),
                "after": o.after, "through": o.through, "version": o.version,
                "incarnation": o.incarnation.to_string(),
                "published_index": o.published_index,
            })),
            "pin": serde_json::json!({
                "index": pin_index, "plan_index": selection.plan_index,
                "after": selection.range.after, "through": selection.range.through,
                "read_version": selection.read_version, "records": selection.range.records.len(),
            }),
            "wal_records_retired": records.len(),
            "wal_records_pinned": in_range,
            "wal_records_gap_catalog_checkpointed": dropped_gap,
            "pin_selected_records": selected,
            "index_span_possibly_reapplied": reapplied,
        })
    );
    state.pins.remove(&c.table);
    state.closed.insert(
        c.table,
        Arc::new(Closed {
            index,
            pin_index,
            permit,
        }),
    );
    retire_records(state, c.group, c.table, records);
    Ok(Reply::Closed { index })
}

/// No pin can be established for the catalog selection (its range does not
/// match the WAL's accepted records any more, e.g. records lost with the
/// closure). The catalog-signed permit still proves `after..through` was
/// published at `version`; retire every accepted record of this table in
/// `(old.through, through]` so the source stops stalling. Logged as WARN with
/// `pinless: true` and exact counts so the ranges can be re-ingested.
fn recover_pinless(
    state: &mut State,
    permit: ClosurePermit,
    old: Option<Closure>,
    index: u64,
) -> Result<Reply> {
    let c = permit.closure.clone();
    let floor = old.as_ref().map_or(0, |o| o.through);
    // index > published_index > manifest_index > plan_index > through.
    let pin_index = index - 1;
    ensure!(pin_index > c.through, "recovery index below closure range");
    let records: Vec<_> = state
        .accepted
        .range(floor + 1..=c.through)
        .filter(|(_, meta)| meta.stream == c.table)
        .map(|(i, meta)| (*i, meta.clone()))
        .collect();
    let in_range = records.iter().filter(|(i, _)| *i > c.after).count();
    eprintln!(
        "{}",
        serde_json::json!({
            "operation": "source_closure_recovered",
            "level": "WARN",
            "pinless": true,
            "table": c.table.to_string(),
            "group": c.group,
            "index": index,
            "expected": {
                "plan_index": c.plan_index, "transaction": c.transaction.to_string(),
                "after": c.after, "through": c.through, "version": c.version,
                "incarnation": c.incarnation.to_string(),
                "published_index": c.published_index,
            },
            "previous": old.as_ref().map(|o| serde_json::json!({
                "plan_index": o.plan_index, "after": o.after, "through": o.through,
                "version": o.version, "published_index": o.published_index,
            })),
            "wal_records_retired": records.len(),
            "wal_records_in_selected_range": in_range,
            "wal_records_gap_catalog_checkpointed": records.len() - in_range,
        })
    );
    state.closed.insert(
        c.table,
        Arc::new(Closed {
            index,
            pin_index,
            permit,
        }),
    );
    retire_records(state, c.group, c.table, records);
    Ok(Reply::Closed { index })
}

pub(super) fn validate_state(
    state: &State,
    layout: &Layout,
    group: u64,
    cut: u64,
    limits: &Limits,
) -> Result<()> {
    ensure!(
        state.closed.len() as u64 <= limits.max_tables,
        "closed-source table capacity"
    );
    for (table, closed) in &state.closed {
        closed.permit.verify(layout, limits, group)?;
        ensure!(
            *table == closed.permit.closure.table
                && closed.index <= cut
                && closed.index > closed.pin_index
                && closed.pin_index > closed.permit.closure.through,
            "invalid closed-source checkpoint position"
        );
    }
    Ok(())
}
pub(in crate::replication) fn encode_closed(closed: &Closed) -> Result<Vec<u8>> {
    Ok(codec(MAX_CLOSED_BYTES).serialize(closed)?)
}
pub(in crate::replication) fn decode_closed(bytes: &[u8]) -> Result<Closed> {
    ensure!(
        bytes.len() <= MAX_CLOSED_BYTES,
        "oversized closed-source frame"
    );
    let closed = codec(MAX_CLOSED_BYTES).deserialize(bytes)?;
    ensure!(
        encode_closed(&closed)? == bytes,
        "noncanonical closed-source frame"
    );
    Ok(closed)
}
