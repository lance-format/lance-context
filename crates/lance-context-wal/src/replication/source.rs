//! Signed catalog observations and durable, complete source-prefix pins.
//! Attestations are issued only after safe ReadIndex completion. They are not
//! publisher leases or permission to commit/delete external Lance objects.
use super::*;
use crate::{ingest_contract::IngestContract, record::RecordKind};
use bincode::Options;
use bytes::Bytes;
use ring::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
mod closure;
mod proof;
pub(super) use closure::{decode_closed, encode_closed, MAX_CLOSED_BYTES};
pub use closure::{Closed, Closure, ClosurePermit};
pub use proof::{ClosedProof, SourceSigner};

pub(super) struct QuerySigners<'a> {
    pub catalog: Option<&'a CatalogSigner>,
    pub source: Option<&'a SourceSigner>,
}

#[cfg(test)]
mod tests;

// A source pin includes the selected plan range plus its signed envelope and
// ingestion contract. Keep its bound coupled to the catalog plan bound.
pub(super) const MAX_BYTES: usize = publication::MAX_PLAN_BYTES + 8 * 1024;
pub(super) const MAX_PIN_BYTES: usize = MAX_BYTES + 8;
const DOMAIN: &str = "lance-context/catalog-source-pin/v1";

fn codec(limit: usize) -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_little_endian()
        .with_limit(limit as u64)
        .reject_trailing_bytes()
}

/// Private key holder for trusted catalog replicas. It has no public signing
/// operation and is neither serializable nor printable. Provision the same key
/// to catalog replicas; persist only its public key in `Limits`.
pub struct CatalogSigner(Ed25519KeyPair);
impl CatalogSigner {
    pub fn from_pkcs8(bytes: &[u8]) -> Result<Self> {
        Ok(Self(Ed25519KeyPair::from_pkcs8(bytes).map_err(|_| {
            anyhow::anyhow!("invalid catalog signing key")
        })?))
    }
    pub fn public_key(&self) -> [u8; 32] {
        self.0
            .public_key()
            .as_ref()
            .try_into()
            .expect("Ed25519 key")
    }
}

/// Stable across refreshed observations and publisher takeover. The catalog
/// index identifies a plan; it is never compared with another group's index.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Selection {
    pub table: Uuid,
    pub transaction: Uuid,
    pub plan_index: u64,
    pub read_version: u64,
    pub group: u64,
    pub ingest: IngestContract,
    pub range: publication::SourceRange,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Permit {
    policy: [u8; 32],
    cut: query::Cut,
    selection: Selection,
    // Two fixed arrays preserve a fixed-size serde representation.
    signature: ([u8; 32], [u8; 32]),
}
impl Permit {
    pub fn selection(&self) -> &Selection {
        &self.selection
    }
    pub fn catalog_cut(&self) -> &query::Cut {
        &self.cut
    }
    fn signed_bytes(&self) -> Result<Vec<u8>> {
        Ok(codec(MAX_BYTES).serialize(&(DOMAIN, self.policy, &self.cut, &self.selection))?)
    }
    pub(super) fn issue(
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
        let pending = table.progress.pending.as_ref().context("no pending plan")?;
        let range = pending
            .plan
            .sources
            .get(&group)
            .context("source not selected")?
            .clone();
        let mut permit = Self {
            policy: Sha256::digest(limits.identity()?).into(),
            cut,
            selection: Selection {
                table: table.authority.table,
                transaction: pending.plan.transaction,
                plan_index: pending.index,
                read_version: pending.plan.read_version,
                group,
                ingest: table.ingest.clone(),
                range,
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

    fn verify(&self, layout: &Layout, limits: &Limits, group: u64) -> Result<()> {
        let key = limits
            .catalog_key
            .context("source pins require a catalog verification key")?;
        ensure!(
            self.policy == <[u8; 32]>::from(Sha256::digest(limits.identity()?)),
            "foreign pin policy"
        );
        let mut signature = [0; 64];
        signature[..32].copy_from_slice(&self.signature.0);
        signature[32..].copy_from_slice(&self.signature.1);
        UnparsedPublicKey::new(&ED25519, key)
            .verify(&self.signed_bytes()?, &signature)
            .map_err(|_| anyhow::anyhow!("invalid catalog pin attestation"))?;
        let s = &self.selection;
        ensure!(
            self.cut.cluster == layout.cluster
                && self.cut.layout == layout.fingerprint()?
                && self.cut.group == publication::control_group(layout)
                && self.cut.term > 0
                && self.cut.quorum_index > 0
                && self.cut.quorum_index <= self.cut.applied
                && self.cut.applied < u64::MAX
                && s.plan_index > 0
                && s.plan_index <= self.cut.applied
                && !s.table.is_nil()
                && !s.transaction.is_nil()
                && s.group == group
                && s.read_version > 0
                && s.read_version < u64::MAX,
            "invalid catalog pin scope or cut"
        );
        s.ingest.validate()?;
        ensure!(
            u64::from(s.ingest.max_record_bytes) <= limits.max_record_bytes
                && u64::from(s.ingest.max_record_bytes) <= limits.max_plan_source_bytes,
            "unserviceable pin contract"
        );
        s.range.validate(layout, s.table, group, limits)?;
        ensure!(
            s.range
                .records
                .iter()
                .all(|(_, m)| m.body_bytes <= u64::from(s.ingest.max_record_bytes))
                && (group != self.cut.group || s.range.through < s.plan_index),
            "pin source exceeds its contract or catalog plan"
        );
        Ok(())
    }

    pub(super) fn batch(self, layout: &Layout, limits: &Limits) -> Result<Batch> {
        self.verify(layout, limits, self.selection.group)?;
        let (table, transaction, plan_index) = (
            self.selection.table,
            self.selection.transaction,
            self.selection.plan_index,
        );
        let bytes = codec(MAX_BYTES).serialize(&Command::Pin(self))?;
        ensure!(bytes.len() <= MAX_BYTES, "oversized source pin command");
        let mut batch = Batch::new(table, 0, transaction, plan_index, Bytes::from(bytes));
        batch.meta.kind = RecordKind::Source;
        Ok(batch)
    }
}

#[derive(Serialize, Deserialize)]
pub(super) enum Command {
    Pin(Permit),
    Close(ClosurePermit),
    /// Appended variant: old binaries cannot decode it, so every voter of a
    /// group must run this binary before an owner may submit it.
    Recover(ClosurePermit),
    /// Operator emergency sweep (appended variant; every voter must run this
    /// binary first). Deterministic on replicated state: for every catalog
    /// table, retire accepted records at or below the catalog checkpoint for
    /// `group` and drop pins that no longer match the catalog pending plan.
    Sweep { group: u64 },
}
pub(super) const SWEEP_STREAM: Uuid = Uuid::from_u128(0x5ee9_0000_0000_4000_8000_0000_0000_0001);
pub(super) fn sweep_batch(group: u64, nonce: u64) -> Result<Batch> {
    let bytes = codec(MAX_BYTES).serialize(&Command::Sweep { group })?;
    let mut batch = Batch::new(SWEEP_STREAM, 0, SWEEP_STREAM, nonce, Bytes::from(bytes));
    batch.meta.kind = RecordKind::Source;
    Ok(batch)
}
fn sweep(state: &mut State, group: u64, index: u64) -> Reply {
    let mut total = 0usize;
    let mut pins = 0usize;
    let tables: Vec<(Uuid, u64, Option<u64>)> = state
        .catalog
        .tables
        .iter()
        .map(|(table, t)| {
            (
                *table,
                t.progress.checkpoint.get(&group).copied().unwrap_or(0),
                t.progress.pending.as_ref().map(|p| p.index),
            )
        })
        .collect();
    for (table, checkpoint, pending) in tables {
        if state
            .pins
            .get(&table)
            .is_some_and(|pin| Some(pin.permit.selection().plan_index) != pending)
        {
            state.pins.remove(&table);
            pins += 1;
        }
        let records: Vec<(u64, BatchMeta)> = state
            .accepted
            .range(..=checkpoint)
            .filter(|(_, meta)| meta.stream == table)
            .map(|(i, meta)| (*i, meta.clone()))
            .collect();
        total += records.len();
        if !records.is_empty() {
            closure::retire_records(state, group, table, records);
        }
    }
    // A superseded slot generation can never append again (admission
    // requires the current generation), so its receipt only pins capacity.
    let stale: Vec<_> = state
        .producers
        .iter()
        .filter(|(_, (meta, i))| state.producer_superseded(meta) && !state.accepted.contains_key(i))
        .map(|(key, _)| *key)
        .collect();
    for key in &stale {
        state.producers.remove(key);
        state.retired.remove(key);
    }
    eprintln!(
        "{}",
        serde_json::json!({
            "operation": "source_sweep", "level": "WARN", "group": group,
            "index": index, "records_retired": total, "stale_pins_dropped": pins, "receipts_dropped": stale.len(),
            "accepted_after": state.accepted.len(), "producers_after": state.producers.len(),
        })
    );
    Reply::Closed { index }
}
pub(super) fn decode(bytes: &[u8]) -> Result<Command> {
    ensure!(bytes.len() <= MAX_BYTES, "oversized source pin command");
    let permit = codec(MAX_BYTES).deserialize(bytes)?;
    ensure!(
        codec(MAX_BYTES).serialize(&permit)? == bytes,
        "noncanonical source pin"
    );
    Ok(permit)
}
pub(super) fn validate_record(
    layout: &Layout,
    group: u64,
    limits: &Limits,
    meta: &BatchMeta,
    body: &[u8],
) -> Result<()> {
    let command = decode(body)?;
    let (table, transaction, plan_index) = match command {
        Command::Pin(permit) => {
            permit.verify(layout, limits, group)?;
            let s = permit.selection();
            (s.table, s.transaction, s.plan_index)
        }
        Command::Close(permit) | Command::Recover(permit) => {
            permit.verify(layout, limits, group)?;
            let c = permit.closure();
            (c.table, c.transaction, c.plan_index)
        }
        Command::Sweep { group: g } => {
            ensure!(
                g == group
                    && meta.kind == RecordKind::Source
                    && meta.stream == SWEEP_STREAM
                    && meta.producer == SWEEP_STREAM
                    && meta.bucket == 0,
                "source sweep envelope mismatch"
            );
            return Ok(());
        }
    };
    ensure!(
        meta.kind == RecordKind::Source
            && meta.stream == table
            && meta.producer == transaction
            && meta.sequence == plan_index
            && meta.bucket == 0,
        "source pin envelope mismatch"
    );
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pin {
    pub index: u64,
    pub permit: Permit,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Rejection {
    Pending,
    Prefix,
    Capacity,
    Closed,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Reply {
    Pinned { index: u64 },
    Rejected(Rejection),
    Closed { index: u64 },
}

fn complete_prefix(state: &State, selection: &Selection, index: u64) -> bool {
    selected_prefix(state, selection, index, false)
}
/// Like [`complete_prefix`], but also admits a forward gap after the last WAL
/// closure (catalog checkpoint ahead of the WAL, e.g. a lost closure). Such a
/// pin can only be closed through `closure::recover`, which logs the gap.
fn gap_prefix(state: &State, selection: &Selection, index: u64) -> bool {
    selected_prefix(state, selection, index, true)
}
fn selected_prefix(state: &State, selection: &Selection, index: u64, gap: bool) -> bool {
    let range = &selection.range;
    let previous = state
        .closed
        .get(&selection.table)
        .map(|c| c.permit.closure());
    let floor = previous.map_or(0, |c| c.through);
    (range.after == floor || (gap && previous.is_some() && range.after > floor))
        && previous.is_none_or(|c| {
            selection.plan_index > c.plan_index && selection.read_version >= c.version
        })
        && range.through < index
        && state
            .accepted
            .range((
                std::ops::Bound::Excluded(range.after),
                std::ops::Bound::Included(range.through),
            ))
            .filter(|(_, meta)| meta.stream == selection.table)
            .map(|(i, meta)| (*i, meta))
            .eq(range.records.iter().map(|(i, meta)| (*i, meta)))
}
pub(super) fn apply(
    state: &mut State,
    command: Command,
    index: u64,
    limits: &Limits,
) -> Result<Reply> {
    // Metrics only: classify the reply after the deterministic decision.
    let (group, kind) = match &command {
        Command::Pin(p) => (p.selection().group, "pin"),
        Command::Close(p) => (p.closure().group, "close"),
        Command::Sweep { group } => (*group, "sweep"),
        Command::Recover(p) => (
            p.closure().group,
            if state.pins.contains_key(&p.closure().table) {
                "recover"
            } else {
                "recover_pinless"
            },
        ),
    };
    let reply = match command {
        Command::Pin(permit) => Ok(pin(state, permit, index, limits)),
        Command::Close(permit) => closure::apply(state, permit, index, limits),
        Command::Recover(permit) => closure::recover(state, permit, index, limits),
        Command::Sweep { group } => Ok(sweep(state, group, index)),
    }?;
    super::retire_metrics::outcome(group, outcome_name(kind, &reply, index));
    Ok(reply)
}
fn outcome_name(kind: &str, reply: &Reply, index: u64) -> &'static str {
    let duplicate = match reply {
        Reply::Pinned { index: i } | Reply::Closed { index: i } => *i != index,
        Reply::Rejected(_) => false,
    };
    macro_rules! by_kind {
        ($suffix:literal) => {
            match kind {
                "pin" => concat!("pin.", $suffix),
                "close" => concat!("close.", $suffix),
                "recover" => concat!("recover.", $suffix),
                "sweep" => concat!("sweep.", $suffix),
                _ => concat!("recover_pinless.", $suffix),
            }
        };
    }
    match reply {
        _ if duplicate => by_kind!("duplicate"),
        Reply::Pinned { .. } => by_kind!("pinned"),
        Reply::Closed { .. } => by_kind!("closed"),
        Reply::Rejected(Rejection::Prefix) => by_kind!("rejected_prefix"),
        Reply::Rejected(Rejection::Pending) => by_kind!("rejected_pending"),
        Reply::Rejected(Rejection::Closed) => by_kind!("rejected_closed"),
        Reply::Rejected(Rejection::Capacity) => by_kind!("rejected_capacity"),
    }
}
fn pin(state: &mut State, permit: Permit, index: u64, limits: &Limits) -> Reply {
    let selection = permit.selection();
    if state
        .closed
        .get(&selection.table)
        .is_some_and(|closed| selection.plan_index <= closed.permit.closure().plan_index)
    {
        return Reply::Rejected(Rejection::Closed);
    }
    if let Some(old) = state.pins.get(&selection.table) {
        return if old.permit.selection() == selection {
            Reply::Pinned { index: old.index }
        } else {
            Reply::Rejected(Rejection::Pending)
        };
    }
    if !complete_prefix(state, selection, index) {
        if !gap_prefix(state, selection, index) {
            return Reply::Rejected(Rejection::Prefix);
        }
        let previous = state.closed.get(&selection.table).map(|c| c.permit.closure());
        eprintln!(
            "{}",
            serde_json::json!({
                "operation": "source_pin_gap_admitted",
                "level": "WARN",
                "table": selection.table.to_string(),
                "group": selection.group,
                "index": index,
                "plan_index": selection.plan_index,
                "after": selection.range.after,
                "through": selection.range.through,
                "previous_through": previous.map(|c| c.through),
                "previous_plan_index": previous.map(|c| c.plan_index),
            })
        );
        super::retire_metrics::outcome(selection.group, "pin.gap_admitted");
    }
    if state.pins.len() as u64 >= limits.max_tables.min(limits.max_active_plans) {
        return Reply::Rejected(Rejection::Capacity);
    }
    state
        .pins
        .insert(selection.table, Arc::new(Pin { index, permit }));
    Reply::Pinned { index }
}
pub(super) fn validate_state(
    state: &State,
    layout: &Layout,
    group: u64,
    cut: u64,
    limits: &Limits,
) -> Result<()> {
    closure::validate_state(state, layout, group, cut, limits)?;
    ensure!(
        state.pins.len() as u64 <= limits.max_tables.min(limits.max_active_plans),
        "source pin capacity"
    );
    for (table, pin) in &state.pins {
        pin.permit.verify(layout, limits, group)?;
        ensure!(
            *table == pin.permit.selection.table
                && pin.index > 0
                && pin.index <= cut
                && gap_prefix(state, pin.permit.selection(), pin.index),
            "invalid checkpoint source pin or prefix"
        );
    }
    Ok(())
}
pub(super) fn encode_pin(pin: &Pin) -> Result<Vec<u8>> {
    Ok(codec(MAX_PIN_BYTES).serialize(pin)?)
}
pub(super) fn decode_pin(bytes: &[u8]) -> Result<Pin> {
    ensure!(bytes.len() <= MAX_PIN_BYTES, "oversized source pin frame");
    let pin = codec(MAX_PIN_BYTES).deserialize(bytes)?;
    ensure!(encode_pin(&pin)? == bytes, "noncanonical source pin frame");
    Ok(pin)
}
