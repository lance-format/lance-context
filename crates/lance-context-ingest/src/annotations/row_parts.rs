//! Oversized single rows split across consecutive WAL records of one producer.
//!
//! A row whose single-body IPC encoding exceeds the record cap is committed as
//! `n` part records. Each body is `MAGIC`, a fixed header and a slice of the
//! encoded IPC bytes. The final part also lists the WAL indices of the earlier
//! parts (after its header), so any fetch of the final record (ordered apply,
//! owner-batch survivor refetch, point reads) reassembles the row by itself.
//!
//! Ordered apply treats every earlier part as an Applied record with no rows
//! and applies the reassembled row at the final part's index. While a row is
//! open, no publication cut is taken, so replay from a cut always starts at or
//! before part 0 of every unfinished row.
use super::*;
use std::collections::HashMap;

pub(crate) const MAGIC: [u8; 8] = *b"LCPART1\0";
/// Magic, row hash, part index, part count, reassembled length, SHA-256.
pub(crate) const HEADER_BYTES: usize = 8 + 16 + 4 + 4 + 8 + 32;
/// Above this the row fails the producer (more than 0.5 GiB at 8 MiB records).
pub(crate) const MAX_PARTS: usize = 64;
/// Room every part reserves for the final part's earlier-part WAL indices.
pub(crate) const INDEX_RESERVE: usize = 8 * (MAX_PARTS - 1);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Header {
    pub row: [u8; 16],
    pub index: u32,
    pub total: u32,
    pub length: u64,
    pub sha256: [u8; 32],
}

pub(crate) fn is_part(body: &[u8]) -> bool {
    body.starts_with(&MAGIC)
}

/// Validate a part body: header, earlier-part indices (final part only) and
/// a nonempty payload slice.
pub(crate) fn parse(body: &[u8]) -> Result<(Header, Vec<u64>, &[u8])> {
    ensure!(
        body.len() > HEADER_BYTES && is_part(body),
        "invalid row part"
    );
    let u32_at = |at: usize| u32::from_le_bytes(body[at..at + 4].try_into().unwrap());
    let header = Header {
        row: body[8..24].try_into().unwrap(),
        index: u32_at(24),
        total: u32_at(28),
        length: u64::from_le_bytes(body[32..40].try_into().unwrap()),
        sha256: body[40..72].try_into().unwrap(),
    };
    ensure!(
        (2..=MAX_PARTS as u32).contains(&header.total)
            && header.index < header.total
            && header.length > 0,
        "invalid row part header"
    );
    let mut earlier = Vec::new();
    let mut at = HEADER_BYTES;
    if header.index + 1 == header.total {
        let end = HEADER_BYTES + 8 * (header.total as usize - 1);
        ensure!(body.len() > end, "row part index list truncated");
        while at < end {
            let index = u64::from_le_bytes(body[at..at + 8].try_into().unwrap());
            ensure!(
                index > 0 && earlier.last().is_none_or(|last| *last < index),
                "unordered row part indices"
            );
            earlier.push(index);
            at += 8;
        }
    }
    Ok((header, earlier, &body[at..]))
}

/// Split one encoded row into part bodies of at most `max_bytes` each (the
/// final part's index list included). `None` if it needs more than
/// `MAX_PARTS` parts or the cap leaves no payload room.
#[cfg(feature = "streaming-producer")]
pub(crate) fn split(encoded: &[u8], row: [u8; 16], max_bytes: usize) -> Option<Vec<Bytes>> {
    let chunk = max_bytes.checked_sub(HEADER_BYTES + INDEX_RESERVE)?;
    if chunk == 0 {
        return None;
    }
    let total = encoded.len().div_ceil(chunk);
    if !(2..=MAX_PARTS).contains(&total) {
        return None;
    }
    let sha = ring::digest::digest(&ring::digest::SHA256, encoded);
    Some(
        encoded
            .chunks(chunk)
            .enumerate()
            .map(|(index, slice)| {
                let mut body = Vec::with_capacity(HEADER_BYTES + slice.len());
                body.extend_from_slice(&MAGIC);
                body.extend_from_slice(&row);
                body.extend_from_slice(&(index as u32).to_le_bytes());
                body.extend_from_slice(&(total as u32).to_le_bytes());
                body.extend_from_slice(&(encoded.len() as u64).to_le_bytes());
                body.extend_from_slice(sha.as_ref());
                body.extend_from_slice(slice);
                Bytes::from(body)
            })
            .collect(),
    )
}

/// `(index, total)` of a part body produced by `split`, without validation.
#[cfg(feature = "streaming-producer")]
pub(crate) fn position(body: &[u8]) -> Option<(u32, u32)> {
    if body.len() < HEADER_BYTES || !is_part(body) {
        return None;
    }
    let u32_at = |at: usize| u32::from_le_bytes(body[at..at + 4].try_into().unwrap());
    Some((u32_at(24), u32_at(28)))
}

/// Insert the earlier parts' WAL indices after the final part's header.
#[cfg(feature = "streaming-producer")]
pub(crate) fn with_indices(body: &[u8], earlier: &[u64]) -> Bytes {
    let mut out = Vec::with_capacity(body.len() + 8 * earlier.len());
    out.extend_from_slice(&body[..HEADER_BYTES]);
    for index in earlier {
        out.extend_from_slice(&index.to_le_bytes());
    }
    out.extend_from_slice(&body[HEADER_BYTES..]);
    Bytes::from(out)
}

/// Part identity carried by a fetched record. `valid` is false when the part
/// (or, for the final part, the reassembled row) failed validation; ordered
/// apply then rejects the record instead of stopping the owner.
#[derive(Clone, Debug)]
pub(super) struct Piece {
    pub row: [u8; 16],
    pub index: u32,
    pub total: u32,
    pub earlier: Vec<u64>,
    pub valid: bool,
}

/// One producer slot's row being reassembled by ordered apply.
pub(super) struct Assembly {
    producer: Uuid,
    row: [u8; 16],
    total: u32,
    indices: Vec<u64>,
    /// Source window bytes reserved per part (estimated from part 0).
    part_bytes: u64,
}

/// Window room (records, bytes) still reserved for the parts open rows have
/// not applied yet, excluding the row of slot `except`.
pub(super) fn reserved(
    assemblies: &HashMap<usize, Assembly>,
    except: Option<usize>,
) -> (usize, u64) {
    assemblies
        .iter()
        .filter(|(slot, _)| Some(**slot) != except)
        .fold((0, 0), |(n, b), (_, a)| {
            let left = (a.total as usize).saturating_sub(a.indices.len());
            (
                n.saturating_add(left),
                b.saturating_add(a.part_bytes.saturating_mul(left as u64)),
            )
        })
}

/// Window room a row needs, estimated from part 0 (the largest payload),
/// including the final part's index list.
pub(super) fn reserve(meta: &BatchMeta, piece: &Piece) -> (usize, u64) {
    (
        piece.total as usize,
        u64::from(piece.total).saturating_mul(meta.body_bytes.saturating_add(INDEX_RESERVE as u64)),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    /// Apply normally (an ordinary record, or a complete final part).
    Normal,
    /// A non-final part: Applied with no rows.
    Part,
    /// Inconsistent part sequence or invalid reassembly.
    Reject,
    /// The whole row can never fit one publication source window.
    TooLarge,
}

pub(super) fn step(open: Option<&Assembly>, meta: &BatchMeta, piece: Option<&Piece>) -> Step {
    let Some(piece) = piece else {
        // Another producer generation in this slot abandons the open row;
        // the same producer interleaving a record is inconsistent.
        return match open {
            Some(open) if open.producer == meta.producer => Step::Reject,
            _ => Step::Normal,
        };
    };
    if !piece.valid {
        return Step::Reject;
    }
    if piece.index == 0 {
        // (Re)start: earlier parts of an abandoned row are already Applied
        // with no rows; the replayed row starts over.
        return Step::Part;
    }
    match open {
        Some(open)
            if open.producer == meta.producer
                && open.row == piece.row
                && open.total == piece.total
                && open.indices.len() == piece.index as usize =>
        {
            if piece.index + 1 < piece.total {
                Step::Part
            } else if piece.earlier == open.indices {
                Step::Normal
            } else {
                Step::Reject
            }
        }
        _ => Step::Reject,
    }
}

/// Update the slot's assembly after the record's outcome was decided. Called
/// in the synchronous apply handoff.
pub(super) fn advance(
    assemblies: &mut HashMap<usize, Assembly>,
    slot: usize,
    index: u64,
    meta: &BatchMeta,
    piece: Option<&Piece>,
    step: Step,
) {
    match (step, piece) {
        (Step::Part, Some(piece)) if piece.index == 0 => {
            assemblies.insert(
                slot,
                Assembly {
                    producer: meta.producer,
                    row: piece.row,
                    total: piece.total,
                    indices: vec![index],
                    part_bytes: meta.body_bytes.saturating_add(INDEX_RESERVE as u64),
                },
            );
        }
        (Step::Part, Some(_)) => {
            if let Some(open) = assemblies.get_mut(&slot) {
                open.indices.push(index);
            }
        }
        _ => {
            assemblies.remove(&slot);
        }
    }
}

fn empty(
    index: u64,
    meta: BatchMeta,
    reservation: MergeReservation,
    piece: Option<Piece>,
) -> Pending {
    let mut reservation = reservation;
    reservation.shrink_to(0);
    Pending {
        index,
        meta,
        decoded: mixed::Decoded::Creates {
            rows: Vec::new(),
            bodies: Vec::new(),
        },
        input_allocation: None,
        _reservation: reservation,
        keys_only: false,
        part: piece,
    }
}

/// Fetched part record. A non-final part carries no rows. The final part
/// fetches the earlier parts it lists, verifies length and SHA-256, and
/// decodes the row with the unchanged single-body decoder. Data
/// inconsistencies yield an invalid piece (Rejected by ordered apply); fetch
/// failures stay errors, `None` stays admission pressure.
pub(super) async fn fetch(
    service: &Service,
    index: u64,
    meta: BatchMeta,
    body: Bytes,
    mut reservation: MergeReservation,
) -> Result<Option<Pending>> {
    let Ok((header, earlier, payload)) = parse(&body) else {
        let piece = Piece {
            row: [0; 16],
            index: 0,
            total: 0,
            earlier: Vec::new(),
            valid: false,
        };
        return Ok(Some(empty(index, meta, reservation, Some(piece))));
    };
    let mut piece = Piece {
        row: header.row,
        index: header.index,
        total: header.total,
        earlier: earlier.clone(),
        valid: true,
    };
    if header.index + 1 < header.total {
        return Ok(Some(empty(index, meta, reservation, Some(piece))));
    }
    let ingress = &service.ingress;
    let length = usize::try_from(header.length)?;
    let workspace = decode_workspace(&ingress.scope.contract, &service.limits, length)?;
    if !reservation.try_grow_to(workspace) {
        return Ok(None);
    }
    let mut assembled = Vec::with_capacity(length);
    let mut consistent = earlier.iter().all(|at| *at < index);
    for (position, &at) in earlier.iter().enumerate() {
        if !consistent {
            break;
        }
        let Some((observed, part)) = fetch_raw(service, at).await? else {
            return Ok(None);
        };
        let back = u64::from(header.total - 1) - position as u64;
        consistent = observed.stream == meta.stream
            && observed.bucket == meta.bucket
            && observed.kind == RecordKind::Data
            && observed.producer == meta.producer
            && meta.sequence.checked_sub(back) == Some(observed.sequence)
            && match parse(&part) {
                Ok((h, _, slice)) => {
                    let fits = assembled.len() + slice.len() <= length;
                    if h.row == header.row
                        && h.total == header.total
                        && h.length == header.length
                        && h.sha256 == header.sha256
                        && h.index as usize == position
                        && fits
                    {
                        assembled.extend_from_slice(slice);
                        true
                    } else {
                        false
                    }
                }
                Err(_) => false,
            };
    }
    consistent = consistent && assembled.len() + payload.len() == length;
    if !consistent {
        piece.valid = false;
        return Ok(Some(empty(index, meta, reservation, Some(piece))));
    }
    assembled.extend_from_slice(payload);
    drop(body);
    let schema = ingress.schema.clone();
    let max_rows = ingress.scope.contract.max_rows;
    let value_bytes = service.limits.value_bytes;
    let shard = service.shard;
    let layout = ingress.layout.clone();
    let scope = ingress.scope.clone();
    let spec = ingress.turn_spec.clone();
    let sha256 = header.sha256;
    let decoded = tokio::task::spawn_blocking(move || -> Option<mixed::Decoded> {
        let digest = ring::digest::digest(&ring::digest::SHA256, &assembled);
        if digest.as_ref() != sha256 {
            return None;
        }
        let decoded =
            single_body::decode(Bytes::from(assembled), schema, max_rows, value_bytes).ok()?;
        decoded
            .validate_shard(shard, &layout, &scope.contract, spec.as_deref())
            .ok()?;
        Some(decoded)
    })
    .await?;
    let Some(decoded) = decoded else {
        piece.valid = false;
        return Ok(Some(empty(index, meta, reservation, Some(piece))));
    };
    Ok(Some(Pending {
        index,
        meta,
        decoded,
        input_allocation: None,
        _reservation: reservation,
        keys_only: false,
        part: Some(piece),
    }))
}

/// Committed metadata and body of one earlier part; `None` on payload
/// memory pressure.
async fn fetch_raw(service: &Service, index: u64) -> Result<Option<(BatchMeta, Bytes)>> {
    let group = service.group()?;
    let response = service
        .shared
        .phases
        .measure(
            Phase::AnnotationFetch,
            service
                .ingress
                .client
                .request_routed(Request::Fetch { group, index }),
        )
        .await;
    let response = match response {
        Ok(response) => response,
        Err(error)
            if error.is::<
                lance_context_wal::replication::runtime::client::payload_memory::Unavailable,
            >() =>
        {
            return Ok(None)
        }
        Err(error) => return Err(error),
    };
    let body = response.body;
    match response.reply {
        Reply::Record(Some(observed)) => Ok(Some((observed, body))),
        Reply::Record(None) => Err(anyhow::Error::new(prefetch::PayloadRetired { index })),
        _ => bail!("committed row part payload unavailable"),
    }
}
