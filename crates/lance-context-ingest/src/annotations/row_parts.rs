//! Oversized single rows split across consecutive WAL records of one producer.
//!
//! A row whose single-body IPC encoding exceeds the record cap is committed as
//! `n` part records. Each body is `MAGIC`, a fixed header and a slice of the
//! encoded IPC bytes. The final part also lists the WAL indices of the earlier
//! parts (after its header), so any fetch of the final record (ordered apply,
//! owner-batch survivor refetch, point reads) reassembles the row by itself.
//!
//! Ordered apply treats every earlier part as an Applied record with no rows
//! and applies the reassembled row at the final part's index. When a part is
//! fetched, its payload is also written to the owner's row-part directory
//! (normally the owner-batch PVC) as `<sha256>.<i>`. The final part reads the
//! earlier payloads from there, falling back to the WAL. No in-memory state
//! spans records, so a publication cut may land inside a split row and retire
//! its earlier parts, and a restart may replay from the middle of a row. The
//! SHA-256 of the whole IPC bytes guards the reassembly. Files are deleted
//! once a publication covers the final part.
use super::*;
use std::path::{Path, PathBuf};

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
    pub sha256: [u8; 32],
    pub index: u32,
    pub total: u32,
    pub valid: bool,
}

/// Part payload file of row `sha256`, part `index`.
fn part_path(dir: &Path, sha256: &[u8; 32], index: u32) -> PathBuf {
    let hex: String = sha256.iter().map(|b| format!("{b:02x}")).collect();
    dir.join(format!("{hex}.{index}"))
}

/// Write one part payload (tmp + rename, fsynced) unless already present.
fn spill_part(dir: &Path, header: &Header, payload: &[u8]) -> Result<()> {
    let path = part_path(dir, &header.sha256, header.index);
    if path.exists() {
        return Ok(());
    }
    std::fs::create_dir_all(dir)?;
    let tmp = path.with_extension(format!("{}.tmp", header.index));
    {
        use std::io::Write;
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(payload)?;
        file.sync_all()?;
    }
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

/// Delete the part files of rows whose final part is covered by `through`.
pub(super) fn retire(dir: &Path, done: &mut Vec<(u64, [u8; 32], u32)>, through: u64) {
    done.retain(|(index, sha256, total)| {
        if *index > through {
            return true;
        }
        for part in 0..*total {
            let _ = std::fs::remove_file(part_path(dir, sha256, part));
        }
        false
    });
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
    let dir = service.shared.row_parts_dir.lock().unwrap().clone();
    let Ok((header, earlier, payload)) = parse(&body) else {
        warn(service, index, "invalid row part header");
        let piece = Piece {
            sha256: [0; 32],
            index: 0,
            total: 0,
            valid: false,
        };
        return Ok(Some(empty(index, meta, reservation, Some(piece))));
    };
    let mut piece = Piece {
        sha256: header.sha256,
        index: header.index,
        total: header.total,
        valid: true,
    };
    if header.index + 1 < header.total {
        if let Some(dir) = dir {
            let payload = body.slice_ref(payload);
            let header = header.clone();
            tokio::task::spawn_blocking(move || spill_part(&dir, &header, &payload))
                .await?
                .context("spill row part")?;
        }
        return Ok(Some(empty(index, meta, reservation, Some(piece))));
    }
    let ingress = &service.ingress;
    let length = usize::try_from(header.length)?;
    let workspace = decode_workspace(&ingress.scope.contract, &service.limits, length)?;
    if workspace > service.apply_budget.limit() {
        // Reassembly and decode must fit the apply budget; never wait for
        // capacity that can not exist.
        warn(service, index, "row exceeds the apply memory budget");
        piece.valid = false;
        return Ok(Some(empty(index, meta, reservation, Some(piece))));
    }
    if !reservation.try_grow_to(workspace) {
        return Ok(None);
    }
    let mut assembled = Vec::with_capacity(length);
    for (position, &at) in earlier.iter().enumerate() {
        let local = match &dir {
            Some(dir) => {
                let path = part_path(dir, &header.sha256, position as u32);
                tokio::task::spawn_blocking(move || std::fs::read(path).ok()).await?
            }
            None => None,
        };
        let slice = match local {
            Some(slice) => slice,
            None => match fetch_raw(service, at).await {
                Ok(Some((observed, part))) => match parse(&part) {
                    Ok((h, _, slice))
                        if observed.producer == meta.producer
                            && h.sha256 == header.sha256
                            && h.total == header.total
                            && h.index as usize == position =>
                    {
                        slice.to_vec()
                    }
                    _ => {
                        warn(service, index, "foreign earlier row part");
                        piece.valid = false;
                        return Ok(Some(empty(index, meta, reservation, Some(piece))));
                    }
                },
                Ok(None) => return Ok(None),
                Err(error) if error.is::<prefetch::PayloadRetired>() => {
                    warn(service, index, "earlier row part retired and not spilled");
                    piece.valid = false;
                    return Ok(Some(empty(index, meta, reservation, Some(piece))));
                }
                Err(error) => return Err(error),
            },
        };
        if assembled.len() + slice.len() > length {
            break;
        }
        assembled.extend_from_slice(&slice);
    }
    if assembled.len() + payload.len() != length {
        warn(service, index, "row part lengths differ from the header");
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
        warn(service, index, "reassembled row failed SHA-256 or decode");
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

fn warn(service: &Service, index: u64, reason: &str) {
    eprintln!(
        "WARN annotation row part rejected: bucket={} wal_index={index} reason={reason}",
        service.bucket()
    );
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
