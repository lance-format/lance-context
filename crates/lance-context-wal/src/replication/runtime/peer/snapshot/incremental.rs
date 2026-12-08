//! Bounded per-record negotiation. Only absent bodies cross the authenticated
//! stream; both sides retain the original snapshot descriptor and durable ACK.
use super::*;
use crate::replication::{
    checkpoint::{Record, RECORD_BATCH},
    SnapshotReceiver,
};

pub(super) const CAPABILITY: &[u8] = b"lance-wal-record-delta/1";

pub(super) async fn send<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
    image: &Arc<Image>,
    files: &Files,
    statistics: &Statistics,
    outgoing: &Outbound,
) -> Result<()> {
    let mut after = 0;
    loop {
        let records = image.record_batch(after);
        stream.write_u32(records.len() as u32).await?;
        if records.is_empty() {
            break;
        }
        let mut manifest = Vec::with_capacity(records.len() * 48);
        for record in &records {
            manifest.extend_from_slice(&record.index.to_be_bytes());
            manifest.extend_from_slice(&record.bytes.to_be_bytes());
            manifest.extend_from_slice(&record.digest);
        }
        stream.write_all(&manifest).await?;
        stream.flush().await?;
        let mut missing = vec![0; records.len()];
        stream.read_exact(&mut missing).await?;
        for (record, missing) in records.iter().zip(missing) {
            ensure!(missing <= 1, "invalid incremental selection");
            if missing == 0 {
                statistics.transferred(outgoing, 0, record.bytes);
                continue;
            }
            let mut offset = 0;
            while offset < record.bytes {
                let size = (record.bytes - offset).min(CHUNK_BYTES as u64) as usize;
                let input = image.clone();
                let position = record.offset + offset;
                let chunk = files
                    .run(move || input.chunk(Part::Payload, position, size))
                    .await?;
                stream.write_all(&chunk).await?;
                statistics.transferred(outgoing, size as u64, 0);
                offset += size as u64;
            }
        }
        stream.flush().await?;
        after = records.last().expect("nonempty record batch").index;
    }
    Ok(())
}

pub(super) async fn receive<S: AsyncRead + AsyncWrite + Unpin>(
    stream: &mut S,
    mut receiver: SnapshotReceiver,
    files: &Files,
    reservation: &Option<Arc<dyn Send + Sync>>,
) -> Result<SnapshotReceiver> {
    let mut physical_offset = 0;
    loop {
        let count = stream.read_u32().await? as usize;
        ensure!(count <= RECORD_BATCH, "oversized incremental manifest");
        if count == 0 {
            break;
        }
        let mut records = Vec::with_capacity(count);
        for _ in 0..count {
            let index = stream.read_u64().await?;
            let bytes = stream.read_u64().await?;
            let mut digest = [0; 32];
            stream.read_exact(&mut digest).await?;
            records.push(Record {
                index,
                bytes,
                digest,
                offset: 0,
            });
        }
        let keep = reservation.clone();
        let (next, missing, bytes) = files
            .run(move || {
                let _keep = keep;
                let missing = receiver.plan_batch(&records)?;
                let bytes: u64 = records
                    .iter()
                    .zip(&missing)
                    .filter(|(_, missing)| **missing)
                    .map(|(record, _)| record.bytes)
                    .sum();
                Ok((
                    receiver,
                    missing.into_iter().map(u8::from).collect::<Vec<_>>(),
                    bytes,
                ))
            })
            .await?;
        receiver = next;
        stream.write_all(&missing).await?;
        stream.flush().await?;
        let mut remaining = bytes;
        while remaining > 0 {
            let size = remaining.min(CHUNK_BYTES as u64) as usize;
            let mut buffer = vec![0; size];
            stream.read_exact(&mut buffer).await?;
            let keep = reservation.clone();
            receiver = files
                .run(move || {
                    let _keep = keep;
                    receiver.write(Part::Payload, physical_offset, &buffer)?;
                    Ok(receiver)
                })
                .await?;
            physical_offset += size as u64;
            remaining -= size as u64;
        }
        let keep = reservation.clone();
        receiver = files
            .run(move || {
                let _keep = keep;
                receiver.finish_batch()?;
                Ok(receiver)
            })
            .await?;
    }
    Ok(receiver)
}
