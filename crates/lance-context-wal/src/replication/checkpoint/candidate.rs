//! One synced, validated receive descriptor per group, never installed by open.
use super::*;

pub(in crate::replication) fn candidate_warning(group: u64, stage: &str, error: &anyhow::Error) {
    let _ = writeln!(
        std::io::stderr().lock(),
        "{}",
        serde_json::json!({
            "level": "WARN", "operation": "snapshot_reuse_candidate", "group": group,
            "stage": stage, "error": error.to_string(), "restart_reuse_confirmed": false,
        })
    );
}

fn path(directory: &Path, group: u64) -> PathBuf {
    directory.join(format!("context-application-{group}.candidate"))
}

pub(in crate::replication) fn publish_candidate(
    directory: &Path,
    image: &Image,
    budget: Option<&Arc<crate::admission::Budget>>,
) -> Result<()> {
    // Use the existing descriptor codec and bound, without a second file format.
    let bytes = codec().serialize(&image.descriptor)?;
    let reservation = budget
        .map(|budget| budget.reserve_files(&[bytes.len() as u64]))
        .transpose()?;
    let destination = path(directory, image.descriptor.binding.group);
    let pending = destination.with_extension("candidate.pending");
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&pending)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    std::fs::rename(pending, destination)?;
    File::open(directory)?.sync_all()?;
    drop(file);
    drop(reservation);
    if let Some(budget) = budget {
        budget.refresh()?;
    }
    Ok(())
}

pub(in crate::replication) fn remove_candidate(directory: &Path, group: u64) -> Result<()> {
    match std::fs::remove_file(path(directory, group)) {
        Ok(()) => File::open(directory)?.sync_all()?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

pub(in crate::replication) fn open_candidate(
    directory: &Path,
    layout: &Layout,
    limits: &Limits,
    group: u64,
    installed: u64,
) -> Result<Option<Arc<Image>>> {
    let file = match File::open(path(directory, group)) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    ensure!(
        file.metadata()?.len() <= MAX_DESCRIPTOR_BYTES,
        "oversized reusable image descriptor"
    );
    let mut bytes = Vec::new();
    file.take(MAX_DESCRIPTOR_BYTES + 1)
        .read_to_end(&mut bytes)?;
    let descriptor: Descriptor = codec().deserialize(&bytes)?;
    descriptor.validate(layout, limits, group)?;
    if descriptor.binding.index <= installed {
        remove_candidate(directory, group)?;
        return Ok(None);
    }
    // This pointer is published only after full reception validation and fsync.
    // Reuse a228's metadata/root open; each adopted body is still authenticated
    // by verify_reused_record. Never scan or infer descriptors from partial files.
    let loaded = open(directory, &descriptor.snapshot()?, layout, limits, group)?;
    Ok(Some(loaded.image))
}
