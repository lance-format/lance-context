//! One exclusive writer, atomic snapshots and bounded node-local retention.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use base64::Engine;
use serde::{Deserialize, Serialize};

use super::types::now_ms;
use super::{
    unavailable, EventKind, HistoryConfig, HistoryEvent, HistoryPage, HistoryRecord,
    HistorySummary, FORMAT_VERSION,
};
use crate::error::{ErrorCode, QueryError};
use crate::service::{validate_node_id, QueryId};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    format_version: u32,
    store_id: String,
    next_sequence: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Cursor {
    format_version: u32,
    store_id: String,
    upper: u64,
    before: u64,
}

struct Entry {
    summary: HistorySummary,
    bytes: u64,
    active: bool,
}

pub(super) struct Disk {
    config: HistoryConfig,
    directory: PathBuf,
    node: String,
    catalog: Catalog,
    entries: BTreeMap<String, Entry>,
    _lock: File,
}

impl Disk {
    pub(super) fn open(config: HistoryConfig, node: &str) -> Result<Self, QueryError> {
        config.validate()?;
        validate_node_id(node)?;
        // The fixed prefix prevents even a legal node name such as '..' from
        // becoming a path traversal. Query filenames are validated separately.
        let directory = config.directory.join(format!("node-{node}"));
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&directory).map_err(unavailable)?;
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        private_file(&mut options);
        let lock = options
            .open(directory.join("writer.lock"))
            .map_err(unavailable)?;
        lock.try_lock().map_err(|error| {
            unavailable(format!(
                "history directory already has a writer, or cannot be locked: {error}"
            ))
        })?;
        let interrupted_catalog = directory.join("catalog.tmp");
        if interrupted_catalog.exists() {
            if !std::fs::symlink_metadata(&interrupted_catalog)
                .map_err(unavailable)?
                .is_file()
            {
                return Err(unavailable(
                    "interrupted history catalog is not a regular file",
                ));
            }
            std::fs::remove_file(interrupted_catalog).map_err(unavailable)?;
        }
        let catalog_path = directory.join("catalog.json");
        let catalog = if catalog_path.exists() {
            let catalog: Catalog = read_json(&catalog_path, 4096)?;
            if catalog.format_version != FORMAT_VERSION
                || catalog.next_sequence == 0
                || uuid::Uuid::parse_str(&catalog.store_id).is_err()
            {
                return Err(unavailable("unsupported or corrupt history catalog"));
            }
            catalog
        } else {
            for entry in std::fs::read_dir(&directory).map_err(unavailable)? {
                let name = entry.map_err(unavailable)?.file_name();
                if name
                    .to_str()
                    .and_then(|name| name.strip_suffix(".json"))
                    .and_then(|id| QueryId::parse(id).ok())
                    .is_some_and(|id| id.node() == node)
                {
                    return Err(unavailable(
                        "history catalog is missing for existing records",
                    ));
                }
            }
            let catalog = Catalog {
                format_version: FORMAT_VERSION,
                store_id: uuid::Uuid::new_v4().simple().to_string(),
                next_sequence: 1,
            };
            atomic_write(
                &directory,
                "catalog.json",
                &serde_json::to_vec(&catalog).map_err(unavailable)?,
            )?;
            catalog
        };
        let mut disk = Self {
            config,
            directory,
            node: node.into(),
            catalog,
            entries: BTreeMap::new(),
            _lock: lock,
        };
        for item in std::fs::read_dir(&disk.directory).map_err(unavailable)? {
            let item = item.map_err(unavailable)?;
            let name = item.file_name();
            let Some(name) = name.to_str() else { continue };
            if name == "catalog.json" || name == "writer.lock" {
                continue;
            }
            let Some((id, extension)) = name.rsplit_once('.') else {
                continue;
            };
            if !matches!(extension, "json" | "tmp") {
                continue;
            }
            let Ok(query) = QueryId::parse(id) else {
                continue;
            };
            if query.node() != node {
                continue;
            }
            if !item.file_type().map_err(unavailable)?.is_file() {
                return Err(unavailable("history record is not a regular file"));
            }
            if extension == "tmp" {
                std::fs::remove_file(item.path()).map_err(unavailable)?;
                continue;
            }
            let mut record = disk.read_record(id)?;
            if record.summary.sequence == 0 || record.summary.sequence >= disk.catalog.next_sequence
            {
                return Err(unavailable(
                    "history sequence is outside its durable catalog",
                ));
            }
            if disk
                .entries
                .values()
                .any(|entry| entry.summary.sequence == record.summary.sequence)
            {
                return Err(unavailable("history records have duplicate sequences"));
            }
            if !record.summary.outcome.is_terminal()
                || !matches!(record.summary.delivery.as_str(), "delivered" | "discarded")
            {
                record.owner_lost();
                let sequence = record
                    .events
                    .last()
                    .map_or(1, |event| event.sequence.saturating_add(1));
                if record.events.len() >= disk.config.max_events {
                    let remove = record.events.len() - disk.config.max_events + 1;
                    record.events.drain(..remove);
                    record.dropped_events = record.dropped_events.saturating_add(remove as u64);
                }
                record.events.push(HistoryEvent {
                    sequence,
                    observed_unix_ms: now_ms(),
                    kind: EventKind::OwnerLost,
                    stage: None,
                    task: None,
                    attempt: None,
                    error_code: Some(ErrorCode::OwnerLost),
                });
                let bytes = record.bounded(disk.config.max_record_bytes)?;
                atomic_write(&disk.directory, name, &bytes)?;
            }
            let bytes = item.metadata().map_err(unavailable)?.len();
            disk.entries.insert(
                id.into(),
                Entry {
                    summary: record.summary,
                    bytes,
                    active: false,
                },
            );
            // Bound the in-memory index even when reopening a directory made
            // under a larger retention setting.
            disk.prune(0, 0)?;
        }
        disk.expire()?;
        Ok(disk)
    }

    fn filename(&self, id: &str) -> Result<String, QueryError> {
        let id = QueryId::parse(id)?;
        if id.node() != self.node {
            return Err(QueryError::new(
                ErrorCode::QueryNotFound,
                "history belongs to another node",
            ));
        }
        Ok(format!("{id}.json"))
    }

    fn read_record(&self, id: &str) -> Result<HistoryRecord, QueryError> {
        let record: HistoryRecord = read_json(
            &self.directory.join(self.filename(id)?),
            self.config.max_record_bytes,
        )?;
        if record.format_version != FORMAT_VERSION || record.summary.query_id != id {
            return Err(unavailable("unsupported or mismatched history record"));
        }
        Ok(record)
    }

    pub(super) fn begin(&mut self, mut record: HistoryRecord) -> Result<HistoryRecord, QueryError> {
        self.expire()?;
        self.filename(&record.summary.query_id)?;
        if self.entries.contains_key(&record.summary.query_id) {
            return Err(unavailable("history query id already exists"));
        }
        self.prune(1, self.config.max_record_bytes as u64)?;
        record.summary.sequence = self.catalog.next_sequence;
        self.catalog.next_sequence = self
            .catalog
            .next_sequence
            .checked_add(1)
            .ok_or_else(|| unavailable("history sequence exhausted"))?;
        // Reserve the ordinal before publishing the query, so retention and
        // restarts cannot reuse cursor positions.
        atomic_write(
            &self.directory,
            "catalog.json",
            &serde_json::to_vec(&self.catalog).map_err(unavailable)?,
        )?;
        let bytes = record.bounded(self.config.max_record_bytes)?;
        atomic_write(
            &self.directory,
            &self.filename(&record.summary.query_id)?,
            &bytes,
        )?;
        self.entries.insert(
            record.summary.query_id.clone(),
            Entry {
                summary: record.summary.clone(),
                bytes: bytes.len() as u64,
                active: true,
            },
        );
        Ok(record)
    }

    pub(super) fn write(
        &mut self,
        mut record: HistoryRecord,
        release: bool,
    ) -> Result<(), QueryError> {
        let id = record.summary.query_id.clone();
        let Some(entry) = self.entries.get(&id) else {
            // Progress queued concurrently with finalization may arrive after
            // retention removed that completed record. Never recreate it.
            if record.summary.sequence > 0 && record.summary.sequence < self.catalog.next_sequence {
                return Ok(());
            }
            return Err(unavailable("history reservation is missing"));
        };
        if record.summary.sequence != entry.summary.sequence {
            return Err(unavailable("history update changed the query sequence"));
        }
        // A released record can never become active again, including after
        // a delayed/duplicate flush from the old query instance.
        if !entry.active {
            return Ok(());
        }
        if release
            && record.summary.revision == entry.summary.revision
            && record.summary.outcome.is_terminal()
        {
            self.entries.get_mut(&id).expect("entry checked").active = false;
            return self.expire();
        }
        if record.summary.revision >= entry.summary.revision {
            if release && !record.summary.outcome.is_terminal() {
                record.owner_lost();
            }
            let bytes = record.bounded(self.config.max_record_bytes)?;
            atomic_write(&self.directory, &self.filename(&id)?, &bytes)?;
            self.entries.insert(
                id.clone(),
                Entry {
                    summary: record.summary,
                    bytes: bytes.len() as u64,
                    active: !release,
                },
            );
        } else if release {
            // A delayed progress write must never regress a final outcome.
            self.entries.get_mut(&id).expect("entry checked").active = false;
        }
        if release {
            self.expire()?;
        }
        Ok(())
    }

    pub(super) fn read(&mut self, id: &str) -> Result<HistoryRecord, QueryError> {
        self.expire()?;
        self.filename(id)?;
        if !self.entries.contains_key(id) {
            return Err(QueryError::new(
                ErrorCode::QueryNotFound,
                "query history is unknown or has expired",
            ));
        }
        self.read_record(id)
    }

    pub(super) fn list(
        &mut self,
        limit: usize,
        cursor: Option<String>,
    ) -> Result<HistoryPage, QueryError> {
        if !(1..=100).contains(&limit) {
            return Err(QueryError::invalid_request(
                "history limit must be between 1 and 100",
            ));
        }
        self.expire()?;
        let bad = || QueryError::invalid_request("invalid history cursor");
        let cursor = match cursor {
            Some(text) => {
                if text.len() > 512 {
                    return Err(bad());
                }
                let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
                    .decode(text)
                    .map_err(|_| bad())?;
                let cursor: Cursor = serde_json::from_slice(&bytes).map_err(|_| bad())?;
                if cursor.format_version != FORMAT_VERSION
                    || cursor.store_id != self.catalog.store_id
                    || cursor.upper >= self.catalog.next_sequence
                    || cursor.before == 0
                    || cursor.before > cursor.upper.saturating_add(1)
                {
                    return Err(bad());
                }
                cursor
            }
            None => Cursor {
                format_version: FORMAT_VERSION,
                store_id: self.catalog.store_id.clone(),
                upper: self.catalog.next_sequence - 1,
                before: self.catalog.next_sequence,
            },
        };
        // Only small summaries enter the index and pages. Plans stay on disk.
        let mut matching: Vec<_> = self
            .entries
            .values()
            .filter(|entry| {
                entry.summary.sequence <= cursor.upper && entry.summary.sequence < cursor.before
            })
            .map(|entry| &entry.summary)
            .collect();
        matching.sort_unstable_by_key(|summary| std::cmp::Reverse(summary.sequence));
        let more = matching.len() > limit;
        let records: Vec<_> = matching.into_iter().take(limit).cloned().collect();
        let next_cursor = if more {
            let before = records.last().expect("positive limit").sequence;
            Some(
                base64::engine::general_purpose::URL_SAFE_NO_PAD
                    .encode(serde_json::to_vec(&Cursor { before, ..cursor }).map_err(unavailable)?),
            )
        } else {
            None
        };
        Ok(HistoryPage {
            records,
            next_cursor,
        })
    }

    fn charge(&self) -> u64 {
        self.entries
            .values()
            .map(|entry| {
                if entry.active {
                    self.config.max_record_bytes as u64
                } else {
                    entry.bytes
                }
            })
            .sum()
    }

    fn remove(&mut self, id: &str) -> Result<(), QueryError> {
        let path = self.directory.join(self.filename(id)?);
        match std::fs::remove_file(path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(unavailable(error)),
        }
        self.entries.remove(id);
        File::open(&self.directory)
            .and_then(|dir| dir.sync_all())
            .map_err(unavailable)
    }

    fn expire(&mut self) -> Result<(), QueryError> {
        let ttl = self.config.retention.as_millis().min(u64::MAX as u128) as u64;
        let now = now_ms();
        let expired: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, entry)| {
                !entry.active && now.saturating_sub(entry.summary.updated_unix_ms) >= ttl
            })
            .map(|(id, _)| id.clone())
            .collect();
        for id in expired {
            self.remove(&id)?;
        }
        self.prune(0, 0)
    }

    fn prune(&mut self, records: usize, bytes: u64) -> Result<(), QueryError> {
        // One max-sized temporary file may coexist with its old snapshot.
        let budget = self.config.max_bytes - self.config.max_record_bytes as u64;
        while self.entries.len().saturating_add(records) > self.config.max_records
            || self.charge().saturating_add(bytes) > budget
        {
            let oldest = self
                .entries
                .iter()
                .filter(|(_, entry)| !entry.active)
                .min_by_key(|(_, entry)| entry.summary.sequence)
                .map(|(id, _)| id.clone());
            let Some(oldest) = oldest else {
                return Err(QueryError::new(
                    ErrorCode::Overloaded,
                    "SQL history capacity is reserved by active queries; retry after they finish",
                ));
            };
            self.remove(&oldest)?;
        }
        Ok(())
    }
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path, max: usize) -> Result<T, QueryError> {
    let metadata = std::fs::symlink_metadata(path).map_err(unavailable)?;
    if !metadata.file_type().is_file() || metadata.len() > max as u64 {
        return Err(unavailable(
            "history file is not regular or exceeds its configured size",
        ));
    }
    let mut bytes = Vec::with_capacity((metadata.len() as usize).min(max));
    File::open(path)
        .map_err(unavailable)?
        .take(max as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(unavailable)?;
    if bytes.len() > max {
        return Err(unavailable("history file exceeds its configured size"));
    }
    serde_json::from_slice(&bytes).map_err(|_| unavailable("corrupt history JSON"))
}

fn atomic_write(directory: &Path, name: &str, bytes: &[u8]) -> Result<(), QueryError> {
    let destination = directory.join(name);
    let temporary = destination.with_extension("tmp");
    let mut created = false;
    let result = (|| {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        private_file(&mut options);
        let mut file = options.open(&temporary)?;
        created = true;
        file.write_all(bytes)?;
        file.sync_all()?;
        std::fs::rename(&temporary, &destination)?;
        File::open(directory)?.sync_all()
    })();
    if result.is_err() && created {
        let _ = std::fs::remove_file(&temporary);
    }
    result.map_err(unavailable)
}

fn private_file(options: &mut OpenOptions) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    #[cfg(not(unix))]
    let _ = options;
}
