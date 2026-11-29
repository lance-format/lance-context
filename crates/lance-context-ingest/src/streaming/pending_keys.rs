use std::collections::HashSet;

use anyhow::{ensure, Context, Result};
use arrow_array::{RecordBatch, UInt32Array};
use lance_context_wal::replication::runtime::client::payload_memory::{Pool, Reservation};

use crate::turn_ingestion::TurnIngestionSpec;

// Account for the owned string, hash table slack and control bytes.
const ENTRY_OVERHEAD: usize = 128;

pub(super) struct PendingKeys {
    keys: HashSet<Box<str>>,
    used: usize,
    budget: usize,
    _workspace: Box<dyn Reservation>,
}

pub(super) struct Selection {
    pub rows: UInt32Array,
    pub keys: HashSet<Box<str>>,
}

impl PendingKeys {
    pub fn reserve(pool: &dyn Pool, budget: usize) -> Result<Option<Self>> {
        if budget == 0 {
            return Ok(None);
        }
        let workspace = pool
            .try_reserve(budget)?
            .context("pending key memory unavailable")?;
        ensure!(
            workspace.bytes() >= budget,
            "undersized pending key reservation"
        );
        Ok(Some(Self {
            keys: HashSet::new(),
            used: 0,
            budget,
            _workspace: workspace,
        }))
    }

    pub fn select(
        &self,
        spec: &TurnIngestionSpec,
        batch: &RecordBatch,
        rows: &[u32],
        max_key_bytes: usize,
    ) -> Result<Selection> {
        let mut selected = Vec::with_capacity(rows.len());
        let mut keys = HashSet::new();
        let mut bytes = self.used;
        for &row in rows {
            let key = spec.row_key(batch, row as usize, max_key_bytes)?;
            if self.keys.contains(key.as_str()) || keys.contains(key.as_str()) {
                continue;
            }
            let charge = key.len().saturating_add(ENTRY_OVERHEAD);
            if charge <= self.budget - bytes {
                bytes += charge;
                keys.insert(key.into_boxed_str());
            }
            selected.push(row);
        }
        Ok(Selection {
            rows: UInt32Array::from(selected),
            keys,
        })
    }

    // Only the successfully admitted batch protects these keys. Admission can
    // fail after sending a prefix; the owner still deduplicates its retry.
    pub fn record(&mut self, keys: HashSet<Box<str>>) {
        for key in keys {
            self.used += key.len() + ENTRY_OVERHEAD;
            self.keys.insert(key);
        }
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.used = 0;
    }
}
