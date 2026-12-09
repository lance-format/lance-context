//! One owner's byte budget for all writes of a staged query.
//!
//! Charge before starting an object write or multipart part. Charges are never
//! refunded during the query: an interrupted call, a failed upload or a cancelled
//! attempt can still leave bytes in storage. Retries and duplicate executions
//! therefore consume the same budget as committed outputs. Removing the owner
//! registration stops further charges without making an in-flight write free.

mod transport;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use datafusion::common::Result;
use datafusion::execution::TaskContext;
use serde::{Deserialize, Serialize};
use url::Url;
use uuid::Uuid;

use crate::error::{wire_error, ErrorCode, QueryError};
use crate::pool::PoolChannels;

pub(crate) use transport::{debit_call, StorageBudgetServer, StorageDebit};

/// A reference to a live, process-fenced owner budget. The pool's normal
/// authorization applies to its control calls; this token fences query reuse.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageBudgetRef {
    #[serde(with = "owner_url")]
    pub owner: Url,
    pub query: String,
    pub token: Uuid,
}

// Keep the existing url dependency features unchanged. The wire value is the
// URL string, with normal URL validation when a worker decodes the plan.
mod owner_url {
    use serde::{Deserialize, Deserializer, Serializer};
    use url::Url;

    pub fn serialize<S: Serializer>(url: &Url, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(url.as_str())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Url, D::Error> {
        Url::parse(&String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug)]
pub(crate) struct StorageBudget {
    limit: u64,
    charged: AtomicU64,
    denied: AtomicBool,
}

impl StorageBudget {
    fn new(limit: u64) -> Self {
        Self {
            limit,
            charged: AtomicU64::new(0),
            denied: AtomicBool::new(false),
        }
    }

    pub(crate) fn charged(&self) -> u64 {
        self.charged.load(Ordering::Relaxed)
    }

    pub(crate) fn denied(&self) -> bool {
        self.denied.load(Ordering::Relaxed)
    }

    pub(crate) fn ensure_available(&self) -> std::result::Result<(), QueryError> {
        if self.denied() {
            return Err(QueryError::new(
                ErrorCode::ResourcesExhausted,
                format!(
                    "scales query output budget is exhausted: an earlier write exceeded its {}-byte limit",
                    self.limit,
                ),
            ));
        }
        Ok(())
    }

    pub(crate) fn debit(&self, bytes: u64) -> std::result::Result<u64, QueryError> {
        // A refused attempt cannot leave a smaller allowance available to a
        // retry or a racing attempt's manifest publication.
        let mut charged = self.charged.load(Ordering::Relaxed);
        loop {
            self.ensure_available()?;
            let Some(total) = charged
                .checked_add(bytes)
                .filter(|total| *total <= self.limit)
            else {
                self.denied.store(true, Ordering::Relaxed);
                return Err(QueryError::new(
                    ErrorCode::ResourcesExhausted,
                    format!(
                        "scales query output exceeds its {limit}-byte limit: \
                         {charged} bytes already charged, {bytes} more requested",
                        limit = self.limit,
                    ),
                ));
            };
            match self.charged.compare_exchange_weak(
                charged,
                total,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(total),
                Err(actual) => charged = actual,
            }
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct StorageBudgets {
    entries: Mutex<HashMap<String, (Uuid, Arc<StorageBudget>)>>,
}

impl StorageBudgets {
    pub(crate) fn register(
        self: &Arc<Self>,
        query: &str,
        limit: u64,
    ) -> std::result::Result<BudgetRegistration, QueryError> {
        if query.is_empty() || query.len() > 512 || limit == 0 {
            return Err(QueryError::invalid_request(
                "invalid scales query output budget",
            ));
        }
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if entries.contains_key(query) {
            return Err(QueryError::new(
                ErrorCode::Internal,
                "the staged query already has an active output budget",
            ));
        }
        let token = Uuid::new_v4();
        let budget = Arc::new(StorageBudget::new(limit));
        entries.insert(query.to_owned(), (token, Arc::clone(&budget)));
        Ok(BudgetRegistration {
            registry: Arc::clone(self),
            query: query.to_owned(),
            token,
            budget,
        })
    }

    fn get(&self, query: &str, token: Uuid) -> Option<Arc<StorageBudget>> {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(query)
            .filter(|(current, _)| *current == token)
            .map(|(_, budget)| Arc::clone(budget))
    }

    pub(crate) fn debit(&self, request: StorageDebit) -> std::result::Result<u64, tonic::Status> {
        if request.query.is_empty() || request.query.len() > 512 {
            return Err(tonic::Status::invalid_argument(
                "invalid scales query identity",
            ));
        }
        let token = Uuid::parse_str(&request.token)
            .map_err(|_| tonic::Status::invalid_argument("invalid scales budget token"))?;
        // Revocation and charging share this lock. Once registration removal
        // returns, even a call that started earlier cannot add another charge.
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let (_, budget) = entries
            .get(&request.query)
            .filter(|(current, _)| *current == token)
            .ok_or_else(|| {
                tonic::Status::failed_precondition(
                    "the staged query output budget is no longer active",
                )
            })?;
        budget
            .debit(request.bytes)
            .map_err(|error| tonic::Status::resource_exhausted(error.message))
    }
}

/// Kept by the coordinator while stages can still write or be recomputed.
pub(crate) struct BudgetRegistration {
    registry: Arc<StorageBudgets>,
    query: String,
    token: Uuid,
    budget: Arc<StorageBudget>,
}

impl BudgetRegistration {
    #[cfg(test)]
    pub(crate) fn reference(&self, owner: Url) -> StorageBudgetRef {
        StorageBudgetRef {
            owner,
            query: self.query.clone(),
            token: self.token,
        }
    }

    pub(crate) fn budget(&self) -> &Arc<StorageBudget> {
        &self.budget
    }

    /// Let attempts that write under `query` (the directory of a stage cache
    /// entry this query builds) charge this budget. The alias ends with the
    /// registration: when it finishes or drops.
    pub(crate) fn alias(&self, query: &str) -> std::result::Result<(), QueryError> {
        if query.is_empty() || query.len() > 512 {
            return Err(QueryError::invalid_request(
                "invalid scales query output budget",
            ));
        }
        let mut entries = self
            .registry
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !entries
            .get(&self.query)
            .is_some_and(|(token, _)| *token == self.token)
        {
            return Err(QueryError::new(
                ErrorCode::Internal,
                "the staged query output budget ended before its stage cache entry",
            ));
        }
        match entries.get(query) {
            Some((token, _)) if *token == self.token => Ok(()),
            Some(_) => Err(QueryError::new(
                ErrorCode::Internal,
                "a stage cache entry already has an active output budget",
            )),
            None => {
                entries.insert(query.to_owned(), (self.token, Arc::clone(&self.budget)));
                Ok(())
            }
        }
    }

    /// A reference that charges this budget for attempts writing under
    /// `query`: the query itself or one of its aliases.
    pub(crate) fn reference_for(&self, owner: Url, query: &str) -> StorageBudgetRef {
        StorageBudgetRef {
            owner,
            query: query.to_owned(),
            token: self.token,
        }
    }

    /// Once the head can return its first batch, staging cannot restart. Close
    /// charges and check any late refusal in the same critical section, so a
    /// discarded attempt's in-flight call cannot turn a refused query into a
    /// successful result (including an empty one).
    pub(crate) fn finish(&self) -> std::result::Result<(), QueryError> {
        let mut entries = self
            .registry
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !entries
            .get(&self.query)
            .is_some_and(|(token, _)| *token == self.token)
        {
            return Err(QueryError::new(
                ErrorCode::Internal,
                "the staged query output budget ended before its result",
            ));
        }
        // The query and every alias stop charging together.
        let token = self.token;
        entries.retain(|_, (current, _)| *current != token);
        self.budget.ensure_available()
    }
}

impl Drop for BudgetRegistration {
    fn drop(&mut self) {
        let mut entries = self
            .registry
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let token = self.token;
        entries.retain(|_, (current, _)| *current != token);
    }
}

#[derive(Clone)]
pub(crate) enum OutputCharge {
    Local {
        registry: Arc<StorageBudgets>,
        reference: StorageBudgetRef,
    },
    Remote {
        channels: Arc<PoolChannels>,
        reference: StorageBudgetRef,
    },
}

impl OutputCharge {
    pub(crate) fn new(
        registry: Arc<StorageBudgets>,
        reference: StorageBudgetRef,
        context: &TaskContext,
    ) -> Result<Self> {
        if registry.get(&reference.query, reference.token).is_some() {
            return Ok(Self::Local {
                registry,
                reference,
            });
        }
        let channels = context
            .session_config()
            .get_extension::<PoolChannels>()
            .ok_or_else(|| {
                wire_error(QueryError::new(
                    ErrorCode::Internal,
                    "a staged task cannot reach its owner's output budget through the query pool",
                ))
            })?;
        Ok(Self::Remote {
            channels,
            reference,
        })
    }

    pub(crate) async fn debit(&self, bytes: u64) -> Result<()> {
        let reference = match self {
            Self::Local { reference, .. } | Self::Remote { reference, .. } => reference,
        };
        let request = StorageDebit {
            query: reference.query.clone(),
            token: reference.token.to_string(),
            bytes,
        };
        match self {
            Self::Local { registry, .. } => registry
                .debit(request)
                .map(|_| ())
                .map_err(|status| wire_error(debit_error(status))),
            Self::Remote { channels, .. } => channels
                .storage_debit(&reference.owner, request)
                .await
                .map_err(wire_error),
        }
    }
}

pub(crate) fn debit_error(status: tonic::Status) -> QueryError {
    QueryError::new(
        if status.code() == tonic::Code::ResourceExhausted {
            ErrorCode::ResourcesExhausted
        } else {
            ErrorCode::IntermediateUnavailable
        },
        format!("scales output budget charge failed: {}", status.message()),
    )
}
