//! Payload-free evidence captured before Lance/string error conversion.
use super::*;
use serde_json::{json, Value};

/// Original reservation and ordered reconciliation evidence on a failed commit.
/// Null attempt/read fields mean not attempted, never an absent manifest.
/// Downcast this error from the source chain before redacting dependency errors.
#[derive(Debug, serde::Serialize)]
pub struct ReservationFailure {
    pub request: ManifestCommit,
    pub object_path_sha256: Vec<u8>,
    pub object_bytes: u64,
    pub object_v2_names: bool,
    pub first: Value,
    pub first_read: Value,
    pub second: Value,
    pub second_read: Value,
    #[serde(skip)]
    pub(super) cause: Option<::lance::Error>,
}
impl ReservationFailure {
    pub(super) fn new(request: &ReserveManifest) -> Self {
        Self {
            request: request.into(),
            object_path_sha256: ring::digest::digest(
                &ring::digest::SHA256,
                request.object.path.as_bytes(),
            )
            .as_ref()
            .to_vec(),
            object_bytes: request.object.bytes,
            object_v2_names: request.object.v2_names,
            first: Value::Null,
            first_read: Value::Null,
            second: Value::Null,
            second_read: Value::Null,
            cause: None,
        }
    }
}
impl std::fmt::Display for ReservationFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.cause {
            Some(cause) => std::fmt::Display::fmt(cause, f),
            None => f.write_str("manifest reservation failed"),
        }
    }
}
impl std::error::Error for ReservationFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.cause.as_ref().map(|cause| cause as _)
    }
}

#[derive(Debug)]
pub(crate) struct UnexpectedCatalogReply {
    pub operation: &'static str,
    pub variant: &'static str,
}
impl std::fmt::Display for UnexpectedCatalogReply {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: reply={}", self.operation, self.variant)
    }
}
impl std::error::Error for UnexpectedCatalogReply {}

pub(super) fn error_class(error: &anyhow::Error) -> Value {
    for cause in error.chain() {
        if let Some(reply) = cause.downcast_ref::<UnexpectedCatalogReply>() {
            return json!({"outcome":"error", "class":"unexpected_reply", "reply":reply.variant});
        }
        #[cfg(feature = "peer-transport")]
        if cause.is::<tokio::time::error::Elapsed>() {
            return json!({"outcome":"error", "class":"deadline_elapsed"});
        }
        if let Some(io) = cause.downcast_ref::<std::io::Error>() {
            return json!({"outcome":"error", "class":"io", "kind":format!("{:?}", io.kind()), "os_code":io.raw_os_error()});
        }
        if cause.is::<bincode::ErrorKind>() {
            return json!({"outcome":"error", "class":"bincode"});
        }
    }
    json!({"outcome":"error", "class":"unclassified"})
}

pub(super) fn reserve_outcome(result: &Result<Outcome>) -> Value {
    use super::super::Reply;
    let applied = match result {
        Err(error) => return error_class(error),
        Ok(Outcome::Unknown) => return json!({"outcome":"unknown"}),
        Ok(Outcome::Committed(applied)) => applied,
    };
    let variant = match applied {
        Applied::Publisher(reply) => match reply {
            Reply::Rejected(reason) => {
                return json!({"outcome":"committed", "reply":"rejected", "reason":reason})
            }
            Reply::ManifestReserved(_) => "manifest_reserved",
            Reply::ManifestTaken(_) => "manifest_taken",
            Reply::Acquired(_) => "acquired",
            Reply::Planned { .. } => "planned",
            Reply::Prepared { .. } => "prepared",
            Reply::Published(_) => "published",
            Reply::Advanced(_) => "advanced",
            Reply::ManifestHistory(_) => "manifest_history",
            Reply::ManifestRetired(_) => "manifest_retired",
        },
        Applied::Accepted { .. } => "accepted",
        Applied::Rejected { .. } => "append_rejected",
        Applied::Capacity => "capacity",
        Applied::Source(_) => "source",
        Applied::Producer(_) => "producer",
        Applied::ProducerFenced => "producer_fenced",
    };
    json!({"outcome":"committed", "reply":variant})
}
