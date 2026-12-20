//! The lifecycle metadata around DFD's pinned worker protocol. DFD carries
//! worker URLs verbatim in plans; their fragments identify the selected
//! process. Connections go to the configured network address, and are cached
//! by process: a pinned URL's channel is never another process's.

use tonic::codegen::http::{HeaderMap, HeaderValue};
use url::Url;
use uuid::Uuid;

use crate::error::QueryError;

pub(crate) const INSTANCE_HEADER: &str = "x-lance-query-instance";
pub(crate) const MEMBERSHIP_HEADER: &str = "x-lance-query-membership";
pub(crate) const PROTOCOL_HEADER: &str = "x-lance-query-protocol";
const TASK_SLOTS_HEADER: &str = "x-lance-query-task-slots";
const AVAILABLE_SLOTS_HEADER: &str = "x-lance-query-available-slots";
const INSTANCE_FRAGMENT: &str = "lance-worker=";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorkerHeartbeat {
    pub instance_id: Uuid,
    pub task_slots: usize,
    pub available_slots: usize,
}

impl WorkerHeartbeat {
    pub fn from_headers(headers: &HeaderMap) -> Result<Self, QueryError> {
        let invalid =
            || QueryError::invalid_request("invalid or missing worker heartbeat metadata");
        let value = |key| {
            headers
                .get(key)
                .and_then(|value| value.to_str().ok())
                .ok_or_else(invalid)
        };
        let instance_id = Uuid::parse_str(value(INSTANCE_HEADER)?).map_err(|_| invalid())?;
        let task_slots = value(TASK_SLOTS_HEADER)?.parse().map_err(|_| invalid())?;
        let available_slots = value(AVAILABLE_SLOTS_HEADER)?
            .parse()
            .map_err(|_| invalid())?;
        if instance_id.is_nil() || task_slots == 0 || available_slots > task_slots {
            return Err(invalid());
        }
        Ok(Self {
            instance_id,
            task_slots,
            available_slots,
        })
    }

    pub fn insert_headers(&self, headers: &mut HeaderMap) {
        headers.insert(INSTANCE_HEADER, instance_header(self.instance_id));
        headers.insert(
            TASK_SLOTS_HEADER,
            self.task_slots.to_string().parse().expect("ASCII integer"),
        );
        headers.insert(
            AVAILABLE_SLOTS_HEADER,
            self.available_slots
                .to_string()
                .parse()
                .expect("ASCII integer"),
        );
    }
}

pub(crate) fn instance_header(instance: Uuid) -> HeaderValue {
    instance.to_string().parse().expect("ASCII UUID")
}

pub(crate) fn pin_worker_url(mut url: Url, instance: Uuid) -> Url {
    url.set_fragment(Some(&format!("{INSTANCE_FRAGMENT}{instance}")));
    url
}

/// A configured address has no process identity; discovery supplies it. No
/// arbitrary fragments may be stripped to bypass the pool's address allowlist.
pub(crate) fn split_worker_url(url: &Url) -> Result<(Url, Option<Uuid>), QueryError> {
    let instance = url
        .fragment()
        .map(|fragment| {
            fragment
                .strip_prefix(INSTANCE_FRAGMENT)
                .and_then(|value| Uuid::parse_str(value).ok())
                .filter(|value| !value.is_nil())
                .ok_or_else(|| QueryError::invalid_request("invalid worker instance in task URL"))
        })
        .transpose()?;
    let mut address = url.clone();
    address.set_fragment(None);
    Ok((address, instance))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_identity_or_capacity_is_not_a_heartbeat() {
        let mut headers = HeaderMap::new();
        assert!(WorkerHeartbeat::from_headers(&headers).is_err());
        let heartbeat = WorkerHeartbeat {
            instance_id: Uuid::new_v4(),
            task_slots: 4,
            available_slots: 0,
        };
        heartbeat.insert_headers(&mut headers);
        assert_eq!(WorkerHeartbeat::from_headers(&headers).unwrap(), heartbeat);
        for (key, value) in [
            (INSTANCE_HEADER, "not-an-instance"),
            (TASK_SLOTS_HEADER, "0"),
            (AVAILABLE_SLOTS_HEADER, "5"),
        ] {
            heartbeat.insert_headers(&mut headers);
            headers.insert(key, value.parse().unwrap());
            assert!(WorkerHeartbeat::from_headers(&headers).is_err());
        }
    }
}
