//! The lifecycle metadata around DFD's pinned worker protocol. DFD carries
//! worker URLs verbatim in plans; their fragments identify the selected
//! process. Connections go to the configured network address, and are cached
//! by process: a pinned URL's channel is never another process's.

use tonic::codegen::http::{HeaderMap, HeaderValue};
use url::Url;
use uuid::Uuid;

use crate::error::QueryError;
use crate::resources::CpuShare;

pub(crate) const INSTANCE_HEADER: &str = "x-lance-query-instance";
pub(crate) const MEMBERSHIP_HEADER: &str = "x-lance-query-membership";
pub(crate) const PROTOCOL_HEADER: &str = "x-lance-query-protocol";
const TASK_SLOTS_HEADER: &str = "x-lance-query-task-slots";
const AVAILABLE_SLOTS_HEADER: &str = "x-lance-query-available-slots";
/// Optional: the CPUs a member can use and the host and CPU pool it shares
/// them through ([`CpuShare`]'s form). Absent or malformed, the member is
/// priced as a reference node of its own; it stays a valid heartbeat.
const CPUS_HEADER: &str = "x-lance-query-cpus";
const INSTANCE_FRAGMENT: &str = "lance-worker=";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorkerHeartbeat {
    pub instance_id: Uuid,
    pub task_slots: usize,
    pub available_slots: usize,
    pub cpus: Option<CpuShare>,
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
        let cpus = headers
            .get(CPUS_HEADER)
            .and_then(|value| value.to_str().ok())
            .and_then(CpuShare::parse);
        Ok(Self {
            instance_id,
            task_slots,
            available_slots,
            cpus,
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
        match self.cpus {
            Some(cpus) => {
                headers.insert(
                    CPUS_HEADER,
                    cpus.to_string().parse().expect("ASCII CPU report"),
                );
            }
            None => {
                headers.remove(CPUS_HEADER);
            }
        }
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
            cpus: None,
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

    #[test]
    fn a_cpu_report_is_optional_and_a_malformed_one_is_ignored() {
        let cpus = CpuShare::parse(
            "millicpus=15000;host=0123456789abcdef/96000;pool=000000000000002a/15000",
        )
        .unwrap();
        let mut heartbeat = WorkerHeartbeat {
            instance_id: Uuid::new_v4(),
            task_slots: 4,
            available_slots: 2,
            cpus: Some(cpus),
        };
        let mut headers = HeaderMap::new();
        heartbeat.insert_headers(&mut headers);
        assert_eq!(WorkerHeartbeat::from_headers(&headers).unwrap(), heartbeat);
        // A member that reports nothing, or something malformed, is still a
        // valid heartbeat, priced as before.
        headers.insert(CPUS_HEADER, "millicpus=0".parse().unwrap());
        heartbeat.cpus = None;
        assert_eq!(WorkerHeartbeat::from_headers(&headers).unwrap(), heartbeat);
        heartbeat.insert_headers(&mut headers);
        assert!(headers.get(CPUS_HEADER).is_none());
        assert_eq!(WorkerHeartbeat::from_headers(&headers).unwrap(), heartbeat);
    }
}
