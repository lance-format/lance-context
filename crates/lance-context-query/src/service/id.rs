//! Query ids: which node and process instance own a query.
//!
//! An id has the form `<node>.<instance>.<token>`. `node` is the stable node
//! name that the pool's membership maps to an address; `instance` changes
//! every time the process starts, so a handle issued before a restart is
//! recognized as belonging to a lost owner instead of being looked up (or
//! re-executed) in the new process; `token` is 128 random bits, so ids cannot
//! be guessed.

use std::fmt;

use crate::error::{ErrorCode, QueryError};

const INSTANCE_LEN: usize = 12;
const TOKEN_LEN: usize = 32;
const MAX_NODE_LEN: usize = 63;

/// Validate a node name: 1 to 63 ASCII letters, digits, `.`, `_` or `-`.
pub fn validate_node_id(node: &str) -> Result<(), QueryError> {
    let valid = !node.is_empty()
        && node.len() <= MAX_NODE_LEN
        && node
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
    if valid {
        Ok(())
    } else {
        Err(QueryError::invalid_request(format!(
            "invalid node id {node:?}: use 1 to {MAX_NODE_LEN} ASCII letters, digits, '.', '_' or '-'"
        )))
    }
}

/// A new random process instance id.
pub fn new_instance_id() -> String {
    let mut id = uuid::Uuid::new_v4().simple().to_string();
    id.truncate(INSTANCE_LEN);
    id
}

/// A parsed query id.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct QueryId {
    node: String,
    instance: String,
    token: String,
}

impl QueryId {
    /// A new id owned by `node`/`instance`.
    pub fn new(node: &str, instance: &str) -> Self {
        Self {
            node: node.to_string(),
            instance: instance.to_string(),
            token: uuid::Uuid::new_v4().simple().to_string(),
        }
    }

    /// Parse an id received from a client.
    pub fn parse(text: &str) -> Result<Self, QueryError> {
        let malformed = || {
            QueryError::new(
                ErrorCode::QueryNotFound,
                format!("malformed query id {text:?}"),
            )
        };
        let (rest, token) = text.rsplit_once('.').ok_or_else(malformed)?;
        let (node, instance) = rest.rsplit_once('.').ok_or_else(malformed)?;
        let hex = |s: &str, len: usize| {
            s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        };
        if !hex(token, TOKEN_LEN) || !hex(instance, INSTANCE_LEN) || validate_node_id(node).is_err()
        {
            return Err(malformed());
        }
        Ok(Self {
            node: node.to_string(),
            instance: instance.to_string(),
            token: token.to_string(),
        })
    }

    pub fn node(&self) -> &str {
        &self.node
    }

    pub fn instance(&self) -> &str {
        &self.instance
    }

    pub fn token(&self) -> &str {
        &self.token
    }
}

impl fmt::Display for QueryId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.node, self.instance, self.token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_round_trip_and_reject_malformed_text() {
        let instance = new_instance_id();
        let id = QueryId::new("node-a.pool_1", &instance);
        let parsed = QueryId::parse(&id.to_string()).unwrap();
        assert_eq!(parsed, id);
        assert_eq!(parsed.node(), "node-a.pool_1");
        assert_eq!(parsed.instance(), instance);

        for bad in [
            "",
            "abc",
            "node.instance.token",
            &format!("node.{instance}.{}", "x".repeat(32)),
            &format!(".{instance}.{}", "a".repeat(32)),
            &format!("no de.{instance}.{}", "a".repeat(32)),
            &format!("node.{}.{}", "A".repeat(12), "a".repeat(32)),
        ] {
            let error = QueryId::parse(bad).unwrap_err();
            assert_eq!(error.code, ErrorCode::QueryNotFound, "{bad:?}");
        }
        assert!(validate_node_id("pod-7d9f8.ns").is_ok());
        assert!(validate_node_id("a/b").is_err());
        assert!(validate_node_id(&"n".repeat(64)).is_err());
    }
}
