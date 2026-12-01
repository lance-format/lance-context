//! Rebuild demand must outlive a failed preparation or a replacement task.
//!
//! Coverage alone cannot rediscover this work: a compacted table can remain
//! logically covered while its indexes still need row-address remapping.
use super::*;

impl EtcdTaskStore {
    fn index_rebuild_key(&self, target: &str) -> String {
        format!("{}/index-rebuilds/{}", self.prefix, encode_segment(target))
    }
}

impl TaskStore {
    pub(crate) async fn pending_index_rebuild(&self, target: &str) -> lance::Result<bool> {
        Ok(!self
            .inner
            .client
            .clone()
            .get(self.inner.index_rebuild_key(target), None)
            .observed(Operation::TaskRead)
            .await
            .map_err(etcd_error("read index rebuild request"))?
            .kvs()
            .is_empty())
    }

    /// Persist dependent-task intent before preparation, and inherit it on
    /// dependency-free retries. The request has no lease or history TTL.
    /// Snapshots must neither consume nor satisfy ordinary rebuild demand.
    pub(crate) async fn begin_index_rebuild(
        &self,
        claim: &TaskClaim,
    ) -> lance::Result<Option<i64>> {
        if claim.task.kind != TaskKind::IndexId || claim.task.snapshot_tag.is_some() {
            return Ok(None);
        }
        let key = self.inner.index_rebuild_key(&claim.task.target);
        let mut operations = Vec::new();
        if !claim.task.depends_on.is_empty() {
            operations.push(TxnOp::put(key.as_str(), claim.task.id.as_str(), None));
        }
        operations.push(TxnOp::get(key.as_str(), None));
        let response = self
            .inner
            .client
            .clone()
            .txn(
                Txn::new()
                    .when([Compare::value(
                        claim.backend.claim_key.as_str(),
                        CompareOp::Equal,
                        claim.backend.token.as_str(),
                    )])
                    .and_then(operations),
            )
            .observed(Operation::TaskRead)
            .await
            .map_err(etcd_error("capture index rebuild request"))?;
        if !response.succeeded() {
            return Err(lance::Error::io("index rebuild task lost its claim"));
        }
        match response.op_responses().last() {
            Some(TxnOpResponse::Get(page)) => Ok(page.kvs().first().map(|kv| kv.mod_revision())),
            _ => Err(lance::Error::io("invalid index rebuild response")),
        }
    }

    /// A successful full build acknowledges only the request it captured.
    /// Losing the claim or observing newer demand must leave that demand alone.
    pub(crate) async fn complete_index_rebuild(
        &self,
        claim: &TaskClaim,
        revision: i64,
    ) -> lance::Result<()> {
        let key = self.inner.index_rebuild_key(&claim.task.target);
        self.inner
            .client
            .clone()
            .txn(
                Txn::new()
                    .when([
                        Compare::value(
                            claim.backend.claim_key.as_str(),
                            CompareOp::Equal,
                            claim.backend.token.as_str(),
                        ),
                        Compare::mod_revision(key.as_str(), CompareOp::Equal, revision),
                    ])
                    .and_then([TxnOp::delete(key, None)]),
            )
            .observed(Operation::TaskFinish)
            .await
            .map_err(etcd_error("complete index rebuild request"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    async fn fixture() -> (MasterConfig, TaskStore) {
        let mut config = MasterConfig::parse_from(["test"]);
        config.etcd.etcd_endpoints = std::env::var("ETCD_TEST_ENDPOINTS")
            .unwrap()
            .split(',')
            .map(str::to_owned)
            .collect();
        config.etcd.etcd_prefix = format!("/index-rebuild-tests/{}", generate_id());
        let store = TaskStore::open(&config).await.unwrap();
        (config, store)
    }

    async fn dependent_claim(store: &TaskStore) -> TaskClaim {
        let compact = store
            .enqueue(TaskKind::Compact, "table", vec![])
            .await
            .unwrap();
        let claim = store.claim_next().await.unwrap().unwrap();
        store.finish(claim, Ok("compacted".into())).await.unwrap();
        store
            .enqueue(TaskKind::IndexId, "table", vec![compact.id])
            .await
            .unwrap();
        store.claim_next().await.unwrap().unwrap()
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn failure_ledger_replacement_keeps_rebuild_after_task_history_is_removed() {
        let (config, store) = fixture().await;
        let claim = dependent_claim(&store).await;
        let revision = store.begin_index_rebuild(&claim).await.unwrap().unwrap();
        let source_id = claim.task.id.clone();
        let coordinator = store.merge_coordinator();
        coordinator
            .record_failure(
                &store.merge_claim(&claim),
                "table",
                "master:index_id",
                "temporary storage timeout",
            )
            .await
            .unwrap();
        store
            .finish(claim, Err("publication failed".into()))
            .await
            .unwrap();
        // The retry must not depend on retaining the old task or its dependency.
        store
            .inner
            .client
            .clone()
            .delete(store.inner.task_key(&source_id), None)
            .await
            .unwrap();
        let store = TaskStore::open(&config).await.unwrap();
        let observed = coordinator
            .failure_observation_page(None, 256)
            .await
            .unwrap()
            .0;
        let retry = store
            .enqueue_failure_recovery(TaskKind::IndexId, &observed[0])
            .await
            .unwrap()
            .unwrap();
        assert!(retry.depends_on.is_empty());
        let claim = store.claim_next().await.unwrap().unwrap();
        assert_eq!(claim.task.id, retry.id);
        assert_eq!(
            store.begin_index_rebuild(&claim).await.unwrap(),
            Some(revision)
        );
        store
            .complete_index_rebuild(&claim, revision)
            .await
            .unwrap();
        assert!(!store.pending_index_rebuild("table").await.unwrap());
        store.finish(claim, Ok("rebuilt".into())).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn stale_request_or_claim_cannot_clear_rebuild_demand() {
        let (_config, store) = fixture().await;
        let claim = dependent_claim(&store).await;
        let first = store.begin_index_rebuild(&claim).await.unwrap().unwrap();
        let newer = store.begin_index_rebuild(&claim).await.unwrap().unwrap();
        assert!(newer > first);
        store.complete_index_rebuild(&claim, first).await.unwrap();
        assert!(store.pending_index_rebuild("table").await.unwrap());
        store
            .inner
            .revoke_lease(claim.backend.lease_id)
            .await
            .unwrap();
        store.complete_index_rebuild(&claim, newer).await.unwrap();
        assert!(store.pending_index_rebuild("table").await.unwrap());
        assert!(store.begin_index_rebuild(&claim).await.is_err());
        drop(claim);
        let recovered = store.claim_next().await.unwrap().unwrap();
        let revision = store
            .begin_index_rebuild(&recovered)
            .await
            .unwrap()
            .unwrap();
        store
            .complete_index_rebuild(&recovered, revision)
            .await
            .unwrap();
        assert!(!store.pending_index_rebuild("table").await.unwrap());
        store.finish(recovered, Ok("rebuilt".into())).await.unwrap();
    }

    #[tokio::test]
    #[ignore = "requires ETCD_TEST_ENDPOINTS"]
    async fn retained_snapshot_leaves_ordinary_rebuild_pending() {
        let (_config, store) = fixture().await;
        let claim = dependent_claim(&store).await;
        let revision = store.begin_index_rebuild(&claim).await.unwrap().unwrap();
        store
            .finish(claim, Err("preparation failed".into()))
            .await
            .unwrap();
        store
            .enqueue_index_snapshot("table", "retained")
            .await
            .unwrap();
        let snapshot = store.claim_next().await.unwrap().unwrap();
        assert!(snapshot.task.snapshot_tag.is_some());
        assert_eq!(store.begin_index_rebuild(&snapshot).await.unwrap(), None);
        store.finish(snapshot, Ok("retained".into())).await.unwrap();
        store
            .enqueue(TaskKind::IndexId, "table", vec![])
            .await
            .unwrap();
        let retry = store.claim_next().await.unwrap().unwrap();
        assert_eq!(
            store.begin_index_rebuild(&retry).await.unwrap(),
            Some(revision)
        );
        store
            .complete_index_rebuild(&retry, revision)
            .await
            .unwrap();
        store.finish(retry, Ok("rebuilt".into())).await.unwrap();
    }
}
