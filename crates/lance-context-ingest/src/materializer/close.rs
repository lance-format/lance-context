//! Resolve a source closure, with one exact resubmission after an unknown result.
use super::*;

impl Publisher {
    pub(crate) async fn close_source(
        &self,
        permit: source::ClosurePermit,
    ) -> Result<source::ClosedProof> {
        let expected = permit.closure().clone();
        for attempt in 0..2 {
            let result = commit(&self.ingress.client, Command::Close(permit.clone())).await;
            if let Ok(reply) = &result {
                if !matches!(reply, Applied::Source(source::Reply::Closed { .. })) {
                    // Name the violated boundary: compare the rejected closure
                    // with the group's last durable closure for this table.
                    let observed = query(
                        &self.ingress,
                        expected.group,
                        query::Query::ClosedProof {
                            table: self.authority.table,
                        },
                    )
                    .await;
                    let previous = match &observed {
                        Ok(query::Value::ClosedProof(Some(proof))) => {
                            let c = proof.closed().permit.closure();
                            serde_json::json!({
                                "plan_index": c.plan_index, "after": c.after,
                                "through": c.through, "version": c.version,
                                "incarnation": c.incarnation.to_string(),
                                "published_index": c.published_index,
                            })
                        }
                        Ok(query::Value::ClosedProof(None)) => serde_json::json!(null),
                        Ok(_) => serde_json::json!("unexpected"),
                        Err(error) => serde_json::json!(format!("query failed: {error:#}")),
                    };
                    eprintln!(
                        "{}",
                        serde_json::json!({
                            "operation": "source_closure_rejected",
                            "level": "WARN",
                            "reply": format!("{reply:?}"),
                            "table": expected.table.to_string(),
                            "group": expected.group,
                            "expected": {
                                "plan_index": expected.plan_index, "after": expected.after,
                                "through": expected.through, "version": expected.version,
                                "incarnation": expected.incarnation.to_string(),
                                "published_index": expected.published_index,
                            },
                            "previous": previous,
                        })
                    );
                    // Proven WAL closure gap, read from the same quorum query:
                    // same incarnation, strictly older plan/version, and the
                    // catalog-selected `after` lies beyond the WAL's last
                    // `through`. Recover at once with the exact pin; no
                    // in-memory retry counter (the Publisher is rebuilt on
                    // every restart, so a counter would never reach a bound).
                    let gap = matches!(
                        reply,
                        Applied::Source(source::Reply::Rejected(source::Rejection::Prefix))
                    ) && match &observed {
                        Ok(query::Value::ClosedProof(Some(proof))) => {
                            let old = proof.closed().permit.closure();
                            old.incarnation == expected.incarnation
                                && old.version < expected.version
                                && old.plan_index < expected.plan_index
                                && expected.after > old.through
                        }
                        _ => false,
                    };
                    if gap {
                        let recovered = self.recover_closure(permit, 1).await;
                        super::pipeline_metrics::close_outcome(
                            self.authority.table,
                            if recovered.is_ok() { "close.recovered" } else { "close.recover_failed" },
                        );
                        return recovered;
                    }
                    super::pipeline_metrics::close_outcome(self.authority.table, "close.rejected");
                    bail!("source closure rejected: {reply:?}");
                }
            }
            // A timeout or lost response says nothing about whether Close committed.
            // A missing first closure or the exact preceding source boundary may
            // mean the command never committed. Neither is a successful closure.
            // Only a freshly confirmed, unchanged catalog permit allows one more
            // submission of the original idempotent command, under the same owner.
            let resume = attempt == 0 && result.is_err();
            let observed: Result<Option<source::ClosedProof>> = async {
                if result.is_err() {
                    // A source proof is not publisher authority. Preserve the same
                    // ownership and incarnation checks used for unknown Advance.
                    self.state().await?;
                }
                let query::Value::ClosedProof(proof) = query(
                    &self.ingress,
                    expected.group,
                    query::Query::ClosedProof {
                        table: self.authority.table,
                    },
                )
                .await?
                else {
                    bail!("invalid source closure observation");
                };
                if let Some(proof) = proof {
                    let closed = proof.closed().permit.closure();
                    ensure!(
                        proof.source_cut().group == expected.group,
                        "foreign source closure proof group"
                    );
                    if closed == &expected {
                        return Ok(Some(*proof));
                    }
                    ensure!(
                        resume
                            && closed.table == expected.table
                            && closed.incarnation == expected.incarnation
                            && closed.group == expected.group
                            && closed.through == expected.after
                            && closed.plan_index < expected.plan_index
                            && closed.version < expected.version
                            && closed.published_index < expected.published_index,
                        "foreign source closure proof: expected {expected:?}, observed {closed:?}"
                    );
                } else {
                    ensure!(
                        resume && expected.after == 0,
                        "source closure proof unavailable"
                    );
                }
                let query::Value::ClosePermit(Some(current)) = query(
                    &self.ingress,
                    self.authority.group,
                    query::Query::ClosePermit {
                        table: expected.table,
                        transaction: expected.transaction,
                        plan_index: expected.plan_index,
                        source_group: expected.group,
                    },
                )
                .await?
                else {
                    bail!("original source closure authorization unavailable");
                };
                ensure!(
                    current.closure() == &expected,
                    "original source closure authorization changed"
                );
                self.state().await?;
                Ok(None)
            }
            .await;
            if result.is_err() {
                super::pipeline_metrics::close_outcome(self.authority.table, "close.unknown");
            }
            match (result, observed) {
                (_, Ok(Some(proof))) => {
                    super::pipeline_metrics::close_outcome(self.authority.table, "close.closed");
                    return Ok(proof);
                }
                (_, Ok(None)) => continue,
                (Err(error), Err(observation)) => {
                    return Err(error).context(format!(
                        "original source closure not confirmed: {observation:#}"
                    ))
                }
                (_, Err(error)) => return Err(error),
            }
        }
        unreachable!("only the first unknown closure can be resubmitted")
    }

    /// On a proven WAL closure gap, submit the same catalog-signed
    /// permit as a forced closure (WAL `Recover`): the source group closes the
    /// catalog-published range without prefix continuity, so the unchanged
    /// `AdvancePublication` can complete. Data in a WAL/catalog gap is retired
    /// unpublished, overlaps are re-applied; both are logged by the voter and
    /// here, so lost ranges can be repaired.
    async fn recover_closure(
        &self,
        permit: source::ClosurePermit,
        rejections: u32,
    ) -> Result<source::ClosedProof> {
        let expected = permit.closure().clone();
        // Recovery must still come from the current owner.
        self.state().await?;
        let previous = match query(
            &self.ingress,
            expected.group,
            query::Query::ClosedProof {
                table: self.authority.table,
            },
        )
        .await
        {
            Ok(query::Value::ClosedProof(Some(proof))) => {
                let c = proof.closed().permit.closure();
                serde_json::json!({
                    "plan_index": c.plan_index, "transaction": c.transaction.to_string(),
                    "after": c.after, "through": c.through, "version": c.version,
                    "incarnation": c.incarnation.to_string(),
                    "published_index": c.published_index,
                })
            }
            Ok(query::Value::ClosedProof(None)) => serde_json::json!(null),
            Ok(_) => serde_json::json!("unexpected"),
            Err(error) => serde_json::json!(format!("query failed: {error:#}")),
        };
        let fields = serde_json::json!({
            "table": expected.table.to_string(),
            "group": expected.group,
            "prefix_rejections": rejections,
            "expected": {
                "plan_index": expected.plan_index,
                "transaction": expected.transaction.to_string(),
                "after": expected.after, "through": expected.through,
                "version": expected.version,
                "incarnation": expected.incarnation.to_string(),
                "published_index": expected.published_index,
            },
            "previous": previous,
        });
        let mut result = commit(&self.ingress.client, Command::RecoverClose(permit.clone())).await;
        if matches!(
            result,
            Ok(Applied::Source(source::Reply::Rejected(source::Rejection::Pending)))
        ) {
            // The source pin was lost with the closure (or never landed): pin
            // the exact catalog selection again (the WAL admits a forward gap
            // after its last closure), then retry the recovery once.
            let pinned: Result<()> = async {
                let query::Value::Pin(Some(pin)) = query(
                    &self.ingress,
                    self.authority.group,
                    query::Query::Pin {
                        table: expected.table,
                        transaction: expected.transaction,
                        plan_index: expected.plan_index,
                        source_group: expected.group,
                    },
                )
                .await?
                else {
                    bail!("source pin authorization unavailable");
                };
                self.pin_source(*pin).await
            }
            .await;
            eprintln!(
                "{}",
                serde_json::json!({
                    "operation": "source_closure_repin",
                    "level": "WARN",
                    "table": expected.table.to_string(),
                    "group": expected.group,
                    "plan_index": expected.plan_index,
                    "result": match &pinned { Ok(()) => "pinned".to_string(), Err(e) => format!("error: {e:#}") },
                })
            );
            super::pipeline_metrics::close_outcome(
                self.authority.table,
                if pinned.is_ok() { "close.repin_ok" } else { "close.repin_failed" },
            );
            if pinned.is_ok() {
                result = commit(&self.ingress.client, Command::RecoverClose(permit)).await;
            }
        }
        eprintln!(
            "{}",
            serde_json::json!({
                "operation": "source_closure_recovery",
                "level": "WARN",
                "result": match &result {
                    Ok(reply) => format!("{reply:?}"),
                    Err(error) => format!("error: {error:#}"),
                },
                "fields": fields,
            })
        );
        // Whatever the reply, the durable outcome is read back as a proof.
        let query::Value::ClosedProof(Some(proof)) = query(
            &self.ingress,
            expected.group,
            query::Query::ClosedProof {
                table: self.authority.table,
            },
        )
        .await?
        else {
            bail!("recovered source closure proof unavailable");
        };
        ensure!(
            proof.source_cut().group == expected.group
                && proof.closed().permit.closure() == &expected,
            "source closure recovery not applied: {:?}",
            result.map(|r| format!("{r:?}"))
        );
        Ok(*proof)
    }
}
