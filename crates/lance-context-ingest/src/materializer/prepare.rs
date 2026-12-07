//! Resolve an uncertain Prepare using its retained result or exact active plan.
use super::*;

impl Publisher {
    pub(crate) async fn record_preparation(&self, request: p::PrepareRequest) -> Result<()> {
        ensure!(
            request.authority == self.authority,
            "foreign preparation authority"
        );
        let mut first_attempt = true;
        loop {
            let response = self
                .ingress
                .client
                .request_routed(Request::Commit(Box::new(Command::Prepare(request.clone()))))
                .await;
            let (result, uncertain) = match response.map(|response| response.reply) {
                Ok(Reply::Commit(Outcome::Committed(applied))) => (Ok(applied), false),
                Ok(reply @ (Reply::Unknown | Reply::Commit(Outcome::Unknown))) => (
                    Err(anyhow::anyhow!(
                        "durable command outcome unknown; reconcile the original operation: {reply:?}"
                    )),
                    true,
                ),
                Ok(reply) => bail!("unexpected preparation reply: {reply:?}"),
                Err(error) => (Err(error), false),
            };
            match result {
                Ok(Applied::Publisher(p::Reply::Prepared { .. })) => return Ok(()),
                Ok(reply) => bail!("materialization result rejected: {reply:?}"),
                Err(error) => {
                    // state() validates owner, binding and incarnation. A missing
                    // result is not proof of failure: the original proposal can
                    // still commit. Only an unchanged active plan permits
                    // resubmission of the exact idempotent descriptor command.
                    // Explicit Unknown replies retain this operation just as
                    // Plan/Confirm do; other errors keep the one-retry boundary.
                    // Files and business mutations are never regenerated here.
                    match self.state().await {
                        Ok(view) => {
                            if let Some(prepared) = &view.progress.prepared {
                                if prepared.transaction == request.transaction
                                    && prepared.plan_index == request.plan_index
                                    && prepared.descriptors == request.descriptors
                                {
                                    return Ok(());
                                }
                            } else if (uncertain || first_attempt)
                                && view.progress.pending.as_ref().is_some_and(|pending| {
                                    pending.index == request.plan_index
                                        && pending.plan.transaction == request.transaction
                                })
                            {
                                first_attempt = false;
                                if uncertain {
                                    // Yield without releasing the caller's prepared
                                    // files or frozen generation. Dropping this
                                    // future cancels retries; each RPC stays bounded.
                                    tokio::time::sleep(Duration::from_millis(100)).await;
                                }
                                continue;
                            }
                            return Err(error).context("original preparation not confirmed");
                        }
                        Err(observation) => {
                            return Err(error).context(format!(
                                "original preparation observation failed: {observation:#}"
                            ));
                        }
                    }
                }
            }
        }
    }
}
