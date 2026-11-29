//! Resolve an uncertain Prepare using its retained result or exact active plan.
use super::*;

impl Publisher {
    pub(crate) async fn record_preparation(&self, request: p::PrepareRequest) -> Result<()> {
        ensure!(
            request.authority == self.authority,
            "foreign preparation authority"
        );
        for attempt in 0..2 {
            let response = self
                .ingress
                .client
                .request_routed(Request::Commit(Box::new(Command::Prepare(request.clone()))))
                .await;
            let error = match response.map(|response| response.reply) {
                Ok(Reply::Commit(Outcome::Committed(Applied::Publisher(p::Reply::Prepared {
                    ..
                })))) => return Ok(()),
                Ok(Reply::Unknown | Reply::Commit(Outcome::Unknown)) => {
                    anyhow::anyhow!(
                        "durable command outcome unknown; reconcile the original operation"
                    )
                }
                Ok(reply) => bail!("materialization result rejected: {reply:?}"),
                Err(error) if transport::uncertain(&error) => error,
                Err(error) => return Err(error),
            };
            // Keep the original descriptors and frozen generation while the
            // quorum observation is unavailable. state() fences the old owner
            // before it can accept the outcome or resubmit.
            let view = loop {
                match self.state().await {
                    Err(error) if transport::uncertain(&error) => {
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                    Ok(view) => break view,
                    Err(observation) => {
                        return Err(error).context(format!(
                            "original preparation observation failed: {observation:#}"
                        ));
                    }
                }
            };
            if let Some(prepared) = &view.progress.prepared {
                if prepared.transaction == request.transaction
                    && prepared.plan_index == request.plan_index
                    && prepared.descriptors == request.descriptors
                {
                    return Ok(());
                }
            } else if attempt == 0
                && view.progress.pending.as_ref().is_some_and(|pending| {
                    pending.index == request.plan_index
                        && pending.plan.transaction == request.transaction
                })
            {
                // A missing result does not prove failure. Only the exact
                // still-pending plan permits this idempotent resubmission.
                continue;
            }
            return Err(error).context("original preparation not confirmed");
        }
        unreachable!("only the first uncertain submission may be repeated")
    }
}
