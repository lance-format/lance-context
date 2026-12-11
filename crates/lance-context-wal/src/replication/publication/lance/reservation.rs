//! Resolve an uncertain reservation without uploading another manifest.
use super::*;

impl ManagedManifest {
    pub(super) async fn reserve(
        &self,
        scope: &ManifestCommit,
        object: ManifestObject,
    ) -> ::lance::Result<Arc<ManifestRecord>> {
        let request = scope.request(object);
        let mut diagnostic = diagnostics::ReservationFailure::new(&request);
        self.reserve_observed(&request, &mut diagnostic)
            .await
            .map_err(|cause| {
                diagnostic.cause = Some(cause);
                ::lance::Error::io_source(Box::new(diagnostic))
            })
    }

    async fn reserve_observed(
        &self,
        request: &ReserveManifest,
        diagnostic: &mut ReservationFailure,
    ) -> ::lance::Result<Arc<ManifestRecord>> {
        let first = self.catalog.reserve_manifest(request.clone()).await;
        diagnostic.first = diagnostics::reserve_outcome(&first);
        match &first {
            Ok(Outcome::Committed(Applied::Publisher(super::super::Reply::ManifestReserved(
                record,
            )))) => return self.reserved(request, record.clone()),
            Ok(Outcome::Unknown) | Err(_) => {}
            _ => return Err(error(format!("manifest reservation refused: {first:?}"))),
        }

        // A missing result is not a rejected reservation. Read the same fixed
        // target at a validated quorum cut before considering resubmission.
        if let Some(record) = self
            .read_observed(Some(request.target), Some(&mut diagnostic.first_read))
            .await?
        {
            return self.reserved(request, record);
        }

        // The catalog checks authority, predecessor and prepared descriptors
        // atomically. Every attempt carries exactly the same immutable object;
        // whichever commits first selects it, and the others are idempotent.
        loop {
            // Keep the first exchange and the latest retry in the retained
            // diagnostic. A missing read means this retry did not read yet.
            diagnostic.second_read = serde_json::Value::Null;
            let second = self.catalog.reserve_manifest(request.clone()).await;
            diagnostic.second = diagnostics::reserve_outcome(&second);
            if let Ok(Outcome::Committed(Applied::Publisher(super::super::Reply::ManifestReserved(
                record,
            )))) = &second
            {
                return self.reserved(request, record.clone());
            }
            // Even an explicit rejection of a later attempt cannot undo the
            // first unknown outcome. Resolve that original reservation again.
            if let Some(record) = self
                .read_observed(Some(request.target), Some(&mut diagnostic.second_read))
                .await?
            {
                return self.reserved(request, record);
            }
            #[cfg(feature = "peer-transport")]
            if explicit_unknown(&second) {
                // A validated absent target plus explicit Unknown is still
                // unresolved. Retry only this request, retaining its uploaded
                // object; the catalog rechecks authority and prepared identity.
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                continue;
            }
            return Err(error(format!(
                "manifest reservation outcome unknown; retain original publication: first={first:?}; second={second:?}"
            )));
        }
    }

    fn reserved(
        &self,
        request: &ReserveManifest,
        record: Arc<ManifestRecord>,
    ) -> ::lance::Result<Arc<ManifestRecord>> {
        self.validate_record(&record).map_err(error)?;
        if record.version != request.target
            || record.transaction != request.transaction
            || record.plan_index != request.plan_index
            || record.prepared_index != request.prepared_index
            || record.descriptor_digest != request.descriptor_digest
            || record.object != request.object
            || record.index <= record.prepared_index
        {
            return Err(error(
                "manifest reservation returned a different publication",
            ));
        }
        Ok(record)
    }
}

#[cfg(feature = "peer-transport")]
fn explicit_unknown(result: &Result<Outcome>) -> bool {
    match result {
        Ok(Outcome::Unknown) => true,
        Err(error) => error.chain().any(|cause| {
            cause
                .downcast_ref::<UnexpectedCatalogReply>()
                .is_some_and(|reply| {
                    reply.operation == "manifest reservation outcome unknown"
                        && reply.variant == "unknown"
                })
        }),
        _ => false,
    }
}
