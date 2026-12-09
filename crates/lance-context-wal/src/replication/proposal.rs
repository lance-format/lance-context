use super::{state, Limits};
use crate::{
    placement::Layout,
    record::{Batch, RecordKind},
};
use anyhow::Result;

/// The existing data-lane head owns these immutable bytes and metadata across
/// a capacity deferral. No caller can replace them or supply validation state.
pub(super) struct RetainedBatch {
    batch: Batch,
    validated_request: Option<(u64, u64)>,
}

impl RetainedBatch {
    pub(super) fn new(batch: Batch) -> Self {
        Self {
            batch,
            validated_request: None,
        }
    }

    pub(super) fn body_len(&self) -> usize {
        self.batch.body.len()
    }

    pub(super) fn validate(
        &mut self,
        layout: &Layout,
        group: u64,
        limits: &Limits,
        request: u64,
    ) -> Result<Batch> {
        // A successful retry still rechecks placement and length. Only the
        // digest of this unchanged Data body is reusable for the same request.
        state::validate_meta(
            layout,
            group,
            limits,
            &self.batch.meta,
            &self.batch.body,
            self.validated_request != Some((group, request)),
        )?;
        if self.batch.meta.kind == RecordKind::Data {
            self.validated_request = Some((group, request));
        }
        Ok(self.batch.clone())
    }
}
