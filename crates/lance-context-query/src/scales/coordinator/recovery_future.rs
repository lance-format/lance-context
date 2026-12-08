//! Admit each retained recovery frame before boxing or polling its work.

use std::fmt;
use std::future::Future;
use std::mem::size_of;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use futures::future::BoxFuture;
use futures::FutureExt;

use crate::error::{ErrorCode, QueryError};

pub(super) struct AdmittedFuture<'a, T> {
    future: BoxFuture<'a, T>,
    // Drop the future and all captured state before releasing the reservation.
    _memory: MemoryReservation,
}

impl<T> fmt::Debug for AdmittedFuture<'_, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AdmittedFuture")
            .finish_non_exhaustive()
    }
}

impl<T> Future for AdmittedFuture<'_, T> {
    type Output = T;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<T> {
        self.get_mut().future.as_mut().poll(context)
    }
}

pub(super) fn admit<'a, F>(
    future: F,
    pool: &Arc<dyn MemoryPool>,
) -> Result<AdmittedFuture<'a, F::Output>, QueryError>
where
    F: Future + Send + 'a,
{
    // The opaque future includes its inline locals and suspended await state.
    // Separately owned buffers keep their existing reservations. Accounting
    // the wrapper as well is conservative when it lives in an admitted parent.
    let bytes = size_of::<F>()
        .checked_add(size_of::<AdmittedFuture<'a, F::Output>>())
        .ok_or_else(|| {
            QueryError::new(
                ErrorCode::ResourcesExhausted,
                "recovery future size overflow",
            )
        })?;
    let memory = MemoryConsumer::new("ScalesRecoveryFuture").register(pool);
    memory.try_grow(bytes).map_err(QueryError::from)?;
    Ok(AdmittedFuture {
        future: future.boxed(),
        _memory: memory,
    })
}

#[cfg(test)]
mod tests;
