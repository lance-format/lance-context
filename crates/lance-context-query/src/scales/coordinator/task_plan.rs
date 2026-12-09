//! Prepare only admitted attempts, and keep each encoded plan's query memory
//! reservation alive as long as any transport or execution-plan clone holds it.

use std::sync::Arc;

use bytes::Bytes;
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};
use datafusion_distributed::DistributedCodec;
use prost::Message;
use tokio::sync::{Semaphore, SemaphorePermit};

use super::super::exec::specialize_for_task;
use crate::codec::encode_plan;
use crate::error::{ErrorCode, QueryError};

#[derive(Debug)]
pub(super) struct AdmittedPlan<'a> {
    pub bytes: Bytes,
    pub partitions: usize,
    pub _slot: SemaphorePermit<'a>,
}

struct PlanBytes {
    bytes: Vec<u8>,
    // Field order frees the allocation before releasing its charge.
    _memory: MemoryReservation,
}

impl AsRef<[u8]> for PlanBytes {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

pub(super) async fn admit<'a>(
    slots: &'a Semaphore,
    plan: Arc<dyn ExecutionPlan>,
    task: usize,
    tasks: usize,
    context: &Arc<TaskContext>,
) -> Result<AdmittedPlan<'a>, QueryError> {
    let slot = slots
        .acquire()
        .await
        .map_err(|_| QueryError::new(ErrorCode::Internal, "the task slots were closed"))?;
    let plan = specialize_for_task(plan, task, tasks)?;
    let partitions = plan.output_partitioning().partition_count();
    let codec = DistributedCodec::new_combined_with_user(context.session_config());
    let node = encode_plan(plan, &codec)?;
    let size = node.encoded_len();
    let memory = MemoryConsumer::new("ScalesTaskPlanEncoding").register(context.memory_pool());
    memory.try_grow(size).map_err(QueryError::from)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).map_err(|error| {
        QueryError::new(
            ErrorCode::ResourcesExhausted,
            format!("cannot allocate a staged task plan: {error}"),
        )
    })?;
    memory
        .try_grow(bytes.capacity() - size)
        .map_err(QueryError::from)?;
    bytes.resize(size, 0);
    let mut output = bytes.as_mut_slice();
    node.encode(&mut output).map_err(|error| {
        QueryError::new(
            ErrorCode::Internal,
            format!("cannot encode a staged task plan: {error}"),
        )
    })?;
    if !output.is_empty() {
        return Err(QueryError::new(
            ErrorCode::Internal,
            "staged task plan size changed during encoding",
        ));
    }
    Ok(AdmittedPlan {
        bytes: Bytes::from_owner(PlanBytes {
            bytes,
            _memory: memory,
        }),
        partitions,
        _slot: slot,
    })
}

#[cfg(test)]
mod tests {
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use datafusion_proto::physical_plan::AsExecutionPlan;
    use datafusion_proto::protobuf::PhysicalPlanNode;

    use super::*;

    fn plan() -> Arc<dyn ExecutionPlan> {
        Arc::new(EmptyExec::new(Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]))))
    }

    fn context(limit: usize) -> Arc<TaskContext> {
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(limit)))
            .build_arc()
            .unwrap();
        SessionContext::new_with_config_rt(SessionConfig::new(), runtime).task_ctx()
    }

    fn encoded(context: &Arc<TaskContext>) -> Vec<u8> {
        let codec = DistributedCodec::new_combined_with_user(context.session_config());
        PhysicalPlanNode::try_from_physical_plan(plan(), &codec)
            .unwrap()
            .encode_to_vec()
    }

    #[tokio::test]
    async fn specialization_waits_for_a_slot_and_failure_releases_it() {
        let slots = Semaphore::new(1);
        let held = slots.acquire().await.unwrap();
        let context = context(0);
        // An invalid task fails specialization, but not while it is queued.
        let mut queued = Box::pin(admit(&slots, plan(), 1, 1, &context));
        assert!(futures::poll!(&mut queued).is_pending());
        assert_eq!(context.memory_pool().reserved(), 0);
        drop(held);
        let error = queued.await.unwrap_err();
        assert_eq!(error.code, ErrorCode::Internal);
        assert!(error.message.contains("task 1 of a stage of 1 tasks"));
        assert_eq!(slots.available_permits(), 1);
    }

    #[tokio::test]
    async fn unchanged_plan_bytes_and_clones_keep_the_memory_reservation() {
        let context = context(1024 * 1024);
        let expected = encoded(&context);
        let slots = Semaphore::new(1);
        let admitted = admit(&slots, plan(), 0, 1, &context).await.unwrap();
        assert_eq!(admitted.bytes.as_ref(), expected);
        assert_eq!(admitted.partitions, 1);
        assert_eq!(slots.available_permits(), 0);
        assert_eq!(context.memory_pool().reserved(), expected.len());
        let transport = admitted.bytes.clone();
        drop(admitted);
        assert_eq!(slots.available_permits(), 1);
        assert_eq!(context.memory_pool().reserved(), expected.len());
        drop(transport);
        assert_eq!(context.memory_pool().reserved(), 0);
    }

    #[tokio::test]
    async fn a_single_slot_runs_many_waiting_plans_with_one_buffer_budget() {
        let bytes = encoded(&context(1024 * 1024)).len();
        let context = context(bytes);
        let slots = Semaphore::new(1);
        let work = (0..32).map(|task| {
            let context = &context;
            let slots = &slots;
            async move {
                let admitted = admit(slots, plan(), task, 32, context).await.unwrap();
                tokio::task::yield_now().await;
                assert_eq!(context.memory_pool().reserved(), bytes);
                assert_eq!(slots.available_permits(), 0);
                drop(admitted);
            }
        });
        futures::future::join_all(work).await;
        assert_eq!(context.memory_pool().reserved(), 0);
        assert_eq!(slots.available_permits(), 1);
    }

    #[tokio::test]
    async fn refused_plan_memory_releases_the_slot_and_reservation() {
        let bytes = encoded(&context(1024 * 1024)).len();
        let slots = Semaphore::new(1);
        for limit in [0, bytes - 1] {
            let context = context(limit);
            let error = admit(&slots, plan(), 0, 1, &context).await.unwrap_err();
            assert_eq!(error.code, ErrorCode::ResourcesExhausted);
            assert_eq!(context.memory_pool().reserved(), 0);
            assert_eq!(slots.available_permits(), 1);
        }
        drop(admit(&slots, plan(), 0, 1, &context(bytes)).await.unwrap());
        assert_eq!(slots.available_permits(), 1);
    }

    #[tokio::test]
    async fn cancelling_queued_preparation_leaves_the_slot_reusable() {
        let context = context(1024 * 1024);
        let slots = Semaphore::new(1);
        let active = admit(&slots, plan(), 0, 1, &context).await.unwrap();
        let reserved = context.memory_pool().reserved();
        let mut queued = Box::pin(admit(&slots, plan(), 0, 1, &context));
        assert!(futures::poll!(&mut queued).is_pending());
        assert_eq!(context.memory_pool().reserved(), reserved);
        drop(queued);
        drop(active);
        assert_eq!(context.memory_pool().reserved(), 0);
        drop(admit(&slots, plan(), 0, 1, &context).await.unwrap());
        assert_eq!(context.memory_pool().reserved(), 0);
        assert_eq!(slots.available_permits(), 1);
    }
}
