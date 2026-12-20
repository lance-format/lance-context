use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, BooleanArray, StringArray, UInt64Array};
use datafusion::arrow::datatypes::Schema;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
use datafusion::physical_expr::Partitioning;
use lance::io::ObjectStoreRegistry;

use crate::scales::exec::{written_output_with_memory, written_schema};
use crate::scales::{ExchangeKind, MaterializedReadExec, ScalesRuntime};

use super::*;

fn pool(limit: usize) -> Arc<dyn MemoryPool> {
    Arc::new(GreedyMemoryPool::new(limit))
}

fn report(path: &str) -> RecordBatch {
    let index = serde_json::to_string(&PartitionIndex {
        path: format!("{path}.index"),
        bytes: (crate::scales::indexed::HEADER_BYTES + crate::scales::indexed::ENTRY_BYTES) as u64,
        sha256: [17; 32],
        data_bytes: 8,
        partition: 0,
        partitions: 1,
    })
    .unwrap();
    let columns: Vec<ArrayRef> = vec![
        Arc::new(UInt64Array::from(vec![0])),
        Arc::new(StringArray::from(vec![path])),
        Arc::new(UInt64Array::from(vec![8])),
        Arc::new(UInt64Array::from(vec![1])),
        Arc::new(UInt64Array::from(vec![1])),
        Arc::new(StringArray::from(vec![Some(index.as_str())])),
        Arc::new(UInt64Array::from(vec![None::<u64>])),
        Arc::new(UInt64Array::from(vec![None::<u64>])),
        Arc::new(BooleanArray::from(vec![false])),
        Arc::new(StringArray::from(vec![None::<&str>])),
    ];
    RecordBatch::try_new(written_schema(), columns).unwrap()
}

fn task(task: usize, attempt: u32, path: &str, budget: &MetadataBudget) -> TaskOutput {
    let mut memory = budget.allocation();
    let report = written_output_with_memory(&[report(path)], &mut memory).unwrap();
    TaskOutput::new(task, attempt, "http://worker:1234", report, memory).unwrap()
}

#[test]
fn report_parser_refuses_metadata_that_exceeds_the_query_budget() {
    let pool = pool(512);
    let budget = MetadataBudget::new(&pool).unwrap();
    let before = pool.reserved();
    let mut memory = budget.allocation();
    let error = match written_output_with_memory(&[report(&"p".repeat(4096))], &mut memory) {
        Ok(_) => panic!("the report metadata must enter the query budget"),
        Err(error) => error,
    };
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    drop(memory);
    assert_eq!(pool.reserved(), before);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn constructed_manifest_readers_keep_the_metadata_reservation() {
    let pool = pool(64 * 1024);
    let budget = MetadataBudget::new(&pool).unwrap();
    let mut outputs = TaskOutputs::new(1, &budget).unwrap();
    outputs
        .insert(0, task(0, 1, "data.arrow", &budget))
        .unwrap();
    let manifest = outputs.fresh("query", 3).unwrap();
    let expected = serde_json::to_value(&*manifest).unwrap();
    let reader = MaterializedReadExec::decoded_input(
        ExchangeKind::Coalesce,
        "memory://outputs".into(),
        manifest.clone(),
        Arc::new(Schema::empty()),
        Partitioning::UnknownPartitioning(1),
        Arc::new(ScalesRuntime::new(
            Arc::new(ObjectStoreRegistry::default()),
            None,
        )),
    );
    drop(budget);
    let charged = pool.reserved();
    assert!(charged > 0);
    let retained = manifest.clone();
    drop(manifest);
    drop(retained);
    assert_eq!(pool.reserved(), charged);
    assert_eq!(serde_json::to_value(reader.input()).unwrap(), expected);
    drop(reader);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn recomputation_replaces_only_selected_tasks_and_preserves_old_readers() {
    let pool = pool(128 * 1024);
    let budget = MetadataBudget::new(&pool).unwrap();
    let mut outputs = TaskOutputs::new(2, &budget).unwrap();
    outputs
        .insert(0, task(0, 1, "first.arrow", &budget))
        .unwrap();
    outputs
        .insert(1, task(1, 1, "second.arrow", &budget))
        .unwrap();
    let previous = outputs.fresh("query", 3).unwrap();
    let expected = (*previous).clone();
    drop(budget);
    let old_charge = pool.reserved();

    let budget = MetadataBudget::new(&pool).unwrap();
    let mut outputs = TaskOutputs::new(2, &budget).unwrap();
    outputs
        .insert(1, task(1, 2, "replacement.arrow", &budget))
        .unwrap();
    let updated = outputs.recomputed(&previous).unwrap();
    drop(budget);
    assert_eq!(updated.generation, previous.generation + 1);
    assert_eq!(updated.query, previous.query);
    assert_eq!(updated.tasks[0], previous.tasks[0]);
    assert_eq!(updated.tasks[1].attempt, 2);
    assert_eq!(updated.tasks[1].partitions[0].path, "replacement.arrow");
    assert_eq!(*previous, expected);
    assert!(pool.reserved() > old_charge);
    drop(previous);
    assert!(pool.reserved() > 0);
    assert_eq!(updated.tasks[0], expected.tasks[0]);
    drop(updated);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn recomputation_refusal_leaves_the_committed_generation_intact() {
    const LIMIT: usize = 128 * 1024;
    let pool = pool(LIMIT);
    let budget = MetadataBudget::new(&pool).unwrap();
    let mut outputs = TaskOutputs::new(2, &budget).unwrap();
    outputs
        .insert(0, task(0, 1, &"p".repeat(8192), &budget))
        .unwrap();
    outputs
        .insert(1, task(1, 1, "second.arrow", &budget))
        .unwrap();
    let previous = outputs.fresh("query", 3).unwrap();
    let expected = serde_json::to_value(&*previous).unwrap();
    drop(budget);
    let before = pool.reserved();

    let budget = MetadataBudget::new(&pool).unwrap();
    let mut outputs = TaskOutputs::new(2, &budget).unwrap();
    outputs
        .insert(1, task(1, 2, "replacement.arrow", &budget))
        .unwrap();
    let other = MemoryConsumer::new("OtherQueryWork").register(&pool);
    other.try_grow(LIMIT - pool.reserved() - 1024).unwrap();
    let error = outputs.recomputed(&previous).unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert_eq!(serde_json::to_value(&*previous).unwrap(), expected);
    drop(other);
    drop(budget);
    assert_eq!(pool.reserved(), before);
    drop(previous);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn discarded_completed_tasks_release_their_own_metadata() {
    let pool = pool(64 * 1024);
    let budget = MetadataBudget::new(&pool).unwrap();
    let mut outputs = TaskOutputs::new(2, &budget).unwrap();
    outputs
        .insert(0, task(0, 1, &"a".repeat(2048), &budget))
        .unwrap();
    outputs
        .insert(1, task(1, 1, &"b".repeat(2048), &budget))
        .unwrap();
    let charged = pool.reserved();
    let discarded = outputs.remove(0).unwrap();
    assert_eq!(pool.reserved(), charged);
    drop(discarded);
    assert!(pool.reserved() < charged);
    drop(outputs);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn partition_index_decoding_preserves_serde_compatibility() {
    let pool = pool(64 * 1024);
    let budget = MetadataBudget::new(&pool).unwrap();
    let before = pool.reserved();
    let expected = PartitionIndex {
        path: "目录/escaped\n\"path".into(),
        bytes: 42,
        sha256: [3; 32],
        data_bytes: 8,
        partition: 0,
        partitions: 1,
    };
    let mut value = serde_json::to_value(&expected).unwrap();
    value["future_extension"] = serde_json::json!({"nested": ["ignored\nstring"]});
    let text = serde_json::to_string(&value).unwrap();
    let mut memory = budget.allocation();
    assert_eq!(memory.partition_index(&text).unwrap(), expected);
    drop(memory);
    assert_eq!(pool.reserved(), before);

    let duplicate = format!("{{\"path\":\"duplicate\",{}", &text[1..]);
    for text in ["{}", duplicate.as_str(), "[0]"] {
        assert!(serde_json::from_str::<PartitionIndex>(text).is_err());
        let mut memory = budget.allocation();
        assert_eq!(
            memory.partition_index(text).unwrap_err().code,
            ErrorCode::Internal
        );
        drop(memory);
        assert_eq!(pool.reserved(), before);
    }
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn incomplete_or_duplicate_task_outputs_cannot_replace_a_complete_result() {
    let pool = pool(64 * 1024);
    let budget = MetadataBudget::new(&pool).unwrap();
    let mut outputs = TaskOutputs::new(1, &budget).unwrap();
    outputs
        .insert(0, task(0, 1, "first.arrow", &budget))
        .unwrap();
    assert!(outputs
        .insert(0, task(0, 2, "duplicate.arrow", &budget))
        .is_err());
    assert!(outputs
        .insert(7, task(7, 1, "outside.arrow", &budget))
        .is_err());
    let manifest = outputs.fresh("query", 0).unwrap();
    assert_eq!(manifest.tasks.len(), 1);
    assert_eq!(manifest.tasks[0].attempt, 1);
    drop(manifest);
    let before = pool.reserved();
    let mut incomplete = TaskOutputs::new(2, &budget).unwrap();
    incomplete
        .insert(0, task(0, 1, "only.arrow", &budget))
        .unwrap();
    assert!(incomplete.fresh("query", 1).is_err());
    assert_eq!(pool.reserved(), before);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn racing_attempts_release_the_losers_report_metadata() {
    let pool = pool(64 * 1024);
    let budget = MetadataBudget::new(&pool).unwrap();
    let first = task(0, 1, &"a".repeat(2048), &budget);
    let second = task(0, 2, &"b".repeat(2048), &budget);
    let both = pool.reserved();
    let winner = match super::super::first_success(
        async move { Ok(first) },
        async move { Ok(second) },
    )
    .await
    {
        Ok(winner) => winner,
        Err(_) => panic!("both attempts are ready successes"),
    };
    assert!([1, 2].contains(&winner.attempt));
    assert!(pool.reserved() < both);
    assert!(pool.reserved() > 0);
    drop(winner);
    drop(budget);
    assert_eq!(pool.reserved(), 0);
}
