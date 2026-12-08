use datafusion::execution::memory_pool::GreedyMemoryPool;

use super::*;

fn manifest(tasks: usize) -> StageManifest {
    StageManifest {
        query: "query-\"-\n-雪".into(),
        stage: 7,
        generation: 3,
        tasks: (0..tasks)
            .map(|task| CommittedTask {
                task,
                attempt: 2,
                worker: format!("worker-{task}"),
                partitions: (0..2)
                    .map(|partition| PartitionObject {
                        path: format!("q/s7/t{task}/data-雪.arrow"),
                        bytes: 42,
                        rows: 4,
                        batches: 1,
                        index: (partition == 0).then(|| PartitionIndex {
                            path: format!("q/s7/t{task}/index-\".index"),
                            bytes: 128,
                            sha256: [17; 32],
                            data_bytes: 84,
                            partition,
                            partitions: 2,
                        }),
                    })
                    .collect(),
            })
            .collect(),
    }
}

fn retained_bytes(input: &StageManifest) -> usize {
    size_of::<DecodedManifest>()
        + 2 * size_of::<usize>()
        + input.query.capacity()
        + input.tasks.capacity() * size_of::<CommittedTask>()
        + input
            .tasks
            .iter()
            .map(|task| {
                task.worker.capacity()
                    + task.partitions.capacity() * size_of::<PartitionObject>()
                    + task
                        .partitions
                        .iter()
                        .map(|partition| {
                            partition.path.capacity()
                                + partition
                                    .index
                                    .as_ref()
                                    .map_or(0, |index| index.path.capacity())
                        })
                        .sum::<usize>()
            })
            .sum::<usize>()
}

#[test]
fn legacy_indexed_escaped_and_sequence_metadata_keep_json_compatibility() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
    let input = manifest(3);
    let full = serde_json::to_string(&input).unwrap();
    let mut legacy = serde_json::to_value(&input).unwrap();
    legacy.as_object_mut().unwrap().remove("generation");
    legacy["unknown"] = serde_json::json!({"nested": ["ignored\n雪", null, 2]});
    let sequence = r#"["q",9,2,[[0,1,"worker",[["p",10,1,1,null]]]]]"#;
    for text in [full, legacy.to_string(), sequence.to_string()] {
        let expected: StageManifest = serde_json::from_str(&text).unwrap();
        let actual = ManifestInput::decode(&text, &pool).unwrap();
        assert_eq!(&*actual, &expected);
        assert_eq!(pool.reserved(), retained_bytes(&actual));
        drop(actual);
        assert_eq!(pool.reserved(), 0);
    }
}

#[test]
fn every_retained_vector_and_string_is_charged_until_the_last_owner_drops() {
    let text = serde_json::to_string(&manifest(257)).unwrap();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
    let input = ManifestInput::decode(&text, &pool).unwrap();
    let retained = retained_bytes(&input);
    assert_eq!(pool.reserved(), retained);
    let reader = input.clone();
    drop(input);
    assert_eq!(pool.reserved(), retained);
    assert_eq!(reader.tasks.len(), 257);
    drop(reader);
    assert_eq!(pool.reserved(), 0);

    // Admit the parser and fixed owner, then refuse the first owned string.
    let limit = 3 * text.len() + 16 + size_of::<DecodedManifest>() + 2 * size_of::<usize>() + 1;
    let limited: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit));
    let error = ManifestInput::decode(&text, &limited).unwrap_err();
    assert_eq!(error.code, ErrorCode::ResourcesExhausted);
    assert_eq!(limited.reserved(), 0);
}

#[test]
fn a_refused_vector_growth_never_changes_the_original_allocation() {
    let mut values = Vec::<u64>::with_capacity(4);
    values.extend(0..4);
    let capacity = values.capacity();
    let old_bytes = capacity * size_of::<u64>();
    let new_bytes = capacity * 2 * size_of::<u64>();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(old_bytes + new_bytes - 1));
    let memory = DecodeMemory {
        reservation: MemoryConsumer::new("VectorGrowthTest").register(&pool),
        error: RefCell::new(None),
    };
    memory.grow::<serde_json::Error>(old_bytes).unwrap();
    let error = memory
        .slot::<_, serde_json::Error>(&mut values)
        .unwrap_err();
    assert!(error.is_data());
    assert_eq!(
        memory.error.borrow().as_ref().unwrap().code,
        ErrorCode::ResourcesExhausted
    );
    assert_eq!(values, vec![0, 1, 2, 3]);
    assert_eq!(values.capacity(), capacity);
    assert_eq!(pool.reserved(), old_bytes);
    drop(values);
    drop(memory);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn malformed_duplicate_and_trailing_metadata_release_all_charges() {
    let text = serde_json::to_string(&manifest(17)).unwrap();
    let duplicate = text.replacen("\"query\":", "\"query\":\"duplicate\",\"query\":", 1);
    let mut invalid_index = serde_json::to_value(manifest(1)).unwrap();
    invalid_index["tasks"][0]["partitions"][0]["index"]["sha256"] = serde_json::json!([1, 2]);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
    for invalid in [
        text[..text.len() - 1].to_string(),
        format!("{text} {{}}"),
        duplicate,
        invalid_index.to_string(),
        r#"{"query":"missing-tasks","stage":0}"#.into(),
    ] {
        assert!(serde_json::from_str::<StageManifest>(&invalid).is_err());
        let error = ManifestInput::decode(&invalid, &pool).unwrap_err();
        assert_eq!(error.code, ErrorCode::Internal);
        assert_eq!(pool.reserved(), 0);
    }
}
