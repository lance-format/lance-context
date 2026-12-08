use std::sync::atomic::{AtomicUsize, Ordering};

use datafusion::execution::memory_pool::GreedyMemoryPool;

use crate::scales::StageManifest;

use super::*;

fn pool(limit: usize) -> Arc<dyn MemoryPool> {
    Arc::new(GreedyMemoryPool::new(limit))
}

fn manifest(stage: usize, generation: u32, pool: &Arc<dyn MemoryPool>) -> ManifestInput {
    let text = serde_json::to_string(&StageManifest {
        query: "query".into(),
        stage,
        generation,
        tasks: Vec::new(),
    })
    .unwrap();
    ManifestInput::decode(&text, pool).unwrap()
}

#[test]
fn admission_and_overflow_refuse_before_reading_stage_ids() {
    let pool = pool(1024);
    for count in [4096, usize::MAX] {
        let visited = AtomicUsize::new(0);
        let stages = (0..count).inspect(|_| {
            visited.fetch_add(1, Ordering::Relaxed);
        });
        let error = ManifestIndex::new(stages, &pool).unwrap_err();
        assert_eq!(error.code, ErrorCode::ResourcesExhausted);
        assert_eq!(visited.load(Ordering::Relaxed), 0);
        assert_eq!(pool.reserved(), 0);
    }
}

#[test]
fn sparse_stage_ids_select_only_their_own_committed_generation() {
    let pool = pool(64 * 1024);
    let mut index = ManifestIndex::new([2, 17, 31].into_iter(), &pool).unwrap();
    assert!(pool.reserved() > 0);
    assert!(index.get(17).is_none());
    index.insert(manifest(31, 3, &pool)).unwrap();
    index.insert(manifest(2, 1, &pool)).unwrap();
    assert_eq!(index.get(2).unwrap().generation, 1);
    assert_eq!(index.get(31).unwrap().generation, 3);
    for stage in [0, 3, 17, 32, usize::MAX] {
        assert!(index.get(stage).is_none());
    }
    index.insert(manifest(17, 2, &pool)).unwrap();
    assert_eq!(index.get(17).unwrap().generation, 2);
    drop(index);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn replacement_and_index_drop_preserve_a_retained_reader() {
    let pool = pool(64 * 1024);
    let mut index = ManifestIndex::new(std::iter::once(7), &pool).unwrap();
    let index_charge = pool.reserved();
    index.insert(manifest(7, 0, &pool)).unwrap();
    let original_charge = pool.reserved() - index_charge;
    let reader = index.get(7).unwrap().clone();
    index.insert(manifest(7, 1, &pool)).unwrap();
    assert_eq!(index.get(7).unwrap().generation, 1);
    assert_eq!(reader.generation, 0);
    assert!(pool.reserved() > index_charge + original_charge);
    drop(index);
    assert_eq!(pool.reserved(), original_charge);
    assert_eq!(reader.stage, 7);
    drop(reader);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn an_unplanned_stage_cannot_replace_the_committed_selection() {
    let pool = pool(64 * 1024);
    let mut index = ManifestIndex::new(std::iter::once(7), &pool).unwrap();
    index.insert(manifest(7, 1, &pool)).unwrap();
    let before = pool.reserved();
    let error = index.insert(manifest(8, 2, &pool)).unwrap_err();
    assert_eq!(error.code, ErrorCode::Internal);
    assert_eq!(pool.reserved(), before);
    assert_eq!(index.get(7).unwrap().generation, 1);
    assert!(index.get(8).is_none());
    drop(index);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn repeated_or_unordered_stage_ids_release_the_index_admission() {
    let pool = pool(64 * 1024);
    for stages in [[3, 3], [5, 1]] {
        let error = ManifestIndex::new(stages.into_iter(), &pool).unwrap_err();
        assert_eq!(error.code, ErrorCode::Internal);
        assert_eq!(pool.reserved(), 0);
    }
}

#[test]
fn an_empty_stage_plan_needs_no_index_buffer() {
    let pool = pool(0);
    let index = ManifestIndex::new(std::iter::empty(), &pool).unwrap();
    assert!(index.get(0).is_none());
    assert_eq!(pool.reserved(), 0);
    drop(index);
    assert_eq!(pool.reserved(), 0);
}
