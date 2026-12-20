use std::sync::Arc;

use futures::{StreamExt, TryStreamExt};
use lance::io::ObjectStoreRegistry;
use lance_io::object_store::WrappingObjectStore;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, PutMode};

use super::{size_bucket, Counting, IoCounters, ObjectKind, Op, Outcome, Phase, SIZE_BUCKETS};
use crate::scales::ScalesStorage;

fn counted() -> (Arc<IoCounters>, Arc<dyn ObjectStore>) {
    let io = IoCounters::new(Phase::Task);
    let store = Counting(Arc::clone(&io)).wrap("memory", Arc::new(InMemory::new()));
    (io, store)
}

fn path(name: &str) -> Path {
    Path::from(format!("root/query/s0/t0/a0/{name}"))
}

#[tokio::test]
async fn every_request_counts_once_by_operation_and_object() {
    let (io, store) = counted();
    let data = path("data.arrow");
    let index = path("partitions.index");
    store.put(&data, vec![1; 1000].into()).await.unwrap();
    let mut upload = store.put_multipart(&index).await.unwrap();
    upload.put_part(vec![2; 300].into()).await.unwrap();
    upload.put_part(vec![3; 200].into()).await.unwrap();
    upload.complete().await.unwrap();
    let mut abandoned = store
        .put_multipart(&path("manifest-g1.json"))
        .await
        .unwrap();
    abandoned.abort().await.unwrap();
    let whole = store.get(&data).await.unwrap().bytes().await.unwrap();
    assert_eq!(whole.len(), 1000);
    assert_eq!(store.get_range(&data, 10..110).await.unwrap().len(), 100);
    let ranges = store.get_ranges(&index, &[0..10, 20..40]).await.unwrap();
    assert_eq!(ranges.len(), 2);
    assert_eq!(store.head(&index).await.unwrap().size, 500);
    let prefix = Path::from("root/query");
    let listed: Vec<_> = store.list(Some(&prefix)).try_collect().await.unwrap();
    assert_eq!(listed.len(), 2);
    let after: Vec<_> = store
        .list_with_offset(Some(&prefix), &data)
        .try_collect()
        .await
        .unwrap();
    assert_eq!(after.len(), 1);
    let level = store.list_with_delimiter(Some(&prefix)).await.unwrap();
    assert_eq!(level.common_prefixes.len(), 1);
    store.copy(&data, &path("p3.arrow")).await.unwrap();
    store
        .rename(&path("p3.arrow"), &path("manifest.json"))
        .await
        .unwrap();
    store.delete(&path("manifest.json")).await.unwrap();

    let summary = io.summary();
    let expected = [
        (Op::Put, ObjectKind::Data, 1),
        (Op::MultipartCreate, ObjectKind::Index, 1),
        (Op::MultipartPart, ObjectKind::Index, 2),
        (Op::MultipartComplete, ObjectKind::Index, 1),
        (Op::MultipartCreate, ObjectKind::Manifest, 1),
        (Op::MultipartAbort, ObjectKind::Manifest, 1),
        (Op::Get, ObjectKind::Data, 1),
        (Op::RangedGet, ObjectKind::Data, 1),
        (Op::RangedGet, ObjectKind::Index, 2),
        (Op::Head, ObjectKind::Index, 1),
        (Op::List, ObjectKind::Other, 3),
        (Op::Copy, ObjectKind::Data, 1),
        // The store renames by copying and deleting, inside one request.
        (Op::Rename, ObjectKind::Data, 1),
        (Op::Delete, ObjectKind::Manifest, 1),
    ];
    for (op, kind, count) in expected {
        assert_eq!(summary.requests(op, kind), count, "{op:?} {kind:?}");
    }
    let total: u64 = expected.iter().map(|(_, _, count)| count).sum();
    assert_eq!(summary.total_requests(), total);
    assert_eq!(summary.failed, [0; 13]);
    // GETs: 1000 bytes in full, 100 of the data, 10 + 20 of the index; HEAD
    // returns no bytes.
    assert_eq!(summary.requested_bytes, [1100, 30, 0, 0]);
    assert_eq!(summary.written_bytes, [1000, 500, 0, 0]);
    assert_eq!(summary.listed_objects, 3);
    assert_eq!(summary.get_sizes, [3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(summary.put_sizes, [1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(io.outcome(), Outcome::Cancelled);
    io.finished(true);
    assert_eq!(io.outcome(), Outcome::Succeeded);
}

#[tokio::test]
async fn failed_requests_count_as_requests_and_failures() {
    let (io, store) = counted();
    let data = path("data.arrow");
    assert!(store.get(&data).await.is_err());
    assert!(store.head(&data).await.is_err());
    store.put(&data, vec![1; 10].into()).await.unwrap();
    let refused = store
        .put_opts(&data, vec![1; 10].into(), PutMode::Create.into())
        .await;
    assert!(refused.is_err());
    // An error of the listing a deletion consumes is not a failed deletion.
    let locations = futures::stream::iter([
        Err(object_store::Error::Generic {
            store: "test",
            source: "listing failed".into(),
        }),
        Ok(data.clone()),
    ])
    .boxed();
    let deleted: Vec<_> = store.delete_stream(locations).collect().await;
    assert!(deleted[0].is_err() && deleted[1].is_ok());

    let summary = io.summary();
    assert_eq!(summary.requests(Op::Get, ObjectKind::Data), 1);
    assert_eq!(summary.requests(Op::Head, ObjectKind::Data), 1);
    assert_eq!(summary.requests(Op::Put, ObjectKind::Data), 2);
    assert_eq!(summary.requests(Op::Delete, ObjectKind::Data), 1);
    for (op, failed) in [(Op::Get, 1), (Op::Head, 1), (Op::Put, 1), (Op::Delete, 0)] {
        assert_eq!(summary.failed[op as usize], failed, "{op:?}");
    }
    // Refused PUTs still sent their bytes; failed GETs returned none.
    assert_eq!(summary.written_bytes, [20, 0, 0, 0]);
    assert_eq!(summary.requested_bytes, [0; 4]);
}

#[test]
fn request_sizes_fall_in_their_buckets() {
    assert_eq!(size_bucket(0), 0);
    assert_eq!(size_bucket(256), 0);
    assert_eq!(size_bucket(257), 1);
    assert_eq!(size_bucket(8 << 20), 8);
    assert_eq!(size_bucket(64 << 20), SIZE_BUCKETS.len() - 1);
    assert_eq!(size_bucket((64 << 20) + 1), SIZE_BUCKETS.len());
    assert_eq!(size_bucket(u64::MAX), SIZE_BUCKETS.len());
}

#[test]
fn object_kinds_come_from_file_names() {
    for (name, kind) in [
        ("q/s0/t0/a0/data.arrow", ObjectKind::Data),
        ("q/s0/t0/a0/p12.arrow", ObjectKind::Data),
        ("q/s0/t0/a0/p.arrow", ObjectKind::Other),
        ("q/s0/t0/a0/px.arrow", ObjectKind::Other),
        ("q/s0/t0/a0/partitions.index", ObjectKind::Index),
        ("q/s0/manifest.json", ObjectKind::Manifest),
        ("q/s0/manifest-g2.json", ObjectKind::Manifest),
        ("q/s0/manifest.json.tmp.0123abcd", ObjectKind::Manifest),
        ("q/s0", ObjectKind::Other),
        ("q/s0/t0/a0/data.index", ObjectKind::Other),
    ] {
        assert_eq!(ObjectKind::of(&Path::from(name)), kind, "{name}");
    }
}

#[tokio::test]
async fn scopes_replace_each_other() {
    let dir = tempfile::tempdir().unwrap();
    let storage = ScalesStorage::open(
        Arc::new(ObjectStoreRegistry::default()),
        dir.path().to_str().unwrap(),
        None,
    )
    .await
    .unwrap();
    let first = IoCounters::new(Phase::Task);
    let second = IoCounters::new(Phase::Cleanup);
    let scoped = storage.with_io(Arc::clone(&first));
    let rescoped = scoped.with_io(Arc::clone(&second));
    let object = storage.root.clone().join("query").join("data.arrow");
    rescoped
        .store
        .inner
        .put(&object, vec![1; 10].into())
        .await
        .unwrap();
    scoped.store.inner.head(&object).await.unwrap();
    storage.store.inner.head(&object).await.unwrap();
    assert_eq!(first.summary().total_requests(), 1);
    assert_eq!(first.summary().requests(Op::Head, ObjectKind::Data), 1);
    assert_eq!(second.summary().total_requests(), 1);
    assert_eq!(second.summary().requests(Op::Put, ObjectKind::Data), 1);
    assert!(storage.io().is_none());
    assert_eq!(rescoped.io().map(IoCounters::phase), Some(Phase::Cleanup));

    // A local directory removal does not go through the store; it counts once.
    rescoped.remove_query("query").await.unwrap();
    assert_eq!(
        second
            .summary()
            .requests(Op::DeletePrefix, ObjectKind::Other),
        1
    );
    assert_eq!(second.summary().total_requests(), 2);
}
