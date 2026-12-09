use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::*;
use crate::scales::storage::{CommittedTask, PartitionObject};

#[derive(Default)]
struct Removed(Mutex<Vec<String>>);

impl EntryRemover for Removed {
    fn remove(&self, query: String) {
        self.0.lock().unwrap().push(query);
    }
}

impl Removed {
    fn taken(&self) -> Vec<String> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

fn cache(max_bytes: u64, max_entry_bytes: u64) -> (Arc<StageCache>, Arc<Removed>) {
    let removed = Arc::new(Removed::default());
    let next = Arc::new(AtomicUsize::new(0));
    let cache = StageCache::new(
        StageCacheConfig {
            max_bytes,
            max_entry_bytes,
            ttl: Duration::from_secs(60),
        },
        Box::new(move || format!("entry-{}", next.fetch_add(1, Ordering::Relaxed))),
        Arc::clone(&removed) as Arc<dyn EntryRemover>,
    );
    (cache, removed)
}

fn key(n: u8) -> CacheKey {
    CacheKey {
        stage: [n; 32],
        scope: [0; 32],
    }
}

fn manifest(query: &str, bytes: u64) -> StageManifest {
    StageManifest {
        query: query.into(),
        stage: 1,
        generation: 0,
        tasks: vec![CommittedTask {
            task: 0,
            attempt: 0,
            worker: "w".into(),
            partitions: vec![PartitionObject {
                path: format!("{query}/s1/t0/a0/data.arrow"),
                bytes,
                rows: 1,
                batches: 1,
                index: None,
            }],
        }],
    }
}

fn build(cache: &Arc<StageCache>, key: CacheKey) -> Build {
    match cache.lookup(key) {
        Lookup::Build(build) => build,
        other => panic!("expected a build, got {other:?}"),
    }
}

fn hit(cache: &Arc<StageCache>, key: CacheKey) -> (Lease, Arc<StageManifest>) {
    match cache.lookup(key) {
        Lookup::Hit(lease, manifest) => (lease, manifest),
        other => panic!("expected a hit, got {other:?}"),
    }
}

/// A built stage is read by later queries until its time to live, and its
/// directory goes only once no query reads it.
#[tokio::test(start_paused = true)]
async fn published_entries_are_read_until_they_expire() {
    let (cache, removed) = cache(1000, 500);
    let first = build(&cache, key(1));
    let committed = manifest(first.query(), 100);
    assert!(first.publish(&committed));
    drop(first);
    let (lease, read) = hit(&cache, key(1));
    assert_eq!(*read, committed);
    assert_eq!(lease.query(), "entry-0");
    let status = cache.status();
    assert_eq!(
        (status.entries, status.bytes, status.hits, status.builds),
        (1, 100, 1, 1)
    );

    tokio::time::advance(Duration::from_secs(61)).await;
    // Expired: the next query builds it again into a directory of its own,
    // while the lease keeps the old one.
    let again = build(&cache, key(1));
    assert_eq!(again.query(), "entry-1");
    assert!(removed.taken().is_empty());
    assert_eq!(cache.status().retired_bytes, 100);
    let mut live = cache.live();
    live.sort();
    assert_eq!(live, ["entry-0", "entry-1"]);
    drop(lease);
    assert_eq!(removed.taken(), ["entry-0"]);
    drop(again);
    assert_eq!(removed.taken(), ["entry-1"]);
    assert!(cache.live().is_empty());
    assert_eq!(cache.status().expired, 1);
}

/// One build per key: other queries wait for it, then read what it
/// published; an abandoned build lets one of them build it instead.
#[tokio::test]
async fn queries_wait_for_the_build_of_their_stage() {
    let (cache, removed) = cache(1000, 500);
    let first = build(&cache, key(1));
    let Lookup::Wait(wait) = cache.lookup(key(1)) else {
        panic!("the second query should wait");
    };
    let waiting = tokio::spawn(wait.finished());
    tokio::task::yield_now().await;
    assert!(!waiting.is_finished());
    assert!(first.publish(&manifest(first.query(), 10)));
    waiting.await.unwrap();
    let (lease, _) = hit(&cache, key(1));
    drop((first, lease));
    assert!(removed.taken().is_empty());

    // Abandoned before it committed: waiters wake, and the next lookup
    // builds it into a new directory; the abandoned one goes.
    let abandoned = build(&cache, key(2));
    let Lookup::Wait(wait) = cache.lookup(key(2)) else {
        panic!("the second query should wait");
    };
    drop(abandoned);
    wait.finished().await;
    assert_eq!(removed.taken(), ["entry-1"]);
    let rebuilt = build(&cache, key(2));
    assert_eq!(rebuilt.query(), "entry-2");
    assert_eq!(cache.status().waits, 2);
}

/// Publishing evicts the least recently used entries no query reads; an
/// entry a query reads is never evicted, and a stage that cannot fit stays
/// its builder's.
#[tokio::test]
async fn eviction_spares_entries_in_use_and_bounds_the_bytes() {
    let (cache, removed) = cache(300, 200);
    for n in 1..=3 {
        let entry = build(&cache, key(n));
        assert!(entry.publish(&manifest(entry.query(), 100)));
    }
    // Entry 1 is read again, so entry 2 is the least recently used; entry 3
    // is in use.
    let (_, _) = hit(&cache, key(1));
    let (in_use, _) = hit(&cache, key(3));
    let fourth = build(&cache, key(4));
    assert!(fourth.publish(&manifest(fourth.query(), 100)));
    assert_eq!(removed.taken(), ["entry-1"]);
    assert_eq!(cache.status().bytes, 300);

    // 200 more bytes: every entry no query reads goes, the one in use stays,
    // and the stage still does not fit.
    let large = build(&cache, key(5));
    let fourth_lease = {
        drop(fourth);
        hit(&cache, key(4)).0
    };
    assert!(!large.publish(&manifest(large.query(), 200)));
    let mut gone = removed.taken();
    gone.sort();
    assert_eq!(gone, ["entry-0"]);
    assert_eq!(cache.status().bytes, 200);
    // Not published: the next query builds it, and that build's directory
    // goes as soon as it is dropped; the rejected one goes with its builder.
    assert!(matches!(cache.lookup(key(5)), Lookup::Build(_)));
    assert_eq!(removed.taken(), ["entry-5"]);
    drop(large);
    assert_eq!(removed.taken(), ["entry-4"]);
    drop((in_use, fourth_lease));
    assert!(removed.taken().is_empty());
    let status = cache.status();
    assert_eq!((status.rejected, status.evicted), (1, 2));

    // Larger than one entry may be: never cached.
    let huge = build(&cache, key(6));
    assert!(!huge.publish(&manifest(huge.query(), 201)));
    assert!(cache.status().bytes <= 300);
}

/// A lost object stops an entry from being read; it goes when its last
/// reader ends. Clearing does the same for every published entry.
#[tokio::test]
async fn invalidated_entries_are_not_read_again() {
    let (cache, removed) = cache(1000, 500);
    let build_1 = build(&cache, key(1));
    assert!(build_1.publish(&manifest(build_1.query(), 10)));
    let (lease, _) = hit(&cache, key(1));
    lease.invalidate();
    let rebuild = build(&cache, key(1));
    drop(lease);
    assert!(removed.taken().is_empty(), "the builder still reads it");
    drop(build_1);
    assert_eq!(removed.taken(), ["entry-0"]);
    assert!(rebuild.publish(&manifest(rebuild.query(), 10)));
    drop(rebuild);

    let other = build(&cache, key(2));
    assert!(other.publish(&manifest(other.query(), 10)));
    let reading = hit(&cache, key(2)).0;
    drop(other);
    let building = build(&cache, key(3));
    assert_eq!(cache.clear(), 2);
    assert_eq!(removed.taken(), ["entry-1"]);
    assert!(
        matches!(cache.lookup(key(3)), Lookup::Wait(_)),
        "builds go on"
    );
    drop(reading);
    assert_eq!(removed.taken(), ["entry-2"]);
    drop(building);
    assert_eq!(removed.taken(), ["entry-3"]);
    assert_eq!(cache.status().invalidated, 3);
    assert!(cache.live().is_empty());
}

/// Entries being built count towards the entry limit: with every slot
/// building, a stage runs uncached.
#[tokio::test]
async fn a_cache_full_of_builds_runs_stages_uncached() {
    let (cache, _) = cache(u64::MAX, u64::MAX);
    let builds: Vec<Build> = (0..MAX_ENTRIES)
        .map(|n| {
            let mut stage = [0; 32];
            stage[..8].copy_from_slice(&(n as u64).to_le_bytes());
            build(
                &cache,
                CacheKey {
                    stage,
                    scope: [1; 32],
                },
            )
        })
        .collect();
    assert!(matches!(cache.lookup(key(1)), Lookup::Uncached));
    drop(builds);
    assert!(matches!(cache.lookup(key(1)), Lookup::Build(_)));
}

#[test]
fn shared_objects_count_once() {
    let mut committed = manifest("q", 0);
    committed.tasks[0].partitions = (0..3)
        .map(|partition| PartitionObject {
            path: "q/s1/t0/a0/w/data.arrow".into(),
            bytes: 30,
            rows: 1,
            batches: 1,
            index: Some(crate::scales::indexed::PartitionIndex {
                path: "q/s1/t0/a0/w/partitions.index".into(),
                bytes: 7,
                sha256: [0; 32],
                data_bytes: 100,
                partition,
                partitions: 3,
            }),
        })
        .collect();
    assert_eq!(stored_bytes(&committed), 107);
}

#[test]
fn an_enabled_cache_needs_entries_and_a_lifetime() {
    assert!(StageCacheConfig::disabled().validate().is_ok());
    let mut config = StageCacheConfig {
        max_bytes: 10,
        max_entry_bytes: 0,
        ttl: Duration::from_secs(1),
    };
    assert!(config.validate().is_err());
    config.max_entry_bytes = 5;
    assert!(config.validate().is_ok());
    config.ttl = Duration::ZERO;
    assert!(config.validate().is_err());
}

/// A cache that goes (its node stops) removes the directories of its
/// entries. Queries that read or build an entry hold the cache, so none is
/// in use then.
#[tokio::test]
async fn a_dropped_cache_removes_its_entries() {
    let (cache, removed) = cache(1000, 500);
    for n in 1..=2 {
        let entry = build(&cache, key(n));
        assert!(entry.publish(&manifest(entry.query(), 10)));
    }
    assert!(removed.taken().is_empty());
    drop(cache);
    let mut gone = removed.taken();
    gone.sort();
    assert_eq!(gone, ["entry-0", "entry-1"]);
}
