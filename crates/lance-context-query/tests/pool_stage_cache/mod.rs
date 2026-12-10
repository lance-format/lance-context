//! The stage cache: committed outputs of reproducible stages that later
//! staged queries of the same owner commit instead of running the stages.

use super::*;
use lance_context_query::scales::StageCacheConfig;
use lance_context_query::service::CachedStageStats;

/// Exact aggregates: every stage below the head is reproducible.
const GROUPED: &str = "SELECT k, count(*) AS n, min(id) AS low, max(id) AS high FROM t GROUP BY k";
/// A common table expression read twice: exchange reuse runs it once.
const JOINED: &str = "WITH g AS (SELECT k, count(*) AS n, sum(id) AS total FROM t GROUP BY k) \
                      SELECT a.k, a.n, a.total, b.n, b.total FROM g a JOIN g b ON a.k = b.k";

const HOUR: Duration = Duration::from_secs(3600);

/// Staged execution with a stage cache.
fn cached_config(dir: &std::path::Path, max_entry_bytes: u64, ttl: Duration) -> ScalesConfig {
    let mut config = scales_config(dir);
    config.stage_cache = StageCacheConfig {
        max_bytes: 64 << 20,
        max_entry_bytes,
        ttl,
    };
    config
}

/// A staged request for `sql`, acting for `scope` and reading `t` at
/// `version` (its latest when `None`).
fn scoped(sql: &str, scope: Option<&str>, version: Option<u64>) -> SubmitRequest {
    SubmitRequest {
        query: QueryRequest {
            sql: sql.to_string(),
            authorization_scope: scope.map(str::to_owned),
            versions: version
                .map(|version| VersionPin {
                    catalog: None,
                    schema: None,
                    table: "t".to_string(),
                    version,
                })
                .into_iter()
                .collect(),
            ..Default::default()
        },
        execution: ExecutionMode::Scales,
        timeout: Some(Duration::from_secs(60)),
        ..Default::default()
    }
}

/// Run `submitted` on `node` and check its rows against single execution
/// of the same request, which no cache serves.
async fn checked(node: &Node, submitted: SubmitRequest, context: &str) -> QueryInfo {
    let mut single = submitted.clone();
    single.execution = ExecutionMode::Single;
    let (info, rows) = run_request(node, submitted)
        .await
        .unwrap_or_else(|error| panic!("{context}: {error:?}"));
    let (_, expected) = run_request(node, single)
        .await
        .unwrap_or_else(|error| panic!("{context} (single): {error:?}"));
    assert_eq!(
        common::row_multiset(&rows),
        common::row_multiset(&expected),
        "{context}"
    );
    info
}

/// How the cache served each stage, by stage.
fn outcomes(info: &QueryInfo) -> Vec<(usize, &'static str)> {
    info.stats
        .cached_stages
        .iter()
        .map(|CachedStageStats { stage, outcome, .. }| (*stage, *outcome))
        .collect()
}

/// Every stage that runs below the head may be cached, and the cache served
/// each as `outcome`.
fn assert_all(info: &QueryInfo, outcome: &str, context: &str) {
    let planned: Vec<usize> = info
        .execution
        .distribution
        .as_ref()
        .unwrap()
        .stages
        .iter()
        .map(|stage| stage.stage)
        .collect();
    let served = outcomes(info);
    assert_eq!(
        served.iter().map(|(stage, _)| *stage).collect::<Vec<_>>(),
        planned,
        "{context}: {:?}",
        info.stats
    );
    assert!(
        served.iter().all(|(_, served)| *served == outcome),
        "{context}: expected every stage {outcome}, got {served:?}"
    );
}

/// The directories under `dir`: one per query or cache entry with outputs.
fn directories(dir: &std::path::Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

/// Wait until `dir` holds `count` directories.
async fn wait_for_directories(dir: &std::path::Path, count: usize) {
    let start = Instant::now();
    while directories(dir).len() != count {
        assert!(
            start.elapsed() < LATE_WRITE_GRACE + Duration::from_secs(5),
            "expected {count} directories, found {:?}",
            directories(dir)
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Remove every committed data object under `dir`; returns how many.
fn lose_data_objects(dir: &std::path::Path) -> usize {
    let mut lost = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            lost += lose_data_objects(&path);
        } else if path.file_name().is_some_and(|name| name == "data.arrow") {
            std::fs::remove_file(&path).unwrap();
            lost += 1;
        }
    }
    lost
}

/// Clear `node`'s stage cache over HTTP; returns how many entries it held.
pub(super) async fn clear(pool: &Pool, node: &str) -> u64 {
    let response = pool
        .client
        .delete(pool.url(node, "/api/v1/sql/cache"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = response.json().await.unwrap();
    body["cleared"].as_u64().unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn later_queries_of_an_owner_commit_the_stages_it_cached() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(cached_config(intermediate.path(), 16 << 20, HOUR)),
        ..Default::default()
    })
    .await;
    let owner = &pool.nodes[0];
    let mut entries = 0;
    for sql in [GROUPED, JOINED] {
        let first = checked(owner, scoped(sql, None, None), sql).await;
        assert_all(&first, "built", sql);
        assert!(first.stats.execution_tasks > 0, "{sql}");
        entries += first.stats.cached_stages.len();

        let second = checked(owner, scoped(sql, None, None), sql).await;
        assert_all(&second, "hit", sql);
        // Every stage below the head was committed from the cache.
        assert_eq!(second.stats.execution_tasks, 0, "{sql}: {:?}", second.stats);
        let summary = |info: &QueryInfo| -> Vec<(usize, usize, u64)> {
            info.stats
                .stages
                .iter()
                .map(|stage| (stage.stage, stage.tasks, stage.output_rows))
                .collect()
        };
        assert_eq!(summary(&second), summary(&first), "{sql}");
    }
    // The cache is the owner's: another member builds its own entries.
    let other = checked(&pool.nodes[1], scoped(GROUPED, None, None), "other owner").await;
    assert_all(&other, "built", "other owner");
    let built_elsewhere = other.stats.cached_stages.len();

    let status = owner.service.stage_cache().unwrap();
    assert_eq!(status.entries, entries, "{status:?}");
    assert_eq!(status.building, 0, "{status:?}");
    assert_eq!(
        (status.builds, status.hits, status.published),
        (entries as u64, entries as u64, entries as u64),
        "{status:?}"
    );
    assert!(
        status.bytes > 0 && status.bytes <= status.max_bytes,
        "{status:?}"
    );
    let (status_code, _, body) = pool.get("node-0", "/api/v1/sql/pool").await;
    assert_eq!(status_code, StatusCode::OK);
    let listed: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(listed["stage_cache"]["entries"], json!(entries), "{listed}");
    let (status_code, _, body) = pool.get("node-0", "/api/v1/sql/cache").await;
    assert_eq!(status_code, StatusCode::OK);
    let cache: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(cache["hits"], json!(entries), "{cache}");

    // Each entry keeps its directory once the queries that built it ended,
    // and every directory goes once the caches are cleared.
    wait_for_directories(intermediate.path(), entries + built_elsewhere).await;
    assert_eq!(clear(&pool, "node-0").await, entries as u64);
    assert_eq!(clear(&pool, "node-1").await, built_elsewhere as u64);
    wait_until_removed(intermediate.path()).await;
    let again = checked(owner, scoped(GROUPED, None, None), "after clearing").await;
    assert_all(&again, "built", "after clearing");
    assert_eq!(
        clear(&pool, "node-0").await,
        again.stats.cached_stages.len() as u64
    );
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cached_stages_serve_only_the_same_table_versions_and_scope() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(cached_config(intermediate.path(), 16 << 20, HOUR)),
        ..Default::default()
    })
    .await;
    let owner = &pool.nodes[0];
    let latest = checked(owner, scoped(GROUPED, None, None), "latest").await;
    assert_all(&latest, "built", "latest");
    let version = latest.bindings[0].version;
    // The same version, pinned: the same stages.
    let pinned = checked(owner, scoped(GROUPED, None, Some(version)), "pinned").await;
    assert_all(&pinned, "hit", "pinned");
    // An older version computes other rows: its stages are its own.
    let older = checked(owner, scoped(GROUPED, None, Some(3)), "version 3").await;
    assert_all(&older, "built", "version 3");
    let again = checked(owner, scoped(GROUPED, None, Some(3)), "version 3 again").await;
    assert_all(&again, "hit", "version 3 again");

    // Requests acting for someone else do not read what others cached.
    let alice = checked(owner, scoped(GROUPED, Some("alice"), None), "alice").await;
    assert_all(&alice, "built", "alice");
    let alice = checked(owner, scoped(GROUPED, Some("alice"), None), "alice again").await;
    assert_all(&alice, "hit", "alice again");
    let bob = checked(owner, scoped(GROUPED, Some("bob"), None), "bob").await;
    assert_all(&bob, "built", "bob");
    let anonymous = checked(owner, scoped(GROUPED, None, None), "anonymous").await;
    assert_all(&anonymous, "hit", "anonymous");

    clear(&pool, "node-0").await;
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_queries_build_each_stage_once() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(cached_config(intermediate.path(), 16 << 20, HOUR)),
        ..Default::default()
    })
    .await;
    let owner = &pool.nodes[0];
    let expected = reference(JOINED).await;
    let (first, second) = tokio::join!(
        run_request(owner, scoped(JOINED, None, None)),
        run_request(owner, scoped(JOINED, None, None)),
    );
    let (first, first_rows) = first.unwrap();
    let (second, second_rows) = second.unwrap();
    for rows in [&first_rows, &second_rows] {
        assert_eq!(common::row_multiset(rows), common::row_multiset(&expected));
    }
    let (built, read) = (outcomes(&first), outcomes(&second));
    assert_eq!(built.len(), read.len());
    assert!(!built.is_empty());
    for ((stage, one), (other_stage, other)) in built.iter().zip(&read) {
        assert_eq!(stage, other_stage);
        let mut served = [*one, *other];
        served.sort_unstable();
        assert_eq!(
            served,
            ["built", "hit"],
            "stage {stage}: {built:?} {read:?}"
        );
    }
    let status = owner.service.stage_cache().unwrap();
    assert_eq!(
        (status.builds, status.hits),
        (built.len() as u64, built.len() as u64),
        "{status:?}"
    );
    clear(&pool, "node-0").await;
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lost_cached_outputs_are_recomputed_and_their_entries_dropped() {
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(cached_config(intermediate.path(), 16 << 20, HOUR)),
        ..Default::default()
    })
    .await;
    let owner = &pool.nodes[0];
    let first = checked(owner, scoped(GROUPED, None, None), "first").await;
    assert_all(&first, "built", "first");
    wait_for_directories(intermediate.path(), first.stats.cached_stages.len()).await;
    assert!(lose_data_objects(intermediate.path()) > 0);

    // The query commits the entries, finds their objects lost before its
    // head reads them, and recomputes them into its own directory.
    let second = checked(owner, scoped(GROUPED, None, None), "lost").await;
    assert_all(&second, "hit", "lost");
    assert!(second.stats.recomputed_tasks > 0, "{:?}", second.stats);
    let status = owner.service.stage_cache().unwrap();
    assert_eq!(
        status.invalidated as usize,
        first.stats.cached_stages.len(),
        "{status:?}"
    );
    // Later queries do not read the lost entries: they build new ones.
    let third = checked(owner, scoped(GROUPED, None, None), "rebuilt").await;
    assert_all(&third, "built", "rebuilt");
    assert_eq!(third.stats.recomputed_tasks, 0, "{:?}", third.stats);
    clear(&pool, "node-0").await;
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn expired_oversized_and_adapted_stages_are_not_read() {
    // Entries expire after their time to live.
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(cached_config(
            intermediate.path(),
            16 << 20,
            Duration::from_secs(1),
        )),
        ..Default::default()
    })
    .await;
    let owner = &pool.nodes[0];
    let first = checked(owner, scoped(GROUPED, None, None), "first").await;
    assert_all(&first, "built", "first");
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let expired = checked(owner, scoped(GROUPED, None, None), "expired").await;
    assert_all(&expired, "built", "expired");
    // Expired entries go without a query looking them up: the periodic tick
    // (a quarter of the TTL, at least a second) takes them out of the index
    // within a tick of their expiry, two seconds after they were published.
    let start = Instant::now();
    let status = loop {
        let status = owner.service.stage_cache().unwrap();
        if status.entries == 0 {
            break status;
        }
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "entries still indexed 5 s after the query: {status:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert_eq!(
        status.expired as usize,
        2 * first.stats.cached_stages.len(),
        "{status:?}"
    );
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
    drop(pool);

    // Stages larger than an entry may be run without the cache, and their
    // outputs go with the query.
    let intermediate = tempfile::tempdir().unwrap();
    let pool = Pool::start(PoolOptions {
        scales: Some(cached_config(intermediate.path(), 1, HOUR)),
        ..Default::default()
    })
    .await;
    let owner = &pool.nodes[0];
    for context in ["oversized", "oversized again"] {
        let info = checked(owner, scoped(GROUPED, None, None), context).await;
        assert_all(&info, "not_cached", context);
    }
    let status = owner.service.stage_cache().unwrap();
    assert_eq!((status.entries, status.hits), (0, 0), "{status:?}");
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
    drop(pool);

    // A stage adaptive execution changed runs without the cache; the
    // stages it reads are still cached.
    let intermediate = tempfile::tempdir().unwrap();
    let mut config = cached_config(intermediate.path(), 16 << 20, HOUR);
    config.adaptive.coalesce_target_bytes = 1 << 20;
    let pool = Pool::start(PoolOptions {
        scales: Some(config),
        ..Default::default()
    })
    .await;
    let owner = &pool.nodes[0];
    let first = checked(owner, scoped(GROUPED, None, None), "adapted").await;
    let served = outcomes(&first);
    assert!(
        served.iter().any(|(_, outcome)| *outcome == "adapted")
            && served.iter().any(|(_, outcome)| *outcome == "built"),
        "{served:?}"
    );
    let second = checked(owner, scoped(GROUPED, None, None), "adapted again").await;
    let expected: Vec<(usize, &str)> = served
        .iter()
        .map(|(stage, outcome)| (*stage, if *outcome == "built" { "hit" } else { *outcome }))
        .collect();
    assert_eq!(outcomes(&second), expected);
    clear(&pool, "node-0").await;
    wait_until_removed(intermediate.path()).await;
    pool.wait_until_idle().await;
}
