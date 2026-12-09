//! Staged queries and their owner's stage cache (see `super::super::cache`
//! and docs/src/design/sql-stage-cache.md). Before a stage with a key first
//! runs it is looked up: committed from a published entry without running a
//! task, or built into an entry's directory and published once it commits.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};

use datafusion::execution::TaskContext;

use super::super::cache::{Build, CacheKey, Lease, Lookup, StageCache};
use super::{task_outputs, Coordinator, StagePlan};
use crate::error::QueryError;
use crate::scales::StageManifest;

/// How the stage cache served one stage of a staged query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CachedStage {
    pub stage: usize,
    pub outcome: CacheOutcome,
    /// Whether the query first waited for another query's build of it.
    pub waited: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheOutcome {
    /// Committed from a published entry: it ran no tasks.
    Hit,
    /// Ran, and was published for later queries.
    Built,
    /// Ran, but did not fit the cache.
    NotCached,
    /// Adaptive execution changed how it runs: it ran without the cache,
    /// which keeps only stages run as planned.
    Adapted,
    /// The cache was full of entries being built: it ran without one.
    Uncached,
}

impl CacheOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            CacheOutcome::Hit => "hit",
            CacheOutcome::Built => "built",
            CacheOutcome::NotCached => "not_cached",
            CacheOutcome::Adapted => "adapted",
            CacheOutcome::Uncached => "uncached",
        }
    }
}

/// A staged query's use of its owner's stage cache.
pub(super) struct StageCaching {
    pub(super) cache: Arc<StageCache>,
    /// The digest of what else decides the stages' rows and layout: the
    /// query's session, functions, staged execution settings and
    /// authorization.
    pub(super) scope: [u8; 32],
    /// The key of every stage that may be cached: reproducible, by stage.
    pub(super) keys: HashMap<usize, [u8; 32]>,
    /// The entries the query reads or builds, by stage. They stay leased
    /// until the query's head stops reading.
    pub(super) held: Arc<Mutex<HashMap<usize, Held>>>,
    /// The query ID whose directory each stage that builds an entry writes
    /// its attempts into, by stage.
    pub(super) outputs: Mutex<HashMap<usize, String>>,
    /// Stages the query waited for another query's build of.
    pub(super) waited: Mutex<HashSet<usize>>,
}

impl StageCaching {
    pub(super) fn new(
        cache: Arc<StageCache>,
        scope: [u8; 32],
        keys: HashMap<usize, [u8; 32]>,
    ) -> Self {
        Self {
            cache,
            scope,
            keys,
            held: Arc::default(),
            outputs: Mutex::default(),
            waited: Mutex::default(),
        }
    }
}

/// An entry a query reads, or builds.
pub(super) enum Held {
    Read(Lease),
    Built(Build),
}

impl Held {
    fn invalidate(&self) {
        match self {
            Held::Read(lease) => lease.invalidate(),
            Held::Built(build) => build.invalidate(),
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl Coordinator {
    /// The query ID whose directory `stage`'s attempts write into: that of
    /// the entry the stage builds, if it builds one, or the query's own
    /// (also when it recomputes tasks of a stage read from the cache).
    pub(super) fn output_query(&self, stage: usize) -> String {
        self.caching
            .as_ref()
            .and_then(|caching| lock(&caching.outputs).get(&stage).cloned())
            .unwrap_or_else(|| self.query.clone())
    }

    /// Once `stage` is adapted and before it first runs, look it up: commit
    /// it from a published entry and return true, or prepare to build its
    /// entry (after waiting for another query's build) and return false.
    pub(super) async fn read_cached(
        &self,
        stage: &StagePlan,
        context: &Arc<TaskContext>,
    ) -> Result<bool, QueryError> {
        let Some(caching) = &self.caching else {
            return Ok(false);
        };
        let Some(digest) = caching.keys.get(&stage.num) else {
            return Ok(false);
        };
        // Equal keys run as planned in every query; an adapted stage's tasks
        // depend on what its inputs held in this one.
        let adapted = stage.adapted.get().is_some_and(|adapted| {
            adapted.empty || adapted.grouping.is_some() || adapted.plan.is_some()
        });
        if adapted {
            self.progress.cached(CachedStage {
                stage: stage.num,
                outcome: CacheOutcome::Adapted,
                waited: false,
            });
            return Ok(false);
        }
        let key = CacheKey {
            stage: *digest,
            scope: caching.scope,
        };
        let mut waited = false;
        loop {
            match caching.cache.lookup(key) {
                Lookup::Hit(lease, cached) => {
                    // Tasks this query recomputes go into its own directory,
                    // and so do the manifests of their generations.
                    let manifest = task_outputs::cached_manifest(
                        &self.query,
                        stage.num,
                        &cached.tasks,
                        context.memory_pool(),
                    )?;
                    lock(&caching.held).insert(stage.num, Held::Read(lease));
                    self.progress.cached(CachedStage {
                        stage: stage.num,
                        outcome: CacheOutcome::Hit,
                        waited,
                    });
                    self.progress.committed(&manifest, stage.planned_tasks);
                    lock(&self.manifests).insert(manifest)?;
                    return Ok(true);
                }
                Lookup::Wait(wait) => {
                    waited = true;
                    wait.finished().await;
                }
                Lookup::Build(build) => {
                    // The entry's attempts charge this query's output budget.
                    self.output_budget.alias(build.query())?;
                    lock(&caching.outputs).insert(stage.num, build.query().to_owned());
                    lock(&caching.held).insert(stage.num, Held::Built(build));
                    if waited {
                        lock(&caching.waited).insert(stage.num);
                    }
                    return Ok(false);
                }
                Lookup::Uncached => {
                    self.progress.cached(CachedStage {
                        stage: stage.num,
                        outcome: CacheOutcome::Uncached,
                        waited,
                    });
                    return Ok(false);
                }
            }
        }
    }

    /// `manifest` was committed: publish the entry its stage builds, if this
    /// is the stage's first generation and the stage builds one.
    pub(super) fn publish_cached(&self, manifest: &StageManifest) {
        let Some(caching) = &self.caching else {
            return;
        };
        let held = lock(&caching.held);
        let Some(Held::Built(build)) = held.get(&manifest.stage) else {
            return;
        };
        if manifest.generation != 0 || manifest.query != build.query() {
            return;
        }
        let published = build.publish(manifest);
        let waited = lock(&caching.waited).contains(&manifest.stage);
        self.progress.cached(CachedStage {
            stage: manifest.stage,
            outcome: if published {
                CacheOutcome::Built
            } else {
                CacheOutcome::NotCached
            },
            waited,
        });
    }

    /// Committed objects of `stage` are lost or damaged: stop serving the
    /// entry it reads or built, if any.
    pub(super) fn invalidate_cached(&self, stage: usize) {
        if let Some(caching) = &self.caching {
            if let Some(held) = lock(&caching.held).get(&stage) {
                held.invalidate();
            }
        }
    }
}
