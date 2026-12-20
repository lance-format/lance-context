//! Staged (`scales`) execution: distributed execution in which every stage
//! runs to completion and commits its output to shared storage before the
//! stages that read it start.
//!
//! A staged query is planned exactly like a streaming one (DataFusion
//! Distributed's planner splits the routed plan into the same stages, tasks
//! and partitions); the stages then run bottom-up instead of all at once.
//! Each task runs under a [`MaterializeExec`] that writes its output
//! partitions to the intermediate storage ([`ScalesStorage`]); a task that
//! fails can run again without touching the outputs already committed, and
//! the stages above read the committed outputs through
//! [`MaterializedReadExec`] leaves. [`ScalesExec`] coordinates a staged
//! query on its owner, and recomputes committed outputs that were lost from
//! their lineage. A [`FaultInjector`] injects faults at every point where
//! staged execution must recover, for tests and fault drills.

mod cache;
mod coordinator;
mod exec;
mod faults;
mod indexed;
pub(crate) mod io;
mod manifest_decode;
mod measurements;
mod metadata;
pub(crate) mod quota;
mod range;
mod retention;
mod storage;

pub use cache::{
    CacheKey, EntryRemover, StageCache, StageCacheConfig, StageCacheStatus, MAX_ENTRIES,
};
pub use coordinator::{
    AdaptiveConfig, AdaptiveDecision, AdaptiveReason, CacheOutcome, CachedStage, JoinDecision,
    JoinReason, KeptWindow, ProgressSnapshot, RangeDecision, RemoveEntries, ReusedStage,
    ScalesConfig, ScalesExec, ScalesProgress, SkewSplit, StageSummary, TaskPlacement,
    LATE_WRITE_GRACE,
};
pub use exec::{
    objects_for, producer_tasks_read, specialize_for_task, written_objects, written_schema,
    CommittedInputStatistics, ExchangeKind, MaterializeExec, MaterializedReadExec, ProducerRanges,
    ScalesRuntime, TaskGroups, TaskOutputSpec, TaskVariantsExec, OBJECT_READ_ATTEMPTS,
};
pub use faults::{FaultInjector, FaultRates, InjectedFaults, SeededFaults};
pub use indexed::{PartitionIndex, ShuffleConfig, MAX_OUTPUT_PARTITIONS};
pub(crate) use manifest_decode::ManifestInput;
pub use quota::StorageBudgetRef;
pub use range::{
    choose_splitters, range_window, splitters_schema, CompactBatchesExec, Fixup, RangeConcatExec,
    RangeRouteExec, RangeWindow,
};
pub(crate) use retention::RetentionSweep;
pub use storage::{
    AttemptId, CommittedTask, ObjectCompression, PartitionObject, ScalesStorage, StageManifest,
    Sweep, READ_CHUNK_BYTES, WRITE_CHUNK_BYTES,
};
