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
//! query on its owner.

mod coordinator;
mod exec;
mod storage;

pub use coordinator::{
    ProgressSnapshot, ScalesConfig, ScalesExec, ScalesProgress, StageSummary, TaskPlacement,
    LATE_WRITE_GRACE,
};
pub use exec::{
    objects_for, specialize_for_task, written_objects, written_schema, ExchangeKind,
    MaterializeExec, MaterializedReadExec, ScalesRuntime, TaskOutputSpec, TaskVariantsExec,
};
pub use storage::{
    AttemptId, CommittedTask, ObjectCompression, PartitionObject, ScalesStorage, StageManifest,
    READ_CHUNK_BYTES, WRITE_CHUNK_BYTES,
};
