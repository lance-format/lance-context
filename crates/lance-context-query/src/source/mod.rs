//! Version-bound Lance sources.

mod binding;
mod exec;
mod provider;
mod runtime_filter;
mod sample;
mod spec;
mod split;
mod timeline;

pub use binding::{
    BoundDataset, DatasetOpener, DatasetOpenerConfig, LanceDatasetOpener, VersionRef,
};
pub use exec::{LanceScanExec, ScanWork};
pub use provider::{LanceSqlTableProvider, ScanConfig};
pub(crate) use runtime_filter::{configure as configure_runtime_filters, within_task};
pub use runtime_filter::{NullEqualJoinFilters, RuntimeFilterCarry, RuntimeFilterOptions};
pub use sample::{FilterSample, SampleConfig};
pub use spec::{LanceScanSpec, ScanOptions};
pub use split::{split_for_tasks, split_fragments, verify_disjoint_cover, FragmentWork};
