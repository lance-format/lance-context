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
    BoundDataset, CacheFigures, DatasetOpener, DatasetOpenerConfig, LanceDatasetOpener,
    OpenerCaches, VersionRef,
};
pub use exec::{LanceScanExec, ScanWork};
pub use provider::{LanceSqlTableProvider, ScanConfig};
pub(crate) use runtime_filter::{
    configure as configure_runtime_filters, stays_on as runtime_filter_stays_on, within_task,
    LISTED_KEYS as RUNTIME_FILTER_LISTED_KEYS,
};
pub use runtime_filter::{NullEqualJoinFilters, RuntimeFilterCarry, RuntimeFilterOptions};
pub use sample::{FilterSample, SampleConfig};
pub use spec::{LanceScanSpec, ScanOptions};
pub use split::{split_for_tasks, split_fragments, verify_disjoint_cover, FragmentWork};
