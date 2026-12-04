//! The serializable description of one Lance scan leaf.

use arrow_schema::SchemaRef;
use datafusion::logical_expr::Expr;

use super::binding::VersionRef;

/// Everything a node needs to run its share of a version-bound Lance scan.
///
/// The specification references data only by URI and version; each node
/// supplies its own storage configuration, so plans never carry credentials.
#[derive(Debug, Clone, PartialEq)]
pub struct LanceScanSpec {
    /// Fully qualified SQL table name, for display and errors.
    pub table: String,
    /// The bound dataset version.
    pub dataset: VersionRef,
    /// Projected dataset column names, in output order. Empty for scans that
    /// only need row counts.
    pub columns: Vec<String>,
    /// Filter evaluated by Lance (index lookups plus refinement). Only filters
    /// the provider declared exact are placed here.
    pub filter: Option<Expr>,
    /// Row limit hint: each partition may stop after this many rows. A global
    /// limit above the scan still applies.
    pub limit: Option<usize>,
    /// Fragment ids read by each local output partition. Partitions are
    /// disjoint; an empty partition produces an empty stream.
    pub partitions: Vec<Vec<u64>>,
    /// Output schema: the projected columns of the bound version.
    pub schema: SchemaRef,
    /// Execution tuning that does not change results.
    pub options: ScanOptions,
}

impl LanceScanSpec {
    /// Every fragment id this scan reads, across all partitions.
    pub fn fragment_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.partitions.iter().flatten().copied()
    }

    /// Number of fragments this scan reads.
    pub fn fragment_count(&self) -> usize {
        self.partitions.iter().map(Vec::len).sum()
    }
}

/// Scan tuning knobs. None of them change the rows a scan produces.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScanOptions {
    /// Target rows per output batch; defaults to the session batch size.
    pub batch_size: Option<usize>,
    /// Number of fragments each partition reads ahead.
    pub fragment_readahead: Option<usize>,
}
