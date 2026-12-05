//! SQL catalog over the configured store registries.
//!
//! Tables are named `<catalog>.<store_kind>.<store_name>`: the catalog name is
//! configurable (default `lance`) and every configured store kind is a schema.
//! Names follow DataFusion's identifier rules: unquoted identifiers are
//! lower-cased, and names with upper-case letters or other characters must be
//! quoted, for example `lance.rollout."Exp-1"`.
//!
//! The directory says which tables exist and where they are stored. Column
//! schemas, fragments and versions come from each dataset's manifest. Each
//! query binds every referenced table to one version (see [`QueryBindings`]).

mod bindings;
mod directory;
mod provider;

pub use bindings::{QueryBindings, TableBinding, TableKey};
pub use directory::{DirectoryEntry, DirectoryResult, StaticDirectory, TableDirectory};
pub use provider::{LanceCatalog, LanceSchema, ListingScope};
