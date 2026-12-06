# DataFusion 54.1 spill accounting compatibility patch

This directory is the crates.io `datafusion-execution` 54.1.0 package, with its
original Apache license, notice and source attribution. The archive SHA-256 is
`d8eac0a09bc8d263f52025cad9e001da4d8138d633fa288edda4d06b1772eae6`.
The package's unused standalone Cargo.lock is omitted. Features and dependency
versions are unchanged; the workspace patches only this crate. The manifest
excludes the registry metadata names `Cargo.toml.orig` and `.cargo_vcs_info.json`
when repackaging, as Cargo reserves those names. The original `Cargo.toml.orig`
remains in this checkout for provenance; the archive has no `.cargo_vcs_info.json`.

`rustfmt.toml` is copied unchanged from the upstream 54.1.0 release
([source](https://github.com/apache/datafusion/blob/54.1.0/rustfmt.toml), blob
`c680d9d068d5cc8d6b2f1509b762dbaf37d31edd`). It retains the upstream 90-column
format when the Python path dependency brings this crate into `cargo fmt --all`.

The Python crate explicitly declares this existing transitive dependency by
path so Maturin includes the patch in source distributions. A workspace patch
alone is not traversed by Maturin's path-dependency collector. This adds one
dependency edge without changing package versions or resolved features.

Only `src/disk_manager.rs` changes production behavior:

- Record a file's observed size even when the shared spill quota rejects it,
  so repeated checks and the last drop do not leak the refused write's charge.
- Put the file and counters behind one Arc-owned state. Concurrent final
  handle drops release accounting exactly once.
- Serialize same-file observations across clones and adjust the node counter
  by the size delta, preventing duplicate charges and transient uncharging.
- Increment the active-file count only after temporary-file creation succeeds.

The public API remains compatible with DataFusion 54.1 / Arrow 58.3. Public-API
regressions live in `crates/lance-context-query/tests/spill/accounting.rs`.
All four regressions fail against the unchanged registry package, including
concurrent clone updates and final drops. This patch is a local compatibility
fix, not a claim that it has been accepted upstream.

The quota is checked when callers report file growth after writing. It is not
a filesystem hard quota or a reservation before every write; physical files
may temporarily exceed it until the failed work releases its handles.
