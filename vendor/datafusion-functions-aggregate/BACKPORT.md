# DataFusion 54.1 sliding MIN over frames without values

This directory is the crates.io `datafusion-functions-aggregate` 54.1.0
package, with its original Apache license, notice and source attribution. The
archive SHA-256 is
`89bc17041e424a47ed062f43df24d84aab8b57c4c3221e5c1a5eef46d6c5718b`, the checksum
Cargo.lock recorded for the registry package. The package's unused standalone
Cargo.lock is omitted. Features and dependency versions are unchanged; the
workspace patches only this crate. The manifest excludes the registry metadata
names `Cargo.toml.orig` and `.cargo_vcs_info.json` when repackaging, as Cargo
reserves those names. The original `Cargo.toml.orig` remains in this checkout
for provenance; the archive has no `.cargo_vcs_info.json`.

`rustfmt.toml` is the upstream 54.1.0 release's (blob
`c680d9d068d5cc8d6b2f1509b762dbaf37d31edd`, the same file as
`vendor/datafusion-optimizer/rustfmt.toml`). It keeps the upstream 90-column
format when the Python path dependency brings this crate into `cargo fmt --all`.

The Python crate declares this existing transitive dependency by path, as it
does `datafusion-execution` and `datafusion-optimizer`, so Maturin includes the
patch in source distributions. This adds one dependency edge without changing
package versions or resolved features.

Only `src/min_max.rs` changes. It takes upstream commit
[`2028927e1f5fb00f3781eea7cd0f990eddf44639`](https://github.com/apache/datafusion/commit/2028927e1f5fb00f3781eea7cd0f990eddf44639)
("fix: sliding window `min()` returns wrong value for all-NULL windows",
apache/datafusion#23874, by Neil Conway), which 54.1.0 does not include:

- `SlidingMinAccumulator` kept the smallest value it had seen and updated it
  only while its window held a value. It never holds NULLs, so once every value
  had left a frame, a frame of NULLs, or of rows an aggregate's FILTER drops,
  returned the last smallest value instead of NULL. Generated cases found
  `min(y) OVER (ORDER BY y, id ROWS BETWEEN 2 PRECEDING AND 1 PRECEDING)`
  returning a value for rows whose frames hold only NULLs, in every execution
  mode.
- Both sliding accumulators now compute their result from the window, a typed
  NULL when it holds no value, push only values that are not NULL, and retract
  one value per such row, counted from the retracted array's logical nulls
  instead of building a scalar per row. MAX gives the same results as before:
  it kept NULLs in its window, which order below every value, and DataFusion's
  window evaluation returns NULL for an empty frame without asking the
  accumulator.
- `size()` keeps 54.1.0's form, which counts no heap for the window; upstream's
  form at that commit also counts it, through a method 54.1.0 does not have.
- The upstream unit tests `sliding_min_all_null_window` and
  `sliding_max_all_null_window` are added to the crate's tests.

The crate is outside the workspace, so its unit tests do not run with the
workspace's. Its 21 `min_max` unit tests, upstream's two among them, passed for
this change, built on their own beside a copy of the workspace's `Cargo.lock`
with a command-line patch that points `datafusion-execution` at
`vendor/datafusion-execution`, the copy the workspace builds (this build has no
registry copy of that package).

`crates/lance-context-query/tests/engine.rs` compares sliding MIN and MAX over
a Lance table with NULLs with what the same rows give without them
(`sliding_min_and_max_are_null_over_frames_without_values`): frames of the
current row only and of the row before it, over integers, doubles and strings,
in partitions and with a FILTER, plus upstream's own case. It fails with the
unpatched 54.1.0 package: its first query, `SELECT id, min(k) OVER (ORDER BY
id ROWS BETWEEN CURRENT ROW AND CURRENT ROW) FROM t`, returned for each row
whose `k` is NULL the `k` of the row before it (13 for id 1014).

This is a backport of an upstream fix to the 54.1.0 package, not an upgrade.
