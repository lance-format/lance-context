# DataFusion 54.1 IN-list simplification under SQL's NULL rules

This directory is the crates.io `datafusion-optimizer` 54.1.0 package, with its
original Apache license, notice and source attribution. The archive SHA-256 is
`a0635620b050b81bb92764e99250868f654e2cd5ad1bece413283b3f73c83179`, the checksum
Cargo.lock recorded for the registry package. The package's unused standalone
Cargo.lock is omitted. Features and dependency versions are unchanged; the
workspace patches only this crate. The manifest excludes the registry metadata
names `Cargo.toml.orig` and `.cargo_vcs_info.json` when repackaging, as Cargo
reserves those names. The original `Cargo.toml.orig` remains in this checkout
for provenance; the archive has no `.cargo_vcs_info.json`.

`rustfmt.toml` is the upstream 54.1.0 release's (blob
`c680d9d068d5cc8d6b2f1509b762dbaf37d31edd`, the same file as
`vendor/datafusion-execution/rustfmt.toml`). It keeps the upstream 90-column
format when the Python path dependency brings this crate into `cargo fmt --all`.

The Python crate declares this existing transitive dependency by path, as it
does `datafusion-execution`, so Maturin includes the patch in source
distributions. This adds one dependency edge without changing package versions
or resolved features.

Only `src/simplify_expressions/expr_simplifier.rs` changes:

- The expression simplifier combined two IN lists over one expression as sets:
  `x IN (A) AND x IN (B)` became `x IN (A ∩ B)`, `x IN (A) AND x NOT IN (B)`
  (in either order) `x IN (A - B)`, and `x NOT IN (A) OR x NOT IN (B)`
  `x NOT IN (A ∩ B)`; with no value left, `false` (`true` for the last). Under
  SQL's three-valued logic these hold only for lists of non-NULL literals, and
  the results without values only for a non-NULL `x`:
  - `x NOT IN (B)` is never true when `B` holds a NULL, so neither is
    `x IN ('a') AND x NOT IN ('b', NULL)`; it became `x IN ('a')`, true where
    `x = 'a'`. Generated cases found this in every execution mode.
  - For a NULL `x`, `x IN (1) AND x IN (2)` is NULL; it became `false`, so
    `NOT (x IN (1) AND x IN (2))` and `x NOT IN (1) OR x NOT IN (2)` became true
    for the rows where `x` is NULL.
  - An item that is not a literal can be NULL when evaluated, or equal to
    another item, so lists of them are not sets of values.
- The four combinations now apply only when both lists hold literals other than
  NULL, and a combination without values left is `x IS NULL AND NULL`
  (`x IS NOT NULL OR NULL` for `NOT IN`): false (true) for a non-NULL `x` and
  NULL for a NULL one, which the simplifier reduces to `false` (`true`) when `x`
  is not nullable.
- The unions are unchanged: `x NOT IN (A) AND x NOT IN (B)` to
  `x NOT IN (A ∪ B)`, and the OR of IN lists. `IN` is the OR of its equalities
  and `NOT IN` the AND of its inequalities, so they hold for any lists.
- The crate's own `simplify_inlist` test expects those results: cases 1, 3 and 6
  on the nullable `c1` now give the NULL-preserving forms (case 1 still gives
  `false` on a non-nullable column), and new cases leave lists with a NULL or a
  non-literal item as they are.

The crate is outside the workspace, so its unit tests do not run with the
workspace's, and they were not run for this change: building them here could not
resolve `globset`, which their `insta` dev-dependency needs.
`crates/lance-context-query/tests/engine.rs` checks the forms above through the
public `ExprSimplifier` (`in_list_combinations_keep_null_for_a_null_column`),
and SQL over a Lance table with NULLs and a scalar index, each query compared
with an equivalent predicate without lists to combine
(`in_lists_over_one_column_combine_by_sql_null_rules`). Both fail with
the unpatched 54.1.0 package: the SQL test's first query, `SELECT id FROM t
WHERE k IN (1, 2) AND k NOT IN (2, NULL)`, returned the 25 rows where `k = 1`,
and the simplifier test's first form, `k IN (1, 2, 3, 4) AND k IN (5, 6, 7, 8)`
on the nullable `k`, was `false`.

This patch is a local compatibility fix, not a claim that it has been accepted
upstream.
