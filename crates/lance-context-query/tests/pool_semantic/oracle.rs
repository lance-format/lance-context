//! The oracle: the rows each generated query returns, computed in plain Rust
//! from the generated rows by SQL's rules (three-valued logic, NULL groups,
//! set operations whose NULLs are equal, outer joins that pad with NULLs,
//! NOT IN's treatment of NULLs, NULLs ordered as larger than any value
//! unless a key says otherwise, and window frames and peers). It shares
//! nothing with the engine or DataFusion.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use super::cases::{
    Agg, Aggregate, Col, Expr, Func, Join, JoinKind, Query, Select, Semi, SetKind, SetOp, SortKey,
    Star, SubKind, TopK, Window, WindowFunc,
};
use super::data::{Table, Tables};
use super::values::{compare, Row, Val};

pub fn evaluate(query: &Query, tables: &Tables) -> Vec<Row> {
    match query {
        Query::Select(query) => select(query, tables),
        Query::Aggregate(query) => aggregate(query, tables),
        Query::SetOp(query) => set_op(query, tables),
        Query::Join(query) => join(query, tables),
        Query::Semi(query) => semi(query, tables),
        Query::TopK(query) => top_k(query, tables),
        Query::Window(query) => window(query, tables),
        Query::Star(query) => star(query, tables),
    }
}

/// What `expr` is (true, false, or unknown as `None`) for the row `get`
/// reads columns from.
fn truth(expr: &Expr, get: &dyn Fn(Col) -> Val) -> Option<bool> {
    match expr {
        Expr::Cmp(col, op, value) => compare(&get(*col), value).map(|ordering| op.holds(ordering)),
        Expr::IsNull(col, negated) => Some(get(*col).is_null() != *negated),
        Expr::In(col, list, negated) => {
            let value = get(*col);
            let found = list
                .iter()
                .any(|item| compare(&value, item) == Some(Ordering::Equal));
            let unknown = value.is_null() || list.iter().any(Val::is_null);
            let member = if found {
                Some(true)
            } else if unknown {
                None
            } else {
                Some(false)
            };
            member.map(|member| member != *negated)
        }
        Expr::Between(col, low, high) => {
            let value = get(*col);
            Some(
                compare(&value, low)? != Ordering::Less
                    && compare(&value, high)? != Ordering::Greater,
            )
        }
        Expr::Prefix(col, prefix) => get(*col)
            .as_str()
            .map(|value| value.starts_with(prefix.as_str())),
        Expr::And(a, b) => match (truth(a, get), truth(b, get)) {
            (Some(false), _) | (_, Some(false)) => Some(false),
            (Some(true), Some(true)) => Some(true),
            _ => None,
        },
        Expr::Or(a, b) => match (truth(a, get), truth(b, get)) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        },
        Expr::Not(a) => truth(a, get).map(|value| !value),
    }
}

/// Whether a row passes `filter`: only a true predicate keeps it.
fn passes(filter: &Option<Expr>, get: &dyn Fn(Col) -> Val) -> bool {
    filter
        .as_ref()
        .is_none_or(|filter| truth(filter, get) == Some(true))
}

/// Reads a column of `row` of `table`, whatever alias names it.
fn reader<'a>(table: &'a Table, row: &'a Row) -> impl Fn(Col) -> Val + 'a {
    move |col: Col| row[table.index(col.name)].clone()
}

/// Reads a column of a joined pair: `f` names the `facts` row, `d` the other;
/// a side an outer join padded reads NULL.
fn pair_reader<'a>(
    facts: &'a Table,
    right: &'a Table,
    left_row: Option<&'a Row>,
    right_row: Option<&'a Row>,
) -> impl Fn(Col) -> Val + 'a {
    move |col: Col| {
        let (table, row) = match col.alias {
            "f" => (facts, left_row),
            "d" => (right, right_row),
            other => panic!("no table aliased {other}"),
        };
        row.map_or(Val::Null, |row| row[table.index(col.name)].clone())
    }
}

/// The rows once each, in the order first seen; NULLs are equal.
fn distinct(rows: Vec<Row>) -> Vec<Row> {
    let mut seen = HashSet::new();
    rows.into_iter()
        .filter(|row| seen.insert(row.clone()))
        .collect()
}

fn select(query: &Select, tables: &Tables) -> Vec<Row> {
    let table = tables.get(query.table);
    let columns: Vec<usize> = query.columns.iter().map(|name| table.index(name)).collect();
    let rows: Vec<Row> = table
        .rows
        .iter()
        .filter(|row| passes(&query.filter, &reader(table, row)))
        .map(|row| columns.iter().map(|index| row[*index].clone()).collect())
        .collect();
    if query.distinct {
        distinct(rows)
    } else {
        rows
    }
}

/// An aggregate over a group's rows: counts count rows or non-NULL values;
/// the others skip NULLs and are NULL without values. Averages are sums
/// over counts as doubles.
fn compute(agg: Agg, table: &Table, rows: &[&Row]) -> Val {
    if agg.func == Func::CountStar {
        return Val::Int(rows.len() as i64);
    }
    let index = table.index(agg.column);
    let values: Vec<&Val> = rows
        .iter()
        .map(|row| &row[index])
        .filter(|value| !value.is_null())
        .collect();
    let sum = || -> Val {
        match values.first() {
            None => Val::Null,
            Some(Val::Int(_)) => Val::Int(
                values
                    .iter()
                    .map(|value| value.as_int().unwrap())
                    .try_fold(0i64, i64::checked_add)
                    .expect("sums fit in a BIGINT"),
            ),
            Some(Val::Float(_)) => {
                Val::float(values.iter().map(|value| value.as_float().unwrap()).sum())
            }
            Some(other) => panic!("no sum of {other:?}"),
        }
    };
    match agg.func {
        Func::CountStar => unreachable!(),
        Func::Count => Val::Int(values.len() as i64),
        Func::CountDistinct => Val::Int(values.iter().collect::<HashSet<_>>().len() as i64),
        Func::Sum => sum(),
        Func::Min => values
            .iter()
            .min()
            .map_or(Val::Null, |value| (*value).clone()),
        Func::Max => values
            .iter()
            .max()
            .map_or(Val::Null, |value| (*value).clone()),
        Func::Avg => match sum() {
            Val::Null => Val::Null,
            Val::Int(total) => Val::float(total as f64 / values.len() as f64),
            Val::Float(total) => Val::float(total / values.len() as f64),
            other => panic!("no average of {other:?}"),
        },
    }
}

/// Groups (one over every row without keys, even none; one per key
/// otherwise, NULL a key like any other) and their aggregates.
fn aggregate(query: &Aggregate, tables: &Tables) -> Vec<Row> {
    let table = tables.get(query.table);
    let rows: Vec<&Row> = table
        .rows
        .iter()
        .filter(|row| passes(&query.filter, &reader(table, row)))
        .collect();
    let keys: Vec<usize> = query.keys.iter().map(|name| table.index(name)).collect();
    let mut groups: Vec<(Row, Vec<&Row>)> = Vec::new();
    if keys.is_empty() {
        groups.push((Vec::new(), rows));
    } else {
        let mut positions: HashMap<Row, usize> = HashMap::new();
        for row in rows {
            let key: Row = keys.iter().map(|index| row[*index].clone()).collect();
            let position = *positions.entry(key.clone()).or_insert_with(|| {
                groups.push((key, Vec::new()));
                groups.len() - 1
            });
            groups[position].1.push(row);
        }
    }
    groups
        .into_iter()
        .filter(|(_, rows)| query.having.is_none_or(|count| rows.len() as i64 > count))
        .map(|(mut key, rows)| {
            key.extend(
                query
                    .aggregates
                    .iter()
                    .map(|agg| compute(*agg, table, &rows)),
            );
            key
        })
        .collect()
}

/// Set operations compare whole rows, NULLs equal; all but UNION ALL return
/// each row once.
fn set_op(query: &SetOp, tables: &Tables) -> Vec<Row> {
    let left = select(&query.left, tables);
    let right = select(&query.right, tables);
    match query.kind {
        SetKind::UnionAll => left.into_iter().chain(right).collect(),
        SetKind::Union => distinct(left.into_iter().chain(right).collect()),
        SetKind::Intersect | SetKind::Except => {
            let right: HashSet<Row> = right.into_iter().collect();
            let keep = query.kind == SetKind::Intersect;
            distinct(left)
                .into_iter()
                .filter(|row| right.contains(row) == keep)
                .collect()
        }
    }
}

/// Whether a pair of rows joins: equal keys (NULL equals nothing, or NULL
/// when null-safe) and a true extra condition.
fn joins(query: &Join, facts: &Table, right: &Table, left_row: &Row, right_row: &Row) -> bool {
    let keys = query.keys.iter().all(|(left, other)| {
        let (a, b) = (&left_row[facts.index(left)], &right_row[right.index(other)]);
        if query.null_safe {
            (a.is_null() && b.is_null()) || compare(a, b) == Some(Ordering::Equal)
        } else {
            compare(a, b) == Some(Ordering::Equal)
        }
    });
    keys && passes(
        &query.on,
        &pair_reader(facts, right, Some(left_row), Some(right_row)),
    )
}

/// Nested loops over the (sampled) `facts` rows and the other table's;
/// outer joins add the rows of their preserved sides that joined nothing,
/// padded with NULLs; the WHERE filter applies to the joined rows.
fn join(query: &Join, tables: &Tables) -> Vec<Row> {
    let facts = &tables.facts;
    let right = tables.get(query.right);
    let id = facts.index("id");
    let left_rows: Vec<&Row> = facts
        .rows
        .iter()
        .filter(|row| {
            query
                .sample
                .is_none_or(|(modulus, remainder)| row[id].as_int().unwrap() % modulus == remainder)
        })
        .collect();
    let keep_left = matches!(query.kind, JoinKind::Left | JoinKind::Full);
    let keep_right = matches!(query.kind, JoinKind::Right | JoinKind::Full);
    let mut right_joined = vec![false; right.rows.len()];
    let mut pairs: Vec<(Option<&Row>, Option<&Row>)> = Vec::new();
    for left_row in left_rows {
        let mut joined = false;
        for (position, right_row) in right.rows.iter().enumerate() {
            if joins(query, facts, right, left_row, right_row) {
                pairs.push((Some(left_row), Some(right_row)));
                joined = true;
                right_joined[position] = true;
            }
        }
        if !joined && keep_left {
            pairs.push((Some(left_row), None));
        }
    }
    if keep_right {
        for (right_row, joined) in right.rows.iter().zip(&right_joined) {
            if !joined {
                pairs.push((None, Some(right_row)));
            }
        }
    }
    pairs
        .into_iter()
        .filter_map(|(left_row, right_row)| {
            let get = pair_reader(facts, right, left_row, right_row);
            passes(&query.filter, &get).then(|| query.columns.iter().map(|col| get(*col)).collect())
        })
        .collect()
}

/// IN and EXISTS keep the rows whose key equals a subquery key (a NULL key
/// equals none); NOT EXISTS keeps the others. NOT IN keeps every row when
/// the subquery is empty, and otherwise only rows whose key is not NULL,
/// equals no subquery key, and when the subquery holds no NULL: a NULL
/// makes the comparison unknown.
fn semi(query: &Semi, tables: &Tables) -> Vec<Row> {
    let (facts, dims) = (&tables.facts, &tables.dims);
    let (left, right) = (facts.index(query.key.0), dims.index(query.key.1));
    let inner: Vec<&Val> = dims
        .rows
        .iter()
        .filter(|row| passes(&query.inner, &reader(dims, row)))
        .map(|row| &row[right])
        .collect();
    let inner_null = inner.iter().any(|value| value.is_null());
    let keep = |key: &Val| {
        let found = inner
            .iter()
            .any(|value| compare(key, value) == Some(Ordering::Equal));
        match query.kind {
            SubKind::In | SubKind::Exists => found,
            SubKind::NotExists => !found,
            SubKind::NotIn => inner.is_empty() || (!key.is_null() && !found && !inner_null),
        }
    };
    let columns: Vec<usize> = query.columns.iter().map(|name| facts.index(name)).collect();
    facts
        .rows
        .iter()
        .filter(|row| keep(&row[left]))
        .map(|row| columns.iter().map(|index| row[*index].clone()).collect())
        .collect()
}

/// How two values order under `key`: NULLs before or after every value as
/// the key says, whatever its direction; values by SQL's comparison,
/// reversed when descending. Two NULLs are peers.
fn sort_order(key: SortKey, a: &Val, b: &Val) -> Ordering {
    match (a.is_null(), b.is_null()) {
        (true, true) => Ordering::Equal,
        (true, false) if key.nulls_first() => Ordering::Less,
        (true, false) => Ordering::Greater,
        (false, true) if key.nulls_first() => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            let ordering = compare(a, b).expect("values of one column compare");
            if key.descending {
                ordering.reverse()
            } else {
                ordering
            }
        }
    }
}

/// How two rows of `table` order under `keys`.
fn rows_order(keys: &[SortKey], table: &Table, a: &Row, b: &Row) -> Ordering {
    keys.iter()
        .map(|key| {
            let index = table.index(key.column);
            sort_order(*key, &a[index], &b[index])
        })
        .find(|ordering| ordering.is_ne())
        .unwrap_or(Ordering::Equal)
}

/// The filtered rows sorted by the keys, then `offset` skipped and `limit`
/// kept.
fn top_k(query: &TopK, tables: &Tables) -> Vec<Row> {
    let facts = &tables.facts;
    let mut rows: Vec<&Row> = facts
        .rows
        .iter()
        .filter(|row| passes(&query.filter, &reader(facts, row)))
        .collect();
    rows.sort_by(|a, b| rows_order(&query.keys, facts, a, b));
    let columns: Vec<usize> = query.columns.iter().map(|name| facts.index(name)).collect();
    rows.into_iter()
        .skip(query.offset)
        .take(query.limit)
        .map(|row| columns.iter().map(|index| row[*index].clone()).collect())
        .collect()
}

/// Each filtered row's `id` and window value. Rows partition by the
/// partition columns (NULLs one partition) and sort by the order keys;
/// peers are rows the keys do not order. row_number counts positions; rank
/// is one more than the rows before the row's peers, dense_rank one more
/// than the peer groups before; lag and lead read the row `offset`
/// positions away, NULL past the partition's edge; an aggregate covers its
/// ROWS frame, without a frame the partition up to the row's last peer
/// when ordered, and the whole partition when not.
fn window(query: &Window, tables: &Tables) -> Vec<Row> {
    let facts = &tables.facts;
    let partition: Vec<usize> = query
        .partition
        .iter()
        .map(|name| facts.index(name))
        .collect();
    let mut partitions: HashMap<Row, Vec<&Row>> = HashMap::new();
    for row in facts
        .rows
        .iter()
        .filter(|row| passes(&query.filter, &reader(facts, row)))
    {
        let key: Row = partition.iter().map(|index| row[*index].clone()).collect();
        partitions.entry(key).or_default().push(row);
    }
    let id = facts.index("id");
    let mut out = Vec::new();
    for mut members in partitions.into_values() {
        members.sort_by(|a, b| rows_order(&query.order, facts, a, b));
        let count = members.len();
        let peers = |a: usize, b: usize| {
            rows_order(&query.order, facts, members[a], members[b]) == Ordering::Equal
        };
        // The first and last positions of each row's peer group.
        let mut first = vec![0; count];
        for position in 1..count {
            first[position] = if peers(position - 1, position) {
                first[position - 1]
            } else {
                position
            };
        }
        let mut last = vec![count.saturating_sub(1); count];
        for position in (0..count.saturating_sub(1)).rev() {
            last[position] = if peers(position, position + 1) {
                last[position + 1]
            } else {
                position
            };
        }
        let mut groups = 0;
        for position in 0..count {
            if first[position] == position {
                groups += 1;
            }
            let value = match query.func {
                WindowFunc::RowNumber => Val::Int(position as i64 + 1),
                WindowFunc::Rank => Val::Int(first[position] as i64 + 1),
                WindowFunc::DenseRank => Val::Int(groups),
                WindowFunc::Lag(offset) => position.checked_sub(offset).map_or(Val::Null, |at| {
                    members[at][facts.index(query.column)].clone()
                }),
                WindowFunc::Lead(offset) => members
                    .get(position + offset)
                    .map_or(Val::Null, |row| row[facts.index(query.column)].clone()),
                WindowFunc::Agg(func) => {
                    let (from, to) = match query.frame {
                        Some(frame) => {
                            let at = position as i64;
                            (
                                frame.start.map_or(0, |start| (at + start).max(0)),
                                frame.end.map_or(count as i64 - 1, |end| {
                                    (at + end).min(count as i64 - 1)
                                }),
                            )
                        }
                        None if query.order.is_empty() => (0, count as i64 - 1),
                        None => (0, last[position] as i64),
                    };
                    let rows: &[&Row] = if from <= to {
                        &members[from as usize..=to as usize]
                    } else {
                        &[]
                    };
                    compute(
                        Agg {
                            func,
                            column: query.column,
                        },
                        facts,
                        rows,
                    )
                }
            };
            out.push(vec![members[position][id].clone(), value]);
        }
    }
    out
}

/// `facts` joined with `dims` on `k` and with `tags` on `g` (NULL keys join
/// nothing; a left join keeps the pairs no tag matched, with NULLs for the
/// tag), filtered, grouped by the keys, and aggregated over the joined
/// rows' `facts` columns.
fn star(query: &Star, tables: &Tables) -> Vec<Row> {
    let (facts, dims, tags) = (&tables.facts, &tables.dims, &tables.tags);
    let by_key = |table: &'_ Table, column: &str| {
        let index = table.index(column);
        let mut rows: HashMap<Val, Vec<usize>> = HashMap::new();
        for (position, row) in table.rows.iter().enumerate() {
            if !row[index].is_null() {
                rows.entry(row[index].clone()).or_default().push(position);
            }
        }
        rows
    };
    let (dims_by_k, tags_by_g) = (by_key(dims, "k"), by_key(tags, "g"));
    let (k, g) = (facts.index("k"), facts.index("g"));
    let none = Vec::new();
    let mut groups: Vec<(Row, Vec<&Row>)> = Vec::new();
    let mut positions: HashMap<Row, usize> = HashMap::new();
    for fact in &facts.rows {
        let matched_dims = dims_by_k.get(&fact[k]).unwrap_or(&none);
        let matched_tags = tags_by_g.get(&fact[g]).unwrap_or(&none);
        let mut tag_rows: Vec<Option<&Row>> = matched_tags
            .iter()
            .map(|position| Some(&tags.rows[*position]))
            .collect();
        if tag_rows.is_empty() && query.tags_join == JoinKind::Left {
            tag_rows.push(None);
        }
        for dim in matched_dims.iter().map(|position| &dims.rows[*position]) {
            for tag in &tag_rows {
                let get = |col: Col| match col.alias {
                    "f" => fact[facts.index(col.name)].clone(),
                    "d" => dim[dims.index(col.name)].clone(),
                    "t" => tag.map_or(Val::Null, |tag| tag[tags.index(col.name)].clone()),
                    other => panic!("no table aliased {other}"),
                };
                if !passes(&query.filter, &get) {
                    continue;
                }
                let key: Row = query.keys.iter().map(|col| get(*col)).collect();
                let position = *positions.entry(key.clone()).or_insert_with(|| {
                    groups.push((key, Vec::new()));
                    groups.len() - 1
                });
                groups[position].1.push(fact);
            }
        }
    }
    groups
        .into_iter()
        .map(|(mut key, rows)| {
            key.extend(
                query
                    .aggregates
                    .iter()
                    .map(|agg| compute(*agg, facts, &rows)),
            );
            key
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::cases::Frame;
    use super::super::data::{Column, Kind};
    use super::*;

    fn table(name: &'static str, columns: &[(&'static str, Kind)], rows: Vec<Row>) -> Table {
        Table {
            name,
            columns: columns
                .iter()
                .map(|&(column, kind)| Column {
                    name: column,
                    kind,
                    nullable: true,
                })
                .collect(),
            rows,
            uri: String::new(),
            fragments: 1,
        }
    }

    fn ints(values: &[Option<i64>]) -> Row {
        values
            .iter()
            .map(|value| value.map_or(Val::Null, Val::Int))
            .collect()
    }

    /// facts: ids 1 to 4 with keys 1, NULL, 2 and 2; dims: ids 10 to 12
    /// with keys 2, NULL and 3.
    fn tables() -> Tables {
        let facts = table(
            "facts",
            &[("id", Kind::Int64), ("k", Kind::Int32)],
            vec![
                ints(&[Some(1), Some(1)]),
                ints(&[Some(2), None]),
                ints(&[Some(3), Some(2)]),
                ints(&[Some(4), Some(2)]),
            ],
        );
        let dims = table(
            "dims",
            &[
                ("id", Kind::Int64),
                ("k", Kind::Int64),
                ("w", Kind::Float64),
            ],
            vec![
                vec![Val::Int(10), Val::Int(2), Val::Float(1.0)],
                vec![Val::Int(11), Val::Null, Val::Float(2.0)],
                vec![Val::Int(12), Val::Int(3), Val::Null],
            ],
        );
        let tags = table("tags", &[("g", Kind::Int32)], vec![ints(&[None])]);
        Tables { facts, dims, tags }
    }

    fn k(alias: &'static str) -> Col {
        Col { alias, name: "k" }
    }

    fn sorted(mut rows: Vec<Row>) -> Vec<Row> {
        rows.sort();
        rows
    }

    fn ids(query: Query, tables: &Tables) -> Vec<Row> {
        sorted(evaluate(&query, tables))
    }

    fn where_k(filter: Expr) -> Query {
        Query::Select(Select {
            table: "facts",
            columns: vec!["id"],
            filter: Some(filter),
            distinct: false,
        })
    }

    fn one(values: &[i64]) -> Vec<Row> {
        values.iter().map(|value| vec![Val::Int(*value)]).collect()
    }

    /// Three-valued logic: NULL compares as unknown, an IN list with a NULL
    /// is never false, NOT and AND keep unknown, OR with true is true.
    #[test]
    fn the_oracle_follows_sql_null_semantics_in_predicates() {
        let tables = tables();
        let in_list = |negated| Expr::In(k(""), vec![Val::Int(1), Val::Null], negated);
        assert_eq!(ids(where_k(in_list(false)), &tables), one(&[1]));
        assert_eq!(ids(where_k(in_list(true)), &tables), one(&[]));
        let equal_one = || Expr::Cmp(k(""), super::super::cases::Op::Eq, Val::Int(1));
        assert_eq!(
            ids(where_k(Expr::Not(Box::new(equal_one()))), &tables),
            one(&[3, 4])
        );
        let or_null = Expr::Or(Box::new(equal_one()), Box::new(Expr::IsNull(k(""), false)));
        assert_eq!(ids(where_k(or_null), &tables), one(&[1, 2]));
        let between = Expr::Between(k(""), Val::Int(2), Val::Int(5));
        assert_eq!(ids(where_k(between), &tables), one(&[3, 4]));
    }

    /// Groups: NULL is a key; a global aggregate over no rows is one row of
    /// a zero count and NULLs, a grouped one is no row; counts skip NULLs.
    #[test]
    fn the_oracle_follows_sql_null_semantics_in_aggregates() {
        let tables = tables();
        let agg = |func, column| Agg { func, column };
        let query = |keys: Vec<&'static str>, filter| {
            Query::Aggregate(Aggregate {
                table: "facts",
                keys,
                aggregates: vec![
                    agg(Func::CountStar, ""),
                    agg(Func::Count, "k"),
                    agg(Func::CountDistinct, "k"),
                    agg(Func::Sum, "k"),
                    agg(Func::Avg, "k"),
                ],
                filter,
                having: None,
            })
        };
        assert_eq!(
            evaluate(&query(Vec::new(), None), &tables),
            vec![vec![
                Val::Int(4),
                Val::Int(3),
                Val::Int(2),
                Val::Int(5),
                Val::Float(5.0 / 3.0)
            ]]
        );
        let nothing = || Some(Expr::Cmp(k(""), super::super::cases::Op::Gt, Val::Int(9)));
        assert_eq!(
            evaluate(&query(Vec::new(), nothing()), &tables),
            vec![vec![
                Val::Int(0),
                Val::Int(0),
                Val::Int(0),
                Val::Null,
                Val::Null
            ]]
        );
        assert!(evaluate(&query(vec!["k"], nothing()), &tables).is_empty());
        let grouped = sorted(evaluate(&query(vec!["k"], None), &tables));
        assert_eq!(
            grouped,
            vec![
                vec![
                    Val::Null,
                    Val::Int(1),
                    Val::Int(0),
                    Val::Int(0),
                    Val::Null,
                    Val::Null
                ],
                vec![
                    Val::Int(1),
                    Val::Int(1),
                    Val::Int(1),
                    Val::Int(1),
                    Val::Int(1),
                    Val::Float(1.0)
                ],
                vec![
                    Val::Int(2),
                    Val::Int(2),
                    Val::Int(2),
                    Val::Int(1),
                    Val::Int(4),
                    Val::Float(2.0)
                ],
            ]
        );
    }

    /// Set operations treat NULLs as equal.
    #[test]
    fn the_oracle_follows_sql_null_semantics_in_set_operations() {
        let tables = tables();
        let side = |table| Select {
            table,
            columns: vec!["k"],
            filter: None,
            distinct: false,
        };
        let op = |kind| {
            sorted(evaluate(
                &Query::SetOp(SetOp {
                    left: side("facts"),
                    kind,
                    right: side("dims"),
                }),
                &tables,
            ))
        };
        let keys = |values: &[Option<i64>]| {
            values
                .iter()
                .map(|value| ints(&[*value]))
                .collect::<Vec<_>>()
        };
        assert_eq!(op(SetKind::Intersect), keys(&[None, Some(2)]));
        assert_eq!(op(SetKind::Except), keys(&[Some(1)]));
        assert_eq!(op(SetKind::Union), keys(&[None, Some(1), Some(2), Some(3)]));
        assert_eq!(op(SetKind::UnionAll).len(), 7);
    }

    /// Joins: NULL keys join nothing but null-safe; outer joins pad the
    /// rows that joined nothing.
    #[test]
    fn the_oracle_follows_sql_null_semantics_in_joins() {
        let tables = tables();
        let join = |kind, null_safe| {
            sorted(evaluate(
                &Query::Join(Join {
                    kind,
                    right: "dims",
                    sample: None,
                    keys: vec![("k", "k")],
                    null_safe,
                    on: None,
                    filter: None,
                    columns: vec![
                        Col {
                            alias: "f",
                            name: "id",
                        },
                        Col {
                            alias: "d",
                            name: "id",
                        },
                    ],
                }),
                &tables,
            ))
        };
        let pairs = |values: &[(Option<i64>, Option<i64>)]| {
            values
                .iter()
                .map(|(a, b)| ints(&[*a, *b]))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            join(JoinKind::Inner, false),
            pairs(&[(Some(3), Some(10)), (Some(4), Some(10))])
        );
        assert_eq!(
            join(JoinKind::Inner, true),
            pairs(&[
                (Some(2), Some(11)),
                (Some(3), Some(10)),
                (Some(4), Some(10))
            ])
        );
        assert_eq!(
            join(JoinKind::Left, false),
            pairs(&[
                (Some(1), None),
                (Some(2), None),
                (Some(3), Some(10)),
                (Some(4), Some(10))
            ])
        );
        assert_eq!(
            join(JoinKind::Full, false),
            pairs(&[
                (None, Some(11)),
                (None, Some(12)),
                (Some(1), None),
                (Some(2), None),
                (Some(3), Some(10)),
                (Some(4), Some(10)),
            ])
        );
    }

    /// NOT IN returns nothing when the subquery holds a NULL, every row
    /// (NULL keys too) when it is empty, and otherwise the rows with a key
    /// outside it; NOT EXISTS keeps NULL keys.
    #[test]
    fn the_oracle_follows_sql_null_semantics_in_subqueries() {
        let tables = tables();
        let semi = |kind, inner| {
            ids(
                Query::Semi(Semi {
                    kind,
                    key: ("k", "k"),
                    inner,
                    columns: vec!["id"],
                }),
                &tables,
            )
        };
        assert_eq!(semi(SubKind::NotIn, None), one(&[]));
        let no_null = || Some(Expr::IsNull(k("d"), true));
        assert_eq!(semi(SubKind::NotIn, no_null()), one(&[1]));
        let empty = Some(Expr::Cmp(
            Col {
                alias: "d",
                name: "w",
            },
            super::super::cases::Op::Gt,
            Val::Float(1000.0),
        ));
        assert_eq!(semi(SubKind::NotIn, empty), one(&[1, 2, 3, 4]));
        assert_eq!(semi(SubKind::In, None), one(&[3, 4]));
        assert_eq!(semi(SubKind::Exists, no_null()), one(&[3, 4]));
        assert_eq!(semi(SubKind::NotExists, None), one(&[1, 2]));
    }

    fn key(column: &'static str, descending: bool, nulls_first: Option<bool>) -> SortKey {
        SortKey {
            column,
            descending,
            nulls_first,
        }
    }

    /// NULLs sort last ascending and first descending unless a key places
    /// them; OFFSET skips before LIMIT keeps.
    #[test]
    fn the_oracle_orders_nulls_as_keys_place_them() {
        let tables = tables();
        let ordered = |keys: Vec<SortKey>, limit: usize, offset: usize| {
            evaluate(
                &Query::TopK(TopK {
                    columns: vec!["id"],
                    filter: None,
                    keys,
                    limit,
                    offset,
                }),
                &tables,
            )
        };
        let id = |descending| key("id", descending, None);
        assert_eq!(
            ordered(vec![key("k", false, None), id(false)], 10, 0),
            one(&[1, 3, 4, 2])
        );
        assert_eq!(
            ordered(vec![key("k", true, None), id(true)], 10, 0),
            one(&[2, 4, 3, 1])
        );
        assert_eq!(
            ordered(vec![key("k", false, Some(true)), id(true)], 10, 0),
            one(&[2, 1, 4, 3])
        );
        assert_eq!(
            ordered(vec![key("k", true, Some(false)), id(false)], 2, 1),
            one(&[4, 1])
        );
        assert_eq!(ordered(vec![id(false)], 0, 0), one(&[]));
    }

    /// Peers (NULLs among them) share rank, dense_rank and the default
    /// frame's aggregate; row_number, lag and lead count positions in a
    /// partition, NULL past its edges; a ROWS frame wholly before or after
    /// the row is empty at a partition's edge: a NULL sum and a zero count.
    #[test]
    fn the_oracle_numbers_window_rows_by_peers_and_frames() {
        let tables = tables();
        let window = |func, column, partition: Vec<&'static str>, order, frame| {
            sorted(evaluate(
                &Query::Window(Window {
                    func,
                    column,
                    partition,
                    order,
                    frame,
                    filter: None,
                }),
                &tables,
            ))
        };
        let by_id = |values: &[Option<i64>]| -> Vec<Row> {
            values
                .iter()
                .enumerate()
                .map(|(index, value)| ints(&[Some(index as i64 + 1), *value]))
                .collect()
        };
        let by_k = || vec![key("k", false, None)];
        let by_id_order = || vec![key("id", false, None)];
        // In k order: ids 1 (k 1), 3 and 4 (k 2, peers), then 2 (NULL).
        assert_eq!(
            window(WindowFunc::Rank, "", Vec::new(), by_k(), None),
            by_id(&[Some(1), Some(4), Some(2), Some(2)])
        );
        assert_eq!(
            window(WindowFunc::DenseRank, "", Vec::new(), by_k(), None),
            by_id(&[Some(1), Some(3), Some(2), Some(2)])
        );
        assert_eq!(
            window(WindowFunc::Agg(Func::Sum), "k", Vec::new(), by_k(), None),
            by_id(&[Some(1), Some(5), Some(5), Some(5)])
        );
        assert_eq!(
            window(
                WindowFunc::Agg(Func::Count),
                "k",
                Vec::new(),
                Vec::new(),
                None
            ),
            by_id(&[Some(3), Some(3), Some(3), Some(3)])
        );
        assert_eq!(
            window(WindowFunc::Lag(1), "k", Vec::new(), by_id_order(), None),
            by_id(&[None, Some(1), None, Some(2)])
        );
        assert_eq!(
            window(WindowFunc::Lead(2), "k", Vec::new(), by_id_order(), None),
            by_id(&[Some(2), Some(2), None, None])
        );
        let before = Frame {
            start: Some(-2),
            end: Some(-1),
        };
        assert_eq!(
            window(
                WindowFunc::Agg(Func::Sum),
                "k",
                Vec::new(),
                by_id_order(),
                Some(before)
            ),
            by_id(&[None, Some(1), Some(1), Some(2)])
        );
        let after = Frame {
            start: Some(1),
            end: Some(3),
        };
        assert_eq!(
            window(
                WindowFunc::Agg(Func::Count),
                "k",
                Vec::new(),
                by_id_order(),
                Some(after)
            ),
            by_id(&[Some(2), Some(2), Some(1), Some(0)])
        );
        // Partitions by k: {1}, {NULL}, {3, 4}.
        assert_eq!(
            window(WindowFunc::RowNumber, "", vec!["k"], by_id_order(), None),
            by_id(&[Some(1), Some(1), Some(1), Some(2)])
        );
    }

    /// Star joins: NULL keys join no dimension; a fact two dimension rows
    /// match counts twice; a left-joined tag pads with NULL, which groups.
    #[test]
    fn the_oracle_joins_stars_by_sql_null_rules() {
        let facts = table(
            "facts",
            &[
                ("id", Kind::Int64),
                ("k", Kind::Int32),
                ("g", Kind::Int32),
                ("x", Kind::Int64),
            ],
            vec![
                ints(&[Some(1), Some(1), Some(0), Some(10)]),
                ints(&[Some(2), Some(1), None, Some(20)]),
                ints(&[Some(3), Some(2), Some(1), Some(30)]),
                ints(&[Some(4), None, Some(0), Some(40)]),
            ],
        );
        let dims = table(
            "dims",
            &[
                ("id", Kind::Int64),
                ("k", Kind::Int64),
                ("label", Kind::Utf8),
            ],
            vec![
                vec![Val::Int(10), Val::Int(1), Val::str("a")],
                vec![Val::Int(11), Val::Int(1), Val::str("b")],
                vec![Val::Int(12), Val::Null, Val::str("c")],
            ],
        );
        let tags = table(
            "tags",
            &[("g", Kind::Int32), ("name", Kind::Utf8)],
            vec![
                vec![Val::Int(0), Val::str("t0")],
                vec![Val::Null, Val::str("tn")],
            ],
        );
        let tables = Tables { facts, dims, tags };
        let star = |tags_join, key| {
            sorted(evaluate(
                &Query::Star(Star {
                    tags_join,
                    filter: None,
                    keys: vec![key],
                    aggregates: vec![
                        Agg {
                            func: Func::CountStar,
                            column: "",
                        },
                        Agg {
                            func: Func::Sum,
                            column: "x",
                        },
                    ],
                }),
                &tables,
            ))
        };
        let name = Col {
            alias: "t",
            name: "name",
        };
        let label = Col {
            alias: "d",
            name: "label",
        };
        let group = |key: Val, count: i64, sum: i64| vec![key, Val::Int(count), Val::Int(sum)];
        assert_eq!(
            star(JoinKind::Inner, name),
            vec![group(Val::str("t0"), 2, 20)]
        );
        assert_eq!(
            star(JoinKind::Left, name),
            vec![group(Val::Null, 2, 40), group(Val::str("t0"), 2, 20)]
        );
        assert_eq!(
            star(JoinKind::Left, label),
            vec![group(Val::str("a"), 2, 30), group(Val::str("b"), 2, 30)]
        );
    }
}
