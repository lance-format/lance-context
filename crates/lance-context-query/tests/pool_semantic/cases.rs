//! Generated queries. One description renders the SQL every mode runs and
//! is what the oracle evaluates: filters, aggregates, DISTINCT and set
//! operations, joins, IN, EXISTS and NOT IN subqueries, ORDER BY with LIMIT,
//! window functions, and star joins over the generated tables.

use std::cmp::Ordering;

use super::data::{Rng, Table, Tables};
use super::values::Val;

/// A column of one of a query's tables, by the alias the query gives the
/// table (none for a query over one table).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Col {
    pub alias: &'static str,
    pub name: &'static str,
}

impl Col {
    fn sql(self) -> String {
        if self.alias.is_empty() {
            self.name.to_string()
        } else {
            format!("{}.{}", self.alias, self.name)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Op {
    fn sql(self) -> &'static str {
        match self {
            Op::Eq => "=",
            Op::Ne => "<>",
            Op::Lt => "<",
            Op::Le => "<=",
            Op::Gt => ">",
            Op::Ge => ">=",
        }
    }

    pub fn holds(self, ordering: Ordering) -> bool {
        match self {
            Op::Eq => ordering == Ordering::Equal,
            Op::Ne => ordering != Ordering::Equal,
            Op::Lt => ordering == Ordering::Less,
            Op::Le => ordering != Ordering::Greater,
            Op::Gt => ordering == Ordering::Greater,
            Op::Ge => ordering != Ordering::Less,
        }
    }
}

/// A predicate: columns compared with literals, combined with AND, OR and
/// NOT.
#[derive(Debug, Clone)]
pub enum Expr {
    Cmp(Col, Op, Val),
    /// `IS NULL`, or `IS NOT NULL` when negated.
    IsNull(Col, bool),
    /// `IN (list)`, or `NOT IN` when negated.
    In(Col, Vec<Val>, bool),
    Between(Col, Val, Val),
    /// `LIKE 'prefix%'`.
    Prefix(Col, String),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
}

impl Expr {
    fn sql(&self) -> String {
        let not = |negated: bool| if negated { "NOT " } else { "" };
        match self {
            Expr::Cmp(col, op, value) => format!("{} {} {}", col.sql(), op.sql(), value.sql()),
            Expr::IsNull(col, negated) => format!("{} IS {}NULL", col.sql(), not(*negated)),
            Expr::In(col, list, negated) => format!(
                "{} {}IN ({})",
                col.sql(),
                not(*negated),
                list.iter().map(Val::sql).collect::<Vec<_>>().join(", ")
            ),
            Expr::Between(col, low, high) => {
                format!("{} BETWEEN {} AND {}", col.sql(), low.sql(), high.sql())
            }
            Expr::Prefix(col, prefix) => {
                format!("{} LIKE '{}%'", col.sql(), prefix.replace('\'', "''"))
            }
            Expr::And(a, b) => format!("({} AND {})", a.sql(), b.sql()),
            Expr::Or(a, b) => format!("({} OR {})", a.sql(), b.sql()),
            Expr::Not(a) => format!("NOT ({})", a.sql()),
        }
    }

    /// Whether an IN list holds a NULL, which a planner can fold into a
    /// constant.
    fn null_list(&self) -> bool {
        match self {
            Expr::In(_, list, _) => list.iter().any(Val::is_null),
            Expr::And(a, b) | Expr::Or(a, b) => a.null_list() || b.null_list(),
            Expr::Not(a) => a.null_list(),
            _ => false,
        }
    }
}

fn null_list(expr: &Option<Expr>) -> bool {
    expr.as_ref().is_some_and(Expr::null_list)
}

fn filter_sql(keyword: &str, filter: &Option<Expr>) -> String {
    filter.as_ref().map_or(String::new(), |filter| {
        format!(" {keyword} {}", filter.sql())
    })
}

/// `SELECT [DISTINCT] columns FROM table [WHERE filter]`.
#[derive(Debug, Clone)]
pub struct Select {
    pub table: &'static str,
    pub columns: Vec<&'static str>,
    pub filter: Option<Expr>,
    pub distinct: bool,
}

impl Select {
    fn sql(&self) -> String {
        format!(
            "SELECT {}{} FROM {}{}",
            if self.distinct { "DISTINCT " } else { "" },
            self.columns.join(", "),
            self.table,
            filter_sql("WHERE", &self.filter)
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Func {
    CountStar,
    Count,
    CountDistinct,
    Sum,
    Min,
    Max,
    Avg,
}

#[derive(Debug, Clone, Copy)]
pub struct Agg {
    pub func: Func,
    /// Unused by `count(*)`.
    pub column: &'static str,
}

impl Agg {
    fn sql(self) -> String {
        self.over(self.column)
    }

    /// The aggregate of `column`, which names `self.column` (qualified by a
    /// table alias, say).
    fn over(self, column: &str) -> String {
        match self.func {
            Func::CountStar => "count(*)".to_string(),
            Func::Count => format!("count({column})"),
            Func::CountDistinct => format!("count(DISTINCT {column})"),
            Func::Sum => format!("sum({column})"),
            Func::Min => format!("min({column})"),
            Func::Max => format!("max({column})"),
            Func::Avg => format!("avg({column})"),
        }
    }
}

/// `SELECT keys, aggregates FROM table [WHERE filter] [GROUP BY keys]
/// [HAVING count(*) > having]`.
#[derive(Debug, Clone)]
pub struct Aggregate {
    pub table: &'static str,
    pub keys: Vec<&'static str>,
    pub aggregates: Vec<Agg>,
    pub filter: Option<Expr>,
    pub having: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetKind {
    Union,
    UnionAll,
    Intersect,
    Except,
}

/// `left UNION | UNION ALL | INTERSECT | EXCEPT right`.
#[derive(Debug, Clone)]
pub struct SetOp {
    pub left: Select,
    pub kind: SetKind,
    pub right: Select,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinKind {
    Inner,
    Left,
    Right,
    Full,
}

/// `SELECT columns FROM facts f [sampled] kind JOIN right d ON keys [AND on]
/// [WHERE filter]`: `facts` rows can be sampled (`id % m = r`) in a derived
/// table, and keys can be null-safe (`IS NOT DISTINCT FROM`).
#[derive(Debug, Clone)]
pub struct Join {
    pub kind: JoinKind,
    pub right: &'static str,
    pub sample: Option<(i64, i64)>,
    /// Pairs of `facts` and `right` columns.
    pub keys: Vec<(&'static str, &'static str)>,
    pub null_safe: bool,
    pub on: Option<Expr>,
    pub filter: Option<Expr>,
    pub columns: Vec<Col>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubKind {
    In,
    Exists,
    NotExists,
    NotIn,
}

/// `SELECT columns FROM facts f WHERE` a subquery over `dims d` with its
/// `inner` filter: `f.key IN`, `EXISTS` with `d.key = f.key`, `NOT EXISTS`,
/// or `f.key NOT IN`.
#[derive(Debug, Clone)]
pub struct Semi {
    pub kind: SubKind,
    /// The `facts` and `dims` columns compared.
    pub key: (&'static str, &'static str),
    pub inner: Option<Expr>,
    pub columns: Vec<&'static str>,
}

/// An ORDER BY key: a column, its direction, and where NULLs go when the
/// query says so (`None`: last ascending and first descending, as if NULL
/// were larger than every value).
#[derive(Debug, Clone, Copy)]
pub struct SortKey {
    pub column: &'static str,
    pub descending: bool,
    pub nulls_first: Option<bool>,
}

impl SortKey {
    fn sql(self) -> String {
        let direction = if self.descending { " DESC" } else { "" };
        let nulls = match self.nulls_first {
            Some(true) => " NULLS FIRST",
            Some(false) => " NULLS LAST",
            None => "",
        };
        format!("{}{direction}{nulls}", self.column)
    }

    /// Whether NULLs come before values.
    pub fn nulls_first(self) -> bool {
        self.nulls_first.unwrap_or(self.descending)
    }
}

fn order_sql(keys: &[SortKey]) -> String {
    keys.iter()
        .map(|key| key.sql())
        .collect::<Vec<_>>()
        .join(", ")
}

/// `SELECT columns FROM facts [WHERE filter] ORDER BY keys LIMIT limit
/// [OFFSET offset]`. The last key is `id`, so that the order is total and
/// every mode must return the same rows in the same order.
#[derive(Debug, Clone)]
pub struct TopK {
    pub columns: Vec<&'static str>,
    pub filter: Option<Expr>,
    pub keys: Vec<SortKey>,
    pub limit: usize,
    pub offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowFunc {
    RowNumber,
    Rank,
    DenseRank,
    /// `lag(column, offset)`.
    Lag(usize),
    /// `lead(column, offset)`.
    Lead(usize),
    /// An aggregate of `column` over the frame.
    Agg(Func),
}

/// A `ROWS` frame: its bounds relative to the current row (negative ones
/// precede it); `None` is unbounded.
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    pub start: Option<i64>,
    pub end: Option<i64>,
}

impl Frame {
    fn sql(self) -> String {
        let bound = |offset: Option<i64>, unbounded: &str| match offset {
            None => format!("UNBOUNDED {unbounded}"),
            Some(0) => "CURRENT ROW".to_string(),
            Some(offset) if offset < 0 => format!("{} PRECEDING", -offset),
            Some(offset) => format!("{offset} FOLLOWING"),
        };
        format!(
            "ROWS BETWEEN {} AND {}",
            bound(self.start, "PRECEDING"),
            bound(self.end, "FOLLOWING")
        )
    }
}

/// `SELECT id, func OVER ([PARTITION BY partition] [ORDER BY order]
/// [frame]) AS w FROM facts [WHERE filter]`. The functions whose values
/// depend on how peers are ordered (row_number, lag, lead, and aggregates
/// over a ROWS frame) order by `id` last; rank, dense_rank and aggregates
/// over the default frame give peers one value.
#[derive(Debug, Clone)]
pub struct Window {
    pub func: WindowFunc,
    /// The column of lag, lead and aggregates; unused by the others and by
    /// `count(*)`.
    pub column: &'static str,
    pub partition: Vec<&'static str>,
    pub order: Vec<SortKey>,
    pub frame: Option<Frame>,
    pub filter: Option<Expr>,
}

impl Window {
    fn func_sql(&self) -> String {
        let column = self.column;
        match self.func {
            WindowFunc::RowNumber => "row_number()".to_string(),
            WindowFunc::Rank => "rank()".to_string(),
            WindowFunc::DenseRank => "dense_rank()".to_string(),
            WindowFunc::Lag(offset) => format!("lag({column}, {offset})"),
            WindowFunc::Lead(offset) => format!("lead({column}, {offset})"),
            WindowFunc::Agg(func) => Agg { func, column }.sql(),
        }
    }

    fn sql(&self) -> String {
        let mut over = Vec::new();
        if !self.partition.is_empty() {
            over.push(format!("PARTITION BY {}", self.partition.join(", ")));
        }
        if !self.order.is_empty() {
            over.push(format!("ORDER BY {}", order_sql(&self.order)));
        }
        if let Some(frame) = self.frame {
            over.push(frame.sql());
        }
        format!(
            "SELECT id, {} OVER ({}) AS w FROM facts{}",
            self.func_sql(),
            over.join(" "),
            filter_sql("WHERE", &self.filter)
        )
    }
}

/// `SELECT keys, aggregates FROM facts f JOIN dims d ON f.k = d.k [LEFT]
/// JOIN tags t ON f.g = t.g [WHERE filter] GROUP BY keys`: the fact table
/// joined with two dimensions and grouped by their attributes, as a
/// decision-support query is. The aggregates are of `facts` columns.
#[derive(Debug, Clone)]
pub struct Star {
    /// Inner or left.
    pub tags_join: JoinKind,
    pub filter: Option<Expr>,
    pub keys: Vec<Col>,
    pub aggregates: Vec<Agg>,
}

impl Star {
    fn sql(&self) -> String {
        let keys: Vec<String> = self.keys.iter().map(|key| key.sql()).collect();
        let mut items: Vec<String> = keys
            .iter()
            .enumerate()
            .map(|(index, key)| format!("{key} AS k{index}"))
            .collect();
        items.extend(
            self.aggregates.iter().enumerate().map(|(index, agg)| {
                format!("{} AS a{index}", agg.over(&format!("f.{}", agg.column)))
            }),
        );
        let tags_join = match self.tags_join {
            JoinKind::Left => "LEFT JOIN",
            _ => "JOIN",
        };
        format!(
            "SELECT {} FROM facts f JOIN dims d ON f.k = d.k {tags_join} tags t ON f.g = t.g{} \
             GROUP BY {}",
            items.join(", "),
            filter_sql("WHERE", &self.filter),
            keys.join(", ")
        )
    }
}

#[derive(Debug, Clone)]
pub enum Query {
    Select(Select),
    Aggregate(Aggregate),
    SetOp(SetOp),
    Join(Join),
    Semi(Semi),
    TopK(TopK),
    Window(Window),
    Star(Star),
}

impl Query {
    pub fn family(&self) -> &'static str {
        match self {
            Query::Select(select) if select.distinct => "distinct",
            Query::Select(_) => "filter",
            Query::Aggregate(_) => "aggregate",
            Query::SetOp(_) => "set operation",
            Query::Join(_) => "join",
            Query::Semi(_) => "subquery",
            Query::TopK(_) => "top-k",
            Query::Window(_) => "window",
            Query::Star(_) => "star join",
        }
    }

    /// Whether the rows must come in the oracle's order.
    pub fn ordered(&self) -> bool {
        matches!(self, Query::TopK(_))
    }

    pub fn sql(&self) -> String {
        match self {
            Query::Select(select) => select.sql(),
            Query::Aggregate(query) => {
                let mut items: Vec<String> = query.keys.iter().map(|key| key.to_string()).collect();
                items.extend(
                    query
                        .aggregates
                        .iter()
                        .enumerate()
                        .map(|(index, agg)| format!("{} AS a{index}", agg.sql())),
                );
                let mut sql = format!(
                    "SELECT {} FROM {}{}",
                    items.join(", "),
                    query.table,
                    filter_sql("WHERE", &query.filter)
                );
                if !query.keys.is_empty() {
                    sql.push_str(&format!(" GROUP BY {}", query.keys.join(", ")));
                }
                if let Some(count) = query.having {
                    sql.push_str(&format!(" HAVING count(*) > {count}"));
                }
                sql
            }
            Query::SetOp(query) => {
                let kind = match query.kind {
                    SetKind::Union => "UNION",
                    SetKind::UnionAll => "UNION ALL",
                    SetKind::Intersect => "INTERSECT",
                    SetKind::Except => "EXCEPT",
                };
                format!("{} {kind} {}", query.left.sql(), query.right.sql())
            }
            Query::Join(query) => {
                let columns: Vec<String> = query
                    .columns
                    .iter()
                    .map(|col| format!("{} AS {}_{}", col.sql(), col.alias, col.name))
                    .collect();
                let facts = match query.sample {
                    Some((modulus, remainder)) => {
                        format!("(SELECT * FROM facts WHERE id % {modulus} = {remainder}) f")
                    }
                    None => "facts f".to_string(),
                };
                let kind = match query.kind {
                    JoinKind::Inner => "JOIN",
                    JoinKind::Left => "LEFT JOIN",
                    JoinKind::Right => "RIGHT JOIN",
                    JoinKind::Full => "FULL JOIN",
                };
                // sqlparser reads the right operand of `IS NOT DISTINCT FROM`
                // as a whole expression: `a IS NOT DISTINCT FROM b AND c` is
                // `a IS NOT DISTINCT FROM (b AND c)`. Hence the parentheses.
                let mut on: Vec<String> = query
                    .keys
                    .iter()
                    .map(|(left, right)| {
                        if query.null_safe {
                            format!("(f.{left} IS NOT DISTINCT FROM d.{right})")
                        } else {
                            format!("f.{left} = d.{right}")
                        }
                    })
                    .collect();
                if let Some(extra) = &query.on {
                    on.push(extra.sql());
                }
                format!(
                    "SELECT {} FROM {facts} {kind} {} d ON {}{}",
                    columns.join(", "),
                    query.right,
                    on.join(" AND "),
                    filter_sql("WHERE", &query.filter)
                )
            }
            Query::Semi(query) => {
                let columns: Vec<String> = query
                    .columns
                    .iter()
                    .map(|column| format!("f.{column}"))
                    .collect();
                let (left, right) = query.key;
                let inner = |connective: &str| filter_sql(connective, &query.inner);
                let condition = match query.kind {
                    SubKind::In => format!(
                        "f.{left} IN (SELECT d.{right} FROM dims d{})",
                        inner("WHERE")
                    ),
                    SubKind::NotIn => {
                        format!(
                            "f.{left} NOT IN (SELECT d.{right} FROM dims d{})",
                            inner("WHERE")
                        )
                    }
                    SubKind::Exists => format!(
                        "EXISTS (SELECT 1 FROM dims d WHERE d.{right} = f.{left}{})",
                        inner("AND")
                    ),
                    SubKind::NotExists => format!(
                        "NOT EXISTS (SELECT 1 FROM dims d WHERE d.{right} = f.{left}{})",
                        inner("AND")
                    ),
                };
                format!(
                    "SELECT {} FROM facts f WHERE {condition}",
                    columns.join(", ")
                )
            }
            Query::TopK(query) => {
                let mut sql = format!(
                    "SELECT {} FROM facts{} ORDER BY {} LIMIT {}",
                    query.columns.join(", "),
                    filter_sql("WHERE", &query.filter),
                    order_sql(&query.keys),
                    query.limit
                );
                if query.offset > 0 {
                    sql.push_str(&format!(" OFFSET {}", query.offset));
                }
                sql
            }
            Query::Window(query) => query.sql(),
            Query::Star(query) => query.sql(),
        }
    }

    /// Whether the streaming and staged modes must distribute the query, its
    /// hash joins `partitioned` or not: every query reads `facts`, which has
    /// several fragments, but for those planned as one task or answered
    /// without a scan. A `NOT IN` subquery is a null-aware anti join, which
    /// collects its outer side into one table; a bare `count(*)` is answered
    /// from statistics; a planner can fold a predicate whose IN list holds a
    /// NULL, and need not distribute a `UNION ALL`. Unless joins are
    /// partitioned, an outer join can be planned as one task too: when the
    /// side it collects is one whose unmatched rows it returns, only one
    /// task sees every probe row. A window with neither PARTITION BY nor
    /// ORDER BY reads every row through a coalesce right above the scan,
    /// and a stage ends only above a node with inputs: it runs on the
    /// owner.
    pub fn distributes(&self, partitioned: bool) -> bool {
        match self {
            Query::Select(select) => !null_list(&select.filter),
            Query::Aggregate(query) => {
                let counted = query.keys.is_empty()
                    && query.filter.is_none()
                    && query
                        .aggregates
                        .iter()
                        .all(|agg| agg.func == Func::CountStar);
                !counted && !null_list(&query.filter)
            }
            Query::SetOp(query) => {
                query.kind != SetKind::UnionAll
                    && !null_list(&query.left.filter)
                    && !null_list(&query.right.filter)
            }
            Query::Join(query) => {
                (partitioned || query.kind == JoinKind::Inner)
                    && !null_list(&query.on)
                    && !null_list(&query.filter)
            }
            Query::Semi(query) => query.kind != SubKind::NotIn && !null_list(&query.inner),
            // LIMIT 0 needs no scan.
            Query::TopK(query) => query.limit > 0 && !null_list(&query.filter),
            Query::Window(query) => {
                (!query.partition.is_empty() || !query.order.is_empty())
                    && !null_list(&query.filter)
            }
            Query::Star(query) => !null_list(&query.filter),
        }
    }
}

/// A value of `column` from one of `table`'s rows, so that predicates
/// select some rows; never NULL.
fn sample(rng: &mut Rng, table: &Table, column: &str) -> Val {
    let index = table.index(column);
    for _ in 0..256 {
        let row = &table.rows[rng.below(table.rows.len())];
        if !row[index].is_null() {
            return row[index].clone();
        }
    }
    panic!("{}.{column} holds no value", table.name)
}

/// A value outside every column's values, which selects nothing.
fn beyond(value: &Val) -> Val {
    match value {
        Val::Int(_) => Val::Int(1_000_000),
        Val::Float(_) => Val::Float(1.0e6),
        Val::Str(_) => Val::str("zzz"),
        Val::Null => Val::Null,
    }
}

/// A predicate on one of `table`'s columns, named through `alias`.
fn atom(rng: &mut Rng, table: &Table, alias: &'static str) -> Expr {
    let column = table.columns[rng.below(table.columns.len())];
    let col = Col {
        alias,
        name: column.name,
    };
    let value = |rng: &mut Rng| sample(rng, table, column.name);
    match rng.below(5) {
        0 if column.nullable => Expr::IsNull(col, rng.chance(0.5)),
        1 if column.kind.is_string() => {
            let value = value(rng);
            let length = 1 + rng.below(3);
            let prefix: String = value.as_str().unwrap().chars().take(length).collect();
            Expr::Prefix(col, prefix)
        }
        2 => {
            let count = 1 + rng.below(3);
            let mut list: Vec<Val> = (0..count).map(|_| value(rng)).collect();
            if rng.chance(0.2) {
                list.push(Val::Null);
            }
            Expr::In(col, list, rng.chance(0.3))
        }
        3 if !column.kind.is_string() => {
            let (a, b) = (value(rng), value(rng));
            let (low, high) = if a <= b { (a, b) } else { (b, a) };
            Expr::Between(col, low, high)
        }
        _ => {
            let op = rng.pick(&[Op::Eq, Op::Ne, Op::Lt, Op::Le, Op::Gt, Op::Ge]);
            let value = value(rng);
            let value = if rng.chance(0.1) {
                beyond(&value)
            } else {
                value
            };
            Expr::Cmp(col, op, value)
        }
    }
}

/// A predicate over `table`'s columns, at most `depth` connectives deep.
fn predicate(rng: &mut Rng, table: &Table, alias: &'static str, depth: usize) -> Expr {
    if depth == 0 || rng.chance(0.4) {
        return atom(rng, table, alias);
    }
    let next = |rng: &mut Rng| Box::new(predicate(rng, table, alias, depth - 1));
    match rng.below(3) {
        0 => Expr::And(next(rng), next(rng)),
        1 => Expr::Or(next(rng), next(rng)),
        _ => Expr::Not(next(rng)),
    }
}

/// `count` distinct names drawn from `names`, in a random order.
fn some(rng: &mut Rng, names: &[&'static str], low: usize, high: usize) -> Vec<&'static str> {
    let count = low + rng.below(high - low + 1);
    let mut left = names.to_vec();
    (0..count.min(names.len()))
        .map(|_| left.remove(rng.below(left.len())))
        .collect()
}

const FACTS: [&str; 7] = ["id", "k", "g", "x", "y", "s", "note"];

fn select(rng: &mut Rng, tables: &Tables, distinct: bool) -> Select {
    let columns = if distinct {
        some(rng, &["k", "g", "s", "x", "y", "note"], 1, 2)
    } else {
        some(rng, &FACTS, 2, 4)
    };
    let filtered = rng.chance(if distinct { 0.5 } else { 0.85 });
    Select {
        table: "facts",
        columns,
        filter: filtered.then(|| predicate(rng, &tables.facts, "", 2)),
        distinct,
    }
}

fn agg(rng: &mut Rng) -> Agg {
    let (func, columns): (Func, &[&'static str]) = match rng.below(7) {
        0 => (Func::CountStar, &[""]),
        1 => (Func::Count, &["k", "s", "y", "note"]),
        2 => (Func::CountDistinct, &["k", "g", "s", "x"]),
        3 => (Func::Sum, &["k", "x", "y"]),
        4 => (Func::Min, &["k", "x", "y", "s", "note"]),
        5 => (Func::Max, &["k", "x", "y", "s", "note"]),
        _ => (Func::Avg, &["k", "x", "y"]),
    };
    Agg {
        func,
        column: rng.pick(columns),
    }
}

fn aggregate(rng: &mut Rng, tables: &Tables) -> Aggregate {
    let keys = some(rng, &["k", "g", "s", "x", "note"], 0, 2);
    let count = 1 + rng.below(3);
    let aggregates = (0..count).map(|_| agg(rng)).collect();
    let filtered = rng.chance(0.5);
    let filter = filtered.then(|| predicate(rng, &tables.facts, "", 1));
    let having = (!keys.is_empty() && rng.chance(0.3)).then(|| rng.pick(&[0, 1, 2, 5]));
    Aggregate {
        table: "facts",
        keys,
        aggregates,
        filter,
        having,
    }
}

fn set_op(rng: &mut Rng, tables: &Tables) -> SetOp {
    let (left, right, right_columns): (&[&'static str], _, &[&'static str]) = match rng.below(5) {
        0 => (&["k"], "dims", &["k"]),
        1 => (&["g"], "tags", &["g"]),
        2 => (&["s"], "dims", &["s"]),
        3 => (&["g"], "dims", &["g"]),
        _ => (&["k", "g"], "dims", &["k", "g"]),
    };
    let left_filtered = rng.chance(0.7);
    let left = Select {
        table: "facts",
        columns: left.to_vec(),
        filter: left_filtered.then(|| predicate(rng, &tables.facts, "", 1)),
        distinct: false,
    };
    let right_filtered = rng.chance(0.5);
    let right = Select {
        table: right,
        columns: right_columns.to_vec(),
        filter: right_filtered.then(|| predicate(rng, tables.get(right), "", 1)),
        distinct: false,
    };
    let kind = rng.pick(&[
        SetKind::Union,
        SetKind::UnionAll,
        SetKind::Intersect,
        SetKind::Except,
    ]);
    SetOp { left, kind, right }
}

fn join(rng: &mut Rng, tables: &Tables) -> Join {
    let kind = rng.pick(&[
        JoinKind::Inner,
        JoinKind::Left,
        JoinKind::Right,
        JoinKind::Full,
    ]);
    let tags = rng.chance(0.2);
    let right = if tags { "tags" } else { "dims" };
    let (keys, null_safe) = if tags {
        (vec![("g", "g")], rng.chance(0.3))
    } else {
        match rng.below(5) {
            0 => (vec![("k", "k"), ("g", "g")], false),
            1 => (vec![("s", "s")], false),
            2 => (vec![("k", "k")], true),
            _ => (vec![("k", "k")], false),
        }
    };
    let sampled = rng.chance(0.5);
    let sample = sampled.then(|| {
        let modulus = rng.pick(&[2, 3, 5]);
        (modulus, rng.between(0, modulus - 1))
    });
    let right_table = tables.get(right);
    let side = |rng: &mut Rng| {
        if rng.chance(0.6) {
            atom(rng, right_table, "d")
        } else {
            atom(rng, &tables.facts, "f")
        }
    };
    let with_on = rng.chance(0.4);
    let on = with_on.then(|| side(rng));
    let with_filter = rng.chance(0.3);
    let filter = with_filter.then(|| side(rng));
    let mut columns = vec![
        Col {
            alias: "f",
            name: "id",
        },
        Col {
            alias: "d",
            name: if tags { "name" } else { "id" },
        },
    ];
    if rng.chance(0.5) {
        columns.push(Col {
            alias: "f",
            name: "k",
        });
    }
    if rng.chance(0.5) {
        columns.push(Col {
            alias: "d",
            name: if tags { "g" } else { "label" },
        });
    }
    Join {
        kind,
        right,
        sample,
        keys,
        null_safe,
        on,
        filter,
        columns,
    }
}

fn semi(rng: &mut Rng, tables: &Tables, kind: SubKind) -> Semi {
    let key = rng.pick(&[("k", "k"), ("k", "k"), ("s", "s"), ("g", "g")]);
    let inner = match rng.below(4) {
        0 => None,
        // No NULL among the subquery's keys.
        1 => Some(Expr::IsNull(
            Col {
                alias: "d",
                name: key.1,
            },
            true,
        )),
        // No row at all.
        2 => Some(Expr::Cmp(
            Col {
                alias: "d",
                name: "w",
            },
            Op::Gt,
            Val::Float(1000.0),
        )),
        _ => Some(predicate(rng, &tables.dims, "d", 1)),
    };
    Semi {
        kind,
        key,
        inner,
        columns: vec!["id", key.0],
    }
}

/// Columns a query can order by, besides `id`.
const SORTABLE: [&str; 6] = ["k", "g", "x", "y", "s", "note"];

fn sort_key(rng: &mut Rng, column: &'static str) -> SortKey {
    SortKey {
        column,
        descending: rng.chance(0.5),
        nulls_first: match rng.below(3) {
            0 => None,
            1 => Some(true),
            _ => Some(false),
        },
    }
}

/// One or two keys, then `id` when `total`.
fn sort_keys(rng: &mut Rng, low: usize, total: bool) -> Vec<SortKey> {
    let mut keys: Vec<SortKey> = some(rng, &SORTABLE, low, 2)
        .into_iter()
        .map(|column| sort_key(rng, column))
        .collect();
    if total {
        keys.push(sort_key(rng, "id"));
    }
    keys
}

fn top_k(rng: &mut Rng, tables: &Tables) -> TopK {
    let keys = sort_keys(rng, 1, true);
    let filtered = rng.chance(0.5);
    TopK {
        columns: some(rng, &FACTS, 2, 4),
        filter: filtered.then(|| predicate(rng, &tables.facts, "", 1)),
        keys,
        limit: rng.pick(&[0, 1, 3, 10, 57, 400]),
        offset: rng.pick(&[0, 0, 0, 2, 25]),
    }
}

/// A ROWS frame around the current row; now and then one wholly before or
/// after it, which is empty at a partition's edge.
fn frame(rng: &mut Rng) -> Frame {
    match rng.below(6) {
        0 => Frame {
            start: Some(-2),
            end: Some(-1),
        },
        1 => Frame {
            start: Some(1),
            end: Some(3),
        },
        _ => Frame {
            start: rng.pick(&[None, Some(-3), Some(-1), Some(0)]),
            end: rng.pick(&[Some(0), Some(1), Some(2), None]),
        },
    }
}

fn window(rng: &mut Rng, tables: &Tables) -> Window {
    let partition = some(rng, &["g", "k", "s"], 0, 1);
    let (func, column, order, frame) = match rng.below(8) {
        0 => (WindowFunc::RowNumber, "", sort_keys(rng, 0, true), None),
        1 => (WindowFunc::Rank, "", sort_keys(rng, 1, false), None),
        2 => (WindowFunc::DenseRank, "", sort_keys(rng, 1, false), None),
        3 | 4 => {
            let offset = rng.pick(&[1, 2]);
            let func = if rng.chance(0.5) {
                WindowFunc::Lag(offset)
            } else {
                WindowFunc::Lead(offset)
            };
            let column = rng.pick(&["k", "x", "y", "s"]);
            (func, column, sort_keys(rng, 0, true), None)
        }
        _ => {
            let Agg { func, column } = agg(rng);
            // DISTINCT aggregates are not window functions everywhere.
            let func = if func == Func::CountDistinct {
                Func::Count
            } else {
                func
            };
            match rng.below(3) {
                // The whole partition.
                0 => (WindowFunc::Agg(func), column, Vec::new(), None),
                // Up to the current row's last peer.
                1 => (
                    WindowFunc::Agg(func),
                    column,
                    sort_keys(rng, 1, false),
                    None,
                ),
                _ => (
                    WindowFunc::Agg(func),
                    column,
                    sort_keys(rng, 0, true),
                    Some(frame(rng)),
                ),
            }
        }
    };
    let filtered = rng.chance(0.4);
    Window {
        func,
        column,
        partition,
        order,
        frame,
        filter: filtered.then(|| predicate(rng, &tables.facts, "", 1)),
    }
}

/// Group keys of star joins: dimension attributes, and the fact table's
/// own `g`.
const STAR_KEYS: [Col; 4] = [
    Col {
        alias: "d",
        name: "label",
    },
    Col {
        alias: "d",
        name: "g",
    },
    Col {
        alias: "t",
        name: "name",
    },
    Col {
        alias: "f",
        name: "g",
    },
];

fn star(rng: &mut Rng, tables: &Tables) -> Star {
    let tags_join = if rng.chance(0.3) {
        JoinKind::Left
    } else {
        JoinKind::Inner
    };
    let count = 1 + rng.below(2);
    let mut left = STAR_KEYS.to_vec();
    let keys = (0..count)
        .map(|_| left.remove(rng.below(left.len())))
        .collect();
    let mut conditions = Vec::new();
    if rng.chance(0.6) {
        conditions.push(atom(rng, &tables.dims, "d"));
    }
    if rng.chance(0.5) {
        conditions.push(atom(rng, &tables.tags, "t"));
    }
    if rng.chance(0.4) {
        conditions.push(atom(rng, &tables.facts, "f"));
    }
    let filter = conditions
        .into_iter()
        .reduce(|a, b| Expr::And(Box::new(a), Box::new(b)));
    let count = 1 + rng.below(3);
    Star {
        tags_join,
        filter,
        keys,
        aggregates: (0..count).map(|_| agg(rng)).collect(),
    }
}

/// The queries of one profile: filters, aggregates, DISTINCT and set
/// operations, joins and subqueries, then ORDER BY with LIMIT, windows and
/// star joins (drawn after the others, so that a seed draws the others as
/// it did before these were added), each drawn again (up to 20 times)
/// until `accept` takes it.
pub fn generate(rng: &mut Rng, tables: &Tables, accept: &dyn Fn(&Query) -> bool) -> Vec<Query> {
    let draw = |rng: &mut Rng, make: &dyn Fn(&mut Rng) -> Query| {
        for _ in 0..20 {
            let query = make(rng);
            if accept(&query) {
                return query;
            }
        }
        panic!("no acceptable query in 20 draws")
    };
    let mut queries = Vec::new();
    for _ in 0..6 {
        queries.push(draw(rng, &|rng| Query::Select(select(rng, tables, false))));
    }
    for _ in 0..8 {
        queries.push(draw(rng, &|rng| Query::Aggregate(aggregate(rng, tables))));
    }
    for _ in 0..2 {
        queries.push(draw(rng, &|rng| Query::Select(select(rng, tables, true))));
    }
    for _ in 0..4 {
        queries.push(draw(rng, &|rng| Query::SetOp(set_op(rng, tables))));
    }
    for _ in 0..8 {
        queries.push(draw(rng, &|rng| Query::Join(join(rng, tables))));
    }
    for kind in [
        SubKind::In,
        SubKind::Exists,
        SubKind::NotExists,
        SubKind::NotIn,
    ] {
        queries.push(draw(rng, &|rng| Query::Semi(semi(rng, tables, kind))));
    }
    for _ in 0..4 {
        queries.push(draw(rng, &|rng| Query::TopK(top_k(rng, tables))));
    }
    for _ in 0..6 {
        queries.push(draw(rng, &|rng| Query::Window(window(rng, tables))));
    }
    for _ in 0..4 {
        queries.push(draw(rng, &|rng| Query::Star(star(rng, tables))));
    }
    queries
}
