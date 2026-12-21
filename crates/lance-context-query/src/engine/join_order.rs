//! Other orders for a query's inner joins.
//!
//! DataFusion joins the inputs of a tree of inner joins in the order the
//! query names them, made connected: its `EliminateCrossJoin` joins next
//! the first input that shares a key with what is already joined. Its
//! physical optimizer then only swaps each join's two inputs, to build on
//! the smaller one. A query that names a large table before the small,
//! selective ones it joins with therefore joins, and moves between tasks,
//! rows that the later joins drop.
//!
//! A *region* is a maximal tree of inner joins on key equalities whose
//! nulls never match, seen through projections that only select columns.
//! Its *leaves* are the plans below it that are neither. [`regions`] finds
//! a plan's regions in a fixed order, and whether each may be joined in
//! another order: three to [`MAX_LEAVES`] leaves, keys that are columns of
//! one leaf each, other join conditions that cannot fail whichever rows they
//! are evaluated on, and leaves whose columns have distinct names.
//!
//! [`orders`] lists a region's left-deep orders from the estimates of its
//! leaves, and ranks them by the bytes their joins are estimated to produce
//! and to move between tasks. Each join of an order is made on the
//! equalities written between the two sides, or, when there are none, on
//! those they imply between columns of the same type (`a = b` and `b = c`
//! imply `a = c`), and only on a key of one side: its leaves' rows can then
//! only shrink or keep their number. Keys are presumed as the cost model
//! presumes them ([`crate::cost::estimate`]): of two leaves joined on
//! columns, the one whose largest table has fewer rows holds the key. A
//! column counts as part of a key only when its leaf is that side of every
//! equality it appears in, so a column that a smaller table joins on (a
//! supplier's nation key, joined to the nations) is not presumed unique in
//! the larger one. The group-by columns of an aggregation are a key of it.
//! A region whose joins as routed do not each join on such a key is not
//! joined in another order.
//!
//! [`rewrite`] rebuilds a plan's regions in the given orders. The leaves
//! stay as they are, so the tables, versions, scan filters, samples and
//! parameters do too; each condition other than a key equality is applied
//! at the lowest join that reads every leaf it reads, and the region's
//! output keeps its columns and their order.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::{
    plan_err, Column, DFSchemaRef, JoinConstraint, JoinType, NullEquality,
    Result as DataFusionResult,
};
use datafusion::logical_expr::utils::{conjunction, split_conjunction};
use datafusion::logical_expr::{Expr, Join, LogicalPlan, Operator, Projection};
use datafusion::optimizer::optimize_projections::OptimizeProjections;
use datafusion::optimizer::{OptimizerConfig, OptimizerRule};

use crate::cost::estimate::{inner_join_rows, row_width};
use crate::cost::{Basis, NodeEstimate};

/// The fewest leaves a region joins in another order: two leaves join one
/// way only.
pub const MIN_LEAVES: usize = 3;

/// The most leaves a region joins in another order, which bounds the orders
/// listed to 8! / 2.
pub const MAX_LEAVES: usize = 8;

/// A tree of inner joins of a plan, as [`regions`] finds it.
#[derive(Debug, Clone)]
pub struct Region {
    /// Its leaves, left to right.
    pub leaves: Vec<LogicalPlan>,
    /// A name for each leaf: its table, or the alias it is read under.
    pub names: Vec<String>,
    /// How its joins nest as routed.
    pub shape: Shape,
    /// Why it is not joined in another order; `None` when it may be.
    pub ineligible: Option<String>,
    /// The leaves' columns that its key equalities compare.
    columns: Vec<LeafColumn>,
    /// Its key equalities, as written, by their columns.
    pairs: Vec<(usize, usize)>,
    /// Which class of columns the equalities make equal each column is in.
    classes: Vec<usize>,
    /// Its join conditions other than key equalities.
    conditions: Vec<Condition>,
    /// Keys of leaves that aggregate: their group-by columns.
    grouped: Vec<(usize, Vec<usize>)>,
    /// Its output schema.
    schema: DFSchemaRef,
}

/// How a region's joins nest: a leaf, by its position, or a join of two
/// subtrees, and whether the join has a condition besides its keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Shape {
    Leaf(usize),
    Join(Box<Shape>, Box<Shape>, bool),
}

impl Shape {
    /// The leaves in the order a left-deep tree joins them, when it is one.
    fn sequence(&self) -> Option<Vec<usize>> {
        match self {
            Shape::Leaf(leaf) => Some(vec![*leaf]),
            Shape::Join(left, right, _) => {
                let Shape::Leaf(leaf) = right.as_ref() else {
                    return None;
                };
                let mut sequence = left.sequence()?;
                sequence.push(*leaf);
                Some(sequence)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct LeafColumn {
    leaf: usize,
    column: Column,
    data_type: DataType,
}

#[derive(Debug, Clone)]
struct Condition {
    expr: Expr,
    /// The leaves it reads, as a bit set.
    leaves: u32,
}

/// A region's left-deep order and what its joins are estimated to cost.
#[derive(Debug, Clone, PartialEq)]
pub struct Order {
    /// The leaves in the order they are joined. The first two join either
    /// way round, so the first is the smaller.
    pub leaves: Vec<usize>,
    /// The bytes its joins are estimated to produce, and to move between
    /// tasks.
    pub proxy_bytes: f64,
}

/// The orders of a region, as [`orders`] ranks them.
#[derive(Debug, Clone, PartialEq)]
pub struct Orders {
    /// What the region's joins as routed are estimated to produce and move.
    pub routed_bytes: f64,
    /// How many left-deep orders join on a key at every step.
    pub found: usize,
    /// The best of those estimated below `routed_bytes`, best first, other
    /// than the routed order.
    pub better: Vec<Order>,
}

/// The regions of `plan`, in the order [`rewrite`] takes orders for them:
/// a region before the regions below its leaves, and the regions below a
/// node's inputs in the order of the inputs.
pub fn regions(plan: &LogicalPlan) -> Vec<Region> {
    let mut found = Vec::new();
    collect(plan, &mut found);
    found
}

fn collect(plan: &LogicalPlan, found: &mut Vec<Region>) {
    if in_region(plan) {
        let region = region(plan);
        let leaves = region.leaves.clone();
        found.push(region);
        for leaf in &leaves {
            collect(leaf, found);
        }
    } else {
        for input in plan.inputs() {
            collect(input, found);
        }
    }
}

/// The join `plan` is, when it is one a region holds: an inner join on key
/// equalities whose nulls never match.
fn inner_join(plan: &LogicalPlan) -> Option<&Join> {
    match plan {
        LogicalPlan::Join(join)
            if join.join_type == JoinType::Inner
                && join.null_equality == NullEquality::NullEqualsNothing
                && !join.null_aware
                && !join.on.is_empty() =>
        {
            Some(join)
        }
        _ => None,
    }
}

/// `plan` below the projections over it that only select columns.
fn below_selections(plan: &LogicalPlan) -> &LogicalPlan {
    let mut plan = plan;
    while let LogicalPlan::Projection(projection) = plan {
        if !projection
            .expr
            .iter()
            .all(|expr| matches!(expr, Expr::Column(_)))
        {
            break;
        }
        plan = projection.input.as_ref();
    }
    plan
}

/// Whether `plan` is a join of a region, or a selection of columns of one.
fn in_region(plan: &LogicalPlan) -> bool {
    inner_join(below_selections(plan)).is_some()
}

/// The structure of the region whose root is `plan`.
fn region(plan: &LogicalPlan) -> Region {
    let mut leaves = Vec::new();
    let mut joins = Vec::new();
    let shape = shape(plan, &mut leaves, &mut joins);
    let names = leaves.iter().map(|&leaf| leaf_name(leaf)).collect();
    let mut region = Region {
        leaves: leaves.into_iter().cloned().collect(),
        names,
        shape,
        ineligible: None,
        columns: Vec::new(),
        pairs: Vec::new(),
        classes: Vec::new(),
        conditions: Vec::new(),
        grouped: Vec::new(),
        schema: Arc::clone(plan.schema()),
    };
    region.ineligible = region.analyze(&joins).err();
    region
}

fn shape<'a>(
    plan: &'a LogicalPlan,
    leaves: &mut Vec<&'a LogicalPlan>,
    joins: &mut Vec<&'a Join>,
) -> Shape {
    match inner_join(below_selections(plan)) {
        Some(join) => {
            let left = shape(join.left.as_ref(), leaves, joins);
            let right = shape(join.right.as_ref(), leaves, joins);
            joins.push(join);
            Shape::Join(Box::new(left), Box::new(right), join.filter.is_some())
        }
        None => {
            leaves.push(plan);
            Shape::Leaf(leaves.len() - 1)
        }
    }
}

/// A short name for a leaf: the table it reads, or the alias it is read
/// under, else the kind of plan it is.
fn leaf_name(plan: &LogicalPlan) -> String {
    match plan {
        LogicalPlan::TableScan(scan) => scan.table_name.table().to_string(),
        LogicalPlan::SubqueryAlias(alias) => alias.alias.table().to_string(),
        LogicalPlan::Projection(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Repartition(_) => match plan.inputs().first() {
            Some(input) => leaf_name(input),
            None => kind_name(plan),
        },
        _ => kind_name(plan),
    }
}

fn kind_name(plan: &LogicalPlan) -> String {
    let display = plan.display().to_string();
    let kind = display.split(':').next().unwrap_or_default().trim();
    if kind.is_empty() {
        "input".to_string()
    } else {
        kind.to_lowercase()
    }
}

impl Region {
    /// The leaf with column `column`, when exactly one has it.
    fn leaf_of(&self, column: &Column) -> Option<usize> {
        let mut found = None;
        for (index, leaf) in self.leaves.iter().enumerate() {
            if leaf.schema().has_column(column) {
                if found.is_some() {
                    return None;
                }
                found = Some(index);
            }
        }
        found
    }

    /// The index of `column` of leaf `leaf` among the key columns, added
    /// when it is not one yet.
    fn column_id(&mut self, leaf: usize, column: &Column) -> DataFusionResult<usize> {
        if let Some(id) = self
            .columns
            .iter()
            .position(|known| known.leaf == leaf && &known.column == column)
        {
            return Ok(id);
        }
        let (_, field) = self.leaves[leaf]
            .schema()
            .qualified_field_from_column(column)?;
        self.columns.push(LeafColumn {
            leaf,
            column: column.clone(),
            data_type: field.data_type().clone(),
        });
        Ok(self.columns.len() - 1)
    }

    /// Read the region's keys and conditions from its `joins`, or say why
    /// they cannot be joined in another order.
    fn analyze(&mut self, joins: &[&Join]) -> Result<(), String> {
        let n = self.leaves.len();
        if n < MIN_LEAVES {
            return Err(format!("it joins {n} inputs"));
        }
        if n > MAX_LEAVES {
            return Err(format!(
                "it joins {n} inputs, more than the {MAX_LEAVES} reordered"
            ));
        }
        let mut names = HashSet::new();
        for leaf in &self.leaves {
            for (qualifier, field) in leaf.schema().iter() {
                if !names.insert((qualifier.cloned(), field.name().clone())) {
                    return Err(format!("two of its inputs have a column {}", field.name()));
                }
            }
        }
        for join in joins {
            for (left, right) in &join.on {
                let (Expr::Column(left), Expr::Column(right)) = (left, right) else {
                    return Err("a join key is not a column".to_string());
                };
                let (Some(left_leaf), Some(right_leaf)) = (self.leaf_of(left), self.leaf_of(right))
                else {
                    return Err("a join key is not a column of one input".to_string());
                };
                let a = self
                    .column_id(left_leaf, left)
                    .map_err(|error| error.to_string())?;
                let b = self
                    .column_id(right_leaf, right)
                    .map_err(|error| error.to_string())?;
                if left_leaf == right_leaf {
                    return Err("a join key compares columns of one input".to_string());
                }
                self.pairs.push((a, b));
            }
            if let Some(filter) = &join.filter {
                for condition in split_conjunction(filter) {
                    if !cannot_fail(condition) {
                        return Err(format!(
                            "its join condition {condition} could fail or differ on rows \
                             another order joins"
                        ));
                    }
                    let mut leaves = 0u32;
                    for column in condition.column_refs() {
                        let Some(leaf) = self.leaf_of(column) else {
                            return Err(format!(
                                "its join condition {condition} reads a column of no one input"
                            ));
                        };
                        leaves |= 1 << leaf;
                    }
                    self.conditions.push(Condition {
                        expr: condition.clone(),
                        leaves,
                    });
                }
            }
        }
        self.classes = classes(self.columns.len(), &self.pairs);
        let grouped: Vec<(usize, Vec<Column>)> = self
            .leaves
            .iter()
            .enumerate()
            .filter_map(|(leaf, plan)| group_key(plan).map(|key| (leaf, key)))
            .collect();
        for (leaf, key) in grouped {
            // A key no equality compares cannot make a join safe.
            let ids: Option<Vec<usize>> = key
                .iter()
                .map(|column| {
                    self.columns
                        .iter()
                        .position(|known| known.leaf == leaf && &known.column == column)
                })
                .collect();
            if let Some(mut ids) = ids {
                ids.sort_unstable();
                self.grouped.push((leaf, ids));
            }
        }
        Ok(())
    }

    /// The bit set of the leaf of column `id`.
    fn bit(&self, id: usize) -> u32 {
        1 << self.columns[id].leaf
    }

    /// The column pairs a join of the leaves in `joined` with those in
    /// `other` is made on, `joined`'s column first: the equalities written
    /// between them, or, with `implied`, when there are none, the
    /// equalities they imply between columns of the same type.
    fn connecting(&self, joined: u32, other: u32, implied: bool) -> Vec<(usize, usize)> {
        let mut on = Vec::new();
        for &(a, b) in &self.pairs {
            if self.bit(a) & joined != 0 && self.bit(b) & other != 0 {
                on.push((a, b));
            } else if self.bit(b) & joined != 0 && self.bit(a) & other != 0 {
                on.push((b, a));
            }
        }
        if on.is_empty() && implied {
            for (t, column) in self.columns.iter().enumerate() {
                if (1 << column.leaf) & other == 0 {
                    continue;
                }
                for (s, joined_column) in self.columns.iter().enumerate() {
                    if (1 << joined_column.leaf) & joined != 0
                        && self.classes[s] == self.classes[t]
                        && joined_column.data_type == column.data_type
                    {
                        on.push((s, t));
                    }
                }
            }
        }
        on
    }

    /// Whether a join of the leaves in `before` with leaf `leaf` applies a
    /// condition: one that reads only leaves then joined and not only
    /// leaves joined before, or, for the first join, any that reads only
    /// its two leaves.
    fn filtered(&self, before: u32, leaf: usize, first: bool) -> bool {
        let after = before | (1 << leaf);
        self.conditions.iter().any(|condition| {
            condition.leaves & !after == 0 && (first || condition.leaves & !before != 0)
        })
    }

    /// The keys each leaf is presumed to have, by the columns they consist
    /// of, from the leaves' estimates `sides`.
    fn keys(&self, sides: &[Side]) -> Vec<Vec<Vec<usize>>> {
        let mut edges: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
        for &(a, b) in &self.pairs {
            let (x, y) = (self.columns[a].leaf, self.columns[b].leaf);
            if x < y {
                edges.entry((x, y)).or_default().push((a, b));
            } else {
                edges.entry((y, x)).or_default().push((b, a));
            }
        }
        // Of two leaves joined on columns, the one whose largest table has
        // fewer rows holds the key; neither does when they are as large.
        let smaller = |x: usize, y: usize| {
            let (a, b) = (sides[x].base_rows, sides[y].base_rows);
            if a < b {
                Some(x)
            } else if b < a {
                Some(y)
            } else {
                None
            }
        };
        let mut everywhere = vec![true; self.columns.len()];
        for (&(x, y), pairs) in &edges {
            let side = smaller(x, y);
            for &(a, b) in pairs {
                everywhere[a] &= side == Some(x);
                everywhere[b] &= side == Some(y);
            }
        }
        let mut keys: Vec<Vec<Vec<usize>>> = vec![Vec::new(); self.leaves.len()];
        for (&(x, y), pairs) in &edges {
            let Some(side) = smaller(x, y) else {
                continue;
            };
            let mut key: Vec<usize> = pairs
                .iter()
                .map(|&(a, b)| if side == x { a } else { b })
                .collect();
            key.sort_unstable();
            key.dedup();
            if key.iter().all(|&column| everywhere[column]) && !keys[side].contains(&key) {
                keys[side].push(key);
            }
        }
        for (leaf, key) in &self.grouped {
            if !keys[*leaf].contains(key) {
                keys[*leaf].push(key.clone());
            }
        }
        keys
    }

    /// The region's order, as text.
    pub fn describe(&self, leaves: &[usize]) -> String {
        leaves
            .iter()
            .map(|&leaf| self.names[leaf].as_str())
            .collect::<Vec<_>>()
            .join(" ⋈ ")
    }

    /// The region's joins as routed, as text.
    pub fn describe_routed(&self) -> String {
        fn text(region: &Region, shape: &Shape, nested: bool) -> String {
            match shape {
                Shape::Leaf(leaf) => region.names[*leaf].clone(),
                Shape::Join(left, right, _) => {
                    let joined = format!(
                        "{} ⋈ {}",
                        text(region, left, false),
                        text(region, right, true)
                    );
                    if nested {
                        format!("({joined})")
                    } else {
                        joined
                    }
                }
            }
        }
        text(self, &self.shape, false)
    }
}

/// The class of each of `n` columns that `pairs` make equal: the smallest
/// column of the class.
fn classes(n: usize, pairs: &[(usize, usize)]) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(parent: &mut [usize], mut column: usize) -> usize {
        while parent[column] != column {
            parent[column] = parent[parent[column]];
            column = parent[column];
        }
        column
    }
    for &(a, b) in pairs {
        let (x, y) = (root(&mut parent, a), root(&mut parent, b));
        let (low, high) = (x.min(y), x.max(y));
        parent[high] = low;
    }
    (0..n).map(|column| root(&mut parent, column)).collect()
}

/// The group-by columns of a leaf that aggregates, as the leaf names them:
/// an aggregation without grouping sets, under nodes that keep its columns
/// in their order.
fn group_key(leaf: &LogicalPlan) -> Option<Vec<Column>> {
    let mut plan = leaf;
    let count = loop {
        match plan {
            LogicalPlan::Aggregate(aggregate) => {
                if aggregate.group_expr.is_empty()
                    || aggregate
                        .group_expr
                        .iter()
                        .any(|expr| matches!(expr, Expr::GroupingSet(_)))
                {
                    return None;
                }
                break aggregate.group_expr.len();
            }
            LogicalPlan::SubqueryAlias(_)
            | LogicalPlan::Filter(_)
            | LogicalPlan::Sort(_)
            | LogicalPlan::Limit(_) => plan = *plan.inputs().first()?,
            _ => return None,
        }
    };
    let schema = leaf.schema();
    (count <= schema.fields().len()).then(|| {
        (0..count)
            .map(|index| Column::from(schema.qualified_field(index)))
            .collect()
    })
}

/// Whether evaluating `expr` on any rows of its inputs' types can neither
/// fail nor depend on anything but those rows: comparisons, boolean logic,
/// null tests, `LIKE` without an escape character, `IN` lists and
/// `BETWEEN`, of columns and literals. Joined in another order, a
/// condition is evaluated on rows that the order as routed may have dropped
/// before it.
fn cannot_fail(expr: &Expr) -> bool {
    match expr {
        Expr::Column(_) | Expr::Literal(..) => true,
        Expr::BinaryExpr(binary) => {
            matches!(
                binary.op,
                Operator::Eq
                    | Operator::NotEq
                    | Operator::Lt
                    | Operator::LtEq
                    | Operator::Gt
                    | Operator::GtEq
                    | Operator::And
                    | Operator::Or
                    | Operator::IsDistinctFrom
                    | Operator::IsNotDistinctFrom
            ) && cannot_fail(&binary.left)
                && cannot_fail(&binary.right)
        }
        Expr::Not(inner)
        | Expr::IsNull(inner)
        | Expr::IsNotNull(inner)
        | Expr::IsTrue(inner)
        | Expr::IsFalse(inner)
        | Expr::IsUnknown(inner)
        | Expr::IsNotTrue(inner)
        | Expr::IsNotFalse(inner)
        | Expr::IsNotUnknown(inner) => cannot_fail(inner),
        Expr::Like(like) => {
            like.escape_char.is_none() && cannot_fail(&like.expr) && cannot_fail(&like.pattern)
        }
        Expr::InList(list) => cannot_fail(&list.expr) && list.list.iter().all(cannot_fail),
        Expr::Between(between) => {
            cannot_fail(&between.expr) && cannot_fail(&between.low) && cannot_fail(&between.high)
        }
        _ => false,
    }
}

/// What a leaf or a join of leaves is estimated to produce.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Side {
    rows: f64,
    /// Rows of the largest base table below it.
    base_rows: f64,
    /// Bytes of one row.
    width: f64,
}

impl Side {
    fn of(estimate: &NodeEstimate, leaf: &LogicalPlan) -> Self {
        Side {
            rows: estimate.rows.max(0.0),
            base_rows: estimate.base_rows.max(0.0),
            width: row_width(leaf.schema().as_arrow()),
        }
    }

    fn bytes(&self) -> f64 {
        self.rows * self.width
    }

    fn estimate(&self) -> NodeEstimate {
        NodeEstimate {
            rows: self.rows,
            sigma: 0.0,
            bytes: self.bytes(),
            base_rows: self.base_rows,
            basis: Basis::default(),
        }
    }

    /// `self` joined with `other`, as the cost model estimates an inner
    /// equi-join: a condition besides the keys keeps half of the rows.
    fn joined(&self, other: &Side, filtered: bool) -> Side {
        let rows =
            inner_join_rows(&self.estimate(), &other.estimate()) * if filtered { 0.5 } else { 1.0 };
        Side {
            rows,
            base_rows: self.base_rows.max(other.base_rows),
            width: self.width + other.width,
        }
    }
}

/// What [`orders`] prices joins with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pricing {
    /// The tasks a distributed join's stage runs.
    pub tasks: usize,
    /// A join's smaller input is collected and sent to every task when it is
    /// estimated at most these bytes; otherwise both inputs are partitioned
    /// by key, which moves each once.
    pub collect_max_bytes: f64,
}

impl Pricing {
    /// The bytes a join of `left` and `right` produces and moves.
    fn cost(&self, left: &Side, right: &Side, joined: &Side) -> f64 {
        let build = left.bytes().min(right.bytes());
        let moved = if build <= self.collect_max_bytes {
            build * self.tasks.max(1) as f64
        } else {
            left.bytes() + right.bytes()
        };
        joined.bytes() + moved
    }
}

/// Which keys `left` joined with `right` on the column pairs `on` (left's
/// column first) keeps, from their keys: a join on a key of `right` keeps
/// `left`'s keys, and one on a key of `left` keeps `right`'s. `None` when
/// it joins on a key of neither, so that it may multiply rows.
fn joined_keys(
    left: &[Vec<usize>],
    right: &[Vec<usize>],
    on: &[(usize, usize)],
) -> Option<Vec<Vec<usize>>> {
    let covered = |keys: &[Vec<usize>], right_side: bool| {
        keys.iter().any(|key| {
            key.iter().all(|column| {
                on.iter().any(|&(l, r)| {
                    if right_side {
                        r == *column
                    } else {
                        l == *column
                    }
                })
            })
        })
    };
    match (covered(left, false), covered(right, true)) {
        (true, true) => {
            let mut keys = left.to_vec();
            for key in right {
                if !keys.contains(key) {
                    keys.push(key.clone());
                }
            }
            Some(keys)
        }
        (false, true) => Some(left.to_vec()),
        (true, false) => Some(right.to_vec()),
        (false, false) => None,
    }
}

/// The left-deep orders of `region` that join on a key at every step,
/// priced from `estimates` (one for each leaf) as `pricing` says, and at
/// most `count` of them, other than the routed order, estimated to produce
/// and move fewer bytes than it, best first; ties go to the order of the
/// leaves. `Err` says why the region keeps its order: it is not eligible,
/// or its joins as routed do not each join on a key.
pub fn orders(
    region: &Region,
    estimates: &[NodeEstimate],
    pricing: Pricing,
    count: usize,
) -> Result<Orders, String> {
    if let Some(why) = &region.ineligible {
        return Err(why.clone());
    }
    let n = region.leaves.len();
    if estimates.len() != n {
        return Err("its inputs were not all estimated".to_string());
    }
    let sides: Vec<Side> = estimates
        .iter()
        .zip(&region.leaves)
        .map(|(estimate, leaf)| Side::of(estimate, leaf))
        .collect();
    let keys = region.keys(&sides);
    let search = Search {
        region,
        sides: &sides,
        keys: &keys,
        pricing,
    };
    let Some((_, _, _, routed_bytes)) = search.routed(&region.shape) else {
        return Err(
            "a join as routed joins on columns presumed unique in neither of its inputs"
                .to_string(),
        );
    };
    let mut found = Vec::new();
    let mut order = Vec::with_capacity(n);
    for (first, (side, first_keys)) in sides.iter().zip(&keys).enumerate() {
        order.push(first);
        search.extend(&mut order, 1 << first, *side, first_keys, 0.0, &mut found);
        order.pop();
    }
    let count_found = found.len();
    found.sort_by(|a, b| {
        a.proxy_bytes
            .total_cmp(&b.proxy_bytes)
            .then_with(|| a.leaves.cmp(&b.leaves))
    });
    let routed = region.shape.sequence().map(|mut sequence| {
        if sequence.len() >= 2 && sequence[1] < sequence[0] {
            sequence.swap(0, 1);
        }
        sequence
    });
    let better = found
        .into_iter()
        .filter(|order| order.proxy_bytes < routed_bytes && Some(&order.leaves) != routed.as_ref())
        .take(count)
        .collect();
    Ok(Orders {
        routed_bytes,
        found: count_found,
        better,
    })
}

struct Search<'a> {
    region: &'a Region,
    sides: &'a [Side],
    keys: &'a [Vec<Vec<usize>>],
    pricing: Pricing,
}

impl Search<'_> {
    /// The routed joins below `shape`: what they produce, their keys, their
    /// leaves and the bytes they produce and move; `None` when one does not
    /// join on a key.
    fn routed(&self, shape: &Shape) -> Option<(Side, Vec<Vec<usize>>, u32, f64)> {
        match shape {
            Shape::Leaf(leaf) => {
                Some((self.sides[*leaf], self.keys[*leaf].clone(), 1 << leaf, 0.0))
            }
            Shape::Join(left, right, filtered) => {
                let (left_side, left_keys, left_leaves, left_bytes) = self.routed(left)?;
                let (right_side, right_keys, right_leaves, right_bytes) = self.routed(right)?;
                let on = self.region.connecting(left_leaves, right_leaves, false);
                let keys = joined_keys(&left_keys, &right_keys, &on)?;
                let joined = left_side.joined(&right_side, *filtered);
                let bytes = self.pricing.cost(&left_side, &right_side, &joined);
                Some((
                    joined,
                    keys,
                    left_leaves | right_leaves,
                    left_bytes + right_bytes + bytes,
                ))
            }
        }
    }

    /// Extend `order`, which joined the leaves in `joined` into `side` with
    /// `keys` for `bytes`, by every leaf it may join next, adding each
    /// complete order to `found`.
    fn extend(
        &self,
        order: &mut Vec<usize>,
        joined: u32,
        side: Side,
        keys: &[Vec<usize>],
        bytes: f64,
        found: &mut Vec<Order>,
    ) {
        let n = self.sides.len();
        if order.len() == n {
            found.push(Order {
                leaves: order.clone(),
                proxy_bytes: bytes,
            });
            return;
        }
        let first = order.len() == 1;
        for (leaf, (leaf_side, leaf_keys)) in self.sides.iter().zip(self.keys).enumerate() {
            // The first two leaves join either way round.
            if joined & (1 << leaf) != 0 || (first && leaf < order[0]) {
                continue;
            }
            let on = self.region.connecting(joined, 1 << leaf, true);
            if on.is_empty() {
                continue;
            }
            let Some(next_keys) = joined_keys(keys, leaf_keys, &on) else {
                continue;
            };
            let filtered = self.region.filtered(joined, leaf, first);
            let next = side.joined(leaf_side, filtered);
            let cost = self.pricing.cost(&side, leaf_side, &next);
            order.push(leaf);
            self.extend(
                order,
                joined | (1 << leaf),
                next,
                &next_keys,
                bytes + cost,
                found,
            );
            order.pop();
        }
    }
}

/// `plan` with its regions joined in `orders`, one for each region in the
/// order [`regions`] lists them (`None`, or a missing entry, keeps a region
/// as routed), and its projections pruned again for the new joins
/// (DataFusion's `OptimizeProjections`, with `config`). No other rule runs
/// again, so the leaves stay as they were. Fails when an order is not one
/// of its region's leaves, a join would have no key, or the output would
/// change.
pub fn rewrite(
    plan: &LogicalPlan,
    orders: &[Option<Vec<usize>>],
    config: &dyn OptimizerConfig,
) -> DataFusionResult<LogicalPlan> {
    if orders.iter().all(Option::is_none) {
        return Ok(plan.clone());
    }
    let mut next = 0;
    let rewritten = rewrite_node(plan, orders, &mut next)?;
    let rewritten = OptimizeProjections::new().rewrite(rewritten, config)?.data;
    let same = rewritten.schema().iter().eq(plan.schema().iter());
    if !same {
        return plan_err!("joining in another order changed the output schema");
    }
    Ok(rewritten)
}

fn rewrite_node(
    plan: &LogicalPlan,
    orders: &[Option<Vec<usize>>],
    next: &mut usize,
) -> DataFusionResult<LogicalPlan> {
    if in_region(plan) {
        let index = *next;
        *next += 1;
        let region = region(plan);
        let leaves = region
            .leaves
            .iter()
            .map(|leaf| rewrite_node(leaf, orders, next))
            .collect::<DataFusionResult<Vec<_>>>()?;
        return match orders.get(index).and_then(Option::as_ref) {
            Some(order) => rebuild(&region, leaves, order),
            None if leaves == region.leaves => Ok(plan.clone()),
            None => replace_leaves(plan, &mut leaves.into_iter()),
        };
    }
    let inputs = plan.inputs();
    if inputs.is_empty() {
        return Ok(plan.clone());
    }
    let rewritten = inputs
        .iter()
        .map(|input| rewrite_node(input, orders, next))
        .collect::<DataFusionResult<Vec<_>>>()?;
    if rewritten.iter().zip(&inputs).all(|(new, old)| new == *old) {
        return Ok(plan.clone());
    }
    plan.with_new_exprs(plan.expressions(), rewritten)
}

/// The region rooted at `plan` as routed, with its leaves replaced by
/// `leaves`, left to right.
fn replace_leaves(
    plan: &LogicalPlan,
    leaves: &mut impl Iterator<Item = LogicalPlan>,
) -> DataFusionResult<LogicalPlan> {
    if !in_region(plan) {
        return match leaves.next() {
            Some(leaf) => Ok(leaf),
            None => plan_err!("a region has fewer leaves than its joins read"),
        };
    }
    let inputs = plan
        .inputs()
        .into_iter()
        .map(|input| replace_leaves(input, leaves))
        .collect::<DataFusionResult<Vec<_>>>()?;
    plan.with_new_exprs(plan.expressions(), inputs)
}

/// `region` joined left-deep in `order`, of its `leaves`, with its output
/// schema.
fn rebuild(
    region: &Region,
    leaves: Vec<LogicalPlan>,
    order: &[usize],
) -> DataFusionResult<LogicalPlan> {
    let n = region.leaves.len();
    let mut sorted = order.to_vec();
    sorted.sort_unstable();
    if region.ineligible.is_some() || sorted != (0..n).collect::<Vec<_>>() || leaves.len() != n {
        return plan_err!("an order for a region is not one of its eligible leaves");
    }
    let column = |id: usize| Expr::Column(region.columns[id].column.clone());
    let mut placed = vec![false; region.conditions.len()];
    let mut joined: u32 = 1 << order[0];
    let mut plan = leaves[order[0]].clone();
    for &leaf in &order[1..] {
        let on: Vec<(Expr, Expr)> = region
            .connecting(joined, 1 << leaf, true)
            .into_iter()
            .map(|(left, right)| (column(left), column(right)))
            .collect();
        if on.is_empty() {
            return plan_err!("an order for a region joins an input without a key");
        }
        joined |= 1 << leaf;
        let mut conditions = Vec::new();
        for (index, condition) in region.conditions.iter().enumerate() {
            if !placed[index] && condition.leaves & !joined == 0 {
                placed[index] = true;
                conditions.push(condition.expr.clone());
            }
        }
        plan = LogicalPlan::Join(Join::try_new(
            Arc::new(plan),
            Arc::new(leaves[leaf].clone()),
            on,
            conjunction(conditions),
            JoinType::Inner,
            JoinConstraint::On,
            NullEquality::NullEqualsNothing,
            false,
        )?);
    }
    Ok(LogicalPlan::Projection(Projection::new_from_schema(
        Arc::new(plan),
        Arc::clone(&region.schema),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::datatypes::{Field, Schema};
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::logical_expr::{col, lit, table_scan, LogicalPlanBuilder};
    use datafusion::optimizer::OptimizerContext;

    /// A table `name` of Int64 columns `columns`.
    fn table(name: &str, columns: &[&str]) -> LogicalPlanBuilder {
        let schema = Schema::new(
            columns
                .iter()
                .map(|column| Field::new(*column, DataType::Int64, false))
                .collect::<Vec<_>>(),
        );
        table_scan(Some(name), &schema, None).unwrap()
    }

    fn estimate(rows: f64, base_rows: f64) -> NodeEstimate {
        NodeEstimate {
            rows,
            sigma: 0.0,
            bytes: rows * 16.0,
            base_rows,
            basis: Basis::default(),
        }
    }

    fn join(
        left: LogicalPlanBuilder,
        right: LogicalPlan,
        keys: (Vec<&str>, Vec<&str>),
        filter: Option<Expr>,
    ) -> LogicalPlanBuilder {
        left.join(right, JoinType::Inner, keys, filter).unwrap()
    }

    /// TPC-H Q5's joins as DataFusion orders them: customer, orders,
    /// lineitem, supplier (on two keys), nation, region.
    fn q5() -> LogicalPlan {
        let c = table("customer", &["c_custkey", "c_nationkey"]);
        let o = table("orders", &["o_orderkey", "o_custkey"])
            .build()
            .unwrap();
        let l = table("lineitem", &["l_orderkey", "l_suppkey", "l_price"])
            .build()
            .unwrap();
        let s = table("supplier", &["s_suppkey", "s_nationkey"])
            .build()
            .unwrap();
        let n = table("nation", &["n_nationkey", "n_regionkey", "n_name"])
            .build()
            .unwrap();
        let r = table("region", &["r_regionkey", "r_name"]).build().unwrap();
        let plan = join(c, o, (vec!["c_custkey"], vec!["o_custkey"]), None);
        let plan = join(plan, l, (vec!["o_orderkey"], vec!["l_orderkey"]), None);
        let plan = join(
            plan,
            s,
            (
                vec!["l_suppkey", "c_nationkey"],
                vec!["s_suppkey", "s_nationkey"],
            ),
            None,
        );
        let plan = join(plan, n, (vec!["s_nationkey"], vec!["n_nationkey"]), None);
        let plan = join(plan, r, (vec!["n_regionkey"], vec!["r_regionkey"]), None);
        plan.project(vec![col("n_name"), col("l_price")])
            .unwrap()
            .build()
            .unwrap()
    }

    /// Q5's estimates at scale 100 with its filters: orders of one year,
    /// one region.
    fn q5_estimates() -> Vec<NodeEstimate> {
        vec![
            estimate(15e6, 15e6),    // customer
            estimate(22.8e6, 150e6), // orders, one year
            estimate(600e6, 600e6),  // lineitem
            estimate(1e6, 1e6),      // supplier
            estimate(25.0, 25.0),    // nation
            estimate(1.0, 5.0),      // region, one of five
        ]
    }

    fn pricing() -> Pricing {
        Pricing {
            tasks: 4,
            collect_max_bytes: 256.0 * 1024.0 * 1024.0,
        }
    }

    #[test]
    fn regions_are_found_with_their_leaves_and_routed_order() {
        let plan = q5();
        let found = regions(&plan);
        assert_eq!(found.len(), 1);
        let region = &found[0];
        assert_eq!(
            region.names,
            ["customer", "orders", "lineitem", "supplier", "nation", "region"]
        );
        assert!(region.ineligible.is_none(), "{:?}", region.ineligible);
        assert_eq!(
            region.describe_routed(),
            "customer ⋈ orders ⋈ lineitem ⋈ supplier ⋈ nation ⋈ region"
        );
        assert_eq!(region.shape.sequence(), Some(vec![0, 1, 2, 3, 4, 5]));
        assert_eq!(region.pairs.len(), 6);
    }

    #[test]
    fn presumed_keys_follow_the_smaller_side_of_every_equality() {
        let region = &regions(&q5())[0];
        let sides: Vec<Side> = q5_estimates()
            .iter()
            .zip(&region.leaves)
            .map(|(estimate, leaf)| Side::of(estimate, leaf))
            .collect();
        let keys = region.keys(&sides);
        let names = |leaf: usize| -> Vec<Vec<String>> {
            keys[leaf]
                .iter()
                .map(|key| {
                    key.iter()
                        .map(|&id| region.columns[id].column.name.clone())
                        .collect()
                })
                .collect()
        };
        assert_eq!(names(0), [["c_custkey"]]);
        assert_eq!(names(1), [["o_orderkey"]]);
        assert!(names(2).is_empty());
        // The supplier's nation key joins the smaller nations, so it is no
        // key of the suppliers, though the larger customers join it.
        assert_eq!(names(3), [["s_suppkey"]]);
        assert_eq!(names(4), [["n_nationkey"]]);
        assert_eq!(names(5), [["r_regionkey"]]);
    }

    #[test]
    fn orders_start_from_the_selective_leaves_and_never_multiply_rows() {
        let region = &regions(&q5())[0];
        let orders = orders(region, &q5_estimates(), pricing(), 3).unwrap();
        assert!(orders.found > 1);
        assert_eq!(orders.better.len(), 3);
        let best = &orders.better[0];
        // Joining a fifth of the customers to their orders before lineitem
        // is reached.
        assert!(
            best.proxy_bytes < 0.6 * orders.routed_bytes,
            "{} of {}",
            best.proxy_bytes,
            orders.routed_bytes
        );
        assert_eq!(
            region.describe(&best.leaves),
            "nation ⋈ region ⋈ customer ⋈ orders ⋈ lineitem ⋈ supplier"
        );
        for order in &orders.better {
            // Joining the suppliers to the customers of a nation on the
            // nation key alone would multiply rows.
            let position = |leaf: usize| order.leaves.iter().position(|&l| l == leaf).unwrap();
            assert!(
                position(3) > position(2) || position(3) < position(0),
                "{}",
                region.describe(&order.leaves)
            );
        }
        // Listing is deterministic.
        assert_eq!(
            orders,
            super::orders(region, &q5_estimates(), pricing(), 3).unwrap()
        );
        let one = super::orders(region, &q5_estimates(), pricing(), 1).unwrap();
        assert_eq!(one.better, orders.better[..1]);
    }

    #[test]
    fn a_routed_order_estimated_best_is_kept() {
        // The selective dimension is joined first as written.
        let d1 = table("d1", &["d1_k"]);
        let f = table("f", &["f_k1", "f_k2"]).build().unwrap();
        let d2 = table("d2", &["d2_k"]).build().unwrap();
        let plan = join(d1, f, (vec!["d1_k"], vec!["f_k1"]), None);
        let plan = join(plan, d2, (vec!["f_k2"], vec!["d2_k"]), None)
            .build()
            .unwrap();
        let region = &regions(&plan)[0];
        let estimates = [
            estimate(1.0, 100.0),
            estimate(1e6, 1e6),
            estimate(100.0, 100.0),
        ];
        let orders = orders(region, &estimates, pricing(), 3).unwrap();
        // The dimensions share no key, so the fact joins one of them first.
        assert_eq!(orders.found, 2);
        assert!(orders.better.is_empty(), "{:?}", orders.better);
    }

    #[test]
    fn regions_need_three_to_eight_leaves_with_keys_of_one_leaf() {
        let a = table("a", &["a_k", "a_x"]);
        let b = table("b", &["b_k"]).build().unwrap();
        let two = join(a, b, (vec!["a_k"], vec!["b_k"]), None)
            .build()
            .unwrap();
        let found = regions(&two);
        assert_eq!(found.len(), 1);
        assert!(found[0].ineligible.is_some());
        assert!(orders(&found[0], &[], pricing(), 3).is_err());

        // A condition that could fail on other rows.
        let a = table("a", &["a_k", "a_x"]);
        let b = table("b", &["b_k", "b_x"]).build().unwrap();
        let c = table("c", &["c_k"]).build().unwrap();
        let plan = join(
            a,
            b,
            (vec!["a_k"], vec!["b_k"]),
            Some((col("a_x") / col("b_x")).gt(lit(1i64))),
        );
        let plan = join(plan, c, (vec!["a_k"], vec!["c_k"]), None)
            .build()
            .unwrap();
        let found = regions(&plan);
        assert_eq!(found.len(), 1);
        assert!(found[0]
            .ineligible
            .as_deref()
            .is_some_and(|why| why.contains("could fail")));
    }

    #[test]
    fn a_routed_join_on_no_key_keeps_the_region_as_routed() {
        // b and c join on a column neither is presumed unique in.
        let a = table("a", &["a_k"]);
        let b = table("b", &["b_k", "b_g"]).build().unwrap();
        let c = table("c", &["c_k", "c_g"]).build().unwrap();
        let plan = join(a, b, (vec!["a_k"], vec!["b_k"]), None);
        let plan = join(plan, c, (vec!["b_g"], vec!["c_g"]), None)
            .build()
            .unwrap();
        let region = &regions(&plan)[0];
        assert!(region.ineligible.is_none());
        let estimates = [estimate(10.0, 10.0), estimate(1e6, 1e6), estimate(1e6, 1e6)];
        let why = orders(region, &estimates, pricing(), 3).unwrap_err();
        assert!(why.contains("presumed unique"), "{why}");
    }

    #[test]
    fn rewriting_joins_in_order_keeps_the_output_and_every_condition() {
        let plan = q5();
        let region = &regions(&plan)[0];
        let best = orders(region, &q5_estimates(), pricing(), 1)
            .unwrap()
            .better[0]
            .leaves
            .clone();
        let config = OptimizerContext::new();
        let rewritten = rewrite(&plan, &[Some(best.clone())], &config).unwrap();
        assert_eq!(
            rewritten.schema().iter().collect::<Vec<_>>(),
            plan.schema().iter().collect::<Vec<_>>()
        );
        let again = &regions(&rewritten)[0];
        assert_eq!(again.describe_routed(), region.describe(&best));
        // Every equality as written is applied, and the nation key the
        // customers are joined on is implied by them.
        let mut written: Vec<String> = Vec::new();
        let mut on: Vec<String> = Vec::new();
        for (a, b) in &region.pairs {
            let mut pair = [
                region.columns[*a].column.name.clone(),
                region.columns[*b].column.name.clone(),
            ];
            pair.sort();
            written.push(pair.join("="));
        }
        let _ = rewritten.apply(|node| {
            if let Some(join) = inner_join(node) {
                for (a, b) in &join.on {
                    let mut pair = [a.to_string(), b.to_string()];
                    pair.iter_mut().for_each(|name| {
                        *name = name.rsplit('.').next().unwrap_or_default().to_string()
                    });
                    pair.sort();
                    on.push(pair.join("="));
                }
            }
            Ok(TreeNodeRecursion::Continue)
        });
        for pair in &written {
            assert!(on.contains(pair), "{pair} in {on:?}");
        }
        assert!(
            on.contains(&"c_nationkey=n_nationkey".to_string()),
            "{on:?}"
        );
        // Keeping every region as routed changes nothing.
        assert_eq!(rewrite(&plan, &[None], &config).unwrap(), plan);
        // An order that is not one of the leaves fails.
        assert!(rewrite(&plan, &[Some(vec![0, 1, 2])], &config).is_err());
    }

    #[test]
    fn conditions_move_to_the_lowest_join_reading_their_leaves() {
        // a ⋈ b ⋈ c, with a condition on a and c applied at the last join.
        let a = table("a", &["a_k", "a_x"]);
        let b = table("b", &["b_k", "b_c"]).build().unwrap();
        let c = table("c", &["c_k", "c_x"]).build().unwrap();
        let plan = join(a, b, (vec!["a_k"], vec!["b_k"]), None);
        let plan = join(
            plan,
            c,
            (vec!["b_c"], vec!["c_k"]),
            Some(col("a_x").not_eq(col("c_x"))),
        )
        .build()
        .unwrap();
        let region = &regions(&plan)[0];
        assert!(region.ineligible.is_none(), "{:?}", region.ineligible);
        assert_eq!(region.conditions.len(), 1);
        let config = OptimizerContext::new();
        // c ⋈ b first, then a: the condition goes to the join with a.
        let rewritten = rewrite(&plan, &[Some(vec![1, 2, 0])], &config).unwrap();
        let mut filters = Vec::new();
        let _ = rewritten.apply(|node| {
            if let Some(join) = inner_join(node) {
                filters.push(join.filter.as_ref().map(ToString::to_string));
            }
            Ok(TreeNodeRecursion::Continue)
        });
        assert_eq!(filters.len(), 2);
        assert!(filters[0].is_some(), "{filters:?}");
        assert!(filters[1].is_none(), "{filters:?}");
    }

    #[test]
    fn nested_regions_are_listed_and_rewritten_in_order() {
        // An aggregate of a ⋈ b ⋈ c joined with d and e.
        let a = table("a", &["a_k", "a_g"]);
        let b = table("b", &["b_k"]).build().unwrap();
        let c = table("c", &["c_k"]).build().unwrap();
        let inner = join(a, b, (vec!["a_k"], vec!["b_k"]), None);
        let inner = join(inner, c, (vec!["a_k"], vec!["c_k"]), None)
            .aggregate(vec![col("a_g")], Vec::<Expr>::new())
            .unwrap()
            .build()
            .unwrap();
        let d = table("d", &["d_k", "d_g"]);
        let e = table("e", &["e_k"]).build().unwrap();
        let outer = join(d, inner, (vec!["d_g"], vec!["a_g"]), None);
        let outer = join(outer, e, (vec!["d_k"], vec!["e_k"]), None)
            .build()
            .unwrap();
        let found = regions(&outer);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].names, ["d", "aggregate", "e"]);
        assert_eq!(found[1].names, ["a", "b", "c"]);
        // The aggregate's group-by column is its key.
        assert_eq!(found[0].grouped.len(), 1);
        let config = OptimizerContext::new();
        let rewritten = rewrite(&outer, &[None, Some(vec![1, 2, 0])], &config).unwrap();
        let again = regions(&rewritten);
        assert_eq!(again[0].describe_routed(), "d ⋈ aggregate ⋈ e");
        assert_eq!(again[1].describe_routed(), "b ⋈ c ⋈ a");
        assert_eq!(
            rewritten.schema().iter().collect::<Vec<_>>(),
            outer.schema().iter().collect::<Vec<_>>()
        );
    }

    #[test]
    fn classes_join_columns_made_equal() {
        assert_eq!(classes(4, &[(0, 1), (2, 1)]), [0, 0, 0, 3]);
        assert_eq!(classes(3, &[]), [0, 1, 2]);
    }

    #[test]
    fn only_conditions_that_cannot_fail_qualify() {
        assert!(cannot_fail(&col("a").eq(lit(1i64)).or(col("b").is_null())));
        assert!(cannot_fail(&col("a").between(lit(1i64), lit(2i64))));
        assert!(cannot_fail(&col("a").in_list(vec![lit(1i64)], false)));
        assert!(!cannot_fail(&(col("a") + lit(1i64)).gt(col("b"))));
        assert!(!cannot_fail(
            &datafusion::logical_expr::cast(col("a"), DataType::Int32).eq(col("b"))
        ));
    }
}
