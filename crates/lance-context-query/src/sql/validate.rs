//! Statement validation: exactly one read-only statement per request.
//!
//! Validation happens twice. The parsed statement must be one of the
//! allowed kinds, and the planned logical plan is verified with DataFusion's
//! [`SQLOptions`](datafusion::execution::context::SQLOptions) with DDL, DML
//! and session statements disabled, which also rejects forms such as
//! `SELECT ... INTO` that plan to writes.

use std::ops::ControlFlow;

use datafusion::error::DataFusionError;
use datafusion::sql::parser::{DFParserBuilder, Statement as DfStatement};
use datafusion::sql::sqlparser::ast::{
    GroupByExpr, Query, SetExpr, Statement as SqlStatement, TableFactor, Visit, Visitor,
};
use datafusion::sql::sqlparser::dialect::dialect_from_str;

use crate::error::{ErrorCode, QueryError};

/// The statements a request may contain, for error messages.
pub const ALLOWED_STATEMENTS: &str =
    "SELECT/WITH/VALUES queries, EXPLAIN [ANALYZE], SHOW TABLES, SHOW COLUMNS and DESCRIBE";

/// What a validated statement does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StatementKind {
    /// `SELECT`, `WITH`, `VALUES` and set operations.
    Query,
    /// `EXPLAIN` without `ANALYZE`: plans only.
    Explain,
    /// `EXPLAIN ANALYZE`: runs the statement and reports metrics.
    ExplainAnalyze,
    /// `SHOW TABLES`.
    ShowTables,
    /// `SHOW COLUMNS FROM <table>`.
    ShowColumns,
    /// `DESCRIBE <table>`.
    Describe,
}

/// One parsed statement that passed read-only validation.
#[derive(Debug, Clone)]
pub struct ValidatedStatement {
    pub statement: DfStatement,
    pub kind: StatementKind,
    /// For `EXPLAIN [ANALYZE]`, what the explained statement is.
    pub explained: Option<StatementKind>,
}

/// Parse `sql` in `dialect` and accept exactly one read-only statement.
pub fn parse_read_only(
    sql: &str,
    dialect: &str,
    recursion_limit: usize,
) -> Result<ValidatedStatement, QueryError> {
    let parser_dialect = dialect_from_str(dialect).ok_or_else(|| {
        QueryError::invalid_request(format!("unsupported SQL dialect {dialect:?}"))
    })?;
    let mut statements = DFParserBuilder::new(sql)
        .with_dialect(parser_dialect.as_ref())
        .with_recursion_limit(recursion_limit)
        .build()
        .and_then(|mut parser| parser.parse_statements())
        .map_err(|error: DataFusionError| QueryError::from_datafusion(&error))?;
    if statements.len() > 1 {
        return Err(QueryError::not_allowed(format!(
            "a request must contain exactly one statement, found {}",
            statements.len()
        )));
    }
    let Some(statement) = statements.pop_front() else {
        return Err(QueryError::new(
            ErrorCode::InvalidSql,
            "the request contains no SQL statement",
        ));
    };
    let (kind, explained) = classify(&statement)?;
    reject_ignored_clauses(&statement)?;
    Ok(ValidatedStatement {
        statement,
        kind,
        explained,
    })
}

/// Reject clauses that parse but that DataFusion would silently ignore, such
/// as `TABLESAMPLE`, `FOR UPDATE` or `GROUP BY ... WITH ROLLUP`: running the
/// query without them would return results the SQL does not ask for.
fn reject_ignored_clauses(statement: &DfStatement) -> Result<(), QueryError> {
    let found = match statement {
        DfStatement::Statement(statement) => statement.visit(&mut IgnoredClauses),
        DfStatement::Explain(explain) => return reject_ignored_clauses(&explain.statement),
        _ => ControlFlow::Continue(()),
    };
    match found {
        ControlFlow::Continue(()) => Ok(()),
        ControlFlow::Break(clause) => Err(QueryError::new(ErrorCode::UnsupportedSql, clause)),
    }
}

struct IgnoredClauses;

impl Visitor for IgnoredClauses {
    type Break = &'static str;

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<Self::Break> {
        if !query.locks.is_empty() {
            return ControlFlow::Break("locking clauses (FOR UPDATE, FOR SHARE) are not supported");
        }
        if query.for_clause.is_some() {
            return ControlFlow::Break(
                "FOR XML, FOR JSON and FOR BROWSE clauses are not supported",
            );
        }
        if query.settings.is_some() {
            return ControlFlow::Break("SETTINGS clauses are not supported");
        }
        if query.format_clause.is_some() {
            return ControlFlow::Break("FORMAT clauses are not supported");
        }
        // Nested queries are visited separately.
        ignored_in_body(&query.body)
    }

    fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<Self::Break> {
        match factor {
            TableFactor::Table {
                with_hints,
                version,
                partitions,
                json_path,
                sample,
                index_hints,
                ..
            } => {
                if sample.is_some() {
                    return ControlFlow::Break("TABLESAMPLE is not supported");
                }
                if version.is_some() {
                    return ControlFlow::Break(
                        "time travel clauses are not supported; pin table versions in the request",
                    );
                }
                if !with_hints.is_empty() || !index_hints.is_empty() {
                    return ControlFlow::Break("table and index hints are not supported");
                }
                if !partitions.is_empty() {
                    return ControlFlow::Break("PARTITION selection is not supported");
                }
                if json_path.is_some() {
                    return ControlFlow::Break("JSON path table references are not supported");
                }
                ControlFlow::Continue(())
            }
            TableFactor::Derived {
                sample: Some(_), ..
            } => ControlFlow::Break("TABLESAMPLE is not supported"),
            _ => ControlFlow::Continue(()),
        }
    }
}

fn ignored_in_body(body: &SetExpr) -> ControlFlow<&'static str> {
    match body {
        SetExpr::Select(select) => {
            if select.prewhere.is_some() {
                return ControlFlow::Break("PREWHERE is not supported");
            }
            if !select.connect_by.is_empty() {
                return ControlFlow::Break("CONNECT BY is not supported");
            }
            if !select.lateral_views.is_empty() {
                return ControlFlow::Break("LATERAL VIEW is not supported");
            }
            if !select.cluster_by.is_empty()
                || !select.distribute_by.is_empty()
                || !select.sort_by.is_empty()
            {
                return ControlFlow::Break(
                    "CLUSTER BY, DISTRIBUTE BY and SORT BY are not supported",
                );
            }
            if select.value_table_mode.is_some() {
                return ControlFlow::Break(
                    "SELECT AS STRUCT and SELECT AS VALUE are not supported",
                );
            }
            match &select.group_by {
                GroupByExpr::All(modifiers) | GroupByExpr::Expressions(_, modifiers)
                    if !modifiers.is_empty() =>
                {
                    ControlFlow::Break(
                        "GROUP BY modifiers (WITH ROLLUP, WITH CUBE, WITH TOTALS) are not supported; \
                         use GROUP BY ROLLUP(...), CUBE(...) or GROUPING SETS",
                    )
                }
                _ => ControlFlow::Continue(()),
            }
        }
        SetExpr::SetOperation { left, right, .. } => {
            ignored_in_body(left)?;
            ignored_in_body(right)
        }
        _ => ControlFlow::Continue(()),
    }
}

/// What a statement is and, for `EXPLAIN`, what the explained statement is.
fn classify(statement: &DfStatement) -> Result<(StatementKind, Option<StatementKind>), QueryError> {
    match statement {
        DfStatement::Statement(statement) => classify_sql(statement),
        DfStatement::Explain(explain) => {
            let (explained, _) = classify(&explain.statement)?;
            let kind = if explain.analyze {
                StatementKind::ExplainAnalyze
            } else {
                StatementKind::Explain
            };
            Ok((kind, Some(explained)))
        }
        DfStatement::CreateExternalTable(_) => Err(not_allowed("CREATE EXTERNAL TABLE")),
        DfStatement::CopyTo(_) => Err(not_allowed("COPY")),
        DfStatement::Reset(_) => Err(not_allowed("RESET")),
    }
}

fn classify_sql(
    statement: &SqlStatement,
) -> Result<(StatementKind, Option<StatementKind>), QueryError> {
    match statement {
        SqlStatement::Query(_) => Ok((StatementKind::Query, None)),
        SqlStatement::ShowTables { .. } => Ok((StatementKind::ShowTables, None)),
        SqlStatement::ShowColumns { .. } => Ok((StatementKind::ShowColumns, None)),
        SqlStatement::ExplainTable { .. } => Ok((StatementKind::Describe, None)),
        SqlStatement::Explain {
            statement, analyze, ..
        } => {
            let (explained, _) = classify_sql(statement)?;
            let kind = if *analyze {
                StatementKind::ExplainAnalyze
            } else {
                StatementKind::Explain
            };
            Ok((kind, Some(explained)))
        }
        other => Err(not_allowed(statement_name(other))),
    }
}

fn not_allowed(what: &str) -> QueryError {
    QueryError::not_allowed(format!(
        "{what} is not allowed: the SQL API is read-only and accepts only {ALLOWED_STATEMENTS}"
    ))
}

/// A short name for a rejected statement: its leading keywords.
fn statement_name(statement: &SqlStatement) -> &'static str {
    let text = statement.to_string();
    let upper = text.trim_start().to_ascii_uppercase();
    const NAMES: &[&str] = &[
        "INSERT",
        "UPDATE",
        "DELETE",
        "MERGE",
        "CREATE",
        "DROP",
        "ALTER",
        "TRUNCATE",
        "COPY",
        "SET",
        "RESET",
        "START TRANSACTION",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "PREPARE",
        "EXECUTE",
        "DEALLOCATE",
        "USE",
        "GRANT",
        "REVOKE",
        "ANALYZE",
        "VACUUM",
        "CALL",
        "ATTACH",
        "DETACH",
        "INSTALL",
        "LOAD",
        "UNLOAD",
        "SHOW",
    ];
    NAMES
        .iter()
        .find(|name| upper.starts_with(*name))
        .copied()
        .unwrap_or("this statement")
}
