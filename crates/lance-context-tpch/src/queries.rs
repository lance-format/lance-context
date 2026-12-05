//! The 22 TPC-H queries, as run against a fixture.
//!
//! The text of each query (`queries/qNN.sql`) is the TPC-H specification's
//! template, as bundled with `tpchgen` 4.0.0, with the validation parameters
//! of the specification's clause 2.4.x.4 substituted (the parameters the
//! official answers were computed with). Equivalent adaptations:
//!
//! - The templates' row-count directives are `LIMIT` clauses: Q2 100, Q3 10,
//!   Q10 20, Q18 100 and Q21 100 rows.
//! - Q1 writes the interval `interval '90' day (3)` as `interval '90' day`:
//!   DataFusion does not parse the precision qualifier, which does not change
//!   the value.
//! - Q15 defines `revenue0` with a common table expression instead of a view
//!   (TPC-H's approved variant; the engine runs no DDL).
//! - Statements carry no trailing semicolon.
//!
//! Q11's `FRACTION` is 0.0001 / SF (clause 2.4.11.3), the only parameter
//! that depends on the scale factor: [`Query::sql_at`] writes it with ten
//! decimals as `qgen` does, 0.0001000000 at scale factor 1 (the validation
//! value) and 0.0000100000 at 10.

use std::borrow::Cow;

use crate::schema::Table;

/// Q11's `FRACTION` at scale factor 1; [`Query::sql_at`] divides it by the
/// scale factor.
const Q11_FRACTION: f64 = 0.0001;
/// How `queries/q11.sql` writes `FRACTION`: at scale factor 1.
const Q11_FRACTION_AT_SF1: &str = "0.0001000000";

/// One TPC-H query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Query {
    pub number: u8,
    pub name: &'static str,
    pub sql: &'static str,
    /// The tables the query reads, each pinned to the fixture's version.
    pub tables: &'static [Table],
    /// Positions of the output columns the query orders by, in `ORDER BY`
    /// order. Rows equal in all of them may come in any order.
    pub order_by: &'static [usize],
    /// The row limit, for queries that have one.
    pub limit: Option<usize>,
}

/// Every query, by number.
pub const QUERIES: [Query; 22] = [
    Query {
        number: 1,
        name: "Pricing Summary Report",
        sql: include_str!("../queries/q01.sql"),
        tables: &[Table::LineItem],
        order_by: &[0, 1],
        limit: None,
    },
    Query {
        number: 2,
        name: "Minimum Cost Supplier",
        sql: include_str!("../queries/q02.sql"),
        tables: &[
            Table::Part,
            Table::Supplier,
            Table::PartSupp,
            Table::Nation,
            Table::Region,
        ],
        order_by: &[0, 2, 1, 3],
        limit: Some(100),
    },
    Query {
        number: 3,
        name: "Shipping Priority",
        sql: include_str!("../queries/q03.sql"),
        tables: &[Table::Customer, Table::Orders, Table::LineItem],
        order_by: &[1, 2],
        limit: Some(10),
    },
    Query {
        number: 4,
        name: "Order Priority Checking",
        sql: include_str!("../queries/q04.sql"),
        tables: &[Table::Orders, Table::LineItem],
        order_by: &[0],
        limit: None,
    },
    Query {
        number: 5,
        name: "Local Supplier Volume",
        sql: include_str!("../queries/q05.sql"),
        tables: &[
            Table::Customer,
            Table::Orders,
            Table::LineItem,
            Table::Supplier,
            Table::Nation,
            Table::Region,
        ],
        order_by: &[1],
        limit: None,
    },
    Query {
        number: 6,
        name: "Forecasting Revenue Change",
        sql: include_str!("../queries/q06.sql"),
        tables: &[Table::LineItem],
        order_by: &[],
        limit: None,
    },
    Query {
        number: 7,
        name: "Volume Shipping",
        sql: include_str!("../queries/q07.sql"),
        tables: &[
            Table::Supplier,
            Table::LineItem,
            Table::Orders,
            Table::Customer,
            Table::Nation,
        ],
        order_by: &[0, 1, 2],
        limit: None,
    },
    Query {
        number: 8,
        name: "National Market Share",
        sql: include_str!("../queries/q08.sql"),
        tables: &[
            Table::Part,
            Table::Supplier,
            Table::LineItem,
            Table::Orders,
            Table::Customer,
            Table::Nation,
            Table::Region,
        ],
        order_by: &[0],
        limit: None,
    },
    Query {
        number: 9,
        name: "Product Type Profit Measure",
        sql: include_str!("../queries/q09.sql"),
        tables: &[
            Table::Part,
            Table::Supplier,
            Table::LineItem,
            Table::PartSupp,
            Table::Orders,
            Table::Nation,
        ],
        order_by: &[0, 1],
        limit: None,
    },
    Query {
        number: 10,
        name: "Returned Item Reporting",
        sql: include_str!("../queries/q10.sql"),
        tables: &[
            Table::Customer,
            Table::Orders,
            Table::LineItem,
            Table::Nation,
        ],
        order_by: &[2],
        limit: Some(20),
    },
    Query {
        number: 11,
        name: "Important Stock Identification",
        sql: include_str!("../queries/q11.sql"),
        tables: &[Table::PartSupp, Table::Supplier, Table::Nation],
        order_by: &[1],
        limit: None,
    },
    Query {
        number: 12,
        name: "Shipping Modes and Order Priority",
        sql: include_str!("../queries/q12.sql"),
        tables: &[Table::Orders, Table::LineItem],
        order_by: &[0],
        limit: None,
    },
    Query {
        number: 13,
        name: "Customer Distribution",
        sql: include_str!("../queries/q13.sql"),
        tables: &[Table::Customer, Table::Orders],
        order_by: &[1, 0],
        limit: None,
    },
    Query {
        number: 14,
        name: "Promotion Effect",
        sql: include_str!("../queries/q14.sql"),
        tables: &[Table::LineItem, Table::Part],
        order_by: &[],
        limit: None,
    },
    Query {
        number: 15,
        name: "Top Supplier",
        sql: include_str!("../queries/q15.sql"),
        tables: &[Table::LineItem, Table::Supplier],
        order_by: &[0],
        limit: None,
    },
    Query {
        number: 16,
        name: "Parts/Supplier Relationship",
        sql: include_str!("../queries/q16.sql"),
        tables: &[Table::PartSupp, Table::Part, Table::Supplier],
        order_by: &[3, 0, 1, 2],
        limit: None,
    },
    Query {
        number: 17,
        name: "Small-Quantity-Order Revenue",
        sql: include_str!("../queries/q17.sql"),
        tables: &[Table::LineItem, Table::Part],
        order_by: &[],
        limit: None,
    },
    Query {
        number: 18,
        name: "Large Volume Customer",
        sql: include_str!("../queries/q18.sql"),
        tables: &[Table::Customer, Table::Orders, Table::LineItem],
        order_by: &[4, 3],
        limit: Some(100),
    },
    Query {
        number: 19,
        name: "Discounted Revenue",
        sql: include_str!("../queries/q19.sql"),
        tables: &[Table::LineItem, Table::Part],
        order_by: &[],
        limit: None,
    },
    Query {
        number: 20,
        name: "Potential Part Promotion",
        sql: include_str!("../queries/q20.sql"),
        tables: &[
            Table::Supplier,
            Table::Nation,
            Table::PartSupp,
            Table::Part,
            Table::LineItem,
        ],
        order_by: &[0],
        limit: None,
    },
    Query {
        number: 21,
        name: "Suppliers Who Kept Orders Waiting",
        sql: include_str!("../queries/q21.sql"),
        tables: &[
            Table::Supplier,
            Table::LineItem,
            Table::Orders,
            Table::Nation,
        ],
        order_by: &[1, 0],
        limit: Some(100),
    },
    Query {
        number: 22,
        name: "Global Sales Opportunity",
        sql: include_str!("../queries/q22.sql"),
        tables: &[Table::Customer, Table::Orders],
        order_by: &[0],
        limit: None,
    },
];

impl Query {
    /// The statement for a fixture at `scale_factor`: [`Query::sql`], with
    /// Q11's `FRACTION` 0.0001 / SF written with ten decimals as `qgen`
    /// writes it.
    pub fn sql_at(&self, scale_factor: f64) -> Cow<'static, str> {
        if self.number != 11 {
            return Cow::Borrowed(self.sql);
        }
        let fraction = format!("{:.10}", Q11_FRACTION / scale_factor);
        Cow::Owned(self.sql.replacen(Q11_FRACTION_AT_SF1, &fraction, 1))
    }
}

/// Query `number` (1 to 22).
pub fn query(number: u8) -> Option<&'static Query> {
    QUERIES.iter().find(|query| query.number == number)
}

/// Query numbers from a list such as `1,3,5-7`; every query when `spec` is
/// `all` or empty.
pub fn parse_selection(spec: &str) -> Result<Vec<u8>, String> {
    let spec = spec.trim();
    if spec.is_empty() || spec.eq_ignore_ascii_case("all") {
        return Ok(QUERIES.iter().map(|query| query.number).collect());
    }
    let mut numbers = Vec::new();
    for item in spec.split(',') {
        let item = item.trim();
        let parse = |text: &str| {
            text.trim()
                .trim_start_matches(['q', 'Q'])
                .parse::<u8>()
                .ok()
                .filter(|number| query(*number).is_some())
                .ok_or_else(|| format!("{text:?} is not a TPC-H query number (1 to 22)"))
        };
        match item.split_once('-') {
            Some((first, last)) => {
                let (first, last) = (parse(first)?, parse(last)?);
                if first > last {
                    return Err(format!("{item:?} is an empty range"));
                }
                numbers.extend(first..=last);
            }
            None => numbers.push(parse(item)?),
        }
    }
    Ok(numbers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_query_is_one_read_only_statement_with_its_tables() {
        for (index, query) in QUERIES.iter().enumerate() {
            assert_eq!(usize::from(query.number), index + 1);
            let sql = query.sql.to_lowercase();
            assert!(
                sql.starts_with("select") || sql.starts_with("with"),
                "Q{}",
                query.number
            );
            assert!(!sql.contains(';'), "Q{}", query.number);
            assert!(
                !sql.contains(':'),
                "Q{} has an unsubstituted parameter",
                query.number
            );
            assert!(!sql.contains("create") && !sql.contains("drop"));
            // Case-sensitive: literals such as 'Customer' are not tables.
            let words: Vec<&str> = query
                .sql
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .collect();
            for table in Table::ALL {
                assert_eq!(
                    words.contains(&table.name()),
                    query.tables.contains(&table),
                    "Q{} and {table}",
                    query.number
                );
            }
            assert_eq!(
                query.limit.is_some(),
                sql.contains("\nlimit "),
                "Q{}",
                query.number
            );
        }
        assert!(query(15).unwrap().sql.starts_with("with revenue0"));
        assert!(query(23).is_none());
    }

    #[test]
    fn only_q11_depends_on_the_scale_factor() {
        for query in QUERIES {
            assert_eq!(query.sql_at(1.0), query.sql, "Q{}", query.number);
            if query.number != 11 {
                assert_eq!(query.sql_at(10.0), query.sql, "Q{}", query.number);
            }
        }
        let q11 = query(11).unwrap();
        assert_eq!(q11.sql.matches(Q11_FRACTION_AT_SF1).count(), 1);
        for (scale_factor, fraction) in [
            (0.01, "* 0.0100000000\n"),
            (0.1, "* 0.0010000000\n"),
            (10.0, "* 0.0000100000\n"),
            (30.0, "* 0.0000033333\n"),
            (100.0, "* 0.0000010000\n"),
            (1000.0, "* 0.0000001000\n"),
        ] {
            let sql = q11.sql_at(scale_factor);
            assert!(sql.contains(fraction), "{scale_factor}: {sql}");
            assert_eq!(sql.replace(&fraction[2..14], Q11_FRACTION_AT_SF1), q11.sql);
        }
    }

    #[test]
    fn selections() {
        assert_eq!(parse_selection("all").unwrap().len(), 22);
        assert_eq!(parse_selection("1, q3,5-7").unwrap(), [1, 3, 5, 6, 7]);
        assert!(parse_selection("0").is_err());
        assert!(parse_selection("23").is_err());
        assert!(parse_selection("7-5").is_err());
    }
}
