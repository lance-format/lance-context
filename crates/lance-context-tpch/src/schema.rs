//! The eight TPC-H tables: names, Arrow schemas and sizes.
//!
//! Types follow the TPC-H specification (clause 1.3): identifiers are
//! `Int64` (keys exceed `Int32` above scale factor 300), integers `Int32`,
//! decimals `Decimal128(15, 2)`, dates `Date32`, and fixed and variable text
//! `Utf8`. TPC-H data has no NULLs, so every field is non-nullable.

use std::fmt;
use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema, SchemaRef};

/// One TPC-H table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Table {
    Region,
    Nation,
    Supplier,
    Customer,
    Part,
    PartSupp,
    Orders,
    LineItem,
}

/// The precision and scale of every TPC-H decimal.
pub const DECIMAL_PRECISION: u8 = 15;
pub const DECIMAL_SCALE: i8 = 2;

impl Table {
    /// Every table, smallest first.
    pub const ALL: [Table; 8] = [
        Table::Region,
        Table::Nation,
        Table::Supplier,
        Table::Customer,
        Table::Part,
        Table::PartSupp,
        Table::Orders,
        Table::LineItem,
    ];

    /// The table's SQL name.
    pub fn name(self) -> &'static str {
        match self {
            Table::Region => "region",
            Table::Nation => "nation",
            Table::Supplier => "supplier",
            Table::Customer => "customer",
            Table::Part => "part",
            Table::PartSupp => "partsupp",
            Table::Orders => "orders",
            Table::LineItem => "lineitem",
        }
    }

    /// The table named `name`, if any.
    pub fn from_name(name: &str) -> Option<Table> {
        Table::ALL.into_iter().find(|table| table.name() == name)
    }

    /// The table's Arrow schema.
    pub fn schema(self) -> SchemaRef {
        let id = |name: &str| Field::new(name, DataType::Int64, false);
        let int = |name: &str| Field::new(name, DataType::Int32, false);
        let text = |name: &str| Field::new(name, DataType::Utf8, false);
        let date = |name: &str| Field::new(name, DataType::Date32, false);
        let decimal = |name: &str| {
            Field::new(
                name,
                DataType::Decimal128(DECIMAL_PRECISION, DECIMAL_SCALE),
                false,
            )
        };
        let fields = match self {
            Table::Region => vec![id("r_regionkey"), text("r_name"), text("r_comment")],
            Table::Nation => vec![
                id("n_nationkey"),
                text("n_name"),
                id("n_regionkey"),
                text("n_comment"),
            ],
            Table::Supplier => vec![
                id("s_suppkey"),
                text("s_name"),
                text("s_address"),
                id("s_nationkey"),
                text("s_phone"),
                decimal("s_acctbal"),
                text("s_comment"),
            ],
            Table::Customer => vec![
                id("c_custkey"),
                text("c_name"),
                text("c_address"),
                id("c_nationkey"),
                text("c_phone"),
                decimal("c_acctbal"),
                text("c_mktsegment"),
                text("c_comment"),
            ],
            Table::Part => vec![
                id("p_partkey"),
                text("p_name"),
                text("p_mfgr"),
                text("p_brand"),
                text("p_type"),
                int("p_size"),
                text("p_container"),
                decimal("p_retailprice"),
                text("p_comment"),
            ],
            Table::PartSupp => vec![
                id("ps_partkey"),
                id("ps_suppkey"),
                int("ps_availqty"),
                decimal("ps_supplycost"),
                text("ps_comment"),
            ],
            Table::Orders => vec![
                id("o_orderkey"),
                id("o_custkey"),
                text("o_orderstatus"),
                decimal("o_totalprice"),
                date("o_orderdate"),
                text("o_orderpriority"),
                text("o_clerk"),
                int("o_shippriority"),
                text("o_comment"),
            ],
            Table::LineItem => vec![
                id("l_orderkey"),
                id("l_partkey"),
                id("l_suppkey"),
                int("l_linenumber"),
                decimal("l_quantity"),
                decimal("l_extendedprice"),
                decimal("l_discount"),
                decimal("l_tax"),
                text("l_returnflag"),
                text("l_linestatus"),
                date("l_shipdate"),
                date("l_commitdate"),
                date("l_receiptdate"),
                text("l_shipinstruct"),
                text("l_shipmode"),
                text("l_comment"),
            ],
        };
        Arc::new(Schema::new(fields))
    }

    /// Rows at `scale_factor`; for `lineitem`, whose orders have one to
    /// seven items each, the expected number (exact for scale factor 1:
    /// 6,001,215).
    pub fn estimated_rows(self, scale_factor: f64) -> u64 {
        let scaled = |base: f64| (base * scale_factor) as u64;
        match self {
            Table::Region => 5,
            Table::Nation => 25,
            Table::Supplier => scaled(10_000.0),
            Table::Customer => scaled(150_000.0),
            Table::Part => scaled(200_000.0),
            Table::PartSupp => scaled(800_000.0),
            Table::Orders => scaled(1_500_000.0),
            Table::LineItem => scaled(6_001_215.0),
        }
    }

    /// Whether the generator can split the table into parts. Region and
    /// nation are fixed lists.
    pub fn splittable(self) -> bool {
        !matches!(self, Table::Region | Table::Nation)
    }
}

impl fmt::Display for Table {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip_and_schemas_have_prefixed_columns() {
        for table in Table::ALL {
            assert_eq!(Table::from_name(table.name()), Some(table));
            let prefix = match table {
                Table::PartSupp => "ps_",
                other => &other.name()[..1],
            };
            for field in table.schema().fields() {
                assert!(field.name().starts_with(prefix), "{table}: {field}");
                assert!(!field.is_nullable());
            }
        }
        assert_eq!(Table::from_name("lineitems"), None);
    }

    #[test]
    fn scale_factor_one_sizes() {
        let rows: Vec<u64> = Table::ALL
            .iter()
            .map(|table| table.estimated_rows(1.0))
            .collect();
        assert_eq!(
            rows,
            [5, 25, 10_000, 150_000, 200_000, 800_000, 1_500_000, 6_001_215]
        );
    }
}
