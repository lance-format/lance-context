//! TPC-H rows as Arrow record batches.
//!
//! Rows come from `tpchgen`, a Rust port of TPC-H `dbgen` whose output is
//! identical to `dbgen`'s. A table can be generated in numbered parts,
//! starting at part 1, that are exactly the whole table when concatenated
//! in order; parts are generated independently and in parallel.

use std::fmt::{Display, Write as _};
use std::sync::Arc;

use arrow_array::builder::StringBuilder;
use arrow_array::{
    ArrayRef, Date32Array, Decimal128Array, Int32Array, Int64Array, RecordBatch, StringArray,
};
use tpchgen::dates::TPCHDate;
use tpchgen::decimal::TPCHDecimal;
use tpchgen::generators::{
    Customer, CustomerGenerator, LineItem, LineItemGenerator, Nation, NationGenerator, Order,
    OrderGenerator, Part, PartGenerator, PartSupp, PartSuppGenerator, Region, RegionGenerator,
    Supplier, SupplierGenerator,
};

use crate::schema::{Table, DECIMAL_PRECISION, DECIMAL_SCALE};

/// The record batches of part `part` of `parts` of `table` at
/// `scale_factor`, `batch_rows` rows each (the last one may be shorter).
/// Region and nation are never split: their part 1 is the whole table and
/// later parts are empty.
pub fn batches(
    table: Table,
    scale_factor: f64,
    part: i32,
    parts: i32,
    batch_rows: usize,
) -> Box<dyn Iterator<Item = RecordBatch>> {
    assert!(
        (1..=parts).contains(&part),
        "part {part} is not in 1..={parts}"
    );
    assert!(batch_rows > 0, "batches need at least one row");
    if !table.splittable() && part > 1 {
        return Box::new(std::iter::empty());
    }
    let (part, parts) = if table.splittable() {
        (part, parts)
    } else {
        (1, 1)
    };
    match table {
        Table::Region => chunked(
            table,
            RegionGenerator::new(scale_factor, part, parts).iter(),
            batch_rows,
            region,
        ),
        Table::Nation => chunked(
            table,
            NationGenerator::new(scale_factor, part, parts).iter(),
            batch_rows,
            nation,
        ),
        Table::Supplier => chunked(
            table,
            SupplierGenerator::new(scale_factor, part, parts).iter(),
            batch_rows,
            supplier,
        ),
        Table::Customer => chunked(
            table,
            CustomerGenerator::new(scale_factor, part, parts).iter(),
            batch_rows,
            customer,
        ),
        Table::Part => chunked(
            table,
            PartGenerator::new(scale_factor, part, parts).iter(),
            batch_rows,
            self::part,
        ),
        Table::PartSupp => chunked(
            table,
            PartSuppGenerator::new(scale_factor, part, parts).iter(),
            batch_rows,
            partsupp,
        ),
        Table::Orders => chunked(
            table,
            OrderGenerator::new(scale_factor, part, parts).iter(),
            batch_rows,
            orders,
        ),
        Table::LineItem => chunked(
            table,
            LineItemGenerator::new(scale_factor, part, parts).iter(),
            batch_rows,
            lineitem,
        ),
    }
}

/// Converts `rows` of `table` to batches of `batch_rows` rows with
/// `convert`, which returns the table's columns.
fn chunked<I>(
    table: Table,
    rows: I,
    batch_rows: usize,
    convert: fn(&[I::Item]) -> Vec<ArrayRef>,
) -> Box<dyn Iterator<Item = RecordBatch>>
where
    I: Iterator + 'static,
{
    let schema = table.schema();
    let mut rows = rows;
    Box::new(std::iter::from_fn(move || {
        let chunk: Vec<I::Item> = rows.by_ref().take(batch_rows).collect();
        if chunk.is_empty() {
            return None;
        }
        Some(
            RecordBatch::try_new(Arc::clone(&schema), convert(&chunk))
                .expect("generated columns match their table's schema"),
        )
    }))
}

fn ids(values: impl Iterator<Item = i64>) -> ArrayRef {
    Arc::new(Int64Array::from_iter_values(values))
}

fn ints(values: impl Iterator<Item = i32>) -> ArrayRef {
    Arc::new(Int32Array::from_iter_values(values))
}

/// Decimals from their value in hundredths.
fn decimals(hundredths: impl Iterator<Item = i64>) -> ArrayRef {
    Arc::new(
        Decimal128Array::from_iter_values(hundredths.map(i128::from))
            .with_precision_and_scale(DECIMAL_PRECISION, DECIMAL_SCALE)
            .expect("TPC-H decimals fit Decimal128(15, 2)"),
    )
}

fn money(values: impl Iterator<Item = TPCHDecimal>) -> ArrayRef {
    decimals(values.map(TPCHDecimal::into_inner))
}

fn dates(values: impl Iterator<Item = TPCHDate>) -> ArrayRef {
    Arc::new(Date32Array::from_iter_values(
        values.map(|date| date.to_unix_epoch()),
    ))
}

fn text<'a>(values: impl Iterator<Item = &'a str>) -> ArrayRef {
    Arc::new(StringArray::from_iter_values(values))
}

/// Text formatted by the generator's types (names, phone numbers, ...),
/// written straight into the array.
fn display(values: impl Iterator<Item = impl Display>) -> ArrayRef {
    let mut builder = StringBuilder::new();
    for value in values {
        write!(builder, "{value}").expect("writing to a string builder cannot fail");
        builder.append_value("");
    }
    Arc::new(builder.finish())
}

fn region(rows: &[Region<'_>]) -> Vec<ArrayRef> {
    vec![
        ids(rows.iter().map(|r| r.r_regionkey)),
        text(rows.iter().map(|r| r.r_name)),
        text(rows.iter().map(|r| r.r_comment)),
    ]
}

fn nation(rows: &[Nation<'_>]) -> Vec<ArrayRef> {
    vec![
        ids(rows.iter().map(|r| r.n_nationkey)),
        text(rows.iter().map(|r| r.n_name)),
        ids(rows.iter().map(|r| r.n_regionkey)),
        text(rows.iter().map(|r| r.n_comment)),
    ]
}

fn supplier(rows: &[Supplier]) -> Vec<ArrayRef> {
    vec![
        ids(rows.iter().map(|r| r.s_suppkey)),
        display(rows.iter().map(|r| &r.s_name)),
        display(rows.iter().map(|r| &r.s_address)),
        ids(rows.iter().map(|r| r.s_nationkey)),
        display(rows.iter().map(|r| &r.s_phone)),
        money(rows.iter().map(|r| r.s_acctbal)),
        text(rows.iter().map(|r| r.s_comment.as_str())),
    ]
}

fn customer(rows: &[Customer<'_>]) -> Vec<ArrayRef> {
    vec![
        ids(rows.iter().map(|r| r.c_custkey)),
        display(rows.iter().map(|r| &r.c_name)),
        display(rows.iter().map(|r| &r.c_address)),
        ids(rows.iter().map(|r| r.c_nationkey)),
        display(rows.iter().map(|r| &r.c_phone)),
        money(rows.iter().map(|r| r.c_acctbal)),
        text(rows.iter().map(|r| r.c_mktsegment)),
        text(rows.iter().map(|r| r.c_comment)),
    ]
}

fn part(rows: &[Part<'_>]) -> Vec<ArrayRef> {
    vec![
        ids(rows.iter().map(|r| r.p_partkey)),
        display(rows.iter().map(|r| &r.p_name)),
        display(rows.iter().map(|r| &r.p_mfgr)),
        display(rows.iter().map(|r| &r.p_brand)),
        text(rows.iter().map(|r| r.p_type)),
        ints(rows.iter().map(|r| r.p_size)),
        text(rows.iter().map(|r| r.p_container)),
        money(rows.iter().map(|r| r.p_retailprice)),
        text(rows.iter().map(|r| r.p_comment)),
    ]
}

fn partsupp(rows: &[PartSupp<'_>]) -> Vec<ArrayRef> {
    vec![
        ids(rows.iter().map(|r| r.ps_partkey)),
        ids(rows.iter().map(|r| r.ps_suppkey)),
        ints(rows.iter().map(|r| r.ps_availqty)),
        money(rows.iter().map(|r| r.ps_supplycost)),
        text(rows.iter().map(|r| r.ps_comment)),
    ]
}

fn orders(rows: &[Order<'_>]) -> Vec<ArrayRef> {
    vec![
        ids(rows.iter().map(|r| r.o_orderkey)),
        ids(rows.iter().map(|r| r.o_custkey)),
        display(rows.iter().map(|r| &r.o_orderstatus)),
        money(rows.iter().map(|r| r.o_totalprice)),
        dates(rows.iter().map(|r| r.o_orderdate)),
        text(rows.iter().map(|r| r.o_orderpriority)),
        display(rows.iter().map(|r| &r.o_clerk)),
        ints(rows.iter().map(|r| r.o_shippriority)),
        text(rows.iter().map(|r| r.o_comment)),
    ]
}

fn lineitem(rows: &[LineItem<'_>]) -> Vec<ArrayRef> {
    vec![
        ids(rows.iter().map(|r| r.l_orderkey)),
        ids(rows.iter().map(|r| r.l_partkey)),
        ids(rows.iter().map(|r| r.l_suppkey)),
        ints(rows.iter().map(|r| r.l_linenumber)),
        // The generator counts whole units; the specification's type is a
        // decimal.
        decimals(rows.iter().map(|r| r.l_quantity * 100)),
        money(rows.iter().map(|r| r.l_extendedprice)),
        money(rows.iter().map(|r| r.l_discount)),
        money(rows.iter().map(|r| r.l_tax)),
        text(rows.iter().map(|r| r.l_returnflag)),
        text(rows.iter().map(|r| r.l_linestatus)),
        dates(rows.iter().map(|r| r.l_shipdate)),
        dates(rows.iter().map(|r| r.l_commitdate)),
        dates(rows.iter().map(|r| r.l_receiptdate)),
        text(rows.iter().map(|r| r.l_shipinstruct)),
        text(rows.iter().map(|r| r.l_shipmode)),
        text(rows.iter().map(|r| r.l_comment)),
    ]
}

#[cfg(test)]
mod tests {
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Date32Type, Decimal128Type, Int32Type, Int64Type};
    use arrow_array::Array;
    use arrow_select::concat::concat_batches;

    use super::*;

    fn days(year: i32, month: u32, day: u32) -> i32 {
        let date = chrono::NaiveDate::from_ymd_opt(year, month, day).unwrap();
        (date - chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap()).num_days() as i32
    }

    fn all(table: Table, scale_factor: f64, parts: i32, batch_rows: usize) -> RecordBatch {
        let batches: Vec<RecordBatch> = (1..=parts)
            .flat_map(|part| batches(table, scale_factor, part, parts, batch_rows))
            .collect();
        concat_batches(&table.schema(), &batches).unwrap()
    }

    #[test]
    fn lineitem_starts_like_dbgen() {
        // dbgen's lineitem.tbl at scale factor 1 starts with
        // 1|155190|7706|1|17|21168.23|0.04|0.02|N|O|1996-03-13|1996-02-12|1996-03-22|
        //   DELIVER IN PERSON|TRUCK|egular courts above the|
        let batch = batches(Table::LineItem, 1.0, 1, 1, 3).next().unwrap();
        assert_eq!(batch.num_rows(), 3);
        assert_eq!(batch.schema(), Table::LineItem.schema());
        let column = |name: &str| batch.column_by_name(name).unwrap().clone();
        let id = |name: &str| column(name).as_primitive::<Int64Type>().value(0);
        let decimal = |name: &str| column(name).as_primitive::<Decimal128Type>().value(0);
        let date = |name: &str| column(name).as_primitive::<Date32Type>().value(0);
        let text = |name: &str| column(name).as_string::<i32>().value(0).to_string();
        assert_eq!(
            (id("l_orderkey"), id("l_partkey"), id("l_suppkey")),
            (1, 155_190, 7_706)
        );
        assert_eq!(
            column("l_linenumber").as_primitive::<Int32Type>().value(0),
            1
        );
        assert_eq!(
            [
                decimal("l_quantity"),
                decimal("l_extendedprice"),
                decimal("l_discount"),
                decimal("l_tax")
            ],
            [1_700, 2_116_823, 4, 2]
        );
        assert_eq!(
            column("l_extendedprice").data_type(),
            &arrow_schema::DataType::Decimal128(15, 2)
        );
        assert_eq!(
            (text("l_returnflag"), text("l_linestatus")),
            ("N".into(), "O".into())
        );
        assert_eq!(
            [
                date("l_shipdate"),
                date("l_commitdate"),
                date("l_receiptdate")
            ],
            [days(1996, 3, 13), days(1996, 2, 12), days(1996, 3, 22)]
        );
        assert_eq!(text("l_shipinstruct"), "DELIVER IN PERSON");
        assert_eq!(text("l_shipmode"), "TRUCK");
        assert_eq!(text("l_comment"), "egular courts above the");
    }

    #[test]
    fn formatted_columns_match_dbgen() {
        // supplier.tbl: 1|Supplier#000000001| N kD4on9OM Ipw3,gf0JBoQDd7tgrzrddZ|17|27-918-335-1736|5755.94|...
        let batch = batches(Table::Supplier, 1.0, 1, 1, 1).next().unwrap();
        let text = |name: &str| {
            batch
                .column_by_name(name)
                .unwrap()
                .as_string::<i32>()
                .value(0)
                .to_string()
        };
        assert_eq!(text("s_name"), "Supplier#000000001");
        assert_eq!(text("s_address"), " N kD4on9OM Ipw3,gf0JBoQDd7tgrzrddZ");
        assert_eq!(text("s_phone"), "27-918-335-1736");
        let orders = batches(Table::Orders, 1.0, 1, 1, 1).next().unwrap();
        let orders_text = |name: &str| {
            orders
                .column_by_name(name)
                .unwrap()
                .as_string::<i32>()
                .value(0)
                .to_string()
        };
        // orders.tbl: 1|36901|O|173665.47|1996-01-02|5-LOW|Clerk#000000951|0|...
        assert_eq!(orders_text("o_orderstatus"), "O");
        assert_eq!(orders_text("o_clerk"), "Clerk#000000951");
        assert_eq!(
            orders
                .column_by_name("o_totalprice")
                .unwrap()
                .as_primitive::<Decimal128Type>()
                .value(0),
            17_366_547
        );
    }

    #[test]
    fn parts_concatenate_to_the_whole_table() {
        for table in Table::ALL {
            let whole = all(table, 0.01, 1, 1_000);
            let split = all(table, 0.01, 3, 777);
            assert_eq!(whole.num_rows(), split.num_rows(), "{table}");
            assert_eq!(whole, split, "{table}");
        }
        assert_eq!(all(Table::LineItem, 0.01, 1, 4_096).num_rows(), 60_175);
        assert_eq!(all(Table::Region, 1.0, 2, 10).num_rows(), 5);
    }

    #[test]
    fn batches_have_the_requested_size() {
        let sizes: Vec<usize> = batches(Table::Customer, 0.01, 2, 2, 400)
            .map(|batch| batch.num_rows())
            .collect();
        assert_eq!(sizes, [400, 350]);
        assert!(batches(Table::Nation, 1.0, 2, 2, 10).next().is_none());
    }
}
