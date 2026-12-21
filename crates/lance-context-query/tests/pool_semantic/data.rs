//! Generated tables: rows drawn from a seed, written as Lance datasets with a
//! profile's layout (rows per file, appends, a scalar index built before
//! them, the file version and deletions), and kept for the oracle.
//!
//! `facts` (`id`, `k`, `g`, `x`, `y`, `s`, `note`) and `dims` (`id`, `k`,
//! `g`, `w`, `s`, `label`) share join keys `k`, but each has keys the other
//! lacks; `tags` (`g`, `name`) repeats `g`. Every nullable column holds NULLs,
//! `dims` repeats keys, and a profile can put most `facts` rows on one hot
//! key, use wide strings, or few or nearly unique keys.

use std::sync::Arc;

use arrow_array::{
    ArrayRef, Float64Array, Int32Array, Int64Array, LargeStringArray, RecordBatch,
    RecordBatchIterator, StringArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use lance::dataset::{Dataset, WriteMode, WriteParams};
use lance::index::DatasetIndexExt;
use lance_index::scalar::ScalarIndexParams;
use lance_index::IndexType;

use super::values::{Row, Val};

/// SplitMix64: enough randomness for test data, the same everywhere, and no
/// dependency.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A number in `0..n`.
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0);
        (self.next_u64() % n as u64) as usize
    }

    /// A number in `low..=high`.
    pub fn between(&mut self, low: i64, high: i64) -> i64 {
        low + (self.next_u64() % (high - low + 1) as u64) as i64
    }

    /// True with probability `p`.
    pub fn chance(&mut self, p: f64) -> bool {
        ((self.next_u64() >> 11) as f64) < p * (1u64 << 53) as f64
    }

    pub fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Int32,
    Int64,
    Float64,
    Utf8,
    LargeUtf8,
}

impl Kind {
    fn data_type(self) -> DataType {
        match self {
            Kind::Int32 => DataType::Int32,
            Kind::Int64 => DataType::Int64,
            Kind::Float64 => DataType::Float64,
            Kind::Utf8 => DataType::Utf8,
            Kind::LargeUtf8 => DataType::LargeUtf8,
        }
    }

    pub fn is_string(self) -> bool {
        matches!(self, Kind::Utf8 | Kind::LargeUtf8)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Column {
    pub name: &'static str,
    pub kind: Kind,
    pub nullable: bool,
}

const fn column(name: &'static str, kind: Kind, nullable: bool) -> Column {
    Column {
        name,
        kind,
        nullable,
    }
}

/// A table's columns and live rows (those its deletions kept), in the order
/// they were written.
pub struct Table {
    pub name: &'static str,
    pub columns: Vec<Column>,
    pub rows: Vec<Row>,
    pub uri: String,
    pub fragments: usize,
}

impl Table {
    pub fn index(&self, name: &str) -> usize {
        self.columns
            .iter()
            .position(|column| column.name == name)
            .unwrap_or_else(|| panic!("{} has no column {name}", self.name))
    }
}

pub struct Tables {
    pub facts: Table,
    pub dims: Table,
    pub tags: Table,
}

impl Tables {
    pub fn get(&self, name: &str) -> &Table {
        match name {
            "facts" => &self.facts,
            "dims" => &self.dims,
            "tags" => &self.tags,
            other => panic!("no table {other}"),
        }
    }

    /// Each table's name and URI, for the pool's catalog.
    pub fn uris(&self) -> Vec<(String, String)> {
        [&self.facts, &self.dims, &self.tags]
            .iter()
            .map(|table| (table.name.to_string(), table.uri.clone()))
            .collect()
    }
}

/// Rows deleted after the writes: ids `id % modulus = remainder`, and ids
/// below `below`.
#[derive(Debug, Clone, Copy)]
pub struct Delete {
    pub modulus: i64,
    pub remainder: i64,
    pub below: i64,
}

impl Delete {
    fn sql(&self) -> String {
        let modulo = format!("id % {} = {}", self.modulus, self.remainder);
        if self.below > 0 {
            format!("{modulo} OR id < {}", self.below)
        } else {
            modulo
        }
    }

    fn deletes(&self, id: i64) -> bool {
        id % self.modulus == self.remainder || id < self.below
    }
}

/// How a table is written: `rows` rows with at most `rows_per_file` rows
/// per file, then each of `appends` as another write; a BTree index on `k`
/// built before the appends, so it covers only the first files; and the
/// deletion, after every write.
#[derive(Debug, Clone)]
pub struct Layout {
    pub rows: usize,
    pub rows_per_file: usize,
    pub appends: &'static [usize],
    pub index_k: bool,
    pub delete: Option<Delete>,
}

impl Layout {
    fn total(&self) -> usize {
        self.rows + self.appends.iter().sum::<usize>()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Width {
    /// Strings of a few bytes, among them `''` and multi-byte characters.
    Short,
    /// Strings of 100 to 2,000 bytes.
    Wide,
}

#[derive(Debug, Clone)]
pub struct Profile {
    pub name: &'static str,
    pub seed: u64,
    pub facts: Layout,
    pub dims: Layout,
    pub tags: Layout,
    /// `facts` draws `k` from `0..keys`, `dims` from a range shifted up by a
    /// quarter of it.
    pub keys: i64,
    /// The share of `facts` rows on the hot key `keys / 2`, which `dims`
    /// holds.
    pub hot: f64,
    /// The share of NULLs in each nullable column.
    pub nulls: f64,
    /// About how many `dims` rows share a key.
    pub duplicates: i64,
    pub width: Width,
    /// The type of `dims.k` (`facts.k` is an INT).
    pub dim_key: Kind,
    /// The Lance file version, when not the default.
    pub file_version: Option<&'static str>,
}

const fn layout(rows: usize, rows_per_file: usize) -> Layout {
    Layout {
        rows,
        rows_per_file,
        appends: &[],
        index_k: false,
        delete: None,
    }
}

/// Uneven fragments (173 rows per file, then appends of 37 and 5 rows), a
/// scalar index on the first files, and deletions in every fragment.
pub fn uneven() -> Profile {
    Profile {
        name: "uneven",
        seed: 0x5eed_0001,
        facts: Layout {
            appends: &[37, 5],
            index_k: true,
            delete: Some(Delete {
                modulus: 11,
                remainder: 4,
                below: 0,
            }),
            ..layout(1_100, 173)
        },
        dims: layout(120, 50),
        tags: layout(8, 8),
        keys: 40,
        hot: 0.0,
        nulls: 0.1,
        duplicates: 3,
        width: Width::Short,
        dim_key: Kind::Int32,
        file_version: None,
    }
}

/// Seven in ten `facts` rows on one key, strings of up to 2,000 bytes, a
/// one-fragment `dims`, and Lance file version 2.0.
pub fn hot_wide() -> Profile {
    Profile {
        name: "hot_wide",
        seed: 0x5eed_0002,
        facts: Layout {
            delete: Some(Delete {
                modulus: 13,
                remainder: 0,
                below: 0,
            }),
            ..layout(1_200, 400)
        },
        dims: layout(60, 60),
        tags: layout(6, 6),
        keys: 30,
        hot: 0.7,
        nulls: 0.05,
        duplicates: 4,
        width: Width::Wide,
        dim_key: Kind::Int32,
        file_version: Some("2.0"),
    }
}

/// Nearly unique keys in many small fragments, almost half of each column
/// NULL, a BIGINT `dims.k`, and Lance file version 2.1.
pub fn null_heavy() -> Profile {
    Profile {
        name: "null_heavy",
        seed: 0x5eed_0003,
        facts: Layout {
            appends: &[100],
            index_k: true,
            delete: Some(Delete {
                modulus: 5,
                remainder: 1,
                below: 0,
            }),
            ..layout(2_000, 64)
        },
        dims: layout(500, 128),
        tags: layout(12, 12),
        keys: 5_000,
        hot: 0.0,
        nulls: 0.45,
        duplicates: 1,
        width: Width::Short,
        dim_key: Kind::Int64,
        file_version: Some("2.1"),
    }
}

/// Three keys, each on ten `dims` rows, in fragments of 20 rows, the first
/// of them deleted whole.
pub fn few_keys() -> Profile {
    Profile {
        name: "few_keys",
        seed: 0x5eed_0004,
        facts: Layout {
            appends: &[7],
            delete: Some(Delete {
                modulus: 9,
                remainder: 0,
                below: 20,
            }),
            ..layout(300, 20)
        },
        dims: layout(30, 7),
        tags: layout(5, 5),
        keys: 3,
        hot: 0.0,
        nulls: 0.2,
        duplicates: 10,
        width: Width::Short,
        dim_key: Kind::Int32,
        file_version: None,
    }
}

fn facts_columns() -> Vec<Column> {
    vec![
        column("id", Kind::Int64, false),
        column("k", Kind::Int32, true),
        column("g", Kind::Int32, true),
        column("x", Kind::Int64, true),
        column("y", Kind::Float64, true),
        column("s", Kind::Utf8, true),
        column("note", Kind::LargeUtf8, true),
    ]
}

fn dims_columns(key: Kind) -> Vec<Column> {
    vec![
        column("id", Kind::Int64, false),
        column("k", key, true),
        column("g", Kind::Int32, true),
        column("w", Kind::Float64, true),
        column("s", Kind::Utf8, true),
        column("label", Kind::Utf8, false),
    ]
}

fn tags_columns() -> Vec<Column> {
    vec![
        column("g", Kind::Int32, true),
        column("name", Kind::Utf8, false),
    ]
}

const LABELS: [&str; 7] = ["a", "b", "c", "dd", "e", "ff", "g"];

/// A value of `s`: one of 26, the same in `facts` and `dims`, so they join.
fn string(rng: &mut Rng, width: Width) -> Val {
    let choice = rng.below(26);
    Val::Str(match (width, choice) {
        (Width::Short, 23) => String::new(),
        (Width::Short, 24) => format!("é{}", rng.below(3)),
        (Width::Short, 25) => "Z".to_string(),
        (Width::Short, _) => format!("s{choice}"),
        (Width::Wide, _) => format!("w{choice:02}-{}", "x".repeat(100 + 61 * choice)),
    })
}

/// A value of `note`: one of 7.
fn note(rng: &mut Rng, width: Width) -> Val {
    let choice = rng.below(7);
    Val::Str(match width {
        Width::Short => format!("n{choice}"),
        Width::Wide => format!("n{choice}-{}", "y".repeat(200 + 300 * choice)),
    })
}

fn nullable(rng: &mut Rng, nulls: f64, value: impl FnOnce(&mut Rng) -> Val) -> Val {
    if rng.chance(nulls) {
        Val::Null
    } else {
        value(rng)
    }
}

fn facts_rows(profile: &Profile, rng: &mut Rng) -> Vec<Row> {
    let hot = profile.keys / 2;
    (0..profile.facts.total() as i64)
        .map(|id| {
            let nulls = profile.nulls;
            vec![
                Val::Int(id),
                nullable(rng, nulls, |rng| {
                    Val::Int(if rng.chance(profile.hot) {
                        hot
                    } else {
                        rng.between(0, profile.keys - 1)
                    })
                }),
                nullable(rng, nulls, |rng| Val::Int(rng.between(0, 5))),
                nullable(rng, nulls, |rng| Val::Int(rng.between(-50, 50))),
                nullable(rng, nulls, |rng| {
                    Val::float(rng.between(-400, 400) as f64 * 0.25)
                }),
                nullable(rng, nulls, |rng| string(rng, profile.width)),
                nullable(rng, nulls, |rng| note(rng, profile.width)),
            ]
        })
        .collect()
}

fn dims_rows(profile: &Profile, rng: &mut Rng) -> Vec<Row> {
    let rows = profile.dims.total() as i64;
    let low = (profile.keys / 4).max(1);
    let span = profile.keys;
    // Spread the keys over the range, `duplicates` rows each.
    let stride = (span * profile.duplicates / rows).max(1);
    let mut table: Vec<Row> = (0..rows)
        .map(|id| {
            let nulls = profile.nulls;
            let key = low + ((id / profile.duplicates) * stride) % span;
            vec![
                Val::Int(id),
                nullable(rng, nulls, |_| Val::Int(key)),
                nullable(rng, nulls, |rng| Val::Int(rng.between(0, 5))),
                nullable(rng, nulls, |rng| {
                    Val::float(rng.between(0, 20) as f64 * 0.25)
                }),
                nullable(rng, nulls, |rng| string(rng, profile.width)),
                Val::str(LABELS[rng.below(LABELS.len())]),
            ]
        })
        .collect();
    // The hot key on two rows, and a NULL key.
    table[0][1] = Val::Int(profile.keys / 2);
    table[1][1] = Val::Int(profile.keys / 2);
    table[rows as usize - 1][1] = Val::Null;
    table
}

fn tags_rows(profile: &Profile, rng: &mut Rng) -> Vec<Row> {
    (0..profile.tags.total())
        .map(|row| {
            vec![
                if row == 0 {
                    Val::Null
                } else {
                    nullable(rng, profile.nulls, |rng| Val::Int(rng.between(0, 5)))
                },
                Val::Str(format!("t{row}")),
            ]
        })
        .collect()
}

/// Generate `profile`'s tables and write them under `dir`.
pub async fn write(profile: &Profile, dir: &std::path::Path) -> Tables {
    let mut rng = Rng::new(profile.seed);
    let facts = covering(&mut rng, &facts_columns(), &profile.facts, |rng| {
        facts_rows(profile, rng)
    });
    let dims = covering(
        &mut rng,
        &dims_columns(profile.dim_key),
        &profile.dims,
        |rng| dims_rows(profile, rng),
    );
    let tags = covering(&mut rng, &tags_columns(), &profile.tags, |rng| {
        tags_rows(profile, rng)
    });
    let version = profile.file_version;
    Tables {
        facts: store(
            dir,
            "facts",
            facts_columns(),
            facts,
            &profile.facts,
            version,
        )
        .await,
        dims: store(
            dir,
            "dims",
            dims_columns(profile.dim_key),
            dims,
            &profile.dims,
            version,
        )
        .await,
        tags: store(dir, "tags", tags_columns(), tags, &profile.tags, version).await,
    }
}

/// The rows `draw` makes, drawn again until, among the rows `layout` keeps,
/// every column holds a value and every nullable one a NULL: NULL rates are
/// chances, which a small table can miss.
fn covering(
    rng: &mut Rng,
    columns: &[Column],
    layout: &Layout,
    draw: impl Fn(&mut Rng) -> Vec<Row>,
) -> Vec<Row> {
    for _ in 0..100 {
        let rows = draw(rng);
        let live: Vec<&Row> = rows
            .iter()
            .filter(|row| {
                layout
                    .delete
                    .as_ref()
                    .is_none_or(|delete| !delete.deletes(row[0].as_int().unwrap()))
            })
            .collect();
        let covered = columns.iter().enumerate().all(|(index, column)| {
            let nulls = live.iter().filter(|row| row[index].is_null()).count();
            nulls < live.len() && (!column.nullable || nulls > 0)
        });
        if covered {
            return rows;
        }
    }
    panic!("no rows with a value and a NULL in every nullable column in 100 draws")
}

fn batch(schema: &SchemaRef, columns: &[Column], rows: &[Row]) -> RecordBatch {
    let arrays: Vec<ArrayRef> = columns
        .iter()
        .enumerate()
        .map(|(index, column)| {
            let cells = rows.iter().map(|row| &row[index]);
            let array: ArrayRef = match column.kind {
                Kind::Int32 => Arc::new(Int32Array::from(
                    cells
                        .map(|cell| cell.as_int().map(|value| i32::try_from(value).unwrap()))
                        .collect::<Vec<_>>(),
                )),
                Kind::Int64 => {
                    Arc::new(Int64Array::from(cells.map(Val::as_int).collect::<Vec<_>>()))
                }
                Kind::Float64 => Arc::new(Float64Array::from(
                    cells.map(Val::as_float).collect::<Vec<_>>(),
                )),
                Kind::Utf8 => Arc::new(StringArray::from(
                    cells.map(Val::as_str).collect::<Vec<_>>(),
                )),
                Kind::LargeUtf8 => Arc::new(LargeStringArray::from(
                    cells.map(Val::as_str).collect::<Vec<_>>(),
                )),
            };
            array
        })
        .collect();
    RecordBatch::try_new(Arc::clone(schema), arrays).unwrap()
}

async fn write_rows(
    uri: &str,
    schema: &SchemaRef,
    columns: &[Column],
    rows: &[Row],
    params: WriteParams,
) -> Dataset {
    let reader =
        RecordBatchIterator::new(vec![Ok(batch(schema, columns, rows))], Arc::clone(schema));
    Dataset::write(reader, uri, Some(params)).await.unwrap()
}

/// Write `rows` as `layout` says and return the table with its live rows.
async fn store(
    dir: &std::path::Path,
    name: &'static str,
    columns: Vec<Column>,
    rows: Vec<Row>,
    layout: &Layout,
    version: Option<&str>,
) -> Table {
    let uri = dir
        .join(format!("{name}.lance"))
        .to_str()
        .unwrap()
        .to_string();
    let schema: SchemaRef = Arc::new(Schema::new(
        columns
            .iter()
            .map(|column| Field::new(column.name, column.kind.data_type(), column.nullable))
            .collect::<Vec<_>>(),
    ));
    let params = |mode| WriteParams {
        mode,
        max_rows_per_file: layout.rows_per_file,
        max_rows_per_group: 32,
        data_storage_version: version.map(|version| version.parse().unwrap()),
        ..Default::default()
    };
    let mut dataset = write_rows(
        &uri,
        &schema,
        &columns,
        &rows[..layout.rows],
        params(WriteMode::Create),
    )
    .await;
    if layout.index_k {
        dataset
            .create_index_builder(&["k"], IndexType::BTree, &ScalarIndexParams::default())
            .name("k_idx".to_string())
            .await
            .unwrap();
    }
    let mut written = layout.rows;
    for append in layout.appends {
        let chunk = &rows[written..written + append];
        dataset = write_rows(&uri, &schema, &columns, chunk, params(WriteMode::Append)).await;
        written += append;
    }
    let mut rows = rows;
    if let Some(delete) = layout.delete {
        dataset.delete(&delete.sql()).await.unwrap();
        rows.retain(|row| !delete.deletes(row[0].as_int().unwrap()));
    }
    assert_eq!(
        dataset.count_rows(None).await.unwrap(),
        rows.len(),
        "{name}'s live rows"
    );
    // Every nullable column holds NULLs and values among the live rows.
    for (index, column) in columns.iter().enumerate() {
        let nulls = rows.iter().filter(|row| row[index].is_null()).count();
        assert!(
            nulls < rows.len(),
            "{name}.{} holds only NULLs",
            column.name
        );
        assert!(
            !column.nullable || nulls > 0,
            "{name}.{} holds no NULL",
            column.name
        );
    }
    Table {
        name,
        columns,
        rows,
        uri,
        fragments: dataset.get_fragments().len(),
    }
}
