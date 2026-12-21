//! TPC-DS-shaped tables for the representative queries: a subset of TPC-DS's
//! schema (its tables, and the columns the queries read, with TPC-DS's names
//! and meanings; money as DECIMAL(7,2)), drawn from a fixed seed rather than
//! by dsdgen, small enough for every mode to run every query in a test.
//!
//! As in dsdgen's data, a fact row's foreign keys and measures are each NULL
//! in about one row in 25, a ticket or an order has several lines (each of
//! another item), a few items and customers have most of the sales,
//! dimensions have NULL attributes and repeat business keys (TPC-DS keeps
//! revisions of an item or a store under one `i_item_id` or `s_store_id`),
//! customers share names, and item descriptions run up to 200 bytes, some
//! empty. Every value is drawn with integer arithmetic, so the tables are the
//! same on every platform, which [`digest`] checks against the answers.
//!
//! Two layouts hold the same live rows. `Fragmented` writes the fact tables
//! in many uneven files and 128-row groups, builds a BTree index on
//! `ss_item_sk` before two appends (so it covers only the first files), and
//! deletes whole tickets and orders after the writes; `Compact` writes every
//! table as one file of Lance file version 2.1, without the deleted rows.

use std::sync::Arc;

use arrow_array::{
    ArrayRef, Decimal128Array, Int32Array, Int64Array, RecordBatch, RecordBatchIterator,
    StringArray,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use lance::dataset::{Dataset, WriteMode, WriteParams};
use lance::index::DatasetIndexExt;
use lance_index::scalar::ScalarIndexParams;
use lance_index::IndexType;

use crate::semantic::data::Rng;

const SEED: u64 = 0x7dc5_0001;
const ITEMS: usize = 1_000;
const STORES: usize = 12;
const CUSTOMERS: usize = 3_000;
const ADDRESSES: usize = 1_500;
const DEMOGRAPHICS: usize = 280;
const HOUSEHOLDS: usize = 360;
const PROMOTIONS: usize = 30;
const REASONS: usize = 35;
const TICKETS: usize = 4_000;
const ORDERS: usize = 1_800;
/// Days since 1970-01-01 of 1998-01-01, the first day of `date_dim`.
const FIRST_DAY: i64 = 10_227;
/// 1998 to 2002.
const DAYS: i64 = 1_826;
/// TPC-DS's `d_date_sk` of 1998-01-01.
const FIRST_DATE_SK: i64 = 2_450_815;

/// One value: an integer, a DECIMAL(7,2) as hundredths, or a string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cell {
    Null,
    Int(i64),
    Cents(i64),
    Str(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Int32,
    Int64,
    Money,
    Utf8,
}

impl Kind {
    fn data_type(self) -> DataType {
        match self {
            Kind::Int32 => DataType::Int32,
            Kind::Int64 => DataType::Int64,
            Kind::Money => DataType::Decimal128(7, 2),
            Kind::Utf8 => DataType::Utf8,
        }
    }

    /// The column's type in SQLite, which has no DECIMAL.
    fn sqlite(self) -> &'static str {
        match self {
            Kind::Int32 | Kind::Int64 => "INTEGER",
            Kind::Money => "REAL",
            Kind::Utf8 => "TEXT",
        }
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

/// Rows whose `column % modulus = remainder` are deleted after the writes.
#[derive(Debug, Clone, Copy)]
pub struct Delete {
    pub column: &'static str,
    pub modulus: i64,
    pub remainder: i64,
}

pub struct Table {
    pub name: &'static str,
    pub columns: Vec<Column>,
    /// Every row written, in order, the deleted ones among them.
    pub rows: Vec<Vec<Cell>>,
    pub delete: Option<Delete>,
}

impl Table {
    fn index(&self, name: &str) -> usize {
        self.columns
            .iter()
            .position(|column| column.name == name)
            .unwrap_or_else(|| panic!("{} has no column {name}", self.name))
    }

    /// Whether the deletion removes `row`.
    fn deleted(&self, row: &[Cell]) -> bool {
        self.delete.is_some_and(|delete| {
            matches!(row[self.index(delete.column)], Cell::Int(value)
                if value % delete.modulus == delete.remainder)
        })
    }

    /// The rows the deletion keeps.
    pub fn live(&self) -> impl Iterator<Item = &Vec<Cell>> {
        self.rows.iter().filter(|row| !self.deleted(row))
    }

    fn is_fact(&self) -> bool {
        self.delete.is_some()
    }
}

fn int(value: impl TryInto<i64>) -> Cell {
    Cell::Int(
        value
            .try_into()
            .unwrap_or_else(|_| panic!("an integer within i64")),
    )
}

fn text(value: impl Into<String>) -> Cell {
    Cell::Str(value.into())
}

/// The value `draw` makes, or NULL one time in `one_in` (the value is drawn
/// either way, so a NULL does not shift what follows).
fn maybe(rng: &mut Rng, one_in: usize, draw: impl FnOnce(&mut Rng) -> Cell) -> Cell {
    let cell = draw(rng);
    if rng.below(one_in) == 0 {
        Cell::Null
    } else {
        cell
    }
}

/// A number in `0..n`, small ones far likelier: a few keys take most rows.
fn skewed(rng: &mut Rng, n: usize) -> usize {
    let bound = 1 + rng.below(n);
    rng.below(bound)
}

/// A business key as TPC-DS writes them: 16 letters, `n` in the second
/// eight as base-16 digits `A` to `P`.
fn business_id(n: usize) -> String {
    let mut id = [b'A'; 16];
    for (digit, slot) in id[8..].iter_mut().enumerate() {
        *slot = b'A' + ((n >> (4 * digit)) & 15) as u8;
    }
    String::from_utf8(id.to_vec()).unwrap()
}

const SYLLABLES: [&str; 10] = [
    "ought", "able", "pri", "ese", "anti", "cally", "ation", "eing", "bar", "n st",
];

/// A name made of the syllables of `n`'s decimal digits, as dsdgen names
/// manufacturers and stores.
fn syllables(n: usize) -> String {
    n.to_string()
        .bytes()
        .map(|digit| SYLLABLES[usize::from(digit - b'0')])
        .collect()
}

const WORDS: [&str; 24] = [
    "able", "about", "across", "after", "again", "always", "among", "around", "become", "before",
    "better", "certain", "early", "enough", "general", "great", "however", "large", "later",
    "little", "local", "national", "public", "special",
];

/// An item description of up to 200 bytes; one in 30 is empty.
fn description(rng: &mut Rng) -> String {
    let target = if rng.below(30) == 0 {
        0
    } else {
        rng.below(201)
    };
    let mut words: Vec<&str> = Vec::new();
    let mut length = 0;
    while length < target {
        let word = WORDS[rng.below(WORDS.len())];
        if length + word.len() + 1 > 200 {
            break;
        }
        length += word.len() + usize::from(!words.is_empty());
        words.push(word);
    }
    words.join(" ")
}

/// The civil date of a day counted from 1970-01-01 (H. Hinnant's
/// `civil_from_days`).
fn civil(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

/// The day counted from 1970-01-01 of a civil date (`days_from_civil`).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let year_of_era = year - era * 400;
    let shifted_month = if month > 2 { month - 3 } else { month + 9 };
    let day_of_year = (153 * shifted_month + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// A sale's day, as an offset into `date_dim`: three in ten in November or
/// December, as TPC-DS's sales peak there.
fn sale_day(rng: &mut Rng) -> i64 {
    if rng.below(10) < 3 {
        let year = 1998 + rng.below(5) as i64;
        days_from_civil(year, 11, 1) - FIRST_DAY + rng.below(61) as i64
    } else {
        rng.below(DAYS as usize) as i64
    }
}

fn date_dim() -> Table {
    const NAMES: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    let rows = (0..DAYS)
        .map(|offset| {
            let days = FIRST_DAY + offset;
            let (year, month, day) = civil(days);
            let weekday = (days + 4).rem_euclid(7);
            vec![
                int(FIRST_DATE_SK + offset),
                int(year),
                int(month),
                int(day),
                int((month - 1) / 3 + 1),
                int((year - 1900) * 12 + month - 1),
                // Weeks from 1900-01-01, a Monday, 25,567 days before 1970.
                int((days + 25_567) / 7 + 1),
                int(weekday),
                text(NAMES[weekday as usize]),
            ]
        })
        .collect();
    Table {
        name: "date_dim",
        columns: vec![
            column("d_date_sk", Kind::Int32, false),
            column("d_year", Kind::Int32, false),
            column("d_moy", Kind::Int32, false),
            column("d_dom", Kind::Int32, false),
            column("d_qoy", Kind::Int32, false),
            column("d_month_seq", Kind::Int32, false),
            column("d_week_seq", Kind::Int32, false),
            column("d_dow", Kind::Int32, false),
            column("d_day_name", Kind::Utf8, false),
        ],
        rows,
        delete: None,
    }
}

fn time_dim() -> Table {
    let rows = (0..24 * 60)
        .map(|minute| vec![int(minute * 60), int(minute / 60), int(minute % 60)])
        .collect();
    Table {
        name: "time_dim",
        columns: vec![
            column("t_time_sk", Kind::Int32, false),
            column("t_hour", Kind::Int32, false),
            column("t_minute", Kind::Int32, false),
        ],
        rows,
        delete: None,
    }
}

const CATEGORIES: [&str; 10] = [
    "Books",
    "Children",
    "Electronics",
    "Home",
    "Jewelry",
    "Men",
    "Music",
    "Shoes",
    "Sports",
    "Women",
];

/// Each category's classes; as in TPC-DS, some class names recur in several
/// categories.
const CLASSES: [[&str; 4]; 10] = [
    ["arts", "business", "computers", "fiction"],
    ["infants", "kids", "newborn", "school-uniforms"],
    ["audio", "cameras", "personal", "televisions"],
    ["bathroom", "bedding", "decor", "furniture"],
    ["bracelets", "earings", "gold", "rings"],
    ["accessories", "pants", "shirts", "sports-apparel"],
    ["classical", "country", "pop", "rock"],
    ["athletic", "kids", "mens", "womens"],
    ["baseball", "camping", "fishing", "golf"],
    ["accessories", "dresses", "maternity", "swimwear"],
];

const STEMS: [&str; 10] = [
    "amalg", "edu pack", "export", "import", "scholar", "univ", "maxi", "corp", "brand", "nameless",
];

fn item(rng: &mut Rng) -> Table {
    let mut rows: Vec<Vec<Cell>> = Vec::new();
    let mut previous: Option<(usize, usize, usize, usize)> = None;
    for sk in 1..=ITEMS {
        // Every third item is a revision of the one before: the same id,
        // category, class, brand and manufacturer, another price.
        let revision = sk % 3 == 0;
        let (category, class, brand, manufact) = match previous {
            Some(kept) if revision => kept,
            _ => (
                rng.below(CATEGORIES.len()),
                rng.below(4),
                1 + rng.below(9),
                1 + rng.below(100),
            ),
        };
        previous = Some((category, class, brand, manufact));
        let price = 9 + rng.below(9_991) as i64;
        let wholesale = price * (30 + rng.below(60) as i64) / 100;
        let brand_id = (category + 1) * 1_000_000 + (class + 1) * 1_000 + brand;
        let brand_name = format!(
            "{}{} #{brand}",
            STEMS[category],
            STEMS[(class * 3 + brand) % STEMS.len()]
        );
        let id = if revision { sk - 1 } else { sk };
        rows.push(vec![
            int(sk),
            text(business_id(id)),
            maybe(rng, 50, |rng| text(description(rng))),
            maybe(rng, 50, |_| Cell::Cents(price)),
            maybe(rng, 50, |_| Cell::Cents(wholesale)),
            maybe(rng, 50, |_| int(brand_id)),
            maybe(rng, 50, |_| text(brand_name)),
            int(class + 1),
            maybe(rng, 50, |_| text(CLASSES[category][class])),
            int(category + 1),
            maybe(rng, 50, |_| text(CATEGORIES[category])),
            maybe(rng, 50, |_| int(manufact)),
            maybe(rng, 50, |_| text(syllables(manufact))),
            maybe(rng, 50, |rng| int(1 + rng.below(100))),
        ]);
    }
    Table {
        name: "item",
        columns: vec![
            column("i_item_sk", Kind::Int32, false),
            column("i_item_id", Kind::Utf8, false),
            column("i_item_desc", Kind::Utf8, true),
            column("i_current_price", Kind::Money, true),
            column("i_wholesale_cost", Kind::Money, true),
            column("i_brand_id", Kind::Int32, true),
            column("i_brand", Kind::Utf8, true),
            column("i_class_id", Kind::Int32, false),
            column("i_class", Kind::Utf8, true),
            column("i_category_id", Kind::Int32, false),
            column("i_category", Kind::Utf8, true),
            column("i_manufact_id", Kind::Int32, true),
            column("i_manufact", Kind::Utf8, true),
            column("i_manager_id", Kind::Int32, true),
        ],
        rows,
        delete: None,
    }
}

const CITIES: [&str; 6] = [
    "Midway",
    "Fairview",
    "Oak Grove",
    "Five Points",
    "Pleasant Hill",
    "Centerville",
];
const COUNTIES: [&str; 6] = [
    "Williamson County",
    "Franklin Parish",
    "Bronx County",
    "Orange County",
    "Ziebach County",
    "Walker County",
];
const STATES: [&str; 15] = [
    "AL", "CA", "CO", "GA", "IL", "KY", "MN", "MS", "OH", "OR", "SD", "TN", "TX", "VA", "WA",
];
/// Stores and addresses draw from the same ZIP codes, so that some
/// customers live where they shop.
const ZIPS: [&str; 12] = [
    "35709", "31904", "38354", "37057", "30059", "39101", "24128", "29775", "57001", "45449",
    "77575", "97321",
];

fn store(rng: &mut Rng) -> Table {
    let rows = (1..=STORES)
        .map(|sk| {
            // Every second store is a revision of the one before.
            let id = if sk % 2 == 0 { sk - 1 } else { sk };
            vec![
                int(sk),
                text(business_id(id)),
                text(SYLLABLES[rng.below(9)]),
                int(200 + rng.below(101)),
                maybe(rng, 6, |rng| text(CITIES[rng.below(CITIES.len())])),
                text(COUNTIES[rng.below(COUNTIES.len())]),
                // Tennessee is likelier, as the queries ask for it.
                text(if rng.below(3) == 0 {
                    "TN"
                } else {
                    STATES[rng.below(STATES.len())]
                }),
                text(ZIPS[rng.below(ZIPS.len())]),
                Cell::Cents(-500 - 100 * rng.below(2) as i64),
                int(1 + rng.below(10)),
            ]
        })
        .collect();
    Table {
        name: "store",
        columns: vec![
            column("s_store_sk", Kind::Int32, false),
            column("s_store_id", Kind::Utf8, false),
            column("s_store_name", Kind::Utf8, false),
            column("s_number_employees", Kind::Int32, false),
            column("s_city", Kind::Utf8, true),
            column("s_county", Kind::Utf8, false),
            column("s_state", Kind::Utf8, false),
            column("s_zip", Kind::Utf8, false),
            column("s_gmt_offset", Kind::Money, false),
            column("s_market_id", Kind::Int32, false),
        ],
        rows,
        delete: None,
    }
}

fn customer_address(rng: &mut Rng) -> Table {
    let rows = (1..=ADDRESSES)
        .map(|sk| {
            vec![
                int(sk),
                maybe(rng, 25, |rng| text(CITIES[rng.below(CITIES.len())])),
                maybe(rng, 25, |rng| text(COUNTIES[rng.below(COUNTIES.len())])),
                maybe(rng, 25, |rng| text(STATES[rng.below(STATES.len())])),
                maybe(rng, 25, |rng| text(ZIPS[rng.below(ZIPS.len())])),
                maybe(rng, 50, |_| text("United States")),
                maybe(rng, 25, |rng| Cell::Cents(-500 - 100 * rng.below(4) as i64)),
            ]
        })
        .collect();
    Table {
        name: "customer_address",
        columns: vec![
            column("ca_address_sk", Kind::Int32, false),
            column("ca_city", Kind::Utf8, true),
            column("ca_county", Kind::Utf8, true),
            column("ca_state", Kind::Utf8, true),
            column("ca_zip", Kind::Utf8, true),
            column("ca_country", Kind::Utf8, true),
            column("ca_gmt_offset", Kind::Money, true),
        ],
        rows,
        delete: None,
    }
}

/// Every combination of gender, marital status, education and credit
/// rating, as TPC-DS's table is.
fn customer_demographics() -> Table {
    const EDUCATION: [&str; 7] = [
        "Primary",
        "Secondary",
        "College",
        "2 yr Degree",
        "4 yr Degree",
        "Advanced Degree",
        "Unknown",
    ];
    let mut rows = Vec::new();
    for gender in ["M", "F"] {
        for marital in ["M", "S", "D", "W", "U"] {
            for education in EDUCATION {
                for credit in ["Good", "High Risk", "Low Risk", "Unknown"] {
                    let sk = rows.len() + 1;
                    rows.push(vec![
                        int(sk),
                        text(gender),
                        text(marital),
                        text(education),
                        int(500 * (1 + sk % 20)),
                        text(credit),
                        int(sk % 7),
                    ]);
                }
            }
        }
    }
    assert_eq!(rows.len(), DEMOGRAPHICS);
    Table {
        name: "customer_demographics",
        columns: vec![
            column("cd_demo_sk", Kind::Int32, false),
            column("cd_gender", Kind::Utf8, false),
            column("cd_marital_status", Kind::Utf8, false),
            column("cd_education_status", Kind::Utf8, false),
            column("cd_purchase_estimate", Kind::Int32, false),
            column("cd_credit_rating", Kind::Utf8, false),
            column("cd_dep_count", Kind::Int32, false),
        ],
        rows,
        delete: None,
    }
}

fn household_demographics() -> Table {
    let mut rows = Vec::new();
    for potential in [
        ">10000",
        "5001-10000",
        "1001-5000",
        "501-1000",
        "0-500",
        "Unknown",
    ] {
        for dependents in 0..10 {
            for vehicles in -1..=4 {
                let sk = rows.len() + 1;
                rows.push(vec![
                    int(sk),
                    int(1 + sk % 20),
                    text(potential),
                    int(dependents),
                    int(vehicles),
                ]);
            }
        }
    }
    assert_eq!(rows.len(), HOUSEHOLDS);
    Table {
        name: "household_demographics",
        columns: vec![
            column("hd_demo_sk", Kind::Int32, false),
            column("hd_income_band_sk", Kind::Int32, false),
            column("hd_buy_potential", Kind::Utf8, false),
            column("hd_dep_count", Kind::Int32, false),
            column("hd_vehicle_count", Kind::Int32, false),
        ],
        rows,
        delete: None,
    }
}

fn promotion(rng: &mut Rng) -> Table {
    let rows = (1..=PROMOTIONS)
        .map(|sk| {
            let flag = |rng: &mut Rng| maybe(rng, 15, |rng| text(["Y", "N"][rng.below(2)]));
            vec![
                int(sk),
                text(business_id(sk)),
                Cell::Cents(100_000),
                flag(rng),
                flag(rng),
                flag(rng),
            ]
        })
        .collect();
    Table {
        name: "promotion",
        columns: vec![
            column("p_promo_sk", Kind::Int32, false),
            column("p_promo_id", Kind::Utf8, false),
            column("p_cost", Kind::Money, false),
            column("p_channel_email", Kind::Utf8, true),
            column("p_channel_event", Kind::Utf8, true),
            column("p_channel_tv", Kind::Utf8, true),
        ],
        rows,
        delete: None,
    }
}

fn reason() -> Table {
    const NAMED: [&str; 8] = [
        "Package was damaged",
        "Stopped working",
        "Did not get it on time",
        "Not the product that was ordered",
        "Parts missing",
        "Gift exchange",
        "Did not like the color",
        "Found a better price in a store",
    ];
    let rows = (1..=REASONS)
        .map(|sk| {
            let name = NAMED
                .get(sk - 1)
                .map_or_else(|| format!("reason {sk}"), |name| name.to_string());
            vec![int(sk), text(name)]
        })
        .collect();
    Table {
        name: "reason",
        columns: vec![
            column("r_reason_sk", Kind::Int32, false),
            column("r_reason_desc", Kind::Utf8, false),
        ],
        rows,
        delete: None,
    }
}

const FIRST_NAMES: [&str; 20] = [
    "James",
    "Mary",
    "John",
    "Patricia",
    "Robert",
    "Jennifer",
    "Michael",
    "Linda",
    "William",
    "Elizabeth",
    "David",
    "Barbara",
    "Richard",
    "Susan",
    "Joseph",
    "Jessica",
    "Thomas",
    "Sarah",
    "Charles",
    "Karen",
];
const LAST_NAMES: [&str; 20] = [
    "Smith",
    "Johnson",
    "Williams",
    "Brown",
    "Jones",
    "Garcia",
    "Miller",
    "Davis",
    "Rodriguez",
    "Martinez",
    "Hernandez",
    "Lopez",
    "Gonzalez",
    "Wilson",
    "Anderson",
    "Thomas",
    "Taylor",
    "Moore",
    "Jackson",
    "Martin",
];

fn customer(rng: &mut Rng) -> Table {
    let rows = (1..=CUSTOMERS)
        .map(|sk| {
            vec![
                int(sk),
                text(business_id(sk)),
                maybe(rng, 25, |rng| int(1 + rng.below(DEMOGRAPHICS))),
                maybe(rng, 25, |rng| int(1 + rng.below(HOUSEHOLDS))),
                maybe(rng, 25, |rng| int(1 + rng.below(ADDRESSES))),
                maybe(rng, 25, |rng| {
                    text(["Mr.", "Mrs.", "Ms.", "Dr.", "Sir", "Miss"][rng.below(6)])
                }),
                maybe(rng, 25, |rng| {
                    text(FIRST_NAMES[rng.below(FIRST_NAMES.len())])
                }),
                maybe(rng, 25, |rng| text(LAST_NAMES[rng.below(LAST_NAMES.len())])),
                maybe(rng, 25, |rng| text(["Y", "N"][rng.below(2)])),
                maybe(rng, 25, |rng| int(1924 + rng.below(69))),
            ]
        })
        .collect();
    Table {
        name: "customer",
        columns: vec![
            column("c_customer_sk", Kind::Int32, false),
            column("c_customer_id", Kind::Utf8, false),
            column("c_current_cdemo_sk", Kind::Int32, true),
            column("c_current_hdemo_sk", Kind::Int32, true),
            column("c_current_addr_sk", Kind::Int32, true),
            column("c_salutation", Kind::Utf8, true),
            column("c_first_name", Kind::Utf8, true),
            column("c_last_name", Kind::Utf8, true),
            column("c_preferred_cust_flag", Kind::Utf8, true),
            column("c_birth_year", Kind::Int32, true),
        ],
        rows,
        delete: None,
    }
}

/// `count` distinct items, few of them likelier.
fn basket(rng: &mut Rng, count: usize) -> Vec<usize> {
    let mut items: Vec<usize> = Vec::with_capacity(count);
    while items.len() < count {
        let item = 1 + skewed(rng, ITEMS);
        if !items.contains(&item) {
            items.push(item);
        }
    }
    items
}

/// What one line sold for, in hundredths: wholesale cost, list and sales
/// prices per unit.
fn prices(rng: &mut Rng) -> (i64, i64, i64) {
    let wholesale = 100 + rng.below(9_901) as i64;
    let list = wholesale * (100 + rng.below(201) as i64) / 100;
    let sales = list * (10 + rng.below(91) as i64) / 100;
    (wholesale, list, sales)
}

/// `store_sales` and the `store_returns` of a tenth of its lines.
fn store_sales(rng: &mut Rng) -> (Table, Table) {
    let mut sales = Vec::new();
    let mut returns = Vec::new();
    for ticket in 1..=TICKETS {
        let customer = 1 + skewed(rng, CUSTOMERS);
        let store = 1 + rng.below(STORES);
        let day = sale_day(rng);
        let minute = 8 * 60 + rng.below(15 * 60);
        let (cdemo, hdemo, address) = (
            1 + rng.below(DEMOGRAPHICS),
            1 + rng.below(HOUSEHOLDS),
            1 + rng.below(ADDRESSES),
        );
        let promotion = 1 + rng.below(PROMOTIONS);
        let lines = 1 + rng.below(12);
        for item in basket(rng, lines) {
            let quantity = 1 + rng.below(100) as i64;
            let (wholesale, list, price) = prices(rng);
            let coupon = if rng.below(5) == 0 {
                price * quantity * rng.below(101) as i64 / 100
            } else {
                0
            };
            let paid = price * quantity - coupon;
            let measure = |rng: &mut Rng, cents: i64| maybe(rng, 25, |_| Cell::Cents(cents));
            sales.push(vec![
                maybe(rng, 25, |_| int(FIRST_DATE_SK + day)),
                maybe(rng, 25, |_| int(minute * 60)),
                int(item),
                maybe(rng, 25, |_| int(customer)),
                maybe(rng, 25, |_| int(cdemo)),
                maybe(rng, 25, |_| int(hdemo)),
                maybe(rng, 25, |_| int(address)),
                maybe(rng, 25, |_| int(store)),
                maybe(rng, 25, |_| int(promotion)),
                int(ticket),
                maybe(rng, 25, |_| int(quantity)),
                measure(rng, wholesale),
                measure(rng, list),
                measure(rng, price),
                measure(rng, (list - price) * quantity),
                measure(rng, price * quantity),
                measure(rng, wholesale * quantity),
                measure(rng, list * quantity),
                measure(rng, coupon),
                measure(rng, paid),
                measure(rng, paid - wholesale * quantity),
            ]);
            if rng.below(10) == 0 {
                let returned = 1 + rng.below(quantity as usize) as i64;
                let returned_day = (day + 1 + rng.below(120) as i64).min(DAYS - 1);
                returns.push(vec![
                    maybe(rng, 25, |_| int(FIRST_DATE_SK + returned_day)),
                    int(item),
                    maybe(rng, 25, |_| int(customer)),
                    maybe(rng, 25, |_| int(store)),
                    maybe(rng, 25, |rng| int(1 + rng.below(REASONS))),
                    int(ticket),
                    maybe(rng, 25, |_| int(returned)),
                    maybe(rng, 25, |_| Cell::Cents(price * returned)),
                    maybe(rng, 25, |_| Cell::Cents(wholesale * returned / 2)),
                ]);
            }
        }
    }
    let sales = Table {
        name: "store_sales",
        columns: vec![
            column("ss_sold_date_sk", Kind::Int32, true),
            column("ss_sold_time_sk", Kind::Int32, true),
            column("ss_item_sk", Kind::Int32, false),
            column("ss_customer_sk", Kind::Int32, true),
            column("ss_cdemo_sk", Kind::Int32, true),
            column("ss_hdemo_sk", Kind::Int32, true),
            column("ss_addr_sk", Kind::Int32, true),
            column("ss_store_sk", Kind::Int32, true),
            column("ss_promo_sk", Kind::Int32, true),
            column("ss_ticket_number", Kind::Int64, false),
            column("ss_quantity", Kind::Int32, true),
            column("ss_wholesale_cost", Kind::Money, true),
            column("ss_list_price", Kind::Money, true),
            column("ss_sales_price", Kind::Money, true),
            column("ss_ext_discount_amt", Kind::Money, true),
            column("ss_ext_sales_price", Kind::Money, true),
            column("ss_ext_wholesale_cost", Kind::Money, true),
            column("ss_ext_list_price", Kind::Money, true),
            column("ss_coupon_amt", Kind::Money, true),
            column("ss_net_paid", Kind::Money, true),
            column("ss_net_profit", Kind::Money, true),
        ],
        rows: sales,
        delete: Some(Delete {
            column: "ss_ticket_number",
            modulus: 29,
            remainder: 7,
        }),
    };
    let returns = Table {
        name: "store_returns",
        columns: vec![
            column("sr_returned_date_sk", Kind::Int32, true),
            column("sr_item_sk", Kind::Int32, false),
            column("sr_customer_sk", Kind::Int32, true),
            column("sr_store_sk", Kind::Int32, true),
            column("sr_reason_sk", Kind::Int32, true),
            column("sr_ticket_number", Kind::Int64, false),
            column("sr_return_quantity", Kind::Int32, true),
            column("sr_return_amt", Kind::Money, true),
            column("sr_net_loss", Kind::Money, true),
        ],
        rows: returns,
        delete: Some(Delete {
            column: "sr_ticket_number",
            modulus: 23,
            remainder: 11,
        }),
    };
    (sales, returns)
}

fn catalog_sales(rng: &mut Rng) -> Table {
    let mut rows = Vec::new();
    for order in 1..=ORDERS {
        let customer = 1 + skewed(rng, CUSTOMERS);
        let day = sale_day(rng);
        let promotion = 1 + rng.below(PROMOTIONS);
        let lines = 1 + rng.below(8);
        for item in basket(rng, lines) {
            let quantity = 1 + rng.below(100) as i64;
            let (wholesale, list, price) = prices(rng);
            rows.push(vec![
                maybe(rng, 25, |_| int(FIRST_DATE_SK + day)),
                maybe(rng, 25, |_| int(customer)),
                int(item),
                maybe(rng, 25, |_| int(promotion)),
                int(order),
                maybe(rng, 25, |_| int(quantity)),
                maybe(rng, 25, |_| Cell::Cents(list)),
                maybe(rng, 25, |_| Cell::Cents(price)),
                maybe(rng, 25, |_| Cell::Cents(price * quantity)),
                maybe(rng, 25, |_| Cell::Cents((price - wholesale) * quantity)),
            ]);
        }
    }
    Table {
        name: "catalog_sales",
        columns: vec![
            column("cs_sold_date_sk", Kind::Int32, true),
            column("cs_bill_customer_sk", Kind::Int32, true),
            column("cs_item_sk", Kind::Int32, false),
            column("cs_promo_sk", Kind::Int32, true),
            column("cs_order_number", Kind::Int64, false),
            column("cs_quantity", Kind::Int32, true),
            column("cs_list_price", Kind::Money, true),
            column("cs_sales_price", Kind::Money, true),
            column("cs_ext_sales_price", Kind::Money, true),
            column("cs_net_profit", Kind::Money, true),
        ],
        rows,
        delete: Some(Delete {
            column: "cs_order_number",
            modulus: 31,
            remainder: 5,
        }),
    }
}

/// Every table, in the order the answers list them.
pub fn generate() -> Vec<Table> {
    let mut rng = Rng::new(SEED);
    let item = item(&mut rng);
    let store = store(&mut rng);
    let address = customer_address(&mut rng);
    let promotion = promotion(&mut rng);
    let customer = customer(&mut rng);
    let (sales, returns) = store_sales(&mut rng);
    let catalog = catalog_sales(&mut rng);
    vec![
        date_dim(),
        time_dim(),
        item,
        store,
        address,
        customer_demographics(),
        household_demographics(),
        promotion,
        reason(),
        customer,
        sales,
        returns,
        catalog,
    ]
}

fn json_cell(cell: &Cell) -> String {
    match cell {
        Cell::Null => "null".to_string(),
        Cell::Int(value) => value.to_string(),
        Cell::Cents(cents) => {
            let sign = if *cents < 0 { "-" } else { "" };
            format!("{sign}{}.{:02}", cents.abs() / 100, cents.abs() % 100)
        }
        Cell::Str(value) => serde_json::to_string(value).unwrap(),
    }
}

/// A table's live rows as JSON lines, after a header line with its name and
/// columns' SQLite types: what the answers were computed from.
pub fn jsonl(table: &Table) -> String {
    let columns: Vec<serde_json::Value> = table
        .columns
        .iter()
        .map(|column| serde_json::json!([column.name, column.kind.sqlite()]))
        .collect();
    let mut out = format!(
        "{{\"table\":{},\"columns\":{}}}",
        serde_json::Value::from(table.name),
        serde_json::Value::from(columns)
    );
    out.push('\n');
    for row in table.live() {
        out.push('[');
        out.push_str(&row.iter().map(json_cell).collect::<Vec<_>>().join(","));
        out.push_str("]\n");
    }
    out
}

/// FNV-1a (64 bits) of every table's [`jsonl`], in order, as 16 hex digits:
/// the answers name the tables they were computed from by it.
pub fn digest(tables: &[Table]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for table in tables {
        for byte in jsonl(table).bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{hash:016x}")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Fragmented,
    Compact,
}

fn batch(schema: &SchemaRef, columns: &[Column], rows: &[&Vec<Cell>]) -> RecordBatch {
    let arrays: Vec<ArrayRef> = columns
        .iter()
        .enumerate()
        .map(|(index, column)| {
            let cells = rows.iter().map(|row| &row[index]);
            let array: ArrayRef = match column.kind {
                Kind::Int32 => Arc::new(Int32Array::from(
                    cells
                        .map(|cell| match cell {
                            Cell::Int(value) => Some(i32::try_from(*value).unwrap()),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                )),
                Kind::Int64 => Arc::new(Int64Array::from(
                    cells
                        .map(|cell| match cell {
                            Cell::Int(value) => Some(*value),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
                )),
                Kind::Money => Arc::new(
                    Decimal128Array::from(
                        cells
                            .map(|cell| match cell {
                                Cell::Cents(cents) => Some(i128::from(*cents)),
                                _ => None,
                            })
                            .collect::<Vec<_>>(),
                    )
                    .with_precision_and_scale(7, 2)
                    .unwrap(),
                ),
                Kind::Utf8 => Arc::new(StringArray::from(
                    cells
                        .map(|cell| match cell {
                            Cell::Str(value) => Some(value.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>(),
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
    rows: &[&Vec<Cell>],
    params: WriteParams,
) -> Dataset {
    let reader =
        RecordBatchIterator::new(vec![Ok(batch(schema, columns, rows))], Arc::clone(schema));
    Dataset::write(reader, uri, Some(params)).await.unwrap()
}

/// Write `table` under `dir` as `layout` says; its name and URI.
async fn store_table(dir: &std::path::Path, table: &Table, layout: Layout) -> (String, String) {
    let uri = dir
        .join(format!("{}.lance", table.name))
        .to_str()
        .unwrap()
        .to_string();
    let schema: SchemaRef = Arc::new(Schema::new(
        table
            .columns
            .iter()
            .map(|column| Field::new(column.name, column.kind.data_type(), column.nullable))
            .collect::<Vec<_>>(),
    ));
    let fragmented = layout == Layout::Fragmented;
    let rows_per_file = match (fragmented, table.name) {
        (false, _) => 1 << 30,
        (true, "store_sales") => 1_700,
        (true, "catalog_sales") => 900,
        (true, "store_returns") => 500,
        (true, "customer") => 1_100,
        (true, _) => 600,
    };
    let params = |mode| WriteParams {
        mode,
        max_rows_per_file: rows_per_file,
        max_rows_per_group: if fragmented { 128 } else { 1_024 },
        data_storage_version: (!fragmented).then(|| "2.1".parse().unwrap()),
        ..Default::default()
    };
    let rows: Vec<&Vec<Cell>> = if fragmented {
        table.rows.iter().collect()
    } else {
        table.live().collect()
    };
    let mut dataset = if fragmented && table.name == "store_sales" {
        // The index covers the first files only: two appends follow it.
        let first = rows.len() - 341;
        let mut dataset = write_rows(
            &uri,
            &schema,
            &table.columns,
            &rows[..first],
            params(WriteMode::Create),
        )
        .await;
        dataset
            .create_index_builder(
                &["ss_item_sk"],
                IndexType::BTree,
                &ScalarIndexParams::default(),
            )
            .name("ss_item_sk_idx".to_string())
            .await
            .unwrap();
        for range in [first..rows.len() - 41, rows.len() - 41..rows.len()] {
            dataset = write_rows(
                &uri,
                &schema,
                &table.columns,
                &rows[range],
                params(WriteMode::Append),
            )
            .await;
        }
        dataset
    } else {
        write_rows(
            &uri,
            &schema,
            &table.columns,
            &rows,
            params(WriteMode::Create),
        )
        .await
    };
    if let (true, Some(delete)) = (fragmented, table.delete) {
        dataset
            .delete(&format!(
                "{} % {} = {}",
                delete.column, delete.modulus, delete.remainder
            ))
            .await
            .unwrap();
    }
    assert_eq!(
        dataset.count_rows(None).await.unwrap(),
        table.live().count(),
        "{}",
        table.name
    );
    if fragmented && table.is_fact() {
        assert!(
            dataset.get_fragments().len() >= 4,
            "{} has {} fragments",
            table.name,
            dataset.get_fragments().len()
        );
    }
    (table.name.to_string(), uri)
}

/// Write every table under `dir` as `layout` says; each table's name and
/// URI, for the pool's catalog.
pub async fn write(
    tables: &[Table],
    dir: &std::path::Path,
    layout: Layout,
) -> Vec<(String, String)> {
    let mut uris = Vec::new();
    for table in tables {
        uris.push(store_table(dir, table, layout).await);
    }
    uris
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_dates_round_trip_and_name_their_weekdays() {
        assert_eq!(civil(FIRST_DAY), (1998, 1, 1));
        assert_eq!(days_from_civil(1998, 1, 1), FIRST_DAY);
        assert_eq!(civil(FIRST_DAY + DAYS - 1), (2002, 12, 31));
        assert_eq!(civil(days_from_civil(2000, 2, 29)), (2000, 2, 29));
        // 1998-01-01 was a Thursday.
        assert_eq!((FIRST_DAY + 4).rem_euclid(7), 4);
    }
}
