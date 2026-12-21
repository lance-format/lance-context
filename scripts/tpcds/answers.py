#!/usr/bin/env python3
"""Compute the answers of the representative TPC-DS queries that
crates/lance-context-query/tests/pool_tpcds checks every execution mode
against, with SQLite: an engine that shares nothing with DataFusion.

Run whenever the tables or the queries change:

    SQL_TPCDS_DUMP=/tmp/tpcds cargo test -p lance-context-query --test pool -- \\
        --ignored tpcds::dump_tables_for_the_answers
    python3 scripts/tpcds/answers.py /tmp/tpcds

The dump holds tables.txt (the tables, in order) and one <table>.jsonl per
table: a header line with its name and its columns' SQLite types, then each
live row as a JSON array (decimals as numbers with two digits after the
point). This script loads the rows into an in-memory SQLite database,
indexes the surrogate keys (which only makes SQLite faster), runs every
tests/pool_tpcds/queries/*.sql, and writes tests/pool_tpcds/answers.json:
the FNV-1a digest of the dump (the tests compare it with the tables they
generate), SQLite's version, and each query's column names and rows.

Standard library only (sqlite3 with window functions, FULL OUTER JOIN and
NULLS FIRST/LAST: SQLite 3.39 or later).
"""
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "crates/lance-context-query/tests/pool_tpcds"
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK = (1 << 64) - 1


def fnv1a(data: bytes, value: int) -> int:
    for byte in data:
        value = ((value ^ byte) * FNV_PRIME) & MASK
    return value


def load(db: sqlite3.Connection, dump: Path) -> int:
    """Create and fill every table of the dump; the dump's digest."""
    digest = FNV_OFFSET
    for name in (dump / "tables.txt").read_text().split():
        data = (dump / f"{name}.jsonl").read_bytes()
        digest = fnv1a(data, digest)
        lines = data.decode("utf-8").splitlines()
        header = json.loads(lines[0])
        if header["table"] != name:
            sys.exit(f"{name}.jsonl holds {header['table']}")
        columns = header["columns"]
        db.execute(f"CREATE TABLE {name} ({', '.join(f'{c} {t}' for c, t in columns)})")
        marks = ", ".join("?" for _ in columns)
        db.executemany(f"INSERT INTO {name} VALUES ({marks})",
                       (json.loads(line) for line in lines[1:]))
        for column, _ in columns:
            if column.endswith("_sk") or column.endswith("_number"):
                db.execute(f"CREATE INDEX {name}_{column} ON {name} ({column})")
        count = db.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
        print(f"{name}: {count} rows", file=sys.stderr)
    db.execute("ANALYZE")
    return digest


def write(answers: dict, digest: int) -> None:
    """answers.json with one row per line, for readable diffs."""
    out = ["{", f' "digest": "{digest:016x}",', f' "sqlite": "{sqlite3.sqlite_version}",',
           ' "queries": {']
    names = sorted(answers)
    for index, name in enumerate(names):
        answer = answers[name]
        out.append(f'  "{name}": {{"columns": {json.dumps(answer["columns"])}, "rows": [')
        rows = [f"   {json.dumps(row)}" for row in answer["rows"]]
        out.extend(f"{row}," for row in rows[:-1])
        out.extend(rows[-1:])
        out.append("  ]}" + ("," if index + 1 < len(names) else ""))
    out += [" }", "}"]
    (TESTS / "answers.json").write_text("\n".join(out) + "\n")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    db = sqlite3.connect(":memory:")
    digest = load(db, Path(sys.argv[1]))
    answers = {}
    for path in sorted((TESTS / "queries").glob("*.sql")):
        cursor = db.execute(path.read_text())
        rows = [list(row) for row in cursor.fetchall()]
        answers[path.stem] = {"columns": [d[0] for d in cursor.description], "rows": rows}
        print(f"{path.stem}: {len(rows)} rows", file=sys.stderr)
    write(answers, digest)
    print(f"digest {digest:016x}; {len(answers)} queries; SQLite {sqlite3.sqlite_version}")


if __name__ == "__main__":
    main()
