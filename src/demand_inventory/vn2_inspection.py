"""Read an official VN2 ZIP without extracting or opening evaluation members."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from statistics import median
from typing import BinaryIO
from zipfile import BadZipFile, ZipFile, ZipInfo

HISTORY = (
    "Week 0 - Sales.csv",
    "Week 0 - In Stock.csv",
    "Week 0 - Master.csv",
    "Week 0 - Initial State.csv",
)
RELEASE_NAMES = {
    HISTORY[0]: "Week 0 - 2024-04-08 - Sales.csv",
    HISTORY[3]: "Week 0 - 2024-04-08 - Initial State.csv",
}


def sha256(stream: BinaryIO) -> str:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def archive_inventory(archive: ZipFile) -> dict[str, ZipInfo]:
    members: dict[str, ZipInfo] = {}
    for member in archive.infolist():
        if member.is_dir():
            continue
        name = PurePosixPath(member.filename).name.casefold()
        if name in members:
            raise ValueError("Archive contains ambiguous member names.")
        members[name] = member
    return members


def read_history(
    archive: ZipFile,
    members: dict[str, ZipInfo],
    filename: str,
    *,
    encoding: str,
    delimiter: str,
    header_only: bool = False,
    cutoff: date | None = None,
    date_format: str = "%Y-%m-%d",
    key_width: int = 2,
) -> tuple[list[str], list[tuple[str, ...]], dict]:
    if filename not in HISTORY:
        raise ValueError("Only allowlisted Week 0 files can be opened by this tool.")
    names = {filename.casefold(), RELEASE_NAMES.get(filename, filename).casefold()}
    candidates = names.intersection(members)
    if not candidates:
        raise ValueError(f"Missing documented historical member: {filename}")
    if len(candidates) > 1:
        raise ValueError(f"Ambiguous historical members for {filename}.")
    member = members[candidates.pop()]
    with archive.open(member) as binary:
        with io.TextIOWrapper(binary, encoding=encoding, newline="") as decoded:
            reader = csv.reader(decoded, delimiter=delimiter, strict=True)
            header = next(reader, [])
            if not header or len(header) != len(set(header)):
                raise ValueError(f"Missing header or duplicate column names in {filename}.")
            if header_only:
                return header, [], {
                    "member": member.filename, "columns": header, "encoding_used": encoding,
                }
            retained = len(header)
            if cutoff is not None and filename in HISTORY[:2]:
                weekly = periods(header, key_width, date_format)
                retained = key_width + sum(day <= cutoff for day in weekly)
            rows = []
            for number, row in enumerate(reader, start=2):
                if len(row) != len(header):
                    raise ValueError(f"Ragged CSV in {filename} at record {number}.")
                rows.append(tuple(row[:retained]))
    with archive.open(member) as binary:
        digest = sha256(binary)
    return header, rows, {
        "member": member.filename,
        "encoding_used": encoding,
        "columns": header,
        "column_count": len(header),
        "row_count": len(rows),
        "sha256": digest,
    }


def sales_kind(value: str) -> str:
    if not value.strip():
        return "blank"
    try:
        parsed = Decimal(value)
    except InvalidOperation:
        return "nonnumeric"
    if not parsed.is_finite() or not math.isfinite(float(parsed)):
        return "nonfinite"
    if parsed < 0:
        return "negative"
    if parsed != parsed.to_integral_value():
        return "noninteger"
    return "zero" if parsed == 0 else "positive"


def periods(header: list[str], key_width: int, date_format: str) -> dict[date, int]:
    if len(header) <= key_width:
        raise ValueError("Expected at least one weekly column after the key fields.")
    labels = [datetime.strptime(label, date_format).date() for label in header[key_width:]]
    if labels != sorted(set(labels)):
        raise ValueError("Weekly date headers must be unique and chronological.")
    return {label: index for index, label in enumerate(labels, start=key_width)}


def key_summary(db: sqlite3.Connection) -> dict:
    counts = db.execute(
        """
        SELECT source, COUNT(*), COUNT(DISTINCT series_key),
               SUM(CASE WHEN missing_key THEN 1 ELSE 0 END)
        FROM keys GROUP BY source ORDER BY source
        """
    )
    coverage = {
        source: {"rows": rows, "distinct_keys": unique, "duplicate_rows": rows - unique,
                 "missing_key_rows": missing}
        for source, rows, unique, missing in counts
    }
    return {
        source: {
            **coverage.get(source, {"rows": 0, "distinct_keys": 0, "duplicate_rows": 0,
                                    "missing_key_rows": 0}),
            "missing_vs_sales": db.execute(
                """
                SELECT COUNT(*) FROM
                (SELECT series_key FROM keys WHERE source = ? AND NOT missing_key
                 EXCEPT SELECT series_key FROM keys WHERE source = ? AND NOT missing_key)
                """,
                (HISTORY[0], source),
            ).fetchone()[0],
            "extra_vs_sales": db.execute(
                """
                SELECT COUNT(*) FROM
                (SELECT series_key FROM keys WHERE source = ? AND NOT missing_key
                 EXCEPT SELECT series_key FROM keys WHERE source = ? AND NOT missing_key)
                """,
                (source, HISTORY[0]),
            ).fetchone()[0],
        }
        for source in HISTORY
    }


def fixed_columns(header: list[str], rows: list[tuple[str, ...]], key_width: int) -> dict:
    profile = {}
    for index, name in enumerate(header[key_width:], start=key_width):
        values = [row[index] for row in rows]
        profile[name] = {
            "blank_cells": sum(not value.strip() for value in values),
            "distinct_nonblank_values": len({value for value in values if value.strip()}),
            "value_kinds": dict(sorted(Counter(map(sales_kind, values)).items())),
        }
    return profile


def panel_summary(db: sqlite3.Connection) -> dict:
    cross_tab = db.execute(
        """
        SELECT COALESCE(a.flag, '[no matching key/week]'), s.kind, COUNT(*)
        FROM sales s LEFT JOIN flags a USING (series_key, week)
        GROUP BY 1, 2 ORDER BY 1, 2
        """
    ).fetchall()
    by_series = db.execute(
        """
        SELECT COUNT(quantity), SUM(quantity), AVG(CASE WHEN kind = 'zero' THEN 1.0
                                                        WHEN kind = 'positive' THEN 0.0 END)
        FROM sales GROUP BY series_key ORDER BY series_key
        """
    ).fetchall()
    valid = [row for row in by_series if row[0]]
    by_week = db.execute(
        """
        SELECT week, COUNT(quantity), SUM(quantity),
               SUM(CASE WHEN kind = 'zero' THEN 1 ELSE 0 END)
        FROM sales GROUP BY week ORDER BY week
        """
    ).fetchall()
    return {
        "sales_cell_types": dict(db.execute("SELECT kind, COUNT(*) FROM sales GROUP BY kind")),
        "availability_token_counts": dict(
            db.execute("SELECT flag, COUNT(*) FROM flags GROUP BY flag")
        ),
        "sales_kind_by_availability_token": cross_tab,
        "max_valid_sales_units": db.execute("SELECT MAX(quantity) FROM sales").fetchone()[0],
        "all_zero_among_valid_observations_series": sum(total == 0 for _, total, _ in valid),
        "series_without_valid_sales": len(by_series) - len(valid),
        "series_with_52_valid_weeks": sum(row[0] >= 52 for row in valid),
        "median_series_total_units": median(row[1] for row in valid) if valid else None,
        "median_series_zero_share": median(row[2] for row in valid) if valid else None,
        "weekly_totals": [
            {"week": week, "valid_sales": count, "units": total, "zero_sales": zeros}
            for week, count, total, zeros in by_week
        ],
    }


def inspect_history(
    archive: ZipFile, members: dict[str, ZipInfo], args: argparse.Namespace
) -> dict:
    tables = {
        name: read_history(
            archive, members, name, encoding=args.encoding, delimiter=args.delimiter,
            cutoff=args.cutoff, date_format=args.date_format, key_width=args.key_width,
        )
        for name in HISTORY
    }
    key_width = args.key_width
    key_headers = tables[HISTORY[0]][0][:key_width]
    for name, (header, _, _) in tables.items():
        if len(header) < key_width or header[:key_width] != key_headers:
            raise ValueError(f"Key headers do not align in {name}. Confirm the source schema.")

    sales_header, sales_rows, _ = tables[HISTORY[0]]
    stock_header, stock_rows, _ = tables[HISTORY[1]]
    sales_dates = periods(sales_header, key_width, args.date_format)
    stock_dates = periods(stock_header, key_width, args.date_format)
    dev_sales = {day: idx for day, idx in sales_dates.items() if day <= args.cutoff}
    dev_stock = {day: idx for day, idx in stock_dates.items() if day <= args.cutoff}
    if not dev_sales or not dev_stock:
        raise ValueError("The cutoff must include at least one sales and availability week.")

    summaries = {}
    for name, dates in ((HISTORY[0], sales_dates), (HISTORY[1], stock_dates)):
        days = list(dates)
        summaries[name] = {
            "first": days[0].isoformat(), "last": days[-1].isoformat(),
            "columns": len(days), "development_columns": sum(day <= args.cutoff for day in days),
            "nonweekly_steps": sum((b - a).days != 7 for a, b in zip(days, days[1:])),
        }

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE keys (source TEXT, series_key TEXT, missing_key INTEGER)")
        for name, (_, rows, _) in tables.items():
            db.executemany(
                "INSERT INTO keys VALUES (?, ?, ?)",
                (
                    (name, json.dumps(row[:key_width]),
                     any(not value.strip() for value in row[:key_width]))
                    for row in rows
                ),
            )
        coverage = key_summary(db)
        result = {
            "development_cutoff_inclusive": args.cutoff.isoformat(),
            "files": {name: props for name, (_, _, props) in tables.items()},
            "key_fields": key_headers,
            "sales_key_cardinality": [
                len({row[index] for row in sales_rows if row[index].strip()})
                for index in range(key_width)
            ],
            "key_reconciliation": coverage,
            "historical_periods": summaries,
            "sales_only_weeks": len(sales_dates.keys() - stock_dates.keys()),
            "availability_only_weeks": len(stock_dates.keys() - sales_dates.keys()),
            "master_and_initial_state_profiles": {
                name: fixed_columns(tables[name][0], tables[name][1], key_width)
                for name in HISTORY[2:]
            },
        }
        if any(
            coverage[name]["duplicate_rows"] or coverage[name]["missing_key_rows"]
            for name in HISTORY[:2]
        ):
            result["panel_skipped"] = "Sales or availability has missing or duplicate keys."
            return result
        db.executescript(
            """
            CREATE TABLE sales (
                series_key TEXT, week TEXT, kind TEXT, quantity REAL,
                PRIMARY KEY (series_key, week)
            );
            CREATE TABLE flags (
                series_key TEXT, week TEXT, flag TEXT, PRIMARY KEY (series_key, week)
            );
            """
        )
        for row in sales_rows:
            key = json.dumps(row[:key_width])
            records = []
            for day, index in dev_sales.items():
                kind = sales_kind(row[index])
                quantity = float(Decimal(row[index])) if kind in {"positive", "zero"} else None
                records.append((key, day.isoformat(), kind, quantity))
            db.executemany("INSERT INTO sales VALUES (?, ?, ?, ?)", records)
        for row in stock_rows:
            key = json.dumps(row[:key_width])
            db.executemany(
                "INSERT INTO flags VALUES (?, ?, ?)",
                (
                    (key, day.isoformat(), row[index] if row[index].strip() else "[blank]")
                    for day, index in dev_stock.items()
                ),
            )
        result["development_panel"] = panel_summary(db)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--schema", action="store_true", help="Read only Week 0 CSV headers.")
    mode.add_argument("--cutoff", type=date.fromisoformat, help="Enable Week 0 development EDA.")
    parser.add_argument("--key-width", type=int, choices=(1, 2), default=2)
    parser.add_argument("--date-format", default="%Y-%m-%d")
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--delimiter", default=",")
    args = parser.parse_args()
    if len(args.delimiter) != 1:
        parser.error("--delimiter requires exactly one character.")
    try:
        with args.archive.open("rb") as stream:
            digest = sha256(stream)
            size = stream.seek(0, io.SEEK_END)
            with ZipFile(stream) as archive:
                members = archive_inventory(archive)
                report = {
                    "archive_name": args.archive.name,
                    "archive_bytes": size,
                    "archive_sha256": digest,
                    "members_metadata_only": [
                        {"name": member.filename, "bytes": member.file_size}
                        for member in members.values()
                    ],
                    "holdout_members_opened": False,
                }
                if args.cutoff is not None:
                    report["history"] = inspect_history(archive, members, args)
                if args.schema:
                    report["historical_headers"] = {
                        name: read_history(
                            archive, members, name, encoding=args.encoding,
                            delimiter=args.delimiter, header_only=True,
                        )[2]
                        for name in HISTORY
                    }
    except (OSError, ValueError, LookupError, BadZipFile, csv.Error) as error:
        parser.exit(2, f"VN2 inspection failed: {error}\n")
    print(json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
