"""Build a versioned, cutoff-scoped FreshRetailNet-LT analytical snapshot."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow

from demand_inventory.freshretail_inspection import (
    COVARIATES,
    CUTOFF,
    KEYS,
    MANIFEST,
    verify_file,
)
from demand_inventory.vn2_inspection import sha256

FIRST_DAY = date(2023, 6, 5)
LAST_DEVELOPMENT_DAY = date.fromisoformat(CUTOFF)
OUTPUT = Path("data/processed/freshretailnet-lt")
TRANSFORM_VERSION = 1


def build_tables(db: duckdb.DuckDBPyConnection, source: Path, cutoff: date) -> dict[str, int]:
    """Project only permitted rows, check source semantics, and build compact tables."""
    if not FIRST_DAY <= cutoff <= LAST_DEVELOPMENT_DAY:
        raise ValueError("Cutoff must be within the authorized development period")

    return _canonical_tables(db, source, cutoff)


def _canonical_tables(db: duckdb.DuckDBPyConnection, source: Path, cutoff: date) -> dict[str, int]:
    """Shared projection. The Phase 5 broker checks stage authorization first."""
    db.read_parquet(str(source)).create_view("raw_training")
    db.execute("""
        CREATE TEMP TABLE daily AS
        SELECT
            city_id, store_id, management_group_id, first_category_id, second_category_id,
            third_category_id, product_id, TRY_CAST(dt AS DATE) AS day, sale_amount,
            stock_hour6_22_cnt, activity_flag, discount, holiday_flag, precpt,
            avg_temperature, avg_humidity, avg_wind_level,
            list_sum(hours_stock_status)::UTINYINT AS flagged_hours,
            (16 - stock_hour6_22_cnt)::UTINYINT AS unflagged_daytime_hours,
            len(list_filter(list_zip(hours_sale, hours_stock_status),
                slot -> slot[1] > 0 AND slot[2] = 1))::UTINYINT AS positive_flagged_hours,
            coalesce(list_sum(list_transform(
                list_zip(hours_sale[7:22], hours_stock_status[7:22]),
                slot -> CASE WHEN slot[2] = 0 THEN slot[1] ELSE 0 END)), 0)
                AS unflagged_daytime_sales,
            (
                len(hours_sale) = 24 AND list_count(hours_sale) = 24
                AND len(hours_stock_status) = 24 AND list_count(hours_stock_status) = 24
                AND len(list_filter(hours_sale, x -> NOT isfinite(x) OR x < 0)) = 0
                AND len(list_filter(hours_stock_status, x -> x NOT IN (0, 1))) = 0
                AND abs(sale_amount - list_sum(hours_sale)) <= 1e-8
                AND stock_hour6_22_cnt = list_sum(hours_stock_status[7:22])
            ) IS TRUE AS valid_hourly,
            regexp_full_match(dt, '[0-9]{4}-[0-9]{2}-[0-9]{2}') IS TRUE AS valid_date
        FROM raw_training
        WHERE dt <= ? OR dt IS NULL
    """, [cutoff.isoformat()])
    db.execute("DROP VIEW raw_training")

    missing_keys = " OR ".join(f"{key} IS NULL" for key in KEYS if key != "dt")
    invalid_covariates = " OR ".join(
        f"isfinite({name}) IS DISTINCT FROM TRUE" for name in COVARIATES
    )
    invalid = db.execute(f"""
        SELECT count(*) FROM daily WHERE {missing_keys} OR NOT valid_hourly OR NOT valid_date
            OR day IS NULL OR day < DATE '2023-06-05'
            OR NOT isfinite(sale_amount) OR sale_amount < 0
            OR {invalid_covariates} OR activity_flag NOT IN (0, 1)
            OR holiday_flag NOT IN (0, 1) OR discount < 0 OR discount > 1
    """).fetchone()[0]
    if invalid:
        raise ValueError(f"Canonical input has {invalid} invalid observations")
    rows, keys = db.execute("""
        SELECT count(*), count(DISTINCT (store_id, product_id, day)) FROM daily
    """).fetchone()
    if not rows or rows != keys:
        raise ValueError(f"Expected nonempty unique store/product/day rows, got {rows}/{keys}")

    db.execute("""
        CREATE TEMP TABLE stores AS
        SELECT store_id, city_id, min(day) AS first_observed_day FROM daily GROUP BY 1,2
    """)
    db.execute("""
        CREATE TEMP TABLE products AS
        SELECT product_id, management_group_id, first_category_id, second_category_id,
            third_category_id, min(day) AS first_observed_day FROM daily GROUP BY 1,2,3,4,5
    """)
    counts = {"daily": rows}
    for table, key in (("stores", "store_id"), ("products", "product_id")):
        count, unique = db.execute(
            f"SELECT count(*), count(DISTINCT {key}) FROM {table}"
        ).fetchone()
        if count != unique:
            raise ValueError(f"Invalid hierarchy: multiple {table} mappings for one {key}")
        counts[table] = count
    db.execute("""
        CREATE TEMP TABLE series_coverage AS
        SELECT store_id, product_id, min(day) AS first_observed_day,
            max(day) AS last_observed_day, count(*) AS observed_days,
            date_diff('day', min(day), max(day)) + 1 - count(*) AS interior_missing_days
        FROM daily GROUP BY store_id, product_id
    """)
    counts["series_coverage"] = db.execute("SELECT count(*) FROM series_coverage").fetchone()[0]
    return counts


def build_snapshot(source: Path, manifest: dict, cutoff: date, output: Path) -> dict:
    """Stage all artifacts and atomically publish a complete snapshot directory."""
    if not FIRST_DAY <= cutoff <= LAST_DEVELOPMENT_DAY:
        raise ValueError("Cutoff must be within the authorized development period")
    if output.exists():
        raise FileExistsError(f"Snapshot already exists: {output}")
    source_info = verify_file(source, manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=output.parent) as workspace:
        scratch = Path(workspace)
        result = scratch / "snapshot"
        result.mkdir()
        with duckdb.connect(config={
            "threads": 4,
            "memory_limit": "2GB",
            "temp_directory": str(scratch / "spill"),
        }) as db:
            counts = build_tables(db, source, cutoff)
            db.execute("""
                COPY (SELECT * EXCLUDE (valid_hourly, valid_date), strftime(day, '%Y-%m') AS month
                    FROM daily ORDER BY month, store_id, product_id, day)
                TO ? (FORMAT PARQUET, COMPRESSION ZSTD, PARTITION_BY (month))
            """, [str(result / "daily")])
            for table, order in (
                ("stores", "store_id"),
                ("products", "product_id"),
                ("series_coverage", "store_id, product_id"),
            ):
                db.execute(f"""
                    COPY (SELECT * FROM {table} ORDER BY {order})
                    TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
                """, [str(result / f"{table}.parquet")])
        artifacts = {}
        for path in sorted(result.rglob("*.parquet")):
            with path.open("rb") as stream:
                artifacts[path.relative_to(result).as_posix()] = {
                    "bytes": path.stat().st_size, "sha256": sha256(stream),
                }
        metadata = {
            "transform_version": TRANSFORM_VERSION,
            "transform_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "source_path": manifest.get("file", source.name),
            "source_revision": manifest.get("revision"),
            "source_sha256": source_info["sha256"],
            "cutoff_inclusive": cutoff.isoformat(),
            "rows": counts,
            "duckdb": duckdb.__version__,
            "pyarrow": pyarrow.__version__,
            "artifacts": artifacts,
        }
        (result / "manifest.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        result.rename(output)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", type=date.fromisoformat, default=date.fromisoformat(CUTOFF))
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    output = OUTPUT / f"v{TRANSFORM_VERSION}-through-{args.cutoff}"
    try:
        metadata = build_snapshot(Path(manifest["file"]), manifest, args.cutoff, output)
    except (OSError, ValueError, duckdb.Error) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"snapshot": output.as_posix(), "rows": metadata["rows"]}, indent=2))


if __name__ == "__main__":
    main()
