"""Read back the verified March snapshot and reconcile it to the authorized prefix."""

import json
import math
from pathlib import Path

import duckdb

from demand_inventory.freshretail_analytics import OUTPUT, TRANSFORM_VERSION
from demand_inventory.freshretail_inspection import COVARIATES, CUTOFF, KEYS, verify_file
from demand_inventory.vn2_inspection import sha256

SNAPSHOT = OUTPUT / f"v{TRANSFORM_VERSION}-through-{CUTOFF}"


def mount_snapshot(
    db: duckdb.DuckDBPyConnection, snapshot: Path, source: dict,
) -> dict:
    metadata = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    if (metadata["cutoff_inclusive"], metadata["source_sha256"], metadata["source_revision"]) != (
        CUTOFF, source["sha256"], source.get("revision"),
    ):
        raise ValueError("Snapshot must match the pinned March development prefix")
    artifacts = {file.relative_to(snapshot).as_posix(): file for file in snapshot.rglob("*.parquet")}
    if artifacts.keys() != metadata["artifacts"].keys():
        raise ValueError("Snapshot artifact set mismatch")
    for name, path in artifacts.items():
        expected = metadata["artifacts"][name]
        with path.open("rb") as stream:
            if path.stat().st_size != expected["bytes"] or sha256(stream) != expected["sha256"]:
                raise ValueError(f"Snapshot artifact mismatch: {name}")
    partitions = sorted(str(p) for name, p in artifacts.items() if name.startswith("daily/"))
    db.read_parquet(partitions, hive_partitioning=True).create_view("snapshot_daily")
    low, high, mispartitioned = db.execute("""
        SELECT min(day)::VARCHAR, max(day)::VARCHAR, count_if(
            month IS DISTINCT FROM strftime(day, '%Y-%m'))
        FROM snapshot_daily
    """).fetchone()
    if (low, high) != (source["first_date"], CUTOFF) or mispartitioned:
        raise ValueError("Snapshot dates or partitions do not match the development contract")
    db.execute(f"CREATE TEMP VIEW daily AS SELECT * FROM snapshot_daily WHERE day <= '{CUTOFF}'")
    return metadata


def reconcile(db: duckdb.DuckDBPyConnection, snapshot: Path, source: dict, metadata: dict) -> dict:
    """Compare keyed row fingerprints and control totals per month, without unnesting."""
    source_path = Path(source["file"])
    verify_file(source_path, source)
    db.read_parquet(str(source_path)).create_view("reconciliation_source")
    shared = ", ".join((*KEYS[:-1], "day", "sale_amount", "stock_hour6_22_cnt", *COVARIATES))
    derived = (
        "flagged_hours", "unflagged_daytime_hours", "positive_flagged_hours",
        "unflagged_daytime_sales",
    )
    row_hash = f"hash({shared}, {', '.join(derived)})"
    summary = f"""
        SELECT strftime(day,'%Y-%m') AS bucket, count(*) AS rows,
            count(DISTINCT (store_id, product_id, day)) AS keys,
            sum({row_hash}::HUGEINT) AS fingerprint, sum(sale_amount) AS sales,
            sum(stock_hour6_22_cnt) AS daytime_flags, sum(flagged_hours) AS all_flags,
            sum(positive_flagged_hours) AS positive_flagged, count_if(sale_amount = 0) AS zeros
        FROM panel GROUP BY bucket ORDER BY bucket
    """
    raw = db.execute(f"""
        WITH panel AS (
            SELECT * EXCLUDE (dt), dt::DATE AS day,
                list_sum(hours_stock_status)::UTINYINT AS flagged_hours,
                (16 - stock_hour6_22_cnt)::UTINYINT AS unflagged_daytime_hours,
                len(list_filter(list_zip(hours_sale, hours_stock_status),
                    slot -> slot[1] > 0 AND slot[2] = 1))::UTINYINT AS positive_flagged_hours,
                coalesce(list_sum(list_transform(
                    list_zip(hours_sale[7:22], hours_stock_status[7:22]),
                    slot -> CASE WHEN slot[2] = 0 THEN slot[1] ELSE 0 END)), 0)
                    AS unflagged_daytime_sales
            FROM reconciliation_source WHERE dt <= ?
        ) {summary}
    """, [CUTOFF]).fetchall()
    canonical = db.execute(f"WITH panel AS (SELECT * FROM daily) {summary}").fetchall()
    if len(raw) != len(canonical) or any(
        a[:4] != b[:4] or a[5:] != b[5:] or not math.isclose(a[4], b[4], rel_tol=1e-10)
        or a[1] != a[2]
        for a, b in zip(raw, canonical, strict=True)
    ):
        raise ValueError("Source-to-snapshot control totals, keys or fingerprints differ")
    counts = metadata["rows"]
    if sum(row[1] for row in canonical) != counts["daily"]:
        raise ValueError("Snapshot row count differs from manifest")
    for table, key, parents in (
        ("stores", "store_id", ("city_id",)),
        ("products", "product_id", (
            "management_group_id", "first_category_id", "second_category_id", "third_category_id",
        )),
    ):
        db.read_parquet(str(snapshot / f"{table}.parquet")).create_view(table)
        dim_count, key_count = db.execute(
            f"SELECT count(*), count(DISTINCT {key}) FROM {table}",
        ).fetchone()
        condition = " AND ".join(f"p.{column} = d.{column}" for column in (key, *parents))
        joined = db.execute(
            f"SELECT count(*) FROM daily p JOIN {table} d ON {condition}",
        ).fetchone()[0]
        if dim_count != counts[table] or key_count != dim_count or joined != counts["daily"]:
            raise ValueError(f"Snapshot cardinality or referential mismatch for {table}")
    return {
        "months": len(canonical), "rows": counts["daily"],
        "normalized_sales": math.fsum(r[4] for r in canonical),
        "daytime_flagged_hours": sum(r[5] for r in canonical),
        "all_flagged_hours": sum(r[6] for r in canonical),
        "positive_flagged_hours": sum(r[7] for r in canonical),
        "zero_sales_days": sum(r[8] for r in canonical),
        "stores": counts["stores"], "products": counts["products"],
        "series": counts["series_coverage"],
    }
