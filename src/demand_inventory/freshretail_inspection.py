"""Aggregate-only Phase 1C inspection of the pinned FreshRetailNet-LT training file."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import duckdb
import pyarrow.parquet as pq

from demand_inventory.vn2_inspection import sha256

CUTOFF = "2025-03-30"
OFFICIAL_START = "2025-07-14"
MANIFEST = Path("docs/source_manifest.json")
KEYS = (
    "city_id", "store_id", "management_group_id", "first_category_id",
    "second_category_id", "third_category_id", "product_id", "dt",
)
COVARIATES = (
    "activity_flag", "discount", "holiday_flag", "precpt", "avg_temperature",
    "avg_humidity", "avg_wind_level",
)
SCHEMA = dict.fromkeys(KEYS[:-1], "int64") | {
    "dt": "string", "sale_amount": "double", "hours_sale": "list<element: double>",
    "stock_hour6_22_cnt": "int32", "hours_stock_status": "list<element: int32>",
    "activity_flag": "int32", "discount": "double", "holiday_flag": "int32",
} | dict.fromkeys(COVARIATES[3:], "double")


def verify_file(path: Path, manifest: dict) -> dict:
    """Verify the byte identity before mounting the file as a relation."""
    if path.stat().st_size != manifest["bytes"]:
        raise ValueError("Training file size does not match the pinned manifest")
    with path.open("rb") as stream:
        digest = sha256(stream)
    if digest != manifest["sha256"]:
        raise ValueError("Training file SHA-256 does not match the pinned manifest")
    with pq.ParquetFile(path) as parquet:
        metadata = parquet.metadata
        schema = {field.name: str(field.type) for field in parquet.schema_arrow}
        if schema != SCHEMA or list(schema) != list(SCHEMA):
            raise ValueError("Unexpected training schema")
        groups = [metadata.row_group(index) for index in range(metadata.num_row_groups)]
        return {
            "bytes": manifest["bytes"], "sha256": digest, "rows": metadata.num_rows,
            "columns": metadata.num_columns, "format": metadata.format_version,
            "writer": metadata.created_by, "footer_bytes": metadata.serialized_size,
            "row_group_sizes": dict(Counter(group.num_rows for group in groups)),
            "codecs": sorted({
                group.column(column).compression for group in groups
                for column in range(group.num_columns)
            }),
            "schema": schema,
            "nullable": [field.name for field in parquet.schema_arrow if field.nullable],
        }


def records(db: duckdb.DuckDBPyConnection, sql: str, params=None) -> list[dict]:
    result = db.execute(sql, params)
    names = [column[0] for column in result.description]
    return [dict(zip(names, row, strict=True)) for row in result.fetchall()]


def prepare(db: duckdb.DuckDBPyConnection, path: Path) -> None:
    db.read_parquet(str(path)).create_view("source")
    date_errors = db.execute("""
        SELECT count(*) FROM source WHERE
            dt IS NULL OR NOT regexp_full_match(dt, '[0-9]{4}-[0-9]{2}-[0-9]{2}')
            OR try_cast(dt AS DATE) IS NULL OR dt >= ?
    """, [OFFICIAL_START]).fetchone()[0]
    if date_errors:
        raise ValueError(f"Invalid dates or official evaluation dates in train: {date_errors}")
    db.execute(f"CREATE VIEW keys_only AS SELECT {', '.join(KEYS)} FROM source")


def development_view(db: duckdb.DuckDBPyConnection) -> None:
    # Only the fixed training prefix is exposed to outcome queries.
    db.execute(f"CREATE VIEW development AS SELECT * FROM source WHERE dt <= '{CUTOFF}'")


def structure(db: duckdb.DuckDBPyConnection) -> dict:
    names = ", ".join(KEYS)
    result = records(db, f"""
        SELECT count(*) AS rows, min(dt) AS first_day, max(dt) AS last_day,
            count(DISTINCT dt) AS dates, count(DISTINCT city_id) AS cities,
            count(DISTINCT store_id) AS stores, count(DISTINCT product_id) AS products,
            count(DISTINCT (store_id, product_id, dt)) AS unique_keys,
            count(DISTINCT (city_id, store_id, product_id, dt)) AS unique_city_keys,
            {', '.join(f'count(*) - count({key}) AS null_{key}' for key in KEYS)}
        FROM keys_only
    """)[0]
    mappings = [
        ("store_id", "city_id"),
        ("product_id", "(management_group_id, first_category_id, "
         "second_category_id, third_category_id)"),
        ("third_category_id", "(management_group_id, first_category_id, second_category_id)"),
        ("second_category_id", "(management_group_id, first_category_id)"),
        ("first_category_id", "management_group_id"),
    ]
    result["multiple_parents"] = {
        child: db.execute(f"""
            SELECT count(*) FROM (SELECT {child} FROM keys_only GROUP BY {child}
            HAVING count(DISTINCT {parent}) > 1)
        """).fetchone()[0]
        for child, parent in mappings
    }
    result["multiple_product_paths_within_store"] = db.execute("""
        SELECT count(*) FROM (
            SELECT store_id, product_id FROM keys_only GROUP BY ALL
            HAVING count(DISTINCT (management_group_id, first_category_id,
                second_category_id, third_category_id)) > 1
        )
    """).fetchone()[0]
    result["observed_hierarchy_tuples"] = db.execute(f"""
        SELECT count(DISTINCT ({names.rsplit(', dt', 1)[0]})) FROM keys_only
    """).fetchone()[0]
    db.execute("""
        CREATE TEMP TABLE panels AS
        SELECT store_id, product_id, min(dt) AS first_day, max(dt) AS last_day,
            count(DISTINCT dt) AS days,
            date_diff('day', min(dt)::DATE, max(dt)::DATE) + 1 - days AS gaps,
            count(DISTINCT dt) FILTER (WHERE dt BETWEEN '2025-05-05' AND '2025-06-01')
                AS pre_reserve_days,
            count(DISTINCT dt) FILTER (WHERE dt BETWEEN '2025-06-02' AND '2025-07-13')
                AS reserve_days
        FROM keys_only GROUP BY 1,2
    """)
    result["panels"] = records(db, """
        SELECT count(*) AS series, min(days) AS min_days, max(days) AS max_days,
            quantile_cont(days,[.1,.5,.9]) AS days_p10_p50_p90,
            count(*) FILTER (WHERE gaps > 0) AS gappy, sum(gaps) AS interior_missing_days,
            count(*) FILTER (WHERE days = 770) AS full_calendar,
            count(*) FILTER (WHERE pre_reserve_days = 28) AS roster,
            count(*) FILTER (WHERE reserve_days = 42) AS reserve_complete,
            count(*) FILTER (WHERE pre_reserve_days = 28 AND reserve_days = 42)
                AS reserve_complete_in_roster
        FROM panels
    """)[0]
    result["panel_dates_by_quarter"] = records(db, """
        SELECT 'start' AS boundary, date_trunc('quarter',first_day::DATE)::VARCHAR AS quarter,
            count(*) AS series FROM panels GROUP BY 1,2
        UNION ALL
        SELECT 'end', date_trunc('quarter',last_day::DATE)::VARCHAR, count(*)
            FROM panels GROUP BY 1,2 ORDER BY 1,2
    """)
    return result


def development(db: duckdb.DuckDBPyConnection) -> dict:
    development_view(db)
    null_counts = ", ".join(f"count(*)-count({name}) AS {name}" for name in SCHEMA)
    result = {"nulls": records(db, f"SELECT {null_counts} FROM development")[0]}
    result["daily"] = records(db, """
        SELECT count(*) AS rows, avg(sale_amount) AS mean, min(sale_amount) AS min_sale,
            max(sale_amount) AS max_sale, count(*) FILTER (WHERE sale_amount=0) AS zeros,
            count(*) FILTER (WHERE NOT isfinite(sale_amount) OR sale_amount<0) AS invalid_sales,
            count(*) FILTER (WHERE abs(sale_amount*10-round(sale_amount*10))>1e-7) AS off_tenth,
            quantile_cont(sale_amount,[.1,.5,.9,.99]) AS sales_p10_p50_p90_p99,
            count_if(stock_hour6_22_cnt>0) AS flagged_days,
            count_if(sale_amount=0 AND stock_hour6_22_cnt>0) AS zero_flagged_days,
            count_if(sale_amount=0 AND stock_hour6_22_cnt=0) AS zero_clear_days,
            count_if(stock_hour6_22_cnt NOT BETWEEN 0 AND 16) AS invalid_counts
        FROM development
    """)[0]
    result["covariates"] = {
        name: records(db, f"""
            SELECT min({name}) AS minimum, max({name}) AS maximum,
                approx_count_distinct({name}) AS approx_distinct,
                count_if(NOT isfinite({name})) AS nonfinite,
                count_if({name}=0) AS zeros, count_if({name}=1) AS ones
            FROM development
        """)[0]
        for name in COVARIATES
    }
    result["month"] = records(db, """
        SELECT left(dt,7) AS month,count(*) AS rows, avg(sale_amount) AS mean,
            avg((stock_hour6_22_cnt>0)::INT) AS flagged_share,
            count(DISTINCT (store_id,product_id)) AS series
        FROM development GROUP BY 1 ORDER BY 1
    """)
    result["weekday"] = records(db, """
        SELECT isodow(dt::DATE) AS weekday,avg(sale_amount) AS mean,
            avg((stock_hour6_22_cnt>0)::INT) AS flagged_share
        FROM development GROUP BY 1 ORDER BY 1
    """)
    result["series"] = records(db, """
        WITH summary AS (
            SELECT store_id,product_id,avg(sale_amount) AS mean_sales,sum(sale_amount) AS volume,
                avg((sale_amount=0)::INT) AS zero_share,
                stddev_pop(sale_amount)/nullif(avg(sale_amount),0) AS cv,
                avg((stock_hour6_22_cnt>0)::INT) AS flagged_share
            FROM development GROUP BY 1,2
        ), ranked AS (
            SELECT *, percent_rank() OVER(ORDER BY volume DESC) AS rank_frac FROM summary
        )
        SELECT count(*) AS series, count_if(volume=0) AS all_zero,
            quantile_cont(mean_sales,[.1,.5,.9]) AS mean_p10_p50_p90,
            quantile_cont(zero_share,[.1,.5,.9]) AS zeros_p10_p50_p90,
            quantile_cont(cv,[.1,.5,.9]) AS cv_p10_p50_p90,
            quantile_cont(flagged_share,[.1,.5,.9]) AS flagged_p10_p50_p90,
            sum(volume) FILTER (WHERE rank_frac<.1)/sum(volume) AS top_decile_volume_share
        FROM ranked
    """)[0]
    result["availability_by_entity"] = {
        key: records(db, f"""
            SELECT quantile_cont(flag_share,[.1,.5,.9]) AS flagged_p10_p50_p90
            FROM (SELECT {key}, avg((stock_hour6_22_cnt>0)::INT) AS flag_share
            FROM development GROUP BY 1)
        """)[0] for key in ("store_id", "product_id")
    }
    result["arrays"] = array_checks(db)
    result["hourly"] = hourly_profile(db)
    return result


def hourly_profile(db: duckdb.DuckDBPyConnection) -> dict:
    import numpy as np

    reader = db.execute("""
        SELECT hours_sale, hours_stock_status FROM development
        WHERE len(hours_sale)=24 AND len(hours_stock_status)=24
          AND list_count(hours_sale)=24 AND list_count(hours_stock_status)=24
          AND len(list_filter(hours_stock_status, x -> x NOT IN (0,1)))=0
          AND len(list_filter(hours_sale, x -> NOT isfinite(x) OR x<0))=0
    """).to_arrow_reader(32768)
    totals = {
        key: np.zeros(24, dtype=np.int64) for key in
        ("flagged", "positive_flagged", "zero_unflagged", "longest_run_days")
    }
    hourly_sales = np.zeros(24)
    days = 0
    off_tenth = 0
    for batch in reader:
        sales, flags = [
            column.flatten().to_numpy().reshape(-1, 24) for column in batch.columns
        ]
        days += len(flags)
        tenths = np.rint(sales * 10)
        off_tenth += int((np.abs(sales * 10 - tenths) > 1e-7).sum())
        hourly_sales += sales.sum(axis=0)
        totals["flagged"] += flags.sum(axis=0)
        totals["positive_flagged"] += ((sales > 0) & (flags == 1)).sum(axis=0)
        totals["zero_unflagged"] += ((sales == 0) & (flags == 0)).sum(axis=0)
        run = np.zeros(len(flags), dtype=np.int8)
        longest = run.copy()
        for hour in flags.T:
            run = (run + 1) * hour
            np.maximum(longest, run, out=longest, casting="unsafe")
        totals["longest_run_days"] += np.bincount(longest, minlength=25)[1:]
    return {
        "valid_days": days, "off_tenth_hours": off_tenth,
        "normalized_sales_by_hour": hourly_sales.tolist(),
        **{key: values.tolist() for key, values in totals.items()},
    }


def array_checks(db: duckdb.DuckDBPyConnection) -> dict:
    return records(db, """
        SELECT count_if(len(hours_sale) IS DISTINCT FROM 24) AS wrong_sales_length,
            count_if(len(hours_stock_status) IS DISTINCT FROM 24) AS wrong_flag_length,
            sum(len(hours_stock_status)-list_count(hours_stock_status)) AS null_flags,
            sum(len(hours_sale)-list_count(hours_sale)) AS null_hour_sales,
            sum(len(list_filter(hours_stock_status, x -> x NOT IN (0,1)))) AS invalid_flags,
            sum(len(list_filter(hours_sale, x -> NOT isfinite(x) OR x<0))) AS invalid_hour_sales,
            count_if(abs(sale_amount-list_sum(hours_sale))>1e-8) AS sales_mismatch,
            max(abs(sale_amount-list_sum(hours_sale))) AS max_sales_delta,
            count_if(stock_hour6_22_cnt IS DISTINCT FROM list_sum(hours_stock_status[7:22]))
                AS count_mismatch_6_to_21,
            count_if(stock_hour6_22_cnt IS DISTINCT FROM list_sum(hours_stock_status[7:23]))
                AS count_mismatch_6_to_22,
            count_if(stock_hour6_22_cnt IS DISTINCT FROM list_sum(hours_stock_status[8:23]))
                AS count_mismatch_7_to_22,
            count_if(list_sum(hours_stock_status)>0) AS any_hour_flagged_days
        FROM development
    """)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("structure", "development", "diagnostic"))
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    path = Path(manifest["file"])
    started = perf_counter()
    result = verify_file(path, manifest)
    with duckdb.connect(config={
        "threads": 4, "memory_limit": "2GB", "temp_directory": "outputs/phase1c/duckdb-temp",
    }) as db:
        prepare(db, path)
        if args.mode == "structure":
            result = {"file": result, "structure": structure(db)}
        elif args.mode == "development":
            result = development(db)
        else:
            from demand_inventory.freshretail_diagnostic import diagnostic

            development_view(db)
            result = diagnostic(db)
    print(json.dumps(result, indent=2, allow_nan=False))
    print(f"{args.mode}: {perf_counter() - started:.2f}s wall time", file=sys.stderr)


if __name__ == "__main__":
    main()
