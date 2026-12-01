import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("numpy")

from demand_inventory.freshretail_analytics import build_snapshot  # noqa: E402
from demand_inventory.freshretail_inspection import (  # noqa: E402
    SCHEMA,
    array_checks,
    development_view,
    hourly_profile,
    prepare,
    structure,
    verify_file,
)


def write_training(path: Path, rows: list[dict], *, omit: str = "") -> dict:
    types = {
        "int64": pa.int64(), "int32": pa.int32(), "double": pa.float64(),
        "string": pa.string(), "list<element: double>": pa.list_(pa.float64()),
        "list<element: int32>": pa.list_(pa.int32()),
    }
    defaults = dict.fromkeys(SCHEMA, 0) | {
        "dt": "2025-03-30", "sale_amount": 2.0, "hours_sale": [0.0] * 23 + [2.0],
        "hours_stock_status": [0] * 6 + [1] + [0] * 15 + [1, 1],
        "stock_hour6_22_cnt": 1,
    }
    schema = pa.schema([(key, types[value]) for key, value in SCHEMA.items() if key != omit])
    pq.write_table(pa.Table.from_pylist([defaults | row for row in rows], schema), path)
    payload = path.read_bytes()
    return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def test_source_identity_and_schema(tmp_path):
    path = tmp_path / "train.parquet"
    manifest = write_training(path, [{}])
    assert verify_file(path, manifest)["row_group_sizes"] == {1: 1}
    with pytest.raises(ValueError, match="SHA-256"):
        verify_file(path, manifest | {"sha256": "bad"})
    with pytest.raises(ValueError, match="size"):
        verify_file(path, manifest | {"bytes": 1})
    manifest = write_training(path, [{}], omit="holiday_flag")
    with pytest.raises(ValueError, match="schema"):
        verify_file(path, manifest)


@pytest.mark.parametrize("unsafe_date", ["2025-07-14", "2025-02-30", "2025-3-30", None])
def test_reject_official_or_invalid_dates(tmp_path, unsafe_date):
    path = tmp_path / "train.parquet"
    write_training(path, [{"dt": unsafe_date}])
    with duckdb.connect() as db, pytest.raises(ValueError, match="Invalid dates"):
        prepare(db, path)


def test_outcome_boundary_and_hour_index(tmp_path):
    path = tmp_path / "train.parquet"
    write_training(path, [
        {},
        {"dt": "2025-03-31", "sale_amount": 500.0, "hours_stock_status": [2]},
        {"dt": "2025-06-22", "sale_amount": 999.0, "hours_sale": [None]},
    ])
    with duckdb.connect() as db:
        prepare(db, path)
        assert structure(db)["last_day"] == "2025-06-22"
        development_view(db)
        assert db.execute("SELECT sum(sale_amount) FROM development").fetchone() == (2.0,)
        results = array_checks(db)
        assert results["count_mismatch_6_to_21"] == 0
        assert results["count_mismatch_6_to_22"] == 1
        assert results["wrong_flag_length"] == results["sales_mismatch"] == 0
        hourly = hourly_profile(db)
        assert hourly["positive_flagged"][23] == 1
        assert hourly["longest_run_days"][1] == 1


def test_nested_invalid_values_counted(tmp_path):
    path = tmp_path / "train.parquet"
    write_training(path, [
        {"hours_sale": [-1.0, None], "hours_stock_status": [2, None]},
        {"product_id": 1, "hours_sale": None, "hours_stock_status": None},
    ])
    with duckdb.connect() as db:
        prepare(db, path)
        development_view(db)
        actual = array_checks(db)
        assert actual["wrong_sales_length"] == actual["wrong_flag_length"] == 2
        assert actual["null_flags"] == actual["null_hour_sales"] == 1
        assert actual["invalid_flags"] == actual["invalid_hour_sales"] == 1
        assert hourly_profile(db)["valid_days"] == 0


def test_structure_detects_duplicates_gaps_and_reused_category(tmp_path):
    path = tmp_path / "train.parquet"
    write_training(path, [
        {}, {}, {"dt": "2025-03-28"},
        {"product_id": 1, "first_category_id": 1},
    ])
    with duckdb.connect() as db:
        prepare(db, path)
        result = structure(db)
    assert result["rows"] - result["unique_keys"] == 1
    assert result["panels"]["interior_missing_days"] == 1
    assert result["multiple_parents"]["third_category_id"] == 1
    assert result["multiple_parents"]["product_id"] == 0


def test_analytical_snapshot_cutoff_keys_and_exposure(tmp_path):
    source = tmp_path / "train.parquet"
    manifest = write_training(source, [
        {"dt": "2025-03-28", "sale_amount": 0.0, "hours_sale": [0.0] * 24},
        {},
        {"dt": "2025-03-31", "product_id": 1, "sale_amount": 99.0},
        {"dt": "2025-06-02", "product_id": 2, "hours_sale": None},
    ])
    output = tmp_path / "snapshot"
    result = build_snapshot(source, manifest, date(2025, 3, 30), output)
    assert result["source_sha256"] == manifest["sha256"]
    assert result["rows"] == {"daily": 2, "stores": 1, "products": 1, "series_coverage": 1}
    recorded = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    for filename, entry in recorded["artifacts"].items():
        assert hashlib.sha256((output / filename).read_bytes()).hexdigest() == entry["sha256"]
    with duckdb.connect() as db:
        daily = db.read_parquet(str(output / "daily" / "*" / "*.parquet"))
        assert daily.project(
            "day, sale_amount, flagged_hours, unflagged_daytime_hours, positive_flagged_hours"
        ).order("day").fetchall() == [
            (date(2025, 3, 28), 0.0, 3, 15, 0),
            (date(2025, 3, 30), 2.0, 3, 15, 1),
        ]
        assert db.read_parquet(str(output / "series_coverage.parquet")).project(
            "interior_missing_days"
        ).fetchall() == [(1,)]
    with pytest.raises(FileExistsError):
        build_snapshot(source, manifest, date(2025, 3, 30), output)


@pytest.mark.parametrize(("rows", "error"), [
    ([{}, {}], "unique"),
    ([{}, {"product_id": 1, "city_id": 1}], "hierarchy"),
    ([{"discount": None}], "invalid observations"),
])
def test_failed_snapshot_leaves_no_published_artifact(tmp_path, rows, error):
    source = tmp_path / "train.parquet"
    manifest = write_training(source, rows)
    output = tmp_path / "snapshot"
    with pytest.raises(ValueError, match=error):
        build_snapshot(source, manifest, date(2025, 3, 30), output)
    assert not output.exists()
    assert not list(tmp_path.glob(".building-*"))


def test_analytical_snapshot_refuses_protected_cutoff_before_file_access(tmp_path):
    for day in (date(2025, 3, 31), date(2025, 6, 1), date(2025, 6, 2)):
        with pytest.raises(ValueError, match="authorized development"):
            build_snapshot(tmp_path / "absent.parquet", {}, day, tmp_path / "snapshot")
