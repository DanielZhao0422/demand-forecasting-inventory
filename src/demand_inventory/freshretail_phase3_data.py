"""Build and load the bounded March-only Phase 3 fold data."""

import hashlib
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import numpy as np

from demand_inventory.freshretail_forecasting import (
    DEVELOPMENT_END,
    PLAIN_FEATURES,
    PROTECTION_PERIODS,
    STOCK_FEATURES,
    Fold,
    build_features,
    build_labels,
)
from demand_inventory.freshretail_inspection import MANIFEST, verify_file
from demand_inventory.freshretail_phase2 import history_matrix, peak_working_set
from demand_inventory.freshretail_reconciliation import SNAPSHOT, mount_snapshot

CONFIG = Path("docs/phase3_predictive_config.json")
ROOT = Path("outputs/phase3")
FOLDS = ROOT / "march-folds"
ZERO_DATE = np.datetime64("NaT", "D")
FEATURES = PLAIN_FEATURES + STOCK_FEATURES


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_config() -> tuple[dict, str]:
    content = CONFIG.read_bytes()
    config = json.loads(content)
    dates = score_origins(config)
    if (
        config["outcome_cutoff"] != DEVELOPMENT_END.isoformat()
        or dates[-1] + timedelta(days=6) > DEVELOPMENT_END
        or dates != sorted(set(dates))
        or any(day.weekday() != 0 for day in dates)
        or config["information_setting"] != "operational"
        or tuple(config["feature_sets"]["standard"]) != PLAIN_FEATURES
        or tuple(config["feature_sets"]["stockout"]) != STOCK_FEATURES
        or config["day_horizons"] != list(range(1, 8))
        or tuple(config["protection_periods"]) != PROTECTION_PERIODS
    ):
        raise ValueError("Configuration violates the March-only fold or feature contract")
    return config, hashlib.sha256(content).hexdigest()


def score_origins(config: dict) -> list[date]:
    return [date.fromisoformat(x) for x in (
        *config["selection_origins"], config["assessment_origin"],
    )]


def prepare(config: dict, config_id: str) -> dict:
    if FOLDS.exists():
        raise FileExistsError(f"Fold materialization already exists: {FOLDS}")
    start = perf_counter()
    source = json.loads(MANIFEST.read_text(encoding="utf-8"))
    verify_file(Path(source["file"]), source)
    days = score_origins(config)
    first = date.fromisoformat(config["first_training_origin"])
    step = config["train_origin_step_days"]
    origins = [first + timedelta(days=i) for i in range(0, (days[-1] - first).days + 1, step)]
    if not set(days) <= set(origins) or first >= days[0]:
        raise ValueError("Fold schedule is inconsistent")
    ROOT.mkdir(parents=True, exist_ok=True)
    resources = config["resources"]
    with TemporaryDirectory(prefix=".prepare-", dir=ROOT) as scratch:
        staged = Path(scratch) / "folds"
        staged.mkdir()
        feature_count = 0
        label_count = 0
        with duckdb.connect(config={
            "threads": resources["duckdb_threads"], "memory_limit": resources["duckdb_memory"],
            "temp_directory": str(Path(scratch) / "spill"),
        }) as db:
            mount_snapshot(db, SNAPSHOT, source)
            for bucket in range(resources["feature_buckets"]):
                build_features(db, origins, sample_modulus=resources["feature_buckets"],
                               sample_bucket=bucket)
                build_labels(db, Fold(days[0], DEVELOPMENT_END), fit_at=days[0])
                db.execute("""
                    CREATE OR REPLACE TEMP TABLE indexed AS
                    SELECT (row_number() OVER(ORDER BY origin, store_id, product_id) + ?) - 1 AS id,
                        * FROM features
                """, [feature_count])
                db.execute("""
                    COPY (SELECT * FROM indexed ORDER BY id)
                    TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
                """, [str(staged / f"features-{bucket}.parquet")])
                db.execute("""
                    COPY (SELECT f.id, l.origin, l.kind, l.h::UTINYINT AS h, l.label_start,
                            l.label_end, l.available_on, l.y, l.daytime_clear
                        FROM labels l JOIN indexed f USING(origin, store_id, product_id)
                        ORDER BY kind, h, id)
                    TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 32768)
                """, [str(staged / f"labels-{bucket}.parquet")])
                feature_count += db.execute("SELECT count(*) FROM indexed").fetchone()[0]
                label_count += db.execute("SELECT count(*) FROM labels").fetchone()[0]
                print(f"Prepared bucket {bucket + 1}/{resources['feature_buckets']}", flush=True)
            scales = ", ".join(
                f"avg(abs(a.sale_amount - b.sale_amount)) FILTER "
                f"(WHERE a.day < DATE '{origin}') AS scale{i}" for i, origin in enumerate(days)
            )
            db.execute(f"""
                COPY (WITH pair_info AS (
                    SELECT store_id, product_id, min(day) AS first_day, any_value(city_id) AS city,
                        any_value(management_group_id) AS management_group
                    FROM daily WHERE day < DATE '{days[-1]}' GROUP BY 1,2
                ), scales AS (
                    SELECT a.store_id, a.product_id, {scales} FROM daily a
                    JOIN daily b ON (a.store_id, a.product_id, a.day - 7) =
                        (b.store_id, b.product_id, b.day)
                    WHERE a.day >= DATE '{first}' AND a.day < DATE '{days[-1]}'
                    GROUP BY 1,2
                )
                SELECT * FROM pair_info LEFT JOIN scales USING(store_id, product_id)
                ORDER BY store_id, product_id)
                TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
            """, [str(staged / "pair-info.parquet")])
        result = {
            "configuration_id": config_id, "source_revision": source["revision"],
            "source_sha256": source["sha256"], "snapshot_id": digest(SNAPSHOT / "manifest.json"),
            "features": feature_count, "labels": label_count, "feature_columns": len(FEATURES),
            "elapsed_seconds": perf_counter() - start, "peak_bytes": peak_working_set(),
            "files": {p.name: {"sha256": digest(p), "bytes": p.stat().st_size}
                      for p in sorted(staged.glob("*.parquet"))},
        }
        save_json(staged / "manifest.json", result)
        staged.rename(FOLDS)
    return result


def number(values: np.ndarray, dtype: type = float) -> np.ndarray:
    return np.ma.asarray(values, dtype=dtype).filled(np.nan)


@dataclass
class Cases:
    ids: np.ndarray
    x: np.ndarray
    sales_history: np.ndarray
    store: np.ndarray
    product: np.ndarray
    city: np.ndarray
    group: np.ndarray
    age: np.ndarray
    scales: np.ndarray


class MarchData:
    def __init__(self, db: duckdb.DuckDBPyConnection, config: dict, config_id: str):
        self.db = db
        self.config = config
        self.manifest = json.loads((FOLDS / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["configuration_id"] != config_id:
            raise ValueError("Fold artifact configuration mismatch")
        files = {p.name for p in FOLDS.glob("*.parquet")}
        if files != self.manifest["files"].keys():
            raise ValueError("Unexpected fold artifact list")
        for name, info in self.manifest["files"].items():
            if digest(FOLDS / name) != info["sha256"]:
                raise ValueError(f"Fold artifact digest mismatch: {name}")
        for name in ("features", "labels"):
            db.read_parquet(str(FOLDS / f"{name}-*.parquet")).create_view(name)
        db.read_parquet(str(FOLDS / "pair-info.parquet")).create_view("pairs")
        rows = db.execute(f"""
            SELECT id, origin, {', '.join(FEATURES)},
                md5_number_lower(concat_ws(':', store_id, product_id, 20261129)) % ? AS bucket
            FROM features ORDER BY id
        """, [config["resources"]["tuning_train_modulus"]]).fetchnumpy()
        if not np.array_equal(rows["id"], np.arange(len(rows["id"]))):
            raise ValueError("Expected unique contiguous feature indexes")
        self.x = np.column_stack([number(rows[name], np.float32) for name in FEATURES])
        if np.isinf(self.x).any():
            raise ValueError("Infinite model features")
        self.origins = rows["origin"].astype("datetime64[D]")
        if np.isnat(self.origins).any() or self.origins.max() > np.datetime64(score_origins(config)[-1]):
            raise ValueError("Unexpected feature origin")
        self.sample = rows["bucket"] == config["resources"]["tuning_train_bucket"]

    def cases(self, origin: date) -> Cases:
        scale_col = f"scale{score_origins(self.config).index(origin)}"
        rows = self.db.execute(f"""
            SELECT id, f.store_id, f.product_id, history56, city, management_group,
                date_diff('day', first_day, origin) AS age, {scale_col} AS scale
            FROM features f JOIN pairs USING (store_id, product_id)
            WHERE origin = ? ORDER BY id
        """, [origin]).fetchnumpy()
        ids = rows["id"]
        if not np.array_equal(ids, np.flatnonzero(self.origins == np.datetime64(origin))):
            raise ValueError("Score case keys are incomplete")
        if np.any(rows["age"] < 1):
            raise ValueError("Score series requires pre-origin history")
        return Cases(ids, self.x[ids], history_matrix(rows["history56"].tolist()),
                     rows["store_id"], rows["product_id"], rows["city"],
                     rows["management_group"], rows["age"], number(rows["scale"]))

    def target(self, kind: str, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows = self.db.execute("""
            SELECT id, origin, label_start, label_end, available_on, y, daytime_clear
            FROM labels WHERE kind = ? AND h = ?
        """, [kind, horizon]).fetchnumpy()
        ids = rows["id"]
        if np.any((ids < 0) | (ids >= len(self.x))):
            raise ValueError("Label does not reference a valid feature row")
        origins = self.origins[ids]
        end = rows["label_end"].astype("datetime64[D]")
        start = rows["label_start"].astype("datetime64[D]")
        if (
            len(np.unique(ids)) != len(ids)
            or np.any(origins != rows["origin"])
            or np.any(end > np.datetime64(DEVELOPMENT_END))
            or np.any(end != origins + np.timedelta64(horizon - 1))
            or np.any(start != (origins if kind == "protection" else end))
            or np.any(end + np.timedelta64(1) != rows["available_on"])
            or not np.all(np.isfinite(rows["y"]) & (rows["y"] >= 0))
        ):
            raise ValueError("Label keys, quantities or target dates violate the contract")
        y = np.full(len(self.x), np.nan)
        available = np.full(len(y), ZERO_DATE)
        clear = np.zeros(len(y), dtype=bool)
        y[ids], available[ids], clear[ids] = rows["y"], end + np.timedelta64(1), rows["daytime_clear"]
        return y, available, clear

    def fit_rows(self, available: np.ndarray, origin: date, *, sample: bool) -> np.ndarray:
        fit = np.datetime64(origin)
        keep = (self.origins < fit) & (available <= fit)
        if sample:
            keep &= self.sample
        indexes = np.flatnonzero(keep)
        if not 0 < len(indexes) <= self.config["resources"]["max_train_rows_per_target"]:
            raise ValueError("Training row count outside the locked budget")
        return indexes
