"""Verified March-only inputs for uncertainty fitting and independent replay."""

import json
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import numpy as np
import pyarrow.parquet as pq

from demand_inventory.freshretail_forecasting import (
    DEVELOPMENT_END,
    PROTECTION_PERIODS,
    baseline_paths,
    build_features,
)
from demand_inventory.freshretail_inspection import MANIFEST, verify_file
from demand_inventory.freshretail_phase2 import peak_working_set
from demand_inventory.freshretail_phase3_data import FEATURES, digest, save_json
from demand_inventory.freshretail_reconciliation import SNAPSHOT, mount_snapshot
from demand_inventory.inventory import SCENARIOS, Scenario

CONFIG = Path("docs/phase4_development_config.json")
ROOT = Path("outputs/phase4/operational-v1")
INPUTS = ROOT / "inputs"
MODELS = Path("models/phase4/operational-v1")
BRIDGE = Path("outputs/phase3/assessment-predictions.parquet")
PERIODS = ("calibration", "policy_development", "assessment", "phase3_bridge")


def limits(config: dict, period: str) -> tuple[date, date]:
    return tuple(date.fromisoformat(x) for x in config[period])


def load_config(path: Path = CONFIG) -> tuple[dict, str]:
    config = json.loads(path.read_text(encoding="utf-8"))
    times = [limits(config, key) for key in PERIODS]
    sequential = config["sequential"]
    stress = sequential["stress"]
    declared_grid = (Scenario(**sequential["primary"]),) + tuple(
        Scenario(lead, review, stress["holding"], shortage)
        for lead, review, shortage in product(stress["lead"], stress["review"], stress["shortage"])
    )
    if (
        config["development_cutoff"] != DEVELOPMENT_END.isoformat()
        or any(not first <= last <= DEVELOPMENT_END for first, last in times)
        or any(left[1] >= right[0] for left, right in zip(times, times[1:]))
        or (times[2][1] - times[2][0]).days != 41
        or times[3][0] != date(2025, 3, 24)
        or config["information_setting"] != "operational-shared-exogenous"
        or tuple(config["protection_periods"]) != PROTECTION_PERIODS
        or config["quantile_levels"] != [.1, .5, 2 / 3, .8, .9]
        or declared_grid != SCENARIOS
        or config["newsvendor"]["ratios"] != [1, 2, 4]
        or config["newsvendor"]["overage"] != 1
    ):
        raise ValueError("Phase 4 operational development boundary or schedule is invalid")
    return config, digest(path)


def verify_files(folder: Path, config_id: str) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["configuration_id"] != config_id:
        raise ValueError(f"Configuration mismatch for {folder}")
    for name, item in manifest["files"].items():
        if digest(folder / name) != item["sha256"]:
            raise ValueError(f"Artifact digest mismatch: {name}")
    return manifest


def manifest_files(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): {"sha256": digest(p), "bytes": p.stat().st_size}
            for p in sorted(folder.rglob("*")) if p.is_file() and p.name != "manifest.json"}


def prepare(db: duckdb.DuckDBPyConnection, config: dict, config_id: str) -> dict:
    if INPUTS.exists():
        raise FileExistsError(INPUTS)
    started = perf_counter()
    source = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if source["revision"] != config["source_revision"]:
        raise ValueError("Pinned source revision mismatch")
    verify_file(Path(source["file"]), source)
    snapshot = mount_snapshot(db, SNAPSHOT, source)
    origins = []
    for period in PERIODS:
        lo, hi = limits(config, period)
        origins.extend([lo] if period == "phase3_bridge" else
                       [lo + timedelta(days=i) for i in range((hi - lo).days + 1)])
    count = 0
    with TemporaryDirectory(prefix=".input-", dir=ROOT) as scratch:
        staged = Path(scratch) / "inputs"
        staged.mkdir()
        n = config["resources"]["feature_buckets"]
        for bucket in range(n):
            build_features(db, origins, sample_modulus=n, sample_bucket=bucket)
            db.execute("COPY (SELECT * FROM features ORDER BY origin, store_id, product_id) "
                       "TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
                       [str(staged / f"features-{bucket}.parquet")])
            count += db.execute("SELECT count(*) FROM features").fetchone()[0]
            print(f"Phase 4 prepared bucket {bucket + 1}/{n}", flush=True)
        db.execute(f"""
            COPY (SELECT store_id, product_id, day, sale_amount AS y, stock_hour6_22_cnt AS flags
                  FROM daily WHERE day BETWEEN DATE '{origins[0]}' AND DATE '{DEVELOPMENT_END}'
                  ORDER BY store_id, product_id, day)
            TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
        """, [str(staged / "observed.parquet")])
        details = {
            "configuration_id": config_id, "source_sha256": source["sha256"],
            "source_revision": source["revision"], "snapshot_daily_rows": snapshot["rows"]["daily"],
            "snapshot_sha256": digest(SNAPSHOT / "manifest.json"), "feature_rows": count,
            "origins": len(origins), "files": manifest_files(staged),
            "elapsed_seconds": perf_counter() - started, "peak_bytes": peak_working_set(),
        }
        save_json(staged / "manifest.json", details)
        staged.rename(INPUTS)
    return details


def mount_inputs(db: duckdb.DuckDBPyConnection, config_id: str) -> dict:
    info = verify_files(INPUTS, config_id)
    db.read_parquet(str(INPUTS / "features-*.parquet")).create_view("issuances")
    db.read_parquet(str(INPUTS / "observed.parquet")).create_view("observed")
    count, unique, last = db.execute("""
        SELECT count(*), count(DISTINCT (store_id,product_id,origin)), max(origin) FROM issuances
    """).fetchone()
    if count != unique or count != info["feature_rows"] or last > DEVELOPMENT_END:
        raise ValueError("Daily decision features have invalid coverage")
    return info


@dataclass
class Issuances:
    store: np.ndarray
    product: np.ndarray
    origin: np.ndarray
    x: np.ndarray
    conventional: np.ndarray
    ses: np.ndarray
    empirical: np.ndarray
    observed_windows: np.ndarray


def historical_quantiles(history: np.ndarray, h: int, levels: np.ndarray):
    totals = np.lib.stride_tricks.sliding_window_view(history, h, axis=1).sum(axis=-1)
    count = np.isfinite(totals).sum(axis=1)
    ordered = np.sort(totals, axis=1)
    ranks = np.maximum(np.ceil(count[:, None] * levels).astype(int) - 1, 0)
    return np.take_along_axis(ordered, ranks, axis=1), count


def dense_history(history) -> np.ndarray:
    """Left-pad an Arrow list using offsets without Python objects per sale."""
    boundaries = history.offsets.to_numpy()
    values = history.values.to_numpy(zero_copy_only=False)
    index = boundaries[1:, None] - np.arange(56, 0, -1)
    valid = index >= boundaries[:-1, None]
    if not len(values):
        return np.full(index.shape, np.nan)
    return np.where(valid, values[index.clip(0, len(values) - 1)], np.nan)


def load_issuances(config: dict, h: int) -> Issuances:
    levels = np.array(config["quantile_levels"])
    point = config["point_candidates"]
    name = point["conventional"].get(str(h), point["conventional"]["default"])
    alpha = point["ses_alpha"].get(str(h), point["ses_alpha"]["default"])
    columns = ["store_id", "product_id", "origin", *FEATURES, "history56"]
    fragments = []
    for path in sorted(INPUTS.glob("features-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=columns):
            def array(name):
                return batch.column(name).to_numpy(zero_copy_only=False)

            x = np.column_stack([array(name).astype(np.float32) for name in FEATURES])
            if np.isinf(x).any():
                raise ValueError("Infinite issuance feature")
            history = dense_history(batch.column("history56"))
            paths = baseline_paths(history, x[:, -1], alpha=alpha)
            empirical, windows = historical_quantiles(history, h, levels)
            fragments.append(Issuances(
                array("store_id"), array("product_id"), array("origin").astype("datetime64[D]"),
                x, paths[name][:, :h].sum(axis=1), paths["ses"][:, :h].sum(axis=1),
                empirical, windows,
            ))
    cases = Issuances(*(np.concatenate([getattr(chunk, key) for chunk in fragments])
                        for key in Issuances.__annotations__))
    order = np.lexsort((cases.product, cases.store, cases.origin))
    return Issuances(*(getattr(cases, key)[order] for key in Issuances.__annotations__))


def series_keys(store: np.ndarray, product: np.ndarray) -> np.ndarray:
    """Pack the verified small release IDs for numeric date-key search."""
    if (np.any((product < 0) | (product >= (1 << 20))) or
            np.any((store < 0) | (store >= (1 << 20)))):
        raise ValueError("Store and product identifiers exceed the numeric key domain")
    return store.astype(np.int64) * (1 << 20) + product


def targets_for_keys(store: np.ndarray, product: np.ndarray, origin: np.ndarray,
                     horizon: int) -> tuple[np.ndarray, np.ndarray]:
    if horizon not in PROTECTION_PERIODS:
        raise ValueError("Unknown cumulative horizon")
    table = pq.read_table(INPUTS / "observed.parquet")

    def column(name):
        return table[name].to_numpy(zero_copy_only=False)

    def keys(store, product, days):
        ordinal = days.astype("datetime64[D]").astype(np.int64)
        if np.any((ordinal < 0) | (ordinal >= (1 << 20) - 7)):
            raise ValueError("Date exceeds the numeric key domain")
        return series_keys(store, product) * (1 << 20) + ordinal

    source = keys(column("store_id"), column("product_id"), column("day"))
    if np.any(np.diff(source) <= 0):
        raise ValueError("Independent observations must be sorted and unique")
    expected = keys(store, product, origin)
    first = np.searchsorted(source, expected)
    end = first + horizon - 1
    valid = ((end < len(source)) & (source[first.clip(max=len(source) - 1)] == expected)
             & (source[end.clip(max=len(source) - 1)] == expected + horizon - 1))
    y = np.full(len(expected), np.nan)
    clear = np.zeros(len(y), dtype=bool)
    normalized, flags = column("y"), column("flags")
    starts = first[valid]
    totals = np.zeros(len(starts))
    daytime_clear = np.ones(len(starts), dtype=bool)
    for offset in range(horizon):
        totals += normalized[starts + offset]
        daytime_clear &= flags[starts + offset] == 0
    y[valid], clear[valid] = totals, daytime_clear
    return y, clear


def period_mask(issues: Issuances, config: dict, period: str, h: int = 1) -> np.ndarray:
    first, last = limits(config, period)
    return ((issues.origin >= np.datetime64(first)) &
            (issues.origin + np.timedelta64(h - 1, "D") <= np.datetime64(last)))
