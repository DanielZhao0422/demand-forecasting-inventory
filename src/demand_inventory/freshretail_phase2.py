"""Run the March-only reconciliation, forecast pilot and decision diagnostics."""

import argparse
import ctypes
import hashlib
import json
import os
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import duckdb
import numpy as np

from demand_inventory.forecast_metrics import interval_scores, pinball, point_scores
from demand_inventory.freshretail_forecasting import (
    PILOT_FOLD,
    PLAIN_FEATURES,
    PROTECTION_PERIODS,
    STOCK_FEATURES,
    baseline_paths,
    build_features,
    build_labels,
)
from demand_inventory.freshretail_inspection import MANIFEST
from demand_inventory.freshretail_reconciliation import SNAPSHOT, mount_snapshot, reconcile
from demand_inventory.inventory import SCENARIOS, Ledger, newsvendor, replay, replay_scores

OUTPUT = Path("outputs/phase2")
PILOT_MODULUS = 8


def peak_working_set() -> int | None:
    if os.name != "nt":
        return None
    counters = ctypes.create_string_buffer(8 + 8 * ctypes.sizeof(ctypes.c_size_t))
    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = ctypes.c_void_p
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(process()), counters, len(counters),
    )
    if not ok:
        raise OSError("Could not read peak process working set")
    return ctypes.c_size_t.from_buffer(counters, 8).value


def ridge(train: np.ndarray, y: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Fixed global ridge with fit-only standardization and missing indicators."""
    finite = np.isfinite(train)
    observed = finite.sum(axis=0)
    mean = np.divide(np.nansum(train, axis=0), observed, out=np.zeros(train.shape[1]),
                     where=observed > 0)
    centered = np.where(finite, train - mean, 0)
    scale = np.sqrt(np.mean(centered**2, axis=0))
    scale[scale == 0] = 1
    missing_rate = 1 - finite.mean(axis=0)
    x = np.column_stack((centered / scale, ~finite - missing_rate))
    score_finite = np.isfinite(score)
    z = np.column_stack((np.where(score_finite, (score - mean) / scale, 0),
                         ~score_finite - missing_rate))
    intercept = float(y.mean())
    gram = x.T @ x
    gram.flat[::gram.shape[0] + 1] += 0.01 * len(y)
    coefficients = np.linalg.solve(gram, x.T @ (y - intercept))
    return np.maximum(intercept + z @ coefficients, 0)


def history_matrix(rows: list) -> np.ndarray:
    result = np.full((len(rows), 56), np.nan)
    for i, values in enumerate(rows):
        if values is not None and len(values):
            result[i, -len(values):] = values
    return result


def build_pilot_fold(db: duckdb.DuckDBPyConnection) -> tuple[list[date], dict]:
    fold = PILOT_FOLD
    origins = [fold.start - timedelta(weeks=w) for w in range(52, -1, -1)]
    started = perf_counter()
    build_features(db, origins, sample_modulus=PILOT_MODULUS)
    feature_seconds = perf_counter() - started
    started = perf_counter()
    build_labels(db, fold, fit_at=fold.start)
    label_seconds = perf_counter() - started
    return origins, {
        "fold": {k: v.isoformat() for k, v in asdict(fold).items()},
        "sample_modulus": PILOT_MODULUS, "training_origins": len(origins) - 1,
        "features_seconds": feature_seconds, "labels_seconds": label_seconds,
    }


def forecast_pilot(db: duckdb.DuckDBPyConnection) -> dict:
    fold = PILOT_FOLD
    origins, timing = build_pilot_fold(db)
    started = perf_counter()
    db.execute("""
        CREATE TEMP TABLE scales AS
        SELECT a.store_id, a.product_id, avg(abs(a.sale_amount-b.sale_amount)) AS scale
        FROM daily a JOIN daily b ON (a.store_id, a.product_id, a.day - 7) =
            (b.store_id, b.product_id, b.day)
        SEMI JOIN (SELECT DISTINCT store_id, product_id FROM features) f
            ON (a.store_id, a.product_id) = (f.store_id, f.product_id)
        WHERE a.day >= ? AND a.day < ? GROUP BY 1,2
    """, [origins[0] - timedelta(days=56), fold.start])
    scale_seconds = perf_counter() - started
    columns = ", ".join(f"f.{c}" for c in PLAIN_FEATURES + STOCK_FEATURES)
    results = {}
    for kind, horizons in (("day", range(1, 8)), ("protection", PROTECTION_PERIODS)):
        for h in horizons:
            label = f"{kind}_{h}"
            query = """
                FROM labels l JOIN features f USING(store_id, product_id, origin)
                WHERE l.kind = ? AND h = ?
            """
            train = db.execute(f"""
                SELECT l.y, {columns} {query} AND split = 'fit'
                ORDER BY origin, store_id, product_id
            """, [kind, h]).fetchnumpy()
            rows = db.execute(f"""
                SELECT l.store_id, l.product_id, l.y, l.daytime_clear, s.scale, f.history56,
                    {columns}
                FROM labels l JOIN features f USING(store_id, product_id, origin)
                LEFT JOIN scales s USING(store_id, product_id)
                WHERE l.kind = ? AND h = ? AND split = 'score'
                ORDER BY origin, store_id, product_id
            """, [kind, h]).fetchnumpy()
            history = history_matrix(rows["history56"].tolist())
            clear_mean = np.ma.asarray(rows["clear_mean28"], dtype=float).filled(np.nan)
            paths = baseline_paths(history, clear_mean)
            y = rows["y"]
            clear = rows["daytime_clear"]
            series = np.unique(np.column_stack((rows["store_id"], rows["product_id"])),
                               axis=0, return_inverse=True)[1]
            scale = np.ma.asarray(rows["scale"], dtype=float).filled(np.nan)
            predicted = {
                name: path[:, h - 1] if kind == "day" else path[:, :h].sum(axis=1)
                for name, path in paths.items()
            }
            fit_seconds = {}
            for arm, features in (
                ("ridge_plain", PLAIN_FEATURES), ("ridge_stock", PLAIN_FEATURES + STOCK_FEATURES),
            ):
                train_x, score_x = (
                    np.column_stack([np.ma.asarray(tbl[c], dtype=float).filled(np.nan)
                                     for c in features])
                    for tbl in (train, rows)
                )
                started = perf_counter()
                predicted[arm] = ridge(train_x, train["y"], score_x)
                fit_seconds[arm] = perf_counter() - started
            entry = {
                "fit_rows": len(train["y"]), "score_rows": len(y),
                "fit_predict_seconds": fit_seconds,
                "all": {name: point_scores(y, pred, series, scale)
                        for name, pred in predicted.items()},
                "daytime_clear": {name: point_scores(y[clear], pred[clear], series[clear],
                                                   scale[clear])
                                  for name, pred in predicted.items()} if clear.any() else {},
            }
            if kind == "protection" and h in (1, 3, 7):
                quantiles = {level: empirical_totals(history, h, level) for level in (
                    0.1, 0.5, 2 / 3, 0.8, 0.9,
                )}
                entry["empirical_quantiles"] = {
                    "pinball": {str(level): float(pinball(y, q, level).mean())
                                for level, q in quantiles.items()},
                    "calibration": {str(level): float(np.mean(y <= q))
                                    for level, q in quantiles.items()},
                    "central_80_interval": interval_scores(y, quantiles[0.1], quantiles[0.9]),
                }
                entry["unbuffered_newsvendor"] = {
                    str(ratio): {
                        name: newsvendor(y, pred, 1, ratio) for name, pred in (
                            predicted | {"empirical_quantile": quantiles[ratio / (ratio + 1)]}
                        ).items()
                    }
                    for ratio in (1, 2, 4)
                }
            results[label] = entry
    return {
        **timing,
        "scales_seconds": scale_seconds, "targets": results,
    }


def empirical_totals(history: np.ndarray, horizon: int, level: float) -> np.ndarray:
    trailing = np.lib.stride_tricks.sliding_window_view(history, horizon, axis=1).sum(axis=-1)
    count = np.isfinite(trailing).sum(axis=1)
    rank = np.maximum(np.ceil(count * level).astype(int) - 1, 0)
    chosen = np.sort(trailing, axis=1)[np.arange(len(history)), rank]
    return np.where(count > 0, chosen, horizon * np.nanmean(history[:, -28:], axis=1))


def verify_ledger(
    ledger: Ledger, demand: np.ndarray, lead: int, incoming: np.ndarray | None,
) -> None:
    """Check daily state and signed order-arrival accounting against a shifted ledger."""
    arrivals = np.zeros_like(demand)
    if incoming is not None:
        arrivals[:, :incoming.shape[1]] = incoming
    if lead:
        arrivals[:, lead:] += ledger.orders[:, :-lead]
        terminal = ledger.orders[:, -lead:]
    else:
        arrivals += ledger.orders
        terminal = np.zeros((len(demand), 1))
    checks = (
        (ledger.fulfilled + ledger.lost, demand),
        (ledger.opening + ledger.receipts, ledger.closing + ledger.fulfilled),
        (ledger.opening[:, 1:], ledger.closing[:, :-1]),
        (ledger.receipts, arrivals),
        (ledger.terminal_pipeline, terminal),
    )
    if not all(np.allclose(a, b, rtol=0, atol=1e-10) for a, b in checks):
        raise ValueError("Replay conservation or order-arrival check failed")


def replay_pilot(db: duckdb.DuckDBPyConnection) -> dict:
    first = date(2025, 2, 17)
    origins = [first + timedelta(days=i) for i in range(42)]
    build_features(db, origins, sample_modulus=PILOT_MODULUS)
    db.execute("""
        CREATE TEMP TABLE roster AS
        SELECT store_id, product_id, mean28 AS prior
        FROM features WHERE origin = ? AND n28 = 28
    """, [first])
    result = db.execute("""
        WITH complete AS (
            SELECT store_id, product_id FROM daily
            SEMI JOIN roster USING(store_id, product_id)
            WHERE day BETWEEN ? AND ? GROUP BY 1,2 HAVING count(*) = 42
        )
        SELECT f.store_id, f.product_id, f.origin, d.sale_amount,
            f.history56, f.clear_mean28, r.prior
        FROM features f JOIN complete USING(store_id, product_id)
        JOIN roster r USING(store_id, product_id)
        JOIN daily d ON (f.store_id, f.product_id, f.origin) = (d.store_id, d.product_id, d.day)
        ORDER BY f.store_id, f.product_id, f.origin
    """, [first, origins[-1]]).fetchnumpy()
    days = len(origins)
    demand = result["sale_amount"].reshape(-1, days)
    if not len(demand) or not np.all(
        result["origin"].reshape(-1, days) == np.array(origins, dtype="datetime64[D]"),
    ):
        raise ValueError("Replay needs a verified complete chronological trajectory per series")
    prior = result["prior"][::days]
    demand.flags.writeable = False
    digest = hashlib.sha256()
    for key in ("store_id", "product_id"):
        digest.update(result[key][::days].astype("<i8").tobytes())
    digest.update("|".join(map(date.isoformat, origins)).encode("ascii"))
    digest.update(demand.astype("<f8").tobytes())
    history = history_matrix(result["history56"].tolist())
    clear_mean = np.ma.asarray(result["clear_mean28"], dtype=float).filled(np.nan)
    paths = baseline_paths(history, clear_mean)
    records = []
    for scenario in SCENARIOS:
        h = scenario.protection
        tau = scenario.shortage / (scenario.shortage + scenario.holding)
        plans = {
            "static_base_stock": np.broadcast_to(prior[:, None] * h, demand.shape),
            "constant_order": np.broadcast_to(prior[:, None] * scenario.review, demand.shape),
            "recent_point": paths["mean28"][:, :h].sum(axis=1).reshape(demand.shape),
            "seasonal_point": paths["weekday"][:, :h].sum(axis=1).reshape(demand.shape),
            "empirical_quantile": empirical_totals(history, h, tau).reshape(demand.shape),
        }
        results = {}
        for name, plan in plans.items():
            method = "constant" if name == "constant_order" else "order_up_to"
            ledger = replay(demand, plan, 2 * prior, scenario, rule=method)
            verify_ledger(ledger, demand, scenario.lead, None)
            results[name] = replay_scores(ledger, scenario, 7)
        if scenario == SCENARIOS[0]:
            for name, initial, incoming, runoff in (
                ("empty_start", np.zeros_like(prior), None, 0),
                ("incoming_day_1", 2 * prior, prior[:, None], 0),
                ("last_3_days_runoff", 2 * prior, None, 3),
            ):
                book = replay(demand, plans["seasonal_point"], initial, scenario,
                              incoming=incoming, runoff=runoff)
                verify_ledger(book, demand, scenario.lead, incoming)
                results[name] = replay_scores(book, scenario, 7)
        records.append({"scenario": asdict(scenario), "policies": results})
    return {
        "first_day": first.isoformat(), "last_day": origins[-1].isoformat(),
        "eligible": db.execute("SELECT count(*) FROM roster").fetchone()[0],
        "complete": len(demand), "trajectory_sha256": digest.hexdigest(), "scenarios": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reconcile", "datasets", "forecast", "replay"))
    args = parser.parse_args()
    source = json.loads(MANIFEST.read_text(encoding="utf-8"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with TemporaryDirectory(prefix=".working-", dir=OUTPUT) as workspace:
        with duckdb.connect(config={
            "threads": 4, "memory_limit": "2GB", "temp_directory": workspace,
        }) as db:
            metadata = mount_snapshot(db, SNAPSHOT, source)
            if args.stage == "reconcile":
                result = reconcile(db, SNAPSHOT, source, metadata)
            elif args.stage == "datasets":
                destination = OUTPUT / "march-pilot-datasets"
                if destination.exists():
                    parser.exit(1, f"Dataset directory already exists: {destination}\n")
                _, result = build_pilot_fold(db)
                dataset = Path(workspace) / "dataset"
                dataset.mkdir()
                result["files"] = {}
                for name, sort in (
                    ("features", "origin, store_id, product_id"),
                    ("labels", "origin, store_id, product_id, kind, h"),
                ):
                    parquet = dataset / f"{name}.parquet"
                    db.execute(f"COPY (SELECT * FROM {name} ORDER BY {sort}) "
                               "TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(parquet)])
                    with parquet.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    result["files"][parquet.name] = {
                        "sha256": digest,
                        "rows": db.execute(f"SELECT count(*) FROM {name}").fetchone()[0],
                    }
            elif args.stage == "forecast":
                result = forecast_pilot(db)
            else:
                result = replay_pilot(db)
        result["elapsed_seconds"] = perf_counter() - started
        result["peak_working_set_bytes"] = peak_working_set()
        result["source_sha256"] = metadata["source_sha256"]
        result["snapshot_manifest_sha256"] = hashlib.sha256(
            (SNAPSHOT / "manifest.json").read_bytes(),
        ).hexdigest()
        if args.stage == "datasets":
            staged = dataset / "manifest.json"
        else:
            destination = OUTPUT / f"{args.stage}.json"
            staged = Path(workspace) / "result.json"
        staged.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.stage == "datasets":
            dataset.rename(destination)
        else:
            staged.replace(destination)
    print(destination)


if __name__ == "__main__":
    main()
