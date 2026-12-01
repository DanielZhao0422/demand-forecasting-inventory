"""Reproduce the original Phase 2 newsvendor comparison with matched diagnostics."""

import json
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np

from demand_inventory.forecast_diagnostics import diagnose, segment_masks
from demand_inventory.freshretail_forecasting import PLAIN_FEATURES, STOCK_FEATURES, baseline_paths
from demand_inventory.freshretail_inspection import MANIFEST
from demand_inventory.freshretail_phase2 import build_pilot_fold, history_matrix, ridge
from demand_inventory.freshretail_phase3_data import number
from demand_inventory.freshretail_reconciliation import SNAPSHOT, mount_snapshot

ORIGINAL = Path("outputs/phase2/forecast.json")


def reproduce(db: duckdb.DuckDBPyConnection, config: dict, config_id: str) -> dict:
    source = json.loads(MANIFEST.read_text(encoding="utf-8"))
    mount_snapshot(db, SNAPSHOT, source)
    build_pilot_fold(db)
    fields = ", ".join(f"f.{n}" for n in PLAIN_FEATURES + STOCK_FEATURES)
    inputs = PLAIN_FEATURES + STOCK_FEATURES
    cases = None
    results = {}
    predictions = {}
    daily = {"ridge_plain": [], "ridge_stock": []}
    for kind, h in (("day", 1), ("day", 2), ("day", 3), ("protection", 3)):
        train = db.execute(f"""
            SELECT l.y, {fields} FROM labels l
            JOIN features f USING (origin, store_id, product_id)
            WHERE kind = ? AND h = ? AND split = 'fit' ORDER BY origin, store_id, product_id
        """, [kind, h]).fetchnumpy()
        score = db.execute(f"""
            SELECT l.store_id, l.product_id, l.y, l.daytime_clear, f.history56,
                 p.city_id, p.management_group_id, p.age, {fields}
            FROM labels l JOIN features f USING (origin, store_id, product_id)
            JOIN (
                SELECT store_id, product_id, any_value(city_id) AS city_id,
                     any_value(management_group_id) AS management_group_id,
                     date_diff('day', min(day), DATE '2025-03-24') AS age
                FROM daily WHERE day < DATE '2025-03-24' GROUP BY 1,2
            ) p USING(store_id, product_id)
            WHERE kind = ? AND h = ? AND split = 'score' ORDER BY origin, store_id, product_id
        """, [kind, h]).fetchnumpy()
        x = np.column_stack([number(score[n]) for n in inputs])
        train_x = np.column_stack([number(train[n]) for n in inputs])
        for name, width in (("ridge_plain", len(PLAIN_FEATURES)), ("ridge_stock", len(inputs))):
            pred = ridge(train_x[:, :width], train["y"], x[:, :width])
            if kind == "day":
                keys = list(zip(score["store_id"].tolist(), score["product_id"].tolist(), strict=True))
                daily[name].append(dict(zip(keys, pred, strict=True)))
            else:
                predictions[name] = pred
        if kind == "protection":
            cases = SimpleNamespace(
                ids=np.arange(len(x)), x=x, city=score["city_id"], group=score["management_group_id"],
                age=score["age"], scales=np.full(len(x), np.nan),
            )
            actual = score["y"]
            clear = score["daytime_clear"]
            paths = baseline_paths(history_matrix(score["history56"].tolist()), x[:, -1])
            predictions["mean7"] = paths["mean7"][:, :h].sum(axis=1)
            keys = list(zip(score["store_id"].tolist(), score["product_id"].tolist(), strict=True))
            predictions |= {
                f"{name}_sum_daily": np.array([sum(day[key] for day in path) for key in keys])
                for name, path in daily.items()
            }
            groups = segment_masks(cases, config)
            results = {name: diagnose(actual, pred, clear, cases, groups, decision=True)
                       for name, pred in predictions.items()}
    published = json.loads(ORIGINAL.read_text(encoding="utf-8"))["targets"]["protection_3"]
    for name in ("mean7", "ridge_plain", "ridge_stock"):
        current = results[name]["all"]
        if (current["cases"] != published["all"][name]["cases"]
                or not np.isclose(current["wape"], published["all"][name]["wape"], rtol=0, atol=1e-10)
                or not np.isclose(current["newsvendor"]["4"]["mean_loss"],
                                  published["unbuffered_newsvendor"]["4"][name]["mean_loss"],
                                  rtol=0, atol=1e-10)):
            raise ValueError("Original Phase 2 newsvendor comparison did not reproduce")
    relative = {}
    mean_pred = predictions["mean7"]
    for name, pred in predictions.items():
        if name == "mean7":
            continue
        loss_shift = np.maximum(pred - actual, 0) + 4 * np.maximum(actual - pred, 0) - (
            np.maximum(mean_pred - actual, 0) + 4 * np.maximum(actual - mean_pred, 0)
        )
        lower_error = np.abs(pred - actual) < np.abs(mean_pred - actual)
        worst = np.argsort(loss_shift)[-max(1, len(actual) // 100):]
        relative[name] = {
            "lower_absolute_error_higher_loss_cases": int(np.sum(lower_error & (loss_shift > 0))),
            "highest_increase_one_percent_contribution": float(loss_shift[worst].sum() / len(actual)),
            "mean_paired_loss_increase": float(loss_shift.mean()),
        }
    return {
        "configuration_id": config_id, "reference_artifact": ORIGINAL.as_posix(),
        "original_reproduced": True, "origin": "2025-03-24", "target": "protection_3",
        "cases": len(cases.ids), "results": results, "paired_differences": relative,
    }
