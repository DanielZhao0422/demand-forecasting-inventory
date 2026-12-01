"""Matched loss and descriptive forecast diagnostics on the observed sales proxy."""

import numpy as np

from demand_inventory.forecast_metrics import point_scores
from demand_inventory.freshretail_forecasting import PLAIN_FEATURES, STOCK_FEATURES
from demand_inventory.inventory import newsvendor


def error_profile(y: np.ndarray, pred: np.ndarray) -> dict:
    error = pred - y
    return {
        "mean_error": float(error.mean()),
        "under_share": float(np.mean(error < 0)),
        "over_share": float(np.mean(error > 0)),
        "error_quantiles_01_10_50_90_99": np.quantile(error, [.01, .10, .5, .9, .99]).tolist(),
        "absolute_error_p99": float(np.quantile(np.abs(error), .99)),
        "zero_forecast_share": float(np.mean(pred == 0)),
        "under_share_highest_sales_decile": float(np.mean(error[y >= np.quantile(y, .9)] < 0)),
    }


def decision_profile(y: np.ndarray, pred: np.ndarray) -> dict:
    output = {}
    for ratio in (1, 2, 4):
        scores = newsvendor(y, pred, 1, ratio)
        losses = np.maximum(pred - y, 0) + ratio * np.maximum(y - pred, 0)
        k = max(1, len(losses) // 100)
        top = np.partition(losses, -k)[-k:]
        output[str(ratio)] = scores | {
            "mean_overage_penalty": scores["mean_excess"],
            "mean_underage_penalty": ratio * scores["mean_lost"],
            "worst_one_percent_loss_share": float(top.sum() / losses.sum())
            if losses.sum() else None,
        }
    return output


def segment_masks(cases, config: dict) -> dict[str, np.ndarray]:
    indexes = {name: i for i, name in enumerate(PLAIN_FEATURES + STOCK_FEATURES)}
    groups = {}
    for key, thresholds in config["diagnostic_segments"].items():
        values = cases.age if key == "age_days" else cases.x[:, indexes[key]]
        low, high = thresholds
        groups[f"{key}:low"] = np.isfinite(values) & (values < low)
        groups[f"{key}:middle"] = (values >= low) & (values < high)
        groups[f"{key}:high"] = np.isfinite(values) & (values >= high)
    for key, values in (("city", cases.city), ("management_group", cases.group)):
        types, counts = np.unique(values, return_counts=True)
        # Largest groups according to the as-of eligible roster.
        order = np.lexsort((types, -counts))[:4]
        for value in types[order]:
            groups[f"{key}:{value}"] = values == value
        groups[f"{key}:other"] = ~np.isin(values, types[order])
    return groups


def diagnose(
    y: np.ndarray, pred: np.ndarray, clear: np.ndarray, cases, groups: dict,
    *, decision: bool,
) -> dict:
    support = np.isfinite(y)
    if pred.shape != y.shape or not np.all(np.isfinite(pred) & (pred >= 0)):
        raise ValueError("All eligible cases must receive a finite nonnegative point prediction")
    populations = {"all": support, "daytime_clear": support & clear}
    populations.update({name: support & mask for name, mask in groups.items()})
    output = {"eligible": len(y), "observed": int(support.sum()), "missing_predictions": 0}
    for name, keep in populations.items():
        if not np.any(keep):
            continue
        actual, prediction = y[keep], pred[keep]
        result = point_scores(actual, prediction, cases.ids[keep], cases.scales[keep])
        result.update(error_profile(actual, prediction))
        if decision:
            result["newsvendor"] = decision_profile(actual, prediction)
        output[name] = result
    return output
