"""Chronological empirical calibration and distribution scoring."""

from datetime import date

import numpy as np

RESIDUAL_METHODS = ("pooled_additive", "volume_scaled_pooled", "volume_scaled_grouped")


def check_levels(levels: np.ndarray) -> None:
    if levels.ndim != 1 or not len(levels) or not (
        np.all((levels > 0) & (levels < 1)) and np.all(np.diff(levels) > 0)
    ):
        raise ValueError("Quantile levels must be strictly increasing within (0, 1)")


def critical_fractile(overage: float, shortage: float) -> float:
    if not all(np.isfinite(x) and x > 0 for x in (overage, shortage)):
        raise ValueError("Scenario penalties must be finite and positive")
    return shortage / (shortage + overage)


def rearrange(q: np.ndarray) -> np.ndarray:
    if q.ndim != 2 or not np.isfinite(q).all():
        raise ValueError("Invalid raw quantiles")
    return np.maximum(np.sort(q, axis=1), 0)


def crossing(q: np.ndarray) -> dict:
    adjacent = np.maximum(q[:, :-1] - q[:, 1:], 0)
    occurs = np.any(adjacent > 0, axis=1)
    return {
        "cases": len(q), "crossing_cases": int(occurs.sum()),
        "crossing_rate": float(occurs.mean()), "max_adjacent_inversion": float(adjacent.max()),
        "mean_sum_inversion_when_crossed": float(adjacent[occurs].sum(axis=1).mean())
        if occurs.any() else 0.0,
        "negative_entries": int((q < 0).sum()),
    }


def distribution_scores(y: np.ndarray, q: np.ndarray, levels: np.ndarray,
                        series: np.ndarray | None = None) -> dict:
    check_levels(levels)
    if q.shape != (len(y), len(levels)) or not len(y) or not (
        np.all(np.isfinite(y) & (y >= 0)) and np.isfinite(q).all()
    ):
        raise ValueError("Expected matched nonempty finite quantiles and observed outcomes")
    d = y[:, None] - q
    losses = np.maximum(levels * d, (levels - 1) * d)
    below = (d < 0).mean(axis=0)
    at = (d <= 0).mean(axis=0)
    distance = np.maximum(np.maximum(below - levels, levels - at), 0)
    result = {
        "cases": len(y), "mean_pinball": float(losses.mean()),
        "level_pinball": losses.mean(axis=0).tolist(), "fraction_below": below.tolist(),
        "fraction_at_or_below": at.tolist(), "mean_calibration_gap": float(distance.mean()),
        **crossing(q),
    }
    if series is not None:
        _, group = np.unique(series, return_inverse=True)
        result["series_equal_pinball"] = float(np.mean(
            np.bincount(group, weights=losses.mean(axis=1)) / np.bincount(group),
        ))
        result["series"] = len(np.unique(group))
    lo, hi = q[:, 0], q[:, -1]
    if np.isclose(levels[0], 1 - levels[-1]) and np.all(lo <= hi):
        width = hi - lo
        multiplier = 1 / levels[0]
        result.update({
            "interval_coverage": float(((lo <= y) & (y <= hi)).mean()),
            "interval_width": float(width.mean()),
            "interval_score": float(np.mean(width + multiplier * (
                np.maximum(lo - y, 0) + np.maximum(y - hi, 0)
            ))),
        })
    return result


def residual_fit(y: np.ndarray, point: np.ndarray, volume: np.ndarray, origins: np.ndarray,
                 fit_on: date, calibration: tuple[date, date], horizon: int,
                 levels: np.ndarray, config: dict) -> dict:
    check_levels(levels)
    start, end = map(np.datetime64, calibration)
    if horizon < 1 or not np.datetime64(fit_on) <= start or not np.all(
        (origins >= start) & (origins + np.timedelta64(horizon - 1, "D") <= end)
    ):
        raise ValueError("Calibration requires chronological out-of-sample complete windows")
    if not len(y) or not all(a.shape == y.shape for a in (point, volume, origins)) or not all(
        np.all(np.isfinite(a) & (a >= 0)) for a in (y, point, volume)
    ):
        raise ValueError("Residual inputs differ in alignment or contain invalid quantities")
    delta = y - point
    divisor = horizon * np.maximum(volume, config["scale_floor"])
    scaled = delta / divisor
    bucket = np.digitize(volume, config["volume_cutoffs"])
    raw = np.quantile(delta, levels, method="inverted_cdf").tolist()
    common = np.quantile(scaled, levels, method="inverted_cdf").tolist()
    groups = {}
    counts = {}
    for i in range(len(config["volume_cutoffs"]) + 1):
        keep = bucket == i
        cases, dates = int(keep.sum()), len(np.unique(origins[keep]))
        counts[str(i)] = {"cases": cases, "dates": dates}
        if cases >= config["minimum_group_cases"] and dates >= config["minimum_group_dates"]:
            groups[str(i)] = np.quantile(scaled[keep], levels, method="inverted_cdf").tolist()
    return {
        "fit_on": fit_on.isoformat(), "calibration": [str(start), str(end)],
        "residual_count": len(y), "latest_label_end": str(
            (origins + np.timedelta64(horizon - 1, "D")).max(),
        ),
        "horizon": horizon, "levels": levels.tolist(), "raw": raw, "scaled": common,
        "groups": groups, "group_counts": counts, "scale_floor": config["scale_floor"],
        "volume_cutoffs": config["volume_cutoffs"],
    }


def residual_predict(artifact: dict, method: str, point: np.ndarray,
                     volume: np.ndarray, horizon: int) -> np.ndarray:
    if horizon != artifact["horizon"] or point.shape != volume.shape:
        raise ValueError("Residual horizon or prediction arrays are incompatible")
    if method == "pooled_additive":
        return np.maximum(point[:, None] + artifact["raw"], 0)
    if method not in RESIDUAL_METHODS:
        raise ValueError(f"Unknown residual method {method}")
    offsets = np.broadcast_to(artifact["scaled"], (len(point), len(artifact["levels"]))).copy()
    if method == "volume_scaled_grouped":
        bucket = np.digitize(volume, artifact["volume_cutoffs"])
        for key, values in artifact["groups"].items():
            offsets[bucket == int(key)] = values
    scale = horizon * np.maximum(volume, artifact["scale_floor"])
    return np.maximum(point[:, None] + scale[:, None] * offsets, 0)
