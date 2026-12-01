"""Scoring on matched nonnegative sales-proxy outcomes."""

import numpy as np


def matched(y: np.ndarray, prediction: np.ndarray) -> None:
    if y.shape != prediction.shape or not y.size:
        raise ValueError("Matched nonempty arrays are required")
    for values in (y, prediction):
        if not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError("Outcomes and predictions must be finite and nonnegative")


def point_scores(
    y: np.ndarray, prediction: np.ndarray, series: np.ndarray, scale: np.ndarray,
) -> dict:
    matched(y, prediction)
    if y.ndim != 1 or series.shape != y.shape or scale.shape != y.shape:
        raise ValueError("Expected matched case-level series and training scales")
    if np.any(np.isinf(scale) | (scale < 0)):
        raise ValueError("Training scales must be nonnegative or missing")
    errors = prediction - y
    absolute = np.abs(errors)
    observed = float(y.sum())
    _, group = np.unique(series, return_inverse=True)
    counts = np.bincount(group)
    positive = scale > 0
    scaled_counts = np.bincount(group[positive], minlength=len(counts))
    scaled_totals = np.bincount(
        group[positive], weights=absolute[positive] / scale[positive], minlength=len(counts),
    )
    valid = scaled_counts > 0
    return {
        "cases": len(y), "series": len(counts), "observed": observed,
        "wape": float(absolute.sum() / observed) if observed else None,
        "wpe": float(errors.sum() / observed) if observed else None,
        "mae": float(absolute.mean()),
        "mse": float(np.mean(errors**2)),
        "series_equal_mae": float(np.mean(np.bincount(group, weights=absolute) / counts)),
        "series_equal_mase7": float(np.mean(scaled_totals[valid] / scaled_counts[valid]))
        if valid.any() else None,
        "positive_scale_cases": int(positive.sum()),
        "zero_scale_cases": int((scale == 0).sum()),
        "missing_scale_cases": int(np.isnan(scale).sum()),
    }


def pinball(y: np.ndarray, prediction: np.ndarray, level: float) -> np.ndarray:
    matched(y, prediction)
    if not 0 < level < 1:
        raise ValueError("Quantile level must be in (0, 1)")
    error = y - prediction
    return np.maximum(level * error, (level - 1) * error)


def interval_scores(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict:
    matched(y, lower)
    matched(y, upper)
    if np.any(lower > upper):
        raise ValueError("Crossed quantile intervals")
    return {
        "coverage": float(np.mean((lower <= y) & (y <= upper))),
        "mean_width": float(np.mean(upper - lower)),
    }
