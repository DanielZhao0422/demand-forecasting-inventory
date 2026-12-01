"""Regularized linear and boosted point forecasters with local serialization."""

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from demand_inventory.freshretail_phase3_data import digest, save_json


@dataclass
class Ridge:
    mean: np.ndarray
    scale: np.ndarray
    missing_rate: np.ndarray
    coefficients: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, features: np.ndarray, y: np.ndarray, penalty: float) -> "Ridge":
        observed = np.isfinite(features)
        count = observed.sum(axis=0)
        total = np.sum(features, axis=0, where=observed, dtype=np.float64)
        mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        centered = np.where(observed, features - mean, 0)
        scale = np.sqrt(np.mean(centered**2, axis=0))
        scale[scale == 0] = 1
        missing_rate = 1 - observed.mean(axis=0)
        x = np.column_stack((centered / scale, ~observed - missing_rate))
        gram = x.T @ x
        gram.flat[::gram.shape[0] + 1] += penalty * len(y)
        intercept = float(y.mean())
        coefficients = np.linalg.solve(gram, x.T @ (y - intercept))
        return cls(mean, scale, missing_rate, coefficients, intercept)

    def predict(self, features: np.ndarray) -> np.ndarray:
        observed = np.isfinite(features)
        x = np.column_stack((
            np.where(observed, (features - self.mean) / self.scale, 0),
            ~observed - self.missing_rate,
        ))
        return self.intercept + x @ self.coefficients

    def write(self, path: Path) -> None:
        save_json(path, {name: np.asarray(values).tolist() for name, values in vars(self).items()})

    @classmethod
    def read(cls, path: Path) -> "Ridge":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(*(np.asarray(data[name], dtype=float) for name in (
            "mean", "scale", "missing_rate", "coefficients",
        )), float(data["intercept"]))


def train(
    algorithm: str, features: np.ndarray, y: np.ndarray, names: tuple[str, ...],
    candidate: dict, fixed: dict,
) -> Ridge | lgb.Booster:
    if (features.ndim != 2 or features.shape != (len(y), len(names)) or not len(y)
            or np.isinf(features).any() or not np.all(np.isfinite(y) & (y >= 0))):
        raise ValueError("Invalid training feature matrix or observed quantities")
    if algorithm == "ridge":
        return Ridge.fit(features, y, candidate["penalty"])
    if algorithm == "boost":
        params = fixed | {key: value for key, value in candidate.items() if key != "iterations"}
        dataset = lgb.Dataset(features, label=y, feature_name=list(names))
        return lgb.train(params, dataset, num_boost_round=candidate["iterations"])
    raise ValueError(f"Unknown algorithm: {algorithm}")


def predict(model: Ridge | lgb.Booster, x: np.ndarray) -> np.ndarray:
    if np.isinf(x).any():
        raise ValueError("Infinite inference feature")
    if isinstance(model, Ridge):
        values = model.predict(x)
    else:
        values = model.predict(x, num_threads=4)
    if values.shape != (len(x),) or not np.isfinite(values).all():
        raise ValueError("Missing or invalid predictions")
    return np.maximum(values, 0)


def save_model(path: Path, model: Ridge | lgb.Booster, metadata: dict) -> dict:
    path.mkdir(parents=True)
    if isinstance(model, Ridge):
        model_file = path / "ridge.json"
        model.write(model_file)
        importance = dict(zip(
            (*metadata["feature_names"], *(f"missing:{n}" for n in metadata["feature_names"])),
            model.coefficients.tolist(), strict=True,
        ))
    else:
        model_file = path / "booster.txt"
        model.save_model(str(model_file))
        importance = dict(zip(
            metadata["feature_names"], model.feature_importance(importance_type="gain").tolist(),
            strict=True,
        ))
    record = metadata | {
        "model_file": model_file.name, "model_sha256": digest(model_file),
        "bytes": model_file.stat().st_size, "feature_importance": importance,
    }
    save_json(path / "metadata.json", record)
    return record


def read_model(path: Path, config_id: str, model_manifest: dict) -> Ridge | lgb.Booster:
    algorithm = model_manifest["algorithm"]
    if model_manifest["configuration_id"] != config_id or algorithm not in ("ridge", "boost"):
        raise ValueError("Model store configuration or algorithm mismatch")
    model_file = path / ("ridge.json" if algorithm == "ridge" else "booster.txt")
    if digest(model_file) != model_manifest["model_sha256"]:
        raise ValueError("Model artifact digest mismatch")
    if algorithm == "ridge":
        return Ridge.read(model_file)
    return lgb.Booster(model_file=str(model_file))
