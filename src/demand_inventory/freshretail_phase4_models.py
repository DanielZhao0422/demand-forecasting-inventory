"""Fit bounded point and direct cumulative quantile banks without later values."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import lightgbm
import numpy as np

from demand_inventory.freshretail_phase2 import peak_working_set
from demand_inventory.freshretail_phase3 import columns, versions
from demand_inventory.freshretail_phase3_data import MarchData, digest, load_config, save_json
from demand_inventory.freshretail_phase4_data import MODELS, PERIODS, limits, manifest_files
from demand_inventory.global_forecasting import predict, read_model, save_model, train

LEARNED = ("ridge_standard", "ridge_stockout", "boost_standard", "boost_stockout")
DIRECT = ("direct_standard", "direct_stockout")


def train_models(db, config: dict, config_id: str) -> dict:
    if MODELS.exists():
        raise FileExistsError(MODELS)
    MODELS.parent.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    p3, p3_id = load_config()
    if p3_id != config["phase3_configuration_sha256"]:
        raise ValueError("Phase 3 configuration hash mismatch")
    data = MarchData(db, p3, p3_id)
    periods = config["protection_periods"]
    levels = config["quantile_levels"]
    if len(periods) * len(LEARNED) * 3 > config["resources"]["max_point_fits"] or (
        len(periods) * len(levels) * 2 > config["resources"]["max_quantile_fits"]
    ):
        raise ValueError("Model suite exceeds the locked fit budget")
    registry = {}
    with TemporaryDirectory(prefix=".models-", dir=MODELS.parent) as scratch:
        stage = Path(scratch) / "models"
        stage.mkdir()
        for h in periods:
            y, available, _ = data.target("protection", h)
            frozen = limits(config, "calibration")[0]
            quant_rows = data.fit_rows(available, frozen, sample=True)
            for case in (*LEARNED, *DIRECT):
                family, features = case.split("_", maxsplit=1)
                names = columns(features)
                direct = family == "direct"
                algorithm = "boost" if direct else family
                tasks = [(f"q{i}", frozen, level) for i, level in enumerate(levels)] if direct else [
                    (p, limits(config, p)[0], None) for p in PERIODS[:3]
                ]
                for key, fit_on, level in tasks:
                    rows = quant_rows if direct else data.fit_rows(available, fit_on, sample=False)
                    sample = "one-in-four by stable pair hash" if direct else "full"
                    x = data.x[rows, :len(names)]
                    candidate = config["quantile_candidate"] if direct else (
                        config["point_candidates"][algorithm]
                    )
                    fixed = p3["boost_fixed"] if algorithm == "boost" else {}
                    if level is not None:
                        fixed = fixed | {"objective": "quantile", "alpha": level}
                    started = perf_counter()
                    model = train(algorithm, x, y[rows], names, candidate, fixed)
                    fit_time = perf_counter() - started
                    location = f"h{h}/{case}/{key}"
                    meta = {
                        "configuration_id": config_id, "algorithm": algorithm, "model_id": case,
                        "feature_names": list(names), "feature_set_id": features,
                        "feature_registry_version": config["feature_registry_version"],
                        "fit_on": fit_on.isoformat(), "horizon": h,
                        "latest_training_label_end": str(available[rows].max() - np.timedelta64(1)),
                        "first_training_origin": str(data.origins[rows].min()),
                        "fit_rows": len(rows), "training_population": sample,
                        "target": config["target"], "candidate": candidate, "fixed": fixed,
                        "quantile": level, "versions": versions(), "fit_seconds": fit_time,
                        "source_revision": config["source_revision"],
                        "source_sha256": data.manifest["source_sha256"],
                        "seed": config["seed"], "calibration_period": config["calibration"],
                        "calibration_method": "none; rearranged direct" if direct else
                        "point component of separately fitted OOF residual calibration",
                    }
                    record = save_model(stage / location, model, meta)
                    loaded = read_model(stage / location, config_id, record)
                    verify = x[-512:]
                    if not np.array_equal(predict(model, verify), predict(loaded, verify)):
                        raise ValueError(f"Saved model did not reproduce predictions: {location}")
                    registry[location] = record
            print(f"Phase 4 fitted horizon {h} ({len(registry)} models)", flush=True)
        info = {
            "configuration_id": config_id, "source_sha256": data.manifest["source_sha256"],
            "phase3_fold_manifest_sha256": digest(Path("outputs/phase3/march-folds/manifest.json")),
            "files": manifest_files(stage), "models": registry, "versions": versions(),
            "elapsed_seconds": perf_counter() - t0, "peak_bytes": peak_working_set(),
        }
        save_json(stage / "manifest.json", info)
        stage.rename(MODELS)
    return {"model_count": len(registry), "elapsed_seconds": info["elapsed_seconds"],
            "peak_bytes": info["peak_bytes"]}


def raw_quantile_model(model: lightgbm.Booster, x: np.ndarray) -> np.ndarray:
    rows = model.predict(x, num_threads=4)
    if rows.shape != (len(x),) or not np.isfinite(rows).all():
        raise ValueError("Invalid direct quantile predictions")
    return rows
