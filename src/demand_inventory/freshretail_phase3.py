"""March-only model preparation, tuning, assessment and inference."""

import argparse
import hashlib
import json
import platform
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import duckdb
import lightgbm
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy

from demand_inventory.forecast_diagnostics import diagnose, segment_masks
from demand_inventory.freshretail_forecasting import (
    PLAIN_FEATURES,
    PROTECTION_PERIODS,
    STOCK_FEATURES,
    baseline_paths,
)
from demand_inventory.freshretail_phase2 import peak_working_set
from demand_inventory.freshretail_phase3_data import (
    FEATURES,
    ROOT,
    MarchData,
    digest,
    load_config,
    prepare,
    save_json,
    score_origins,
)
from demand_inventory.freshretail_phase3_pilot import reproduce
from demand_inventory.global_forecasting import predict, read_model, save_model, train

MODELS = Path("models/phase3/march-assessment")
TARGETS = tuple(("day", h) for h in range(1, 8)) + tuple(
    ("protection", h) for h in PROTECTION_PERIODS
)


@contextmanager
def connection(config: dict):
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".work-", dir=ROOT) as scratch:
        with duckdb.connect(config={
            "threads": config["resources"]["duckdb_threads"],
            "memory_limit": config["resources"]["duckdb_memory"],
            "temp_directory": scratch,
        }) as db:
            yield db


def versions() -> dict:
    return {
        "python": platform.python_version(), "duckdb": duckdb.__version__,
        "numpy": np.__version__, "lightgbm": lightgbm.__version__, "scipy": scipy.__version__,
    }


def columns(arm: str) -> tuple[str, ...]:
    return PLAIN_FEATURES + (STOCK_FEATURES if arm == "stockout" else ())


def validation_paths(cases, config: dict) -> dict[str, np.ndarray]:
    clear_mean = cases.x[:, -1]
    paths = baseline_paths(cases.sales_history, clear_mean)
    paths.pop("ses")
    for alpha in config["ses_alphas"]:
        paths[f"ses_{alpha}"] = baseline_paths(cases.sales_history, clear_mean, alpha=alpha)["ses"]
    return paths


def reference_target(path: np.ndarray, kind: str, h: int) -> np.ndarray:
    return path[:, h - 1] if kind == "day" else path[:, :h].sum(axis=1)


def fitted_rows(data: MarchData, origin: date, kind: str, h: int, *, sample: bool):
    y, available, clear = data.target(kind, h)
    idx = data.fit_rows(available, origin, sample=sample)
    return idx, y, clear


def error_totals(y: np.ndarray, prediction: np.ndarray) -> dict:
    valid = np.isfinite(y)
    if not valid.any() or prediction.shape != y.shape or not np.isfinite(prediction).all():
        raise ValueError("Cannot select on invalid or empty predictions")
    numerator = float(np.abs(prediction[valid] - y[valid]).sum())
    denominator = float(y[valid].sum())
    return {
        "cases": int(valid.sum()), "abs_error": numerator, "observed": denominator,
        "wape": numerator / denominator if denominator else None,
    }


def feasibility(config: dict, config_id: str) -> dict:
    total = perf_counter()
    with connection(config) as db:
        data = MarchData(db, config, config_id)
        loaded = perf_counter() - total
        origin = score_origins(config)[0]
        first = perf_counter()
        cases = data.cases(origin)
        idx, y, _ = fitted_rows(data, origin, "protection", 3, sample=False)
        x, ty = data.x[idx], y[idx]
        names = columns("stockout")
        candidate = config["boost_grid"][-1]
        matrix_wall = perf_counter() - first
        first, cpu = perf_counter(), process_time()
        model = train("boost", x, ty, names, candidate, config["boost_fixed"])
        training_seconds = perf_counter() - first
        cpu_seconds = process_time() - cpu
        if training_seconds > config["resources"]["feasibility_seconds_limit"]:
            raise ValueError("Full-roster fit exceeded the locked feasibility budget")
        first = perf_counter()
        predictions = predict(model, cases.x)
        predict_seconds = perf_counter() - first
        first = perf_counter()
        repeat = train("boost", x, ty, names, candidate, config["boost_fixed"])
        repeat_seconds = perf_counter() - first
        difference = float(np.max(np.abs(predict(repeat, cases.x) - predictions)))
        if difference > 1e-10:
            raise ValueError("Full-roster repeat did not reproduce predictions")
        training_series = db.execute("""
            SELECT count(DISTINCT (f.store_id, f.product_id))
            FROM features f JOIN labels l USING(id)
            WHERE l.kind = 'protection' AND h = 3 AND l.available_on <= ? AND f.origin < ?
        """, [origin, origin]).fetchone()[0]
        result = {
            "configuration_id": config_id, "versions": versions(), "origin": origin.isoformat(),
            "kind": "protection", "horizon": 3, "sampling": "full",
            "fit_rows": len(idx), "fit_series": training_series, "forecast_rows": len(cases.ids),
            "feature_count": len(names), "candidate": candidate, "load_seconds": loaded,
            "matrix_seconds": matrix_wall, "training_seconds": training_seconds,
            "training_cpu_seconds": cpu_seconds, "prediction_seconds": predict_seconds,
            "repeat_training_seconds": repeat_seconds, "repeat_max_diff": difference,
            "peak_bytes": peak_working_set(),
            "training_score": error_totals(y[cases.ids], predictions),
            "data_bytes": sum(p["bytes"] for p in data.manifest["files"].values()),
            "elapsed_seconds": perf_counter() - total,
            "model_bytes": len(model.model_to_string().encode("utf-8")),
        }
    return result


def choose_trials(trials: list[dict], config: dict) -> tuple[dict, list]:
    picked = {}
    summaries = []
    n = len(config["selection_origins"])
    for algorithm in ("ridge", "boost"):
        for arm in ("standard", "stockout"):
            arm_trials = [t for t in trials if (t["algorithm"], t["arm"]) == (algorithm, arm)]
            for option in sorted({t["option"] for t in arm_trials}):
                group = [t for t in arm_trials if t["option"] == option]
                by_target = {}
                for name in config["tuning_targets"]:
                    scores = [t["score"] for t in group if t["target"] == name and "score" in t]
                    denom = sum(s["observed"] for s in scores)
                    by_target[name] = sum(s["abs_error"] for s in scores) / denom if (
                        len(scores) == n and denom
                    ) else None
                value = float(np.mean(list(by_target.values()))) if (
                    None not in by_target.values()
                ) else None
                summaries.append({
                    "algorithm": algorithm, "arm": arm, "option": option,
                    "candidate": group[0]["candidate"], "anchor_wape": by_target,
                    "selection_score": value,
                })
            eligible = [s for s in summaries if (s["algorithm"], s["arm"]) == (algorithm, arm)
                        and s["selection_score"] is not None]
            if not eligible:
                raise ValueError(f"No complete result for {algorithm}/{arm}")
            picked[f"{algorithm}_{arm}"] = min(
                eligible, key=lambda s: (s["selection_score"], s["option"]),
            )
    return picked, summaries


def tune(config: dict, config_id: str) -> dict:
    total = perf_counter()
    trials = []
    references = []
    grids = {
        "ridge": [{"penalty": p} for p in config["ridge_penalties"]],
        "boost": config["boost_grid"],
    }
    limit = config["resources"]["max_tuning_fits"]
    expected = 2 * sum(map(len, grids.values())) * len(config["tuning_targets"]) * len(
        config["selection_origins"]
    )
    if expected > limit:
        raise ValueError("Tuning grid exceeds the locked fit count")
    with connection(config) as db:
        data = MarchData(db, config, config_id)
        for origin in score_origins(config)[:-1]:
            cases = data.cases(origin)
            paths = validation_paths(cases, config)
            for kind, h in TARGETS:
                target = f"{kind}_{h}"
                idx, y, _ = fitted_rows(data, origin, kind, h, sample=True)
                vy = y[cases.ids]
                references.extend(
                    {"model_id": name, "origin": origin.isoformat(), "target": target,
                     "score": error_totals(vy, reference_target(path, kind, h))}
                    for name, path in paths.items()
                )
                if target not in config["tuning_targets"]:
                    continue
                for arm in ("standard", "stockout"):
                    names = columns(arm)
                    features = data.x[idx, :len(names)]
                    for algorithm, grid in grids.items():
                        for option, candidate in enumerate(grid):
                            tick = perf_counter()
                            trial = {
                                "origin": origin.isoformat(), "target": target,
                                "arm": arm, "algorithm": algorithm, "option": option,
                                "candidate": candidate, "fit_rows": len(idx),
                                "forecast_rows": len(cases.ids), "features": len(names),
                            }
                            try:
                                model = train(algorithm, features, y[idx], names, candidate,
                                              config["boost_fixed"])
                                trial["fit_seconds"] = perf_counter() - tick
                                pred = predict(model, cases.x[:, :len(names)])
                                trial["score"] = error_totals(vy, pred)
                            except (ValueError, lightgbm.basic.LightGBMError,
                                    np.linalg.LinAlgError) as error:
                                trial["failure"] = str(error)
                            trial["elapsed_seconds"] = perf_counter() - tick
                            trial["peak_process_bytes"] = peak_working_set()
                            trials.append(trial)
                print(f"Tuned {origin} {target} ({len(trials)}/{expected})", flush=True)
    reference_winners = {}
    for target in ("day", *(f"protection_{h}" for h in PROTECTION_PERIODS)):
        relevant = [r for r in references if (
            r["target"].startswith("day_") if target == "day" else r["target"] == target
        )]
        for family, models in (
            ("conventional", config["conventional"]),
            ("statistical", [f"ses_{a}" for a in config["ses_alphas"]]),
        ):
            rank = []
            for i, model_id in enumerate(models):
                scores = [r["score"] for r in relevant if r["model_id"] == model_id]
                rank.append((sum(s["abs_error"] for s in scores) /
                             sum(s["observed"] for s in scores), i, model_id))
            value, _, winner = min(rank)
            reference_winners[f"{target}:{family}"] = {"model_id": winner, "selection_wape": value}
    base_result = {
        "configuration_id": config_id, "versions": versions(), "trials": trials,
        "reference_trials": references, "reference_winners": reference_winners,
        "elapsed_seconds": perf_counter() - total, "peak_bytes": peak_working_set(),
    }
    try:
        picked, summaries = choose_trials(trials, config)
    except ValueError:
        save_json(ROOT / "tuning-incomplete.json", base_result)
        raise
    return base_result | {"chosen": picked, "candidates": summaries}


def locked_winners(config_id: str) -> dict:
    selection = json.loads((ROOT / "tune.json").read_text(encoding="utf-8"))
    if selection["configuration_id"] != config_id:
        raise ValueError("Tuning configurations differ")
    return selection


def selection_signature(selection: dict) -> str:
    choices = {
        "references": {k: v["model_id"] for k, v in selection["reference_winners"].items()},
        "models": {k: v["candidate"] for k, v in selection["chosen"].items()},
    }
    return hashlib.sha256(json.dumps(choices, sort_keys=True).encode("ascii")).hexdigest()


def audit_features(config: dict, config_id: str) -> dict:
    with connection(config) as db:
        data = MarchData(db, config, config_id)
        cut = np.datetime64(score_origins(config)[0])
        x = data.x[data.origins < cut]
        result = {}
        for name, values in zip(FEATURES, x.T, strict=True):
            finite = np.isfinite(values)
            observed = values[finite]
            result[name] = {
                "feature_set": "standard" if name in PLAIN_FEATURES else "stockout",
                "dtype": values.dtype.name, "missing_fraction": float(1 - finite.mean()),
                "minimum": float(observed.min()) if len(observed) else None,
                "maximum": float(observed.max()) if len(observed) else None,
                "constant": bool(len(observed) and observed.min() == observed.max()),
            }
        rank = []
        stable_sample = x[::16]
        for j, name in enumerate(FEATURES):
            for k, other in enumerate(FEATURES[:j]):
                a, b = stable_sample[:, j], stable_sample[:, k]
                mask = np.isfinite(a) & np.isfinite(b)
                aa, bb = a[mask], b[mask]
                if len(aa) > 2 and np.ptp(aa) > 0 and np.ptp(bb) > 0:
                    r = float(np.corrcoef(aa, bb)[0, 1])
                    rank.append((abs(r), name, other, r))
        return {
            "configuration_id": config_id, "feature_origin_limit": str(cut),
            "fit_origin_strictly_before_limit": True, "rows": len(x), "features": result,
            "highest_absolute_correlations": sorted(rank, reverse=True)[:10],
        }


def selected_models(selection: dict):
    for algorithm in ("ridge", "boost"):
        standard = selection["chosen"][f"{algorithm}_standard"]["candidate"]
        tuned = selection["chosen"][f"{algorithm}_stockout"]["candidate"]
        yield f"{algorithm}_standard", algorithm, "standard", standard
        yield f"{algorithm}_stockout_fixed", algorithm, "stockout", standard
        if tuned != standard:
            yield f"{algorithm}_stockout_tuned", algorithm, "stockout", tuned


def prediction_records(predictions: dict, cases, origin: date, kind: str, h: int,
                       config_id: str, arms: dict[str, str]) -> pa.Table:
    n = len(cases.ids)
    target = np.datetime64(origin) + np.timedelta64(h - 1)
    tables = []
    keys = np.column_stack((cases.store, cases.product))
    if len(np.unique(keys, axis=0)) != n:
        raise ValueError("Duplicate eligible pair")
    for model_id, values in predictions.items():
        if values.shape != (n,) or not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError(f"Prediction coverage failure for {model_id}")
        tables.append(pa.table({
            "store_id": cases.store, "product_id": cases.product,
            "forecast_origin": pa.array([origin] * n, type=pa.date32()),
            "target_date": pa.array([target.astype(object)] * n, type=pa.date32()),
            "horizon": pa.array([h] * n, type=pa.uint8()),
            "target_type": [kind] * n,
            "protection_period": pa.array([h if kind == "protection" else None] * n,
                                          type=pa.uint8()),
            "model_id": [model_id] * n, "feature_set_id": [arms[model_id]] * n,
            "information_setting": ["operational"] * n,
            "fold_id": [f"assessment-{origin}"] * n, "configuration_id": [config_id] * n,
            "prediction": values.astype(np.float64),
        }))
    return pa.concat_tables(tables)


def assessment(config: dict, config_id: str, *, reload: bool = False) -> dict:
    started = perf_counter()
    start_cpu = process_time()
    selection = locked_winners(config_id)
    origin = score_origins(config)[-1]
    output_name = "inference" if reload else "assessment-predictions"
    if not reload and MODELS.exists():
        raise FileExistsError(f"Model store already exists: {MODELS}")
    MODELS.parent.mkdir(parents=True, exist_ok=True)
    registry = {}
    if reload:
        index = json.loads((MODELS / "registry.json").read_text(encoding="utf-8"))
        if index["configuration_id"] != config_id or index[
            "selection_signature"
        ] != selection_signature(selection):
            raise ValueError("Model registry version or selection digest mismatch")
        registry = index["models"]
    diagnostics = {}
    daily = {}
    fit_log = []
    with TemporaryDirectory(prefix=".assessment-", dir=MODELS.parent) as temp, connection(
        config,
    ) as db:
        staged = Path(temp) / "models"
        staged.mkdir()
        parquet = Path(temp) / "output.parquet"
        tick = perf_counter()
        data = MarchData(db, config, config_id)
        cases = data.cases(origin)
        load_seconds = perf_counter() - tick
        groups = segment_masks(cases, config)
        paths = validation_paths(cases, config)
        writer = None
        count = 0
        try:
            for kind, h in TARGETS:
                target = f"{kind}_{h}"
                predicted = {name: reference_target(path, kind, h) for name, path in paths.items()}
                arms = {name: "stockout" if name == "availability_mean" else "historical"
                        for name in predicted}
                if not reload:
                    ids, y, clear = fitted_rows(data, origin, kind, h, sample=False)
                    vy = y[cases.ids]
                for model_id, algorithm, arm, candidate in selected_models(selection):
                    names = columns(arm)
                    key = f"{target}/{model_id}"
                    tick = perf_counter()
                    if reload:
                        entry = registry[key]
                        root = MODELS / key
                        if digest(root / "metadata.json") != entry["metadata_sha256"]:
                            raise ValueError("Model metadata digest mismatch")
                        meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
                        if (meta["feature_names"] != list(names) or meta["candidate"] != candidate
                                or meta["forecast_origin"] != origin.isoformat()
                                or meta["source_sha256"] != data.manifest["source_sha256"]):
                            raise ValueError("Model feature, candidate or dataset version mismatch")
                        model = read_model(root, config_id, meta)
                    else:
                        model = train(algorithm, data.x[ids, :len(names)], y[ids], names,
                                      candidate, config["boost_fixed"])
                    fitted = perf_counter() - tick
                    tick = perf_counter()
                    pred = predict(model, cases.x[:, :len(names)])
                    predict_seconds = perf_counter() - tick
                    predicted[model_id] = pred
                    arms[model_id] = arm
                    if not reload:
                        meta = {
                            "configuration_id": config_id, "model_id": model_id,
                            "algorithm": algorithm, "feature_names": list(names),
                            "feature_set_id": arm, "numeric_matrix": "float32",
                            "missing_preprocessing": "native NaN" if algorithm == "boost" else
                            "fit-only centered scaled values and centered missing indicators",
                            "feature_registry_version": config["feature_registry_version"],
                            "information_setting": config["information_setting"],
                            "forecast_origin": origin.isoformat(),
                            "training_label_end_max": (np.datetime64(origin) -
                                                       np.timedelta64(1)).astype(str),
                            "first_training_origin": config["first_training_origin"],
                            "training_population": config["training_population"],
                            "fit_rows": len(ids), "forecast_rows": len(cases.ids),
                            "target_type": kind, "horizon": h, "candidate": candidate,
                            "fixed": config["boost_fixed"] if algorithm == "boost" else {},
                            "target_scale": "observed normalized sales",
                            "seed": config["seed"], "versions": versions(),
                            "source_sha256": data.manifest["source_sha256"],
                            "source_revision": data.manifest["source_revision"],
                            "validation": error_totals(vy, pred),
                            "fit_seconds": fitted, "prediction_seconds": predict_seconds,
                        }
                        record = save_model(staged / key, model, meta)
                        registry[key] = {"metadata_sha256": digest(staged / key / "metadata.json"),
                                         "bytes": record["bytes"]}
                        fit_log.append({"target": target, "model": model_id, "rows": len(ids),
                                        "features": len(names), "fit_seconds": fitted,
                                        "prediction_seconds": predict_seconds})
                if kind == "day":
                    for name, pred in predicted.items():
                        daily.setdefault(name, []).append(pred)
                if not reload:
                    decision = kind == "protection" and h in (1, 3, 7)
                    selected_ref = {
                        r["model_id"] for name, r in selection["reference_winners"].items()
                        if name.split(":")[0] == (kind if kind == "day" else target)
                    }
                    metrics = {
                        name: diagnose(vy, pred, clear[cases.ids], cases,
                                       groups if name in selected_ref or name.startswith(
                                           ("ridge", "boost"),
                                       ) else {}, decision=decision)
                        for name, pred in predicted.items()
                    }
                    if kind == "protection":
                        metrics["daily_sum_comparison"] = {
                            name: diagnose(vy, np.sum(daily[name][:h], axis=0), clear[cases.ids],
                                           cases, {}, decision=decision)
                            for name in predicted if name.startswith(("ridge", "boost"))
                        }
                    diagnostics[target] = metrics
                table = prediction_records(predicted, cases, origin, kind, h, config_id, arms)
                if writer is None:
                    writer = pq.ParquetWriter(parquet, table.schema, compression="zstd")
                writer.write_table(table)
                count += len(table)
                print(f"{'Reloaded' if reload else 'Assessed'} {target}", flush=True)
        finally:
            if writer is not None:
                writer.close()
        destination = ROOT / f"{output_name}.parquet"
        if reload:
            db.read_parquet(str(parquet)).create_view("inferred")
            db.read_parquet(str(ROOT / "assessment-predictions.parquet")).create_view("original")
            differences = db.execute("""
                SELECT (SELECT count(*) FROM (FROM inferred EXCEPT ALL FROM original)) +
                       (SELECT count(*) FROM (FROM original EXCEPT ALL FROM inferred))
            """).fetchone()[0]
            if differences:
                raise ValueError("Reloaded inference differs from original prediction records")
        else:
            save_json(staged / "registry.json", {
                "configuration_id": config_id, "selection_sha256": digest(ROOT / "tune.json"),
                "selection_signature": selection_signature(selection),
                "models": registry,
            })
            staged.rename(MODELS)
        parquet.replace(destination)
        result = {
            "configuration_id": config_id, "versions": versions(), "origin": origin.isoformat(),
            "predictions": count, "forecast_pairs": len(cases.ids),
            "prediction_sha256": digest(destination), "prediction_bytes": destination.stat().st_size,
            "models": len(registry), "model_bytes": sum(r["bytes"] for r in registry.values()),
            "fit_log": fit_log, "diagnostics": diagnostics,
            "load_seconds": load_seconds, "elapsed_seconds": perf_counter() - started,
            "cpu_seconds": process_time() - start_cpu, "peak_bytes": peak_working_set(),
        }
    return result


def pilot(config: dict, config_id: str) -> dict:
    with connection(config) as db:
        return reproduce(db, config, config_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(
        "prepare", "audit", "feasibility", "tune", "assessment", "infer", "pilot",
    ))
    args = parser.parse_args()
    config, config_id = load_config()
    runners = {
        "prepare": prepare, "audit": audit_features, "feasibility": feasibility, "tune": tune,
        "assessment": assessment, "infer": lambda cfg, key: assessment(cfg, key, reload=True),
        "pilot": pilot,
    }
    result = runners[args.stage](config, config_id)
    if args.stage != "prepare":
        destination = ROOT / f"{args.stage}.json"
        save_json(destination, result)
        print(destination)


if __name__ == "__main__":
    main()
