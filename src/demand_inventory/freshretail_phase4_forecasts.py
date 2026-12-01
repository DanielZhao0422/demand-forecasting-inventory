"""Generate honest residuals, choose calibration on a later block, and issue predictions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from demand_inventory.decision_policies import cost_details, issued_plans
from demand_inventory.forecast_diagnostics import error_profile
from demand_inventory.freshretail_phase2 import peak_working_set
from demand_inventory.freshretail_phase3 import columns, error_totals
from demand_inventory.freshretail_phase3_data import FEATURES, digest, save_json
from demand_inventory.freshretail_phase4_data import (
    BRIDGE,
    MODELS,
    PERIODS,
    ROOT,
    limits,
    load_issuances,
    manifest_files,
    mount_inputs,
    period_mask,
    targets_for_keys,
    verify_files,
)
from demand_inventory.freshretail_phase4_models import DIRECT, LEARNED, raw_quantile_model
from demand_inventory.global_forecasting import predict, read_model
from demand_inventory.probabilistic import (
    distribution_scores,
    rearrange,
    residual_fit,
    residual_predict,
)

FORECASTS = ROOT / "forecasts"
PHASE3_NAMES = {"ridge_stockout": "ridge_stockout_fixed", "boost_stockout": "boost_stockout_fixed"}


def key_fields(issues, keep: np.ndarray) -> dict:
    return {"store_id": issues.store[keep], "product_id": issues.product[keep],
            "forecast_origin": pa.array(issues.origin[keep], type=pa.date32())}


def point_forecasts(db, issues, registry: dict, h: int, config: dict) -> dict:
    forecasts = {"conventional": issues.conventional, "ses": issues.ses}
    bridge = period_mask(issues, config, "phase3_bridge")
    if digest(BRIDGE) != json.loads(
        (BRIDGE.parent / "assessment.json").read_text(encoding="utf-8"),
    )["prediction_sha256"]:
        raise ValueError("Original point bridge predictions fail artifact verification")
    db.read_parquet(str(BRIDGE)).create_view("point_bridge", replace=True)
    config_id = registry["configuration_id"]
    for case in LEARNED:
        names = columns(case.split("_")[1])
        values = np.full(len(issues.store), np.nan)
        for period in PERIODS[:3]:
            keep = period_mask(issues, config, period)
            key = f"h{h}/{case}/{period}"
            record = registry["models"][key]
            if not record["latest_training_label_end"] < record["fit_on"] <= str(
                issues.origin[keep].min(),
            ):
                raise ValueError(f"Future information in point model {key}")
            model = read_model(MODELS / key, config_id, record)
            values[keep] = predict(model, issues.x[keep, :len(names)])
        historic = db.execute("""
            SELECT store_id,product_id,prediction FROM point_bridge
            WHERE target_type='protection' AND horizon=? AND model_id=?
            ORDER BY store_id,product_id
        """, [h, PHASE3_NAMES.get(case, case)]).fetchnumpy()
        if not (np.array_equal(issues.store[bridge], historic["store_id"])
                and np.array_equal(issues.product[bridge], historic["product_id"])):
            raise ValueError("Original point bridge has different keys")
        values[bridge] = historic["prediction"]
        if not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError(f"Point coverage incomplete for {case}")
        forecasts[case] = values
    return forecasts


def direct_forecasts(issues, registry: dict, h: int, config: dict, keep: np.ndarray) -> dict:
    output = {}
    for case in DIRECT:
        features = columns(case.split("_")[1])
        x = np.ascontiguousarray(issues.x[keep, :len(features)])
        forecasts = []
        for i, level in enumerate(config["quantile_levels"]):
            key = f"h{h}/{case}/q{i}"
            record = registry["models"][key]
            if (record["quantile"] != level or record["horizon"] != h
                    or not record["latest_training_label_end"] < record["fit_on"]
                    <= str(issues.origin.min())):
                raise ValueError(f"Invalid quantile record {key}")
            model = read_model(MODELS / key, registry["configuration_id"], record)
            forecast = np.zeros(len(keep))
            forecast[keep] = raw_quantile_model(model, x)
            forecasts.append(forecast)
        output[f"direct__{case.split('_')[1]}"] = np.column_stack(forecasts)
    return output


def calibration_artifacts(issues, y: np.ndarray, points: dict, volume: np.ndarray, h: int,
                          config: dict, config_id: str) -> tuple[dict, np.ndarray]:
    use = period_mask(issues, config, "calibration", h) & np.isfinite(y)
    cal = limits(config, "calibration")
    levels = np.array(config["quantile_levels"])
    artifacts = {
        name: residual_fit(y[use], values[use], volume[use], issues.origin[use],
                           cal[0], cal, h, levels, config["residual"])
        for name, values in points.items()
    }
    return {"configuration_id": config_id, "horizon": h, "models": artifacts,
            "source_revision": config["source_revision"], "seed": config["seed"]}, use


def choose_residual(artifact: dict, issues, volume, y, points, h, config):
    valid = period_mask(issues, config, "policy_development", h) & np.isfinite(y)
    levels = np.array(config["quantile_levels"])
    errors = {}
    for method in config["residual"]["candidates"]:
        pinball = {}
        for name, values in points.items():
            q = residual_predict(artifact["models"][name], method, values[valid], volume[valid], h)
            diff = y[valid, None] - q
            pinball[name] = float(np.maximum(levels * diff, (levels - 1) * diff).mean())
        errors[method] = {"model_pinball": pinball, "score": float(np.mean(list(pinball.values())))}
    return min(errors, key=lambda method: errors[method]["score"]), errors


def distributions(artifact: dict, issues, points, volume, direct, config) -> dict:
    h = artifact["horizon"]
    residual = {
        f"residual__{name}": residual_predict(artifact["models"][name], artifact["selected"],
                                             p, volume, h)
        for name, p in points.items()
    }
    fallback = residual_predict(artifact["models"]["conventional"], "pooled_additive",
                                points["conventional"], volume, h)
    empirical = np.where(
        (issues.observed_windows >= config["empirical"]["minimum_complete_windows"])[:, None],
        issues.empirical, fallback,
    )
    return residual | {"empirical__conventional": empirical, "pooled__conventional": fallback} | {
        name: rearrange(q) for name, q in direct.items()
    }


def choose_buffer(artifact, issues, y, points, qs, calibration, h, config):
    start, _ = limits(config, "policy_development")
    offsets = (issues.origin - np.datetime64(start)).astype(int)
    use = period_mask(issues, config, "policy_development", h) & (offsets % h == 0)
    use &= np.isfinite(y)
    scale = float(np.mean(np.abs(y[calibration] - points["conventional"][calibration])))
    buffer = {}
    policy = {}
    for ratio in config["newsvendor"]["ratios"]:
        losses = []
        for multiple in config["buffer"]["multipliers"]:
            candidate = multiple * scale
            score = float(np.mean([
                cost_details(y[use], points[name][use] + candidate, 1, ratio)["mean_loss"]
                for name in ("conventional", "ridge_stockout")
            ]))
            losses.append({"multiplier": multiple, "buffer": candidate, "loss": score})
        choice = min(losses, key=lambda a: (a["loss"], a["multiplier"]))
        buffer[str(ratio)] = {"selected": choice, "candidates": losses}
        plans = issued_plans(
            {n: a[use] for n, a in points.items()}, {n: a[use] for n, a in qs.items()},
            np.array(config["quantile_levels"]), choice["buffer"], 1, ratio,
        )
        policy[str(ratio)] = {
            name: cost_details(y[use], p, 1, ratio) for name, p in plans.items()
        }
    return artifact | {"buffer_scale": scale, "buffers": buffer, "policy_development": policy}


def distribution_diagnostics(issues, config, y, clear, point, qs, direct, h):
    levels = np.array(config["quantile_levels"])
    series = issues.store.astype(np.int64) * (1 << 32) + issues.product
    cols = {name: issues.x[:, FEATURES.index(name)] for name in config["diagnostic_segments"]}
    report = {}
    for period in ("assessment", "phase3_bridge"):
        valid = period_mask(issues, config, period, h) & np.isfinite(y)
        group = {"all": valid, "daytime_clear": valid & clear}
        for name, (low, high) in config["diagnostic_segments"].items():
            values = cols[name]
            group[f"{name}:low"] = valid & (values < low)
            group[f"{name}:middle"] = valid & (values >= low) & (values < high)
            group[f"{name}:high"] = valid & (values >= high)
        if period == "assessment":
            gap = (issues.origin - np.datetime64(limits(config, period)[0])).astype(int)
            group |= {f"week_{w + 1}": valid & (gap // 7 == w) for w in range(6)}
        body = {}
        for name, pred in qs.items():
            body[name] = {
                s: distribution_scores(y[m], pred[m], levels, series[m] if s == "all" else None)
                for s, m in group.items() if m.any()
            }
            if name in direct:
                raw = direct[name][valid]
                body[name]["raw_before_adjustment"] = distribution_scores(y[valid], raw, levels)
                if h in config["newsvendor"]["horizons"]:
                    body[name]["raw_4to1"] = cost_details(y[valid], np.maximum(raw[:, 3], 0), 1, 4)
                    body[name]["adjusted_4to1"] = cost_details(y[valid], pred[valid, 3], 1, 4)
        report[period] = {
            "eligible_origins_pairs_within_window": int(period_mask(issues, config, period, h).sum()),
            "distribution": body,
            "point": {
                name: error_totals(y[valid], p[valid]) | error_profile(y[valid], p[valid])
                for name, p in point.items()
            },
        }
    return report


def write_parquet(path: Path, columns: dict) -> None:
    pq.write_table(pa.table(columns), path, compression="zstd", row_group_size=32768)


def generate(db, config: dict, config_id: str, *, reload: bool = False) -> dict:
    total = perf_counter()
    mount_inputs(db, config_id)
    registry = verify_files(MODELS, config_id)
    original = verify_files(FORECASTS, config_id) if reload else None
    if not reload and FORECASTS.exists():
        raise FileExistsError(FORECASTS)
    summary = []
    with TemporaryDirectory(prefix=".issue-", dir=ROOT) as scratch:
        stage = Path(scratch) / "forecasts"
        stage.mkdir()
        for h in config["protection_periods"]:
            t0 = perf_counter()
            issues = load_issuances(config, h)
            volume = issues.x[:, FEATURES.index("mean28")].astype(float)
            point = point_forecasts(db, issues, registry, h, config)
            keep = period_mask(issues, config, "assessment") | period_mask(
                issues, config, "phase3_bridge",
            )
            direct_scope = keep.copy()
            if not reload:
                first, _ = limits(config, "policy_development")
                offsets = (issues.origin - np.datetime64(first)).astype(int)
                direct_scope |= period_mask(issues, config, "policy_development", h) & (
                    offsets % h == 0
                )
            raw = direct_forecasts(issues, registry, h, config, direct_scope)
            print(f"Phase 4 predicted protection {h} on issued cases", flush=True)
            if reload:
                art = json.loads((FORECASTS / f"calibration-{h}.json").read_text(encoding="utf-8"))
                qs = distributions(art, issues, point, volume, raw, config)
            else:
                y, clear = targets_for_keys(issues.store, issues.product, issues.origin, h)
                art, cal = calibration_artifacts(issues, y, point, volume, h, config, config_id)
                art["selected"], art["selection_scores"] = choose_residual(
                    art, issues, volume, y, point, h, config,
                )
                qs = distributions(art, issues, point, volume, raw, config)
                art = choose_buffer(art, issues, y, point, qs, cal, h, config)
                save_json(stage / f"calibration-{h}.json", art)
                write_parquet(stage / f"calibration-inputs-{h}.parquet", key_fields(issues, cal) | {
                    "fit_on": pa.array(np.full(int(cal.sum()), np.datetime64(
                        limits(config, "calibration")[0],
                    ), dtype="datetime64[D]"), type=pa.date32()),
                    "label_available_on": pa.array(
                        issues.origin[cal] + np.timedelta64(h, "D"), type=pa.date32(),
                    ),
                    "horizon": np.full(int(cal.sum()), h, dtype=np.int8),
                    "observed": y[cal], "mean28": volume[cal],
                    **{f"point__{n}": p[cal] for n, p in point.items()},
                })
                save_json(stage / f"diagnostics-{h}.json",
                          distribution_diagnostics(issues, config, y, clear, point, qs, raw, h))
            published = key_fields(issues, keep) | {
                "history_volume": volume[keep],
                "history_flags": issues.x[keep, FEATURES.index("flag_share28")],
                **{f"point__{n}": p[keep] for n, p in point.items()},
            }
            for name, pred in qs.items():
                if not np.all(np.isfinite(pred) & (pred >= 0)) or np.any(np.diff(pred, axis=1) < 0):
                    raise ValueError(f"Invalid issued distribution for {name}")
                for i in range(pred.shape[1]):
                    published[f"q__{name}__{i}"] = pred[keep, i]
            name = f"protection-{h}.parquet"
            write_parquet(stage / name, published)
            if original is not None and digest(stage / name) != original["files"][name]["sha256"]:
                raise ValueError(f"Reloaded issuance differs byte-for-byte: {name}")
            summary.append({
                "horizon": h, "rows": int(keep.sum()), "selected_residual": art["selected"],
                "elapsed_seconds": perf_counter() - t0,
            })
            print(f"Phase 4 {'reproduced' if reload else 'issued'} protection {h}", flush=True)
        info = {
            "configuration_id": config_id, "horizons": summary,
            "elapsed_seconds": perf_counter() - total, "peak_bytes": peak_working_set(),
        }
        if not reload:
            info["files"] = manifest_files(stage)
            info["model_manifest_sha256"] = digest(MODELS / "manifest.json")
            save_json(stage / "manifest.json", info)
            stage.rename(FORECASTS)
    return info
