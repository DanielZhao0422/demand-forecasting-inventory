"""Run matched inventory decisions on an independent sealed March-prefix trajectory."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from demand_inventory.decision_policies import (
    cost_details,
    forecast_replay,
    issued_orders,
    paired_store_interval,
    quantile_column,
)
from demand_inventory.forecast_diagnostics import error_profile
from demand_inventory.freshretail_phase2 import peak_working_set, verify_ledger
from demand_inventory.freshretail_phase3 import error_totals
from demand_inventory.freshretail_phase3_data import digest, save_json
from demand_inventory.freshretail_phase4_data import (
    BRIDGE,
    ROOT,
    limits,
    manifest_files,
    mount_inputs,
    series_keys,
    targets_for_keys,
    verify_files,
)
from demand_inventory.freshretail_phase4_forecasts import FORECASTS
from demand_inventory.inventory import SCENARIOS, replay_scores
from demand_inventory.probabilistic import residual_predict

DECISIONS = ROOT / "decisions"
REFERENCE = "pooled__conventional"
PAIRS = (
    ("unbuffered__ridge_stockout", "unbuffered__conventional"),
    ("residual__ridge_stockout", "unbuffered__ridge_stockout"),
    ("residual__ridge_stockout", REFERENCE), ("direct__stockout", "direct__standard"),
    ("direct__stockout", "residual__boost_stockout"), ("direct__stockout", REFERENCE),
)


def seal_paths(db, config: dict) -> tuple[dict, dict]:
    start, end = limits(config, "assessment")
    db.execute("""
        CREATE OR REPLACE TEMP TABLE roster AS
        SELECT store_id, product_id, mean28 AS prior
        FROM issuances WHERE origin=? AND n28=28
    """, [start])
    db.execute("""
        CREATE OR REPLACE TEMP TABLE complete_keys AS
        SELECT store_id,product_id FROM observed JOIN roster USING(store_id,product_id)
        WHERE day BETWEEN ? AND ? GROUP BY 1,2 HAVING count(DISTINCT day)=42
    """, [start, end])
    path = db.execute("""
        SELECT o.store_id,o.product_id,o.day,o.y,o.flags,r.prior
        FROM observed o JOIN complete_keys USING(store_id,product_id)
        JOIN roster r USING(store_id,product_id)
        WHERE o.day BETWEEN ? AND ? ORDER BY o.store_id,o.product_id,o.day
    """, [start, end]).fetchnumpy()
    n = len(path["y"]) // 42
    dates = np.arange(np.datetime64(start), np.datetime64(end) + np.timedelta64(1))
    if not n or len(path["y"]) != n * 42 or not np.all(path["day"].reshape(n, 42) == dates):
        raise ValueError("Replay requires exact complete independent 42-day paths")
    checksum = hashlib.sha256()
    for name, dtype in (
        ("store_id", "<i8"), ("product_id", "<i8"), ("day", "datetime64[D]"), ("y", "<f8"),
    ):
        checksum.update(np.asarray(path[name], dtype=dtype).tobytes())
        path[name].flags.writeable = False
    return path, {
        "start": start.isoformat(), "end": end.isoformat(),
        "prior_eligible_pairs": db.execute("SELECT count(*) FROM roster").fetchone()[0],
        "distinct_series": n, "distinct_paths": n, "trajectory_sha256": checksum.hexdigest(),
        "warmup_days": config["sequential"]["warmup_days"],
    }


def split_forecasts(rows: dict, ratio: int, policy: dict, config: dict) -> dict:
    point = {n[7:]: a for n, a in rows.items() if n.startswith("point__")}
    i = quantile_column(np.array(config["quantile_levels"]), 1, ratio)
    q = {key[3:].rsplit("__", 1)[0]: values for key, values in rows.items()
         if key.startswith("q__") and key.endswith(f"__{i}")}
    if len(point) != 6 or len(q) != 10:
        raise ValueError("The issued model or uncertainty registry is incomplete")
    return issued_orders(point, q, policy["buffers"][str(ratio)]["selected"]["buffer"])


def constant_text(label: str, n: int) -> pa.DictionaryArray:
    return pa.DictionaryArray.from_arrays(np.zeros(n, dtype=np.int8), pa.array([label]))


def write_news_cases(writer, rows, idx, orders, ratio, h, config_id):
    n = int(idx.sum())
    y = rows["y"][idx]
    base = {
        "store_id": rows["store_id"][idx], "product_id": rows["product_id"][idx],
        "forecast_origin": pa.array(rows["forecast_origin"][idx].astype("datetime64[D]"),
                                    type=pa.date32()),
        "protection_period": np.full(n, h, dtype=np.uint8),
        "scenario_id": constant_text(f"h{h}-ratio{ratio}", n),
        "configuration_id": constant_text(config_id, n),
        "observed_proxy": y,
    }
    for name, plan in orders.items():
        method, model = name.split("__")
        q = plan[idx]
        excess, lost = np.maximum(q - y, 0), np.maximum(y - q, 0)
        arm = "stockout" if model == "stockout" or model.endswith("_stockout") else (
            "standard" if model == "standard" or model.endswith("_standard") else "history"
        )
        table = pa.table(base | {
            "policy_id": constant_text(name, n), "forecast_model_id": constant_text(model, n),
            "uncertainty_method": constant_text(method, n), "feature_set_id": constant_text(arm, n),
            "order_qty": q, "overage_qty": excess, "underage_qty": lost,
            "overage_penalty": excess, "underage_penalty": ratio * lost,
            "decision_loss": excess + ratio * lost,
        })
        if writer is None:
            raise ValueError("Expected a prepared case writer")
        writer.write_table(table, row_group_size=65536)


def newsvendor_table(db, issued: dict, h: int, config: dict) -> dict:
    start, end = limits(config, "assessment")
    bridge, _ = limits(config, "phase3_bridge")
    dates = issued["forecast_origin"].astype("datetime64[D]")
    valid = ((dates >= np.datetime64(start)) &
             (dates + np.timedelta64(h - 1, "D") <= np.datetime64(end))) | (
                 dates == np.datetime64(bridge)
             )
    y, clear = targets_for_keys(issued["store_id"], issued["product_id"], dates, h)
    valid &= np.isfinite(y)
    rows = {name: values[valid] for name, values in issued.items()}
    rows["y"], rows["clear"] = y[valid], clear[valid]
    keys = series_keys(rows["store_id"], rows["product_id"])
    for flag, table in (("on_roster", "roster"), ("on_path", "complete_keys")):
        lookup = db.execute(f"SELECT store_id,product_id FROM {table}").fetchnumpy()
        rows[flag] = np.isin(keys, series_keys(lookup["store_id"], lookup["product_id"]))
    if np.any(rows["y"] < 0):
        raise ValueError("Invalid complete newsvendor proxy")
    return rows


def archived_bridge(db, rows: dict, keep: np.ndarray, h: int, config: dict) -> dict:
    """Read the original Phase 3 references to reproduce the archived paired result."""
    candidates = config["point_candidates"]
    names = {
        "conventional": candidates["conventional"].get(str(h), candidates["conventional"]["default"]),
        "ses": f"ses_{candidates['ses_alpha'].get(str(h), candidates['ses_alpha']['default'])}",
    }
    desired = series_keys(rows["store_id"][keep], rows["product_id"][keep])
    values = {}
    for name, original in names.items():
        table = db.execute("""
            SELECT store_id,product_id,prediction FROM read_parquet(?)
            WHERE target_type='protection' AND horizon=? AND model_id=?
            ORDER BY store_id,product_id
        """, [str(BRIDGE), h, original]).fetchnumpy()
        keys = series_keys(table["store_id"], table["product_id"])
        pos = np.searchsorted(keys, desired)
        if np.any(pos == len(keys)) or not np.array_equal(keys[pos], desired):
            raise ValueError("Archived bridge point references differ in scoring keys")
        values[name] = table["prediction"][pos]
    return values


def bridge_plans(plans, archive, rows, keep, config, calibration, h, ratio):
    output = plans.copy()
    idx = quantile_column(np.array(config["quantile_levels"]), 1, ratio)
    buffer = calibration["buffers"][str(ratio)]["selected"]["buffer"]
    volume = rows["history_volume"][keep]
    patched = {}
    for name, pred in archive.items():
        patched[f"unbuffered__{name}"] = pred
        patched[f"buffered__{name}"] = pred + buffer
        patched[f"residual__{name}"] = residual_predict(
            calibration["models"][name], calibration["selected"], pred, volume, h,
        )[:, idx]
    patched[REFERENCE] = residual_predict(
        calibration["models"]["conventional"], "pooled_additive",
        archive["conventional"], volume, h,
    )[:, idx]
    for name, pred in patched.items():
        output[name] = plans[name].copy()
        output[name][keep] = pred
    return output


def evaluate_news(db, issued, h, config, config_id, calibration, path: Path | None):
    rows = newsvendor_table(db, issued, h, config)
    start, _ = limits(config, "assessment")
    bridge, _ = limits(config, "phase3_bridge")
    d = (rows["forecast_origin"].astype("datetime64[D]") - np.datetime64(start)).astype(int)
    is_bridge = rows["forecast_origin"].astype("datetime64[D]") == np.datetime64(bridge)
    primary = (d % h == 0) & rows["on_path"] & ~is_bridge
    expected_paths = db.execute("SELECT count(*) FROM complete_keys").fetchone()[0]
    if primary.sum() != expected_paths * (42 // h):
        raise ValueError("Primary newsvendor cohort has missing issued cases")
    groups = {
        "primary": primary, "daytime_clear": primary & rows["clear"],
        "available_roster": (d % h == 0) & rows["on_roster"] & ~is_bridge,
        "phase3_bridge": is_bridge,
        "phase3_bridge_recomputed_references": is_bridge,
        "low_volume": primary & (rows["history_volume"] < .5),
        "high_volume": primary & (rows["history_volume"] >= 2),
        "high_stockout_history": primary & (rows["history_flags"] >= .5),
    }
    if h > 1:
        groups["alternate_alignment"] = (d % h == 1) & rows["on_path"] & ~is_bridge
    report = {}
    originals = archived_bridge(db, rows, is_bridge, h, config)
    writer = bridge_writer = None
    try:
        for ratio in config["newsvendor"]["ratios"]:
            plans = split_forecasts(rows, ratio, calibration, config)
            archived = bridge_plans(plans, originals, rows, is_bridge, config, calibration, h, ratio)
            results = {}
            for group, valid in groups.items():
                if not valid.any():
                    continue
                active = archived if group == "phase3_bridge" else plans
                details = {
                    name: cost_details(rows["y"][valid], plan[valid], 1, ratio)
                    for name, plan in active.items()
                }
                ref = details[REFERENCE]["mean_loss"]
                for detail in details.values():
                    detail["relative_delta_vs_pooled_conventional"] = (
                        detail["mean_loss"] / ref - 1 if ref > 1e-12 else None
                    )
                results[group] = details
            result = {"groups": results}
            if h == 3 and ratio == 4:
                for label, keep, active in (
                    ("primary", primary, plans), ("phase3_bridge", is_bridge, archived),
                    ("phase3_bridge_recomputed_references", is_bridge, plans),
                ):
                    observed = rows["y"][keep]
                    result[f"point_{label}"] = {
                        name: error_totals(observed, plan[keep]) |
                        error_profile(observed, plan[keep]) | {
                            "mae": float(np.mean(np.abs(plan[keep] - observed))),
                            "mse": float(np.mean((plan[keep] - observed)**2)),
                            "wpe": float(np.sum(plan[keep] - observed) / observed.sum())
                            if observed.sum() else None,
                        }
                        for name, plan in active.items() if name.startswith("unbuffered__")
                    }
                y = rows["y"][primary]
                losses = {n: np.maximum(q[primary] - y, 0) + ratio * np.maximum(y - q[primary], 0)
                          for n, q in plans.items()}
                result["paired_store_intervals"] = {
                    f"{a} minus {b}": paired_store_interval(
                        losses[a] - losses[b], rows["store_id"][primary], config["seed"],
                        config["resources"]["bootstrap_draws"],
                    ) for a, b in PAIRS
                }
                prior = json.loads(Path("outputs/phase3/assessment.json").read_text(
                    encoding="utf-8",
                ))["diagnostics"]["protection_3"]
                bridge_metrics = results["phase3_bridge"]
                for method, registered in (
                    ("conventional", "mean7"), ("ridge_standard", "ridge_standard"),
                    ("ridge_stockout", "ridge_stockout_fixed"),
                ):
                    points = result["point_phase3_bridge"][f"unbuffered__{method}"]
                    historic = prior[registered]["all"]
                    if (points["cases"] != historic["cases"]
                            or not np.isclose(points["wape"], historic["wape"], rtol=0, atol=1e-10)
                            or not np.isclose(
                                bridge_metrics[f"unbuffered__{method}"]["mean_loss"],
                                historic["newsvendor"]["4"]["mean_loss"], rtol=0, atol=1e-10,
                            )):
                        raise ValueError("Original Phase 3 paired newsvendor case did not reproduce")
            report[str(ratio)] = result
            if path is not None:
                if writer is None:
                    n = int(primary.sum())
                    iq = pa.dictionary(pa.int8(), pa.string())
                    schema = pa.schema([
                        ("store_id", pa.int64()), ("product_id", pa.int64()),
                        ("forecast_origin", pa.date32()), ("protection_period", pa.uint8()),
                        ("scenario_id", iq), ("configuration_id", iq), ("observed_proxy", pa.float64()),
                        ("policy_id", iq), ("forecast_model_id", iq), ("uncertainty_method", iq),
                        ("feature_set_id", iq), *((c, pa.float64()) for c in (
                            "order_qty", "overage_qty", "underage_qty", "overage_penalty",
                            "underage_penalty", "decision_loss",
                        )),
                    ])
                    if not n:
                        raise ValueError("Matched newsvendor cohort is empty")
                    writer = pq.ParquetWriter(path, schema, compression="zstd")
                    if h == 3:
                        bridge_writer = pq.ParquetWriter(path.with_name("phase3-bridge-cases-3.parquet"),
                                                          schema, compression="zstd")
                write_news_cases(writer, rows, primary, plans, ratio, h, config_id)
                if bridge_writer is not None:
                    write_news_cases(bridge_writer, rows, is_bridge, archived, ratio, h, config_id)
    finally:
        if writer is not None:
            writer.close()
        if bridge_writer is not None:
            bridge_writer.close()
    return report


def replay_for_horizon(issued, h, path, config, config_id, calibration, case_file):
    start, end = limits(config, "assessment")
    keys = series_keys(issued["store_id"], issued["product_id"])
    dates = issued["forecast_origin"].astype("datetime64[D]")
    keep = ((dates >= np.datetime64(start)) & (dates <= np.datetime64(end)) & np.isin(
        keys, series_keys(path["store_id"][::42], path["product_id"][::42]),
    ))
    ix = np.flatnonzero(keep)
    idx = ix[np.lexsort((dates[ix], keys[ix]))]
    rows = {name: values[idx] for name, values in issued.items()}
    if not all(np.array_equal(rows[a], path[b]) for a, b in (
        ("store_id", "store_id"), ("product_id", "product_id"), ("forecast_origin", "day"),
    )):
        raise ValueError("A sequential policy issuance is missing or misaligned")
    demand = path["y"].reshape(-1, 42)
    prior = path["prior"][::42]
    run_in = config["sequential"]["warmup_days"]
    result = {}
    primary_case_writer = None
    try:
        for scenario in SCENARIOS:
            if scenario.protection != h:
                continue
            ratio = int(scenario.shortage / scenario.holding)
            plans = split_forecasts(rows, ratio, calibration, config)
            plans = {n: a.reshape(demand.shape) for n, a in plans.items()}
            plans["static__conventional"] = np.broadcast_to(h * prior[:, None], demand.shape)
            plans["constant__conventional"] = np.broadcast_to(
                scenario.review * prior[:, None], demand.shape,
            )
            policies = {name: (name, config["sequential"]["initial_stock_days"] * prior, None, 0)
                        for name in plans}
            if scenario == SCENARIOS[0]:
                for name in (REFERENCE, "residual__ridge_stockout", "direct__stockout"):
                    policies[f"{name}:empty_start"] = (name, np.zeros_like(prior), None, 0)
                    policies[f"{name}:incoming_day_1"] = (name, 2 * prior, prior[:, None], 0)
                    policies[f"{name}:last_3_days_runoff"] = (name, 2 * prior, None, 3)
            scores, cell_losses = {}, {}
            scenario_id = f"l{scenario.lead}-r{scenario.review}-b{ratio}"
            for name, (base, initial, incoming, runoff) in policies.items():
                q = plans[base]
                ledger = forecast_replay(demand, q, h, initial, scenario,
                                         constant=base.startswith("constant"), incoming=incoming,
                                         runoff=runoff)
                verify_ledger(ledger, demand, scenario.lead, incoming)
                scored = (scenario.holding * ledger.closing[:, run_in:] +
                          scenario.shortage * ledger.lost[:, run_in:])
                cost = replay_scores(ledger, scenario, run_in)
                if (not np.isclose(scored.sum(), cost["total_cost"])
                        or any(np.any(a < 0) for a in (
                            ledger.orders, ledger.lost, ledger.closing, ledger.receipts,
                        ))):
                    raise ValueError("Sequential cost or nonnegativity check failed")
                key = hashlib.sha256()
                for cell in (
                    ledger.orders, ledger.receipts, ledger.fulfilled, ledger.lost,
                    ledger.closing, ledger.terminal_pipeline,
                ):
                    key.update(cell.astype("<f8").tobytes())
                cost.update({
                    "ledger_sha256": key.hexdigest(), "fulfilled_quantity": float(
                        ledger.fulfilled[:, run_in:].sum(),
                    ), "lost_proxy_quantity": float(ledger.lost[:, run_in:].sum()),
                    "cost_with_extra_terminal_holding": cost["total_cost"] +
                    scenario.holding * cost["terminal_stock"],
                })
                scores[name] = cost
                if scenario == SCENARIOS[0] and name == base:
                    cell_losses[name] = scored.mean(axis=1)
                    if case_file is not None:
                        count = demand.size
                        table = pa.table({
                            "store_id": path["store_id"], "product_id": path["product_id"],
                            "origin": pa.array(path["day"].astype("datetime64[D]"), type=pa.date32()),
                            "scenario_id": constant_text(scenario_id, count),
                            "policy_id": constant_text(name, count),
                            "configuration_id": constant_text(config_id, count),
                            "scored": np.tile(np.arange(42) >= run_in, len(demand)),
                            "proxy": path["y"], "forecast_stock_target": q.reshape(-1),
                            "opening": ledger.opening.reshape(-1),
                            "receipts": ledger.receipts.reshape(-1),
                            "inventory_position": ledger.position.reshape(-1),
                            "quantity_ordered": ledger.orders.reshape(-1),
                            "fulfilled": ledger.fulfilled.reshape(-1),
                            "shortage": ledger.lost.reshape(-1),
                            "closing": ledger.closing.reshape(-1),
                            "holding_penalty": scenario.holding * ledger.closing.reshape(-1),
                            "shortage_penalty": scenario.shortage * ledger.lost.reshape(-1),
                            "scenario_cost": (scenario.holding * ledger.closing +
                                              scenario.shortage * ledger.lost).reshape(-1),
                        })
                        if primary_case_writer is None:
                            primary_case_writer = pq.ParquetWriter(
                                case_file, table.schema, compression="zstd",
                            )
                        primary_case_writer.write_table(table, row_group_size=65536)
            ref = scores[REFERENCE]["mean_cost"]
            for score in scores.values():
                score["relative_delta_vs_pooled_conventional"] = (
                    score["mean_cost"] / ref - 1 if ref > 1e-12 else None
                )
            result[scenario_id] = {"scenario": asdict(scenario), "policies": scores}
            if scenario == SCENARIOS[0]:
                result[scenario_id]["paired_store_intervals"] = {
                    f"{a} minus {b}": paired_store_interval(
                        cell_losses[a] - cell_losses[b], path["store_id"][::42], config["seed"],
                        config["resources"]["bootstrap_draws"],
                    ) for a, b in PAIRS
                }
    finally:
        if primary_case_writer is not None:
            primary_case_writer.close()
    return result


def evaluate(db, config, config_id, *, reload=False):
    t0 = perf_counter()
    mount_inputs(db, config_id)
    forecast_manifest = verify_files(FORECASTS, config_id)
    expected = verify_files(DECISIONS, config_id) if reload else None
    if not reload and DECISIONS.exists():
        raise FileExistsError(DECISIONS)
    trajectory, audit = seal_paths(db, config)
    news, replay = {}, {}
    with TemporaryDirectory(prefix=".decide-", dir=ROOT) as scratch:
        stage = Path(scratch) / "decisions"
        stage.mkdir()
        for h in (3, *(h for h in config["protection_periods"] if h != 3)):
            if h not in config["newsvendor"]["horizons"] and h not in {s.protection for s in SCENARIOS}:
                continue
            calibration = json.loads(
                (FORECASTS / f"calibration-{h}.json").read_text(encoding="utf-8"),
            )
            forecasts = pq.read_table(FORECASTS / f"protection-{h}.parquet")
            issued = {name: col.to_numpy(zero_copy_only=False)
                      for name, col in zip(forecasts.column_names, forecasts.columns, strict=True)}
            if h in config["newsvendor"]["horizons"]:
                news[str(h)] = evaluate_news(
                    db, issued, h, config, config_id, calibration,
                    None if reload else stage / f"newsvendor-cases-{h}.parquet",
                )
            if h in {s.protection for s in SCENARIOS}:
                replay.update(replay_for_horizon(
                    issued, h, trajectory, config, config_id, calibration,
                    None if reload or h != SCENARIOS[0].protection else stage / "primary-replay.parquet",
                ))
            print(f"Phase 4 evaluated decisions at protection {h}", flush=True)
        if len(replay) != 13:
            raise ValueError("Scenario set is incomplete")
        chosen_policy = json.loads(
            (FORECASTS / "calibration-3.json").read_text(encoding="utf-8"),
        )["policy_development"]["4"]
        selected = min(chosen_policy, key=lambda key: (chosen_policy[key]["mean_loss"], key))
        content = {
            "configuration_id": config_id, "trajectory": audit, "newsvendor": news,
            "sequential": replay, "preferred_policy_from_policy_development": selected,
        }
        save_json(stage / "results.json", content)
        result = {
            "configuration_id": config_id, "trajectory": audit, "scenario_count": len(replay),
            "results_sha256": digest(stage / "results.json"), "peak_bytes": peak_working_set(),
            "elapsed_seconds": perf_counter() - t0,
        }
        if reload:
            if result["results_sha256"] != expected["results_sha256"]:
                raise ValueError("Decision replay failed exact aggregate and ledger-hash reproduction")
        else:
            result |= {"files": manifest_files(stage), "forecast_horizons": forecast_manifest["horizons"]}
            save_json(stage / "manifest.json", result)
            stage.rename(DECISIONS)
    return result
