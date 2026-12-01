"""Frozen fixed-calendar scoring, shared trajectories and paired cluster contrasts."""

import hashlib
from collections import defaultdict
from dataclasses import asdict
from datetime import timedelta

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from demand_inventory.decision_policies import cost_details, forecast_replay, issued_plans
from demand_inventory.forecast_diagnostics import error_profile
from demand_inventory.forecast_metrics import point_scores
from demand_inventory.freshretail_phase2 import verify_ledger
from demand_inventory.freshretail_phase3_data import digest
from demand_inventory.inventory import SCENARIOS, replay_scores
from demand_inventory.phase5_access import (
    LABELS,
    connection,
    hash_value,
    read_bundle,
    write_json,
)
from demand_inventory.phase5_worker import (
    LEARNED,
    array,
    pair_keys,
    prediction_contract,
    quantile_columns,
)
from demand_inventory.probabilistic import distribution_scores, residual_fit

BOOTSTRAP = {"draws": 1000, "seed": 20261129, "percentiles": [.025, .975],
             "unit": "store", "calendar": "fixed"}
SENSITIVITIES = ("empty_start", "incoming_day_1", "last_3_days_runoff", "terminal_holding")


def scenario_id(scenario):
    return f"l{scenario.lead}-r{scenario.review}-b{scenario.shortage:g}"


def contrasts(config):
    """Expand registered contrast families before outcome access."""
    registry = []

    def add(section, case, target, h, population, metric, candidate, reference, rq,
            interpretation, *, primary=False, confounds=()):
        registry.append({
            "id": "|".join(map(str, (section, case, target, h, population, candidate, reference))),
            "section": section, "scenario": case, "target": target, "horizon": h,
            "population": population, "metric": metric, "candidate": candidate,
            "reference": reference, "rq": rq, "interpretation": interpretation,
            "class": "primary" if primary else ("sensitivity" if population in (
                "available", "shifted", "daytime-clear", *SENSITIVITIES,
            ) or (section == "sequential" and case != scenario_id(SCENARIOS[0]))
                or (section == "newsvendor" and (case != "u4" or h != 3)) else "secondary"),
            "keys": ["store_id", "product_id", "forecast_origin"],
            "aggregation": "sum absolute error / sum observed" if metric == "wape" else "case mean",
            "direction": "lower", "uncertainty": "paired store percentile bootstrap",
            "confounds": list(confounds),
        })

    for target, horizons in (("day", [0, *config["daily_horizons"]]),
                             ("protection", config["protection_periods"])):
        for h in horizons:
            for model in LEARNED:
                for reference in ("conventional", "ses"):
                    add("point", "historical", target, h, "observed", "wape", model, reference,
                        "RQ1", "Forecast-family comparison", confounds=("family", "features"))
            for model in ("ridge", "boost"):
                add("point", "historical", target, h, "observed", "wape", f"{model}_stockout",
                    f"{model}_standard", "RQ2", "Matched historical stockout feature comparison")
    quantiles = quantile_columns(config)
    for h in config["protection_periods"]:
        for arm in quantiles:
            if arm != "pooled__conventional":
                add("probability", "historical", "protection", h, "observed", "pinball", arm,
                    "pooled__conventional", "RQ4", "Distribution accuracy versus fixed reference",
                    confounds=("may change point family, features or uncertainty procedure",))
    controlled = tuple(config["newsvendor"]["primary_forecast_contrast"])
    practical = (config["newsvendor"]["practical_policy_from_development"],
                 config["newsvendor"]["fixed_comparison_reference"])
    pairs = [(controlled[0], controlled[1], "RQ3", "Same conventional OOF adjustment", ("family", "features")),
             (practical[0], practical[1], "RQ3/RQ4", "Combined practical performance",
              ("family", "stockout features", "residual calibration")),
             ("unbuffered__ridge_stockout", "unbuffered__conventional", "RQ3",
              "Unbuffered point forecasts", ("family", "features"))]
    for model in config["models"]:
        pairs.append((f"residual__{model}", f"unbuffered__{model}", "RQ4",
                      "Residual versus unbuffered point", ()))
    for architecture in ("ridge", "boost"):
        for rule in ("residual", "unbuffered", "buffered"):
            pairs.append((f"{rule}__{architecture}_stockout", f"{rule}__{architecture}_standard",
                          "RQ2/RQ3", "Matched feature arms", ()))
    for features in ("standard", "stockout"):
        pairs.append((f"direct__{features}", f"residual__boost_{features}", "RQ4",
                      "Direct versus residual uncertainty", ("training sample", "objective")))
    pairs += [("direct__stockout", "direct__standard", "RQ2/RQ4", "Matched direct quantiles", ()),
              ("residual__conventional", "pooled__conventional", "RQ4",
               "Grouped versus pooled calibration", ()),
              ("empirical__conventional", "pooled__conventional", "RQ4",
               "Empirical versus pooled residual calibration", ())]
    for h in config["newsvendor"]["horizons"]:
        for ratio in config["newsvendor"]["ratios"]:
            populations = ["complete", "available", "daytime-clear"] + (["shifted"] if h > 1 else [])
            for population in populations:
                for a, b, rq, why, confounds in pairs:
                    add("newsvendor", f"u{ratio}", "protection", h, population, "loss", a, b, rq, why,
                        primary=(h, ratio, population, (a, b)) == (3, 4, "complete", controlled),
                        confounds=confounds)
    for scenario in SCENARIOS:
        for a, b, rq, why, confounds in pairs + [
            ("static_base_stock", practical[1], "RQ4", "Static base-stock reference", ("policy",)),
            ("constant_order", practical[1], "RQ4", "Constant-order reference", ("policy",)),
        ]:
            add("sequential", scenario_id(scenario), "protection", scenario.protection, "complete",
                "cost", a, b, rq, why, primary=scenario == SCENARIOS[0] and (a, b) == practical,
                confounds=confounds)
    # Retain the Phase 4 sensitivity arms, including both registered decision contrasts.
    for sensitivity in SENSITIVITIES:
        checks = [*pairs[:2],
                  ("residual__ridge_stockout", practical[1], "RQ4", "Grouped ridge sensitivity",
                   ("family", "features", "residual calibration")),
                  ("direct__stockout", practical[1], "RQ4", "Direct quantile sensitivity",
                   ("family", "features", "objective", "sample"))]
        for a, b, rq, why, confounds in checks:
            add("sequential", scenario_id(SCENARIOS[0]), "protection", 2, sensitivity,
                "cost", a, b, rq, why, confounds=confounds)
    return registry


def paired_interval(a, b, denominator, stores, *, draws=1000, seed=20261129):
    """Recompute pooled statistics from paired cluster sums on every draw."""
    if not (a.shape == b.shape == denominator.shape == stores.shape) or not len(a):
        raise ValueError("Paired store inputs are misaligned or empty")
    if not all(np.isfinite(x).all() and (x >= 0).all() for x in (a, b, denominator)):
        raise ValueError("Invalid paired contributions")
    groups, index = np.unique(stores, return_inverse=True)
    rng = np.random.default_rng(seed)
    weight = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=draws)
    sample = weight @ np.column_stack([np.bincount(index, weights=v) for v in (a, b, denominator)])
    winner, base, support = sample.T
    ratio = support > 0
    relative = ratio & (base > 1e-12 * support)

    def percentiles(values):
        return np.quantile(values, BOOTSTRAP["percentiles"]).tolist() if len(values) else None

    return {"stores": len(groups), "draws": draws, "seed": seed,
            "absolute_interval": percentiles((winner[ratio] - base[ratio]) / support[ratio]),
            "relative_interval": percentiles(winner[relative] / base[relative] - 1),
            "undefined_absolute_draws": int((~ratio).sum()),
            "undefined_relative_draws": int((~relative).sum())}


def verify_predictions(paths, dates, key, config, *, bank_hash, calibration_hash, monday_origins=(),
                       direct=None):
    if len(paths) != len(dates):
        raise ValueError("Missing or unexpected prediction receipt")
    direct = bool(calibration_hash) if direct is None else direct
    digests = []
    for path, day in zip(paths, dates, strict=True):
        info, table = read_bundle(path, key, "predictions")
        daily = day in monday_origins
        if (info["origin"] != str(day) or info["bank"] != bank_hash
                or info["calibration"] != calibration_hash or info["daily"] != daily
                or info["calibrated"] != bool(calibration_hash)
                or info["direct"] != direct
                or info["setting"] != "operational-shared-exogenous"):
            raise ValueError("Prediction receipt differs from the scheduled bank or targets")
        pairs = pair_keys(table.slice(0, info["pair_count"]))
        if hash_value(pairs) != info["pairs_sha256"]:
            raise ValueError("Prediction population digest mismatch")
        prediction_contract(table, day, pairs, config, daily=daily,
                            calibrated=bool(calibration_hash), direct=direct)
        digests.append(digest(path))
    return hash_value(digests)


def matched_query(db, path, kind, h, first, last):
    offsets = range(h) if kind == "protection" else [h - 1]
    joins = " ".join(
        f"LEFT JOIN truth d{i} ON (p.store_id,p.product_id,p.origin+{i})="
        f"(d{i}.store_id,d{i}.product_id,d{i}.day)"
        for i in offsets
    )
    total = "+".join(f"d{i}.sale_amount" for i in offsets)
    clear = " AND ".join(f"d{i}.stock_hour6_22_cnt=0" for i in offsets)
    return db.execute(
        f"SELECT p.*, {total} AS y, {clear} AS clear FROM read_parquet(?) p {joins}"
        " WHERE kind=? AND horizon=? AND origin>=? AND origin+?<=? "
        " ORDER BY origin,store_id,product_id",
        [[str(p.parent / "data.parquet") for p in path], kind, h, first, h - 1, last],
    ).to_arrow_table()


def register_labels(db, table, first, last):
    values = array(table, "sale_amount")
    flags = array(table, "stock_hour6_22_cnt")
    days = array(table, "day")
    if (not len(table) or not np.all(np.isfinite(values) & (values >= 0))
            or not np.all((flags >= 0) & (flags <= 16) & (flags == np.floor(flags)))
            or not np.all((days >= np.datetime64(first)) & (days <= np.datetime64(last)))):
        raise ValueError("Invalid released scoring observations")
    db.register("truth", table)
    if db.execute("SELECT count(DISTINCT (store_id,product_id,day)) FROM truth").fetchone()[0] != len(table):
        raise ValueError("Duplicate scoring keys")


def calibrate(label_receipt, paths, destination, key, config, schedule, bank_hash, prediction_chain):
    meta, labels = read_bundle(label_receipt, key, "calibration-labels", LABELS)
    first, last = schedule.calibration_start, schedule.calibration_end
    if (meta["first"], meta["last"], meta["predictions"]) != (str(first), str(last), prediction_chain):
        raise ValueError("Calibration label receipt differs from scheduled OOF issuance")
    horizons = {}
    with connection() as db:
        register_labels(db, labels, first, last)
        for h in config["protection_periods"]:
            block = matched_query(db, paths, "protection", h, first, last)
            block = block.filter(pa.array(np.isfinite(array(block, "y"))))
            y = array(block, "y")
            states = {model: residual_fit(
                y, array(block, model), array(block, "mean28"), array(block, "origin"),
                schedule.earlier_fit, (first, last), h, np.asarray(config["quantile_levels"]),
                config["calibration"]["residual_parameters"],
            ) for model in config["models"]}
            horizons[str(h)] = {"models": states,
                                "buffer_scale": float(np.abs(y - array(block, "conventional")).mean())}
    return write_json(destination, {
        "config": key, "earlier_bank": bank_hash, "fit_at": str(schedule.calibration_fit),
        "period": [str(first), str(last)], "selected": config["calibration"]["residual_methods"],
        "labels": digest(label_receipt), "predictions": prediction_chain, "horizons": horizons,
    })


def smoke_check(label_receipt, paths, key, config, schedule, prediction_chain):
    """Earlier point and residual assessment on the pre-reserve smoke window."""
    first, last = schedule.calibration_fit, schedule.start - timedelta(days=1)
    meta, labels = read_bundle(label_receipt, key, "smoke-labels", LABELS)
    if (meta["first"], meta["last"], meta["predictions"]) != (str(first), str(last), prediction_chain):
        raise ValueError("Smoke-check label receipt differs from validated issuance")
    scores = {}
    with connection() as db:
        register_labels(db, labels, first, last)
        for h in config["protection_periods"]:
            batch = matched_query(db, paths, "protection", h, first, last)
            block = take_mask(batch, np.isfinite(array(batch, "y")))
            y = array(block, "y")
            if not len(y):
                raise ValueError("Smoke-check horizon lacks matched labels")
            scores[str(h)] = {"issued": len(batch), "scored": len(y), "mae": {
                model: float(np.abs(y - array(block, model)).mean()) for model in config["models"]
            }, "residual_checks": {
                arm: distribution_scores(y, np.column_stack([array(block, n) for n in columns]),
                                         np.asarray(config["quantile_levels"]))
                for arm, columns in quantile_columns(config).items() if arm.startswith("residual__")
            }}
    return scores


class Score:
    def __init__(self, registry):
        self.registry = defaultdict(list)
        for entry in registry:
            slot = tuple(entry[n] for n in ("section", "scenario", "target", "horizon", "population"))
            self.registry[slot].append(entry)
        self.evidence = {}

    def compare(self, slot, losses, denominator, stores):
        for entry in self.registry.pop(slot, []):
            candidate, reference = (losses[entry[arm]] for arm in ("candidate", "reference"))
            total = denominator.sum()
            a, b = (float(v.sum() / total) if total else None for v in (candidate, reference))
            difference = a - b if a is not None else None
            relative = a / b - 1 if b and b > 1e-12 else None
            self.evidence[entry["id"]] = {
                "candidate": a, "reference": b, "absolute_delta": difference,
                "percentage_point_delta": 100 * difference if entry["metric"] == "wape"
                and difference is not None else None,
                "relative_delta": relative, "cases": len(stores),
                "denominator": float(total),
                "scored_series_days": int(total) if entry["section"] == "sequential" else None,
                "uncertainty": paired_interval(candidate, reference, denominator, stores, **{
                    k: BOOTSTRAP[k] for k in ("draws", "seed")
                }),
            }

    def empty(self, slot):
        for entry in self.registry.pop(slot, []):
            if entry["class"] == "primary":
                raise ValueError(f"Required primary contrast has no matched support: {entry['id']}")
            self.evidence[entry["id"]] = {"cases": 0, "status": "undefined on empty common support"}


def point_and_probability(db, paths, config, schedule, bank_path, score, segments):
    levels = np.asarray(config["quantile_levels"])
    scales_table = pq.read_table(bank_path / "scales.parquet")
    scale_by_pair = dict(zip(pair_keys(scales_table), array(scales_table, "scale"), strict=True))
    outputs = {}
    daily_blocks = []
    eligible_paths = [paths[schedule.dates().index(day)] for day in schedule.monday_origins]
    for kind, horizons in (("day", config["daily_horizons"]),
                           ("protection", config["protection_periods"])):
        for h in horizons:
            table = matched_query(db, eligible_paths, kind, h, schedule.start, schedule.end)
            mask = np.isfinite(array(table, "y"))
            support = int(mask.sum())
            if not support:
                raise ValueError("Forecast target has no matched observations")
            block = table.filter(pa.array(mask))
            y = array(block, "y")
            store = array(block, "store_id")
            pair = pair_keys(block)
            series = np.asarray(pair, dtype=np.int64)
            series = series[:, 0] * (1 << 32) + series[:, 1]
            scale = np.asarray([scale_by_pair.get(p, np.nan) for p in pair])
            p = {m: array(block, m) for m in config["models"]}
            if kind == "day":
                daily_blocks.append((y, store, series, scale, p, len(table)))
            q = {arm: np.column_stack([array(block, n) for n in columns])
                 for arm, columns in quantile_columns(config).items()} if kind == "protection" else {}
            raw = {arm: np.column_stack([array(block, f"raw__{n}") for n in columns])
                   for arm, columns in quantile_columns(config).items()
                   if kind == "protection" and arm.startswith("direct")}
            slot = ("historical", kind, h, "observed")
            score.compare(("point", *slot), {m: np.abs(y-v) for m, v in p.items()}, y, store)
            if q:
                score.compare(("probability", *slot), {
                    m: np.maximum((y[:, None]-v)*levels, (y[:, None]-v)*(levels-1)).mean(axis=1)
                    for m, v in q.items()
                }, np.ones(len(y)), store)
            groups = {"all": np.ones(len(y), dtype=bool)}
            for name, cutoffs in segments.items():
                cut = np.digitize(array(block, name), cutoffs)
                groups.update({f"{name}:{i}": cut == i for i in range(len(cutoffs) + 1)})
            groups |= {f"origin:{d}": array(block, "origin") == np.datetime64(d)
                       for d in schedule.monday_origins}
            outputs[f"{kind}-{h}"] = {"issued": len(table), "observed": support,
                "missing_actuals": len(table)-support, "groups": {
                    name: {"point": {m: point_scores(y[g], v[g], series[g], scale[g]) |
                                     error_profile(y[g], v[g]) for m, v in p.items()},
                           "probability": {m: distribution_scores(y[g], v[g], levels, series[g])
                                           for m, v in (q | {f"raw__{m}": v for m,v in raw.items()}).items()}}
                    for name, g in groups.items() if g.any()
                }}
    outcome, store, series, scale = (
        np.concatenate([b[i] for b in daily_blocks]) for i in range(4)
    )
    point = {m: np.concatenate([b[4][m] for b in daily_blocks]) for m in config["models"]}
    score.compare(("point", "historical", "day", 0, "observed"),
                  {m: np.abs(outcome-v) for m, v in point.items()}, outcome, store)
    issued = sum(b[5] for b in daily_blocks)
    outputs["daily-pooled"] = {"issued": issued, "observed": len(outcome),
                               "missing_actuals": issued - len(outcome),
                               "point": {m: point_scores(outcome, v, series, scale) |
                                         error_profile(outcome, v) for m, v in point.items()}}
    return outputs


def plans(block, config, calibration, h, ratio):
    scale = calibration["horizons"][str(h)]["buffer_scale"]
    multiplier = config["newsvendor"]["buffer_multipliers_by_period_ratio"][str(h)][str(int(ratio))]
    return issued_plans(
        {m: array(block, m) for m in config["models"]},
        {m: np.column_stack([array(block, c) for c in columns])
         for m, columns in quantile_columns(config).items()},
        np.asarray(config["quantile_levels"]), scale * multiplier, 1, ratio,
    )


def take_mask(table, keep):
    return table.filter(pa.array(keep))


def newsvendor(db, paths, config, calibration, schedule, score, prior, complete, protected):
    results = {}
    for h in config["newsvendor"]["horizons"]:
        merged = matched_query(db, paths, "protection", h, schedule.start, schedule.end)
        block = take_mask(merged, np.isfinite(array(merged, "y")))
        pair = pair_keys(block)
        offset = (array(block, "origin") - np.datetime64(schedule.start)).astype(int)
        entire = np.asarray([p in complete for p in pair])
        enrolled = np.asarray([p in prior for p in pair])
        aligned = offset % h == 0
        groups = {"complete": aligned & entire, "available": aligned & enrolled,
                  "daytime-clear": aligned & entire & np.asarray(block["clear"].to_pylist(), dtype=bool)}
        if h > 1:
            groups["shifted"] = (offset % h == 1) & entire
        if groups["complete"].sum() != len(complete) * (len(schedule.dates()) // h):
            raise ValueError("Incomplete matched newsvendor support")
        if protected and h == 3 and groups["complete"].sum() != 121534:
            raise ValueError("Protected three-day support differs from lock")
        for ratio in config["newsvendor"]["ratios"]:
            issued = plans(block, config, calibration, h, ratio)
            for population, keep in groups.items():
                slot = ("newsvendor", f"u{ratio}", "protection", h, population)
                if not keep.any():
                    score.empty(slot)
                    continue
                y = array(block, "y")[keep]
                row = {m: cost_details(y, q[keep], 1, ratio) for m, q in issued.items()}
                losses = {m: np.maximum(q[keep] - y, 0) + ratio * np.maximum(y - q[keep], 0)
                          for m, q in issued.items()}
                score.compare(slot, losses, np.ones(len(y)), array(block, "store_id")[keep])
                results[f"{h}|u{ratio}|{population}"] = row
    return results


def sequential(db, paths, demand, pairs, prior, schedule, config, calibration, score):
    output = {}
    ids = np.asarray([p[0] for p in pairs])
    warmup = config["sequential"]["warmup_days"]
    mean = np.asarray([prior[p] for p in pairs])
    db.register("cohort", pa.table({"store_id": [p[0] for p in pairs],
                                   "product_id": [p[1] for p in pairs]}))
    forecasts = [str(p.parent / "data.parquet") for p in paths]
    expected = [(pair, origin) for pair in pairs for origin in schedule.dates()]
    for h in sorted({s.protection for s in SCENARIOS}):
        block = db.execute("""
            SELECT p.* FROM read_parquet(?) p SEMI JOIN cohort c USING (store_id,product_id)
            WHERE kind='protection' AND horizon=? ORDER BY store_id,product_id,origin
        """, [forecasts, h]).to_arrow_table()
        if list(zip(pair_keys(block), block["origin"].to_pylist(), strict=True)) != expected:
            raise ValueError("Incomplete or misaligned sequential forecasts")
        for scenario in (s for s in SCENARIOS if s.protection == h):
            issued = plans(block, config, calibration, h, scenario.shortage)
            issued |= {"static_base_stock": np.repeat(mean * h, demand.shape[1]),
                       "constant_order": np.repeat(mean * scenario.review, demand.shape[1])}
            for variant in ("complete", *SENSITIVITIES) if scenario == SCENARIOS[0] else ("complete",):
                per_policy, losses = {}, {}
                for name, q in issued.items():
                    initial = np.zeros_like(mean) if variant == "empty_start" else mean * 2
                    incoming = mean[:, None] if variant == "incoming_day_1" else None
                    book = forecast_replay(demand, q.reshape(demand.shape), h, initial, scenario,
                                           constant=name == "constant_order", incoming=incoming,
                                           runoff=3 if variant == "last_3_days_runoff" else 0)
                    verify_ledger(book, demand, scenario.lead, incoming)
                    holding = scenario.holding * book.closing[:, warmup:]
                    shortage = scenario.shortage * book.lost[:, warmup:]
                    extra = scenario.holding * book.closing[:, -1] if variant == "terminal_holding" else 0
                    result = replay_scores(book, scenario, warmup)
                    by_path = (holding + shortage).sum(axis=1) + extra
                    if not np.isclose(result["total_cost"], float((holding+shortage).sum()), atol=1e-9):
                        raise ValueError("Sequential penalty reconciliation failed")
                    checksum = hashlib.sha256()
                    for v in vars(book).values():
                        checksum.update(np.asarray(v, dtype="<f8").tobytes())
                    losses[name] = by_path
                    per_policy[name] = result | {
                        "terminal_adjusted_total": float(by_path.sum()), "fingerprint": checksum.hexdigest(),
                        "fulfilled": float(book.fulfilled[:, warmup:].sum()),
                        "lost_proxy": float(book.lost[:, warmup:].sum()),
                        "weekly_mean_cost": {
                            str(schedule.dates()[warmup + i]): float((holding + shortage)[:, i:i+7].mean())
                            for i in range(0, demand.shape[1] - warmup, 7)
                        },
                    }
                offset = demand.shape[1] - warmup
                score.compare(("sequential", scenario_id(scenario), "protection", h, variant),
                              losses, np.full(len(pairs), offset), ids)
                best = min(r["terminal_adjusted_total"] for r in per_policy.values())
                output[f"{scenario_id(scenario)}|{variant}"] = {
                    "scenario": asdict(scenario), "paths": len(pairs),
                    "scored_series_days": len(pairs) * offset, "policies": per_policy,
                    "minimum_cost_policies": sorted(n for n, v in per_policy.items()
                                                     if v["terminal_adjusted_total"] == best),
                }
    return output


def historical_score(label_receipt, predictions, destination, key, config, schedule, bank_path,
                     calibration, chain, registry, segments, *, protected=False):
    meta, table = read_bundle(label_receipt, key, "score-labels", LABELS)
    if (meta["first"], meta["last"], meta["predictions"]) != (
        str(schedule.start), str(schedule.end), chain,
    ):
        raise ValueError("Scoring labels are not bound to sealed predictions")
    score = Score(registry)
    with connection() as db:
        register_labels(db, table, schedule.start, schedule.end)
        rows = db.execute("""
            SELECT store_id,product_id,mean28 FROM read_parquet(?)
            WHERE kind='protection' AND horizon=1 AND n28=28
            ORDER BY store_id,product_id
        """, [str(predictions[0].parent / "data.parquet")]).fetchall()
        prior = {(s, p): m for s, p, m in rows}
        records = db.execute("""
            SELECT store_id,product_id,list(sale_amount ORDER BY day) AS days
            FROM truth GROUP BY 1,2 HAVING count(*)=? ORDER BY 1,2
        """, [len(schedule.dates())]).fetchall()
        common = [((s, p), days) for s, p, days in records if (s, p) in prior]
        if not common:
            raise ValueError("Required complete matched trajectory population is empty")
        pairs, quantity = zip(*common, strict=True)
        demand = np.asarray(quantity, dtype=float)
        if protected and (len(prior), len(pairs), len(pairs) * (len(schedule.dates()) - 7)) != (
            9875, 8681, 303835,
        ):
            raise ValueError("Protected trajectory support differs from lock")
        trajectory = hashlib.sha256()
        for v in (np.asarray(pairs, dtype="<i8"), demand.astype("<f8")):
            trajectory.update(v.tobytes())
        trajectory.update("|".join(map(str, schedule.dates())).encode())
        origin = db.execute("""
            SELECT * FROM read_parquet(?) WHERE kind='protection' AND horizon=1 AND n28=28
            ORDER BY store_id,product_id
        """, [str(predictions[0].parent / "data.parquet")]).to_arrow_table()
        complete = set(pairs)
        retained = np.asarray([p in complete for p in pair_keys(origin)])
        attrition = {}
        for name, thresholds in segments.items():
            assignment = np.digitize(array(origin, name), thresholds)
            attrition[name] = [{"prior_eligible": int((assignment == i).sum()),
                                "complete": int(((assignment == i) & retained).sum())}
                               for i in range(len(thresholds) + 1)]
        output = {
            "configuration": key, "prediction_chain": chain, "labels": digest(label_receipt),
            "trajectory_sha256": trajectory.hexdigest(),
            "prior_eligible": len(prior), "complete": len(pairs),
            "attrition_by_origin_segment": attrition,
            "forecast": point_and_probability(db, predictions, config, schedule, bank_path, score, segments),
            "newsvendor": newsvendor(db, predictions, config, calibration, schedule, score,
                                    prior, complete, protected),
            "sequential": sequential(db, predictions, demand, pairs, prior, schedule, config,
                                     calibration, score),
            "evidence": score.evidence,
        }
    if score.registry:
        raise ValueError(f"Registered scoring groups omitted: {sorted(score.registry)}")
    return write_json(destination, output)
