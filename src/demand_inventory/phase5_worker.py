"""Origin worker using only released Parquet and verified local fitted models."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa

from demand_inventory.freshretail_forecasting import (
    PLAIN_FEATURES,
    STOCK_FEATURES,
    _build_calendar_features,
    baseline_paths,
)
from demand_inventory.freshretail_phase3 import versions
from demand_inventory.freshretail_phase3_data import digest
from demand_inventory.freshretail_phase4_data import dense_history, historical_quantiles
from demand_inventory.global_forecasting import predict, read_model, save_model, train
from demand_inventory.phase5_access import (
    DAY,
    HISTORY,
    check_dates,
    connection,
    hash_value,
    read_bundle,
    read_json,
    write_bundle,
    write_json,
)
from demand_inventory.probabilistic import rearrange, residual_predict

FEATURES = PLAIN_FEATURES + STOCK_FEATURES
LEARNED = ("ridge_standard", "ridge_stockout", "boost_standard", "boost_stockout")
STRATA = ("mean28", "zero_share", "flag_share28", "n28")
PKEY = ("store_id", "product_id", "origin", "kind", "horizon")


def targets(config: dict, daily: bool = True):
    return ([("day", h) for h in config["daily_horizons"]] if daily else []) + [
        ("protection", h) for h in config["protection_periods"]
    ]


def names(model: str):
    return FEATURES if model.endswith("stockout") else PLAIN_FEATURES


def quantile_columns(config: dict) -> dict:
    arms = [f"residual__{model}" for model in config["models"]]
    arms += ["pooled__conventional", "empirical__conventional", "direct__standard", "direct__stockout"]
    return {arm: [f"{arm}__q{i}" for i in range(len(config["quantile_levels"]))] for arm in arms}


def fit_specs(config: dict, final: bool):
    for kind, h in targets(config):
        for model in LEARNED:
            yield kind, h, model, None
        if final and kind == "protection":
            for model in ("boost_standard", "boost_stockout"):
                for i in range(len(config["quantile_levels"])):
                    yield kind, h, model, i


def model_key(kind, h, model, q):
    return f"{kind}-{h}-{model}" + ("" if q is None else f"-q{q}")


def array(table, name):
    return table[name].to_numpy(zero_copy_only=False)


def matrix(table, fields):
    return np.column_stack([array(table, name).astype(np.float32) for name in fields])


def staged_history(receipt: Path, key: str, origin: date, source: str):
    info, table = read_bundle(receipt, key, "history", HISTORY)
    first, last = (date.fromisoformat(info[k]) for k in ("first", "last"))
    if ((info["origin"], info["source"]) != (str(origin), source)
            or (first, last) != (origin - 56 * DAY, origin - DAY)):
        raise ValueError("Origin release cutoff or source mismatch")
    check_dates(table, first, last)
    return table


def feature_table(history: pa.Table, origin: date) -> pa.Table:
    with connection() as db:
        db.register("daily", history)
        unique, = db.execute(
            "SELECT count(DISTINCT (store_id,product_id,day)) FROM daily",
        ).fetchone()
        if unique != len(history):
            raise ValueError("History contains duplicate observation keys")
        _build_calendar_features(db, [origin], 1, 0)
        result = db.execute("SELECT * FROM features ORDER BY store_id,product_id").to_arrow_table()
    if not len(result):
        raise ValueError("Empty prediction population")
    return result


def fit_data(released, origins, fit_at, config):
    """Build the same feature and complete-target matrices without exposing scoring labels."""
    parts = []
    target_columns = []
    for kind, h in targets(config):
        args = [f"d{i}.sale_amount" for i in (range(h) if kind == "protection" else [h - 1])]
        target_columns.append(f"{' + '.join(args)} AS {kind}_{h}")
    joins = " ".join(
        f"LEFT JOIN daily d{i} ON d{i}.store_id=f.store_id AND d{i}.product_id=f.product_id "
        f"AND d{i}.day=f.origin+{i} AND d{i}.day < ?"
        for i in range(7)
    )
    with connection() as db:
        db.register("daily", released)
        for bucket in range(8):
            _build_calendar_features(db, origins, 8, bucket)
            parts.append(db.execute(
                f"SELECT f.origin,{', '.join('f.' + n for n in FEATURES)},"
                " md5_number_lower(concat_ws(':', f.store_id, f.product_id, 20261129)) % 4 AS sample,"
                f" {', '.join(target_columns)} FROM features f {joins}"
                " ORDER BY f.origin,f.store_id,f.product_id", [fit_at] * 7,
            ).to_arrow_table())
        first = origins[0]
        scales = db.execute("""
            SELECT a.store_id,a.product_id,avg(abs(a.sale_amount-b.sale_amount)) AS scale
            FROM daily a JOIN daily b ON (a.store_id,a.product_id,a.day-7) =
                (b.store_id,b.product_id,b.day)
            WHERE a.day >= ? AND a.day < ? GROUP BY 1,2 ORDER BY 1,2
        """, [first, fit_at]).to_arrow_table()
    return pa.concat_tables(parts), scales


def build_bank(receipt, destination, key, config, predictive, schedule, source):
    info, released = read_bundle(receipt, key, "fit", HISTORY)
    fit_at = date.fromisoformat(info["fit_at"])
    first, last = date.fromisoformat(info["first"]), date.fromisoformat(info["last"])
    if (fit_at not in (schedule.earlier_fit, schedule.start) or info["source"] != source
            or first != schedule.first_train - 56 * DAY or last != fit_at - DAY):
        raise ValueError("Fit release is outside registered schedule")
    check_dates(released, first, last)
    origins = [schedule.first_train + timedelta(weeks=i)
               for i in range((schedule.last_train - schedule.first_train).days // 7 + 1)
               if schedule.first_train + timedelta(weeks=i) < fit_at]
    table, scales = fit_data(released, origins, fit_at, config)
    destination.mkdir()
    import pyarrow.parquet as pq

    pq.write_table(scales, destination / "scales.parquet")
    x = matrix(table, FEATURES)
    feature_dates = array(table, "origin")
    sampled = array(table, "sample") == 0
    final = fit_at == schedule.start
    records = {}
    smoke = {}
    for kind, h, model, q in fit_specs(config, final):
        y = array(table, f"{kind}_{h}")
        mature = np.isfinite(y)
        if q is not None:
            mature &= sampled
        label_dates = feature_dates[mature] + np.timedelta64(h - 1, "D")
        if not len(label_dates) or label_dates.max() >= np.datetime64(fit_at):
            raise ValueError("Unmatured or absent training labels")
        features = names(model)
        algorithm = model.split("_")[0]
        candidate = config["point_candidates"][algorithm]
        fixed = predictive["boost_fixed"] if algorithm == "boost" else {}
        if q is not None:
            candidate = config["quantile_candidate"]
            fixed = fixed | {"objective": "quantile", "alpha": config["quantile_levels"][q]}
        model_id = model_key(kind, h, model, q)
        fitted = train(algorithm, x[mature, :len(features)], y[mature], features, candidate, fixed)
        records[model_id] = save_model(destination / model_id, fitted, {
            "configuration_id": key, "algorithm": algorithm, "feature_names": list(features),
            "max_feature_observation": str(feature_dates[mature].max() - np.timedelta64(1, "D")),
            "max_label": str(label_dates.max()), "candidate": candidate, "fixed": fixed,
            "target": [kind, h], "quantile": q, "fit_rows": int(mature.sum()),
        })
        if q is not None:
            coverage = feature_dates >= np.datetime64(schedule.calibration_fit)
            check = predict(fitted, x[coverage, :len(features)])
            if not len(check):
                raise ValueError("Direct quantile execution check has no eligible weekly keys")
            smoke[model_id] = len(check)
    return write_json(destination / "bank.json", {
        "bank_id": "final" if final else "earlier", "config": key,
        "registry": config["feature_registry"], "revision": config["source_revision"],
        "source": source, "fit_at": str(fit_at), "first_weekly_origin": str(origins[0]),
        "last_weekly_origin": str(origins[-1]), "versions": versions(),
        "permitted": [str(fit_at), str(schedule.end + DAY if final else schedule.start - DAY)],
        "models": records, "fit_release": digest(receipt),
        "direct_coverage_only": smoke,
        "scales_sha256": digest(destination / "scales.parquet"),
    })


def verify_bank(path, config, key, schedule, origin, source, *, final):
    bank = read_json(path / "bank.json")
    fit = schedule.start if final else schedule.earlier_fit
    expected_end = schedule.end + DAY if final else schedule.start - DAY
    specs = {model_key(*spec): spec for spec in fit_specs(config, final)}
    if (bank["config"] != key or bank["source"] != source or bank["fit_at"] != str(fit)
            or bank["registry"] != config["feature_registry"]
            or bank["revision"] != config["source_revision"]
            or bank["bank_id"] != ("final" if final else "earlier")
            or bank["permitted"] != [str(fit), str(expected_end)]
            or not fit <= origin <= expected_end or specs.keys() != bank["models"].keys()
            or bank["versions"] != versions()
            or digest(path / "scales.parquet") != bank["scales_sha256"]):
        raise ValueError("Wrong or unavailable model bank")
    for model_id, (kind, h, model, q) in specs.items():
        record = bank["models"][model_id]
        if (record["configuration_id"] != key or record["target"] != [kind, h]
                or record["feature_names"] != list(names(model)) or record["quantile"] != q
                or record["algorithm"] != model.split("_")[0]
                or not record["max_feature_observation"] < str(fit)
                or not record["max_label"] < str(fit)):
            raise ValueError("Model receipt contains unavailable labels or incompatible features")
    return bank


def verify_calibration(path, key, config, schedule, origin, earlier_hash):
    content = read_json(path)
    if (content["config"] != key or content["earlier_bank"] != earlier_hash
            or content["fit_at"] != str(schedule.calibration_fit)
            or not schedule.calibration_fit <= origin
            or content["period"] != [str(schedule.calibration_start), str(schedule.calibration_end)]
            or content["selected"] != config["calibration"]["residual_methods"]
            or set(content["horizons"]) != set(map(str, config["protection_periods"]))):
        raise ValueError("Calibration receipt is unavailable or incompatible")
    for h, values in content["horizons"].items():
        if set(values["models"]) != set(config["models"]):
            raise ValueError("Calibration family coverage mismatch")
        for state in values["models"].values():
            if (state["latest_label_end"] > str(schedule.calibration_end)
                    or state["fit_on"] != str(schedule.earlier_fit) or state["horizon"] != int(h)
                    or state["levels"] != config["quantile_levels"]
                    or state["calibration"] != content["period"]):
                raise ValueError("Calibration state includes unavailable labels")
    return content


def forecast(history, origin, bank_path, bank, config, key, *, daily, calibration=None,
             include_direct=True, features=None):
    table = feature_table(history, origin) if features is None else features
    x = matrix(table, FEATURES)
    hist = dense_history(table["history56"].combine_chunks())
    clear = x[:, -1]
    paths = baseline_paths(hist, clear, alpha=.1)
    ses_long = baseline_paths(hist, clear, alpha=.2)["ses"]
    levels = np.asarray(config["quantile_levels"])
    quantiles = quantile_columns(config)
    rows = []
    for kind, h in targets(config, daily):
        conventional = config["point_candidates"]["conventional"]
        recipe = conventional.get(str(h), conventional["default"]) if kind == "protection" else "mean7"
        ses = ses_long if kind == "protection" and h == 7 else paths["ses"]
        points = {"conventional": paths[recipe], "ses": ses}
        points = {n: v[:, h - 1] if kind == "day" else v[:, :h].sum(axis=1)
                  for n, v in points.items()}
        for model in LEARNED:
            model_id = model_key(kind, h, model, None)
            fitted = read_model(bank_path / model_id, key, bank["models"][model_id])
            points[model] = predict(fitted, x[:, :len(names(model))])
        result = {
            "store_id": table["store_id"], "product_id": table["product_id"],
            "origin": pa.array([origin] * len(x), type=pa.date32()),
            "kind": [kind] * len(x), "horizon": np.full(len(x), h, dtype=np.int8),
        } | {n: x[:, FEATURES.index(n)].astype(np.float64) for n in STRATA} | points
        issued = {}
        if kind == "protection" and calibration:
            volume = result["mean28"]
            states = calibration["horizons"][str(h)]["models"]
            issued = {f"residual__{n}": residual_predict(
                state, calibration["selected"][str(h)], points[n], volume, h,
            ) for n, state in states.items()}
            pooled = residual_predict(states["conventional"], "pooled_additive",
                                      points["conventional"], volume, h)
            empirical, count = historical_quantiles(hist, h, levels)
            minimum = config["calibration"]["empirical_parameters"]["minimum_complete_windows"]
            issued |= {"pooled__conventional": pooled,
                       "empirical__conventional": np.where(count[:, None] >= minimum, empirical, pooled)}
            if include_direct:
                for model in ("boost_standard", "boost_stockout"):
                    columns = []
                    for i in range(len(levels)):
                        mid = model_key(kind, h, model, i)
                        fitted = read_model(bank_path / mid, key, bank["models"][mid])
                        columns.append(fitted.predict(x[:, :len(names(model))], num_threads=4))
                    raw = np.column_stack(columns)
                    arm = f"direct__{model.split('_')[1]}"
                    issued[arm] = rearrange(raw)
                    result |= {f"raw__{column}": raw[:, i]
                               for i, column in enumerate(quantiles[arm])}
        for arm, columns in quantiles.items():
            if arm in issued and (np.diff(issued[arm], axis=1) < 0).any():
                raise ValueError("Issued quantiles cross")
            result |= {column: issued[arm][:, i] if arm in issued else
                       pa.nulls(len(x), type=pa.float64()) for i, column in enumerate(columns)}
            if arm.startswith("direct") and arm not in issued:
                result |= {f"raw__{column}": pa.nulls(len(x), type=pa.float64()) for column in columns}
        rows.append(pa.table(result).select(list(PKEY) + list(STRATA) + config["models"] +
                                            [n for cols in quantiles.values() for n in cols] +
                                            [f"raw__{n}" for arm, cols in quantiles.items()
                                             if arm.startswith("direct") for n in cols]))
    return pa.concat_tables(rows)


def pair_keys(table):
    return list(zip(array(table, "store_id").tolist(), array(table, "product_id").tolist(), strict=True))


def prediction_contract(table, origin, pairs, config, *, daily, calibrated, direct):
    expected = targets(config, daily)
    qcols = quantile_columns(config)
    fields = (list(PKEY) + list(STRATA) + config["models"] +
              [n for cols in qcols.values() for n in cols] +
              [f"raw__{n}" for arm, cols in qcols.items() if arm.startswith("direct") for n in cols])
    if (table.column_names != fields or not pairs or len(set(pairs)) != len(pairs)
            or len(table) != len(pairs) * len(expected)):
        raise ValueError("Missing, duplicate or unexpected prediction keys")
    for i, (kind, h) in enumerate(expected):
        block = table.slice(i * len(pairs), len(pairs))
        if (pair_keys(block) != pairs or not np.all(array(block, "origin") == np.datetime64(origin))
                or set(array(block, "kind")) != {kind} or set(array(block, "horizon")) != {h}):
            raise ValueError("Prediction keys or target definition mismatch")
        for col in config["models"] + list(STRATA):
            if not np.all(np.isfinite(array(block, col)) & (array(block, col) >= 0)):
                raise ValueError("Invalid forecast or origin diagnostic")
        for arm, cols in qcols.items():
            required = kind == "protection" and calibrated and (direct or not arm.startswith("direct"))
            for col in cols:
                if required:
                    values = array(block, col)
                    if not np.all(np.isfinite(values) & (values >= 0)):
                        raise ValueError("Missing or invalid required quantile")
                    if arm.startswith("direct") and not np.isfinite(array(block, f"raw__{col}")).all():
                        raise ValueError("Invalid unrearranged direct quantile")
                elif block[col].null_count != len(block):
                    raise ValueError("Unregistered quantile prediction")
                elif arm.startswith("direct") and block[f"raw__{col}"].null_count != len(block):
                    raise ValueError("Unregistered raw quantile prediction")
            if required and (np.diff(np.column_stack([array(block, n) for n in cols]), axis=1) < 0).any():
                raise ValueError("Registered quantile levels have crossed")


def issue(receipt, destination, bank_path, key, config, schedule, source, origin, *,
          daily, final, calibration_path=None, earlier_hash=None):
    history = staged_history(receipt, key, origin, source)
    bank = verify_bank(bank_path, config, key, schedule, origin, source, final=final)
    cal = verify_calibration(calibration_path, key, config, schedule, origin, earlier_hash
                             ) if calibration_path else None
    eligible = feature_table(history, origin)
    pairs = pair_keys(eligible)
    if hash_value(pairs) != read_json(receipt)["pairs_sha256"]:
        raise ValueError("Worker population differs from the release broker's eligible keys")
    predictions = forecast(history, origin, bank_path, bank, config, key,
                           daily=daily, calibration=cal, include_direct=final, features=eligible)
    prediction_contract(predictions, origin, pairs, config, daily=daily,
                        calibrated=cal is not None, direct=final)
    return write_bundle(destination, predictions, kind="predictions", config=key, origin=str(origin),
                        release=digest(receipt), bank=digest(bank_path / "bank.json"),
                        calibration=digest(calibration_path) if calibration_path else None,
                        pairs_sha256=hash_value(pairs), pair_count=len(pairs), daily=daily,
                        calibrated=cal is not None, direct=final, setting="operational-shared-exogenous")
