"""Official-key issuance and gated reference parity, independent of historical scoring."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa

from demand_inventory.final_protocol import (
    OFFICIAL_END,
    OFFICIAL_START,
    approved_forecast_fields,
    official_score,
    verify_official_keys,
)
from demand_inventory.freshretail_phase3_data import digest
from demand_inventory.phase5_access import (
    DAY,
    KEY,
    authorize,
    read_bundle,
    read_json,
    same_schema,
    write_bundle,
    write_json,
)
from demand_inventory.phase5_worker import array, forecast, staged_history, verify_bank

OFFICIAL_LABELS = (*KEY, "sale_amount", "stock_hour6_22_cnt", "psd")
PSD_START = OFFICIAL_START - 42 * DAY


def keys(table):
    return list(zip(*(table[n].to_pylist() for n in KEY), strict=True))


def roster_contract(table, setting):
    same_schema(table, approved_forecast_fields(setting))
    roster = keys(table)
    verify_official_keys(roster, dict.fromkeys(roster, 0.))
    counts = defaultdict(int)
    for store, product, _ in roster:
        if min(store, product) < 0:
            raise ValueError("Invalid official keys")
        counts[store, product] += 1
    if set(counts.values()) != {7}:
        raise ValueError("Every official series requires all seven dates")
    for name in approved_forecast_fields(setting)[3:]:
        if not np.isfinite(array(table, name)).all():
            raise ValueError("Invalid permitted benchmark weather")
    return roster


def projection(db, path: Path, fields: tuple[str, ...]):
    columns = ["CAST(dt AS DATE) AS day" if name == "day" else name for name in fields]
    return db.execute(
        f"SELECT {', '.join(columns)} FROM read_parquet(?) ORDER BY store_id,product_id,day",
        [str(path)],
    ).to_arrow_table()


def psd_history(db):
    """Mean over recorded dates in the documented 42-day window."""
    rows = db.execute("""
        SELECT store_id,product_id,avg(sale_amount) FROM daily
        WHERE day>=? AND day<? GROUP BY 1,2 ORDER BY 1,2
    """, [PSD_START, OFFICIAL_START]).fetchall()
    return {(s, p): y for s, p, y in rows}


def official_metrics(predictions, label_table, roster, model_names):
    same_schema(label_table, OFFICIAL_LABELS)
    actual_keys = keys(label_table)
    if actual_keys != roster or keys(predictions) != roster:
        raise ValueError("Official labels and predictions require the same sealed keys")
    y, flags, psd = (array(label_table, n) for n in OFFICIAL_LABELS[3:])
    eligible = (psd >= 0) & (flags == 0)
    results = {}
    for model in model_names:
        values = verify_official_keys(roster, dict(zip(roster, array(predictions, model), strict=True)))
        metrics = official_score(y, values, psd, flags)
        if metrics["wape"] is None or not all(np.isfinite(metrics[k]) for k in ("wape", "wpe", "mae", "mse")):
            raise ValueError("Invalid reference scoring cohort or numerical overflow")
        results[model] = metrics
    return {"scored_series": len({k[:2] for k, use in zip(roster, eligible, strict=True) if use}),
            "metrics": results}


def fallback(history):
    product, store, total = defaultdict(list), defaultdict(list), []
    for s, p, d, y in zip(*(history[n].to_pylist() for n in (*KEY, "sale_amount")), strict=True):
        if OFFICIAL_START - 28 * DAY <= d < OFFICIAL_START:
            product[p].append(y)
            store[s].append(y)
            total.append(y)
    if not total:
        raise ValueError("No authorized official cold-start context")
    return {p: float(np.mean(x)) for p, x in product.items()}, {
        s: float(np.mean(x)) for s, x in store.items()}, float(np.mean(total))


def issue_official(roster_receipt, history_receipt, bank_path, destination, key, config, schedule, source):
    info, table = read_bundle(roster_receipt, key, "official-roster")
    if info["setting"] != "operational":
        raise ValueError("The frozen official model bank uses the operational setting")
    roster = roster_contract(table, "operational")
    history = staged_history(history_receipt, key, OFFICIAL_START, source)
    bank = verify_bank(bank_path, config, key, schedule, OFFICIAL_START, source, final=True)
    prediction = forecast(history, OFFICIAL_START, bank_path, bank, config, key, daily=True)
    daily = prediction.filter(pa.array(array(prediction, "kind") == "day"))
    keyed = list(zip(daily["store_id"].to_pylist(), daily["product_id"].to_pylist(),
                     daily["horizon"].to_pylist(), strict=True))
    product, store, global_mean = fallback(history)
    offered = [(s, p, (d-OFFICIAL_START).days+1) for s, p, d in roster]
    known = set(keyed)
    fallback_count = sum(k not in known for k in offered)
    values = {name: dict(zip(keyed, array(daily, name), strict=True)) for name in config["models"]}
    result = table
    for name, forecasts in values.items():
        estimates = [
            forecasts.get((s, p, h), product.get(p, store.get(s, global_mean))) for s, p, h in offered
        ]
        verify_official_keys(roster, dict(zip(roster, estimates, strict=True)))
        result = result.append_column(name, pa.array(estimates))
    receipt = write_bundle(destination, result, config=key, kind="official-predictions",
                           setting="operational", roster=digest(roster_receipt),
                           history=digest(history_receipt), bank=digest(bank_path / "bank.json"),
                           fallback_count=fallback_count)
    for name in config["models"]:
        with (destination / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("store_id", "product_id", "dt", "prediction"))
            writer.writerows((*k, v) for k, v in zip(roster, array(result, name), strict=True))
    return receipt


def asset_event(log, stage, path, asset_sha, approval, config, *, prediction=None):
    from contextlib import contextmanager

    @contextmanager
    def gate():
        event = {"stage": stage, "purpose": stage, "asset": str(path), "asset_sha256": asset_sha,
                 "origin": str(OFFICIAL_START), "requested": [str(OFFICIAL_START), str(OFFICIAL_END)],
                 "released": None, "feature_cutoff": str(OFFICIAL_START-DAY), "label_cutoff": None,
                 "prediction_receipt": prediction, "release_receipt": None, "scoring_receipt": None}
        try:
            authorize(approval, config, stage, log.execution, asset_sha)
            yield event
        except Exception as error:
            log.append(**event, status="denied", reason=str(error))
            raise
        else:
            log.append(**event, status="success")
    return gate()


def release_roster(broker, root, data, key, approval):
    asset = data["target"]
    path = Path(asset["file"])
    with asset_event(broker.log, "official-roster", path, asset["sha256"], approval, key) as event:
        if path.stat().st_size != asset["bytes"] or digest(path) != asset["sha256"]:
            raise ValueError("Official asset integrity failure")
        table = projection(broker.db, path, KEY)
        roster = roster_contract(table, "operational")
        if len(roster) != asset["expected_rows"]:
            raise ValueError("Official key row count differs from publisher record")
        receipt = write_bundle(root / "official-roster", table, config=key, kind="official-roster",
                               setting="operational", asset=asset["sha256"])
        event.update(released=event["requested"], release_receipt=digest(receipt))
        return receipt


def score_official(broker, root, config, data, key, approval, bank_hash):
    roster_path = root / "official-roster" / "receipt.json"
    prediction_path = root / "official-issued" / "receipt.json"
    _, table = read_bundle(roster_path, key, "official-roster", KEY)
    roster = roster_contract(table, "operational")
    info, pred = read_bundle(prediction_path, key, "official-predictions", (*KEY, *config["models"]))
    if (info["setting"] != "operational" or info["roster"] != digest(roster_path)
            or info["bank"] != bank_hash
            or info["history"] != digest(root / "official-history" / "receipt.json")
            or keys(pred) != roster):
        raise ValueError("Official predictions did not match the approved roster")
    for model in config["models"]:
        verify_official_keys(roster, dict(zip(roster, array(pred, model), strict=True)))
    asset = data["target"]
    path = Path(asset["file"])
    with asset_event(broker.log, "official-score-labels", path, asset["sha256"], approval, key,
                     prediction=digest(prediction_path)) as event:
        if digest(path) != asset["sha256"]:
            raise ValueError("Official asset integrity failure")
        meta = read_json(Path(data["reference_metadata"]["file"]))
        reference = Path(data["reference"]["file"])
        if (meta["protocol"] != data["protocol"] or meta["train_sha256"] != broker.source["sha256"]
                or meta["eval_sha256"] != asset["sha256"] or meta["reference_sha256"] != digest(reference)
                or meta["psd_start"] != str(PSD_START) or meta["context_cutoff"] != str(OFFICIAL_START)):
            raise ValueError("Organizer reference revision or checksum mismatch")
        target = projection(broker.db, path, OFFICIAL_LABELS[:-1])
        expected_psd = psd_history(broker.db)
        if any(k[:2] not in expected_psd for k in roster):
            raise ValueError("Missing pair history required by organizer PSD")
        candidate = target.append_column("psd", pa.array([expected_psd[k[:2]] for k in roster]))
        upstream = projection(broker.db, reference, OFFICIAL_LABELS)
        if (keys(target) != roster or keys(upstream) != roster or
                not np.array_equal(array(candidate, "sale_amount"), array(upstream, "sale_amount")) or
                not np.array_equal(array(candidate, "stock_hour6_22_cnt"),
                                   array(upstream, "stock_hour6_22_cnt")) or
                not np.allclose(array(candidate, "psd"), array(upstream, "psd"), rtol=1e-12, atol=1e-12)):
            raise ValueError("Official source and published reference lack parity")
        label_receipt = write_bundle(root / "official-labels", upstream, config=key,
                                     kind="official-labels", prediction=digest(prediction_path),
                                     reference=meta["reference_sha256"])
        event.update(released=event["requested"], label_cutoff=str(OFFICIAL_END),
                     release_receipt=digest(label_receipt))
        score = official_metrics(pred, read_bundle(label_receipt, key, "official-labels")[1],
                                 roster, config["models"])
        if (meta["target_rows"] != len(roster) or any(
                result["scored"] != meta["sample_cnt"] for result in score["metrics"].values()
        )):
            raise ValueError("Official scoring support differs from published reference")
        result = write_json(root / "official-results.json", score | {
            "predictions": digest(prediction_path), "configuration": key,
            "reference": meta["reference_sha256"], "labels": digest(label_receipt),
        })
        event["scoring_receipt"] = result
        return result
