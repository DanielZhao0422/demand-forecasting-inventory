"""Reconcile canonical official keys and score sealed predictions after gated parity."""

import argparse
import csv
import math
import re
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from demand_inventory.final_protocol import OFFICIAL_END, OFFICIAL_START, verify_official_keys
from demand_inventory.freshretail_phase3_data import digest
from demand_inventory.phase5 import ASSETS, load_freeze, verify_banks
from demand_inventory.phase5_access import (
    KEY,
    AccessLog,
    connection,
    read_bundle,
    read_json,
    same_schema,
    write_bundle,
    write_json,
)
from demand_inventory.phase5_official import (
    OFFICIAL_LABELS,
    PSD_START,
    asset_event,
    official_metrics,
    psd_history,
    roster_contract,
)

MANIFEST = Path("docs/phase5c_official_keys_manifest.json")
LOCK = Path("docs/phase5c_official_keys_lock.sha256")
ORIGINAL = Path("outputs/phase5a/protected/final-v1")
EXECUTION = "final-v1-official-keys-v1"
OUTPUT = Path("outputs/phase5c") / EXECUTION
STAGE = "official-score-correction"
SOURCE_KEY = ("store_id", "product_id", "dt")


def identifier(value):
    if type(value) is int:
        number = value
    elif isinstance(value, str) and len(value) <= 19 and re.fullmatch(r"0|[1-9][0-9]*", value):
        number = int(value)
    else:
        raise ValueError("Invalid or ambiguous official identifier")
    if not 0 <= number <= 2**63 - 1:
        raise ValueError("Official identifier outside nonnegative int64 range")
    return number


def day_key(value):
    if type(value) is date:
        day = value
    elif isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        day = date.fromisoformat(value)
    else:
        raise ValueError("Noncanonical official date")
    if not OFFICIAL_START <= day <= OFFICIAL_END:
        raise ValueError("Official date outside the frozen forecast window")
    return day


def key_index(rows):
    originals = set()
    indices = {}
    for index, raw in enumerate(rows):
        store, product, day = raw
        key = (identifier(store), identifier(product), day_key(day))
        if raw in originals:
            raise ValueError("Duplicate original official composite key")
        if key in indices:
            raise ValueError("Official composite key normalization collision")
        originals.add(raw)
        indices[key] = index
    return indices


def rows_for(table, columns):
    return list(zip(*(table[field].to_pylist() for field in columns), strict=True))


def align(roster, table, columns=SOURCE_KEY):
    indices = key_index(rows_for(table, columns))
    if len(roster) != len(set(roster)) or indices.keys() != set(roster):
        raise ValueError("Official logical key sets do not match one-to-one")
    return table.take(pa.array([indices[key] for key in roster], type=pa.int64()))


def inspect_keys(target_path, reference_path):
    target, reference = (pq.read_table(path, columns=list(SOURCE_KEY))
                         for path in (target_path, reference_path))
    target_rows, ref_rows = (rows_for(table, SOURCE_KEY) for table in (target, reference))
    roster = list(key_index(target_rows))
    aligned = align(roster, reference)
    return {
        "rows": len(roster), "unique_pairs": len({key[:2] for key in roster}),
        "coverage": "identical canonical key sets, unique before and after normalization",
        "raw_keys_match_after_alignment": target_rows == rows_for(aligned, SOURCE_KEY),
        "schemas": [{name: str(table.schema.field(name).type) for name in SOURCE_KEY}
                    for table in (target, reference)],
    }


def amendment():
    key, config = load_freeze()
    checksum = digest(MANIFEST)
    if checksum != LOCK.read_text(encoding="ascii").split()[0]:
        raise ValueError("Official correction lock mismatch")
    spec = read_json(MANIFEST)
    if spec["parent_manifest_sha256"] != key or spec["execution"] != EXECUTION:
        raise ValueError("Correction is linked to a different frozen execution")
    for path, expected in spec["hashes"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Preserved or corrected artifact differs: {path}")
    return checksum, key, config, spec


def sealed_predictions(key, config):
    banks = verify_banks(ORIGINAL, key)
    roster_path = ORIGINAL / "official-roster" / "receipt.json"
    history_path = ORIGINAL / "official-history" / "receipt.json"
    prediction_path = ORIGINAL / "official-issued" / "receipt.json"
    _, table = read_bundle(roster_path, key, "official-roster", KEY)
    roster = roster_contract(table, "operational")
    info, predictions = read_bundle(prediction_path, key, "official-predictions", (*KEY, *config["models"]))
    if (info["setting"], info["roster"], info["history"], info["bank"]) != (
        "operational", digest(roster_path), digest(history_path), banks["final"],
    ):
        raise ValueError("Prediction information setting or original receipt mismatch")
    if rows_for(predictions, KEY) != roster:
        raise ValueError("Sealed prediction rows differ from original roster")
    for model in config["models"]:
        values = predictions[model].to_pylist()
        verify_official_keys(roster, dict(zip(roster, values, strict=True)))
        with (prediction_path.parent / f"{model}.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader) != ["store_id", "product_id", "dt", "prediction"]:
                raise ValueError(f"Original prediction export header mismatch: {model}")
            csv_rows = [(identifier(s), identifier(p), day_key(dt), float(y))
                        for s, p, dt, y in reader]
        if csv_rows != [(*k, v) for k, v in zip(roster, values, strict=True)]:
            raise ValueError(f"Original CSV prediction differs from sealed Parquet: {model}")
    return roster, predictions


def checked_labels(roster, target, reference, expected_psd, sample_count):
    t = align(roster, target)
    r = align(roster, reference)
    actual = t["sale_amount"].to_numpy()
    flags = t["stock_hour6_22_cnt"].to_numpy()
    organizer_psd = r["psd"].to_numpy()
    if any(k[:2] not in expected_psd for k in roster):
        raise ValueError("Missing pair history required by organizer PSD")
    psd = np.array([expected_psd[k[:2]] for k in roster])
    if not np.array_equal(actual, r["sale_amount"].to_numpy()):
        raise ValueError("Official normalized sales parity failed")
    if not np.array_equal(flags, r["stock_hour6_22_cnt"].to_numpy()):
        raise ValueError("Official daytime stockout-count parity failed")
    if not np.allclose(psd, organizer_psd, rtol=1e-12, atol=1e-12):
        raise ValueError("Official PSD parity failed at frozen tolerance")
    target_mask = (psd >= 0) & (flags == 0)
    reference_mask = (organizer_psd >= 0) & (r["stock_hour6_22_cnt"].to_numpy() == 0)
    if not np.array_equal(target_mask, reference_mask) or int(target_mask.sum()) != sample_count:
        raise ValueError("Official mask or published scoring population parity failed")
    if not np.isfinite(actual).all() or not (actual >= 0).all() or not actual[target_mask].sum() > 0:
        raise ValueError("Invalid reference scoring cohort")
    labels = pa.table({
        **{name: pa.array(values) for name, values in zip(KEY, zip(*roster, strict=True), strict=True)},
        "sale_amount": r["sale_amount"], "stock_hour6_22_cnt": r["stock_hour6_22_cnt"], "psd": r["psd"],
    })
    same_schema(labels, OFFICIAL_LABELS)
    return labels


def independent_scores(predictions, labels, roster, models, frozen):
    scored = [(i, y) for i, (y, flag, psd) in enumerate(zip(
        labels["sale_amount"].to_pylist(), labels["stock_hour6_22_cnt"].to_pylist(),
        labels["psd"].to_pylist(), strict=True,
    )) if flag == 0 and psd >= 0]
    count = len(scored)
    volume = math.fsum(y for _, y in scored)
    if count < 1 or volume <= 0:
        raise ValueError("Independent metric check found invalid scoring support")
    if frozen["scored_series"] != len({roster[i][:2] for i, _ in scored}):
        raise ValueError("Independent metric check found a different series population")
    for model in models:
        values = predictions[model].to_pylist()
        errors = [values[i] - y for i, y in scored]
        absolute = math.fsum(abs(e) for e in errors)
        observed = frozen["metrics"][model]
        if (observed["required"], observed["scored"]) != (len(roster), count):
            raise ValueError("Independent metric check found a different row population")
        expected = {"observed": volume, "wape": absolute / volume, "wpe": math.fsum(errors) / volume,
                    "mae": absolute / count, "mse": math.fsum(e * e for e in errors) / count}
        if not all(math.isclose(observed[k], v, rel_tol=1e-12, abs_tol=1e-12) for k, v in expected.items()):
            raise ValueError(f"Independent official metric check failed: {model}")


def score(approval):
    checksum, key, config, spec = amendment()
    assets = read_json(ASSETS)
    data = assets["official"]
    target_path = Path(data["target"]["file"])
    reference_path = Path(data["reference"]["file"])
    prediction_digest = spec["prediction_receipt_sha256"]
    if prediction_digest != digest(ORIGINAL / "official-issued" / "receipt.json"):
        raise ValueError("Amendment does not reference the sealed official prediction receipt")
    roster, predictions = sealed_predictions(key, config)
    target_keys, reference_keys = (pq.read_table(p, columns=list(SOURCE_KEY))
                                  for p in (target_path, reference_path))
    align(roster, target_keys)
    reference_keys = align(roster, reference_keys)
    if len(roster) != data["target"]["expected_rows"]:
        raise ValueError("Unexpected official prediction population")
    OUTPUT.mkdir(parents=True)
    log = AccessLog(OUTPUT / "access.jsonl", EXECUTION, checksum)
    with asset_event(log, STAGE, target_path, data["target"]["sha256"], approval, checksum,
                     prediction=prediction_digest) as event:
        meta = read_json(Path(data["reference_metadata"]["file"]))
        train = read_json(Path(assets["historical"]["manifest"]))
        train_path = Path(train["file"])
        if (target_path.stat().st_size != data["target"]["bytes"]
                or digest(target_path) != data["target"]["sha256"]
                or digest(train_path) != train["sha256"]
                or meta["protocol"] != data["protocol"]
                or meta["train_sha256"] != train["sha256"]
                or meta["eval_sha256"] != data["target"]["sha256"]
                or meta["reference_sha256"] != digest(reference_path)
                or meta["psd_start"] != str(PSD_START) or meta["context_cutoff"] != str(OFFICIAL_START)
                or meta["target_rows"] != len(roster)):
            raise ValueError("Organizer reference revision, coverage or checksum mismatch")
        with connection() as db:
            db.read_parquet(str(train_path)).project(
                "store_id, product_id, CAST(dt AS DATE) AS day, sale_amount",
            ).filter("day >= DATE '2025-06-02' AND day < DATE '2025-07-14'").create_view("daily")
            expected_psd = psd_history(db)
        target = pq.read_table(target_path, columns=[*SOURCE_KEY, "sale_amount", "stock_hour6_22_cnt"])
        reference = pq.read_table(reference_path, columns=[*SOURCE_KEY, *OFFICIAL_LABELS[3:]])
        labels = checked_labels(roster, target, reference, expected_psd, meta["sample_cnt"])
        corrected = official_metrics(predictions, labels, roster, config["models"])
        independent_scores(predictions, labels, roster, config["models"], corrected)
        key_receipt = write_bundle(OUTPUT / "key-reconciliation", pa.table({
            **{name: predictions[name] for name in KEY},
            **{f"reference_{name}": reference_keys[name] for name in SOURCE_KEY},
            **{f"target_{name}": column for name, column in zip(
                SOURCE_KEY, align(roster, target_keys).columns, strict=True,
            )},
        }), config=checksum, kind="official-key-reconciliation", prediction=prediction_digest)
        label_receipt = write_bundle(OUTPUT / "official-labels", labels, config=checksum,
                                     kind="official-labels", prediction=prediction_digest)
        event.update(released=event["requested"], label_cutoff=str(OFFICIAL_END),
                     release_receipt=digest(label_receipt))
        result_hash = write_json(OUTPUT / "official-results.json", corrected | {
            "configuration": checksum, "parent_configuration": key,
            "predictions": prediction_digest, "reference": meta["reference_sha256"],
            "keys": digest(key_receipt), "labels": digest(label_receipt),
            "independent_metric_check": "passed",
            "parity": "digests, dates, logical keys, exact sales and flags, PSD, mask and support passed",
        })
        event["scoring_receipt"] = result_hash
    amendment()
    return result_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-keys", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--approval", type=Path)
    args = parser.parse_args()
    if args.inspect_keys:
        assets = read_json(ASSETS)["official"]
        print(inspect_keys(Path(assets["target"]["file"]), Path(assets["reference"]["file"])))
    elif args.validate:
        checksum, key, config, _ = amendment()
        roster, _ = sealed_predictions(key, config)
        print({"amendment_sha256": checksum, "sealed_prediction_rows_per_model": len(roster),
               "models": config["models"]})
    else:
        print(score(args.approval))


if __name__ == "__main__":
    main()
