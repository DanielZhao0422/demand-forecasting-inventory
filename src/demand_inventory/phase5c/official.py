"""Reconcile canonical official keys and score sealed predictions after gated parity."""

import argparse
import math
import re
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from demand_inventory.final_protocol import OFFICIAL_END, OFFICIAL_START
from demand_inventory.freshretail_phase3_data import digest
from demand_inventory.phase5 import ASSETS, load_freeze
from demand_inventory.phase5_access import (
    KEY,
    read_json,
    same_schema,
)
from demand_inventory.phase5_official import (
    OFFICIAL_LABELS,
)
from demand_inventory.research_archive import ORIGINAL_ID, frozen_checkout, run_frozen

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
    root = frozen_checkout()
    _, config = load_freeze()
    checksum = digest(root / MANIFEST)
    if checksum != (root / LOCK).read_text(encoding="ascii").split()[0]:
        raise ValueError("Official correction lock mismatch")
    spec = read_json(root / MANIFEST)
    if spec["parent_manifest_sha256"] != ORIGINAL_ID or spec["execution"] != EXECUTION:
        raise ValueError("Correction is linked to a different frozen execution")
    for path, expected in spec["hashes"].items():
        if digest(root / path) != expected:
            raise ValueError(f"Preserved or corrected artifact differs: {path}")
    return checksum, ORIGINAL_ID, config, spec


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
        print(run_frozen("demand_inventory.phase5c.official", "--validate"))
    else:
        command = ("--approval", str(args.approval.resolve())) if args.approval else ()
        print(run_frozen("demand_inventory.phase5c.official", *command))


if __name__ == "__main__":
    main()
