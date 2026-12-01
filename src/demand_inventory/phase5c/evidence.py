"""Augment preserved Phase 5B evidence with a same-case exploratory comparison."""

import argparse
from pathlib import Path

import numpy as np

from demand_inventory.freshretail_phase3_data import digest
from demand_inventory.phase5 import load_freeze, prediction_paths
from demand_inventory.phase5_access import (
    DAY,
    AccessLog,
    Schedule,
    connection,
    read_json,
    write_json,
)
from demand_inventory.phase5_scoring import paired_interval
from demand_inventory.phase5c.official import EXECUTION, ORIGINAL, OUTPUT, amendment

OLD_REGISTRY = Path("outputs/phase5b/final-v1/evidence_registry.json")
HISTORICAL_PROOF = Path("outputs/phase5a/final-v1-historical-verification.json")


def matched_forecast_cases(config, result):
    schedule = Schedule.from_config(config)
    dates = schedule.dates()[::3]
    paths = prediction_paths(ORIGINAL, "issued", dates)
    labels = str(ORIGINAL / "scoring-labels/data.parquet")
    with connection() as db:
        db.read_parquet(labels).create_view("truth")
        joined = db.execute(f"""
            WITH complete AS (
                SELECT store_id, product_id FROM truth
                WHERE day BETWEEN ? AND ? GROUP BY 1,2 HAVING count(DISTINCT day)=42
            ), enrolled AS (
                SELECT p.store_id, p.product_id FROM read_parquet(?) p
                SEMI JOIN complete USING (store_id, product_id)
                WHERE p.kind='protection' AND p.horizon=1 AND p.n28=28
            )
            SELECT p.store_id,p.product_id,p.origin,
                   d0.sale_amount + d1.sale_amount + d2.sale_amount AS y,
                   {", ".join("p." + name for name in config["models"])}
            FROM read_parquet(?) p SEMI JOIN enrolled USING (store_id,product_id)
            JOIN truth d0 ON (p.store_id, p.product_id, p.origin)=(d0.store_id,d0.product_id,d0.day)
            JOIN truth d1 ON (p.store_id, p.product_id, p.origin+1)=(d1.store_id,d1.product_id,d1.day)
            JOIN truth d2 ON (p.store_id, p.product_id, p.origin+2)=(d2.store_id,d2.product_id,d2.day)
            WHERE kind='protection' AND horizon=3 AND p.origin IN (SELECT unnest(?::DATE[]))
              AND p.origin+2 <= ?
            ORDER BY p.store_id,p.product_id,p.origin
        """, [schedule.start, schedule.end, str(paths[0].parent / "data.parquet"),
              [str(p.parent / "data.parquet") for p in paths], dates, schedule.end]).to_arrow_table()
    identifiers = list(zip(joined["store_id"].to_pylist(), joined["product_id"].to_pylist(),
                           joined["origin"].to_pylist(), strict=True))
    expected = result["newsvendor"]["3|u4|complete"]["unbuffered__conventional"]["cases"]
    pairs = {(s, p) for s, p, _ in identifiers}
    if (len(pairs) != result["complete"] or len(identifiers) != expected
            or len(set(identifiers)) != expected or len(pairs) * len(dates) != expected):
        raise ValueError("Exploratory forecasting keys do not match the registered decision support")
    return joined, dates, len(pairs), identifiers


def aligned_metrics(config, result):
    table, dates, series, identifiers = matched_forecast_cases(config, result)
    y = table["y"].to_numpy()
    stores = table["store_id"].to_numpy()
    metrics = {}
    absolute = {}
    for name in config["models"]:
        errors = table[name].to_numpy() - y
        short, excess = np.maximum(-errors, 0.), np.maximum(errors, 0.)
        registered = result["newsvendor"]["3|u4|complete"][f"unbuffered__{name}"]
        if not np.allclose(
            [len(y), short.mean(), excess.mean(), (4*short + excess).mean()],
            [registered["cases"], registered["mean_lost"], registered["mean_excess"],
             registered["mean_loss"]], rtol=1e-12, atol=1e-12,
        ):
            raise ValueError(f"The aligned cases do not reproduce registered decision loss: {name}")
        absolute[name] = np.abs(errors)
        metrics[name] = {"wape": float(absolute[name].sum()/y.sum()), "wpe": float(errors.sum()/y.sum()),
                         "mae": float(absolute[name].mean()), "mse": float(np.square(errors).mean()),
                         "registered_unbuffered_loss": registered["mean_loss"]}
    comparisons = [
        (m, "conventional") for m in config["models"] if m != "conventional"
    ] + [("ridge_stockout", "ridge_standard"), ("boost_stockout", "boost_standard")]
    evidence = []
    for candidate, reference in comparisons:
        a, b = metrics[candidate]["wape"], metrics[reference]["wape"]
        evidence.append({
            "id": f"5c|exploratory|aligned-3-day-wape|{candidate}|{reference}",
            "rq": "RQ3", "metric": "pooled three-day WAPE", "candidate_configuration": candidate,
            "reference_configuration": reference, "candidate": a, "reference": b,
            "relative_delta": a/b-1, "absolute_delta": a-b,
            "uncertainty": paired_interval(absolute[candidate], absolute[reference], y, stores),
            "category": "exploratory post-evaluation diagnostic",
            "source_artifact": (ORIGINAL / "results.json").as_posix(),
            "claim_boundary": "Same-case descriptive check after evaluation. Intervals hold dates fixed.",
        })
    return {"cases": len(y), "series": series, "origins": list(map(str, dates)),
            "dates": [str(dates[0]), str(dates[-1]+2*DAY)], "observed_total": float(y.sum()),
            "models": metrics, "comparisons": evidence, "distinct_keys_verified": len(identifiers)}


def verified_official():
    path = OUTPUT / "official-results.json"
    if not path.is_file():
        return None
    key, _, _, spec = amendment()
    record = read_json(path)
    events = AccessLog(OUTPUT / "access.jsonl", EXECUTION, key).events()
    if (record["configuration"] != key or record["predictions"] != spec["prediction_receipt_sha256"]
            or events[-1]["scoring_receipt"] != digest(path) or events[-1]["status"] != "success"):
        raise ValueError("Corrected official score is not sealed by its access log")
    return path, record


def run(destination):
    key, config = load_freeze()
    result_path = ORIGINAL / "results.json"
    checksum = digest(result_path)
    if checksum != read_json(HISTORICAL_PROOF)["results_sha256"]:
        raise ValueError("Historical result differs from its original verification receipt")
    result = read_json(result_path)
    derived = aligned_metrics(config, result)
    destination.mkdir(parents=True)
    source = destination / "aligned_three_day_forecasting.json"
    write_json(source, derived)
    rows = read_json(OLD_REGISTRY) + [row | {
        "population": "Complete replay cohort, aligned nonoverlapping three-day cycles",
        "dates": derived["dates"], "cases": derived["cases"], "distinct_series": derived["series"],
        "target": "Three-day cumulative recorded normalized sales",
        "configuration_sha256": key, "source_sha256": checksum,
        "derived_artifact": source.as_posix(), "derived_sha256": digest(source),
        "reproduction": "python -m demand_inventory.phase5c.evidence --output <new-directory>",
    } for row in derived["comparisons"]]
    official = verified_official()
    if official:
        path, record = official
        reference = record["metrics"]["conventional"]
        for model, metrics in record["metrics"].items():
            rows.append({
                "id": f"5c|official|{model}", "rq": "RQ1/RQ2",
                "category": "locally reproduced official benchmark",
                "candidate_configuration": model, "reference_configuration": "conventional",
                "dates": ["2025-07-14", "2025-07-20"], "metrics": metrics,
                "reference_metrics": reference,
                "relative_wape_delta": metrics["wape"] / reference["wape"] - 1,
                "population": "Official PSD >= 0 and zero daytime stockout count",
                "target": "Daily recorded normalized sales", "sample_size": metrics["scored"],
                "distinct_series": record["scored_series"], "configuration_sha256": record["configuration"],
                "parent_configuration_sha256": key, "source_artifact": path.as_posix(),
                "source_sha256": digest(path), "uncertainty": None,
                "claim_boundary": "Sealed operational forecasts scored locally. No competition submission.",
            })
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Consolidated result IDs are not unique")
    return write_json(destination / "evidence_registry.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/phase5c/evidence-v1"))
    args = parser.parse_args()
    print(run(args.output))


if __name__ == "__main__":
    main()
