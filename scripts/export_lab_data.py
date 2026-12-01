"""Export the public case study and demo inputs from the completed evaluation."""

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from demand_inventory.decision_policies import issued_plans
from demand_inventory.inventory import Scenario, newsvendor, replay, replay_scores
from demand_inventory.phase5_access import connection, digest, read_json
from demand_inventory.phase5c.evidence import verified_official

RUN = Path("outputs/phase5a/protected/final-v1")
FINAL = Path("outputs/phase5c/evidence-v2")
CHECKED = Path("outputs/phase5c/original-artifacts-before.json")
SOURCE = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT"
REVISION = "8a9543bee53de0e2edc90881c2bbd2bfb711cc51"
MODELS = ("conventional", "ses", "ridge_standard", "ridge_stockout",
          "boost_standard", "boost_stockout")
DISTRIBUTIONS = (
    *(f"residual__{m}" for m in MODELS),
    "pooled__conventional", "empirical__conventional", "direct__standard", "direct__stockout",
)
PRIMARY = "l1-r1-b4|complete"
HEADLINES = {
    "historical": "point|historical|day|0|observed|ridge_stockout|conventional",
    "ridge_features": "point|historical|day|0|observed|ridge_stockout|ridge_standard",
    "boost_features": "point|historical|day|0|observed|boost_stockout|boost_standard",
    "aligned": "5c|exploratory|aligned-3-day-wape|boost_stockout|conventional",
    "buffered": "newsvendor|u4|protection|3|complete|buffered__ridge_stockout|buffered__conventional",
    "grouped": "newsvendor|u4|protection|3|complete|residual__boost_stockout|pooled__conventional",
    "sequential": "sequential|l1-r1-b4|protection|2|complete|residual__boost_stockout|pooled__conventional",
}


def fields(record, names):
    return {name: record[name] for name in names.split() if name in record}


def compact(contrast):
    return fields(contrast, "id candidate reference dates cases distinct_series relative_delta "
                  "absolute_delta uncertainty category metric population scenario horizon interpretation")


def write(path, content):
    path.write_text(json.dumps(content, ensure_ascii=True, allow_nan=False,
                               separators=(",", ":"), default=str) + "\n", encoding="utf-8")


def public_results(result, registry, official, aligned, config):
    index = {row["id"]: row for row in registry}
    headlines = {key: compact(index[value]) for key, value in HEADLINES.items()}
    point = {
        name: {model: fields(metrics, "wape wpe mae mse cases series series_equal_mae series_equal_mase7")
               for model, metrics in (block["point"] if name == "daily-pooled"
                                      else block["groups"]["all"]["point"]).items()}
        for name, block in result["forecast"].items()
    }
    probability = {
        name: {arm: fields(metrics, "mean_pinball interval_coverage interval_width interval_score "
                           "fraction_at_or_below fraction_below crossing_rate cases")
               for arm, metrics in block["groups"]["all"]["probability"].items()}
        for name, block in result["forecast"].items() if name.startswith("protection-")
    }
    seq = {}
    for ident, block in result["sequential"].items():
        scenario, variant = ident.split("|")
        comparisons = {}
        for contrast in registry:
            key = contrast["id"].split("|")
            if key[:2] == ["sequential", scenario] and key[4] == variant:
                comparisons[f"{key[-2]}|{key[-1]}"] = compact(contrast)
        seq[ident] = {
            **fields(block, "scenario paths scored_series_days minimum_cost_policies"),
            "policies": {
                arm: fields(metrics, "mean_cost total_cost terminal_adjusted_total fill holding_cost "
                            "shortage_cost mean_closing lost_proxy cases") for arm, metrics in block["policies"].items()
            }, "comparisons": comparisons,
        }
    isolated = {}
    for ident, block in result["newsvendor"].items():
        horizon, ratio, population = ident.split("|")
        if population == "complete":
            isolated[f"{horizon}|{ratio}"] = {
                "policies": {arm: fields(metrics, "mean_loss mean_underage_penalty mean_overage_penalty cases")
                             for arm, metrics in block.items()},
                "comparisons": {
                    f"{key[-2]}|{key[-1]}": compact(contrast)
                    for contrast in registry if (key := contrast["id"].split("|"))[:5] ==
                    ["newsvendor", ratio, "protection", horizon, population]
                },
            }
    for model, metrics in official["metrics"].items():
        if metrics != index[f"5c|official|{model}"]["metrics"]:
            raise ValueError("Official scores differ from the final registry")
    old = headlines["aligned"]
    candidate = isolated["3|u4"]["policies"]["unbuffered__boost_stockout"]
    reference = isolated["3|u4"]["policies"]["unbuffered__conventional"]
    if candidate["cases"] != reference["cases"] or candidate["cases"] != old["cases"]:
        raise ValueError("Same-case evidence changed support")
    for name, record in (("boost_stockout", candidate), ("conventional", reference)):
        comparison_value = old["candidate" if name == "boost_stockout" else "reference"]
        if (aligned["models"][name]["wape"] != comparison_value or not np.isclose(
                aligned["models"][name]["registered_unbuffered_loss"], record["mean_loss"],
                atol=1e-12, rtol=0)):
            raise ValueError("Aligned accuracy and isolated loss differ from the final evidence")
    return {
        "configuration": result["configuration"], "models": MODELS,
        "historical": point, "probability": probability, "headlines": headlines,
        "official": fields(official, "configuration scored_series metrics"),
        "official_delta": index["5c|official|boost_stockout"]["relative_wape_delta"],
        "aligned_loss_delta": candidate["mean_loss"] / reference["mean_loss"] - 1,
        "aligned_metrics": aligned["models"],
        "levels": config["quantile_levels"], "isolated": isolated, "sequential": seq,
        "primary_scenario": PRIMARY,
    }


def examples(config, checked, include):
    start = date(2025, 6, 2)
    dates = [start + timedelta(days=i) for i in range(42)]
    issues = [RUN / "issued" / str(day) / "data.parquet" for day in dates]
    history = RUN / f"issued-history-{start}" / "data.parquet"
    labels = RUN / "scoring-labels/data.parquet"
    calibration = RUN / "calibration.json"
    for path in [*issues, history, labels, calibration]:
        include(path, checked[path.as_posix()])
    quantiles = [f"{name}__q{i}" for name in DISTRIBUTIONS for i in range(5)]
    with connection() as db:
        candidates = db.execute("""
            WITH complete AS (
                SELECT store_id, product_id FROM read_parquet(?) GROUP BY 1,2 HAVING count(*)=42
            )
            SELECT store_id, product_id, mean28, flag_share28, zero_share
            FROM read_parquet(?) SEMI JOIN complete USING(store_id, product_id)
            WHERE kind='protection' AND horizon=1 AND n28=28
            ORDER BY store_id, product_id
        """, [str(labels), str(issues[0])]).fetchall()
        if len(candidates) != 8681:
            raise ValueError("Unexpected complete replay cohort")
        selected = []
        for label, column, percentile in (
            ("Median volume", 2, .5), ("Lower volume", 2, .25), ("Higher volume", 2, .75),
            ("Frequent stockout flags", 3, .9), ("Intermittent sales", 4, .9),
        ):
            cutoff = np.quantile([row[column] for row in candidates], percentile)
            row = min((row for row in candidates if row[:2] not in selected),
                      key=lambda row: (abs(row[column] - cutoff), *row[:2]))
            selected.append(row[:2])
            yield example(db, row, label, dates, issues, history, labels, quantiles)


def example(db, row, label, dates, issues, history, labels, quantiles):
    store, product, mean, flag, zero = row
    key = [store, product]
    keys = "store_id=? AND product_id=?"
    past = db.execute(f"""
        SELECT day,sale_amount,stock_hour6_22_cnt FROM read_parquet(?)
        WHERE {keys} AND day>=? AND day<? ORDER BY day
    """, [str(history), *key, dates[0] - timedelta(days=28), dates[0]]).fetchall()
    observed = db.execute(f"""
        SELECT day,sale_amount,stock_hour6_22_cnt FROM read_parquet(?) WHERE {keys} ORDER BY day
    """, [str(labels), *key]).fetchall()
    names = [*MODELS, *quantiles]
    forecasts = db.execute(f"""
        SELECT origin,kind,horizon,{",".join(names)} FROM read_parquet(?)
        WHERE {keys} ORDER BY origin,kind,horizon
    """, [[str(path) for path in issues], *key]).fetchall()
    cumulative, daily = {}, {}
    for origin, kind, horizon, *values in forecasts:
        point = dict(zip(MODELS, values[:len(MODELS)], strict=True))
        if kind == "day":
            daily.setdefault(str(origin), {})[horizon] = point
        elif kind == "protection":
            probability = values[len(MODELS):]
            distribution = {name: probability[i * 5:(i + 1) * 5]
                            for i, name in enumerate(DISTRIBUTIONS)}
            if any(any(v is None or not np.isfinite(v) or v < 0 for v in q)
                   or q != sorted(q) for q in distribution.values()):
                raise ValueError("Invalid public quantile values")
            cumulative.setdefault(str(origin), {})[horizon] = {"point": point, "q": distribution}
        else:
            raise ValueError(kind)
        if any(v is None or not np.isfinite(v) or v < 0 for v in point.values()):
            raise ValueError("Invalid public point values")
    if ([r[0] for r in past] != [dates[0] - timedelta(days=i) for i in range(28, 0, -1)]
            or [r[0] for r in observed] != dates or list(cumulative) != list(map(str, dates))
            or list(daily) != list(map(str, dates[::7]))
            or any(set(block) != {1, 2, 3, 4, 5, 7} for block in cumulative.values())
            or any(set(block) != set(range(1, 8)) for block in daily.values())):
        raise ValueError("Public example keys do not align")
    return {
        "label": label, "mean28": mean, "flag_share28": flag, "zero_share28": zero,
        "history": past, "observed": observed, "daily": daily, "cumulative": cumulative,
    }


def replay_fixtures(example, results):
    cases = []
    demand = np.array([[row[1] for row in example["observed"]]])
    for ident, selected in results["sequential"].items():
        for arm in ("pooled__conventional", "residual__boost_stockout"):
            scenario = Scenario(**selected["scenario"])
            variant = ident.split("|")[1]
            ratio = scenario.shortage
            target = [block[scenario.protection]["q"][arm][{1: 1, 2: 2, 4: 3}[ratio]]
                      for block in example["cumulative"].values()]
            initial = np.array([0 if variant == "empty_start" else 2 * example["mean28"]])
            incoming = np.array([[example["mean28"]]]) if variant == "incoming_day_1" else None
            book = replay(demand, np.array([target]), initial, scenario, incoming=incoming,
                          runoff=3 if variant == "last_3_days_runoff" else 0)
            score = replay_scores(book, scenario, 7)
            score["total_cost"] += (scenario.holding * book.closing[0, -1]
                                    if variant == "terminal_holding" else 0)
            cases.append({"scenario": ident, "policy": arm, "target": target, "score": score,
                          "ledger": {key: value[0].tolist() for key, value in vars(book).items()}})
    return cases


def order_fixtures(example, results, buffers):
    cases = []
    origin = next(iter(example["daily"]))
    for horizon in (1, 3, 7):
        block = example["cumulative"][origin][horizon]
        point = {key: np.array([value]) for key, value in block["point"].items()}
        distributions = {key: np.array([values]) for key, values in block["q"].items()}
        observed = sum(row[1] for row in example["observed"][:horizon])
        for ratio in (1, 2, 4):
            plans = issued_plans(point, distributions, np.array(results["levels"]),
                                 buffers[str(horizon)][str(ratio)], 1, ratio)
            for arm, target in plans.items():
                score = newsvendor(np.array([observed]), target, 1, ratio)
                cases.append({"origin": origin, "horizon": horizon, "ratio": ratio, "policy": arm,
                              "observed": observed, "quantity": float(target[0]),
                              "loss": score["mean_loss"], "short": score["mean_lost"],
                              "excess": score["mean_excess"]})
    return cases


def write_fixtures(path, example, results, buffers):
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, {"replay": replay_fixtures(example, results),
                 "order": order_fixtures(example, results, buffers)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/assets/data"))
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--public-fixtures", type=Path,
                        help="generate Python parity fixtures using only the bundled public data")
    args = parser.parse_args()
    if args.public_fixtures:
        public = Path("docs/assets/data")
        data = read_json(public / "results.json")
        examples_data = read_json(public / "examples.json")
        sample = examples_data["series"][0]
        sample["cumulative"] = {day: {int(h): cell for h, cell in windows.items()}
                                for day, windows in sample["cumulative"].items()}
        write_fixtures(args.public_fixtures, sample, data, examples_data["buffers"])
        return
    checked = read_json(CHECKED)
    sources = {}

    def include(path, expected=None):
        checksum = digest(path)
        if expected and checksum != expected:
            raise ValueError(f"Source digest mismatch for {path}")
        sources[path.name if path.parent == FINAL else path.as_posix()] = checksum

    results = RUN / "results.json"
    registry = FINAL / "evidence_registry.json"
    aligned = FINAL / "aligned_three_day_forecasting.json"
    proof = read_json(Path("outputs/phase5c/official-score-verification.json"))
    include(results, checked[results.as_posix()])
    include(registry, proof["evidence_registry_sha256"])
    evidence = read_json(registry)
    include(aligned, next(row["derived_sha256"] for row in evidence if "derived_sha256" in row))
    official_path, official = verified_official()
    include(official_path, proof["official_results_sha256"])
    config = Path("docs/phase5_evaluation_config.json")
    include(config, checked.get(config.as_posix()))
    config = read_json(config)
    data = public_results(read_json(results), evidence, official, read_json(aligned), config)
    series = list(examples(config, checked, include))
    cal = read_json(RUN / "calibration.json")["horizons"]
    buffers = {h: {r: m * cal[h]["buffer_scale"] for r, m in ratios.items()}
               for h, ratios in config["newsvendor"]["buffer_multipliers_by_period_ratio"].items()}
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "results.json", data)
    write(args.output / "examples.json", {"series": series, "buffers": buffers})
    write(args.output / "manifest.json", {
        "version": 1, "source": SOURCE, "revision": REVISION,
        "credit": "Dingdong-Inc (2026), FreshRetailNet-LT v1.0",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "configurations": [data["configuration"], official["configuration"]],
        "transform": "python scripts/export_lab_data.py",
        "definitions": {
            "results.json": "Original aggregate metrics, contrast IDs and fixed-date paired intervals.",
            "examples.json": "Five anonymized historical pairs, 28 prior dates, 42 replay dates, "
                             "six Monday daily forecast paths, daily direct cumulative targets and calibrated "
                             "quantiles, and frozen additive buffer by horizon and ratio.",
        },
        "units": "Normalized recorded sales, stockout-flag counts and simulated normalized cost.",
        "source_artifact_sha256": sources,
        "exports": {path.name: {"sha256": digest(path), "bytes": path.stat().st_size}
                    for path in (args.output / "results.json", args.output / "examples.json")},
    })
    if args.fixtures:
        write_fixtures(args.fixtures, series[0], data, buffers)


if __name__ == "__main__":
    main()
