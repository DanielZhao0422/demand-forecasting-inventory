"""Stage model fitting, historical issuance and scoring under an executable freeze."""

import argparse
import json
import os
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

from demand_inventory.final_protocol import OFFICIAL_START
from demand_inventory.freshretail_inspection import MANIFEST, verify_file
from demand_inventory.freshretail_phase3 import versions
from demand_inventory.freshretail_phase3_data import digest
from demand_inventory.freshretail_reconciliation import SNAPSHOT, mount_snapshot
from demand_inventory.phase5_access import (
    DAY,
    ROOT,
    AccessLog,
    Broker,
    Schedule,
    authorize,
    connection,
    read_json,
    write_json,
)
from demand_inventory.phase5_official import issue_official, release_roster, score_official
from demand_inventory.phase5_scoring import (
    BOOTSTRAP,
    SENSITIVITIES,
    calibrate,
    contrasts,
    historical_score,
    smoke_check,
    verify_predictions,
)
from demand_inventory.phase5_worker import build_bank, issue, verify_calibration

FREEZE = Path("docs/phase5_executable_manifest.json")
LOCK = Path("docs/phase5_executable_lock.sha256")
PROPOSAL = Path("docs/phase5_evaluation_config.json")
PREDICTIVE = Path("docs/phase3_predictive_config.json")
DEVELOPMENT = Path("docs/phase4_development_config.json")
REGISTRY = Path("docs/phase5_scored_contrasts.json")
ASSETS = Path("docs/phase5_source_manifest.json")
DEVELOPMENT_SHIFT = date(2025, 1, 20) - date(2025, 6, 2)


def environment():
    import pyarrow

    return versions() | {"pyarrow": pyarrow.__version__}


def freeze_definition():
    files = sorted(Path("src/demand_inventory").glob("*.py")) + [
        Path("pyproject.toml"), PROPOSAL, PREDICTIVE, DEVELOPMENT, REGISTRY, ASSETS, MANIFEST,
        Path("docs/final_evaluation_protocol.md"), Path("docs/phase5_evaluation_lock.sha256"),
        Path("scripts/freeze_phase5_execution.py"),
    ]
    return {
        "version": "phase5-executable-v1", "files": {p.as_posix(): digest(p) for p in files},
        "source_sha256": read_json(MANIFEST)["sha256"],
        "feature_registry": read_json(PROPOSAL)["feature_registry"],
        "proposal_sha256": digest(PROPOSAL),
        "dependency_versions": environment(),
        "segments": read_json(DEVELOPMENT)["diagnostic_segments"],
        "segment_assignment": "left-inclusive cutoffs; scores stratified using only issuance fields",
        "bootstrap": BOOTSTRAP, "boundary_sensitivities": list(SENSITIVITIES),
        "structural_counts": {"prior_pairs": 9875, "complete_paths": 8681,
                              "three_day_primary_cases": 121534, "scored_series_days": 303835},
        "metrics": {"wape": "sum abs(p-y) / sum y", "wpe": "sum(p-y) / sum y",
                    "mae": "mean abs(p-y)", "mse": "mean squared error",
                    "series_equal": "equal weight across series after taking within-series means",
                    "mase7": "normalize by fit-history mean absolute exact lag-seven difference",
                    "pinball": "mean over cases and five equally weighted levels",
                    "isolated": "mean over matched complete ordered protection windows",
                    "sequential": "sum scored holding plus shortage divided by matched scored days",
                    "undefined": "zero pooled volume or nonpositive MASE scale; report null",
                    "relative": "candidate/reference - 1 when reference > 1e-12",
                    "missing": "fail on missing predictions; incomplete realized labels are absent"},
        "future_artifacts": {"bank": "released mature labels, immutable manifests and native models",
                             "calibration": "earlier-bank OOF issuance and verified closed-window labels",
                             "prediction": "one receipt per origin, expected key population and bank",
                             "scoring": "prediction receipt chain, separate labels and trajectory hash",
                             "official": "named local assets, receipts and controlled scorer parity"},
    }


def load_freeze():
    key = digest(FREEZE)
    if key != LOCK.read_text(encoding="ascii").split()[0] or read_json(FREEZE) != freeze_definition():
        raise ValueError("Executable freeze integrity failure")
    config = read_json(PROPOSAL)
    if digest(PROPOSAL) != Path("docs/phase5_evaluation_lock.sha256").read_text(encoding="ascii").split()[0]:
        raise ValueError("Original proposal integrity failure")
    if read_json(REGISTRY) != contrasts(config):
        raise ValueError("Contrast registry differs from frozen implementation")
    return key, config


def days(first, last):
    return [first + i * DAY for i in range((last-first).days + 1)]


def issue_batch(broker, root, batch, origins, bank, config_id, mode, *, calibration=None):
    request = root / f"{batch}-worker.json"
    write_json(request, {
        "batch": batch, "config": config_id, "mode": mode,
        "bank": str(bank.resolve()), "output": str((root / batch).resolve()),
        "earlier_bank_sha256": digest(root / "earlier" / "bank.json"),
        "calibration": str(calibration.resolve()) if calibration else None,
    })
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    paths = prediction_paths(root, batch, origins)
    with subprocess.Popen([sys.executable, "-m", "demand_inventory.phase5", "_worker", str(request)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as process:
        try:
            for origin, path in zip(origins, paths, strict=True):
                release = broker.history(origin, root / f"{batch}-history-{origin}")
                process.stdin.write(json.dumps([str(origin), str(release.resolve())]) + "\n")
                process.stdin.flush()
                ack = process.stdout.readline().strip()
                if not ack or ack != digest(path):
                    raise ValueError(f"Forecast worker did not seal {origin}")
                broker.log.append(stage="origin-issued", purpose=batch, asset="origin-release",
                                  asset_sha256=read_json(release)["sha256"], origin=str(origin),
                                  requested=[str(origin), str(origin)], released=None,
                                  feature_cutoff=str(origin-DAY), label_cutoff=None,
                                  release_receipt=digest(release), prediction_receipt=ack,
                                  scoring_receipt=None, status="success")
            process.stdin.close()
            if process.wait():
                raise RuntimeError("Origin worker failed")
        finally:
            if process.poll() is None:
                process.terminate()
    return paths


def worker(request):
    key, config = load_freeze()
    job = read_json(request)
    if job["config"] != key or job["mode"] not in ("development", "protected"):
        raise ValueError("Issuer received an unregistered configuration")
    schedule = Schedule.from_config(
        config, DEVELOPMENT_SHIFT if job["mode"] == "development" else timedelta(),
    )
    source = read_json(MANIFEST)["sha256"]
    output = Path(job["output"])
    if job["batch"] == "official":
        receipt = issue_official(Path(job["roster"]), Path(job["history"]), Path(job["bank"]),
                                 output, key, config, schedule, source)
        print(digest(receipt))
        return
    output.mkdir()
    batch = job["batch"]
    expected = {"issued": schedule.dates(),
                "oof": days(schedule.calibration_start, schedule.calibration_end),
                "smoke": days(schedule.calibration_fit, schedule.start - DAY)}[batch]
    for origin in expected:
        stamp, release = json.loads(sys.stdin.readline())
        if stamp != str(origin):
            raise ValueError("Out-of-schedule historical worker request")
        final = batch == "issued"
        calibration = Path(job["calibration"]) if job["calibration"] else None
        receipt = issue(Path(release), output / stamp, Path(job["bank"]), key, config, schedule, source,
                        origin, daily=final and origin in schedule.monday_origins, final=final,
                        calibration_path=calibration, earlier_hash=job["earlier_bank_sha256"])
        print(digest(receipt), flush=True)
    if sys.stdin.readline():
        raise ValueError("Extra worker request after scheduled origins")


def prediction_paths(root, batch, origins):
    return [root / batch / str(day) / "receipt.json" for day in origins]


def prepare(broker, key, config, schedule, root, mode):
    predictive = read_json(PREDICTIVE)
    early = broker.fit(schedule.earlier_fit, root / "fit-earlier")
    earlier_hash = build_bank(early, root / "earlier", key, config, predictive, schedule,
                              broker.source["sha256"])
    oof_dates = days(schedule.calibration_start, schedule.calibration_end)
    predictions = issue_batch(broker, root, "oof", oof_dates, root / "earlier", key, mode)

    def verify(paths, dates):
        return verify_predictions(paths, dates, key, config,
                                  bank_hash=earlier_hash, calibration_hash=None)

    labels = broker.calibration_labels(root / "calibration-labels", predictions, verify)
    chain = verify(predictions, oof_dates)
    cal_hash = calibrate(labels, predictions, root / "calibration.json", key, config,
                         schedule, earlier_hash, chain)
    smoke_dates = days(schedule.calibration_fit, schedule.start - DAY)
    smoke = issue_batch(broker, root, "smoke", smoke_dates, root / "earlier", key, mode,
                        calibration=root / "calibration.json")

    def verify_smoke(paths, dates):
        return verify_predictions(paths, dates, key, config, bank_hash=earlier_hash,
                                  calibration_hash=cal_hash, direct=False)

    smoke_labels = broker.smoke_labels(root / "smoke-labels", smoke, verify_smoke)
    smoke_hash = write_json(root / "smoke-results.json", smoke_check(
        smoke_labels, smoke, key, config, schedule, verify_smoke(smoke, smoke_dates),
    ))
    final = broker.fit(schedule.start, root / "fit-final")
    final_hash = build_bank(final, root / "final", key, config, predictive, schedule,
                            broker.source["sha256"])
    return write_json(root / "banks-complete.json", {
        "config": key, "earlier": earlier_hash, "final": final_hash, "calibration": cal_hash,
        "smoke": smoke_hash,
    })


def verify_banks(root, key):
    info = read_json(root / "banks-complete.json")
    if (info["config"] != key or
            [info["earlier"], info["final"], info["calibration"], info["smoke"]] != [
                digest(p) for p in (root / "earlier" / "bank.json", root / "final" / "bank.json",
                                    root / "calibration.json", root / "smoke-results.json")
            ]):
        raise ValueError("Prepared bank artifacts changed")
    return info


def historical_forecast(broker, key, config, schedule, root, mode):
    banks = verify_banks(root, key)
    issued = issue_batch(broker, root, "issued", schedule.dates(), root / "final", key, mode,
                         calibration=root / "calibration.json")
    chain = verify_predictions(issued, schedule.dates(), key, config, bank_hash=banks["final"],
                               calibration_hash=banks["calibration"],
                               monday_origins=schedule.monday_origins)
    plans = write_json(root / "decision-plans.json", {
        "config": key, "chain": chain, "calibration": banks["calibration"],
        "registry": digest(REGISTRY), "prior_roster": "28 recorded days at the first origin",
        "rule": "derive all stock targets from sealed issue columns and frozen common buffers",
    })
    return write_json(root / "predictions-complete.json", {"config": key, "chain": chain, "plans": plans})


def scoring_inputs(root, key, config, schedule):
    banks = verify_banks(root, key)
    paths = prediction_paths(root, "issued", schedule.dates())

    def verify(receipts, dates):
        chain = verify_predictions(receipts, dates, key, config, bank_hash=banks["final"],
                                   calibration_hash=banks["calibration"],
                                   monday_origins=schedule.monday_origins)
        if read_json(root / "predictions-complete.json") != {
            "config": key, "chain": chain, "plans": digest(root / "decision-plans.json"),
        }:
            raise ValueError("Missing or invalid prediction completion seal")
        plan = read_json(root / "decision-plans.json")
        if (plan["config"], plan["chain"], plan["calibration"], plan["registry"]) != (
            key, chain, banks["calibration"], digest(REGISTRY),
        ):
            raise ValueError("Decision targets changed after prediction sealing")
        events = AccessLog(root / "access.jsonl", root.name, key).events()
        logged = [(e["origin"], e["release_receipt"], e["prediction_receipt"]) for e in events
                  if e["stage"] == "origin-issued" and e["purpose"] == "issued"]
        expected = [(str(day), read_json(p)["release"], digest(p))
                    for day, p in zip(dates, receipts, strict=True)]
        if logged != expected:
            raise ValueError("Sealed predictions differ from the recorded chronological release")
        for day, receipt in zip(dates, receipts, strict=True):
            released = root / f"issued-history-{day}" / "receipt.json"
            pred_info, release_info = read_json(receipt), read_json(released)
            if (pred_info["release"] != digest(released)
                    or pred_info["pairs_sha256"] != release_info["pairs_sha256"]):
                raise ValueError("Predictions are unlinked from the origin release")
        return chain

    return banks, paths, verify


def score_historical(broker, key, config, schedule, root):
    banks, paths, verify = scoring_inputs(root, key, config, schedule)
    labels = broker.scoring_labels(root / "scoring-labels", paths, verify)
    chain = verify(paths, schedule.dates())
    result = root / "results.json"
    calibration = verify_calibration(root / "calibration.json", key, config, schedule,
                                     schedule.start, banks["earlier"])
    summary = historical_score(
        labels, paths, result, key, config, schedule, root / "final", calibration, chain,
        read_json(REGISTRY), read_json(FREEZE)["segments"], protected=broker.protected,
    )
    broker.log.append(stage="scorer", purpose="historical forecasts and decision scoring",
                      asset="scoring-labels", asset_sha256=digest(labels), origin=None,
                      requested=[str(schedule.start), str(schedule.end)],
                      released=[str(schedule.start), str(schedule.end)], feature_cutoff=None,
                      label_cutoff=str(schedule.end), release_receipt=digest(labels),
                      prediction_receipt=chain, scoring_receipt=summary, status="success")
    return summary


def development_database(db, schedule, source):
    mount_snapshot(db, SNAPSHOT, source)
    # Small reproducible analogue, sampled using keys and dates before fitting.
    db.execute("""
        CREATE TEMP TABLE dry_roster AS
        WITH complete AS (
            SELECT store_id, product_id FROM daily
            WHERE day BETWEEN ? AND ? GROUP BY 1,2 HAVING count(*)=70
        ), stores AS (
            SELECT store_id FROM complete GROUP BY 1 HAVING count(*)>=6
            ORDER BY store_id LIMIT 6
        )
        SELECT * FROM complete SEMI JOIN stores USING(store_id)
        QUALIFY row_number() OVER(PARTITION BY store_id ORDER BY product_id)<=6
    """, [schedule.start - 28 * DAY, schedule.end])
    db.execute("""
        CREATE TEMP TABLE dry_daily AS
        SELECT d.* FROM daily d SEMI JOIN dry_roster USING(store_id,product_id)
        WHERE day BETWEEN ? AND ?
    """, [schedule.first_train - 56 * DAY, schedule.end])
    db.execute("CREATE OR REPLACE TEMP VIEW daily AS SELECT * FROM dry_daily")


def official_stage(args, broker, root, key):
    data = read_json(ASSETS)["official"]
    if args.stage == "official-roster":
        return digest(release_roster(broker, root, data, key, args.approval))
    banks = verify_banks(root, key)
    official_permission = "official-forecast" if args.stage == "official-forecast" else "official-score-labels"
    with broker.access("official-history", broker.schedule.end, broker.schedule.end):
        authorize(args.approval, key, official_permission, root.name, data["target"]["sha256"])
        if not (root / "official-roster" / "receipt.json").is_file():
            raise ValueError("Missing official roster receipt")
        if args.stage == "official-score" and not (root / "official-issued" / "receipt.json").is_file():
            raise ValueError("Missing official prediction receipt")
    broker.mount_protected("official-history", broker.schedule.end)
    if args.stage == "official-score":
        return score_official(broker, root, read_json(PROPOSAL), data, key, args.approval, banks["final"])
    history = broker.history(OFFICIAL_START, root / "official-history")
    request = root / "official-worker.json"
    write_json(request, {
        "batch": "official", "config": key, "mode": "protected",
        "bank": str((root / "final").resolve()), "output": str((root / "official-issued").resolve()),
        "history": str(history.resolve()),
        "roster": str((root / "official-roster" / "receipt.json").resolve()),
    })
    subprocess.run([sys.executable, "-m", "demand_inventory.phase5", "_worker", str(request)], check=True)
    return digest(root / "official-issued" / "receipt.json")


def run(args):
    key, config = load_freeze()
    source = read_json(MANIFEST)
    mode = "development" if args.stage == "dry-run" else "protected"
    protected = mode == "protected"
    schedule = Schedule.from_config(config, timedelta() if protected else DEVELOPMENT_SHIFT)
    if not args.execution or not args.execution.replace("-", "").isalnum():
        raise ValueError("Execution identifier must be alphanumeric with optional hyphens")
    root = ROOT / mode / args.execution
    root.mkdir(parents=True, exist_ok=protected)
    with connection() as db:
        approval = args.history_approval if args.stage in ("official-forecast", "official-score") else args.approval
        broker = Broker(db, root, key, schedule, source, protected=protected, approval=approval)
        if not protected:
            development_database(db, schedule, source)
            prepare(broker, key, config, schedule, root, mode)
            historical_forecast(broker, key, config, schedule, root, mode)
            print(score_historical(broker, key, config, schedule, root))
        elif args.stage == "prepare-banks":
            with broker.access("prepare-banks", schedule.first_train, schedule.start - DAY):
                for stage in ("fit", "history", "calibration", "smoke-check"):
                    authorize(args.approval, key, stage, root.name, source["sha256"])
            broker.mount_protected(args.stage, schedule.start - DAY)
            print(prepare(broker, key, config, schedule, root, mode))
        elif args.stage == "forecast":
            with broker.access("forecast", schedule.start, schedule.end - DAY):
                authorize(args.approval, key, "history", root.name, source["sha256"])
                verify_banks(root, key)
            broker.mount_protected(args.stage, schedule.end - DAY)
            print(historical_forecast(broker, key, config, schedule, root, mode))
        elif args.stage == "historical-score":
            with broker.access("historical-score", schedule.start, schedule.end):
                authorize(args.approval, key, "score-labels", root.name, source["sha256"])
                _, paths, verify = scoring_inputs(root, key, config, schedule)
                verify(paths, schedule.dates())
            broker.mount_protected(args.stage, schedule.end)
            print(score_historical(broker, key, config, schedule, root))
        else:
            print(official_stage(args, broker, root, key))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    validation = stages.add_parser("validate")
    validation.add_argument("--source", action="store_true", help="verify source bytes and footer only")
    verify = stages.add_parser("verify-run")
    verify.add_argument("execution")
    verify.add_argument("--protected", action="store_true")
    verify.add_argument("--against")
    for stage in ("dry-run", "prepare-banks", "forecast", "historical-score",
                  "official-roster", "official-forecast", "official-score"):
        command = stages.add_parser(stage)
        command.add_argument("execution")
        command.add_argument("--approval", type=Path)
        command.add_argument("--history-approval", type=Path)
    command = stages.add_parser("_worker")
    command.add_argument("request", type=Path)
    args = parser.parse_args()
    if args.stage == "validate":
        if args.source:
            info = read_json(MANIFEST)
            verify_file(Path(info["file"]), info)
        print(load_freeze()[0])
    elif args.stage == "verify-run":
        print(verify_run(args.execution, args.protected, args.against))
    elif args.stage == "_worker":
        worker(args.request)
    else:
        run(args)


def verify_run(execution, protected=False, against=None):
    key, config = load_freeze()
    mode = "protected" if protected else "development"
    schedule = Schedule.from_config(config, timedelta() if protected else DEVELOPMENT_SHIFT)

    def result(name):
        if not name or not name.replace("-", "").isalnum():
            raise ValueError("Invalid execution identifier")
        root = ROOT / mode / name
        banks, receipts, verify = scoring_inputs(root, key, config, schedule)
        chain = verify(receipts, schedule.dates())
        audit = AccessLog(root / "access.jsonl", root.name, key).events()
        result_digest = digest(root / "results.json")
        without_opening_labels = digest(root / "scoring-labels" / "receipt.json")
        if not any(e["scoring_receipt"] == result_digest and e["prediction_receipt"] == chain
                   and e["release_receipt"] == without_opening_labels for e in audit):
            raise ValueError("Scoring receipt absent from audit")
        if digest(root / "scoring-labels" / "data.parquet") != read_json(
            root / "scoring-labels" / "receipt.json",
        )["sha256"]:
            raise ValueError("Stored scoring-label digest differs")
        return {"banks": banks, "prediction_chain": chain, "results": result_digest}

    first = result(execution)
    if against and first != result(against):
        raise ValueError("Independent executions differ in bank, predictions or scored results")
    return first


if __name__ == "__main__":
    main()
