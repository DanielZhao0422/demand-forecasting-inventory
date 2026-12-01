"""Reconstruct legacy and corrected reference evidence from March-only inputs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb
import numpy as np

from demand_inventory import freshretail_phase2
from demand_inventory.freshretail_inspection import MANIFEST
from demand_inventory.freshretail_phase3 import (
    TARGETS,
    connection,
    error_totals,
    reference_target,
    validation_paths,
)
from demand_inventory.freshretail_phase3_data import MarchData, digest, load_config, score_origins
from demand_inventory.freshretail_phase4_data import dense_history
from demand_inventory.freshretail_reconciliation import SNAPSHOT, mount_snapshot

OUT = Path("outputs/phase5/preflight-v1/missing-day-audit.json")
PHASE3 = Path("outputs/phase3")


def masked_history(rows: list) -> np.ndarray:
    result = np.full((len(rows), 56), np.nan)
    for i, values in enumerate(rows):
        if values is not None and len(values):
            result[i, -len(values):] = np.ma.asarray(values, dtype=float).filled(np.nan)
    return result


def phase2(db) -> dict:
    source = json.loads(MANIFEST.read_text(encoding="utf-8"))
    mount_snapshot(db, SNAPSHOT, source)
    with patch.object(freshretail_phase2, "history_matrix", masked_history):
        forecast = freshretail_phase2.forecast_pilot(db)
        replay = freshretail_phase2.replay_pilot(db)
    original = Path("outputs/phase2/forecast.json")
    saved = json.loads(original.read_text(encoding="utf-8"))
    primary = forecast["targets"]["protection_3"]
    for target, row in forecast["targets"].items():
        for model in ("ridge_plain", "ridge_stock"):
            if not np.isclose(row["all"][model]["wape"], saved["targets"][target]["all"][model]["wape"],
                              atol=1e-10, rtol=0):
                raise ValueError(f"Phase 2 learned forecast changed on {target}/{model}")
    old_replay = Path("outputs/phase2/replay.json")
    replay_saved = json.loads(old_replay.read_text(encoding="utf-8"))
    if replay_saved["trajectory_sha256"] != replay["trajectory_sha256"]:
        raise ValueError("Phase 2 replay population changed")
    ranked = []
    for old, fixed in zip(replay_saved["scenarios"], replay["scenarios"], strict=True):
        rankings = [
            sorted(row["policies"], key=lambda name: row["policies"][name]["total_cost"])
            for row in (old, fixed)
        ]
        ranked.append({"scenario": fixed["scenario"], "archived": rankings[0], "corrected": rankings[1]})
    return {"archived_forecast_sha256": digest(original), "archived_replay_sha256": digest(old_replay),
            "primary_comparison": {key: {
                "archived_wape": saved["targets"]["protection_3"]["all"][key]["wape"],
                "corrected_wape": primary["all"][key]["wape"],
                "archived_loss": saved["targets"]["protection_3"]["unbuffered_newsvendor"]["4"][key]["mean_loss"],
                "corrected_loss": primary["unbuffered_newsvendor"]["4"][key]["mean_loss"],
            } for key in ("mean7", "ridge_plain", "ridge_stock")},
            "replay_rankings": ranked, "forecast_corrected": forecast, "replay_corrected": replay}


def phase3(db, config: dict, config_id: str) -> dict:
    data = MarchData(db, config, config_id)
    tune_path = PHASE3 / "tune.json"
    archived = json.loads(tune_path.read_text(encoding="utf-8"))
    scores = {(row["origin"], row["target"], row["model_id"]): row["score"]
              for row in archived["reference_trials"]}
    bridge = PHASE3 / "assessment-predictions.parquet"
    assessment = json.loads((PHASE3 / "assessment.json").read_text(encoding="utf-8"))
    if digest(bridge) != assessment["prediction_sha256"]:
        raise ValueError("Phase 3 archived forecast digest mismatch")
    db.read_parquet(str(bridge)).create_view("phase3_archived_assessment")
    records = []
    origins = score_origins(config)
    for origin in origins:
        stamp = origin.isoformat()
        cases = data.cases(origin)
        legacy = validation_paths(cases, config)
        histories = db.execute(
            "SELECT history56 FROM features WHERE origin = ? ORDER BY id", [origin],
        ).to_arrow_table()["history56"].combine_chunks()
        fixed = dense_history(histories)
        hidden = np.isnan(fixed) & np.isfinite(cases.sales_history)
        if np.any(cases.sales_history[hidden] != 0):
            raise ValueError("Unexpected masked backing value")
        cases.sales_history = fixed
        corrected = validation_paths(cases, config)
        for kind, h in TARGETS:
            target = f"{kind}_{h}"
            y, _, _ = data.target(kind, h)
            actual = y[cases.ids]
            observed = np.isfinite(actual)
            for name, path in corrected.items():
                old = reference_target(legacy[name], kind, h)
                new = reference_target(path, kind, h)
                before = error_totals(actual, old)
                if origin == origins[-1]:
                    prediction = db.execute("""
                        SELECT a.prediction FROM phase3_archived_assessment a
                        JOIN features f USING (store_id, product_id)
                        WHERE a.target_type=? AND a.horizon=? AND a.model_id=?
                          AND f.origin=? AND a.forecast_origin=f.origin
                        ORDER BY f.id
                    """, [kind, h, name, origin]).fetchnumpy()["prediction"]
                    if not np.array_equal(old, prediction):
                        raise ValueError(f"Archive replay differs for {target}/{name}")
                else:
                    recorded = scores[stamp, target, name]
                    if before["cases"] != recorded["cases"] or not np.isclose(
                        before["abs_error"], recorded["abs_error"], atol=1e-10, rtol=0,
                    ):
                        raise ValueError(f"Archive score differs for {stamp}/{target}/{name}")
                changed = ~np.isclose(old, new, rtol=0, atol=1e-12)
                records.append({"origin": stamp, "target": target, "reference": name,
                                "eligible": len(old), "masked_slots_read_as_zero": int(hidden.sum()),
                                "changed_on_eligible": int(changed.sum()),
                                "changed_on_scored": int((changed & observed).sum()),
                                "archived": before, "corrected": error_totals(actual, new)})
    return {"archive_sha256": digest(bridge), "tuning_sha256": digest(tune_path), "records": records}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        raise FileExistsError(OUT)
    config, config_id = load_config()
    with connection(config) as db:
        later = phase3(db, config, config_id)
    with TemporaryDirectory(dir=OUT.parent) as work:
        with duckdb.connect(config={"threads": 4, "memory_limit": "2GB",
                                    "temp_directory": work}) as db:
            earlier = phase2(db)
    with OUT.open("x", encoding="utf-8") as stream:
        json.dump({"phase2": earlier, "phase3": later}, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(OUT)


if __name__ == "__main__":
    main()
