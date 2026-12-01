"""Write the approval-only Phase 5 config and checksum from locked Phase 4 artifacts."""

import json
from pathlib import Path

from demand_inventory.final_protocol import FINAL, FINAL_RECEIPT
from demand_inventory.freshretail_phase3_data import digest
from demand_inventory.freshretail_phase4_data import ROOT, load_config, verify_files
from demand_inventory.inventory import SCENARIOS


def main() -> None:
    if FINAL.exists() or FINAL_RECEIPT.exists():
        raise FileExistsError("The frozen Phase 5 proposal already exists")
    config, key = load_config()
    decisions = verify_files(ROOT / "decisions", key)
    forecasts = verify_files(ROOT / "forecasts", key)
    result = json.loads((ROOT / "decisions/results.json").read_text(encoding="utf-8"))
    methods, buffers = {}, {}
    for h in config["protection_periods"]:
        calibration = json.loads((ROOT / "forecasts" / f"calibration-{h}.json").read_text(
            encoding="utf-8",
        ))
        methods[str(h)] = calibration["selected"]
        buffers[str(h)] = {
            ratio: result["selected"]["multiplier"] for ratio, result in calibration["buffers"].items()
        }
    final = {
        "version": "phase5-proposal-v1", "status": "proposal-awaiting-approval",
        "phase4_configuration_sha256": key,
        "phase4_decision_results_sha256": decisions["results_sha256"],
        "phase4_forecast_manifest_sha256": digest(ROOT / "forecasts/manifest.json"),
        "phase4_issued_horizon_count": len(forecasts["horizons"]),
        "phase3_configuration_sha256": config["phase3_configuration_sha256"],
        "source_manifest_sha256": digest(Path("docs/source_manifest.json")),
        "source_revision": config["source_revision"], "feature_registry": config["feature_registry_version"],
        "eligibility": config["population"], "models": config["models"],
        "point_candidates": config["point_candidates"],
        "quantile_candidate": config["quantile_candidate"],
        "quantile_training": config["quantile_training"], "crossing": config["crossing"],
        "daily_horizons": config["daily_horizons"], "protection_periods": config["protection_periods"],
        "quantile_levels": config["quantile_levels"], "historical": {
            "dates": config["protection"]["historical"], "point_issue_weekday": "Monday",
            "point_origins": ["2025-06-02", "2025-06-09", "2025-06-16", "2025-06-23",
                              "2025-06-30", "2025-07-07"],
            "decision_issuance": "daily before sales; features refresh with t-1 as-of source feed",
            "setting": config["information_setting"],
        },
        "fit": {
            "first_weekly_origin": config["first_training_origin"],
            "last_weekly_origin": "2025-05-26", "training_outcome_cutoff": "2025-06-01",
            "protected_parameter_refits": False, "protected_recalibration": False,
            "label_maturity": config["label_maturity"],
        },
        "calibration": {
            "earlier_point_fit_date": "2025-05-05", "earlier_point_label_cutoff": "2025-05-04",
            "period": ["2025-05-05", "2025-05-18"], "closed_out_of_sample": True,
            "coverage_smoke_check": ["2025-05-19", "2025-06-01"],
            "residual_methods": methods, "residual_parameters": config["residual"],
            "empirical_parameters": config["empirical"],
        },
        "newsvendor": config["newsvendor"] | {
            "buffer_multipliers_by_period_ratio": buffers,
            "buffer_scale": "conventional May OOF MAE per horizon",
            "primary_forecast_contrast": ["buffered__ridge_stockout", "buffered__conventional"],
            "practical_policy_from_development": result["preferred_policy_from_policy_development"],
            "fixed_comparison_reference": "pooled__conventional",
        },
        "sequential": config["sequential"] | {
            "scenario_count": len(SCENARIOS),
            "cohort": {"structurally_verified": True, "prior_eligible": 9875, "paths": 8681},
            "warmup": ["2025-06-02", "2025-06-08"], "scored": ["2025-06-09", "2025-07-13"],
        },
        "official": {
            "dates": config["protection"]["official"], "issued": "2025-07-14",
            "predict_every_roster_key": True, "future_weather_primary_fit": False,
            "separate_weather_allowlist": True,
            "mask": "psd >= 0 and stock_hour6_22_cnt = 0",
            "scorer_parity": "requires authorized reference metadata and fixtures before use",
            "cold_start": ["past 28-day product mean", "past 28-day store mean", "past 28-day global mean"],
        },
        "policies": config["policies"], "metrics": config["metrics"], "seed": config["seed"],
        "missing_prediction": config["missing_prediction"],
        "protected_access": "Phase 4 cannot open; separately approved executor required",
        "failure_handling": "stop, preserve hashes and outcomes, require approval for design changes or repeats",
        "protocol_document_sha256": digest(Path("docs/final_evaluation_protocol.md")),
    }
    with FINAL.open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(final, indent=2, allow_nan=False) + "\n")
    with FINAL_RECEIPT.open("x", encoding="ascii", newline="\n") as file:
        file.write(f"{digest(FINAL)}  {FINAL.name}\n")
    print(FINAL_RECEIPT.read_text(encoding="ascii").strip())


if __name__ == "__main__":
    main()
