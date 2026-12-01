"""Read-only final-protocol validation and array-only official scoring fixtures."""

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from demand_inventory.forecast_metrics import matched
from demand_inventory.freshretail_phase3_data import digest
from demand_inventory.freshretail_phase4_data import ROOT, verify_files
from demand_inventory.inventory import SCENARIOS
from demand_inventory.research_archive import frozen_checkout

FINAL = Path("docs/phase5_evaluation_config.json")
FINAL_RECEIPT = Path("docs/phase5_evaluation_lock.sha256")
OFFICIAL_START = date(2025, 7, 14)
OFFICIAL_END = date(2025, 7, 20)
KEYS = ("store_id", "product_id", "day")
WEATHER = ("precpt", "avg_temperature", "avg_humidity", "avg_wind_level")


def approved_forecast_fields(setting: str) -> tuple[str, ...]:
    if setting == "operational":
        return KEYS
    if setting == "benchmark-compatible":
        return KEYS + WEATHER
    raise ValueError("Unknown official forecast information setting")


def verify_official_keys(roster: list[tuple], predictions: dict[tuple, float]) -> np.ndarray:
    days = {key[2] for key in roster}
    required_days = {OFFICIAL_START + timedelta(days=i)
                     for i in range((OFFICIAL_END - OFFICIAL_START).days + 1)}
    if (len(set(roster)) != len(roster) or set(roster) != predictions.keys()
            or days != required_days):
        raise ValueError("Official predictions must cover the exact unique supplied roster")
    values = np.asarray([predictions[key] for key in roster], dtype=float)
    if not np.all(np.isfinite(values) & (values >= 0)):
        raise ValueError("Official predictions must be finite and nonnegative")
    return values


def official_score(y: np.ndarray, predictions: np.ndarray, psd: np.ndarray,
                   daytime_flags: np.ndarray) -> dict:
    """Documented mask and pooled metric candidate, pending authorized scorer parity."""
    matched(y, predictions)
    if not (y.ndim == 1 and y.shape == psd.shape == daytime_flags.shape
            and np.isfinite(psd).all()
            and np.all((daytime_flags >= 0) & (daytime_flags <= 16) &
                       (daytime_flags == np.floor(daytime_flags)))):
        raise ValueError("Official scoring arrays are invalid or misaligned")
    eligible = (psd >= 0) & (daytime_flags == 0)
    actual, pred = y[eligible], predictions[eligible]
    error = pred - actual
    observed = float(actual.sum())
    cases = int(eligible.sum())
    return {
        "required": len(y), "scored": cases, "observed": observed,
        "wape": float(np.abs(error).sum() / observed) if observed else None,
        "wpe": float(error.sum() / observed) if observed else None,
        "mae": float(np.abs(error).mean()) if cases else None,
        "mse": float(np.mean(error**2)) if cases else None,
    }


def released_history(rows: list[tuple[date, float]], origin: date) -> list[tuple[date, float]]:
    """Pass only observations released by this morning to an origin worker."""
    return [row for row in rows if row[0] < origin]


def validate_final(config: dict, config_id: str, *, path: Path = FINAL,
                   receipt: Path = FINAL_RECEIPT) -> dict:
    key = digest(path)
    if key != receipt.read_text(encoding="ascii").split()[0]:
        raise ValueError("Frozen proposal configuration digest mismatch")
    final = json.loads(path.read_text(encoding="utf-8"))
    if (final["status"] != "proposal-awaiting-approval"
            or final["phase4_configuration_sha256"] != config_id
            or final["source_revision"] != config["source_revision"]
            or final["historical"]["dates"] != config["protection"]["historical"]
            or final["official"]["dates"] != config["protection"]["official"]
            or final["quantile_levels"] != config["quantile_levels"]
            or final["protection_periods"] != config["protection_periods"]
            or final["sequential"]["scenario_count"] != len(SCENARIOS)):
        raise ValueError("Final proposal violates the registered boundaries or scenario grid")
    manifest = verify_files(ROOT / "decisions", config_id)
    if final["phase4_decision_results_sha256"] != manifest["results_sha256"]:
        raise ValueError("Final proposal is linked to different development decision evidence")
    for name, artifact in (
        ("phase4_forecast_manifest_sha256", ROOT / "forecasts/manifest.json"),
        ("phase3_configuration_sha256", Path("docs/phase3_predictive_config.json")),
        ("source_manifest_sha256", Path("docs/source_manifest.json")),
        ("protocol_document_sha256", frozen_checkout() / "docs/final_evaluation_protocol.md"),
    ):
        if final[name] != digest(artifact):
            raise ValueError(f"Frozen proposal dependency mismatch: {name}")
    return {"proposal_sha256": key, "status": final["status"], "protected_reads": 0}
