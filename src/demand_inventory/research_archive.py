"""Locate and run the unchanged executable used for published protected results."""

import os
import subprocess
import sys
from pathlib import Path

from demand_inventory.freshretail_phase3_data import digest

ORIGINAL_MANIFEST = Path("docs/phase5_executable_manifest.json")
ORIGINAL_LOCK = Path("docs/phase5_executable_lock.sha256")
ORIGINAL_ID = "8f639d3b5023eb98b358a6381839b8b359c460b2a25598fb6284a5f571e3bfde"


def frozen_checkout() -> Path:
    default = Path.cwd().parent / "demand-forecasting-inventory-research-custody" / "frozen"
    root = Path(os.environ.get("DEMAND_INVENTORY_FROZEN", str(default))).resolve()
    manifest, lock = root / ORIGINAL_MANIFEST, root / ORIGINAL_LOCK
    if not manifest.is_file() or not lock.is_file():
        raise FileNotFoundError("The protected verifier requires the original frozen checkout. See docs/reproduce.md.")
    if digest(manifest) != ORIGINAL_ID or lock.read_text(encoding="ascii").split()[0] != ORIGINAL_ID:
        raise ValueError("Original executable manifest or lock does not match the published run")
    return root


def run_frozen(module: str, *args: str) -> str:
    root = frozen_checkout()
    return subprocess.check_output(
        [sys.executable, "-m", module, *args], cwd=root, text=True,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
    ).strip()
