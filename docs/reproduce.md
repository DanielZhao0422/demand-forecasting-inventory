# Reproduction and verification

## Preview and test the public project

From the repository root, serve the bundled HTML and public data:

```powershell
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [the case study](http://127.0.0.1:8000/) or [the lab](http://127.0.0.1:8000/demo/). The lab runs on precomputed forecasts and browser-side inventory calculations.

Install Python 3.13 and the pinned project dependencies. Node.js is needed for the presentation parity suite.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,freshretail,ml]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m compileall -q src tests scripts
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m demand_inventory.phase5 validate
.\.venv\Scripts\python.exe scripts/export_lab_data.py --public-fixtures outputs/verification/browser-parity.json
node --test tests/presentation.test.mjs
```

The Python fixture generator independently recomputes 198 isolated orders and 34 sequential replays from the bundled data. With the preview server running, the optional browser tests use Playwright and installed Chrome or Edge:

```powershell
.\.venv\Scripts\python.exe -m pip install playwright==1.65.2
.\.venv\Scripts\python.exe tests/browser_smoke.py
```

Build the exact Pages artifact into a fresh directory with `python scripts/build_site.py outputs/site-preview`. The build verifies both data digests and packages only the declared public files.

## Reproduce the analytical inputs

Obtain the pinned historical file using the [dataset manifest](source_manifest.json) and store it at its declared ignored path. Verify the source and generate the March 30, 2025 development-only analytical snapshot:

```powershell
.\.venv\Scripts\python.exe -m demand_inventory.phase5 validate --source
.\.venv\Scripts\python.exe -m demand_inventory.freshretail_analytics --cutoff 2025-03-30
.\.venv\Scripts\python.exe -m demand_inventory.freshretail_phase2 reconcile
```

An existing verified snapshot can be reused. For a dry run, choose a fresh identifier with `python -m demand_inventory.phase5 dry-run <run-id>`. The [data contract](data_contract.md) and [methodology](methodology.md) describe the processing, forecast, calibration and inventory settings. The evaluation configuration digests and contrast registry are unchanged.

## Verify the published protected research

Protected-run commands execute against the original, byte-for-byte frozen checkout. A maintained research installation stores the checkout separately from the public working tree with the original relative `data/`, `outputs/` and `models/` layout. Set `DEMAND_INVENTORY_FROZEN` to the original checkout directory if it is not in the standard sibling custody location. The original executable checks the historical freeze and receipt chain. The present public configuration validation checks the unchanged evaluation specification and registered contrasts.

```powershell
.\.venv\Scripts\python.exe -m demand_inventory.phase5 verify-run final-v1 --protected
.\.venv\Scripts\python.exe -m demand_inventory.phase5c.official --validate
.\.venv\Scripts\python.exe scripts/export_lab_data.py --output outputs/reproduced
```

The full historical verification requires local bank, forecast, decision, label and log receipts. The official check also uses the official assets and sealed predictions. The export requires both score artifacts, verified label and issue bundles, the final evidence registry and calibration state. These are independent prerequisites for exact reconstruction. The website, its verification and [published aggregate evidence](research_results.md) work from the public checkout.

The original executable configuration is identified by SHA-256 `8f639d3b5023eb98b358a6381839b8b359c460b2a25598fb6284a5f571e3bfde`. The original official correction is `9c3e5bef7a9a44df918b4cfa14417e187a3da4392d0bcd2c1289722ffe2ee3ca`. The immutable files can be recovered at the [original release commit](https://github.com/DanielZhao0422/demand-forecasting-inventory/tree/2f8bfdde27a3321adb7110ebd906cbfa27b6a3fc). The historical result and official score digests are also recorded in the [public export manifest](assets/data/manifest.json). Independently acquire benchmark assets via the [pinned official inventory](phase5_source_manifest.json).
