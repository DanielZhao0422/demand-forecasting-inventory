# Reproduce and verify

## Preview the public presentation

From the repository root, run `python -m http.server 8000 --bind 127.0.0.1 --directory docs`. Visit [the case study](http://127.0.0.1:8000/) or [the lab](http://127.0.0.1:8000/demo/). The public aggregates and five examples are bundled. The browser does not need the original training file, official targets, receipts or model banks.

The Pages job packages an allowlist with `python scripts/phase7_release.py --pages _site`. It checks the JSON byte counts and digests before copying the public HTML, browser code, styles, mark and data. The [public export manifest](assets/data/manifest.json) records source provenance and analysis definitions.

## Verify the research software

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,freshretail,ml,benchmark,plots]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m compileall -q src tests scripts
.\.venv\Scripts\python.exe -m pip check
```

Browser smoke verification requires Playwright 1.65.2, Chrome or Edge and the local preview. Run `python tests/phase6_browser.py` after the optional Playwright install. Node's presentation parity suite requires the local Python-generated fixture at `outputs/phase6/browser-parity.json`.

## Reproduce the protected research and export

Independently obtain the exact pinned inputs via the [historical source manifest](source_manifest.json) and [official asset inventory](phase5_source_manifest.json). Preserve those bytes under their local paths and run `python -m demand_inventory.phase5 validate --source`. See the [frozen protocol](final_evaluation_protocol.md), `python -m demand_inventory.phase5 --help` and the [official correction manifest](phase5c_official_keys_manifest.json).

The original run's verification requires its local forecast, calibration, decision and audit artifacts. Confirm them with `python -m demand_inventory.phase5 verify-run final-v1 --protected`. The official correction verifier also needs the pinned target and organizer reference assets and the original sealed forecast. The export script additionally consumes the completed historical and official results, local verification receipts, final evidence registry and the prior-artifact digest snapshot. These local research records are private prerequisites for byte-level reproduction of the original run.

Some preserved methodology documents refer to earlier local handoffs and audit notes. Public summaries and reproduction entry points are available in [final research results](research_results.md) and this guide.

With those inputs available, use `python scripts/export_phase6.py --output outputs/phase6/reproduced --fixtures outputs/phase6/browser-parity.json` and `node --test tests/phase6_decision.test.mjs`. The export checks source digests and writes separate presentation outputs.
