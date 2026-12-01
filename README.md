# Demand Forecasting & Inventory Decision Engine

**Do Better Demand Forecasts Lead to Better Inventory Decisions?**

This independent portfolio project turns recorded retail sales into point and probabilistic forecasts, then evaluates what those predictions would do to isolated orders and a sequential inventory ledger. The central finding is that a lower forecast error can accompany worse orders when the cost of shortage is asymmetric.

[Live case study](https://danielzhao0422.github.io/demand-forecasting-inventory/) · [Live interactive lab](https://danielzhao0422.github.io/demand-forecasting-inventory/demo/) · [Technical notes](https://danielzhao0422.github.io/demand-forecasting-inventory/technical.html) · [Local preview](#preview-locally)

[![Preview of the case study comparing forecast error and order loss](docs/assets/previews/case-study.png)](docs/assets/previews/case-study.png)
[![Preview of the decision optimizer showing the critical fractile and alternative orders](docs/assets/previews/optimizer.png)](docs/assets/previews/optimizer.png)

## Findings

| Question | Evidence |
| --- | --- |
| How much did forecasting improve? | On **443,801 matched historical daily observations**, stockout-aware ridge reduced pooled WAPE from **37.75% to 34.77%**. That is a **7.89% relative reduction**. |
| Did stockout history help? | Within the same architecture and daily support, stockout inputs reduced WAPE by **0.99% relative for ridge** and **0.87% for LightGBM**. Effects varied across stockout strata. |
| Do better forecasts lead to better orders? | On **121,534 aligned three-day cases**, stockout-aware LightGBM had **1.19% lower WAPE** and **10.81% higher unbuffered order loss** at a 4:1 penalty. The same-case WAPE analysis is exploratory. The prespecified common-buffer stockout ridge comparison increased isolated loss by **3.98%**. |
| Did uncertainty change the decision? | Grouped-residual stockout-aware LightGBM reduced isolated loss by **6.63%** versus pooled-residual conventional forecasting. That comparison changes model family, stockout features and calibration together. |
| What happened over time? | Across **8,681 common paths**, simulated fill improved from **92.40% to 94.07%**. Estimated mean cost changed **−0.12%**, with a paired 95% relative interval **[−0.39%, +0.13%]**. The study covered 13 scenarios and four boundary checks. |

A **separate official forecasting evaluation**, July 14–20, 2025, scored all six sealed operational forecasts locally after full organizer reference parity. Stockout-aware LightGBM had the lowest WAPE at **24.78% versus 27.33%** conventional, a **9.35% relative reduction**. Each method predicted 70,000 required pair-dates and was scored on 35,785 eligible observations. [Official and historical evidence](docs/research_results.md)

## Architecture and methods

**FreshRetailNet-LT Parquet → DuckDB SQL and analytical Parquet → origin-safe features → ridge and LightGBM → residual or direct quantiles → matched scoring and inventory replay → static presentation**

- Calendar-aware SQL preserves absent days and observed zeros. Features include lagged values, trailing statistics and historical availability. Global models pool information across store–product series.
- Chronological tuning uses pre-reserve outcomes. Forecast workers receive only as-of data and seal predictions before separate protected scoring. Historical uncertainty intervals are matched store-cluster resamples with fixed evaluation dates.
- The isolated newsvendor chooses an order target using the quantile implied by shortfall and overage penalties. Sequential simulation tracks receipts, inventory position, orders, fulfillment, closing stock and pending orders.
- The static demo uses precomputed daily and cumulative forecasts and live JavaScript order and ledger calculations. It includes scenario rankings and benchmark diagnostics.

Python 3.13, DuckDB, PyArrow/Parquet, NumPy, LightGBM, Matplotlib, pytest and Ruff. The frontend uses HTML, CSS and browser JavaScript.

## Preview locally

From the repository root on Windows:

```powershell
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [the case study](http://127.0.0.1:8000/) and [the interactive demo](http://127.0.0.1:8000/demo/). The bundled public data are sufficient for both pages. Use a modern browser. Cancel the server with Ctrl+C.

## Reproduce and verify

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,freshretail,ml,benchmark,plots]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts
```

Those commands verify the Python implementation and its fixtures. With the verified local research outputs available:

```powershell
.\.venv\Scripts\python.exe -m demand_inventory.phase5 validate --source
.\.venv\Scripts\python.exe -m demand_inventory.phase5 verify-run final-v1 --protected
.\.venv\Scripts\python.exe -m demand_inventory.phase5c.official --validate
.\.venv\Scripts\python.exe scripts/export_phase6.py --fixtures outputs/phase6/browser-parity.json
node --test tests/phase6_decision.test.mjs
```

Browser QA uses the preview server and an installed Chrome or Edge browser. Install the optional verifier only if you want to run these checks.

```powershell
.\.venv\Scripts\python.exe -m pip install playwright==1.65.2
.\.venv\Scripts\python.exe tests/phase6_browser.py
```

Full research reproduction needs the pinned inputs and the applicable staged evaluation controls. [Reproducibility guide](docs/reproduce.md) · [Public export manifest](docs/assets/data/manifest.json)

## Repository guide

| Location | Contents |
| --- | --- |
| [src/demand_inventory](src/demand_inventory/) | Data checks and processing, forecasts, calibration, inventory ledger and evaluation |
| [tests](tests/) | Research regression, browser and decision parity tests |
| [scripts/export_phase6.py](scripts/export_phase6.py) | Hash-verified export of the public evidence and replay examples |
| [docs](docs/) | Static presentation source, technical contracts and evaluation protocol |
| [Results](docs/research_results.md) | Public findings, matched populations and source evidence |

## Data, attribution and limitations

Dingdong-Inc (2026), *FreshRetailNet-LT*, v1.0, Hugging Face, [pinned revision](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT/tree/8a9543bee53de0e2edc90881c2bbd2bfb711cc51), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The verified panel contains **7,869,549** observations across 22,939 series. The presentation subsets historical series, summarizes stockout flags and derives forecasts and scenario replays. Code and upstream data licensing are separate. [Source and distribution notes](docs/technical.html#attribution)

Recorded normalized sales can be censored by stockouts. Replenishment results report normalized simulated cost and fulfillment under stated assumptions, with perishability, capacity and substitution outside the model. The paired uncertainty intervals describe store variation on fixed dates. Official scoring used operational information and took place locally.

The original project code uses the [MIT License](LICENSE). Upstream data and licensed adaptations retain their own terms. [Data and third-party notices](NOTICE.md)
