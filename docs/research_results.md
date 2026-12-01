# Final research results

The project compares forecasts of normalized recorded sales and simulated replenishment decisions. The [case study](index.html) and [interactive lab](demo/index.html) provide the public presentation. Exact values, contrast IDs, evaluation populations and paired intervals are in the [aggregate evidence](assets/data/results.json) and its [source manifest](assets/data/manifest.json).

| Evidence | Candidate and reference | Matched support |
| --- | --- | --- |
| Protected daily forecasting | Stockout-aware ridge WAPE 34.77116% versus conventional 37.74821%, a 7.88659% relative reduction. The paired absolute 95% interval is [−3.06362, −2.88060] percentage points. | 443,801 outcomes across seven daily offsets from six Monday origins, June 2–July 13, 2025 |
| Stockout feature ablation | Within-model daily WAPE fell 0.98841% relative for ridge and 0.87410% for LightGBM. | Same observed daily support for both arms |
| Same-case forecast and decision comparison | Stockout-aware LightGBM WAPE 24.37613% versus conventional 24.66981%, 1.19043% lower. At the 4:1 shortage penalty, its unbuffered isolated loss was 3.77036 versus 3.40257, 10.80926% higher. The aligned WAPE calculation is exploratory. | 121,534 complete nonoverlapping three-day cases in the replay cohort |
| Prespecified same-buffer contrast | Buffered stockout-aware ridge mean isolated loss 2.599498 versus buffered conventional 2.500094, 3.97604% higher. | The same three-day cases and 4:1 penalty |
| Practical uncertainty-aware order comparison | Grouped-residual stockout-aware LightGBM mean isolated loss 2.339123 versus pooled-residual conventional 2.505230, 6.63040% lower. Model family, features and calibration change together. | The same three-day cases and 4:1 penalty |
| Primary sequential scenario | Grouped-residual stockout-aware LightGBM simulated fill 94.06695% versus pooled-residual conventional 92.40327%. Mean normalized cost 1.626996 versus 1.629010, a −0.12363% estimate with paired relative 95% interval [−0.39293%, +0.13341%]. | 8,681 common paths, 303,835 scored series-days per policy |
| Official July 14–20 benchmark | Stockout-aware LightGBM WAPE 24.77809% versus conventional 27.33272%, a 9.34642% relative reduction and the lowest WAPE of six evaluated methods. | Each model issued 70,000 required forecasts. The common mask scored 35,785 outcomes across 10,000 series. |

The official stage reproduced the organizer's key, outcome, prior-sales and stockout mask parity locally. It scored operationally issued predictions using WAPE, signed WPE, MAE and MSE. A separate implementation verified all four metrics. No predictions were submitted to a leaderboard.

The historical paired store bootstrap preserves fixed dates. Costs and quantities use the normalized simulation scale. Observed sales can be censored by stockouts. The primary sequential cost interval includes both decreases and increases.

[Evaluation protocol](final_evaluation_protocol.md) · [Reproduction](reproduce.md) · [Attribution](../NOTICE.md)
