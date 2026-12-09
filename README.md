# Freight Rate Prediction

Predicts the posted rate (USD) of a freight load from lane, equipment, weight, date and market
signals. Submission for the Spotter Machine Learning Engineer assessment.

| Metric (clean labels) | Model | Baseline¹ |
|---|---|---|
| **Sep–Oct holdout MAPE** (2-month forward, matches the Nov–Dec target horizon) | **1.63%** | 3.74% |
| Sep–Oct holdout MAE | **$39.12** | $82.70 |
| Rolling-origin CV MAPE (4 folds, mean) | **2.89%** | 4.17% |
| Unseen-city MAPE (8 cities held out, 3 repeats) | **1.82%** | 3.79% |

¹ distance × median rate-per-mile for (equipment, distance band).
Full results: [`reports/metrics.json`](reports/metrics.json), model selection: [`reports/experiments.csv`](reports/experiments.csv).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make setup          # pinned deps + editable install
# put the four assessment CSVs in data/ (see Data below)
make all            # evaluate -> train -> predict -> official scorer -> tests  (~30 s on a laptop)
```

Outputs:

| File | What |
|---|---|
| `validation_predictions.csv` | 12,000 predictions, `load_id,predicted_rate` |
| `data/december_chart_inputs.csv` | 31 December predictions, filled in place (per assessment README) |
| `scorer_results/candidate_december.png` | chart from the provided `score.py` |
| `reports/metrics.json` | holdout, rolling CV, unseen-city results + per-segment breakdown |
| `reports/model_card.json`, `reports/feature_importance.csv` | final model details |
| `artifacts/model.pkl` | fitted model (git-ignored) |

Individual steps: `make evaluate | train | predict | score | test | experiments | eda`.
CLI equivalent: `python -m freight_rate {evaluate,train,predict,all}`.

## Data

Spotter's files are not redistributed (`data/*.csv` is git-ignored). Place them as:

```
data/train_test.csv  data/validation.csv  data/validation_predictions_template.csv  data/december_chart_inputs.csv
```

All inputs are schema-checked on load (`src/freight_rate/io.py`); a malformed file fails fast.

## Approach

### Findings that drive the design

1. **Distribution shift in time.** Train = Jan–Oct 2025, prediction set = Nov–Dec 2025 → validation must be forward-in-time; random K-fold would overstate accuracy.
2. **Unseen cities.** 8 of 72 cities (12% of validation rows) never occur in training → no city-ID features; location enters only via coordinates.
3. **Rate ≈ distance × rate-per-mile.** Distance alone has r = 0.91 with rate. Rate-per-mile falls with distance and varies by equipment (Reefer > Flatbed > Dry Van). Target is modelled as `log(rate)`.
4. **Seasonality is carried by `market_index`**, which is observed for every prediction date (including Nov–Dec). It has a strong 7-day cycle and is mostly a daily, market-level signal.
5. **A drift beyond `market_index`**: at equal market_index, rates are ~6% higher in Sep–Oct than in January (≈ +0.64%/month). Trees cannot extrapolate this, which made the first model under-predict the holdout.

### Data-quality issues

| Issue | Rows (train / val) | Handling |
|---|---|---|
| Corrupted rates (rate-per-mile 0.2×–5× of comparable loads, with an empty gap between 0.5× and 2×) | 677 / – | Dropped from training; rule fitted per fold on training rows only. Metrics reported with and without them |
| Negative weights (sign errors – their rate-per-mile matches normal loads) | 292 / 145 | `abs()` + indicator |
| Weight stuck at 47,500 lb (censored ceiling) | 1,191 / 297 | kept + indicator |
| Missing weight | 300 / 165 | equipment median (fitted on train) + indicator |
| Missing market_index | 374 / 249 | same-day mean market_index + indicator |

Checked and **not** an issue: duplicate ids/rows (none), city coordinates (unique per city), distances (within ±28% of route median; high road/straight-line ratios are just short lanes).

### Model

`LightGBM` regression on `log(rate) − trend(t)`:

- **Features** (22): distance, log distance, haversine distance, circuity, pickup/delivery lat/lon and deltas, bearing (sin/cos), equipment, weight + 3 quality flags, market_index, same-day mean market_index, missing flag, quote_signal, day-of-week. No month/day-of-year (cannot extrapolate past October).
- **Trend**: linear slope of log-rate vs. days, estimated by OLS on daily means of `log(rate / baseline)` while controlling for market_index; removed before fitting, re-applied at prediction.
- **Trees**: chosen by early stopping (fit Jan–Jul, stop on Aug), scaled ×1.15 for the final full-data fit.

Selection evidence (`make experiments`):

| Variant | Holdout MAPE | Rolling-CV MAPE | Worst fold |
|---|---|---|---|
| Baseline table | 3.74% | 4.17% | 5.36% |
| LightGBM, no trend (Huber / L2) | 3.55% / 3.21% | 3.04% / 2.96% | 3.55% / 3.21% |
| **LightGBM + linear trend, L2 (selected)** | **1.63%** | **2.89%** | 4.89% |

### Validation

| Split | Train | Test | Purpose |
|---|---|---|---|
| Temporal holdout (headline) | Jan–Aug | Sep–Oct | same 2-month forward horizon as the real task |
| Rolling-origin CV | Jan–M (M = 5…8) | next 2 months | stability across the season |
| Unseen-city | Jan–Aug minus 8 random cities | Sep–Oct loads touching those cities | simulates the 12% unseen-city rows |

### December chart

`december_chart_inputs.csv` has no coordinates, market_index or quote_signal. Coordinates come
from the city table; market_index and quote_signal are the daily mean/median of the same-day
loads in `validation.csv` (feature columns only – no labels involved). The curve therefore
follows December's weekly market cycle plus the fitted trend: $833–$853, consistent with
recent actual Lexington→Fort Wayne Dry Van loads ($796–$864 in October).

## Limitations

- **Trend extrapolation.** The slope is stable on long windows (0.52–0.72%/month on 7–10 months of data) but noisy on short ones: fold *train Jan–Jun → test Jul–Aug* over-extrapolates a June spike (4.9% MAPE). The 2-month horizon keeps the extrapolated adjustment to ≈1–2%.
- **No December history**: holiday effects (Christmas week) cannot be learned from Jan–Oct data; any holiday effect present in `market_index` is captured, nothing else.
- **Corrupted labels in the scoring set**: if Spotter's ground truth contains the same ~1.5% corrupted rates, they dominate RMSE (holdout RMSE $61 clean vs $631 all rows); MAE and median APE are barely affected.

## Repository layout

```
src/freight_rate/
  config.py     paths, schema, every tunable constant
  io.py         loading + schema validation
  cleaning.py   feature fixes, label-outlier filter
  features.py   feature engineering, daily market calendar
  models.py     baseline, time trend, LightGBM wrapper
  evaluate.py   metrics + the three validation schemes
  predict.py    validation and December inference
  cli.py        evaluate / train / predict / all
scripts/        experiments.py (model selection), eda.py (report figures)
tests/          21 tests: unit tests on synthetic data + checks with the official scorer
reports/        metrics, model card, feature importance, figures
```

Reproducibility: pinned dependencies, fixed seed; two consecutive runs produce byte-identical predictions.
