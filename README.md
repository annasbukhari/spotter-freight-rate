# Spotter Freight Rate Prediction Challenge

Predicts total freight rates in dollars for 12,000 November–December 2025 loads
and the fixed December scenario (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb).

## Report

The technical report (validation approach, train/test split and the fixed December
chart produced by `score.py`) is at
[`reports/freight_rate_report_final.pdf`](reports/freight_rate_report_final.pdf).

## Local setup

Use Python 3.13. The submission archive records verification with Python 3.13.18.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-solution.txt
export PYTHONPATH=src
```

PowerShell setup:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-solution.txt
$env:PYTHONPATH = "src"
```

In the commands below, PowerShell users with an inactive virtual environment
can use `.\.venv\Scripts\python.exe` in place of `python`.

## Local data and scorer

Use the copies supplied directly to you by Spotter.

| Assessment attachment | Local path |
|---|---|
| `train-test.csv` | `data/train_test.csv` |
| `validation.csv` | `data/validation.csv` |
| `validation-predictions-template.csv` | `data/validation_predictions_template.csv` |
| `december-chart-inputs.csv` | `data/december_chart_inputs_original.csv` |
| `score.py` | `score.py` |
| `requirements.txt` | `requirements.txt` |

This source archive contains the solution code, tests, experiment scripts,
and solution dependencies. Keep Spotter’s input files and scorer local.

```bash
python -m freight_rate.cli audit
python -m freight_rate.cli all
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m pytest -q tests
```

The audit creates `artifacts/audit.json`. The prediction command writes
`validation_predictions.csv` and the completed `data/december_chart_inputs.csv`.
The original scorer validates both files and generates `scorer_results/candidate_december.png`.

To reproduce the experiments:

```bash
python experiments/run.py --folds dev_fold1 dev_fold2 --candidates shrunk_rpm_lane cb_rpm_mae champion
python experiments/cold_start.py
python experiments/evaluate_final.py
```

## Evaluation context

The frozen model scored $135.26 MAE on September–October, compared with
$128.87 for the freight baseline. The final 50/50 blend was selected using
that period and scored $110.4 there. Treat the blend figure as an exploratory
offline result. Spotter calculates its accuracy metric on the blind November–December set.

## Approach in one paragraph

Rates are modelled as **rate per mile** with CatBoost (log target, RMSE loss,
back-transformed to dollars). The feature contract uses only what both prediction
files provide: pickup, delivery, distance, equipment, weight and date, plus city
coordinates from a lookup fitted on training rows (unseen cities use the row's own
coordinates). Negative weights are treated as sign errors (their distribution mirrors
the positive one); missing weights stay missing with an indicator. About 1.4% of rows
are gross outliers (~3.4× or ~0.28× the typical rate per mile, not predictable from any
feature); they are dropped from fitting only and kept in every evaluation. The final
prediction is a 50/50 blend of two otherwise-identical models that set the future rate
level differently: one scales by the daily market index, the other carries forward the
last 56 days' level. `quote_signal` is excluded: it equals rate per mile in some months,
is anti-correlated in others, and carries no load information in Nov–Dec.

## Code map

| File | What it does |
|---|---|
| `src/freight_rate/data.py` | Schema-checked loaders; fails on missing files, bad dates/IDs, target in the final file |
| `src/freight_rate/features.py` | Shared feature contract, weight cleaning, city lookup, haversine/circuity |
| `src/freight_rate/models.py` | Baselines, `MarketLevel`, `BoostedRate` (CatBoost/LightGBM), outlier filter, recent-level anchor |
| `src/freight_rate/pipeline.py` | `FinalModel` blend, `train`, `predict`, atomic validated exports |
| `src/freight_rate/validation.py` | Chronological folds |
| `src/freight_rate/audit.py` | Reproducible data audit |
| `src/freight_rate/cli.py` | Entry point |
| `experiments/` | Fold experiments, cold-start replay, final evaluation |
| `tests/` | Date cutoffs, unseen cities, weight rules, schema parity, export contract |

## AI assistance disclosure

The code, experiments and report drafts were produced with an AI coding assistant
(Claude) working under the candidate's direction. Every number reported comes from
runs of the code in this repository.
