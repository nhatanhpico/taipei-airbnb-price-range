# Calibrated price ranges for Taipei Airbnb listings: source code

This folder contains the code that produces every result in the report: the scope filter, the baselines B0 and B1, CQR, Mondrian CQR, the evaluation, and the tests. The dataset is **not** included. Step 2 downloads it from Inside Airbnb.

## Contents

| Path | What it is |
|---|---|
| `src/download_data.py` | Downloads one Inside Airbnb Taipei snapshot into `data/raw/<date>/` |
| `src/research_scope.py` | Study scope: entire homes in Wanhua, Zhongzheng and Datong; 1 to 3 weekday nights; check-in within 30 days of the scrape; no official 2026 holidays |
| `src/preprocess_snapshots.py` | Applies the scope to the three snapshots and writes the filter counts |
| `src/price_intervals.py` | Host-grouped splits, features, B0, B1 (LightGBM quantile models), CQR, Mondrian CQR, and coverage, width and interval score per run |
| `src/final_results.py` | Model comparison table, subgroup coverage with bootstrap confidence intervals, feature importance |
| `src/evaluation.py`, `src/validate_predictions.py` | Shared metric functions and an independent recomputation of the metrics |
| `src/make_data_dictionary.py`, `src/plot_selected_eda.py` | Data dictionary and descriptive figures |
| `tests/` | Checks for host separation, the CQR quantile, leakage and the scope counts |
| `notebooks/` | Cleaning, split check, exploratory analysis and coverage-by-band notebooks |
| `reports/` | The outputs reported in the paper, so numbers can be checked without rerunning |
| `data/raw/<date>/SHA256SUMS` | Checksums of the raw snapshot files (the files themselves are not included) |
| `pyproject.toml`, `uv.lock`, `.python-version` | Locked Python 3.12 environment |

## Reproducing the results

All commands run from this folder. The environment is managed with [uv](https://docs.astral.sh/uv/).

```bash
# 1. Environment: installs Python 3.12 and the pinned packages into .venv
uv sync

# 2. Data: the three Inside Airbnb Taipei snapshots (CC BY 4.0), then verify the checksums
uv run python src/download_data.py 2026-03-31
uv run python src/download_data.py 2026-06-30
uv run python src/download_data.py 2026-09-28
cd data/raw/2026-03-31 && sha256sum -c SHA256SUMS --ignore-missing && cd ../../..
cd data/raw/2026-06-30 && sha256sum -c SHA256SUMS --ignore-missing && cd ../../..
cd data/raw/2026-09-28 && sha256sum -c SHA256SUMS --ignore-missing && cd ../../..
# (macOS: use "shasum -a 256 -c" instead of "sha256sum -c")

# 3. Scope filter and filter counts
uv run python src/preprocess_snapshots.py

# 4. Models: two chronological backtests and the September pilot, 20 host splits each
uv run python src/price_intervals.py --train 2026-03-31 --test 2026-06-30 --seeds 20 \
  --metrics reports/metrics/mar_jun.csv --predictions data/processed/mar_jun_predictions.csv
uv run python src/price_intervals.py --train 2026-06-30 --test 2026-09-28 --seeds 20 \
  --metrics reports/metrics/jun_sep.csv --predictions data/processed/jun_sep_predictions.csv
uv run python src/price_intervals.py --seeds 20 \
  --metrics reports/metrics/pilot.csv --predictions data/processed/pilot_predictions.csv

# 5. Final tables and figures: model comparison, subgroup coverage with 95% CIs, feature importance
uv run python src/final_results.py

# 6. Checks
uv run pytest
uv run python src/validate_predictions.py --train 2026-06-30 --test 2026-09-28 \
  --predictions data/processed/jun_sep_predictions.csv --metrics reports/metrics/jun_sep.csv
```

In PowerShell, put each command on one line, because `\` continues a line only in Bash.

Step 4 takes about 15 seconds per run and step 5 about one minute on a laptop.

## Where each result in the report comes from

| Report item | File |
|---|---|
| Scope funnel (742 / 1,033 / 1,306 eligible listings) | `reports/three_snapshot_filter_counts.csv` |
| Main results: coverage with 95% CI, mean width, interval score | `reports/figures/EVAL_02_model_comparison.md` and `.csv` |
| Coverage by district, observed-price band, and returning listings and hosts | `reports/metrics/*_summary.csv`, `reports/figures/EVAL_coverage_ci_by_subgroup.csv` |
| Coverage figures | `reports/figures/EVAL_03_coverage_by_price_band.png`, `EVAL_04_coverage_by_district.png` |
| Pipeline checks | `reports/validation/validation_log.md` |

Steps 4 and 5 regenerate these files. `src/final_results.py` stops if any refit differs from a saved metric row.

## Data

- **Source:** Inside Airbnb, Taipei, snapshots of 2026-03-31, 2026-06-30 and 2026-09-28: `https://data.insideairbnb.com/taiwan/northern-taiwan/taipei/<date>/data/listings.csv.gz`.
- **Licence:** CC BY 4.0.
- Inside Airbnb may remove older snapshots over time.
