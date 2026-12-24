# Calibrated price ranges for Taipei Airbnb listings: source code

This folder contains the code that produces every result in the report: the scope filter, the two baselines, CalRange and its variants, the evaluation, and the tests. The dataset is **not** included. Step 2 downloads it from Inside Airbnb.

## Method names

The report and the code use different names for the same methods:

| In the report | In the code and the CSV files |
|---|---|
| CapRange | `B0 capacity` |
| QR-LightGBM | `B1 with reviews` |
| **CalRange (ours)** | `CQR with reviews` |
| CalRange-District | `Mondrian CQR district` |
| CalRange-Price | `Mondrian CQR pred band` |
| CalRange w/o reviews | `CQR no reviews` |

The settings Mar→Jun, Jun→Sep and Sep pilot are `mar_jun`, `jun_sep` and `pilot`. The CSV files also hold `B1 no reviews`, the uncalibrated model without review features.

Groups: `lower`, `middle` and `upper` are the price bands \$, \$\$ and \$\$\$ of Table 5. `same listing` is "Returning listing" and `same host` is "Returning, new listing" in Table 6.

## Contents

| Path | What it is |
|---|---|
| `src/download_data.py` | Downloads one Inside Airbnb Taipei snapshot into `data/raw/<date>/` |
| `src/research_scope.py` | Study scope: entire homes in Wanhua, Zhongzheng and Datong; 1 to 3 weekday nights; check-in within 30 days of the scrape; no official 2026 holidays |
| `src/preprocess_snapshots.py` | Applies the scope to the three snapshots and writes the filter counts |
| `src/price_intervals.py` | Host splits, features, all methods of the table above, and coverage, width and interval score per run |
| `src/final_results.py` | Model comparison table, subgroup coverage with bootstrap confidence intervals, feature importance |
| `src/failure_cases.py` | Error analysis per host split |
| `src/paper_numbers.py` | Compares the result numbers printed in the report with the reproduced outputs |
| `src/evaluation.py`, `src/validate_predictions.py` | Shared metric functions and an independent recomputation of the metrics |
| `src/make_data_dictionary.py`, `src/plot_selected_eda.py` | Data dictionary and descriptive figures |
| `paper_figures/` | Scripts for Figure 3 and the chart in Table 5 (they write TikZ files for `pdflatex`) |
| `tests/` | Checks for host separation, the CQR quantile, leakage and the scope counts |
| `notebooks/` | 01 cleaning, 02 split check, 03 exploratory analysis, 04 coverage by band for one split, 05 independent recount of the scope filters. Run them in order after step 4 with `uv run jupyter lab` |
| `reports/` | The outputs reported in the paper, so numbers can be checked without rerunning |
| `data/raw/<date>/SHA256SUMS` | Checksums of the raw snapshot files (the files themselves are not included) |
| `pyproject.toml`, `uv.lock`, `.python-version` | Locked Python 3.12 environment |

## Reproducing the results

All commands run from this folder. The environment is managed with [uv](https://docs.astral.sh/uv/). No GPU is needed.

```bash
# 1. Environment: installs Python 3.12 and the pinned packages into .venv
uv sync

# 2. Data: the three Inside Airbnb Taipei snapshots (CC BY 4.0), then verify the checksums
uv run python src/download_data.py 2026-03-31
uv run python src/download_data.py 2026-06-30
uv run python src/download_data.py 2026-09-28
(cd data/raw/2026-03-31 && sha256sum -c SHA256SUMS --ignore-missing)
(cd data/raw/2026-06-30 && sha256sum -c SHA256SUMS --ignore-missing)
(cd data/raw/2026-09-28 && sha256sum -c SHA256SUMS --ignore-missing)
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

# 5. Final tables and figures: model comparison, subgroup coverage with 95% CIs, feature importance, error analysis
uv run python src/final_results.py
uv run python src/failure_cases.py
uv run python paper_figures/make_fig3.py          # writes paper_figures/figure3.tex, compile with pdflatex
uv run python paper_figures/make_table5_chart.py  # writes paper_figures/table5_chart.tex

# 6. Checks: tests, independent recomputation, and the numbers of the report
uv run pytest
uv run python src/validate_predictions.py --train 2026-06-30 --test 2026-09-28 \
  --predictions data/processed/jun_sep_predictions.csv --metrics reports/metrics/jun_sep.csv
uv run python src/paper_numbers.py
```

In PowerShell, put each command on one line, because `\` continues a line only in Bash. Skip the three `sha256sum` lines there. Step 3 checks the SHA-256 of every listings file and stops on a mismatch.

On a laptop, step 4 takes about one minute per run, step 5 about five minutes and step 6 about one minute.

## Where each result in the report comes from

| Report item | File |
|---|---|
| Table 1 (scope filters, hosts) | `reports/three_snapshot_filter_counts.csv`, `reports/three_snapshot_quality.csv` |
| Returning listings and hosts (Sec. 3.3) | `reports/three_snapshot_overlap.csv` |
| Table 4 (coverage with 95% interval, width, interval score) | `reports/figures/EVAL_02_model_comparison.md` and `.csv` |
| Table 5 (price bands), Table 6 (district, host status) | `reports/figures/EVAL_coverage_ci_by_subgroup.csv` |
| Error analysis (Sec. 4.4), fit and calibration coverage, wins per split (Sec. 4.1) | `reports/figures/EVAL_06_failure_cases.csv` |
| Figure 3 | `paper_figures/make_fig3.py` |
| Result numbers above and in the text | `reports/paper_numbers.csv` |
| Pipeline checks | `reports/validation/validation_log.md` |

Steps 3 to 6 regenerate these files, except the validation log. `src/final_results.py` stops if any refit differs from a saved metric row, and `src/paper_numbers.py` ends with an error if a number of the report differs. If you change step 4, delete `data/processed/final_results/` first, because step 5 caches its refits there.

## Data

- **Source:** Inside Airbnb, Taipei (<https://insideairbnb.com/get-the-data/>), detailed listings files:
  - <https://data.insideairbnb.com/taiwan/northern-taiwan/taipei/2026-03-31/data/listings.csv.gz>
  - <https://data.insideairbnb.com/taiwan/northern-taiwan/taipei/2026-06-30/data/listings.csv.gz>
  - <https://data.insideairbnb.com/taiwan/northern-taiwan/taipei/2026-09-28/data/listings.csv.gz>
- **Licence:** CC BY 4.0.
- Inside Airbnb may remove older snapshots over time.
