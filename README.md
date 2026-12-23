# Predict Price Ranges for Taipei Airbnb Listings

**Group 13 · Introduction to Machine Learning (115-1) · Final project, Level 3 (Advanced)**

What nightly price is normal for a home like mine? Instead of one number, this project predicts an **80% price
range** for Airbnb entire homes in Taipei's Wanhua, Zhongzheng and Datong districts. It then tests whether
ranges fitted on one quarter still hold in the next.

![A host asks which price fits the home; CalRange answers with a calibrated range](docs/images/teaser.png)

## Results

Our method, **CalRange**, trains LightGBM quantile models and calibrates them with conformalized quantile
regression (CQR) on hosts the model has never seen. Each result is the mean over 20 random host splits.

| Method | Mar → Jun | Jun → Sep | Sep pilot |
|---|---:|---:|---:|
| CapRange: P10–P90 of listings with the same guest capacity | 68.6% | 75.4% | 76.2% |
| QR-LightGBM: quantile regression, not calibrated | 54.2% | 62.3% | 59.6% |
| **CalRange (ours)** | **80.4%** | **85.5%** | **79.5%** |
| 95% confidence interval of CalRange | 75.6–84.7% | 82.2–88.7% | 74.7–83.5% |

*Share of quoted prices inside the predicted range. The target is 80%.*

- **Calibration is what reaches the target.** CalRange also has a better interval score than both baselines in
  every setting, with ranges 2,550–2,950 TWD wide on average.
- **The 80% is an average, not a guarantee.** Cheap listings are covered only 63–72% of the time and mid-priced
  ones 92–94%. Calibrating by district or by predicted price does not fix this.
- **One split can be far off.** Coverage in a single backtest split ranges from 72% to 93%.

![Coverage by price band: cheap listings stay below the 80% target](docs/images/coverage_by_price.png)

All numbers, with interval widths and scores: [final results](reports/final_results.md) ·
[comparison table](reports/figures/EVAL_02_model_comparison.md)

## How it works

![Method overview: uncalibrated ranges are too narrow; CalRange widens them using held-out hosts](docs/images/method.png)

1. **Split by host.** One host often lists several near-identical homes, so fitting and calibration never share a host.
2. **Predict two quantiles.** Two LightGBM models estimate the 10th and 90th percentiles of the log price.
3. **Calibrate.** On the held-out hosts, measure how far prices fall outside the ranges, then move both bounds by one correction.
4. **Test on later data.** Train on March and test on June, train on June and test on September, plus a September
   pilot on held-out hosts.

## Reproduce the results

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the pinned packages. The data is
already in the repository. The three model runs take about 15 seconds each, and the final step about a minute.

```bash
git clone https://github.com/nhatanhpico/taipei-airbnb-price-range.git
cd taipei-airbnb-price-range
uv sync

# 1. Apply the scope filters to the three snapshots
uv run python src/preprocess_snapshots.py

# 2. Two chronological backtests and the September pilot, 20 host splits each
uv run python src/price_intervals.py --train 2026-03-31 --test 2026-06-30 --seeds 20 \
  --metrics reports/metrics/mar_jun.csv --predictions data/processed/mar_jun_predictions.csv
uv run python src/price_intervals.py --train 2026-06-30 --test 2026-09-28 --seeds 20 \
  --metrics reports/metrics/jun_sep.csv --predictions data/processed/jun_sep_predictions.csv
uv run python src/price_intervals.py --seeds 20 \
  --metrics reports/metrics/pilot.csv --predictions data/processed/pilot_predictions.csv

# 3. Comparison table, confidence intervals and figures
uv run python src/final_results.py

# 4. Checks (after step 2, all 53 tests run; before it, 3 are skipped)
uv run pytest
uv run ruff check .
```

In PowerShell, put each command on one line. A rerun can change the last decimal places in `reports/metrics/`
(about 1e-15), which is rounding and does not affect any reported number.

The [validation log](reports/validation/validation_log.md) records an independent recomputation of the metrics and
clean reruns on Linux, Windows and macOS.

## Repository layout

| Path | Contents |
|---|---|
| [`src/`](src/) | Scope filters, features, models, calibration, evaluation and validation |
| [`tests/`](tests/) | Checks for host separation, data leakage, the calibration step and the published counts |
| [`notebooks/`](notebooks/) | 01 cleaning, 02 split and baselines, 03 exploratory analysis, 04 coverage by price band |
| [`data/`](data/) | Raw snapshots with checksums, eligible listings, and the [data dictionary](data/data_dictionary.csv) |
| [`reports/`](reports/) | [Final results](reports/final_results.md), [extended write-up](reports/final_report.md), [data section](reports/data_section.md), [EDA](reports/EDA_Group13_Reviewed_Report.md), metrics and figures |
| [`ML_Final_Report/`](ML_Final_Report/) | LaTeX source of the CVPR-style paper, with one folder per member. [`CVPR/main.tex`](ML_Final_Report/CVPR/main.tex) is the main file |
| [`docs/`](docs/) | [Technical notes](docs/technical-notes.md), [dataset notes](docs/dataset-sharing.md), [project plan](docs/project-plan.md) and the proposal |

**Names.** The code and the files in `reports/` use the original names: B0 is CapRange, B1 is QR-LightGBM and
CQR is CalRange. The [technical notes](docs/technical-notes.md) have the full list.

## Data

Three Taipei snapshots from [Inside Airbnb](https://insideairbnb.com/get-the-data/), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We keep entire homes in the three districts, quoted for
1–3 weekday nights with check-in within 30 days of the scrape and no public holidays.

| Snapshot | All listings | Eligible listings | Hosts |
|---|---:|---:|---:|
| 2026-03-31 | 4,049 | 742 | 247 |
| 2026-06-30 | 6,419 | 1,033 | 272 |
| 2026-09-28 | 6,367 | 1,306 | 317 |

## Limitations

- Prices are quotes shown on the listing page, not what guests paid.
- The scope is narrow: three districts, weekday stays and three snapshots from one year.
- Many listings and hosts return from one quarter to the next, so the backtests are not fully independent.
- Hyperparameters were fixed, not tuned.

## Team and use of AI

Group 13: 姜明志 · 阮梅日英 · 五惺惺 · Olga (洛珈)

Contributions and the use of AI tools are described in the
[extended write-up](reports/final_report.md#contributions-and-use-of-ai-tools).
