# Taipei Airbnb Price-Range Prediction

**Group 13 · Introduction to Machine Learning (115-1) · Final project, Level 3 (Advanced)**

We predict an **80% nightly-price range**, not a single price, for Airbnb *entire homes* in Taipei's
Wanhua, Zhongzheng and Datong districts. A LightGBM quantile model gives the lower and upper bounds, and
conformalized quantile regression (CQR) calibrates them so that about 80% of true prices fall inside.

The syllabus lists the final project (20% of the grade) for **Dec 15 and Dec 22**.

[Project plan and milestones](docs/project-plan.md)

> **Which document is the source of truth?** [`docs/proposal_revision.md`](docs/proposal_revision.md), the revised
> scope. The original PDF in `docs/` is outdated: it predicts a single price with Ridge and LightGBM for all of Taipei.
> This README follows the revision.

---

## Where we stand (2026-12-08)

**Final results:** [`reports/final_results.md`](reports/final_results.md) has the main findings, the model
comparison table, coverage by price band and district with 95% confidence intervals, and a feature-importance
check. Its figures and tables are in `reports/figures/EVAL_*`.

**Member 1 data handoff:** [source and quality notes](docs/dataset-sharing.md),
[report-ready Data section](reports/data_section.md),
`data/processed/eligible_2026-{03-31,06-30,09-28}.parquet`, and
`reports/three_snapshot_{filter_counts,quality,overlap}.csv`. The six older EDA
figures (and `reports/EDA_Group13_Reviewed_Report.md`) describe the former cleaning scope. Notebooks 02 and 03
now read notebook 01's selected-scope output, so rerunning 03 redraws them on the selected scope; the selected-scope figure is
`reports/figures/selected_scope_price_and_district.png`.

From the repository root (macOS, Linux, PowerShell or Git Bash):

```bash
uv run python src/preprocess_snapshots.py
uv run python src/plot_selected_eda.py
```

Both commands use the locked environment and only rebuild data/EDA artifacts;
they do not train or evaluate a model. See the Data section for the remaining
temporal leakage checks.

| | Status |
|---|---|
| ✅ | **Sep 2026 snapshot** is downloaded, checked against the recorded SHA-256 manifest, and filed in `data/raw/2026-09-28/`. Selected scope filtering now uses `src/research_scope.py`; the earlier interim cleaned file and six EDA figures describe the former scope. |
| ✅ | **Split check, baselines and shared evaluation** in `notebooks/02_split_baseline_MJ.ipynb`. The host-grouped split (seed 42) is made in the cleaning notebook, and 02 checks that no host is on both sides. Score models with `src/evaluation.py`: `evaluate()` for a price (RMSE, MAE and R² on log price, plus MAE in TWD), `evaluate_interval()` and `interval_by_group()` for a range (coverage and width, overall and by district or price level). On the Sep development split (selected scope, the pilot's 340 seed-42 test listings), the median baseline has MAE 1,330 TWD and R² ≈ 0; one P10 to P90 range for every listing covers 79.7% and is 4,305 TWD wide. The former Sun–Thu scope gave 1,087 TWD, 84.5% and 4,460 TWD. |
| ✅ | Repo layout, [data dictionary](data/data_dictionary.csv), downloader script and a locked `uv` environment exist. The GitHub repo is **private** (`nhatanhpico/taipei-airbnb-price-range`), because `docs/` holds the proposal PDF with student IDs. The owner adds teammates under *Settings → Collaborators*. |
| ✅ | **September pilot completed.** On 340 listings from 64 held-out hosts (seed 42), CQR with reviews covered 280 quotes (82.4%). [Pilot metrics](reports/sep-pilot-metrics.csv) include the district and price-band breakdowns. |
| ✅ | **March, June and September detailed listings are local and checksum recorded.** Selected-scope eligible pre-split cohorts and counts are in `data/processed/` and `reports/three_snapshot_*.csv`. |
| ✅ | **Both chronological backtests and a 20-seed pilot are done** (`src/price_intervals.py --seeds 20`). Averaged over 20 fit/calibration host splits, CQR with reviews covers 80.4% (Mar → Jun), 85.5% (Jun → Sep) and 79.5% (Sep pilot). Coverage is reported by district, observed-price band and whether a test listing or its host was already in the training snapshot. The Mondrian CQR extension did not meet its pre-set success criterion. Results are in [`reports/metrics/`](reports/metrics/) and [§5](#backtest-results-20-seeds). |
| ✅ | **Final evaluation done** (`src/final_results.py`). CQR with reviews meets the 80% target on average: 80.4% (95% CI 75.6–84.7%) for Mar → Jun, 85.5% (82.2–88.7%, conservative) for Jun → Sep and 79.5% (74.7–83.5%) for the pilot. Cheap listings stay under-covered (63–72%) in every setting. Size and layout features dominate the permutation importance. See [final results](reports/final_results.md). |
| ✅ | **Approved scope:** all occupied nights Monday–Friday, excluding official DGPA holidays and including ordinary holiday eves. `src/research_scope.py` is shared by notebook 01 and the pilot script. The former Sun–Thu plus holiday-eve rule produced 1,370 September rows before trimming; the selected rule produces 1,306. The original calculation behind the proposal's “1,370 test” figure is partially verified and is not a research blocker; see the Data section. |

---

## 1. The project at a glance

| | |
|---|---|
| **Scope** | Entire homes (`room_type == "Entire home/apt"`) in Wanhua 萬華區, Zhongzheng 中正區, Datong 大同區. Quoted for 1 to 3 weekday nights, check-in within 30 days of the scrape, holidays excluded. |
| **Label** | Weekday nightly price in TWD, modelled as log price. Output is an interval `[low, high]`, a predicted 80% range. |
| **Backtests** | Two time-based splits: **Mar → Jun** and **Jun → Sep**. The proposal lists 1,143 training and 1,370 test listings for the second split. |
| **Baseline B0** | 10th to 90th percentile of training prices among listings with the same guest capacity (`accommodates`). Mirrors how a host checks similar-sized units. |
| **Baseline B1** | LightGBM quantile regression, one model for the lower bound and one for the upper bound. |
| **Main model** | B1 calibrated with CQR, using a calibration set held out **by host**. |
| **Challenges** | Skewed prices · mostly one-bedroom units · many listings per host · studios stored as missing bedrooms in some snapshots · price columns that leak the label. |

## 2. Quick start

The environment is managed with [uv](https://docs.astral.sh/uv/). `pyproject.toml` lists the packages and `uv.lock` pins the exact versions, including Python 3.12, pandas, PyArrow, scikit-learn, NumPy, Matplotlib, and LightGBM. The Member 1 PowerShell and Git Bash commands above were verified on Windows.
The downloader and data dictionary scripts also run with the Python standard library. The model uses the locked environment.

```bash
# 1. environment: installs Python 3.12 and every pinned package into .venv
uv sync

# 2. optionally fetch the Sep snapshot if absent, then verify it separately
uv run python src/download_data.py 2026-09-28
cd data/raw/2026-09-28 && shasum -a 256 -c SHA256SUMS && cd ../../..   # Linux: sha256sum -c

# 3. (re)build the data dictionary; also reports schema problems in any snapshot
uv run python src/make_data_dictionary.py 2026-09-28

# 4. models: the two chronological backtests and the September pilot, 20 host splits each (~15 s per run)
uv run python src/price_intervals.py --train 2026-03-31 --test 2026-06-30 --seeds 20 \
  --metrics reports/metrics/mar_jun.csv --predictions data/processed/mar_jun_predictions.csv
uv run python src/price_intervals.py --train 2026-06-30 --test 2026-09-28 --seeds 20 \
  --metrics reports/metrics/jun_sep.csv --predictions data/processed/jun_sep_predictions.csv
uv run python src/price_intervals.py --seeds 20 \
  --metrics reports/metrics/pilot.csv --predictions data/processed/pilot_predictions.csv

# 5. final results: comparison table, subgroup coverage with 95% CIs, feature importance (~1 min)
uv run python src/final_results.py

# notebooks
uv run jupyter lab
```

The same `uv run` commands work in PowerShell; put each command on one line, because `\` continues a line only in Bash.

**Validation (Member 3).** After step 4:

```bash
uv run pytest
uv run ruff check .
uv run python src/validate_predictions.py --train 2026-06-30 --test 2026-09-28 \
  --predictions data/processed/jun_sep_predictions.csv --metrics reports/metrics/jun_sep.csv
```

`validate_predictions.py` recomputes the seed-42 coverage, width and interval score from the predictions file with
`src/evaluation.py` and compares them with the metrics file. For Mar → Jun use `--train 2026-03-31 --test 2026-06-30`;
for the pilot leave out both. The check results are in [`reports/validation/validation_log.md`](reports/validation/validation_log.md).

**Model outputs.** `--seeds N` runs host splits with seeds 42, 43, …, 42+N−1, so `--seeds 1` reproduces the original
seed-42 results. Each run writes:

- `reports/metrics/<run>.csv`: one row per seed × model × subgroup (`seed, model, grouping, subgroup, listings,
  covered, coverage, mean_width_twd, mean_score_twd`). `grouping` is `overall`, `district`, `price_band`
  (observed price vs fit-set quartiles) or `returning` (`same listing`, `same host` or `new host` relative to the
  training snapshot).
- `reports/metrics/<run>_summary.csv`: the same subgroups averaged over seeds, with the standard deviation, minimum
  and maximum of coverage and the mean and standard deviation of width and interval score.
- `data/processed/<run>_predictions.csv` (not in git): seed-42 listing-level bounds for every model, with the
  `returning` label. Rerun the commands above to regenerate it.

In a backtest the test quarter is fixed, so the seed only changes the fit/calibration host split and LightGBM's
randomness. In the pilot it also changes which hosts are held out for testing. `reports/sep-pilot-metrics.csv` is
the original seed-42 pilot output in the older format.

**Final results (Member 4).** `src/final_results.py` reads `reports/metrics/` and refits seeds 42–61, because
the confidence intervals need listing-level hits for every seed. It stops if any refit differs from a saved
metric row. It writes `reports/figures/EVAL_02`–`EVAL_05` and the tables behind them, and caches the hits in
`data/processed/final_results/`, which is not in git.

To add a package, run `uv add <package>` and commit **both** `pyproject.toml` and `uv.lock`.

## 3. Repository layout

```
final_project/
├── README.md
├── pyproject.toml                    ← dependencies (managed by uv)
├── uv.lock                           ← exact pinned versions, commit it
├── .python-version                   ← 3.12
├── .gitignore
├── docs/
│   ├── proposal_revision.md          ← revised scope (source of truth)
│   └── Group13_Project_Proposal.pdf  ← original proposal (outdated)
├── data/
│   ├── data_dictionary.csv           ← every column: type, role, fill rate, meaning
│   ├── raw/                          ← selected source files and manifests tracked
│   │   └── 2026-09-28/               ← one folder per snapshot, named by its date
│   │       ├── listings.csv.gz  calendar.csv.gz  reviews_summary.csv
│   │       ├── listings_summary.csv  neighbourhoods.csv  neighbourhoods.geojson
│   │       └── SHA256SUMS            ← recorded source checksums
│   ├── interim/                      ← cleaned or filtered tables (not in git)
│   └── processed/                    ← eligible pre-split cohorts tracked; predictions ignored
├── notebooks/                        ← 01 cleaning, 02 split and baselines, 03 EDA, 04 coverage bands (see §6)
├── src/
│   ├── download_data.py              ← fetch a snapshot from Inside Airbnb
│   ├── research_scope.py             ← shared scope filters (weekday, holiday, 30-day rules)
│   ├── preprocess_snapshots.py       ← eligible cohorts and filter counts for the three snapshots
│   ├── plot_selected_eda.py          ← selected-scope EDA figure
│   ├── price_intervals.py            ← fit, calibrate and evaluate price intervals (B0, B1, CQR, Mondrian)
│   ├── validate_predictions.py       ← independent recomputation of the seed-42 metrics
│   ├── final_results.py              ← model comparison, subgroup coverage CIs, feature importance
│   ├── make_data_dictionary.py       ← regenerate the dictionary and run the schema check
│   └── evaluation.py                 ← shared scoring: evaluate() for a price, evaluate_interval() for a range
├── tests/                            ← pytest checks: scope, splits, leakage, CQR, validation
├── models/                           ← saved models (not in git)
├── slides/                           ← slide exports
└── reports/
    ├── final_results.md              ← main findings, comparison table and figures (Member 4)
    ├── data_section.md               ← report-ready Data section (Member 1)
    ├── drafts/                       ← setup and limitations draft (Member 3)
    ├── validation/                   ← recomputation checks and validation log (Member 3)
    ├── metrics/                      ← per-seed and summary metrics for each run (see §2, step 4)
    └── figures/                      ← EDA_* and EVAL_* figures and tables for the report and slides
```

The March and June detailed listings and September's seven source files are included in this branch, with exact-file ignore exceptions. Other raw and generated files remain ignored. See [dataset documentation](docs/dataset-sharing.md) for the limits of historical download provenance.

---

## 4. Data

### 4.1 What is in the Sep 2026 snapshot

Inside Airbnb, Taipei, scraped **2026-09-28 and 2026-09-29**. It holds **6,367 listings** (4,525 of them
entire homes) across Taipei's 12 districts.

| File | Size | What it is | Use |
|---|---|---|---|
| `listings.csv.gz` | 6,367 rows × 90 cols | Detailed listings: attributes, amenities, review scores, host profile, price quote. **The main table.** | **Yes** |
| `calendar.csv.gz` | 2,323,955 rows × 5 cols | Daily availability and min/max nights for 365 days. **No prices.** | Optional |
| `reviews_summary.csv` | 242,159 rows × 2 cols | One row per review: `listing_id`, `date`. No text, no scores. Covers 5,139 listings. | Optional (recent-review counts) |
| `listings_summary.csv` | 6,367 rows × 19 cols | Inside Airbnb's slim listings file. Same listings, subset of the columns above. | No (redundant) |
| `neighbourhoods.csv/.geojson` | 12 districts | District names (Chinese) and boundaries. | Optional (maps) |

### 4.2 How the label works

Each listing in this snapshot stores **one price quote**: a check-in date, a check-out date and the price per
night. The calendar file has no prices, so there is no price for any other date. This is why the scope reads
"quoted for 1 to 3 weekday nights within 30 days".

- **Label = `price_quote_price_per_night`** (TWD). 96.7% of in-scope listings have one. The rest have no label and are dropped.
- **Do not skip the 1 to 3 night filter.** 927 listings (all room types) carry a 30-night quote, and 920 of those are monthly-priced (discounted). None of the 1 to 3 night quotes is monthly-priced, so the filter removes exactly that problem.
- **`price` is the label in disguise.** It is the same number as `price_quote_price_per_night`, formatted as text (`$1,181.69`), in every row where both exist.
- **Prices are heavily skewed.** For the candidate scope below (n = 1,438): median 2,527 TWD, mean 3,344, 90th percentile 5,899, 99th percentile 13,579, **maximum 109,053**. Hence log price and trimming.

### 4.3 Scope funnel on the Sep 2026 snapshot

| Step | Listings |
|---|---:|
| All listings | 6,367 |
| Entire home/apt | 4,525 |
| … in Wanhua / Zhongzheng / Datong | 2,260 (1,437 / 554 / 269) |
| … with a priced quote (has a label) | 2,186 |
| … quote is 1 to 3 nights | 1,757 |
| … check-in within 30 days of the scrape | 1,598 |
| … all occupied nights fall Monday through Friday | 1,322 |
| … no occupied night falls on a public holiday | 1,306 |
| … listing ID, host ID and positive capacity present | **1,306** |

The pilot allows check-in 0–30 days after each listing's scrape, inclusive. Checkout is excluded
from the occupied nights, so a Friday-to-Saturday one-night stay qualifies on an ordinary Friday.
The proposal gives 1,370 September listings. The original filter that produced that count is unverified.

### 4.4 Data dictionary (short version)

The full dictionary is [`data/data_dictionary.csv`](data/data_dictionary.csv): 99 columns with `type`, `role`,
fill rate over all listings and over the in-scope listings, and a one-line description. Open it in Excel or
Sheets, or with `pd.read_csv("data/data_dictionary.csv", encoding="utf-8-sig")`. The `role` column drives
the modelling rules:

| Role | Columns (from `listings.csv.gz`) |
|---|---|
| **label** | `price_quote_price_per_night` |
| **leak: never a feature** | `price`, `price_quote_total_price`, `price_quote_raw`, `estimated_revenue_l365d` |
| **scope filter** | `room_type`, `neighbourhood_cleansed`, `last_scraped`, `price_quote_checkin_date`, `price_quote_checkout_date` |
| **group key** | `host_id` (split by this; `host_profile_id` is 1:1 with it) |
| **feature: size & layout** | `accommodates`, `bedrooms`, `beds`, `bathrooms_text` (parse to a count and a shared flag) |
| **feature: amenities** | `amenities` (JSON list → multi-hot of the 60 most frequent) |
| **feature: location & type** | `neighbourhood_cleansed`, `latitude`, `longitude`, `property_type` |
| **feature: reviews** | `number_of_reviews`, `_ltm`, `_l30d`, `_ly`, `first_review`, `last_review` (→ days since), `reviews_per_month`, seven `review_scores_*` |
| **feature: host** | `host_is_superhost`, `hosts_time_as_host_years` + `_months` (tenure), `host_listings_count`, `calculated_host_listings_count` |
| **optional (20)** | Not in the plan, so discuss before using: `availability_*`, `estimated_occupancy_l365d`, `minimum_nights`, `host_identity_verified`, … |
| **empty (14)** | 0% filled in Sep 2026: `host_since`, `host_response_time`, `host_response_rate`, `host_acceptance_rate`, `instant_bookable`, `license`, `bathrooms`, `neighbourhood`, `neighbourhood_group_cleansed`, `neighborhood_overview`, `host_neighbourhood`, `host_thumbnail_url`, `host_total_listings_count`, `calendar_updated` |

A feature must be filled in **both** the training and the test snapshot of a backtest. The empty
columns above are unusable for the Sep test set even if Mar and Jun happen to fill them.

### 4.5 Known quirks (verified on the Sep 2026 snapshot)

- **Studios:** `bedrooms = 0` means studio here (163 of 2,260 in-scope listings, 7%). The proposal says some snapshots leave studios blank. Apply "blank → studio (0)" in every snapshot. Sep has 4 blank in scope.
- **Mostly one-bedroom:** 1,335 of 2,260 in-scope listings (59%).
- **Many listings per host:** the 2,260 in-scope listings belong to only **528 hosts** (about 4.3 each). A random split would put a host's near-identical listings on both sides, so always split by `host_id`.
- **No reviews:** 9.6% of in-scope listings have no review fields (they are filled for 90.4%). Add a missing indicator, and treat these as the cold-start group.
- **Host tenure:** `host_since` is empty, so build tenure from `hosts_time_as_host_years * 12 + hosts_time_as_host_months`.
- **Carried-over records:** 630 listings are tagged `source = "previous scrape"`. I have not checked how they differ.
- **Chinese text:** district names are in Chinese (萬華區 Wanhua, 中正區 Zhongzheng, 大同區 Datong). Keep files in UTF-8.

---

## 5. Modeling plan

All of this comes from the revised proposal. Items marked *(proposed)* are my reading and are open for the team to change.

**Preprocessing, in this order**

1. Apply the scope filters (§4.3).
2. Take the log of price.
3. Trim extreme prices, with thresholds learned **from the training snapshot only**. The PDF used 0.5% per tail.
4. Set missing `bedrooms` to studio (0).
5. Drop leakage columns (§4.4).
6. Split off a calibration set **by host**.

**Models**

| | How |
|---|---|
| **B0** | For each guest capacity, `[P10, P90]` of training prices. The pilot uses exact capacity matches, falling back to the overall fit-set percentiles for unseen capacities. |
| **B1** | Two LightGBM models with `objective="quantile"` at α = 0.1 and 0.9, trained on log price. |
| **Main (CQR)** | Split the training hosts into a *proper-training* set and a *calibration* set. Train B1 on the first. On the calibration set, compute the score `s = max(q_low − y, y − q_high)`. Let `Q` be the `⌈(n+1)(1−α)⌉`-th smallest of the `n` scores, with α = 0.2. The interval is `[q_low − Q, q_high + Q]`; convert it from log back to TWD. |
| **Extension (Mondrian CQR)** | CQR with one `Q` per group instead of one overall, computed on the calibration listings of that group and applied to test listings in the same group. Two groupings: district, and quartiles of the predicted price (midpoint of the B1 log bounds, cut points from calibration listings only). Groups with fewer than 30 calibration listings use the overall `Q`. Built on B1 with reviews. |

CQR's coverage guarantee assumes calibration and test listings are exchangeable. Hosts with many listings and a
3-month shift in time both weaken that assumption, so **coverage on the Jun → Sep backtest is the real test**,
not coverage on the calibration set.

### September pilot results

The September split held out whole hosts for calibration and testing. After removing eight
fit-set price extremes (0.5% per tail), 790 listings remained for fitting, 168 for calibration
and 340 for testing. Each test listing and host was absent from both earlier partitions.

| Model | Coverage on 340 listings | Mean width (TWD) | Mean interval score (TWD) |
|---|---:|---:|---:|
| B0 capacity | 74.7% | 2,679 | 6,012 |
| B1 with reviews | 61.8% | 1,530 | 5,299 |
| CQR with reviews | 82.4% | 2,317 | 4,944 |
| B1 without reviews | 58.8% | 1,517 | 5,398 |
| CQR without reviews | 84.4% | 2,507 | 5,018 |

The interval score adds the width and ten times the distance of a missed quote from the
nearest bound. Lower is better. For CQR with reviews, coverage was 76/105 (72.4%) in the
lower observed-price band, 160/172 (93.0%) in the middle and 44/63 (69.8%) in the upper.
These bands use fit-set price quartiles (TWD 2,014.59 and 3,778.73). By district, coverage
was 65/84 in Zhongzheng, 25/29 in Datong and 190/227 in Wanhua.
See the [full metrics](reports/sep-pilot-metrics.csv) for denominators and widths across models.
These figures come from a single host split (seed 42). Over 20 splits, pilot coverage for CQR with reviews
averages 79.5% and ranges from 63.3% to 94.3% (below).

### Backtest results (20 seeds)

Each cell gives mean coverage ± standard deviation over seeds 42–61, with mean width in TWD in brackets.
The backtests test on the full later snapshot (1,033 June and 1,306 September listings). Pilot test sets
average 261 listings, because the held-out hosts change with the seed.

| Model | Mar → Jun | Jun → Sep | Sep pilot |
|---|---:|---:|---:|
| B0 capacity | 68.6% ± 2.2 (2,916) | 75.4% ± 1.7 (2,974) | 76.2% ± 3.0 (2,858) |
| B1 with reviews | 54.2% ± 1.2 (1,599) | 62.3% ± 1.2 (1,924) | 59.6% ± 6.0 (1,781) |
| **CQR with reviews** | **80.4% ± 4.0 (2,684)** | **85.5% ± 4.3 (2,946)** | **79.5% ± 7.0 (2,553)** |
| B1 without reviews | 54.5% ± 2.0 (1,569) | 63.2% ± 1.4 (1,833) | 59.2% ± 3.8 (1,727) |
| CQR without reviews | 79.6% ± 5.0 (2,587) | 85.6% ± 3.2 (2,815) | 80.0% ± 6.5 (2,580) |
| Mondrian CQR district | 80.3% ± 5.0 (2,698) | 84.4% ± 5.1 (2,956) | 80.0% ± 7.2 (2,570) |
| Mondrian CQR pred band | 80.1% ± 4.3 (2,778) | 85.9% ± 3.4 (3,071) | 79.7% ± 6.0 (2,588) |

Interval scores, minima and maxima are in `reports/metrics/<run>_summary.csv`. Main observations for CQR with reviews:

- **Calibration works on average across quarters, but one split can miss by a lot.** In the backtests the test
  set is fixed, so the 72–93% range across seeds comes only from which training hosts end up in the
  calibration set.
- **Listings already in the training data are covered more often.** 390 of the 1,033 June test listings and 730
  of the 1,306 September ones also appear in the training snapshot. For Mar → Jun, coverage is 85.0% for those
  listings and 76.5% for listings of new hosts. For Jun → Sep the figures are 86.0% and 83.5%.
- **Low-priced listings fall short in every setting:** coverage in the lower observed-price band is 63.1%
  (Mar → Jun), 71.5% (Jun → Sep) and 68.1% (pilot), while the middle band is over-covered (91.7–94.0%).
- **Reviews barely matter** once intervals are calibrated: CQR with and without reviews differ by at most
  one percentage point.

**Mondrian CQR did not meet its success criterion.** Before the run, we required lower- and upper-band coverage
to move closer to 80% in all three settings, with at most 10% more width. Width stayed within the limit
(+0.3% to +4.2%), but no version moved both bands closer, and every change was under 2.5 percentage points,
smaller than the seed-to-seed spread. Grouping by district hardly changes anything: Zhongzheng and Datong have
only 11–27 calibration listings, so they always use the overall `Q`. Grouping by predicted price cannot fix
shortfalls defined by true price. The model predicts cheap listings as mid-priced, so their intervals stay
too high whichever predicted-price group they fall into. The low-price shortfall therefore comes from the
B1 predictions, not from how they are calibrated.

**Evaluation.** Empirical coverage against the 80% target, interval width and interval score, for each backtest
and the pilot, broken down by district and by price level, with 95% confidence intervals over seeds and test
hosts. `evaluate_interval()` and `interval_by_group()` in `src/evaluation.py` compute the per-split metrics.
`src/final_results.py` computes the CIs, and [`reports/final_results.md`](reports/final_results.md) states what
they show about the 80% target.

**Rule for everything that learns from data:** the trimming thresholds, the top-60 amenity list, B0's percentiles,
imputation values and category encodings are all fitted on the **training snapshot only**, then applied unchanged
to the test snapshot.

## 6. Working rules *(proposed, edit freely)*

1. `data/raw/` is read-only. Write everything you derive to `data/interim/` or `data/processed/`.
2. Never use a `leak` or `label` column as a feature. If you add a feature, check it is not computed from price.
3. Split by `host_id`, never by listing.
4. No decisions on the test snapshot: choose models, features and hyperparameters on training and calibration data only.
5. Number notebooks and put the author's initials in the name, e.g. `01_eda_AB.ipynb`. Clear outputs before committing, to keep diffs small.
6. Fix random seeds (e.g. 42) so results can be reproduced.
7. If you use an AI tool, record it. HW3's `contributions.md` shows the format the course used.

## 7. Colab

The repo is private, so Colab needs a GitHub token. Create a fine-grained token with read access to this repo
(*GitHub → Settings → Developer settings*), save it in Colab under *Secrets* as `GH_TOKEN`, then paste this into the
first cell. Colab does not use `uv`: it already has pandas, scikit-learn and matplotlib, so only two packages are added.

```python
from google.colab import userdata
token = userdata.get("GH_TOKEN")
!git clone https://{token}@github.com/nhatanhpico/taipei-airbnb-price-range.git
%cd taipei-airbnb-price-range
!pip install -q lightgbm pyarrow
!python src/download_data.py 2026-09-28   # Sep snapshot, straight from Inside Airbnb
```

If your team has the March and June archives on Drive, copy each detailed listings file into its dated folder:

```python
from google.colab import drive
drive.mount("/content/drive")
SNAP = "2026-06-DD"    # the real snapshot date
!mkdir -p data/raw/{SNAP}
!cp "/content/drive/MyDrive/<SHARED FOLDER>/{SNAP}/"* data/raw/{SNAP}/
```

## 8. Data source and license

[Inside Airbnb](https://insideairbnb.com/get-the-data/) (Taipei), licensed **CC BY 4.0**. Credit Inside Airbnb
as the source in the report and slides. The data are scraped public listings. Price is a quoted asking price,
not a price a guest actually paid.

## 9. Team (Group 13)

姜明志 · 阮梅日英 · 五惺惺 · Olga (洛珈)
