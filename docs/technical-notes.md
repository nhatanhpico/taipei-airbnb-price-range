# Technical notes

Details behind the [README](../README.md): the data, the modelling choices, the output files and the working
rules. These notes use the names that appear in the code. The paper uses different names:

| In the code and these notes | In the paper |
|---|---|
| B0 capacity | CapRange |
| B1 with reviews | QR-LightGBM |
| CQR with reviews | **CalRange** |
| Mondrian CQR district / pred band | CalRange-District / CalRange-Price |
| CQR no reviews | CalRange w/o reviews |

## 1. Data

### 1.1 What is in the Sep 2026 snapshot

Inside Airbnb, Taipei, scraped **2026-09-28 and 2026-09-29**. It holds **6,367 listings** (4,525 of them
entire homes) across Taipei's 12 districts.

| File | Size | What it is | Use |
|---|---|---|---|
| `listings.csv.gz` | 6,367 rows × 90 cols | Detailed listings: attributes, amenities, review scores, host profile, price quote. **The main table.** | **Yes** |
| `calendar.csv.gz` | 2,323,955 rows × 5 cols | Daily availability and min/max nights for 365 days. **No prices.** | Optional |
| `reviews_summary.csv` | 242,159 rows × 2 cols | One row per review: `listing_id`, `date`. No text, no scores. Covers 5,139 listings. | Optional (recent-review counts) |
| `listings_summary.csv` | 6,367 rows × 19 cols | Inside Airbnb's slim listings file. Same listings, subset of the columns above. | No (redundant) |
| `neighbourhoods.csv/.geojson` | 12 districts | District names (Chinese) and boundaries. | Optional (maps) |

### 1.2 How the label works

Each listing in this snapshot stores **one price quote**: a check-in date, a check-out date and the price per
night. The calendar file has no prices, so there is no price for any other date. This is why the scope reads
"quoted for 1 to 3 weekday nights within 30 days".

- **Label = `price_quote_price_per_night`** (TWD). 96.7% of in-scope listings have one. The rest have no label and are dropped.
- **Do not skip the 1 to 3 night filter.** 927 listings (all room types) carry a 30-night quote, and 920 of those are monthly-priced (discounted). None of the 1 to 3 night quotes is monthly-priced, so the filter removes exactly that problem.
- **`price` is the label in disguise.** It is the same number as `price_quote_price_per_night`, formatted as text (`$1,181.69`), in every row where both exist.
- **Prices are heavily skewed.** For the 1,306 eligible September listings (§1.3): median 2,568 TWD, mean 3,403, 90th percentile 5,797, 99th percentile 13,599, **maximum 109,053**. Hence log price and fit-only trimming.

### 1.3 Scope funnel on the Sep 2026 snapshot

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
The proposal gives 1,370 September listings. The team's earlier Sunday–Thursday rule reproduces 1,370 rows, but the exact calculation behind the proposal is only partially verified; see the [Data section](../reports/data_section.md).

### 1.4 Data dictionary (short version)

The full dictionary is [`data/data_dictionary.csv`](../data/data_dictionary.csv): 99 columns with `type`, `role`,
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

### 1.5 Known quirks (verified on the Sep 2026 snapshot)

- **Studios:** `bedrooms = 0` means studio here (163 of 2,260 in-scope listings, 7%). The proposal says some snapshots leave studios blank. Apply "blank → studio (0)" in every snapshot. Sep has 4 blank in scope.
- **Mostly one-bedroom:** 1,335 of 2,260 in-scope listings (59%).
- **Many listings per host:** the 2,260 in-scope listings belong to only **528 hosts** (about 4.3 each). A random split would put a host's near-identical listings on both sides, so always split by `host_id`.
- **No reviews:** 9.6% of in-scope listings have no review fields (they are filled for 90.4%). Add a missing indicator, and treat these as the cold-start group.
- **Host tenure:** `host_since` is empty, so build tenure from `hosts_time_as_host_years * 12 + hosts_time_as_host_months`.
- **Carried-over records:** 630 listings are tagged `source = "previous scrape"`. They pass the same scope filters and are treated like any other listing.
- **Chinese text:** district names are in Chinese (萬華區 Wanhua, 中正區 Zhongzheng, 大同區 Datong). Keep files in UTF-8.

## 2. Method and results

This follows the revised proposal. The written version, with references, is in §4 of the [extended write-up](../reports/final_report.md).

**Preprocessing, in this order**

1. Apply the scope filters (§1.3).
2. Take the log of price.
3. Trim extreme prices, with thresholds learned **from the training snapshot only**. The PDF used 0.5% per tail.
4. Set missing `bedrooms` to studio (0).
5. Drop leakage columns (§1.4).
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
See the [full metrics](../reports/sep-pilot-metrics.csv) for denominators and widths across models.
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
`src/final_results.py` computes the CIs, and [`reports/final_results.md`](../reports/final_results.md) states what
they show about the 80% target.

**Rule for everything that learns from data:** the trimming thresholds, the top-60 amenity list, B0's percentiles,
imputation values and category encodings are all fitted on the **training snapshot only**, then applied unchanged
to the test snapshot.

## 3. Output files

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

In a backtest the test quarter is fixed, so the seed only changes the fit/calibration host split (LightGBM
has no randomness at the settings used). In the pilot it also changes which hosts are held out for testing. `reports/sep-pilot-metrics.csv` is
the original seed-42 pilot output in the older format.

**Final results (Member 4).** `src/final_results.py` reads `reports/metrics/` and refits seeds 42–61, because
the confidence intervals need listing-level hits for every seed. It stops if any refit differs from a saved
metric row. It writes `reports/figures/EVAL_02`–`EVAL_05` and the tables behind them, and caches the hits in
`data/processed/final_results/`, which is not in git.

## 4. Working rules

1. `data/raw/` is read-only. Write everything you derive to `data/interim/` or `data/processed/`.
2. Never use a `leak` or `label` column as a feature. If you add a feature, check it is not computed from price.
3. Split by `host_id`, never by listing.
4. No decisions on the test snapshot: choose models, features and hyperparameters on training and calibration data only.
5. Number notebooks and put the author's initials in the name, e.g. `01_eda_AB.ipynb`. Clear outputs before committing, to keep diffs small.
6. Fix random seeds (e.g. 42) so results can be reproduced.
7. Record any AI-tool use. The record is in the *Contributions and use of AI tools* section of the [final report](../reports/final_report.md).
