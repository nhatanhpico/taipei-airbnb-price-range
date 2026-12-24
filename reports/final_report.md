# Do 80% Nightly-Price Ranges Hold Up Next Quarter? Calibrated Price Intervals for Taipei Airbnb Entire Homes

**Group 13 · Introduction to Machine Learning (115-1) · Final project, Level 3**
姜明志 · 阮梅日英 · 五惺惺 · Olga (洛珈) · December 2026

> **Extended write-up.** The paper is in [`ML_Final_Report/`](../ML_Final_Report/). This longer version uses the names
> in the code: B0 is CapRange, B1 is QR-LightGBM and CQR is CalRange in the paper.

Every number in this report comes from a file in this repository. The section *Reproducing this report* gives
the commands that regenerate them.

---

## Abstract

We predict an 80% range for the quoted weekday nightly price of Airbnb entire homes in Taipei's Wanhua,
Zhongzheng and Datong districts, instead of a single price. We compare three methods. A capacity baseline (B0)
takes the 10th to 90th percentile of similar-sized listings. LightGBM quantile regression (B1) predicts the two
bounds directly. Conformalized quantile regression (CQR) calibrates B1 on hosts held out from training. We test
on two chronological backtests (March → June and June → September 2026) and a September host-held-out pilot,
each repeated over 20 random host splits. Uncalibrated LightGBM covers only 54–62% of test prices, and the
baseline covers 69–76%. CQR reaches the target on average: 80.4% (95% CI 75.6–84.7%), 85.5% (82.2–88.7%) and
79.5% (74.7–83.5%). Its ranges are 2,550–2,950 TWD wide, and it has the best interval score of the three main models in every setting.
The guarantee is only approximate: a single calibration split can land up to 13 points from 80% in a backtest,
and June → September errs on the safe side. Cheap listings are under-covered in every setting (63–72%), while
mid-priced listings are over-covered (92–94%). A group-wise (Mondrian) CQR extension did not fix this.
Size and layout are by far the most important features. Review features add little once intervals are
calibrated.

## 1. Introduction

A host pricing a Taipei apartment, or a guest judging a quote, needs to know what range is normal for
comparable units, not one number. Nightly prices are skewed and noisy, so a point prediction hides how
uncertain it is. We therefore predict a range that should contain the true quoted price 80% of the time.

An 80% range is useful only if the 80% holds on new data, and Airbnb supply and prices change between quarters.
Our research question is: **do calibrated 80% nightly-price ranges, fitted on one quarter's snapshot, still
cover about 80% of quotes in the next quarter, and for which listings do they fail?**

Our contributions are:
1. A leakage-checked pipeline that is grouped by host and uses one shared scope definition for three Inside
   Airbnb snapshots.
2. A comparison of a practitioner baseline, quantile LightGBM and CQR on two chronological backtests, each
   repeated over 20 host splits.
3. An evaluation of coverage by price level and district, with confidence intervals that account for both
   the calibration split and the clustering of listings by host.
4. An extension, Mondrian CQR, which did not meet its success criterion. We report it anyway.

## 2. Data

### 2.1 Source

We use three Inside Airbnb detailed-listings snapshots for Taipei, published under CC BY 4.0, with credit to
Inside Airbnb. Their source and checksums are documented in [`docs/dataset-sharing.md`](../docs/dataset-sharing.md).

| Snapshot | Scrape dates | Raw listings | Eligible listings | Eligible hosts |
|---|---|---:|---:|---:|
| 2026-03-31 | Mar 31–Apr 2 | 4,049 | 742 | 247 |
| 2026-06-30 | Jun 30–Jul 2 | 6,419 | 1,033 | 272 |
| 2026-09-28 | Sep 28–29 | 6,367 | 1,306 | 317 |

All three files have the same 90 columns and unique listing IDs. Each listing carries **one price quote**: a
check-in date, a checkout date and a nightly price in TWD. The embedded quote currency is TWD for every eligible
row. The calendar file has no prices, so a listing has no price for any other date.

### 2.2 Label and scope

The label is `price_quote_price_per_night`, a quoted asking price, not a paid price. The scope is implemented
once, in `src/research_scope.py`, and shared by every script and notebook. It keeps listings that are:

- entire homes (`Entire home/apt`) in Wanhua 萬華區, Zhongzheng 中正區 or Datong 大同區;
- quoted for 1–3 nights, with check-in 0–30 days after the listing's scrape;
- occupied only on Monday–Friday nights (the checkout night is not counted);
- not occupied on any official or substitute 2026 holiday on the DGPA work calendar. Ordinary holiday eves stay in.

The 1–3 night rule matters: 920 September listings carry 30-night monthly-discounted quotes, and the rule
removes them.

| Filter step | March | June | September |
|---|---:|---:|---:|
| Raw listings | 4,049 | 6,419 | 6,367 |
| Entire home/apt | 3,171 | 4,558 | 4,525 |
| In the three districts | 1,788 | 2,235 | 2,260 |
| Positive, finite quote | 1,783 | 2,167 | 2,186 |
| 1–3 nights | 1,584 | 1,705 | 1,757 |
| Check-in within 0–30 days | 1,460 | 1,583 | 1,598 |
| Monday–Friday nights only | 1,039 | 1,033 | 1,322 |
| No official holiday night | **742** | **1,033** | **1,306** |

Source: `reports/three_snapshot_filter_counts.csv`. March loses 297 listings to the April 3, April 6 and May 1
holidays. The proposal's figure of 1,370 September listings matches the team's earlier Sunday–Thursday rule
(1,370 rows before trimming). The team replaced that rule with the Monday–Friday rule above. The full history is
in [`reports/data_section.md`](data_section.md).

### 2.3 Features

Every feature is taken from an allowlist, so no ID, price or revenue column can enter the model:

- **Size and layout:** `accommodates`, `bedrooms` (blank = studio = 0), `beds`, bathroom count and a shared-bath
  flag parsed from `bathrooms_text`.
- **Location:** latitude, longitude, district.
- **Property type:** categories learned from the fit rows.
- **Amenities:** multi-hot encoding of the 60 most frequent amenities in the fit rows.
- **Reviews:** counts, reviews per month, seven sub-scores, days since the last review, and a missing-score flag.
- **Host profile:** superhost flag, tenure in months, and listing counts.

That makes 86 features with reviews and 73 without. The label columns `price`, `price_quote_total_price`,
`price_quote_raw` and `estimated_revenue_l365d` are never features. `tests/test_leakage.py` enforces this.

### 2.4 Returning listings and hosts

Listings persist across quarters. 390 of the 1,033 June listings were already in the March snapshot, and 730 of
the 1,306 September listings were in June (`reports/three_snapshot_overlap.csv`). The two backtests therefore
mix returning listings with new supply, and we report coverage separately for each.

## 3. Exploratory data analysis

The EDA uses the selected September scope and only the development training rows: 957 listings from 251 hosts,
after the host-grouped split and fit-only trimming. The held-out hosts are never plotted. Details are in
[`EDA_Group13_Reviewed_Report.md`](EDA_Group13_Reviewed_Report.md).

- **Prices are right-skewed.** The median is 2,630 TWD and the mean 3,199 TWD. P10 is 1,492 TWD, P90 is
  5,797 TWD and the maximum is 27,025 TWD. The log scale is close to symmetric, so all models work on log price.
- **Districts differ.** Median prices are 2,400 TWD in Wanhua (694 listings), 2,980 TWD in Zhongzheng (155) and
  2,965 TWD in Datong (108). Wanhua holds 73% of listings.
- **Size drives price.** By bedrooms, medians are 2,110 TWD for one bedroom (536 listings, 56%), 3,724 TWD for
  two and 5,485 TWD for three or more. Listings for 7 or more guests have a median of 3,944 TWD, against
  1,616 TWD for listings for two.
- **Many listings per host.** 957 listings belong to 251 hosts, often near-duplicate units, so every split in
  this project is by host.

![Price distribution](figures/EDA_01_price_distribution_p99.png)

![Median price by district](figures/EDA_03_district_median_price.png)

## 4. Methods

All models work on log price, and the intervals are converted back to TWD for evaluation. Everything learned
from data comes from the **fit rows only** and is applied unchanged to the calibration and test rows. That
includes the 0.5%/99.5% price trimming, the amenity list, the category levels and B0's percentiles.

**B0, capacity baseline.** The interval is `[P10, P90]` of fit prices among listings with the same `accommodates`.
Capacities not seen in the fit rows fall back to the overall P10–P90. This mirrors how a host checks
similar-sized units.

**B1, LightGBM quantile regression.** Two gradient-boosted models with the quantile (pinball) loss at α = 0.1 and
α = 0.9 (100 trees, 15 leaves, other parameters at LightGBM defaults, no tuning on test data). If the two bounds
cross, they are swapped.

**CQR, main model.** This follows Romano, Patterson and Candès (2019). The training hosts are split into a fit set
(80%) and a calibration set (20%). B1 is trained on the fit set. On the n calibration listings we compute the
conformity scores `s = max(q̂_low − y, y − q̂_high)` and take Q, the ⌈(n+1)·0.8⌉-th smallest score. The interval is
`[q̂_low − Q, q̂_high + Q]`. If calibration and test listings are exchangeable, this gives at least 80% marginal
coverage. Chronological shift and repeated hosts both weaken that assumption, which is exactly what the
backtests test.

**Extension, Mondrian CQR.** This uses one Q per group, estimated on that group's calibration listings. Groups
with fewer than 30 calibration listings use the global Q. We tried two groupings: district, and quartiles of
the predicted price (midpoint of the B1 bounds, with cut points from calibration rows only). Before running it,
we set the success criterion: lower- and upper-band coverage both move closer to 80% in all three settings,
with at most 10% more width.

**Ablation.** B1 and CQR are also fitted without the review features.

**Metrics.** We report three metrics:
- **Coverage:** the share of test quotes inside the interval.
- **Mean width** in TWD.
- **Mean interval score:** `(u − l) + (2/α)·[(l − y)⁺ + (y − u)⁺]` with α = 0.2, so the width plus 10 × the miss
  distance. Lower is better, and it rewards narrow intervals only when they still cover.

We break each metric down by district, by observed-price band (below the fit-set P25, P25–P75, above P75) and by
whether the test listing or its host appeared in the training snapshot.

## 5. Experimental setup

- **Host-grouped splits.** `GroupShuffleSplit` (test size 0.2) on `host_id` creates the fit and calibration
  sets, with no host in common. In the September pilot, the same splitter first holds out 20% of hosts as the
  test set.
- **Chronological backtests.** We train and calibrate on one quarter and test on all eligible listings of the
  next: March → June (1,033 test listings) and June → September (1,306). Nothing from the later snapshot is used
  in fitting, trimming or calibration.
- **September pilot.** This is the same pipeline inside one snapshot, with about 261 test listings per seed. It
  is a sanity check, not a temporal test.
- **20 seeds.** Every run is repeated with seeds 42–61. In a backtest the test quarter is fixed, so the seed
  changes only the fit/calibration host split (LightGBM has no randomness at these settings). In the pilot it also changes the test
  hosts.
- **Confidence intervals.** For each mean coverage, we compute a 95% percentile bootstrap with 2,000 draws. Each
  draw resamples the 20 seeds and the test hosts together, keeping all of a host's listings together. It
  therefore covers both calibration-split and test-sample uncertainty without treating near-duplicate listings
  as independent.
- **Checks.**
  - `src/validate_predictions.py` independently recomputes all 196 seed-42 subgroup rows.
  - 53 pytest checks cover host separation, the CQR order statistic, feature leakage, the published filter
    counts and the bootstrap.
  - `src/final_results.py` refuses to run unless its refits reproduce all 3,920 saved per-seed metric rows.
  - Fresh reruns on Linux, Windows 11 and macOS gave identical counts. Details are in
    [`validation/validation_log.md`](validation/validation_log.md).

## 6. Results

### 6.1 Model comparison

![Model comparison](figures/EVAL_02_model_comparison.png)

| Model | Mar → Jun | Jun → Sep | Sep pilot |
|---|---:|---:|---:|
| B0 capacity | 68.6% [63.7–73.2]<br>2,916 · 7,542 | 75.4% [71.7–78.9]<br>2,974 · 7,314 | 76.2% [71.7–80.0]<br>2,858 · 6,689 |
| B1 LightGBM | 54.2% [49.9–58.4]<br>1,599 · 6,713 | 62.3% [58.6–66.1]<br>1,924 · 5,938 | 59.6% [54.8–64.4]<br>1,781 · 6,182 |
| **CQR (main)** | **80.4% [75.6–84.7]**<br>2,684 · 6,213 | **85.5% [82.2–88.7]**<br>2,946 · 5,854 | **79.5% [74.7–83.5]**<br>2,553 · 5,848 |
| Mondrian CQR, predicted price | 80.1% [75.3–84.2]<br>2,778 · 6,277 | 85.9% [82.9–88.7]<br>3,071 · 5,929 | 79.7% [75.1–83.6]<br>2,588 · 5,893 |
| Mondrian CQR, district | 80.3% [75.2–84.9]<br>2,698 · 6,239 | 84.4% [80.8–87.7]<br>2,956 · 5,881 | 80.0% [75.2–84.4]<br>2,570 · 5,849 |
| CQR, no reviews | 79.6% [74.9–83.9]<br>2,587 · 6,307 | 85.6% [82.4–88.4]<br>2,815 · 5,851 | 80.0% [75.4–84.1]<br>2,580 · 5,825 |

Each cell gives coverage [95% CI] over seeds 42–61, then mean width · mean interval score in TWD. Sources:
[`figures/EVAL_02_model_comparison.csv`](figures/EVAL_02_model_comparison.csv) and `metrics/*_summary.csv`.

- **Calibration is what reaches the target.** B1's raw quantiles are far too narrow: they cover 54–62% where they
  should cover 80%. CQR widens them by 770–1,090 TWD and brings coverage to the target. B0 is as wide as CQR
  or wider, yet covers only 69–76%, because capacity alone puts its intervals in the wrong place.
- **CQR has the best interval score of the main models in every setting.** The gap to B1 is small in Jun → Sep
  (5,854 vs 5,938 TWD): there, B1's narrower width almost offsets its miss penalties.
- **One split is not enough.** Across seeds, CQR coverage ranges over 72.3–87.3% (Mar → Jun), 77.9–93.1%
  (Jun → Sep) and 63.3–94.3% (pilot). The original single-split pilot result, 82.4%, was one draw from that
  spread.

### 6.2 Coverage by price band and district

![Coverage by price band](figures/EVAL_03_coverage_by_price_band.png)

- **Cheap listings are under-covered.** CQR covers 63.1%, 71.5% and 68.1% of lower-band listings, and no CI for
  that band reaches 80%. Mid-priced listings are over-covered at 92.3%, 94.0% and 91.7%. Upper-band coverage is
  73.7%, 83.5% and 68.0%. Overall coverage averages over-coverage in the middle with misses at the ends.
- **The extension does not help.** Neither Mondrian version moves both outer bands toward 80%, and every change
  is under 2.5 points, inside the CIs. The reason is that the model predicts cheap listings as mid-priced, so a
  correction by *predicted* price cannot target listings that are cheap in *observed* price. The shortfall comes
  from B1's point predictions, not from the calibration.

![Coverage by district](figures/EVAL_04_coverage_by_district.png)

- **No district is clearly below target.** Wanhua, with 70% of test listings, is at 80.0–85.1% and Datong at
  82.9–90.0%. Zhongzheng's estimate is below 80% twice, at 71.7% (Mar → Jun) and 74.5% (pilot), but both CIs
  include 80%. The district Mondrian variant cannot help Zhongzheng or Datong, because they have only 11–18
  calibration listings per backtest split, below the 30 needed for their own correction.
- **Returning listings are easier.** In Mar → Jun, CQR covers 85.0% of listings already present in March, but
  76.5% of listings from new hosts. In Jun → Sep the figures are 86.0% and 83.5%. The quarter-to-quarter shift
  hurts most for new supply.

### 6.3 Feature importance

![Feature importance](figures/EVAL_05_feature_importance.png)

The left panel shows grouped permutation importance on the Jun → Sep test set, with the calibration correction
held fixed. Shuffling **size and layout** raises the mean interval score by 4,509 TWD (+77%) and cuts coverage by
29 points. All other groups matter far less: reviews +569 TWD, location +293, amenities +275, host profile +141,
property type 0.

The right panel ranks single features by LightGBM split gain. Capacity comes first (7.5% of gain), followed by
host tenure and longitude. Review features as a group take 39% of the gain. Gain favours continuous
features with many split points, and retraining without reviews changes CQR's coverage by at most 1 point and
its interval score by under 100 TWD. So the reviews' gain share is largely replaceable by other features.

## 7. What the results show about the 80% target

1. **On average, yes.** In both quarter-ahead backtests, CQR's mean coverage is at or above 80%, and the CI for
   March → June contains 80%. Calibrating on held-out hosts is what makes the difference: without it, LightGBM
   quantiles cover about 60%.
2. **Not as a guarantee for one deployment.** The calibration set is only about 150–220 listings from about 50
   hosts. A single split can land up to 8 points from 80% in March → June, 13 in June → September and 17 in the pilot.
3. **June → September errs on the safe side.** Its 85.5% coverage, with a CI of 82.2–88.7%, means the intervals
   are wider than needed. This is not only because 56% of September listings return from June: listings from new hosts are also
   covered 83.5% of the time.
4. **Not for every listing.** Cheap listings get 63–72% coverage and mid-priced ones 92–94%. Expensive listings
   fall short in two of three settings. One global correction cannot fix a bias in where the model centres its
   intervals.

**In practice:** the ranges can be read as "about 80% for a typical listing". They are too optimistic for the
cheapest units and too cautious for mid-priced ones. The next step is a better-centred B1, for example one that
targets the low tail directly. A different calibration scheme would not solve the problem.

## 8. Limitations

- **Exchangeability is only approximate.** Returning listings, repeated hosts and a quarter of market change
  all break CQR's assumption, so the coverage we observe is an empirical result, not a guarantee.
- **One quote per listing.** Each snapshot has a single 1–3 weekday-night quote per listing, from one scrape per
  quarter. We cannot assess other dates, weekends or longer stays.
- **Asking prices.** The ranges describe advertised prices, not what guests paid.
- **Small subgroups.** Datong has 105–139 test listings in the backtests and about 27 per pilot seed.
  Zhongzheng and Datong have 11–18 calibration listings per backtest split. Differences of a few points there
  are within the noise.
- **Two backtests.** With three snapshots we can run only two quarter-ahead tests. Seasonality (for example
  summer against autumn) and model error are confounded.
- **Correlated features.** Permutation importance shuffles each group on its own. Capacity, bedrooms and beds are
  strongly correlated, so the size group partly absorbs information the other groups also carry.
- **Scope history.** The proposal's 1,370 test listings came from an earlier Sunday–Thursday rule. We use the
  approved Monday–Friday rule throughout, which gives 1,306.

## 9. Conclusion

Calibrating LightGBM quantile regression with CQR on held-out hosts turns intervals that cover 54–62% into
intervals that cover 80–86% one quarter ahead, at a width of about 2,550–2,950 TWD. Across 20 splits, the 80%
target is met on average, but not reliably for one split or for low-priced listings. Size and layout carry most
of the predictive signal. A Mondrian extension by district or by predicted price did not improve coverage
within subgroups. Better point predictions for the low end are the most promising next step.

## Reproducing this report

```bash
uv sync
uv run python src/preprocess_snapshots.py       # eligible cohorts and filter counts
uv run python src/price_intervals.py --train 2026-03-31 --test 2026-06-30 --seeds 20 \
  --metrics reports/metrics/mar_jun.csv --predictions data/processed/mar_jun_predictions.csv
uv run python src/price_intervals.py --train 2026-06-30 --test 2026-09-28 --seeds 20 \
  --metrics reports/metrics/jun_sep.csv --predictions data/processed/jun_sep_predictions.csv
uv run python src/price_intervals.py --seeds 20 \
  --metrics reports/metrics/pilot.csv --predictions data/processed/pilot_predictions.csv
uv run python src/final_results.py              # tables, CIs, figures EVAL_02–05
uv run pytest && uv run ruff check .
```

The EDA figures come from `notebooks/01_cleaning_OJ.ipynb` followed by `notebooks/03_eda_group13.ipynb`.
See the [README](../README.md) for setup details.

## Contributions and use of AI tools

| Role | Work | Main files |
|---|---|---|
| Data | Three snapshots, checksums, shared scope, filter counts, Data section | `src/research_scope.py`, `src/preprocess_snapshots.py`, `docs/dataset-sharing.md`, `reports/data_section.md` (PR #5) |
| Model | B0, B1, CQR, Mondrian extension, 20-seed backtests and pilot | `src/price_intervals.py`, `reports/metrics/` (PR #6) |
| Validation | Independent recomputation, tests, clean reruns, setup and limitations draft | `src/validate_predictions.py`, `tests/`, `reports/validation/`, `reports/drafts/` (PR #7) |
| Evaluation | Coverage chart, model comparison, subgroup CIs, feature importance, final report | `notebooks/04_coverage_bands_OJ.ipynb`, `src/final_results.py`, `reports/final_results.md`, this report (PRs #4, #8) |

Cleaning, the split and the EDA notebooks (01–03) were shared team work. **AI tools:** Claude Code (Anthropic)
was used for the evaluation step. It wrote `src/final_results.py` and its tests, produced figures EVAL_02–05,
regenerated the selected-scope EDA and drafted this report and the documentation updates. It also drafted the abstract,
introduction, related work and conclusion of the paper, which the team then edited, and the repository README. Every number it
reports was checked against the saved metrics files, either by the script itself or by the team.

## References

- Inside Airbnb. *Get the Data: Taipei, Taiwan* (snapshots 2026-03-31, 2026-06-30, 2026-09-28). CC BY 4.0. https://insideairbnb.com/get-the-data/
- Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized quantile regression. *Advances in Neural Information Processing Systems 32*.
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer. (Mondrian conformal prediction.)
- Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30*.
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378. (Interval score.)
- Directorate-General of Personnel Administration (DGPA), Executive Yuan. *2026 government office calendar.* https://www.dgpa.gov.tw/information?pid=12574&uid=2
