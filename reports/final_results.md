# Final results: does the 80% price range hold?

Group 13 · Member 4 (Evaluation) · built from the 20-seed output of `src/price_intervals.py`
(`reports/metrics/`), seeds 42–61. Regenerate everything here with `uv run python src/final_results.py`. The full written report is
[`final_report.md`](final_report.md).

## Main findings

- **The calibrated model meets the 80% target on average, but the target is not guaranteed.** CQR with reviews
  covers **80.4%** of June prices (95% CI 75.6–84.7%) when trained on March, **85.5%** of September prices
  (82.2–88.7%) when trained on June, and **79.5%** (74.7–83.5%) in the September host-held-out pilot.
  The first and third intervals contain 80%. Jun → Sep over-covers: its whole CI is above the target, so those
  ranges are wider than they need to be.
- **Calibration is what reaches the target.** Uncalibrated LightGBM quantiles (B1) cover only 54–62%, and the
  capacity baseline (B0) covers 69–76%. The CIs for both exclude 80% in both backtests. CQR widens B1's ranges by
  770–1,090 TWD (to 2,550–2,950 TWD). At the same or smaller width than B0, CQR has a lower interval score in
  every setting (5,848–6,213 vs 6,689–7,542 TWD).
- **One split can miss the target by a lot.** Across the 20 seeds, CQR coverage ranges from 72.3–87.3% (Mar → Jun),
  77.9–93.1% (Jun → Sep) and 63.3–94.3% (pilot). The September pilot's 82.4% (seed 42) was one draw from that range.
- **The 80% holds overall but not across price levels.** Cheap listings are under-covered in all three settings
  (63.1%, 71.5%, 68.1%), and no CI for that band reaches 80%. Mid-priced listings are over-covered (92–94%).
  Expensive listings fall short in Mar → Jun (73.7%) and the pilot (68.0%), but not in Jun → Sep (83.5%).
  The overall figure is an average of misses at the ends and over-coverage in the middle.
- **No district is clearly below target.** Wanhua (70% of test listings) sits at 80–85%. Datong is at 83–90%.
  Zhongzheng's estimate falls short twice: 71.7% for Mar → Jun and 74.5% for the pilot. Both CIs still include 80%,
  because Zhongzheng has only 52–242 test listings, and 11–14 calibration listings in the backtests (seed 42).
- **The extension did not help.** Mondrian CQR by predicted-price group or by district changes overall coverage
  by at most 1.1 points and the lower band by at most 2.5 points, all inside the CIs. Removing review features
  also changes little: CQR without reviews is within 1 point of CQR with reviews.
- **Feature importance: size and layout dominate.** Shuffling the size and layout group (capacity, bedrooms, beds,
  bathrooms) across September test listings raises the mean interval score by 4,509 TWD (+77%) and cuts coverage
  by 29 points. Every other group adds less than 600 TWD: reviews 569, location 293, amenities 275, host profile
  141, property type 0. Reviews take 39% of LightGBM's split gain, the most of any group, but most of that is
  replaceable: retrained without them, CQR's interval score changes by under 100 TWD.
- **Repeat listings are slightly easier.** In Mar → Jun, listings already in the training snapshot are covered
  85.0% of the time, against 76.5% for listings of new hosts. In Jun → Sep the figures are 86.0% and 83.5%.
  The temporal shift matters most for new supply.

**Answer to the research question.** Yes on average, with caveats: CQR brings an 80% range from about 60%
(uncalibrated) to the target in both quarterly backtests, but one calibration split can land up to 13 points
away in a backtest (17 in the pilot), Jun → Sep is conservative, and cheap listings stay under-covered. A host using these ranges
should read them as "about 80% for a typical listing, less for the cheapest units".

## Model comparison

Coverage = share of test quotes inside the range; mean over seeds with 95% CI. Width and interval score
(width + 10 × miss distance; lower is better) are mean TWD per listing.

![Model comparison](figures/EVAL_02_model_comparison.png)

| Model | Role | Mar → Jun | Jun → Sep | Sep pilot |
|---|---|---:|---:|---:|
| B0 capacity | Baseline | 68.6% [63.7–73.2]<br>2,916 · 7,542 | 75.4% [71.7–78.9]<br>2,974 · 7,314 | 76.2% [71.7–80.0]<br>2,858 · 6,689 |
| B1 LightGBM, with reviews | Baseline | 54.2% [49.9–58.4]<br>1,599 · 6,713 | 62.3% [58.6–66.1]<br>1,924 · 5,938 | 59.6% [54.8–64.4]<br>1,781 · 6,182 |
| **CQR, with reviews** | **Main** | **80.4% [75.6–84.7]**<br>2,684 · 6,213 | **85.5% [82.2–88.7]**<br>2,946 · 5,854 | **79.5% [74.7–83.5]**<br>2,553 · 5,848 |
| Mondrian CQR, predicted price | Extension | 80.1% [75.3–84.2]<br>2,778 · 6,277 | 85.9% [82.9–88.7]<br>3,071 · 5,929 | 79.7% [75.1–83.6]<br>2,588 · 5,893 |
| Mondrian CQR, district | Extension | 80.3% [75.2–84.9]<br>2,698 · 6,239 | 84.4% [80.8–87.7]<br>2,956 · 5,881 | 80.0% [75.2–84.4]<br>2,570 · 5,849 |
| CQR, no reviews | Ablation | 79.6% [74.9–83.9]<br>2,587 · 6,307 | 85.6% [82.4–88.4]<br>2,815 · 5,851 | 80.0% [75.4–84.1]<br>2,580 · 5,825 |

Each cell: coverage [95% CI] on the first line; mean width · mean interval score (TWD) on the second.
Test listings: 1,033 (June), 1,306 (September), about 261 per seed (pilot). Machine-readable:
[`EVAL_02_model_comparison.csv`](figures/EVAL_02_model_comparison.csv).

## Coverage by price band and district

![Coverage by price band](figures/EVAL_03_coverage_by_price_band.png)

![Coverage by district](figures/EVAL_04_coverage_by_district.png)

Every model, subgroup and CI is in [`EVAL_coverage_ci_by_subgroup.csv`](figures/EVAL_coverage_ci_by_subgroup.csv),
including the `returning` grouping (same listing / same host / new host). The single-seed pilot chart from Dec 3
is [`EVAL_01_cqr_coverage_by_price_band.png`](figures/EVAL_01_cqr_coverage_by_price_band.png).

## Feature importance

![Feature importance](figures/EVAL_05_feature_importance.png)

Jun → Sep backtest, B1 with reviews and its CQR correction, all 20 seeds. Left: each feature group is shuffled
jointly across the 1,306 September test listings (3 repeats per seed) with the calibration correction held
fixed. Right: LightGBM split gain, averaged over the P10 and P90 models. Gain favours features with many
distinct values (review scores, tenure, coordinates), which is why the two panels rank reviews differently.
Tables: [`EVAL_05_feature_importance_groups.csv`](figures/EVAL_05_feature_importance_groups.csv),
[`EVAL_05_feature_importance_gain.csv`](figures/EVAL_05_feature_importance_gain.csv).

## Method notes

- **Source.** `src/final_results.py` refits seeds 42–61 with the unchanged pipeline, to get listing-level hits.
  Before using the refits, it checks them against every row of `reports/metrics/<run>.csv` (3,920 rows; covered
  counts must be equal and widths must match to 1e-9) and stops if any row differs.
- **Confidence intervals.** The 95% interval is a percentile bootstrap with 2,000 draws. Each draw resamples the 20
  seeds, to capture the calibration split, and the test hosts, to capture the test sample. Each host's listings
  stay together, because one host's units are near-duplicates. A plain binomial interval would be too narrow.
  For subgroups, the CI describes uncertainty about the mean over seeds. The seed range (min–max in the CSV)
  shows how far a single run can land.
- **Price bands** are observed prices against the fit-set quartiles of each seed, as in `price_intervals.py`.
  They show who is missed. They cannot be used at prediction time, which is why the Mondrian extension
  groups by predicted price instead.
- **Limitations.** There are two quarterly backtests, and each quarter is one scrape with one asking-price quote
  per listing. The Datong and Zhongzheng subgroups are small, and the permutation importance is measured on
  correlated features, so the size group partly absorbs capacity-related information from the other groups.
