# Taipei Airbnb 80% Price-Range Prediction
## Introduction, Data, and Exploratory Data Analysis (Group 13)

> **Status:** Reviewed EDA, regenerated on Dec 8, 2026 for the **team-approved scope** (Monday–Friday nights,
> official DGPA holidays excluded) by executing `01_cleaning_OJ.ipynb` and then `03_eda_group13.ipynb`.
> Figures and statistics come from the **September 2026 development training split**. They are not a
> temporal backtest or test-set result. The model results are in [`final_report.md`](final_report.md).
> An earlier version of this report used the former Sunday–Thursday rule (1,358 listings); the numbers below
> replace it.

## 1. Introduction

Nightly Airbnb prices can vary substantially, even among listings in the same city. Location, apartment size and
guest capacity are some of the factors that may explain this variation. Rather than predicting a single price,
our project estimates an **80% range of quoted nightly prices** for entire-home listings in **Wanhua, Zhongzheng
and Datong**, three districts of Taipei. We compare a guest-capacity percentile baseline with quantile regression
and calibrated prediction intervals. Before building the models, we use exploratory data analysis (EDA) to
understand the price distribution and identify useful listing characteristics.

## 2. Dataset and preprocessing

The analysis uses the **September 28, 2026 Inside Airbnb Taipei snapshot**. Using the shared scope in
`src/research_scope.py`, we keep listings that are:

- `Entire home/apt` listings in the three districts;
- quoted for a stay of **1–3 nights**, with check-in within **30 days** of the scrape;
- occupied only on **Monday–Friday nights**, with no night on an official or substitute 2026 holiday. Ordinary
  holiday eves stay in, and the checkout night is not counted.

The target, `price_quote_price_per_night`, is a **quoted price in New Taiwan dollars (TWD)**, not an observed
transaction price.

The scope keeps **1,306 listings**. A reproducible, host-grouped split (seed 42) separates **966 training
listings (253 hosts)** from **340 test listings (64 hosts)**, and no host appears in both groups. The cleaning pipeline
takes log prices and learns extreme-price trimming thresholds from the training data only (0.5th and 99.5th
percentiles). Trimming removes 9 training rows, leaving **957 training listings from 251 hosts**, and leaves the
test data untrimmed. Missing `bedrooms` values are set to zero, on the assumption that they are studios.
Price-leaking columns are excluded from model inputs. **All EDA results below use the 957 training listings
only**, so the held-out test split does not guide modelling decisions.

## 3. Exploratory data analysis

### 3.1. Nightly price distribution

The median quoted nightly price is **2,630 TWD** and the mean is **3,199 TWD**. The 10th and 90th percentiles
are **1,492 TWD** and **5,797 TWD**, and the maximum after trimming is **27,025 TWD**. The mean is well above
the median, so the distribution is **right-skewed**: most listings are at lower prices, and a few expensive
listings form a long upper tail. For readability, the histogram stops at the training-set 99th percentile, which
leaves **10 training rows** out of that figure. The log-price histogram includes all training rows. On the log
scale the distribution is close to symmetric, which supports modelling log price.

![Training price distribution](figures/EDA_01_price_distribution_p99.png)

![Log-price distribution](figures/EDA_02_log_price_distribution.png)

### 3.2. Differences between districts

The training data are unevenly spread across the three districts:

| District | Listings | Median price (TWD) |
|---|---:|---:|
| Wanhua | 694 | 2,400 |
| Zhongzheng | 155 | 2,980 |
| Datong | 108 | 2,965 |

Wanhua holds 73% of the listings and has the lowest median. Zhongzheng and Datong have almost the same median.
These are descriptive comparisons: they do not show that district alone causes the difference, because listings
also differ in size and other features. The summary table is
[`eda_district_summary.csv`](eda_district_summary.csv).

![District median nightly prices](figures/EDA_03_district_median_price.png)

### 3.3. Bedrooms and guest capacity

Median prices generally rise with property size:

| Bedrooms | Listings | Median price (TWD) |
|---|---:|---:|
| 0 (studio) | 89 | 2,394 |
| 1 | 536 | 2,110 |
| 2 | 194 | 3,724 |
| 3 or more | 138 | 5,485 |

One-bedroom units are the majority (56%). The studio group needs care, because the pipeline treats missing
bedroom values as zero, so its interpretation depends on that assumption.

Guest capacity shows the same pattern. Listings for **two guests** have a median of **1,616 TWD** (**n = 165**),
listings for four guests **2,251 TWD** (**n = 257**) and listings for seven or more guests **3,944 TWD**
(**n = 258**). The one-guest group has **only three listings**, so its median should not be generalised. Both
charts suggest that bedrooms and guest capacity carry useful predictive information. The feature-importance check
in the final report confirms this: size and layout are the most important feature group.

![Nightly prices by bedroom count](figures/EDA_04_price_by_bedrooms.png)

![Nightly prices by guest capacity](figures/EDA_05_price_by_guest_capacity.png)

### 3.4. Spatial distribution

The map plots the **957 training listings** at the latitude and longitude given by Inside Airbnb. Many listings
cluster in a small part of the study area, and quoted prices vary among nearby properties. Location should
therefore be examined together with property characteristics, rather than treating the district name as a
complete explanation of price. The source coordinates are approximate, so the map does not show exact building
addresses.

![Training listing locations and quoted nightly prices](figures/EDA_06_price_location_map.png)

## 4. Main takeaways and limitations

The EDA identifies three useful patterns:
- **a right-skewed price distribution**, which motivates modelling log price;
- **differences in typical prices across the three districts**;
- **higher median prices for listings with more bedrooms or guest capacity**.

These findings motivate using location and property-size information in the models. They do not establish
causal relationships or show prediction accuracy.

This EDA covers only the **September 2026 development split**. The March → June and June → September
backtests, interval coverage and test-set results are in [`final_report.md`](final_report.md) and
[`final_results.md`](final_results.md). Room type is not compared, because every included listing is
`Entire home/apt`. The automatically generated summary from the notebook is
[`EDA_results_2026-09-28.md`](EDA_results_2026-09-28.md).

**Source:** Inside Airbnb, Taipei listings snapshot, September 28, 2026, https://insideairbnb.com/get-the-data/
(CC BY 4.0); Group 13 `01_cleaning_OJ.ipynb` and `03_eda_group13.ipynb`.
