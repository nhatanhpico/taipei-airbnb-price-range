# EDA findings — September 2026 development data

**Population:** Training subset only; this is **not a temporal backtest** and does not include evaluation on the held-out test data.

## Price distribution
There were 957 training listings from 251 unique hosts in the selected three districts.
The median quoted price was 2,630 TWD per night and the mean was 3,199 TWD.
The 10th and 90th percentiles were 1,492 and 5,797 TWD. The positive-price distribution was reviewed both on its original and log scales.
Because the training set has already been trimmed by the cleaning pipeline, these statistics do not describe the untrimmed full Taipei market.

![Price distribution](figures/EDA_01_price_distribution_p99.png)

![Log-price distribution](figures/EDA_02_log_price_distribution.png)

## Price by district
- **Wanhua:** n=694, median 2,400 TWD.
- **Zhongzheng:** n=155, median 2,980 TWD.
- **Datong:** n=108, median 2,965 TWD.

Within these training listings, Zhongzheng had the highest median quoted price and Wanhua had the lowest.
This is a **descriptive association**, not evidence that district alone causes a price difference.

![District median](figures/EDA_03_district_median_price.png)

## Property size
Only **Entire home/apt** listings are in scope, so a comparison across room types is not meaningful.
The figures below compare the same scope by bedroom count and guest capacity instead.

![Bedrooms](figures/EDA_04_price_by_bedrooms.png)

![Guest capacity](figures/EDA_05_price_by_guest_capacity.png)

## Location
The spatial figure plots real latitude and longitude from the training dataset; its point colors reflect quoted nightly prices.
Spatial patterns are exploratory and listing coordinates may be approximate.

![Location](figures/EDA_06_price_location_map.png)

## Limitations
- All price values are quoted asking prices rather than completed transactions.
- The plots use the September development **training** subset, not the March-to-June / June-to-September backtests.
- Scope rules and training-only trimming follow the group's existing cleaning notebook.
- Model results for the March-to-June and June-to-September backtests are in `reports/final_results.md`.

**Source:** Inside Airbnb, Taipei snapshot dated 2026-09-28, licensed CC BY 4.0; Group 13 cleaning pipeline (`01_cleaning_OJ.ipynb`).
