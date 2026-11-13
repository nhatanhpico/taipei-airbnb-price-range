# Taipei Airbnb 80% Price-Range Prediction
## Introduction, Data, and Exploratory Data Analysis (Group 13)

> **Status:** Reviewed EDA draft based on the executed `03_eda_group13.ipynb` provided by the team. Figures and statistics are from the **September 2026 development training split**, not a temporal backtest or test-set evaluation.

## 1. Introduction

Nightly Airbnb prices can vary substantially, even among listings located in the same city. Location, apartment size, and guest capacity are some of the factors that may help explain this variation. Rather than predicting a single price, our project aims to estimate an **80% range of quoted nightly prices** for entire-home listings in **Wanhua, Zhongzheng, and Datong**, three districts in Taipei. The planned approach compares a guest-capacity percentile baseline with quantile regression and calibrated prediction intervals. Before building the models, we use exploratory data analysis (EDA) to understand the price distribution and identify useful listing characteristics.

## 2. Dataset and preprocessing

The analysis uses the **September 28, 2026 Inside Airbnb Taipei snapshot**. Following the group's cleaning notebook, we keep `Entire home/apt` listings from the three selected districts with a valid nightly price quote for a stay of **1–3 nights**, checking in within **30 days** of the snapshot. The notebook interprets weekdays as **Sunday–Thursday nights** and excludes Taiwan public holidays and the nights immediately before them. The target variable, `price_quote_price_per_night`, is a **quoted price in New Taiwan dollars (TWD)**, not an observed transaction price.

The resulting development dataset contains **1,358 listings**. A reproducible, host-grouped split separates **1,054 training listings (260 hosts)** from **304 test listings (66 hosts)**, with no hosts shared across the two groups. The cleaning pipeline computes log prices, learns extreme-price trimming thresholds from the training data only (0.5th and 99.5th percentiles), and leaves the test data untrimmed. Missing `bedrooms` values are filled with zero as an assumption for studio units, and price-leaking feature columns are excluded from model inputs. **All the EDA results below use the 1,054 training listings only** so that the held-out test split is not used to guide exploratory modeling decisions.

## 3. Exploratory data analysis

### 3.1. Nightly price distribution

The median quoted nightly price is **2,532 TWD**, while the mean is **3,179 TWD**. The 10th and 90th percentiles are **1,447 TWD** and **5,906 TWD**, respectively. Because the mean is noticeably higher than the median, the distribution is **right-skewed**: most listings are at lower prices, with a smaller number of expensive listings forming a long upper tail. The histogram is displayed only up to the training-set 99th percentile for readability (**11 training rows are not shown in that figure**), while the log-price histogram includes all training rows. The log scale reduces the visual skew, which supports considering the log transformation during modeling.

![Training price distribution](figures/EDA_01_price_distribution_p99.png)

![Log-price distribution](figures/EDA_02_log_price_distribution.png)

### 3.2. Differences between districts

The training data are unevenly distributed across the three districts. **Wanhua** contains **761 listings** with a median nightly price of **2,373 TWD**; **Zhongzheng** has **189 listings** with a median of **3,013 TWD**; and **Datong** has **104 listings** with a median of **3,091 TWD**. Datong has the highest median in this sample, while Wanhua has the lowest. These are descriptive comparisons: they do not show that district alone causes the difference, since listings may also differ in size and other features.

![District median nightly prices](figures/EDA_03_district_median_price.png)

### 3.3. Bedrooms and guest capacity

Median prices generally increase for larger properties. One-bedroom listings (**n = 617**) have a median of **2,103 TWD**, compared with **3,540 TWD** for two-bedroom listings (**n = 213**) and **5,609 TWD** for listings with at least three bedrooms (**n = 143**). The **zero-bedroom group (n = 81)** has a median of **2,350 TWD**. This group requires care because the cleaning pipeline treats missing bedroom values as zero, so its interpretation depends on that assumption.

Guest capacity shows a similar overall pattern. Listings for **two guests** have a median price of **1,610 TWD** (**n = 178**), compared with **2,200 TWD** for four guests (**n = 295**) and **4,140 TWD** for seven or more guests (**n = 254**). The one-guest group has **only two listings**, so its median should not be used to draw a general conclusion. Taken together, these charts suggest that bedrooms and accommodation capacity may provide useful predictive information, although further modeling is needed to quantify their importance.

![Nightly prices by bedroom count](figures/EDA_04_price_by_bedrooms.png)

![Nightly prices by guest capacity](figures/EDA_05_price_by_guest_capacity.png)

### 3.4. Spatial distribution

The map plots **1,054 training listings** using the latitude and longitude provided by Inside Airbnb. Many listings cluster in a relatively small part of the study area, while quoted prices vary among nearby properties. This supports examining location together with property characteristics rather than treating a district name as a complete explanation of price. The source coordinates are approximate, so the map should not be read as showing exact building addresses.

![Training listing locations and quoted nightly prices](figures/EDA_06_price_location_map.png)

## 4. Main takeaways and limitations

The EDA identifies three useful patterns: **a right-skewed price distribution**, **differences in typical prices across the three districts**, and **higher median prices for listings with greater room or guest capacity**. These findings motivate using location and property-size information in later models, but they do not establish causal relationships or demonstrate prediction accuracy.

This notebook covers only the **September 2026 development split**. It does **not** report the planned March-to-June and June-to-September temporal backtests, model interval coverage, or final test-set results. The group's revised proposal specifies those separate evaluations. Finally, room type is not compared in this EDA because every included listing is `Entire home/apt`; a room-type comparison would be uninformative.

**Source:** Inside Airbnb, Taipei listings snapshot, September 28, 2026, https://insideairbnb.com/get-the-data/; Group 13 `01_cleaning_OJ.ipynb` and `03_eda_group13.ipynb`.
