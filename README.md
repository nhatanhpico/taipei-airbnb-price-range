# Taipei Airbnb Price-Range Prediction

**Group 13 · Introduction to Machine Learning (115-1) · Final project, Level 3 (Advanced)**

We predict an **80% nightly-price range**, not a single price, for Airbnb *entire homes* in Taipei's
Wanhua, Zhongzheng and Datong districts. A LightGBM quantile model gives the lower and upper bounds, and
conformalized quantile regression (CQR) calibrates them so that about 80% of true prices fall inside.

The syllabus lists the final project (20% of the grade) for **Dec 15 and Dec 22**.

> **Which document is the source of truth?** [`docs/proposal_revision.md`](docs/proposal_revision.md), the revised
> scope. The original PDF in `docs/` is outdated: it predicts a single price with Ridge and LightGBM for all of Taipei.
> This README follows the revision.

---

## Where we stand (2026-11-09)

| | Status |
|---|---|
| ✅ | **Sep 2026 snapshot** is downloaded, checked byte for byte against the official files (SHA-256), and filed in `data/raw/2026-09-28/`. Cleaning is done, rules stated in the cleaning notebook (what is considered a weekend, tests are not trimmed, beds filled with the training median). |
| ✅ | **Split check, baselines and shared evaluation** in `notebooks/02_split_baseline_MJ.ipynb`. The host-grouped split (seed 42) is made in the cleaning notebook, and 02 checks that no host is on both sides. Score models with `src/evaluation.py`: `evaluate()` for a price (RMSE, MAE and R² on log price, plus MAE in TWD), `evaluate_interval()` and `interval_by_group()` for a range (coverage and width, overall and by district or price level). On the Sep development split, the median baseline has MAE 1,087 TWD and R² ≈ 0; one P10 to P90 range for every listing covers 84.5% and is 4,460 TWD wide. |
| ✅ | Repo layout, [data dictionary](data/data_dictionary.csv), downloader script and a locked `uv` environment exist. The GitHub repo is **private** (`nhatanhpico/taipei-airbnb-price-range`), because `docs/` holds the proposal PDF with student IDs. The owner adds teammates under *Settings → Collaborators*. |
| 🔴 | **The Mar and Jun 2026 snapshots are missing.** Both backtests need them. Inside Airbnb's *Get the data* page currently lists **only** `2026-09-28` for Taipei, so they cannot be fetched with the downloader. The proposal quotes 1,143 Jun training listings, so someone on the team probably has that file. **Please upload Mar and Jun to the shared Drive** (see [§7](#7-colab)). |
| 🟡 | **The scope rule is not pinned down.** "1 to 3 weekday nights within 30 days, excluding holidays" can be read several ways. The readings I tried give 1,322 to 1,438 Sep listings, and none gives the proposal's 1,370 ([§4.3](#43-scope-funnel-on-the-sep-2026-snapshot)). We need one written definition. |
| 🟡 | **Older snapshots may have a different schema.** Sep 2026 has no price in the calendar and has 14 empty columns (including `host_since`). Re-check Mar and Jun with `src/make_data_dictionary.py` as soon as they arrive. |

Until Mar and Jun arrive you can build and debug the whole pipeline on Sep with a host-grouped split.
Do **not** report those numbers as backtest results.

---

## 1. The project at a glance

| | |
|---|---|
| **Scope** | Entire homes (`room_type == "Entire home/apt"`) in Wanhua 萬華區, Zhongzheng 中正區, Datong 大同區. Quoted for 1 to 3 weekday nights, check-in within 30 days of the scrape, holidays excluded. |
| **Label** | Weekday nightly price in TWD, modelled as log price. Output is an interval `[low, high]`, a predicted 80% range. |
| **Backtests** | Two time-based splits: **Mar → Jun** and **Jun → Sep**. In the second, 1,143 training and 1,370 test listings. |
| **Baseline B0** | 10th to 90th percentile of training prices among listings with the same guest capacity (`accommodates`). Mirrors how a host checks similar-sized units. |
| **Baseline B1** | LightGBM quantile regression, one model for the lower bound and one for the upper bound. |
| **Main model** | B1 calibrated with CQR, using a calibration set held out **by host**. |
| **Challenges** | Skewed prices · mostly one-bedroom units · many listings per host · studios stored as missing bedrooms in some snapshots · price columns that leak the label. |

## 2. Quick start

The environment is managed with [uv](https://docs.astral.sh/uv/) (install it with `brew install uv`, or see the uv
docs). `pyproject.toml` lists the packages and `uv.lock` pins the exact versions, so everyone gets the same
setup: Python 3.12, pandas 3.1, scikit-learn 1.9, LightGBM 4.7 and so on. It was tested on macOS (Apple silicon).
The scripts in `src/` use only the standard library, so they also run without it.

```bash
# 1. environment: installs Python 3.12 and every pinned package into .venv
uv sync

# 2. data: fetch the Sep 2026 snapshot (~17 MB) and verify it
uv run python src/download_data.py 2026-09-28
cd data/raw/2026-09-28 && shasum -a 256 -c SHA256SUMS && cd ../../..   # Linux: sha256sum -c

# 3. (re)build the data dictionary; also reports schema problems in any snapshot
uv run python src/make_data_dictionary.py 2026-09-28

# notebooks
uv run jupyter lab
```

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
│   ├── raw/                          ← read-only, NOT in git (re-downloadable)
│   │   └── 2026-09-28/               ← one folder per snapshot, named by its date
│   │       ├── listings.csv.gz  calendar.csv.gz  reviews_summary.csv
│   │       ├── listings_summary.csv  neighbourhoods.csv  neighbourhoods.geojson
│   │       └── SHA256SUMS            ← the only raw-data file tracked in git
│   ├── interim/                      ← cleaned or filtered tables (not in git)
│   └── processed/                    ← model-ready features and labels (not in git)
├── notebooks/                        ← 01_eda, 02_baselines, 03_cqr … (see §6)
├── src/
│   ├── download_data.py              ← fetch a snapshot from Inside Airbnb
│   ├── make_data_dictionary.py       ← regenerate the dictionary and run the schema check
│   └── evaluation.py                 ← shared scoring: evaluate() for a price, evaluate_interval() for a range
├── models/                           ← saved models (not in git)
└── reports/figures/                  ← figures for the report and slides
```

Raw data stays out of git because it is large and can be downloaded again. Mar and Jun go in
`data/raw/<snapshot-date>/` under the same file names, shared through Drive.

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
| … all nights are weekday nights (Sun to Thu nights) | **1,438** |
| *Proposal: Sep test set* | *1,370* |

"Weekday" is the unresolved part. Other readings I tried, all with the holiday rule off:

| Reading of "weekday" | Listings |
|---|---:|
| All nights Sun to Thu (used above) | 1,438 |
| Check-in Mon to Fri | 1,352 |
| All nights Mon to Fri | 1,322 |

Excluding the Oct 9 to 10 National Day holiday changes nothing under the Sun to Thu reading (those are Fri and
Sat nights anyway) and removes 6 to 8 listings under the other two. The 1,370 may also include a step I have
not guessed (trimming, an availability flag, …). **Decide the definition as a team, write it
down in the notebook that builds `data/interim/`, and reuse it for every snapshot.**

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
| **B0** | For each guest capacity, `[P10, P90]` of training prices. *(proposed)* Decide what to do with rare capacities: in the Sep scope, capacities 1, 9, 11, 13, 14 and 15 each have fewer than 30 priced listings, before the quote filters. Pooling neighbouring capacities is one option. |
| **B1** | Two LightGBM models with `objective="quantile"` at α = 0.1 and 0.9, trained on log price. |
| **Main (CQR)** | Split the training hosts into a *proper-training* set and a *calibration* set. Train B1 on the first. On the calibration set, compute the score `s = max(q_low − y, y − q_high)`. Let `Q` be the `⌈(n+1)(1−α)⌉`-th smallest of the `n` scores, with α = 0.2. The interval is `[q_low − Q, q_high + Q]`; convert it from log back to TWD. |

CQR's coverage guarantee assumes calibration and test listings are exchangeable. Hosts with many listings and a
3-month shift in time both weaken that assumption, so **coverage on the Jun → Sep backtest is the real test**,
not coverage on the calibration set.

**Evaluation** *(carried over from the PDF; the revision does not restate it, so please confirm)*: empirical
coverage against the 80% target and interval width, for each backtest, broken down by district and by price level.
`evaluate_interval()` and `interval_by_group()` in `src/evaluation.py` compute these.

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

Mar and Jun cannot be downloaded, so share them through a Drive folder and copy them in:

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
