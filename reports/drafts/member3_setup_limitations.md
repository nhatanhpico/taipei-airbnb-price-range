# Member 3：Experimental Setup、Limitations 草稿（Iteration 2）

數字來源是 `reports/metrics/*_summary.csv` 和 seed 42 的 `price_intervals.py` Output（Dec 4，PR #6 版本），Dec 7 Results Freeze 之後如果有重跑，所有數字要再對一次。英文是放進報告的版本，中文只是讓我確認意思。

> **Dec 8 update / 更新：** This draft is merged into [`final_report.md`](../final_report.md) §5 (Experimental setup) and §8 (Limitations). After the Dec 7 freeze, all numbers below were rechecked against `reports/metrics/` and are unchanged. Since then, pytest has grown to 53 checks (4 for the bootstrap CIs) and the clean rerun also passes on macOS; see [`validation_log.md`](../validation/validation_log.md) §6.
> 本草稿已併入 `final_report.md` 第 5、8 節。Dec 7 之後重新核對，下面所有數字都沒有變動；pytest 現在是 53 個（新增 4 個 Bootstrap CI 測試），macOS 重跑也一致。

---

## 3. Experimental Setup

| English (report) | 中文對照 |
|---|---|
| **Host-based splits.** Many hosts list several almost identical units, so we split by `host_id` everywhere. Inside the training snapshot, `GroupShuffleSplit` (test size 0.2) gives a fit set and a calibration set with no host in common. In the September pilot, the same split first holds out 20% of the hosts as the test set. | **用 Host 切分。** 很多 Host 有好幾間幾乎一樣的房源，所以所有切分都用 `host_id`，在 Training Snapshot 裡面，用 `GroupShuffleSplit`（test size 0.2）切出 fit set 和 calibration set，兩邊沒有共同的 Host。九月 Pilot 則是先用同樣的方法，保留 20% 的 Host 當作 Test Set。 |
| **Chronological backtests.** We train on one quarter and test on the next: March → June (1,033 test listings) and June → September (1,306). Fitting, trimming and calibration use only the earlier snapshot. The September pilot (about 261 test listings per seed) tests the pipeline inside one snapshot. | **時間順序的 Backtest。** 用一季訓練、下一季測試，包括：三月 → 六月（1,033 筆 Test）和六月 → 九月（1,306 筆）。Fitting、Trimming 和 Calibration 都只用較早的 Snapshot。九月 Pilot（每個 seed 大約 261 筆 Test）則是在同一個 Snapshot 裡面測試整個 Pipeline。 |
| **Learned on the fit set only.** Price trimming (0.5% per tail), the 60-amenity list, category levels and the B0 capacity percentiles come from the fit rows only, and are applied unchanged to calibration and test rows. | **只從 fit set 學。** Price Trimming（兩側各 0.5%）、60 個 Amenity、Category Level 和 B0 的容量分位數，都只從 fit 學，再直接套用到 Calibration 和 Test。 |
| **20 seeds.** Every run is repeated with seeds 42–61. In a backtest the test quarter does not change, so the seed only changes the fit/calibration host split and LightGBM's randomness. In the pilot it also changes the test hosts. We report the mean, standard deviation, minimum and maximum of coverage. | **20 個 seed。** 每個 Run 都用 seed 42–61 重複，Backtest 的 Test 季不會變，所以 seed 只會改變 fit/calibration 的 Host Split 和 LightGBM 的隨機性，然而在 Pilot 中，seed 也會改變 Test Hosts。我們報告 Coverage 的平均、標準差、最小值和最大值。 |
| **Reproduction and checks.** Each run is one command (README, step 2 of the reproduction commands). `src/validate_predictions.py` recomputes the seed-42 coverage, width and interval score from the listing-level predictions with `src/evaluation.py`, and all 196 subgroup rows of the three runs match the pipeline's metrics. The 49 pytest checks cover host separation, the CQR quantile, that no price or ID column is used as a feature, and the published filter counts. Fresh clones on Windows 11 and Linux gave the same listing and covered counts. | **重現與檢查。** 每個 Run 都只要一行指令（README 重現步驟第 2 步）。`src/validate_predictions.py` 用 `src/evaluation.py`，從 Listing 層級的 Predictions 重算 seed 42 的 Coverage、Width 和 Interval Score，三個 Run 共 196 列 Subgroup 都和 Pipeline 的 Metrics 一致。此外，49 個 pytest 檢查包括：Host 不重疊、CQR 的 Quantile、沒有 Price 或 ID 欄位被當成 Feature，以及公布的 Filter 筆數。Windows 11 和 Linux 的全新 Clone 跑出相同的 Listing 和 Covered 筆數。 |

---

## 6. Limitations

| English (report) | 中文對照 |
|---|---|
| **Exchangeability only holds roughly.** CQR's 80% guarantee needs calibration and test listings to be exchangeable. Two things break this here. First, many test listings are not new: 730 of the 1,306 September test listings and 390 of the 1,033 June ones are already in the training snapshot, and they are covered more often (86.0% and 85.0%) than listings of new hosts (83.5% and 76.5%). Second, prices and listings change between quarters. So the backtest coverage (80.4% and 85.5% on average) is an observed result, not the guarantee. | **Exchangeability 只是大致成立。** CQR 的 80% 保證需要 Calibration 和 Test 可以互換，但這裡有兩個問題。第一，很多 Test 房源不是新的，九月 1,306 筆中有 730 筆、六月 1,033 筆中有 390 筆已經在 Training Snapshot 裡，它們的 Coverage（86.0%、85.0%）比新 Host 的房源（83.5%、76.5%）高。第二，價格和房源在每一季之間都會變動。因此 Backtest 的 Coverage（平均 80.4% 和 85.5%）是觀察到的結果，不是理論上的保證。 |
| **One split can be far off.** For CQR with reviews, coverage goes from 72.3% to 87.3% across seeds on March → June, and from 63.3% to 94.3% in the pilot. One run alone should not be read as the expected coverage. | **單一次切分可能差很多。** CQR with reviews 在三月 → 六月各 seed 的 Coverage 從 72.3% 到 87.3%，Pilot 則是從 63.3% 到 94.3%，所以不能只看一次 Run 就當作預期的 Coverage。 |
| **One quote per listing.** Each snapshot has one price quote per listing (1–3 weekday nights, check-in within 30 days of the scrape). We cannot test other dates, longer stays or weekends, and each quarter is a single scrape. | **每個房源只有一個報價。** 每個 Snapshot 中，每個房源只有一筆報價（1–3 個平日晚上、Check-in 在爬取後 30 天內），所以無法測試其他日期、較長的住宿或週末，而且每一季都只有一次爬取。 |
| **Asking prices, not paid prices.** Inside Airbnb records the price shown on the listing page, not what a guest paid, so our ranges are for asking prices. | **是報價，不是成交價。** Inside Airbnb 記錄的是房源頁面上的價格，不是房客實際付的價格，所以我們的區間是針對報價。 |
| **Small subgroups.** Datong has 105 (June) and 139 (September) test listings, and about 27 per seed in the pilot. Zhongzheng and Datong have only 11–18 calibration listings, fewer than the 30 needed for their own Mondrian correction, so district Mondrian CQR uses the overall correction there. Differences of a few points in these groups are within the seed-to-seed spread. | **Subgroup 樣本小。** 大同區在六月和九月只有 105 和 139 筆 Test，Pilot 每個 seed 大約 27 筆。中正區和大同區的 Calibration 只有 11–18 筆，少於 Mondrian 需要的 30 筆，所以 District Mondrian CQR 在這兩區會用 Overall Correction。這些 Group 中差幾個百分點，都在 seed 之間的變動範圍內。 |
| **Cheap listings are under-covered.** The lower observed-price band is below 80% in every setting (63.1%, 71.5% and 68.1%), while the middle band is over-covered. One overall correction cannot fix this, and the price-band Mondrian extension did not fix it either. | **低價房源 Coverage 不夠。** 觀察價格較低的一組在每個設定都低於 80%（63.1%、71.5%、68.1%），中間那組則是 Coverage 過高。單一的 Overall Correction 沒辦法修正這點，用預測價格分組的 Mondrian 延伸也沒有修正。 |

---

## 數字出處（Fact-check 用）

| 數字 | 來源 |
|---|---|
| 1,033 / 1,306 筆 Test；平均 80.4% / 85.5% / 79.5%；範圍 72.3–87.3%、63.3–94.3% | `reports/metrics/{mar_jun,jun_sep,pilot}_summary.csv`，model = `CQR with reviews`，grouping = `overall` |
| 730 / 390 筆舊房源；86.0%、85.0%、83.5%、76.5% | 同上，grouping = `returning` |
| Lower band 63.1%、71.5%、68.1% | 同上，grouping = `price_band`，subgroup = `lower` |
| 大同區 105 / 139 / 約 27 筆 | 同上，grouping = `district` |
| 中正區、大同區 Calibration 11–18 筆 | seed 42 Verbose Output：三月 → 六月 14 / 11，六月 → 九月 11 / 18 |
| 196 列、49 個 Test | `src/validate_predictions.py`、`pytest`（Linux、Windows） |
