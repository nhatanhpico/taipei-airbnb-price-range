# Group 13 · Four-person work plan

## Status on Tue, Dec 8, 2026

| Milestone | Status | Where |
|---|---|---|
| Dec 3 · First checkpoint | ✅ Done | Inventory and data handoff (PR #5), pilot rerun, coverage-by-band slide (PR #4) |
| Dec 7 · Data and scope ready | ✅ Done | Three snapshots, approved Monday–Friday scope, filter counts: `reports/three_snapshot_*.csv`, `reports/data_section.md` |
| Dec 10 · Results review | ✅ Done early | 20-seed backtests and pilot (PR #6), independent validation and tests (PR #7), comparison table, subgroup CIs and feature importance (PR #8): `reports/final_results.md` |
| Dec 14 · Presentation ready | 🟡 Report done; deck to do | Full written report: [`reports/final_report.md`](../reports/final_report.md). Still to do: the slide deck (figures `reports/figures/EVAL_02`–`EVAL_05` and `EDA_01`, `EDA_03`, `EDA_04` are ready to use) and the rehearsal |
| Dec 15 or 22 · Course session | ⏳ | Confirm the slot |

The missing-data fallback below was not needed: all three quarters were usable, so both backtests ran.

---

**First checkpoint — Thursday, Dec 3, 2026 (Taipei time).** Each person brings one item the group can inspect. All four can start today using the September snapshot, the [pilot metrics](../reports/sep-pilot-metrics.csv) and the [README rerun command](../README.md). The September pilot already runs. The next research question is whether its 80% nightly-price intervals hold up in a later quarter.

The assignments below are proposed. Group members can swap roles at Thursday's check. The syllabus lists Dec 15 and Dec 22, so the team will prepare for Dec 15 while confirming its assigned session.

## What each person brings on Thursday

| Proposed owner | One-day assignment | Bring to the check |
|---|---|---|
| 姜明志 · Data | Look for June first, then March, in the team’s files. For each archive found, check the scrape date and whether it contains nightly quotes in TWD, stay dates and host IDs. | A three-row inventory for March, June and September. Give the file location and usable fields, or the missing item and who can follow up. |
| 阮梅日英 · Model | Rerun the existing September pilot. Compare the capacity baseline (B0), LightGBM with reviews (B1) and calibrated LightGBM (CQR) on the same held-out listings. | The command and one three-row table with coverage and mean width. Check that CQR reproduces 280/340 covered and TWD 2,317 mean width. |
| 五惺惺 · Scope and validation | Trace the September filters and check that the fit, calibration and test sets have disjoint host IDs. Look for the original rule behind the proposal's 1,370 listings. | A row-count table showing where 1,322 falls to 1,306, the host-overlap check, and a note on the 64-listing discrepancy. An unresolved cause is a valid finding. |
| Olga (洛珈) · Evaluation and presentation | Use the saved metrics to make one slide showing CQR coverage for the lower, middle and upper price bands. Mark the 80% target and label each band with its sample size. | A slide with coverage of 76/105, 160/172 and 44/63. Explain in one sentence how the overall 82.4% can hide misses among higher-priced listings. |

**Thursday meeting (20 minutes).** Allow three minutes per person to show their item. Use the remaining eight minutes to agree on the weekday and holiday rule, record which historical comparisons are feasible, and assign follow-up for each missing file. Olga records the decisions. Confirm the presentation slot if the course has announced it.

## Milestones after Thursday

| Checkpoint | 姜明志 · Data | 阮梅日英 · Model | 五惺惺 · Validation | Olga (洛珈) · Evaluation |
|---|---|---|---|---|
| Mon, Dec 7 · Data and scope ready | Deliver usable dated files and map differing columns. | Run the first available quarterly comparison, prioritizing June → September. | Apply the agreed rule to each usable quarter and publish counts after each filter. | Prepare a comparison table with rows for the pilot and each feasible backtest. |
| Thu, Dec 10 · Results review | Write the data-source and limitations section, including missing quarters. | Deliver B0, B1 and CQR predictions and metrics for each feasible split, including the review-feature comparison. | Independently recompute coverage and width. Check fit/calibration host separation and count returning hosts and listings across quarters. | Compare coverage, width and interval score. Plot district and price-band coverage with sample sizes. |
| Mon, Dec 14 · Presentation ready | Finish the dataset slide and verify counts and attribution. | Finish the methods slide and verify the documented rerun. | Check every reported number against the saved outputs and write the evaluation limitations. | Assemble the report and deck. Lead a rehearsal in which each member presents their section. |
| Dec 15 or Dec 22 · Assigned course session | Present data and scope. | Present models and calibration. | Present split design and validation. | Present results and conclusions. |

**Missing-data decision.** If June is usable and March is missing, run June → September. With all three usable quarters, also run March → June. If June is unavailable or lacks comparable quotes, continue the December milestones with the September host-held-out pilot. Label it as a single-snapshot result and record both quarterly tests as pending. The model, validation and presentation work can proceed on that basis.

[Revised proposal](proposal_revision.md) · [September results and reproduction instructions](../README.md)
