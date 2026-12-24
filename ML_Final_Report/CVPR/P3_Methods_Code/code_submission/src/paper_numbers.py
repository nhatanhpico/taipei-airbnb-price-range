"""Check the result numbers printed in the report against the reproduced outputs.

Run it last: it reads the files that the earlier steps write and compares them with the values in the
paper, at the precision printed there. Writes reports/paper_numbers.csv and exits with an error if any
value differs.

    uv run python src/paper_numbers.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import price_intervals as pi
from research_scope import LABEL

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports/figures"
SNAPSHOTS = ("2026-03-31", "2026-06-30", "2026-09-28")
RUNS = ("mar_jun", "jun_sep", "pilot")
NAMES = {"CapRange": "B0 capacity", "QR-LightGBM": "B1 with reviews", "CalRange": "CQR with reviews",
         "CalRange-District": "Mondrian CQR district", "CalRange-Price": "Mondrian CQR pred band",
         "CalRange w/o reviews": "CQR no reviews"}
# Table 4: coverage (%), * if the 95% interval excludes 80%, width and interval score (thousand TWD)
TABLE4 = {
    "CapRange": ("68.6* 2.9 7.54", "75.4* 3.0 7.31", "76.2 2.9 6.69"),
    "QR-LightGBM": ("54.2* 1.6 6.71", "62.3* 1.9 5.94", "59.6* 1.8 6.18"),
    "CalRange": ("80.4 2.7 6.21", "85.5* 2.9 5.85", "79.5 2.6 5.85"),
    "CalRange-District": ("80.3 2.7 6.24", "84.4* 3.0 5.88", "80.0 2.6 5.85"),
    "CalRange-Price": ("80.1 2.8 6.28", "85.9* 3.1 5.93", "79.7 2.6 5.89"),
    "CalRange w/o reviews": ("79.6 2.6 6.31", "85.6* 2.8 5.85", "80.0 2.6 5.83")}
TABLE5 = {"lower": ("63.1", "71.5", "68.1"), "middle": ("92.3", "94.0", "91.7"), "upper": ("73.7", "83.5", "68.0")}
TABLE6 = {("district", "萬華區"): ("82.5", "85.1*", "80.0"), ("district", "中正區"): ("71.7", "84.5", "74.5"),
          ("district", "大同區"): ("82.9", "90.0*", "84.3"), ("returning", "new host"): ("76.5", "83.5", "79.5"),
          ("returning", "same host"): ("78.0", "85.4*", None), ("returning", "same listing"): ("85.0*", "86.0*", None)}
TABLE1 = {"raw": (4049, 6419, 6367), "entire_home": (3171, 4558, 4525), "three_districts": (1788, 2235, 2260),
          "one_to_three_nights": (1584, 1705, 1757), "checkin_0_to_30_days": (1460, 1583, 1598),
          "mon_to_fri_nights": (1039, 1033, 1322), "exclude_official_holidays": (742, 1033, 1306)}
rows = []


def check(where, what, paper, value, ok):
    rows.append(dict(where=where, item=what, paper=paper, reproduced=value, ok=bool(ok)))


def near(where, what, paper, value, digits=0):
    """The paper prints `paper`; the reproduced value must round to it at `digits` decimals."""
    check(where, what, paper, round(float(value), digits + 3), abs(float(value) - paper) <= 0.5 * 10**-digits + 1e-9)


def data_numbers():
    funnel = pd.read_csv(ROOT / "reports/three_snapshot_filter_counts.csv").pivot(
        index="stage", columns="snapshot", values="after")
    for stage, counts in TABLE1.items():
        for snap, n in zip(SNAPSHOTS, counts, strict=True):
            near("Table 1", f"{stage} {snap}", n, funnel.loc[stage, snap])
    for snap, share in zip(SNAPSHOTS, (78, 71, 71), strict=True):
        near("Sec. 3.2", f"entire homes, share {snap} (%)", share,
             100 * funnel.loc["entire_home", snap] / funnel.loc["raw", snap])
    quality = pd.read_csv(ROOT / "reports/three_snapshot_quality.csv").set_index("snapshot")
    for snap, hosts in zip(SNAPSHOTS, (247, 272, 317), strict=True):
        near("Table 1", f"hosts {snap}", hosts, quality.loc[snap, "eligible_hosts"])
        near("Sec. 3.2", f"columns {snap}", 90, quality.loc[snap, "raw_columns"])
    overlap = pd.read_csv(ROOT / "reports/three_snapshot_overlap.csv").set_index(["left", "right"])
    for pair, listings, hosts in ((SNAPSHOTS[:2], 390, 191), (SNAPSHOTS[1:], 730, 235)):
        near("Sec. 3.3", f"shared listings {pair[0]} / {pair[1]}", listings, overlap.loc[pair, "shared_listing_ids"])
        near("Sec. 3.3", f"shared hosts {pair[0]} / {pair[1]}", hosts, overlap.loc[pair, "shared_host_ids"])
    sep = pd.read_parquet(ROOT / "data/processed/eligible_2026-09-28.parquet")
    price, per_host = sep[LABEL], sep.groupby("host_id").id.transform("size")
    near("Sec. 3.3", "September median price (TWD)", 2568, price.median())
    near("Sec. 3.3", "September maximum price (TWD)", 109053, price.max())
    near("Sec. 3.3", "listings per host", 4.1, len(sep) / sep.host_id.nunique(), 1)
    near("Fig. 3", "listings of multi-listing hosts (%)", 90, 100 * (per_host > 1).mean())
    groups = pd.cut(per_host, [0, 1, 2, 5, 10, 20, np.inf]).value_counts(sort=False, normalize=True) * 100
    for (name, value), paper in zip(groups.items(), (10, 6, 22, 24, 22, 16), strict=True):
        near("Fig. 3", f"listings by host size {name} (%)", paper, value)
    studios = {}
    for snap in SNAPSHOTS:
        rooms = pd.to_numeric(pd.read_parquet(ROOT / f"data/processed/eligible_{snap}.parquet").bedrooms, errors="coerce")
        studios[snap[5:7]] = (int(rooms.isna().sum()), int((rooms == 0).sum()))
    check("Sec. 3.3", "bedroom count of studios (missing, zero)", "missing in June, zero in March and September", studios,
          studios["06"][1] == 0 and studios["06"][0] > 0 and all(studios[m][1] > 10 * studios[m][0] for m in ("03", "09")))
    near("Sec. 4.3", "September listings without a rating (%)", 7,
         100 * pd.to_numeric(sep.review_scores_rating, errors="coerce").isna().mean())
    top = sep.loc[price.idxmax()]
    check("Sec. 4.4", "most expensive listing", "8 guests, Zhongzheng",
          f"{int(top.accommodates)} guests, {top.neighbourhood_cleansed}",
          int(top.accommodates) == 8 and top.neighbourhood_cleansed == "中正區")
    fit, cal = pi.split_hosts(sep, 42)
    for with_reviews, paper in ((True, 86), (False, 73)):
        near("Table 3", f"features, reviews={with_reviews}", paper, pi.feature_frames((fit, cal), with_reviews)[0].shape[1])


def result_numbers():
    ci = pd.read_csv(FIG / "EVAL_coverage_ci_by_subgroup.csv").set_index(["run", "model", "grouping", "subgroup"])

    def cell(where, what, row, text, extra=()):
        paper = float(text.rstrip("*"))
        near(where, f"{what} coverage (%)", paper, 100 * row.coverage_mean, 1)
        excludes = not row.ci95_low <= 0.8 <= row.ci95_high
        check(where, f"{what} asterisk", "*" in text, excludes, ("*" in text) == excludes)
        for name, value, digits in extra:
            near(where, f"{what} {name}", value, getattr(row, name) / 1000, digits)

    for method, cells in TABLE4.items():
        for run, text in zip(RUNS, cells, strict=True):
            cov, width, score = text.split()
            cell("Table 4", f"{method} {run}", ci.loc[(run, NAMES[method], "overall", "all")], cov,
                 (("width_mean_twd", float(width), 1), ("score_mean_twd", float(score), 2)))
    ours = NAMES["CalRange"]
    for band, cells in TABLE5.items():
        for run, text in zip(RUNS, cells, strict=True):
            near("Table 5", f"CalRange {band} band {run} (%)", float(text),
                 100 * ci.loc[(run, ours, "price_band", band)].coverage_mean, 1)
    for (grouping, group), cells in TABLE6.items():
        for run, text in zip(RUNS, cells, strict=True):
            if text:
                cell("Table 6", f"{group} {run}", ci.loc[(run, ours, grouping, group)], text)
    cheap_top = max(ci.loc[(r, ours, "price_band", "lower")].ci95_high for r in RUNS)
    check("Sec. 4.2", "cheap listings: upper end of the 95% interval below 80%", "< 80", round(100 * cheap_top, 1), cheap_top < 0.8)
    middle = min(ci.loc[(r, ours, "price_band", "middle")].coverage_mean for r in RUNS)
    check("Sec. 4.2", "middle band above 90%", "> 90", round(100 * middle, 1), middle > 0.9)
    dear = [ci.loc[(r, ours, "price_band", "upper")].ci95_high for r in RUNS]
    check("Sec. 4.2", "expensive listings: upper end of the 95% interval", "below 80 in two of three",
          [round(100 * v, 1) for v in dear], sum(v < 0.8 for v in dear) == 2)
    for run, low, high in (("mar_jun", 72, 87), ("jun_sep", 78, 93), ("pilot", 63, 94)):
        row = ci.loc[(run, ours, "overall", "all")]
        near("Sec. 4.1", f"lowest single split {run} (%)", low, 100 * row.seed_min)
        near("Sec. 4.1", f"highest single split {run} (%)", high, 100 * row.seed_max)
    for run, known, new in (("mar_jun", 85, 150), ("jun_sep", 90, 130)):
        n_new = ci.loc[(run, ours, "returning", "new host")].listings_mean
        near("Sec. 4.2", f"test listings of known hosts {run} (%)", known,
             100 * (1 - n_new / ci.loc[(run, ours, "overall", "all")].listings_mean))
        near("Sec. 4.2", f"test listings of new hosts {run}", new, n_new)
    change = max(abs(ci.loc[(r, NAMES["CalRange-Price"], "price_band", "lower")].coverage_mean
                     - ci.loc[(r, ours, "price_band", "lower")].coverage_mean) for r in RUNS)
    near("Sec. 4.3", "CalRange-Price: largest change for cheap listings (points)", 2.3, 100 * change, 1)
    a, b = (pd.DataFrame([ci.loc[(r, NAMES[m], "overall", "all")] for r in RUNS]) for m in ("CalRange", "CalRange w/o reviews"))
    d_cov = 100 * np.abs(a.coverage_mean.to_numpy() - b.coverage_mean.to_numpy()).max()
    d_is = np.abs(a.score_mean_twd.to_numpy() - b.score_mean_twd.to_numpy()).max()
    check("Sec. 4.3", "w/o reviews: coverage change (points)", "< 1", round(d_cov, 2), d_cov < 1)
    check("Sec. 4.3", "w/o reviews: interval score change (TWD)", "< 100", round(d_is, 1), d_is < 100)


def split_numbers():
    f = pd.read_csv(FIG / "EVAL_06_failure_cases.csv")
    g = f.groupby("run", sort=False)
    mean = g.mean(numeric_only=True)
    for run, hosts in zip(RUNS, (50, 55, 51), strict=True):
        near("Sec. 4", f"calibration hosts {run}", hosts, mean.loc[run, "cal_hosts"])
    near("Sec. 4", "pilot test listings per split", 261, mean.loc["pilot", "n"])
    for column, low, high in (("qrl_cov_fit", 78, 81), ("qrl_cov_cal", 55, 62)):
        near("Sec. 4.1", f"{column}: lowest setting (%)", low, 100 * mean[column].min())
        near("Sec. 4.1", f"{column}: highest setting (%)", high, 100 * mean[column].max())
    wins_cap, wins_qrl = g.wins_cap.sum(), g.wins_qrl.sum()
    check("Sec. 4.1", "splits won against CapRange", "20 in every setting", list(wins_cap), (wins_cap == 20).all())
    check("Sec. 4.1", "splits won against QR-LightGBM", "17 to 20", list(wins_qrl), (wins_qrl.min(), wins_qrl.max()) == (17, 20))
    backtests = f[f.run != "pilot"]
    check("Sec. 4.3", "Datong calibration listings in every backtest split", "< 30", int(backtests.cal_datong.max()),
          backtests.cal_datong.max() < 30)
    check("Sec. 4.4", "missed cheap listings whose range is too high", "all", int((f.cheap_missed - f.cheap_range_too_high).sum()),
          (f.cheap_missed == f.cheap_range_too_high).all())
    js = mean.loc["jun_sep"]
    near("Sec. 4.4", "missed cheap listings per split, Jun-Sep", 99, js.cheap_missed)
    near("Sec. 4.4", "cheap listings per split, Jun-Sep", 347, js.n_cheap)
    near("Sec. 4.4", "largest price: lower bound (hundred TWD)", 23, js.max_low / 100)
    near("Sec. 4.4", "largest price: upper bound (thousand TWD)", 10, js.max_high / 1000)
    near("Sec. 4.4", "largest price: share of the interval score (%)", 13, 100 * js.max_share)
    check("Sec. 4.4", "order without it", "CalRange < QR-LightGBM < CapRange",
          [round(js[c]) for c in ("score_ours_wo_max", "score_qrl_wo_max", "score_cap_wo_max")],
          js.score_ours_wo_max < js.score_qrl_wo_max < js.score_cap_wo_max)
    saved = sum(len(pd.read_csv(ROOT / f"reports/metrics/{r}.csv")) for r in RUNS)
    near("Table 2", "saved metric rows", 3920, saved)
    lock = (ROOT / "src/price_intervals.py").read_text(encoding="utf-8")
    params = dict(re.findall(r"(n_estimators|num_leaves)=(\d+)", lock))
    check("Sec. 4", "trees and leaves", "100, 15", params, params == {"n_estimators": "100", "num_leaves": "15"})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    data_numbers()
    result_numbers()
    split_numbers()
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "reports/paper_numbers.csv", index=False, encoding="utf-8-sig")
    bad = table[~table.ok]
    if len(bad):
        print(bad.to_string(index=False))
    print(f"{table.ok.sum()} of {len(table)} numbers in the paper match the reproduced outputs")
    sys.exit(1 if len(bad) else 0)
