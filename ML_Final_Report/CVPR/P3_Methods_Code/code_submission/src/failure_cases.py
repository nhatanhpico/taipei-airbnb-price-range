"""Error-analysis numbers of Sections 4.1 and 4.4 (20 host splits, seeds 42 to 61).

Uses the pipeline of src/price_intervals.py, so splits and models are the same as in reports/metrics/.
Writes one row per run and host split to reports/figures/EVAL_06_failure_cases.csv.

    uv run python src/failure_cases.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import price_intervals as pi
from research_scope import LABEL, load_snapshot

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"mar_jun": ("2026-03-31", "2026-06-30"), "jun_sep": ("2026-06-30", "2026-09-28"),
        "pilot": ("2026-09-28", None)}


def score(y, low, high):
    """Interval score for a central 80% range."""
    return (high - low) + 10 * (np.maximum(low - y, 0) + np.maximum(y - high, 0))


def main():
    rows = []
    for run, (train_date, test_date) in RUNS.items():
        snapshot = load_snapshot(ROOT / "data/raw", train_date, verbose=False)
        later = load_snapshot(ROOT / "data/raw", test_date, verbose=False) if test_date else None
        for seed in range(42, 62):
            models, test, fit, train = pi.run_once(snapshot, later, seed)
            y = test[LABEL].to_numpy()
            low, high = models["CQR with reviews"].T
            q25, q75 = fit[LABEL].quantile([0.25, 0.75])
            cheap, dear = y <= q25, y > q75
            below, above = y < low, y > high
            # Coverage of the uncalibrated ranges on the fitting listings and on the calibration hosts.
            _, cal = pi.split_hosts(train, seed)
            cal_b, fit_b = pi.quantile_bounds((fit, cal, fit), True, seed)
            ly_fit, ly_cal = np.log(fit[LABEL].to_numpy()), np.log(cal[LABEL].to_numpy())
            ours, cap = score(y, low, high), score(y, *models["B0 capacity"].T)
            qrl = score(y, *models["B1 with reviews"].T)
            top = int(np.argmax(y))
            keep = np.arange(len(y)) != top
            rows.append(dict(
                run=run, seed=seed, n=len(y), n_cheap=cheap.sum(), n_cal=len(cal),
                cal_hosts=cal.host_id.nunique(), cal_datong=(cal.neighbourhood_cleansed == "大同區").sum(),
                cheap_missed=(cheap & (below | above)).sum(), cheap_range_too_high=(cheap & below).sum(),
                dear_missed=(dear & (below | above)).sum(), dear_range_too_low=(dear & above).sum(),
                qrl_cov_fit=((fit_b[:, 0] <= ly_fit) & (ly_fit <= fit_b[:, 1])).mean(),
                qrl_cov_cal=((cal_b[:, 0] <= ly_cal) & (ly_cal <= cal_b[:, 1])).mean(),
                correction=pi.cqr_correction(cal_b, ly_cal),
                max_price=y[top], max_low=low[top], max_high=high[top], max_share=ours[top] / ours.sum(),
                score_ours=ours.mean(), score_cap=cap.mean(), score_qrl=qrl.mean(),
                score_ours_wo_max=ours[keep].mean(), score_cap_wo_max=cap[keep].mean(),
                score_qrl_wo_max=qrl[keep].mean(),
                wins_cap=ours.mean() < cap.mean(), wins_qrl=ours.mean() < qrl.mean()))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "reports/figures/EVAL_06_failure_cases.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.drop(columns="seed").groupby("run", sort=False).mean().T.round(4).to_string())


if __name__ == "__main__":
    main()
