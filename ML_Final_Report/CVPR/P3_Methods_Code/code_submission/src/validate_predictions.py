# Member 3 Validation：用 Predictions File 重算 seed 42 的 Coverage、Width、Interval Score，再和 price_intervals.py 的 Metrics File 比對
# 用法：uv run python src/validate_predictions.py --train 2026-06-30 --test 2026-09-28 --predictions data/processed/jun_sep_predictions.csv --metrics reports/metrics/jun_sep.csv
import argparse
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from evaluation import evaluate_interval, interval_by_group
from research_scope import LABEL, load_snapshot

ROOT = Path(__file__).resolve().parents[1]
SEED = 42                                                       # Predictions File 只存第一個 seed
TOL = 1e-9                                                      # 只容許浮點數的 Rounding 誤差


def split_by_host(df, seed):                                    # 自己重寫一次 80/20 Host Split，不直接用 Pipeline 的 Function
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    a, b = next(gss.split(df, groups=df["host_id"]))
    return df.iloc[a], df.iloc[b]


def rebuild(raw_root, train_snap, test_snap):                   # 重建 train、fit、cal、test 四個 Partition
    with contextlib.redirect_stdout(io.StringIO()):             # load_snapshot 會印每一步 Filter 的筆數，這裡不需要
        snap = load_snapshot(raw_root, train_snap)
        test = load_snapshot(raw_root, test_snap) if test_snap else None
    if test is None:                                            # Pilot：先從同一個 Snapshot 切出 Test Hosts
        train, test = split_by_host(snap, SEED)
    else:                                                       # Backtest：整個下一季都是 Test
        train = snap
    fit, cal = split_by_host(train, SEED)
    lo, hi = fit[LABEL].quantile([0.005, 0.995])                # Trimming 只用 fit 的 Price
    fit = fit[fit[LABEL].between(lo, hi)]
    return train, fit, cal, test


def check_hosts(train, fit, cal, test, backtest):               # CQR 需要 fit 和 cal 沒有共同 Host
    errors = []
    if set(fit.host_id) & set(cal.host_id):
        errors.append("fit 和 cal 有共同 Host")
    if not backtest:                                            # Pilot 的 Test Hosts 也不能出現在 fit、cal
        if set(fit.host_id) & set(test.host_id):
            errors.append("fit 和 test 有共同 Host")
        if set(cal.host_id) & set(test.host_id):
            errors.append("cal 和 test 有共同 Host")
    if not (set(fit.id) | set(cal.id)) <= set(train.id):
        errors.append("fit 或 cal 有不屬於 Training Snapshot 的 Listing")
    return errors


def recompute(pred, fit_price):                                 # 每個 Model × Subgroup 重算一次
    y = pred[LABEL].to_numpy(float)
    p25, p75 = fit_price.quantile([0.25, 0.75])                 # Price Band 的切點用 fit 的 Quartile
    groups = {
        "overall": np.full(len(pred), "all"),
        "district": pred["neighbourhood_cleansed"].to_numpy(),
        "price_band": np.select([y <= p25, y > p75], ["lower", "upper"], default="middle"),
        "returning": pred["returning"].to_numpy(),
    }
    models = [c[:-4] for c in pred.columns if c.endswith(" low")]
    rows = []
    for m in models:
        low = pred[m + " low"].to_numpy(float)
        high = pred[m + " high"].to_numpy(float)
        if (low > high).any():
            raise ValueError(f"{m} 有 Crossed Interval")
        with contextlib.redirect_stdout(io.StringIO()):
            total = evaluate_interval(np.log(y), np.log(low), np.log(high))   # evaluation.py 的 Input 是 Log Price
        score = (high - low) + 10 * (np.maximum(low - y, 0) + np.maximum(y - high, 0))   # 80% Interval Score，2 / 0.2 = 10
        for g, labels in groups.items():
            t = interval_by_group(np.log(y), np.log(low), np.log(high), labels)
            s = pd.Series(score).groupby(labels).mean()
            for sub, r in t.iterrows():
                rows.append({"model": m, "grouping": g, "subgroup": sub,
                             "listings": int(r["Listings"]), "covered": int(round(r["Coverage"] * r["Listings"])),
                             "coverage": r["Coverage"], "mean_width_twd": r["Width (TWD)"], "mean_score_twd": s[sub]})
        all_row = [x for x in rows if x["model"] == m and x["grouping"] == "overall"][0]
        if not np.isclose(total["Coverage"], all_row["coverage"]):            # 兩個 Function 算出的 Overall 要一致
            raise ValueError(f"{m}：evaluate_interval 和 interval_by_group 不一致")
    return pd.DataFrame(rows)


def compare(mine, theirs):                                      # 用 model、grouping、subgroup 合併，找出不一致的 Row
    keys = ["model", "grouping", "subgroup"]
    df = mine.merge(theirs, on=keys, how="outer", suffixes=("_check", "_script"), indicator=True)
    bad = df["_merge"] != "both"                                # 只出現在一邊也算不一致
    for c in ["listings", "covered"]:                           # 筆數要完全相同
        bad |= df[c + "_check"] != df[c + "_script"]
    for c in ["coverage", "mean_width_twd", "mean_score_twd"]:
        bad |= ~np.isclose(df[c + "_check"], df[c + "_script"], rtol=TOL, atol=0)
    df["match"] = ~bad
    return df.drop(columns="_merge")


def run(args):
    pred = pd.read_csv(args.predictions, dtype={"id": "string", "host_id": "string"})
    if set(pred["seed"]) != {SEED}:
        raise ValueError(f"Predictions File 應該只有 seed {SEED}")
    train, fit, cal, test = rebuild(args.raw_root, args.train, args.test)
    errors = check_hosts(train, fit, cal, test, backtest=bool(args.test))
    if len(pred) != len(test) or set(pred["id"]) != set(test["id"]):
        errors.append("Predictions File 的 Listing 和重建的 Test Set 不同")
    ret = np.select([pred["id"].isin(train["id"]), pred["host_id"].isin(train["host_id"])],
                    ["same listing", "same host"], default="new host")     # 重新判斷每個 Test Listing 是否出現在 Training Snapshot
    if (pred["returning"].to_numpy() != ret).any():
        errors.append("returning 欄位和重新計算的結果不同")

    metrics = pd.read_csv(args.metrics)
    script = metrics[metrics["seed"] == SEED].drop(columns="seed")
    df = compare(recompute(pred, fit[LABEL]), script)

    print("Run:", args.predictions.name, "vs", args.metrics.name, f"(seed {SEED})")
    print("=> fit =", len(fit), "/ cal =", len(cal), "/ test =", len(test),
          "/ Hosts:", fit.host_id.nunique(), cal.host_id.nunique(), test.host_id.nunique())
    for r in df[df.grouping == "overall"].itertuples():
        print(f"   {r.model:24s} {r.covered_check:5.0f} / {r.listings_check:4.0f}  "
              f"Coverage = {r.coverage_check:.1%}  Width = {r.mean_width_twd_check:,.0f}  Score = {r.mean_score_twd_check:,.0f}")
    print("=> Subgroup Rows =", len(df), "/ Mismatches =", int((~df["match"]).sum()))
    for e in errors:
        print("FAIL:", e)
    if (~df["match"]).any():
        print(df[~df["match"]].to_string())
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.report, index=False)
    ok = len(errors) == 0 and df["match"].all()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")                    # Windows Console 才不會因為中文出錯
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="2026-09-28")        # Training Snapshot，Pilot 時就是 Sep
    parser.add_argument("--test")                               # 不給代表 Pilot
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--report", type=Path)                  # 選填：把兩邊的數字並排存成 CSV
    sys.exit(run(parser.parse_args()))
