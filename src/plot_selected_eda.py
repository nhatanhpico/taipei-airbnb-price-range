"""Rebuild selected-scope September descriptive figures from development hosts only."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "data/processed/eligible_2026-09-28.parquet"
df = pd.read_parquet(source)
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
fit_idx, _ = next(splitter.split(df, groups=df.host_id))
fit = df.iloc[fit_idx]
label = "price_quote_price_per_night"
lo, hi = fit[label].quantile([0.005, 0.995])
fit = fit[fit[label].between(lo, hi)]
out = ROOT / "reports/figures/selected_scope_price_and_district.png"
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
axes[0].hist(fit[label], bins=40, color="#3b7198")
axes[0].set(xlabel="Quoted nightly price (TWD)", ylabel="Fit listings", title="Selected September scope: price")
order = ["萬華區", "中正區", "大同區"]
medians = fit.groupby("neighbourhood_cleansed")[label].median().reindex(order)
axes[1].bar(["Wanhua", "Zhongzheng", "Datong"], medians, color="#6b9b83")
axes[1].set(ylabel="Median quoted nightly price (TWD)", title="Development fit hosts by district")
fig.suptitle(f"September 2026; n={len(fit)} after development-host fit trim")
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=160)
print(out, "fit_rows", len(fit), "bounds", lo, hi)
