"""Figure for Sec. 3 (P2): price distribution and listings per host, September 2026.

Uses all 1,306 eligible September listings (before any trimming), so the long price tail shows.
Run from the repository root:
    uv run python ML_Final_Report/CVPR/P2_Data_Problem/figures/P2_price_and_hosts.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).with_name("P2_price_and_hosts.pdf")
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"

frame = pd.read_parquet(ROOT / "data/processed/eligible_2026-09-28.parquet")
price = frame["price_quote_price_per_night"].to_numpy()
per_host = frame.groupby("host_id").size()

print(f"listings {len(frame)}, hosts {len(per_host)}, per host {len(frame) / len(per_host):.2f}")
print(f"median {np.median(price):,.0f}, max {price.max():,.0f}")
multi = per_host[per_host >= 2].sum() / len(frame)
print(f"share of listings whose host has 2+ listings: {multi:.1%}; largest host: {per_host.max()}")

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6})
fig, (left, right) = plt.subplots(1, 2, figsize=(3.3, 1.45), gridspec_kw={"width_ratios": [1.15, 1]})

# (a) price on a log axis, so the tail up to the maximum is visible
bins = np.logspace(np.log10(price.min()), np.log10(price.max()), 36)
left.hist(price, bins=bins, color=BLUE, edgecolor="white", linewidth=0.4)
left.set_xscale("log")
left.set_xticks([1_000, 3_000, 10_000, 30_000, 100_000])
left.set_xticklabels(["1k", "3k", "10k", "30k", "100k"])
left.axvline(np.median(price), color=INK, linewidth=0.8, linestyle="--")
left.text(np.median(price) * 1.12, left.get_ylim()[1] * 0.9, f"median\n{np.median(price):,.0f}",
          color=INK, fontsize=6, va="top")
left.annotate(f"max\n{price.max():,.0f}", xy=(price.max(), 0), xytext=(price.max(), left.get_ylim()[1] * 0.35),
              color=INK, fontsize=6, ha="center", arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6})
left.set_xlabel("Quoted nightly price (TWD, log scale)")
left.set_ylabel("Listings")
left.set_title("(a) Price", fontsize=7, color=INK)

# (b) listings, grouped by how many eligible listings their host has
labels = ["1", "2", "3", "4", "5", "6–10", "11–20", ">20"]
edges = [1, 2, 3, 4, 5, 6, 11, 21, np.inf]
counts = [per_host[(per_host >= lo) & (per_host < hi)].sum() for lo, hi in zip(edges[:-1], edges[1:])]
right.bar(range(len(labels)), counts, color=BLUE, width=0.8)
right.set_xticks(range(len(labels)))
right.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
right.set_xlabel("Listings of the same host")
right.set_ylabel("Listings")
right.set_title("(b) Listings per host", fontsize=7, color=INK)

for ax in (left, right):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2, width=0.6)
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig(OUT)
print(f"wrote {OUT.name}; bucket counts {dict(zip(labels, counts))}")
