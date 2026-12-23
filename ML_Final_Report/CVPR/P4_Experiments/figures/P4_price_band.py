"""Figure: coverage by observed-price band, QR-LightGBM against CalRange.

Reads the saved 20-split results, trains nothing. Run from the repository root:
    uv run python ML_Final_Report/CVPR/P4_Experiments/figures/P4_price_band.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
ci = pd.read_csv(ROOT / "reports/figures/EVAL_coverage_ci_by_subgroup.csv")
ci = ci[ci.grouping == "price_band"].set_index(["run", "model", "subgroup"])

plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "STIXGeneral"],
                     "font.size": 8, "axes.linewidth": 0.5, "pdf.fonttype": 42})
INK, GRID = "#323232", "#E4E4E4"
SERIES = [("B1 with reviews", "QR-LightGBM", "#8A8A8A", "s", -0.2), ("CQR with reviews", "CalRange", "#E27924", "o", 0.16)]
fig, axes = plt.subplots(1, 3, figsize=(3.25, 1.75), sharey=True)
for ax, (run, title) in zip(axes, [("mar_jun", "Mar→Jun"), ("jun_sep", "Jun→Sep"), ("pilot", "Sep pilot")], strict=True):
    ax.axhline(80, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
    for model, label, color, marker, dx in SERIES:
        for i, band in enumerate(["lower", "middle", "upper"]):
            r = ci.loc[(run, model, band)]
            y = 100 * r.coverage_mean
            ax.plot([i + dx] * 2, [100 * r.ci95_low, 100 * r.ci95_high], color=color, lw=1.4, zorder=2, solid_capstyle="round")
            ax.plot(i + dx, y, marker, color=color, ms=4.6, mec="white", mew=0.6, zorder=3, label=label if i == 0 else None)
            if model.startswith("CQR"):
                up = y > 90  # keep the numbers off the target line
                ax.text(i + dx + (0.14 if i == 2 else 0), 100 * (r.ci95_high if up else r.ci95_low) + (1.5 if up else -2), f"{y:.1f}",
                        ha="center", va="bottom" if up else "top", fontsize=6.8, color=INK)
    ax.set_title(title, fontsize=8, color=INK, pad=3)
    ax.set_xticks(range(3), ["Low", "Mid", "High"])
    ax.set_xlim(-0.55, 2.72)
    ax.set_ylim(20, 105)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=7.5, colors=INK)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Coverage (%)", color=INK, labelpad=2)
h, lab = axes[0].get_legend_handles_labels()
target = plt.Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 2)))
fig.legend([*h, target], [*lab, "80% target"], loc="lower center", ncol=3, frameon=False, fontsize=7.5,
           handletextpad=0.4, columnspacing=1.4, handlelength=1.6, bbox_to_anchor=(0.54, -0.02))
fig.subplots_adjust(left=0.125, right=0.995, top=0.90, bottom=0.235, wspace=0.08)
fig.savefig(Path(__file__).with_suffix(".pdf"))
