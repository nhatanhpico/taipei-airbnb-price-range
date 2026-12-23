"""Group 13 final results: model comparison, subgroup coverage with 95% CIs, feature importance.

Reads the 20-seed metrics in reports/metrics/ and refits the same seeds with src/price_intervals.py
to get listing-level hits, which the confidence intervals need. Every refit is checked against the
saved per-seed metrics before it is used. Writes figures and tables to reports/figures/.

    uv run python src/final_results.py            # ~2 minutes; listing-level hits are cached
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from price_intervals import (  # noqa: E402
    REVIEW_COLS,
    amenities,
    apply_cqr,
    cqr_correction,
    feature_frames,
    fit_quantile_models,
    returning_status,
    run_once,
    split_hosts,
)
from research_scope import LABEL, load_snapshot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports/figures"
TARGET = 0.8
SEEDS = list(range(42, 62))
N_BOOT = 2000
RUNS = {  # run id: (label, train snapshot, test snapshot or None for the pilot)
    "mar_jun": ("Mar → Jun backtest", "2026-03-31", "2026-06-30"),
    "jun_sep": ("Jun → Sep backtest", "2026-06-30", "2026-09-28"),
    "pilot": ("Sep pilot (host-held-out)", "2026-09-28", None),
}
TABLE_MODELS = [  # model name in the metrics files, role in the comparison
    ("B0 capacity", "B0 baseline"),
    ("B1 with reviews", "B1 baseline"),
    ("CQR with reviews", "Main model"),
    ("Mondrian CQR pred band", "Extension"),
    ("Mondrian CQR district", "Extension"),
    ("CQR no reviews", "Ablation"),
]
# Four plotted models: fixed colour and marker per model (palette validated, light surface).
PLOT_MODELS = {
    "CQR with reviews": ("#257de0", "o", "CQR (main)"),
    "B0 capacity": ("#f47230", "s", "B0 capacity baseline"),
    "B1 with reviews": ("#00b894", "^", "B1 uncalibrated LightGBM"),
    "Mondrian CQR pred band": ("#f2a600", "D", "Mondrian CQR, predicted-price groups (extension)"),
}
DISTRICTS = {"萬華區": "Wanhua", "中正區": "Zhongzheng", "大同區": "Datong"}
BANDS = {"lower": "Lower price", "middle": "Middle price", "upper": "Upper price"}
FEATURE_GROUPS = {
    "Size & layout": ["accommodates", "bedrooms", "beds", "bathrooms", "shared_bath"],
    "Location": ["latitude", "longitude", "neighbourhood_cleansed"],
    "Property type": ["property_type"],
    "Amenities (top 60)": [f"amenity_{i}" for i in range(60)],
    "Reviews": [*REVIEW_COLS, "days_since_review", "missing_review_score"],
    "Host profile": ["host_listings_count", "calculated_host_listings_count", "superhost",
                     "host_tenure_months"],
}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"


# ---------------------------------------------------------------- listing-level hits for every seed

def listing_hits(run, raw_root, cache_dir):
    """One row per seed × model × test listing: hit, width, interval score and its subgroups."""
    cache = cache_dir / f"{run}_all_seeds.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    _, train_date, test_date = RUNS[run]
    snapshot = load_snapshot(raw_root, train_date, verbose=False)
    test_snapshot = load_snapshot(raw_root, test_date, verbose=False) if test_date else None
    rows = []
    for seed in SEEDS:
        models, test, fit, train = run_once(snapshot, test_snapshot, seed)
        y = test[LABEL].to_numpy()
        p25, p75 = fit[LABEL].quantile([0.25, 0.75])  # same bands as price_intervals.evaluate
        base = pd.DataFrame({
            "seed": seed, "host_id": test.host_id.to_numpy(),
            "district": test.neighbourhood_cleansed.to_numpy(),
            "price_band": np.select([y <= p25, y > p75], ["lower", "upper"], default="middle"),
            "returning": returning_status(test, train),
        })
        for name, (low, high) in ((n, b.T) for n, b in models.items()):
            score = (high - low) + 10 * (np.maximum(low - y, 0) + np.maximum(y - high, 0))
            rows.append(base.assign(model=name, hit=(low <= y) & (y <= high), width=high - low, score=score))
    hits = pd.concat(rows, ignore_index=True)
    check_against_metrics(run, hits)
    cache_dir.mkdir(parents=True, exist_ok=True)
    hits.to_parquet(cache, index=False)
    return hits


def check_against_metrics(run, hits):
    """The refit must reproduce the saved per-seed covered counts and widths exactly."""
    saved = pd.read_csv(ROOT / f"reports/metrics/{run}.csv")
    labelled = hits.assign(overall="all")
    for grouping in ("overall", "district", "price_band", "returning"):
        key = labelled.assign(subgroup=labelled[grouping])
        mine = key.groupby(["seed", "model", "subgroup"]).agg(
            listings=("hit", "size"), covered=("hit", "sum"), width=("width", "mean")).reset_index()
        theirs = saved[saved.grouping == grouping].merge(mine, on=["seed", "model", "subgroup"], how="outer")
        ok = (theirs.listings_x == theirs.listings_y) & (theirs.covered_x == theirs.covered_y) \
            & np.isclose(theirs.mean_width_twd, theirs.width, rtol=1e-9)
        if not ok.all():
            raise RuntimeError(f"{run}: refit does not match reports/metrics/{run}.csv for {grouping}:\n"
                               f"{theirs[~ok].head()}")
    print(f"  {run}: refit matches all {len(saved)} saved per-seed metric rows")


# ---------------------------------------------------------------- crossed (seed × host) bootstrap

def bootstrap_ci(sub, rng):
    """95% CI for mean-over-seeds coverage, resampling seeds and test hosts (clusters) jointly.

    Seeds carry calibration-split variability; hosts carry test-sample variability while
    keeping each host's near-identical listings together. Percentile interval, N_BOOT draws.
    """
    table = sub.groupby(["host_id", "seed"]).hit.agg(["sum", "size"]).unstack(fill_value=0)
    covered, listed = table["sum"].to_numpy(float), table["size"].to_numpy(float)
    n_hosts, n_seeds = covered.shape
    host_w = rng.multinomial(n_hosts, np.full(n_hosts, 1 / n_hosts), size=N_BOOT)
    seed_w = rng.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), size=N_BOOT)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_seed = (host_w @ covered) / (host_w @ listed)
    per_seed = np.where(np.isnan(per_seed), 0, per_seed)
    valid_w = seed_w * (host_w @ listed > 0)
    means = (per_seed * valid_w).sum(1) / valid_w.sum(1)
    return np.nanpercentile(means, [2.5, 97.5])


def subgroup_summary(hits, run, rng):
    rows = []
    for grouping in ("overall", "price_band", "district", "returning"):
        labels = hits.assign(overall="all")[grouping]
        for (model, subgroup), sub in hits.groupby([hits.model, labels]):
            per_seed = sub.groupby("seed").agg(cov=("hit", "mean"), n=("hit", "size"),
                                               width=("width", "mean"), score=("score", "mean"))
            lo, hi = bootstrap_ci(sub, rng)
            rows.append({
                "run": run, "model": model, "grouping": grouping, "subgroup": subgroup,
                "listings_mean": per_seed.n.mean(), "coverage_mean": per_seed["cov"].mean(),
                "ci95_low": lo, "ci95_high": hi,
                "seed_min": per_seed["cov"].min(), "seed_max": per_seed["cov"].max(),
                "width_mean_twd": per_seed.width.mean(), "score_mean_twd": per_seed.score.mean(),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- model comparison table

def comparison_table(summary):
    overall = summary[summary.grouping == "overall"]
    rows = []
    for model, role in TABLE_MODELS:
        row = {"Model": model, "Role": role}
        for run in RUNS:
            r = overall[(overall.run == run) & (overall.model == model)].iloc[0]
            row[f"{run}_coverage"] = r.coverage_mean
            row[f"{run}_ci95"] = f"{r.ci95_low:.1%}–{r.ci95_high:.1%}"
            row[f"{run}_seed_range"] = f"{r.seed_min:.1%}–{r.seed_max:.1%}"
            row[f"{run}_width_twd"] = r.width_mean_twd
            row[f"{run}_score_twd"] = r.score_mean_twd
            row[f"{run}_ci_contains_80"] = r.ci95_low <= TARGET <= r.ci95_high
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_markdown(table):
    head = "| Model | Role | " + " | ".join(RUNS[r][0] for r in RUNS) + " |"
    lines = [head, "|---|---|" + "---:|" * len(RUNS)]
    for row in table.itertuples(index=False):
        d = row._asdict()
        cells = []
        for run in RUNS:
            cov = f"{d[f'{run}_coverage']:.1%}"
            if d["Role"] == "Main model":
                cov = f"**{cov}**"
            cells.append(f"{cov} [{d[f'{run}_ci95']}]<br>width {d[f'{run}_width_twd']:,.0f} · "
                         f"score {d[f'{run}_score_twd']:,.0f}")
        lines.append(f"| {d['Model']} | {d['Role']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- figures

def style_axis(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def target_line(ax, label=True, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(TARGET, color=INK, linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
    if label:
        if horizontal:
            ax.text(1.0, TARGET, " 80% target", transform=ax.get_yaxis_transform(), va="center",
                    ha="left", fontsize=8.5, color=INK)
        else:
            ax.text(TARGET, 1.0, "80% target", transform=ax.get_xaxis_transform(), va="bottom",
                    ha="center", fontsize=8.5, color=INK)


def subgroup_figure(summary, grouping, names, title, path, footnote):
    fig, axes = plt.subplots(1, len(RUNS), figsize=(13, 4.6), sharey=True)
    offsets = np.linspace(-0.27, 0.27, len(PLOT_MODELS))
    for ax, (run, (label, *_)) in zip(axes, RUNS.items(), strict=True):
        part = summary[(summary.run == run) & (summary.grouping == grouping)]
        for offset, (model, (color, marker, _)) in zip(offsets, PLOT_MODELS.items(), strict=True):
            rows = part[part.model == model].set_index("subgroup").loc[list(names)]
            x = np.arange(len(names)) + offset
            ax.vlines(x, rows.ci95_low, rows.ci95_high, color=color, linewidth=2, zorder=2)
            ax.scatter(x, rows.coverage_mean, color=color, marker=marker, s=46, zorder=3,
                       edgecolors="white", linewidths=1.2)
            if model == "CQR with reviews":
                for xi, value in zip(x, rows.coverage_mean, strict=True):
                    ax.text(xi - 0.05, value, f"{value:.0%}", ha="right", va="center", fontsize=8,
                            color=INK, fontweight="bold")
        n = part[part.model == "CQR with reviews"].set_index("subgroup").loc[list(names)].listings_mean
        ax.set_xticks(range(len(names)),
                      [f"{names[k]}\n(n = {n[k]:,.0f})" for k in names], fontsize=9, color=INK)
        target_line(ax, label=ax is axes[-1])
        style_axis(ax)
        ax.set_title(label, fontsize=10.5, color=INK, loc="left")
        ax.set_ylim(0.2, 1.0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    axes[0].set_ylabel("Test prices inside the 80% range", color=MUTED, fontsize=9)
    handles = [plt.Line2D([], [], color=c, marker=m, linestyle="-", markersize=7, label=lab)
               for c, m, lab in PLOT_MODELS.values()]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.01, footnote, fontsize=7.8, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0.04, 0.985, 0.9))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def comparison_figure(summary, path):
    models = [m for m, _ in TABLE_MODELS]
    labels = {"B0 capacity": "B0 capacity", "B1 with reviews": "B1 LightGBM",
              "CQR with reviews": "CQR (main)", "Mondrian CQR pred band": "Mondrian, pred. price",
              "Mondrian CQR district": "Mondrian, district", "CQR no reviews": "CQR, no reviews"}
    fig, axes = plt.subplots(1, len(RUNS), figsize=(13, 3.9), sharey=True)
    for ax, (run, (label, *_)) in zip(axes, RUNS.items(), strict=True):
        part = summary[(summary.run == run) & (summary.grouping == "overall")].set_index("model").loc[models]
        y = np.arange(len(models))[::-1]
        colors = [PLOT_MODELS.get(m, ("#8a8a8a",))[0] for m in models]
        ax.hlines(y, part.ci95_low, part.ci95_high, colors=colors, linewidth=2.2)
        ax.scatter(part.coverage_mean, y, c=colors, s=48, zorder=3, edgecolors="white", linewidths=1.2)
        for yi, row in zip(y, part.itertuples(), strict=True):
            ax.text(1.03, yi, f"{row.coverage_mean:.1%} · {row.width_mean_twd:,.0f} TWD",
                    ha="left", va="center", fontsize=8, color=MUTED)
        target_line(ax, horizontal=False)
        style_axis(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_xlim(0.4, 1.32)
        ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_title(label, fontsize=10.5, color=INK, loc="left", pad=14)
    axes[0].set_yticks(np.arange(len(models))[::-1], [labels[m] for m in models], fontsize=9, color=INK)
    fig.suptitle("Only the calibrated models reach the 80% target; uncalibrated LightGBM covers 54–62%",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.01, "Dot: mean coverage over seeds 42–61. Bar: 95% CI (bootstrap over seeds and "
             "test hosts). Right: coverage · mean interval width.", fontsize=7.8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- feature importance (Jun → Sep)

def feature_importance(raw_root, rng, repeats=3):
    """Gain importance of the B1 bounds and grouped permutation importance of the CQR interval.

    Jun → Sep backtest, B1/CQR with reviews, all 20 seeds. Permutation shuffles a whole feature
    group across September test listings and keeps the calibration correction fixed.
    """
    train = load_snapshot(raw_root, "2026-06-30", verbose=False)
    test = load_snapshot(raw_root, "2026-09-28", verbose=False)
    gain_rows, perm_rows = [], []
    reference = pd.read_csv(ROOT / "reports/metrics/jun_sep.csv")
    reference = reference[(reference.model == "CQR with reviews") & (reference.grouping == "overall")]
    for seed in SEEDS:
        fit, cal = split_hosts(train, seed)  # same host split and trimming as run_once
        qlo, qhi = fit[LABEL].quantile([0.005, 0.995])
        fit = fit.loc[fit[LABEL].between(qlo, qhi)]
        xfit, xcal, xtest = feature_frames((fit, cal, test), True)
        lo_model, hi_model = fit_quantile_models(xfit, fit[LABEL], seed)

        def interval(x, lo_model=lo_model, hi_model=hi_model):
            return np.sort(np.column_stack([lo_model.predict(x), hi_model.predict(x)]), axis=1)

        delta = cqr_correction(interval(xcal), np.log(cal[LABEL].to_numpy()))
        y = test[LABEL].to_numpy()

        def metrics(x, delta=delta, y=y):
            low, high = np.exp(apply_cqr(interval(x), delta)).T
            score = (high - low) + 10 * (np.maximum(low - y, 0) + np.maximum(y - high, 0))
            return ((low <= y) & (y <= high)).mean(), score.mean()

        base_cov, base_score = metrics(xtest)
        expected = reference[reference.seed == seed].coverage.iloc[0]
        if not np.isclose(base_cov, expected):
            raise RuntimeError(f"seed {seed}: refit coverage {base_cov} differs from saved {expected}")
        vocab = amenity_vocab(fit)
        for model in (lo_model, hi_model):
            gain = model.booster_.feature_importance("gain")
            names = [vocab.get(f, f) for f in model.booster_.feature_name()]
            gain_rows.append(pd.DataFrame({"seed": seed, "feature": names, "gain_share": gain / gain.sum()}))
        for group, cols in FEATURE_GROUPS.items():
            for _ in range(repeats):
                order = rng.permutation(len(xtest))
                shuffled = xtest.copy()
                for col in cols:
                    shuffled[col] = xtest[col].iloc[order].set_axis(xtest.index)
                cov, score = metrics(shuffled)
                perm_rows.append({"seed": seed, "group": group, "score_increase_twd": score - base_score,
                                  "coverage_change": cov - base_cov})
    gains = pd.concat(gain_rows).groupby(["seed", "feature"]).gain_share.mean().groupby("feature").mean()
    perm = pd.DataFrame(perm_rows).groupby("group").agg(
        score_increase_twd=("score_increase_twd", "mean"), score_increase_sd=("score_increase_twd", "std"),
        coverage_change=("coverage_change", "mean")).sort_values("score_increase_twd", ascending=False)
    group_of = {c: g for g, cols in FEATURE_GROUPS.items() for c in cols}
    gain_by_group = pd.Series({g: 0.0 for g in FEATURE_GROUPS})
    for feature, share in gains.items():
        gain_by_group[group_of.get(feature, "Amenities (top 60)")] += share
    perm["gain_share"] = gain_by_group
    return perm, gains.sort_values(ascending=False)


def amenity_vocab(fit):
    from collections import Counter
    counts = Counter(a for value in fit["amenities"] for a in amenities(value))
    vocab = sorted(counts, key=lambda a: (-counts[a], a))[:60]
    return {f"amenity_{i}": f"amenity: {name}" for i, name in enumerate(vocab)}


def importance_figure(perm, gains, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    order = perm.index[::-1]
    y = np.arange(len(order))
    left.barh(y, perm.loc[order, "score_increase_twd"], color="#257de0", height=0.55)
    left.errorbar(perm.loc[order, "score_increase_twd"], y, xerr=perm.loc[order, "score_increase_sd"],
                  fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for yi, g in zip(y, order, strict=True):
        change = perm.loc[g, "coverage_change"]
        left.text(perm.loc[g, "score_increase_twd"] + perm.loc[g, "score_increase_sd"] + 120, yi,
                  f"+{perm.loc[g, 'score_increase_twd']:,.0f} TWD · coverage "
                  + (f"{change * 100:+.1f} pp" if abs(change) >= 0.0005 else "unchanged"),
                  va="center", fontsize=8, color=MUTED)
    left.set_yticks(y, order, fontsize=9, color=INK)
    left.set_xlabel("Increase in mean interval score when the group is shuffled (TWD; larger = more important)",
                    fontsize=8.5, color=MUTED)
    left.set_title("Grouped permutation importance, CQR interval", fontsize=10.5, color=INK, loc="left")
    left.set_xlim(0, (perm.score_increase_twd + perm.score_increase_sd).max() * 1.75)
    top = gains.head(12)[::-1]
    right.barh(np.arange(len(top)), top.to_numpy(), color="#257de0", height=0.55)
    right.set_yticks(np.arange(len(top)), [t.replace("_", " ") for t in top.index], fontsize=9, color=INK)
    right.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    right.set_xlabel("Share of total split gain (mean of P10 and P90 models)", fontsize=8.5, color=MUTED)
    right.set_title("Top 12 single features by LightGBM gain", fontsize=10.5, color=INK, loc="left")
    for ax in (left, right):
        style_axis(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    fig.suptitle("Size and layout drive the interval; reviews take the most split gain but matter less when shuffled",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.01, "Jun → Sep backtest, B1/CQR with reviews, seeds 42–61. Left: each feature group "
             "shuffled jointly across the 1,306 September test listings, 3 repeats per seed, calibration "
             "correction held fixed; bar ± 1 SD.", fontsize=7.8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main(args):
    rng = np.random.default_rng(42)
    FIG.mkdir(parents=True, exist_ok=True)
    print("Listing-level hits for seeds 42–61 (refit and checked against reports/metrics/):")
    summary = pd.concat(
        [subgroup_summary(listing_hits(run, args.raw_root, args.cache), run, rng) for run in RUNS],
        ignore_index=True)
    summary.to_csv(FIG / "EVAL_coverage_ci_by_subgroup.csv", index=False)

    table = comparison_table(summary)
    table.to_csv(FIG / "EVAL_02_model_comparison.csv", index=False)
    (FIG / "EVAL_02_model_comparison.md").write_text(
        "# Model comparison (20 seeds)\n\nCoverage of the 80% range, mean over seeds 42–61, with the "
        "95% bootstrap CI (seeds × test hosts). Mean interval width and interval score in TWD.\n\n"
        + comparison_markdown(table) + "\n", encoding="utf-8")
    comparison_figure(summary, FIG / "EVAL_02_model_comparison.png")

    foot = ("Dot: mean coverage over seeds 42–61. Bar: 95% CI from a bootstrap that resamples seeds and test "
            "hosts together. n = test listings per seed (pilot: average).")
    subgroup_figure(summary, "price_band", BANDS,
                    "Calibrated intervals over-cover mid-priced listings and miss cheap ones",
                    FIG / "EVAL_03_coverage_by_price_band.png",
                    foot + " Bands: observed price vs fit-set quartiles.")
    subgroup_figure(summary, "district", DISTRICTS,
                    "No district is clearly below 80%; Zhongzheng's estimate falls short twice, within wide CIs",
                    FIG / "EVAL_04_coverage_by_district.png", foot)

    print("\nFeature importance, Jun → Sep:")
    perm, gains = feature_importance(args.raw_root, rng)
    perm.to_csv(FIG / "EVAL_05_feature_importance_groups.csv")
    gains.rename("gain_share").to_csv(FIG / "EVAL_05_feature_importance_gain.csv")
    importance_figure(perm, gains, FIG / "EVAL_05_feature_importance.png")

    print("\n\nOverall coverage, CQR with reviews:")
    print(summary[(summary.grouping == "overall") & (summary.model == "CQR with reviews")]
          [["run", "coverage_mean", "ci95_low", "ci95_high", "seed_min", "seed_max", "width_mean_twd"]]
          .to_string(index=False))
    print("\nGrouped permutation importance:\n" + perm.round(3).to_string())
    print("\nTop gain features:\n" + gains.head(12).round(3).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/final_results",
                        help="Folder for listing-level hits of every seed (not in git)")
    main(parser.parse_args())
