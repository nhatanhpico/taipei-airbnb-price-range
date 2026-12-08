"""Run Group 13's September pilot or a chronological Taipei price-range backtest."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupShuffleSplit

from research_scope import LABEL, load_snapshot

ROOT = Path(__file__).resolve().parents[1]
REVIEW_COLS = [
    "number_of_reviews", "number_of_reviews_ltm", "number_of_reviews_l30d",
    "reviews_per_month", "review_scores_rating", "review_scores_accuracy",
    "review_scores_cleanliness", "review_scores_checkin", "review_scores_communication",
    "review_scores_location", "review_scores_value",
]
SIZE_HOST_LOCATION = [
    "accommodates", "bedrooms", "beds", "latitude", "longitude", "host_listings_count",
    "calculated_host_listings_count",
]
CATEGORIES = ["neighbourhood_cleansed", "property_type"]
METRIC_COLUMNS = [
    "model", "grouping", "subgroup", "listings", "covered", "coverage", "mean_width_twd", "mean_score_twd",
]


def split_hosts(frame, seed):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    left, right = next(splitter.split(frame, groups=frame.host_id))
    return frame.iloc[left], frame.iloc[right]


def amenities(value):
    if pd.isna(value):
        return set()
    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise ValueError("Expected a JSON list in the amenities column.")
    return set(parsed)


def feature_frames(parts, with_reviews):
    # Only columns on this allowlist enter B1. IDs, quote fields and revenue stay out.
    fit = parts[0]
    needed = set(SIZE_HOST_LOCATION + CATEGORIES) | {
        "amenities", "bathrooms_text", "host_is_superhost",
        "hosts_time_as_host_years", "hosts_time_as_host_months",
    }
    if with_reviews:
        needed.update([*REVIEW_COLS, "last_review"])
    for frame in parts:
        if missing := needed.difference(frame.columns):
            raise ValueError(f"Snapshot feature schema differs; map these columns before modelling: {sorted(missing)}")
    counts = Counter(a for value in fit["amenities"] for a in amenities(value))
    vocab = sorted(counts, key=lambda a: (-counts[a], a))[:60]
    levels = {col: sorted(fit[col].dropna().unique()) for col in CATEGORIES}
    frames = []
    for df in parts:
        def numeric(col, df=df):
            return pd.to_numeric(df[col], errors="coerce")

        x = df[SIZE_HOST_LOCATION].apply(pd.to_numeric, errors="coerce").copy()
        x["bedrooms"] = x.bedrooms.fillna(0)
        baths = df["bathrooms_text"].astype("string").str.lower()
        # Force float: an all-integer partition would otherwise become Int64 and reject the 0.5 below.
        x["bathrooms"] = pd.to_numeric(
            baths.str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce"
        ).astype(float)
        x.loc[baths.str.contains("half", na=False), "bathrooms"] = 0.5
        x["shared_bath"] = baths.str.contains("shared").astype(float)
        x["superhost"] = df.host_is_superhost.map({"t": 1., "f": 0.})
        x["host_tenure_months"] = numeric("hosts_time_as_host_years") * 12 + numeric("hosts_time_as_host_months")
        for col in CATEGORIES:
            known = df[col].where(df[col].isin(levels[col]))
            x[col] = pd.Categorical(known, categories=levels[col])
        if with_reviews:
            x[REVIEW_COLS] = df[REVIEW_COLS].apply(pd.to_numeric, errors="coerce")
            x["days_since_review"] = (
                pd.to_datetime(df.last_scraped) - pd.to_datetime(df.last_review, errors="coerce")
            ).dt.days
            x["missing_review_score"] = x.review_scores_rating.isna().astype(int)
        sets = df.amenities.map(amenities)
        for i, amenity in enumerate(vocab):
            x[f"amenity_{i}"] = sets.map(lambda s, a=amenity: a in s)
        frames.append(x)
    return frames


def fit_quantile_models(xfit, y_fit, seed):
    """B1: one LightGBM quantile model per bound (P10, P90), trained on log price."""
    models = []
    for quantile in (0.1, 0.9):
        model = LGBMRegressor(objective="quantile", alpha=quantile, n_estimators=100,
                              num_leaves=15, random_state=seed, n_jobs=1, verbosity=-1)
        models.append(model.fit(xfit, np.log(y_fit)))
    return models


def quantile_bounds(parts, with_reviews, seed):
    xfit, xcal, xtest = feature_frames(parts, with_reviews)
    predictions = []
    for model in fit_quantile_models(xfit, parts[0][LABEL], seed):
        predictions.append((model.predict(xcal), model.predict(xtest)))
    # Sort crossing independently fitted quantiles before calibration and evaluation.
    return [np.sort(np.column_stack(pair), axis=1) for pair in zip(*predictions, strict=True)]


def cqr_correction(cal, y):
    scores = np.maximum(cal[:, 0] - y, y - cal[:, 1])
    rank = int(np.ceil((len(scores) + 1) * 0.8))
    if rank > len(scores):
        raise ValueError("At least four calibration listings are needed for an 80% interval.")
    return np.partition(scores, rank - 1)[rank - 1]


def apply_cqr(test_bounds, delta):
    """Widen (or, for a negative correction, shrink) log bounds by `delta`.

    `delta` is one number or one value per test listing (for Mondrian CQR).
    An interval that would shrink past empty collapses to its midpoint.
    """
    delta = np.broadcast_to(delta, len(test_bounds))
    half = (test_bounds[:, 1] - test_bounds[:, 0]) / 2
    adj = np.maximum(delta, -half)
    out = test_bounds + np.column_stack((-adj, adj))
    collapsed = delta <= -half
    out[collapsed] = test_bounds[collapsed].mean(axis=1, keepdims=True)
    return out


MONDRIAN_MIN_GROUP = 30  # fixed before seeing test results; smaller groups use the global correction


def mondrian_delta(cal_bounds, y_cal, cal_groups, test_groups, min_size=MONDRIAN_MIN_GROUP):
    """Group-conditional (Mondrian) CQR: one correction per group, learned on calibration rows.

    Returns one correction per test listing and a {group: (calibration n, correction or None)}
    log; None means the group was too small (or unseen) and used the global correction.
    """
    cal_groups, test_groups = np.asarray(cal_groups), np.asarray(test_groups)
    fallback = cqr_correction(cal_bounds, y_cal)
    delta = np.full(len(test_groups), fallback)
    used = {}
    for group in np.unique(np.concatenate([cal_groups, test_groups])):
        mask = cal_groups == group
        if mask.sum() >= min_size:
            group_delta = cqr_correction(cal_bounds[mask], y_cal[mask])
            delta[test_groups == group] = group_delta
            used[group] = (int(mask.sum()), group_delta)
        else:
            used[group] = (int(mask.sum()), None)
    return delta, used


def predicted_band(cal_bounds, test_bounds):
    """Quartile of the predicted (log) price midpoint; cut points come from calibration rows only.

    Uses predictions, never true prices, so it is available at prediction time.
    """
    cal_mid, test_mid = cal_bounds.mean(axis=1), test_bounds.mean(axis=1)
    cuts = np.quantile(cal_mid, [0.25, 0.5, 0.75])
    labels = np.array(["Q1", "Q2", "Q3", "Q4"])
    return labels[np.digitize(cal_mid, cuts)], labels[np.digitize(test_mid, cuts)]


def returning_status(test, train):
    """Label test listings by whether the training data already contained them or their host."""
    return np.select(
        [test.id.isin(train.id), test.host_id.isin(train.host_id)],
        ["same listing", "same host"], default="new host",
    )


def evaluate(models, test, fit, train, verbose=True):
    y = test[LABEL].to_numpy()
    p25, p75 = fit[LABEL].quantile([0.25, 0.75])
    groups = pd.DataFrame({
        "overall": "all",
        "district": test.neighbourhood_cleansed,
        "price_band": np.select([y <= p25, y > p75], ["lower", "upper"], default="middle"),
        "returning": returning_status(test, train),
    }, index=test.index)
    tables = []
    for name, bounds in models.items():
        low, high = bounds.T
        width = high - low
        hits = (low <= y) & (y <= high)
        # Central 80% interval score penalizes each TWD outside the interval by 10.
        score = width + 10 * (np.maximum(low - y, 0) + np.maximum(y - high, 0))
        rows = groups.assign(hit=hits, width=width, score=score)
        for group in groups:
            summary = rows.groupby(group).agg(
                listings=("hit", "size"), covered=("hit", "sum"), coverage=("hit", "mean"),
                mean_width_twd=("width", "mean"), mean_score_twd=("score", "mean"),
            ).rename_axis("subgroup").reset_index()
            tables.append(summary.assign(model=name, grouping=group))
        if verbose:
            print(f"{name:24s} {len(y):5d} {hits.mean():9.1%} {width.mean():12,.0f} {score.mean():13,.0f}")
    if verbose:
        print(f"Observed price bands use fit quartiles: lower ≤ {p25:,.2f} TWD, upper > {p75:,.2f} TWD.")
    return pd.concat(tables, ignore_index=True)[METRIC_COLUMNS]


def run_once(snapshot, test, seed, verbose=False):
    """Fit and calibrate every model for one seed.

    Pilot (`test is None`): the seed also picks the held-out test hosts.
    Backtest: the test quarter is fixed; the seed only changes the fit/calibration
    host split and LightGBM's randomness.
    """
    if test is None:
        train, test = split_hosts(snapshot, seed)
    else:
        train = snapshot
    fit, cal = split_hosts(train, seed)
    qlo, qhi = fit[LABEL].quantile([0.005, 0.995])
    fit = fit.loc[fit[LABEL].between(qlo, qhi)]
    if verbose:
        status = pd.Series(returning_status(test, train)).value_counts()
        print(f"Seed {seed} | after fit-only trimming: fit={len(fit)} cal={len(cal)} test={len(test)}")
        print(f"Distinct hosts: fit={fit.host_id.nunique()} cal={cal.host_id.nunique()} test={test.host_id.nunique()}")
        print("Test listings vs the training snapshot: "
              + ", ".join(f"{k} {v}" for k, v in status.items()))
        print(f"{'model':24s} {'n':>5s} {'coverage':>9s} {'avg width $':>12s} {'avg score $':>13s}  (TWD)")
    by_capacity = fit.groupby("accommodates")[LABEL].quantile([0.1, 0.9]).unstack()
    b0 = by_capacity.reindex(test.accommodates).fillna(fit[LABEL].quantile([0.1, 0.9]))
    models = {"B0 capacity": b0.to_numpy()}
    for reviews in (True, False):
        cal_bounds, test_bounds = quantile_bounds((fit, cal, test), reviews, seed)
        y_cal = np.log(cal[LABEL].to_numpy())
        delta = cqr_correction(cal_bounds, y_cal)
        tag = "with reviews" if reviews else "no reviews"
        models[f"B1 {tag}"] = np.exp(test_bounds)
        models[f"CQR {tag}"] = np.exp(apply_cqr(test_bounds, delta))
        if reviews:
            # Extension: Mondrian CQR on the with-reviews B1, by district and by predicted price band.
            cal_band, test_band = predicted_band(cal_bounds, test_bounds)
            groupings = {
                "district": (cal.neighbourhood_cleansed, test.neighbourhood_cleansed),
                "pred band": (cal_band, test_band),
            }
            for label, (cal_groups, test_groups) in groupings.items():
                group_delta, used = mondrian_delta(cal_bounds, y_cal, cal_groups, test_groups)
                models[f"Mondrian CQR {label}"] = np.exp(apply_cqr(test_bounds, group_delta))
                if verbose:
                    detail = ", ".join(
                        f"{g} n={n} " + (f"δ={d:+.3f}" if d is not None else "→ global")
                        for g, (n, d) in used.items()
                    )
                    print(f"  Mondrian {label} (global δ={delta:+.3f}): {detail}")
    return models, test, fit, train


def summarize(by_seed):
    """Mean, spread and range of each metric across seeds, per model and subgroup."""
    return by_seed.groupby(["model", "grouping", "subgroup"], sort=False).agg(
        seeds=("seed", "nunique"), listings_mean=("listings", "mean"),
        coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
        coverage_min=("coverage", "min"), coverage_max=("coverage", "max"),
        width_mean=("mean_width_twd", "mean"), width_std=("mean_width_twd", "std"),
        score_mean=("mean_score_twd", "mean"), score_std=("mean_score_twd", "std"),
    ).reset_index()


def run(args):
    if args.seeds < 1:
        raise ValueError("--seeds must be at least 1")
    snapshot = load_snapshot(args.raw_root, args.train)
    test = None
    if args.test:
        train_month = pd.Timestamp(args.train).to_period("M")
        if pd.Timestamp(args.test).to_period("M") != train_month + 3:
            raise ValueError("Use Mar → Jun or Jun → Sep, in chronological order.")
        test = load_snapshot(args.raw_root, args.test)
        print(f"Temporal backtest {args.train} → {args.test}")
    else:
        print(f"Single-snapshot host-held-out pilot | {args.train}")

    # Seed 42 comes first, so --seeds 1 reproduces the original single-split results.
    seeds = [42 + i for i in range(args.seeds)]
    tables = []
    for seed in seeds:
        first = seed == seeds[0]
        models, test_set, fit, train = run_once(snapshot, test, seed, verbose=first)
        tables.append(evaluate(models, test_set, fit, train, verbose=first).assign(seed=seed))
        if first and args.predictions:
            output = test_set[["id", "host_id", "neighbourhood_cleansed", "accommodates", LABEL]].copy()
            output["returning"] = returning_status(test_set, train)
            output["seed"] = seed
            for name, bounds in models.items():
                output[f"{name} low"], output[f"{name} high"] = bounds.T
            args.predictions.parent.mkdir(exist_ok=True, parents=True)
            output.to_csv(args.predictions, index=False)
    by_seed = pd.concat(tables, ignore_index=True)[["seed", *METRIC_COLUMNS]]
    summary = summarize(by_seed)

    if len(seeds) > 1:
        overall = summary[summary.grouping == "overall"]
        print(f"\nAcross {len(seeds)} seeds ({seeds[0]}–{seeds[-1]}), overall test metrics:")
        print(f"{'model':24s} {'coverage mean ± sd':>19s} {'min–max':>14s} {'avg width $':>12s} {'avg score $':>12s}")
        for row in overall.itertuples():
            print(f"{row.model:24s} {row.coverage_mean:11.1%} ± {row.coverage_std:4.1%} "
                  f"{row.coverage_min:6.1%}–{row.coverage_max:5.1%} {row.width_mean:12,.0f} {row.score_mean:12,.0f}")

    if args.metrics:
        args.metrics.parent.mkdir(exist_ok=True, parents=True)
        by_seed.to_csv(args.metrics, index=False)
        summary.to_csv(args.metrics.with_name(f"{args.metrics.stem}_summary.csv"), index=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles otherwise crash on "≤" and "→"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="2026-09-28", help="Earlier snapshot folder (or pilot snapshot)")
    parser.add_argument("--test", help="Later snapshot folder; omit for a single-snapshot pilot")
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--seeds", type=int, default=1,
                        help="Number of host splits to run, seeds 42, 43, …; 1 reproduces the original results")
    parser.add_argument("--predictions", type=Path, help="Optional listing-level CSV for the first seed (42)")
    parser.add_argument("--metrics", type=Path,
                        help="Optional per-seed metrics CSV; a <name>_summary.csv across seeds is written next to it")
    run(parser.parse_args())
