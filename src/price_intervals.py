"""Run Group 13's September pilot or a chronological Taipei price-range backtest."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupShuffleSplit

from make_data_dictionary import SCOPE_DISTRICTS

ROOT = Path(__file__).resolve().parents[1]
LABEL = "price_quote_price_per_night"
# Mon–Fri public days off in the possible March/June/September quote windows.
# Taiwan DGPA 2026 office calendar: https://www.dgpa.gov.tw/en/information?pid=12580&uid=353
HOLIDAYS = pd.to_datetime(
    ["2026-04-03", "2026-04-06", "2026-05-01", "2026-06-19", "2026-09-25",
     "2026-09-28", "2026-10-09", "2026-10-26"]
)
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
REQUIRED = {
    "id", "host_id", "room_type", "last_scraped", "price_quote_checkin_date",
    "price_quote_checkout_date", LABEL, "accommodates", "neighbourhood_cleansed",
}


def load_snapshot(raw_root, snapshot):
    stamp = pd.Timestamp(snapshot)
    if stamp.year != 2026 or stamp.month not in (3, 6, 9):
        raise ValueError("Choose a March, June or September 2026 snapshot (holiday calendar scope).")
    path = raw_root / snapshot / "listings.csv.gz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing detailed listings: {path}")
    df = pd.read_csv(path, dtype={"id": "string", "host_id": "string"}, low_memory=False)
    if missing := REQUIRED.difference(df.columns):
        raise ValueError(f"{snapshot}: required fields missing: {sorted(missing)}")
    df[LABEL] = pd.to_numeric(df[LABEL], errors="coerce")
    df["accommodates"] = pd.to_numeric(df["accommodates"], errors="coerce")
    checkin = pd.to_datetime(df["price_quote_checkin_date"], errors="coerce")
    checkout = pd.to_datetime(df["price_quote_checkout_date"], errors="coerce")
    scraped = pd.to_datetime(df["last_scraped"], errors="coerce")
    nights = (checkout - checkin).dt.days
    weekday = pd.Series(True, index=df.index)
    holiday_free = weekday.copy()
    for offset in range(3):
        night = checkin + pd.Timedelta(days=offset)
        weekday &= (nights <= offset) | (night.dt.day_of_week < 5)
        holiday_free &= (nights <= offset) | ~night.isin(HOLIDAYS)

    filters = [
        ("entire home", df.room_type.eq("Entire home/apt")),
        ("three districts", df.neighbourhood_cleansed.isin(SCOPE_DISTRICTS)),
        ("positive finite quote", df[LABEL].gt(0) & np.isfinite(df[LABEL])),
        ("1–3 nights", nights.between(1, 3)),
        ("check-in 0–30 days", (checkin - scraped).dt.days.between(0, 30)),
        ("all occupied nights Mon–Fri", weekday),
        ("excluding holidays", holiday_free),
        ("valid IDs and capacity", df.id.notna() & df.host_id.notna() & df.accommodates.gt(0)),
    ]
    keep = pd.Series(True, index=df.index)
    print(f"{snapshot} | raw: {len(df)}")
    for name, mask in filters:
        keep &= mask
        print(f"  {name}: {keep.sum()}")
    scoped = df.loc[keep].copy()
    if scoped.empty or scoped.id.duplicated().any():
        raise ValueError(f"{snapshot}: empty cohort or duplicate listing IDs; inspect source data.")
    return scoped


def split_hosts(frame):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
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
        def numeric(col):
            return pd.to_numeric(df[col], errors="coerce")

        x = df[SIZE_HOST_LOCATION].apply(pd.to_numeric, errors="coerce").copy()
        x["bedrooms"] = x.bedrooms.fillna(0)
        baths = df["bathrooms_text"].astype("string").str.lower()
        x["bathrooms"] = pd.to_numeric(baths.str.extract(r"(\d+(?:\.\d+)?)", expand=False))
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
            x[f"amenity_{i}"] = sets.map(lambda s: amenity in s)
        frames.append(x)
    return frames


def quantile_bounds(parts, with_reviews):
    xfit, xcal, xtest = feature_frames(parts, with_reviews)
    predictions = []
    for quantile in (0.1, 0.9):
        model = LGBMRegressor(objective="quantile", alpha=quantile, n_estimators=100,
                              num_leaves=15, random_state=42, n_jobs=1, verbosity=-1)
        model.fit(xfit, np.log(parts[0][LABEL]))
        predictions.append((model.predict(xcal), model.predict(xtest)))
    # Sort crossing independently fitted quantiles before calibration and evaluation.
    return [np.sort(np.column_stack(pair), axis=1) for pair in zip(*predictions)]


def cqr_correction(cal, y):
    scores = np.maximum(cal[:, 0] - y, y - cal[:, 1])
    rank = int(np.ceil((len(scores) + 1) * 0.8))
    if rank > len(scores):
        raise ValueError("At least four calibration listings are needed for an 80% interval.")
    return np.partition(scores, rank - 1)[rank - 1]


def evaluate(models, test, fit):
    y = test[LABEL].to_numpy()
    p25, p75 = fit[LABEL].quantile([0.25, 0.75])
    groups = pd.DataFrame({
        "overall": "all",
        "district": test.neighbourhood_cleansed,
        "price_band": np.select([y <= p25, y > p75], ["lower", "upper"], default="middle"),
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
        print(f"{name:22s} {len(y):5d} {hits.mean():9.1%} {width.mean():12,.0f} {score.mean():13,.0f}")
    print(f"Observed price bands use fit quartiles: lower ≤ {p25:,.2f} TWD, upper > {p75:,.2f} TWD.")
    return pd.concat(tables, ignore_index=True)[[
        "model", "grouping", "subgroup", "listings", "covered", "coverage", "mean_width_twd", "mean_score_twd",
    ]]


def run(args):
    train = load_snapshot(args.raw_root, args.train)
    if args.test:
        train_month = pd.Timestamp(args.train).to_period("M")
        if pd.Timestamp(args.test).to_period("M") != train_month + 3:
            raise ValueError("Use Mar → Jun or Jun → Sep, in chronological order.")
        test = load_snapshot(args.raw_root, args.test)
        print(f"Temporal backtest {args.train} → {args.test}")
    else:
        train, test = split_hosts(train)
        print(f"Single-snapshot host-held-out pilot | {args.train}")
    fit, cal = split_hosts(train)
    qlo, qhi = fit[LABEL].quantile([0.005, 0.995])
    fit = fit.loc[fit[LABEL].between(qlo, qhi)]
    print(f"After fit-only trimming: fit={len(fit)} cal={len(cal)} test={len(test)}")
    print(f"Distinct hosts: fit={fit.host_id.nunique()} cal={cal.host_id.nunique()} test={test.host_id.nunique()}")
    print(f"Test listings with a fit host: {test.host_id.isin(fit.host_id).sum()}; "
          f"with a fit listing ID: {test.id.isin(fit.id).sum()}")
    print(f"{'model':22s} {'n':>5s} {'coverage':>9s} {'avg width $':>12s} {'avg score $':>13s}  (TWD)")
    by_capacity = fit.groupby("accommodates")[LABEL].quantile([0.1, 0.9]).unstack()
    b0 = by_capacity.reindex(test.accommodates).fillna(fit[LABEL].quantile([0.1, 0.9]))
    models = {"B0 capacity": b0.to_numpy()}
    for reviews in (True, False):
        cal_bounds, test_bounds = quantile_bounds((fit, cal, test), reviews)
        delta = cqr_correction(cal_bounds, np.log(cal[LABEL].to_numpy()))
        # Use the signed correction. An empty shrunken interval becomes its midpoint.
        half_width = (test_bounds[:, 1] - test_bounds[:, 0]) / 2
        adjustment = np.maximum(delta, -half_width)
        calibrated = test_bounds + np.column_stack((-adjustment, adjustment))
        collapsed = delta <= -half_width
        calibrated[collapsed] = test_bounds[collapsed].mean(axis=1, keepdims=True)
        tag = "with reviews" if reviews else "no reviews"
        models[f"B1 {tag}"] = np.exp(test_bounds)
        models[f"CQR {tag}"] = np.exp(calibrated)
    metrics = evaluate(models, test, fit)
    if args.metrics:
        args.metrics.parent.mkdir(exist_ok=True, parents=True)
        metrics.to_csv(args.metrics, index=False)
    if args.predictions:
        output = test[["id", "host_id", "neighbourhood_cleansed", "accommodates", LABEL]].copy()
        for name, bounds in models.items():
            output[f"{name} low"], output[f"{name} high"] = bounds.T
        args.predictions.parent.mkdir(exist_ok=True, parents=True)
        output.to_csv(args.predictions, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="2026-09-28", help="Earlier snapshot folder (or pilot snapshot)")
    parser.add_argument("--test", help="Later snapshot folder; omit for a single-snapshot pilot")
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--predictions", type=Path, help="Optional listing-level CSV for evaluation and plots")
    parser.add_argument("--metrics", type=Path, help="Optional CSV with overall, district and observed-price-band metrics")
    run(parser.parse_args())
