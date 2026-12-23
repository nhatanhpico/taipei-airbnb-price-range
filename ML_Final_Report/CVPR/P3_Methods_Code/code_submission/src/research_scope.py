"""Authoritative, pre-split eligibility for the three 2026 Taipei snapshots.

No fitted preprocessing occurs here. All stay dates are based on the listing's
own quote; checkout is excluded from the occupied nights.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from make_data_dictionary import SCOPE_DISTRICTS

LABEL = "price_quote_price_per_night"
REQUIRED = {
    "id", "host_id", "room_type", "last_scraped", "price_quote_checkin_date",
    "price_quote_checkout_date", LABEL, "accommodates", "neighbourhood_cleansed",
}
# Official DGPA 115 (2026) government work calendar; weekends are excluded by
# the Mon-Fri mask. Dates include substitute holidays, not ordinary holiday eves.
# https://www.dgpa.gov.tw/information?pid=12574&uid=2
# https://www.dgpa.gov.tw/information?pid=12580&uid=353
HOLIDAYS_2026 = pd.to_datetime([
    "2026-01-01", "2026-02-16", "2026-02-17", "2026-02-18",
    "2026-02-19", "2026-02-20", "2026-02-27", "2026-04-03",
    "2026-04-06", "2026-05-01", "2026-06-19", "2026-09-25",
    "2026-09-28", "2026-10-09", "2026-10-26", "2026-12-25",
])
STAGES = (
    "raw", "entire_home", "three_districts", "positive_finite_quote",
    "one_to_three_nights", "checkin_0_to_30_days", "mon_to_fri_nights",
    "exclude_official_holidays", "valid_ids_and_capacity",
)


def filter_snapshot(frame: pd.DataFrame, snapshot: str):
    """Return eligible rows and cumulative counts, without learning from data."""
    if pd.Timestamp(snapshot).year != 2026:
        raise ValueError("The verified holiday calendar covers 2026 only")
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required fields: {sorted(missing)}")
    df = frame.copy()
    df["id"] = df["id"].astype("string")
    df["host_id"] = df["host_id"].astype("string")
    quote = pd.to_numeric(df[LABEL], errors="coerce")
    capacity = pd.to_numeric(df["accommodates"], errors="coerce")
    checkin = pd.to_datetime(df.price_quote_checkin_date, errors="coerce")
    checkout = pd.to_datetime(df.price_quote_checkout_date, errors="coerce")
    scraped = pd.to_datetime(df.last_scraped, errors="coerce")
    nights = (checkout - checkin).dt.days
    weekday = pd.Series(True, index=df.index)
    holiday_free = weekday.copy()
    for offset in range(3):
        occupied = checkin + pd.Timedelta(days=offset)
        active = nights > offset
        weekday &= ~active | occupied.dt.day_of_week.lt(5)
        holiday_free &= ~active | ~occupied.isin(HOLIDAYS_2026)
    masks = (
        pd.Series(True, index=df.index),
        df.room_type.eq("Entire home/apt"),
        df.neighbourhood_cleansed.isin(SCOPE_DISTRICTS),
        quote.gt(0) & np.isfinite(quote),
        nights.between(1, 3),
        (checkin - scraped).dt.days.between(0, 30),
        weekday,
        holiday_free,
        df.id.notna() & df.host_id.notna() & capacity.gt(0),
    )
    keep = pd.Series(True, index=df.index)
    counts = []
    for stage, mask in zip(STAGES, masks, strict=True):
        before = int(keep.sum())
        keep &= mask.fillna(False)
        counts.append(dict(snapshot=snapshot, stage=stage, before=before,
                           after=int(keep.sum()), removed=before-int(keep.sum())))
    eligible = df.loc[keep].copy()
    if eligible.empty or eligible.id.duplicated().any():
        raise ValueError(f"{snapshot}: empty cohort or duplicate eligible IDs")
    return eligible, pd.DataFrame(counts)


def load_snapshot(raw_root: Path, snapshot: str, verbose: bool = True):
    if pd.Timestamp(snapshot).year != 2026 or pd.Timestamp(snapshot).month not in (3, 6, 9):
        raise ValueError("Choose a March, June or September 2026 snapshot")
    path = raw_root / snapshot / "listings.csv.gz"
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = pd.read_csv(path, dtype={"id": "string", "host_id": "string"}, low_memory=False)
    eligible, counts = filter_snapshot(raw, snapshot)
    if verbose:
        for row in counts.itertuples():
            print(f"{snapshot} {row.stage}: {row.after}")
    return eligible
