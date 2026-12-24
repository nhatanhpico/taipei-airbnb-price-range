"""Build data/data_dictionary.csv for one raw snapshot (standard library only).

    python src/make_data_dictionary.py 2026-09-28
    python src/make_data_dictionary.py 2026-06-xx --out /tmp/dict_june.csv   # compare another snapshot

Types, roles and descriptions are curated by hand in the tables below. Fill rates are measured
from the data. The script also prints a schema check, so when a new snapshot arrives you can see
at once which columns are new, which disappeared, and which "empty" columns are now populated.

Roles
  id           row key / join key
  group_key    split by this so one host never lands on both sides of a split
  label        source of the target (price per night, TWD)
  leak         derived from the price: never a feature
  scope_filter defines which rows are in scope; not a feature
  feature      planned feature (revised proposal, section 4)
  optional     usable, but not in the plan: decide as a team
  unused_text  free text / URL / image: not used in the revised plan
  drop         redundant or administrative
  empty        0% filled in this snapshot
Scope for pct_filled_scope: room_type == "Entire home/apt" in Wanhua, Zhongzheng or Datong.
"""
import argparse
import csv
import gzip
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCOPE_DISTRICTS = {"萬華區", "中正區", "大同區"}  # Wanhua, Zhongzheng, Datong
EMPTY_VALUES = {"", "N/A"}

# file | column | type | role | description        (no "|" inside descriptions)
META = """
listings.csv.gz|id|int|id|Listing ID (primary key). Joins calendar.listing_id and reviews listing_id.
listings.csv.gz|listing_url|url|drop|Airbnb page URL.
listings.csv.gz|scrape_id|int|drop|Scrape batch ID. Not informative.
listings.csv.gz|last_scraped|date|scope_filter|Scrape date (2026-09-28 or 2026-09-29). Reference date for the 30-day check-in window.
listings.csv.gz|source|str|drop|"previous scrape" when the record was carried over from an earlier scrape, else blank.
listings.csv.gz|name|str|unused_text|Listing title (mixed Chinese and English).
listings.csv.gz|description|str|unused_text|Listing description text.
listings.csv.gz|neighborhood_overview|str|empty|Empty in this snapshot.
listings.csv.gz|picture_url|url|unused_text|Cover photo URL (images are not in the revised plan).
listings.csv.gz|host_id|int|group_key|Host ID. Use for host-held-out splits (many listings per host).
listings.csv.gz|host_url|url|drop|Host page URL.
listings.csv.gz|host_profile_id|int|drop|Second host identifier (new in this schema). Maps 1:1 to host_id here (1,378 hosts), so redundant.
listings.csv.gz|host_profile_url|url|drop|Host profile URL.
listings.csv.gz|host_name|str|drop|Host first name. Do not use.
listings.csv.gz|host_since|date|empty|Empty in this snapshot. Use hosts_time_as_host_* for tenure.
listings.csv.gz|hosts_time_as_user_years|int|optional|Whole years since the host's Airbnb account was created.
listings.csv.gz|hosts_time_as_user_months|int|optional|Extra months (0-11) on top of hosts_time_as_user_years.
listings.csv.gz|hosts_time_as_host_years|int|feature|Whole years of hosting (tenure).
listings.csv.gz|hosts_time_as_host_months|int|feature|Extra months (0-11). Tenure in months = 12 * years + months.
listings.csv.gz|host_location|str|drop|Free-text host location.
listings.csv.gz|host_about|str|unused_text|Host bio text.
listings.csv.gz|host_response_time|str|empty|Empty in this snapshot.
listings.csv.gz|host_response_rate|str|empty|Empty in this snapshot.
listings.csv.gz|host_acceptance_rate|str|empty|Empty in this snapshot.
listings.csv.gz|host_is_superhost|bool|feature|"t"/"f". Superhost flag.
listings.csv.gz|host_thumbnail_url|url|empty|Empty in this snapshot.
listings.csv.gz|host_picture_url|url|drop|Host photo URL.
listings.csv.gz|host_neighbourhood|str|empty|Empty in this snapshot.
listings.csv.gz|host_listings_count|int|feature|Number of listings the host has.
listings.csv.gz|host_total_listings_count|int|empty|Empty in this snapshot.
listings.csv.gz|host_verifications|str|optional|Host verification methods (list stored as text).
listings.csv.gz|host_has_profile_pic|bool|optional|"t"/"f".
listings.csv.gz|host_identity_verified|bool|optional|"t"/"f".
listings.csv.gz|neighbourhood|str|empty|Empty in this snapshot.
listings.csv.gz|neighbourhood_cleansed|str|scope_filter|District name in Chinese. Keep 萬華區 (Wanhua), 中正區 (Zhongzheng), 大同區 (Datong). Also a categorical feature.
listings.csv.gz|neighbourhood_group_cleansed|str|empty|Empty in this snapshot.
listings.csv.gz|latitude|float|feature|Latitude (WGS84).
listings.csv.gz|longitude|float|feature|Longitude (WGS84).
listings.csv.gz|property_type|str|feature|e.g. Entire rental unit, Entire condo, Entire home. Categorical.
listings.csv.gz|room_type|str|scope_filter|Keep only "Entire home/apt".
listings.csv.gz|accommodates|int|feature|Guest capacity. Also the grouping key of baseline B0.
listings.csv.gz|bathrooms|float|empty|Empty in this snapshot. Parse bathrooms_text instead.
listings.csv.gz|bathrooms_text|str|feature|e.g. "1 bath", "1.5 shared baths". Parse to a count plus a shared flag.
listings.csv.gz|bedrooms|int|feature|Bedroom count. 0 = studio in this snapshot. Plan: blank -> studio (0).
listings.csv.gz|beds|int|feature|Number of beds.
listings.csv.gz|amenities|json|feature|JSON list of amenity names. Multi-hot encode the 60 most frequent (chosen on training data only).
listings.csv.gz|price|str|leak|Quoted nightly price as text, e.g. "$1,181.69". Equals price_quote_price_per_night wherever both exist.
listings.csv.gz|price_quote_checkin_date|date|scope_filter|Check-in date of the one price quote stored per listing. Keep quotes within 30 days of last_scraped.
listings.csv.gz|price_quote_checkout_date|date|scope_filter|Check-out date of the quote. Nights = checkout - checkin; keep 1-3.
listings.csv.gz|price_quote_total_price|float|leak|Total price of the quote (TWD).
listings.csv.gz|price_quote_price_per_night|float|label|LABEL source: quoted price per night in TWD. Model log(price).
listings.csv.gz|price_quote_raw|json|leak|Raw quote JSON, includes prices and fee line items.
listings.csv.gz|minimum_nights|int|optional|Listing's minimum stay. 30 for monthly-only listings.
listings.csv.gz|maximum_nights|int|drop|Listing's maximum stay.
listings.csv.gz|minimum_minimum_nights|int|drop|Min-stay aggregate over the calendar. Redundant.
listings.csv.gz|maximum_minimum_nights|int|drop|Min-stay aggregate over the calendar. Redundant.
listings.csv.gz|minimum_maximum_nights|int|drop|Max-stay aggregate over the calendar. Redundant.
listings.csv.gz|maximum_maximum_nights|int|drop|Max-stay aggregate over the calendar. Redundant.
listings.csv.gz|minimum_nights_avg_ntm|float|drop|Average min stay over the next 12 months. Redundant.
listings.csv.gz|maximum_nights_avg_ntm|float|drop|Average max stay over the next 12 months. Redundant.
listings.csv.gz|calendar_updated|str|empty|Empty in this snapshot.
listings.csv.gz|has_availability|bool|optional|"t"/"f". Any open dates in the calendar.
listings.csv.gz|availability_30|int|optional|Open days in the next 30 days. Blocked days mix bookings and host blocking.
listings.csv.gz|availability_60|int|optional|Open days in the next 60 days.
listings.csv.gz|availability_90|int|optional|Open days in the next 90 days.
listings.csv.gz|availability_365|int|optional|Open days in the next 365 days.
listings.csv.gz|calendar_last_scraped|date|drop|Calendar scrape date. Same as last_scraped.
listings.csv.gz|number_of_reviews|int|feature|Total reviews.
listings.csv.gz|number_of_reviews_ltm|int|feature|Reviews in the last 12 months.
listings.csv.gz|number_of_reviews_l30d|int|feature|Reviews in the last 30 days.
listings.csv.gz|availability_eoy|int|optional|Open days until the end of the year.
listings.csv.gz|number_of_reviews_ly|int|feature|Reviews in the previous calendar year.
listings.csv.gz|estimated_occupancy_l365d|int|optional|Inside Airbnb's estimate of booked nights in the last 365 days (derived from reviews).
listings.csv.gz|estimated_revenue_l365d|float|leak|Estimated occupancy x price. Contains the label.
listings.csv.gz|first_review|date|feature|Date of first review. Blank = no reviews (cold start).
listings.csv.gz|last_review|date|feature|Date of latest review. Convert to days since last_scraped (recency).
listings.csv.gz|review_scores_rating|float|feature|Overall rating (0-5). Blank when no reviews: add a missing indicator.
listings.csv.gz|review_scores_accuracy|float|feature|Accuracy sub-score.
listings.csv.gz|review_scores_cleanliness|float|feature|Cleanliness sub-score.
listings.csv.gz|review_scores_checkin|float|feature|Check-in sub-score.
listings.csv.gz|review_scores_communication|float|feature|Communication sub-score.
listings.csv.gz|review_scores_location|float|feature|Location sub-score.
listings.csv.gz|review_scores_value|float|feature|Value sub-score.
listings.csv.gz|license|str|empty|Empty in this snapshot.
listings.csv.gz|instant_bookable|bool|empty|Empty in this snapshot.
listings.csv.gz|calculated_host_listings_count|int|feature|Host's listings in this snapshot, all room types.
listings.csv.gz|calculated_host_listings_count_entire_homes|int|optional|Host's entire-home listings.
listings.csv.gz|calculated_host_listings_count_private_rooms|int|optional|Host's private-room listings.
listings.csv.gz|calculated_host_listings_count_shared_rooms|int|optional|Host's shared-room listings.
listings.csv.gz|reviews_per_month|float|feature|Average reviews per month. Blank when no reviews.
calendar.csv.gz|listing_id|int|id|Listing ID. Joins listings.id.
calendar.csv.gz|date|date|drop|Calendar day, 365 days per listing starting at the scrape date.
calendar.csv.gz|available|bool|optional|"t"/"f" open that day. This schema has no price column here.
calendar.csv.gz|minimum_nights|int|optional|Minimum stay for that day.
calendar.csv.gz|maximum_nights|int|optional|Maximum stay for that day.
reviews_summary.csv|listing_id|int|id|Listing ID. Joins listings.id.
reviews_summary.csv|date|date|optional|Date of one review. No text or scores. Can build review counts in recent windows.
neighbourhoods.csv|neighbourhood_group|str|empty|Empty.
neighbourhoods.csv|neighbourhood|str|id|District name in Chinese (12 Taipei districts).
"""


def parse_meta():
    meta = {}
    for line in META.strip().splitlines():
        file, col, typ, role, desc = line.split("|", 4)
        meta[(file, col)] = (typ, role, desc)
    return meta


def open_csv(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return open(path, encoding="utf-8", newline="")


def profile(path: Path, scope_filter=None):
    """Return (columns, rows_all, rows_scope, filled_all, filled_scope) by streaming the file."""
    with open_csv(path) as f:
        rd = csv.DictReader(f)
        cols = rd.fieldnames
        filled_all = dict.fromkeys(cols, 0)
        filled_scope = dict.fromkeys(cols, 0)
        n_all = n_scope = 0
        for row in rd:
            n_all += 1
            in_scope = scope_filter(row) if scope_filter else False
            n_scope += in_scope
            for c in cols:
                if row[c] not in EMPTY_VALUES:
                    filled_all[c] += 1
                    if in_scope:
                        filled_scope[c] += 1
    return cols, n_all, n_scope, filled_all, filled_scope


def in_scope(row):
    return row["room_type"] == "Entire home/apt" and row["neighbourhood_cleansed"] in SCOPE_DISTRICTS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("snapshot", help="snapshot folder name under data/raw, e.g. 2026-09-28")
    ap.add_argument("--raw-root", type=Path, default=REPO / "data" / "raw")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "data_dictionary.csv")
    args = ap.parse_args()

    meta = parse_meta()
    snap = args.raw_root / args.snapshot
    out_rows, problems = [], []

    for file in dict.fromkeys(f for f, _ in meta):  # keep file order from META
        path = snap / file
        if not path.exists():
            problems.append(f"MISSING FILE  {file}")
            continue
        cols, n_all, n_scope, fa, fs = profile(path, in_scope if file == "listings.csv.gz" else None)
        print(f"{file}: {n_all:,} rows, {len(cols)} columns" + (f", {n_scope:,} in scope" if n_scope else ""))
        for c in cols:
            if (file, c) not in meta:
                problems.append(f"NEW COLUMN    {file}:{c}  (add it to META)")
                continue
            typ, role, desc = meta[(file, c)]
            pa = 100 * fa[c] / n_all if n_all else 0
            ps = f"{100 * fs[c] / n_scope:.1f}" if n_scope else ""
            if role == "empty" and fa[c] > 0:
                problems.append(f"NOT EMPTY     {file}:{c} is {pa:.1f}% filled but marked empty")
            if role != "empty" and fa[c] == 0:
                problems.append(f"NOW EMPTY     {file}:{c} is 0% filled but marked {role}")
            out_rows.append([file, c, typ, role, f"{pa:.1f}", ps, desc])
        for (f2, c2) in meta:
            if f2 == file and c2 not in cols:
                problems.append(f"GONE COLUMN   {file}:{c2}  (in META, not in the file)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:  # BOM so Excel shows Chinese correctly
        w = csv.writer(f)
        w.writerow(["file", "column", "type", "role", "pct_filled_all", "pct_filled_scope", "description"])
        w.writerows(out_rows)
    print(f"\nwrote {len(out_rows)} rows to {args.out}")

    roles = {}
    for r in out_rows:
        roles[r[3]] = roles.get(r[3], 0) + 1
    print("columns by role:", dict(sorted(roles.items(), key=lambda kv: -kv[1])))
    if problems:
        print("\nSCHEMA CHECK: needs attention")
        print("\n".join("  " + p for p in problems))
        return 1
    print("SCHEMA CHECK: every column in the files is documented, nothing missing, no surprises")
    return 0


if __name__ == "__main__":
    sys.exit(main())
