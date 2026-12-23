"""Download one Inside Airbnb Taipei snapshot into data/raw/<snapshot-date>/.

Standard library only, so it runs unchanged on a laptop or in Colab.

    python src/download_data.py 2026-09-28
    python src/download_data.py 2026-09-28 --with-review-text   # also reviews.csv.gz (not needed by the plan)
    python src/download_data.py 2026-09-28 --dest /some/other/raw --force

Files keep the names used in this repo. The two "summary" files are renamed so they
do not collide with the detailed listings file:

    server: visualisations/listings.csv  ->  listings_summary.csv
    server: visualisations/reviews.csv   ->  reviews_summary.csv

Data: Inside Airbnb (https://insideairbnb.com/get-the-data/), CC BY 4.0.
Please credit Inside Airbnb as the source in the report.
"""
import argparse
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://data.insideairbnb.com/taiwan/northern-taiwan/taipei"

# local file name -> path inside the snapshot folder on the server
FILES = {
    "listings.csv.gz": "data/listings.csv.gz",
    "calendar.csv.gz": "data/calendar.csv.gz",
    "listings_summary.csv": "visualisations/listings.csv",
    "reviews_summary.csv": "visualisations/reviews.csv",
    "neighbourhoods.csv": "visualisations/neighbourhoods.csv",
    "neighbourhoods.geojson": "visualisations/neighbourhoods.geojson",
}
OPTIONAL = {"reviews.csv.gz": "data/reviews.csv.gz"}  # review text; the revised plan does not use it

DEFAULT_DEST = Path(__file__).resolve().parents[1] / "data" / "raw"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, out: Path) -> None:
    tmp = out.with_name(out.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "intro-ml-group13-course-project"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    tmp.replace(out)  # only appears under its real name once complete


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("snapshot", help="snapshot date as published by Inside Airbnb, e.g. 2026-09-28")
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="raw data root (default: <repo>/data/raw)")
    ap.add_argument("--with-review-text", action="store_true", help="also download reviews.csv.gz")
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = ap.parse_args()

    files = dict(FILES)
    if args.with_review_text:
        files.update(OPTIONAL)

    out_dir = args.dest / args.snapshot
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for local, remote in files.items():
        out = out_dir / local
        if out.exists() and not args.force:
            print(f"skip   {local} (exists, use --force to replace)")
            continue
        url = f"{BASE}/{args.snapshot}/{remote}"
        try:
            fetch(url, out)
        except urllib.error.HTTPError as e:
            print(f"FAILED {local}: HTTP {e.code} for {url}", file=sys.stderr)
            failed += 1
            continue
        except urllib.error.URLError as e:
            print(f"FAILED {local}: {e.reason} for {url}", file=sys.stderr)
            failed += 1
            continue
        print(f"ok     {local}  {out.stat().st_size / 1e6:6.1f} MB  sha256={sha256(out)[:16]}...")
    if failed:
        print(f"\n{failed} file(s) failed. Check that '{args.snapshot}' is a snapshot date listed on "
              "https://insideairbnb.com/get-the-data/ (Taipei).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
