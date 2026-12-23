"""Audit and export eligible pre-split cohorts; no models or fitted transforms."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

from research_scope import LABEL, filter_snapshot

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = ("2026-03-31", "2026-06-30", "2026-09-28")


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(raw_root, output_root, report_root):
    output_root.mkdir(parents=True, exist_ok=True)
    report_root.mkdir(parents=True, exist_ok=True)
    counts, quality, cohorts = [], [], {}
    for snapshot in SNAPSHOTS:
        path = raw_root / snapshot / "listings.csv.gz"
        manifest = path.parent / "SHA256SUMS"
        expected = dict(line.split("  ", 1)[::-1] for line in manifest.read_text().splitlines())
        if checksum(path) != expected["listings.csv.gz"]:
            raise ValueError(f"Checksum mismatch: {path}")
        raw = pd.read_csv(path, dtype={"id": "string", "host_id": "string"}, low_memory=False)
        if raw.id.duplicated().any() or raw.id.isna().any() or raw.host_id.isna().any():
            raise ValueError(f"Duplicate/missing raw IDs: {snapshot}")
        eligible, funnel = filter_snapshot(raw, snapshot)
        # Keep source columns and add no learned values. Snapshot is explicit in path.
        eligible.to_parquet(output_root / f"eligible_{snapshot}.parquet", index=False)
        cohorts[snapshot] = eligible
        counts.append(funnel)
        quality.append(dict(snapshot=snapshot, raw_rows=len(raw), raw_columns=len(raw.columns),
                            scrape_dates=";".join(sorted(raw.last_scraped.dropna().unique())),
                            missing_quote=int(raw[LABEL].isna().sum()),
                            missing_checkin=int(raw.price_quote_checkin_date.isna().sum()),
                            missing_checkout=int(raw.price_quote_checkout_date.isna().sum()),
                            raw_duplicate_ids=int(raw.id.duplicated().sum()),
                            eligible_rows=len(eligible), eligible_hosts=eligible.host_id.nunique(),
                            raw_sha256=expected["listings.csv.gz"]))
    pd.concat(counts, ignore_index=True).to_csv(report_root / "three_snapshot_filter_counts.csv", index=False)
    pd.DataFrame(quality).to_csv(report_root / "three_snapshot_quality.csv", index=False)
    overlap = []
    for left, right in ((SNAPSHOTS[0], SNAPSHOTS[1]),
                        (SNAPSHOTS[1], SNAPSHOTS[2]),
                        (SNAPSHOTS[0], SNAPSHOTS[2])):
        a, b = cohorts[left], cohorts[right]
        overlap.append(dict(left=left, right=right,
                            shared_listing_ids=len(set(a.id) & set(b.id)),
                            shared_host_ids=len(set(a.host_id) & set(b.host_id)),
                            left_rows=len(a), right_rows=len(b)))
    pd.DataFrame(overlap).to_csv(report_root / "three_snapshot_overlap.csv", index=False)
    print(pd.concat(counts).pivot(index="stage", columns="snapshot", values="after").to_string())
    print(pd.DataFrame(overlap).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--report-root", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    run(args.raw_root, args.output_root, args.report_root)
