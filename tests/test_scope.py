# Scope Filter 的筆數要和 Member 1 公布的 three_snapshot_filter_counts.csv 一致
import pandas as pd
import pytest

from conftest import RAW, ROOT, SNAPSHOTS
from research_scope import LABEL, filter_snapshot


@pytest.mark.parametrize("snap", SNAPSHOTS)
def test_filter_counts(snap):
    raw = pd.read_csv(RAW / snap / "listings.csv.gz", dtype={"id": "string", "host_id": "string"}, low_memory=False)
    _, counts = filter_snapshot(raw, snap)
    table = pd.read_csv(ROOT / "reports/three_snapshot_filter_counts.csv")
    table = table[table.snapshot == snap].reset_index(drop=True)
    pd.testing.assert_frame_equal(counts, table, check_dtype=False)     # 每一步的 before、after、removed 都要相同


@pytest.mark.parametrize("snap", SNAPSHOTS)
def test_eligible_listings(snapshots, snap):
    df = snapshots[snap]
    parquet = pd.read_parquet(ROOT / f"data/processed/eligible_{snap}.parquet")
    assert set(df.id) == set(parquet.id.astype("string"))             # 和 repo 裡的 Parquet 是同一批 Listing
    assert df.id.is_unique
    assert (df[LABEL] > 0).all()
