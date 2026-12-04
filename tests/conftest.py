# 三個 Snapshot 只讀一次，給所有 Test 共用
import contextlib
import io
from pathlib import Path

import pytest

from research_scope import load_snapshot

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SNAPSHOTS = ["2026-03-31", "2026-06-30", "2026-09-28"]


@pytest.fixture(scope="session")
def snapshots():
    with contextlib.redirect_stdout(io.StringIO()):          # 不印每一步 Filter 的筆數
        return {s: load_snapshot(RAW, s) for s in SNAPSHOTS}
