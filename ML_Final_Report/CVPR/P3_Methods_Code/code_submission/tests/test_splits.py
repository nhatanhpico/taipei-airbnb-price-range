# 檢查 fit、cal、test 沒有共同 Host
# 把 quantile_bounds 換成假的 Function，只記錄 run_once 傳進去的三個 Partition，不用真的訓練 LightGBM
import numpy as np
import pytest

import price_intervals
from research_scope import LABEL

SEEDS = [42, 43, 44, 45, 46]


@pytest.fixture
def parts(monkeypatch):
    calls = []

    def fake_bounds(p, with_reviews, seed):
        calls.append(p)                                       # p = (fit, cal, test)
        rng = np.random.default_rng(seed)
        return [np.sort(rng.normal(8, 0.3, (len(x), 2)), axis=1) for x in p[1:]]   # 回傳 cal、test 的假 Log Bounds

    monkeypatch.setattr(price_intervals, "quantile_bounds", fake_bounds)
    return calls


@pytest.mark.parametrize("seed", SEEDS)
def test_pilot_hosts(snapshots, parts, seed):
    snap = snapshots["2026-09-28"]
    _, test, _, train = price_intervals.run_once(snap, None, seed)
    for fit, cal, t in parts:
        assert t is test
        assert not set(fit.host_id) & set(cal.host_id)
        assert not set(fit.host_id) & set(test.host_id)
        assert not set(cal.host_id) & set(test.host_id)
    assert set(train.id) | set(test.id) == set(snap.id)      # 每個 Listing 只會在 train 或 test 其中一邊
    assert not set(train.id) & set(test.id)


@pytest.mark.parametrize("train_snap, test_snap", [("2026-03-31", "2026-06-30"), ("2026-06-30", "2026-09-28")])
@pytest.mark.parametrize("seed", SEEDS)
def test_backtest_hosts(snapshots, parts, train_snap, test_snap, seed):
    train = snapshots[train_snap]
    _, test, _, _ = price_intervals.run_once(train, snapshots[test_snap], seed)
    assert test is snapshots[test_snap]                       # Backtest 的 Test 是整個下一季
    for fit, cal, _ in parts:
        assert not set(fit.host_id) & set(cal.host_id)
        assert (set(fit.id) | set(cal.id)) <= set(train.id)  # fit、cal 都只來自較早的 Snapshot


@pytest.mark.parametrize("seed", SEEDS)
def test_trimming_only_on_fit(snapshots, parts, seed):
    snap = snapshots["2026-09-28"]
    price_intervals.run_once(snap, None, seed)
    fit, cal, test = parts[0]
    train = snap[~snap.id.isin(test.id)]
    fit_all = train[~train.host_id.isin(cal.host_id)]        # Trimming 之前的 fit
    lo, hi = fit_all[LABEL].quantile([0.005, 0.995])
    assert fit[LABEL].between(lo, hi).all()
    assert len(fit) < len(fit_all)                            # fit 有被 Trim
    assert len(fit_all) + len(cal) + len(test) == len(snap)  # cal、test 沒有被 Trim
