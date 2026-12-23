# CQR Correction = 第 ceil((n+1)(1-α)) 小的 Conformity Score，α = 0.2
import math

import numpy as np
import pytest

from evaluation import evaluate_interval
from price_intervals import apply_cqr, cqr_correction, mondrian_delta


def conformity(bounds, y):
    return np.maximum(bounds[:, 0] - y, y - bounds[:, 1])


@pytest.mark.parametrize("n", [4, 5, 9, 10, 51, 168, 216, 999])
def test_order_statistic(n):
    rng = np.random.default_rng(n)
    bounds = np.sort(rng.normal(0, 1, (n, 2)), axis=1)
    y = rng.normal(0, 1, n)
    k = math.ceil((n + 1) * 0.8)
    assert cqr_correction(bounds, y) == np.sort(conformity(bounds, y))[k - 1]


def test_small_example():
    # 5 筆 Score 為 0.3、-0.1、0.5、0.0、0.2，k = ceil(6 × 0.8) = 5，所以取最大的 0.5
    bounds = np.array([[0.0, 1.0]] * 5)
    y = np.array([1.3, 0.1, -0.5, 1.0, 1.2])
    assert cqr_correction(bounds, y) == pytest.approx(0.5)


def test_too_few_listings():
    with pytest.raises(ValueError):                           # n = 3 時 k = 4 > n，算不出來
        cqr_correction(np.array([[0.0, 1.0]] * 3), np.zeros(3))


def test_coverage_guarantee():
    # Exchangeable Data 下，平均 Coverage 要介於 0.8 和 0.8 + 1/(n+1) 之間
    rng = np.random.default_rng(0)
    n, trials, hits = 99, 3000, 0
    for _ in range(trials):
        y_cal = rng.standard_t(3, n)
        y_new = rng.standard_t(3)
        base = np.tile([-0.5, 0.5], (n, 1))                   # 故意給一個很差的 Base Interval
        q = cqr_correction(base, y_cal)
        hits += (-0.5 - q <= y_new <= 0.5 + q)
    cov = hits / trials
    se = math.sqrt(0.8 * 0.2 / trials)
    assert 0.8 - 3 * se <= cov <= 0.8 + 1 / (n + 1) + 3 * se


def test_apply_cqr():
    bounds = np.array([[1.0, 3.0]] * 3)
    out = apply_cqr(bounds, np.array([0.5, -0.5, -2.0]))     # 加寬、縮窄、縮到超過一半時變成 Midpoint
    np.testing.assert_allclose(out, [[0.5, 3.5], [1.5, 2.5], [2.0, 2.0]])


def test_mondrian_small_group():
    rng = np.random.default_rng(1)
    bounds = np.sort(rng.normal(0, 1, (70, 2)), axis=1)
    y = rng.normal(0, 1, 70)
    groups = np.array(["big"] * 60 + ["small"] * 10)
    delta, used = mondrian_delta(bounds, y, groups, np.array(["big", "small", "unseen"]))
    assert delta[0] == cqr_correction(bounds[:60], y[:60])   # >= 30 筆的 Group 用自己的 Correction
    assert delta[1] == delta[2] == cqr_correction(bounds, y) # 太小或沒出現過的 Group 用 Overall
    assert used["small"] == (10, None)


def test_boundary_counts_as_covered():
    r = evaluate_interval([1.0, 2.0, 3.0, 4.0], [1.0] * 4, [3.0] * 4)   # 剛好在邊界上也算 Covered
    assert r["Coverage"] == 0.75
