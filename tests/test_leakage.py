# Label、Leak、ID 欄位都不能進 LightGBM 的 Feature
import numpy as np
import pandas as pd
import pytest

import price_intervals
from conftest import ROOT
from research_scope import LABEL

DICT = pd.read_csv(ROOT / "data/data_dictionary.csv", encoding="utf-8-sig")
PRICE_COLS = sorted(DICT.loc[DICT.role.isin(["label", "leak"]), "column"])   # Data Dictionary 標為 label 或 leak 的欄位
NOT_ALLOWED = set(PRICE_COLS) | {"id", "host_id", "price_quote_checkin_date", "price_quote_checkout_date",
                                 "listing_url", "host_url", "scrape_id"}


@pytest.fixture(scope="module")
def parts(snapshots):
    train, test = price_intervals.split_hosts(snapshots["2026-09-28"], 42)
    fit, cal = price_intervals.split_hosts(train, 42)
    return fit, cal, test


def test_leak_list():
    assert {"price", "price_quote_total_price", "price_quote_raw", "estimated_revenue_l365d", LABEL} <= set(PRICE_COLS)


@pytest.mark.parametrize("with_reviews", [True, False])
def test_feature_names(parts, with_reviews):
    for x in price_intervals.feature_frames(parts, with_reviews):
        assert not NOT_ALLOWED & set(x.columns)
        assert not any(c.startswith("price") for c in x.columns)


@pytest.mark.parametrize("with_reviews", [True, False])
def test_features_ignore_price(parts, with_reviews):
    # 把所有 Price 相關欄位打亂，Feature 應該完全不變
    rng = np.random.default_rng(7)
    shuffled = []
    for df in parts:
        df = df.copy()
        for c in PRICE_COLS:
            if c in df:
                df[c] = rng.permutation(df[c].to_numpy())
        shuffled.append(df)
    before = price_intervals.feature_frames(parts, with_reviews)
    after = price_intervals.feature_frames(shuffled, with_reviews)
    for a, b in zip(before, after, strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_encoding_from_fit_only(parts):
    # Amenity 字彙和 Category Level 只能從 fit 學，test 出現新的值不能變成新欄位
    fit, cal, test = parts
    test = test.assign(amenities='["Only In Test"]', property_type="Unseen type")
    x_fit, _, x_test = price_intervals.feature_frames((fit, cal, test), True)
    assert list(x_fit.columns) == list(x_test.columns)
    assert x_test.property_type.isna().all()                 # 沒看過的 Category 變成 Missing
