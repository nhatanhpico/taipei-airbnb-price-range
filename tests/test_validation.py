# 用 validate_predictions.py 檢查三個 Run，Predictions File 要先用 README §2 第 4 步產生，沒有的話就 Skip
import contextlib
import io
from argparse import Namespace

import pytest

import validate_predictions
from conftest import RAW, ROOT

RUNS = {"mar_jun": ("2026-03-31", "2026-06-30"),
        "jun_sep": ("2026-06-30", "2026-09-28"),
        "pilot": ("2026-09-28", None)}


@pytest.mark.parametrize("run", RUNS)
def test_recomputed_metrics(run):
    pred = ROOT / f"data/processed/{run}_predictions.csv"
    if not pred.exists():
        pytest.skip(pred.name + " 尚未產生")
    train, test = RUNS[run]
    args = Namespace(train=train, test=test, raw_root=RAW, predictions=pred,
                     metrics=ROOT / f"reports/metrics/{run}.csv", report=None)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = validate_predictions.run(args)
    assert code == 0, out.getvalue()
