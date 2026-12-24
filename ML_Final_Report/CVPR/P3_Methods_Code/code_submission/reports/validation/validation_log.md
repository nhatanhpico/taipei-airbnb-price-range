# Validation log (Dec 4)

Branch checked: `feature/model-backtests` (`d534325`) + validation changes.

## 1. Recomputed metrics (seed 42)

`src/validate_predictions.py` vs `reports/metrics/<run>.csv`:

| Run | Rows compared | Mismatches | CQR with reviews |
|---|---:|---:|---|
| Mar → Jun | 70 | 0 | 859 / 1,033 (83.2%), width 2,924 TWD |
| Jun → Sep | 70 | 0 | 1,088 / 1,306 (83.3%), width 2,822 TWD |
| Sep pilot | 56 | 0 | 280 / 340 (82.4%), width 2,317 TWD |

- Pilot still gives 280 / 340 and 2,317 TWD.
- fit and cal have no common host. In the pilot, test hosts are also not in fit or cal.
- The predictions file has exactly the rebuilt test listings, and the `returning` labels match a recount.
- Both sets of numbers are in `<run>_check.csv`.

## 2. pytest and ruff

- `uv run pytest`: 49 passed
- `uv run ruff check .`: passed

I also broke `price_intervals.py` on purpose in three ways, and the tests failed each time:
- added `price_quote_total_price` as a feature
- split by listing instead of host
- used ⌈n·0.8⌉ instead of ⌈(n+1)·0.8⌉ for the CQR rank

## 3. Clean reruns (20 seeds, all three runs)

| Machine | Result vs `reports/metrics/` |
|---|---|
| Linux, fresh clone + `uv sync` | same listings and covered counts, max difference 7.3e-12 |
| Windows 11, fresh clone + `uv sync` (PowerShell) | same listings and covered counts, max difference 7.3e-12 |

The small differences are floating-point rounding. I did not test macOS or Colab.

## 4. Code changes

- `pyproject.toml`: added `pytest` and `ruff` to dev; ruff rules E, F, W, I, B (no E501)
- `src/price_intervals.py`: import order, two closures now bind their loop variable (ruff B023), `zip(strict=True)`. Results do not change, the numbers above were run after these edits.
- `src/research_scope.py`: `zip(strict=True)`
- `src/plot_selected_eda.py`: removed two unused imports

## 5. Notes for the report

- Many backtest test listings were already in the training snapshot: 390 / 1,033 in June and 730 / 1,306 in September. They are covered more often than listings of new hosts.
- Zhongzheng and Datong only have 11–18 calibration listings, so district Mondrian CQR always uses the overall correction there.
