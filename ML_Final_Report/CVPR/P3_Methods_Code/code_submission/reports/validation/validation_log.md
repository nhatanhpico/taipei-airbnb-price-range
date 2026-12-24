# Validation log

## 1. Recomputed metrics (seed 42)

`src/validate_predictions.py` vs `reports/metrics/<run>.csv`:

| Run | Rows compared | Mismatches | CQR with reviews |
|---|---:|---:|---|
| Mar → Jun | 70 | 0 | 859 / 1,033 (83.2%), width 2,924 TWD |
| Jun → Sep | 70 | 0 | 1,088 / 1,306 (83.3%), width 2,822 TWD |
| Sep pilot | 56 | 0 | 280 / 340 (82.4%), width 2,317 TWD |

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

The small differences are floating-point rounding.

## 4. Re-check of the final results

| Check | Result |
|---|---|
| macOS (Apple silicon), `uv sync`, 20 seeds, all three runs | Same listing and covered counts as `reports/metrics/`, max difference 2.6e-11 |
| `uv run pytest` | 53 passed (49 above + 4 in `tests/test_final_results.py`) |
| `uv run ruff check .` | passed |
| `src/final_results.py` refit check | All 3,920 per-seed metric rows reproduced (covered counts equal, widths within 1e-9) |
| `src/final_results.py` from an empty cache, run twice | Byte-identical tables and figures |
| Notebooks 01–04 executed with `jupyter nbconvert --execute` | All run |
| `src/preprocess_snapshots.py`, `src/plot_selected_eda.py` | Regenerated files identical to the tracked ones |
