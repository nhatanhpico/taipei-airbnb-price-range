# Checks for the confidence intervals and the refit check in src/final_results.py
import numpy as np
import pandas as pd
import pytest

import final_results


def hits_frame(rng, n_hosts=40, per_host=3, seeds=20, p=0.8):
    rows = [{"seed": s, "host_id": h, "hit": rng.random() < p}
            for s in range(seeds) for h in range(n_hosts) for _ in range(per_host)]
    return pd.DataFrame(rows)


def test_all_covered_gives_degenerate_ci():
    sub = hits_frame(np.random.default_rng(0), p=1.0)
    assert list(final_results.bootstrap_ci(sub, np.random.default_rng(1))) == [1.0, 1.0]


def test_ci_contains_mean_and_reflects_sample_size():
    rng = np.random.default_rng(2)
    small, large = hits_frame(rng, n_hosts=15), hits_frame(rng, n_hosts=300)
    widths = []
    for sub in (small, large):
        mean = sub.groupby("seed").hit.mean().mean()
        lo, hi = final_results.bootstrap_ci(sub, np.random.default_rng(3))
        assert lo <= mean <= hi
        widths.append(hi - lo)
    assert widths[1] < widths[0]


def test_host_clustering_widens_the_ci():
    # Same listing count, but each host's listings share one outcome: the CI must be wider.
    rng = np.random.default_rng(4)
    independent = hits_frame(rng, n_hosts=200, per_host=5)
    clustered = independent.copy()
    clustered["hit"] = clustered.groupby(["seed", "host_id"]).hit.transform("first")
    width = [np.diff(final_results.bootstrap_ci(sub, np.random.default_rng(5)))[0]
             for sub in (independent, clustered)]
    assert width[1] > 1.5 * width[0]


def test_refit_check_rejects_a_changed_count(tmp_path, monkeypatch):
    groups = {"overall": "all", "district": "a", "price_band": "middle", "returning": "new host"}
    saved = pd.DataFrame({
        "seed": 42, "model": "CQR with reviews", "grouping": list(groups), "subgroup": list(groups.values()),
        "listings": 2, "covered": 2, "coverage": 1.0, "mean_width_twd": 100.0, "mean_score_twd": 100.0,
    })
    (tmp_path / "reports/metrics").mkdir(parents=True)
    saved.to_csv(tmp_path / "reports/metrics/toy.csv", index=False)
    monkeypatch.setattr(final_results, "ROOT", tmp_path)
    hits = pd.DataFrame({"seed": 42, "model": "CQR with reviews", "district": "a", "price_band": "middle",
                         "returning": "new host", "hit": [True, True], "width": [100.0, 100.0]})
    final_results.check_against_metrics("toy", hits)  # matches: no error
    hits.loc[0, "hit"] = False
    with pytest.raises(RuntimeError):
        final_results.check_against_metrics("toy", hits)
