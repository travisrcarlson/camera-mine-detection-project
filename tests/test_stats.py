import numpy as np
import pandas as pd

from minespot.stats import bootstrap_rate, paired_bootstrap_diff, seed_summary


def _frames(seed=0, n=60):
    rng = np.random.default_rng(seed)
    items = rng.integers(1, 15, n)
    return pd.DataFrame({"frame_id": [f"f{i}" for i in range(n)], "group": [f"g{i // 3}" for i in range(n)],
                         "items": items, "hits": rng.binomial(items, 0.7), "frames": 1,
                         "false_flags": rng.poisson(0.5, n)})


def test_bootstrap_contains_estimate_and_is_reproducible():
    df = _frames()
    est, lo, hi = bootstrap_rate(df, "hits", "items", B=500, seed=0)
    assert est == df.hits.sum() / df["items"].sum() and lo <= est <= hi and hi - lo < 0.2
    assert bootstrap_rate(df, "hits", "items", B=500, seed=0) == (est, lo, hi)
    assert bootstrap_rate(df, "hits", "items", B=500, seed=1) != (est, lo, hi)
    fp = bootstrap_rate(df, "false_flags", "frames", B=500, seed=0)
    assert fp[0] == df.false_flags.mean()


def test_paired_diff_zero_for_identical():
    df = _frames()
    assert paired_bootstrap_diff(df, df, "group", "hits", "items", B=300, seed=0) == (0.0, 0.0, 0.0)
    better = df.assign(hits=df["items"])
    est, lo, hi = paired_bootstrap_diff(better, df, "group", "hits", "items", B=300, seed=0)
    assert est > 0 and 0 < lo <= est <= hi


def test_seed_summary():
    assert seed_summary([0.5, 0.7, 0.6]) == {"mean": 0.6, "min": 0.5, "max": 0.7}
