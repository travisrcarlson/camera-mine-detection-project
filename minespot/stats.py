"""Uncertainty as in P2 and P4: resampling whole groups (frames or sequences), and seed ranges."""
import math

import numpy as np
import pandas as pd


def _rates(num: np.ndarray, den: np.ndarray, idx: np.ndarray) -> np.ndarray:
    n, d = num[idx].sum(axis=1), den[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, n / np.where(d > 0, d, 1), np.nan)


def bootstrap_rate(per_group: pd.DataFrame, num: str, den: str, B: int = 2000, seed: int = 0):
    """(estimate, 2.5th, 97.5th percentile) of sum(num) / sum(den), resampling the rows (groups)."""
    nums, dens = per_group[num].to_numpy(float), per_group[den].to_numpy(float)
    est = float(per_group[num].sum() / per_group[den].sum()) if per_group[den].sum() else float("nan")
    idx = np.random.default_rng(seed).integers(0, len(nums), (B, len(nums)))
    lo, hi = np.nanpercentile(_rates(nums, dens, idx), [2.5, 97.5])
    return est, float(lo), float(hi)


def paired_bootstrap_diff(a: pd.DataFrame, b: pd.DataFrame, group: str, num: str, den: str,
                          B: int = 2000, seed: int = 0):
    """(estimate, 2.5th, 97.5th percentile) of rate(a) - rate(b), resampling the same groups for both."""
    ga, gb = a.groupby(group)[[num, den]].sum(), b.groupby(group)[[num, den]].sum()
    if set(ga.index) != set(gb.index):
        raise ValueError("the two systems were scored on different groups")
    gb = gb.loc[ga.index]
    na, da, nb, db = (x.to_numpy(float) for x in (ga[num], ga[den], gb[num], gb[den]))
    est = float(na.sum() / da.sum() - nb.sum() / db.sum())
    idx = np.random.default_rng(seed).integers(0, len(na), (B, len(na)))
    lo, hi = np.nanpercentile(_rates(na, da, idx) - _rates(nb, db, idx), [2.5, 97.5])
    return est, float(lo), float(hi)


def seed_summary(values) -> dict:
    v = [float(x) for x in values]
    return {"mean": math.fsum(v) / len(v), "min": min(v), "max": max(v)}
