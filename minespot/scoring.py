"""One measure for both systems: point flags against items, with a halo around each item.

Every detection is a point flag (a box's centre or a flag's centre). Flags are taken in falling
order of score; each goes to the nearest item not yet found whose halo it falls in, so an item
counts once and every other flag is a false flag. The halo is 1.5 times the item box's
half-diagonal, and never less than ``min_px`` (the dataset's tile stride), fixed before results.
Recall is found items over items; FPPI is false flags per image.
"""
import math

import numpy as np
import pandas as pd

EVAL_COLUMNS = ["frame_id", "frames", "items", "hits", "false_flags"]


def halo_radius(items: pd.DataFrame, min_px: float) -> np.ndarray:
    half_diag = np.hypot(items.x2.to_numpy(float) - items.x1.to_numpy(float),
                         items.y2.to_numpy(float) - items.y1.to_numpy(float)) / 2
    return np.maximum(1.5 * half_diag, float(min_px))


def _centres(items: pd.DataFrame):
    if "cx" in items and "cy" in items:
        return items.cx.to_numpy(float), items.cy.to_numpy(float)
    return (items.x1.to_numpy(float) + items.x2.to_numpy(float)) / 2, (items.y1.to_numpy(float) + items.y2.to_numpy(float)) / 2


def _match(fx, fy, fs, cx, cy, r):
    """(hit per item, false flags, hit per flag in the flags' own order)."""
    hit, flag_hit = np.zeros(len(cx), dtype=bool), np.zeros(len(fx), dtype=bool)
    if len(fx) == 0:
        return hit, 0, flag_hit
    if len(cx) == 0:
        return hit, len(fx), flag_hit
    order = np.argsort(-np.asarray(fs, float), kind="stable")
    d = np.hypot(fx[order][:, None] - cx[None, :], fy[order][:, None] - cy[None, :])
    within, false = d <= r[None, :], 0
    for k in range(len(order)):
        cand = np.flatnonzero(within[k] & ~hit)
        if len(cand):
            hit[cand[np.argmin(d[k, cand])]] = True
            flag_hit[order[k]] = True
        else:
            false += 1
    return hit, false, flag_hit


def match_frame(flags: pd.DataFrame, items: pd.DataFrame, min_px: float):
    """(hit per item, number of false flags) for one frame."""
    cx, cy = _centres(items)
    hit, false, _ = _match(flags.x.to_numpy(float), flags.y.to_numpy(float), flags.score.to_numpy(float), cx, cy,
                           halo_radius(items, min_px))
    return hit, false


class _Truth:
    """Items of each frame as arrays, prepared once for many sets of flags."""

    def __init__(self, items: pd.DataFrame, frames: pd.DataFrame, min_px: float):
        self.frame_ids = frames.frame_id.tolist()
        self.cats = sorted(items.category.unique()) if "category" in items and len(items) else []
        self.by_frame = {}
        for fid, g in items.groupby("frame_id", sort=False):
            cx, cy = _centres(g)
            cat = g.category.to_numpy() if "category" in g else np.array([], dtype=object)
            self.by_frame[fid] = (cx, cy, halo_radius(g, min_px), cat)
        self.empty = (np.empty(0), np.empty(0), np.empty(0), np.array([], dtype=object))

    def evaluate(self, flags: pd.DataFrame) -> pd.DataFrame:
        groups = {fid: g for fid, g in flags.groupby("frame_id", sort=False)} if len(flags) else {}
        rows = []
        for fid in self.frame_ids:
            cx, cy, r, cat = self.by_frame.get(fid, self.empty)
            g = groups.get(fid)
            if g is None:
                hit, false = np.zeros(len(cx), dtype=bool), 0
            else:
                hit, false, _ = _match(g.x.to_numpy(float), g.y.to_numpy(float), g.score.to_numpy(float), cx, cy, r)
            row = {"frame_id": fid, "frames": 1, "items": len(cx), "hits": int(hit.sum()), "false_flags": int(false)}
            for c in self.cats:
                m = cat == c
                row[f"items_{c}"], row[f"hits_{c}"] = int(m.sum()), int(hit[m].sum())
            rows.append(row)
        cols = EVAL_COLUMNS + [f"{k}_{c}" for c in self.cats for k in ("items", "hits")]
        return pd.DataFrame(rows, columns=cols)


def evaluate(flags: pd.DataFrame, items: pd.DataFrame, frames: pd.DataFrame, min_px: float) -> pd.DataFrame:
    """Per frame of ``frames``: frames (1), items, hits, false_flags, and items_<category>, hits_<category>."""
    return _Truth(items, frames, min_px).evaluate(flags)


def flag_outcomes(flags: pd.DataFrame, items: pd.DataFrame, frames: pd.DataFrame, min_px: float) -> pd.DataFrame:
    """A copy of ``flags`` with ``hit``: whether each flag found an item under the same matching."""
    truth, out = _Truth(items, frames, min_px), flags.copy()
    out["hit"] = False
    for fid, g in flags.groupby("frame_id", sort=False):
        cx, cy, r, _ = truth.by_frame.get(fid, truth.empty)
        _, _, flag_hit = _match(g.x.to_numpy(float), g.y.to_numpy(float), g.score.to_numpy(float), cx, cy, r)
        out.loc[g.index, "hit"] = flag_hit
    out["hit"] = out["hit"].astype(bool)
    return out


def curve(flag_fn, thresholds, items: pd.DataFrame, frames: pd.DataFrame, min_px: float) -> pd.DataFrame:
    """Recall and false flags per image at each threshold; ``flag_fn(t)`` returns the flags at t."""
    truth, rows = _Truth(items, frames, min_px), []
    for t in thresholds:
        ev = truth.evaluate(flag_fn(t))
        n_items = ev["items"].sum()
        rows.append({"threshold": float(t), "recall": ev.hits.sum() / n_items if n_items else float("nan"),
                     "fppi": ev.false_flags.sum() / len(ev) if len(ev) else float("nan")})
    return pd.DataFrame(rows, columns=["threshold", "recall", "fppi"])


def recall_at_fppi(curve_df: pd.DataFrame, target: float) -> float:
    """Highest recall with FPPI at or below ``target``; 0 if only "no flags" meets it; NaN with no items."""
    if curve_df.recall.isna().all():
        return float("nan")
    ok = curve_df[curve_df.fppi <= target]
    return float(ok.recall.max()) if len(ok) else 0.0


def threshold_for_fppi(curve_df: pd.DataFrame, target: float) -> float:
    """The threshold with the highest recall at FPPI <= target (then lower FPPI, then higher threshold);
    infinity, meaning no flags, when no threshold meets the target."""
    ok = curve_df[(curve_df.fppi <= target) & curve_df.recall.notna()]
    if ok.empty:
        return math.inf
    best = ok.sort_values(["recall", "fppi", "threshold"], ascending=[False, True, False]).iloc[0]
    return float(best.threshold)


def grid_top(n_items: int, n_frames: int, max_fppi: float = 10.0, margin: float = 1.5) -> int:
    """How many of the highest scores a threshold grid must cover to reach ``max_fppi`` false flags per
    image: every item found plus max_fppi false flags per frame, with a margin."""
    return int(np.ceil(margin * (n_items + max_fppi * n_frames)))


def threshold_grid(scores, n: int = 200, top: int | None = None) -> np.ndarray:
    """Up to n + 1 increasing thresholds at the quantiles of the ``top`` highest scores (all scores when
    None), ending above the highest score. Quantiles of all scores waste the grid where most scores are
    low (YOLO26's boxes at a 0.001 floor; tiles of whole frames) and cannot reach 1 false flag per image."""
    s = np.asarray(scores, float)
    if top is not None and top < len(s):
        s = np.partition(s, len(s) - top)[len(s) - top:]
    q = np.unique(np.quantile(s, np.linspace(0, 1, n)))
    return np.append(q, np.nextafter(s.max(), np.inf))


def refine_top(scores, grid, n_top: int = 80, n_region: int = 120, from_step: int = 4) -> np.ndarray:
    """``grid`` with thresholds added among the highest scores: every distinct value of the ``n_top``
    highest scores and ``n_region`` quantiles of the scores at or above the grid's ``from_step``-th highest
    threshold. A cap of a few false stops per 1,000 frames is met there, between steps that a quantile grid
    of all scores leaves far apart (notebook 07's first run: from the 873rd-highest validation tile to the
    highest)."""
    g = np.asarray(grid, float)
    s = np.asarray(scores, float)
    if not len(s) or not len(g):
        return g
    region = s[s >= g[max(len(g) - from_step, 0)]]
    parts = [g, np.sort(s)[::-1][:n_top]]
    if len(region):
        parts.append(np.quantile(region, np.linspace(0, 1, n_region)))
    return np.unique(np.concatenate(parts))
