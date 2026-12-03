import math

import numpy as np
import pandas as pd
import pytest

from minespot.scoring import (curve, evaluate, halo_radius, match_frame, recall_at_fppi, threshold_for_fppi,
                              threshold_grid)


def _items(rows, frame="f"):
    df = pd.DataFrame(rows, columns=["x1", "y1", "x2", "y2", "category"])
    df["frame_id"] = frame
    df["cx"], df["cy"] = (df.x1 + df.x2) / 2, (df.y1 + df.y2) / 2
    return df


def _flags(rows, frame="f"):
    return pd.DataFrame(rows, columns=["x", "y", "score"]).assign(frame_id=frame)


def test_halo_radius():
    it = _items([(0, 0, 6, 8, "AP"), (0, 0, 60, 80, "AT")])
    assert halo_radius(it, 10).tolist() == [10.0, 75.0]                 # 1.5 x half-diagonal (5 and 50)


def test_match_frame_by_hand():
    it = _items([(6, 6, 14, 14, "AP"), (46, 6, 54, 14, "AT"), (86, 86, 94, 94, "AT")])
    fl = _flags([(12, 11, 0.8), (11, 10, 0.9), (52, 12, 0.7), (70, 70, 0.6)])
    hit, false = match_frame(fl, it, min_px=4)
    assert hit.tolist() == [True, True, False] and false == 2           # the second flag on A is false


def test_one_flag_two_items_counts_one_hit():
    it = _items([(0, 0, 10, 10, "AP"), (4, 0, 14, 10, "AP")])           # centres (5, 5) and (9, 5)
    hit, false = match_frame(_flags([(8, 5, 0.9)]), it, min_px=4)
    assert hit.tolist() == [False, True] and false == 0                 # the nearer item only


def test_score_empty_frames_and_sets():
    frames = pd.DataFrame({"frame_id": ["f", "g", "h"]})
    it = pd.concat([_items([(6, 6, 14, 14, "AP")], "f"), _items([(6, 6, 14, 14, "AT")], "g")])
    ev = evaluate(_flags([], "f"), it, frames, 4)
    assert ev.frame_id.tolist() == ["f", "g", "h"]
    assert ev[["frames", "items", "hits", "false_flags"]].sum().tolist() == [3, 2, 0, 0]
    assert ev[["items_AP", "hits_AP", "items_AT"]].iloc[0].tolist() == [1, 0, 0]
    ev2 = evaluate(_flags([(10, 10, 0.9), (30, 30, 0.5)], "h"), it, frames, 4)
    assert ev2.false_flags.tolist() == [0, 0, 2]
    none = evaluate(_flags([], "f"), it.iloc[:0], frames.iloc[:0], 4)
    assert none.empty and {"frame_id", "items", "hits", "false_flags"} <= set(none.columns)
    c = curve(lambda t: _flags([], "f"), [0.5], it.iloc[:0], frames, 4)
    assert math.isnan(c.recall.iloc[0]) and math.isnan(recall_at_fppi(c, 1.0))


def test_curve_monotone_in_threshold():
    rng = np.random.default_rng(0)
    frames = pd.DataFrame({"frame_id": [f"f{i}" for i in range(20)]})
    it = pd.concat([_items([(x, y, x + 10, y + 10, "AP") for x, y in rng.uniform(0, 500, (5, 2))], f"f{i}")
                    for i in range(20)])
    fl = pd.concat([pd.DataFrame({"x": it.cx + rng.normal(0, 3, len(it)), "y": it.cy, "score": rng.uniform(0, 1, len(it)),
                                  "frame_id": it.frame_id}),
                    pd.DataFrame({"x": rng.uniform(0, 500, 60), "y": rng.uniform(0, 500, 60),
                                  "score": rng.uniform(0, 1, 60), "frame_id": rng.choice(frames.frame_id, 60)})])
    ts = np.linspace(0, 1, 21)
    c = curve(lambda t: fl[fl.score >= t], ts, it, frames, 8)
    assert list(c.columns) == ["threshold", "recall", "fppi"] and c.threshold.tolist() == ts.tolist()
    assert (np.diff(c.recall) <= 1e-12).all() and (np.diff(c.fppi) <= 1e-12).all()
    assert c.recall.iloc[0] > 0.9 and c.recall.iloc[-1] < 0.1


def test_threshold_for_fppi_meets_target():
    c = pd.DataFrame({"threshold": [0.1, 0.3, 0.5, 0.7, 0.9], "recall": [0.95, 0.9, 0.9, 0.6, 0.2],
                      "fppi": [3.0, 1.2, 0.8, 0.3, 0.0]})
    assert threshold_for_fppi(c, 1.0) == 0.5 and recall_at_fppi(c, 1.0) == 0.9
    assert threshold_for_fppi(c, 0.1) == 0.9 and recall_at_fppi(c, 0.1) == 0.2
    c2 = c.assign(fppi=c.fppi + 5)
    assert threshold_for_fppi(c2, 1.0) == math.inf and recall_at_fppi(c2, 1.0) == 0.0   # only "no flags" meets it


def test_threshold_grid_spans_scores():
    s = np.random.default_rng(1).uniform(0, 1, 10_000)
    g = threshold_grid(s, n=50)
    assert (np.diff(g) > 0).all() and g[0] <= s.min() and g[-1] > s.max() and len(g) <= 52
