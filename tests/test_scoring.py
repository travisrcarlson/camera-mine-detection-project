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


def test_threshold_grid_resolves_the_top_scores():
    # 300 low-confidence boxes per frame at the 0.001 floor (as YOLO26 exports) and one item per frame,
    # found with a high confidence 90% of the time: the grid must reach the 1 false-flag point.
    from minespot.scoring import grid_top
    from minespot.yolo_io import boxes_to_flags
    rng = np.random.default_rng(0)
    nf = 800
    frames = pd.DataFrame({"frame_id": [f"f{i}" for i in range(nf)]})
    cx, cy = rng.uniform(100, 1300, nf), rng.uniform(100, 1800, nf)
    items = pd.DataFrame({"frame_id": frames.frame_id, "x1": cx - 80, "y1": cy - 80, "x2": cx + 80, "y2": cy + 80,
                          "category": "PFM-1", "cx": cx, "cy": cy})
    found = rng.random(nf) < 0.9
    good = pd.DataFrame({"frame_id": frames.frame_id[found], "x1": cx[found] - 80, "y1": cy[found] - 80,
                         "x2": cx[found] + 80, "y2": cy[found] + 80, "conf": rng.uniform(0.4, 0.95, found.sum())})
    bx, by = rng.uniform(0, 1300, (nf, 300)), rng.uniform(0, 1800, (nf, 300))
    low = pd.DataFrame({"frame_id": np.repeat(frames.frame_id.to_numpy(), 300), "x1": bx.ravel(), "y1": by.ravel(),
                        "x2": bx.ravel() + 60, "y2": by.ravel() + 60,
                        "conf": np.minimum(0.001 + rng.exponential(0.01, nf * 300), 0.3)})
    preds = pd.concat([good, low], ignore_index=True)
    top = grid_top(len(items), len(frames))
    assert top == int(np.ceil(1.5 * (len(items) + 10 * len(frames))))
    g = threshold_grid(preds.conf, 40, top=top)
    assert (np.diff(g) > 0).all() and g[-1] > preds.conf.max() and len(g) <= 41
    assert g[0] >= np.sort(preds.conf.to_numpy())[-top]                      # all within the top scores
    c = curve(lambda t: boxes_to_flags(preds, t), g, items, frames, 176)
    assert recall_at_fppi(c, 1.0) >= 0.85
    assert len(threshold_grid(preds.conf, 40, top=10 ** 9)) <= 41            # a top above the count is all scores


def test_refine_top_adds_the_highest_scores_to_a_coarse_grid():
    # A coarse grid that jumps from 0.9 to the highest score (0.99). The refined grid keeps every coarse
    # threshold and adds the three highest scores and the three quantiles (0, 0.5, 1) of the scores at or
    # above the grid's fourth-highest step, 0.5: their median is 0.85 (0.8 and 0.9 averaged).
    from minespot.scoring import refine_top
    s = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99]
    above = np.nextafter(0.99, np.inf)
    r = refine_top(s, np.array([0.1, 0.5, 0.9, 0.99, above]), n_top=3, n_region=3)
    assert r.tolist() == pytest.approx([0.1, 0.5, 0.85, 0.9, 0.95, 0.97, 0.99, above], abs=1e-12)


def test_refine_top_on_a_grid_shorter_than_its_step():
    # Scores tied at the top (the drone-trained CNN gives exactly 1.0 to many SULAND tiles) can leave a
    # grid of two thresholds; refining it must not fail, and adds nothing new.
    from minespot.scoring import refine_top
    above = np.nextafter(1.0, np.inf)
    assert refine_top([1.0, 1.0, 1.0], np.array([1.0, above])).tolist() == [1.0, above]
