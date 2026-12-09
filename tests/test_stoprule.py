import math

import pandas as pd
import pytest

from minespot.vehicle.stoprule import choose_operating_point, encounters, stop_events, vehicle_metrics

CELL = 100


def _frames(indices, video="v1"):
    return pd.DataFrame({"frame_id": [f"{video}-{i}" for i in indices], "video": video, "index": list(indices),
                         "width": 600, "height": 400})


def _flags(rows, video="v1"):                      # rows: (index, x, y, score)
    return pd.DataFrame([{"frame_id": f"{video}-{i}", "x": x, "y": y, "score": s} for i, x, y, s in rows],
                        columns=["frame_id", "x", "y", "score"])


def test_stop_after_k_hits():
    frames = _frames(range(1, 11))
    s = stop_events(_flags([(3, 50, 50, 0.9), (4, 52, 50, 0.9), (5, 55, 52, 0.9)]), frames, CELL, 0.5, k=3, n=4)
    assert list(s.columns) == ["video", "index", "frame_id", "cell_row", "cell_col", "score"]
    assert s[["index", "cell_row", "cell_col"]].values.tolist() == [[5, 0, 0]]
    assert stop_events(_flags([(3, 50, 50, 0.9), (5, 50, 50, 0.9), (6, 50, 50, 0.9)]), frames, CELL, 0.5, 3, 4)["index"].tolist() == [6]
    assert stop_events(_flags([(3, 50, 50, 0.4), (4, 50, 50, 0.4), (5, 50, 50, 0.4)]), frames, CELL, 0.5, 3, 4).empty
    moving = _flags([(1, 95, 50, 0.9), (2, 105, 50, 0.9)])                  # crosses into the next cell
    assert stop_events(moving, frames, CELL, 0.5, 2, 2)[["index", "cell_col"]].values.tolist() == [[2, 1]]


def test_one_stop_per_cell_per_window():
    frames = _frames(range(1, 11))
    s = stop_events(_flags([(i, 50, 50, 0.9) for i in range(1, 11)]), frames, CELL, 0.5, k=2, n=3)
    assert s["index"].tolist() == [2, 5, 8]
    two = _flags([(i, 50, 50, 0.9) for i in range(1, 4)] + [(i, 450, 350, 0.8) for i in range(1, 4)])
    assert len(stop_events(two, frames, CELL, 0.5, 2, 3)) == 2              # two cells apart: one stop each


def test_stop_rule_uses_frame_index():
    frames = _frames([1, 2, 10, 11])
    s = stop_events(_flags([(1, 50, 50, 0.9), (2, 50, 50, 0.9), (10, 50, 50, 0.9)]), frames, CELL, 0.5, k=3, n=3)
    assert s.empty                                                          # 1 and 2 are not among the last 3 frames of 10
    other = pd.concat([frames, _frames([1, 2, 3], "v2")])
    s2 = stop_events(pd.concat([_flags([(1, 50, 50, 0.9)]), _flags([(2, 50, 50, 0.9), (3, 50, 50, 0.9)], "v2")]),
                     other, CELL, 0.5, k=2, n=3)
    assert s2[["video", "index"]].values.tolist() == [["v2", 3]]            # videos never mix


def test_encounters_join_short_gaps():
    frames = _frames(range(1, 15))
    items = pd.DataFrame({"frame_id": [f"v1-{i}" for i in (3, 4, 6, 10, 11)], "cx": 50.0, "cy": 50.0})
    e = encounters(items, frames, gap=2)
    assert e[["video", "start", "end"]].values.tolist() == [["v1", 3, 6], ["v1", 10, 11]]


def test_false_stop_counted_without_item():
    frames = _frames(range(1, 21))
    items = pd.DataFrame({"frame_id": [f"v1-{i}" for i in range(3, 9)], "cx": 50.0, "cy": 50.0})
    flags = _flags([(i, 52, 50, 0.9) for i in (4, 5)] + [(i, 450, 350, 0.9) for i in (14, 15)])
    stops = stop_events(flags, frames, CELL, 0.5, k=2, n=3)
    m = vehicle_metrics(stops, encounters(items, frames), items, frames, CELL)
    assert (m["stops"], m["false_stops"], m["encounters"], m["detected"]) == (2, 1, 1, 1)
    assert m["pd"] == 1.0 and m["false_per_1000"] == pytest.approx(1000 / 20)
    assert m["warning_frames_median"] == 3                                  # first stop at 5, item seen until 8


def test_operating_point_respects_false_stop_cap():
    frames = _frames(range(1, 1001))
    items = pd.DataFrame({"frame_id": [f"v1-{i}" for i in range(100, 106)], "cx": 50.0, "cy": 50.0})
    item_flags = [(i, 50, 50, 0.6) for i in range(100, 106)]                # the item scores 0.6
    noise = [(i, 450, 350, 0.55) for i in (300, 301, 500, 501, 700, 701)]   # three bursts at 0.55
    grid = [{"threshold": t, "k": k, "n": n} for t in (0.5, 0.58, 0.9) for k, n in ((2, 2), (2, 3))]
    op = choose_operating_point(_flags(item_flags + noise), frames, items, grid, max_false_per_1000=1.0, cell_px=CELL)
    assert op["threshold"] == 0.58 and op["meets_cap"] and op["pd"] == 1.0 and op["false_per_1000"] <= 1.0
    assert len(op["table"]) == 6 and {"threshold", "k", "n", "pd", "false_per_1000"} <= set(op["table"].columns)
    none = choose_operating_point(_flags(noise), frames, items, [{"threshold": 0.5, "k": 2, "n": 2}], 1.0, cell_px=CELL)
    assert not none["meets_cap"]


def test_operating_point_takes_a_flag_function():
    frames = _frames(range(1, 201))
    items = pd.DataFrame({"frame_id": [f"v1-{i}" for i in range(100, 106)], "cx": 50.0, "cy": 50.0})
    table = _flags([(i, 50, 50, 0.6) for i in range(100, 106)])
    calls = []
    fn = lambda t: (calls.append(t), table[table.score >= t])[1]
    op = choose_operating_point(fn, frames, items, [{"threshold": 0.5, "k": 2, "n": 2}, {"threshold": 0.5, "k": 2, "n": 3}],
                                1.0, cell_px=CELL)
    assert op["pd"] == 1.0 and calls == [0.5]                               # one call per threshold


def test_stop_cell_is_the_tile_stride():
    from minespot.vehicle.stoprule import cell_from_spec
    assert cell_from_spec({"frame_tile_px": 768, "halo_min_px": 384}) == 384
    assert cell_from_spec({"frame_tile_px": 352}) == 176


def _boxes(rows):                                   # rows: (index, cx, cy, half side)
    return pd.DataFrame([(f"v1-{i}", x - h, y - h, x + h, y + h, x, y) for i, x, y, h in rows],
                        columns=["frame_id", "x1", "y1", "x2", "y2", "cx", "cy"])


def test_encounters_follow_each_item():
    from minespot.vehicle.stoprule import item_tracks
    frames = _frames(range(1, 15))
    a = [(i, 50 + 10 * (i - 3), 50, 10) for i in range(3, 8)]              # drifts right, frames 3-7
    b = [(i, 450, 350, 10) for i in range(4, 7)]                            # far away, frames 4-6
    a2 = [(i, 300, 60, 10) for i in (12, 13)]                               # a later encounter
    items = _boxes(a + b + a2)
    t = item_tracks(items, frames)
    assert t.groupby("track").size().sort_values().tolist() == [2, 3, 5]
    e = encounters(items, frames)
    assert list(e.columns) == ["video", "track", "start", "end"]
    assert sorted(e[["start", "end"]].values.tolist()) == [[3, 7], [4, 6], [12, 13]]


def test_detection_counted_per_item():
    frames = _frames(range(1, 15))
    items = _boxes([(i, 50, 50, 10) for i in range(3, 9)] + [(i, 450, 350, 10) for i in range(3, 9)])
    stops = stop_events(_flags([(i, 52, 50, 0.9) for i in (4, 5)]), frames, CELL, 0.5, 2, 2)   # only near the first
    m = vehicle_metrics(stops, encounters(items, frames), items, frames, CELL)
    assert (m["encounters"], m["detected"], m["pd"]) == (2, 1, 0.5) and m["false_stops"] == 0


def test_refined_grid_finds_a_point_the_coarse_grid_misses():
    # 1,000 frames: noise in one cell at 0.1 for 300 frames, an item flagged at 0.7 for six frames, and one
    # false burst at 0.99. A 4-step quantile grid goes from 0.1 (hundreds of false stops) straight to 0.99
    # (one false stop, the item missed); the refined grid adds 0.7, where the item is stopped for with the
    # same single false stop, within the cap of 1 per 1,000 frames.
    from minespot.scoring import refine_top, threshold_grid
    frames = _frames(range(1, 1001))
    items = pd.DataFrame({"frame_id": [f"v1-{i}" for i in range(100, 106)], "cx": 50.0, "cy": 50.0})
    flags = _flags([(i, 450, 350, 0.1) for i in range(300, 600)] + [(i, 50, 50, 0.7) for i in range(100, 106)]
                   + [(i, 450, 350, 0.99) for i in (700, 701)])
    coarse = threshold_grid(flags.score, n=4)
    rows = lambda ths: [{"threshold": t, "k": 2, "n": 2} for t in ths]
    before = choose_operating_point(flags, frames, items, rows(coarse), max_false_per_1000=1.0, cell_px=CELL)
    after = choose_operating_point(flags, frames, items, rows(refine_top(flags.score, coarse)), max_false_per_1000=1.0,
                                   cell_px=CELL)
    assert before["pd"] == 0.0
    assert after["threshold"] == 0.7 and after["pd"] == 1.0 and after["false_per_1000"] == 1.0 and after["meets_cap"]
