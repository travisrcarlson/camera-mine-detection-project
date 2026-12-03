import numpy as np
import pandas as pd
import pytest
import torch

from minespot.flags import flags_for_frames, tiles_to_flags
from minespot.infer import score_frames
from minespot.tiles import TileSpec, tile_grid


def _scores(grid, values):
    df = pd.DataFrame(grid, columns=["row", "col", "x0", "y0", "x1", "y1"])
    df["score"] = values
    return df


def test_two_regions_two_flags():
    g = tile_grid(24, 16, TileSpec(8, 4, 8, 1.0))                       # 3 rows x 5 cols
    s = np.zeros(len(g))
    s[(g[:, 0] == 0) & (g[:, 1] == 0)] = 0.9
    s[(g[:, 0] == 2) & (g[:, 1] == 4)] = 0.7
    f = tiles_to_flags(_scores(g, s), threshold=0.5).sort_values("score", ascending=False)
    assert list(f.columns) == ["x", "y", "score", "n_tiles"]
    assert f[["x", "y"]].to_numpy() == pytest.approx(np.array([[4.0, 4.0], [20.0, 12.0]]))
    assert f.score.tolist() == [0.9, 0.7] and f.n_tiles.tolist() == [1, 1]


def test_each_tile_at_or_above_threshold_is_a_flag():
    g = tile_grid(24, 16, TileSpec(8, 4, 8, 1.0))
    s = np.zeros(len(g))
    s[(g[:, 0] == 0) & (g[:, 1] == 1)] = 0.9                             # centre (8, 4)
    s[(g[:, 0] == 1) & (g[:, 1] == 2)] = 0.6                             # centre (12, 8), touching by a corner
    f = tiles_to_flags(_scores(g, s), threshold=0.5).sort_values("score", ascending=False)
    assert f[["x", "y"]].to_numpy() == pytest.approx(np.array([[8.0, 4.0], [12.0, 8.0]]))   # not joined
    assert f.score.tolist() == [0.9, 0.6] and f.n_tiles.tolist() == [1, 1]
    assert len(tiles_to_flags(_scores(g, s), threshold=0.6)) == 2        # at the threshold counts
    assert len(tiles_to_flags(_scores(g, s), threshold=0.61)) == 1


def test_crowded_items_each_found_by_a_perfect_classifier():
    # AMLID-like: 640 x 512 frames, 128 px tiles, items about 70 px apart. A classifier that is right
    # on every tile must find every item whose centre has a tile of its own (joining touching tiles
    # into one flag found about a quarter of AMLID's test items this way).
    from minespot.scoring import evaluate
    from minespot.tiles import assign_centres
    spec = TileSpec(128, 64, 128, 1.0)
    g = tile_grid(640, 512, spec)
    xs, ys = np.meshgrid(np.arange(60, 600, 70.0), np.arange(60, 480, 70.0))
    cx, cy = xs.ravel() + 5, ys.ravel() + 3
    items = pd.DataFrame({"frame_id": "f", "x1": cx - 15, "y1": cy - 15, "x2": cx + 15, "y2": cy + 15,
                          "category": "AP-metal", "cx": cx, "cy": cy})
    own = np.zeros(len(g))
    own[assign_centres(g, cx, cy)] = 1.0
    flags = flags_for_frames(_scores(g, own).assign(frame_id="f"), threshold=0.5)
    ev = evaluate(flags, items, pd.DataFrame({"frame_id": ["f"]}), 64)
    distinct = len(np.unique(assign_centres(g, cx, cy)))
    assert int(ev.hits.sum()) == distinct and distinct >= 0.85 * len(items) and int(ev.false_flags.sum()) == 0


def test_threshold_above_max_no_flags():
    g = tile_grid(24, 16, TileSpec(8, 4, 8, 1.0))
    f = tiles_to_flags(_scores(g, np.full(len(g), 0.4)), threshold=0.5)
    assert f.empty and list(f.columns) == ["x", "y", "score", "n_tiles"]
    many = pd.concat([_scores(g, np.full(len(g), 0.4)).assign(frame_id="a"),
                      _scores(g, np.where(np.arange(len(g)) == 3, 0.8, 0.1)).assign(frame_id="b")])
    out = flags_for_frames(many, threshold=0.5)
    assert out.frame_id.tolist() == ["b"] and list(out.columns[:4]) == ["frame_id", "x", "y", "score"]
    assert flags_for_frames(many, threshold=0.95).empty


class _Brightness(torch.nn.Module):
    def forward(self, x):                                                 # logits from mean brightness
        m = x.mean(dim=(1, 2, 3))
        return torch.stack([torch.zeros_like(m), 20 * (m - 0.5)], dim=1)


def test_score_frames_one_row_per_tile():
    img = np.zeros((16, 24, 3), np.uint8)
    img[0:8, 16:24] = 255                                                 # tile (row 0, col 4) is bright
    frames = pd.DataFrame({"frame_id": ["f1", "f2"], "width": [24, 24], "height": [16, 16]})
    out = score_frames(_Brightness(), frames, lambda fid: img, TileSpec(8, 4, 8, 1.0), "cpu", batch_size=4)
    assert list(out.columns) == ["frame_id", "row", "col", "x0", "y0", "x1", "y1", "score"]
    assert len(out) == 2 * 15
    top = out[out.frame_id == "f1"].sort_values("score").iloc[-1]
    assert (top.row, top.col, top.x0) == (0, 4, 16) and top.score > 0.99
