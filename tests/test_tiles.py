import numpy as np
import pandas as pd
import pytest

from minespot.tiles import TileSpec, assign_centres, cut_tiles, label_tiles, stack_channels, tile_grid


def test_tilespec_enforces_half_stride():
    with pytest.raises(ValueError):
        TileSpec(tile_px=96, stride_px=40, input_px=96, scale=1.0)
    s = TileSpec(tile_px=96, stride_px=48, input_px=64, scale=0.5)
    assert (s.frame_tile_px, s.frame_stride_px) == (192, 96)       # tiles cover tile_px / scale frame pixels


def test_grid_covers_frame_edge_to_edge():
    for w, h in [(1920, 1080), (640, 512), (1024, 768)]:
        g = tile_grid(w, h, TileSpec(256, 128, 256, 1.0))
        assert g.shape[1] == 6 and g.dtype.kind == "i"
        rows, cols, x0, y0, x1, y1 = g.T
        assert x0.min() == 0 and y0.min() == 0 and x1.max() == w and y1.max() == h
        assert ((x1 - x0) == 256).all() and ((y1 - y0) == 256).all()
        xs = np.unique(x0)
        assert (np.diff(xs) <= 128).all() and (np.diff(xs)[:-1] == 128).all()   # regular, last one flush
        assert len(g) == len(np.unique(rows)) * len(np.unique(cols))
        covered = np.zeros((h, w), bool)
        for _, _, a, b, c, d in g:
            covered[b:d, a:c] = True
        assert covered.all()
    with pytest.raises(ValueError):
        tile_grid(100, 300, TileSpec(256, 128, 256, 1.0))              # a frame smaller than a tile


def test_each_centre_in_exactly_one_central_half():
    rng = np.random.default_rng(0)
    spec = TileSpec(256, 128, 256, 1.0)
    g = tile_grid(1920, 1080, spec)
    cx, cy = rng.uniform(0, 1920, 5000), rng.uniform(0, 1080, 5000)
    cx[:4], cy[:4] = [0, 1919.9, 64, 1856], [0, 1079.9, 64, 1016]      # corners and quarter-tile margins
    idx = assign_centres(g, cx, cy)
    assert idx.shape == (5000,) and (idx >= 0).all()
    _, _, x0, y0, x1, y1 = g[idx].T
    q = 256 // 4
    inside_x = ((cx >= x0 + q) | (x0 == 0)) & ((cx < x1 - q) | (x1 == 1920))
    inside_y = ((cy >= y0 + q) | (y0 == 0)) & ((cy < y1 - q) | (y1 == 1080))
    assert (inside_x & inside_y).all()
    half = 128 // 2                                                    # a box of side <= tile/2 sits whole
    assert ((np.clip(cx - half, 0, None) >= x0) & (np.clip(cx + half, None, 1920) <= x1)).all()
    assert ((np.clip(cy - half, 0, None) >= y0) & (np.clip(cy + half, None, 1080) <= y1)).all()


def test_labels_positive_negative_ambiguous():
    g = tile_grid(16, 8, TileSpec(8, 4, 8, 1.0))                       # three tiles: x0 = 0, 4, 8
    assert g[:, 2].tolist() == [0, 4, 8]
    items = pd.DataFrame({"x1": [5.0], "y1": [3.0], "x2": [7.0], "y2": [5.0]})   # centre (6, 4)
    assert label_tiles(g, items).tolist() == [-1, 1, 0]
    assert label_tiles(g, items.iloc[:0]).tolist() == [0, 0, 0]
    two = pd.DataFrame({"x1": [5.0, 7.5], "y1": [3.0, 3.0], "x2": [7.0, 8.5], "y2": [5.0, 5.0]})  # 2nd cuts tile 3
    assert label_tiles(g, two).tolist() == [-1, 1, -1]


def test_cut_tiles_shape_and_channels():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (512, 640, 3)).astype(np.uint8)
    same = TileSpec(96, 48, 96, 1.0)
    g = tile_grid(640, 512, same)
    t = cut_tiles(img, g, same)
    assert t.shape == (len(g), 96, 96, 3) and t.dtype == np.uint8
    _, _, x0, y0, x1, y1 = g[7]
    assert (t[7] == img[y0:y1, x0:x1]).all()                           # no resize when sizes agree
    small = TileSpec(96, 48, 64, 1.0)
    four = np.dstack([img, img[..., :1]])
    t4 = cut_tiles(four, tile_grid(640, 512, small), small)
    assert t4.shape == (len(g), 64, 64, 4)
    flat = np.full((512, 640, 4), 77, np.uint8)
    assert (cut_tiles(flat, tile_grid(640, 512, small), small) == 77).all()   # channels kept apart


def test_stack_channels_four():
    rgb = np.zeros((2, 3, 3), np.uint8)
    thermal = np.dstack([np.full((2, 3), v, np.uint8) for v in (10, 20, 31)])
    s = stack_channels(rgb, thermal)
    assert s.shape == (2, 3, 4) and s.dtype == np.uint8
    assert (s[..., 3] == 20).all() and (s[..., :3] == 0).all()
