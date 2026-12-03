import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score

from minespot.baseline import FEATURE_NAMES, baseline_scores, fit_baselines, tile_features


def _tiles(n_pos, n_neg, seed, side=24):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 120, (n_pos + n_neg, side, side, 3)).astype(np.uint8)
    c = side // 2
    x[:n_pos, c - 3:c + 3, c - 3:c + 3] = rng.integers(160, 255, (n_pos, 6, 6, 3))
    return x, np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]


def test_feature_width_per_channel():
    t3 = np.zeros((5, 16, 16, 3), np.uint8)
    assert tile_features(t3).shape == (5, 12) and len(FEATURE_NAMES) == 4
    assert tile_features(np.zeros((2, 16, 16, 4), np.uint8)).shape == (2, 16)
    flat = np.full((1, 16, 16, 1), 100, np.uint8)
    assert tile_features(flat)[0].tolist() == [100.0, 0.0, 0.0, 0.0]          # mean, sd, contrast, gradient
    spot = np.full((1, 16, 16, 1), 50, np.uint8)
    spot[0, 4:12, 4:12] = 200                                                  # the central half is bright
    f = tile_features(spot)[0]
    assert f[2] == 150.0                                                       # centre minus ring
    g = np.hypot(ndimage.sobel(spot[0, ..., 0].astype(float), 0), ndimage.sobel(spot[0, ..., 0].astype(float), 1))
    assert np.isclose(f[3], g.mean())                                          # as scipy's Sobel on the slice


def test_baselines_separate_bright_centres():
    x, y = _tiles(60, 180, 0)
    vx, vy = _tiles(40, 120, 1)
    y = y.copy()
    y[-5:] = -1                                                                # ambiguous tiles are left out
    models = fit_baselines(tile_features(x), y, seed=0)
    assert set(models) == {"logreg", "hgb"}
    for name, m in models.items():
        s = baseline_scores(m, vx)
        assert s.shape == (160,) and roc_auc_score(vy, s) > 0.9, name
