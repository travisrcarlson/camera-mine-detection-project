"""The baseline floor (P3): simple features of each tile, logistic regression and boosted trees.

Per channel: mean, standard deviation, the central half's mean minus the ring around it, and the
mean Sobel gradient magnitude. With a thermal channel or blend, the contrast feature is the
thermal contrast. The scores go through the same flags and scoring as the CNN's.
"""
import numpy as np
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = ["mean", "sd", "centre_minus_ring", "gradient"]


def _features(x: np.ndarray) -> np.ndarray:
    n, h, w, c = x.shape
    r0, r1, c0, c1 = h // 4, h - h // 4, w // 4, w - w // 4
    total, centre = x.sum(axis=(1, 2)), x[:, r0:r1, c0:c1].sum(axis=(1, 2))
    inner = (r1 - r0) * (c1 - c0)
    contrast = centre / inner - (total - centre) / (h * w - inner)
    # Sobel on each tile's own plane: the derivative along one image axis, smoothing along the other
    gy = ndimage.correlate1d(ndimage.correlate1d(x, [-1, 0, 1], axis=1), [1, 2, 1], axis=2)
    gx = ndimage.correlate1d(ndimage.correlate1d(x, [-1, 0, 1], axis=2), [1, 2, 1], axis=1)
    grad = np.hypot(gx, gy).mean(axis=(1, 2))
    return np.stack([x.mean(axis=(1, 2)), x.std(axis=(1, 2)), contrast, grad], axis=2).reshape(n, 4 * c)


def tile_features(tiles, chunk: int = 1024) -> np.ndarray:
    """(n, 4 x channels) float32 features, channel by channel in the order of FEATURE_NAMES."""
    tiles = np.asarray(tiles)
    if len(tiles) == 0:
        return np.empty((0, 4 * tiles.shape[-1]), np.float32)
    return np.concatenate([_features(tiles[s:s + chunk].astype(np.float32)) for s in range(0, len(tiles), chunk)])


def fit_baselines(X, y, seed: int = 0) -> dict:
    """Both baselines fitted with balanced class weights; tiles labelled -1 are left out."""
    X, y = np.asarray(X), np.asarray(y)
    keep = y >= 0
    logreg = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000,
                                                                random_state=seed))
    hgb = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)
    return {"logreg": logreg.fit(X[keep], y[keep]), "hgb": hgb.fit(X[keep], y[keep])}


def baseline_scores(model, tiles) -> np.ndarray:
    """Probability of "mine" for each tile."""
    return model.predict_proba(tile_features(tiles))[:, 1].astype(np.float32)
