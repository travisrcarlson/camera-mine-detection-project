"""Data checks run before any training: checksums, blend alignment, box sizes and near-duplicates.

The near-duplicate check follows P4: an average hash per image and the Hamming distance between
hashes; a frame is a near-duplicate of another split when its nearest hash there is within
``max_distance`` bits.
"""
import hashlib

import numpy as np
import pandas as pd
from PIL import Image


def file_digest(path, algorithm: str = "md5") -> str:
    """Hex digest of a file, read in 1 MB pieces."""
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def blend_alignment(img0, img100, img_blend, alpha=None) -> dict:
    """How well a blend is explained as (1 - a) * img0 + a * img100.

    Returns the least-squares ``alpha``, the mean absolute ``residual`` in grey levels at that
    alpha and, when the nominal ``alpha`` is given, ``nominal_alpha`` and ``nominal_residual``.
    A residual near the JPEG noise level means the 0% and 100% images are the pixel-aligned
    sources of the blend.
    """
    a0, a1, b = (np.asarray(x, dtype=np.float64) for x in (img0, img100, img_blend))
    if not a0.shape == a1.shape == b.shape:
        raise ValueError(f"shapes differ: {a0.shape}, {a1.shape}, {b.shape}")
    d, y = (a1 - a0).ravel(), (b - a0).ravel()
    dd = float(d @ d)
    fit = float(d @ y / dd) if dd > 0 else float("nan")
    out = {"alpha": fit, "residual": float(np.abs(y - fit * d).mean())}
    if alpha is not None:
        out.update(nominal_alpha=float(alpha), nominal_residual=float(np.abs(y - alpha * d).mean()))
    return out


def blend_shift_test(img0, img100, img_blend, max_shift: int = 3) -> dict:
    """Residual of a free mix c + w0 * img0 + w1 * img100 shifted by (dx, dy), for every shift up to
    ``max_shift`` pixels, compared on the image less a margin of ``max_shift + 1``.

    Returns best_shift (dx, dy), residual_at_zero, residual_at_best and residual_at_2px (the mean
    over the four 2-pixel shifts). The free mix allows for an offset and weights that do not sum
    to one; a minimum at (0, 0) that rises with the shift means the 100% image is on the blend's
    pixel grid.
    """
    a0, a1, b = (np.asarray(x, dtype=np.float64) for x in (img0, img100, img_blend))
    m = max_shift + 1
    crop = (slice(m, -m), slice(m, -m))
    y, x0 = b[crop].ravel(), a0[crop].ravel()

    def residual(dx, dy):
        t = np.roll(a1, (dy, dx), axis=(0, 1))[crop].ravel()
        X = np.stack([np.ones_like(y), x0, t], 1)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        return float(np.abs(y - X @ coef).mean())

    grid = {(dx, dy): residual(dx, dy) for dx in range(-max_shift, max_shift + 1)
            for dy in range(-max_shift, max_shift + 1)}
    best = min(grid, key=grid.get)
    two = [grid[s] for s in ((2, 0), (-2, 0), (0, 2), (0, -2)) if s in grid]
    return {"best_shift": best, "residual_at_zero": grid[(0, 0)], "residual_at_best": grid[best],
            "residual_at_2px": float(np.mean(two)) if two else float("nan")}


def box_size_profile(items: pd.DataFrame, by) -> pd.DataFrame:
    """Count, median, 10th and 90th percentile of the longer box side in pixels, per group."""
    by = [by] if isinstance(by, str) else list(by)
    side = np.maximum(items.x2 - items.x1, items.y2 - items.y1)
    g = items.assign(side=side).groupby(by).side
    return pd.DataFrame({"n": g.size(), "median": g.median(), "p10": g.quantile(0.1),
                         "p90": g.quantile(0.9)}).reset_index()


def average_hash(image, size: int = 16) -> np.ndarray:
    """size x size bits: grey levels above the mean after a box resize (a PIL image or an array)."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    g = np.asarray(image.convert("L").resize((size, size), Image.BOX), dtype=np.float32)
    return (g > g.mean()).ravel()


def near_duplicates(frames_a: pd.DataFrame, frames_b: pd.DataFrame, loader, max_distance: int,
                    size: int = 16, chunk: int = 512) -> pd.DataFrame:
    """For each frame of ``frames_b``, its nearest frame in ``frames_a`` by average-hash distance.

    ``loader(frame_id)`` returns the image. Returns frame_id, nearest, distance (bits) and
    near_duplicate (distance <= max_distance), one row per frame of ``frames_b``.
    """
    if len(frames_a) == 0:
        raise ValueError("frames_a is empty")
    ids_a = frames_a.frame_id.tolist()
    sign = lambda ids: np.stack([average_hash(loader(i), size) for i in ids]).astype(np.float32) * 2 - 1
    A, B = sign(ids_a), sign(frames_b.frame_id.tolist())
    bits, nearest, dist = A.shape[1], [], []
    for s in range(0, len(B), chunk):
        sim = B[s:s + chunk] @ A.T                       # bits - 2 x Hamming distance
        j = sim.argmax(1)
        nearest += [ids_a[k] for k in j]
        dist += np.rint((bits - sim[np.arange(len(j)), j]) / 2).astype(int).tolist()
    return pd.DataFrame({"frame_id": frames_b.frame_id.tolist(), "nearest": nearest, "distance": dist,
                         "near_duplicate": [d <= max_distance for d in dist]})
