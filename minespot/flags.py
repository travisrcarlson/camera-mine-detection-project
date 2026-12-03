"""Flags: tiles at or above a threshold joined into groups on the tile grid.

Tiles touching on the grid by an edge or a corner (8-connectivity) form one group; each group is
one flag at the score-weighted centre of its tiles' centres, scored by its highest tile.
"""
import numpy as np
import pandas as pd
from scipy import ndimage

FLAG_COLUMNS = ["x", "y", "score", "n_tiles"]
_EIGHT = np.ones((3, 3), dtype=int)


def tiles_to_flags(tile_scores: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Flags (x, y, score, n_tiles) of one frame from its tile scores (row, col, x0, y0, x1, y1, score)."""
    hot = tile_scores[tile_scores.score >= threshold]
    if hot.empty:
        return pd.DataFrame(columns=FLAG_COLUMNS)
    rows, cols = hot.row.to_numpy(), hot["col"].to_numpy()
    mask = np.zeros((rows.max() + 1, cols.max() + 1), dtype=bool)
    mask[rows, cols] = True
    labels, n = ndimage.label(mask, structure=_EIGHT)
    group = labels[rows, cols] - 1
    s = hot.score.to_numpy(float)
    cx, cy = (hot.x0.to_numpy() + hot.x1.to_numpy()) / 2, (hot.y0.to_numpy() + hot.y1.to_numpy()) / 2
    wsum = np.bincount(group, weights=s, minlength=n)
    return pd.DataFrame({"x": np.bincount(group, weights=s * cx, minlength=n) / wsum,
                         "y": np.bincount(group, weights=s * cy, minlength=n) / wsum,
                         "score": [s[group == g].max() for g in range(n)],
                         "n_tiles": np.bincount(group, minlength=n)})


def flags_for_frames(tile_scores: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Flags of every frame: frame_id, x, y, score, n_tiles."""
    hot = tile_scores[tile_scores.score >= threshold]
    parts = [tiles_to_flags(g, threshold).assign(frame_id=fid) for fid, g in hot.groupby("frame_id", sort=False)]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=["frame_id"] + FLAG_COLUMNS)
    return pd.concat(parts, ignore_index=True)[["frame_id"] + FLAG_COLUMNS]
