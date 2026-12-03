"""Flags: every tile at or above a threshold is one flag at its centre, scored by the tile.

Tiles overlap by half, and their central halves partition the frame, so each tile stands for its own
patch of ground: a tile scores high when an item's centre lies in its central half (the classifier is
trained with tiles that hold an item off-centre as negatives). Tiles are not joined: on AMLID's crowded
frames, joining touching tiles into one flag merged neighbouring items, and a classifier that was right
on every tile would have found about a quarter of the test items.
"""
import numpy as np
import pandas as pd

FLAG_COLUMNS = ["x", "y", "score", "n_tiles"]


def tiles_to_flags(tile_scores: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Flags (x, y, score, n_tiles) of one frame from its tile scores (row, col, x0, y0, x1, y1, score)."""
    hot = tile_scores[tile_scores.score >= threshold]
    if hot.empty:
        return pd.DataFrame(columns=FLAG_COLUMNS)
    return pd.DataFrame({"x": (hot.x0.to_numpy(float) + hot.x1.to_numpy(float)) / 2,
                         "y": (hot.y0.to_numpy(float) + hot.y1.to_numpy(float)) / 2,
                         "score": hot.score.to_numpy(float), "n_tiles": np.ones(len(hot), dtype=int)})


def flags_for_frames(tile_scores: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Flags of every frame: frame_id, x, y, score, n_tiles."""
    hot = tile_scores[tile_scores.score >= threshold]
    if hot.empty:
        return pd.DataFrame(columns=["frame_id"] + FLAG_COLUMNS)
    return pd.DataFrame({"frame_id": hot.frame_id.to_numpy(),
                         "x": (hot.x0.to_numpy(float) + hot.x1.to_numpy(float)) / 2,
                         "y": (hot.y0.to_numpy(float) + hot.y1.to_numpy(float)) / 2,
                         "score": hot.score.to_numpy(float), "n_tiles": np.ones(len(hot), dtype=int)})
