"""Scoring whole frames tile by tile with a trained tile classifier."""
import numpy as np
import pandas as pd

from minespot.tiles import TileSpec, cut_tiles, tile_grid
from minespot.train import predict_proba

SCORE_COLUMNS = ["frame_id", "row", "col", "x0", "y0", "x1", "y1", "score"]


def score_frames(model, frames: pd.DataFrame, loader, spec: TileSpec, device: str = "cpu",
                 batch_size: int = 512) -> pd.DataFrame:
    """One row per tile of every frame: its grid position, its box in frame pixels and P(mine).

    ``frames`` needs frame_id, width and height; ``loader(frame_id)`` returns the image (H, W, C).
    """
    parts = []
    for fid, w, h in frames[["frame_id", "width", "height"]].itertuples(index=False):
        grid = tile_grid(w, h, spec)
        scores = predict_proba(model, cut_tiles(loader(fid), grid, spec), batch_size, device)
        part = pd.DataFrame(grid, columns=SCORE_COLUMNS[1:7])
        part.insert(0, "frame_id", fid)
        part["score"] = scores
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=SCORE_COLUMNS)
    return pd.concat(parts, ignore_index=True)
