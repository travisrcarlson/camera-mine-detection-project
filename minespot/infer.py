"""Scoring whole frames tile by tile with a trained tile classifier."""
import numpy as np
import pandas as pd
import torch

from minespot.tiles import TileSpec, cut_tiles, tile_grid
from minespot.train import predict_proba

SCORE_COLUMNS = ["frame_id", "row", "col", "x0", "y0", "x1", "y1", "score"]


def pad_frame(image, width: int, height: int) -> np.ndarray:
    """The image on a canvas of at least width x height, filled with its mean colour (right and bottom)."""
    img = np.asarray(image)
    if img.ndim == 2:
        img = img[..., None]
    h, w = img.shape[:2]
    canvas = np.empty((max(h, height), max(w, width), img.shape[2]), dtype=img.dtype)
    canvas[...] = np.rint(img.reshape(-1, img.shape[2]).mean(axis=0)).astype(img.dtype)
    canvas[:h, :w] = img
    return canvas


def score_frames(model, frames: pd.DataFrame, loader, spec: TileSpec, device: str = "cpu",
                 batch_size: int = 512) -> pd.DataFrame:
    """One row per tile of every frame: its grid position, its box in frame pixels and P(mine).

    ``frames`` needs frame_id, width and height; ``loader(frame_id)`` returns the image (H, W, C).
    ``model`` is a TileCNN, or any function from tiles to scores (the baseline). Frames smaller than
    a tile are padded with their mean colour.
    """
    parts, t = [], spec.frame_tile_px
    for fid, w, h in frames[["frame_id", "width", "height"]].itertuples(index=False):
        image = loader(fid)
        if w < t or h < t:                      # a frame smaller than a tile is padded with its mean colour
            image = pad_frame(image, max(w, t), max(h, t))
            w, h = max(w, t), max(h, t)
        grid = tile_grid(w, h, spec)
        tiles = cut_tiles(image, grid, spec)
        scores = (predict_proba(model, tiles, batch_size, device) if isinstance(model, torch.nn.Module)
                  else np.asarray(model(tiles), dtype=np.float32))
        part = pd.DataFrame(grid, columns=SCORE_COLUMNS[1:7])
        part.insert(0, "frame_id", fid)
        part["score"] = scores
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=SCORE_COLUMNS)
    return pd.concat(parts, ignore_index=True)
