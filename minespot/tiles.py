"""Tiles: overlapping squares cut from a frame, labelled by where the items' centres fall.

Tiles overlap by half: the stride is half a tile, so the central halves of neighbouring tiles
meet without gaps and an item no wider than half a tile sits whole in the tile whose central half
holds its centre. At the frame's edges the first and last tiles' central halves are stretched to
the edge, and the last row and column are placed flush with it, so every centre in the frame is
assigned to exactly one tile (the lower index where two stretched halves overlap).

A tile is positive (1) when an item's centre is assigned to it, negative (0) when no item box
overlaps it, and off-centre (-1) when it holds part or all of an item whose centre lies elsewhere;
the tile builder trains off-centre tiles as negatives, so that each tile scores the item centred in
it and every tile can be its own flag.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image


@dataclass(frozen=True)
class TileSpec:
    """tile_px and stride_px in working pixels, input_px the CNN's input side, and scale the factor
    from frame pixels to working pixels: a tile covers tile_px / scale frame pixels."""
    tile_px: int
    stride_px: int
    input_px: int
    scale: float = 1.0

    def __post_init__(self):
        if self.tile_px < 2 or self.input_px < 1 or not self.scale > 0:
            raise ValueError(f"invalid tile spec {self}")
        if self.stride_px != self.tile_px // 2:
            raise ValueError(f"stride_px must be tile_px // 2 = {self.tile_px // 2}, not {self.stride_px}")

    @property
    def frame_tile_px(self) -> int:
        return int(round(self.tile_px / self.scale))

    @property
    def frame_stride_px(self) -> int:
        return self.frame_tile_px // 2


def _starts(length: int, t: int, s: int) -> list:
    if length < t:
        raise ValueError(f"a frame side of {length} px is smaller than a tile of {t} px")
    starts = list(range(0, length - t + 1, s))
    if starts[-1] != length - t:
        starts.append(length - t)
    return starts


def tile_grid(width: int, height: int, spec: TileSpec) -> np.ndarray:
    """Rows (row, col, x0, y0, x1, y1) in frame pixels, row by row; the last row and column flush."""
    t, s = spec.frame_tile_px, spec.frame_stride_px
    xs, ys = _starts(int(width), t, s), _starts(int(height), t, s)
    return np.array([(r, c, x, y, x + t, y + t) for r, y in enumerate(ys) for c, x in enumerate(xs)],
                    dtype=np.int64)


def _region_ends(starts: np.ndarray, t: int) -> np.ndarray:
    """Upper ends of each tile's (stretched) central half along one axis; the last is open."""
    hi = starts + 3 * t / 4
    hi[-1] = np.inf
    return hi


def assign_centres(grid: np.ndarray, cx, cy) -> np.ndarray:
    """The index (into ``grid``) of the tile each centre is assigned to."""
    t = int(grid[0, 4] - grid[0, 2])
    xs, ys = np.unique(grid[:, 2]), np.unique(grid[:, 3])
    table = np.full((len(ys), len(xs)), -1, dtype=np.int64)
    table[np.searchsorted(ys, grid[:, 3]), np.searchsorted(xs, grid[:, 2])] = np.arange(len(grid))
    col = np.searchsorted(_region_ends(xs.astype(float), t), np.asarray(cx, float), side="right")
    row = np.searchsorted(_region_ends(ys.astype(float), t), np.asarray(cy, float), side="right")
    return table[np.minimum(row, len(ys) - 1), np.minimum(col, len(xs) - 1)]


def label_tiles(grid: np.ndarray, items: pd.DataFrame) -> np.ndarray:
    """1 for a tile an item's centre is assigned to, 0 where no box overlaps, -1 otherwise."""
    labels = np.zeros(len(grid), dtype=np.int64)
    if len(items) == 0:
        return labels
    x1, y1, x2, y2 = (items[k].to_numpy(float)[:, None] for k in ("x1", "y1", "x2", "y2"))
    gx0, gy0, gx1, gy1 = (grid[:, k][None, :] for k in (2, 3, 4, 5))
    overlap = (x1 < gx1) & (x2 > gx0) & (y1 < gy1) & (y2 > gy0)
    labels[overlap.any(axis=0)] = -1
    cx = items["cx"].to_numpy(float) if "cx" in items else (x1 + x2).ravel() / 2
    cy = items["cy"].to_numpy(float) if "cy" in items else (y1 + y2).ravel() / 2
    labels[assign_centres(grid, cx, cy)] = 1
    return labels


def cut_tiles(image, grid: np.ndarray, spec: TileSpec) -> np.ndarray:
    """(n, input_px, input_px, C) uint8 tiles; each channel resized on its own with Pillow."""
    img = np.asarray(image)
    if img.ndim == 2:
        img = img[..., None]
    n, side, channels = len(grid), spec.input_px, img.shape[2]
    out = np.empty((n, side, side, channels), dtype=np.uint8)
    for k, (_, _, x0, y0, x1, y1) in enumerate(grid):
        crop = img[y0:y1, x0:x1]
        if crop.shape[:2] == (side, side):
            out[k] = crop
            continue
        for ch in range(channels):
            plane = Image.fromarray(np.ascontiguousarray(crop[..., ch], dtype=np.uint8))
            out[k, ..., ch] = np.asarray(plane.resize((side, side), Image.BILINEAR))
    return out


def stack_channels(rgb, thermal) -> np.ndarray:
    """(H, W, 4) uint8: the RGB image and the thermal image's mean over its three channels."""
    rgb, th = np.asarray(rgb), np.asarray(thermal, dtype=np.float32)
    if th.ndim == 3:
        th = th.mean(axis=2)
    if th.shape != rgb.shape[:2]:
        raise ValueError(f"shapes differ: {rgb.shape} and {th.shape}")
    return np.dstack([rgb.astype(np.uint8), np.rint(th).astype(np.uint8)])
