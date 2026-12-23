"""The flag rule: what a perfect classifier could find with one flag per tile, and with touching tiles joined.

The first design joined touching tiles into one flag. During the build a check on AMLID's labels showed that this
merges neighbouring items, so each tile at or above the threshold became its own flag. This script makes that check
again on the RGB test frames. The classifier is taken to be right on every tile: it marks the tile whose central half
holds an item's centre, as the training labels do, and no other. It trains nothing and reads no model's scores.

Run: python extras/flag_rule_check.py <folder with amlid_frames.csv and amlid_items.csv>
(notebook 01 writes both to outputs/splits/ on Drive); writes extras/flag_rule_check.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from minespot.scoring import evaluate  # noqa: E402
from minespot.tiles import TileSpec, label_tiles, tile_grid  # noqa: E402


def main(splits: Path) -> pd.DataFrame:
    s = json.loads((ROOT / "outputs" / "tile_specs.json").read_text(encoding="utf-8"))["amlid"]
    spec = TileSpec(s["tile_px"], s["stride_px"], s["input_px"], s["scale"])
    frames = pd.read_csv(splits / "amlid_frames.csv")
    frames = frames[(frames.split == "test") & (frames.blend == 0)]                    # blend 0: RGB alone
    items = pd.read_csv(splits / "amlid_items.csv")
    items = items[items.frame_id.isin(frames.frame_id)]
    single, joined = [], []
    for fid, w, h in frames[["frame_id", "width", "height"]].itertuples(index=False):
        grid = tile_grid(w, h, spec)
        hot = grid[label_tiles(grid, items[items.frame_id == fid]) == 1]
        cx, cy = (hot[:, 2] + hot[:, 4]) / 2, (hot[:, 3] + hot[:, 5]) / 2
        single += [(fid, x, y, 1.0) for x, y in zip(cx, cy)]
        mask = np.zeros((grid[:, 0].max() + 1, grid[:, 1].max() + 1), dtype=bool)
        mask[hot[:, 0], hot[:, 1]] = True
        group, n = ndimage.label(mask, structure=np.ones((3, 3)))                      # touching, corners included
        g = group[hot[:, 0], hot[:, 1]]
        joined += [(fid, cx[g == k].mean(), cy[g == k].mean(), 1.0) for k in range(1, n + 1)]
    rows = []
    for rule, flags in (("one flag per tile", single), ("touching tiles joined", joined)):
        ev = evaluate(pd.DataFrame(flags, columns=["frame_id", "x", "y", "score"]), items, frames, s["halo_min_px"])
        rows.append({"rule": rule, "frames": len(ev), "items": int(ev["items"].sum()), "flags": len(flags),
                     "recall": round(ev.hits.sum() / ev["items"].sum(), 4),
                     "false_flags_per_image": round(ev.false_flags.sum() / len(ev), 4)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = main(Path(sys.argv[1]))
    out.to_csv(ROOT / "extras" / "flag_rule_check.csv", index=False, lineterminator="\n")
    print(out.to_string(index=False))
