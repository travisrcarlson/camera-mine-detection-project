"""Does thermal help in daylight, and does the hour matter? A later look, December 23, 2026.

Added after the results were known, at Travis Carlson's word; it is not one of the comparisons fixed in the
design. It trains nothing: it reads the tile scores that December 5's runs saved for two inputs, RGB and thermal.

1. RGB alone and thermal alone by time of day, each seed at its own threshold (outputs/tables/results_all.csv).
2. Either: a tile is a flag when its RGB score is at or above one limit or its thermal score is at or above
   another. Both limits are chosen together on the validation frames, for the highest recall at no more than one
   false flag per image, and then frozen for the test frames. Seed k's two models are paired.

The scores and the splits stay on Drive, in outputs/scores and outputs/splits; copy both first. Then:

    python extras/thermal_check.py --scores PATH/scores --splits PATH/splits

It stops unless it first reproduces the graded recall and false flags of all six runs. Results: thermal_check.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from minespot.scoring import _centres, _match, grid_top, halo_radius, threshold_grid  # noqa: E402

SEEDS, OFF = (0, 1, 2), np.inf                       # OFF: a limit that no score reaches
CONFIG = {"rgb": ("amlid-rgb", 0), "thermal": ("amlid-thermal", 100)}   # the run's name and AMLID's blend number


def load(scores, frames, items, halo, seed, split):
    """For each image: its tile centres, both models' scores, its items' centres and halos, and its time of day."""
    f = frames[frames.split == split]
    images = {k: f[f.blend == blend].set_index("base_frame") for k, (_, blend) in CONFIG.items()}
    file = {"val": "val", "test": "amlid-test"}[split] + ".csv.gz"
    table = {}
    for k, (config, _) in CONFIG.items():
        d = pd.read_csv(scores / f"{config}-seed{seed}" / file, compression="gzip")
        d["base_frame"] = d.frame_id.map(dict(zip(images[k].frame_id, images[k].index)))
        assert d.base_frame.notna().all() and d.base_frame.nunique() == len(images[k]), (config, seed, split)
        table[k] = d.set_index(["base_frame", "row", "col"]).sort_index()
    assert (table["rgb"].index == table["thermal"].index).all()
    by_frame = dict(list(items[items.frame_id.isin(images["rgb"].frame_id)].groupby("frame_id")))
    out = []
    for base, g in table["rgb"].groupby(level=0):
        own = by_frame.get(images["rgb"].frame_id[base])
        cx, cy, r = (*_centres(own), halo_radius(own, halo)) if own is not None else (np.empty(0),) * 3
        out.append(dict(x=((g.x0 + g.x1) / 2).to_numpy(float), y=((g.y0 + g.y1) / 2).to_numpy(float), rgb=g.score.to_numpy(float),
                        thermal=table["thermal"].loc[[base]].score.to_numpy(float), cx=cx, cy=cy, r=r, time=images["rgb"].time[base]))
    return out


def flag(images, rgb, thermal):
    """(which items are found, the number of false flags) for each image, with the project's own matching."""
    rows = []
    for p in images:
        on = (p["rgb"] >= rgb) | (p["thermal"] >= thermal)
        rank = p["rgb"] if thermal == OFF else p["thermal"] if rgb == OFF else np.maximum(p["rgb"], p["thermal"])
        found, false, _ = _match(p["x"][on], p["y"][on], rank[on], p["cx"], p["cy"], p["r"])
        rows.append((found, false))
    return rows


def total(rows):
    """Recall and false flags per image."""
    return sum(int(f.sum()) for f, _ in rows) / sum(len(f) for f, _ in rows), sum(n for _, n in rows) / len(rows)


def choose(val):
    """The two limits with the highest recall at no more than one false flag per validation image."""
    n = sum(len(p["cx"]) for p in val)
    grid = {k: threshold_grid(np.concatenate([p[k] for p in val]), 150, top=grid_top(n, len(val))) for k in CONFIG}
    best = None
    for a in grid["rgb"]:
        if total(flag(val, a, OFF))[1] > 1.0:
            continue
        for b in grid["thermal"][::-1]:              # from strict to loose: false flags only grow
            recall, false = total(flag(val, a, b))
            if false > 1.0:
                break
            if best is None or (recall, -false) > (best[0], -best[1]):
                best = (recall, false, a, b)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--splits", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("thermal_check.csv"))
    a = ap.parse_args()
    frames, items = pd.read_csv(a.splits / "amlid_frames.csv"), pd.read_csv(a.splits / "amlid_items.csv")
    halo = json.loads((REPO / "outputs/tile_specs.json").read_text())["amlid"]["halo_min_px"]
    graded = pd.read_csv(REPO / "outputs/tables/results_all.csv")
    graded = graded[(graded.system == "cnn") & (graded.target_fppi == 1.0) & (graded.test_set == "amlid-test")]
    rows = []
    for seed in SEEDS:
        g = {k: graded[(graded.config == c) & (graded.seed == seed)].iloc[0] for k, (c, _) in CONFIG.items()}
        test = load(a.scores, frames, items, halo, seed, "test")
        rgb, thermal = flag(test, g["rgb"].threshold, OFF), flag(test, OFF, g["thermal"].threshold)
        for k, r in (("rgb", rgb), ("thermal", thermal)):
            assert np.allclose(total(r), (g[k].recall, g[k].fppi), atol=1e-9), f"{k}, seed {seed}: the graded result is not reproduced"
        _, _, limit_rgb, limit_thermal = choose(load(a.scores, frames, items, halo, seed, "val"))
        either = flag(test, limit_rgb, limit_thermal)
        for time in ("all", "post-sunrise", "noon", "pre-sunset"):
            i = [n for n, p in enumerate(test) if time in ("all", p["time"])]
            row = dict(seed=seed, time=time, images=len(i), items=sum(len(test[n]["cx"]) for n in i))
            for name, r in (("rgb", rgb), ("thermal", thermal), ("either", either)):
                row[f"{name}_recall"], row[f"{name}_false_flags"] = total([r[n] for n in i])
            row["missed_by_rgb"] = sum(int((~rgb[n][0]).sum()) for n in i)
            row["of_those_found_by_thermal"] = sum(int((~rgb[n][0] & thermal[n][0]).sum()) for n in i)
            rows.append(row)
        print(f"seed {seed}: graded results reproduced; limits chosen on validation: RGB {limit_rgb:.3f}, thermal {limit_thermal:.3f}", flush=True)
    t = pd.DataFrame(rows)
    t.round(6).to_csv(a.out, index=False)
    print(t.groupby("time", sort=False).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
    low, high = t.groupby("time", sort=False).thermal_recall.min(), t.groupby("time", sort=False).thermal_recall.max()
    print("thermal alone, range over the seeds:", {k: f"{low[k]:.3f}-{high[k]:.3f}" for k in low.index})


if __name__ == "__main__":
    main()
