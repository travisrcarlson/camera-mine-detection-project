"""Travis's two runs of December 23, 2026, checked from the tile scores they saved.

1. Every number in travis-rerun/results.csv and travis-height-test/results.csv is rebuilt from the scores.
2. The rerun's scores are set beside December 5's, tile by tile.
3. The height test: a model at the height it was trained for minus the other model, on the same frames, seed by
   seed, with 95% intervals from 2,000 resamples of the frames; and the survey model, trained at every height,
   minus the model trained for that height alone (a later look, not planned before the runs).

The scores and the splits stay on Drive. Copy the runs' folders from travis-rerun/scores and
travis-height-test/scores into one folder, outputs/scores/amlid-rgb-seed0 to seed2 into another, and
outputs/splits. Then:

    python extras/travis_runs/check_runs.py --scores PATH --december PATH --splits PATH

It stops if a number is not reproduced. Results: check_runs.csv; what it printed: check_runs.txt.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from minespot.experiments import Config, TestSet  # noqa: E402
from minespot.flags import flags_for_frames  # noqa: E402
from minespot.pipeline import frames_for_test, frames_for_training, load_json  # noqa: E402
from minespot.scoring import curve, evaluate, grid_top, threshold_for_fppi, threshold_grid  # noqa: E402
from minespot.stats import paired_bootstrap_diff  # noqa: E402

SEEDS, TEST = (0, 1, 2), TestSet("amlid-test", "amlid", "test")
MODELS = {"all heights": Config("amlid-rgb", "amlid", 0, {}, "headline", (TEST,)),
          "low flights, 5-10 m": Config("amlid-low", "amlid", 0, {"band": "5-10 m"}, "shift", (TEST,)),
          "high flights, 15-20 m": Config("amlid-high", "amlid", 0, {"band": "15-20 m"}, "shift", (TEST,))}
HEIGHTS = {"all heights": [5, 10, 15, 20], "5-10 m": [5, 10], "15-20 m": [15, 20], "5 m": [5], "10 m": [10], "15 m": [15], "20 m": [20]}
ALL, LOW, HIGH = MODELS


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("scores", "december", "splits"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    a = ap.parse_args()
    amlid = (pd.read_csv(a.splits / "amlid_frames.csv", keep_default_na=False, na_values=[""]), pd.read_csv(a.splits / "amlid_items.csv"))
    halo = load_json(HERE.parents[1] / "outputs/tile_specs.json")["amlid"]["halo_min_px"]
    pictures, items = frames_for_test(TEST, amlid, None)
    given = pd.concat([pd.read_csv(HERE / d / "results.csv") for d in ("travis-rerun", "travis-height-test")])
    per_frame, checked = {}, 0
    for trained_on, config in MODELS.items():
        fv, iv = frames_for_training(config, "val", amlid, None)
        for seed in SEEDS:
            val, test = (pd.read_csv(a.scores / f"{config.name}-seed{seed}" / f"{s}.csv.gz") for s in ("val", "amlid-test"))
            grid = threshold_grid(val.score, 150, top=grid_top(len(iv), len(fv)))
            limit = threshold_for_fppi(curve(lambda t: flags_for_frames(val, t), grid, iv, fv, halo), 1.0)
            ev = evaluate(flags_for_frames(test, limit), items, pictures, halo).merge(pictures[["frame_id", "altitude"]], on="frame_id")
            per_frame[trained_on, seed] = ev
            for r in given[(given.trained_on == trained_on) & (given.seed == seed)].itertuples():
                g = ev[ev.altitude.isin(HEIGHTS[r.tested_at])]
                rebuilt = (limit, g.hits.sum() / g["items"].sum(), g.false_flags.sum() / len(g))
                assert np.allclose(rebuilt, (r.threshold, r.recall, r.fppi), atol=1e-9), (trained_on, seed, r.tested_at)
                checked += 1
    print(f"{checked} of {len(given)} rows rebuilt from the tile scores")
    for name, config in MODELS.items():
        f, i = frames_for_training(config, "train", amlid, None)
        print(f"trained on {name}: {len(f)} pictures with {len(i)} items")
    size = np.hypot(items.x2 - items.x1, items.y2 - items.y1).groupby(items.frame_id.map(pictures.set_index("frame_id").altitude)).median()
    print("median diagonal of an item in the test pictures, in pixels:", {f"{h:g} m": round(v, 1) for h, v in size.items()})

    tiles = 0
    for seed in SEEDS:
        for s in ("val", "amlid-test"):
            old, new = (pd.read_csv(p / f"amlid-rgb-seed{seed}" / f"{s}.csv.gz") for p in (a.december, a.scores))
            assert old.equals(new), f"seed {seed}, {s}: the rerun's scores differ from December 5's"
            tiles += len(new)
    print(f"the rerun: all {tiles} tile scores of its three models are the same as December 5's")

    rows = []
    for height, first, second in [("5-10 m", LOW, HIGH), ("15-20 m", HIGH, LOW), ("5 m", LOW, HIGH), ("10 m", LOW, HIGH),
                                  ("15 m", HIGH, LOW), ("20 m", HIGH, LOW), ("5-10 m", ALL, LOW), ("15-20 m", ALL, HIGH)]:
        for seed in SEEDS:
            x, y = (per_frame[m, seed][per_frame[m, seed].altitude.isin(HEIGHTS[height])] for m in (first, second))
            row = {"tested_at": height, "model": first, "minus_model": second, "seed": seed}
            for name, num, den in (("recall", "hits", "items"), ("false_flags", "false_flags", "frames")):
                row[name], row[f"{name}_low"], row[f"{name}_high"] = paired_bootstrap_diff(x, y, "frame_id", num, den, 2000, seed)
            rows.append(row)
    t = pd.DataFrame(rows).round(6)
    t.to_csv(HERE / "check_runs.csv", index=False)
    print(t.groupby(["tested_at", "model", "minus_model"], sort=False)[["recall", "recall_low", "false_flags"]].agg(
        {"recall": ["mean", "min", "max"], "recall_low": "min", "false_flags": "mean"}).round(3).to_string())


if __name__ == "__main__":
    main()
