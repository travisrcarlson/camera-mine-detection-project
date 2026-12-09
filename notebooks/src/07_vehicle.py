# %% [markdown]
# # 07 The vehicle use: the STOP rule (CPU)
#
# A camera ahead of a vehicle: SULAND's ground-level sequences are played in frame order. STOP when
# a flag above the threshold falls in the same coarse image cell (or a neighbouring one) in at least
# k of the last n frames; one STOP per cell per n frames. No language model: a stop has to be
# immediate and the same every time. Threshold, k and n are chosen on the Italian validation
# sequences only, for the highest detection rate with at most 1 false stop per 1,000 frames (about
# one every three minutes at 6 frames per second), then frozen for every test: Italy's test
# sequences, the US sequences, and the drone-trained model on the same video. The thresholds tried
# are 40 quantiles of the validation scores, refined among the highest scores (every distinct value
# of the 80 highest, and 120 quantiles from the grid's fourth-highest step), where such a cap is met:
# the first run's grid had no threshold between the 873rd-highest validation tile and the highest.
#
# Outputs (in `vehicle/`): the trade-off tables and figures, the results, and the stop logs.

# %%
import os, sys, subprocess
from pathlib import Path
if "google.colab" in sys.modules:                      # Colab: clone the repository once per session
    _here = Path("/content/camera-mine-detection-project")
    if not _here.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/travisrcarlson/camera-mine-detection-project",
                        str(_here)], check=True)
    os.chdir(_here)
_root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "minespot").is_dir())
sys.path.insert(0, str(_root))
from minespot.pipeline import environment, print_versions
ENV = environment()
SMOKE, DATA, OUT, DEVICE = ENV["SMOKE"], ENV["DATA"], ENV["OUT"], ENV["DEVICE"]
VERSIONS = print_versions()
print(f"smoke: {SMOKE}; data: {DATA}; outputs: {OUT}; device: {DEVICE}")

# %%
import numpy as np
import pandas as pd

from minespot import plots
from minespot.experiments import CONFIGS
from minespot.flags import flags_for_frames
from minespot.pipeline import Runner, load_scores, run_name, save_json, score_path
from minespot.scoring import grid_top, refine_top, threshold_grid
from minespot.vehicle.stoprule import cell_from_spec, choose_operating_point, encounters, stop_events, vehicle_metrics
from minespot.yolo_io import boxes_to_flags, default_head, prediction_files, read_predictions

R = Runner(OUT, None, None, DEVICE, SMOKE)
FRAMES, ITEMS = R.suland
CELL = cell_from_spec(R.specs["suland"])             # a coarse cell is the tile stride (half a frame tile)
VEH = OUT / "vehicle"
VEH.mkdir(exist_ok=True)
SEEDS = (0, 1) if SMOKE else (0, 1, 2)
NTH = 8 if SMOKE else 40
TOP_N, REGION_N = (8, 12) if SMOKE else (80, 120)   # thresholds added among the highest scores
KN = [(k, n) for n in (3, 5, 8) for k in (1, 2, 3) if k <= n]
SETS = {"val": FRAMES[FRAMES.split == "val"], "suland-ita": FRAMES[FRAMES.split == "test"],
        "suland-usa": FRAMES[FRAMES.split == "usa"]}
TOPS = {k: grid_top(int(ITEMS.frame_id.isin(v.frame_id).sum()), len(v)) for k, v in SETS.items()}
print({k: len(v) for k, v in SETS.items()}, "frames; coarse cell", CELL, "px")

# %% [markdown]
# ## The scorers
# The own CNN trained on SULAND Italy; the drone-trained CNN (AMLID RGB) on the same video, as filmed
# and rescaled; and YOLO26 when its predictions are in `yolo/`.

# %%
def tile_scorer(run, names):
    out = {}
    for key, name in names.items():
        p = score_path(OUT, run, name)
        if p.exists():
            s = load_scores(p)
            out[key] = ((lambda t, s=s: flags_for_frames(s, t)),
                        refine_top(s.score, threshold_grid(s.score, NTH, top=TOPS[key]), TOP_N, REGION_N))
    return out


SCORERS = {}
for seed in SEEDS:
    SCORERS[("own CNN, Italy-trained", seed)] = tile_scorer(run_name("suland-rgb", seed),
                                                           {"val": "val", "suland-ita": "suland-ita", "suland-usa": "suland-usa"})
    for suffix, label in (("", "as filmed"), ("-rescaled", "rescaled")):
        SCORERS[(f"own CNN, drone-trained, {label}", seed)] = tile_scorer(
            run_name("amlid-rgb", seed), {"val": "suland-val" + suffix, "suland-ita": "suland-ita" + suffix,
                                          "suland-usa": "suland-usa" + suffix})
YOLO_DIR = OUT / "yolo"
for path in prediction_files(YOLO_DIR):                 # the default head only (the headline setting)
    if SMOKE and "standin" not in path.name:
        continue
    y = default_head(read_predictions(path))
    if "test_set" not in y:
        continue
    for (model, cname, seed), q in y.groupby(["model", "config", "seed"]):
        names = {"val": "val", "suland-ita": "suland-ita", "suland-usa": "suland-usa"} if cname == "suland-rgb" else None
        if names is None:
            continue
        SCORERS[(f"{model}, Italy-trained", int(seed))] = {
            key: ((lambda t, g=g: boxes_to_flags(g, t)),
                  refine_top(g.conf, threshold_grid(g.conf, NTH, top=TOPS[key]), TOP_N, REGION_N))
            for key, g in ((k, q[q.test_set == v]) for k, v in names.items()) if len(g)}
SCORERS = {k: v for k, v in SCORERS.items() if "val" in v}
print(len(SCORERS), "scorers:", sorted({k[0] for k in SCORERS}))

# %% [markdown]
# ## Operating point on the Italian validation sequences, then frozen tests

# %%
rows, ops = [], {}
for (label, seed), sc in SCORERS.items():
    fn, ths = sc["val"]
    val_items = ITEMS[ITEMS.frame_id.isin(SETS["val"].frame_id)]
    op = choose_operating_point(fn, SETS["val"], val_items, [{"threshold": t, "k": k, "n": n} for t in ths for k, n in KN],
                                max_false_per_1000=1.0, cell_px=CELL)
    ops[(label, seed)] = op
    op["table"].assign(scorer=label, seed=seed).to_csv(VEH / f"tradeoff_val_{label.replace(', ', '_').replace(' ', '-')}_seed{seed}.csv", index=False)
    if seed == 0:
        plots.tradeoff(op["table"], op, VEH / f"tradeoff_{label.replace(', ', '_').replace(' ', '-')}.png",
                       f"{label}: Italian validation sequences")
    for name in ("suland-ita", "suland-usa"):
        if name not in sc:
            continue
        fn_t, _ = sc[name]
        f = SETS[name]
        it = ITEMS[ITEMS.frame_id.isin(f.frame_id)]
        stops = stop_events(fn_t(op["threshold"]), f, CELL, op["threshold"], op["k"], op["n"])
        stops.to_csv(VEH / f"stops_{label.replace(', ', '_').replace(' ', '-')}_seed{seed}_{name}.csv", index=False)
        m = vehicle_metrics(stops, encounters(it, f), it, f, CELL)
        rows.append({"scorer": label, "seed": seed, "test_set": name, "threshold": op["threshold"], "k": op["k"],
                     "n": op["n"], "meets_cap_on_validation": op["meets_cap"], **m})
RESULTS = pd.DataFrame(rows)
RESULTS.to_csv(VEH / "vehicle_results.csv", index=False)
if len(RESULTS):
    agg = RESULTS.groupby(["scorer", "test_set"]).agg(seeds=("seed", "nunique"), pd_mean=("pd", "mean"), pd_min=("pd", "min"),
                                                      pd_max=("pd", "max"), false_per_1000=("false_per_1000", "mean"),
                                                      warning_median=("warning_frames_median", "mean")).reset_index()
    agg.to_csv(VEH / "vehicle_by_seed.csv", index=False)
    print(agg.round(3).to_string(index=False))

# %% [markdown]
# ## The k-of-n trade-off on the test sequences at the frozen threshold
# Reported in full, as the design asks; the operating point itself stays the one chosen on validation.

# %%
rows = []
for (label, seed), sc in SCORERS.items():
    if seed != 0:
        continue
    op = ops[(label, seed)]
    for name in ("suland-ita", "suland-usa"):
        if name not in sc:
            continue
        f = SETS[name]
        it = ITEMS[ITEMS.frame_id.isin(f.frame_id)]
        flags = sc[name][0](op["threshold"])
        for k, n in KN:
            m = vehicle_metrics(stop_events(flags, f, CELL, op["threshold"], k, n), encounters(it, f), it, f, CELL)
            rows.append({"scorer": label, "test_set": name, "k": k, "n": n, **m})
pd.DataFrame(rows).to_csv(VEH / "kn_tradeoff_test.csv", index=False)
save_json({"cell_px": CELL, "operating_points": {f"{l} seed {s}": {k: v for k, v in o.items() if k != "table"}
                                                for (l, s), o in ops.items()}}, VEH / "summary.json")
