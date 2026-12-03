# %% [markdown]
# # 02 Training the tile CNN (Colab GPU)
#
# Trains Travis's own tile classifier for every configuration and seed, with a checkpoint after each
# epoch so a run resumes after a disconnect, and scores each run's validation frames and test sets.
# Order: the headline (AMLID's RGB, 20% and thermal blends, and SULAND Italy), then the survey blend
# is chosen on validation, then the shift pairs and the four-channel try at that blend. The GAN run
# is in notebook 04.
#
# Each configuration is first trained for one epoch and timed, and the estimate for the full run is
# printed, so the total can be checked against the month's Colab units before it is spent.
#
# Outputs: `checkpoints/`, `models/*.pt` (best weights), `histories/*.csv`, `scores/<run>/*.csv.gz`,
# `runs.csv` and `survey_blend.json`.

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
import time

import numpy as np
import pandas as pd
import torch

from minespot.data.remotezip import LocalZip, RemoteZip
from minespot.data.suland import IMAGES_URL
from minespot.experiments import CONFIGS, fill_blend
from minespot.flags import flags_for_frames
from minespot.pipeline import (Runner, ensure_amlid, ensure_suland_images, frames_for_training, load_json, load_scores,
                               run_name, save_json, score_path, train_settings, time_estimate)
from minespot.scoring import curve, grid_top, recall_at_fppi, threshold_grid
from minespot.train import TrainConfig, train_tile_cnn

if torch.cuda.is_available():                 # the G4's RTX PRO 6000 Blackwell is sm_120
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    print(torch.cuda.get_device_name(0), arch, "| this PyTorch has kernels for", torch.cuda.get_arch_list())
    assert arch in torch.cuda.get_arch_list(), f"this PyTorch build has no kernels for {arch}"
else:
    print("No GPU: a CPU run" + (" (smoke mode)" if SMOKE else ""))

# %%
AMLID_ROOT = ensure_amlid(DATA)
SULAND_ZIP = RemoteZip(IMAGES_URL) if SMOKE else LocalZip(ensure_suland_images(DATA))
R = Runner(OUT, AMLID_ROOT, SULAND_ZIP, DEVICE, SMOKE)
CHECKS = load_json(OUT / "checks" / "summary.json")
SEEDS = (0, 1) if SMOKE else (0, 1, 2)
# TIME_ONLY: train one epoch of each headline configuration's first seed (kept: the full run resumes from
# it), estimate the other configurations from their number of training tiles, print the hours for every
# run, and stop. Set it to False to train.
TIME_ONLY = os.environ.get("TIME_ONLY") == "1"
TIMING = OUT / "timing.json"
TIMES = load_json(TIMING) if TIMING.exists() else {}
TILES = {}


def train_config(dataset: str, seed: int) -> TrainConfig:
    return train_settings(dataset, seed, SMOKE, DEVICE)

# %% [markdown]
# ## One run: time an epoch, train with resume, keep the best weights, score
# The best epoch is the one with the lowest class-weighted validation loss. Its weights are saved
# to `models/` (small enough to ship); the tile scores of the validation frames and of every test set
# go to `scores/<run>/`.

# %%
RUNS = OUT / "runs.csv"


def run_one(config, seed: int) -> bool:
    run = run_name(config.name, seed)
    ckpt = OUT / "checkpoints" / f"{run}.ckpt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    x, y, _ = R.tiles(config, "train")
    vx, vy, _ = R.tiles(config, "val")
    if (y == 1).sum() == 0 or (vy == 1).sum() == 0:
        print(f"{run}: no positive tiles in its training or validation frames here; skipped")
        return False
    cfg = train_config(config.dataset, seed)
    TILES.setdefault(config.name, len(x))
    if not ckpt.exists():
        first = train_tile_cnn(x, y, vx, vy, cfg, ckpt, stop_after=1)
        sec = first["history"][-1]["seconds"]
        print(f"{run}: one epoch {sec:.1f} s on {len(x):,} tiles; the full run about {sec * cfg.epochs / 60:.1f} min")
        if config.name not in TIMES:
            TIMES[config.name] = sec
            save_json(TIMES, TIMING)
    if TIME_ONLY:
        return False
    out = train_tile_cnn(x, y, vx, vy, cfg, ckpt)
    model = out["model"]
    (OUT / "models").mkdir(exist_ok=True)
    torch.save({"arch": model.config, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "best_epoch": out["best_epoch"], "config": config.name, "seed": seed}, OUT / "models" / f"{run}.pt")
    (OUT / "histories").mkdir(exist_ok=True)
    pd.DataFrame(out["history"]).to_csv(OUT / "histories" / f"{run}.csv", index=False)
    t0 = time.time()
    R.score(run, model, config, batch_size=1024)
    row = {"run": run, "config": config.name, "role": config.role, "blend": config.blend, "seed": seed,
           "epochs": cfg.epochs, "best_epoch": out["best_epoch"], "best_val_loss": out["best_val_loss"],
           "train_seconds": sum(h["seconds"] for h in out["history"]), "score_seconds": round(time.time() - t0, 1),
           "train_tiles": len(x), "gpu": VERSIONS["gpu"]}
    old = pd.read_csv(RUNS) if RUNS.exists() else pd.DataFrame()
    pd.concat([old[old.run != run] if len(old) else old, pd.DataFrame([row])]).to_csv(RUNS, index=False)
    print(f"{run}: best epoch {out['best_epoch']}, validation loss {out['best_val_loss']:.4f}")
    return True

# %% [markdown]
# ## The headline: three AMLID blends and SULAND Italy

# %%
for name in ("amlid-rgb", "amlid-b20", "amlid-thermal", "suland-rgb"):
    for seed in (SEEDS[:1] if TIME_ONLY else SEEDS):
        run_one(CONFIGS[name], seed)
    R.clear()
if TIME_ONLY:
    stand_in = fill_blend(CONFIGS, 0)          # the shift runs' blend is chosen below; blend 0 stands in for timing
    rest = [n for n, c in stand_in.items() if c.dataset == "amlid" and c.role in ("shift", "exploratory")
            and n not in TIMES and (n != "amlid-stack4" or CHECKS.get("stack4_ok"))]
    for name in rest:                          # an epoch's time grows with the number of training tiles
        TIMES[name] = TIMES["amlid-rgb"] * len(R.tiles(stand_in[name], "train")[1]) / TILES["amlid-rgb"]
    R.clear()
    EST = time_estimate(TIMES, {n: train_config(stand_in[n].dataset, 0).epochs for n in TIMES}, SEEDS)
    print(EST.round(2).to_string(index=False))
    print(f"notebook 02 in all: about {EST.attrs['total_hours']:.1f} GPU hours (the G4 is reported at 9 to 10 Colab "
          f"units an hour), before scoring; the GAN (notebook 04) and YOLO26 are timed in their own notebooks")
    raise SystemExit("time-only pass done: set TIME_ONLY = False (or leave the TIME_ONLY variable unset) to train")

# %% [markdown]
# ## The survey blend
# The survey model is the own CNN on all of AMLID's training conditions at the blend with the best
# validation recall at 1 false flag per image (mean over seeds), chosen here before any test score is
# read.

# %%
def val_recall(config, seed, fppi=1.0):
    scores = load_scores(score_path(OUT, run_name(config.name, seed), "val"))
    f, it = frames_for_training(config, "val", R.amlid, R.suland)
    grid = threshold_grid(scores.score, 60 if SMOKE else 200, top=grid_top(len(it), len(f)))
    c = curve(lambda t: flags_for_frames(scores, t), grid, it, f, R.specs[config.dataset]["halo_min_px"])
    return recall_at_fppi(c, fppi)


blend_of = {"amlid-rgb": 0, "amlid-b20": 20, "amlid-thermal": 100}
recall = {n: float(np.nanmean([val_recall(CONFIGS[n], s) for s in SEEDS])) for n in blend_of}
SURVEY_BLEND = blend_of[max(recall, key=lambda n: -1 if np.isnan(recall[n]) else recall[n])]
save_json({"blend": SURVEY_BLEND, "validation_recall_at_1_fppi": recall, "seeds": list(SEEDS)}, OUT / "survey_blend.json")
print("validation recall at 1 false flag per image:", recall, "-> survey blend", SURVEY_BLEND)

# %% [markdown]
# ## Shift pairs, the guard band and the four-channel try, at the survey blend
# Each shift trains one model away from the test condition and one in it: altitude band (inferred
# for training frames), season and time of day. The four-channel stack (RGB and thermal) runs only if
# notebook 01's shift test found the thermal image on the blends' pixel grid; it is exploratory.

# %%
FILLED = fill_blend(CONFIGS, SURVEY_BLEND)
for name in ("amlid-low", "amlid-high", "amlid-may", "amlid-january", "amlid-noon", "amlid-presunset"):
    for seed in SEEDS:
        run_one(FILLED[name], seed)
R.clear()
for seed in SEEDS:                             # AMLID RGB without training frames next to an evaluation frame
    run_one(FILLED["amlid-rgb-guard"], seed)
R.clear()
if CHECKS.get("stack4_ok"):
    for seed in SEEDS:
        run_one(FILLED["amlid-stack4"], seed)
    R.clear()
else:
    print("four-channel try not run: the shift test did not find the thermal image on the blends' grid")
print(pd.read_csv(RUNS)[["run", "best_epoch", "train_seconds", "score_seconds"]].to_string(index=False))
