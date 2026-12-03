# %% [markdown]
# # 03 The baseline floor (P3)
#
# Logistic regression and gradient-boosted trees from scikit-learn on simple features of each tile
# (per channel: mean, spread, the centre against the ring around it, and edge strength), trained on
# the same tiles as the headline CNNs and scored through the same flags and scoring. Every model has
# to beat this floor. CPU is enough.
#
# Outputs: `scores/logreg-<config>-seed0/` and `scores/hgb-<config>-seed0/`.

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
import pandas as pd

from minespot.baseline import baseline_scores, fit_baselines, tile_features
from minespot.data.remotezip import LocalZip, RemoteZip
from minespot.data.suland import IMAGES_URL
from minespot.experiments import CONFIGS
from minespot.pipeline import Runner, ensure_amlid, ensure_suland_images, run_name

AMLID_ROOT = ensure_amlid(DATA)
SULAND_ZIP = RemoteZip(IMAGES_URL) if SMOKE else LocalZip(ensure_suland_images(DATA))
R = Runner(OUT, AMLID_ROOT, SULAND_ZIP, DEVICE, SMOKE)

# %%
rows = []
for name in ("amlid-rgb", "amlid-b20", "amlid-thermal", "suland-rgb"):
    config = CONFIGS[name]
    x, y, _ = R.tiles(config, "train")
    if (y == 1).sum() == 0:
        print(f"{name}: no positive tiles here; skipped")
        continue
    models = fit_baselines(tile_features(x), y, seed=0)
    for kind, model in models.items():
        run = run_name(name, 0, kind)
        R.score(run, lambda tiles, m=model: baseline_scores(m, tiles), config, batch_size=4096)
        rows.append({"run": run, "config": name, "model": kind, "train_tiles": len(x), "positives": int((y == 1).sum())})
        print(run, "scored")
    R.clear()
pd.DataFrame(rows).to_csv(OUT / "baseline_runs.csv", index=False)
