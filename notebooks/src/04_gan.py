# %% [markdown]
# # 04 Generated tiles (P5's GAN at 128 × 128; Colab GPU)
#
# A class-conditional GAN of P5's design, one block larger, learns the anti-personnel tiles of the
# survey blend's training frames (metal and plastic), the rare and hard class. Then a controlled
# test: the CNN trained on real tiles only (notebook 02's run at the same blend) against real plus
# generated tiles, at the same number of training steps. Generated tiles are labelled as generated,
# get the real tiles' colour and the dataset's JPEG compression, and never enter validation or test.
# P5's check reports how well a small CNN tells generated tiles from held-out real ones.
#
# This is the first part dropped if compute or time runs short.
#
# Outputs: `checkpoints/gan.ckpt`, `figures/gan_samples.png`, `gan_summary.json`, and the runs
# `amlid-gan-seed*` in `scores/` and `models/`.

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
from dataclasses import replace
from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from minespot.experiments import CONFIGS, fill_blend
from minespot.gan import GANConfig, jpeg_quality, jpeg_roundtrip, match_colour, real_vs_generated, sample, train_gan
from minespot.pipeline import Runner, ensure_amlid, load_json, run_name, save_json, train_settings
from minespot.train import train_tile_cnn

AMLID_ROOT = ensure_amlid(DATA)
R = Runner(OUT, AMLID_ROOT, None, DEVICE, SMOKE)
SURVEY_BLEND = load_json(OUT / "survey_blend.json")["blend"]
FILLED = fill_blend(CONFIGS, SURVEY_BLEND)
TWIN = {0: "amlid-rgb", 20: "amlid-b20", 100: "amlid-thermal"}[SURVEY_BLEND]
SEEDS = (0, 1) if SMOKE else (0, 1, 2)

x, y, meta = R.tiles(FILLED[TWIN], "train")
vx, vy, vmeta = R.tiles(FILLED[TWIN], "val")
assert x.shape[1:3] == (128, 128), "the GAN makes 128 x 128 tiles"
ap = ((meta.label == 1) & meta.category.str.startswith("AP")).to_numpy()
real_ap, classes = x[ap], (meta.category[ap] == "AP-plastic").astype(int).to_numpy()
val_ap = vx[((vmeta.label == 1) & vmeta.category.str.startswith("AP")).to_numpy()]
print(f"survey blend {SURVEY_BLEND}%: {len(real_ap)} anti-personnel training tiles "
      f"({int((classes == 0).sum())} metal, {int((classes == 1).sum())} plastic); {len(val_ap)} in validation")

# %% [markdown]
# ## Train the GAN (checkpoint every epoch; resumes)

# %%
gcfg = (GANConfig(epochs=1, batch_size=max(2, min(8, len(real_ap))), seed=0, device=DEVICE, z_dim=16, base=4) if SMOKE
        else GANConfig(epochs=300, batch_size=64, lr=2e-4, beta1=0.5, seed=0, device=DEVICE, z_dim=128, base=64))
gan = train_gan(real_ap, classes, gcfg, OUT / "checkpoints" / "gan.ckpt")
hist = pd.DataFrame(gan["history"])
(OUT / "histories").mkdir(exist_ok=True)
hist.to_csv(OUT / "histories" / "gan.csv", index=False)
print(hist.tail(3).round(3).to_string(index=False))

# %% [markdown]
# ## Generated tiles: the real tiles' class mix, colour and JPEG compression

# %%
QUALITY = jpeg_quality(AMLID_ROOT / R.amlid[0].frame_id.iloc[0])


def generate(n, seed):
    mix = np.random.default_rng(seed).choice(classes, n, replace=True)
    return jpeg_roundtrip(match_colour(sample(gan["generator"], mix, n, seed=seed), real_ap), QUALITY)


fake = generate(len(real_ap), seed=0)
check_fake = generate(max(len(val_ap), 2), seed=1)
ACC = real_vs_generated(val_ap, check_fake, seed=0, device=DEVICE) if len(val_ap) >= 4 else float("nan")
print(f"JPEG quality {QUALITY}; a small CNN tells generated from held-out real tiles with accuracy {ACC:.3f}")
fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
for k in range(8):
    for row, src, label in ((0, real_ap, "real"), (1, fake, "generated")):
        ax = axes[row, k]
        if k < len(src):
            ax.imshow(src[k][..., :3])
        ax.set_axis_off()
        if k == 0:
            ax.set_title(label, loc="left", fontsize=9)
(OUT / "figures").mkdir(exist_ok=True)
fig.savefig(OUT / "figures" / "gan_samples.png", dpi=120, bbox_inches="tight")
plt.close(fig)

# %% [markdown]
# ## The controlled test: real plus generated, at the same number of training steps
# Generated tiles join the positives; negatives are still drawn at three per positive, so an epoch
# is longer, and the epochs are cut so the total number of steps matches the real-only run.

# %%
rows = []
for seed in SEEDS:
    cfg = train_settings("amlid", seed, SMOKE, DEVICE)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    per_epoch = lambda p: ceil((p + min(n_neg, round(cfg.neg_per_pos * p))) / cfg.batch_size)
    steps_real = cfg.epochs * per_epoch(n_pos)
    epochs = max(1, round(steps_real / per_epoch(n_pos + len(fake))))
    run = run_name("amlid-gan", seed)
    out = train_tile_cnn(np.concatenate([x, fake]), np.r_[y, np.ones(len(fake), int)], vx, vy,
                         replace(cfg, epochs=epochs), OUT / "checkpoints" / f"{run}.ckpt")
    model = out["model"]
    (OUT / "models").mkdir(exist_ok=True)
    torch.save({"arch": model.config, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "best_epoch": out["best_epoch"], "config": "amlid-gan", "seed": seed}, OUT / "models" / f"{run}.pt")
    pd.DataFrame(out["history"]).to_csv(OUT / "histories" / f"{run}.csv", index=False)
    R.score(run, model, FILLED["amlid-gan"])
    rows.append({"run": run, "epochs": epochs, "steps": epochs * per_epoch(n_pos + len(fake)), "real_only_steps": steps_real,
                 "generated_tiles": len(fake), "best_epoch": out["best_epoch"]})
print(pd.DataFrame(rows).to_string(index=False))
save_json({"survey_blend": SURVEY_BLEND, "real_ap_tiles": len(real_ap), "generated_tiles": len(fake),
           "jpeg_quality": QUALITY, "real_vs_generated_accuracy": ACC, "runs": rows}, OUT / "gan_summary.json")
