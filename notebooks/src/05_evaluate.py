# %% [markdown]
# # 05 Evaluation: one measure for both systems (CPU)
#
# Every detection becomes a point flag: the centre of a group of tiles above the threshold (own CNN
# and baselines) or of a YOLO26 box. An item is found when a flag falls within its halo (1.5 times
# its half-diagonal, never less than the dataset's tile stride), at most once; other flags are false
# flags. Thresholds are set on validation frames only, at 1 and at 0.1 false flags per image, and
# frozen for every test, the shifted ones included.
#
# Tables (in `tables/`): the camera move, the blends, the shifts, the GAN test, the baselines, the
# survey model by altitude, season, time of day and category, paired differences between the CNN and
# YOLO26s, and the headline without near-duplicate frames. Intervals: 95% from resampling test frames
# (AMLID) or whole sequences (SULAND); seeds as mean and range. Figures in `figures/`.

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
from PIL import Image

from minespot import plots
from minespot.experiments import CONFIGS, fill_blend
from minespot.flags import flags_for_frames
from minespot.pipeline import (Runner, ensure_amlid, frames_for_test, frames_for_training, load_json, load_scores,
                               run_name, save_json, score_path)
from minespot.scoring import curve, evaluate, flag_outcomes, grid_top, match_frame, threshold_for_fppi, threshold_grid
from minespot.stats import bootstrap_rate, paired_bootstrap_diff
from minespot.yolo_io import boxes_to_flags, headline_yolo, prediction_files, read_predictions

AMLID_ROOT = ensure_amlid(DATA)
R = Runner(OUT, AMLID_ROOT, None, DEVICE, SMOKE)
SURVEY_BLEND = load_json(OUT / "survey_blend.json")["blend"]
FILLED = fill_blend(CONFIGS, SURVEY_BLEND)
SURVEY = {0: "amlid-rgb", 20: "amlid-b20", 100: "amlid-thermal"}[SURVEY_BLEND]
TABLES, FIGS = OUT / "tables", OUT / "figures"
TABLES.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)
B = 300 if SMOKE else 2000                   # bootstrap resamples
NTH = 40 if SMOKE else 150                   # thresholds per curve
SEEDS = (0, 1) if SMOKE else (0, 1, 2)
TARGETS = (1.0, 0.1)
print("survey model:", SURVEY)

# %% [markdown]
# ## YOLO26's predictions
# The comparison repository exports one gzipped CSV per run and head (boxes at a confidence floor of
# 0.001, for the validation frames and every test set) to `yolo/` in the outputs folder. In smoke mode a stand-in
# made from the labels with noise exercises the code; it is never used in a full run.

# %%
YOLO_DIR = OUT / "yolo"
if SMOKE:
    rng = np.random.default_rng(0)
    rows = []
    for cname in ("amlid-rgb", "suland-rgb"):
        c = FILLED[cname]
        sets = [("val",) + frames_for_training(c, "val", R.amlid, R.suland)] + \
               [(t.name,) + frames_for_test(t, R.amlid, R.suland) for t in c.tests]
        for name, f, it in sets:
            for r in it.itertuples(index=False):
                if rng.random() < 0.8:
                    j = rng.normal(0, 3, 2)
                    rows.append([r.frame_id, r.x1 + j[0], r.y1 + j[1], r.x2 + j[0], r.y2 + j[1], rng.uniform(0.3, 1), 0,
                                 "nms", "none", cname, 0, "yolo26s-standin", name])
            for fid in f.frame_id:
                for _ in range(2):
                    x, y = rng.uniform(0, 400, 2)
                    rows.append([fid, x, y, x + 20, y + 20, rng.uniform(0, 0.6), 0, "nms", "none", cname, 0,
                                 "yolo26s-standin", name])
    YOLO_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=["frame_id", "x1", "y1", "x2", "y2", "conf", "cls", "head", "tile", "config", "seed",
                                "model", "test_set"]).to_csv(YOLO_DIR / "smoke_standin.csv", index=False)
FILES = prediction_files(YOLO_DIR)                     # read one at a time below, to bound memory
print(len(FILES), "YOLO26 prediction files:", [p.name for p in FILES])

# %% [markdown]
# ## Assess every run
# For each run: the validation curve, the frozen thresholds, then each test set at those thresholds,
# with bootstrap intervals (seeded by the run's seed).

# %%
GROUP = {"amlid": "frame_id", "suland": "video"}


def sets_of(config):
    out = {"val": frames_for_training(config, "val", R.amlid, R.suland) + (config.dataset,)}
    for t in config.tests:
        out[t.name] = frames_for_test(t, R.amlid, R.suland) + (t.dataset,)
    return out


def per_frame(flags, f, it, ds):
    ev = evaluate(flags, it, f, R.specs[ds]["halo_min_px"])
    return ev.merge(f[["frame_id", "video"]], on="frame_id") if ds == "suland" else ev


def summary(ev, ds, seed):
    cols = [c for c in ev.columns if c not in ("frame_id", "video")]
    g = ev.groupby("video")[cols].sum() if ds == "suland" else ev
    rec, fp = bootstrap_rate(g, "hits", "items", B, seed), bootstrap_rate(g, "false_flags", "frames", B, seed)
    return {"recall": rec[0], "recall_low": rec[1], "recall_high": rec[2], "fppi": fp[0], "fppi_low": fp[1],
            "fppi_high": fp[2], "frames": int(ev.frames.sum()), "items": int(ev["items"].sum())}


ROWS, EVS, CURVES = [], {}, {}


def assess(system, model, config, seed, fns, grids, keep_curves=False):
    sets = sets_of(config)
    if "val" not in fns:
        return
    fv, itv, dv = sets["val"]
    cv = curve(fns["val"], grids["val"], itv, fv, R.specs[dv]["halo_min_px"])
    th = {t: threshold_for_fppi(cv, t) for t in TARGETS}
    for name, (f, it, ds) in sets.items():
        if name == "val" or name not in fns:
            continue
        for target, t in th.items():
            ev = per_frame(fns[name](t), f, it, ds)
            EVS[(system, model, config.name, seed, name, target)] = ev
            ROWS.append({"system": system, "model": model, "config": config.name, "role": config.role, "seed": seed,
                         "test_set": name, "target_fppi": target, "threshold": t, **summary(ev, ds, seed)})
        if keep_curves:
            CURVES[(system, model, config.name, seed, name)] = curve(fns[name], grids[name], it, f, R.specs[ds]["halo_min_px"])


def grid_for(scores, sets, name):
    """Thresholds over the scores that can reach 10 false flags per image on this set (scoring.grid_top)."""
    f, it, _ = sets[name]
    return threshold_grid(scores, NTH, top=grid_top(len(it), len(f)))


def tile_fns(run, config):
    fns, grids, sets = {}, {}, sets_of(config)
    for name in ["val"] + [t.name for t in config.tests]:
        p = score_path(OUT, run, name)
        if p.exists():
            s = load_scores(p)
            fns[name], grids[name] = (lambda t, s=s: flags_for_frames(s, t)), grid_for(s.score, sets, name)
    return fns, grids


for config in FILLED.values():
    for seed in SEEDS:
        fns, grids = tile_fns(run_name(config.name, seed), config)
        assess("cnn", "own CNN", config, seed, fns, grids, keep_curves=(seed == 0 and config.role == "headline"))
    if config.role == "headline":
        for kind in ("logreg", "hgb"):
            fns, grids = tile_fns(run_name(config.name, 0, kind), config)
            assess("baseline", kind, config, 0, fns, grids)
for path in FILES:
    for (model, cname, seed, head, tile), p in read_predictions(path).groupby(["model", "config", "seed", "head", "tile"]):
        if cname not in FILLED:
            continue
        fns, grids, sets = {}, {}, sets_of(FILLED[cname])
        for name, q in p.groupby("test_set"):
            if name in sets:
                fns[name], grids[name] = (lambda t, q=q: boxes_to_flags(q, t)), grid_for(q.conf, sets, name)
        label = model if (head, tile) == ("nms", "none") else f"{model} ({head}, {tile})"
        assess("yolo26", label, FILLED[cname], int(seed), fns, grids, keep_curves=(int(seed) == 0))
RES = pd.DataFrame(ROWS)
RES.to_csv(TABLES / "results_all.csv", index=False)
print(len(RES), "rows;", RES.groupby(["system", "model"]).size().to_dict())

# %% [markdown]
# ## Seeds: mean and range; the first seed's interval

# %%
def by_seed(df):
    keys = ["system", "model", "config", "test_set", "target_fppi"]
    g = df.groupby(keys)
    out = g.agg(seeds=("seed", "nunique"), recall_mean=("recall", "mean"), recall_min=("recall", "min"),
                recall_max=("recall", "max"), fppi_mean=("fppi", "mean")).reset_index()
    first = df.sort_values("seed").groupby(keys).first()[["recall_low", "recall_high"]].reset_index()
    return out.merge(first, on=keys).rename(columns={"recall_low": "seed0_low", "recall_high": "seed0_high"})


SEEDED = by_seed(RES) if len(RES) else pd.DataFrame()
SEEDED.to_csv(TABLES / "results_by_seed.csv", index=False)


def pick(configs, tests=None, target=1.0):
    d = SEEDED[SEEDED.config.isin(configs) & (SEEDED.target_fppi == target)]
    return d if tests is None else d[d.test_set.isin(tests)]


HEAD = pick(["amlid-rgb", "suland-rgb"])
HEAD.to_csv(TABLES / "camera_move.csv", index=False)
BLENDS = pick(["amlid-rgb", "amlid-b20", "amlid-thermal", "amlid-stack4"], ["amlid-test"])
BLENDS.to_csv(TABLES / "blends.csv", index=False)
SHIFTS = pick([n for n, c in FILLED.items() if c.role == "shift"])
SHIFTS.to_csv(TABLES / "shifts.csv", index=False)
GAN = pick(["amlid-gan", SURVEY], ["amlid-test"])
GAN.to_csv(TABLES / "gan.csv", index=False)
GUARD = pick(["amlid-rgb", "amlid-rgb-guard"], ["amlid-test"])
GUARD.to_csv(TABLES / "guard_band.csv", index=False)
BASE = pick([n for n, c in FILLED.items() if c.role == "headline"])
BASE[BASE.system.isin(["cnn", "baseline"])].to_csv(TABLES / "baselines.csv", index=False)
print(HEAD[["system", "model", "config", "test_set", "recall_mean", "recall_min", "recall_max", "fppi_mean"]]
      .round(3).to_string(index=False))

# %% [markdown]
# ## The survey model by altitude, season, time of day and category
# At the threshold frozen at 1 false flag per image on validation; test frames keep their labelled
# altitude.

# %%
meta = R.amlid[0][["frame_id", "season", "time", "altitude", "band"]]
rows = []
for seed in SEEDS:
    ev = EVS.get(("cnn", "own CNN", SURVEY, seed, "amlid-test", 1.0))
    if ev is None:
        continue
    ev = ev.merge(meta, on="frame_id")
    for col in ("altitude", "season", "time"):
        for val, g in ev.groupby(col):
            rows.append({"seed": seed, "by": col, "group": f"{int(val)} m" if col == "altitude" else str(val),
                         **summary(g, "amlid", seed)})
    cats = sorted(c[len("items_"):] for c in ev.columns if c.startswith("items_"))
    for kind in ("AP", "AT"):
        it = sum(ev[f"items_{c}"] for c in cats if c.startswith(kind))
        hit = sum(ev[f"hits_{c}"] for c in cats if c.startswith(kind))
        g = pd.DataFrame({"hits": hit, "items": it, "false_flags": 0, "frames": 1})
        if int(g["items"].sum()):
            r = bootstrap_rate(g, "hits", "items", B, seed)
            rows.append({"seed": seed, "by": "category", "group": kind, "recall": r[0], "recall_low": r[1],
                         "recall_high": r[2]})
BREAK = pd.DataFrame(rows)
BREAK.to_csv(TABLES / "survey_breakdown.csv", index=False)
if len(BREAK):
    s0 = BREAK[BREAK.seed == 0]
    plots.intervals([f"{b}: {g}" for b, g in zip(s0.by, s0.group)], s0.recall, s0.recall_low, s0.recall_high,
                    FIGS / "survey_breakdown.png", f"Survey model ({SURVEY}, seed 0) on AMLID's test frames")
    print(s0[["by", "group", "recall", "recall_low", "recall_high"]].round(3).to_string(index=False))

# %% [markdown]
# ## Paired differences: own CNN minus YOLO26s on the same frames
# Resampling the same frames (AMLID) or sequences (SULAND) for both systems, seed by seed.

# %%
rows = []
for (system, model, cname, seed, name, target), ev in EVS.items():
    if system != "yolo26" or target != 1.0:
        continue
    mine = EVS.get(("cnn", "own CNN", cname, seed, name, target))
    if mine is None:
        continue
    ds = FILLED[cname].tests[[t.name for t in FILLED[cname].tests].index(name)].dataset
    group = GROUP[ds]
    est, lo, hi = paired_bootstrap_diff(mine, ev, group, "hits", "items", B, seed)
    rows.append({"yolo_model": model, "config": cname, "seed": seed, "test_set": name, "recall_diff": est,
                 "low": lo, "high": hi})
PAIRED = pd.DataFrame(rows)
PAIRED.to_csv(TABLES / "cnn_minus_yolo.csv", index=False)
print(PAIRED.round(3).to_string(index=False) if len(PAIRED) else "no YOLO26 runs to pair yet")

# %% [markdown]
# ## The headline without near-duplicate frames
# AMLID test frames whose 0% blend has a near-duplicate in training (notebook 01) are dropped, at
# every blend of the same frame.

# %%
nd = pd.read_csv(OUT / "checks" / "near_duplicates.csv")
dup_frames = set(nd[(nd.dataset == "amlid") & (nd.split == "test") & nd.near_duplicate].frame_id)
dup_base = set(R.amlid[0][R.amlid[0].frame_id.isin(dup_frames)].base_frame)
keep_ids = set(R.amlid[0][~R.amlid[0].base_frame.isin(dup_base)].frame_id)
rows = []
for (system, model, cname, seed, name, target), ev in EVS.items():
    if name == "amlid-test" and FILLED[cname].role == "headline":
        sub = ev[ev.frame_id.isin(keep_ids)]
        if len(sub):
            rows.append({"system": system, "model": model, "config": cname, "seed": seed, "target_fppi": target,
                         "dropped_frames": len(ev) - len(sub), **summary(sub, "amlid", seed)})
pd.DataFrame(rows).to_csv(TABLES / "headline_without_near_duplicates.csv", index=False)
print(f"{len(dup_base)} AMLID test frames dropped as near-duplicates")

# %% [markdown]
# ## AMLID's headline by distance to the nearest training frame
# AMLID's test frames sit inside the training sequences, about 2 s apart, so many have a training frame
# one or two frame numbers away. Recall at the frozen thresholds by that lag (notebook 01's `lag`), and
# the guard-band run (`amlid-rgb-guard`: no training frame within 2 of a validation or test frame) in
# `guard_band.csv`.

# %%
lag = R.amlid[0][["frame_id", "lag"]]
bucket = lambda v: "none in its sequence" if pd.isna(v) else ("1" if v <= 1 else "2" if v <= 2 else "3-5" if v <= 5 else "6+")
rows = []
for (system, model, cname, seed, name, target), ev in EVS.items():
    if name == "amlid-test" and (FILLED[cname].role == "headline" or cname == "amlid-rgb-guard"):
        e = ev.merge(lag, on="frame_id").assign(lag_bucket=lambda d: d.lag.map(bucket))
        for b, g in e.groupby("lag_bucket"):
            rows.append({"system": system, "model": model, "config": cname, "seed": seed, "target_fppi": target,
                         "lag": b, **summary(g, "amlid", seed)})
BY_LAG = pd.DataFrame(rows)
BY_LAG.to_csv(TABLES / "headline_by_lag.csv", index=False)
if len(BY_LAG):
    print(BY_LAG[BY_LAG.target_fppi == 1.0].groupby(["system", "model", "config", "lag"])
          .agg(frames=("frames", "first"), recall=("recall", "mean")).round(3).to_string())

# %% [markdown]
# ## Figures
# Recall against false flags on AMLID's test frames (seed 0), and the camera move: recall at the
# frozen 1-false-flag threshold, mean over seeds, for each system (the numbers are in the tables).

# %%
blends, versus = {}, {}
YOLO_LABEL = headline_yolo(RES[RES.system == "yolo26"].model.unique()) if len(RES) else None   # YOLO26s, not 26m
for (system, model, cname, seed, name), c in CURVES.items():
    if name != "amlid-test" or seed != 0:
        continue
    if system == "cnn" and cname in ("amlid-rgb", "amlid-b20", "amlid-thermal"):
        blends[{"amlid-rgb": "RGB (0%)", "amlid-b20": "20% thermal", "amlid-thermal": "thermal (100%)"}[cname]] = c
    if cname == "amlid-rgb" and (system == "cnn" or (system == "yolo26" and model == YOLO_LABEL)):
        versus["own CNN" if system == "cnn" else model] = c
if blends:
    plots.recall_fppi(blends, FIGS / "recall_fppi_blends.png", "AMLID test frames, own CNN by blend (seed 0)")
if len(versus) == 2:
    plots.recall_fppi(versus, FIGS / "recall_fppi_cnn_vs_yolo.png", "AMLID test frames, RGB: own CNN and YOLO26 (seed 0)")
TESTS = ["amlid-test", "amlid-test-rescaled", "suland-ita", "suland-ita-rescaled", "suland-usa", "suland-usa-rescaled"]
TEST_LABELS = ["AMLID\ntest", "AMLID test\nrescaled", "SULAND\nItaly", "SULAND Italy\nrescaled", "SULAND\nUS",
               "SULAND US\nrescaled"]
for system, model in (("cnn", "own CNN"), ("yolo26", YOLO_LABEL)):
    d = HEAD[(HEAD.system == system) & (HEAD.model == model)]
    if model is None or d.empty:
        continue
    grid = [[d[(d.config == r) & (d.test_set == t)].recall_mean.mean() for t in TESTS] for r in ("amlid-rgb", "suland-rgb")]
    plots.matrix(grid, ["AMLID RGB\n(drone)", "SULAND Italy\n(ground)"], TEST_LABELS, FIGS / f"camera_move_{system}.png",
                 f"The camera move: {model} (mean over seeds)")

# %% [markdown]
# ## A failure case for the paper
# The survey model's test frame with the most missed items, with its items and flags.

# %%
ev = EVS.get(("cnn", "own CNN", SURVEY, 0, "amlid-test", 1.0))
if ev is not None and len(ev):
    worst = ev.assign(missed=ev["items"] - ev.hits).sort_values(["missed", "false_flags"], ascending=False).iloc[0]
    fid = worst.frame_id
    s = load_scores(score_path(OUT, run_name(SURVEY, 0), "amlid-test"))
    th = RES[(RES.system == "cnn") & (RES.config == SURVEY) & (RES.seed == 0) & (RES.test_set == "amlid-test")
             & (RES.target_fppi == 1.0)].threshold.iloc[0]
    fl = flags_for_frames(s[s.frame_id == fid], th)
    it = R.amlid[1][R.amlid[1].frame_id == fid]
    fl = flag_outcomes(fl, it, pd.DataFrame({"frame_id": [fid]}), R.specs["amlid"]["halo_min_px"]) if len(fl) else fl.assign(hit=False)
    found, _ = match_frame(fl, it, R.specs["amlid"]["halo_min_px"])
    plots.frame_with_flags(np.asarray(Image.open(AMLID_ROOT / fid).convert("RGB")), it, fl, found,
                           FIGS / "failure_case.png", f"{fid}: {int(worst['items'] - worst.hits)} of {int(worst['items'])} items missed")
    print("failure case:", fid)
save_json({"survey_model": SURVEY, "runs_assessed": int(RES[["system", "model", "config", "seed"]].drop_duplicates().shape[0]) if len(RES) else 0},
          TABLES / "summary.json")
