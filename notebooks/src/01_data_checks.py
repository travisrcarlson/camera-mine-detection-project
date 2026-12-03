# %% [markdown]
# # 01 Data and checks
#
# Downloads and checks both datasets, indexes them, fixes the splits, and runs the checks that come
# before any model (P1's practice): checksums, the structure of AMLID's blends, how well the blends
# line up, item sizes, the tile sizes and scoring halos they set, the altitude band inferred for
# training frames, and near-duplicate frames across splits (P4's check).
#
# - **AMLID** (Zenodo record 18001447, CC BY 4.0): drone frames of a seeded test site in eleven
#   RGB–thermal blends. Only the published test split carries an altitude.
# - **SULAND v2** (Hugging Face, revision 36f054cd, CC BY 4.0): ground-level video frames of PFM-1 and
#   PMA-2 surrogates; Italy for training and testing, the US sequences as the shifted test.
#
# Outputs: `splits/*.csv`, `tile_specs.json`, `checks/*.csv` and `checks/summary.json`.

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

from minespot.data.amlid import altitude_from_size, check_structure
from minespot.data.checks import average_hash, blend_alignment, blend_shift_test, box_size_profile, near_duplicates
from minespot.data.remotezip import LocalZip, RemoteZip
from minespot.data.suland import IMAGES_URL, index_gaps
from minespot.pipeline import (amlid_loader, amlid_tables, ensure_amlid, ensure_suland_images, ensure_suland_labels,
                               longer_sides, save_json, smoke_subset_amlid, smoke_subset_suland, spec_to_dict,
                               suland_loader, suland_tables, tile_spec_from_items)

CHECKS = OUT / "checks"
CHECKS.mkdir(parents=True, exist_ok=True)
SUMMARY = {"versions": VERSIONS}

# %% [markdown]
# ## AMLID: download, checksum, index
# The archive (2,023,555,007 bytes) is checked against Zenodo's MD5 before it is unpacked. The index
# reads every image and its Pascal VOC file and reports what it leaves out.

# %%
AMLID_ROOT = ensure_amlid(DATA)
amlid_frames, amlid_items, report = amlid_tables(AMLID_ROOT, seed=0)
structure = check_structure(amlid_frames)
print("structure:", structure)
print({k: len(v) for k, v in report.items()}, "left out:", report["images_without_labels"][:3], report["labels_without_images"])
SUMMARY["amlid_structure"], SUMMARY["amlid_left_out"] = structure, report
assert structure["all_blends_present"] and structure["base_frames_in_two_splits"] == 0

# %% [markdown]
# ## SULAND v2: labels and frame order
# The label archive holds the COCO files; frames are ordered by the index in their file names, and
# gaps in that numbering are listed (the stop rule counts frames by index).

# %%
labels_zip = ensure_suland_labels(DATA)
suland_frames, suland_items = suland_tables(labels_zip)
print(suland_frames.groupby("split").size().to_dict(), "items:", len(suland_items))
gaps = index_gaps(suland_frames)
gaps.to_csv(CHECKS / "suland_index_gaps.csv", index=False)
print("videos with gaps in their numbering:", int((gaps.missing > 0).sum()), "of", len(gaps))
SUMMARY["suland_frames"] = suland_frames.groupby("split").size().to_dict()

# %% [markdown]
# In smoke mode a few real frames stand in for each split: SULAND's images are then read from the
# archive on Hugging Face by HTTP range requests, as in P5; a full run reads the 16.7 GB archive
# from the runtime's disk after checking its SHA-256.

# %%
if SMOKE:
    amlid_frames, amlid_items = smoke_subset_amlid(amlid_frames, amlid_items)
    suland_frames, suland_items = smoke_subset_suland(suland_frames, suland_items)
    SULAND_ZIP = RemoteZip(IMAGES_URL)
else:
    SULAND_ZIP = LocalZip(ensure_suland_images(DATA))
SPLITS = OUT / "splits"
SPLITS.mkdir(parents=True, exist_ok=True)
amlid_frames.to_csv(SPLITS / "amlid_frames.csv", index=False)
amlid_items.to_csv(SPLITS / "amlid_items.csv", index=False)
suland_frames.to_csv(SPLITS / "suland_frames.csv", index=False)
suland_items.to_csv(SPLITS / "suland_items.csv", index=False)
base = amlid_frames.drop_duplicates("base_frame")
print("AMLID base frames by split:", base.groupby("split").size().to_dict())
print(pd.crosstab([base.season, base.time], [base.split, base.band]))

# %% [markdown]
# ## Blend alignment
# Is each blend the 0% (RGB) and 100% (thermal) images mixed at its level? Two measures at the 50%
# blend: the residual of a plain mix at the nominal level, and the shift test, the residual of a
# free mix (offset and weights fitted) with the thermal image shifted by up to 6 px, on the frame's
# central 256 × 320 px. A frame is aligned when the unshifted residual is within 2% of the best one.
# The four-channel stack (exploratory) runs when at least 85% of the sampled frames are aligned;
# offset frames are listed by sequence.

# %%
load = amlid_loader(AMLID_ROOT)
by_blend = amlid_frames.set_index(["base_frame", "blend"]).frame_id
rng = np.random.default_rng(1)
n_check = min(6 if SMOKE else 40, amlid_frames.base_frame.nunique())
rows = []
for bf in rng.choice(amlid_frames.base_frame.unique(), n_check, replace=False):
    i0, i100, i50 = (load(by_blend[(bf, b)])[128:384, 160:480] for b in (0, 100, 50))
    a, sh = blend_alignment(i0, i100, i50, alpha=0.5), blend_shift_test(i0, i100, i50, max_shift=6)
    rows.append({"base_frame": bf, "sequence": bf.rsplit("_", 1)[0], "fitted_alpha": a["alpha"],
                 "nominal_residual": a["nominal_residual"],
                 "best_dx": sh["best_shift"][0], "best_dy": sh["best_shift"][1], "residual_at_zero": sh["residual_at_zero"],
                 "residual_at_best": sh["residual_at_best"]})
alignment = pd.DataFrame(rows)
alignment["aligned"] = alignment.residual_at_zero <= 1.02 * alignment.residual_at_best
alignment.to_csv(CHECKS / "blend_alignment.csv", index=False)
STACK4_OK = bool(alignment.aligned.mean() >= 0.85)
print(alignment.round(3).to_string(index=False))
print(f"aligned: {int(alignment.aligned.sum())} of {len(alignment)}; offset frames by sequence:",
      alignment[~alignment.aligned].groupby("sequence").size().to_dict())
print("four-channel stack runs (exploratory):", STACK4_OK)
SUMMARY["stack4_ok"] = STACK4_OK
SUMMARY["alignment"] = {"aligned": int(alignment.aligned.sum()), "checked": int(len(alignment)),
                        "offset_sequences": alignment[~alignment.aligned].sequence.unique().tolist()}

# %% [markdown]
# ## Item sizes, tile sizes and halos
# The longer side of each box in pixels, by altitude (AMLID's test frames) and by split. A tile is
# twice the items' longer side at the 99th percentile of the training items, rounded up to 32 px,
# and shown to the CNN at 128 × 128; the stride is half a tile. The halo for scoring is 1.5 times an
# item's half-diagonal, and never less than the tile stride in frame pixels; both are fixed here,
# before any result.

# %%
a_it = amlid_items.merge(amlid_frames[["frame_id", "split", "blend", "altitude", "band"]], on="frame_id")
a_it = a_it[a_it.blend == 0].assign(kind=lambda d: d.category.str[:2])
s_it = suland_items.merge(suland_frames[["frame_id", "split", "video"]], on="frame_id")
sizes = pd.concat([box_size_profile(a_it, ["split", "altitude", "kind"]).assign(dataset="amlid"),
                   box_size_profile(s_it, ["split", "category"]).assign(dataset="suland")])
sizes.to_csv(CHECKS / "box_sizes.csv", index=False)
print(sizes.round(1).to_string(index=False))
SPECS = {}
for name, it in (("amlid", a_it[a_it.split == "train"]), ("suland", s_it[s_it.split == "train"])):
    spec = tile_spec_from_items(it, input_px=128)
    SPECS[name] = {**spec_to_dict(spec), "frame_tile_px": spec.frame_tile_px, "halo_min_px": spec.frame_stride_px,
                   "median_px": float(np.median(longer_sides(it)))}
save_json(SPECS, OUT / "tile_specs.json")
print(SPECS)

# %% [markdown]
# ## The altitude band of training frames
# AMLID's training folders carry no altitude. A frame's band (5–10 m or 15–20 m) is inferred from the
# median longer side of its anti-tank items, against the labelled test frames; its accuracy on those
# test frames is reported here.

# %%
alt = altitude_from_size(amlid_frames, amlid_items)
te = alt[alt.split == "test"].dropna(subset=["altitude_inferred"])
band_of = {5: "5-10 m", 10: "5-10 m", 15: "15-20 m", 20: "15-20 m"}
acc = {"exact": float((te.altitude_inferred == te.altitude).mean()),
       "band": float((te.band_inferred == te.altitude.map(band_of)).mean()), "test_frames": int(len(te))}
print("inferred altitude on the labelled test frames:", acc)
SUMMARY["altitude_inference"] = acc
alt.to_csv(CHECKS / "altitude_from_size.csv", index=False)

# %% [markdown]
# ## Near-duplicates across splits (P4's setting)
# An 8 × 8 average hash per frame; a frame is a near-duplicate when another split holds a frame
# within 4 of 64 bits. AMLID is checked at the 0% blend; SULAND's validation, test and US frames
# against its training frames. Results are also reported without these frames (notebook 05).

# %%
a0 = amlid_frames[amlid_frames.blend == 0]
cache = {}


def amlid_image(fid):
    if fid not in cache:
        cache[fid] = Image.open(AMLID_ROOT / fid).convert("RGB")
    return cache[fid]


dups = []
for split in ("val", "test"):
    nd = near_duplicates(a0[a0.split == "train"], a0[a0.split == split], amlid_image, max_distance=4, size=8)
    dups.append(nd.assign(dataset="amlid", split=split))
s_load = suland_loader(SULAND_ZIP)
s_hash = {}


def suland_image(fid):
    return Image.fromarray(s_load(fid))


for split in ("val", "test", "usa"):
    nd = near_duplicates(suland_frames[suland_frames.split == "train"], suland_frames[suland_frames.split == split],
                         suland_image, max_distance=4, size=8)
    dups.append(nd.assign(dataset="suland", split=split))
dups = pd.concat(dups, ignore_index=True)
dups.to_csv(CHECKS / "near_duplicates.csv", index=False)
SUMMARY["near_duplicates"] = {f"{d}/{sp}": {"near_duplicates": int(g.near_duplicate.sum()), "frames": int(len(g))}
                              for (d, sp), g in dups.groupby(["dataset", "split"])}
print(dups.groupby(["dataset", "split"]).near_duplicate.agg(["sum", "size"]))

# %% [markdown]
# ## AMLID: how close evaluation frames sit to training frames
# Test frames lie inside the training sequences, frames about 2 s apart, and items move only some tens
# of pixels between neighbouring frames, so the hash check above catches few of the frames next to a
# training frame. For each validation and test frame, the lag in frame numbers to the nearest training
# frame of its sequence; notebook 05 reports the headline by lag, and the guard-band run leaves out
# training frames within 2 of an evaluation frame (`near_eval`).

# %%
b0 = amlid_frames[amlid_frames.blend == 0]
lag_rows = b0[b0.split != "train"].assign(lag_bucket=lambda d: d.lag.map(
    lambda v: "none in its sequence" if pd.isna(v) else ("1" if v <= 1 else "2" if v <= 2 else "3-5" if v <= 5 else "6+")))
lag_table = lag_rows.groupby(["split", "lag_bucket"]).size().rename("frames").reset_index()
lag_table.to_csv(CHECKS / "frame_lag.csv", index=False)
SUMMARY["frame_lag"] = {f"{r.split}/{r.lag_bucket}": int(r.frames) for r in lag_table.itertuples(index=False)}
SUMMARY["guard_band_training_frames_left_out"] = int(b0.near_eval.sum())
print(lag_table.to_string(index=False))
print("training frames within 2 of an evaluation frame (left out of the guard-band run):", int(b0.near_eval.sum()),
      "of", int((b0.split == "train").sum()))

# %%
save_json(SUMMARY, CHECKS / "summary.json")
print("written:", sorted(p.name for p in CHECKS.iterdir()), "and", OUT / "tile_specs.json")
