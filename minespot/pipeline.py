"""Steps shared by the notebooks: places, downloads, the datasets' tables, tile specs, tiles and runs.

In Colab, data are unpacked to the runtime's own disk each session and outputs go to Google Drive
(``MyDrive/camera-mine-detection/outputs``), so a run resumes after a disconnect. Elsewhere the data
folder is ``data/`` (or MINESPOT_DATA) and outputs go to ``outputs/``. Smoke mode (SMOKE=1) runs every
notebook on a few real frames on CPU and writes to ``outputs/smoke/``.
"""
import http.client
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from minespot.data.amlid import (ALTITUDE_BANDS, ARCHIVE_URL, altitude_from_size, assign_validation, find_amlid_root,
                                 frame_lags, index_amlid)
from minespot.data.checks import file_digest
from minespot.data.suland import LABELS_URL, IMAGES_URL, index_suland
from minespot.infer import pad_frame
from minespot.survey.rules import condition_key
from minespot.tiles import TileSpec, assign_centres, cut_tiles, label_tiles, stack_channels, tile_grid

ROOT = Path(__file__).resolve().parents[1]
AMLID_MD5, AMLID_BYTES = "2d24d2acc7e67bf55d48a5f5c5d508fb", 2_023_555_007
SULAND_LABELS_MD5 = "506fd5692e9fb2f960662351421627ad"
SULAND_IMAGES_SHA256, SULAND_IMAGES_BYTES = "ab86c63758c0bc605fb0637ba8e896562281bd8155aaf32eda2f42fd45b2d425", 16_674_324_895
DRIVE_BASE = Path("/content/drive/MyDrive/camera-mine-detection")


def environment(smoke: bool | None = None) -> dict:
    """SMOKE, IN_COLAB, ROOT, DATA, OUT and DEVICE for this session (mounts Google Drive in Colab)."""
    import torch
    smoke = os.environ.get("SMOKE") == "1" if smoke is None else smoke
    in_colab = "google.colab" in sys.modules
    if in_colab:
        from google.colab import drive
        drive.mount("/content/drive")
        data, out = Path("/content/data"), DRIVE_BASE / "outputs"
    else:
        data, out = Path(os.environ.get("MINESPOT_DATA", ROOT / "data")), ROOT / "outputs"
    if smoke:
        out = out / "smoke"
    data.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    return {"SMOKE": smoke, "IN_COLAB": in_colab, "ROOT": ROOT, "DATA": data, "OUT": out,
            "DEVICE": "cuda" if torch.cuda.is_available() else "cpu"}


def print_versions() -> dict:
    """Print and return the versions this run used (and the GPU, if any)."""
    import importlib
    import platform
    import torch
    v = {"python": platform.python_version(), "torch": torch.__version__, "cuda_build": torch.version.cuda,
         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}
    for name in ("numpy", "pandas", "scipy", "sklearn", "PIL", "matplotlib", "openai"):
        try:
            v[name] = importlib.import_module(name).__version__
        except ImportError:
            v[name] = "not installed"
    print(", ".join(f"{k} {val}" for k, val in v.items()))
    return v


DOWNLOAD_WAITS = (30, 60, 120, 240, 300)              # seconds before each new try after a passing failure


def _passing(e: Exception) -> bool:
    """A failure worth waiting out: too many requests, a server error, or a dropped or timed-out connection."""
    if isinstance(e, urllib.error.HTTPError):
        return e.code == 429 or e.code >= 500
    return isinstance(e, (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException))


def download(url: str, dest: Path, md5: str | None = None, sha256: str | None = None, size: int | None = None,
             waits=DOWNLOAD_WAITS) -> Path:
    """Download to ``dest`` (resuming a partial file when the size is known) and check the size and checksum.

    A file already there that passes the checks is kept as it is. A passing failure (see ``_passing``) is
    tried again after each of ``waits`` in turn, resuming where it stopped; any other failure is raised.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    def checked():
        return all(file_digest(dest, a) == w for a, w in (("md5", md5), ("sha256", sha256)) if w)
    if dest.exists() and (size is None or dest.stat().st_size == size) and checked():
        return dest
    if dest.exists() and (size is None or dest.stat().st_size >= size):
        dest.unlink()                                  # a finished file that fails its check is fetched again
    for wait in (*waits, None):
        have = dest.stat().st_size if dest.exists() and size is not None and dest.stat().st_size < size else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, \
                    open(dest, "ab" if have and r.status == 206 else "wb") as f:
                shutil.copyfileobj(r, f, length=8 << 20)
            break
        except Exception as e:
            if wait is None or not _passing(e):
                raise
            print(f"{url}: {e}; trying again in {wait} s")
            time.sleep(wait)
    if size is not None and dest.stat().st_size != size:
        raise IOError(f"{dest}: {dest.stat().st_size} bytes, expected {size}")
    if not checked():
        raise IOError(f"{dest}: the checksum does not match")
    return dest


def ensure_amlid(data: Path) -> Path:
    """AMLID unpacked under data/amlid (downloaded and checked first if needed); returns its root."""
    folder = Path(data) / "amlid"
    try:
        return find_amlid_root(folder)
    except (FileNotFoundError, OSError):
        pass
    archive = download(ARCHIVE_URL, folder / "amlid.7z", md5=AMLID_MD5, size=AMLID_BYTES)
    if shutil.which("7z") is None:
        subprocess.run(["apt-get", "-qq", "install", "-y", "p7zip-full"], check=True)
    subprocess.run(["7z", "x", "-y", f"-o{folder / 'x'}", str(archive)], check=True, stdout=subprocess.DEVNULL)
    return find_amlid_root(folder)


def ensure_suland_labels(data: Path) -> Path:
    return download(LABELS_URL, Path(data) / "suland" / "Annotation_files_for_SULAND_v2.zip", md5=SULAND_LABELS_MD5)


def default_cache() -> Path | None:
    """A folder that may hold checked copies of the large downloads: MINESPOT_CACHE if set, else
    camera-mine-detection/cache on Drive when Drive is mounted (Colab), else none."""
    if os.environ.get("MINESPOT_CACHE"):
        return Path(os.environ["MINESPOT_CACHE"])
    return DRIVE_BASE / "cache" if DRIVE_BASE.is_dir() else None


def ensure_suland_images(data: Path, cache: Path | None = None) -> Path:
    """The 16.7 GB image archive on the runtime's disk (checked by SHA-256); read in place as a zip.

    When the runtime has no full copy, one in ``cache`` (``default_cache()`` if none is given) is copied
    first; Hugging Face is the fallback, and so is a cached copy that fails the check.
    """
    dest = Path(data) / "suland" / "SULAND_images.zip"
    cache = default_cache() if cache is None else Path(cache)
    cached = cache / dest.name if cache is not None else None
    if (cached is not None and cached.is_file() and cached.stat().st_size == SULAND_IMAGES_BYTES
            and not (dest.exists() and dest.stat().st_size == SULAND_IMAGES_BYTES)):
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"copying SULAND's archive from {cached}")
        shutil.copyfile(cached, dest)
    return download(IMAGES_URL, dest, sha256=SULAND_IMAGES_SHA256, size=SULAND_IMAGES_BYTES)


def amlid_tables(root, seed: int = 0, block: int = 5):
    """AMLID's frames (with val, the altitude band and the condition) and items; and the index report."""
    frames, items, report = index_amlid(root)
    frames = frame_lags(assign_validation(frames, fraction=0.2, block=block, seed=seed))
    alt = altitude_from_size(frames, items).set_index("base_frame")
    labelled = frames.altitude.notna()
    frames["band"] = np.where(labelled, frames.altitude.map(lambda a: ALTITUDE_BANDS.get(a) if pd.notna(a) else None),
                              frames.base_frame.map(alt.band_inferred))
    frames["band"] = frames.band.where(frames.band.notna(), "unknown band")
    frames["band_source"] = np.where(labelled, "labelled", np.where(frames.band == "unknown band", "none", "inferred"))
    frames["condition"] = [condition_key(s, t, b) for s, t, b in zip(frames.season, frames.time, frames.band)]
    return frames, items, report


def suland_tables(labels_zip):
    frames, items = index_suland(labels_zip)
    return frames, items


def smoke_subset_amlid(frames: pd.DataFrame, items: pd.DataFrame, train_per_condition: int = 2,
                       val_per_condition: int = 1):
    """A few base frames: the first of each split per season and time, and one test frame per cell."""
    base = frames.drop_duplicates("base_frame")
    keep = []
    for split, n in (("train", train_per_condition), ("val", val_per_condition)):
        b = base[base.split == split].sort_values(["sequence", "frame_number"])
        keep += b.groupby(["season", "time"]).head(n).base_frame.tolist()
    t = base[base.split == "test"].sort_values(["sequence", "frame_number"])
    keep += t.groupby(["season", "time", "altitude"]).head(1).base_frame.tolist()
    f = frames[frames.base_frame.isin(keep)]
    return f, items[items.frame_id.isin(f.frame_id)]


def smoke_subset_suland(frames: pd.DataFrame, items: pd.DataFrame, frames_per_split: int = 8):
    """Consecutive frames holding items from the first video of each split."""
    with_items = frames[frames.frame_id.isin(items.frame_id)]
    keep = []
    for split, g in with_items.groupby("split"):
        v = g.sort_values(["video", "index"])
        first = v[v.video == v.video.iloc[0]]
        lo = int(first["index"].iloc[0])
        allv = frames[(frames.split == split) & (frames.video == v.video.iloc[0])]
        keep += allv[(allv["index"] >= lo) & (allv["index"] < lo + frames_per_split)].frame_id.tolist()
    f = frames[frames.frame_id.isin(keep)]
    return f, items[items.frame_id.isin(f.frame_id)]


def amlid_loader(root, stack4: bool = False):
    """frame_id -> image array; with stack4, the 0% image and the 100% image's mean as a fourth channel."""
    root = Path(root)

    def load(fid):
        rgb = np.asarray(Image.open(root / fid).convert("RGB"))
        if not stack4:
            return rgb
        return stack_channels(rgb, np.asarray(Image.open(root / fid.replace("/0_lwir/", "/100_lwir/")).convert("RGB")))
    return load


def suland_loader(archive):
    """frame_id -> image array, read from the image archive (a local file or a RemoteZip)."""
    import io

    def load(fid):
        return np.asarray(Image.open(io.BytesIO(archive.read(fid))).convert("RGB"))
    return load


def longer_sides(items: pd.DataFrame) -> np.ndarray:
    return np.maximum(items.x2 - items.x1, items.y2 - items.y1).to_numpy(float)


def tile_spec_from_items(items: pd.DataFrame, input_px: int = 128, quantile: float = 0.99, multiple: int = 32) -> TileSpec:
    """A frame tile of twice the items' longer side at ``quantile`` (rounded up to ``multiple``), shown at input_px."""
    frame_tile = int(np.ceil(2 * np.quantile(longer_sides(items), quantile) / multiple) * multiple)
    frame_tile = max(frame_tile, multiple)
    return TileSpec(input_px, input_px // 2, input_px, input_px / frame_tile)


def rescaled_spec(spec: TileSpec, median_train: float, median_test: float) -> TileSpec:
    """The spec that shows the test items at the training items' median size."""
    return TileSpec(spec.tile_px, spec.stride_px, spec.input_px, spec.scale * median_train / median_test)


def spec_to_dict(spec: TileSpec) -> dict:
    return {"tile_px": spec.tile_px, "stride_px": spec.stride_px, "input_px": spec.input_px, "scale": spec.scale}


def spec_from_dict(d: dict) -> TileSpec:
    return TileSpec(int(d["tile_px"]), int(d["stride_px"]), int(d["input_px"]), float(d["scale"]))


def build_tiles(frames: pd.DataFrame, items: pd.DataFrame, loader, spec: TileSpec, neg_per_frame=None, seed: int = 0):
    """Positive and negative tiles of the frames, with a row of meta per tile.

    A tile is positive when an item's centre is assigned to it. Tiles that hold part or all of an item
    whose centre lies elsewhere are negatives too (``off_centre`` in the meta), so that the classifier
    learns to score a tile by the item centred in it, which lets every tile be its own flag; they are
    all kept. neg_per_frame keeps at most that many of the other (empty) negatives per frame, drawn
    with a seeded generator. Returns (tiles uint8, labels 0/1, meta with frame_id, row, col, label,
    off_centre and the positive's category).
    """
    t, tiles, labels, meta = spec.frame_tile_px, [], [], []
    by_frame = {fid: g for fid, g in items.groupby("frame_id")}
    for k, (fid, w, h) in enumerate(frames[["frame_id", "width", "height"]].itertuples(index=False)):
        image = loader(fid)
        if w < t or h < t:
            image, w, h = pad_frame(image, max(w, t), max(h, t)), max(w, t), max(h, t)
        grid = tile_grid(w, h, spec)
        it = by_frame.get(fid, items.iloc[:0])
        lab = label_tiles(grid, it)
        cat = np.full(len(grid), "", dtype=object)
        if len(it):
            idx = assign_centres(grid, it.cx.to_numpy(float), it.cy.to_numpy(float))
            for j, c in zip(idx[::-1], it.category.to_numpy()[::-1]):   # the first item wins a shared tile
                cat[j] = c
        neg = np.flatnonzero(lab == 0)
        if neg_per_frame is not None and len(neg) > neg_per_frame:
            neg = np.sort(np.random.default_rng([seed, k]).choice(neg, neg_per_frame, replace=False))
        keep = np.sort(np.r_[np.flatnonzero(lab != 0), neg]).astype(int)
        if len(keep) == 0:
            continue
        tiles.append(cut_tiles(image, grid[keep], spec))
        labels.append((lab[keep] == 1).astype(lab.dtype))
        meta.append(pd.DataFrame({"frame_id": fid, "row": grid[keep, 0], "col": grid[keep, 1],
                                  "label": (lab[keep] == 1).astype(int), "off_centre": lab[keep] == -1,
                                  "category": cat[keep]}))
    if not tiles:
        raise ValueError("no tiles were cut")
    return np.concatenate(tiles), np.concatenate(labels), pd.concat(meta, ignore_index=True)


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---- configurations, test sets and score files ------------------------------------------------
def frames_for_training(config, split: str, amlid, suland):
    """(frames, items) of a configuration's training condition in ``split`` ("train" or "val")."""
    from minespot.experiments import select
    if config.dataset == "amlid":
        frames, items = amlid
        blend = 0 if config.blend == "stack4" else config.blend
        f = select(frames[(frames.split == split) & (frames.blend == blend)], config.train_filters)
    else:
        frames, items = suland
        f = select(frames[frames.split == split], config.train_filters)
    return f, items[items.frame_id.isin(f.frame_id)]


def frames_for_test(test, amlid, suland):
    """(frames, items) of a test set."""
    from minespot.experiments import select
    if test.dataset == "amlid":
        frames, items = amlid
        blend = 0 if test.blend == "stack4" else test.blend
        f = select(frames[(frames.split == test.split) & (frames.blend == blend)], test.filters)
    else:
        frames, items = suland
        f = select(frames[frames.split == test.split], test.filters)
    return f, items[items.frame_id.isin(f.frame_id)]


def spec_for(train_dataset: str, test_dataset: str, rescale: bool, specs: dict) -> TileSpec:
    """The training spec, rescaled for a test on the other dataset when asked."""
    base = spec_from_dict(specs[train_dataset])
    if rescale and test_dataset != train_dataset:
        return rescaled_spec(base, specs[train_dataset]["median_px"], specs[test_dataset]["median_px"])
    return base


def run_name(config: str, seed: int, system: str = "cnn") -> str:
    return f"{config}-seed{seed}" if system == "cnn" else f"{system}-{config}-seed{seed}"


def score_path(out: Path, run: str, test_name: str) -> Path:
    return Path(out) / "scores" / run / f"{test_name}.csv.gz"


def save_scores(df: pd.DataFrame, path: Path) -> None:
    """Write a score file whole or not at all (a temporary name, then a rename), so that a disconnect
    while writing to Drive never leaves a truncated file that the next session would take as done."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        df.to_csv(tmp, index=False, compression="gzip" if path.suffix == ".gz" else None)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def survey_inputs(out: Path, survey_run: str, may_run: str) -> list:
    """The files notebook 06 reads: the split files, tile specs, survey blend, and the tile scores of the
    survey model and the May-only model on their validation frames and their flights' test sets."""
    out = Path(out)
    return ([out / "splits" / f"{n}.csv" for n in ("amlid_frames", "amlid_items", "suland_frames", "suland_items")]
            + [out / "tile_specs.json", out / "survey_blend.json"]
            + [score_path(out, survey_run, n) for n in ("val", "amlid-test")]
            + [score_path(out, may_run, n) for n in ("val", "amlid-test-january")])


def time_estimate(epoch_seconds: dict, epochs: dict, seeds=(0, 1, 2)) -> pd.DataFrame:
    """Hours of training per configuration from one timed epoch: seconds x epochs x seeds; the total is in
    ``attrs["total_hours"]``."""
    rows = [{"config": c, "seeds": len(seeds), "epoch_seconds": float(s), "epochs": int(epochs[c]),
             "hours": float(s) * int(epochs[c]) * len(seeds) / 3600} for c, s in epoch_seconds.items()]
    out = pd.DataFrame(rows, columns=["config", "seeds", "epoch_seconds", "epochs", "hours"])
    out.attrs["total_hours"] = float(out.hours.sum())
    return out


def load_scores(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


class Runner:
    """The tables, tile specs and image sources a notebook works with, and the steps that use them.

    Training tiles are cut once per dataset, blend and split for all conditions, then filtered by a
    configuration's conditions; ``clear()`` frees them.
    """

    def __init__(self, out: Path, amlid_root, suland_zip, device: str = "cpu", smoke: bool = False):
        out = Path(out)
        self.out, self.amlid_root, self.suland_zip, self.device, self.smoke = out, amlid_root, suland_zip, device, smoke
        sp = out / "splits"
        self.amlid = (pd.read_csv(sp / "amlid_frames.csv", keep_default_na=False, na_values=[""]),
                      pd.read_csv(sp / "amlid_items.csv"))
        self.suland = (pd.read_csv(sp / "suland_frames.csv"), pd.read_csv(sp / "suland_items.csv"))
        self.specs = load_json(out / "tile_specs.json")
        self.neg_per_frame = {"amlid": None, "suland": 3}
        self._tiles, self._suland_cache = {}, {}

    def loader(self, dataset: str, blend=None):
        if dataset == "amlid":
            return amlid_loader(self.amlid_root, stack4=(blend == "stack4"))
        load = suland_loader(self.suland_zip)
        if not self.smoke:
            return load

        def cached(fid):                       # smoke mode reads a few frames over HTTP: keep them
            if fid not in self._suland_cache:
                self._suland_cache[fid] = load(fid)
            return self._suland_cache[fid]
        return cached

    def tables(self, dataset: str):
        return self.amlid if dataset == "amlid" else self.suland

    def tiles(self, config, split: str):
        """(tiles, labels, meta) of a configuration's conditions in ``split``."""
        from dataclasses import replace
        key = (config.dataset, config.blend, split)
        if key not in self._tiles:
            f, it = frames_for_training(replace(config, train_filters={}), split, self.amlid, self.suland)
            self._tiles[key] = build_tiles(f, it, self.loader(config.dataset, config.blend),
                                           spec_from_dict(self.specs[config.dataset]),
                                           self.neg_per_frame[config.dataset], seed=0)
        tiles, labels, meta = self._tiles[key]
        f, _ = frames_for_training(config, split, self.amlid, self.suland)
        mask = meta.frame_id.isin(f.frame_id).to_numpy()
        return tiles[mask], labels[mask], meta[mask].reset_index(drop=True)

    def clear(self):
        self._tiles.clear()

    def score_sets(self, config) -> list:
        """(name, frames, items, spec, loader) for the validation frames and each test set of a configuration.

        A drone-trained model that is tested on SULAND is also scored on SULAND's Italian validation
        frames, as filmed and rescaled, for the stop rule's operating point.
        """
        f, it = frames_for_training(config, "val", self.amlid, self.suland)
        own = spec_for(config.dataset, config.dataset, False, self.specs)
        sets = [("val", f, it, own, self.loader(config.dataset, config.blend))]
        for t in config.tests:
            f, it = frames_for_test(t, self.amlid, self.suland)
            sets.append((t.name, f, it, spec_for(config.dataset, t.dataset, t.rescale, self.specs),
                         self.loader(t.dataset, t.blend)))
        if config.dataset == "amlid" and any(t.dataset == "suland" for t in config.tests):
            frames, items = self.suland
            v = frames[frames.split == "val"]
            for rescale in (False, True):
                sets.append(("suland-val" + ("-rescaled" if rescale else ""), v, items[items.frame_id.isin(v.frame_id)],
                             spec_for("amlid", "suland", rescale, self.specs), self.loader("suland")))
        return sets

    def score(self, run: str, model, config, batch_size: int = 1024) -> list:
        """Score every set of ``config`` with ``model`` (a TileCNN or a function of tiles), skipping files
        already written; returns the paths."""
        from minespot.infer import score_frames
        paths = []
        for name, frames, _, spec, load in self.score_sets(config):
            path = score_path(self.out, run, name)
            if not path.exists():
                save_scores(score_frames(model, frames, load, spec, self.device, batch_size), path)
            paths.append(path)
        return paths


def train_settings(dataset: str, seed: int, smoke: bool, device: str):
    """The CNN's training settings: one small epoch in smoke mode; otherwise wider blocks within P4's family."""
    from minespot.train import TrainConfig
    if smoke:
        return TrainConfig(epochs=1, batch_size=64, lr=1e-3, weight_decay=1e-4, neg_per_pos=3, seed=seed,
                           device=device, widths=(8, 16), dropout=0.3)
    return TrainConfig(epochs={"amlid": 40, "suland": 20}[dataset], batch_size=256, lr=1e-3, weight_decay=1e-4,
                       neg_per_pos=3, seed=seed, device=device, widths=(64, 128, 256, 512), dropout=0.3)
