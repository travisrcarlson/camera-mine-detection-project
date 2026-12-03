"""AMLID: frames, labelled items and splits from the Zenodo archive (record 18001447).

Layout, read from the archive on 2026-12-03 (the top folder is ``landmine_final - Copy``):

- training: ``{Jan,May}/{Season}_{Morning,Noon,Afternoon}/{blend}_lwir/{name}.jpg``
- published test split: ``elevation_test/{Season}_{Time}/{5m,10m,15m,20m}/{blend}_lwir/{name}.jpg``

Each image has a Pascal VOC file of the same stem next to it, with the classes ``ap_metal``,
``ap_plastic``, ``at_metal`` and ``at_plastic``. The blend folders ``0_lwir`` to ``100_lwir``
(steps of 10) hold the same frame at eleven RGB–thermal blends. Only the test folders carry an
altitude; the training folders do not. Morning is read as "post-sunrise" and Afternoon as
"pre-sunset".

File names come in three styles: ``lwir_7``, ``7`` (January) and ``3_lwir_51`` (May). In May the
leading number is a flight sequence with its own frame numbering; in January each time of day is
one sequence, and ``lwir_7`` and ``7`` share the numbering: the January afternoon test frames
named ``lwir_2`` fill the gaps of the training frames named ``2``. The test frames were drawn
from the same sequences as the training frames, every few frames, at each altitude. A frame's
identity across its blends is therefore ``{Season}_{Time}/{sequence}_{number}``.

The archive also holds images without a label file (duplicates named ``... (1).jpg``), a stray
label file and system files; ``index_amlid`` leaves them out and reports them.
"""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ZENODO_RECORD = "18001447"
ARCHIVE_URL = "https://zenodo.org/api/records/18001447/files/landmine_final%20-%20Copy.7z/content"
SEASONS = {"Jan": "January", "May": "May"}
TIMES = {"Morning": "post-sunrise", "Noon": "noon", "Afternoon": "pre-sunset"}
ALTITUDES = {"5m": 5, "10m": 10, "15m": 15, "20m": 20}
ALTITUDE_BANDS = {5: "5-10 m", 10: "5-10 m", 15: "15-20 m", 20: "15-20 m"}
BLENDS = tuple(range(0, 101, 10))
CATEGORIES = {"ap_metal": "AP-metal", "ap_plastic": "AP-plastic", "at_metal": "AT-metal", "at_plastic": "AT-plastic"}
FRAME_COLUMNS = ["frame_id", "split", "season", "time", "altitude", "blend", "sequence", "frame_number",
                 "base_frame", "width", "height"]
ITEM_COLUMNS = ["frame_id", "x1", "y1", "x2", "y2", "category", "cx", "cy"]

_CONDITION = re.compile(r"^(?P<season>Jan|May)_(?P<time>Morning|Noon|Afternoon)$")
_BLEND = re.compile(r"^(?P<blend>\d+)_lwir$")
_NAME = re.compile(r"^(?:(?P<seq>\d+)_lwir_|lwir_)?(?P<n>\d+)\.(?:jpg|xml)$")
_TOP = ("Jan", "May", "elevation_test")


def parse_amlid_path(rel: str) -> dict:
    """The fields of an image or label path relative to the dataset root; ValueError if it does not fit."""
    parts = rel.split("/")
    if len(parts) == 4 and parts[0] in SEASONS:
        split, cond, alt, blend, name = "train", parts[1], None, parts[2], parts[3]
        if not cond.startswith(parts[0] + "_"):
            raise ValueError(f"season folder and condition disagree in {rel!r}")
    elif len(parts) == 5 and parts[0] == "elevation_test":
        split, cond, blend, name = "test", parts[1], parts[3], parts[4]
        if parts[2] not in ALTITUDES:
            raise ValueError(f"unknown altitude folder in {rel!r}")
        alt = ALTITUDES[parts[2]]
    else:
        raise ValueError(f"not an AMLID image or label path: {rel!r}")
    c, b, m = _CONDITION.match(cond), _BLEND.match(blend), _NAME.match(name)
    if not c:
        raise ValueError(f"unknown condition folder in {rel!r}")
    if not b or int(b["blend"]) not in BLENDS:
        raise ValueError(f"unknown blend folder in {rel!r}")
    if not m:
        raise ValueError(f"unknown file name in {rel!r}")
    seq, n = int(m["seq"] or 0), int(m["n"])
    return {"split": split, "season": SEASONS[c["season"]], "time": TIMES[c["time"]], "altitude": alt,
            "blend": int(b["blend"]), "sequence": f"{cond}/{seq}", "frame_number": n,
            "base_frame": f"{cond}/{seq}_{n}"}


def find_amlid_root(path) -> Path:
    """The folder holding Jan, May and elevation_test: the path itself or up to two folders below it."""
    level = [Path(path)]
    for _ in range(3):
        for cand in level:
            if any((cand / t).is_dir() for t in _TOP):
                return cand
        level = sorted(c for p in level for c in p.iterdir() if c.is_dir())
    raise FileNotFoundError(f"no AMLID folders (Jan, May, elevation_test) in or below {path}")


def _size(xml_root, image_path) -> tuple:
    size = xml_root.find("size")
    if size is not None:
        w, h = int(float(size.findtext("width") or 0)), int(float(size.findtext("height") or 0))
        if w > 0 and h > 0:
            return w, h
    with Image.open(image_path) as im:
        return im.size


def index_amlid(root) -> tuple:
    """Every labelled image and its items, plus a report of the files left out.

    Returns (frames, items, report): frames has FRAME_COLUMNS (altitude is empty for training
    frames); items has ITEM_COLUMNS in pixels; report lists images_without_labels,
    labels_without_images and ignored files, as paths relative to ``root``.
    """
    root = Path(root)
    jpgs, xmls, ignored = {}, {}, []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if p.suffix == ".jpg":
            jpgs[rel[:-4]] = rel
        elif p.suffix == ".xml":
            xmls[rel[:-4]] = rel
        else:
            ignored.append(rel)
    frames, items = [], []
    for stem in sorted(jpgs.keys() & xmls.keys()):
        rel = jpgs[stem]
        info = parse_amlid_path(rel)
        tree = ET.parse(root / xmls[stem]).getroot()
        w, h = _size(tree, root / rel)
        frames.append({"frame_id": rel, **info, "width": w, "height": h})
        for obj in tree.iter("object"):
            name = (obj.findtext("name") or "").strip()
            if name not in CATEGORIES:
                raise ValueError(f"unknown class {name!r} in {xmls[stem]}")
            bb = obj.find("bndbox")
            x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            items.append({"frame_id": rel, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                          "category": CATEGORIES[name], "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2})
    report = {"images_without_labels": sorted(jpgs[s] for s in jpgs.keys() - xmls.keys()),
              "labels_without_images": sorted(xmls[s] for s in xmls.keys() - jpgs.keys()),
              "ignored": ignored}
    frames = pd.DataFrame(frames, columns=FRAME_COLUMNS)
    frames["altitude"] = frames["altitude"].astype("Int64")
    return frames, pd.DataFrame(items, columns=ITEM_COLUMNS), report


def assign_validation(frames: pd.DataFrame, fraction: float = 0.2, block: int = 5, seed: int = 0) -> pd.DataFrame:
    """A copy of ``frames`` with whole blocks of consecutive training frames moved to "val".

    For each condition (season and time of day), the training base frames of each sequence are cut
    into blocks of ``block`` consecutive frames; seeded blocks move until the share is as close to
    ``fraction`` as whole blocks allow. A condition keeps at least one block for training. All
    blends of a frame move together; the published test split is untouched.
    """
    out = frames.copy()
    base = out[out.split == "train"].drop_duplicates("base_frame")
    rng = np.random.default_rng(seed)
    val = set()
    for _, cond in base.groupby(["season", "time"], sort=True):
        blocks = []
        for _, seq in cond.groupby("sequence", sort=True):
            names = seq.sort_values("frame_number").base_frame.tolist()
            blocks += [names[i:i + block] for i in range(0, len(names), block)]
        target, taken = fraction * len(cond), 0
        for i in rng.permutation(len(blocks))[:len(blocks) - 1]:
            if taken and abs(taken + len(blocks[i]) - target) > abs(taken - target):
                break
            val.update(blocks[i])
            taken += len(blocks[i])
    out.loc[out.base_frame.isin(val), "split"] = "val"
    return out


def frame_lags(frames: pd.DataFrame, guard: int = 2) -> pd.DataFrame:
    """A copy of ``frames`` with ``lag`` and ``near_eval``.

    AMLID's test frames sit inside the training sequences, frames about 2 s apart. ``lag`` is, for a
    validation or test frame, the distance in frame numbers to the nearest training frame of the same
    sequence, and for a training frame the distance to the nearest validation or test frame (NaN where
    the sequence holds none). ``near_eval`` marks training frames within ``guard`` of one; every blend of
    a frame gets the same values.
    """
    out = frames.copy()
    lag = np.full(len(out), np.nan)
    for _, idx in out.groupby("sequence", sort=False).indices.items():
        g = out.iloc[idx]
        train = (g.split == "train").to_numpy()
        num = g.frame_number.to_numpy(float)
        sets = {True: np.unique(num[~train]), False: np.unique(num[train])}
        for j, (is_train, n) in enumerate(zip(train, num)):
            other = sets[bool(is_train)]
            if len(other):
                lag[idx[j]] = np.abs(other - n).min()
    out["lag"] = lag
    out["near_eval"] = (out.split == "train").to_numpy() & (lag <= guard)
    return out


def check_structure(frames: pd.DataFrame) -> dict:
    """Counts of images and base frames, blends per base frame and split overlaps."""
    by_base = frames.groupby("base_frame")
    blends, images = by_base.blend.nunique(), by_base.size()
    return {"images": int(len(frames)), "base_frames": int(len(blends)),
            "blends_per_base_frame": {int(k): int(v) for k, v in blends.value_counts().sort_index().items()},
            "all_blends_present": bool(((blends == len(BLENDS)) & (images == blends)).all()),
            "duplicate_images": int((images - blends).sum()),
            "base_frames_by_split": {str(k): int(v) for k, v in frames.groupby("split").base_frame.nunique().items()},
            "base_frames_in_two_splits": int((by_base.split.nunique() > 1).sum())}


def altitude_from_size(frames: pd.DataFrame, items: pd.DataFrame, reference=None) -> pd.DataFrame:
    """The altitude a frame's item sizes imply, for frames whose folders carry no altitude.

    Per base frame, at the 0% blend: n_at and at_median, the median longer side of its anti-tank
    items in pixels; altitude_inferred, the altitude whose reference size is nearest on a log
    scale; and band_inferred (ALTITUDE_BANDS). ``reference`` ({altitude: pixels}) defaults to the
    median of at_median over the frames that carry an altitude (the published test split). Frames
    without anti-tank items get no inferred altitude.
    """
    f0 = frames[frames.blend == 0][["frame_id", "base_frame", "split", "altitude"]]
    at = items[items.category.str.startswith("AT")].merge(f0[["frame_id", "base_frame"]], on="frame_id")
    per = (at.assign(side=np.maximum(at.x2 - at.x1, at.y2 - at.y1))
             .groupby("base_frame").side.agg(n_at="size", at_median="median"))
    out = f0.drop(columns="frame_id").set_index("base_frame").join(per)
    out["n_at"] = out.n_at.fillna(0).astype(int)
    if reference is None:
        known = out[out.altitude.notna() & out.at_median.notna()]
        reference = {int(k): float(v) for k, v in known.groupby("altitude").at_median.median().items()}
    alts = sorted(reference)
    logs = np.log([reference[a] for a in alts])
    out["altitude_inferred"] = pd.array(
        [alts[int(np.argmin(np.abs(np.log(s) - logs)))] if pd.notna(s) and alts else pd.NA for s in out.at_median],
        dtype="Int64")
    out["band_inferred"] = out.altitude_inferred.map(ALTITUDE_BANDS)
    return out.reset_index()[["base_frame", "split", "altitude", "n_at", "at_median", "altitude_inferred",
                              "band_inferred"]]
