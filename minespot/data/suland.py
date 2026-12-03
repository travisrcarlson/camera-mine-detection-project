"""SULAND v2: frames and labelled items from the v2 COCO files, as P5 read them.

The label archive (``Annotation_files_for_SULAND_v2.zip``) holds one COCO file per split:
``SULAND_v2/{data-iid,data-ood}/annotations/instances_{train,val,test}.json``. The images sit
in ``SULAND_images.zip`` at ``SULAND_images/{folder}/{split folder}/{file_name}``. The COCO
files name the categories "butterfly" (id 0) and "starfish" (id 1); the v2 paper and P5 map
them to the PFM-1 and PMA-2 surrogates. The frames come from videos at 6 frames per second
(Vivoli et al., 2024); a frame's index is the number at the end of its file name.
"""
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

REPO = "SagarLekhak/SULAND_v2_RGB_Surface_Landmine_Dataset"
REVISION = "36f054cd593804decac44666a7c721b2106b7cff"
IMAGES_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/SULAND_images.zip"
LABELS_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/Annotation_files_for_SULAND_v2.zip"
FPS = 6
CATEGORIES = {0: "PFM-1", 1: "PMA-2"}
# our split: (folder in both archives, split folder of the images, COCO file stem)
SPLITS = {"train": ("data-iid", "train", "train"), "val": ("data-iid", "val", "val"),
          "test": ("data-iid", "test", "test"), "usa": ("data-ood", "val", "val")}

_INDEX = re.compile(r"(\d+)\.(?:jpe?g|png)$", re.IGNORECASE)


def frame_index(name: str) -> int:
    """The frame's position in its video, from names such as ``ITA-v1-12.jpg`` or ``00012.jpg``."""
    m = _INDEX.search(Path(name).name)
    if not m:
        raise ValueError(f"no frame index in {name!r}")
    return int(m.group(1))


def index_suland(labels_zip) -> tuple:
    """Every frame and every v2 item of the four splits.

    Returns (frames, items): frames has frame_id, split, video, index, width, height;
    items has frame_id, x1, y1, x2, y2, category, cx, cy (pixels).
    """
    frames, items = [], []
    with zipfile.ZipFile(Path(labels_zip)) as z:
        for split, (folder, sub, stem) in SPLITS.items():
            coco = json.loads(z.read(f"SULAND_v2/{folder}/annotations/instances_{stem}.json"))
            images = {im["id"]: im for im in coco["images"]}
            for im in coco["images"]:
                fid = f"SULAND_images/{folder}/{sub}/{im['file_name']}"
                frames.append({"frame_id": fid, "split": split, "video": im["file_name"].split("/")[1],
                               "index": frame_index(im["file_name"]),
                               "width": im["width"], "height": im["height"]})
            for a in coco["annotations"]:
                im = images[a["image_id"]]
                x, y, w, h = (float(v) for v in a["bbox"])
                items.append({"frame_id": f"SULAND_images/{folder}/{sub}/{im['file_name']}",
                              "x1": x, "y1": y, "x2": x + w, "y2": y + h,
                              "category": CATEGORIES[int(a["category_id"])],
                              "cx": x + w / 2, "cy": y + h / 2})
    frames = pd.DataFrame(frames, columns=["frame_id", "split", "video", "index", "width", "height"])
    items = pd.DataFrame(items, columns=["frame_id", "x1", "y1", "x2", "y2", "category", "cx", "cy"])
    frames = frames.sort_values(["split", "video", "index"]).reset_index(drop=True)
    return frames, items


def index_gaps(frames: pd.DataFrame) -> pd.DataFrame:
    """For each video: first and last index, frames present and indices missing in between."""
    rows = []
    for video, idx in frames.groupby("video")["index"]:
        present = set(int(i) for i in idx)
        lo, hi = min(present), max(present)
        rows.append({"video": video, "first": lo, "last": hi, "frames": len(present),
                     "missing": (hi - lo + 1) - len(present)})
    return pd.DataFrame(rows, columns=["video", "first", "last", "frames", "missing"])
