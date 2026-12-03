"""YOLO26's predictions as exported by the separate (AGPL-3.0) repository, read as point flags.

The main repository never imports Ultralytics: it reads one gzipped CSV per run and head, with a row per
box at a confidence floor of 0.001, and turns boxes into flags at their centres, scored by confidence.
"""
from pathlib import Path

import pandas as pd

PRED_COLUMNS = ["frame_id", "x1", "y1", "x2", "y2", "conf", "cls", "head", "tile", "config", "seed"]
OPTIONAL_COLUMNS = ["model", "test_set"]          # written by the comparison repository's export
_TEXT = ["frame_id", "head", "tile", "config", "model", "test_set"]


def read_predictions(path) -> pd.DataFrame:
    """The predictions CSV with PRED_COLUMNS in order (and model and test_set when present); ValueError
    when a required column is missing."""
    df = pd.read_csv(path, dtype={c: str for c in _TEXT}, keep_default_na=False)
    missing = [c for c in PRED_COLUMNS if c not in df]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df = df[PRED_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in df]].copy()
    for c in ("x1", "y1", "x2", "y2", "conf"):
        df[c] = df[c].astype(float)
    df["cls"], df["seed"] = df["cls"].astype(int), df["seed"].astype(int)
    return df


def boxes_to_flags(preds: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Flags (frame_id, x, y, score) at the centres of boxes with confidence at or above ``threshold``."""
    p = preds[preds.conf >= threshold]
    return pd.DataFrame({"frame_id": p.frame_id.to_numpy(), "x": ((p.x1 + p.x2) / 2).to_numpy(float),
                         "y": ((p.y1 + p.y2) / 2).to_numpy(float), "score": p.conf.to_numpy(float)})


def prediction_files(folder) -> list:
    """The prediction files in ``folder`` (``*.csv`` and ``*.csv.gz``), sorted; none when it is missing."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.name.endswith((".csv", ".csv.gz")))


def headline_yolo(models) -> str | None:
    """The YOLO26 label for headline figures: "yolo26s" when it was run, else its smoke-mode stand-in."""
    names = set(models)
    return next((m for m in ("yolo26s", "yolo26s-standin") if m in names), None)


def default_head(preds: pd.DataFrame) -> pd.DataFrame:
    """The rows of the headline setting: the default one-to-many head with NMS ("nms") on whole frames."""
    return preds[(preds["head"] == "nms") & (preds["tile"] == "none")]
