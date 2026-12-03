"""The STOP rule: persistence of flags in a coarse image cell over the last frames of a sequence.

Each sequence is played in frame order, by the index in the file name, so gaps in the numbering
count as frames without flags. At a frame, a flag at or above the threshold in cell C raises a STOP
when C or one of its eight neighbours held such a flag in at least k of the last n frames (this one
included); the neighbours let an item drift across a cell edge as the vehicle moves. After a STOP,
C and its neighbours raise no other STOP for n frames. No language model: a stop has to be
immediate and the same every time. The same rule runs on YOLO26's flags.

A coarse cell is the tile stride (half a frame tile). Encounters are per item: SULAND gives no track
identities, so an item's boxes are linked from frame to frame (the nearest box of a track seen in the
last few frames, within the box's diagonal), and an encounter is detected when a true STOP falls in or
next to the item's own cell while it is in view.
"""
import math

import numpy as np
import pandas as pd

STOP_COLUMNS = ["video", "index", "frame_id", "cell_row", "cell_col", "score"]


def _near(a, b) -> bool:
    return abs(a[0] - b[0]) <= 1 and abs(a[1] - b[1]) <= 1


def cell_from_spec(spec: dict) -> int:
    """The coarse cell for the STOP rule: the tile stride, half a frame tile (tile_specs.json's entry)."""
    return int(spec["frame_tile_px"]) // 2


def _centres(items: pd.DataFrame):
    cx = items.cx.to_numpy(float) if "cx" in items else ((items.x1 + items.x2) / 2).to_numpy(float)
    cy = items.cy.to_numpy(float) if "cy" in items else ((items.y1 + items.y2) / 2).to_numpy(float)
    return cx, cy


def item_tracks(items: pd.DataFrame, frames: pd.DataFrame, gap: int = 2, min_link_px: float = 32.0) -> pd.DataFrame:
    """Each item with its video, frame index and a track id: in frame order, a box joins the nearest track
    last seen within ``gap`` + 1 frames whose last box lies within this box's diagonal (at least
    ``min_link_px``); otherwise it starts a new track ("<video>#<n>")."""
    it = items.merge(frames[["frame_id", "video", "index"]], on="frame_id").sort_values(["video", "index"], kind="stable")
    it = it.reset_index(drop=True)
    cx, cy = _centres(it)
    if {"x1", "x2", "y1", "y2"} <= set(it.columns):
        reach = np.maximum(np.hypot(it.x2 - it.x1, it.y2 - it.y1).to_numpy(float), min_link_px)
    else:
        reach = np.full(len(it), float(min_link_px))
    videos, index = it.video.to_numpy(), it["index"].to_numpy(int)
    track = np.empty(len(it), dtype=object)
    live, count, current = [], 0, None                    # live: [track id, last index, x, y]
    for i in range(len(it)):
        if videos[i] != current:
            live, count, current = [], 0, videos[i]
        cands = [t for t in live if 0 < index[i] - t[1] <= gap + 1]
        best = min(cands, key=lambda t: np.hypot(t[2] - cx[i], t[3] - cy[i]), default=None)
        if best is not None and np.hypot(best[2] - cx[i], best[3] - cy[i]) <= reach[i]:
            best[1:] = [index[i], cx[i], cy[i]]
            track[i] = best[0]
        else:
            count += 1
            live.append([f"{current}#{count}", index[i], cx[i], cy[i]])
            track[i] = live[-1][0]
    return it.assign(track=track)


def stop_events(flags: pd.DataFrame, frames: pd.DataFrame, cell_px: float, threshold: float, k: int, n: int) -> pd.DataFrame:
    """The stop log: video, frame index, frame_id, cell and the flag's score for every STOP."""
    hot = flags[flags.score >= threshold].merge(frames[["frame_id", "video", "index"]], on="frame_id")
    hot = hot.assign(cell_row=(hot.y // cell_px).astype(int), cell_col=(hot.x // cell_px).astype(int))
    rows = []
    for video, vf in frames.groupby("video", sort=True):
        hv = hot[hot.video == video]
        active = {}                                               # index -> {cell: (score, frame_id)}
        for r in hv.itertuples(index=False):
            cells = active.setdefault(int(r.index), {})
            cell = (int(r.cell_row), int(r.cell_col))
            if cell not in cells or r.score > cells[cell][0]:
                cells[cell] = (float(r.score), r.frame_id)
        quiet = {}                                                # cell -> first index at which it may stop again
        for i in sorted(int(x) for x in vf["index"]):
            for cell, (score, fid) in sorted(active.get(i, {}).items(), key=lambda kv: -kv[1][0]):
                if any(_near(cell, c) and i < until for c, until in quiet.items()):
                    continue
                count = sum(any(_near(cell, c) for c in active.get(j, {})) for j in range(i - n + 1, i + 1))
                if count >= k:
                    rows.append([video, i, fid, cell[0], cell[1], score])
                    quiet[cell] = i + n
    return pd.DataFrame(rows, columns=STOP_COLUMNS)


def encounters(items: pd.DataFrame, frames: pd.DataFrame, gap: int = 2) -> pd.DataFrame:
    """One row per item encounter (video, track, start, end): the frames over which a track is in view."""
    t = item_tracks(items, frames, gap)
    if t.empty:
        return pd.DataFrame(columns=["video", "track", "start", "end"])
    e = t.groupby(["video", "track"], sort=False)["index"].agg(["min", "max"]).reset_index()
    e = e.rename(columns={"min": "start", "max": "end"}).sort_values(["video", "start", "track"], kind="stable")
    return e[["video", "track", "start", "end"]].astype({"start": int, "end": int}).reset_index(drop=True)


def _true_stops(stops: pd.DataFrame, items: pd.DataFrame, frames: pd.DataFrame, cell_px: float) -> np.ndarray:
    """Whether an item lies in each stop's cell or a neighbouring cell in the stop's frame."""
    cx, cy = _centres(items)
    cells = {}
    for fid, r, c in zip(items.frame_id, (cy // cell_px).astype(int), (cx // cell_px).astype(int)):
        cells.setdefault(fid, []).append((int(r), int(c)))
    return np.array([any(_near((s.cell_row, s.cell_col), c) for c in cells.get(s.frame_id, []))
                     for s in stops.itertuples(index=False)], dtype=bool)


def vehicle_metrics(stops: pd.DataFrame, encounters_df: pd.DataFrame, items: pd.DataFrame, frames: pd.DataFrame,
                    cell_px: float, gap: int = 2) -> dict:
    """Detection rate per item encounter (a STOP in or next to the cell of the item's latest box while it is
    in view), warning frames (from that first STOP to the encounter's last frame) and false stops per
    1,000 frames (STOPs with no item in or next to their cell)."""
    true = _true_stops(stops, items, frames, cell_px) if len(stops) else np.zeros(0, bool)
    tracks = item_tracks(items, frames, gap)
    tx, ty = _centres(tracks)
    tracks = tracks.assign(cell_row=(ty // cell_px).astype(int), cell_col=(tx // cell_px).astype(int))
    by_track = {k: g.sort_values("index") for k, g in tracks.groupby("track")}
    warn, detected = [], 0
    for e in encounters_df.itertuples(index=False):
        g = by_track.get(e.track)
        s = stops[(stops.video == e.video) & (stops["index"] >= e.start) & (stops["index"] <= e.end)]
        first = None
        for st in s.sort_values("index").itertuples(index=False):
            here = g[g["index"] <= st.index].tail(1) if g is not None else g
            if here is not None and len(here) and _near((st.cell_row, st.cell_col),
                                                        (int(here.cell_row.iloc[0]), int(here.cell_col.iloc[0]))):
                first = int(st.index)
                break
        if first is not None:
            detected += 1
            warn.append(e.end - first)
    q = np.percentile(warn, [25, 50, 75]) if warn else [math.nan] * 3
    n_enc, n_frames = len(encounters_df), len(frames)
    return {"stops": int(len(stops)), "false_stops": int((~true).sum()), "encounters": n_enc, "detected": detected,
            "pd": detected / n_enc if n_enc else math.nan,
            "warning_frames_q25": float(q[0]), "warning_frames_median": float(q[1]), "warning_frames_q75": float(q[2]),
            "false_per_1000": 1000 * float((~true).sum()) / n_frames if n_frames else math.nan, "frames": n_frames}


def choose_operating_point(val_flags: pd.DataFrame, val_frames: pd.DataFrame, val_items: pd.DataFrame, grid,
                           max_false_per_1000: float = 1.0, cell_px: float | None = None) -> dict:
    """The (threshold, k, n) with the highest detection rate at no more than ``max_false_per_1000`` false
    stops per 1,000 frames (then the most warning, the fewest false stops). Grid entries are dicts with
    threshold, k, n and optionally cell_px. ``val_flags`` is a flag table, or a function of the threshold
    that returns the flags there. Returns the choice, whether it meets the cap, and the table."""
    enc, rows, cache = encounters(val_items, val_frames), [], {}

    def flags_at(t):                      # a function of the threshold rebuilds flags there (the CNN's groups)
        if not callable(val_flags):
            return val_flags
        if t not in cache:
            cache[t] = val_flags(t)
        return cache[t]
    for g in grid:
        cp = g.get("cell_px", cell_px)
        m = vehicle_metrics(stop_events(flags_at(g["threshold"]), val_frames, cp, g["threshold"], g["k"], g["n"]), enc,
                            val_items, val_frames, cp)
        rows.append({"threshold": g["threshold"], "k": g["k"], "n": g["n"], "cell_px": cp, **m})
    table = pd.DataFrame(rows)
    table["meets_cap"] = table.false_per_1000 <= max_false_per_1000
    order = table.assign(_pd=table.pd.fillna(-1), _warn=table.warning_frames_median.fillna(-1)).sort_values(
        ["meets_cap", "_pd", "_warn", "false_per_1000", "threshold", "k", "n"],
        ascending=[False, False, False, True, False, True, True])
    best = order.iloc[0] if order.meets_cap.iloc[0] else table.sort_values(["false_per_1000", "pd"],
                                                                           ascending=[True, False]).iloc[0]
    return {"threshold": float(best.threshold), "k": int(best.k), "n": int(best.n), "cell_px": best.cell_px,
            "pd": float(best.pd), "false_per_1000": float(best.false_per_1000), "meets_cap": bool(best.meets_cap),
            "table": table}
