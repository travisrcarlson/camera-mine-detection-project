import numpy as np
import pandas as pd
import pytest
from PIL import Image

from minespot.data.amlid import (assign_validation, check_structure, find_amlid_root, index_amlid,
                                 parse_amlid_path)

BLENDS = range(0, 101, 10)


def _write_pair(root, rel_dir, stem, boxes=(("ap_metal", 10, 20, 30, 44),), size=(640, 512),
                with_xml=True, with_jpg=True):
    d = root / rel_dir
    d.mkdir(parents=True, exist_ok=True)
    if with_jpg:
        Image.new("RGB", (8, 8)).save(d / f"{stem}.jpg")
    if with_xml:
        objs = "".join(f"<object><name>{c}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin>"
                       f"<xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>" for c, x1, y1, x2, y2 in boxes)
        sz = f"<size><width>{size[0]}</width><height>{size[1]}</height><depth>3</depth></size>" if size else ""
        (d / f"{stem}.xml").write_text(f"<annotation><filename>{stem}.jpg</filename>{sz}{objs}</annotation>")


def make_tree(root, train=None, test=None):
    """train: {"Jan_Morning": [stems]}; test: {("Jan_Morning", "5m"): [stems]}; all 11 blends each."""
    for st, stems in (train or {}).items():
        for b in BLENDS:
            for s in stems:
                _write_pair(root, f"{st.split('_')[0]}/{st}/{b}_lwir", s)
    for (st, alt), stems in (test or {}).items():
        for b in BLENDS:
            for s in stems:
                _write_pair(root, f"elevation_test/{st}/{alt}/{b}_lwir", s)


def test_parse_amlid_path_fields():
    assert parse_amlid_path("Jan/Jan_Morning/30_lwir/lwir_7.jpg") == {
        "split": "train", "season": "January", "time": "post-sunrise", "altitude": None, "blend": 30,
        "sequence": "Jan_Morning/0", "frame_number": 7, "base_frame": "Jan_Morning/0_7"}
    q = parse_amlid_path("elevation_test/May_Noon/15m/80_lwir/3_lwir_51.xml")
    assert (q["split"], q["season"], q["time"], q["altitude"], q["blend"]) == ("test", "May", "noon", 15, 80)
    assert (q["sequence"], q["base_frame"]) == ("May_Noon/3", "May_Noon/3_51")
    assert parse_amlid_path("May/May_Afternoon/0_lwir/0_lwir_9.jpg")["time"] == "pre-sunset"
    # January's names with and without "lwir_" are one numbering: the test frames fill the training gaps
    assert parse_amlid_path("Jan/Jan_Afternoon/0_lwir/12.jpg")["base_frame"] == "Jan_Afternoon/0_12"
    assert parse_amlid_path("elevation_test/Jan_Afternoon/5m/100_lwir/lwir_2.jpg")["base_frame"] == "Jan_Afternoon/0_2"
    for bad in ["Jan/Jan_Evening/0_lwir/lwir_1.jpg", "May/Jan_Morning/0_lwir/lwir_1.jpg",
                "Jan/Jan_Morning/35_lwir/lwir_1.jpg", "Jan/Jan_Morning/0_lwir/lwir_1 (1).jpg",
                "elevation_test/Jan_Morning/7m/0_lwir/lwir_1.jpg", "Jan/Jan_Morning/lwir_1.jpg",
                "Jan/Jan_Morning/0_lwir/lwir_1.png", "Jan/Jan_Morning/0_lwir/sub/lwir_1.jpg"]:
        with pytest.raises(ValueError):
            parse_amlid_path(bad)


def test_index_rejects_unparsed_paths(tmp_path):
    make_tree(tmp_path, train={"Jan_Morning": ["lwir_1"]})
    _write_pair(tmp_path, "Jan/Jan_Evening/0_lwir", "lwir_2")
    with pytest.raises(ValueError, match="Jan_Evening"):
        index_amlid(tmp_path)


def test_index_reads_voc_boxes(tmp_path):
    d = "Jan/Jan_Noon/20_lwir"
    _write_pair(tmp_path, d, "lwir_5", boxes=[("at_plastic", 100, 200, 160, 250), ("ap_metal", 10, 20, 30, 44)])
    _write_pair(tmp_path, d, "lwir_6", boxes=[], size=None)        # no <size>: Pillow reads 8 x 8
    _write_pair(tmp_path, d, "lwir_7 (1)", with_xml=False)         # a duplicate image without labels
    _write_pair(tmp_path, "Jan/Jan_Noon", "1", with_jpg=False)      # a label file without its image
    (tmp_path / "desktop.ini").write_text("x")
    frames, items, report = index_amlid(tmp_path)
    by_id = frames.set_index("frame_id")
    f5 = by_id.loc["Jan/Jan_Noon/20_lwir/lwir_5.jpg"]
    assert (f5.width, f5.height, f5.blend, f5.time, f5.split) == (640, 512, 20, "noon", "train")
    assert pd.isna(f5.altitude)
    assert tuple(by_id.loc["Jan/Jan_Noon/20_lwir/lwir_6.jpg", ["width", "height"]]) == (8, 8)
    it = items[items.frame_id == "Jan/Jan_Noon/20_lwir/lwir_5.jpg"].sort_values("x1")
    assert it.category.tolist() == ["AP-metal", "AT-plastic"]
    assert it[["x1", "y1", "x2", "y2"]].iloc[1].tolist() == [100, 200, 160, 250]
    assert it[["cx", "cy"]].iloc[0].tolist() == [20, 32]
    assert len(items) == 2
    assert report == {"images_without_labels": ["Jan/Jan_Noon/20_lwir/lwir_7 (1).jpg"],
                      "labels_without_images": ["Jan/Jan_Noon/1.xml"], "ignored": ["desktop.ini"]}


def test_index_rejects_unknown_class(tmp_path):
    _write_pair(tmp_path, "Jan/Jan_Noon/0_lwir", "lwir_5", boxes=[("rock", 1, 2, 3, 4)])
    with pytest.raises(ValueError, match="rock"):
        index_amlid(tmp_path)


def test_validation_keeps_blends_together(tmp_path):
    make_tree(tmp_path, train={"Jan_Morning": [f"lwir_{n}" for n in range(1, 41)],
                               "May_Noon": [f"{k}_lwir_{n}" for k in (0, 1) for n in range(1, 26)]},
              test={("Jan_Morning", "5m"): ["lwir_41", "lwir_42"]})
    frames, _, _ = index_amlid(tmp_path)
    out = assign_validation(frames, fraction=0.2, block=5, seed=0)
    assert len(out) == len(frames) and out.frame_id.tolist() == frames.frame_id.tolist()
    assert (out.groupby("base_frame").split.nunique() == 1).all()   # all 11 blends of a frame in one split
    base = out.drop_duplicates("base_frame")
    assert set(base[base.split == "test"].base_frame) == {"Jan_Morning/0_41", "Jan_Morning/0_42"}
    for cond, g in base[base.split != "test"].groupby(["season", "time"]):
        assert 0.15 <= (g.split == "val").mean() <= 0.25, cond
    for seq, g in base[base.split == "val"].groupby("sequence"):   # whole blocks of consecutive frames
        ns = np.sort(g.frame_number.to_numpy())
        runs = np.split(ns, np.where(np.diff(ns) != 1)[0] + 1)
        assert all(len(r) % 5 == 0 for r in runs), (seq, ns)
    assert assign_validation(frames, seed=0).split.tolist() == out.split.tolist()
    assert assign_validation(frames, seed=1).split.tolist() != out.split.tolist()
    assert (frames.split != "val").all()                            # the input is left as it was


def test_check_structure_counts(tmp_path):
    make_tree(tmp_path, train={"Jan_Morning": ["lwir_1", "lwir_2", "lwir_3"]},
              test={("Jan_Morning", "10m"): ["lwir_4"]})
    frames, _, _ = index_amlid(tmp_path)
    s = check_structure(frames)
    assert (s["images"], s["base_frames"]) == (44, 4)
    assert s["blends_per_base_frame"] == {11: 4}
    assert s["all_blends_present"] is True and s["duplicate_images"] == 0
    assert s["base_frames_by_split"] == {"test": 1, "train": 3}
    assert s["base_frames_in_two_splits"] == 0
    s2 = check_structure(frames[frames.frame_id != "Jan/Jan_Morning/50_lwir/lwir_2.jpg"])
    assert s2["all_blends_present"] is False and s2["blends_per_base_frame"] == {10: 1, 11: 3}


def test_check_structure_flags_a_frame_in_two_splits(tmp_path):
    make_tree(tmp_path, train={"Jan_Afternoon": ["2", "3"]}, test={("Jan_Afternoon", "5m"): ["lwir_2"]})
    frames, _, _ = index_amlid(tmp_path)
    s = check_structure(frames)
    assert s["base_frames_in_two_splits"] == 1 and s["duplicate_images"] == 11


def test_find_amlid_root(tmp_path):
    top = tmp_path / "landmine_final - Copy"
    make_tree(top, train={"Jan_Morning": ["lwir_1"]})
    assert find_amlid_root(tmp_path) == top
    assert find_amlid_root(top) == top
    with pytest.raises(FileNotFoundError):
        find_amlid_root(top / "Jan")


def test_altitude_from_size_recovers_altitude():
    from minespot.data.amlid import altitude_from_size
    spec = {"A": ("test", 5, 40), "B": ("test", 10, 24), "C": ("test", 15, 19), "D": ("test", 20, 15),
            "E": ("train", None, 23), "F": ("train", None, None)}
    frames = pd.DataFrame([{"frame_id": f"{k}.jpg", "base_frame": k, "blend": 0, "split": s, "altitude": a}
                           for k, (s, a, _) in spec.items()])
    frames["altitude"] = frames["altitude"].astype("Int64")
    rows = []
    for k, (_, _, side) in spec.items():
        if side:
            rows += [{"frame_id": f"{k}.jpg", "x1": 0, "y1": 0, "x2": side + d, "y2": 5, "category": "AT-plastic"}
                     for d in (-1, 0, 1)]
        rows.append({"frame_id": f"{k}.jpg", "x1": 0, "y1": 0, "x2": 6, "y2": 6, "category": "AP-metal"})
    out = altitude_from_size(frames, pd.DataFrame(rows)).set_index("base_frame")
    assert out.loc[["A", "B", "C", "D", "E"], "altitude_inferred"].tolist() == [5, 10, 15, 20, 10]
    assert out.loc[["A", "C", "E"], "band_inferred"].tolist() == ["5-10 m", "15-20 m", "5-10 m"]
    assert out.loc["A", "at_median"] == 40 and out.loc["E", "n_at"] == 3
    assert pd.isna(out.loc["F", "altitude_inferred"]) and pd.isna(out.loc["F", "band_inferred"])


def test_frame_lags_and_guard_band():
    from minespot.data.amlid import frame_lags
    base = pd.DataFrame({"frame_id": [f"b{i}" for i in range(7)],
                         "split": ["train", "train", "test", "train", "val", "train", "train"],
                         "sequence": ["s"] * 6 + ["t"], "frame_number": [1, 2, 3, 6, 8, 12, 5]})
    frames = pd.concat([base.assign(blend=0), base.assign(blend=20, frame_id=base.frame_id + "x")], ignore_index=True)
    out = frame_lags(frames, guard=2)
    lag = out[out.blend == 0].lag.tolist()
    assert lag[:6] == [2, 1, 1, 2, 2, 4] and pd.isna(lag[6])                 # no evaluation frame in sequence t
    assert out[out.blend == 0].near_eval.tolist() == [True, True, False, True, False, False, False]
    assert out[out.blend == 20].lag.tolist()[:6] == lag[:6]                  # every blend of a frame alike
