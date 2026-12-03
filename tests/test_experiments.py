import pandas as pd
import pytest

from minespot.experiments import CONFIGS, ROLES, fill_blend, select
from minespot.yolo_io import PRED_COLUMNS, boxes_to_flags, read_predictions


def test_config_names_unique_and_headline_present():
    assert all(name == c.name for name, c in CONFIGS.items())
    headline = {n for n, c in CONFIGS.items() if c.role == "headline"}
    assert {"amlid-rgb", "amlid-b20", "amlid-thermal", "suland-rgb"} <= headline
    for pair in [("amlid-low", "amlid-high"), ("amlid-may", "amlid-january"), ("amlid-noon", "amlid-presunset")]:
        a, b = (CONFIGS[p] for p in pair)
        assert a.role == b.role == "shift" and a.blend is None and b.blend is None
        assert [t.filters for t in a.tests] == [t.filters for t in b.tests]          # both scored on the shifted set
    assert CONFIGS["amlid-stack4"].role == "exploratory" and CONFIGS["amlid-stack4"].blend == "stack4"
    for c in CONFIGS.values():
        assert c.role in ROLES and c.seeds == (0, 1, 2) and c.tests
        assert len({t.name for t in c.tests}) == len(c.tests)
        assert all(t.dataset in {"amlid", "suland"} for t in c.tests)
    rgb = CONFIGS["amlid-rgb"]
    assert {(t.dataset, t.rescale) for t in rgb.tests} >= {("amlid", False), ("suland", False), ("suland", True)}


def test_fill_blend_sets_the_survey_blend():
    filled = fill_blend(CONFIGS, 20)
    assert filled["amlid-low"].blend == 20 and all(t.blend == 20 for t in filled["amlid-low"].tests)
    assert filled["amlid-thermal"].blend == 100 and CONFIGS["amlid-low"].blend is None


def test_select_filters_frames():
    f = pd.DataFrame({"frame_id": list("abcdef"), "season": ["May", "May", "January", "May", "January", "May"],
                      "altitude": [5, 15, 20, 20, 10, None], "band": ["5-10 m", "15-20 m", "15-20 m", "15-20 m",
                                                                      "5-10 m", "5-10 m"]})
    assert select(f, {}).frame_id.tolist() == list("abcdef")
    assert select(f, {"season": "May", "altitude": [15, 20]}).frame_id.tolist() == ["b", "d"]
    assert select(f, {"band": "5-10 m"}).frame_id.tolist() == ["a", "e", "f"]
    with pytest.raises(KeyError):
        select(f, {"weather": "rain"})


def test_read_predictions_schema_and_flags(tmp_path):
    p = tmp_path / "preds.csv"
    pd.DataFrame({"frame_id": ["a.jpg", "a.jpg", "b.jpg"], "x1": [10, 100, 0], "y1": [20, 100, 0],
                  "x2": [30, 140, 8], "y2": [40, 160, 8], "conf": [0.9, 0.3, 0.6], "cls": [0, 0, 0],
                  "head": ["nms", "nms", "nms"], "tile": ["none", "none", "none"], "config": ["amlid-rgb"] * 3,
                  "seed": [0, 0, 0]}).to_csv(p, index=False)
    preds = read_predictions(p)
    assert list(preds.columns) == PRED_COLUMNS and preds.conf.dtype == float and preds.seed.dtype.kind == "i"
    f = boxes_to_flags(preds, 0.5)
    assert list(f.columns) == ["frame_id", "x", "y", "score"]
    assert f.values.tolist() == [["a.jpg", 20.0, 30.0, 0.9], ["b.jpg", 4.0, 4.0, 0.6]]
    pd.DataFrame({"frame_id": ["a.jpg"], "x1": [1]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="missing"):
        read_predictions(tmp_path / "bad.csv")


def test_read_predictions_keeps_model_and_test_set(tmp_path):
    p = tmp_path / "p.csv"
    pd.DataFrame({"frame_id": ["a.jpg"], "x1": [0], "y1": [0], "x2": [4], "y2": [4], "conf": [0.5], "cls": [0],
                  "head": ["nms"], "tile": ["none"], "config": ["amlid-rgb"], "seed": [0], "model": ["yolo26s"],
                  "test_set": ["amlid-test"]}).to_csv(p, index=False)
    df = read_predictions(p)
    assert df.columns.tolist() == PRED_COLUMNS + ["model", "test_set"] and df.model.iloc[0] == "yolo26s"


def test_prediction_files_include_gzipped_csv_and_default_head(tmp_path):
    from minespot.yolo_io import default_head, prediction_files
    row = {"frame_id": ["a.jpg", "a.jpg", "b.jpg"], "x1": [0, 0, 1], "y1": [0, 0, 1], "x2": [4, 4, 5], "y2": [4, 4, 5],
           "conf": [0.5, 0.4, 0.3], "cls": [0, 0, 0], "head": ["nms", "nms-free", "nms"],
           "tile": ["none", "none", "640"], "config": ["suland-rgb"] * 3, "seed": [0] * 3, "model": ["yolo26s"] * 3,
           "test_set": ["val"] * 3}
    pd.DataFrame(row).to_csv(tmp_path / "b.csv.gz", index=False)
    pd.DataFrame(row).to_csv(tmp_path / "a.csv", index=False)
    (tmp_path / "notes.txt").write_text("not predictions")
    files = prediction_files(tmp_path)
    assert [p.name for p in files] == ["a.csv", "b.csv.gz"] and prediction_files(tmp_path / "missing") == []
    df = read_predictions(files[1])                                   # gzip read by the same reader
    assert len(df) == 3
    d = default_head(df)
    assert d.conf.tolist() == [0.5] and set(d["head"]) == {"nms"} and set(d.tile) == {"none"}


def test_guard_band_config():
    c = CONFIGS["amlid-rgb-guard"]
    assert (c.dataset, c.blend, c.role, c.train_filters) == ("amlid", 0, "exploratory", {"near_eval": False})
    assert [t.name for t in c.tests] == ["amlid-test"] and c.tests[0].blend == 0
    frames = pd.DataFrame({"near_eval": [True, False, False], "split": ["train"] * 3})
    assert len(select(frames, c.train_filters)) == 2


def test_headline_yolo_label():
    from minespot.yolo_io import headline_yolo
    assert headline_yolo(["yolo26m", "yolo26s (nms-free, none)", "yolo26s", "yolo26s-p2"]) == "yolo26s"
    assert headline_yolo(["yolo26m", "yolo26s-standin"]) == "yolo26s-standin"
    assert headline_yolo(["yolo26m"]) is None
