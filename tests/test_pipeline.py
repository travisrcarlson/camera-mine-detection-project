import numpy as np
import pandas as pd
import pytest
from PIL import Image

from minespot.data.amlid import find_amlid_root
from minespot.infer import score_frames
from minespot.pipeline import (amlid_loader, amlid_tables, build_tiles, rescaled_spec, smoke_subset_amlid,
                               spec_from_dict, spec_to_dict, tile_spec_from_items)
from minespot.tiles import TileSpec
from test_amlid import _write_pair, make_tree


def test_find_amlid_root_two_levels(tmp_path):
    top = tmp_path / "x" / "landmine_final - Copy"
    make_tree(top, train={"Jan_Morning": ["lwir_1"]})
    assert find_amlid_root(tmp_path) == top


def test_amlid_tables_add_band_and_condition(tmp_path):
    for n in range(1, 13):
        for b in range(0, 101, 10):
            _write_pair(tmp_path, f"May/May_Noon/{b}_lwir", f"0_lwir_{n}", boxes=[("at_plastic", 0, 0, 24 if n < 7 else 15, 5)])
    for alt, side in (("5m", 40), ("10m", 24), ("15m", 19), ("20m", 15)):
        for b in range(0, 101, 10):
            _write_pair(tmp_path, f"elevation_test/May_Noon/{alt}/{b}_lwir", f"0_lwir_{20 + side}", boxes=[("at_metal", 0, 0, side, 5)])
    frames, items, report = amlid_tables(tmp_path, seed=0, block=2)
    base = frames.drop_duplicates("base_frame").set_index("base_frame")
    assert set(base.split) == {"train", "val", "test"}
    assert base.loc["May_Noon/0_60", "band"] == "5-10 m" and base.loc["May_Noon/0_60", "band_source"] == "labelled"
    assert base.loc["May_Noon/0_35", "band"] == "15-20 m"
    assert base.loc["May_Noon/0_1", "band"] == "5-10 m" and base.loc["May_Noon/0_1", "band_source"] == "inferred"
    assert base.loc["May_Noon/0_9", "band"] == "15-20 m"
    assert base.loc["May_Noon/0_1", "condition"] == "May, noon, 5-10 m"


def test_tile_spec_from_items_and_rescale():
    items = pd.DataFrame({"x1": 0, "y1": 0, "x2": np.r_[np.full(95, 20.0), np.full(5, 60.0)], "y2": 10.0})
    s = tile_spec_from_items(items, input_px=128, quantile=0.99)
    assert (s.tile_px, s.stride_px, s.input_px, s.scale) == (128, 64, 128, 1.0)     # 2 x 60 -> 128
    big = items.assign(x2=items.x2 * 5)
    sb = tile_spec_from_items(big, input_px=128, quantile=0.99)
    assert sb.frame_tile_px == 608 and sb.input_px == 128                            # 2 x 300 -> 608, shown at 128
    assert spec_from_dict(spec_to_dict(sb)) == sb
    r = rescaled_spec(s, median_train=20.0, median_test=100.0)
    assert r.frame_tile_px == 640 and r.tile_px == 128                               # test items five times larger


def test_build_tiles_labels_and_negatives(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (128, 192, 3)).astype(np.uint8)
    frames = pd.DataFrame({"frame_id": ["a", "b"], "width": [192, 192], "height": [128, 128]})
    items = pd.DataFrame({"frame_id": ["a"], "x1": [60.0], "y1": [60.0], "x2": [70.0], "y2": [70.0],
                          "category": ["AP-metal"], "cx": [65.0], "cy": [65.0]})
    spec = TileSpec(64, 32, 32, 1.0)
    tiles, labels, meta = build_tiles(frames, items, lambda f: img, spec, neg_per_frame=None, seed=0)
    assert tiles.shape[1:] == (32, 32, 3) and len(tiles) == len(labels) == len(meta)
    assert (labels == 1).sum() == 1 and meta[meta.label == 1].category.tolist() == ["AP-metal"]
    assert set(np.unique(labels)) == {0, 1}                     # tiles holding an item off-centre are negatives
    assert int(meta.off_centre.sum()) == 8 and (labels == 0).sum() == 8 + 6 + 15     # 8 off-centre, 21 empty
    assert not meta[meta.label == 1].off_centre.any()
    few = build_tiles(frames, items, lambda f: img, spec, neg_per_frame=2, seed=0)
    assert (few[1] == 0).sum() == 8 + 2 + 2 and (few[1] == 1).sum() == 1           # the cap is on empty tiles only
    assert int(few[2].off_centre.sum()) == 8


def test_score_frames_pads_small_frames():
    img = np.zeros((40, 50, 3), np.uint8)
    frames = pd.DataFrame({"frame_id": ["s"], "width": [50], "height": [40]})

    class Mean(__import__("torch").nn.Module):
        def forward(self, x):
            m = x.mean(dim=(1, 2, 3))
            return __import__("torch").stack([m * 0, m], 1)
    out = score_frames(Mean(), frames, lambda f: img, TileSpec(64, 32, 64, 1.0), "cpu", 8)
    assert len(out) == 1 and (out.x1.iloc[0], out.y1.iloc[0]) == (64, 64)            # one tile over the padded frame


def test_smoke_subset_amlid_keeps_every_split(tmp_path):
    make_tree(tmp_path, train={"May_Noon": [f"0_lwir_{n}" for n in range(1, 21)]},
              test={("May_Noon", "5m"): ["0_lwir_30", "0_lwir_31"], ("May_Noon", "20m"): ["0_lwir_40"]})
    frames, items, _ = amlid_tables(tmp_path, seed=0)
    f, i = smoke_subset_amlid(frames, items, train_per_condition=3, val_per_condition=2)
    base = f.drop_duplicates("base_frame")
    assert (base.split == "train").sum() == 3 and (base.split == "val").sum() == 2
    assert (base.split == "test").sum() == 2                                         # one per test cell
    assert set(i.frame_id) <= set(f.frame_id)


def test_amlid_loader_stacks_thermal(tmp_path):
    make_tree(tmp_path, train={"May_Noon": ["0_lwir_1"]})
    load = amlid_loader(tmp_path, stack4=True)
    assert load("May/May_Noon/0_lwir/0_lwir_1.jpg").shape == (8, 8, 4)
    assert amlid_loader(tmp_path)("May/May_Noon/20_lwir/0_lwir_1.jpg").shape == (8, 8, 3)


def test_config_frames_and_specs():
    from minespot.experiments import CONFIGS, fill_blend
    from minespot.pipeline import frames_for_test, frames_for_training, run_name, spec_for
    amlid_frames = pd.DataFrame({"frame_id": list("abcdef"), "split": ["train", "train", "val", "test", "test", "train"],
                                 "blend": [0, 20, 0, 0, 0, 0], "season": ["May", "May", "May", "January", "May", "January"],
                                 "band": ["5-10 m"] * 6, "altitude": [None, None, None, 15, 5, None]})
    items = pd.DataFrame({"frame_id": ["a", "d"]})
    suland_frames = pd.DataFrame({"frame_id": ["s1", "s2"], "split": ["train", "usa"]})
    amlid, suland = (amlid_frames, items), (suland_frames, items.iloc[:0])
    f, i = frames_for_training(CONFIGS["amlid-rgb"], "train", amlid, suland)
    assert f.frame_id.tolist() == ["a", "f"] and i.frame_id.tolist() == ["a"]
    may = fill_blend(CONFIGS, 0)["amlid-may"]
    assert frames_for_training(may, "train", amlid, suland)[0].frame_id.tolist() == ["a"]
    assert frames_for_test(may.tests[0], amlid, suland)[0].frame_id.tolist() == ["d"]
    usa = [t for t in CONFIGS["amlid-rgb"].tests if t.name == "suland-usa-rescaled"][0]
    assert frames_for_test(usa, amlid, suland)[0].frame_id.tolist() == ["s2"]
    specs = {"amlid": {"tile_px": 128, "stride_px": 64, "input_px": 128, "scale": 1.0, "median_px": 20.0},
             "suland": {"tile_px": 128, "stride_px": 64, "input_px": 128, "scale": 0.2, "median_px": 200.0}}
    assert spec_for("amlid", "amlid", False, specs).frame_tile_px == 128
    assert spec_for("amlid", "suland", False, specs).frame_tile_px == 128                 # as filmed
    assert spec_for("amlid", "suland", True, specs).frame_tile_px == 1280                # items shown at 20 px
    assert run_name("amlid-rgb", 2) == "amlid-rgb-seed2" and run_name("amlid-rgb", 0, "hgb") == "hgb-amlid-rgb-seed0"


def test_score_frames_takes_a_function():
    img = np.full((64, 64, 3), 7, np.uint8)
    frames = pd.DataFrame({"frame_id": ["a"], "width": [64], "height": [64]})
    out = score_frames(lambda tiles: np.full(len(tiles), 0.25), frames, lambda f: img, TileSpec(32, 16, 32, 1.0))
    assert len(out) == 9 and (out.score == 0.25).all()


def test_gan_colour_and_jpeg_match(tmp_path):
    from minespot.gan import jpeg_quality, jpeg_roundtrip, match_colour
    rng = np.random.default_rng(0)
    real = rng.normal(100, 10, (20, 16, 16, 3)).clip(0, 255).astype(np.uint8)
    fake = rng.normal(180, 40, (20, 16, 16, 3)).clip(0, 255).astype(np.uint8)
    m = match_colour(fake, real)
    assert abs(m.mean() - real.mean()) < 2 and abs(m.std() - real.std()) < 2
    Image.fromarray(real[0]).save(tmp_path / "q.jpg", quality=85)
    assert abs(jpeg_quality(tmp_path / "q.jpg") - 85) <= 2
    r = jpeg_roundtrip(m, 85)
    assert r.shape == m.shape and r.dtype == np.uint8 and np.abs(r.astype(int) - m).mean() < 15


def test_download_keeps_a_checked_file(tmp_path):
    import hashlib
    from minespot.pipeline import download
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    md5 = hashlib.md5(b"abc").hexdigest()
    assert download("https://invalid.example/x", f, md5=md5, size=3) == f            # no network call needed


def test_runner_tiles_filter_and_score(tmp_path):
    import json
    from minespot.experiments import CONFIGS, fill_blend
    from minespot.pipeline import Runner
    root = tmp_path / "amlid"
    make_tree(root, train={"May_Noon": [f"0_lwir_{n}" for n in range(1, 11)], "Jan_Noon": [f"lwir_{n}" for n in range(1, 6)]},
              test={("May_Noon", "5m"): ["0_lwir_20"], ("Jan_Noon", "20m"): ["lwir_30"]})
    frames, items, _ = amlid_tables(root, seed=0)
    out = tmp_path / "out"
    (out / "splits").mkdir(parents=True)
    frames.to_csv(out / "splits" / "amlid_frames.csv", index=False)
    items.to_csv(out / "splits" / "amlid_items.csv", index=False)
    pd.DataFrame(columns=["frame_id", "split", "video", "index", "width", "height"]).to_csv(out / "splits" / "suland_frames.csv", index=False)
    pd.DataFrame(columns=["frame_id", "x1", "y1", "x2", "y2", "category", "cx", "cy"]).to_csv(out / "splits" / "suland_items.csv", index=False)
    spec = {"tile_px": 8, "stride_px": 4, "input_px": 8, "scale": 1.0, "median_px": 20.0, "halo_min_px": 4}
    (out / "tile_specs.json").write_text(json.dumps({"amlid": spec, "suland": spec}))
    r = Runner(out, root, None)
    cfg = fill_blend(CONFIGS, 0)
    x_all, y_all, m_all = r.tiles(cfg["amlid-rgb"], "train")
    x_may, y_may, m_may = r.tiles(cfg["amlid-may"], "train")
    assert len(x_may) < len(x_all) and m_may.frame_id.str.startswith("May/").all()
    may = cfg["amlid-may"]
    paths = r.score("m", lambda t: np.full(len(t), 0.5), may)
    assert [p.name for p in paths] == ["val.csv.gz", "amlid-test-january.csv.gz"] and all(p.exists() for p in paths)
    assert pd.read_csv(paths[1]).frame_id.str.startswith("elevation_test/Jan_Noon").all()


def test_save_scores_writes_whole_files_only(tmp_path, monkeypatch):
    from pathlib import Path
    from minespot.pipeline import load_scores, save_scores
    df = pd.DataFrame({"frame_id": ["a", "b"], "row": [0, 1], "col": [0, 0], "x0": [0, 0], "y0": [0, 64],
                       "x1": [128, 128], "y1": [128, 192], "score": [0.25, 0.75]})
    save_scores(df, tmp_path / "s" / "val.csv.gz")
    assert load_scores(tmp_path / "s" / "val.csv.gz").score.tolist() == [0.25, 0.75]

    def cut_off(self, target, *args, **kwargs):              # a disconnect while writing
        Path(target).write_bytes(b"partial")
        raise OSError("disconnected")
    monkeypatch.setattr(pd.DataFrame, "to_csv", cut_off)
    with pytest.raises(OSError):
        save_scores(df, tmp_path / "s" / "test.csv.gz")
    assert not (tmp_path / "s" / "test.csv.gz").exists()     # so the next session scores the set again


def test_survey_inputs_list_what_notebook_06_reads(tmp_path):
    from minespot.pipeline import survey_inputs
    names = sorted(p.relative_to(tmp_path).as_posix() for p in survey_inputs(tmp_path, "amlid-rgb-seed0", "amlid-may-seed0"))
    assert names == ["scores/amlid-may-seed0/amlid-test-january.csv.gz", "scores/amlid-may-seed0/val.csv.gz",
                     "scores/amlid-rgb-seed0/amlid-test.csv.gz", "scores/amlid-rgb-seed0/val.csv.gz",
                     "splits/amlid_frames.csv", "splits/amlid_items.csv", "splits/suland_frames.csv",
                     "splits/suland_items.csv", "survey_blend.json", "tile_specs.json"]


def test_time_estimate_adds_up_runs():
    from minespot.pipeline import time_estimate
    est = time_estimate({"amlid-rgb": 30.0, "suland-rgb": 600.0}, {"amlid-rgb": 40, "suland-rgb": 20}, seeds=(0, 1, 2))
    assert est.columns.tolist() == ["config", "seeds", "epoch_seconds", "epochs", "hours"]
    assert est.set_index("config").hours.to_dict() == pytest.approx({"amlid-rgb": 1.0, "suland-rgb": 10.0})
    assert est.attrs["total_hours"] == pytest.approx(11.0)
