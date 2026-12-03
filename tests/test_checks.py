import hashlib
import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from minespot.data.checks import average_hash, blend_alignment, box_size_profile, file_digest, near_duplicates


def _smooth(seed, h=64, w=80):
    small = np.random.default_rng(seed).uniform(0, 255, (h // 8, w // 8, 3)).astype(np.uint8)
    return np.asarray(Image.fromarray(small).resize((w, h), Image.BILINEAR))


def _pair(seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (64, 80, 3)).astype(np.uint8), rng.integers(0, 256, (64, 80, 3)).astype(np.uint8)


def test_file_digest_matches_hashlib(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc" * 1_000_000)
    assert file_digest(p, "md5") == hashlib.md5(p.read_bytes()).hexdigest()
    assert file_digest(p, "sha256") == hashlib.sha256(p.read_bytes()).hexdigest()


def test_blend_alignment_recovers_alpha():
    rgb, thermal = _pair()
    blend = np.round(0.7 * rgb.astype(float) + 0.3 * thermal).astype(np.uint8)
    r = blend_alignment(rgb, thermal, blend, alpha=0.3)
    assert abs(r["alpha"] - 0.3) < 0.02
    assert r["residual"] < 1 and r["nominal_residual"] < 1


def test_blend_alignment_flags_shifted_thermal():
    rgb, thermal = _pair()
    blend = np.round(0.7 * rgb.astype(float) + 0.3 * thermal).astype(np.uint8)
    r = blend_alignment(rgb, np.roll(thermal, 5, axis=1), blend, alpha=0.3)
    assert r["residual"] > 5 and r["nominal_residual"] > 5


def test_average_hash_bits():
    img = _smooth(4)
    h = average_hash(Image.fromarray(img))
    assert h.shape == (256,) and h.dtype == bool
    assert (average_hash(img) == h).all()                             # array or image, same hash
    assert (average_hash(255 - img) != h).mean() > 0.9                # the negative flips the bits


def test_near_duplicates_finds_recompressed_copy():
    imgs = {"a1": _smooth(1), "a2": _smooth(2), "b3": _smooth(3)}
    buf = io.BytesIO()
    Image.fromarray(imgs["a1"]).save(buf, "JPEG", quality=60)
    imgs["b1"] = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    out = near_duplicates(pd.DataFrame({"frame_id": ["a1", "a2"]}), pd.DataFrame({"frame_id": ["b1", "b3"]}),
                          lambda fid: Image.fromarray(imgs[fid]), max_distance=10)
    assert list(out.columns) == ["frame_id", "nearest", "distance", "near_duplicate"]
    b1, b3 = out.set_index("frame_id").loc["b1"], out.set_index("frame_id").loc["b3"]
    assert b1.nearest == "a1" and b1.distance <= 10 and bool(b1.near_duplicate)
    assert b3.distance > 10 and not bool(b3.near_duplicate)


def test_box_size_profile_columns():
    items = pd.DataFrame({"altitude": [5, 5, 5, 10], "x1": [0, 0, 0, 0], "y1": [0, 0, 0, 0],
                          "x2": [10, 20, 30, 8], "y2": [40, 5, 5, 4]})
    p = box_size_profile(items, by="altitude")
    assert list(p.columns) == ["altitude", "n", "median", "p10", "p90"]
    r5 = p.set_index("altitude").loc[5]
    assert (r5.n, r5["median"]) == (3, 30)                            # longer sides 40, 20, 30
    assert r5.p10 == pytest.approx(22) and r5.p90 == pytest.approx(38)
    assert box_size_profile(items, by=["altitude"]).shape == (2, 5)


def test_blend_shift_test_finds_offset():
    from minespot.data.checks import blend_shift_test
    rgb, thermal = _pair(1)
    blend = np.round(0.55 * rgb.astype(float) + 0.4 * thermal + 10).astype(np.uint8)   # with an offset
    r = blend_shift_test(rgb, thermal, blend, max_shift=3)
    assert r["best_shift"] == (0, 0) and r["residual_at_zero"] < 1 and r["residual_at_2px"] > 5
    moved = blend_shift_test(rgb, np.roll(thermal, 2, axis=1), blend, max_shift=3)
    assert moved["best_shift"] == (-2, 0)                                              # undoes the roll
