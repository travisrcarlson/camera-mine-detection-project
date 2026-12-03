import numpy as np
import pytest
import torch

from minespot.model import TileCNN
from minespot.train import TrainConfig, load_tile_cnn, predict_proba, set_seed, train_tile_cnn


def _tiles(n_pos=48, n_neg=144, side=32, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 120, (n_pos + n_neg, side, side, 3)).astype(np.uint8)
    c = side // 2
    x[:n_pos, c - 4:c + 4, c - 4:c + 4] = 250                             # a bright centre on the positives
    y = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    return x, y


def _cfg(**kw):
    base = dict(epochs=2, batch_size=32, lr=3e-3, weight_decay=1e-4, neg_per_pos=2, seed=0, device="cpu",
                widths=(8, 16), dropout=0.1)
    base.update(kw)
    return TrainConfig(**base)


def test_forward_shapes_3_and_4_channels():
    assert TileCNN(3)(torch.zeros(2, 3, 64, 64)).shape == (2, 2)
    assert TileCNN(4, widths=(8, 16, 32))(torch.zeros(5, 4, 96, 96)).shape == (5, 2)
    m = TileCNN(3, widths=(8, 16))
    convs = [l for l in m.modules() if isinstance(l, torch.nn.Conv2d)]
    pools = [l for l in m.modules() if isinstance(l, torch.nn.MaxPool2d)]
    assert len(convs) == 4 and len(pools) == 2                               # two convolutions per block


def test_training_lowers_loss_on_separable_tiles(tmp_path):
    x, y = _tiles()
    vx, vy = _tiles(16, 48, seed=1)
    out = train_tile_cnn(x, y, vx, vy, _cfg(epochs=3), tmp_path / "a.ckpt")
    h = out["history"]
    assert [e["epoch"] for e in h] == [1, 2, 3]
    assert h[-1]["train_loss"] < h[0]["train_loss"]
    assert 1 <= out["best_epoch"] <= 3 and out["path"] == str(tmp_path / "a.ckpt")
    p = predict_proba(out["model"], vx, batch_size=16, device="cpu")
    assert p.shape == (64,) and p.dtype == np.float32 and ((p >= 0) & (p <= 1)).all()
    assert p[:16].mean() > p[16:].mean()


def test_training_drops_ambiguous_tiles_and_samples_negatives(tmp_path):
    x, y = _tiles(16, 100)
    y = y.copy()
    y[-10:] = -1                                                              # ambiguous: left out
    out = train_tile_cnn(x, y, None, None, _cfg(epochs=1, neg_per_pos=3), tmp_path / "b.ckpt")
    assert out["history"][0]["tiles"] == 16 + 48
    assert np.isnan(out["history"][0]["val_loss"]) and out["best_epoch"] == 1


def test_resume_continues_epoch_count(tmp_path):
    x, y = _tiles()
    vx, vy = _tiles(16, 48, seed=1)
    straight = train_tile_cnn(x, y, vx, vy, _cfg(), tmp_path / "s.ckpt")
    first = train_tile_cnn(x, y, vx, vy, _cfg(), tmp_path / "r.ckpt", stop_after=1)
    assert [e["epoch"] for e in first["history"]] == [1]
    resumed = train_tile_cnn(x, y, vx, vy, _cfg(), tmp_path / "r.ckpt")
    assert [e["epoch"] for e in resumed["history"]] == [1, 2]
    a = torch.load(tmp_path / "s.ckpt", weights_only=True)["model"]
    b = torch.load(tmp_path / "r.ckpt", weights_only=True)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)                            # as if never interrupted
    with pytest.raises(ValueError):
        train_tile_cnn(x, y, vx, vy, _cfg(lr=1e-2), tmp_path / "r.ckpt")      # another config, same file


def test_same_seed_same_weights_cpu(tmp_path):
    x, y = _tiles()
    a = train_tile_cnn(x, y, None, None, _cfg(epochs=1), tmp_path / "1.ckpt")["model"].state_dict()
    b = train_tile_cnn(x, y, None, None, _cfg(epochs=1), tmp_path / "2.ckpt")["model"].state_dict()
    c = train_tile_cnn(x, y, None, None, _cfg(epochs=1, seed=1), tmp_path / "3.ckpt")["model"].state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not all(torch.equal(a[k], c[k]) for k in a)
    m = load_tile_cnn(tmp_path / "1.ckpt")
    assert all(torch.equal(m.state_dict()[k], a[k]) for k in a)


def test_set_seed_repeats_draws():
    set_seed(5)
    a = (np.random.rand(), torch.rand(1).item())
    set_seed(5)
    assert (np.random.rand(), torch.rand(1).item()) == a
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
