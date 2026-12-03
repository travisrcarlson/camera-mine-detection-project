import numpy as np
import torch

from minespot.gan import Discriminator, GANConfig, Generator, real_vs_generated, sample, train_gan


def test_generator_and_discriminator_shapes():
    for channels in (3, 4):
        g = Generator(z_dim=16, n_classes=3, channels=channels, base=4)
        d = Discriminator(n_classes=3, channels=channels, base=4)
        x = g(torch.randn(2, 16), torch.tensor([0, 2]))
        assert x.shape == (2, channels, 128, 128) and float(x.detach().abs().max()) <= 1
        assert d(x, torch.tensor([0, 2])).shape == (2,)
    ups = [m for m in Generator(16, 2, 3, 4).modules() if isinstance(m, torch.nn.ConvTranspose2d)]
    downs = [m for m in Discriminator(2, 3, 4).modules() if isinstance(m, torch.nn.Conv2d)]
    assert len(ups) == 6 and len(downs) == 6                    # P5's five, plus one up and one down


def test_one_gan_step_runs(tmp_path):
    rng = np.random.default_rng(0)
    tiles = rng.integers(0, 256, (16, 128, 128, 3)).astype(np.uint8)
    classes = np.r_[np.zeros(8, int), np.ones(8, int)]
    cfg = GANConfig(epochs=1, batch_size=8, lr=2e-4, beta1=0.5, seed=0, device="cpu", z_dim=16, base=4)
    out = train_gan(tiles, classes, cfg, tmp_path / "gan.ckpt")
    h = out["history"]
    assert len(h) == 1 and np.isfinite([h[0]["d_loss"], h[0]["g_loss"]]).all() and h[0]["steps"] == 2
    assert (tmp_path / "gan.ckpt").exists()
    s = sample(out["generator"], 1, 5, seed=0)
    assert s.shape == (5, 128, 128, 3) and s.dtype == np.uint8
    assert (sample(out["generator"], 1, 5, seed=0) == s).all()
    assert sample(out["generator"], [0, 1, 1], 3, seed=1).shape == (3, 128, 128, 3)
    again = train_gan(tiles, classes, cfg, tmp_path / "gan.ckpt")              # already done: loads, adds nothing
    assert len(again["history"]) == 1


def test_real_vs_generated_separates_obvious_sets():
    rng = np.random.default_rng(1)
    flat = np.clip(rng.normal(128, 3, (60, 32, 32, 3)), 0, 255).astype(np.uint8)
    noise = rng.integers(0, 256, (60, 32, 32, 3)).astype(np.uint8)
    assert real_vs_generated(flat, noise, seed=0) > 0.9
