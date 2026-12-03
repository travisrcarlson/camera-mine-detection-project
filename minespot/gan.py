"""Generated tiles (P5): a class-conditional DCGAN at 128 x 128, and the generated-against-real check.

P5's design one block larger: the generator takes noise joined to a one-hot class and doubles the
image size five times from 4 x 4; the discriminator takes the image with the one-hot class as extra
channels and halves it five times to 4 x 4 before one logit. DCGAN initialisation, Adam (lr 2e-4,
beta1 0.5) and binary cross-entropy, as in P5. Tiles are flipped and turned by multiples of 90
degrees, since drone tiles have no up or down. The checkpoint is written every epoch and resumed
as the tile classifier's is.
"""
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from minespot.train import TrainConfig, _dihedral, predict_proba, set_seed, train_tile_cnn


@dataclass(frozen=True)
class GANConfig:
    epochs: int
    batch_size: int = 64
    lr: float = 2e-4
    beta1: float = 0.5
    seed: int = 0
    device: str = "cpu"
    z_dim: int = 128
    base: int = 64


def _init(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0.0, 0.02)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


class Generator(nn.Module):
    def __init__(self, z_dim: int = 128, n_classes: int = 2, channels: int = 3, base: int = 64):
        super().__init__()
        self.config = {"z_dim": z_dim, "n_classes": n_classes, "channels": channels, "base": base}
        widths = [base * 16, base * 8, base * 4, base * 2, base]
        layers = [nn.ConvTranspose2d(z_dim + n_classes, widths[0], 4, 1, 0, bias=False),
                  nn.BatchNorm2d(widths[0]), nn.ReLU(True)]                                     # 4 x 4
        for a, b in zip(widths, widths[1:]):                                                   # 8 to 64
            layers += [nn.ConvTranspose2d(a, b, 4, 2, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True)]
        layers += [nn.ConvTranspose2d(base, channels, 4, 2, 1, bias=False), nn.Tanh()]         # 128 x 128
        self.net = nn.Sequential(*layers)
        self.apply(_init)

    def forward(self, z: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
        onehot = F.one_hot(classes.long(), self.config["n_classes"]).float()
        return self.net(torch.cat([z, onehot], dim=1)[:, :, None, None])


class Discriminator(nn.Module):
    def __init__(self, n_classes: int = 2, channels: int = 3, base: int = 64):
        super().__init__()
        self.config = {"n_classes": n_classes, "channels": channels, "base": base}
        widths = [base, base * 2, base * 4, base * 8, base * 16]
        layers = [nn.Conv2d(channels + n_classes, base, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, True)]  # 64
        for a, b in zip(widths, widths[1:]):                                                   # 32 to 4
            layers += [nn.Conv2d(a, b, 4, 2, 1, bias=False), nn.BatchNorm2d(b), nn.LeakyReLU(0.2, True)]
        layers += [nn.Conv2d(base * 16, 1, 4, 1, 0, bias=False)]                               # 1 x 1
        self.net = nn.Sequential(*layers)
        self.apply(_init)

    def forward(self, image: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
        onehot = F.one_hot(classes.long(), self.config["n_classes"]).float()
        maps = onehot[:, :, None, None].expand(-1, -1, image.shape[2], image.shape[3])
        return self.net(torch.cat([image, maps], dim=1)).view(-1)


def _unit(tiles: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(tiles)).to(device).permute(0, 3, 1, 2).float().div(127.5).sub(1)


def _save(path: Path, state: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def train_gan(tiles, classes, cfg: GANConfig, ckpt_path, stop_after=None) -> dict:
    """Train (or resume) the GAN on (n, 128, 128, C) uint8 tiles with integer classes.

    Returns history (epoch, d_loss, g_loss, d_real, d_fake, steps, seconds), path, generator and
    discriminator. Incomplete last batches are dropped, as in P5.
    """
    tiles, classes = np.asarray(tiles), np.asarray(classes).astype(np.int64)
    device, ckpt_path = torch.device(cfg.device), Path(ckpt_path)
    n_classes, channels = int(classes.max()) + 1, tiles.shape[-1]
    set_seed(cfg.seed)
    g = Generator(cfg.z_dim, n_classes, channels, cfg.base).to(device)
    d = Discriminator(n_classes, channels, cfg.base).to(device)
    opt_g = torch.optim.Adam(g.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999))
    opt_d = torch.optim.Adam(d.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999))
    bce, history, start = nn.BCEWithLogitsLoss(), [], 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        if ck["config"] != asdict(cfg) or ck["arch"] != g.config:
            raise ValueError(f"{ckpt_path} was written with another configuration")
        g.load_state_dict(ck["generator"])
        d.load_state_dict(ck["discriminator"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        history, start = ck["history"], ck["epoch"]
    ran = 0
    for epoch in range(start + 1, cfg.epochs + 1):
        t0, gen = time.time(), np.random.default_rng([cfg.seed, epoch])
        torch.manual_seed(cfg.seed * 100_003 + epoch)
        order = gen.permutation(len(tiles))
        g.train()
        d.train()
        totals, steps = dict(d_loss=0.0, g_loss=0.0, d_real=0.0, d_fake=0.0), 0
        for s in range(0, len(order) - cfg.batch_size + 1, cfg.batch_size):
            idx = order[s:s + cfg.batch_size]
            real = _dihedral(_unit(tiles[idx], device), gen)
            cls = torch.from_numpy(classes[idx]).to(device)
            fake = g(torch.randn(len(idx), cfg.z_dim, device=device), cls)
            opt_d.zero_grad(set_to_none=True)
            real_logit, fake_logit = d(real, cls), d(fake.detach(), cls)
            d_loss = bce(real_logit, torch.ones_like(real_logit)) + bce(fake_logit, torch.zeros_like(fake_logit))
            d_loss.backward()
            opt_d.step()
            opt_g.zero_grad(set_to_none=True)
            logit = d(fake, cls)
            g_loss = bce(logit, torch.ones_like(logit))
            g_loss.backward()
            opt_g.step()
            totals["d_loss"] += d_loss.item()
            totals["g_loss"] += g_loss.item()
            totals["d_real"] += torch.sigmoid(real_logit).mean().item()
            totals["d_fake"] += torch.sigmoid(fake_logit).mean().item()
            steps += 1
        history.append({"epoch": epoch, **{k: v / max(steps, 1) for k, v in totals.items()}, "steps": steps,
                        "seconds": round(time.time() - t0, 2)})
        _save(ckpt_path, {"epoch": epoch, "config": asdict(cfg), "arch": g.config, "generator": g.state_dict(),
                          "discriminator": d.state_dict(), "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                          "history": history})
        ran += 1
        if stop_after is not None and ran >= stop_after:
            break
    return {"history": history, "path": str(ckpt_path), "generator": g.eval(), "discriminator": d.eval()}


@torch.no_grad()
def sample(generator: Generator, classes, n: int, seed: int, batch_size: int = 256) -> np.ndarray:
    """n generated tiles as (n, 128, 128, C) uint8; ``classes`` is one class for all or one per tile."""
    generator = generator.eval()
    device = next(generator.parameters()).device
    z = torch.randn(n, generator.config["z_dim"], generator=torch.Generator().manual_seed(seed))
    cls = torch.full((n,), int(classes)) if np.ndim(classes) == 0 else torch.as_tensor(np.asarray(classes))
    if len(cls) != n:
        raise ValueError(f"{len(cls)} classes for {n} tiles")
    parts = []
    for s in range(0, n, batch_size):
        x = generator(z[s:s + batch_size].to(device), cls[s:s + batch_size].to(device))
        parts.append(((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(parts)


def real_vs_generated(real, fake, seed: int = 0, device: str = "cpu", epochs: int = 8) -> float:
    """Held-out accuracy of a small TileCNN trained to tell generated tiles from real ones (P5's check).

    Each set is split in half at random; the CNN learns on one half of each and is scored on the
    other, with batches of n/8 tiles (8 to 64). Near 0.5 means it cannot tell them apart; near 1 means generated tiles are recognisable.
    """
    rng = np.random.default_rng(seed)
    real, fake = np.asarray(real), np.asarray(fake)
    ri, fi = rng.permutation(len(real)), rng.permutation(len(fake))
    r_tr, r_te, f_tr, f_te = real[ri[:len(ri) // 2]], real[ri[len(ri) // 2:]], fake[fi[:len(fi) // 2]], fake[fi[len(fi) // 2:]]
    n_train = len(r_tr) + len(f_tr)          # at least about 8 steps an epoch, so batch statistics settle
    cfg = TrainConfig(epochs=epochs, batch_size=int(np.clip(n_train // 8, 8, 64)), lr=1e-3, weight_decay=1e-4,
                      neg_per_pos=None, seed=seed,
                      device=device, widths=(16, 32, 64, 64), dropout=0.2)
    with tempfile.TemporaryDirectory() as tmp:
        out = train_tile_cnn(np.concatenate([r_tr, f_tr]), np.r_[np.zeros(len(r_tr), int), np.ones(len(f_tr), int)],
                             None, None, cfg, Path(tmp) / "real_vs_generated.ckpt")
    p = predict_proba(out["model"], np.concatenate([r_te, f_te]), device=device)
    truth = np.r_[np.zeros(len(r_te)), np.ones(len(f_te))]
    return float(np.mean((p >= 0.5) == truth))


def match_colour(fake: np.ndarray, real: np.ndarray) -> np.ndarray:
    """Generated tiles with each channel's mean and spread set to the real tiles'."""
    f, r = fake.astype(np.float32), real.astype(np.float32)
    fm, fs = f.mean(axis=(0, 1, 2)), f.std(axis=(0, 1, 2)) + 1e-6
    rm, rs = r.mean(axis=(0, 1, 2)), r.std(axis=(0, 1, 2))
    return np.clip(np.rint((f - fm) / fs * rs + rm), 0, 255).astype(np.uint8)


def jpeg_quality(path) -> int:
    """The JPEG quality (1-100) whose standard luminance table is closest to the file's first table."""
    from PIL import Image
    std = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=float)
    with Image.open(path) as im:
        table = np.array(list(im.quantization[0]), dtype=float)       # compared as sorted values below

    def table_for(q):
        scale = 5000 / q if q < 50 else 200 - 2 * q
        return np.clip(np.floor((std * scale + 50) / 100), 1, 255)
    return int(min(range(1, 101), key=lambda q: np.abs(np.sort(table_for(q)) - np.sort(table)).sum()))


def jpeg_roundtrip(tiles: np.ndarray, quality: int) -> np.ndarray:
    """Tiles compressed and read back as JPEG at ``quality``, like the dataset's own frames."""
    import io
    from PIL import Image
    out = np.empty_like(tiles)
    for k, t in enumerate(tiles):
        buf = io.BytesIO()
        Image.fromarray(t[..., :3]).save(buf, "JPEG", quality=int(quality))
        out[k, ..., :3] = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
        if t.shape[-1] > 3:
            out[k, ..., 3:] = t[..., 3:]
    return out
