"""Training and prediction for the tile classifier, with P4's practice.

Class-weighted cross-entropy ("balanced" weights from each epoch's sample), AdamW, a cosine
schedule over the epochs and fixed seeds. Each epoch keeps every positive tile and draws
``neg_per_pos`` negatives per positive afresh, as P5 sampled background squares (negatives include
tiles that hold an item off-centre). Tiles are flipped and turned by multiples of 90 degrees at random.

The checkpoint is written after every epoch and holds the last and the best weights (by
validation loss, class-weighted as in training). Calling again with the same file resumes after
the last finished epoch; each epoch's draws come from (seed, epoch), so a resumed run ends where
an uninterrupted one would.
"""
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from minespot.model import TileCNN


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    neg_per_pos: float | None
    seed: int
    device: str = "cpu"
    widths: tuple = (32, 64, 128, 256)
    dropout: float = 0.3


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch, and ask cuDNN for deterministic algorithms."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _to_tensor(tiles: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(tiles)).to(device).permute(0, 3, 1, 2).float().div_(255)


def _dihedral(x: torch.Tensor, gen: np.random.Generator) -> torch.Tensor:
    """A random flip and a random turn by a multiple of 90 degrees for each (square) tile."""
    k, flip = gen.integers(0, 4, len(x)), gen.integers(0, 2, len(x))
    out = x.clone()
    for kk in range(4):
        for ff in range(2):
            idx = np.flatnonzero((k == kk) & (flip == ff))
            if len(idx):
                t = torch.from_numpy(idx).to(x.device)
                y = torch.flip(x[t], dims=[3]) if ff else x[t]
                out[t] = torch.rot90(y, kk, dims=[2, 3])
    return out


def _balanced(labels: np.ndarray, device) -> torch.Tensor | None:
    counts = np.bincount(labels, minlength=2)
    if (counts == 0).any():
        return None
    return torch.tensor(len(labels) / (2 * counts), dtype=torch.float32, device=device)


@torch.no_grad()
def _val_loss(model, tiles, labels, batch_size, device) -> float:
    if tiles is None or len(tiles) == 0:
        return float("nan")
    labels = np.asarray(labels)
    keep = labels >= 0
    tiles, labels = tiles[keep], labels[keep]
    w = _balanced(labels, device)
    model.eval()
    total = 0.0
    for s in range(0, len(tiles), batch_size):
        y = torch.from_numpy(labels[s:s + batch_size]).to(device)
        total += F.cross_entropy(model(_to_tensor(tiles[s:s + batch_size], device)), y, weight=w,
                                 reduction="sum").item()      # with weights: the sum of w[y] * loss
    norm = len(labels) if w is None else float(w[torch.from_numpy(labels).to(device)].sum())
    return total / norm


def _save(path: Path, state: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def train_tile_cnn(tiles, labels, val_tiles, val_labels, cfg: TrainConfig, ckpt_path, stop_after=None) -> dict:
    """Train (or resume) a TileCNN; returns history, best_epoch, best_val_loss, path and the best model.

    ``tiles`` is (n, side, side, C) uint8 and ``labels`` holds 1, 0 or -1. ``stop_after`` ends this
    call after that many epochs (the checkpoint stays resumable), for sessions with a time limit.
    """
    tiles, labels = np.asarray(tiles), np.asarray(labels).astype(np.int64)
    keep = labels >= 0
    tiles, labels = tiles[keep], labels[keep]
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    if len(pos) == 0:
        raise ValueError("no positive tiles")
    device, ckpt_path, conf = torch.device(cfg.device), Path(ckpt_path), asdict(cfg)
    conf["widths"] = list(conf["widths"])
    set_seed(cfg.seed)
    model = TileCNN(tiles.shape[-1], cfg.widths, cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    history, start, best_epoch, best_loss, best_state = [], 0, None, float("inf"), None
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        if ck["config"] != conf or ck["arch"] != model.config:
            raise ValueError(f"{ckpt_path} was written with another configuration")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        history, start = ck["history"], ck["epoch"]
        best_epoch, best_loss, best_state = ck["best_epoch"], ck["best_val_loss"], ck["best_model"]
    ran = 0
    for epoch in range(start + 1, cfg.epochs + 1):
        t0 = time.time()
        gen = np.random.default_rng([cfg.seed, epoch])
        torch.manual_seed(cfg.seed * 100_003 + epoch)
        n_neg = len(neg) if cfg.neg_per_pos is None else min(len(neg), int(round(cfg.neg_per_pos * len(pos))))
        sample = np.concatenate([pos, gen.choice(neg, n_neg, replace=False)])
        gen.shuffle(sample)
        w = _balanced(labels[sample], device)
        model.train()
        total, seen = 0.0, 0
        for s in range(0, len(sample), cfg.batch_size):
            idx = sample[s:s + cfg.batch_size]
            if len(idx) < 2:                                   # batch normalisation needs two tiles
                continue
            x = _dihedral(_to_tensor(tiles[idx], device), gen)
            loss = F.cross_entropy(model(x), torch.from_numpy(labels[idx]).to(device), weight=w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total, seen = total + loss.item() * len(idx), seen + len(idx)
        lr = opt.param_groups[0]["lr"]
        sched.step()
        val = _val_loss(model, val_tiles, val_labels, cfg.batch_size, device)
        history.append({"epoch": epoch, "train_loss": total / max(seen, 1), "val_loss": val, "lr": lr,
                        "tiles": int(len(sample)), "seconds": round(time.time() - t0, 2)})
        if best_epoch is None or val < best_loss or (np.isnan(val) and np.isnan(best_loss)):
            best_epoch, best_loss = epoch, val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        _save(ckpt_path, {"epoch": epoch, "config": conf, "arch": model.config, "model": model.state_dict(),
                          "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "history": history,
                          "best_epoch": best_epoch, "best_val_loss": best_loss, "best_model": best_state})
        ran += 1
        if stop_after is not None and ran >= stop_after:
            break
    model.load_state_dict(best_state)
    return {"history": history, "best_epoch": best_epoch, "best_val_loss": best_loss, "path": str(ckpt_path),
            "model": model}


def load_tile_cnn(ckpt_path, device: str = "cpu") -> TileCNN:
    """The best weights stored in a training checkpoint, in eval mode."""
    ck = torch.load(Path(ckpt_path), map_location=device, weights_only=True)
    model = TileCNN(**ck["arch"]).to(device)
    model.load_state_dict(ck["best_model"])
    return model.eval()


@torch.no_grad()
def predict_proba(model, tiles, batch_size: int = 512, device: str = "cpu") -> np.ndarray:
    """Probability of "mine" for each tile, as float32."""
    model = model.to(device).eval()
    tiles = np.asarray(tiles)
    out = np.empty(len(tiles), dtype=np.float32)
    for s in range(0, len(tiles), batch_size):
        p = torch.softmax(model(_to_tensor(tiles[s:s + batch_size], device)), dim=1)[:, 1]
        out[s:s + batch_size] = p.float().cpu().numpy()
    return out
