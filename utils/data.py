"""CIFAR-10 in memory: fixed train/validation split and a seeded batch loader with on-device augmentation.
Smoke test: python -m utils.data  (requires: python scripts/download_data.py --data-dir ./data)"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision

from .common import DEFAULT_DATA_DIR, get_device, make_generator

NUM_TRAIN = 50_000


def load_cifar10(data_dir: str | Path = DEFAULT_DATA_DIR, train: bool = True,
                 download: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Return uint8 images of shape (N, 3, 32, 32) and int64 labels. Use train=False only for final evaluation."""
    ds = torchvision.datasets.CIFAR10(str(data_dir), train=train, download=download)
    images = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
    labels = torch.tensor(ds.targets, dtype=torch.long)
    return images, labels


def make_split(n: int = NUM_TRAIN, val_size: int = 5000,
               split_seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (train_idx, val_idx) from a fixed permutation; val_idx[:k] is a random subset for any k."""
    if not 0 < val_size < n:
        raise ValueError("val_size must be in (0, n)")
    perm = torch.randperm(n, generator=make_generator(split_seed))
    return perm[val_size:], perm[:val_size]


def split_fingerprint(idx: torch.Tensor) -> str:
    """Short hash of an index tensor, to record which split a result was computed on."""
    return hashlib.sha1(idx.numpy().tobytes()).hexdigest()[:12]


def random_crop_flip(x: torch.Tensor, gen: torch.Generator, pad: int = 4) -> torch.Tensor:
    """Per-sample random crop (zero padding) and horizontal flip on a float batch (B, C, H, W)."""
    b, c, h, w = x.shape
    dev = x.device
    xp = F.pad(x, (pad, pad, pad, pad))
    i = torch.randint(0, 2 * pad + 1, (b,), generator=gen).to(dev)
    j = torch.randint(0, 2 * pad + 1, (b,), generator=gen).to(dev)
    flip = (torch.rand(b, generator=gen) < 0.5).to(dev)
    rows = (i[:, None] + torch.arange(h, device=dev))[:, None, :, None]
    cols = (j[:, None] + torch.arange(w, device=dev))[:, None, None, :]
    out = xp[torch.arange(b, device=dev)[:, None, None, None],
             torch.arange(c, device=dev)[None, :, None, None], rows, cols]
    return torch.where(flip[:, None, None, None], out.flip(3), out)


class BatchLoader:
    """Iterate over (x, y) batches with x float in [0, 1]; the shuffling/augmentation stream is seeded."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, batch_size: int, *,
                 shuffle: bool = False, augment: bool = False, seed: int = 0,
                 device: str | torch.device = "cpu", drop_last: bool = False) -> None:
        self.device = torch.device(device)
        self.images = images.to(self.device)
        self.labels = labels.to(self.device)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.drop_last = drop_last
        self.gen = make_generator(seed)  # advances across epochs, so a full run is reproducible

    def __len__(self) -> int:
        n = len(self.labels)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self):
        n = len(self.labels)
        order = torch.randperm(n, generator=self.gen) if self.shuffle else torch.arange(n)
        for start in range(0, n, self.batch_size):
            idx = order[start:start + self.batch_size]
            if self.drop_last and len(idx) < self.batch_size:
                break
            idx = idx.to(self.device)
            x = self.images[idx].float().div_(255.0)
            if self.augment:
                x = random_crop_flip(x, self.gen)
            yield x, self.labels[idx]


def get_loaders(data_dir: str | Path = DEFAULT_DATA_DIR, *, batch_size: int = 128,
                val_size: int = 5000, split_seed: int = 0, seed: int = 0,
                device: str | torch.device = "cpu", augment: bool = True):
    """Return (train_loader, val_loader, info) where info records the split used."""
    images, labels = load_cifar10(data_dir, train=True)
    train_idx, val_idx = make_split(len(labels), val_size, split_seed)
    train = BatchLoader(images[train_idx], labels[train_idx], batch_size, shuffle=True,
                        augment=augment, seed=seed, device=device)
    val = BatchLoader(images[val_idx], labels[val_idx], 500, device=device)
    info = {"val_size": val_size, "split_seed": split_seed,
            "train_hash": split_fingerprint(train_idx), "val_hash": split_fingerprint(val_idx)}
    return train, val, info


if __name__ == "__main__":
    dev = get_device()
    images, labels = load_cifar10(DEFAULT_DATA_DIR, train=True)
    print("train tensor:", tuple(images.shape), images.dtype, "| labels:", tuple(labels.shape))

    tr_idx, va_idx = make_split(len(labels), 5000, 0)
    tr2, va2 = make_split(len(labels), 5000, 0)
    print("split sizes :", len(tr_idx), len(va_idx))
    print("disjoint    :", len(set(tr_idx.tolist()) & set(va_idx.tolist())) == 0)
    print("reproducible:", bool(torch.equal(tr_idx, tr2) and torch.equal(va_idx, va2)))
    print("val classes :", torch.bincount(labels[va_idx], minlength=10).tolist())

    ds = torchvision.datasets.CIFAR10(str(DEFAULT_DATA_DIR), train=True, download=False)
    ref = torch.stack([torchvision.transforms.ToTensor()(ds[k][0]) for k in range(8)])
    print("matches ToTensor:", bool(torch.allclose(ref, images[:8].float() / 255, atol=1e-7)))

    train, val, info = get_loaders(batch_size=128, device=dev, seed=1)
    x, y = next(iter(train))
    print("train batch :", tuple(x.shape), x.dtype, float(x.min()), float(x.max()), "| n batches:", len(train))
    again, _, _ = get_loaders(batch_size=128, device=dev, seed=1)
    other, _, _ = get_loaders(batch_size=128, device=dev, seed=2)
    xa, _ = next(iter(again))
    xo, _ = next(iter(other))
    print("same seed -> same batch :", bool(torch.equal(x.cpu(), xa.cpu())))
    print("diff seed -> diff batch :", not bool(torch.equal(x.cpu(), xo.cpu())))
    n_val = sum(len(b[1]) for b in val)
    print("val samples seen:", n_val, "| info:", info)

