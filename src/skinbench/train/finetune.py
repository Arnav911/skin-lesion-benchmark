"""End-to-end fine-tuning for the D-030 sensitivity analysis (frozen-probe conclusions under fine-tuning).

One grouped inner split per outer unit: inner fold 0 = validation (early stopping, temperature, locked
threshold), the other inner folds = training. Test rows (-1) are never seen until the final prediction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from skinbench.evaluate.metrics import fast_auroc


@dataclass
class FTConfig:
    timm_name: str
    image_size: int = 224
    batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 0.05
    max_epochs: int = 15
    patience: int = 3
    warmup_epochs: float = 1.0
    workers: int = 8
    seed: int = 0
    limit: int | None = None  # smoke test: cap images per partition


def cached_path(cache_dir: Path, image_id: str) -> Path:
    return cache_dir / (image_id.replace(":", "__") + ".jpg")


def cache_image(src: str, dst: Path, short_side: int = 256) -> None:
    """Shorter side -> 256 px (bicubic), JPEG q95. Training crops and the 224 px eval resize start from here."""
    if dst.exists():
        return
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = short_side / min(w, h)
        if s < 1:
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst, quality=95)


def transforms(model: torch.nn.Module, size: int) -> tuple[T.Compose, T.Compose]:
    cfg = model.pretrained_cfg
    norm = T.Normalize(cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225)))
    train = T.Compose([
        T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(90),
        T.ColorJitter(0.1, 0.1, 0.1, 0.02), T.ToTensor(), norm,
    ])
    evalt = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size),
                       T.ToTensor(), norm])
    return train, evalt


class Images(Dataset):
    def __init__(self, paths: list[Path], y: np.ndarray, transform) -> None:
        self.paths, self.y, self.transform = paths, y.astype(np.float32), transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB")), self.y[i]


def lr_at(step: int, total: int, warmup: int) -> float:
    """Linear warm-up, then cosine decay to 0 over max_epochs (fraction of base lr)."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


@torch.no_grad()
def predict(model: torch.nn.Module, dl: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    out = [model(x.to(device)).float().squeeze(1).cpu().numpy() for x, _ in dl]
    return np.concatenate(out) if out else np.array([])


def fit(paths: np.ndarray, y: np.ndarray, inner: np.ndarray, cfg: FTConfig, device: torch.device,
        log=print) -> dict:
    """Train on inner >= 1, early-stop on inner == 0 (val loss), predict val and test (inner == -1)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    tr, va, te = np.flatnonzero(inner >= 1), np.flatnonzero(inner == 0), np.flatnonzero(inner == -1)
    if cfg.limit:
        tr, va, te = (np.sort(rng.choice(ix, min(cfg.limit, len(ix)), replace=False)) for ix in (tr, va, te))
    model = timm.create_model(cfg.timm_name, pretrained=True, num_classes=1).to(device)
    t_train, t_eval = transforms(model, cfg.image_size)
    g = torch.Generator().manual_seed(cfg.seed)
    dl_tr = DataLoader(Images(list(paths[tr]), y[tr], t_train), batch_size=cfg.batch_size, shuffle=True,
                       drop_last=True, num_workers=cfg.workers, generator=g, persistent_workers=cfg.workers > 0)
    mk = lambda ix: DataLoader(Images(list(paths[ix]), y[ix], t_eval), batch_size=cfg.batch_size * 2,
                               num_workers=cfg.workers)
    dl_va, dl_te = mk(va), mk(te)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total, warm = cfg.max_epochs * len(dl_tr), int(cfg.warmup_epochs * len(dl_tr))
    lossf = torch.nn.BCEWithLogitsLoss()
    best, best_state, best_epoch, wait, step, hist = float("inf"), None, 0, 0, 0, []
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        run = []
        for x, t in dl_tr:
            for pg in opt.param_groups:
                pg["lr"] = cfg.lr * lr_at(step, total, warm)
            loss = lossf(model(x.to(device)).squeeze(1), t.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run.append(loss.item())
            step += 1
        z = predict(model, dl_va, device)
        yv = y[va]
        vloss = float(lossf(torch.from_numpy(z), torch.from_numpy(yv.astype(np.float32))))
        hist.append({"epoch": epoch, "train_loss": float(np.mean(run)), "val_loss": vloss,
                     "val_auroc": fast_auroc(yv, z)})
        log(f"epoch {epoch}: train loss {hist[-1]['train_loss']:.4f}  val loss {vloss:.4f}  "
            f"val AUROC {hist[-1]['val_auroc']:.3f}")
        if vloss < best:
            best, best_epoch, wait = vloss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return {"val_index": va, "val_logit": predict(model, dl_va, device), "test_index": te,
            "test_logit": predict(model, dl_te, device), "best_epoch": best_epoch,
            "curves": pd.DataFrame(hist), "state": best_state}
