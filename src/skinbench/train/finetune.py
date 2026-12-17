"""End-to-end fine-tuning for the D-030 sensitivity analysis, nested like the linear probes (train/probe.py).

Per outer unit:
  1. inner CV: for each inner fold j, train on the other inner folds and early-stop on fold j (validation BCE);
     fold j's logits from its best epoch are its out-of-fold (OOF) logits
  2. temperature and the locked threshold are fitted on the OOF logits of all inner folds
  3. final model: retrain on every outer-training row (inner >= 0) for the median best inner epoch, same
     learning-rate schedule (cosine over max_epochs, stopped there), then predict the outer test rows (-1)
Test rows are never seen before step 3's single prediction. No hyperparameter search (fixed in the config).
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
    batch_size: int = 64          # effective batch; micro_batch x accumulation steps when micro_batch is smaller
    micro_batch: int | None = None  # e.g. 16 on a 4 GB GPU; BiT ResNets (GroupNorm) and ViT (LayerNorm) have no
                                   # batch-dependent layers, so accumulation gives the same update
    lr: float = 1e-4
    weight_decay: float = 0.05
    max_epochs: int = 15
    patience: int = 3
    warmup_epochs: float = 1.0
    workers: int = 8
    amp: bool = False             # fp16 autocast on CUDA only
    seed: int = 0
    limit: int | None = None      # smoke test: cap images per partition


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


def _autocast(device: torch.device, on: bool):
    return torch.autocast("cuda", dtype=torch.float16, enabled=on and device.type == "cuda")


@torch.no_grad()
def predict(model: torch.nn.Module, dl: DataLoader, device: torch.device, amp: bool = False) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in dl:
        with _autocast(device, amp):
            out.append(model(x.to(device)).float().squeeze(1).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def train_model(paths: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray | None, cfg: FTConfig,
                device: torch.device, fixed_epochs: int | None = None, log=print) -> dict:
    """Train from the pretrained checkpoint on rows tr. With va: early stopping on validation BCE (patience),
    best epoch kept. Without va: exactly fixed_epochs epochs. The lr schedule always spans max_epochs."""
    torch.manual_seed(cfg.seed)
    model = timm.create_model(cfg.timm_name, pretrained=True, num_classes=1).to(device)
    t_train, t_eval = transforms(model, cfg.image_size)
    micro = cfg.micro_batch or cfg.batch_size
    if cfg.batch_size % micro:
        raise ValueError("batch_size must be a multiple of micro_batch")
    accum = cfg.batch_size // micro
    g = torch.Generator().manual_seed(cfg.seed)
    dl_tr = DataLoader(Images(list(paths[tr]), y[tr], t_train), batch_size=cfg.batch_size, shuffle=True,
                       drop_last=True, num_workers=cfg.workers, generator=g, persistent_workers=cfg.workers > 0)
    dl_va = (DataLoader(Images(list(paths[va]), y[va], t_eval), batch_size=micro * 2, num_workers=cfg.workers)
             if va is not None else None)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    total, warm = cfg.max_epochs * len(dl_tr), int(cfg.warmup_epochs * len(dl_tr))
    lossf = torch.nn.BCEWithLogitsLoss()
    n_epochs = fixed_epochs if va is None else cfg.max_epochs
    best, best_state, best_epoch, wait, step, hist = float("inf"), None, 0, 0, 0, []
    for epoch in range(1, n_epochs + 1):
        model.train()
        run = []
        for x, t in dl_tr:
            for pg in opt.param_groups:
                pg["lr"] = cfg.lr * lr_at(step, total, warm)
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for xs, ts in zip(x.split(micro), t.split(micro)):
                with _autocast(device, cfg.amp):
                    loss = lossf(model(xs.to(device)).squeeze(1).float(), ts.to(device)) / accum
                scaler.scale(loss).backward()
                tot += loss.item()
            scaler.step(opt)
            scaler.update()
            run.append(tot)
            step += 1
        row = {"epoch": epoch, "train_loss": float(np.mean(run))}
        if dl_va is not None:
            z = predict(model, dl_va, device, cfg.amp)
            vloss = float(lossf(torch.from_numpy(z), torch.from_numpy(y[va].astype(np.float32))))
            row.update(val_loss=vloss, val_auroc=fast_auroc(y[va], z))
            if vloss < best:
                best, best_epoch, wait = vloss, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
        hist.append(row)
        log(" ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
        if dl_va is not None and wait >= cfg.patience:
            break
    if dl_va is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = n_epochs
    return {"model": model, "eval_transform": t_eval, "best_epoch": best_epoch, "curves": pd.DataFrame(hist),
            "val_logit": predict(model, dl_va, device, cfg.amp) if dl_va is not None else None}


def predict_rows(model: torch.nn.Module, t_eval, paths: np.ndarray, y: np.ndarray, ix: np.ndarray,
                 cfg: FTConfig, device: torch.device) -> np.ndarray:
    micro = cfg.micro_batch or cfg.batch_size
    dl = DataLoader(Images(list(paths[ix]), y[ix], t_eval), batch_size=micro * 2, num_workers=cfg.workers)
    return predict(model, dl, device, cfg.amp)


def subset(ix: np.ndarray, cfg: FTConfig, rng: np.random.Generator) -> np.ndarray:
    if not cfg.limit or len(ix) <= cfg.limit:
        return ix
    return np.sort(rng.choice(ix, cfg.limit, replace=False))
