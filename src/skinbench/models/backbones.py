"""Frozen backbones and feature extraction (linear-probe mode)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T


def build_backbone(timm_name: str, pretrained: bool = True) -> torch.nn.Module:
    """timm model with the classifier removed: forward() returns pooled features."""
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=0).eval()


def eval_transform(model: torch.nn.Module, image_size: int = 224) -> T.Compose:
    """Same geometry for every model (D-013); mean/std from the checkpoint's own pretraining."""
    cfg = model.pretrained_cfg
    return T.Compose([
        T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))),
    ])


class ImageList(Dataset):
    def __init__(self, paths: list[str], transform) -> None:
        self.paths, self.transform = paths, transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB"))


@torch.no_grad()
def extract_features(model: torch.nn.Module, paths: list[str], device: torch.device,
                     image_size: int = 224, batch_size: int = 64, num_workers: int = 4) -> np.ndarray:
    model = model.to(device).eval()
    dl = DataLoader(ImageList(paths, eval_transform(model, image_size)), batch_size=batch_size,
                    num_workers=num_workers, shuffle=False)
    out = []
    for x in dl:
        out.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def feature_paths(features_dir: Path, key: str) -> tuple[Path, Path]:
    return features_dir / f"{key}.npy", features_dir / f"{key}.ids.csv"


def save_features(features_dir: Path, key: str, ids: list[str], X: np.ndarray) -> None:
    features_dir.mkdir(parents=True, exist_ok=True)
    f, i = feature_paths(features_dir, key)
    np.save(f, X)
    pd.DataFrame({"image_id": ids}).to_csv(i, index=False)


def load_features(features_dir: Path, key: str, image_ids: pd.Series) -> np.ndarray:
    """Features aligned to image_ids; fails if any image is missing."""
    f, i = feature_paths(features_dir, key)
    X = np.load(f)
    pos = pd.Series(np.arange(len(X)), index=pd.read_csv(i)["image_id"])
    missing = ~image_ids.isin(pos.index)
    if missing.any():
        raise KeyError(f"{key}: {int(missing.sum())} images have no features; rerun extract_features.py")
    return X[pos.loc[image_ids].to_numpy()]


class PatchLinear(torch.nn.Module):
    """Exact replacement for a patch-embedding Conv2d with kernel == stride and no padding: unfold + matmul.

    Same weights, same output up to float rounding. Exists because on Apple MPS the input-gradient of a
    stride-16 convolution runs at ~3 img/s (ViT-B), which makes gradient-based XAI infeasible; unfold + matmul
    runs at > 5,000 img/s. Forward-only feature extraction is unaffected either way (D-024).
    """

    def __init__(self, conv: torch.nn.Conv2d) -> None:
        super().__init__()
        k, s = conv.kernel_size, conv.stride
        if k != s or conv.padding not in ((0, 0), 0) or conv.groups != 1 or conv.dilation != (1, 1):
            raise ValueError("PatchLinear needs kernel == stride, no padding, groups 1, dilation 1")
        self.conv = conv  # keeps the original parameters (state_dict keys gain a `.conv` level)
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        kh, kw = self.k
        u = torch.nn.functional.unfold(x, self.k, stride=self.k)  # B, C*kh*kw, L
        y = self.conv.weight.reshape(self.conv.out_channels, -1) @ u
        if self.conv.bias is not None:
            y = y + self.conv.bias[:, None]
        return y.reshape(b, self.conv.out_channels, h // kh, w // kw)


def exact_patch_embed(model: torch.nn.Module) -> torch.nn.Module:
    """Swap `patch_embed.proj` (ViT, Swin) for PatchLinear in place; models without one are returned as is."""
    pe = getattr(model, "patch_embed", None)
    if pe is not None and isinstance(getattr(pe, "proj", None), torch.nn.Conv2d):
        pe.proj = PatchLinear(pe.proj)
    return model
