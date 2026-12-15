"""The exact model that produced a reported prediction, as one differentiable module (E6, D-024).

ProbeModel = frozen timm backbone (patch embedding swapped for its exact unfold+matmul form) -> the training-fold
standardiser -> the refitted linear head. Its logit equals the logit in predictions.csv up to float rounding
(checked in scripts/refit_heads.py and scripts/run_xai.py).
"""
from __future__ import annotations

import numpy as np
import torch

from skinbench.models.backbones import build_backbone, exact_patch_embed

# Layer whose activations Grad-CAM uses, and how to turn them into B x C x H x W.
TARGET_LAYER = {
    "resnetv2": "norm",                  # B, 2048, 7, 7 (after the final pre-activation norm + ReLU)
    "tf_efficientnetv2": "bn2",          # B, 1280, 7, 7 (after conv_head + BN + SiLU)
    "vit": "blocks.11.norm1",            # B, 197, 768 -> drop class token -> B, 768, 14, 14
    "swin": "norm",                      # B, 7, 7, 1024 (channels last) -> B, 1024, 7, 7
}


def arch(timm_name: str) -> str:
    return next(k for k in TARGET_LAYER if timm_name.startswith(k))


def to_bchw(act: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "vit":
        tokens = act[:, 1:, :]
        s = int(round(tokens.shape[1] ** 0.5))
        return tokens.transpose(1, 2).reshape(act.shape[0], -1, s, s)
    if kind == "swin":
        return act.permute(0, 3, 1, 2)
    return act


class ProbeModel(torch.nn.Module):
    """backbone -> (f - mu) / sd -> w.f + b; forward returns one logit per image (malignant)."""

    def __init__(self, timm_name: str, head: dict, pretrained: bool = True) -> None:
        super().__init__()
        self.kind = arch(timm_name)
        self.backbone = exact_patch_embed(build_backbone(timm_name, pretrained=pretrained))
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for k in ("mu", "sd", "w", "b"):
            self.register_buffer(k, torch.zeros(()))
        self.set_head(head)
        self.eval()

    def set_head(self, head: dict) -> None:
        """Swap in another outer unit's standardiser + linear head (the backbone is shared)."""
        dev = self.mu.device
        f = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)  # noqa: E731
        self.mu, self.sd = f(head["mu"]).reshape(-1), f(head["sd"]).reshape(-1)
        self.w, self.b = f(head["w"]).reshape(-1), f(head["b"]).reshape(())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((self.backbone(x) - self.mu) / self.sd) @ self.w + self.b

    def target_layer(self) -> torch.nn.Module:
        return dict(self.backbone.named_modules())[TARGET_LAYER[self.kind]]
