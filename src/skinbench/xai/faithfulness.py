"""Deletion / insertion faithfulness (Petsiuk et al. 2018), E6 (D-024).

Pixels are ranked by the saliency map. Deletion replaces the top fraction with the blurred image (the
probability of the explained class should fall fast: lower AUC = more faithful). Insertion starts from the
blurred image and restores the top fraction (should rise fast: higher AUC = more faithful). A blurred image,
not black, is the reference for both, because black borders/corners are a known acquisition cue in these
cohorts (E1) and would reward maps for pointing at nothing. Ties in the map are broken randomly (seeded).
"""
from __future__ import annotations

import numpy as np
import torch
import torchvision.transforms.functional as TF


def blur(x: torch.Tensor, sigma: float = 10.0) -> torch.Tensor:
    k = int(2 * round(3 * sigma) + 1)
    return TF.gaussian_blur(x, kernel_size=[k, k], sigma=[sigma, sigma])


def pixel_order(saliency: np.ndarray, seed: int) -> np.ndarray:
    """Flat pixel indices, most important first; ties broken by a seeded random key."""
    flat = saliency.reshape(-1)
    tie = np.random.default_rng(seed).random(flat.size)
    return np.lexsort((tie, -flat))


def deletion_insertion(model: torch.nn.Module, x: torch.Tensor, x_ref: torch.Tensor, saliency: np.ndarray,
                       sign: float, steps: int = 16, seed: int = 0) -> dict[str, float]:
    """x, x_ref: 1 x C x H x W. Returns deletion/insertion AUCs of P(explained class) over the fraction of
    pixels changed (trapezoid on 0..1), plus the probability on the full image and on the reference."""
    _, c, h, w = x.shape
    order = torch.from_numpy(pixel_order(saliency, seed)).to(x.device)
    counts = np.round(np.linspace(0, 1, steps + 1) * h * w).astype(int)
    masks = torch.zeros(steps + 1, h * w, device=x.device)
    for i, k in enumerate(counts):
        masks[i, order[:k]] = 1.0
    masks = masks.reshape(steps + 1, 1, h, w)
    deletion = x * (1 - masks) + x_ref * masks
    insertion = x_ref * (1 - masks) + x * masks
    with torch.no_grad():
        p = torch.sigmoid(sign * model(torch.cat([deletion, insertion]))).float().cpu().numpy().astype(np.float64)
    p_del, p_ins = p[:steps + 1], p[steps + 1:]
    frac = counts / (h * w)
    return {"deletion_auc": float(np.trapezoid(p_del, frac)), "insertion_auc": float(np.trapezoid(p_ins, frac)),
            "p_full": float(p_del[0]), "p_ref": float(p_ins[0])}
