"""Saliency maps for a one-logit model (E6, D-024). Every function returns B x H x W, higher = more important for
the target class. `sign` is +1 to explain "malignant" and -1 to explain "benign" (the model's own decision).

Methods: Grad-CAM, Grad-CAM++ (Chattopadhay et al. 2018, as in pytorch-grad-cam), Integrated Gradients
(Sundararajan et al. 2017; black-image baseline by default, midpoint rule), attention rollout (Abnar & Zuidema 2020; ViT
only). Reference maps: random (smooth noise) and a centred disc (lesions are usually centred), which any
method must beat to count as faithful.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from skinbench.xai.model import ProbeModel, to_bchw


def upsample(m: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(m[:, None], size=size, mode="bilinear", align_corners=False)[:, 0]


def _act_and_grad(model: ProbeModel, x: torch.Tensor, sign: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    store: dict[str, torch.Tensor] = {}
    h = model.target_layer().register_forward_hook(lambda _m, _i, o: store.__setitem__("a", o))
    try:
        x = x.detach().requires_grad_(True)  # backbone weights are frozen; this keeps activations in the graph
        out = model(x)
        g = torch.autograd.grad((sign * out).sum(), store["a"])[0]
    finally:
        h.remove()
    return to_bchw(store["a"].detach(), model.kind), to_bchw(g.detach(), model.kind)


def grad_cam(model: ProbeModel, x: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    a, g = _act_and_grad(model, x, sign)
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1))
    return upsample(cam, x.shape[-2:])


def grad_cam_pp(model: ProbeModel, x: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    a, g = _act_and_grad(model, x, sign)
    g2, g3 = g ** 2, g ** 3
    alpha = g2 / (2 * g2 + a.sum((2, 3), keepdim=True) * g3 + 1e-7)
    alpha = torch.where(g != 0, alpha, torch.zeros_like(alpha))
    w = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
    return upsample(F.relu((w * a).sum(1)), x.shape[-2:])


def integrated_gradients(model: ProbeModel, x: torch.Tensor, sign: torch.Tensor, baseline: torch.Tensor,
                         steps: int = 32) -> torch.Tensor:
    """Signed IG summed over colour channels. Completeness: map.sum() ~= sign * (f(x) - f(baseline))."""
    alphas = (torch.arange(steps, device=x.device, dtype=x.dtype) + 0.5) / steps
    maps = []
    for i in range(len(x)):
        xi, bi = x[i:i + 1], baseline[i:i + 1]
        path = (bi + alphas[:, None, None, None] * (xi - bi)).detach().requires_grad_(True)
        g = torch.autograd.grad((sign[i] * model(path)).sum(), path)[0]
        maps.append(((xi - bi) * g.mean(0, keepdim=True)).sum(1)[0])
    return torch.stack(maps)


def attention_rollout(model: ProbeModel, x: torch.Tensor) -> torch.Tensor:
    """Class-agnostic ViT rollout: mean over heads, + identity for the residual path, rows renormalised,
    multiplied over layers; the class-token row over patch tokens is the map."""
    if model.kind != "vit":
        raise ValueError("attention rollout is defined here for ViT only (D-024)")
    attns: list[torch.Tensor] = []
    hooks, fused = [], [blk.attn.fused_attn for blk in model.backbone.blocks]
    for blk in model.backbone.blocks:
        blk.attn.fused_attn = False  # fused SDPA never materialises the attention matrix
        hooks.append(blk.attn.attn_drop.register_forward_hook(lambda _m, _i, o: attns.append(o.detach())))
    try:
        with torch.no_grad():
            model(x)
    finally:
        for h, blk, f in zip(hooks, model.backbone.blocks, fused):
            h.remove()
            blk.attn.fused_attn = f
    n = attns[0].shape[-1]
    eye = torch.eye(n, device=x.device)
    roll = eye.expand(len(x), n, n).clone()
    for a in attns:
        a = a.mean(1) + eye
        roll = (a / a.sum(-1, keepdim=True)) @ roll
    cls = roll[:, 0, model.backbone.num_prefix_tokens:]
    s = int(round(cls.shape[-1] ** 0.5))
    return upsample(cls.reshape(len(x), s, s), x.shape[-2:])


def random_map(shape: tuple[int, int, int], seed: int, grid: int = 14) -> torch.Tensor:
    """Smooth random map (noise on a grid x grid lattice, upsampled), the chance-level reference."""
    b, h, w = shape
    noise = torch.from_numpy(np.random.default_rng(seed).random((b, grid, grid)).astype(np.float32))
    return upsample(noise, (h, w))


def centre_disc_map(shape: tuple[int, int, int]) -> torch.Tensor:
    """Importance falls with distance from the image centre (a 'lesion is in the middle' prior)."""
    b, h, w = shape
    yy, xx = torch.meshgrid(torch.arange(h) - (h - 1) / 2, torch.arange(w) - (w - 1) / 2, indexing="ij")
    return (-(yy ** 2 + xx ** 2).sqrt()).expand(b, h, w).clone()
