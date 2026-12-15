"""E6 building blocks (D-024): exact patch embedding, saliency methods, deletion/insertion, head refit."""
from __future__ import annotations

import numpy as np
import pytest
import timm
import torch

from skinbench.models.backbones import PatchLinear, exact_patch_embed
from skinbench.train.probe import ProbeConfig, fit_final, run_outer
from skinbench.xai.faithfulness import deletion_insertion, pixel_order
from skinbench.xai.model import ProbeModel
from skinbench.xai.saliency import (attention_rollout, centre_disc_map, grad_cam, grad_cam_pp,
                                    integrated_gradients, random_map)


def test_patch_linear_is_exact():
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(3, 32, 16, 16)
    x = torch.randn(2, 3, 224, 224, requires_grad=True)
    ref = conv(x)
    g_ref = torch.autograd.grad(ref.sum(), x)[0]
    out = PatchLinear(conv)(x)
    g = torch.autograd.grad(out.sum(), x)[0]
    assert torch.allclose(out, ref, atol=1e-5) and torch.allclose(g, g_ref, atol=1e-5)
    with pytest.raises(ValueError):
        PatchLinear(torch.nn.Conv2d(3, 8, 3, 1, padding=1))


def test_exact_patch_embed_keeps_vit_output():
    torch.manual_seed(0)
    m = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        ref = m(x)
        out = exact_patch_embed(m)(x)
    assert isinstance(m.patch_embed.proj, PatchLinear)
    assert torch.allclose(out, ref, atol=1e-4)


@pytest.fixture(autouse=True)
def _toy_cnn_layer(monkeypatch):
    import skinbench.xai.model as xm
    monkeypatch.setitem(xm.TARGET_LAYER, "resnet", "layer4")  # torchvision-style toy CNN, tests only


def _probe(name: str, dim: int) -> ProbeModel:
    rng = np.random.default_rng(0)
    head = {"w": rng.normal(size=dim), "b": 0.1, "mu": np.zeros(dim), "sd": np.ones(dim)}
    return ProbeModel(name, head, pretrained=False)


@pytest.mark.parametrize("name,dim", [("vit_tiny_patch16_224", 192), ("resnet18", 512)])
def test_saliency_shapes_and_signs(name, dim):
    torch.manual_seed(0)
    model = _probe(name, dim)
    x = torch.randn(2, 3, 224, 224)
    sign = torch.tensor([1.0, -1.0])
    for fn in (grad_cam, grad_cam_pp):
        m = fn(model, x, sign)
        assert m.shape == (2, 224, 224) and torch.isfinite(m).all() and (m >= 0).all()
    if model.kind == "vit":
        r = attention_rollout(model, x)
        assert r.shape == (2, 224, 224) and (r > 0).all()


def test_integrated_gradients_completeness():
    torch.manual_seed(0)
    model = _probe("resnet18", 512)
    x, base = torch.randn(1, 3, 224, 224), torch.zeros(1, 3, 224, 224)
    sign = torch.tensor([1.0])
    m = integrated_gradients(model, x, sign, base, steps=128)
    with torch.no_grad():
        delta = float(model(x) - model(base))
    assert abs(float(m.sum()) - delta) < 0.05 * abs(delta) + 1e-3


class _Pixels(torch.nn.Module):
    """Toy model whose logit is the mean of the top-left quadrant of channel 0."""

    def forward(self, x):
        return x[:, 0, :16, :16].mean((1, 2)) * 10


def test_deletion_insertion_rewards_the_right_pixels():
    x, ref = torch.ones(1, 3, 32, 32), torch.zeros(1, 3, 32, 32)
    good = np.zeros((32, 32))
    good[:16, :16] = 1
    bad = 1 - good
    m = _Pixels()
    g = deletion_insertion(m, x, ref, good, sign=1.0, steps=16)
    b = deletion_insertion(m, x, ref, bad, sign=1.0, steps=16)
    r = deletion_insertion(m, x, ref, random_map((1, 32, 32), seed=0)[0].numpy(), sign=1.0, steps=16)
    assert g["deletion_auc"] < r["deletion_auc"] < b["deletion_auc"]
    assert g["insertion_auc"] > r["insertion_auc"] > b["insertion_auc"]


def test_pixel_order_breaks_ties_randomly_and_disc_is_centred():
    o = pixel_order(np.zeros((8, 8)), seed=1)
    assert sorted(o) == list(range(64)) and list(o[:8]) != list(range(8))
    d = centre_disc_map((1, 9, 9))[0]
    assert d.argmax() == 4 * 9 + 4


def test_fit_final_reproduces_run_outer():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6)).astype(np.float32)
    y = (X[:, 0] + rng.normal(size=300) > 0).astype(int)
    inner = np.r_[np.repeat([0, 1, 2], 80), -np.ones(60, int)]
    base = ProbeConfig(epochs=20, patience=3, batch_size=64, seed=0)
    r = run_outer(X, y, inner, base, [1e-3, 1e-1])
    head, _ = fit_final(X, y, inner, base, r["weight_decay"], r["epochs"])
    assert np.array_equal(head.logits(X[inner == -1]), r["test_logit"])


def test_per_image_faithfulness_excess_over_random():
    import pandas as pd
    from skinbench.stats.xai import per_image_faithfulness
    rows = []
    for img, (ins, dele) in {"a": (0.9, 0.1), "b": (0.5, 0.4)}.items():
        for meth, shift in [("grad_cam", 0.0), ("random", 0.3), ("centre_disc", 0.2)]:
            rows.append(dict(setting="external", unit="u", image_id=img, y=1, fst_group="I-II", logit_saved=1.0,
                             p_full=0.9, p_ref=0.2, method=meth, insertion_auc=ins - shift, deletion_auc=dele))
    d = per_image_faithfulness(pd.DataFrame(rows)).set_index("image_id")
    assert np.isclose(d.loc["a", "F_grad_cam"], 0.8) and np.isclose(d.loc["a", "ex_grad_cam"], 0.3)
    assert np.isclose(d.loc["b", "ex_centre_disc"], 0.1) and (d["ex_random"] == 0).all()
    assert np.isclose(d.loc["a", "range"], 0.7)


def test_relative_loss_and_weighted_mean():
    from skinbench.stats.xai import draw_counts, relative_loss, weighted_mean
    assert np.isclose(relative_loss(0.9, 0.7, 0.5), 0.5)          # 0.4 above chance -> 0.2
    assert np.isclose(relative_loss(0.2, 0.05), 0.75)
    assert np.isnan(relative_loss(-0.1, 0.05)) and np.isnan(relative_loss(0.5, 0.6, 0.5))
    W = np.vstack([np.ones(4, int), draw_counts(np.array([0, 0, 3, 3]), 4)])
    x = np.array([1.0, 2.0, np.nan, 4.0])
    out = weighted_mean(W, x, np.array([True, True, True, True]))
    assert np.allclose(out, [7 / 3, 2.5])
