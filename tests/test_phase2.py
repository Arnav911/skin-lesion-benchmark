"""Phase 2: metrics, probe training, and the rule that outer-test data never chooses anything."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from skinbench.evaluate.metrics import (at_threshold, calibration_slope_intercept, ece, fit_temperature,
                                        lock_threshold, sigmoid, summary)
from skinbench.models.backbones import build_backbone, extract_features
from skinbench.models.handcrafted import handcrafted_features
from skinbench.train.probe import ProbeConfig, run_outer, subsample_groups
from skinbench.utils.config import load_yaml

FAST = ProbeConfig(epochs=8, patience=3, batch_size=64, lr=1e-2, seed=0)


def _data(n=600, d=20, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=1.0, size=n) > 0.8).astype(int)
    inner = rng.integers(0, 3, n)
    inner[: n // 5] = -1  # outer test
    return X, y, inner


def test_perfectly_calibrated_has_low_ece_and_unit_slope():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.99, 20000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    assert ece(y, p) < 0.02
    slope, intercept = calibration_slope_intercept(y, p)
    assert abs(slope - 1) < 0.08 and abs(intercept) < 0.08


def test_temperature_recovers_scale():
    rng = np.random.default_rng(1)
    z = rng.normal(scale=3, size=20000)
    y = (rng.uniform(size=z.size) < sigmoid(z)).astype(int)
    assert abs(fit_temperature(2.0 * z, y) - 2.0) < 0.15  # overconfident logits -> T ~ 2


def test_locked_threshold_meets_specificity_on_fit_data():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * 0.3 + rng.uniform(size=y.size) * 0.7, 0, 1)
    t = lock_threshold(y, p, 0.80)
    m = at_threshold(y, p, t)
    assert m["specificity"] >= 0.80 and m["sensitivity"] > 0.5


def test_summary_keys():
    s = summary(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.4, 0.6]), threshold=0.5)
    assert {"auroc", "auprc", "brier", "ece", "cal_slope", "cal_intercept", "sensitivity"} <= set(s)
    assert s["auroc"] == 1.0


def test_run_outer_learns_signal():
    X, y, inner = _data()
    r = run_outer(X, y, inner, FAST, [1e-4, 1e-2])
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y[inner == -1], r["test_logit"]) > 0.75
    assert set(r["curves"]["phase"]) == {"inner0", "inner1", "inner2", "final"}
    assert set(r["curves"].query("phase == 'final'")["partition"]) == {"train", "test"}


def test_test_labels_never_choose_anything():
    """Shuffling outer-test labels (and corrupting test features) must not change any selection."""
    X, y, inner = _data()
    a = run_outer(X, y, inner, FAST, [1e-4, 1e-2])
    y2, X2 = y.copy(), X.copy()
    t = inner == -1
    y2[t] = np.random.default_rng(9).permutation(y2[t])
    X2[t] = np.random.default_rng(9).normal(size=X2[t].shape)
    b = run_outer(X2, y2, inner, FAST, [1e-4, 1e-2])
    for k in ("weight_decay", "epochs", "temperature", "threshold"):
        assert a[k] == b[k], k
    np.testing.assert_array_equal(a["oof_logit"], b["oof_logit"])
    pd.testing.assert_frame_equal(a["selection"], b["selection"])


def test_excluded_rows_are_not_trained_on():
    X, y, inner = _data()
    inner2 = inner.copy()
    ex = np.flatnonzero(inner >= 0)[:50]
    inner2[ex] = -2
    r = run_outer(X, y, inner2, FAST, [1e-3])
    assert not set(ex) & set(r["oof_index"]) and not set(ex) & set(r["test_index"])


def test_subsample_groups_keeps_whole_groups():
    g = np.repeat(np.arange(100), 3)
    y = np.repeat(np.arange(100) % 2, 3)
    m = subsample_groups(g, y, 0.25, seed=0)
    kept = pd.Series(m).groupby(g).agg(["min", "max"])
    assert (kept["min"] == kept["max"]).all() and 20 <= m.sum() / 3 <= 30


def test_subsample_groups_nested_and_cohort_stratified():
    g = np.arange(400)
    y = (g % 4 == 0).astype(int)
    s = np.where(g < 300, "big", "small")
    masks = [subsample_groups(g, y, f, seed=3, strata=s) for f in (0.1, 0.25, 0.5, 0.75)]
    for a, b in zip(masks, masks[1:]):
        assert not (a & ~b).any()  # nested
    m = masks[1]
    for st in ("big", "small"):
        for lab in (0, 1):
            cell = (s == st) & (y == lab)
            assert abs(m[cell].mean() - 0.25) < 0.02  # cohort x label mix preserved


def test_feature_extraction_shapes(tmp_path):
    paths = []
    for i in range(3):
        p = tmp_path / f"{i}.png"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (300, 260, 3), dtype=np.uint8)).save(p)
        paths.append(str(p))
    import torch
    X = extract_features(build_backbone("resnet18", pretrained=False), paths, torch.device("cpu"),
                         batch_size=2, num_workers=0)
    assert X.shape == (3, 512) and np.isfinite(X).all()
    h = handcrafted_features(paths[0])
    assert h.shape == (166,) and np.isfinite(h).all()


def test_model_registry_uses_one_pretraining_dataset():
    import timm
    m = load_yaml("configs/models.yaml")
    tags = [v["timm"] for v in m["backbones"].values()]
    # one pretraining corpus for all: ImageNet-21k (= "22k" in Swin naming) fine-tuned on ImageNet-1k
    assert all(t.endswith(("in21k_ft_in1k", "in22k_ft_in1k")) for t in tags)
    available = set(timm.list_pretrained())
    assert all(t in available for t in tags)
    assert set(load_yaml("configs/default.yaml")["models"]) == set(m["backbones"]) | set(m["baselines"])
