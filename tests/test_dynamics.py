"""E2 learning-dynamics card: values come from inner folds only; stratified test behaves."""
from __future__ import annotations

import numpy as np
import pandas as pd

from skinbench.evaluate.dynamics import card, nonmonotonicity, stratified_spearman


def _curves(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, sel = [], []
    for wd in (0.0, 0.1):
        for j in range(3):
            for e in range(1, 21):
                rows += [{"epoch": e, "partition": "train", "loss": 1 / e, "auroc": 0.8 + 0.01 * e,
                          "phase": f"inner{j}", "weight_decay": wd},
                         {"epoch": e, "partition": "val", "loss": 1 / e + 0.02 * rng.random(), "auroc": 0.75 + 0.005 * e,
                          "phase": f"inner{j}", "weight_decay": wd}]
            sel.append({"weight_decay": wd, "inner_fold": j, "best_epoch": 15 + j, "val_loss": 0.1})
    for e in range(1, 17):
        rows += [{"epoch": e, "partition": "train", "loss": 1 / e, "auroc": 0.9, "phase": "final", "weight_decay": 0.1},
                 {"epoch": e, "partition": "test", "loss": 1 / e, "auroc": 0.6, "phase": "final", "weight_decay": 0.1}]
    return pd.DataFrame(rows), pd.DataFrame(sel)


def _oof(rng: np.random.Generator) -> pd.DataFrame:
    n = 400
    y = rng.integers(0, 2, n)
    return pd.DataFrame({"y": y, "logit": y + rng.normal(0, 1, n), "cohort": np.repeat(["a", "b"], n // 2)})


def test_card_ignores_test_partition():
    rng = np.random.default_rng(0)
    curves, sel = _curves(rng)
    oof = _oof(rng)
    base = card(curves, sel, oof, 0.1)
    corrupted = curves.copy()
    t = corrupted["partition"] == "test"
    corrupted.loc[t, "auroc"] = rng.random(t.sum())
    corrupted.loc[t, "loss"] = rng.random(t.sum()) * 10
    assert card(corrupted, sel, oof, 0.1) == base


def test_card_values():
    rng = np.random.default_rng(1)
    curves, sel = _curves(rng)
    c = card(curves, sel, _oof(rng), 0.1)
    # best epochs 15, 16, 17: train 0.95..0.97, val 0.825..0.835 -> gap 0.125..0.135
    assert np.isclose(c["gap_auroc"], np.mean([0.8 + 0.01 * e - 0.75 - 0.005 * e for e in (15, 16, 17)]))
    assert c["best_epoch"] == 16
    assert 0 <= c["nonmono"] <= 1 and c["indomain_auroc"] > 0.5


def test_nonmonotonicity_counts_rises():
    curves = pd.DataFrame({"epoch": [1, 2, 3, 4, 5], "partition": "val", "loss": [5, 4, 4.5, 3, 2],
                           "phase": "inner0", "weight_decay": 0.0, "auroc": 0.7})
    sel = pd.DataFrame({"weight_decay": [0.0], "inner_fold": [0], "best_epoch": [5], "val_loss": [2]})
    assert nonmonotonicity(curves, sel, 0.0) == 0.25


def test_stratified_spearman_removes_cohort_effect():
    # y differs hugely by stratum but is unrelated to x within strata -> rho ~ 0, large p
    rng = np.random.default_rng(0)
    strata = np.repeat(np.arange(6), 5)
    x = strata + rng.normal(0, 0.1, 30)
    y = 10 * strata + rng.normal(0, 1, 30)
    rho, p = stratified_spearman(x, y, strata, n_perm=2000)
    assert abs(rho) < 0.4 and p > 0.05
    # a real within-stratum relation is detected
    y2 = 10 * strata + 3 * (x - strata) + rng.normal(0, 0.01, 30)
    rho2, p2 = stratified_spearman(x, y2, strata, n_perm=2000)
    assert rho2 > 0.9 and p2 < 0.01
