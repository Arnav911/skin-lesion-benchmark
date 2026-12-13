"""E2 learning-dynamics card (H2). Every card value is computed from the inner folds only.

For one (model, design, seed, outer unit), at the selected weight decay:
  gap_auroc        train AUROC - inner-val AUROC at each inner fold's best epoch (mean over inner folds)
  gap_loss         inner-val loss - train loss at the best epoch (mean)
  fold_sd          SD of inner-val AUROC across inner folds at the best epoch
  nonmono          share of epochs up to the best epoch in which inner-val loss rose (curve bumpiness)
  best_epoch       median best epoch (convergence speed)
  cohort_spread    SD of within-cohort inner out-of-fold AUROC across the training cohorts
  indomain_auroc   mean within-cohort inner OOF AUROC (D-019: never pooled across cohorts)

Outcome (H2): external_drop = indomain_auroc - outer-test AUROC.
The test partition logged by the final refit ("phase == final", "partition == test") is plotted on the card
for reference but never enters a card value; tests/test_dynamics.py checks this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CARD_COLUMNS = ["gap_auroc", "gap_loss", "fold_sd", "nonmono", "best_epoch", "cohort_spread", "indomain_auroc"]


def at_best_epoch(curves: pd.DataFrame, selection: pd.DataFrame, wd: float) -> pd.DataFrame:
    """Rows of the inner curves at each inner fold's best epoch for weight decay `wd`."""
    sel = selection[np.isclose(selection["weight_decay"], wd)]
    rows = []
    for _, s in sel.iterrows():
        c = curves[(curves["phase"] == f"inner{int(s['inner_fold'])}") & np.isclose(curves["weight_decay"], wd)]
        at = c[c["epoch"] == int(s["best_epoch"])].set_index("partition")
        rows.append({"inner_fold": int(s["inner_fold"]), "best_epoch": int(s["best_epoch"]),
                     "train_auroc": at.loc["train", "auroc"], "val_auroc": at.loc["val", "auroc"],
                     "train_loss": at.loc["train", "loss"], "val_loss": at.loc["val", "loss"]})
    return pd.DataFrame(rows)


def nonmonotonicity(curves: pd.DataFrame, selection: pd.DataFrame, wd: float) -> float:
    """Share of epoch-to-epoch steps (up to each fold's best epoch) where inner-val loss increased."""
    sel = selection[np.isclose(selection["weight_decay"], wd)]
    ups, steps = 0, 0
    for _, s in sel.iterrows():
        c = curves[(curves["phase"] == f"inner{int(s['inner_fold'])}") & np.isclose(curves["weight_decay"], wd)
                   & (curves["partition"] == "val") & (curves["epoch"] <= int(s["best_epoch"]))]
        d = np.diff(c.sort_values("epoch")["loss"].to_numpy())
        ups, steps = ups + int((d > 0).sum()), steps + len(d)
    return ups / steps if steps else 0.0


def within_cohort_auroc(y: np.ndarray, score: np.ndarray, cohort: np.ndarray) -> dict[str, float]:
    return {c: float(roc_auc_score(y[cohort == c], score[cohort == c]))
            for c in np.unique(cohort) if len(np.unique(y[cohort == c])) == 2}


def card(curves: pd.DataFrame, selection: pd.DataFrame, oof: pd.DataFrame, wd: float) -> dict[str, float]:
    """Card for one outer unit. `oof` needs columns y, logit, cohort (inner out-of-fold, training rows only)."""
    b = at_best_epoch(curves, selection, wd)
    w = within_cohort_auroc(oof["y"].to_numpy(), oof["logit"].to_numpy(), oof["cohort"].to_numpy())
    return {
        "gap_auroc": float((b["train_auroc"] - b["val_auroc"]).mean()),
        "gap_loss": float((b["val_loss"] - b["train_loss"]).mean()),
        "fold_sd": float(b["val_auroc"].std(ddof=1)) if len(b) > 1 else 0.0,
        "nonmono": nonmonotonicity(curves, selection, wd),
        "best_epoch": float(b["best_epoch"].median()),
        "cohort_spread": float(np.std(list(w.values()), ddof=1)) if len(w) > 1 else 0.0,
        "indomain_auroc": float(np.mean(list(w.values()))),
    }


def stratified_spearman(x: np.ndarray, y: np.ndarray, strata: np.ndarray, n_perm: int = 10000,
                        seed: int = 0) -> tuple[float, float]:
    """Spearman correlation of x and y after ranking within each stratum (held-out cohort), with a
    permutation p-value that shuffles x within strata. Removes between-cohort differences, which would
    otherwise dominate any correlation with the external drop."""
    def within_ranks(v: np.ndarray) -> np.ndarray:
        r = np.empty(len(v))
        for s in np.unique(strata):
            m = strata == s
            r[m] = (pd.Series(v[m]).rank().to_numpy() - (m.sum() + 1) / 2)
        return r

    rx, ry = within_ranks(x), within_ranks(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    count = 0
    for _ in range(n_perm):
        px = rx.copy()
        for i in idx:
            px[i] = rx[rng.permutation(i)]
        count += abs(np.corrcoef(px, ry)[0, 1]) >= abs(rho) - 1e-12
    return rho, (count + 1) / (n_perm + 1)
