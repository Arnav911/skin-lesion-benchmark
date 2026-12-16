"""E7 operating-point helpers: locked-threshold rates from cluster counts, oracle threshold, net benefit (D-026)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve


def unit_counts(units: np.ndarray, y: np.ndarray, pred: np.ndarray, n_units: int) -> np.ndarray:
    """(n_units, 4) counts of tp, fn, tn, fp per bootstrap unit."""
    y, pred = y.astype(bool), pred.astype(bool)
    cells = [pred & y, ~pred & y, ~pred & ~y, pred & ~y]
    return np.stack([np.bincount(units, weights=c, minlength=n_units) for c in cells], axis=1)


def rates(c: np.ndarray) -> dict[str, np.ndarray]:
    """Sensitivity, specificity, PPV, NPV from counts (..., 4) = tp, fn, tn, fp. NaN when undefined."""
    tp, fn, tn, fp = (c[..., k] for k in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
                "ppv": tp / (tp + fp), "npv": tn / (tn + fn)}


def oracle_sensitivity(y: np.ndarray, p: np.ndarray, min_specificity: float) -> tuple[float, float]:
    """Best sensitivity at specificity >= target, and its threshold, chosen on the evaluation set itself.
    A reference ceiling only: it uses test labels, so it never selects anything."""
    fpr, tpr, thr = roc_curve(y, p)
    ok = ((1 - fpr) >= min_specificity) & np.isfinite(thr)
    if not ok.any():
        return float("nan"), float("nan")
    k = np.flatnonzero(ok)[np.argmax(tpr[ok])]
    return float(tpr[k]), float(thr[k])


def net_benefit(tp: np.ndarray, fp: np.ndarray, n: np.ndarray, pt: float) -> np.ndarray:
    """Decision-curve net benefit at threshold probability pt: TP/n - FP/n * pt / (1 - pt)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return tp / n - fp / n * pt / (1 - pt)


def treat_all(prevalence: np.ndarray | float, pt: float) -> np.ndarray:
    """Net benefit of calling every lesion malignant."""
    prevalence = np.asarray(prevalence, float)
    return prevalence - (1 - prevalence) * pt / (1 - pt)
