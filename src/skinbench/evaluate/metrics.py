"""Discrimination, calibration and locked-threshold metrics (E3, E4, E7)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

EPS = 1e-7


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUROC (ties averaged); NaN when only one class is present. For bootstrap loops."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error, equal-width bins on the predicted probability of class 1."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    err = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(err)


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Logistic recalibration y ~ a + b*logit(p). Ideal: slope 1, intercept 0.
    Intercept is calibration-in-the-large with slope fixed at 1 (offset model)."""
    z = logit(p).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    slope = float(LogisticRegression(C=1e6, max_iter=1000).fit(z, y).coef_[0, 0])
    # intercept with offset: maximise likelihood of y ~ sigmoid(a + z)
    zf = z.ravel()
    nll = lambda a: -np.mean(y * np.log(sigmoid(a + zf) + EPS) + (1 - y) * np.log(1 - sigmoid(a + zf) + EPS))
    intercept = float(minimize_scalar(nll, bounds=(-20, 20), method="bounded").x)
    return slope, intercept


def lock_threshold(y: np.ndarray, p: np.ndarray, min_specificity: float = 0.80) -> float:
    """Threshold with maximum sensitivity subject to specificity >= min_specificity.
    Fitted on validation (inner out-of-fold) predictions only, then applied unchanged."""
    fpr, tpr, thr = roc_curve(y, p)
    ok = (1 - fpr) >= min_specificity
    ok &= np.isfinite(thr)
    if not ok.any():
        return 1.0
    best = np.flatnonzero(ok)[np.argmax(tpr[ok])]  # ties -> earliest (highest threshold, higher spec)
    return float(thr[best])


def at_threshold(y: np.ndarray, p: np.ndarray, t: float) -> dict[str, float]:
    pred = p >= t
    tp, fn = np.sum(pred & (y == 1)), np.sum(~pred & (y == 1))
    tn, fp = np.sum(~pred & (y == 0)), np.sum(pred & (y == 0))
    return {
        "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
        "ppv": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1),
        "tp": int(tp), "fn": int(fn), "tn": int(tn), "fp": int(fp),
    }


def summary(y: np.ndarray, p: np.ndarray, threshold: float | None = None, n_bins: int = 15) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    two = len(np.unique(y)) == 2
    slope, intercept = calibration_slope_intercept(y, p)
    out = {
        "n": len(y), "prevalence": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)) if two else float("nan"),
        "auprc": float(average_precision_score(y, p)) if two else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "ece": ece(y, p, n_bins),
        "cal_slope": slope, "cal_intercept": intercept,
    }
    if threshold is not None:
        out["threshold"] = threshold
        out.update(at_threshold(y, p, threshold))
    return out


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    """Temperature T > 0 minimising NLL of sigmoid(z / T). Fit on inner out-of-fold logits only."""
    nll = lambda logT: -np.mean(y * np.log(sigmoid(z / np.exp(logT)) + EPS)
                                + (1 - y) * np.log(1 - sigmoid(z / np.exp(logT)) + EPS))
    return float(np.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))
