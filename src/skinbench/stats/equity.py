"""E5 equity: per-Fitzpatrick-group metrics with cluster-bootstrap CIs (D-023).

Everything here is evaluation on frozen predictions: probabilities are the inner-fold temperature-scaled
`prob_cal`, and `pred_locked` uses the threshold locked on inner validation (CLAUDE.md). Nothing is refitted per
skin-type group, so a gap measures what a deployed model would actually do.
"""
from __future__ import annotations

import re

import numpy as np

from skinbench.evaluate.metrics import ece, fast_auroc

FST_ORDER = ["I-II", "III-IV", "V-VI"]
STRATUM_METRICS = ["auroc", "sensitivity", "specificity", "ece"]
IN_SCOPE = re.compile(r"melanoma|lentigo.maligna|basal.cell|squamous.cell|^(mel|bcc|scc)$", re.I)
MIN_PER_CLASS = 10  # AUROC / sensitivity / specificity are reported only with >= 10 cases of each class


def in_scope_malignant(diagnosis: str) -> bool:
    """Malignant diagnoses the training cohorts contain (melanoma incl. lentigo maligna, BCC, SCC incl. in situ
    and keratoacanthoma). Out of scope: lymphomas (mycosis fungoides), Kaposi sarcoma, metastases, adnexal and
    haematological malignancies, which no training cohort labels."""
    return bool(IN_SCOPE.search(str(diagnosis)))


def stratum_metrics(y: np.ndarray, prob: np.ndarray, pred: np.ndarray, n_bins: int = 15) -> dict[str, float]:
    """Discrimination, locked-threshold error rates and calibration in one skin-type group."""
    y = np.asarray(y).astype(int)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    ok = n1 >= MIN_PER_CLASS and n0 >= MIN_PER_CLASS
    nan = float("nan")
    return {
        "auroc": fast_auroc(y, prob) if ok else nan,
        "sensitivity": float(pred[y == 1].mean()) if ok else nan,
        "specificity": float(1 - pred[y == 0].mean()) if ok else nan,
        "ece": ece(y, np.asarray(prob, dtype=float), n_bins) if len(y) else nan,
    }


def cluster_members(groups: np.ndarray, strata: np.ndarray) -> dict[str, list[np.ndarray]]:
    """Row indices of each split group, per stratum. A group that spans strata is split at the stratum
    boundary, so each stratum keeps its own size in expectation."""
    out: dict[str, list[np.ndarray]] = {}
    for s in np.unique(strata):
        rows = np.flatnonzero(strata == s)
        _, inv = np.unique(groups[rows], return_inverse=True)
        out[str(s)] = [rows[inv == k] for k in range(inv.max() + 1)]
    return out


def resample(members: dict[str, list[np.ndarray]], rng: np.random.Generator) -> np.ndarray:
    """One stratified cluster-bootstrap draw: groups resampled with replacement within each stratum."""
    parts = []
    for clusters in members.values():
        pick = rng.integers(0, len(clusters), len(clusters))
        parts.extend(clusters[i] for i in pick)
    return np.concatenate(parts)


def boot_p(b: np.ndarray) -> float:
    """Two-sided bootstrap p-value for H0: statistic = 0 (percentile method, +1 so p is never 0)."""
    b = b[np.isfinite(b)]
    if not len(b):
        return float("nan")
    tail = min((b <= 0).sum(), (b >= 0).sum())
    return float(min(1.0, 2 * (tail + 1) / (len(b) + 1)))
