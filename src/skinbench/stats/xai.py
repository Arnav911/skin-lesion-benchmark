"""E6 / H4 statistics: baseline-controlled faithfulness and its relative loss vs accuracy's (D-025)."""
from __future__ import annotations

import numpy as np
import pandas as pd

REFERENCES = ("random", "centre_disc")


def per_image_faithfulness(scores: pd.DataFrame) -> pd.DataFrame:
    """One row per (setting, image_id) with, for every method and reference m:
    `F_<m>` = insertion AUC - deletion AUC, and `ex_<m>` = F_<m> - F_random (same image, same model; chance = 0).
    Also carries y, logit_saved and `range` = p_full - p_ref (how far the reference moves the prediction)."""
    s = scores.assign(F=scores["insertion_auc"] - scores["deletion_auc"])
    key = ["setting", "image_id"]
    wide = s.pivot_table(index=key, columns="method", values="F", aggfunc="first")
    wide.columns = [f"F_{c}" for c in wide.columns]
    for c in [c for c in wide.columns]:
        wide["ex_" + c[2:]] = wide[c] - wide["F_random"]
    meta = s.drop_duplicates(key).set_index(key)[["unit", "y", "fst_group", "logit_saved", "p_full", "p_ref"]]
    out = meta.join(wide)
    out["range"] = out["p_full"] - out["p_ref"]
    return out.reset_index()


def relative_loss(ref: np.ndarray | float, new: np.ndarray | float, chance: float = 0.0):
    """Share of above-chance skill lost going from `ref` to `new`: 1 - (new - chance) / (ref - chance).
    NaN when the reference is not above chance (no skill to lose)."""
    ref, new = np.asarray(ref, float), np.asarray(new, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 1 - (new - chance) / (ref - chance)
    return np.where(ref - chance > 0, out, np.nan)


def draw_counts(idx: np.ndarray, n: int) -> np.ndarray:
    """Multiplicity of each row in one bootstrap draw (row indices with repeats)."""
    return np.bincount(idx, minlength=n)


def weighted_mean(W: np.ndarray, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean of x over the rows in `mask`, for each weight row of W (B x n). NaNs in x are skipped."""
    m = mask & np.isfinite(x)
    w = W[:, m].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ x[m]) / w.sum(1)
