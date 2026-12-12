"""E1 leakage audit: embedding-based near-duplicate candidates (D-003).

Cosine similarity of frozen deep features proposes candidate pairs far more specifically than pHash on
dermoscopy. Candidates are then scored/verified (keypoints, visual review) before groups are merged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def l2_normalise(X: np.ndarray) -> np.ndarray:
    return (X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)).astype(np.float32)


def topk_neighbours(X: np.ndarray, k: int = 10, block: int = 2048,
                    device: torch.device | None = None) -> tuple[np.ndarray, np.ndarray]:
    """For every row, its k most similar other rows by cosine. Returns (indices, similarities), (n, k).
    Blocked matrix products keep memory at block x n floats."""
    device = device or torch.device("cpu")
    Z = torch.from_numpy(l2_normalise(X)).to(device)
    n = len(Z)
    idx, sim = np.empty((n, k), dtype=np.int64), np.empty((n, k), dtype=np.float32)
    for s in range(0, n, block):
        S = Z[s:s + block] @ Z.T
        S[torch.arange(S.shape[0]), torch.arange(s, s + S.shape[0])] = -2.0  # exclude self
        v, i = S.topk(k, dim=1)
        idx[s:s + block], sim[s:s + block] = i.cpu().numpy(), v.cpu().numpy()
    return idx, sim


def candidate_pairs(ids: pd.Series, X: np.ndarray, min_cosine: float, k: int = 10,
                    device: torch.device | None = None) -> pd.DataFrame:
    """Unique unordered pairs (a, b) whose cosine >= min_cosine among each image's top-k neighbours."""
    idx, sim = topk_neighbours(X, k, device=device)
    ii, jj = np.nonzero(sim >= min_cosine)
    a, b, c = ii, idx[ii, jj], sim[ii, jj]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    df = pd.DataFrame({"i": lo, "j": hi, "cosine": c}).drop_duplicates(["i", "j"])
    names = ids.to_numpy()
    df.insert(0, "image_a", names[df["i"]])
    df.insert(1, "image_b", names[df["j"]])
    return df.drop(columns=["i", "j"]).sort_values("cosine", ascending=False).reset_index(drop=True)
