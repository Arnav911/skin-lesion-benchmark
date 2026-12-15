"""Linear probe on frozen features under nested grouped CV.

For one outer unit:
  1. inner CV over the outer-training rows, for each weight decay: train with early stopping on the
     inner validation fold -> inner-val loss, best epoch, out-of-fold (OOF) logits
  2. choose weight decay by mean inner-val loss; epochs = median best epoch at that weight decay
  3. refit on all outer-training rows for that many epochs
  4. temperature and locked threshold fitted on the inner OOF logits
  5. outer test is predicted once; its per-epoch curve is logged for the learning-dynamics card only
Nothing in steps 1-4 reads outer-test labels (tested in tests/test_phase2.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from skinbench.evaluate.metrics import fit_temperature, lock_threshold, sigmoid


@dataclass(frozen=True)
class ProbeConfig:
    epochs: int = 30
    patience: int = 5
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    standardize: bool = True
    seed: int = 0


def _auroc(y: np.ndarray, z: np.ndarray) -> float:
    return float(roc_auc_score(y, z)) if len(np.unique(y)) == 2 else float("nan")


def _bce(y: np.ndarray, z: np.ndarray) -> float:
    return float(torch.nn.functional.binary_cross_entropy_with_logits(
        torch.from_numpy(z), torch.from_numpy(y.astype(np.float32))).item())


class LinearHead:
    """Standardiser fitted on training rows + one linear layer."""

    def __init__(self, dim: int, cfg: ProbeConfig) -> None:
        torch.manual_seed(cfg.seed)
        self.cfg = cfg
        self.lin = torch.nn.Linear(dim, 1)
        self.mu = np.zeros(dim, dtype=np.float32)
        self.sd = np.ones(dim, dtype=np.float32)

    def _x(self, X: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(((X - self.mu) / self.sd).astype(np.float32))

    @torch.no_grad()
    def logits(self, X: np.ndarray) -> np.ndarray:
        return self.lin(self._x(X)).squeeze(1).numpy().astype(np.float64)

    def fit(self, X: np.ndarray, y: np.ndarray, val: tuple[np.ndarray, np.ndarray] | None = None,
            monitor: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
            fixed_epochs: int | None = None) -> tuple[pd.DataFrame, int]:
        """Train; early-stop on `val` if given, else run `fixed_epochs`. `monitor` sets are logged only."""
        cfg = self.cfg
        if cfg.standardize:
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt, yt = self._x(X), torch.from_numpy(y.astype(np.float32))
        opt = torch.optim.AdamW(self.lin.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        gen = torch.Generator().manual_seed(cfg.seed)
        n_epochs = fixed_epochs if fixed_epochs is not None else cfg.epochs
        rows, best, best_epoch, best_state, bad = [], np.inf, 0, None, 0
        for epoch in range(1, n_epochs + 1):
            for idx in torch.randperm(len(Xt), generator=gen).split(cfg.batch_size):
                opt.zero_grad()
                torch.nn.functional.binary_cross_entropy_with_logits(self.lin(Xt[idx]).squeeze(1), yt[idx]).backward()
                opt.step()
            sets = {"train": (X, y), **({"val": val} if val is not None else {}), **(monitor or {})}
            losses = {}
            for part, (Xp, yp) in sets.items():
                z = self.logits(Xp)
                losses[part] = _bce(yp, z)
                rows.append({"epoch": epoch, "partition": part, "loss": losses[part], "auroc": _auroc(yp, z)})
            if val is not None:
                vl = losses["val"]
                if vl < best - 1e-6:
                    best, best_epoch, bad = vl, epoch, 0
                    best_state = {k: v.clone() for k, v in self.lin.state_dict().items()}
                else:
                    bad += 1
                    if bad >= cfg.patience:
                        break
        if best_state is not None:
            self.lin.load_state_dict(best_state)
        else:
            best_epoch = epoch
        return pd.DataFrame(rows), best_epoch


def fit_final(X: np.ndarray, y: np.ndarray, inner: np.ndarray, base: ProbeConfig, weight_decay: float,
              n_epochs: int, monitor_test: bool = False) -> tuple[LinearHead, pd.DataFrame]:
    """Step 3 of run_outer: refit on every outer-training row (inner >= 0) for a fixed number of epochs.
    Deterministic given (X, y, inner, base.seed), so scripts/refit_heads.py can rebuild the exact head that
    produced a saved prediction file (E6 needs its weights). The test monitor is logged only."""
    train, test = inner >= 0, inner == -1
    head = LinearHead(X.shape[1], ProbeConfig(**{**base.__dict__, "weight_decay": weight_decay}))
    mon = {"test": (X[test], y[test])} if monitor_test and test.any() else None
    hist, _ = head.fit(X[train], y[train], monitor=mon, fixed_epochs=n_epochs)
    return head, hist


def run_outer(X: np.ndarray, y: np.ndarray, inner: np.ndarray, base: ProbeConfig,
              wd_grid: list[float], min_specificity: float = 0.80) -> dict:
    """Nested fit for one outer unit. inner: >=0 inner fold, -1 outer test, -2 excluded."""
    train, test = inner >= 0, inner == -1
    folds = sorted(np.unique(inner[train]))
    curves, sel = [], []
    oof_by_wd: dict[float, np.ndarray] = {}
    for wd in wd_grid:
        cfg = ProbeConfig(**{**base.__dict__, "weight_decay": wd})
        oof = np.full(len(y), np.nan)
        for j in folds:
            tr, va = train & (inner != j), inner == j
            head = LinearHead(X.shape[1], cfg)
            hist, best_epoch = head.fit(X[tr], y[tr], val=(X[va], y[va]))
            oof[va] = head.logits(X[va])
            vloss = hist.loc[(hist.partition == "val") & (hist.epoch == best_epoch), "loss"].item()
            sel.append({"weight_decay": wd, "inner_fold": j, "best_epoch": best_epoch, "val_loss": vloss})
            curves.append(hist.assign(phase=f"inner{j}", weight_decay=wd))
        oof_by_wd[wd] = oof
    sel = pd.DataFrame(sel)
    agg = sel.groupby("weight_decay").agg(val_loss=("val_loss", "mean"), epochs=("best_epoch", "median"))
    wd_star = float(agg["val_loss"].idxmin())
    n_epochs = max(1, int(round(agg.loc[wd_star, "epochs"])))

    oof = oof_by_wd[wd_star][train]
    T = fit_temperature(oof, y[train])
    thr = lock_threshold(y[train], sigmoid(oof / T), min_specificity)

    head, hist = fit_final(X, y, inner, base, wd_star, n_epochs, monitor_test=True)
    curves.append(hist.assign(phase="final", weight_decay=wd_star))
    z_test = head.logits(X[test]) if test.any() else np.array([])
    return {
        "weight_decay": wd_star, "epochs": n_epochs, "temperature": T, "threshold": thr,
        "selection": sel, "curves": pd.concat(curves, ignore_index=True),
        "test_index": np.flatnonzero(test), "test_logit": z_test,
        "oof_index": np.flatnonzero(train), "oof_logit": oof,
    }


def subsample_groups(groups: np.ndarray, y: np.ndarray, frac: float, seed: int,
                     strata: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask keeping ~frac of groups for scaling curves (D-022).

    Stratified by each group's majority label and, if given, its stratum (cohort), so the label and cohort
    mix of the training pool does not drift with frac. Nested: for a fixed seed the groups kept at a
    smaller frac are a subset of those kept at a larger one (one random order, take the first k).
    """
    if frac >= 1.0:
        return np.ones(len(groups), dtype=bool)
    df = pd.DataFrame({"g": groups, "y": y, "s": strata if strata is not None else 0})
    gtab = df.groupby("g").agg(y=("y", lambda s: int(s.mean() >= 0.5)), s=("s", "first"))
    order = np.random.default_rng(seed).permutation(len(gtab))
    gtab = gtab.iloc[order].assign(rank=gtab.iloc[order].groupby(["s", "y"]).cumcount())
    size = gtab.groupby(["s", "y"])["rank"].transform("size")
    k = np.maximum(1, np.round(frac * size)).astype(int)
    keep = gtab.index[gtab["rank"].to_numpy() < k.to_numpy()]
    return df["g"].isin(keep).to_numpy()
