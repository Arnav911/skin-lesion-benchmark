"""Grouped, stratified, nested splits. Groups never cross train/val/test (CLAUDE.md).

Split unit is `split_group` when present (patient/lesion groups merged with duplicate clusters,
see skinbench.audit.duplicates.split_groups), else `group_id`.

Split table columns: image_id, cohort, group, malignant, outer, inner_<k> for every outer unit k.
inner_<k> values: 0..n_inner-1 = inner fold, -1 = row is in outer test unit k,
-2 = excluded from training for k (duplicate of a test image in another cohort).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

TEST, EXCLUDED = -1, -2


def _group_col(df: pd.DataFrame) -> str:
    return "split_group" if "split_group" in df.columns else "group_id"


def grouped_folds(df: pd.DataFrame, n_splits: int, seed: int,
                  strat_col: str | list[str] = "malignant", group_col: str = "group_id") -> np.ndarray:
    """Assign each row a fold in [0, n_splits) with whole groups kept together."""
    cols = [strat_col] if isinstance(strat_col, str) else strat_col
    y = df[cols].astype(str).agg("|".join, axis=1).to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1, dtype=int)
    for k, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(df)), y, df[group_col].to_numpy())):
        fold[test_idx] = k
    assert (fold >= 0).all()
    return fold


def _base(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["image_id", "cohort", "malignant"]].copy()
    out["group"] = df[_group_col(df)].to_numpy()
    return out.reset_index(drop=True)


def _add_inner(out: pd.DataFrame, outer_ids: list, n_inner: int, seed: int,
               test_only: tuple[str, ...] = ()) -> pd.DataFrame:
    strat = ["malignant", "cohort"]
    never_train = out["cohort"].isin(test_only).to_numpy()
    for k in outer_ids:
        test = (out["outer"] == k).to_numpy()
        test_groups = set(out.loc[test, "group"])
        excluded = ~test & (out["group"].isin(test_groups).to_numpy() | never_train)
        train = ~test & ~excluded
        if not train.any():  # e.g. only test-only cohorts remain: nothing to train on, unit skipped
            continue
        inner = np.full(len(out), TEST, dtype=int)
        inner[excluded] = EXCLUDED
        inner[train] = grouped_folds(out.loc[train], n_inner, seed, strat, "group")
        out[f"inner_{k}"] = inner
    return out


def nested_grouped_cv(df: pd.DataFrame, n_outer: int, n_inner: int, seed: int,
                      test_only: tuple[str, ...] = ()) -> pd.DataFrame:
    """Outer grouped k-fold on pooled data, stratified by label x cohort; inner grouped k-fold.
    Test-only cohorts (D-009) are left out of pooled CV entirely."""
    out = _base(df[~df["cohort"].isin(test_only)])
    out["outer"] = grouped_folds(out, n_outer, seed, ["malignant", "cohort"], "group")
    out = _add_inner(out, list(range(n_outer)), n_inner, seed)
    check_no_group_leakage(out)
    return out


def loso(df: pd.DataFrame, n_inner: int, seed: int, test_only: tuple[str, ...] = ()) -> pd.DataFrame:
    """Leave-one-source-out: outer unit = cohort; inner grouped folds over the other cohorts.
    Training images sharing a split group with the held-out cohort are excluded (-2), and
    test-only cohorts (D-009) are never trained on: they appear only as held-out units."""
    out = _base(df)
    out["outer"] = out["cohort"]
    out = _add_inner(out, sorted(out["cohort"].unique()), n_inner, seed, test_only)
    check_no_group_leakage(out)
    return out


def check_no_group_leakage(splits: pd.DataFrame) -> None:
    """For every outer unit: no group in both test and training, and one inner fold per group."""
    for c in [c for c in splits.columns if c.startswith("inner_")]:
        k = c[len("inner_"):]
        test = splits["outer"].astype(str) == k
        train = splits[c] >= 0
        overlap = set(splits.loc[test, "group"]) & set(splits.loc[train, "group"])
        if overlap:
            raise AssertionError(f"outer {k}: groups in train and test: {sorted(overlap)[:5]}")
        n = splits.loc[train].groupby("group")[c].nunique()
        if (n > 1).any():
            raise AssertionError(f"outer {k}: groups across inner folds: {n[n > 1].index[:5].tolist()}")
