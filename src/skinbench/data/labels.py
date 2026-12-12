"""Harmonise cohort diagnoses to malignant-vs-benign and melanoma-vs-rest (configs/labels.yaml)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class UnmappedDiagnosisError(ValueError):
    pass


def _norm(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def _coalesce(df: pd.DataFrame, cols: list[str], cohort: str) -> pd.Series:
    """First non-blank value across columns (e.g. ISIC Archive diagnosis_3, then diagnosis_2)."""
    present = [c for c in cols if c in df.columns]
    if not present:
        raise KeyError(f"{cohort}: none of {cols} in metadata columns {list(df.columns)}")
    out = pd.Series([""] * len(df), index=df.index)
    for c in reversed(present):
        v = df[c].fillna("").astype(str).str.strip()
        out = v.where(v != "", out)
    return out


def _premalignant_value(policy: str) -> float:
    return {"malignant": 1.0, "benign": 0.0, "exclude": np.nan}[policy]


def _first_present(df: pd.DataFrame, cols: str | list[str], cohort: str) -> str:
    cols = [cols] if isinstance(cols, str) else cols
    for c in cols:
        if c in df.columns:
            return c
    raise KeyError(f"{cohort}: none of {cols} in metadata columns {list(df.columns)}")


def harmonise(df: pd.DataFrame, cohort: str, cfg: dict[str, Any]) -> pd.DataFrame:
    """Return df with diagnosis, malignant (1/0/NaN=excluded) and melanoma columns added."""
    spec = cfg["cohorts"][cohort]
    policy = cfg.get("premalignant_policy", "malignant")
    out = df.copy()

    if "binary_column" in spec:
        col = _first_present(out, spec["binary_column"], cohort)
        true_vals = {str(v).strip().lower() for v in spec["true_values"]}
        out["malignant"] = _norm(out[col]).isin(true_vals).astype(float)
        diag_col = spec.get("melanoma_column")
        out["diagnosis"] = _norm(out[diag_col]) if diag_col and diag_col in out else _norm(out[col])
        # premalignant diagnoses get the same policy as in diagnosis-list cohorts
        pre = {str(v).lower() for v in spec.get("premalignant", [])}
        if pre:
            out.loc[out["diagnosis"].isin(pre), "malignant"] = _premalignant_value(policy)
    else:
        if spec.get("coalesce"):
            diag = _norm(_coalesce(out, spec["column"], cohort))
        else:
            diag = _norm(out[_first_present(out, spec["column"], cohort)])
        lists = {k: {str(v).lower() for v in spec.get(k, [])}
                 for k in ("malignant", "benign", "premalignant", "exclude")}
        known = set().union(*lists.values())
        unmapped = sorted(set(diag) - known)
        if unmapped:
            raise UnmappedDiagnosisError(
                f"{cohort}: diagnoses not in configs/labels.yaml: {unmapped}. Map them explicitly.")
        pre_val = _premalignant_value(policy)
        lab = np.full(len(diag), np.nan)
        lab[diag.isin(lists["malignant"]).to_numpy()] = 1.0
        lab[diag.isin(lists["benign"]).to_numpy()] = 0.0
        lab[diag.isin(lists["premalignant"]).to_numpy()] = pre_val
        out["malignant"] = lab
        out["diagnosis"] = diag

    # cohorts whose label column hides premalignant lesions (e.g. Fitzpatrick17k three_partition_label)
    if "premalignant_names" in spec:
        names = {str(v).lower() for v in spec["premalignant_names"]}
        hit = _norm(out[_first_present(out, spec["premalignant_column"], cohort)]).isin(names)
        out.loc[hit, "malignant"] = _premalignant_value(policy)

    if "melanoma_contains" in spec:
        src = _norm(out[spec.get("melanoma_column", "diagnosis")])
        out["melanoma"] = src.str.contains(spec["melanoma_contains"], regex=False).astype(int)
    else:
        mel = {str(v).lower() for v in spec.get("melanoma", [])}
        src = _norm(out[spec["melanoma_column"]]) if "melanoma_column" in spec else out["diagnosis"]
        out["melanoma"] = src.isin(mel).astype(int)

    # a melanoma must never be labelled benign
    bad = (out["melanoma"] == 1) & (out["malignant"] == 0)
    if bad.any():
        raise ValueError(f"{cohort}: {int(bad.sum())} melanoma rows labelled benign; check mapping")
    return out
