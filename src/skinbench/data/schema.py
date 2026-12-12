"""Unified manifest: one row per image, same columns for every cohort."""
from __future__ import annotations

import pandas as pd

MANIFEST_COLUMNS = [
    "image_id",      # globally unique: "<cohort>:<native id>"
    "cohort",
    "modality",      # dermoscopic | clinical | smartphone
    "path",          # absolute image path (None if file not found)
    "diagnosis",     # native diagnosis string, lower-cased
    "malignant",     # 1 / 0 (excluded rows are dropped before the manifest)
    "melanoma",      # 1 / 0
    "patient_id",
    "lesion_id",
    "group_id",      # split unit: patient, else lesion, else image
    "group_source",  # patient | lesion | image
    "fitzpatrick",   # raw value as shipped
    "fst_group",     # I-II | III-IV | V-VI | unknown
    "source",        # acquisition sub-source within cohort, if known
]


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() in {"", "nan", "None"}


def assign_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Group by patient_id, else lesion_id, else the image itself (CLAUDE.md leakage rule)."""
    out = df.copy()
    gid, src = [], []
    for cohort, pid, lid, iid in zip(out["cohort"], out["patient_id"], out["lesion_id"], out["image_id"]):
        if not _blank(pid):
            gid.append(f"{cohort}:p:{pid}"); src.append("patient")
        elif not _blank(lid):
            gid.append(f"{cohort}:l:{lid}"); src.append("lesion")
        else:
            gid.append(f"{iid}:i"); src.append("image")
    out["group_id"], out["group_source"] = gid, src
    return out


def fst_group(value, cohort: str) -> str:
    """Map raw Fitzpatrick values to I-II / III-IV / V-VI."""
    if _blank(value):
        return "unknown"
    try:
        v = int(float(value))
    except ValueError:
        return "unknown"
    if cohort == "ddi":  # DDI ships 12 / 34 / 56
        return {12: "I-II", 34: "III-IV", 56: "V-VI"}.get(v, "unknown")
    return {1: "I-II", 2: "I-II", 3: "III-IV", 4: "III-IV", 5: "V-VI", 6: "V-VI"}.get(v, "unknown")


def validate_manifest(df: pd.DataFrame) -> None:
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest missing columns: {missing}")
    if df["image_id"].duplicated().any():
        dup = df.loc[df["image_id"].duplicated(), "image_id"].head().tolist()
        raise ValueError(f"duplicate image_id values, e.g. {dup}")
    if not df["malignant"].isin([0, 1]).all():
        raise ValueError("malignant must be 0/1 after exclusions")
    # a group must belong to exactly one cohort
    per_group = df.groupby("group_id")["cohort"].nunique()
    if (per_group > 1).any():
        raise ValueError(f"groups spanning cohorts: {per_group[per_group > 1].index[:5].tolist()}")
