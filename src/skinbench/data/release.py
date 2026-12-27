"""Public release of splits and audit lists with restricted cohorts withheld.

DDI is shared under a data-use agreement, so its image identifiers, hashes and pair rows are removed before the
split and audit files are published. scripts/make_release.py writes the public copy; scripts/rebuild_ddi_rows.py
puts the withheld rows back for anyone who holds the cohort, using the same pipeline functions.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def withheld_mask(df: pd.DataFrame, cohorts: list[str]) -> pd.Series:
    """True for every row that names an image or group of a withheld cohort in any text column.

    Identifiers in this project start with '<cohort>:' (image_id, group_id, split_group); cohort columns hold the bare
    name. Column names such as inner_ddi are not identifiers and are kept."""
    mask = pd.Series(False, index=df.index)
    for col in df.columns:
        s = df[col].astype(str)
        for c in cohorts:
            mask |= s.str.startswith(f"{c}:") | (s == c)
    return mask


def contiguous_block(mask: pd.Series) -> int | None:
    """Start position of the withheld rows if they form one contiguous block, None if there are none.
    Raises if they are scattered, because then they cannot be put back by position."""
    pos = [i for i, v in enumerate(mask.to_numpy()) if v]
    if not pos:
        return None
    if pos != list(range(pos[0], pos[0] + len(pos))):
        raise ValueError("withheld rows are not contiguous")
    return pos[0]


def insert_block(public: pd.DataFrame, block: pd.DataFrame, start: int) -> pd.DataFrame:
    """Inverse of removing a contiguous block: put `block` back so its first row sits at position `start`."""
    if not 0 <= start <= len(public):
        raise ValueError(f"insert position {start} outside 0..{len(public)}")
    return pd.concat([public.iloc[:start], block[public.columns], public.iloc[start:]], ignore_index=True)
