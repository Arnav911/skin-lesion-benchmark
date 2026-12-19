"""Compare two summary folders CSV by CSV (used by rebuild_results.sh --check).

  python scripts/check_rebuild.py <reference_dir> <new_dir> [--tol 1e-9]

Numeric cells must agree within --tol (absolute); other cells must be equal. Exit code 1 if anything differs or a
reference CSV is missing from the new folder.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def compare(a: pd.DataFrame, b: pd.DataFrame, tol: float) -> str | None:
    if list(a.columns) != list(b.columns):
        return f"columns differ: {list(a.columns)} vs {list(b.columns)}"
    if a.shape != b.shape:
        return f"shape {a.shape} vs {b.shape}"
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            both_nan = np.isnan(xv) & np.isnan(yv)
            d = np.where(both_nan, 0.0, np.abs(xv - yv))
            if np.nanmax(np.nan_to_num(d, nan=np.inf), initial=0.0) > tol:
                return f"column {c}: max |diff| {np.nanmax(np.nan_to_num(d, nan=np.inf)):.3g}"
        elif not x.fillna("<NA>").astype(str).equals(y.fillna("<NA>").astype(str)):
            return f"column {c}: values differ"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--tol", type=float, default=1e-9)
    args = ap.parse_args()
    ref, new = Path(args.ref), Path(args.new)
    bad = 0
    files = sorted(ref.rglob("*.csv"))
    for f in files:
        g = new / f.relative_to(ref)
        msg = "missing in new" if not g.exists() else compare(pd.read_csv(f), pd.read_csv(g), args.tol)
        if msg:
            bad += 1
            print(f"DIFF {f.relative_to(ref)}: {msg}")
    print(f"{len(files) - bad}/{len(files)} summary files reproduced (tol {args.tol:g})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
