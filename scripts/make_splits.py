"""Write released grouped splits to data/splits/ for every seed in the config.

  grouped_cv_seed<s>.csv  nested grouped CV on pooled cohorts (outer 5 / inner 3)
  loso_seed<s>.csv        leave-one-source-out (outer = cohort / inner 3)

Uses data/audit/split_groups.csv if present (duplicate-merged groups); otherwise patient/lesion groups
with a warning, since the leakage audit has not been applied.

Usage: python scripts/make_splits.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import logging
import re

import pandas as pd

from skinbench.data.splits import loso, nested_grouped_cv
from skinbench.utils.config import load_yaml, resolve


def _k(spec: str) -> int:
    m = re.search(r"(\d+)fold", spec)
    if not m:
        raise ValueError(f"cannot parse fold count from {spec!r}")
    return int(m.group(1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_yaml(args.config)

    manifest = pd.read_csv(resolve(cfg["paths"]["processed"]) / "manifest.csv")
    sg_path = resolve(cfg["paths"].get("audit", "data/audit")) / "split_groups.csv"
    if sg_path.exists():
        manifest = manifest.merge(pd.read_csv(sg_path)[["image_id", "split_group"]], on="image_id", how="left")
        if manifest["split_group"].isna().any():
            raise SystemExit("split_groups.csv is stale; rerun scripts/audit_duplicates.py")
    else:
        logging.warning("no duplicate audit found: splitting on patient/lesion groups only")

    n_outer, n_inner = _k(cfg["cv"]["outer"]), _k(cfg["cv"]["inner"])
    out = resolve(cfg["paths"]["splits"])
    out.mkdir(parents=True, exist_ok=True)
    test_only = tuple(cfg.get("test_only_cohorts", []))
    for seed in cfg["seeds"]:
        nested_grouped_cv(manifest, n_outer, n_inner, seed, test_only).to_csv(
            out / f"grouped_cv_seed{seed}.csv", index=False)
        if manifest["cohort"].nunique() >= 2:
            loso(manifest, n_inner, seed, test_only).to_csv(out / f"loso_seed{seed}.csv", index=False)
        logging.info("seed %d: splits written to %s", seed, out)


if __name__ == "__main__":
    main()
