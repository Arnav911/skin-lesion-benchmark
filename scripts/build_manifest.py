"""Build data/processed/manifest.csv from every cohort present in data/raw/.

Usage: python scripts/build_manifest.py [--config configs/default.yaml] [--labels configs/labels.yaml]
"""
from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from skinbench.data.cohorts import load_cohort
from skinbench.data.schema import validate_manifest
from skinbench.utils.config import load_yaml, resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--labels", default="configs/labels.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg, label_cfg = load_yaml(args.config), load_yaml(args.labels)
    raw, out_dir = resolve(cfg["paths"]["raw"]), resolve(cfg["paths"]["processed"])
    frames, report = [], {"premalignant_policy": label_cfg["premalignant_policy"], "cohorts": {}}
    for name in cfg["cohorts"]:
        if not (raw / name).is_dir():
            logging.warning("skip %s: data/raw/%s not found", name, name)
            report["cohorts"][name] = "not downloaded"
            continue
        rows, rep = load_cohort(name, raw, label_cfg)
        frames.append(rows)
        report["cohorts"][name] = rep
        logging.info("%s: %d images, %d malignant, %d groups", name, rep["rows_kept"], rep["malignant"], rep["groups"])

    if not frames:
        raise SystemExit("no cohorts found in data/raw/; see data/README.md")
    manifest = pd.concat(frames, ignore_index=True)
    validate_manifest(manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    (out_dir / "manifest_report.json").write_text(json.dumps(report, indent=2))
    logging.info("wrote %d rows to %s", len(manifest), out_dir / "manifest.csv")


if __name__ == "__main__":
    main()
