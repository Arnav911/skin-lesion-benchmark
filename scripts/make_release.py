"""Write the public copy of the grouped splits and leakage-audit lists to release/, with restricted cohorts withheld.

  release/splits/   grouped_cv_seed*.csv, loso_seed*.csv
  release/audit/    image_hashes.csv, split_groups.csv, duplicate_pairs.csv, embedding_candidates.csv,
                    isic_within_review.csv, audit_summary.json (aggregate counts only)
  release/MANIFEST.json   per file: sha256 and rows of the public copy, rows withheld, where a contiguous withheld
                          block started, and the sha256 of the full local file (so a rebuild can be checked)

Every row that names an image or group of a withheld cohort (default: ddi, shared under a data-use agreement) is
dropped. No images are copied. scripts/rebuild_ddi_rows.py reverses this for anyone who holds the cohort.

Usage: python scripts/make_release.py [--out release] [--withhold ddi]
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
from datetime import date

import pandas as pd

from skinbench.data.release import contiguous_block, sha256, withheld_mask
from skinbench.utils.config import PROJECT_ROOT, load_yaml, resolve

SPLITS = ["grouped_cv_seed{s}.csv", "loso_seed{s}.csv"]
AUDIT = ["image_hashes.csv", "split_groups.csv", "duplicate_pairs.csv", "embedding_candidates.csv",
         "isic_within_review.csv"]
BY_POSITION = {"loso", "image_hashes", "split_groups"}   # rebuilt by putting a block back in place


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="release")
    ap.add_argument("--withhold", nargs="+", default=["ddi"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_yaml(args.config)
    src = {"splits": resolve(cfg["paths"]["splits"]), "audit": resolve(cfg["paths"].get("audit", "data/audit"))}
    out = resolve(args.out)

    files = [("splits", f.format(s=s)) for f in SPLITS for s in cfg["seeds"]] + [("audit", f) for f in AUDIT]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()
    manifest = {"created": date.today().isoformat(), "source_commit": commit, "withheld_cohorts": args.withhold,
                "files": {}}

    for sub, name in files:
        path = src[sub] / name
        if not path.exists():
            raise SystemExit(f"missing {path}; run the pipeline first (see README)")
        df = pd.read_csv(path, dtype=str, keep_default_na=False)   # text in, text out: no float reformatting
        mask = withheld_mask(df, args.withhold)
        stem = name.split("_seed")[0] if sub == "splits" else name[:-4]
        entry = {"rows": int((~mask).sum()), "rows_withheld": int(mask.sum()), "sha256_full": sha256(path)}
        if stem in BY_POSITION:
            entry["withheld_block_start"] = contiguous_block(mask)
        if name == "embedding_candidates.csv" and mask.any():
            entry["withheld_rows_merged"] = int((df.loc[mask, "merged"] == "True").sum())
        (out / sub).mkdir(parents=True, exist_ok=True)
        dest = out / sub / name
        df.loc[~mask].to_csv(dest, index=False)
        entry["sha256"] = sha256(dest)
        manifest["files"][f"{sub}/{name}"] = entry
        logging.info("%s/%s: kept %d, withheld %d", sub, name, entry["rows"], entry["rows_withheld"])

    shutil.copyfile(src["audit"] / "audit_summary.json", out / "audit" / "audit_summary.json")
    manifest["files"]["audit/audit_summary.json"] = {"sha256": sha256(out / "audit" / "audit_summary.json"),
                                                     "note": "aggregate counts only, copied unchanged"}

    # nothing that names a withheld image may leave the machine
    for f in sorted(out.rglob("*.csv")):
        text = f.read_text()
        for c in args.withhold:
            if f"{c}:" in text:
                raise SystemExit(f"{f} still contains '{c}:' identifiers")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logging.info("release written to %s (source commit %s)", out, commit[:7])


if __name__ == "__main__":
    main()
