"""E1 levels 1+3: hash every image, list exact/near duplicates, write merged split groups.

Outputs (data/audit/):
  image_hashes.csv      image_id, md5, phash (hex)
  duplicate_pairs.csv   contamination list (within / cross cohort)
  split_groups.csv      image_id, group_id, split_group  (input to make_splits.py)
  audit_summary.json

Usage: python scripts/audit_duplicates.py [--audit configs/audit.yaml]
"""
from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from skinbench.audit.duplicates import duplicate_pairs, hash_images, split_groups
from skinbench.utils.config import load_yaml, resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--audit", default="configs/audit.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg, acfg = load_yaml(args.config), load_yaml(args.audit)
    ph = acfg["phash"]

    manifest = pd.read_csv(resolve(cfg["paths"]["processed"]) / "manifest.csv")
    out = resolve(cfg["paths"].get("audit", "data/audit"))
    out.mkdir(parents=True, exist_ok=True)

    cache = out / "image_hashes.csv"
    if cache.exists() and set(manifest["image_id"]) <= set(pd.read_csv(cache)["image_id"]):
        h = pd.read_csv(cache).set_index("image_id").loc[manifest["image_id"]].reset_index()
        h["phash"] = h["phash"].map(lambda s: int(s, 16)).astype("uint64")
        logging.info("reusing %s", cache)
    else:
        logging.info("hashing %d images ...", len(manifest))
        h = hash_images(manifest["path"].tolist(), ph["hash_size"], ph["workers"])
        h.insert(0, "image_id", manifest["image_id"].to_numpy())
        h.assign(phash=h["phash"].map(lambda v: f"{int(v):016x}")).to_csv(cache, index=False)

    pairs = duplicate_pairs(manifest, h, ph["near_max_distance"])
    pairs.to_csv(out / "duplicate_pairs.csv", index=False)

    scopes = ("within", "cross") if acfg["merge_within_cohort_duplicates"] else ("cross",)
    merge = pairs[pairs["exact_file"]] if acfg.get("merge_on", "exact_file") == "exact_file" else pairs
    sg = split_groups(manifest, merge, scopes)
    pd.DataFrame({"image_id": manifest["image_id"], "group_id": manifest["group_id"], "split_group": sg}) \
        .to_csv(out / "split_groups.csv", index=False)

    summary = {
        "images": len(manifest),
        "near_max_distance": ph["near_max_distance"],
        "pairs": pairs.groupby(["scope", "exact_file"]).size().rename("n").reset_index().to_dict("records"),
        "within_pairs_crossing_groups": int(((pairs["scope"] == "within") & ~pairs["same_group"]).sum()),
        "cross_pairs_by_cohort": pairs[pairs["scope"] == "cross"].groupby(["cohort_a", "cohort_b"]).size()
            .rename("n").reset_index().to_dict("records"),
        "merge_on": acfg.get("merge_on", "exact_file"),
        "groups_before": int(manifest["group_id"].nunique()),
        "split_groups_after": int(sg.nunique()),
    }
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    logging.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
