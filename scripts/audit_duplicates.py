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
from skinbench.audit.embeddings import candidate_pairs
from skinbench.models.backbones import load_features
from skinbench.utils.repro import get_device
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
    old = pd.read_csv(cache, dtype={"phash": str}) if cache.exists() else pd.DataFrame(columns=["image_id", "md5", "phash"])
    todo = manifest[~manifest["image_id"].isin(old["image_id"])]
    if len(todo):   # hash only images not in the cache (e.g. AK images added for D-002 sensitivity runs)
        logging.info("hashing %d images ...", len(todo))
        new = hash_images(todo["path"].tolist(), ph["hash_size"], ph["workers"])
        new.insert(0, "image_id", todo["image_id"].to_numpy())
        new["phash"] = new["phash"].map(lambda v: f"{int(v):016x}")
        old = pd.concat([old, new], ignore_index=True)
        old.to_csv(cache, index=False)
    else:
        logging.info("reusing %s", cache)
    h = old.set_index("image_id").loc[manifest["image_id"]].reset_index()
    h["phash"] = h["phash"].map(lambda s: int(s, 16)).astype("uint64")

    pairs = duplicate_pairs(manifest, h, ph["near_max_distance"])
    pairs.to_csv(out / "duplicate_pairs.csv", index=False)

    scopes = ("within", "cross") if acfg["merge_within_cohort_duplicates"] else ("cross",)
    merge = pairs[pairs["exact_file"]]
    emb_summary = {}
    if acfg.get("merge_on") == "embedding":
        e = acfg["embedding"]
        feats = resolve(cfg["paths"]["processed"]) / "features"
        X = load_features(feats, e["model"], manifest["image_id"])
        cand = candidate_pairs(manifest["image_id"], X, e["review_min_cosine"], e["k"], get_device())
        info = manifest.set_index("image_id")[["cohort", "group_id"]]
        for side in "ab":
            cand[f"cohort_{side}"] = info["cohort"].reindex(cand[f"image_{side}"]).to_numpy()
            cand[f"group_{side}"] = info["group_id"].reindex(cand[f"image_{side}"]).to_numpy()
        cand["scope"] = (cand["cohort_a"] != cand["cohort_b"]).map({True: "cross", False: "within"})
        cand["same_group"] = cand["group_a"] == cand["group_b"]
        cand["merged"] = (cand["cosine"] >= e["merge_min_cosine"]) & ~cand["same_group"] & (
            (cand["scope"] == "cross") | cand["cohort_a"].isin(e["merge_within_cohorts"]))
        cand.to_csv(out / "embedding_candidates.csv", index=False)
        use = cand[cand["merged"]][["group_a", "group_b", "scope"]]
        merge = pd.concat([merge[["group_a", "group_b", "scope"]], use], ignore_index=True)
        emb_summary = {
            "embedding_model": e["model"], "merge_min_cosine": e["merge_min_cosine"],
            "candidates_at_review_threshold": len(cand), "pairs_merged": int(cand["merged"].sum()),
            "cross_cohort_merged": cand[cand["merged"] & (cand["scope"] == "cross")]
                .groupby(["cohort_a", "cohort_b"]).size().rename("n").reset_index().to_dict("records"),
        }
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
        **emb_summary,
        "largest_split_group_images": int(sg.value_counts().max()),
        "groups_before": int(manifest["group_id"].nunique()),
        "split_groups_after": int(sg.nunique()),
    }
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    logging.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
