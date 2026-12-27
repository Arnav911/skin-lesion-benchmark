"""Put the withheld DDI rows back into the released splits and audit lists, for anyone who holds the DDI cohort.

DDI is shared by Stanford under a data-use agreement, so release/ has no DDI identifiers, hashes or pairs
(scripts/make_release.py). With your own copy of DDI this script rebuilds the full files with the same pipeline
functions that made them, and checks each one against the sha256 of the original recorded in release/MANIFEST.json.

  1. Get DDI under its data-use agreement and unpack it to data/raw/ddi/ (see data/README.md).
  2. python scripts/build_manifest.py          # only the cohorts present in data/raw/ are needed; DDI is enough
  3. python scripts/rebuild_ddi_rows.py        # writes data/audit/ and data/splits/

What is rebuilt and how:
  image_hashes.csv      md5 and 64-bit pHash of each DDI image, put back at the recorded position
  split_groups.csv      duplicate-merged split groups for the full image list (skinbench.audit.duplicates)
  duplicate_pairs.csv   pHash/md5 pairs over the full image list (skinbench.audit.duplicates)
  loso_seed*.csv        leave-one-source-out splits for every seed (skinbench.data.splits.loso)
  grouped_cv_seed*.csv, isic_within_review.csv, audit_summary.json   copied unchanged (no DDI rows)
  embedding_candidates.csv  copied without its 5 DDI rows: they need ResNet-50 features of every image and none was
                        merged, so they change no split. Rerun scripts/audit_duplicates.py on a full copy to get them.

Usage: python scripts/rebuild_ddi_rows.py [--release release] [--out data] [--force]
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil

import pandas as pd

from skinbench.audit.duplicates import duplicate_pairs, hash_images, split_groups
from skinbench.data.release import insert_block, sha256
from skinbench.data.splits import loso
from skinbench.utils.config import load_yaml, resolve

COHORT = "ddi"


def _write(df: pd.DataFrame, path, expected: str | None, report: dict) -> None:
    df.to_csv(path, index=False)
    got = sha256(path)
    report[path.name] = "identical to original" if got == expected else "DIFFERS from original"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--audit", default="configs/audit.yaml")
    ap.add_argument("--release", default="release")
    ap.add_argument("--manifest", default=None, help="manifest with the DDI rows (default: data/processed/manifest.csv)")
    ap.add_argument("--out", default="data", help="writes <out>/audit and <out>/splits")
    ap.add_argument("--force", action="store_true", help="overwrite existing files in --out")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg, acfg = load_yaml(args.config), load_yaml(args.audit)
    rel, out = resolve(args.release), resolve(args.out)
    meta = json.loads((rel / "MANIFEST.json").read_text())
    files = meta["files"]
    if COHORT not in meta["withheld_cohorts"]:
        raise SystemExit(f"{rel} does not withhold {COHORT}")
    if files["audit/embedding_candidates.csv"].get("withheld_rows_merged", 0):
        raise SystemExit("withheld embedding pairs were merged: run the full audit (scripts/audit_duplicates.py)")

    targets = [out / "audit", out / "splits"]
    clash = [p for d in targets if d.exists() for p in d.glob("*.csv")]
    if clash and not args.force:
        raise SystemExit(f"{len(clash)} files already in {targets[0]} / {targets[1]}; pass --force to overwrite")
    for d in targets:
        d.mkdir(parents=True, exist_ok=True)

    # 1. the withheld cohort from the user's own download
    m_path = resolve(args.manifest) if args.manifest else resolve(cfg["paths"]["processed"]) / "manifest.csv"
    mine = pd.read_csv(m_path)
    ddi = mine[mine["cohort"] == COHORT].reset_index(drop=True)
    n_expected = files["audit/split_groups.csv"]["rows_withheld"]
    if len(ddi) != n_expected:
        raise SystemExit(f"{m_path} has {len(ddi)} {COHORT} images, the release withheld {n_expected}")
    logging.info("hashing %d %s images ...", len(ddi), COHORT)
    h = hash_images(ddi["path"].tolist(), acfg["phash"]["hash_size"], acfg["phash"]["workers"])
    h.insert(0, "image_id", ddi["image_id"].to_numpy())
    h["phash"] = h["phash"].map(lambda v: f"{int(v):016x}")

    # 2. full image list in the original order: public rows plus the withheld block at its recorded position
    report: dict[str, str] = {}
    pub = {k: pd.read_csv(rel / k, dtype=str, keep_default_na=False) for k in
           ["audit/image_hashes.csv", "audit/split_groups.csv", "audit/duplicate_pairs.csv",
            "audit/embedding_candidates.csv"]}
    start = files["audit/image_hashes.csv"]["withheld_block_start"]
    hashes = insert_block(pub["audit/image_hashes.csv"], h, start)
    _write(hashes, out / "audit" / "image_hashes.csv", files["audit/image_hashes.csv"]["sha256_full"], report)

    seed0 = pd.read_csv(rel / "splits" / f"loso_seed{cfg['seeds'][0]}.csv", dtype={"malignant": int})
    labels = pd.concat([seed0[["image_id", "malignant"]], ddi[["image_id", "malignant"]]]).set_index("image_id")
    sg_pub = pub["audit/split_groups.csv"]
    full = insert_block(sg_pub, ddi[["image_id", "group_id"]].assign(split_group=""),
                        files["audit/split_groups.csv"]["withheld_block_start"])[["image_id", "group_id"]]
    full["cohort"] = full["image_id"].str.split(":").str[0]
    full["malignant"] = labels["malignant"].reindex(full["image_id"]).to_numpy().astype(int)
    if not full["image_id"].equals(hashes["image_id"]):
        raise SystemExit("image order differs between image_hashes and split_groups")

    # 3. duplicate pairs and split groups, exactly as scripts/audit_duplicates.py makes them
    hh = hashes.copy()
    hh["phash"] = hh["phash"].map(lambda s: int(s, 16)).astype("uint64")
    logging.info("pHash pairs over %d images (a few minutes) ...", len(full))
    pairs = duplicate_pairs(full, hh, acfg["phash"]["near_max_distance"])
    _write(pairs, out / "audit" / "duplicate_pairs.csv", files["audit/duplicate_pairs.csv"]["sha256_full"], report)

    emb = pub["audit/embedding_candidates.csv"]
    merge = pd.concat([pairs[pairs["exact_file"]][["group_a", "group_b", "scope"]],
                       emb[emb["merged"] == "True"][["group_a", "group_b", "scope"]]], ignore_index=True)
    scopes = ("within", "cross") if acfg["merge_within_cohort_duplicates"] else ("cross",)
    full["split_group"] = split_groups(full, merge, scopes).to_numpy()
    _write(full[["image_id", "group_id", "split_group"]], out / "audit" / "split_groups.csv",
           files["audit/split_groups.csv"]["sha256_full"], report)

    # 4. leave-one-source-out splits, exactly as scripts/make_splits.py makes them
    test_only = tuple(cfg.get("test_only_cohorts", []))
    n_inner = int(cfg["cv"]["inner"].split("_")[-1].replace("fold", ""))
    for s in cfg["seeds"]:
        name = f"loso_seed{s}.csv"
        _write(loso(full, n_inner, s, test_only), out / "splits" / name, files[f"splits/{name}"]["sha256_full"], report)

    # 5. files with nothing withheld (and the embedding list, see the docstring)
    for k in ["audit/isic_within_review.csv", "audit/audit_summary.json", "audit/embedding_candidates.csv"] + \
             [f"splits/grouped_cv_seed{s}.csv" for s in cfg["seeds"]]:
        shutil.copyfile(rel / k, out / k)
        report[k.split("/")[1]] = "copied" + ("" if files[k].get("rows_withheld", 0) == 0
                                             else f" without its {files[k]['rows_withheld']} {COHORT} rows")

    for k, v in report.items():
        logging.info("%-28s %s", k, v)
    if any(v.startswith("DIFFERS") for v in report.values()):
        raise SystemExit("some rebuilt files differ from the originals (check package versions against requirements.txt)")


if __name__ == "__main__":
    main()
