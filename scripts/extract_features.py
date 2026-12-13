"""Extract frozen features for every image in the manifest (one .npy per model).

  python scripts/extract_features.py --model resnet50          # one backbone
  python scripts/extract_features.py --model all               # every backbone + handcrafted baseline
  python scripts/extract_features.py --model controls          # E1 source-only negative controls (D-018)

Writes data/processed/features/<model>.npy and <model>.ids.csv. Skips images already extracted.
"""
from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from skinbench.audit.source_features import source_file_features, source_pixel_features
from skinbench.models.backbones import build_backbone, extract_features, feature_paths, save_features
from skinbench.models.handcrafted import handcrafted_features
from skinbench.utils.config import load_yaml, resolve
from skinbench.utils.repro import get_device, seed_everything


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", default="configs/models.yaml")
    ap.add_argument("--model", default="all")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg, mcfg = load_yaml(args.config), load_yaml(args.models)
    seed_everything(0)

    manifest = pd.read_csv(resolve(cfg["paths"]["processed"]) / "manifest.csv")
    fdir = resolve(cfg["paths"]["processed"]) / "features"
    keys = {"all": cfg["models"], "controls": cfg["negative_controls"]}.get(args.model, [args.model])
    tabular = {"handcrafted": handcrafted_features, "source_pixels": source_pixel_features,
               "source_file": source_file_features}
    non_deep = {**mcfg["baselines"], **mcfg.get("negative_controls", {})}
    device = get_device()
    for key in keys:
        f, ids_path = feature_paths(fdir, key)
        done = set(pd.read_csv(ids_path)["image_id"]) if ids_path.exists() else set()
        todo = manifest[~manifest["image_id"].isin(done)]
        if todo.empty:
            logging.info("%s: up to date", key)
            continue
        t0 = time.time()
        if key in non_deep:
            fn = tabular[non_deep[key]["features"]]
            with ProcessPoolExecutor(args.workers) as ex:
                X = np.stack(list(ex.map(fn, todo["path"], chunksize=64)))
        else:
            model = build_backbone(mcfg["backbones"][key]["timm"], pretrained=True)
            X = extract_features(model, todo["path"].tolist(), device, mcfg["image_size"], args.batch_size, args.workers)
        ids = todo["image_id"].tolist()
        if done:
            X = np.concatenate([np.load(f), X])
            ids = pd.read_csv(ids_path)["image_id"].tolist() + ids
        save_features(fdir, key, ids, X)
        logging.info("%s: %d images, dim %d, %.0fs on %s", key, len(todo), X.shape[1], time.time() - t0, device)


if __name__ == "__main__":
    main()
