"""D-030: fine-tune a backbone end to end under leave-one-source-out (sensitivity analysis to the linear probes).

  python scripts/finetune.py --model resnet50                 # all LOSO units, seed 0
  python scripts/finetune.py --model resnet50 --smoke         # 256 images per partition, 2 epochs, separate dir

Units: each training cohort held out in turn (trained on the other three), plus one model trained on all four
training cohorts that predicts both test-only cohorts (DDI, Fitzpatrick17k; their LOSO training sets and inner
folds are identical). Splits: data/splits/loso_seed0.csv; inner fold 0 = validation, folds 1-2 = training.
Temperature and the locked threshold (max sensitivity at specificity >= 0.80) are fitted on validation logits.

Outputs in results/finetune/<model>/seed0/ (same columns as run_cv.py):
  predictions.csv   held-out predictions          val.csv        validation logits (in-domain, per cohort)
  curves.csv        per-epoch train/val loss       fold_metrics.csv  per unit: metrics, temperature, threshold
  unit_<u>.pt       weights of the selected epoch  run.json
Resumes: a unit whose outputs exist is skipped.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch

from skinbench.evaluate.metrics import fit_temperature, lock_threshold, sigmoid, summary
from skinbench.train.finetune import FTConfig, cache_image, cached_path, fit
from skinbench.utils.config import load_yaml, resolve
from skinbench.utils.repro import get_device, seed_everything

ALL = "all_training_cohorts"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", default="configs/models.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M")
    cfg, mcfg = load_yaml(args.config), load_yaml(args.models)
    ft = cfg["finetune"]
    seed_everything(args.seed)
    device = get_device()

    manifest = pd.read_csv(resolve(cfg["paths"]["processed"]) / "manifest.csv").set_index("image_id")
    splits = pd.read_csv(resolve(cfg["paths"]["splits"]) / f"loso_seed{args.seed}.csv")
    cache = resolve(cfg["paths"]["processed"]) / "img256"
    src = manifest.loc[splits["image_id"], "path"].to_numpy()
    dst = [cached_path(cache, i) for i in splits["image_id"]]
    todo = [(s, d) for s, d in zip(src, dst) if not d.exists()]
    if todo:
        t0 = time.time()
        with ThreadPoolExecutor(12) as ex:
            list(ex.map(lambda a: cache_image(*a), todo))
        logging.info("cached %d images in %.0f s", len(todo), time.time() - t0)
    paths, y = np.array(dst, dtype=object), splits["malignant"].to_numpy().astype(int)
    coh = splits["cohort"].to_numpy()

    test_only = list(cfg.get("test_only_cohorts", []))
    units = [c for c in sorted(np.unique(coh)) if c not in test_only] + [ALL]
    fc = FTConfig(timm_name=mcfg["backbones"][args.model]["timm"], image_size=mcfg["image_size"],
                  batch_size=ft["batch_size"], lr=ft["lr"], weight_decay=ft["weight_decay"],
                  max_epochs=2 if args.smoke else ft["max_epochs"], patience=ft["patience"],
                  warmup_epochs=ft["warmup_epochs"], workers=ft["workers"], seed=args.seed,
                  limit=256 if args.smoke else None)
    sub = "finetune_smoke" if args.smoke else "finetune"
    out = resolve(cfg["paths"]["results"]) / sub / args.model / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    min_spec = cfg["threshold"]["min_specificity"]

    for u in units:
        part = out / f"unit_{u}.parts.json"
        if part.exists():
            logging.info("%s: done, skipping", u)
            continue
        if u == ALL:
            inner = splits[f"inner_{test_only[0]}"].to_numpy().copy()
            for c in test_only[1:]:
                assert (splits[f"inner_{c}"].to_numpy()[inner >= 0] == inner[inner >= 0]).all()
            inner[np.isin(coh, test_only)] = -1
        else:
            inner = splits[f"inner_{u}"].to_numpy()
        logging.info("%s %s: train %d  val %d  test %d", args.model, u, (inner >= 1).sum(), (inner == 0).sum(),
                     (inner == -1).sum())
        t0 = time.time()
        r = fit(paths, y, inner, fc, device, log=lambda m: logging.info("%s %s", u, m))
        vi, zv, ti, zt = r["val_index"], r["val_logit"], r["test_index"], r["test_logit"]
        T = fit_temperature(zv, y[vi])
        thr = lock_threshold(y[vi], sigmoid(zv / T), min_spec)
        p_raw, p_cal = sigmoid(zt), sigmoid(zt / T)
        ids = splits["image_id"].to_numpy()
        pred = pd.DataFrame({"outer": np.where(u == ALL, coh[ti], u), "image_id": ids[ti], "cohort": coh[ti],
                             "y": y[ti], "logit": zt, "prob_raw": p_raw, "prob_cal": p_cal,
                             "pred_locked": (p_cal >= thr).astype(int)})
        val = pd.DataFrame({"outer": u, "image_id": ids[vi], "cohort": coh[vi], "y": y[vi], "logit": zv})
        met = []
        for k, g in pred.groupby("outer"):
            for kind, col, t in (("raw", "prob_raw", None), ("calibrated", "prob_cal", thr)):
                met.append({"outer": k, "unit": u, "probs": kind, "epochs": r["best_epoch"], "temperature": T,
                            **summary(g["y"].to_numpy(), g[col].to_numpy(), t, mcfg["ece_bins"])})
            m = met[-1]
            logging.info("%s %s -> %s: AUROC %.3f  ECE %.3f  sens@locked %.3f  spec %.3f", args.model, u, k,
                         m["auroc"], m["ece"], m["sensitivity"], m["specificity"])
        pred.to_csv(out / f"unit_{u}.predictions.csv", index=False)
        val.to_csv(out / f"unit_{u}.val.csv", index=False)
        r["curves"].assign(outer=u).to_csv(out / f"unit_{u}.curves.csv", index=False)
        pd.DataFrame(met).to_csv(out / f"unit_{u}.metrics.csv", index=False)
        torch.save(r["state"], out / f"unit_{u}.pt")
        part.write_text(json.dumps({"unit": u, "best_epoch": r["best_epoch"], "temperature": T, "threshold": thr,
                                    "seconds": round(time.time() - t0, 1)}))

    if all((out / f"unit_{u}.parts.json").exists() for u in units):
        cat = lambda kind: pd.concat([pd.read_csv(out / f"unit_{u}.{kind}.csv") for u in units])
        preds = cat("predictions").join(manifest[["fst_group", "melanoma"]], on="image_id")
        preds.to_csv(out / "predictions.csv", index=False)
        cat("val").to_csv(out / "val.csv", index=False)
        cat("curves").to_csv(out / "curves.csv", index=False)
        cat("metrics").to_csv(out / "fold_metrics.csv", index=False)
        (out / "run.json").write_text(json.dumps({
            "model": args.model, "design": "loso_finetune", "seed": args.seed, "config": fc.__dict__,
            "units": [json.loads((out / f"unit_{u}.parts.json").read_text()) for u in units],
            "python": platform.python_version(), "torch": torch.__version__}, indent=2, default=str))
        logging.info("all units done: %s", out)


if __name__ == "__main__":
    main()
