"""Run the nested linear probe for one model on one split design and seed.

  python scripts/run_cv.py --model resnet50 --design grouped_cv --seed 0
  python scripts/run_cv.py --model all --design loso --seed all
  python scripts/run_cv.py --model controls --design grouped_cv --seed all   # E1 negative controls
  python scripts/run_cv.py --model resnet50 --design grouped_cv --seed 0 --fraction 0.25   # scaling curve

Outputs in results/<design>/<model>/seed<s>[_frac<f>]/:
  predictions.csv   outer-test predictions (raw and temperature-scaled) + locked-threshold calls
  oof.csv           inner out-of-fold logits used for calibration and threshold (validation only)
  curves.csv        per-epoch loss/AUROC: inner folds (train/val) and final refit (train/test monitor)
  selection.csv     inner-CV hyperparameter search
  fold_metrics.csv  per outer unit: raw and calibrated metrics, locked-threshold sensitivity/specificity
  run.json          config snapshot, versions, git commit, timings
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import sklearn
import torch

from skinbench.evaluate.metrics import sigmoid, summary
from skinbench.models.backbones import load_features
from skinbench.train.probe import ProbeConfig, run_outer, subsample_groups
from skinbench.utils.config import PROJECT_ROOT, load_yaml, resolve
from skinbench.utils.repro import seed_everything


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def run(model: str, design: str, seed: int, fraction: float, cfg: dict, mcfg: dict) -> None:
    seed_everything(seed)
    t0 = time.time()
    splits = pd.read_csv(resolve(cfg["paths"]["splits"]) / f"{design}_seed{seed}.csv")
    manifest = pd.read_csv(resolve(cfg["paths"]["processed"]) / "manifest.csv").set_index("image_id")
    X = load_features(resolve(cfg["paths"]["processed"]) / "features", model, splits["image_id"])
    label = cfg.get("label", "malignant")  # D-031: "melanoma" for the secondary melanoma-vs-rest task
    y = manifest.loc[splits["image_id"], label].to_numpy().astype(int)
    assert label != "malignant" or (y == splits["malignant"].to_numpy()).all()
    p = mcfg["probe"]
    base = ProbeConfig(epochs=p["epochs"], patience=p["patience"], batch_size=p["batch_size"], lr=p["lr"],
                       standardize=p["standardize"], seed=seed)
    min_spec = cfg["threshold"]["min_specificity"]

    tag = f"seed{seed}" + (f"_frac{fraction:g}" if fraction < 1 else "")
    out = resolve(cfg["paths"]["results"]) / design / model / tag
    out.mkdir(parents=True, exist_ok=True)

    preds, oofs, curves, sels, metrics = [], [], [], [], []
    for col in [c for c in splits.columns if c.startswith("inner_")]:
        k = col[len("inner_"):]
        inner = splits[col].to_numpy().copy()
        if fraction < 1:  # subsample training groups only; test and inner fold labels unchanged
            keep = subsample_groups(splits["group"].to_numpy(), y, fraction, seed, splits["cohort"].to_numpy())
            inner[(inner >= 0) & ~keep] = -2
        r = run_outer(X, y, inner, base, p["weight_decay_grid"], min_spec)
        ti, z = r["test_index"], r["test_logit"]
        p_raw, p_cal = sigmoid(z), sigmoid(z / r["temperature"])
        preds.append(pd.DataFrame({
            "outer": k, "image_id": splits["image_id"].to_numpy()[ti], "cohort": splits["cohort"].to_numpy()[ti],
            "y": y[ti], "logit": z, "prob_raw": p_raw, "prob_cal": p_cal,
            "pred_locked": (p_cal >= r["threshold"]).astype(int),
        }))
        oofs.append(pd.DataFrame({"outer": k, "image_id": splits["image_id"].to_numpy()[r["oof_index"]],
                                  "y": y[r["oof_index"]], "logit": r["oof_logit"]}))
        curves.append(r["curves"].assign(outer=k))
        sels.append(r["selection"].assign(outer=k))
        for kind, pp in (("raw", p_raw), ("calibrated", p_cal)):
            thr = r["threshold"] if kind == "calibrated" else None
            metrics.append({"outer": k, "probs": kind, "weight_decay": r["weight_decay"], "epochs": r["epochs"],
                            "temperature": r["temperature"], **summary(y[ti], pp, thr, mcfg["ece_bins"])})
        m = metrics[-1]
        logging.info("%s %s %s outer=%s: AUROC %.3f  ECE %.3f  sens@locked %.3f  spec %.3f",
                     design, model, tag, k, m["auroc"], m["ece"], m["sensitivity"], m["specificity"])

    preds = pd.concat(preds)
    preds = preds.join(manifest[["fst_group", "melanoma"]], on="image_id")
    preds.to_csv(out / "predictions.csv", index=False)
    pd.concat(oofs).to_csv(out / "oof.csv", index=False)
    pd.concat(curves).to_csv(out / "curves.csv", index=False)
    pd.concat(sels).to_csv(out / "selection.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "fold_metrics.csv", index=False)
    (out / "run.json").write_text(json.dumps({
        "model": model, "design": design, "seed": seed, "label": label, "train_fraction": fraction,
        "timm": mcfg["backbones"].get(model, {}).get("timm") or {**mcfg["baselines"], **mcfg.get("negative_controls", {})}[model]["features"],
        "probe": p, "threshold_rule": cfg["threshold"], "git_commit": git_commit(),
        "python": platform.python_version(), "torch": torch.__version__, "sklearn": sklearn.__version__,
        "seconds": round(time.time() - t0, 1),
    }, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", default="configs/models.yaml")
    ap.add_argument("--model", default="all")
    ap.add_argument("--design", default="grouped_cv", choices=["grouped_cv", "loso"])
    ap.add_argument("--seed", default="all")
    ap.add_argument("--fraction", type=float, default=1.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg, mcfg = load_yaml(args.config), load_yaml(args.models)
    models = {"all": cfg["models"], "controls": cfg["negative_controls"]}.get(args.model, [args.model])
    seeds = cfg["seeds"] if args.seed == "all" else [int(args.seed)]
    for m in models:
        for s in seeds:
            run(m, args.design, s, args.fraction, cfg, mcfg)


if __name__ == "__main__":
    main()
