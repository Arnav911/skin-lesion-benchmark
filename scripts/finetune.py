"""D-030: fine-tune a backbone end to end under leave-one-source-out, fully nested like the linear probes.

  python scripts/finetune.py --model resnet50                  # all LOSO units, seed 0 (resumable)
  python scripts/finetune.py --model resnet50 --unit bcn20000  # one unit (e.g. to split work across machines)
  python scripts/finetune.py --model resnet50 --smoke          # 128 images per partition, 2 epochs, separate dir
  python scripts/finetune.py --model vit_base_patch16_224 --micro-batch 16 --amp   # small CUDA GPU (e.g. 4 GB)

Units: each training cohort held out in turn (trained on the other three), plus one model trained on all four
training cohorts that predicts both test-only cohorts (DDI, Fitzpatrick17k; their LOSO training sets and inner
folds are identical). Splits: data/splits/loso_seed<s>.csv with its 3 grouped inner folds.
Per unit (src/skinbench/train/finetune.py): 3 inner models with early stopping -> OOF logits -> temperature and
locked threshold (max sensitivity at specificity >= 0.80) -> final model on all training rows for the median
best inner epoch -> held-out predictions.

Outputs in results/finetune_nested/<model>/seed<s>/ (same columns as run_cv.py):
  predictions.csv  held-out predictions      oof.csv          inner OOF logits (in-domain, per cohort)
  curves.csv       per-epoch losses           fold_metrics.csv per unit: metrics, epochs, temperature, threshold
  unit_<u>.final.pt  final weights            run.json
Resumes at inner-fold granularity: finished folds and units are skipped.
--stages runs only the named stages (`<unit>:inner<j>` or `<unit>:final`, comma-separated), so a long run can be
split into sessions (scripts/finetune_batches.sh). Each stage reseeds, so a split run equals an unsplit one.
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
from skinbench.train.finetune import FTConfig, cache_image, cached_path, predict_rows, subset, train_model
from skinbench.utils.config import load_yaml, resolve
from skinbench.utils.repro import get_device, seed_everything

ALL = "all_training_cohorts"


def parse_stages(spec: str | None) -> set[tuple[str, str]] | None:
    """'a:inner0,a:final' -> {('a', 'inner0'), ('a', 'final')}; None = every stage."""
    if not spec:
        return None
    out = set()
    for item in spec.split(","):
        u, _, st = item.strip().rpartition(":")
        if not u or not (st == "final" or (st.startswith("inner") and st[5:].isdigit())):
            raise SystemExit(f"bad stage {item!r}: use <unit>:inner<j> or <unit>:final")
        out.add((u, st))
    return out


def wanted(stages: set[tuple[str, str]] | None, unit: str, stage: str) -> bool:
    return stages is None or (unit, stage) in stages


def unit_inner(splits: pd.DataFrame, u: str, test_only: list[str]) -> np.ndarray:
    coh = splits["cohort"].to_numpy()
    if u != ALL:
        return splits[f"inner_{u}"].to_numpy().copy()
    inner = splits[f"inner_{test_only[0]}"].to_numpy().copy()
    for c in test_only[1:]:
        assert (splits[f"inner_{c}"].to_numpy()[inner >= 0] == inner[inner >= 0]).all()
    inner[np.isin(coh, test_only)] = -1
    return inner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", default="configs/models.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--unit", default="all", help="one LOSO unit, or all")
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--amp", action="store_true", help="fp16 autocast (CUDA only)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stages", default=None, help="comma-separated <unit>:inner<j> / <unit>:final; default all")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M")
    cfg, mcfg = load_yaml(args.config), load_yaml(args.models)
    ft = cfg["finetune"]
    seed_everything(args.seed)
    device = get_device()

    manifest = pd.read_csv(resolve(cfg["paths"]["processed"]) / "manifest.csv").set_index("image_id")
    splits = pd.read_csv(resolve(cfg["paths"]["splits"]) / f"loso_seed{args.seed}.csv")
    cache = resolve(cfg["paths"]["processed"]) / "img256"
    dst = [cached_path(cache, i) for i in splits["image_id"]]
    todo = [(s, d) for s, d in zip(manifest.loc[splits["image_id"], "path"], dst) if not d.exists()]
    if todo:
        t0 = time.time()
        with ThreadPoolExecutor(12) as ex:
            list(ex.map(lambda a: cache_image(*a), todo))
        logging.info("cached %d images in %.0f s", len(todo), time.time() - t0)
    paths, y = np.array(dst, dtype=object), splits["malignant"].to_numpy().astype(int)
    coh, ids = splits["cohort"].to_numpy(), splits["image_id"].to_numpy()

    test_only = list(cfg.get("test_only_cohorts", []))
    units = [c for c in sorted(np.unique(coh)) if c not in test_only] + [ALL]
    if args.unit != "all":
        units = [args.unit]
    stages = parse_stages(args.stages)
    if stages is not None:
        bad = {u for u, _ in stages} - set(units)
        if bad:
            raise SystemExit(f"--stages names unknown units: {sorted(bad)}")
        units = [u for u in units if any(su == u for su, _ in stages)]
    fc = FTConfig(timm_name=mcfg["backbones"][args.model]["timm"], image_size=mcfg["image_size"],
                  batch_size=ft["batch_size"], micro_batch=args.micro_batch, lr=ft["lr"],
                  weight_decay=ft["weight_decay"], max_epochs=2 if args.smoke else ft["max_epochs"],
                  patience=ft["patience"], warmup_epochs=ft["warmup_epochs"],
                  workers=ft["workers"] if args.workers is None else args.workers, amp=args.amp,
                  seed=args.seed, limit=128 if args.smoke else None)
    out = resolve(cfg["paths"]["results"]) / ("finetune_smoke" if args.smoke else "finetune_nested") \
        / args.model / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    min_spec = cfg["threshold"]["min_specificity"]
    rng = np.random.default_rng(args.seed)

    for u in units:
        if (out / f"unit_{u}.done.json").exists():
            logging.info("%s: done, skipping", u)
            continue
        inner = unit_inner(splits, u, test_only)
        folds = sorted(np.unique(inner[inner >= 0]))
        test = subset(np.flatnonzero(inner == -1), fc, rng)
        # 1. inner CV with early stopping -> OOF logits
        for j in folds:
            part = out / f"unit_{u}.inner{j}.json"
            if part.exists() or not wanted(stages, u, f"inner{j}"):
                continue
            tr = subset(np.flatnonzero((inner >= 0) & (inner != j)), fc, rng)
            va = subset(np.flatnonzero(inner == j), fc, rng)
            logging.info("%s %s inner %d: train %d  val %d", args.model, u, j, len(tr), len(va))
            t0 = time.time()
            r = train_model(paths, y, tr, va, fc, device, log=lambda m: logging.info("%s inner%d %s", u, j, m))
            pd.DataFrame({"outer": u, "inner_fold": j, "image_id": ids[va], "cohort": coh[va], "y": y[va],
                          "logit": r["val_logit"]}).to_csv(out / f"unit_{u}.inner{j}.oof.csv", index=False)
            r["curves"].assign(outer=u, phase=f"inner{j}").to_csv(out / f"unit_{u}.inner{j}.curves.csv", index=False)
            part.write_text(json.dumps({"best_epoch": r["best_epoch"], "seconds": round(time.time() - t0, 1)}))
            del r
        if not wanted(stages, u, "final"):
            continue
        missing = [j for j in folds if not (out / f"unit_{u}.inner{j}.json").exists()]
        if missing:
            raise SystemExit(f"{u}: final stage needs inner folds {missing} first")
        # 2. temperature and locked threshold on OOF
        oof = pd.concat([pd.read_csv(out / f"unit_{u}.inner{j}.oof.csv") for j in folds])
        T = fit_temperature(oof["logit"].to_numpy(), oof["y"].to_numpy())
        thr = lock_threshold(oof["y"].to_numpy(), sigmoid(oof["logit"].to_numpy() / T), min_spec)
        best = [json.loads((out / f"unit_{u}.inner{j}.json").read_text())["best_epoch"] for j in folds]
        n_epochs = max(1, int(round(float(np.median(best)))))
        # 3. final model on all training rows, fixed epochs -> held-out predictions
        tr = subset(np.flatnonzero(inner >= 0), fc, rng)
        logging.info("%s %s final: train %d  epochs %d (inner best %s)  test %d", args.model, u, len(tr), n_epochs,
                     best, len(test))
        t0 = time.time()
        r = train_model(paths, y, tr, None, fc, device, fixed_epochs=n_epochs,
                        log=lambda m: logging.info("%s final %s", u, m))
        zt = predict_rows(r["model"], r["eval_transform"], paths, y, test, fc, device)
        p_raw, p_cal = sigmoid(zt), sigmoid(zt / T)
        pred = pd.DataFrame({"outer": np.where(u == ALL, coh[test], u), "image_id": ids[test], "cohort": coh[test],
                             "y": y[test], "logit": zt, "prob_raw": p_raw, "prob_cal": p_cal,
                             "pred_locked": (p_cal >= thr).astype(int)})
        met = []
        for k, g in pred.groupby("outer"):
            for kind, col, t in (("raw", "prob_raw", None), ("calibrated", "prob_cal", thr)):
                met.append({"outer": k, "unit": u, "probs": kind, "epochs": n_epochs, "temperature": T,
                            **summary(g["y"].to_numpy(), g[col].to_numpy(), t, mcfg["ece_bins"])})
        pred.to_csv(out / f"unit_{u}.predictions.csv", index=False)
        r["curves"].assign(outer=u, phase="final").to_csv(out / f"unit_{u}.final.curves.csv", index=False)
        pd.DataFrame(met).to_csv(out / f"unit_{u}.metrics.csv", index=False)
        torch.save({k: v.detach().cpu() for k, v in r["model"].state_dict().items()}, out / f"unit_{u}.final.pt")
        (out / f"unit_{u}.done.json").write_text(json.dumps({
            "unit": u, "inner_best_epochs": best, "final_epochs": n_epochs, "temperature": T, "threshold": thr,
            "final_seconds": round(time.time() - t0, 1)}))
        logging.info("%s %s: unit finished (held-out metrics written, not logged)", args.model, u)
        del r

    all_units = [c for c in sorted(np.unique(coh)) if c not in test_only] + [ALL]
    if all((out / f"unit_{u}.done.json").exists() for u in all_units):
        cat = lambda pat: pd.concat([pd.read_csv(f) for f in sorted(out.glob(pat))])
        cat("unit_*.predictions.csv").join(manifest[["fst_group", "melanoma"]], on="image_id").to_csv(
            out / "predictions.csv", index=False)
        cat("unit_*.inner*.oof.csv").to_csv(out / "oof.csv", index=False)
        cat("unit_*.curves.csv").to_csv(out / "curves.csv", index=False)
        cat("unit_*.metrics.csv").to_csv(out / "fold_metrics.csv", index=False)
        (out / "run.json").write_text(json.dumps({
            "model": args.model, "design": "loso_finetune_nested", "seed": args.seed, "config": fc.__dict__,
            "device": str(device), "units": [json.loads((out / f"unit_{u}.done.json").read_text()) for u in all_units],
            "python": platform.python_version(), "torch": torch.__version__}, indent=2, default=str))
        logging.info("all units done: %s", out)


if __name__ == "__main__":
    main()
