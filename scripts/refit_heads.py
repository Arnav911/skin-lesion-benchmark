"""Rebuild the final linear heads that produced the saved predictions, for E6 (D-024).

  python scripts/refit_heads.py                         # LOSO + grouped CV, seed 0, every deep model
  python scripts/refit_heads.py --model resnet50 --design loso

run_cv.py saved predictions, not head weights. The final head is deterministic given the features, the split
and the recorded weight decay / epochs (train/probe.py::fit_final), so it is refitted here and checked against
the saved outer-test logits: the head is accepted only if the max |logit difference| is below --tol and the
AUROC matches. Heads go to results/heads/<design>/<model>/seed<s>/<outer>.npz (w, b, mu, sd, temperature,
threshold); results/heads/refit_check.csv records every check.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from skinbench.evaluate.metrics import fast_auroc
from skinbench.models.backbones import load_features
from skinbench.train.probe import ProbeConfig, fit_final
from skinbench.utils.config import load_yaml, resolve


def refit(model: str, design: str, seed: int, cfg: dict, mcfg: dict, tol: float) -> list[dict]:
    splits = pd.read_csv(resolve(cfg["paths"]["splits"]) / f"{design}_seed{seed}.csv")
    X = load_features(resolve(cfg["paths"]["processed"]) / "features", model, splits["image_id"])
    y = splits["malignant"].to_numpy().astype(int)
    p = mcfg["probe"]
    base = ProbeConfig(epochs=p["epochs"], patience=p["patience"], batch_size=p["batch_size"], lr=p["lr"],
                       standardize=p["standardize"], seed=seed)
    run = resolve(cfg["paths"]["results"]) / design / model / f"seed{seed}"
    fm = pd.read_csv(run / "fold_metrics.csv").query("probs == 'calibrated'").set_index("outer")
    fm.index = fm.index.astype(str)
    pred = pd.read_csv(run / "predictions.csv")
    pred["outer"] = pred["outer"].astype(str)
    out_dir = resolve(cfg["paths"]["results"]) / "heads" / design / model / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for col in [c for c in splits.columns if c.startswith("inner_")]:
        k = col[len("inner_"):]
        r = fm.loc[k]
        inner = splits[col].to_numpy()
        head, _ = fit_final(X, y, inner, base, float(r["weight_decay"]), int(r["epochs"]))
        test = inner == -1
        z = head.logits(X[test])
        saved = pred[pred["outer"] == k].set_index("image_id").loc[splits["image_id"][test], "logit"].to_numpy()
        diff = float(np.abs(z - saved).max())
        auc_new, auc_saved = fast_auroc(y[test], z), fast_auroc(y[test], saved)
        ok = diff < tol and abs(auc_new - auc_saved) < 1e-4
        rows.append({"design": design, "model": model, "seed": seed, "outer": k, "n_test": int(test.sum()),
                     "max_abs_logit_diff": diff, "auroc_saved": auc_saved, "auroc_refit": auc_new, "ok": ok})
        logging.info("%s %s seed%d %s: max|dz| %.2e  AUROC %.4f vs %.4f  %s", design, model, seed, k, diff,
                     auc_new, auc_saved, "OK" if ok else "MISMATCH")
        if ok:
            np.savez(out_dir / f"{k}.npz", w=head.lin.weight.detach().numpy().reshape(-1),
                     b=head.lin.bias.detach().numpy(), mu=head.mu, sd=head.sd,
                     temperature=float(r["temperature"]), threshold=float(r["threshold"]),
                     weight_decay=float(r["weight_decay"]), epochs=int(r["epochs"]))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", default="configs/models.yaml")
    ap.add_argument("--model", default="deep")
    ap.add_argument("--design", default="all", choices=["all", "loso", "grouped_cv"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg, mcfg = load_yaml(resolve(args.config)), load_yaml(resolve(args.models))
    models = [m for m in cfg["models"] if m in mcfg["backbones"]] if args.model == "deep" else [args.model]
    designs = ["loso", "grouped_cv"] if args.design == "all" else [args.design]
    rows = [r for d in designs for m in models for r in refit(m, d, args.seed, cfg, mcfg, args.tol)]
    out = resolve(cfg["paths"]["results"]) / "heads" / "refit_check.csv"
    new = pd.DataFrame(rows)
    if out.exists():  # keep checks of runs not redone in this call
        old = pd.read_csv(out, dtype={"outer": str})
        key = ["design", "model", "seed", "outer"]
        old = old[~old.set_index(key).index.isin(new.set_index(key).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(out, index=False)
    bad = new[~new["ok"]]
    if len(bad):
        raise SystemExit(f"{len(bad)} heads did not reproduce the saved logits:\n{bad.to_string()}")


if __name__ == "__main__":
    main()
