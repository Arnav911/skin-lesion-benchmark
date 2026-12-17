"""D-032: E7 per-class confusion, majority-class baseline, and power statements (descriptive).

  python scripts/e7_extras.py

1. Per-class error (LOSO held-out predictions, seeds 0-2 averaged, locked threshold unchanged): share of each
   harmonised diagnosis class called malignant (= sensitivity for malignant classes, 1 - specificity for benign).
   Classes: melanoma, bcc, scc, nevus, keratosis (seborrheic/lichenoid keratosis, lentigo), other_benign,
   unknown_benign (ISIC 2020 'unknown'), malignant_nos / benign_nos (Fitzpatrick17k gives only the label).
   Classes with < 10 images in a cohort are omitted. Plus the 2x2 confusion matrix per cohort (seed-mean counts).
2. Majority-class baseline per held-out cohort: always predict the majority class -> accuracy max(prev, 1-prev),
   balanced accuracy 0.5, AUROC 0.5. Models at the locked threshold: accuracy and balanced accuracy beside it.
3. Power: minimum detectable AUROC difference (80 % power, two-sided 0.05) for each model-vs-baseline held-out
   comparison, MDE = 2.80 x SE with SE = CI width / 3.92 from results/summary/delta_vs_baseline.csv; the
   smallest Spearman rho detectable with the H2 design (n = 30 model x cohort points, Fisher z); the smallest
   achievable Friedman/Wilcoxon p with 6 blocks.

Writes results/summary/e7_class_errors.csv, e7_confusion.csv, e7_majority.csv, power.csv
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skinbench.utils.config import load_yaml  # noqa: E402

RES, OUT = ROOT / "results", ROOT / "results" / "summary"
MIN_N = 10


def diag_class(diagnosis: str, malignant: int, melanoma: int) -> str:
    d = str(diagnosis).lower()
    if melanoma:
        return "melanoma"
    if re.search(r"\bbcc\b|basal", d):
        return "bcc"
    if re.search(r"\bscc\b|squamous|bowen|keratoacanthoma", d):
        return "scc"
    if d in ("malignant",):
        return "malignant_nos"
    if d in ("benign",):
        return "benign_nos"
    if malignant:
        return "other_malignant"
    if re.search(r"\bnevus\b|\bnevi\b|^nv$|^nev$|melanocytic", d):
        return "nevus"
    if re.search(r"keratosis|^bkl$|^sek$|lentig", d):
        return "keratosis"
    if d == "unknown":
        return "unknown_benign"
    return "other_benign"


def load(models: list[str], seeds: list[int]) -> pd.DataFrame:
    man = pd.read_csv(ROOT / "data/processed/manifest.csv", usecols=["image_id", "diagnosis", "malignant", "melanoma"])
    man["cls"] = [diag_class(*a) for a in man[["diagnosis", "malignant", "melanoma"]].itertuples(index=False)]
    frames = []
    for m in models:
        for s in seeds:
            p = pd.read_csv(RES / "loso" / m / f"seed{s}" / "predictions.csv")
            p = p[p["outer"].astype(str) == p["cohort"]]
            frames.append(p.assign(model=m, seed=s))
    return pd.concat(frames).merge(man[["image_id", "cls"]], on="image_id")


def main() -> None:
    cfg = load_yaml(ROOT / "configs/default.yaml")
    models, seeds = cfg["models"], cfg["seeds"]
    p = load(models, seeds)

    ce = (p.groupby(["model", "cohort", "cls", "seed"])
            .agg(n=("y", "size"), malignant=("y", "first"), called_malignant=("pred_locked", "mean"))
            .groupby(["model", "cohort", "cls"]).agg(n=("n", "first"), malignant=("malignant", "first"),
                                                       called_malignant=("called_malignant", "mean"),
                                                       sd_seeds=("called_malignant", "std")).reset_index())
    ce = ce[ce["n"] >= MIN_N]

    def cm(g: pd.DataFrame) -> pd.Series:
        y, q = g["y"].to_numpy(), g["pred_locked"].to_numpy()
        tp, fn = int(((q == 1) & (y == 1)).sum()), int(((q == 0) & (y == 1)).sum())
        tn, fp = int(((q == 0) & (y == 0)).sum()), int(((q == 1) & (y == 0)).sum())
        return pd.Series(dict(tp=tp, fn=fn, tn=tn, fp=fp))
    conf = p.groupby(["model", "cohort", "seed"]).apply(cm).groupby(["model", "cohort"]).mean().reset_index()
    n = conf[["tp", "fn", "tn", "fp"]].sum(axis=1)
    conf["sensitivity"] = conf["tp"] / (conf["tp"] + conf["fn"])
    conf["specificity"] = conf["tn"] / (conf["tn"] + conf["fp"])
    conf["accuracy"] = (conf["tp"] + conf["tn"]) / n
    conf["balanced_accuracy"] = (conf["sensitivity"] + conf["specificity"]) / 2
    conf["prevalence"] = (conf["tp"] + conf["fn"]) / n
    conf["majority_accuracy"] = np.maximum(conf["prevalence"], 1 - conf["prevalence"])
    conf["majority_balanced_accuracy"] = 0.5
    conf["accuracy_minus_majority"] = conf["accuracy"] - conf["majority_accuracy"]
    maj = conf[["model", "cohort", "prevalence", "majority_accuracy", "accuracy", "accuracy_minus_majority",
                "balanced_accuracy", "majority_balanced_accuracy", "sensitivity", "specificity"]]

    d = pd.read_csv(OUT / "delta_vs_baseline.csv")
    d["se"] = (d["ci_high"] - d["ci_low"]) / 3.92
    d["mde_80"] = 2.80 * d["se"]
    rows = [dict(analysis="E3 model - baseline AUROC, per held-out cohort", item=f"{r.model} / {r.outer}",
                 value=r.mde_80, unit="AUROC difference", note=f"observed {r.delta_auroc:+.3f}")
            for r in d.itertuples()]
    n_h2 = 30
    rho = float(np.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(n_h2 - 3)))
    rows.append(dict(analysis="H2 Spearman (pooled n = 30)", item="smallest detectable |rho|", value=rho,
                     unit="rho", note="within-cohort ranking leaves 5 points per stratum: power lower still"))
    rows.append(dict(analysis="E3 Wilcoxon vs baseline, 6 blocks", item="smallest two-sided p", value=2 / 2 ** 6,
                     unit="p", note="Holm over 4 deep models: smallest adjusted p = 4 x 0.031 = 0.125, so it cannot reach 0.05 (hence the bootstrap CIs, D-017)"))
    power = pd.DataFrame(rows)

    OUT.mkdir(parents=True, exist_ok=True)
    ce.to_csv(OUT / "e7_class_errors.csv", index=False)
    conf.to_csv(OUT / "e7_confusion.csv", index=False)
    maj.to_csv(OUT / "e7_majority.csv", index=False)
    power.to_csv(OUT / "power.csv", index=False)
    pd.set_option("display.width", 220)
    print(ce.pivot_table(index=["cohort", "cls"], columns="model", values="called_malignant").round(2).to_string())
    print(maj.pivot_table(index="cohort", columns="model", values="accuracy_minus_majority").round(3).to_string())
    print(maj.groupby("cohort")[["prevalence", "majority_accuracy"]].first().round(3).to_string())
    print(d.groupby("outer")["mde_80"].agg(["min", "max"]).round(3).to_string())
    print(power.tail(2).to_string(index=False))


if __name__ == "__main__":
    main()
