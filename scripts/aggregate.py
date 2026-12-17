"""Aggregate results/ into summary tables (results/summary/*.csv).

  python scripts/aggregate.py
  python scripts/aggregate.py --sub melanoma     # results/melanoma -> results/summary/melanoma (D-031)

Tables
  loso_metrics.csv      model x held-out cohort: mean/sd over seeds, raw and calibrated probabilities
  indomain_vs_loso.csv  per model x cohort: pooled in-domain (grouped CV) AUROC vs LOSO AUROC and the drop (H1)
  friedman.csv          Friedman test over held-out cohorts (blocks) x models, plus Holm-adjusted
                        Wilcoxon vs the handcrafted baseline (few blocks -> low power; reported as-is)
  delta_vs_baseline.csv per held-out cohort: AUROC(model) - AUROC(baseline) with a 95% CI from a paired
                        cluster bootstrap (resampling split groups, i.e. patients/lesions), averaged over seeds
  selection_check.csv   share of fits whose chosen weight decay / epochs sit on the edge of the search range

In-domain AUROC pools the outer-test predictions of the five outer-fold models per cohort (stated in methods).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skinbench.evaluate.metrics import fast_auroc  # noqa: E402
from skinbench.utils.config import load_yaml  # noqa: E402

RES = ROOT / "results"
OUT = RES / "summary"
BASELINE = "logreg_frozen_features"
N_BOOT = 1000
METRICS = ["auroc", "auprc", "brier", "ece", "cal_slope", "cal_intercept", "sensitivity", "specificity"]


def read_all(design: str, name: str) -> pd.DataFrame:
    frames = []
    # full-data runs only; seed0_frac* directories are E2 scaling runs (D-022)
    for p in sorted((RES / design).glob(f"*/seed[0-9]/{name}")):
        df = pd.read_csv(p)
        df["model"], df["seed"] = p.parts[-3], int(p.parts[-2].removeprefix("seed"))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def loso_table() -> pd.DataFrame:
    fm = read_all("loso", "fold_metrics.csv")
    fm["outer"] = fm["outer"].astype(str)
    g = fm.groupby(["model", "outer", "probs"])[METRICS].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()


def indomain_vs_loso() -> pd.DataFrame:
    pred = read_all("grouped_cv", "predictions.csv")
    rows = []
    for (model, seed, cohort), d in pred.groupby(["model", "seed", "cohort"]):
        if d["y"].nunique() == 2:
            rows.append((model, seed, cohort, roc_auc_score(d["y"], d["logit"])))
    ind = pd.DataFrame(rows, columns=["model", "seed", "outer", "auroc_in"])
    lo = read_all("loso", "fold_metrics.csv")
    lo = lo[lo["probs"] == "raw"][["model", "seed", "outer", "auroc"]].rename(columns={"auroc": "auroc_loso"})
    m = ind.merge(lo, on=["model", "seed", "outer"])
    m["drop"] = m["auroc_in"] - m["auroc_loso"]
    g = m.groupby(["model", "outer"])[["auroc_in", "auroc_loso", "drop"]].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()


def friedman(models: list[str]) -> pd.DataFrame:
    lo = read_all("loso", "fold_metrics.csv")
    lo = lo[lo["probs"] == "raw"]
    piv = lo.groupby(["outer", "model"])["auroc"].mean().unstack("model")[models]
    stat, p = stats.friedmanchisquare(*[piv[m] for m in models])
    rows = [dict(comparison="Friedman (all models)", n_blocks=len(piv), statistic=stat, p=p, p_holm=np.nan)]
    others = [m for m in models if m != BASELINE]
    pw = [stats.wilcoxon(piv[m], piv[BASELINE]).pvalue for m in others]
    order = np.argsort(pw)
    holm = np.empty(len(pw))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pw) - rank) * pw[i]))
        holm[i] = running
    for m, pv, ph in zip(others, pw, holm):
        rows.append(dict(comparison=f"{m} vs {BASELINE}", n_blocks=len(piv),
                         statistic=float((piv[m] - piv[BASELINE]).mean()), p=pv, p_holm=ph))
    return pd.DataFrame(rows)


def delta_vs_baseline(models: list[str], seed: int = 0) -> pd.DataFrame:
    """Paired cluster bootstrap of AUROC(model) - AUROC(baseline) on each LOSO held-out cohort."""
    pred = read_all("loso", "predictions.csv")
    rng = np.random.default_rng(seed)
    rows = []
    for cohort, d in pred.groupby("cohort"):
        split = pd.read_csv(ROOT / "data/splits/loso_seed0.csv", usecols=["image_id", "group"]).set_index("image_id")
        wide = d.pivot_table(index="image_id", columns=["model", "seed"], values="logit")
        y = d.drop_duplicates("image_id").set_index("image_id").loc[wide.index, "y"].to_numpy()
        groups = split.loc[wide.index, "group"].to_numpy()
        codes, uniq = pd.factorize(groups)
        members = pd.Series(np.arange(len(codes))).groupby(codes).apply(np.array).to_numpy()
        seeds = sorted(d["seed"].unique())

        def delta(idx: np.ndarray, m: str) -> float:
            yy = y[idx]
            if yy.min() == yy.max():
                return np.nan
            return float(np.mean([fast_auroc(yy, wide[(m, s)].to_numpy()[idx])
                                  - fast_auroc(yy, wide[(BASELINE, s)].to_numpy()[idx]) for s in seeds]))

        boots = {m: [] for m in models if m != BASELINE}
        for _ in range(N_BOOT):
            idx = np.concatenate(members[rng.integers(0, len(members), len(members))])
            for m in boots:
                boots[m].append(delta(idx, m))
        full = np.arange(len(y))
        for m, b in boots.items():
            lo, hi = np.nanpercentile(b, [2.5, 97.5])
            rows.append(dict(outer=cohort, model=m, delta_auroc=delta(full, m), ci_low=lo, ci_high=hi,
                             n_images=len(y), n_groups=len(uniq)))
    return pd.DataFrame(rows)


def selection_check() -> pd.DataFrame:
    probe = load_yaml(ROOT / "configs/models.yaml")["probe"]
    grid, cap = probe["weight_decay_grid"], probe["epochs"]
    rows = []
    for design in ["loso", "grouped_cv"]:
        fm = read_all(design, "fold_metrics.csv")
        fm = fm[fm["probs"] == "raw"]
        sel = read_all(design, "selection.csv")
        rows.append(dict(design=design, fits=len(fm),
                         wd_at_min=float((fm["weight_decay"] == min(grid)).mean()),
                         wd_at_max=float((fm["weight_decay"] == max(grid)).mean()),
                         inner_fits_hitting_epoch_cap=float((sel["best_epoch"] >= cap).mean()),
                         temperature_median=float(fm["temperature"].median())))
    return pd.DataFrame(rows)


def main() -> None:
    global RES, OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="", help="results sub-tree, e.g. melanoma")
    a = ap.parse_args()
    if a.sub:
        RES, OUT = RES / a.sub, OUT / a.sub
    OUT.mkdir(parents=True, exist_ok=True)
    models = load_yaml(ROOT / "configs/default.yaml")["models"]
    t1, t2, t3 = loso_table(), indomain_vs_loso(), friedman(models)
    t4, t5 = delta_vs_baseline(models), selection_check()
    t4.to_csv(OUT / "delta_vs_baseline.csv", index=False)
    t5.to_csv(OUT / "selection_check.csv", index=False)
    t1.to_csv(OUT / "loso_metrics.csv", index=False)
    t2.to_csv(OUT / "indomain_vs_loso.csv", index=False)
    t3.to_csv(OUT / "friedman.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nLOSO (raw probs), mean over seeds")
    print(t1[t1.probs == "raw"].pivot(index="model", columns="outer", values="auroc_mean").round(3))
    print("\nLOSO ECE: raw vs temperature-calibrated (mean over models and seeds)")
    print(t1.groupby(["outer", "probs"])["ece_mean"].mean().unstack().round(3))
    print("\nIn-domain AUROC minus LOSO AUROC (H1 drop)")
    print(t2.pivot(index="model", columns="outer", values="drop_mean").round(3))
    print("\nIn-domain AUROC")
    print(t2.pivot(index="model", columns="outer", values="auroc_in_mean").round(3))
    print("\n", t3.round(4).to_string(index=False))
    print("\nAUROC difference vs baseline, 95% cluster-bootstrap CI")
    print(t4.round(3).to_string(index=False))
    print("\nSelection check (edge-of-grid rates)")
    print(t5.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
