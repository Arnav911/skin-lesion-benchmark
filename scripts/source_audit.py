"""E1 level 4: acquisition-source shortcut audit (D-018). Run after the probes:

  python scripts/run_cv.py --model controls --design grouped_cv --seed all
  python scripts/run_cv.py --model controls --design loso --seed all
  python scripts/source_audit.py

Writes results/summary/:
  source_prior.csv       AUROC of a "model" that only knows which cohort (or HAM10000 site) an image came from
                         and scores it with that source's training-fold malignant rate (pooled grouped CV)
  source_controls.csv    source-only negative controls vs deep models: pooled AUROC, mean within-cohort AUROC,
                         LOSO AUROC (mean over seeds)
  cohort_identity.csv    balanced accuracy of predicting the cohort from each feature set (grouped folds)

Pooled AUROC ranks images across cohorts, so it rewards knowing the cohort when cohort prevalence differs
(BCN20000 52 %, ISIC 2020 1.8 %). Within-cohort AUROC cannot be inflated that way.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skinbench.models.backbones import load_features  # noqa: E402
from skinbench.utils.config import load_yaml  # noqa: E402

RES, OUT = ROOT / "results", ROOT / "results" / "summary"
SPLITS, FEATS = ROOT / "data/splits", ROOT / "data/processed/features"
PER_COHORT_TRAIN = 3000   # cohort-identity probe: balanced training subsample per cohort and fold


def source_prior(seeds: list[int], manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        sp = pd.read_csv(SPLITS / f"grouped_cv_seed{seed}.csv")
        site = manifest.loc[sp["image_id"], "source"].fillna("").to_numpy()
        keys = {"cohort": sp["cohort"].to_numpy(),
                "cohort+site": np.char.add(sp["cohort"].to_numpy().astype(str), site.astype(str))}
        y = sp["malignant"].to_numpy()
        for name, key in keys.items():
            score = np.full(len(sp), np.nan)
            for col in [c for c in sp.columns if c.startswith("inner_")]:
                tr, te = sp[col].to_numpy() >= 0, sp[col].to_numpy() == -1
                prev = pd.Series(y[tr]).groupby(key[tr]).mean()
                score[te] = pd.Series(key[te]).map(prev).fillna(y[tr].mean()).to_numpy()
            ok = ~np.isnan(score)
            within = [roc_auc_score(y[ok & (sp.cohort.to_numpy() == c)], score[ok & (sp.cohort.to_numpy() == c)])
                      for c in sp.cohort.unique()
                      if len(np.unique(score[ok & (sp.cohort.to_numpy() == c)])) > 1]
            rows.append(dict(seed=seed, source_key=name, pooled_auroc=roc_auc_score(y[ok], score[ok]),
                             ham10000_within_auroc=roc_auc_score(
                                 y[ok & (sp.cohort.to_numpy() == "ham10000")],
                                 score[ok & (sp.cohort.to_numpy() == "ham10000")]) if name != "cohort" else 0.5,
                             n_cohorts_with_variation=len(within)))
    return pd.DataFrame(rows).groupby("source_key").mean(numeric_only=True).drop(columns="seed").reset_index()


def probe_summary(models: list[str]) -> pd.DataFrame:
    rows = []
    for m in models:
        for p in sorted((RES / "grouped_cv" / m).glob("seed[0-9]/predictions.csv")):
            d = pd.read_csv(p)
            within = {c: roc_auc_score(g["y"], g["logit"]) for c, g in d.groupby("cohort") if g["y"].nunique() == 2}
            lo = pd.read_csv(RES / "loso" / m / p.parent.name / "fold_metrics.csv").query("probs == 'raw'")
            rows.append(dict(model=m, seed=p.parent.name, pooled_auroc=roc_auc_score(d["y"], d["logit"]),
                             mean_within_cohort_auroc=np.mean(list(within.values())),
                             **{f"within_{c}": v for c, v in within.items()},
                             loso_mean_auroc=lo["auroc"].mean(),
                             **{f"loso_{o}": a for o, a in zip(lo["outer"], lo["auroc"])}))
    df = pd.DataFrame(rows)
    out = df.groupby("model").mean(numeric_only=True).reindex(models).reset_index()
    out["pooled_minus_within"] = out["pooled_auroc"] - out["mean_within_cohort_auroc"]
    return out


def cohort_identity(models: list[str]) -> pd.DataFrame:
    sp = pd.read_csv(SPLITS / "grouped_cv_seed0.csv")
    y = sp["cohort"].to_numpy()
    rng = np.random.default_rng(0)
    rows = []
    for m in models:
        X = load_features(FEATS, m, sp["image_id"])
        pred = np.empty(len(y), dtype=object)
        for k in sorted(sp["outer"].unique()):
            te = sp["outer"].to_numpy() == k
            tr_idx = np.concatenate([rng.choice(np.flatnonzero(~te & (y == c)),
                                                min(PER_COHORT_TRAIN, int((~te & (y == c)).sum())), replace=False)
                                     for c in np.unique(y)])
            sc = StandardScaler().fit(X[tr_idx])
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X[tr_idx]), y[tr_idx])
            pred[te] = clf.predict(sc.transform(X[te]))
        rows.append(dict(model=m, cohort_balanced_accuracy=balanced_accuracy_score(y, pred),
                         chance=1 / len(np.unique(y))))
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(ROOT / "configs/default.yaml")
    manifest = pd.read_csv(ROOT / "data/processed/manifest.csv").set_index("image_id")
    models = cfg["negative_controls"] + cfg["models"]
    t1 = source_prior(cfg["seeds"], manifest)
    t2 = probe_summary(models)
    t3 = cohort_identity(models)
    t1.to_csv(OUT / "source_prior.csv", index=False)
    t2.to_csv(OUT / "source_controls.csv", index=False)
    t3.to_csv(OUT / "cohort_identity.csv", index=False)
    pd.set_option("display.width", 220)
    print("Source prior (score = training-fold malignant rate of the image's source)\n", t1.round(3).to_string(index=False))
    print("\nNegative controls vs models (mean over seeds)\n", t2.round(3).to_string(index=False))
    print("\nCohort identifiability (balanced accuracy)\n", t3.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
