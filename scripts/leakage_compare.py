"""D-029 / E1 / H1 part 1: how much do leaky splits inflate in-domain performance?

  python scripts/leakage_compare.py

Pooled nested CV is rerun with everything frozen except the split unit (configs/leaky_{group,image}.yaml):
  cleaned  the protocol: duplicate-merged patient/lesion groups      results/grouped_cv/
  group    patient/lesion groups, no duplicate merging              results/leaky_group/grouped_cv/
  image    random image-level split (every image its own group)     results/leaky_image/grouped_cv/

Every image is an outer-test image exactly once per design, so the designs are compared on the same images.

Pre-specified analysis (D-029, fixed before any leaky-split result existed):
  outcome    in-domain mean within-cohort AUROC over the 4 training cohorts (D-019); pooled AUROC alongside
  contrasts  image - cleaned (primary), group - cleaned (duplicate merging alone); seeds 0-2 averaged
  CI         paired cluster bootstrap, 2,000 draws: audited split groups resampled within cohort, the same draws
             for every model, design and seed
  test       two-sided bootstrap p, Holm over the 5 models within each contrast
  H1 part 1  supported if image - cleaned > 0 with Holm p < 0.05 for all 4 deep models

Writes
  results/summary/leakage_splits.csv         model x contrast: delta (mean within-cohort and pooled), CI, p, p_holm
  results/summary/leakage_splits_cohort.csv  model x design x cohort: AUROC (seed mean), delta vs cleaned, CI
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skinbench.evaluate.metrics import fast_auroc  # noqa: E402
from skinbench.stats.equity import boot_p, cluster_members, resample  # noqa: E402
from skinbench.utils.config import load_yaml  # noqa: E402

RES = ROOT / "results"
OUT = RES / "summary"
DESIGNS = {"cleaned": RES / "grouped_cv", "group": RES / "leaky_group" / "grouped_cv",
           "image": RES / "leaky_image" / "grouped_cv"}
CONTRASTS = [("image", "cleaned"), ("group", "cleaned")]
BASELINE = "logreg_frozen_features"
N_BOOT = 2000


def load(models: list[str], seeds: list[int]) -> tuple[pd.DataFrame, dict[tuple, np.ndarray]]:
    """Image table (image_id, cohort, y, audited group) and logits per (design, model, seed) in that row order."""
    ref = pd.read_csv(ROOT / "data" / "splits" / f"grouped_cv_seed{seeds[0]}.csv")[
        ["image_id", "cohort", "malignant", "group"]].rename(columns={"malignant": "y"})
    ref = ref.sort_values("image_id").reset_index(drop=True)
    logits = {}
    for d, root in DESIGNS.items():
        for m in models:
            for s in seeds:
                f = root / m / f"seed{s}" / "predictions.csv"
                if not f.exists():
                    print(f"missing: {f.relative_to(ROOT)}")
                    continue
                p = pd.read_csv(f).set_index("image_id")
                if len(p) != len(ref) or not p.index.is_unique:
                    raise SystemExit(f"{f}: {len(p)} rows, expected {len(ref)} unique images")
                p = p.loc[ref["image_id"]]
                if not (p["y"].to_numpy() == ref["y"].to_numpy()).all():
                    raise SystemExit(f"{f}: labels differ from the primary split")
                logits[(d, m, s)] = p["logit"].to_numpy()
    return ref, logits


def scores(idx: np.ndarray, y: np.ndarray, coh: np.ndarray, z: np.ndarray, cohorts: list[str]) -> np.ndarray:
    """[AUROC per cohort..., mean within-cohort, pooled] on the rows idx."""
    yy, cc, zz = y[idx], coh[idx], z[idx]
    per = [fast_auroc(yy[cc == c], zz[cc == c]) for c in cohorts]
    return np.array(per + [float(np.mean(per)), fast_auroc(yy, zz)])


def main() -> None:
    cfg = load_yaml(ROOT / "configs" / "default.yaml")
    models, seeds = cfg["models"], cfg["seeds"]
    ref, logits = load(models, seeds)
    y, coh = ref["y"].to_numpy(), ref["cohort"].to_numpy()
    cohorts = sorted(ref["cohort"].unique())
    names = cohorts + ["mean_within", "pooled"]
    members = cluster_members(ref["group"].to_numpy(), coh)
    rng = np.random.default_rng(0)
    draws = [np.arange(len(ref))] + [resample(members, rng) for _ in range(N_BOOT)]

    # seed-mean score per (design, model): shape (1 + N_BOOT, len(names)); draw 0 = point estimate
    S: dict[tuple, np.ndarray] = {}
    for d in DESIGNS:
        for m in models:
            got = [logits[(d, m, s)] for s in seeds if (d, m, s) in logits]
            if len(got) < len(seeds):
                continue
            S[(d, m)] = np.mean([[scores(i, y, coh, z, cohorts) for i in draws] for z in got], axis=0)
        print(f"bootstrapped {d}")

    rows, crows = [], []
    for a, b in CONTRASTS:
        block = []
        for m in models:
            if (a, m) not in S or (b, m) not in S:
                continue
            D = S[(a, m)] - S[(b, m)]
            for j, n in enumerate(names):
                lo, hi = np.nanpercentile(D[1:, j], [2.5, 97.5])
                r = dict(model=m, contrast=f"{a}-{b}", metric=n, delta=D[0, j], ci_low=lo, ci_high=hi,
                         p=boot_p(D[1:, j]), value=S[(a, m)][0, j], reference=S[(b, m)][0, j])
                (block if n in ("mean_within", "pooled") else crows).append(r)
        if block:
            bd = pd.DataFrame(block)
            for n, g in bd.groupby("metric"):
                bd.loc[g.index, "p_holm"] = multipletests(g["p"], method="holm")[1]
            rows.append(bd)
    res = pd.concat(rows).sort_values(["contrast", "metric", "model"])
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "leakage_splits.csv", index=False)
    pd.DataFrame(crows).to_csv(OUT / "leakage_splits_cohort.csv", index=False)

    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    prim = res[(res.contrast == "image-cleaned") & (res.metric == "mean_within") & (res.model != BASELINE)]
    if len(prim) == 4:
        ok = bool(((prim["delta"] > 0) & (prim["p_holm"] < 0.05)).all())
        print(f"H1 part 1 (pre-specified rule): {'supported' if ok else 'not supported'}")


if __name__ == "__main__":
    main()
