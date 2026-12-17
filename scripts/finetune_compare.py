"""D-030: do the linear-probe conclusions hold under end-to-end fine-tuning?

  python scripts/finetune_compare.py

Compares results/finetune/<m>/seed0 (fine-tuned, LOSO) with the seed-0 linear probe of the same backbone and
with the seed-0 handcrafted baseline (results/loso/...). All on the same held-out images.

In-domain AUROC for a held-out unit = mean over its training cohorts of AUROC on inner fold 0 (the fine-tuned
model's validation set; for the probes the inner out-of-fold logits of the same rows), so both use the same rows.
external_drop = in-domain - held-out AUROC, averaged over the 6 held-out cohorts.

Pre-specified checks (D-030, fixed before any full fine-tuning run). For each fine-tuned model:
  drop        mean external drop > 0
  baseline    mean held-out AUROC minus baseline has the same sign as for the probe
  skin_tone   AUROC on Fitzpatrick V-VI < I-II (DDI + Fitzpatrick17k held-out predictions, point estimate)
  calibration calibrated ECE > 0.10 in at least one held-out cohort
  threshold   specificity at the locked threshold misses 0.80 by > 0.05 in at least 3 of 6 held-out cohorts
Fine-tuned minus probe differences get 95 % cluster-bootstrap CIs (2,000 draws of split groups within cohort);
these are descriptive.

Writes results/summary/finetune_cohorts.csv, finetune_summary.csv, finetune_checks.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skinbench.evaluate.metrics import ece, fast_auroc  # noqa: E402
from skinbench.stats.equity import cluster_members, resample  # noqa: E402

RES, OUT = ROOT / "results", ROOT / "results" / "summary"
BASELINE = "logreg_frozen_features"
MODELS = ["resnet50", "vit_base_patch16_224"]
TEST_ONLY = ["ddi", "fitzpatrick17k"]
ALL = "all_training_cohorts"
N_BOOT = 2000


def unit_of(cohort: str) -> str:
    return ALL if cohort in TEST_ONLY else cohort


def in_domain(splits: pd.DataFrame, val: pd.DataFrame) -> dict[str, float]:
    """unit -> mean over training cohorts of AUROC on inner-fold-0 rows."""
    out = {}
    for u, g in val.groupby("outer"):
        out[u] = float(np.mean([fast_auroc(h["y"], h["logit"]) for _, h in g.groupby("cohort")]))
    return out


def probe_val(model: str, splits: pd.DataFrame) -> pd.DataFrame:
    """Probe inner OOF logits restricted to inner fold 0, in the fine-tune val format (outer = unit)."""
    oof = pd.read_csv(RES / "loso" / model / "seed0" / "oof.csv")
    rows = []
    for c in sorted(splits["cohort"].unique()):
        g = oof[oof["outer"].astype(str) == c]
        f0 = set(splits.loc[splits[f"inner_{c}"] == 0, "image_id"])
        g = g[g["image_id"].isin(f0)].merge(splits[["image_id", "cohort"]], on="image_id")
        rows.append(g.assign(outer=unit_of(c)))
    v = pd.concat(rows).drop_duplicates(["outer", "image_id"])
    return v


def heldout(pred: pd.DataFrame) -> pd.DataFrame:
    return pred[pred["outer"].astype(str) == pred["cohort"]].set_index("image_id")


def main() -> None:
    splits = pd.read_csv(ROOT / "data" / "splits" / "loso_seed0.csv")
    runs = {}
    for m in MODELS:
        f = RES / "finetune" / m / "seed0"
        if not (f / "predictions.csv").exists():
            print(f"missing: {f.relative_to(ROOT)}")
            continue
        runs[f"{m}_ft"] = (heldout(pd.read_csv(f / "predictions.csv")), pd.read_csv(f / "val.csv"))
        runs[m] = (heldout(pd.read_csv(RES / "loso" / m / "seed0" / "predictions.csv")), probe_val(m, splits))
    runs[BASELINE] = (heldout(pd.read_csv(RES / "loso" / BASELINE / "seed0" / "predictions.csv")),
                      probe_val(BASELINE, splits))
    if len(runs) == 1:
        return

    ids = runs[BASELINE][0].index
    ref = splits.set_index("image_id").loc[ids]
    y, coh = ref["malignant"].to_numpy(), ref["cohort"].to_numpy()
    cohorts = sorted(np.unique(coh))
    fst = runs[BASELINE][0].loc[ids, "fst_group"].to_numpy() if "fst_group" in runs[BASELINE][0] else None

    rows, summ, checks = [], [], []
    for name, (pred, val) in runs.items():
        p = pred.loc[ids]
        ind = in_domain(splits, val)
        for c in cohorts:
            g = p[p["cohort"] == c]
            rows.append(dict(run=name, cohort=c, n=len(g), auroc=fast_auroc(g["y"], g["logit"]),
                             in_domain=ind[unit_of(c)], ece_cal=ece(g["y"].to_numpy(), g["prob_cal"].to_numpy()),
                             specificity=float(1 - g.loc[g["y"] == 0, "pred_locked"].mean()),
                             sensitivity=float(g.loc[g["y"] == 1, "pred_locked"].mean())))
    cdf = pd.DataFrame(rows)
    cdf["external_drop"] = cdf["in_domain"] - cdf["auroc"]

    # cluster bootstrap of mean held-out AUROC
    members = cluster_members(ref["group"].to_numpy(), coh)
    rng = np.random.default_rng(0)
    draws = [np.arange(len(ids))] + [resample(members, rng) for _ in range(N_BOOT)]
    Z = {n: r[0].loc[ids, "logit"].to_numpy() for n, r in runs.items()}

    def mean_auc(z: np.ndarray, i: np.ndarray) -> float:
        return float(np.mean([fast_auroc(y[i][coh[i] == c], z[i][coh[i] == c]) for c in cohorts]))
    B = {n: np.array([mean_auc(z, i) for i in draws]) for n, z in Z.items()}

    def fst_gap(name: str) -> float:
        p = runs[name][0].loc[ids]
        g = p[p["cohort"].isin(TEST_ONLY)]
        a = lambda s: fast_auroc(g.loc[g["fst_group"] == s, "y"], g.loc[g["fst_group"] == s, "logit"])
        return a("V-VI") - a("I-II")

    for m in MODELS:
        if f"{m}_ft" not in runs:
            continue
        ft = cdf[cdf.run == f"{m}_ft"]
        pr = cdf[cdf.run == m]
        d = B[f"{m}_ft"] - B[m]
        lo, hi = np.percentile(d[1:], [2.5, 97.5])
        summ.append(dict(model=m, ft_loso_auroc=B[f"{m}_ft"][0], probe_loso_auroc=B[m][0], ft_minus_probe=d[0],
                         ci_low=lo, ci_high=hi, ft_drop=ft["external_drop"].mean(), probe_drop=pr["external_drop"].mean(),
                         ft_minus_baseline=B[f"{m}_ft"][0] - B[BASELINE][0], probe_minus_baseline=B[m][0] - B[BASELINE][0],
                         ft_fst_gap=fst_gap(f"{m}_ft"), probe_fst_gap=fst_gap(m)))
        s = summ[-1]
        checks += [
            dict(model=m, check="drop", value=s["ft_drop"], holds=s["ft_drop"] > 0),
            dict(model=m, check="baseline", value=s["ft_minus_baseline"],
                 holds=np.sign(s["ft_minus_baseline"]) == np.sign(s["probe_minus_baseline"])),
            dict(model=m, check="skin_tone", value=s["ft_fst_gap"], holds=s["ft_fst_gap"] < 0),
            dict(model=m, check="calibration", value=ft["ece_cal"].max(), holds=ft["ece_cal"].max() > 0.10),
            dict(model=m, check="threshold", value=int(((ft["specificity"] - 0.80).abs() > 0.05).sum()),
                 holds=((ft["specificity"] - 0.80).abs() > 0.05).sum() >= 3),
        ]
    OUT.mkdir(parents=True, exist_ok=True)
    cdf.to_csv(OUT / "finetune_cohorts.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / "finetune_summary.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "finetune_checks.csv", index=False)
    pd.set_option("display.width", 220)
    print(cdf.round(3).to_string(index=False))
    print(pd.DataFrame(summ).round(4).to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))


if __name__ == "__main__":
    main()
