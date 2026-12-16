"""D-002 / D-028: does labelling actinic keratosis change the conclusions?

  python scripts/ak_compare.py

Compares the primary runs (AK excluded; seeds 0-2) with the sensitivity runs (configs/ak_malignant.yaml,
configs/ak_benign.yaml; seed 0) for every model, on the protocol's primary metric (D-019: mean within-cohort
AUROC over held-out cohorts) and on in-domain AUROC and the external drop (H1).

Two evaluation sets per policy run:
  all      every test image under that policy's labels (AK included)
  non_ak   only images of the primary manifest, so training is the only thing that differs

Pre-specified robustness rule (D-028, fixed before the AK results existed): a conclusion is robust to the AK
policy if, for every model, |policy - primary seed 0| <= max(0.02, 2 x SD over the 3 primary seeds) for each
metric, and the sign of every model-minus-baseline difference in mean LOSO AUROC is unchanged.

Writes
  results/summary/ak_sensitivity.csv          model x policy x eval set x metric: value, primary seed 0, primary mean/SD,
                                              delta, tolerance, robust
  results/summary/ak_sensitivity_cohorts.csv  model x policy x eval set x setting x cohort: AUROC, n, malignant n
  results/summary/ak_vs_baseline.csv          model x policy x eval set: mean LOSO AUROC minus baseline, sign agreement
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skinbench.evaluate.metrics import fast_auroc  # noqa: E402
from skinbench.utils.config import load_yaml  # noqa: E402

RES = ROOT / "results"
OUT = RES / "summary"
BASELINE = "logreg_frozen_features"
POLICIES = ["malignant", "benign"]
MATCHED = ["bcn20000", "ham10000", "isic2020", "pad_ufes_20"]
TOL_FLOOR = 0.02


def cohort_aurocs(run: Path, keep: set[str] | None) -> list[dict]:
    """Per-cohort AUROC: LOSO = held-out cohort's own predictions; in-domain = pooled grouped-CV test per cohort."""
    rows = []
    for design, setting in [("loso", "external"), ("grouped_cv", "in_domain")]:
        p = pd.read_csv(run.parent.parent.parent / design / run.parent.name / run.name / "predictions.csv")
        if setting == "external":
            p = p[p["outer"].astype(str) == p["cohort"]]
        if keep is not None:
            p = p[p["image_id"].isin(keep)]
        for c, g in p.groupby("cohort"):
            rows.append(dict(setting=setting, cohort=c, n=len(g), n_malignant=int(g["y"].sum()),
                             auroc=fast_auroc(g["y"].to_numpy(), g["logit"].to_numpy())))
    return rows


def summarise(rows: pd.DataFrame) -> dict[str, float]:
    ext = rows[rows.setting == "external"].set_index("cohort")["auroc"]
    ind = rows[rows.setting == "in_domain"].set_index("cohort")["auroc"]
    return {"loso_mean_auroc": ext.mean(), "in_domain_mean_auroc": ind.loc[MATCHED].mean(),
            "external_drop": (ind.loc[MATCHED] - ext.loc[MATCHED]).mean()}


def main() -> None:
    cfg = load_yaml(ROOT / "configs" / "default.yaml")
    models, seeds = cfg["models"], cfg["seeds"]
    primary_ids = set(pd.read_csv(ROOT / "data/processed/manifest.csv", usecols=["image_id"])["image_id"])

    cohort_rows, summ = [], {}
    for m in models:
        for s in seeds:   # results/<design>/<model>/seed<s>
            r = pd.DataFrame(cohort_aurocs(RES / "loso" / m / f"seed{s}", None))
            summ[(m, "excluded", "all", s)] = summarise(r)
            if s == 0:
                cohort_rows += [dict(model=m, policy="excluded", eval_set="all", **x) for x in r.to_dict("records")]
        for pol in POLICIES:
            run = RES / f"ak_{pol}" / "loso" / m / "seed0"
            if not (run / "predictions.csv").exists() or not (
                    RES / f"ak_{pol}" / "grouped_cv" / m / "seed0" / "predictions.csv").exists():
                print(f"missing: ak_{pol} {m}")
                continue
            for ev, keep in [("all", None), ("non_ak", primary_ids)]:
                r = pd.DataFrame(cohort_aurocs(run, keep))
                summ[(m, pol, ev, 0)] = summarise(r)
                cohort_rows += [dict(model=m, policy=pol, eval_set=ev, **x) for x in r.to_dict("records")]

    out = []
    for (m, pol, ev, s), v in summ.items():
        if pol == "excluded":
            continue
        prim = pd.DataFrame([summ[(m, "excluded", "all", k)] for k in seeds])
        for metric, val in v.items():
            sd = prim[metric].std(ddof=1)
            tol = max(TOL_FLOOR, 2 * sd)
            delta = val - prim[metric].iloc[0]
            out.append(dict(model=m, policy=pol, eval_set=ev, metric=metric, value=val, primary_seed0=prim[metric].iloc[0],
                            primary_mean=prim[metric].mean(), primary_sd=sd, delta=delta, tolerance=tol,
                            robust=abs(delta) <= tol))
    out = pd.DataFrame(out)

    vb = []
    for pol in POLICIES:
        for ev in ["all", "non_ak"]:
            if (BASELINE, pol, ev, 0) not in summ:
                continue
            for m in models:
                if m == BASELINE or (m, pol, ev, 0) not in summ:
                    continue
                d_pol = summ[(m, pol, ev, 0)]["loso_mean_auroc"] - summ[(BASELINE, pol, ev, 0)]["loso_mean_auroc"]
                d_pri = summ[(m, "excluded", "all", 0)]["loso_mean_auroc"] - summ[(BASELINE, "excluded", "all", 0)]["loso_mean_auroc"]
                vb.append(dict(model=m, policy=pol, eval_set=ev, diff_vs_baseline=d_pol, primary_diff_vs_baseline=d_pri,
                               same_sign=np.sign(d_pol) == np.sign(d_pri)))
    vb = pd.DataFrame(vb)

    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "ak_sensitivity.csv", index=False)
    pd.DataFrame(cohort_rows).to_csv(OUT / "ak_sensitivity_cohorts.csv", index=False)
    vb.to_csv(OUT / "ak_vs_baseline.csv", index=False)
    pd.set_option("display.width", 220)
    if len(out):
        print(out.round(4).to_string(index=False))
        print(vb.round(4).to_string(index=False))
        print("robust overall:", bool(out.robust.all() and (vb.same_sign.all() if len(vb) else True)))


if __name__ == "__main__":
    main()
