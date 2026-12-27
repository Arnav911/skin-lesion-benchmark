"""Analyses added for the pre-submission review (December 2026). All are post hoc and descriptive; none refits a
model. Every input is a saved output of the frozen protocol.

    python scripts/revision_analyses.py

Writes (results/summary/)
  loss_curves_probe.csv      per-epoch inner-fold train and validation loss of the linear heads at the selected
                             weight decay (seed 0, every LOSO unit), mean over the 3 inner folds
  loss_curves_finetune.csv   per-epoch inner-fold train and validation loss of fine-tuned ResNet-50 / ViT-B/16
  percohort_threshold.csv    in-domain specificity/sensitivity per cohort when the threshold is locked separately
                             for each cohort on that cohort's inner out-of-fold predictions, beside the protocol's
                             single pooled threshold (target specificity 0.80; 3 seeds)
  h2_rho_ci.csv              approximate 95% CI for each H2 Spearman rho (Fisher z, Bonett-Wright variance)
  xai_ins_del.csv            insertion and deletion AUC scored separately, each as excess over the random map
                             (insertion: method - random; deletion: random - method; > 0 is better), cohort-weighted
                             means with 95% bootstrap CIs; and Grad-CAM in-domain -> held-out loss of each component
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skinbench.evaluate.metrics import at_threshold, lock_threshold  # noqa: E402

R = ROOT / "results"
S = R / "summary"
MODELS = ["resnet50", "efficientnetv2_rw_s", "vit_base_patch16_224", "swin_base_patch4_window7_224",
          "logreg_frozen_features"]
DEEP = MODELS[:4]
TRAIN = ["bcn20000", "ham10000", "isic2020", "pad_ufes_20"]
UNITS = TRAIN + ["ddi"]  # ddi and fitzpatrick17k share one training pool (all four training cohorts)
FT_UNIT = {"bcn20000": "bcn20000", "ham10000": "ham10000", "isic2020": "isic2020", "pad_ufes_20": "pad_ufes_20",
           "ddi": "all_training_cohorts"}
RNG = np.random.default_rng(20261227)


# ------------------------------------------------------------------------------------------- loss curves
def probe_curves() -> pd.DataFrame:
    rows = []
    for m in MODELS:
        d = R / "loso" / m / "seed0"
        sel = pd.read_csv(d / "selection.csv")
        cur = pd.read_csv(d / "curves.csv")
        for u in UNITS:
            s = sel[sel["outer"] == u]
            wd = s.groupby("weight_decay")["val_loss"].mean().idxmin()  # protocol rule (D-017): mean inner val loss
            c = cur[(cur["outer"] == u) & cur["phase"].str.startswith("inner") & np.isclose(cur["weight_decay"], wd)]
            piv = c.pivot_table(index="epoch", columns="partition", values="loss", aggfunc="mean")
            nf = c[c["partition"] == "val"].groupby("epoch")["phase"].nunique()
            best = s[np.isclose(s["weight_decay"], wd)]["best_epoch"]
            for ep, r in piv.iterrows():
                rows.append(dict(model=m, unit=u, weight_decay=wd, epoch=int(ep), train_loss=r.get("train"),
                                 val_loss=r.get("val"), n_folds=int(nf.get(ep, 0)),
                                 best_epoch_median=float(best.median())))
    return pd.DataFrame(rows)


def finetune_curves() -> pd.DataFrame:
    rows = []
    for m in ["resnet50", "vit_base_patch16_224"]:
        d = R / "finetune_nested" / m / "seed0"
        for u, fu in FT_UNIT.items():
            for k in range(3):
                c = pd.read_csv(d / f"unit_{fu}.inner{k}.curves.csv")
                for _, r in c.iterrows():
                    rows.append(dict(model=m, unit=u, inner=k, epoch=int(r["epoch"]), train_loss=r["train_loss"],
                                     val_loss=r["val_loss"], val_auroc=r["val_auroc"]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- per-cohort threshold
def percohort_threshold(target: float = 0.80) -> pd.DataFrame:
    rows = []
    for m in MODELS:
        for seed in range(3):
            d = R / "grouped_cv" / m / f"seed{seed}"
            oof = pd.read_csv(d / "oof.csv")
            oof["cohort"] = oof["image_id"].str.split(":").str[0]
            pred = pd.read_csv(d / "predictions.csv")
            out = []
            for k, te in pred.groupby("outer"):
                tr = oof[oof["outer"] == k]
                te = te.copy()
                te["pred_cohort"] = 0
                for c in TRAIN:
                    t = lock_threshold(tr.loc[tr["cohort"] == c, "y"].to_numpy(),
                                       tr.loc[tr["cohort"] == c, "logit"].to_numpy(), target)
                    msk = te["cohort"] == c
                    te.loc[msk, "pred_cohort"] = (te.loc[msk, "logit"] >= t).astype(int)
                out.append(te)
            te = pd.concat(out)
            for c in TRAIN:
                x = te[te["cohort"] == c]
                y = x["y"].to_numpy()
                for rule, col in (("pooled", "pred_locked"), ("per_cohort", "pred_cohort")):
                    r = at_threshold(y, x[col].to_numpy().astype(float), 0.5)
                    rows.append(dict(model=m, seed=seed, cohort=c, rule=rule, specificity=r["specificity"],
                                     sensitivity=r["sensitivity"]))
    d = pd.DataFrame(rows)
    g = d.groupby(["model", "cohort", "rule"])[["specificity", "sensitivity"]].mean().reset_index()
    g["abs_dev"] = (g["specificity"] - target).abs()
    return g


# ------------------------------------------------------------------------------------------- H2 rho CI
def h2_ci() -> pd.DataFrame:
    h = pd.read_csv(S / "h2_test.csv")
    n = h["n_points"]
    z = np.arctanh(h["rho_within_cohort"].clip(-0.999, 0.999))
    se = np.sqrt((1 + h["rho_within_cohort"] ** 2 / 2) / (n - 3))
    h["rho_lo"], h["rho_hi"] = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    return h


# ------------------------------------------------------------------------------------------- insertion / deletion
def xai_ins_del(draws: int = 2000) -> pd.DataFrame:
    rows = []
    for m in DEEP:
        sc = pd.read_csv(R / "xai" / m / "scores.csv")
        sc["cohort"] = sc["image_id"].str.split(":").str[0]
        base = sc[sc["method"] == "random"].set_index(["setting", "image_id"])[["insertion_auc", "deletion_auc"]]
        for meth in sorted(set(sc["method"]) - {"random", "integrated_gradients_blur"}):
            x = sc[sc["method"] == meth].set_index(["setting", "image_id"])
            x = x.join(base, rsuffix="_rand")
            x["ins_ex"] = x["insertion_auc"] - x["insertion_auc_rand"]
            x["del_ex"] = x["deletion_auc_rand"] - x["deletion_auc"]
            x = x.reset_index()
            for setting, coh in (("external", TRAIN + ["ddi", "fitzpatrick17k"]), ("in_domain", TRAIN),
                                 ("external_matched", TRAIN)):
                st = "external" if setting.startswith("external") else setting
                xs = x[(x["setting"] == st) & x["cohort"].isin(coh)]
                strata = [g for _, g in xs.groupby(["cohort", "y"])]
                cw = xs.groupby("cohort").size()

                def stat(parts):
                    df = pd.concat(parts)
                    return np.array([df.groupby("cohort")[c].mean().mean() for c in
                                     ("insertion_auc", "deletion_auc", "insertion_auc_rand", "deletion_auc_rand",
                                      "ins_ex", "del_ex")])

                obs = stat(strata)
                bs = np.array([stat([g.sample(len(g), replace=True, random_state=int(RNG.integers(1e9)))
                                     for g in strata]) for _ in range(draws)])
                lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
                rows.append(dict(model=m, method=meth, setting=setting, n=len(xs), n_cohorts=len(cw),
                                 insertion=obs[0], deletion=obs[1], insertion_random=obs[2], deletion_random=obs[3],
                                 ins_excess=obs[4], ins_lo=lo[4], ins_hi=hi[4],
                                 del_excess=obs[5], del_lo=lo[5], del_hi=hi[5]))
    return pd.DataFrame(rows)


def main() -> None:
    probe_curves().to_csv(S / "loss_curves_probe.csv", index=False)
    finetune_curves().to_csv(S / "loss_curves_finetune.csv", index=False)
    pc = percohort_threshold()
    pc.to_csv(S / "percohort_threshold.csv", index=False)
    print(pc.pivot_table(index="model", columns=["rule", "cohort"], values="specificity").round(2).to_string())
    print(pc.groupby(["model", "rule"])["abs_dev"].mean().unstack().round(3))
    h = h2_ci()
    h.to_csv(S / "h2_rho_ci.csv", index=False)
    print(h[["outcome", "predictor", "rho_within_cohort", "rho_lo", "rho_hi"]].round(2).to_string())
    x = xai_ins_del()
    x.to_csv(S / "xai_ins_del.csv", index=False)
    print(x.round(3).to_string())


if __name__ == "__main__":
    main()
