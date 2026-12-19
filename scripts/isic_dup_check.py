"""D-027: could look-alike ISIC 2020 images filed under different patients leak across grouped-CV folds?

  python scripts/isic_dup_check.py

Candidates: different-patient ISIC 2020 pairs at cosine >= 0.95 (data/audit/embedding_candidates.csv). The visual
review of 200 of them is data/audit/isic_within_review.csv (made once by hand; not rebuilt here).
  impact:  grouped CV, drop every image whose candidate partner sat in another outer fold -> AUROC change
  control: the same "drop every flagged image" on LOSO ISIC 2020 predictions, where leakage is impossible, so the
           change there is case mix, not leakage
Outputs: results/summary/isic_within_dup_impact.csv, isic_within_dup_control.csv
"""
from __future__ import annotations

import pandas as pd

from skinbench.evaluate.metrics import fast_auroc
from skinbench.utils.config import load_yaml, resolve

MODELS = ["resnet50", "efficientnetv2_rw_s", "vit_base_patch16_224", "swin_base_patch4_window7_224",
          "logreg_frozen_features"]
SEEDS = [0, 1, 2]


def main() -> None:
    cfg = load_yaml("configs/default.yaml")
    res, out = resolve(cfg["paths"]["results"]), resolve(cfg["paths"]["results"]) / "summary"
    c = pd.read_csv(resolve("data/audit") / "embedding_candidates.csv")
    d = c[(c.scope == "within") & (c.cohort_a == "isic2020") & ~c.same_group]
    both = pd.concat([d[["image_a", "image_b"]],
                      d.rename(columns={"image_a": "image_b", "image_b": "image_a"})[["image_a", "image_b"]]])
    flag = set(d.image_a) | set(d.image_b)
    impact, control = [], []
    for m in MODELS:
        for s in SEEDS:
            g = pd.read_csv(res / "grouped_cv" / m / f"seed{s}" / "predictions.csv")
            g = g[g.cohort == "isic2020"]
            fold = g.set_index("image_id").outer
            a = both[both.image_a.isin(fold.index) & both.image_b.isin(fold.index)]
            drop = set(a[fold.loc[a.image_a].to_numpy() != fold.loc[a.image_b].to_numpy()].image_a)
            keep = ~g.image_id.isin(drop)
            impact.append(dict(model=m, seed=s, n=len(g), dropped=len(drop), dropped_malignant=int(g[~keep].y.sum()),
                               auroc_all=fast_auroc(g.y.values, g.logit.values),
                               auroc_clean=fast_auroc(g[keep].y.values, g[keep].logit.values)))
            p = pd.read_csv(res / "loso" / m / f"seed{s}" / "predictions.csv")
            p = p[(p.outer == "isic2020") & (p.cohort == "isic2020")]
            for name, q in (("loso_control", p), ("grouped_cv_anyflag", g)):
                k = ~q.image_id.isin(flag)
                control.append(dict(model=m, seed=s, setting=name, dropped=int((~k).sum()), dropped_mal=int(q[~k].y.sum()),
                                    diff=fast_auroc(q[k].y.values, q[k].logit.values) - fast_auroc(q.y.values, q.logit.values)))
    x = pd.DataFrame(impact)
    x["diff"] = x.auroc_clean - x.auroc_all
    x.to_csv(out / "isic_within_dup_impact.csv", index=False)
    pd.DataFrame(control).to_csv(out / "isic_within_dup_control.csv", index=False)
    print(x.groupby("model")[["dropped", "dropped_malignant", "diff"]].mean().round(4))


if __name__ == "__main__":
    main()
