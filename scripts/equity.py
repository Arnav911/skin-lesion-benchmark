"""E5 equity: performance by Fitzpatrick skin type on held-out cohorts (D-023).

  python scripts/equity.py

Uses the LOSO predictions of each cohort that carries skin type when it is the held-out cohort: DDI and
Fitzpatrick17k (primary; groups I-II, III-IV, V-VI) and PAD-UFES-20 (secondary; only 8 V-VI images, so
III-IV vs I-II only). Unknown skin type is excluded. Probabilities are the inner-fold temperature-scaled
`prob_cal`; sensitivity/specificity use the threshold locked on inner validation. Nothing is refitted per group.

Case sets: `all` (primary) and `in_scope` (sensitivity): benign cases plus only the malignant diagnoses the
training cohorts contain (melanoma, BCC, SCC). DDI's V-VI malignant cases are mostly mycosis fungoides, so
`all` mixes skin type with diagnosis mix.

Point estimates are averaged over seeds. 95% CIs: 2,000 cluster-bootstrap draws resampling split groups within
each skin-type group (sizes fixed), the same draw for every model and seed, so model contrasts are paired.

Writes
  results/summary/equity_strata.csv   case set x model x cohort x FST group: n, malignant n, melanoma share of malignant,
                                      AUROC / sensitivity / specificity / ECE with CI
  results/summary/equity_gaps.csv     model x cohort (+ DDI/Fitz17k mean) x contrast x metric: gap with CI and
                                      bootstrap p; did = gap minus the handcrafted baseline's gap. Primary
                                      (pre-specified): AUROC, V-VI minus I-II, DDI/Fitz17k mean; Holm over models
  results/figures/equity_fst.png      AUROC and locked-threshold sensitivity by skin type
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skinbench.stats.equity import (FST_ORDER, STRATUM_METRICS, boot_p, cluster_members,  # noqa: E402
                                    in_scope_malignant, resample, stratum_metrics)
from skinbench.utils.config import load_yaml  # noqa: E402

RES = ROOT / "results"
OUT, FIG = RES / "summary", RES / "figures"
BASELINE = "logreg_frozen_features"
N_BOOT = 2000
PRIMARY_COHORTS = ["ddi", "fitzpatrick17k"]
COHORTS = {"ddi": FST_ORDER, "fitzpatrick17k": FST_ORDER, "pad_ufes_20": ["I-II", "III-IV"]}
CONTRASTS = [("V-VI", "I-II"), ("III-IV", "I-II")]
SHORT = {"resnet50": "ResNet-50", "efficientnetv2_rw_s": "EfficientNetV2-S", "vit_base_patch16_224": "ViT-B/16",
         "swin_base_patch4_window7_224": "Swin-B", "logreg_frozen_features": "Handcrafted LR"}
FST_COLOR = {"I-II": "#e3a15d", "III-IV": "#b0601c", "V-VI": "#5c2f0b"}  # one hue, light -> dark (ordinal)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def fine_diagnosis(manifest: pd.DataFrame) -> pd.Series:
    """Most specific diagnosis per image: the manifest's, except Fitzpatrick17k, whose manifest keeps only the
    three-partition label; its fine `label` comes from the release CSV (keyed by md5)."""
    dx = manifest["diagnosis"].astype(str).copy()
    fz = pd.read_csv(ROOT / "data/raw/fitzpatrick17k/fitzpatrick17k.csv", usecols=["md5hash", "label"])
    fz.index = "fitzpatrick17k:" + fz["md5hash"]
    hit = dx.index.intersection(fz.index)
    dx.loc[hit] = fz.loc[hit, "label"].to_numpy()
    return dx


def load(models: list[str], seeds: list[int], cohort: str, dx: pd.Series,
         case_set: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames = []
    for m in models:
        for s in seeds:
            p = pd.read_csv(RES / "loso" / m / f"seed{s}" / "predictions.csv")
            frames.append(p[(p["outer"] == cohort) & (p["cohort"] == cohort)].assign(model=m, seed=s))
    d = pd.concat(frames)
    d = d[d["fst_group"].isin(COHORTS[cohort])]
    if case_set == "in_scope":  # sensitivity analysis: drop malignant diagnoses no training cohort contains
        d = d[(d["y"] == 0) | d["image_id"].map(dx).map(in_scope_malignant)]
    prob = d.pivot_table(index="image_id", columns=["model", "seed"], values="prob_cal")
    pred = d.pivot_table(index="image_id", columns=["model", "seed"], values="pred_locked")
    info = d.drop_duplicates("image_id").set_index("image_id").loc[prob.index, ["y", "fst_group", "melanoma"]]
    split = pd.read_csv(ROOT / "data/splits/loso_seed0.csv", usecols=["image_id", "group"]).set_index("image_id")
    info["group"] = split.loc[prob.index, "group"].to_numpy()
    return prob, pred, info


def all_metrics(prob, pred, info, idx, models, seeds, strata) -> dict:
    """{(model, fst): {metric: seed-averaged value}} on rows idx."""
    y, fst = info["y"].to_numpy()[idx], info["fst_group"].to_numpy()[idx]
    out = {}
    for m in models:
        for g in strata:
            k = fst == g
            per_seed = [stratum_metrics(y[k], prob[(m, s)].to_numpy()[idx][k], pred[(m, s)].to_numpy()[idx][k])
                        for s in seeds]
            out[(m, g)] = {met: float(np.nanmean([r[met] for r in per_seed])) if any(
                np.isfinite(r[met]) for r in per_seed) else np.nan for met in STRATUM_METRICS}
    return out


def analyse(models, seeds, dx: pd.Series, case_set: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    strata_rows, gap_boot, gap_point = [], {}, {}
    rng = np.random.default_rng(0)
    for cohort, strata in COHORTS.items():
        prob, pred, info = load(models, seeds, cohort, dx, case_set)
        full = np.arange(len(info))
        point = all_metrics(prob, pred, info, full, models, seeds, strata)
        members = cluster_members(info["group"].to_numpy(), info["fst_group"].to_numpy())
        boots = [all_metrics(prob, pred, info, resample(members, rng), models, seeds, strata) for _ in range(N_BOOT)]
        for m in models:
            for g in strata:
                k = info["fst_group"] == g
                row = {"case_set": case_set, "model": m, "cohort": cohort, "fst": g, "n": int(k.sum()),
                       "n_malignant": int(info.loc[k, "y"].sum()),
                       "melanoma_share_of_malignant": float(info.loc[k & (info["y"] == 1), "melanoma"].mean())}
                for met in STRATUM_METRICS:
                    b = np.array([bb[(m, g)][met] for bb in boots])
                    lo, hi = np.nanpercentile(b, [2.5, 97.5]) if np.isfinite(b).any() else (np.nan, np.nan)
                    row.update({met: point[(m, g)][met], f"{met}_lo": lo, f"{met}_hi": hi})
                strata_rows.append(row)
            for a, b_ in CONTRASTS:
                if a not in strata or b_ not in strata:
                    continue
                for met in STRATUM_METRICS:
                    key = (m, cohort, f"{a} minus {b_}", met)
                    gap_point[key] = point[(m, a)][met] - point[(m, b_)][met]
                    gap_boot[key] = np.array([bb[(m, a)][met] - bb[(m, b_)][met] for bb in boots])
    # equal-weight mean over the two primary cohorts (independent bootstrap draws, paired by replicate index)
    for m in models:
        for a, b_ in CONTRASTS:
            for met in STRATUM_METRICS:
                c = f"{a} minus {b_}"
                ks = [(m, co, c, met) for co in PRIMARY_COHORTS]
                gap_point[(m, "ddi+fitzpatrick17k", c, met)] = float(np.mean([gap_point[k] for k in ks]))
                gap_boot[(m, "ddi+fitzpatrick17k", c, met)] = np.mean([gap_boot[k] for k in ks], axis=0)
    rows = []
    for (m, co, c, met), g in gap_point.items():
        b = gap_boot[(m, co, c, met)]
        base = (BASELINE, co, c, met)
        did_b = b - gap_boot[base]
        rows.append({"case_set": case_set, "model": m, "cohort": co, "contrast": c, "metric": met, "gap": g,
                     "gap_lo": np.nanpercentile(b, 2.5), "gap_hi": np.nanpercentile(b, 97.5), "gap_p": boot_p(b),
                     "did_vs_baseline": g - gap_point[base] if m != BASELINE else np.nan,
                     "did_lo": np.nanpercentile(did_b, 2.5) if m != BASELINE else np.nan,
                     "did_hi": np.nanpercentile(did_b, 97.5) if m != BASELINE else np.nan,
                     "did_p": boot_p(did_b) if m != BASELINE else np.nan})
    gaps = pd.DataFrame(rows)
    fam = (gaps["cohort"] == "ddi+fitzpatrick17k") & (gaps["contrast"] == "V-VI minus I-II") & (gaps["metric"] == "auroc")
    prim = fam & (case_set == "all")
    gaps["primary"] = prim
    gaps.loc[fam, "gap_p_holm"] = multipletests(gaps.loc[fam, "gap_p"], method="holm")[1]
    return pd.DataFrame(strata_rows), gaps


def figure(strata: pd.DataFrame, models: list[str], path: Path) -> None:
    cohorts = list(COHORTS)
    fig, axes = plt.subplots(2, len(cohorts), figsize=(12, 6.6), sharey=True)
    ypos = {m: i for i, m in enumerate(models[::-1])}
    for r, met in enumerate(["auroc", "sensitivity"]):
        for c, co in enumerate(cohorts):
            ax = axes[r, c]
            d = strata[strata["cohort"] == co]
            for j, g in enumerate(FST_ORDER):
                e = d[d["fst"] == g]
                if e.empty:
                    continue
                y = np.array([ypos[m] for m in e["model"]]) + (1 - j) * 0.22
                ax.errorbar(e[met], y, xerr=[e[met] - e[f"{met}_lo"], e[f"{met}_hi"] - e[met]], fmt="o", ms=6,
                            color=FST_COLOR[g], ecolor=FST_COLOR[g], elinewidth=1.6, capsize=0,
                            label=f"Fitzpatrick {g}", mec="white", mew=1)
            ax.set_yticks(list(ypos.values()), [SHORT.get(m, m) for m in ypos])
            ax.grid(True, axis="x", color=GRID, lw=0.8)
            ax.tick_params(colors=INK2, labelsize=8.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if r == 0:
                ax.set_title({"ddi": "DDI", "fitzpatrick17k": "Fitzpatrick17k",
                              "pad_ufes_20": "PAD-UFES-20 (no V-VI)"}[co], color=INK, fontsize=10)
            ax.set_xlabel("AUROC" if met == "auroc" else "sensitivity at locked threshold", color=INK2)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Held-out performance by Fitzpatrick skin type (LOSO, 3 seeds, 95% cluster-bootstrap CI)",
                 color=INK, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    cfg = load_yaml(ROOT / "configs" / "default.yaml")
    models, seeds = cfg["models"], cfg["seeds"]
    manifest = pd.read_csv(ROOT / cfg["paths"]["processed"] / "manifest.csv").set_index("image_id")
    dx = fine_diagnosis(manifest)
    parts = [analyse(models, seeds, dx, cs) for cs in ("all", "in_scope")]
    strata = pd.concat([p[0] for p in parts], ignore_index=True)
    gaps = pd.concat([p[1] for p in parts], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    strata.to_csv(OUT / "equity_strata.csv", index=False)
    gaps.to_csv(OUT / "equity_gaps.csv", index=False)
    figure(strata[strata["case_set"] == "all"], models, FIG / "equity_fst.png")
    pd.set_option("display.width", 220)
    print(strata[["case_set", "model", "cohort", "fst", "n", "n_malignant", "auroc", "auroc_lo", "auroc_hi", "sensitivity",
                  "specificity", "ece"]].round(3).to_string())
    print(gaps[gaps["metric"].isin(["auroc", "sensitivity"]) & (gaps["contrast"] == "V-VI minus I-II")]
          .drop(columns=["contrast", "did_vs_baseline", "did_lo", "did_hi"]).round(3).to_string())


if __name__ == "__main__":
    main()
