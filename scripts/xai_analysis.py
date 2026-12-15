"""E6 analysis: baseline-controlled faithfulness and H4 (D-025).

  python scripts/xai_analysis.py [--xai-dir xai]

H4: explanation faithfulness falls on external cohorts and on Fitzpatrick V-VI more than accuracy does.

Per image and model, faithfulness of a map = insertion AUC - deletion AUC; it is *baseline-controlled* by
subtracting the same image's score for the smooth random map (`excess`, chance = 0). Accuracy = AUROC of the
saved (reported) logits on the same images (chance = 0.5). Both are put on one scale as the share of
above-chance skill lost from a reference set to a new set:
  loss_F = 1 - F_new / F_ref        loss_A = 1 - (A_new - 0.5) / (A_ref - 0.5)
  H4 statistic D = loss_F - loss_A  (> 0: faithfulness falls more than accuracy)
Contrasts (cohort means weighted equally, as in D-019 / D-023):
  external_vs_in_domain   ref = grouped-CV test images of BCN20000, HAM10000, ISIC 2020, PAD-UFES-20;
                          new = the same cohorts' images when held out (LOSO)            <- primary
  fst_V-VI_vs_I-II        external DDI and Fitzpatrick17k, I-II -> V-VI                   (secondary)
  fst_III-IV_vs_I-II      same, I-II -> III-IV                                            (secondary)
Primary: Grad-CAM (defined for every model), excess over random; Holm over the four models.
Sensitivity: every other method; `excess_norm` = sum(excess) / sum(p_full - p_ref), which removes the part of
the faithfulness fall that is only lower confidence (a less confident prediction has less to delete).

95% CIs: 2,000 cluster-bootstrap draws resampling split groups within setting x cohort x label x skin-type
strata, the same draws for every model and method (paired).

Writes
  results/summary/xai_faithfulness.csv  model x method x setting x cohort (+ FST group): n, F, excess over random
                                        and over the centred disc with CI, share of images beating random
  results/summary/xai_h4.csv            model x method x metric x contrast: F_ref/new, A_ref/new, losses, D, CI, p
  results/figures/xai_h4.png            loss of above-chance skill: accuracy vs each explanation method
"""
from __future__ import annotations

import argparse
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
from skinbench.evaluate.metrics import fast_auroc  # noqa: E402
from skinbench.stats.equity import boot_p, cluster_members, resample  # noqa: E402
from skinbench.stats.xai import draw_counts, per_image_faithfulness, relative_loss, weighted_mean  # noqa: E402

RES = ROOT / "results"
OUT, FIG = RES / "summary", RES / "figures"
N_BOOT, SEED = 2000, 0
MODELS = ["resnet50", "efficientnetv2_rw_s", "vit_base_patch16_224", "swin_base_patch4_window7_224"]
METHODS = ["grad_cam", "grad_cam_pp", "integrated_gradients", "integrated_gradients_blur", "attention_rollout"]
PRIMARY_METHOD, PRIMARY_METRIC, PRIMARY_CONTRAST = "grad_cam", "excess", "external_vs_in_domain"
MATCHED = ["bcn20000", "ham10000", "isic2020", "pad_ufes_20"]
FST_COHORTS = ["ddi", "fitzpatrick17k"]
SHORT = {"resnet50": "ResNet-50", "efficientnetv2_rw_s": "EfficientNetV2-S", "vit_base_patch16_224": "ViT-B/16",
         "swin_base_patch4_window7_224": "Swin-B"}
LABEL = {"accuracy": "Accuracy (AUROC)", "grad_cam": "Grad-CAM", "grad_cam_pp": "Grad-CAM++",
         "integrated_gradients": "Integrated gradients", "attention_rollout": "Attention rollout"}
COLOR = {"accuracy": "#191919", "grad_cam": "#257de0", "grad_cam_pp": "#f47230",
         "integrated_gradients": "#00b894", "attention_rollout": "#ee7fac"}   # validated categorical slots
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(xai_dir: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Sample rows (setting, image) scored by every model, aligned across models, plus split groups."""
    sample = pd.read_csv(xai_dir / "sample.csv" if (xai_dir / "sample.csv").exists() else RES / "xai/sample.csv")
    per_model = {}
    for m in MODELS:
        f = xai_dir / m / "scores.csv"
        if not f.exists():
            sys.exit(f"missing {f}")
        per_model[m] = per_image_faithfulness(pd.read_csv(f)).set_index(["setting", "image_id"])
    keys = sample.set_index(["setting", "image_id"]).index
    for d in per_model.values():
        keys = keys.intersection(d.index)
    if len(keys) < len(sample):
        print(f"note: {len(keys)}/{len(sample)} sample images scored by every model; using those")
    s = sample.set_index(["setting", "image_id"]).loc[keys].reset_index()
    groups = pd.read_csv(ROOT / "data/splits/loso_seed0.csv", usecols=["image_id", "group"]).set_index("image_id")
    s["group"] = groups.loc[s["image_id"], "group"].to_numpy()
    return s, {m: d.loc[keys].reset_index() for m, d in per_model.items()}


def subsets(s: pd.DataFrame) -> dict[tuple, np.ndarray]:
    """Boolean row masks: (setting, cohort, fst) with fst 'all' or a skin-type group."""
    out = {}
    for (setting, unit), g in s.groupby(["setting", "unit"]):
        out[(setting, unit, "all")] = s.index.isin(g.index)
        if unit in FST_COHORTS + ["pad_ufes_20"] and setting == "external":
            for fst, h in g.groupby("fst_group"):
                if fst != "unknown":
                    out[(setting, unit, fst)] = s.index.isin(h.index)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xai-dir", default="xai", help="results/<dir> with sample.csv and <model>/scores.csv")
    args = ap.parse_args()
    xai_dir = RES / args.xai_dir
    s, per_model = load(xai_dir)
    n = len(s)
    masks = subsets(s)

    strata = (s["setting"] + "|" + s["unit"] + "|" + s["y"].astype(str) + "|" + s["fst_group"].astype(str)).to_numpy()
    members = cluster_members(s["group"].to_numpy(), strata)
    rng = np.random.default_rng(SEED)
    draws = [resample(members, rng) for _ in range(N_BOOT)]
    W = np.vstack([np.ones(n, int)] + [draw_counts(i, n) for i in draws])        # row 0 = point estimate
    idxs = [np.arange(n)] + draws
    y = s["y"].to_numpy()

    # per subset: AUROC and method means, as (B+1,) arrays
    stats: dict[tuple, np.ndarray] = {}
    cell_rows = []
    for m in MODELS:
        d = per_model[m]
        logit = d["logit_saved"].to_numpy()
        rng_ = d["range"].to_numpy()
        for key, mask in masks.items():
            stats[(m, "accuracy", "auroc") + key] = np.array([fast_auroc(y[i[mask[i]]], logit[i[mask[i]]])
                                                               for i in idxs])
            mean_range = weighted_mean(W, rng_, mask)
            for meth in METHODS + ["centre_disc"]:
                col = "ex_" + meth
                if col not in d or d.loc[mask, col].isna().all():
                    continue
                x = d[col].to_numpy()
                ex = weighted_mean(W, x, mask)
                stats[(m, meth, "excess") + key] = ex
                stats[(m, meth, "excess_norm") + key] = ex / mean_range
                F = d["F_" + meth].to_numpy()
                ex_disc = x - d["ex_centre_disc"].to_numpy()
                ed = weighted_mean(W, ex_disc, mask)
                lo, hi = np.nanpercentile(ex[1:], [2.5, 97.5])
                dlo, dhi = np.nanpercentile(ed[1:], [2.5, 97.5])
                cell_rows.append(dict(model=m, method=meth, setting=key[0], cohort=key[1], fst=key[2],
                                      n=int(mask.sum()), F=np.nanmean(F[mask]), F_random=d.loc[mask, "F_random"].mean(),
                                      excess=ex[0], excess_lo=lo, excess_hi=hi, excess_p=boot_p(ex[1:]),
                                      excess_over_disc=ed[0], excess_over_disc_lo=dlo, excess_over_disc_hi=dhi,
                                      share_beating_random=float((x[mask] > 0).mean()),
                                      mean_p_full_minus_p_ref=mean_range[0], auroc=stats[(m, "accuracy", "auroc") + key][0]))
    cells = pd.DataFrame(cell_rows)

    def macro(m, meth, metric, keys):
        arrs = [stats.get((m, meth, metric) + k) for k in keys]
        if any(a is None for a in arrs):
            return None
        return np.nanmean(np.vstack(arrs), axis=0)

    contrasts = {"external_vs_in_domain": ([("in_domain", c, "all") for c in MATCHED],
                                           [("external", c, "all") for c in MATCHED])}
    for c in MATCHED:
        contrasts[f"external_vs_in_domain:{c}"] = ([("in_domain", c, "all")], [("external", c, "all")])
    for g in ["V-VI", "III-IV"]:
        contrasts[f"fst_{g}_vs_I-II"] = ([("external", c, "I-II") for c in FST_COHORTS],
                                         [("external", c, g) for c in FST_COHORTS])
        for c in FST_COHORTS:
            contrasts[f"fst_{g}_vs_I-II:{c}"] = ([("external", c, "I-II")], [("external", c, g)])

    h4_rows = []
    for m in MODELS:
        for cname, (ref_k, new_k) in contrasts.items():
            A_ref, A_new = macro(m, "accuracy", "auroc", ref_k), macro(m, "accuracy", "auroc", new_k)
            if A_ref is None or A_new is None:
                continue
            loss_A = relative_loss(A_ref, A_new, 0.5)
            for meth in METHODS:
                for metric in ["excess", "excess_norm"]:
                    F_ref, F_new = macro(m, meth, metric, ref_k), macro(m, meth, metric, new_k)
                    if F_ref is None or F_new is None:
                        continue
                    loss_F = relative_loss(F_ref, F_new, 0.0)
                    D = loss_F - loss_A
                    ci = lambda a: np.nanpercentile(a[1:], [2.5, 97.5]) if np.isfinite(a[1:]).any() else (np.nan, np.nan)
                    h4_rows.append(dict(model=m, method=meth, metric=metric, contrast=cname,
                                        A_ref=A_ref[0], A_new=A_new[0], F_ref=F_ref[0], F_new=F_new[0],
                                        F_ref_lo=ci(F_ref)[0], F_ref_hi=ci(F_ref)[1],
                                        loss_A=loss_A[0], loss_A_lo=ci(loss_A)[0], loss_A_hi=ci(loss_A)[1],
                                        loss_F=loss_F[0], loss_F_lo=ci(loss_F)[0], loss_F_hi=ci(loss_F)[1],
                                        D=D[0], D_lo=ci(D)[0], D_hi=ci(D)[1], p=boot_p(D[1:]),
                                        draws_ref_not_above_chance=float(np.mean(~np.isfinite(loss_F[1:])))))
    h4 = pd.DataFrame(h4_rows)
    h4["p_holm"] = np.nan
    for cname in ["external_vs_in_domain", "fst_V-VI_vs_I-II", "fst_III-IV_vs_I-II"]:
        for meth in METHODS:
            for metric in ["excess", "excess_norm"]:
                sel = (h4.contrast == cname) & (h4.method == meth) & (h4.metric == metric) & h4.p.notna()
                if sel.sum() > 1:
                    h4.loc[sel, "p_holm"] = multipletests(h4.loc[sel, "p"], method="holm")[1]
    h4["primary"] = ((h4.method == PRIMARY_METHOD) & (h4.metric == PRIMARY_METRIC)
                     & (h4.contrast == PRIMARY_CONTRAST))

    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.xai_dir == "xai" else f"_{args.xai_dir}"
    cells.to_csv(OUT / f"xai_faithfulness{suffix}.csv", index=False)
    h4.to_csv(OUT / f"xai_h4{suffix}.csv", index=False)
    plot(h4, FIG / f"xai_h4{suffix}.png")

    pd.set_option("display.width", 200)
    print(h4[h4.primary][["model", "F_ref", "F_new", "A_ref", "A_new", "loss_F", "loss_A", "D", "D_lo", "D_hi",
                          "p", "p_holm"]].round(3).to_string(index=False))


def plot(h4: pd.DataFrame, path: Path) -> None:
    """One panel per pooled contrast: loss of above-chance skill per model, accuracy vs each method."""
    panels = [("external_vs_in_domain", "Held-out cohort vs in-domain\n(BCN, HAM, ISIC 2020, PAD-UFES)"),
              ("fst_V-VI_vs_I-II", "Fitzpatrick V-VI vs I-II\n(DDI, Fitzpatrick17k; held out)")]
    series = ["accuracy", "grad_cam", "grad_cam_pp", "integrated_gradients", "attention_rollout"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    off = np.linspace(-0.28, 0.28, len(series))
    XLIM = (-1.0, 2.0)   # ratios explode when the reference faithfulness is near 0; CIs are clipped
    for ax, (cname, title) in zip(axes, panels):
        d = h4[(h4.contrast == cname) & (h4.metric == "excess")]
        for j, m in enumerate(MODELS):
            for k, sname in enumerate(series):
                if sname == "accuracy":
                    r = d[d.model == m].head(1)
                    v, lo, hi = (r[c].iloc[0] for c in ["loss_A", "loss_A_lo", "loss_A_hi"]) if len(r) else (np.nan,) * 3
                else:
                    r = d[(d.model == m) & (d.method == sname)]
                    if not len(r):
                        continue
                    v, lo, hi = (r[c].iloc[0] for c in ["loss_F", "loss_F_lo", "loss_F_hi"])
                yy = j + off[k]
                ax.plot(np.clip([lo, hi], *XLIM), [yy, yy], color=COLOR[sname], lw=1.5, alpha=0.6,
                        solid_capstyle="round")
                if XLIM[0] <= v <= XLIM[1]:
                    ax.plot(v, yy, "o", ms=6, color=COLOR[sname], mec="white", mew=1,
                            zorder=3)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlim(*XLIM)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Share of above-chance skill lost", fontsize=8.5, color=INK2)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ["top", "right", "left"]:
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
    axes[0].set_yticks(range(len(MODELS)), [SHORT[m] for m in MODELS], color=INK)
    axes[0].invert_yaxis()
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", ms=6, color=COLOR[s], mec="white") for s in series]
    order = [LABEL[s] for s in series]
    fig.legend(handles, order, loc="lower center", bbox_to_anchor=(0.5, 0.05), ncol=len(order),
               frameon=False, fontsize=8)
    fig.text(0.01, 0.01, "Faithfulness = insertion - deletion AUC minus the random map's; 95% cluster-bootstrap CIs. "
             "Right of 0 = loss; axis clipped to [-1, 2].", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
