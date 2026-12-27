"""Figures for the manuscript, drawn in one style (serif, no in-figure titles: captions carry them).

    python scripts/paper_figures.py      # -> results/paper/figures/fig01_design.png ... fig14_*.png

Reads only results/summary/*.csv (plus the seed-0 LOSO predictions for the reliability diagram, and the
manifest/split files for the cohort figure). Sized for the Springer LNCS text width (12.2 cm), 600 dpi.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "results" / "summary"
OUT = ROOT / "results" / "paper" / "figures"
W = 4.8  # LNCS text width, inches

MODELS = ["resnet50", "efficientnetv2_rw_s", "vit_base_patch16_224", "swin_base_patch4_window7_224",
          "logreg_frozen_features"]
DEEP = MODELS[:4]
NAME = {"resnet50": "ResNet-50", "efficientnetv2_rw_s": "EfficientNetV2-S", "vit_base_patch16_224": "ViT-B/16",
        "swin_base_patch4_window7_224": "Swin-B", "logreg_frozen_features": "Handcrafted LR"}
COLOR = {"resnet50": "#257de0", "efficientnetv2_rw_s": "#f47230", "vit_base_patch16_224": "#00b894",
         "swin_base_patch4_window7_224": "#f2a600", "logreg_frozen_features": "#ee7fac"}
COH = ["bcn20000", "ham10000", "isic2020", "pad_ufes_20", "ddi", "fitzpatrick17k"]
TRAIN = COH[:4]
CNAME = {"bcn20000": "BCN20000", "ham10000": "HAM10000", "isic2020": "ISIC 2020", "pad_ufes_20": "PAD-UFES-20",
         "ddi": "DDI", "fitzpatrick17k": "Fitzpatrick17k"}
INK, INK2, GRID = "#191919", "#555555", "#e3e3e3"
FST = {"I-II": "#e8a76a", "III-IV": "#b5652a", "V-VI": "#4a2a12"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 600,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "lines.linewidth": 1.4,
})


SHORT2 = {"resnet50": "ResNet-50", "efficientnetv2_rw_s": "EfficientNet\nV2-S", "vit_base_patch16_224": "ViT-B/16",
          "swin_base_patch4_window7_224": "Swin-B", "logreg_frozen_features": "Handcrafted\nLR"}


def save(fig, name: str) -> None:
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def cal(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["probs"] == "calibrated"] if "probs" in df else df


# ---------------------------------------------------------------- 1 study design
def fig_design() -> None:
    fig, ax = plt.subplots(figsize=(W, 3.1))
    ax.set_xlim(0, 100), ax.set_ylim(0, 64), ax.axis("off")

    def box(x, y, w, h, text, fc, ec, bold=False, size=6.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.15)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))

    box(1, 45, 21.5, 16, "6 public cohorts\n4 used for training\nand held out in turn;\nDDI, Fitzpatrick17k\ntest only",
        "#eef4fc", "#257de0", size=5.9)
    box(26.5, 45, 21.5, 16, "Leakage audit (E1)\nexact & near\nduplicates, patient &\nlesion groups,\ncross-cohort copies",
        "#fff4e5", "#f2a600", size=5.9)
    box(52, 45, 21.5, 16, "Grouped, audited\nsplits\n(patient, else\nlesion)", "#fff4e5", "#f2a600", size=5.9)
    box(77.5, 45, 21.5, 16, "Frozen IN-21k\nbackbones (4) and\nhandcrafted baseline,\nnested linear\nprobe", "#e9f8f4",
        "#00b894", size=5.9)
    for x0, x1 in ((23.3, 25.7), (48.8, 51.2), (74.3, 76.7)):
        arrow(x0, 53, x1, 53)

    box(9, 28, 37, 10, "Pooled grouped CV (in-domain)\n5 outer × 3 inner folds, seeds 0–2", "#f4f4f4", INK2,
        size=6.2)
    box(54, 28, 37, 10, "Leave-one-source-out (held out)\nDDI, Fitzpatrick17k: test only", "#f4f4f4",
        INK2, size=6.2)
    arrow(88, 44.2, 72.5, 38.8), arrow(88, 44.2, 27.5, 38.8)

    outs = [("Learning\ndynamics (E2)", 1), ("Architecture vs\nbaseline (E3)", 21), ("Calibration &\ntransfer (E4)", 41),
            ("Skin-type\nequity (E5)", 61), ("Saliency\nfaithfulness (E6)", 81)]
    for t, x in outs:
        box(x + 0.5, 2, 17, 11, t, "#fdeef4", "#ee7fac", size=6.5)
    for _, x in outs:
        arrow(50, 18.6, x + 9, 13.8)
    ax.text(50, 22.4, "thresholds, temperature and early stopping fitted on inner folds only",
            ha="center", va="center", fontsize=5.9, style="italic", color=INK2)
    save(fig, "fig01_design.png")


# ---------------------------------------------------------------- 2 cohorts
def fig_cohorts() -> None:
    t = pd.read_csv(ROOT / "results" / "paper" / "table_01.csv")
    name_col = t.columns[0]
    t = t.set_index(name_col)
    order = [CNAME[c] for c in COH]
    t = t.loc[order]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.0), gridspec_kw={"width_ratios": [1.35, 1]})
    y = np.arange(len(order))[::-1]
    n, m = t["Images"].astype(float), t["Malignant"].astype(float)
    a.barh(y, n - m, color="#b9cfe9", height=0.62, label="benign")
    a.barh(y, m, left=n - m, color="#257de0", height=0.62, label="malignant")
    for yi, ni, pi in zip(y, n, t["Prevalence"].astype(float)):
        a.text(ni * 1.08, yi, f"{int(ni):,}  ({pi:.0%})", va="center", fontsize=6.3, color=INK)
    a.set_xscale("log"), a.set_xlim(300, 3e5), a.set_yticks(y, order), a.set_xlabel("images (log scale)")
    a.grid(axis="y", visible=False), a.legend(loc="lower right", fontsize=6.3, handlelength=1)
    a.text(-0.02, 1.04, "(a)", transform=a.transAxes, fontsize=8, fontweight="bold")
    f = t["FST I-II / III-IV / V-VI"]
    rows = [(c, [float(v) for v in f.loc[c].split(" / ")]) for c in ["PAD-UFES-20", "DDI", "Fitzpatrick17k"]]
    yb = np.arange(len(rows))[::-1]
    for yi, (c, v) in zip(yb, rows):
        v = np.array(v) / sum(v)
        left = 0
        for k, (g, col) in enumerate(FST.items()):
            b.barh(yi, v[k], left=left, color=col, height=0.6, label=f"FST {g}" if yi == yb[0] else None)
            if v[k] > 0.08:
                b.text(left + v[k] / 2, yi, f"{v[k]:.0%}", ha="center", va="center", fontsize=6,
                       color="white" if k else INK)
            left += v[k]
    b.set_yticks(yb, [r[0] for r in rows]), b.set_xlim(0, 1), b.set_xlabel("share of images with FST label")
    b.grid(axis="y", visible=False)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=6.3, handlelength=1, columnspacing=0.8)
    b.text(-0.02, 1.04, "(b)", transform=b.transAxes, fontsize=8, fontweight="bold")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig02_cohorts.png")


# ---------------------------------------------------------------- 3 leakage + source controls
def fig_leakage() -> None:
    lk = pd.read_csv(S / "leakage_splits.csv")
    lk = lk[lk["metric"] == "mean_within"]
    sc = pd.read_csv(S / "source_controls.csv").set_index("model")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.15), gridspec_kw={"width_ratios": [1, 1.25]})
    y = np.arange(len(MODELS))[::-1]
    for k, (con, lab, mk) in enumerate([("group-cleaned", "released groups, no merge", "s"),
                                        ("image-cleaned", "image-level split", "o")]):
        d = lk[lk["contrast"] == con].set_index("model").loc[MODELS]
        off = 0.14 if k == 0 else -0.14
        for yi, m in zip(y, MODELS):
            r = d.loc[m]
            a.errorbar(r["delta"], yi + off, xerr=[[r["delta"] - r["ci_low"]], [r["ci_high"] - r["delta"]]],
                       fmt=mk, ms=3.6, color=COLOR[m], mfc=COLOR[m] if k else "white", mew=0.9, elinewidth=0.9,
                       capsize=0)
        a.plot([], [], mk, color=INK2, mfc=INK2 if k else "white", ms=3.6, label=lab)
    a.axvline(0, color=INK2, lw=0.7, ls=":")
    a.set_yticks(y, [NAME[m] for m in MODELS]), a.grid(axis="y", visible=False)
    a.set_xlabel("Δ in-domain AUROC vs audited split")
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.3), fontsize=6.3, ncol=1, handletextpad=0.3)
    a.text(-0.02, 1.04, "(a)", transform=a.transAxes, fontsize=8, fontweight="bold")

    rows = ["source_file", "source_pixels"] + MODELS
    labels = ["Source-only: metadata", "Source-only: pixels"] + [NAME[m] for m in MODELS]
    yb = np.arange(len(rows))[::-1]
    cols = [("pooled_auroc", "pooled (in-domain)", "#9aa5b1"), ("mean_within_cohort_auroc", "within-cohort", "#257de0"),
            ("loso_mean_auroc", "held out (LOSO)", "#f47230")]
    for k, (c, lab, col) in enumerate(cols):
        b.scatter(sc.loc[rows, c], yb, s=14, color=col, label=lab, zorder=3, marker="os^"[k])
    for yi, r in zip(yb, rows):
        v = sc.loc[r, [c for c, _, _ in cols]].astype(float)
        b.plot([v.min(), v.max()], [yi, yi], color=GRID, lw=2.2, zorder=1)
    b.axvline(0.5, color=INK2, lw=0.7, ls=":")
    b.axhspan(yb[1] - 0.5, yb[0] + 0.5, color="#f6f6f6", zorder=0)
    b.set_yticks(yb, labels, fontsize=6.3), b.set_xlim(0.45, 1.0), b.grid(axis="y", visible=False)
    b.set_xlabel("AUROC (mean of 3 seeds)")
    b.legend(loc="upper center", bbox_to_anchor=(0.4, -0.3), ncol=3, fontsize=6.3, handletextpad=0.2,
             columnspacing=0.7)
    b.text(-0.02, 1.04, "(b)", transform=b.transAxes, fontsize=8, fontweight="bold")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig03_leakage_source.png")


# ---------------------------------------------------------------- 4 in-domain vs held-out dumbbell
def fig_dumbbell() -> None:
    iv = pd.read_csv(S / "indomain_vs_loso.csv").set_index(["model", "outer"])
    lm = cal(pd.read_csv(S / "loso_metrics.csv")).set_index(["model", "outer"])
    fig, axs = plt.subplots(2, 3, figsize=(W, 3.6), sharex=True)
    y = np.arange(len(MODELS))[::-1]
    for ax, c in zip(axs.flat, COH):
        for yi, m in zip(y, MODELS):
            ho = lm.loc[(m, c), "auroc_mean"]
            if (m, c) in iv.index:
                ind = iv.loc[(m, c), "auroc_in_mean"]
                ax.plot([ho, ind], [yi, yi], color=COLOR[m], lw=1.6, zorder=2)
                ax.scatter(ind, yi, s=22, facecolor="white", edgecolor=COLOR[m], lw=1.3, zorder=3)
            ax.scatter(ho, yi, s=16, color=COLOR[m], zorder=4)
        ax.axvline(0.5, color=INK2, lw=0.6, ls=":")
        ax.set_title(CNAME[c] + ("  (test only)" if c in ("ddi", "fitzpatrick17k") else ""), fontsize=7.5, loc="left",
                     pad=2)
        ax.set_xlim(0.45, 1.0), ax.grid(axis="y", visible=False)
        ax.set_yticks(y, [NAME[m] for m in MODELS] if ax in axs[:, 0] else [])
    for ax in axs[1]:
        ax.set_xlabel("AUROC")
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=5, label="in-domain (grouped CV)"),
         plt.Line2D([], [], marker="o", ls="", color=INK2, ms=4.5, label="held out (LOSO)")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.8, w_pad=0.4)
    save(fig, "fig04_indomain_vs_heldout.png")


# ---------------------------------------------------------------- 5 heatmap held-out AUROC
def fig_heatmap() -> None:
    lm = cal(pd.read_csv(S / "loso_metrics.csv"))
    p = lm.pivot(index="model", columns="outer", values="auroc_mean").loc[MODELS, COH]
    p["mean"] = p.mean(axis=1)
    fig, ax = plt.subplots(figsize=(W, 1.9))
    im = ax.imshow(p.values, cmap="Blues", vmin=0.55, vmax=0.88, aspect="auto")
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = p.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=6.6,
                    color="white" if v > 0.76 else INK, fontweight="bold" if j == p.shape[1] - 1 else "normal")
    ax.set_xticks(range(p.shape[1]), [CNAME[c] for c in COH] + ["Mean"], fontsize=6.6)
    ax.set_yticks(range(len(MODELS)), [NAME[m] for m in MODELS])
    ax.axvline(p.shape[1] - 1.5, color="white", lw=2.5)
    ax.grid(False), ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.ax.tick_params(labelsize=6), cb.set_label("held-out AUROC", fontsize=6.5), cb.outline.set_visible(False)
    save(fig, "fig05_heldout_heatmap.png")


# ---------------------------------------------------------------- 6 forest deep - baseline
def fig_forest() -> None:
    d = pd.read_csv(S / "delta_vs_baseline.csv")
    fig, ax = plt.subplots(figsize=(W, 2.9))
    ypos, labels, y = [], [], 0
    for c in COH:
        for k, m in enumerate(DEEP):
            r = d[(d["outer"] == c) & (d["model"] == m)].iloc[0]
            yy = -(y + k * 0.8)
            sig = r["ci_low"] > 0 or r["ci_high"] < 0
            ax.errorbar(r["delta_auroc"], yy, xerr=[[r["delta_auroc"] - r["ci_low"]], [r["ci_high"] - r["delta_auroc"]]],
                        fmt="o", ms=3.4, color=COLOR[m], mfc=COLOR[m] if sig else "white", mew=0.9, elinewidth=0.9)
        ypos.append(-(y + 1.2)), labels.append(CNAME[c])
        y += 4.2
    ax.axvline(0, color=INK2, lw=0.7, ls=":")
    ax.set_yticks(ypos, labels), ax.grid(axis="y", visible=False)
    ax.set_xlabel("held-out AUROC, deep model minus handcrafted baseline (95% cluster-bootstrap CI)")
    h = [plt.Line2D([], [], marker="o", ls="", color=COLOR[m], ms=4, label=NAME[m]) for m in DEEP]
    h.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=4, label="CI includes 0"))
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=5, fontsize=6.3, handletextpad=0.2,
              columnspacing=1.0)
    save(fig, "fig06_deep_vs_baseline.png")


# ---------------------------------------------------------------- 7 H2 + scaling
def fig_dynamics() -> None:
    dc = pd.read_csv(S / "dynamics_cards.csv").groupby(["model", "held_out"])[["gap_auroc", "external_drop"]].mean()
    dc = dc.reset_index()
    sc = pd.read_csv(S / "scaling_curves.csv").groupby(["model", "fraction"])[["indomain_auroc", "test_auroc"]].mean()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.5))
    marks = dict(zip(COH, "os^Dvp"))
    for _, r in dc.iterrows():
        a.scatter(r["gap_auroc"], r["external_drop"], color=COLOR[r["model"]], marker=marks[r["held_out"]], s=16,
                  lw=0.4, edgecolor="white")
    a.axhline(0, color=INK2, lw=0.6, ls=":")
    a.set_xlabel("train–validation AUROC gap (inner folds)"), a.set_ylabel("external drop (AUROC)")
    h = [plt.Line2D([], [], marker=marks[c], ls="", color=INK2, ms=3.5, label=CNAME[c]) for c in COH]
    a.legend(handles=h, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, handletextpad=0.1,
             columnspacing=0.6)
    a.set_title("within-cohort ρ = +0.10, p = 0.66", fontsize=6.3, color=INK2, pad=2, loc="right")
    a.text(-0.02, 1.04, "(a)", transform=a.transAxes, fontsize=8, fontweight="bold")
    for m in MODELS:
        g = sc.loc[m]
        b.plot(g.index * 100, g["indomain_auroc"], ls="--", color=COLOR[m], lw=1.1)
        b.plot(g.index * 100, g["test_auroc"], ls="-", color=COLOR[m], marker="o", ms=2.5, lw=1.1, label=NAME[m])
    b.set_xscale("log"), b.set_xticks([10, 25, 50, 100], ["10", "25", "50", "100"])
    b.set_xlabel("% of training groups"), b.set_ylabel("AUROC")
    b.plot([], [], ls="--", color=INK2, label="in-domain"), b.plot([], [], ls="-", color=INK2, label="held out")
    b.legend(fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, handlelength=1.6, columnspacing=0.6)
    b.text(-0.02, 1.04, "(b)", transform=b.transAxes, fontsize=8, fontweight="bold")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig07_dynamics_scaling.png")


# ---------------------------------------------------------------- 8 calibration: reliability + ECE
def fig_calibration() -> None:
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.85), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    bins = np.linspace(0, 1, 11)
    for ax, c in zip(axs[:2], ["pad_ufes_20", "ddi"]):
        for m in MODELS:
            p = pd.read_csv(ROOT / "results" / "loso" / m / "seed0" / "predictions.csv")
            p = p[p["cohort"] == c]
            k = np.clip(np.digitize(p["prob_cal"], bins) - 1, 0, 9)
            g = p.groupby(k).agg(pm=("prob_cal", "mean"), ym=("y", "mean"), n=("y", "size"))
            g = g[g["n"] >= 10]
            ax.plot(g["pm"], g["ym"], marker="o", ms=2.2, lw=1.0, color=COLOR[m])
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls=":")
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_aspect("equal")
        ax.set_title(f"({'ab'[['pad_ufes_20', 'ddi'].index(c)]}) {CNAME[c]}, held out", fontsize=7, pad=3)
        ax.set_xlabel("predicted P(malignant)", fontsize=7)
    axs[0].set_ylabel("observed frequency", fontsize=7)
    lm = cal(pd.read_csv(S / "loso_metrics.csv"))
    ax = axs[2]
    x = np.arange(len(COH))
    for k, m in enumerate(MODELS):
        v = lm[lm["model"] == m].set_index("outer").loc[COH, "ece_mean"]
        ax.scatter(x + (k - 2) * 0.13, v, color=COLOR[m], s=10, label=NAME[m], zorder=3)
    ax.axhline(0.10, color=INK2, lw=0.7, ls=":")
    ax.set_xticks(x, [CNAME[c] for c in COH], rotation=45, ha="right", fontsize=6)
    ax.set_ylabel("held-out ECE", fontsize=7), ax.grid(axis="x", visible=False)
    ax.set_title("(c) ECE after recalibration", fontsize=7, pad=3)
    h = [plt.Line2D([], [], color=COLOR[m], marker="o", ms=3, lw=1, label=NAME[m]) for m in MODELS]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=6, bbox_to_anchor=(0.5, -0.02), handlelength=1.4,
               columnspacing=0.8)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.04, 1, 1))
    save(fig, "fig08_calibration.png")


# ---------------------------------------------------------------- 9 operating point
def fig_operating() -> None:
    op = pd.read_csv(S / "operating_points.csv")
    op = op[(op["target"] == 0.8)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.35), sharey=True)
    for ax, setting, cohorts, t in ((a, "in_domain", TRAIN, "in-domain (grouped CV)"),
                                    (b, "external", COH, "held out (LOSO)")):
        d = op[op["setting"] == setting]
        x = np.arange(len(cohorts))
        for k, m in enumerate(MODELS):
            v = d[d["model"] == m].set_index("cohort").loc[cohorts]
            ax.scatter(x + (k - 2) * 0.12, v["specificity"], color=COLOR[m], s=10, zorder=3, label=NAME[m])
        ax.axhspan(0.75, 0.85, color="#eaf6ee", zorder=0)
        ax.axhline(0.8, color="#2e8b57", lw=0.8)
        ax.set_xticks(x, [CNAME[c] for c in cohorts], rotation=40, ha="right", fontsize=6.3)
        ax.set_title(t, fontsize=7, pad=2), ax.grid(axis="x", visible=False), ax.set_ylim(0, 1.02)
    a.set_ylabel("specificity at locked threshold")
    a.text(-0.04, 1.06, "(a)", transform=a.transAxes, fontsize=8, fontweight="bold")
    b.text(-0.04, 1.06, "(b)", transform=b.transAxes, fontsize=8, fontweight="bold")
    fig.legend(*b.get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=6, bbox_to_anchor=(0.5, -0.03),
               handletextpad=0.1, columnspacing=0.8)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.06, 1, 1))
    save(fig, "fig09_operating_point.png")


# ---------------------------------------------------------------- 10 decision curves
def fig_decision() -> None:
    dc = pd.read_csv(S / "decision_curves.csv")
    dc = dc[dc["setting"] == "external"]
    fig, axs = plt.subplots(2, 3, figsize=(W, 3.2), sharex=True)
    for ax, c in zip(axs.flat, COH):
        d = dc[dc["cohort"] == c]
        for m in MODELS:
            g = d[d["model"] == m].groupby("pt")[["standardised_net_benefit", "treat_all", "prevalence"]].mean()
            ax.plot(g.index, g["standardised_net_benefit"], color=COLOR[m], lw=1.0)
        ax.plot(g.index, g["treat_all"] / g["prevalence"], color=INK2, ls="--", lw=0.9)
        ax.axhline(0, color=INK, lw=0.6)
        prev = d["prevalence"].iloc[0]
        ax.set_ylim(-3.2 if c == "isic2020" else -1.0, 1.05)
        ax.set_title(f"{CNAME[c]} (prev. {prev:.2f})", fontsize=7, loc="left", pad=2)
    for ax in axs[1]:
        ax.set_xlabel("threshold probability")
    for ax in axs[:, 0]:
        ax.set_ylabel("standardised net benefit")
    h = [plt.Line2D([], [], color=COLOR[m], lw=1.2, label=NAME[m]) for m in MODELS]
    h += [plt.Line2D([], [], color=INK2, ls="--", lw=1, label="treat all"),
          plt.Line2D([], [], color=INK, lw=0.7, label="treat none")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=6.2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=0.6, w_pad=0.5)
    save(fig, "fig10_decision_curves.png")


# ---------------------------------------------------------------- 11 equity
def fig_equity() -> None:
    e = pd.read_csv(S / "equity_strata.csv")
    e = e[e["case_set"] == "all"]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.55), sharey=True)
    y = np.arange(len(MODELS))[::-1]
    for ax, c in zip(axs, ["ddi", "fitzpatrick17k"]):
        d = e[e["cohort"] == c]
        for k, g in enumerate(FST):
            for yi, m in zip(y, MODELS):
                r = d[(d["model"] == m) & (d["fst"] == g)].iloc[0]
                yy = yi + (1 - k) * 0.22
                ax.errorbar(r["auroc"], yy, xerr=[[r["auroc"] - r["auroc_lo"]], [r["auroc_hi"] - r["auroc"]]],
                            fmt="o", ms=3, color=FST[g], elinewidth=0.9, label=f"FST {g}" if yi == y[0] else None)
        ax.axvline(0.5, color=INK2, lw=0.6, ls=":")
        ax.set_title(CNAME[c], fontsize=7.5, pad=2), ax.set_xlabel("held-out AUROC (95% CI)")
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(y, [NAME[m] for m in MODELS])
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=6.3, handletextpad=0.2,
               bbox_to_anchor=(0.55, -0.02))
    fig.tight_layout(w_pad=0.6, rect=(0, 0.06, 1, 1))
    save(fig, "fig11_equity_fst.png")


# ---------------------------------------------------------------- 12 XAI faithfulness
def fig_xai() -> None:
    x = pd.read_csv(S / "xai_faithfulness.csv")
    x = x[(x["fst"] == "all")]
    methods = [("grad_cam", "Grad-CAM"), ("grad_cam_pp", "Grad-CAM++"), ("integrated_gradients", "Integrated Grad."),
               ("attention_rollout", "Attn. rollout"), ("centre_disc", "Centred disc")]
    mcol = dict(zip([m for m, _ in methods], ["#257de0", "#00b894", "#f47230", "#9b59b6", "#9aa5b1"]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"width_ratios": [1.75, 1]})
    xpos = np.arange(len(DEEP))
    for k, (meth, lab) in enumerate(methods):
        for j, m in enumerate(DEEP):
            d = x[(x["model"] == m) & (x["method"] == meth) & (x["setting"] == "external")]
            if d.empty:
                continue
            v, lo, hi = d["excess"].mean(), d["excess_lo"].mean(), d["excess_hi"].mean()
            xx = j + (k - 2) * 0.15
            a.bar(xx, v, width=0.14, color=mcol[meth], label=lab if j == 2 or (meth != "attention_rollout" and j == 0)
                  else None)
            a.plot([xx, xx], [lo, hi], color=INK, lw=0.6)
    a.axhline(0, color=INK, lw=0.6)
    a.set_xticks(xpos, [SHORT2[m] for m in DEEP], fontsize=5.9), a.grid(axis="x", visible=False)
    a.set_ylabel("insertion − deletion AUC\nabove random map (held out)", fontsize=6.8)
    hh, ll = a.get_legend_handles_labels()
    order = [ll.index(l) for _, l in methods if l in ll]
    fig.legend([hh[i] for i in order], [ll[i] for i in order], fontsize=5.8, ncol=5, loc="lower center",
               bbox_to_anchor=(0.5, -0.01), handlelength=1, columnspacing=0.6, handletextpad=0.3)
    a.text(-0.02, 1.04, "(a)", transform=a.transAxes, fontsize=8, fontweight="bold")
    h4 = pd.read_csv(S / "xai_h4.csv")
    h4 = h4[h4["primary"] == True].set_index("model").loc[DEEP]  # noqa: E712
    y = np.arange(len(DEEP))[::-1]
    for yi, m in zip(y, DEEP):
        r = h4.loc[m]
        b.errorbar(r["D"], yi, xerr=[[r["D"] - r["D_lo"]], [r["D_hi"] - r["D"]]], fmt="o", ms=3.5,
                   color=COLOR[m], elinewidth=1)
    b.axvline(0, color=INK2, lw=0.7, ls=":")
    b.set_yticks(y, [NAME[m] for m in DEEP], fontsize=6.6), b.grid(axis="y", visible=False)
    b.set_xlabel("D = faithfulness loss − accuracy loss", fontsize=6.8)
    b.set_title("H4 predicts D > 0", fontsize=6.3, color=INK2, pad=9, loc="right")
    b.text(-0.02, 1.04, "(b)", transform=b.transAxes, fontsize=8, fontweight="bold")
    fig.tight_layout(w_pad=0.8, rect=(0, 0.07, 1, 1))
    save(fig, "fig12_xai.png")


# ---------------------------------------------------------------- 13 fine-tuning vs probe
def fig_finetune() -> None:
    f = pd.read_csv(S / "finetune_cohorts.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.0), sharey=True)
    y = np.arange(len(COH))[::-1]
    for ax, m in zip(axs, ["resnet50", "vit_base_patch16_224"]):
        pr = f[f["run"] == m].set_index("cohort").loc[COH, "auroc"]
        ft = f[f["run"] == f"{m}_ft"].set_index("cohort").loc[COH, "auroc"]
        bl = f[f["run"] == "logreg_frozen_features"].set_index("cohort").loc[COH, "auroc"]
        for yi, c in zip(y, COH):
            ax.annotate("", (ft[c], yi), (pr[c], yi), arrowprops=dict(arrowstyle="-|>", color=COLOR[m], lw=1.0,
                                                                        shrinkA=2, shrinkB=2))
        ax.scatter(pr, y, s=16, facecolor="white", edgecolor=COLOR[m], lw=1.1, zorder=3, label="frozen probe")
        ax.scatter(ft, y, s=16, color=COLOR[m], zorder=3, label="fine-tuned")
        ax.scatter(bl, y, s=14, marker="|", color=INK2, zorder=3, label="handcrafted LR")
        ax.set_title(NAME[m], fontsize=7.5, pad=2), ax.set_xlabel("held-out AUROC"), ax.set_xlim(0.6, 0.9)
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(y, [CNAME[c] for c in COH])
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=4, label="frozen probe"),
         plt.Line2D([], [], marker="o", ls="", color=INK2, ms=4, label="fine-tuned"),
         plt.Line2D([], [], marker="|", ls="", color=INK2, ms=6, label="handcrafted LR")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=6.3, bbox_to_anchor=(0.5, -0.01), handletextpad=0.2)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.08, 1, 1))
    save(fig, "fig13_finetune.png")


# ---------------------------------------------------------------- 14 melanoma vs primary
def fig_melanoma() -> None:
    p = cal(pd.read_csv(S / "loso_metrics.csv"))
    q = cal(pd.read_csv(S / "melanoma" / "loso_metrics.csv"))
    pi = pd.read_csv(S / "indomain_vs_loso.csv").groupby("model")["drop_mean"].mean()
    qi = pd.read_csv(S / "melanoma" / "indomain_vs_loso.csv").groupby("model")["drop_mean"].mean()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.2), sharey=True)
    y = np.arange(len(MODELS))[::-1].astype(float)
    pm = p.groupby("model")["auroc_mean"].mean().loc[MODELS]
    qm = q.groupby("model")["auroc_mean"].mean().loc[MODELS]
    cols = [COLOR[m] for m in MODELS]
    a.barh(y + 0.19, pm, 0.36, color=cols)
    a.barh(y - 0.19, qm, 0.36, color="white", edgecolor=cols, hatch="////", lw=0.8)
    a.set_xlim(0.55, 0.78), a.set_xlabel("held-out AUROC (mean of 6 cohorts)")
    b.barh(y + 0.19, pi.loc[MODELS], 0.36, color=cols)
    b.barh(y - 0.19, qi.loc[MODELS], 0.36, color="white", edgecolor=cols, hatch="////", lw=0.8)
    b.set_xlabel("external drop (mean of 4 cohorts)")
    a.set_yticks(y, [NAME[m] for m in MODELS])
    for ax, t in ((a, "a"), (b, "b")):
        ax.grid(axis="y", visible=False)
        ax.text(-0.02, 1.04, f"({t})", transform=ax.transAxes, fontsize=8, fontweight="bold")
    h = [plt.Rectangle((0, 0), 1, 1, color=INK2, label="malignant vs benign (primary)"),
         plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK2, hatch="////", label="melanoma vs rest (secondary)")]
    fig.legend(handles=h, loc="lower center", ncol=2, fontsize=6.3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=1.0, rect=(0, 0.08, 1, 1))
    save(fig, "fig14_melanoma.png")


# ---------------------------------------------------------------- 15 loss curves (review, major comment 1)
def fig_loss_curves() -> None:
    ft = pd.read_csv(S / "loss_curves_finetune.csv")
    pr = pd.read_csv(S / "loss_curves_probe.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.15), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    for ax, m, t in ((axs[0], "resnet50", "a"), (axs[1], "vit_base_patch16_224", "b")):
        d = ft[ft["model"] == m]
        for _, g in d.groupby(["unit", "inner"]):
            ax.plot(g["epoch"], g["train_loss"], color=INK2, lw=0.7, alpha=0.45)
            ax.plot(g["epoch"], g["val_loss"], color=COLOR[m], lw=0.7, alpha=0.6, ls="--")
        ax.set_xlabel("epoch"), ax.set_xlim(1, 12), ax.set_xticks([1, 4, 8, 12])
        ax.set_title(f"({t}) {NAME[m]}, fine-tuned", fontsize=7, color=INK, pad=4)
    axs[0].set_ylabel("BCE loss (inner folds)")
    c = axs[2]
    d = pr[(pr["unit"] == "ddi") & (pr["n_folds"] == 3)]
    for m in MODELS:
        g = d[d["model"] == m]
        c.plot(g["epoch"], g["train_loss"], color=COLOR[m], lw=1.0)
        c.plot(g["epoch"], g["val_loss"], color=COLOR[m], lw=1.0, ls="--")
    c.set_xlabel("epoch"), c.set_title("(c) linear heads (frozen features)", fontsize=7, color=INK, pad=4)
    h = [plt.Line2D([], [], color=INK2, lw=1, label="train"),
         plt.Line2D([], [], color=INK2, lw=1, ls="--", label="validation")]
    h += [plt.Line2D([], [], color=COLOR[m], lw=1.6, label=NAME[m]) for m in MODELS]
    fig.legend(handles=h, loc="lower center", ncol=7, fontsize=5.8, bbox_to_anchor=(0.5, -0.02), handlelength=1.6,
               columnspacing=0.9)
    fig.tight_layout(w_pad=0.5, rect=(0, 0.08, 1, 1))
    save(fig, "fig15_loss_curves.png")


# ---------------------------------------------------------------- 16 insertion and deletion (review, major comment 6)
def fig_ins_del() -> None:
    x = pd.read_csv(S / "xai_ins_del.csv")
    x = x[x["setting"].isin(["in_domain", "external_matched"])]
    meths = ["grad_cam", "grad_cam_pp", "integrated_gradients", "attention_rollout", "centre_disc"]
    mlab = {"grad_cam": "Grad-CAM", "grad_cam_pp": "Grad-CAM++", "integrated_gradients": "Integrated Grad.",
            "attention_rollout": "Attn. rollout", "centre_disc": "Centred disc"}
    rows = [(me, m) for me in meths for m in DEEP if not x[(x.method == me) & (x.model == m)].empty]
    y = np.arange(len(rows))[::-1].astype(float)
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.3), sharey=True)
    for ax, (col, lo, hi, lab), t in zip(axs, [("ins_excess", "ins_lo", "ins_hi", "insertion AUC − random map"),
                                               ("del_excess", "del_lo", "del_hi", "random map − deletion AUC")],
                                         "ab"):
        for yy, (me, m) in zip(y, rows):
            for st, off, fc in (("in_domain", 0.17, "white"), ("external_matched", -0.17, COLOR[m])):
                r = x[(x.method == me) & (x.model == m) & (x.setting == st)].iloc[0]
                ax.plot([r[lo], r[hi]], [yy + off] * 2, color=COLOR[m], lw=0.9)
                ax.plot(r[col], yy + off, "o", ms=3.6, mfc=fc, mec=COLOR[m], mew=0.9)
        ax.axvline(0, color=INK2, lw=0.7, ls=":")
        ax.set_xlabel(lab + " (higher = faithful)", fontsize=7)
        ax.grid(axis="y", visible=False)
        ax.text(-0.02, 1.02, f"({t})", transform=ax.transAxes, fontsize=8, fontweight="bold")
    groups = {}
    for yy, (me, m) in zip(y, rows):
        groups.setdefault(me, []).append(yy)
    axs[0].set_yticks([np.mean(v) for v in groups.values()], [mlab[me] for me in groups], fontsize=6.5)
    for ax in axs:
        ax.tick_params(axis="y", length=0)
    for v in list(groups.values())[1:]:  # separators between method groups
        for ax in axs:
            ax.axhline(max(v) + 0.5, color=GRID, lw=0.8)
    h = [plt.Line2D([], [], marker="o", ls="", mfc=COLOR[m], mec=COLOR[m], ms=4, label=NAME[m]) for m in DEEP]
    h += [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=4, label="in-domain"),
          plt.Line2D([], [], marker="o", ls="", mfc=INK2, mec=INK2, ms=4, label="held out")]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=6, bbox_to_anchor=(0.5, -0.01), handletextpad=0.2,
               columnspacing=0.9)
    fig.tight_layout(w_pad=0.8, rect=(0, 0.05, 1, 1))
    save(fig, "fig16_ins_del.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_design, fig_cohorts, fig_leakage, fig_dumbbell, fig_heatmap, fig_forest, fig_dynamics,
              fig_calibration, fig_operating, fig_decision, fig_equity, fig_xai, fig_finetune, fig_melanoma,
              fig_loss_curves, fig_ins_del):
        f()


if __name__ == "__main__":
    main()
