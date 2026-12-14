"""E2: data-scaling curves (D-022).

  python scripts/scaling_curves.py          # LOSO, seed 0, fractions in default.yaml scaling_fractions

Runs come from `run_cv.py --design loso --seed 0 --fraction f` (results/loso/<model>/seed0_frac<f>); the
fraction 1.0 point is the ordinary seed0 run. Subsets are nested and stratified by cohort x label, and only
training groups are dropped: the held-out cohort and the inner-fold assignment are unchanged.

Writes
  results/summary/scaling_curves.csv   model x fraction x held-out: n_train, in-domain AUROC (mean
                                       within-cohort inner OOF, D-019), held-out AUROC, external drop, card gap
  results/summary/scaling_slopes.csv   model x held-out: AUROC gain per doubling of training data (OLS on
                                       log2 fraction), in-domain vs held-out, and their difference
  results/figures/scaling_curves.png   held-out AUROC vs training images, one panel per held-out cohort, plus
                                       a panel of the mean in-domain vs mean held-out curve
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skinbench.evaluate.dynamics import card  # noqa: E402
from skinbench.utils.config import load_yaml  # noqa: E402

RES = ROOT / "results"
OUT, FIG = RES / "summary", RES / "figures"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SHORT = {"resnet50": "ResNet-50", "efficientnetv2_rw_s": "EfficientNetV2-S", "vit_base_patch16_224": "ViT-B/16",
         "swin_base_patch4_window7_224": "Swin-B", "logreg_frozen_features": "Handcrafted LR"}


def run_dir(model: str, frac: float) -> Path:
    return RES / "loso" / model / ("seed0" if frac >= 1 else f"seed0_frac{frac:g}")


def collect(models: list[str], fracs: list[float], manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in models:
        for f in fracs:
            d = run_dir(m, f)
            if not (d / "fold_metrics.csv").exists():
                print(f"missing {d}", file=sys.stderr)
                continue
            curves, sel = pd.read_csv(d / "curves.csv"), pd.read_csv(d / "selection.csv")
            oof, fm = pd.read_csv(d / "oof.csv"), pd.read_csv(d / "fold_metrics.csv").query("probs == 'raw'")
            oof["cohort"] = manifest.loc[oof["image_id"], "cohort"].to_numpy()
            for _, r in fm.iterrows():
                k = str(r["outer"])
                o = oof[oof["outer"].astype(str) == k]
                c = card(curves[curves["outer"].astype(str) == k], sel[sel["outer"].astype(str) == k], o,
                         float(r["weight_decay"]))
                rows.append({"model": m, "fraction": f, "held_out": k, "n_train": len(o),
                             "indomain_auroc": c["indomain_auroc"], "test_auroc": r["auroc"],
                             "external_drop": c["indomain_auroc"] - r["auroc"], "gap_auroc": c["gap_auroc"],
                             "weight_decay": r["weight_decay"], "epochs": r["epochs"]})
    return pd.DataFrame(rows)


def slopes(curves: pd.DataFrame) -> pd.DataFrame:
    """AUROC gained per doubling of training data (OLS slope on log2 fraction)."""
    rows = []
    for (m, k), g in curves.groupby(["model", "held_out"]):
        if g["fraction"].nunique() < 2:
            continue
        x = np.log2(g["fraction"].to_numpy())
        s_in = np.polyfit(x, g["indomain_auroc"], 1)[0]
        s_out = np.polyfit(x, g["test_auroc"], 1)[0]
        rows.append({"model": m, "held_out": k, "indomain_per_doubling": s_in, "heldout_per_doubling": s_out,
                     "difference": s_in - s_out})
    return pd.DataFrame(rows)


def figure(curves: pd.DataFrame, models: list[str], path: Path) -> None:
    units = sorted(curves["held_out"].unique())
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), sharey=False)
    axes = axes.ravel()
    style = dict(lw=2, marker="o", ms=4)
    for ax, k in zip(axes, units):
        for i, m in enumerate(models):
            g = curves[(curves["model"] == m) & (curves["held_out"] == k)].sort_values("n_train")
            ax.plot(g["n_train"], g["test_auroc"], color=SERIES[i], label=SHORT.get(m, m), **style)
        ax.set_title(f"held out: {k}", fontsize=10, color=INK)
    ax = axes[len(units)]
    mean = curves.groupby(["model", "fraction"])[["indomain_auroc", "test_auroc"]].mean().reset_index()
    for i, m in enumerate(models):
        g = mean[mean["model"] == m].sort_values("fraction")
        ax.plot(g["fraction"] * 100, g["indomain_auroc"], color=SERIES[i], ls="--", **style)
        ax.plot(g["fraction"] * 100, g["test_auroc"], color=SERIES[i], **style)
    ax.set_title("mean over held-out cohorts", fontsize=10, color=INK)
    ax.set_xlabel("% of training groups", color=INK2)
    for a in axes[len(units) + 1:]:
        a.axis("off")
    for j, a in enumerate(axes[:len(units) + 1]):
        a.set_xscale("log")
        a.xaxis.set_minor_formatter(NullFormatter())
        if j < len(units):
            a.xaxis.set_major_locator(FixedLocator([2500, 5000, 10000, 20000, 40000]))
            a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
        else:
            a.xaxis.set_major_locator(FixedLocator([10, 25, 50, 75, 100]))
            a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.grid(True, color=GRID, lw=0.8)
        a.tick_params(colors=INK2, labelsize=8)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        if j < len(units):
            a.set_xlabel("training images", color=INK2)
        if j % 4 == 0:
            a.set_ylabel("AUROC", color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=INK2, lw=2), plt.Line2D([], [], color=INK2, lw=2, ls="--")]
    lab += ["held-out AUROC", "in-domain AUROC (inner OOF)"]
    fig.legend(h, lab, loc="lower right", bbox_to_anchor=(0.98, 0.08), frameon=False, fontsize=9)
    fig.suptitle("Held-out AUROC vs training-set size (LOSO, seed 0)", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    cfg = load_yaml(ROOT / "configs" / "default.yaml")
    manifest = pd.read_csv(ROOT / cfg["paths"]["processed"] / "manifest.csv").set_index("image_id")
    models, fracs = cfg["models"], [float(f) for f in cfg["scaling_fractions"]]
    curves = collect(models, fracs, manifest)
    OUT.mkdir(parents=True, exist_ok=True)
    curves.to_csv(OUT / "scaling_curves.csv", index=False)
    sl = slopes(curves)
    sl.to_csv(OUT / "scaling_slopes.csv", index=False)
    figure(curves, models, FIG / "scaling_curves.png")
    pd.set_option("display.width", 200)
    print(curves.groupby(["model", "fraction"])[["n_train", "indomain_auroc", "test_auroc", "external_drop"]]
          .mean().round(3).to_string())
    print(sl.groupby("model")[["indomain_per_doubling", "heldout_per_doubling", "difference"]].mean().round(4))


if __name__ == "__main__":
    main()
