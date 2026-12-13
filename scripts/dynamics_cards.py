"""E2: learning-dynamics cards and the H2 test (D-021).

  python scripts/dynamics_cards.py                 # LOSO runs of every model in default.yaml

Writes
  results/summary/dynamics_cards.csv   one row per model x held-out cohort x seed: card values (inner folds
                                       only), outer-test AUROC and external_drop
  results/summary/h2_test.csv          within-held-out-cohort Spearman of each card value with external_drop
                                       (seed-averaged; permutation p; Holm over the secondary predictors;
                                       gap_auroc is the pre-specified primary)
  results/figures/cards/<model>.png    per-epoch curves for every held-out cohort (seed 0): inner train/val
                                       at the selected weight decay, and the final refit's train/test monitor
  results/figures/h2_gap_vs_drop.png   card gap vs external drop, one colour per held-out cohort
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skinbench.evaluate.dynamics import CARD_COLUMNS, card, stratified_spearman  # noqa: E402
from skinbench.utils.config import load_yaml  # noqa: E402

RES = ROOT / "results"
OUT, FIG = RES / "summary", RES / "figures"
PRIMARY = "gap_auroc"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def build_cards(models: list[str], manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in models:
        for run in sorted((RES / "loso" / m).glob("seed[0-9]")):
            curves, sel = pd.read_csv(run / "curves.csv"), pd.read_csv(run / "selection.csv")
            oof, fm = pd.read_csv(run / "oof.csv"), pd.read_csv(run / "fold_metrics.csv").query("probs == 'raw'")
            oof["cohort"] = manifest.loc[oof["image_id"], "cohort"].to_numpy()
            for _, f in fm.iterrows():
                k = str(f["outer"])
                c = card(curves[curves["outer"].astype(str) == k], sel[sel["outer"].astype(str) == k],
                         oof[oof["outer"].astype(str) == k], float(f["weight_decay"]))
                rows.append({"model": m, "seed": int(run.name[4:]), "held_out": k, **c,
                             "test_auroc": f["auroc"], "external_drop": c["indomain_auroc"] - f["auroc"]})
    return pd.DataFrame(rows)


def h2_test(cards: pd.DataFrame) -> pd.DataFrame:
    """Within-held-out-cohort Spearman of each card value with two outcomes:
    external_drop (the H2 outcome) and test_auroc, which shares no term with the card. A predictor linked to
    external_drop but not to test_auroc is coupled through indomain_auroc, not predictive of transfer."""
    avg = cards.groupby(["model", "held_out"])[CARD_COLUMNS + ["external_drop", "test_auroc"]].mean().reset_index()
    rows = []
    for outcome in ("external_drop", "test_auroc"):
        for p in [c for c in CARD_COLUMNS if c != "indomain_auroc"]:
            rho, pv = stratified_spearman(avg[p].to_numpy(), avg[outcome].to_numpy(), avg["held_out"].to_numpy())
            rows.append({"outcome": outcome, "predictor": p, "role": "primary" if p == PRIMARY else "secondary",
                         "rho_within_cohort": rho, "p_perm": pv, "n_points": len(avg),
                         "n_strata": avg["held_out"].nunique()})
    df = pd.DataFrame(rows)
    df["p_holm"] = df["p_perm"]
    for outcome in ("external_drop", "test_auroc"):
        sec = df.index[(df["outcome"] == outcome) & (df["role"] == "secondary")]
        running = 0.0
        for r, i in enumerate(df.loc[sec, "p_perm"].sort_values().index):
            running = max(running, min(1.0, (len(sec) - r) * df.loc[i, "p_perm"]))
            df.loc[i, "p_holm"] = running
    return df


def _style(ax: plt.Axes) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=7)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def card_figure(model: str, fm: pd.DataFrame, curves: pd.DataFrame, out: Path) -> None:
    units = list(fm["outer"].astype(str))
    fig, axes = plt.subplots(1, len(units), figsize=(2.3 * len(units), 2.4), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), units):
        wd = float(fm.loc[fm["outer"].astype(str) == k, "weight_decay"].iloc[0])
        c = curves[(curves["outer"].astype(str) == k)]
        inner = c[c["phase"].str.startswith("inner") & np.isclose(c["weight_decay"], wd)]
        for part, col, lab in (("train", SERIES[0], "inner train"), ("val", SERIES[1], "inner val")):
            g = inner[inner["partition"] == part].groupby("epoch")["auroc"].mean()
            ax.plot(g.index, g.values, color=col, lw=1.6, label=lab)
        fin = c[(c["phase"] == "final") & (c["partition"] == "test")]
        ax.plot(fin["epoch"], fin["auroc"], color=SERIES[2], lw=1.6, ls="--", label="held-out (monitor only)")
        ax.set_title(k, fontsize=8, color=INK)
        ax.set_xlabel("epoch", fontsize=7, color=INK2)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("AUROC", fontsize=7, color=INK2)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, ncol=3, loc="upper right")
    fig.suptitle(f"{model}: AUROC by epoch, leave-one-source-out, seed 0", fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def scatter_figure(cards: pd.DataFrame, h2: pd.DataFrame, out: Path) -> None:
    avg = cards.groupby(["model", "held_out"])[[PRIMARY, "external_drop"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for i, (k, g) in enumerate(avg.groupby("held_out")):
        ax.scatter(g[PRIMARY], g["external_drop"], s=26, color=SERIES[i], edgecolor="white", linewidth=1, label=k)
    r = h2[(h2["outcome"] == "external_drop") & (h2["predictor"] == PRIMARY)].iloc[0]
    ax.set_xlabel("train - inner-val AUROC gap (inner folds)", fontsize=7, color=INK2)
    ax.set_ylabel("in-domain AUROC - held-out AUROC", fontsize=7, color=INK2)
    ax.set_title("Inner-fold gap vs external drop, one point per model x held-out cohort", fontsize=8, color=INK,
                 loc="left")
    ax.text(0.01, 0.98, f"within-cohort Spearman {r['rho_within_cohort']:.2f}, permutation p {r['p_perm']:.3f}",
            transform=ax.transAxes, fontsize=6.5, color=INK2, va="top")
    ax.legend(fontsize=6, frameon=False, bbox_to_anchor=(1.0, 1.0), loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    cfg = load_yaml(ROOT / "configs/default.yaml")
    manifest = pd.read_csv(ROOT / "data/processed/manifest.csv").set_index("image_id")
    OUT.mkdir(parents=True, exist_ok=True)
    (FIG / "cards").mkdir(parents=True, exist_ok=True)
    cards = build_cards(cfg["models"], manifest)
    h2 = h2_test(cards)
    cards.to_csv(OUT / "dynamics_cards.csv", index=False)
    h2.to_csv(OUT / "h2_test.csv", index=False)
    for m in cfg["models"]:
        run = RES / "loso" / m / "seed0"
        card_figure(m, pd.read_csv(run / "fold_metrics.csv").query("probs == 'raw'"),
                    pd.read_csv(run / "curves.csv"), FIG / "cards" / f"{m}.png")
    scatter_figure(cards, h2, FIG / "h2_gap_vs_drop.png")
    pd.set_option("display.width", 200)
    print(cards.groupby(["model", "held_out"])[CARD_COLUMNS + ["test_auroc", "external_drop"]].mean().round(3))
    print("\nH2 (within held-out cohort, seed-averaged)\n", h2.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
