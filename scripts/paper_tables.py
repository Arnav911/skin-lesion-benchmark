"""Paper tables and the headline figure, built only from results/summary/*.csv (never from raw predictions).

  python scripts/paper_tables.py

Writes results/paper/tables.md (every table, formatted), one CSV per table (unrounded) and
results/paper/fig1_indomain_vs_heldout.png. Optional inputs (melanoma, fine-tuning) are skipped while missing.
AUROC values are means over seeds 0-2 unless a table says otherwise; [a, b] is a 95 % cluster-bootstrap CI.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUM, OUT = ROOT / "results" / "summary", ROOT / "results" / "paper"
MODELS = ["resnet50", "efficientnetv2_rw_s", "vit_base_patch16_224", "swin_base_patch4_window7_224",
          "logreg_frozen_features"]
DEEP = MODELS[:4]
NAME = {"resnet50": "ResNet-50", "efficientnetv2_rw_s": "EfficientNetV2-S", "vit_base_patch16_224": "ViT-B/16",
        "swin_base_patch4_window7_224": "Swin-B", "logreg_frozen_features": "Handcrafted LR",
        "source_pixels": "Source-only (lesion-free pixels)", "source_file": "Source-only (file metadata)"}
TRAIN = ["bcn20000", "ham10000", "isic2020", "pad_ufes_20"]
TEST_ONLY = ["ddi", "fitzpatrick17k"]
COHORTS = TRAIN + TEST_ONLY
CNAME = {"bcn20000": "BCN20000", "ham10000": "HAM10000", "isic2020": "ISIC 2020", "pad_ufes_20": "PAD-UFES-20",
         "ddi": "DDI", "fitzpatrick17k": "Fitzpatrick17k"}
COLOR = {"resnet50": "#257de0", "efficientnetv2_rw_s": "#f47230", "vit_base_patch16_224": "#00b894",
         "swin_base_patch4_window7_224": "#f2a600", "logreg_frozen_features": "#ee7fac"}   # same slots as other figures
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def read(name: str) -> pd.DataFrame | None:
    p = SUM / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def f3(x: float) -> str:
    return "" if pd.isna(x) else f"{x:.3f}"


def ci(v: float, lo: float, hi: float, d: int = 3) -> str:
    return f"{v:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def pfmt(p: float) -> str:
    return "" if pd.isna(p) else ("< 0.001" if p < 0.001 else f"{p:.3f}")


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def table_cohorts() -> pd.DataFrame:
    m = pd.read_csv(ROOT / "data" / "processed" / "manifest.csv")
    s = pd.read_csv(ROOT / "data" / "splits" / "loso_seed0.csv")
    rows = []
    for c in COHORTS:
        mc, sc = m[m.cohort == c], s[s.cohort == c]
        fst = mc.fst_group.value_counts()
        rows.append({"Cohort": CNAME[c], "Role": "train + held out" if c in TRAIN else "test only",
                     "Images": len(sc), "Groups": sc.group.nunique(), "Group unit": mc.group_source.iloc[0],
                     "Malignant": int(sc.malignant.sum()), "Prevalence": f"{sc.malignant.mean():.3f}",
                     "FST I-II / III-IV / V-VI": "-" if fst.get("unknown", 0) == len(mc) else
                     f"{fst.get('I-II', 0)} / {fst.get('III-IV', 0)} / {fst.get('V-VI', 0)}"})
    return pd.DataFrame(rows)


def table_main(iv: pd.DataFrame, lm: pd.DataFrame, leak: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per model: pooled vs within-cohort in-domain, held-out mean, drop. Per model x cohort: in / held out / drop."""
    ref = leak[leak.contrast == "image-cleaned"].pivot(index="model", columns="metric", values="reference")
    lo = lm[lm.probs == "calibrated"]
    summ, grid = [], []
    for mo in MODELS:
        a = iv[iv.model == mo].set_index("outer")
        b = lo[lo.model == mo].set_index("outer")
        summ.append({"Model": NAME[mo], "In-domain pooled AUROC": f3(ref.loc[mo, "pooled"]),
                     "In-domain mean within-cohort AUROC": f3(ref.loc[mo, "mean_within"]),
                     "Held-out AUROC, mean of 6": f3(b.loc[COHORTS, "auroc_mean"].mean()),
                     "Drop, mean of 4 matched": f3(a.loc[TRAIN, "drop_mean"].mean())})
        row = {"Model": NAME[mo]}
        for c in COHORTS:
            held = f"{b.loc[c, 'auroc_mean']:.3f}"
            row[CNAME[c]] = (f"{a.loc[c, 'auroc_in_mean']:.3f} -> {held} ({-a.loc[c, 'drop_mean']:+.3f})"
                             if c in TRAIN else held)
        grid.append(row)
    return pd.DataFrame(summ), pd.DataFrame(grid)


def table_baseline(dv: pd.DataFrame, fr: pd.DataFrame) -> pd.DataFrame:
    t = dv.assign(cell=[ci(r.delta_auroc, r.ci_low, r.ci_high) for r in dv.itertuples()])
    w = t.pivot(index="model", columns="outer", values="cell").reindex(DEEP)[COHORTS]
    w.columns = [CNAME[c] for c in w.columns]
    w.insert(0, "Model", [NAME[m] for m in w.index])
    pw = fr[fr.comparison.str.contains(" vs ")].assign(model=lambda x: x.comparison.str.split(" vs ").str[0])
    w["Wilcoxon p (Holm)"] = [pfmt(pw.set_index("model").p_holm.get(m, np.nan)) for m in w.index]
    return w.reset_index(drop=True)


def table_calibration(lm: pd.DataFrame) -> pd.DataFrame:
    lo = lm[lm.probs == "calibrated"]
    rows = []
    for mo in MODELS:
        b = lo[lo.model == mo].set_index("outer")
        for c in COHORTS:
            r = b.loc[c]
            rows.append({"Model": NAME[mo], "Held-out cohort": CNAME[c], "AUROC": f3(r.auroc_mean),
                         "AUPRC": f3(r.auprc_mean), "Brier": f3(r.brier_mean), "ECE": f3(r.ece_mean),
                         "Cal. slope": f3(r.cal_slope_mean), "Cal. intercept": f3(r.cal_intercept_mean),
                         "Sensitivity": f3(r.sensitivity_mean), "Specificity": f3(r.specificity_mean)})
    return pd.DataFrame(rows)


def table_leakage(leak: pd.DataFrame, sc: pd.DataFrame, sp: pd.DataFrame, cid: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    l2 = leak[leak.metric == "mean_within"]
    rows = []
    for mo in MODELS:
        r = {"Model": NAME[mo]}
        for con, lab in (("group-cleaned", "Released groups, no duplicate merge"), ("image-cleaned", "Image-level split")):
            x = l2[(l2.model == mo) & (l2.contrast == con)].iloc[0]
            r[lab] = f"{ci(x.delta, x.ci_low, x.ci_high)} (Holm p {pfmt(x.p_holm)})"
        rows.append(r)
    t_split = pd.DataFrame(rows)
    ctrl = []
    for _, r in sp.iterrows():
        ctrl.append({"Model": f"Source prior ({r.source_key})", "Pooled AUROC": f3(r.pooled_auroc),
                     "Mean within-cohort AUROC": "", "Held-out mean AUROC": "", "Cohort identified (bal. acc.)": ""})
    ids = cid.set_index("model").cohort_balanced_accuracy
    for _, r in sc.iterrows():
        ctrl.append({"Model": NAME[r.model], "Pooled AUROC": f3(r.pooled_auroc),
                     "Mean within-cohort AUROC": f3(r.mean_within_cohort_auroc),
                     "Held-out mean AUROC": f3(r.loso_mean_auroc), "Cohort identified (bal. acc.)": f3(ids.get(r.model))})
    return t_split, pd.DataFrame(ctrl)


def table_dynamics(h2: pd.DataFrame, ss: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = h2.assign(rho=h2.rho_within_cohort.map(lambda v: f"{v:+.2f}"), p=h2.p_perm.map(pfmt),
                  ph=h2.p_holm.map(pfmt))[["outcome", "predictor", "role", "rho", "p", "ph", "n_points"]]
    t.loc[(t.outcome == "external_drop") & (t.predictor == "cohort_spread"), "role"] = "secondary (artefact, D-021)"
    t.columns = ["Outcome", "Predictor", "Role", "Spearman rho (within cohort)", "Permutation p", "Holm p", "n"]
    s = ss.groupby("model")[["indomain_per_doubling", "heldout_per_doubling"]].mean().reindex(MODELS)
    s = s.assign(steeper=ss.assign(st=ss.difference > 0).groupby("model").st.sum().reindex(MODELS).astype(int))
    s = pd.DataFrame({"Model": [NAME[m] for m in s.index], "In-domain AUROC per doubling": s.indomain_per_doubling.map(f3),
                      "Held-out AUROC per doubling": s.heldout_per_doubling.map(f3),
                      "Held-out units where in-domain is steeper": s.steeper.astype(str) + " / 6"})
    return t, s


def table_equity(eq: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cs, mo), g in eq[(eq.cohort == "ddi+fitzpatrick17k") & (eq.contrast == "V-VI minus I-II")].groupby(
            ["case_set", "model"], sort=False):
        r = {"Case set": cs, "Model": NAME[mo]}
        for met, lab in (("auroc", "AUROC gap"), ("sensitivity", "Sensitivity gap")):
            x = g[g.metric == met]
            if len(x):
                x = x.iloc[0]
                hp = f", Holm p {pfmt(x.gap_p_holm)}" if not pd.isna(x.gap_p_holm) else ""
                r[lab] = f"{ci(x.gap, x.gap_lo, x.gap_hi)} (p {pfmt(x.gap_p)}{hp})"
        rows.append(r)
    return pd.DataFrame(rows)


def table_xai(xf: pd.DataFrame, h4: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    a = xf[(xf.fst == "all")]
    g = a.groupby(["model", "method", "setting"]).agg(excess=("excess", "mean"), over_disc=("excess_over_disc", "mean"),
                                                      beat=("share_beating_random", "mean")).reset_index()
    g = g[g.method.isin(["grad_cam", "grad_cam_pp", "integrated_gradients", "attention_rollout"])]
    w = g.pivot_table(index=["model", "method"], columns="setting", values=["excess", "beat"]).reset_index()
    w = w.iloc[np.lexsort((w.method.to_numpy(), w.model.map(MODELS.index).to_numpy()))]
    t = pd.DataFrame({"Model": w.model.map(NAME), "Method": w.method,
                      "Excess over random, in-domain": w[("excess", "in_domain")].map(lambda v: f"{v:+.3f}"),
                      "Excess over random, held out": w[("excess", "external")].map(lambda v: f"{v:+.3f}"),
                      "Images beating random, held out": w[("beat", "external")].map(lambda v: f"{v:.0%}")})
    p = h4[h4.primary.astype(bool)]
    h = pd.DataFrame({"Model": p.model.map(NAME), "Faithfulness loss": p.loss_F.map(lambda v: f"{v:+.2f}"),
                      "Accuracy loss": p.loss_A.map(lambda v: f"{v:+.2f}"),
                      "D = loss_F - loss_A": [ci(r.D, r.D_lo, r.D_hi, 2) for r in p.itertuples()],
                      "Holm p": p.p_holm.map(pfmt)})
    return t, h


def table_operating(tt: pd.DataFrame, e7: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = tt[tt.primary.astype(bool)]
    t = pd.DataFrame({"Model": p.model.map(NAME), "Mean |spec - 0.80|, in-domain": p.mad_in_domain.map(f3),
                      "Held out (4 matched)": p.mad_external.map(f3), "Held out (all 6)": p.mad_external_all6.map(f3),
                      "D_spec": [ci(r.D_spec, r.D_lo, r.D_hi) for r in p.itertuples()], "Holm p": p.p_holm.map(pfmt)})
    e = e7.assign(c=e7.accuracy_minus_majority.map(lambda v: f"{v:+.2f}")).pivot(index="model", columns="cohort", values="c")
    e = e.reindex(MODELS)[COHORTS]
    e.columns = [CNAME[c] for c in e.columns]
    e.insert(0, "Model", [NAME[m] for m in e.index])
    return t, e.reset_index(drop=True)


def table_sensitivity(ak: pd.DataFrame | None, imp: pd.DataFrame | None, ctl: pd.DataFrame | None) -> list[tuple[str, pd.DataFrame]]:
    out = []
    if ak is not None:
        k = ak[ak.metric.isin(["loso_mean_auroc", "in_domain_mean_auroc"])]
        k = k.assign(cell=k.delta.map(lambda v: f"{v:+.3f}") + np.where(k.robust, "", " *"))
        w = k.pivot_table(index="model", columns=["policy", "eval_set", "metric"], values="cell", aggfunc="first")
        w.columns = [" / ".join(c) for c in w.columns]
        w = w.reindex(MODELS)
        w.insert(0, "Model", [NAME[m] for m in w.index])
        out.append(("S1. Actinic keratosis label policy vs primary (AUROC change, seed 0; * = outside tolerance 0.02)",
                    w.reset_index(drop=True)))
    if imp is not None and ctl is not None:
        a = imp.groupby("model")[["dropped", "diff"]].mean()
        b = ctl.pivot_table(index="model", columns="setting", values="diff")
        t = pd.DataFrame({"Model": [NAME[m] for m in MODELS], "Images dropped": a.reindex(MODELS).dropped.round(0).astype(int),
                          "Grouped CV, cross-fold candidates": a.reindex(MODELS)["diff"].map(lambda v: f"{v:+.3f}"),
                          "LOSO control (no leakage possible)": b.reindex(MODELS).loso_control.map(lambda v: f"{v:+.3f}")})
        out.append(("S2. ISIC 2020 look-alike pairs: AUROC change when candidates are dropped (D-027)", t))
    return out


def table_optional() -> list[tuple[str, pd.DataFrame]]:
    out = []
    mel = SUM / "melanoma" / "indomain_vs_loso.csv"
    if mel.exists():
        d = pd.read_csv(mel)
        t = d.groupby("model")[["auroc_in_mean", "auroc_loso_mean", "drop_mean"]].mean().round(3).reset_index()
        t["model"] = t.model.map(NAME)
        out.append(("S3. Melanoma vs rest (D-031), mean over held-out cohorts with both settings", t))
    for name, title in (("finetune_summary", "S4. Fine-tuned vs frozen-feature probe (D-030)"),
                        ("finetune_checks", "S5. D-030 pre-specified checks")):
        d = read(name)
        if d is not None:
            out.append((title, d.round(3)))
    return out


def figure_main(iv: pd.DataFrame, lm: pd.DataFrame) -> Path:
    lo = lm[lm.probs == "calibrated"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
    for ax, c in zip(axes.flat, COHORTS):
        for i, mo in enumerate(MODELS):
            yv = len(MODELS) - 1 - i
            held = lo[(lo.model == mo) & (lo.outer == c)].auroc_mean.iloc[0]
            if c in TRAIN:
                inn = iv[(iv.model == mo) & (iv.outer == c)].auroc_in_mean.iloc[0]
                ax.plot([inn, held], [yv, yv], color=COLOR[mo], lw=2, solid_capstyle="round", zorder=1)
                ax.plot(inn, yv, "o", ms=8, mfc="white", mec=COLOR[mo], mew=2, zorder=2)
            ax.plot(held, yv, "o", ms=8, color=COLOR[mo], mec="white", mew=1.5, zorder=3)
        ax.set_yticks(range(len(MODELS)), [NAME[m] for m in MODELS][::-1], fontsize=8, color=INK2)
        ax.set_title(CNAME[c] + ("" if c in TRAIN else "  (test only)"), loc="left", fontsize=9.5, color=INK)
        ax.axvline(0.5, color=INK2, lw=0.8, ls=":")
        ax.grid(True, axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", colors=INK2, labelsize=8)
        ax.set_xlim(0.45, 1.0)
    for ax in axes[1]:
        ax.set_xlabel("AUROC (mean of 3 seeds)", color=INK2, fontsize=8.5)
    h = [plt.Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=INK2, mew=2, label="in-domain (grouped CV)"),
         plt.Line2D([], [], marker="o", ls="", ms=8, color=INK2, label="held out (leave-one-source-out)")]
    fig.legend(handles=h, loc="upper right", frameon=False, fontsize=8.5, ncol=2)
    fig.suptitle("In-domain and held-out AUROC by cohort and model", x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.text(0.01, 0.005, "Dotted line: chance. DDI and Fitzpatrick17k have no patient IDs, so they are never trained on.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    p = OUT / "fig1_indomain_vs_heldout.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    iv, lm, leak = read("indomain_vs_loso"), read("loso_metrics"), read("leakage_splits")
    tables: list[tuple[str, pd.DataFrame]] = [("1. Cohorts after the leakage audit (AK excluded, D-002)", table_cohorts())]
    s, g = table_main(iv, lm, leak)
    tables += [("2. Headline: in-domain vs held-out AUROC", s),
               ("3. Per cohort: in-domain -> held-out AUROC (change); test-only cohorts held out only", g),
               ("4. Deep model minus handcrafted baseline, held-out AUROC (E3, D-017 primary)",
                table_baseline(read("delta_vs_baseline"), read("friedman")))]
    t_split, t_ctrl = table_leakage(leak, read("source_controls"), read("source_prior"), read("cohort_identity"))
    tables += [("5. E1 / H1: in-domain mean within-cohort AUROC change under leakier splits (vs cleaned)", t_split),
               ("6. E1 / H1: source-only negative controls and cohort identifiability", t_ctrl)]
    t_h2, t_sc = table_dynamics(read("h2_test"), read("scaling_slopes"))
    tables += [("7. E2 / H2: learning dynamics vs external drop", t_h2), ("8. E2: data-scaling slopes (seed 0)", t_sc),
               ("9. E4: held-out calibration and locked-threshold performance", table_calibration(lm)),
               ("10. E5: Fitzpatrick V-VI minus I-II on DDI + Fitzpatrick17k (pooled)", table_equity(read("equity_gaps")))]
    t_x, t_h4 = table_xai(read("xai_faithfulness"), read("xai_h4"))
    tables += [("11. E6: faithfulness above a random map (insertion - deletion, mean of cohorts)", t_x),
               ("12. E6 / H4 primary: Grad-CAM faithfulness loss vs accuracy loss, held out vs in-domain", t_h4)]
    t_op, t_maj = table_operating(read("threshold_transfer"), read("e7_majority"))
    tables += [("13. E7: specificity target 0.80, per-cohort miss", t_op),
               ("14. E7: accuracy minus majority-class accuracy at the locked threshold, held out", t_maj)]
    tables += table_sensitivity(read("ak_sensitivity"), read("isic_within_dup_impact"), read("isic_within_dup_control"))
    tables += table_optional()

    parts = ["# Paper tables (generated by scripts/paper_tables.py; do not edit by hand)\n"]
    for i, (title, df) in enumerate(tables):
        df.to_csv(OUT / f"table_{i + 1:02d}.csv", index=False)
        parts += [f"## {title}\n", md(df), ""]
    (OUT / "tables.md").write_text("\n".join(parts))
    fig = figure_main(iv, lm)
    print(f"{len(tables)} tables -> {OUT / 'tables.md'}; figure -> {fig}")


if __name__ == "__main__":
    main()
