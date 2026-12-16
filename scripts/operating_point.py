"""E7 clinical operating point: does the validation-locked threshold transfer? Decision curves (D-026).

  python scripts/operating_point.py

Thresholds are the protocol's: maximum sensitivity at specificity >= target on the inner out-of-fold,
temperature-scaled predictions of the training data, then applied unchanged. Target 0.80 is the frozen rule;
0.70 and 0.90 are sensitivity analyses, relocked here from the saved inner OOF logits (0.80 is relocked too
and must reproduce the saved thresholds exactly).

Settings, on the same images:
  external   LOSO: each cohort scored by models that never saw it (6 cohorts)
  in_domain  pooled grouped CV: each training cohort's images scored by their outer fold's model (4 cohorts)

Primary (pre-specified): per model, mean |achieved specificity - target| over the 4 cohorts that are both
trained on and held out, external minus in-domain (D_spec), at target 0.80; Holm over the 5 models.
Also: sensitivity shortfall against the oracle (best sensitivity at the target specificity, chosen with the
test labels: a ceiling, never used to select anything; meaningful only where the achieved specificity meets the
target, otherwise negative because specificity was traded for sensitivity); association of the specificity deviation with the
held-out cohort's calibration intercept and prevalence shift; decision curves (net benefit of acting on
P(malignant) >= pt vs treating all / none) for pt 0.01-0.50, with CIs at pt 0.05, 0.10, 0.20, 0.30.

Point estimates are averaged over seeds. 95% CIs: 1,000 cluster-bootstrap draws resampling (split group x label)
units within cohort and label, the same draws for every model, seed, setting and target (paired).

Writes
  results/summary/operating_points.csv     setting x model x cohort x target: threshold, sens/spec/PPV/NPV with CI,
                                           oracle sensitivity, sensitivity shortfall, specificity deviation
  results/summary/threshold_transfer.csv   model x target: mean |spec - target| external vs in-domain, D_spec, CI, p
  results/summary/decision_curves.csv      setting x model x cohort x pt: net benefit, treat-all, (CI at key pt)
  results/figures/operating_points.png     achieved sensitivity vs specificity at the locked threshold
  results/figures/decision_curves.png      standardised net benefit per held-out cohort
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skinbench.evaluate.decision import (net_benefit, oracle_sensitivity, rates, treat_all,  # noqa: E402
                                         unit_counts)
from skinbench.evaluate.metrics import lock_threshold, sigmoid  # noqa: E402
from skinbench.stats.equity import boot_p  # noqa: E402
from skinbench.utils.config import load_yaml  # noqa: E402

RES = ROOT / "results"
OUT, FIG = RES / "summary", RES / "figures"
N_BOOT, SEED = 1000, 0
TARGETS = [0.70, 0.80, 0.90]
PRIMARY_TARGET = 0.80
PTS = np.round(np.arange(0.01, 0.51, 0.01), 2)
KEY_PTS = [0.05, 0.10, 0.20, 0.30]
COHORT_NAME = {"bcn20000": "BCN20000", "ham10000": "HAM10000", "isic2020": "ISIC 2020", "pad_ufes_20": "PAD-UFES-20",
               "ddi": "DDI", "fitzpatrick17k": "Fitzpatrick17k"}
SHORT = {"resnet50": "ResNet-50", "efficientnetv2_rw_s": "EfficientNetV2-S", "vit_base_patch16_224": "ViT-B/16",
         "swin_base_patch4_window7_224": "Swin-B", "logreg_frozen_features": "Handcrafted LR"}
COLOR = {"resnet50": "#257de0", "efficientnetv2_rw_s": "#f47230", "vit_base_patch16_224": "#00b894",
         "swin_base_patch4_window7_224": "#f2a600", "logreg_frozen_features": "#ee7fac"}   # categorical slots 1-5
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9a9a9a"


def thresholds(design: str, model: str, seed: int) -> pd.DataFrame:
    """Threshold per outer fold and target, relocked from the inner OOF predictions (temperature-scaled)."""
    d = RES / design / model / f"seed{seed}"
    fm = pd.read_csv(d / "fold_metrics.csv")
    fm = fm[fm["probs"] == "calibrated"].assign(outer=lambda x: x["outer"].astype(str)).set_index("outer")
    oof = pd.read_csv(d / "oof.csv").assign(outer=lambda x: x["outer"].astype(str))
    rows = []
    for outer, g in oof.groupby("outer"):
        T = fm.loc[outer, "temperature"]
        p = sigmoid(g["logit"].to_numpy() / T)
        for t in TARGETS:
            thr = lock_threshold(g["y"].to_numpy(), p, t)
            rows.append(dict(outer=outer, target=t, threshold=thr, train_prevalence=g["y"].mean()))
        saved = fm.loc[outer, "threshold"]
        new = [r["threshold"] for r in rows if r["outer"] == outer and r["target"] == PRIMARY_TARGET][0]
        if not np.isclose(saved, new, rtol=0, atol=1e-9):
            sys.exit(f"relocked threshold differs from saved: {design}/{model}/seed{seed}/{outer} {saved} vs {new}")
    return pd.DataFrame(rows)


def load(models: list[str], seeds: list[int]) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Image table (setting, cohort, image_id, y, unit), predictions {(setting, model, seed): (prob, thr_row)}
    aligned to it, and threshold table."""
    preds, thr_rows = {}, []
    for m in models:
        for s in seeds:
            for design, setting in [("loso", "external"), ("grouped_cv", "in_domain")]:
                p = pd.read_csv(RES / design / m / f"seed{s}" / "predictions.csv")
                p["outer"] = p["outer"].astype(str)
                if setting == "external":
                    p = p[p["outer"] == p["cohort"]]
                preds[(setting, m, s)] = p.set_index("image_id")
                thr_rows.append(thresholds(design, m, s).assign(setting=setting, model=m, seed=s))
    thr = pd.concat(thr_rows, ignore_index=True)
    ref = preds[("external", models[0], seeds[0])]
    img = pd.concat([ref[["cohort", "y"]].assign(setting="external"),
                     preds[("in_domain", models[0], seeds[0])][["cohort", "y"]].assign(setting="in_domain")])
    img = img.reset_index()
    groups = pd.read_csv(ROOT / "data/splits/loso_seed0.csv", usecols=["image_id", "group"]).set_index("image_id")
    img["group"] = groups.loc[img["image_id"], "group"].to_numpy()
    return img, preds, thr


def main() -> None:
    cfg = load_yaml(ROOT / "configs" / "default.yaml")
    models, seeds = cfg["models"], cfg["seeds"]
    img, preds, thr = load(models, seeds)
    rng = np.random.default_rng(SEED)

    op_rows, dc_rows = [], []
    boot_spec: dict[tuple, np.ndarray] = {}          # (setting, model, cohort, target) -> (B+1,) seed-mean spec
    for cohort in COHORT_NAME:
        # bootstrap units = (group, label) within this cohort's images; same units for both settings
        base = img[(img.cohort == cohort) & (img.setting == "external")]
        u_key = base["group"].astype(str) + "|" + base["y"].astype(str)
        codes, uniq = pd.factorize(u_key)
        unit_of = pd.Series(codes, index=base["image_id"].to_numpy())
        unit_y = np.array([int(k.rsplit("|", 1)[1]) for k in uniq])
        n_units = len(uniq)
        W = np.ones((N_BOOT + 1, n_units), np.float32)
        for b in range(1, N_BOOT + 1):
            w = np.zeros(n_units, np.float32)
            for lab in (0, 1):
                pool = np.flatnonzero(unit_y == lab)
                np.add.at(w, pool[rng.integers(0, len(pool), len(pool))], 1)
            W[b] = w
        for setting in ["external", "in_domain"]:
            sub = img[(img.cohort == cohort) & (img.setting == setting)]
            if not len(sub):
                continue
            ids, y = sub["image_id"].to_numpy(), sub["y"].to_numpy()
            units = unit_of.loc[ids].to_numpy()
            ones = np.ones(len(ids))
            n_u = W @ np.bincount(units, weights=ones, minlength=n_units)
            pos_u = W @ np.bincount(units, weights=y.astype(float), minlength=n_units)
            prev = pos_u / n_u
            for m in models:
                per_seed = {t: [] for t in TARGETS}
                thr_used = {t: [] for t in TARGETS}
                oracle = {t: [] for t in TARGETS}
                nb = {pt: [] for pt in PTS}
                for s in seeds:
                    p = preds[(setting, m, s)].loc[ids]
                    prob = p["prob_cal"].to_numpy()
                    th = thr[(thr.setting == setting) & (thr.model == m) & (thr.seed == s)]
                    for t in TARGETS:
                        tmap = th[th.target == t].set_index("outer")["threshold"]
                        row_thr = tmap.loc[p["outer"].astype(str)].to_numpy()
                        pred = prob >= row_thr
                        if t == PRIMARY_TARGET and not (pred == p["pred_locked"].astype(bool).to_numpy()).all():
                            sys.exit(f"locked predictions differ: {setting} {m} seed{s} {cohort}")
                        per_seed[t].append(W @ unit_counts(units, y, pred, n_units))
                        thr_used[t].append(row_thr.mean())
                        oracle[t].append(oracle_sensitivity(y, prob, t)[0])
                    for pt in PTS:
                        c = unit_counts(units, y, prob >= pt, n_units)
                        nb[pt].append(net_benefit(W @ c[:, 0], W @ c[:, 3], n_u, pt))
                for t in TARGETS:
                    r = [rates(c) for c in per_seed[t]]
                    stat = {k: np.nanmean(np.vstack([x[k] for x in r]), axis=0) for k in r[0]}
                    boot_spec[(setting, m, cohort, t)] = stat["specificity"]
                    row = dict(setting=setting, model=m, cohort=cohort, target=t, n=len(ids),
                               prevalence=prev[0], threshold=np.mean(thr_used[t]))
                    for k, v in stat.items():
                        row[k] = v[0]
                        row[k + "_lo"], row[k + "_hi"] = np.nanpercentile(v[1:], [2.5, 97.5])
                    row["oracle_sensitivity"] = np.nanmean(oracle[t])
                    row["sensitivity_shortfall"] = row["oracle_sensitivity"] - row["sensitivity"]
                    row["specificity_deviation"] = row["specificity"] - t
                    op_rows.append(row)
                for pt in PTS:
                    v = np.nanmean(np.vstack(nb[pt]), axis=0)
                    ta = treat_all(prev, pt)
                    gain = v - np.maximum(ta, 0)
                    row = dict(setting=setting, model=m, cohort=cohort, pt=pt, prevalence=prev[0],
                               net_benefit=v[0], treat_all=ta[0], gain_vs_default=gain[0],
                               standardised_net_benefit=v[0] / prev[0])
                    if pt in KEY_PTS:
                        row["gain_lo"], row["gain_hi"] = np.nanpercentile(gain[1:], [2.5, 97.5])
                    dc_rows.append(row)
        print(f"done {cohort}")
    ops, dcs = pd.DataFrame(op_rows), pd.DataFrame(dc_rows)

    # primary: threshold transfer, matched cohorts
    matched = sorted(set(ops[ops.setting == "in_domain"].cohort))
    tr_rows = []
    for m in models:
        for t in TARGETS:
            dev = {st: np.mean([np.abs(boot_spec[(st, m, c, t)] - t) for c in matched], axis=0)
                   for st in ["external", "in_domain"]}
            ext6 = np.mean([np.abs(boot_spec[("external", m, c, t)] - t) for c in COHORT_NAME], axis=0)
            D = dev["external"] - dev["in_domain"]
            tr_rows.append(dict(model=m, target=t, mad_in_domain=dev["in_domain"][0],
                                mad_external=dev["external"][0], mad_external_all6=ext6[0],
                                D_spec=D[0], D_lo=np.percentile(D[1:], 2.5), D_hi=np.percentile(D[1:], 97.5),
                                p=boot_p(D[1:])))
    tr = pd.DataFrame(tr_rows)
    tr["p_holm"] = np.nan
    for t in TARGETS:
        sel = tr.target == t
        tr.loc[sel, "p_holm"] = multipletests(tr.loc[sel, "p"], method="holm")[1]
    tr["primary"] = tr.target == PRIMARY_TARGET

    # why: calibration intercept and prevalence shift vs specificity deviation (external, target 0.80)
    cal = []
    for m in models:
        for s in seeds:
            fm = pd.read_csv(RES / "loso" / m / f"seed{s}" / "fold_metrics.csv")
            fm = fm[fm.probs == "calibrated"][["outer", "cal_intercept", "cal_slope"]].assign(model=m, seed=s)
            cal.append(fm)
    cal = pd.concat(cal).groupby(["model", "outer"])[["cal_intercept", "cal_slope"]].mean().reset_index()
    trp = thr[(thr.setting == "external") & (thr.target == PRIMARY_TARGET)].groupby(["model", "outer"]) \
        .train_prevalence.mean().reset_index()
    ext = ops[(ops.setting == "external") & (ops.target == PRIMARY_TARGET)].merge(
        cal, left_on=["model", "cohort"], right_on=["model", "outer"]).merge(
        trp, on=["model", "outer"])
    ext["prevalence_shift"] = ext["prevalence"] - ext["train_prevalence"]
    for var in ["cal_intercept", "prevalence_shift"]:
        rho, pv = spearmanr(ext[var], ext["specificity_deviation"])
        print(f"spec deviation vs {var}: Spearman rho {rho:.2f} (p {pv:.2g}, n {len(ext)})")
    ext[["model", "cohort", "prevalence", "train_prevalence", "prevalence_shift", "cal_intercept", "cal_slope",
         "specificity_deviation", "sensitivity"]].to_csv(OUT / "threshold_transfer_drivers.csv", index=False)

    OUT.mkdir(parents=True, exist_ok=True)
    ops.to_csv(OUT / "operating_points.csv", index=False)
    tr.to_csv(OUT / "threshold_transfer.csv", index=False)
    dcs.to_csv(OUT / "decision_curves.csv", index=False)
    plot_ops(ops, models, FIG / "operating_points.png")
    plot_dc(dcs, models, FIG / "decision_curves.png")

    pd.set_option("display.width", 220)
    print(tr.round(3).to_string(index=False))


def _style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=7.5, length=0)


def plot_ops(ops: pd.DataFrame, models: list[str], path: Path) -> None:
    d = ops[ops.target == PRIMARY_TARGET]
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.2), sharex=True, sharey=True)
    for ax, cohort in zip(axes.flat, COHORT_NAME):
        ax.axvspan(PRIMARY_TARGET, 1.0, color="#f3f3f3", zorder=0)
        ax.axvline(PRIMARY_TARGET, color=INK2, lw=0.8, ls="--")
        for m in models:
            e = d[(d.setting == "external") & (d.model == m) & (d.cohort == cohort)]
            i = d[(d.setting == "in_domain") & (d.model == m) & (d.cohort == cohort)]
            if len(i):
                ax.plot([i.specificity.iloc[0], e.specificity.iloc[0]], [i.sensitivity.iloc[0], e.sensitivity.iloc[0]],
                        color=COLOR[m], lw=1, alpha=0.5)
                ax.plot(i.specificity, i.sensitivity, "o", ms=6, mfc="white", mec=COLOR[m], mew=1.5)
            ax.plot(e.specificity, e.sensitivity, "o", ms=7, color=COLOR[m], mec="white", mew=1, zorder=3)
        prev = d[(d.setting == "external") & (d.cohort == cohort)].prevalence.iloc[0]
        ax.set_title(f"{COHORT_NAME[cohort]}  (prevalence {prev:.2f})", fontsize=8.5, color=INK, loc="left")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        _style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Specificity", fontsize=8, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Sensitivity", fontsize=8, color=INK2)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", ms=7, color=COLOR[m], mec="white") for m in models]
    h += [Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec=INK2, mew=1.5),
          Line2D([], [], marker="o", ls="", ms=7, color=INK2, mec="white")]
    labels = [SHORT[m] for m in models] + ["In-domain (pooled CV)", "Held out (LOSO)"]
    fig.legend(h, labels, loc="lower center", ncol=4, frameon=False, fontsize=7.5)
    fig.suptitle("Locked threshold (max sensitivity at specificity >= 0.80 on validation) applied unchanged",
                 fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_dc(dcs: pd.DataFrame, models: list[str], path: Path) -> None:
    d = dcs[dcs.setting == "external"]
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.2), sharex=True)
    for ax, cohort in zip(axes.flat, COHORT_NAME):
        c = d[d.cohort == cohort]  # noqa: E501
        prev = c.prevalence.iloc[0]
        ta = c[c.model == models[0]]
        ax.plot(ta.pt, ta.treat_all / prev, color=NEUTRAL, lw=1.5, ls="--", label="Treat all")
        ax.axhline(0, color=INK2, lw=0.8, label="Treat none")
        for m in models:
            r = c[c.model == m]
            ax.plot(r.pt, r.standardised_net_benefit, color=COLOR[m], lw=2, label=SHORT[m])
        low = min(c.standardised_net_benefit.min(), -0.6)
        ax.set_ylim(max(low, -3.0) - 0.05, 1.02)   # ISIC 2020 (prevalence 0.02) needs its own range; clipped at -3
        ax.set_title(f"{COHORT_NAME[cohort]}  (prevalence {prev:.2f})", fontsize=8.5, color=INK, loc="left")
        _style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Threshold probability", fontsize=8, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Standardised net benefit", fontsize=8, color=INK2)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=7.5)
    fig.suptitle("Decision curves on held-out cohorts (LOSO, calibrated probabilities, mean of 3 seeds)",
                 fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
