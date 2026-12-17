"""D-033: E6 explanation stability across seeds 0-2 (same images, heads of each seed).

  python scripts/xai_analysis.py --xai-dir xai_seed1      # per-seed E6/H4 tables first (suffix _xai_seed<s>)
  python scripts/xai_analysis.py --xai-dir xai_seed2
  python scripts/xai_stability.py

Backbones are frozen, so seeds differ only in the linear head (inner splits, initialisation, selected weight
decay / epochs) and, for in-domain images, in which outer fold tested the image. Stability therefore measures how
much a saliency map depends on the fitted head, not on backbone training.

Pre-specified (D-033, fixed before any seed-1/2 run):
  map stability    per image x method: Spearman correlation of the 56x56 maps between seed pairs (0-1, 0-2,
                   1-2), averaged over pairs; summarised per model x method x setting (median, IQR).
                   Floor: the same statistic for two different images (same method, seed, setting; random
                   pairing), i.e. the similarity explained by generic structure such as a centre bias.
  score stability  per image x method: Spearman over images of the excess faithfulness (F_method - F_random)
                   between seed pairs, averaged over pairs.
  conclusions      stable if in every seed (a) Grad-CAM has the largest share of (setting x cohort) cells whose
                   excess-over-random CI lies above 0, for every model, and (b) no primary H4 contrast (Grad-CAM,
                   excess, external vs in-domain) has D > 0 with Holm p < 0.05 (seed 0: H4 not supported).

Writes results/summary/xai_stability_maps.csv, xai_stability_scores.csv, xai_stability_conclusions.csv
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skinbench.stats.xai import per_image_faithfulness  # noqa: E402

RES, OUT = ROOT / "results", ROOT / "results" / "summary"
SEEDS = {0: "xai", 1: "xai_seed1", 2: "xai_seed2"}
MODELS = ["resnet50", "efficientnetv2_rw_s", "vit_base_patch16_224", "swin_base_patch4_window7_224"]


def rho(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float32).ravel(), np.asarray(b, dtype=np.float32).ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def map_stability(model: str, rng: np.random.Generator) -> pd.DataFrame:
    maps = {}
    for s, d in SEEDS.items():
        f = RES / d / model / "maps_small.npz"
        if not f.exists():
            print(f"missing {f.relative_to(ROOT)}")
            return pd.DataFrame()
        maps[s] = np.load(f)
    keys = sorted(set.intersection(*(set(m.files) for m in maps.values())))
    rows = []
    for k in keys:
        setting, image_id, method = k.split("|", 2)
        r = [rho(maps[a][k], maps[b][k]) for a, b in itertools.combinations(SEEDS, 2)]
        rows.append(dict(model=model, setting=setting, image_id=image_id, method=method, rho=np.nanmean(r)))
    df = pd.DataFrame(rows)
    floor = []
    for (setting, method), g in df.groupby(["setting", "method"]):
        ids = g["image_id"].to_numpy()
        perm = rng.permutation(len(ids))
        for i, j in zip(ids, ids[perm]):
            if i != j:
                floor.append(dict(setting=setting, method=method,
                                  floor=rho(maps[0][f"{setting}|{i}|{method}"], maps[0][f"{setting}|{j}|{method}"])))
    fl = pd.DataFrame(floor).groupby(["setting", "method"])["floor"].median()
    return df.join(fl, on=["setting", "method"])


def main() -> None:
    rng = np.random.default_rng(0)
    m = pd.concat([map_stability(x, rng) for x in MODELS])
    if m.empty:
        return
    msum = (m.groupby(["model", "method", "setting"])
              .agg(n=("rho", "size"), median_rho=("rho", "median"), q25=("rho", lambda v: v.quantile(.25)),
                   q75=("rho", lambda v: v.quantile(.75)), floor=("floor", "first")).reset_index())

    srows = []
    for x in MODELS:
        F = {s: per_image_faithfulness(pd.read_csv(RES / d / x / "scores.csv")).set_index(["setting", "image_id"])
             for s, d in SEEDS.items()}
        keys = F[0].index.intersection(F[1].index).intersection(F[2].index)
        for c in [c for c in F[0].columns if c.startswith("ex_") and c != "ex_random"]:
            for setting in ("external", "in_domain"):
                kk = [k for k in keys if k[0] == setting]
                r = [spearmanr(F[a].loc[kk, c], F[b].loc[kk, c])[0] for a, b in itertools.combinations(SEEDS, 2)]
                srows.append(dict(model=x, method=c[3:], setting=setting, n=len(kk), rho=float(np.mean(r))))
    ssum = pd.DataFrame(srows)

    crows = []
    for s, d in SEEDS.items():
        suf = "" if d == "xai" else f"_{d}"
        cf = pd.read_csv(OUT / f"xai_faithfulness{suf}.csv")
        cf = cf[(cf["fst"] == "all") & ~cf["method"].isin(["centre_disc", "random"])]
        share = cf.assign(above=cf["excess_lo"] > 0).groupby(["model", "method"])["above"].mean().unstack()
        a = bool((share.idxmax(axis=1) == "grad_cam").all())
        h4 = pd.read_csv(OUT / f"xai_h4{suf}.csv")
        h4 = h4[h4["primary"].astype(bool)]
        b = not bool(((h4["D"] > 0) & (h4["p_holm"] < 0.05)).any())
        crows.append(dict(seed=s, grad_cam_best_every_model=a, h4_not_supported=b,
                          grad_cam_share=share["grad_cam"].round(2).to_dict()))
    conc = pd.DataFrame(crows)

    OUT.mkdir(parents=True, exist_ok=True)
    msum.to_csv(OUT / "xai_stability_maps.csv", index=False)
    ssum.to_csv(OUT / "xai_stability_scores.csv", index=False)
    conc.to_csv(OUT / "xai_stability_conclusions.csv", index=False)
    pd.set_option("display.width", 200)
    print(msum.round(3).to_string(index=False))
    print(ssum.pivot_table(index=["model", "setting"], columns="method", values="rho").round(3).to_string())
    print(conc.to_string(index=False))
    print("conclusions stable:", bool(conc["grad_cam_best_every_model"].all() and conc["h4_not_supported"].all()))


if __name__ == "__main__":
    main()
