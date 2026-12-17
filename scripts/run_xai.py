"""E6: saliency maps and deletion/insertion faithfulness (D-024).

  python scripts/run_xai.py --limit 2                  # smoke test: 2 images per unit, every deep model
  python scripts/run_xai.py                            # full run (resumable: finished images are skipped)
  python scripts/run_xai.py --model vit_base_patch16_224

Sample (results/xai/sample.csv, drawn once, seeded, identical for every model):
  external   each LOSO held-out cohort, explained by the LOSO model that never saw it; n/2 malignant + n/2
             benign; DDI and Fitzpatrick17k spread evenly over Fitzpatrick I-II / III-IV / V-VI within label
  in_domain  each training cohort's grouped-CV outer-test images, explained by the outer-fold model that
             tested them (seen cohort, unseen patients); same sizes
Each image is explained for the model's own decision (sign of the logit). Every map, including the random and
centred-disc references, is scored by deletion and insertion AUC on the same blurred reference image.
The model's logit is recomputed end to end and compared with the saved prediction (logit_abs_diff).

Writes results/xai/<model>/scores.csv (one row per image x method) and, for the first 3 images per unit,
results/xai/<model>/maps/<setting>__<image>.npz (float16 maps) for figures. --out-dir xai_smoke writes a
throw-away copy (the sample in results/xai/sample.csv is shared).

E6 stability (D-033): --seed s explains the same sample with the seed-s heads (grouped-CV images are re-assigned
to the seed-s outer fold that tested them) into results/xai_seed<s>/. --save-maps stores every map at 56x56
(float16, maps_small.npz per model); --maps-only computes maps without deletion/insertion scoring (seed 0).
"""
from __future__ import annotations

import argparse
import logging
import shutil
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from skinbench.models.backbones import eval_transform
from skinbench.utils.config import load_yaml, resolve
from skinbench.xai.faithfulness import blur, deletion_insertion
from skinbench.xai.model import ProbeModel
from skinbench.xai.saliency import (attention_rollout, centre_disc_map, grad_cam, grad_cam_pp,
                                    integrated_gradients, random_map)

FST = ["I-II", "III-IV", "V-VI"]
N_EXAMPLE_MAPS = 3


def draw(d: pd.DataFrame, n: int, rng: np.random.Generator, by_fst: bool) -> pd.DataFrame:
    """n/2 per label; within label spread evenly over FST groups when by_fst (leftover filled at random)."""
    out = []
    for lab in (1, 0):
        pool = d[d["y"] == lab]
        k = min(n // 2, len(pool))
        if by_fst:
            pool = pool[pool["fst_group"].isin(FST)]
            k = min(n // 2, len(pool))
            take = []
            per = k // len(FST)
            for g in FST:
                gp = pool[pool["fst_group"] == g]
                take.append(gp.sample(min(per, len(gp)), random_state=int(rng.integers(1 << 31))))
            got = pd.concat(take)
            rest = pool.drop(got.index)
            got = pd.concat([got, rest.sample(min(k - len(got), len(rest)), random_state=int(rng.integers(1 << 31)))])
            out.append(got)
        else:
            out.append(pool.sample(k, random_state=int(rng.integers(1 << 31))))
    return pd.concat(out)


def build_sample(cfg: dict, models: list[str]) -> pd.DataFrame:
    res, seed, n = resolve(cfg["paths"]["results"]), cfg["xai"]["seed"], cfg["xai"]["n_per_unit"]
    rng = np.random.default_rng(seed)
    test_only = set(cfg["test_only_cohorts"])
    rows = []
    loso = pd.read_csv(res / "loso" / models[0] / f"seed{seed}" / "predictions.csv")
    for c in sorted(loso["outer"].astype(str).unique()):
        d = loso[(loso["outer"] == c) & (loso["cohort"] == c)]
        rows.append(draw(d, n, rng, by_fst=c in test_only).assign(setting="external", unit=c, design="loso"))
    gcv = pd.read_csv(res / "grouped_cv" / models[0] / f"seed{seed}" / "predictions.csv")
    for c in sorted(gcv["cohort"].unique()):
        rows.append(draw(gcv[gcv["cohort"] == c], n, rng, by_fst=False).assign(setting="in_domain", unit=c,
                                                                                design="grouped_cv"))
    s = pd.concat(rows)[["setting", "unit", "design", "outer", "image_id", "y", "fst_group"]]
    return s.reset_index(drop=True)


def load_images(paths: list[str], tf) -> torch.Tensor:
    ims = []
    for p in paths:
        with Image.open(p) as im:
            ims.append(tf(im.convert("RGB")))
    return torch.stack(ims)


def explain_model(model_name: str, sample: pd.DataFrame, cfg: dict, mcfg: dict, device: torch.device,
                  xai_dir, save_maps: bool = False, maps_only: bool = False) -> None:
    xcfg, res = cfg["xai"], resolve(cfg["paths"]["results"])
    seed = xcfg["seed"]
    small: dict[str, np.ndarray] = {}
    small_path = xai_dir / model_name / "maps_small.npz"
    if small_path.exists():
        small = dict(np.load(small_path))
    out_dir = xai_dir / model_name
    (out_dir / "maps").mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "scores.csv"
    done = set()
    if out_csv.exists() and not maps_only:
        prev = pd.read_csv(out_csv)
        done = set(zip(prev["setting"], prev["image_id"]))
    if maps_only:
        done = {tuple(k.split("|", 2)[:2]) for k in small}
    manifest = pd.read_csv(resolve(cfg["paths"]["processed"]) / "manifest.csv", usecols=["image_id", "path"])
    paths = manifest.set_index("image_id")["path"]
    saved = {d: pd.read_csv(res / d / model_name / f"seed{seed}" / "predictions.csv").assign(
        outer=lambda t: t["outer"].astype(str)).set_index(["outer", "image_id"])["logit"]
        for d in ("loso", "grouped_cv")}

    model, tf = None, None
    methods = [m for m in xcfg["methods"] if m != "attention_rollout" or model_name.startswith("vit")]
    for (design, outer), g in sample.groupby(["design", sample["outer"].astype(str)], sort=False):
        g = g[[(s, i) not in done for s, i in zip(g["setting"], g["image_id"])]]
        if g.empty:
            continue
        head = dict(np.load(res / "heads" / design / model_name / f"seed{seed}" / f"{outer}.npz"))
        if model is None:
            model = ProbeModel(mcfg["backbones"][model_name]["timm"], head).to(device)
            tf = eval_transform(model.backbone, cfg["image_size"])
            pc = model.backbone.pretrained_cfg
            black = ((torch.zeros(1, 3, 1, 1) - torch.tensor(pc["mean"]).reshape(1, 3, 1, 1))
                     / torch.tensor(pc["std"]).reshape(1, 3, 1, 1)).to(device)
            # D-024: IG's primary baseline is black (Sundararajan et al. 2017), not the blur reference used for
            # scoring; with the blur baseline IG is scored on its own integration path (kept as a sensitivity)
        else:
            model.set_head(head)
        rows = []
        n_maps = {}
        for _, r in g.iterrows():
            t0 = time.time()
            x = load_images([paths[r["image_id"]]], tf).to(device)
            x_ref = blur(x, xcfg["blur_sigma"])
            with torch.no_grad():
                z = float(model(x))
            sign = 1.0 if z >= 0 else -1.0
            s_t = torch.tensor([sign], device=device)
            maps = {}
            for m in methods:
                if m == "grad_cam":
                    maps[m] = grad_cam(model, x, s_t)
                elif m == "grad_cam_pp":
                    maps[m] = grad_cam_pp(model, x, s_t)
                elif m == "integrated_gradients":  # primary: black baseline (D-024)
                    maps[m] = integrated_gradients(model, x, s_t, black.expand_as(x), xcfg["ig_steps"])
                elif m == "integrated_gradients_blur":  # sensitivity: baseline = the scoring reference
                    maps[m] = integrated_gradients(model, x, s_t, x_ref, xcfg["ig_steps"])
                elif m == "attention_rollout":
                    maps[m] = attention_rollout(model, x)
            img_seed = int(pd.util.hash_pandas_object(pd.Series([r["image_id"]])).iloc[0] % (1 << 31))
            maps["random"] = random_map((1, *x.shape[-2:]), seed=img_seed).to(device)
            maps["centre_disc"] = centre_disc_map((1, *x.shape[-2:])).to(device)
            maps = {k: v[0].detach().float().cpu().numpy() for k, v in maps.items()}
            if save_maps or maps_only:
                for k, v in maps.items():
                    if k not in ("random", "centre_disc"):
                        t = torch.from_numpy(np.asarray(v, dtype=np.float32)).reshape(1, 1, *np.shape(v)[-2:])
                        small[f"{r['setting']}|{r['image_id']}|{k}"] = torch.nn.functional.interpolate(
                            t, size=(56, 56), mode="area")[0, 0].numpy().astype(np.float16)
            if maps_only:
                rows.append({"image_id": r["image_id"], "logit_abs_diff": abs(z - float(
                    saved[design].loc[(outer, r["image_id"])])), "seconds": time.time() - t0})
                continue
            key = (r["setting"], r["unit"])
            if n_maps.get(key, 0) < N_EXAMPLE_MAPS:
                n_maps[key] = n_maps.get(key, 0) + 1
                safe = str(r["image_id"]).replace(":", "_")
                np.savez_compressed(out_dir / "maps" / f"{r['setting']}__{safe}.npz",
                                    **{k: v.astype(np.float16) for k, v in maps.items()})
            z_saved = float(saved[design].loc[(outer, r["image_id"])])
            for m, sal in maps.items():
                sc = deletion_insertion(model, x, x_ref, sal, sign, xcfg["deletion_steps"], seed=img_seed)
                rows.append({"setting": r["setting"], "unit": r["unit"], "design": design, "outer": outer,
                             "image_id": r["image_id"], "y": int(r["y"]), "fst_group": r["fst_group"],
                             "logit": z, "logit_saved": z_saved, "logit_abs_diff": abs(z - z_saved),
                             "sign": sign, "method": m, **sc, "seconds": time.time() - t0})
        if save_maps or maps_only:
            np.savez(small_path, **small)
        if not maps_only:
            pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
        d = pd.DataFrame(rows)
        logging.info("%s %s %s: %d images, max |logit - saved| %.3g, %.1f s/image", model_name, design, outer,
                     d["image_id"].nunique(), d["logit_abs_diff"].max(),
                     d.groupby("image_id")["seconds"].max().mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", default="configs/models.yaml")
    ap.add_argument("--model", default="deep")
    ap.add_argument("--limit", type=int, default=0, help="images per (setting, unit); 0 = the full sample")
    ap.add_argument("--out-dir", default=None, help="folder under results/ (default xai, or xai_seed<s>); "
                    "folders starting with xai_smoke are wiped first")
    ap.add_argument("--seed", type=int, default=None, help="heads to explain (default: xai.seed in the config)")
    ap.add_argument("--save-maps", action="store_true", help="keep every map at 56x56 (D-033)")
    ap.add_argument("--maps-only", action="store_true", help="maps without deletion/insertion scoring (D-033)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg, mcfg = load_yaml(resolve(args.config)), load_yaml(resolve(args.models))
    models = [m for m in cfg["models"] if m in mcfg["backbones"]] if args.model == "deep" else [args.model]
    device = torch.device("mps" if torch.backends.mps.is_available() else
                          "cuda" if torch.cuda.is_available() else "cpu")
    res = resolve(cfg["paths"]["results"])
    sample_csv = res / "xai" / "sample.csv"
    if sample_csv.exists():
        sample = pd.read_csv(sample_csv)
    else:
        sample = build_sample(cfg, [m for m in cfg["models"] if m in mcfg["backbones"]])
        sample_csv.parent.mkdir(parents=True, exist_ok=True)
        sample.to_csv(sample_csv, index=False)
    if args.seed is not None and args.seed != cfg["xai"]["seed"]:
        # same images, seed-s models: a grouped-CV image is explained by the seed-s outer fold that tested it
        gcv = pd.read_csv(resolve(cfg["paths"]["splits"]) / f"grouped_cv_seed{args.seed}.csv").set_index("image_id")
        ind = sample["design"] == "grouped_cv"
        sample["outer"] = sample["outer"].astype(str)
        sample.loc[ind, "outer"] = gcv.loc[sample.loc[ind, "image_id"], "outer"].astype(str).to_numpy()
        cfg["xai"]["seed"] = args.seed
    out_name = args.out_dir or ("xai" if cfg["xai"]["seed"] == 0 else f"xai_seed{cfg['xai']['seed']}")
    if args.limit:
        sample = sample.groupby(["setting", "unit"], sort=False).head(args.limit)
    xai_dir = res / out_name
    if out_name.startswith("xai_smoke") and xai_dir.exists():
        shutil.rmtree(xai_dir)
    for m in models:
        explain_model(m, sample, cfg, mcfg, device, xai_dir, args.save_maps, args.maps_only)


if __name__ == "__main__":
    main()
