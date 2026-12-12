"""E1 leakage audit, levels 1 and 3: exact and near duplicates within and across cohorts."""
from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image


def file_md5(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def phash_int(path: str | Path, hash_size: int = 8) -> int:
    """64-bit perceptual hash (DCT) of the RGB image, as an unsigned int."""
    with Image.open(path) as im:
        bits = imagehash.phash(im.convert("RGB"), hash_size=hash_size).hash.flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _hash_one(args: tuple[str, int]) -> tuple[str, int]:
    path, hs = args
    return file_md5(path), phash_int(path, hs)


def hash_images(paths: list[str], hash_size: int = 8, workers: int = 8) -> pd.DataFrame:
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_hash_one, [(p, hash_size) for p in paths], chunksize=64))
    md5, ph = zip(*res) if res else ((), ())
    return pd.DataFrame({"md5": md5, "phash": np.array(ph, dtype=np.uint64)})


def near_pairs(hashes: np.ndarray, max_dist: int, chunk: int = 256) -> np.ndarray:
    """All pairs (i < j) with Hamming(hash_i, hash_j) <= max_dist. Returns int array (n_pairs, 3): i, j, dist.
    Brute force in blocks: ~65k images -> ~2e9 comparisons, a few minutes on a laptop, <150 MB RAM."""
    h = np.asarray(hashes, dtype=np.uint64)
    out = []
    for s in range(0, len(h), chunk):
        block = h[s:s + chunk]
        rest = h[s:]                                       # only compare against j >= s
        d = np.bitwise_count(block[:, None] ^ rest[None, :])
        bi, rj = np.nonzero(d <= max_dist)
        i, j = bi + s, rj + s
        keep = j > i
        out.append(np.stack([i[keep], j[keep], d[bi[keep], rj[keep]]], axis=1).astype(np.int64))
    return np.concatenate(out) if out else np.empty((0, 3), dtype=np.int64)


def duplicate_pairs(manifest: pd.DataFrame, hashes: pd.DataFrame, max_dist: int) -> pd.DataFrame:
    """Contamination list: one row per duplicate pair, labelled exact/near and within/cross cohort."""
    m = manifest.reset_index(drop=True)
    pairs = near_pairs(hashes["phash"].to_numpy(), max_dist)
    # exact file duplicates that phash might miss (e.g. degenerate images) are added explicitly
    md5 = hashes["md5"].to_numpy()
    exact = [(i, j, 0) for idx in pd.Series(range(len(m))).groupby(md5).groups.values() if len(idx) > 1
             for a, i in enumerate(idx) for j in list(idx)[a + 1:]]
    allp = pd.DataFrame(np.vstack([pairs, np.array(exact, dtype=int).reshape(-1, 3)]), columns=["i", "j", "dist"])
    allp = allp.drop_duplicates(["i", "j"])
    a, b = m.loc[allp["i"]].reset_index(drop=True), m.loc[allp["j"]].reset_index(drop=True)
    out = pd.DataFrame({
        "image_a": a["image_id"], "cohort_a": a["cohort"], "group_a": a["group_id"],
        "image_b": b["image_id"], "cohort_b": b["cohort"], "group_b": b["group_id"],
        "phash_dist": allp["dist"].to_numpy(),
        "exact_file": md5[allp["i"]] == md5[allp["j"]],
    })
    out["scope"] = np.where(out["cohort_a"] == out["cohort_b"], "within", "cross")
    out["same_group"] = out["group_a"] == out["group_b"]
    return out.sort_values(["scope", "phash_dist"]).reset_index(drop=True)


class _UnionFind:
    def __init__(self) -> None:
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def split_groups(manifest: pd.DataFrame, pairs: pd.DataFrame, scopes: tuple[str, ...] = ("within", "cross")) -> pd.Series:
    """Merge patient/lesion groups connected by duplicate pairs into one split unit."""
    uf = _UnionFind()
    for g in manifest["group_id"]:
        uf.find(g)
    for ga, gb in pairs.loc[pairs["scope"].isin(scopes), ["group_a", "group_b"]].itertuples(index=False):
        uf.union(ga, gb)
    return manifest["group_id"].map(uf.find).rename("split_group")
