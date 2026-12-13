"""Download the neoplastic subset of Fitzpatrick17k (D-007: non-neoplastic images are excluded anyway).

  python scripts/download_fitzpatrick17k.py            # resumable; re-run to retry failures
  python scripts/download_fitzpatrick17k.py --only atlasdermatologico   # restrict to one host

The release is a CSV of image URLs (github.com/mattgroh/fitzpatrick17k, CC BY-NC-SA 3.0) hosted on two
third-party atlases, so some links are dead. Images are saved as images/<md5hash>.jpg, the authors'
file naming. The md5hash column is checked against the downloaded bytes when it matches; a mismatch is
logged (the atlases occasionally re-encode images) but the file is kept, because identity is by URL.
Writes fetch_report.csv (status per image) and appends the CSV's provenance to data/raw/MANIFEST.csv.
Polite by design: 2 workers, 0.3 s gap per worker, descriptive User-Agent.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from download_data import digest, record  # noqa: E402

DIR = ROOT / "data" / "raw" / "fitzpatrick17k"
CSV_URL = "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv"
UA = "skinbench-downloader/0.1 (academic benchmark; non-commercial)"


def fetch(row: tuple[str, str]) -> dict:
    md5, url = row
    dest = DIR / "images" / f"{md5}.jpg"
    if dest.exists():
        return {"md5hash": md5, "status": "ok", "md5_match": None}
    time.sleep(0.3)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        Image.open(io.BytesIO(data)).verify()
    except Exception as e:  # noqa: BLE001 - any failure is recorded and retried on the next run
        return {"md5hash": md5, "status": f"fail: {type(e).__name__}", "md5_match": None}
    dest.write_bytes(data)
    return {"md5hash": md5, "status": "ok", "md5_match": hashlib.md5(data).hexdigest() == md5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="substring the URL must contain (e.g. a host name)")
    args = ap.parse_args()
    (DIR / "images").mkdir(parents=True, exist_ok=True)
    csv = DIR / "fitzpatrick17k.csv"
    if not csv.exists():
        req = urllib.request.Request(CSV_URL, headers={"User-Agent": UA})
        csv.write_bytes(urllib.request.urlopen(req, timeout=60).read())
        record("fitzpatrick17k", csv.name, CSV_URL, "sha256", digest(csv, "sha256"))
    df = pd.read_csv(csv)
    df = df[df["three_partition_label"].isin(["malignant", "benign"])]
    df = df[df["url"].str.contains(args.only, regex=False)]
    rows = list(zip(df["md5hash"], df["url"]))
    todo = sum(not (DIR / "images" / f"{m}.jpg").exists() for m, _ in rows)
    print(f"{len(rows)} neoplastic images, {todo} still to fetch", flush=True)
    out = []
    with ThreadPoolExecutor(2) as ex:
        for i, res in enumerate(ex.map(fetch, rows), 1):
            out.append(res)
            if i % 250 == 0:
                ok = sum(r["status"] == "ok" for r in out)
                print(f"  {i}/{len(rows)}  ok {ok}", flush=True)
    rep = pd.DataFrame(out).merge(df[["md5hash", "url", "label", "three_partition_label"]], on="md5hash")
    rep.to_csv(DIR / "fetch_report.csv", index=False)
    ok = rep[rep["status"] == "ok"]
    print(f"done: {len(ok)}/{len(rep)} available; md5 matches the release for "
          f"{int((ok['md5_match'] == True).sum())} of the {int(ok['md5_match'].notna().sum())} newly fetched")  # noqa: E712
    print(rep.loc[rep["status"] != "ok", "status"].value_counts().to_string())


if __name__ == "__main__":
    main()
