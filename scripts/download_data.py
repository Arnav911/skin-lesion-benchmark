"""Download open cohorts into data/raw/<name>/ from their official sources, verify checksums,
and append provenance (url, date, checksum) to data/raw/MANIFEST.csv.

  python scripts/download_data.py ham10000 pad_ufes_20 isic2020

isic2020 uses a 256-px resized copy on Kaggle (needs ~/.kaggle/access_token).
pad_ufes_20: Mendeley blocks scripted downloads, so download the four files in a browser
from https://data.mendeley.com/datasets/zr7vgbcyr2/1 into data/raw/pad_ufes_20/ and run this
script to verify checksums and extract.
DDI (Stanford AIMI agreement), BCN20000 (ISIC Archive) and Fitzpatrick17k are not handled here.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DV = "https://dataverse.harvard.edu/api/access/datafile/{id}?format=original"
MD = "https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/{id}/file_downloaded"

# (filename, url, algorithm, expected digest) — digests published by the source
SOURCES = {
    "ham10000": [  # Harvard Dataverse doi:10.7910/DVN/DBW86T, version 4.0
        ("HAM10000_metadata.csv", DV.format(id=4338392), "md5", None),  # .tab checksum is of the converted file
        ("HAM10000_images_part_1.zip", DV.format(id=3172585), "md5", "4639bfa73ab251610530a97c898e6e46"),
        ("HAM10000_images_part_2.zip", DV.format(id=3172584), "md5", "da43d6cc50f6613013be07e8986b384b"),
    ],
    "pad_ufes_20": [  # Mendeley Data doi:10.17632/zr7vgbcyr2.1, CC BY 4.0
        ("metadata.csv", MD.format(id="fa850265-57da-48f0-ba3e-998b3e44b1f6"), "sha256",
         "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"),
        ("imgs_part_1.zip", MD.format(id="1cc2f71f-20a2-412d-b746-a9b9bc20c966"), "sha256",
         "0ab44f60938bf57445e12f518a8878954cc734e6b0aec6d01194e2d26b4b2dca"),
        ("imgs_part_2.zip", MD.format(id="559a60ed-5504-475d-996c-6a8bc253b5e7"), "sha256",
         "e2d9a3cbd58e823f5ae33163c48643e7d1b54ae3f9e145f01f8e9f16a363a60b"),
        ("imgs_part_3.zip", MD.format(id="34dcdf8e-e5f1-4b35-aa0b-5135051ff852"), "sha256",
         "ecc4ef10143a43e1d01cb736773148607a78b530417eb76f2c38ad24bf5d0d2c"),
    ],
}
KAGGLE = {"isic2020": "cdeotte/jpeg-melanoma-256x256"}


def digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def record(cohort: str, name: str, url: str, algo: str, value: str) -> None:
    man = RAW / "MANIFEST.csv"
    new = not man.exists()
    with open(man, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["cohort", "file", "source_url", "downloaded_utc", "algo", "checksum"])
        w.writerow([cohort, name, url, dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), algo, value])


def unzip(path: Path, dest: Path) -> None:
    with zipfile.ZipFile(path) as z:
        for m in z.infolist():  # refuse absolute or parent-relative members
            if m.filename.startswith("/") or ".." in Path(m.filename).parts:
                raise ValueError(f"unsafe path in {path.name}: {m.filename}")
        z.extractall(dest)


def fetch_http(cohort: str) -> None:
    dest = RAW / cohort
    dest.mkdir(parents=True, exist_ok=True)
    for name, url, algo, expected in SOURCES[cohort]:
        out = dest / name
        if not out.exists():
            print(f"[{cohort}] downloading {name}", flush=True)
            tmp = out.with_suffix(out.suffix + ".part")
            req = urllib.request.Request(url, headers={"User-Agent": "skinbench-downloader/0.1"})
            with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
            tmp.rename(out)
        got = digest(out, algo)
        if expected and got != expected:
            raise SystemExit(f"[{cohort}] checksum mismatch for {name}: {got} != {expected}")
        record(cohort, name, url, algo, got)
        if name.endswith(".zip"):
            print(f"[{cohort}] extracting {name}", flush=True)
            unzip(out, dest / "images")
            out.unlink()  # keep the checksum record, not the duplicate bytes
    print(f"[{cohort}] done", flush=True)


def fetch_kaggle(cohort: str) -> None:
    dest = RAW / cohort
    dest.mkdir(parents=True, exist_ok=True)
    slug = KAGGLE[cohort]
    kaggle = Path(sys.executable).parent / "kaggle"
    print(f"[{cohort}] kaggle {slug}", flush=True)
    subprocess.run([str(kaggle), "datasets", "download", slug, "-p", str(dest)], check=True)
    z = dest / (slug.split("/")[1] + ".zip")
    record(cohort, z.name, f"https://www.kaggle.com/datasets/{slug}", "sha256", digest(z, "sha256"))
    unzip(z, dest)
    z.unlink()
    for tdir in (dest / "test",):  # ISIC 2020 test images have no labels: not used
        if tdir.is_dir():
            subprocess.run(["rm", "-rf", str(tdir)], check=True)
    print(f"[{cohort}] done", flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        fetch_kaggle(c) if c in KAGGLE else fetch_http(c)
